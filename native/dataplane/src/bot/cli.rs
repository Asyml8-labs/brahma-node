// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma bot "TASK"` (docs/bot.md). The `brahma` command checks the arguments and runs this
//! program with them (brahma/cli.py).

use super::policy::{Answer, Policy};
use super::{run, system_prompt, Browser, Model};
use crate::asknode::{self, Ask};
use crate::chatapi::pyjson;
use crate::connectors::catalog::{Catalog, Run, Values};
use crate::connectors::client::Conn;
use crate::connectors::store::{Item, Store};
use crate::connectors::Limits;
use crate::terminal::{self, Log};
use crate::toolcalls;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const REPLY_TOKENS: u64 = 1024;
/// One model call: a CPU node reading the tool list for the first time is slow.
const STEP: Duration = Duration::from_secs(1800);
/// One browser step.
const BROWSER: Duration = Duration::from_secs(120);
/// Skips the extension's own question (it shows the token).
const TOKEN: &str = "PLAYWRIGHT_MCP_EXTENSION_TOKEN";

#[derive(Debug, PartialEq)]
struct Args {
    task: String,
    /// the user's own Chrome, not the bot's profile
    user: bool,
    allow: Vec<String>,
    auto: bool,
    max_steps: usize,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        task: String::new(),
        user: true,
        allow: Vec::new(),
        auto: false,
        max_steps: 25,
    };
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let mut value = || it.next().ok_or(format!("{k} needs a value"));
        match k.as_str() {
            "--browser" => {
                a.user = match value()?.as_str() {
                    "user" => true,
                    "bot" => false,
                    _ => return Err("--browser is user or bot".into()),
                }
            }
            "--allow-site" => a.allow.push(value()?.clone()),
            "--auto" => a.auto = true,
            "--max-steps" => {
                let n = value()?.parse();
                a.max_steps = n.map_err(|_| "--max-steps needs a number".to_string())?;
            }
            "--" => {
                a.task = it.map(String::as_str).collect::<Vec<_>>().join(" ");
                break;
            }
            _ => return Err(format!("brahma bot has no option {k}")),
        }
    }
    if a.task.trim().is_empty() {
        return Err("brahma bot needs a task".into());
    }
    Ok(a)
}

/// The Playwright MCP server at the catalog's pinned version.
fn browser(home: &Path, user: bool) -> Result<Run, String> {
    let catalog = Catalog::load(None)?;
    let pkg = &catalog
        .get("playwright")
        .map_err(|e| e.to_string())?
        .package;
    let dir = home.join("bot");
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let mut args = vec![
        "-y".to_string(),
        format!("{}@{}", pkg.name, pkg.version),
        "--image-responses".into(),
        "omit".into(),
        "--output-dir".into(),
        path("files"),
    ];
    if user {
        args.push("--extension".into()); // the running Chrome; the extension asks to connect
    } else {
        args.extend(crate::connectors::bundled::browser());
        args.extend(["--user-data-dir".into(), path("chrome")]);
    }
    let token = std::env::var(TOKEN).ok();
    Ok(Run::Stdio {
        command: "npx".into(),
        args,
        env: token
            .into_iter()
            .map(|t| (TOKEN.to_string(), t))
            .chain(crate::connectors::bundled::screen())
            .collect(),
        cwd: dir,
    })
}

impl Browser for Arc<Conn> {
    async fn tools(&self) -> Result<Vec<Value>, String> {
        let list = Conn::tools(self).await.map_err(|e| e.to_string())?;
        Ok(list.to_vec())
    }

    async fn call(&self, name: &str, args: Map<String, Value>) -> Result<Value, String> {
        Conn::call(self, name, args)
            .await
            .map_err(|e| e.to_string())
    }
}

/// This machine's node, in private mode.
struct Node(PathBuf);

impl Model for Node {
    async fn reply(&self, messages: &[Value], tools: &[Value]) -> Result<String, String> {
        let ask = Ask {
            messages: messages.to_vec(),
            effort: None,
            max_new: Some(REPLY_TOKENS),
            tools: tools.to_vec(),
            stop: &[toolcalls::CLOSE],
            source: "bot",
            timeout: STEP,
        };
        asknode::chat(&self.0, &ask).await.map(|r| r.text)
    }
}

/// The question shows every argument in full. With no one to ask (no terminal) it is a no.
fn question(name: &str, args: &Map<String, Value>, site: &str) -> String {
    let args = pyjson::dumps(&Value::Object(args.clone()));
    format!("  Allow {name} {args} on {site}? [y]es / [a]lways on this site / [n]o: ")
}

fn ask_terminal(name: &str, args: &Map<String, Value>, site: &str) -> Answer {
    terminal::ask(&question(name, args, site))
}

/// `bot [OPTIONS] -- TASK`: the exit status.
pub fn main(home: &Path, args: &[String]) -> i32 {
    let args = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let rt = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let status = rt.block_on(go(home.to_path_buf(), args));
    rt.shutdown_background(); // a question left open by Ctrl-C is not waited for
    status
}

async fn go(home: PathBuf, args: Args) -> i32 {
    if args.user {
        println!(
            "Using your Chrome through the Playwright Extension: keep Chrome open, and approve \
             the connection in the extension when it asks."
        );
    }
    let conn = match connect(&home, args.user).await {
        Ok(c) => c,
        Err(e) => {
            eprintln!("The browser tools did not start: {e}");
            return 1;
        }
    };
    let log = Arc::new(Log::new(&home, "bot"));
    let task = {
        let (conn, log) = (conn.clone(), log.clone());
        tokio::spawn(async move {
            let mut policy = Policy::new(Box::new(ask_terminal), args.auto, &args.allow);
            let system = system_prompt(&home);
            let mut lost = false;
            let keep = move |step| {
                if let (Err(e), false) = (log.add(step), lost) {
                    eprintln!("this step was not logged: {e}");
                    lost = true;
                }
            };
            let say = |line| println!("{line}");
            let node = Node(home);
            run(
                &args.task,
                system,
                &conn,
                &node,
                &mut policy,
                args.max_steps,
                keep,
                say,
            )
            .await
        })
    };
    let done = tokio::select! {
        r = task => r.unwrap_or_else(|e| Err(e.to_string())),
        _ = tokio::signal::ctrl_c() => Err("\nstopped".into()),
    };
    conn.close().await;
    let status = match done {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    };
    log.say_where();
    status
}

async fn connect(home: &Path, user: bool) -> Result<Arc<Conn>, String> {
    let run = browser(home, user)?;
    crate::auth::make_private_dir(&home.join("bot")).map_err(|e| e.to_string())?;
    let item = Item {
        id: "bot-browser".into(),
        catalog_id: "playwright".into(),
        config: Values::new(),
        secret_fields: Vec::new(),
        enabled: true,
        installed_at: None,
        system: true,
    };
    let limits = Limits {
        call: BROWSER,
        ..Limits::default()
    };
    let conn = Arc::new(Conn::new(
        item,
        run,
        Store::new(home, Store::has_keychain()),
        limits,
        home.join("logs").join("bot.log"),
    ));
    conn.start().await.map_err(|e| e.to_string())?;
    Ok(conn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn strings(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_arguments() {
        let a = parse(&strings(&[
            "--browser",
            "bot",
            "--allow-site",
            "a.example",
            "--auto",
            "--max-steps",
            "3",
            "--",
            "buy",
            "--now",
        ]));
        let want = Args {
            task: "buy --now".into(),
            user: false,
            allow: vec!["a.example".into()],
            auto: true,
            max_steps: 3,
        };
        assert_eq!(a, Ok(want));
        for bad in [
            &["--"][..],
            &["--browser", "x"],
            &["--max-steps"],
            &["task"],
        ] {
            assert!(parse(&strings(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_two_browsers() {
        let args = |user| match browser(Path::new("h"), user).unwrap() {
            Run::Stdio { args, .. } => args,
            Run::Http { .. } => unreachable!(),
        };
        let (user, own) = (args(true), args(false));
        let has = |a: &[String], k: &str| a.iter().position(|x| x == k);
        assert!(has(&user, "--extension").is_some() && has(&user, "--user-data-dir").is_none());
        assert!(has(&own, "--extension").is_none());
        let dir = &own[has(&own, "--user-data-dir").unwrap() + 1];
        assert_eq!(Path::new(dir), Path::new("h").join("bot").join("chrome"));
        assert!(own[1].starts_with("@playwright/mcp@"), "{}", own[1]);
    }

    #[test]
    fn the_question_shows_every_argument() {
        let long = format!("/tmp/{}", "x".repeat(190));
        let args = json!({"paths": [long, "/home/me/.ssh/id_rsa", "\u{202e}"]});
        let q = question(
            "browser_file_upload",
            args.as_object().unwrap(),
            "a.example",
        );
        assert!(q.contains(&long) && q.contains("/home/me/.ssh/id_rsa") && q.contains("a.example"));
        assert!(
            q.contains("\\u202e"),
            "nothing in it can move the cursor: {q}"
        );
    }
}
