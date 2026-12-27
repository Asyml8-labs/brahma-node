// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma connectors ...` (docs/connectors.md). The `brahma` command checks the arguments and
//! runs this program with them (brahma/cli.py). It changes the list on disk; a running node
//! reads that list each time.

use super::catalog::{Entry, Field, Kind};
use super::{discovery, Connectors, Refusal, Res};
use crate::asknode;
use serde_json::{Map, Value};
use std::io::{BufRead as _, Write as _};
use std::path::Path;
use std::sync::Arc;

/// `connectors [ACTION [ID]]`: the exit status.
pub fn main(home: &Path, args: &[String]) -> i32 {
    let run = async { run(home, args).await };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let done = match rt {
        Ok(rt) => {
            let r = rt.block_on(run);
            rt.shutdown_background(); // a slow probe is not waited for
            r
        }
        Err(e) => Err(Refusal::Failed(e.to_string())),
    };
    match done {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

async fn run(home: &Path, args: &[String]) -> Res<()> {
    let arg = |i: usize| args.get(i).map(String::as_str).filter(|a| !a.is_empty());
    let c = Arc::new(Connectors::from_env(home));
    let action = arg(0).unwrap_or("list");
    let id = || {
        arg(1).ok_or_else(|| {
            Refusal::Bad(format!(
                "brahma connectors {action} needs an id (see: brahma connectors catalog)"
            ))
        })
    };
    match action {
        "list" => list(home, &c).await,
        "catalog" => {
            for e in c.catalog.iter() {
                let to = e.access.remote_service.as_ref();
                println!(
                    "{:<15} {:<9} {:<9} {:<22} {}",
                    e.id,
                    e.trust,
                    writes(e.access.writes),
                    to.map_or(String::new(), |r| format!("-> {r}")),
                    e.name
                );
            }
        }
        "discover" => {
            for r in discovery::discover(&c.catalog).await {
                let at = r.host.or(r.address).unwrap_or_default();
                let at = r.port.map_or(at.clone(), |p| format!("{at}:{p}"));
                let offer = match r.matches.join(", ") {
                    s if s.is_empty() => "-".into(),
                    s => s,
                };
                println!(
                    "{:<9} {:<34.34} {:<28.28} {:<28} {offer}",
                    r.source,
                    r.service,
                    r.name,
                    r.mount.unwrap_or(at)
                );
            }
        }
        "remove" => match c.remove(id()?).await? {
            true => println!("removed"),
            false => println!("no connector {}", id()?),
        },
        "add" => add(&c, c.catalog.get(id()?)?)?,
        _ => {
            return Err(Refusal::Bad(format!(
                "brahma connectors has no action {action}"
            )))
        }
    }
    Ok(())
}

fn writes(yes: bool) -> &'static str {
    if yes {
        "can write"
    } else {
        "read-only"
    }
}

/// The installed connectors, with what the node runs when it answers.
async fn list(home: &Path, c: &Connectors) {
    let rows = asknode::get(home, "/api/connectors/installed")
        .await
        .unwrap_or_else(|_| c.installed());
    let rows = rows.as_array().map(Vec::as_slice).unwrap_or_default();
    if rows.is_empty() {
        println!(
            "No connectors. Browse: brahma connectors catalog   (or /connectors in the dashboard)"
        );
    }
    for i in rows {
        let text = |k: &str| i[k].as_str().unwrap_or("");
        let state = match text("error") {
            "" if i["sign_in"] == "needed" => "sign in on the Connectors page".to_string(),
            "" if i["sign_in"] == "waiting" => "waiting for the sign-in".into(),
            "" if i["running"] == true => "running".into(),
            "" => "idle".into(),
            e => format!("error: {e}"),
        };
        println!(
            "{:<18} {:<22} {:<9} {state}",
            text("id"),
            text("name"),
            writes(i["writes"] == true)
        );
    }
}

/// Ask for consent and for each field, then install.
fn add(c: &Connectors, e: &Entry) -> Res<()> {
    let a = &e.access;
    let tools = match a.write_tools.join(", ") {
        s if s.is_empty() => "some tools".into(),
        s => s,
    };
    println!("{} by {} ({})", e.name, e.publisher, e.trust);
    println!("  runs:   {}", e.runs());
    println!("  access: {}", a.summary);
    if a.writes {
        println!("  writes: yes: {tools} (confirmation needed each time)");
    } else {
        println!("  writes: no (read-only)");
    }
    if a.spends {
        println!("  spends: lookups use your plan's credits (confirmation needed each time)");
    }
    if let Some(r) = a.remote_service.as_ref().filter(|r| !r.is_empty()) {
        println!(
            "  NOTE:   data the chat reads or sends through it goes to {r} (leaves this machine)"
        );
    }
    if !a.notes.is_empty() {
        println!("  notes:  {}", a.notes);
    }
    let (mut config, mut secrets) = (Map::new(), Map::new());
    for f in &e.config {
        let v = Value::from(ask(&prompt(f), f.kind == Kind::Secret)?);
        let to = match f.kind {
            Kind::Secret => &mut secrets,
            _ => &mut config, // left empty: `validate` puts the default
        };
        to.insert(f.name.clone(), v);
    }
    let yes = ask("Connect it? [y/N] ", false)?.to_lowercase();
    if yes != "y" && yes != "yes" {
        return Err(Refusal::Bad("cancelled".into()));
    }
    let item = c
        .install(&e.id, &config, &secrets)
        .map_err(|e| Refusal::Bad(format!("not installed: {e}")))?;
    let next = match e.signs_in() {
        true => "sign in to it on the Connectors page (brahma open connectors)",
        false => "it starts on first use (check it: brahma connectors list)",
    };
    println!("installed as {}; {next}", item["id"].as_str().unwrap_or(""));
    Ok(())
}

fn prompt(f: &Field) -> String {
    let optional = if f.required { "" } else { " (optional)" };
    let default = match f.default.as_str() {
        "" => String::new(),
        d => format!(" [{d}]"),
    };
    format!("{}{optional}{default}: ", f.label)
}

/// A line of the terminal. A secret is not shown as it is typed.
fn ask(prompt: &str, secret: bool) -> Res<String> {
    print!("{prompt}");
    let failed = |e: std::io::Error| Refusal::Failed(e.to_string());
    std::io::stdout().flush().map_err(failed)?;
    let mut line = String::new();
    let n = {
        let _hidden = secret.then(quiet::Quiet::new);
        std::io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(failed)?
    };
    if secret {
        println!();
    }
    if n == 0 {
        return Err(Refusal::Bad("cancelled".into()));
    }
    let line = line.trim_end_matches(['\r', '\n']);
    Ok((if secret { line } else { line.trim() }).to_string())
}

/// The terminal's echo, off until this is dropped. Nothing happens when the input is not a
/// terminal.
#[cfg(unix)]
mod quiet {
    pub struct Quiet(Option<libc::termios>);

    impl Quiet {
        pub fn new() -> Quiet {
            // SAFETY: a zeroed termios is a valid value to fill in, and fd 0 is only asked about.
            let mut t: libc::termios = unsafe { std::mem::zeroed() };
            if unsafe { libc::tcgetattr(0, &mut t) } != 0 {
                return Quiet(None);
            }
            let before = t;
            t.c_lflag &= !libc::ECHO;
            // SAFETY: `t` was filled in above.
            unsafe { libc::tcsetattr(0, libc::TCSAFLUSH, &t) };
            Quiet(Some(before))
        }
    }

    impl Drop for Quiet {
        fn drop(&mut self) {
            if let Some(t) = &self.0 {
                // SAFETY: the settings tcgetattr gave.
                unsafe { libc::tcsetattr(0, libc::TCSAFLUSH, t) };
            }
        }
    }
}

#[cfg(windows)]
mod quiet {
    use std::os::windows::io::AsRawHandle as _;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleMode(h: *mut core::ffi::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(h: *mut core::ffi::c_void, mode: u32) -> i32;
    }

    const ENABLE_ECHO_INPUT: u32 = 4;

    pub struct Quiet(Option<u32>);

    impl Quiet {
        pub fn new() -> Quiet {
            let h = std::io::stdin().as_raw_handle().cast();
            let mut mode = 0;
            // SAFETY: this process's own input handle, and a mode this function owns.
            if unsafe { GetConsoleMode(h, &mut mode) } == 0 {
                return Quiet(None);
            }
            // SAFETY: as above.
            unsafe { SetConsoleMode(h, mode & !ENABLE_ECHO_INPUT) };
            Quiet(Some(mode))
        }
    }

    impl Drop for Quiet {
        fn drop(&mut self) {
            if let Some(mode) = self.0 {
                // SAFETY: as in `new`.
                unsafe { SetConsoleMode(std::io::stdin().as_raw_handle().cast(), mode) };
            }
        }
    }
}
