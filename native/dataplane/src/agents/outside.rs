// SPDX-License-Identifier: AGPL-3.0-only
//! Hermes and OpenCode, run from Brahma's chat with Brahma's own model (docs/agents-outside.md).
//!
//! Each run gets its own settings in a private temporary folder, passed through the environment:
//! the person's own Hermes and OpenCode settings are neither read nor written. Those settings make
//! the agent ask about everything it does, and `Owner::ask` decides. The sandbox is the second
//! guard where there is one. The model is reached through door.rs, which lives for one run, and
//! undo.rs keeps the originals of what the agent changes.

#[cfg(unix)]
pub use super::door::relay;
pub use super::undo::put_back;

use super::acp::{self, clean, clean_lines, plain, realpath, short, text, Client, MAX_DETAIL};
use super::door::{self, Apps, Door, APPS, INSIDE_PORT};
use super::hands::Hands;
use super::permit::{DELETE, LOOK_UP, OTHER, READ_FILES, RUN_COMMANDS, WRITE_FILES};
use super::undo::Files;
use super::{held, Args, Choice, Halt, Owner, Question, Served, Stop};
use crate::auth::{token_hex, write_private};
use crate::code::paths::{is_secret, real};
use crate::code::sandbox::{self, Kind, Sandbox, HIDDEN, READONLY};
use crate::connectors::client::search_dirs;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::io;
#[cfg(unix)]
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime};

const AGENTS: [(&str, &str); 2] = [("hermes", "Hermes"), ("opencode", "OpenCode")];
/// Hermes refuses a model that remembers less (agent/model_metadata.py).
const HERMES_CONTEXT: u64 = 64_000;
/// The step limit, and the one with the computer's apps, where one press or one look is a step.
const STEPS: u64 = 25;
const APP_STEPS: u64 = 80;
/// How OpenCode and Hermes (new and older) name the tools of the MCP server `APPS`.
const APP_TOOLS: [&str; 3] = ["computer_", "mcp__computer__", "mcp_computer_"];
/// What the agents are told to wait for one call, in seconds.
const APPS_WAIT: u64 = 86_400;
/// In the folder handed over.
pub(super) const MAX_FILES: usize = 100_000;
/// Characters of the chat so far given to the agent.
const HISTORY: usize = 24_000;
const NO_SANDBOX: &str =
    "This computer has no sandbox for it, so it runs with your own access to files and the internet.";
/// Where the Linux sandbox shows this program, wherever it is installed.
const RELAY: &str = "/run/brahma-relay";

/// Where installers put them, under the user's folder ("~") or a variable's. An app started from
/// the Dock gets a PATH of /usr/bin:/bin:/usr/sbin:/sbin.
#[cfg(unix)]
const FOLDERS: [(&str, &str); 14] = [
    ("~", ".opencode/bin"),
    ("~", ".bun/bin"),
    ("~", ".npm-global/bin"),
    ("~", ".local/share/pnpm"),
    ("~", "Library/pnpm"),
    ("~", ".hermes/hermes-agent/venv/bin"),
    ("~", ".local/pipx/venvs/hermes-agent/bin"),
    ("~", ".local/share/uv/tools/hermes-agent/bin"),
    ("~", ".nvm/versions/node/*/bin"),
    ("~", ".local/share/fnm/node-versions/*/installation/bin"),
    (
        "~",
        "Library/Application Support/fnm/node-versions/*/installation/bin",
    ),
    ("", "/home/linuxbrew/.linuxbrew/bin"),
    ("", "/opt/local/bin"),
    ("", "/snap/bin"),
];
#[cfg(windows)]
const FOLDERS: [(&str, &str); 7] = [
    ("~", r".opencode\bin"),
    ("~", r".bun\bin"),
    ("~", r"scoop\shims"),
    ("ProgramData", r"chocolatey\bin"),
    ("LOCALAPPDATA", "pnpm"),
    ("LOCALAPPDATA", r"hermes\hermes-agent\venv\Scripts"),
    ("~", r"pipx\venvs\hermes-agent\Scripts"),
];

/// The agents' own keys and settings, under the user's folder: a run doesn't use them, so the
/// sandbox hides them.
const THEIRS: [&str; 7] = [
    ".hermes/.env",
    ".hermes/auth.json",
    ".hermes/config.yaml",
    ".local/share/opencode/auth.json",
    ".local/share/opencode/mcp-auth.json",
    ".config/opencode/opencode.json",
    ".config/opencode/opencode.jsonc",
];

/// What the agent gets of this process's environment, with every LC_*: no keys, no proxies, none
/// of the agents' own variables.
const ENV: [&str; 26] = [
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "SystemRoot",
    "SystemDrive",
    "windir",
    "COMSPEC",
    "PATHEXT",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "TEMP",
    "TMP",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramData",
    "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS",
];
/// Where Hermes runs its commands on Windows.
const GIT_BASH: &str = "HERMES_GIT_BASH_PATH";

type Env = Vec<(OsString, OsString)>;

pub(super) fn user_home() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let home = std::env::var_os(var).filter(|h| !h.is_empty());
    home.map(PathBuf::from)
}

/// 64,000
pub(super) fn thousands(n: u64) -> String {
    let (digits, mut out) = (n.to_string(), String::new());
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// What a run uses of this computer. Tests name their own.
#[doc(hidden)]
pub struct Place {
    /// where the agents are looked for
    pub dirs: Vec<PathBuf>,
    /// use the sandbox where there is one
    pub sandbox: bool,
    /// this program, for its `agent-relay` and `agent-watch`
    pub program: PathBuf,
}

impl Place {
    fn here() -> Place {
        Place {
            dirs: folders(user_home().as_deref()),
            sandbox: true,
            program: super::tree::this_program(),
        }
    }

    fn find(&self, agent: &str) -> Option<PathBuf> {
        let exe = find(agent, &self.dirs)?;
        let script = exe.extension().is_some_and(|e| e != "exe");
        if cfg!(windows) && script && agent == "opencode" {
            // npm's script: run the program itself
            let own = r"node_modules\opencode-ai\bin\opencode.exe";
            return Some(exe.with_file_name(own))
                .filter(|p| p.is_file())
                .or(Some(exe));
        }
        Some(exe)
    }

    fn env(&self, exe: &Path, home: &Path) -> Env {
        let mut env: Env = std::env::vars_os()
            .filter(|(k, _)| {
                let k = k.to_str().unwrap_or_default();
                let same = |n: &&str| match cfg!(windows) {
                    true => n.eq_ignore_ascii_case(k),
                    false => *n == k,
                };
                k.starts_with("LC_") || k == GIT_BASH || ENV.iter().any(same)
            })
            .collect();
        let dirs = exe
            .parent()
            .into_iter()
            .chain(self.dirs.iter().map(|d| &**d));
        // a folder with a : in its name can't be in a PATH
        let dirs = dirs.filter(|d| std::env::join_paths([d]).is_ok());
        let mut set = |k: &str, v: OsString| env.push((k.into(), v));
        set("PATH", std::env::join_paths(dirs).unwrap_or_default());
        for (k, v) in [
            ("TERM", "dumb"),
            ("NO_COLOR", "1"),
            ("PYTHONUTF8", "1"),
            ("PYTHONDONTWRITEBYTECODE", "1"),
        ] {
            set(k, v.into());
        }
        set("HERMES_HOME", home.join("hermes").into());
        for k in ["DATA", "CONFIG", "STATE", "CACHE"] {
            set(&format!("XDG_{k}_HOME"), home.join(k.to_lowercase()).into());
        }
        env
    }
}

// -- finding them ---------------------------------------------------------------------------------

/// The PATH, and where installers put programs that aren't on it.
fn folders(home: Option<&Path>) -> Vec<PathBuf> {
    let mut out = search_dirs();
    for (base, rel) in FOLDERS {
        let base = match base {
            "" => Some(PathBuf::new()),
            "~" => home.map(PathBuf::from),
            var => std::env::var_os(var).map(PathBuf::from),
        };
        let Some(base) = base else {
            continue;
        };
        let Some((before, after)) = rel.split_once("/*/") else {
            out.push(base.join(rel));
            continue;
        };
        // one of each version: the newest first
        let versions = std::fs::read_dir(base.join(before));
        let versions = versions.into_iter().flatten().flatten();
        let mut versions: Vec<PathBuf> = versions.map(|e| e.path().join(after)).collect();
        versions.sort();
        out.extend(versions.into_iter().rev());
    }
    out
}

fn find(program: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    let endings: &[&str] = match cfg!(windows) {
        true => &[".exe", ".bat", ".cmd"],
        false => &[""],
    };
    let named = |d: &PathBuf| {
        endings
            .iter()
            .map(|e| d.join(format!("{program}{e}")))
            .collect()
    };
    let all = dirs.iter().flat_map(|d| -> Vec<PathBuf> { named(d) });
    all.into_iter().find(|p| runs(p))
}

#[cfg(unix)]
fn runs(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    p.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(windows)]
fn runs(p: &Path) -> bool {
    p.is_file()
}

/// A folder only this user can enter, gone when it is dropped.
struct Private(PathBuf, Option<Child>);

impl Private {
    fn new() -> io::Result<Private> {
        // macOS's own is so long that a socket's name in it doesn't fit (Hermes's gateway has one)
        let mut base = std::env::temp_dir();
        if cfg!(target_os = "macos") && base.as_os_str().len() > 40 {
            base = "/tmp".into();
        }
        let dir = base.join(format!("brahma-agent-{}", token_hex(8)));
        crate::auth::make_private_dir(&dir)?;
        Ok(Private(real(&dir)?, None))
    }

    /// Have `agent-watch` see to it that the folder goes and the run's agent ends, also when this
    /// process is killed. What tells it of the agent. (On Windows the job object ends the agent.)
    #[cfg(unix)]
    fn watch(&mut self, program: &Path) -> io::Result<acp::Started> {
        let (child, to) = super::tree::beside(program, Some(&self.0))?;
        self.1 = Some(child);
        Ok(Box::new(move |agent| {
            let _ = (&to).write_all(format!("{agent}\n").as_bytes());
        }))
    }
}

impl Drop for Private {
    fn drop(&mut self) {
        let dir = std::mem::take(&mut self.0);
        let Some(mut watch) = self.1.take() else {
            let _ = std::fs::remove_dir_all(dir);
            return;
        };
        // not waited for: a busy disk took 7 seconds over it after Stop
        let tidy = move || {
            let _ = watch.wait();
            let _ = std::fs::remove_dir_all(dir);
        };
        let _ = std::thread::Builder::new().spawn(tidy);
    }
}

/// What `exe` prints for `args` when it ends well and in time, else in a few words why not. The log
/// gets the same.
fn printed(place: &Place, exe: &Path, args: &[&str], most: Duration) -> Result<String, String> {
    let start = Instant::now();
    let said = print_in(place, exe, args, most);
    if let Err(why) = &said {
        log::warn!(
            "agents: {} {}: {why} (after {:.1} s)",
            exe.display(),
            args.join(" "),
            start.elapsed().as_secs_f32()
        );
    }
    said
}

fn print_in(place: &Place, exe: &Path, args: &[&str], most: Duration) -> Result<String, String> {
    let failed = |e: io::Error| format!("it could not be started: {}", plain(&e));
    let home = Private::new().map_err(failed)?;
    let (out, err) = (home.0.join("out"), home.0.join("err"));
    let mut cmd = Command::new(exe);
    cmd.args(args).current_dir(&home.0).env_clear();
    cmd.envs(place.env(exe, &home.0)).stdin(Stdio::null());
    cmd.stdout(std::fs::File::create(&out).map_err(failed)?)
        .stderr(std::fs::File::create(&err).map_err(failed)?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    let mut child = cmd.spawn().map_err(failed)?;
    let end = Instant::now() + most;
    let status = loop {
        if let Some(s) = child.try_wait().map_err(failed)? {
            break Some(s);
        }
        if Instant::now() > end {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let why = match status {
        Some(s) if s.success() => {
            let said = Some(tail(&out)).filter(|s| !s.trim().is_empty());
            return Ok(said.unwrap_or_else(|| tail(&err)));
        }
        Some(s) => match s.code() {
            Some(code) => format!("it ended with exit code {code}"),
            None => format!("it was ended by the system ({s})"),
        },
        None => format!("it gave no answer in {} seconds", most.as_secs()),
    };
    Err(match last_line(&tail(&err)) {
        l if l.is_empty() => why,
        l => format!("{why}: {l}"),
    })
}

/// The end of a file: a program may print without end.
fn tail(p: &Path) -> String {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut all = Vec::new();
    if let Ok(mut f) = std::fs::File::open(p) {
        let _ = f.seek(SeekFrom::End(-16_384)); // fails, and stays at the start, when it is shorter
        let _ = f.take(16_384).read_to_end(&mut all);
    }
    String::from_utf8_lossy(&all).into_owned()
}

/// The last line that says something, without what looks like a key.
fn last_line(s: &str) -> String {
    static KEY: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:bearer\s+|(?:key|token|secret|password)\s*[=:]\s*)\S+|[\w-]{32,}")
            .expect("a regex")
    });
    let last = s.lines().rfind(|l| l.chars().any(char::is_alphanumeric));
    KEY.replace_all(&clean(last.unwrap_or_default(), 200), "[hidden]")
        .into_owned()
}

/// The version of a program, and why it can't run.
type Version = (Option<String>, Option<String>);

/// Asked once per installed program: starting one takes a second or more. One that didn't start is
/// asked again at the next look, as it may be updating itself.
fn version(place: &Place, agent: &str, name: &str, exe: &Path) -> Version {
    static KNOWN: LazyLock<Mutex<HashMap<(PathBuf, SystemTime), Version>>> =
        LazyLock::new(Mutex::default);
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([0-9]+)\.([0-9]+)(?:\.[0-9]+)?\S*").expect("a regex"));
    // the first start can be slow: macOS checks a new program, and Python compiles it
    const MOST: Duration = Duration::from_secs(60);
    let Ok(when) = exe.metadata().and_then(|m| m.modified()) else {
        return (None, Some(format!("{name} is not installed.")));
    };
    let key = (exe.to_path_buf(), when);
    if let Some(v) = held(&KNOWN).get(&key) {
        return v.clone();
    }
    let broken = |why: &str| {
        let why = why.trim_end_matches('.');
        Some(format!("{name} is installed but does not start: {why}."))
    };
    let args: &[&str] = match agent {
        "hermes" => &["acp", "--version"],
        _ => &["--version"],
    };
    let said = match printed(place, exe, args, MOST) {
        Ok(said) => said,
        Err(why) => return (None, broken(&why)),
    };
    let (v, why) = if let Some(m) = NUMBER.captures(&said) {
        let v = &m[0];
        let part = |i: usize| m[i].parse().unwrap_or(u64::MAX);
        let why = match (agent, (part(1), part(2))) {
            ("opencode", n) if n < (1, 1) => Some(format!(
                "OpenCode {v} is too old to ask before it acts. Update it to 1.1 or later."
            )),
            // docs/agents-outside.md says what was found
            ("opencode", (2.., _)) => Some(format!(
                "Brahma can't run OpenCode {v}: since version 2 it acts without asking when it can't \
                 read a rule it is given. Replace it with OpenCode 1 (npm install -g opencode-ai@1)."
            )),
            ("hermes", n) if n < (0, 19) => Some(format!(
                "Hermes {v} is too old to ask before it acts. Update it to 0.19 or later."
            )),
            _ => None,
        };
        (Some(v.to_string()), why)
    } else if agent == "hermes" && (said.trim() == "unknown" || said.trim().starts_with("git.")) {
        // Newer ones know their number only from their installer's note or a git tag, and Homebrew
        // leaves neither. Those before 0.19 always say it.
        (None, None)
    } else {
        let why = match last_line(&said) {
            l if l.is_empty() => "it printed no version".into(),
            l => format!("it printed no version but \"{l}\""),
        };
        log::warn!("agents: {} {}: {why}", exe.display(), args.join(" "));
        return (None, broken(&why));
    };
    if agent == "hermes" && why.is_none() {
        if let Err(why) = printed(place, exe, &["acp", "--check"], MOST) {
            // it installs its ACP part only on request (the `acp` extra)
            let why = match why.contains("No module named 'acp'") {
                true => Some(
                    "Hermes is installed without the part other apps talk to. \
                     Install hermes-agent[acp]."
                        .into(),
                ),
                false => broken(&why),
            };
            return (v, why);
        }
    }
    held(&KNOWN).insert(key, (v.clone(), why.clone()));
    (v, why)
}

/// Why this model can't drive this agent.
fn why_model(agent: &str, name: &str, model: &Served) -> Option<String> {
    let (m, context) = (&model.name, model.context);
    if model.tools == Some(false) {
        return Some(format!(
            "{m} can't use tools, and {name} works only through tools. Pick another model."
        ));
    }
    (agent == "hermes" && (1..HERMES_CONTEXT).contains(&context)).then(|| {
        format!(
            "Hermes needs a model that remembers at least {} tokens. {m} remembers {}. \
             Pick a model with a longer memory.",
            thousands(HERMES_CONTEXT),
            thousands(context)
        )
    })
}

/// [{id, name, installed, ready, why, version}] of both; with `model` also whether it can drive
/// them.
pub fn agents(_home: &Path, model: Option<&Served>) -> Vec<Value> {
    agents_at(&Place::here(), model)
}

#[doc(hidden)]
pub fn agents_at(place: &Place, model: Option<&Served>) -> Vec<Value> {
    let one = |(id, name): (&str, &str)| {
        let exe = place.find(id);
        let (version, why) = match &exe {
            Some(exe) => version(place, id, name, exe),
            None => (None, Some(format!("{name} is not installed."))),
        };
        let why = why.or_else(|| why_model(id, name, model?));
        json!({"id": id, "name": name, "installed": exe.is_some(), "ready": why.is_none(),
               "why": why, "version": version})
    };
    std::thread::scope(|s| {
        let both = AGENTS.map(|a| s.spawn(move || one(a)));
        both.into_iter().filter_map(|t| t.join().ok()).collect()
    })
}

// -- their settings for one run -------------------------------------------------------------------

/// An agent's command line, what its environment has besides `Place::env`, and the mark that
/// Hermes's questions carry.
struct Setup {
    args: Vec<String>,
    env: Vec<(&'static str, String)>,
    mark: String,
    /// where its own server listens
    port: u16,
}

/// A port for the agent's own server.
fn own_port(door: &Door) -> io::Result<u16> {
    match door.port {
        INSIDE_PORT => Ok(INSIDE_PORT + 1),
        _ => Ok(std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port()),
    }
}

/// The door as an MCP server.
fn mcp(door: &Door) -> (String, Value) {
    let url = format!("http://127.0.0.1:{}/mcp", door.port);
    let auth = format!("Bearer {}", door.key());
    (url, json!({"Authorization": auth}))
}

fn steps(door: &Door) -> u64 {
    match door.has_apps() {
        true => APP_STEPS,
        false => STEPS,
    }
}

fn opencode(home: &Path, door: &Door, model: &Served, boxed: bool) -> io::Result<Setup> {
    // the sandbox has no internet: don't offer the tools
    let web = if boxed { "deny" } else { "ask" };
    // the last rule that matches wins, and "*" sorts first
    let mut permission = json!({
        "*": "ask", "todowrite": "allow", "todoread": "allow", "webfetch": web, "websearch": web,
        "question": "deny", "task": "deny", "skill": "deny", "lsp": "deny", "doom_loop": "deny",
        "read": {"*": "ask", "*.env": "deny", "*.env.*": "deny", "*.env.example": "ask"}});
    let mut servers = json!({});
    if door.has_apps() {
        let (url, headers) = mcp(door);
        permission[format!("{APPS}_*")] = "allow".into();
        servers[APPS] = json!({"type": "remote", "url": url, "headers": headers, "oauth": false,
                               "timeout": APPS_WAIT * 1000});
    }
    let context = match model.context {
        0 => 32_768,
        n => n,
    };
    let url = format!("http://127.0.0.1:{}/v1", door.port);
    let config = json!({
        "model": "brahma/model", "small_model": "brahma/model", "enabled_providers": ["brahma"],
        "autoupdate": false, "share": "disabled", "snapshot": false, "formatter": false,
        "lsp": false, "permission": permission,
        // after a no the model may try another way, or explain
        "experimental": {"continue_loop_on_deny": true},
        "agent": {"build": {"steps": steps(door), "permission": permission}},
        "mcp": servers,
        "provider": {"brahma": {
            "npm": "@ai-sdk/openai-compatible", "name": "Brahma",
            "options": {"baseURL": url, "apiKey": door.key()},
            "models": {"model": {
                "name": model.name, "tool_call": true,
                "limit": {"context": context, "output": (context / 4).min(8192)}}}}}});
    let port = own_port(door)?;
    let on = || "1".to_string();
    Ok(Setup {
        args: [
            "acp",
            "--hostname",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ]
        .map(String::from)
        .to_vec(),
        env: vec![
            ("OPENCODE_CONFIG_CONTENT", config.to_string()),
            ("OPENCODE_PERMISSION", permission.to_string()),
            // the folder's own settings could allow everything
            ("OPENCODE_DISABLE_PROJECT_CONFIG", on()),
            // no plugins: they run code before anything is asked
            ("OPENCODE_PURE", on()),
            // where it looks for ~/.opencode
            ("OPENCODE_TEST_HOME", home.to_string_lossy().into()),
            ("OPENCODE_DISABLE_CLAUDE_CODE", on()),
            ("OPENCODE_DISABLE_AUTOUPDATE", on()),
            ("OPENCODE_DISABLE_MODELS_FETCH", on()),
            ("OPENCODE_DISABLE_LSP_DOWNLOAD", on()),
            ("OPENCODE_SERVER_PASSWORD", token_hex(16)),
        ],
        mark: String::new(),
        port,
    })
}

/// Hermes by itself asks only about commands it finds dangerous. This plugin, in the run's own
/// HERMES_HOME, makes it ask about each tool through the same ACP question. Hermes asks about
/// write_file and patch itself, with a diff.
const PLUGIN: &str = include_str!("hermes_plugin.py");

fn hermes(home: &Path, door: &Door, model: &Served) -> io::Result<Setup> {
    let own = home.join("hermes");
    let plugin = own.join("plugins").join("brahma-ask");
    let mark = format!("brahma-{} ", token_hex(8));
    let ready = home.join("asks");
    let port = own_port(door)?;
    // a JSON text or list is a Python one too
    let code = PLUGIN
        .replace("\"@MARK@\"", &json!(mark).to_string())
        .replace("\"@READY@\"", &json!(ready.to_string_lossy()).to_string())
        .replace("\"@PORT@\"", &port.to_string())
        .replace("\"@APPS@\"", &json!(APP_TOOLS).to_string());
    let context = match model.context {
        0 => HERMES_CONTEXT,
        n => n,
    };
    let url = format!("http://127.0.0.1:{}/v1", door.port);
    let mut config = json!({
        "model": {"provider": "custom", "base_url": url, "api_key": door.key(),
                  "default": model.name, "context_length": context},
        "approvals": {"mode": "manual", "timeout": 86400},
        // its app tools as they are, not behind a search tool; and no request for a title
        "tools": {"tool_search": {"enabled": "off"}},
        "auxiliary": {"title_generation": {"enabled": false}}, "plugins": {"enabled": ["brahma-ask"]},
        "agent": {"max_turns": steps(door), "gateway_timeout": 0},
        // the steps already show an edit that was refused
        "display": {"file_mutation_verifier": false}, "security": {"tirith_enabled": false},
        "memory": {"memory_enabled": false, "user_profile_enabled": false}});
    if door.has_apps() {
        let (url, headers) = mcp(door);
        let server = json!({"url": url, "headers": headers, "timeout": APPS_WAIT});
        config["mcp_servers"] = json!({APPS: server});
    }
    let about = "name: brahma-ask\nversion: \"1\"\ndescription: Ask Brahma\n";
    // JSON is YAML
    write_private(&own.join("config.yaml"), config.to_string().as_bytes())?;
    write_private(&plugin.join("plugin.yaml"), about.as_bytes())?;
    write_private(&plugin.join("__init__.py"), code.as_bytes())?;
    Ok(Setup {
        args: vec!["acp".into()],
        env: vec![("HERMES_INFERENCE_PROVIDER", "custom".into())],
        mark,
        port,
    })
}

/// The plugin's questions carry the real tool and its input after the run's mark.
fn translate(call: &Args, mark: &str) -> Option<Args> {
    let said = call.get("rawInput")?["description"].as_str()?;
    let said = said.strip_prefix(mark).filter(|_| !mark.is_empty())?;
    let mut call = call.clone();
    let mut set = |k: &str, v: Value| call.insert(k.into(), v);
    set("content", json!([]));
    let got = acp::parse_json(said.as_bytes()).unwrap_or_default();
    let kind = match got["tool"].as_str() {
        Some("terminal" | "process") => "execute",
        Some("read_file") => "read",
        Some("search_files") => "search",
        _ => "other",
    };
    set("kind", kind.into());
    if kind == "other" || !got["arguments"].is_object() {
        // asked about every time, as something unknown
        set("kind", "other".into());
        set("rawInput", json!({}));
        set("title", "Use a tool".into());
    } else {
        set("rawInput", got["arguments"].clone());
        set("name", got["tool"].clone());
        set("title", got["tool"].clone());
    }
    Some(call)
}

// -- a run ----------------------------------------------------------------------------------------

/// One job for one of them.
pub struct Job<'a> {
    pub home: &'a Path,
    /// "hermes" or "opencode"
    pub agent: &'a str,
    pub prompt: &'a str,
    /// the chat before it: [{role, content}]
    pub history: &'a [Value],
    pub folder: Option<&'a Path>,
    pub model: Served,
    /// where Computer use is on
    pub apps: Option<Arc<Hands>>,
    /// a folder for the originals of what it changes, for `put_back`; the caller deletes it when it
    /// forgets the run
    pub keep: &'a Path,
}

/// What came of it. What went wrong went out as an error event.
#[derive(Debug, Default)]
pub struct Outcome {
    pub text: String,
    /// real paths of the files and links it created, changed or deleted
    pub changed: Vec<PathBuf>,
    /// {dir, items: [{path, was, ...}]} for `put_back`; dir is null when nothing was kept. The
    /// originals in it are the caller's to delete when it forgets the run
    pub undo: Value,
}

fn with_history(prompt: &str, history: &[Value]) -> String {
    let turn = |m: &Value| {
        let who = match m["role"].as_str()? {
            "user" => "User",
            "assistant" => "Assistant",
            _ => return None,
        };
        let said = m["content"].as_str().filter(|s| !s.trim().is_empty())?;
        Some(format!("{who}: {said}"))
    };
    let turns: Vec<String> = history.iter().filter_map(turn).collect();
    if turns.is_empty() {
        return prompt.into();
    }
    let mut said = turns.join("\n\n");
    if let Some((from, _)) = said
        .char_indices()
        .rev()
        .nth(HISTORY - 1)
        .filter(|c| c.0 > 0)
    {
        said = format!("[earlier messages left out]\n{}", &said[from..]);
    }
    format!("The chat so far, for context:\n\n{said}\n\nThe task now:\n\n{prompt}")
}

/// The real path of the folder it works in.
fn folder(
    folder: Option<&Path>,
    name: &str,
    home: &Path,
    user: Option<&Path>,
) -> Result<PathBuf, Halt> {
    let root = folder.map(|f| f.to_str().map_or_else(|| f.into(), acp::expand));
    let root = root.filter(|f| f.is_absolute() && f.is_dir());
    let Some(root) = root.and_then(|f| real(&f).ok()) else {
        return Halt::fail(format!("Pick a folder for {name} to work in."));
    };
    let user = user.map(realpath);
    let keys = user.iter().flat_map(|u| HIDDEN.iter().map(|h| u.join(h)));
    let private = |p: PathBuf| root.starts_with(&p) || p.starts_with(&root);
    if user.as_ref().is_some_and(|u| u.starts_with(&root))
        || keys.chain([realpath(home)]).any(private)
    {
        return Halt::fail(format!(
            "{name} can't work in {}: it holds private files such as keys. Pick a project folder.",
            root.display()
        ));
    }
    Ok(root)
}

/// The agents' own settings and keys on this computer.
fn theirs() -> Vec<PathBuf> {
    let user = user_home();
    let all = user.iter().flat_map(|u| THEIRS.map(|t| u.join(t)));
    all.map(|p| realpath(&p)).collect()
}

/// `argv` as it runs in the sandbox, with the run's own folder and two ports: the door's, and that
/// of the agent's own server.
fn wrap(
    sb: &Sandbox,
    argv: Vec<String>,
    root: &Path,
    home: &Path,
    ports: [u16; 2],
    program: &Path,
    mut secret: Vec<PathBuf>,
) -> Result<Vec<String>, String> {
    let name = |p: &Path| match p.to_str() {
        Some(p) if !p.contains(['"', '\\']) => Ok(p.to_string()),
        _ => Err(format!("{}: a sandbox can't name this path", p.display())),
    };
    let there = |p: &Path| p.symlink_metadata().is_ok();
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path: Vec<PathBuf> = std::env::split_paths(&path).collect();
    let is_repository = root.ancestors().any(|d| there(&d.join(".git")));
    // else no git: macOS would offer to install it
    let readonly = match is_repository && find("git", &path).is_some() {
        true => sandbox::readonly_paths(root),
        false => {
            let all = READONLY.iter().map(|n| root.join(n));
            all.filter(|p| there(p)).collect()
        }
    };
    secret.extend(theirs().into_iter().filter(|p| p.is_file()));
    if sb.kind == Some(Kind::SandboxExec) {
        let mut cmd = sb.wrap(argv, root, &readonly, &secret)?;
        // the last rule that matches wins
        let mut more = String::from("(deny network* (remote unix-socket))\n");
        for p in ports {
            more += &format!("(allow network-outbound (remote ip \"localhost:{p}\"))\n");
        }
        let own = ports[1];
        more += &format!("(allow network-bind network-inbound (local ip \"localhost:{own}\"))\n");
        let home = name(&realpath(home))?;
        // Hermes's gateway also has a socket there
        more += &format!("(allow file-read* file-write* network* (subpath \"{home}\"))\n");
        cmd[2] += &more;
        return Ok(cmd);
    }
    let exe = PathBuf::from(&argv[0]);
    let sock = home.join("model");
    let relay = ["agent-relay", &name(&sock)?, &ports[0].to_string(), "--"];
    let relay = [RELAY].iter().chain(&relay).map(|s| s.to_string());
    let mut a = sb.wrap(relay.chain(argv).collect(), root, &readonly, &secret)?;
    // what the agent needs from /tmp or /run comes back read-only, before the project is bound over it
    let mut need = Vec::new();
    for p in [Some(exe.as_path()), exe.parent()]
        .into_iter()
        .flatten()
        .map(realpath)
    {
        for top in ["/tmp", "/run"] {
            if let Some(first) = p.strip_prefix(top).ok().and_then(|r| r.iter().next()) {
                let part = name(&Path::new(top).join(first))?;
                if !need.contains(&part) {
                    need.extend(["--ro-bind".into(), part.clone(), part]);
                }
            }
        }
    }
    let at = |a: &[String], what: &str| a.iter().position(|x| x == what);
    let run = at(&a, "/run").ok_or("the sandbox has no /run")? + 1;
    a.splice(run..run, need);
    // this program may be in a folder that is hidden, such as ~/.brahma: it gets a place of its own
    let last = at(&a, "--unshare-net").ok_or("the sandbox has a network")?;
    let (home, program) = (name(home)?, name(&realpath(program))?);
    let more = ["--bind", &home, &home, "--ro-bind", &program, RELAY].map(String::from);
    a.splice(last..last, more);
    Ok(a)
}

/// Decides what the agent may do: refuses what no yes allows, asks the owner about the rest, and
/// has the originals kept before the yes reaches the agent.
struct Guard {
    name: &'static str,
    root: PathBuf,
    boxed: bool,
    hermes: bool,
    owner: Arc<dyn Owner>,
    files: Arc<Mutex<Files>>,
    /// OpenCode asks twice about one read outside the folder: (call, kind, target)
    said_yes: Mutex<HashSet<(String, &'static str, String)>>,
    /// commands just allowed, which Hermes may ask about again
    done: Mutex<HashSet<String>>,
}

impl Guard {
    fn permit(&self, call: &Args) -> Result<(), String> {
        let (name, root) = (self.name, self.root.as_path());
        let mut kind = acp::kind_of(call);
        let paths = acp::paths_of(call, root);
        let title = format!("{name}: {}", acp::title_of(call, kind, root));
        let cmd = acp::command_of(call);
        if !cmd.is_empty() && held(&self.done).remove(cmd) {
            return Ok(());
        }
        let theirs = theirs();
        for p in &paths {
            let shown = || clean(&short(p, root), 500);
            if is_secret(&super::shown(p, root)) || theirs.iter().any(|t| p.starts_with(t)) {
                return Err(format!(
                    "{} holds keys or passwords, so no agent may open it.",
                    shown()
                ));
            }
            if [WRITE_FILES, DELETE].contains(&kind) && cmd.is_empty() {
                let Ok(rel) = p.strip_prefix(root) else {
                    return Err(format!(
                        "{name} may change files only in {}.",
                        root.display()
                    ));
                };
                let first = rel.iter().next().unwrap_or_default();
                if READONLY.iter().any(|r| first.eq_ignore_ascii_case(r)) {
                    return Err(format!(
                        "{} sets rules for other tools, so only you may change it.",
                        shown()
                    ));
                }
            }
        }
        let searches = text(call, "kind") == Some("search");
        if paths.is_empty() && (kind == WRITE_FILES || kind == READ_FILES && !searches) {
            kind = OTHER; // it doesn't say which file
        }
        let raw = call.get("rawInput").filter(|r| r.is_object());
        let unknown = [OTHER, "send", "spend"].contains(&kind);
        let mut detail = if !cmd.is_empty() {
            clean_lines(cmd, MAX_DETAIL)
        } else if unknown {
            clean_lines(&raw.unwrap_or(&json!({})).to_string(), MAX_DETAIL)
        } else {
            let some = paths.iter().take(50).map(|p| clean(&short(p, root), 300));
            some.collect::<Vec<_>>().join("\n")
        };
        if !self.boxed && !cmd.is_empty() {
            detail += &format!("\n\n{NO_SANDBOX}");
        }
        let lossy = |p: &Path| p.to_string_lossy().into_owned();
        let here = || vec![lossy(root)];
        let targets = match kind {
            READ_FILES | WRITE_FILES => {
                let mut all = Vec::new();
                for p in &paths {
                    let at = match (p.starts_with(root), p.is_dir()) {
                        (true, _) => root,
                        (_, true) => p,
                        _ => p.parent().unwrap_or(p),
                    };
                    if !all.contains(&lossy(at)) {
                        all.push(lossy(at));
                    }
                }
                match all.is_empty() {
                    true => here(),
                    false => all,
                }
            }
            RUN_COMMANDS => here(),
            DELETE if !cmd.is_empty() || paths.is_empty() => here(),
            DELETE => vec![paths
                .iter()
                .map(|p| lossy(p))
                .collect::<Vec<_>>()
                .join(", ")],
            LOOK_UP => {
                let said = |k: &str| raw?.get(k)?.as_str().filter(|s| !s.is_empty());
                let at = said("url").or_else(|| said("query"));
                vec![clean(at.unwrap_or("the web"), 500)]
            }
            _ => match clean(text(call, "name").unwrap_or_default(), 80) {
                n if n.is_empty() => vec![name.into()],
                n => vec![n],
            },
        };
        let id = text(call, "toolCallId").unwrap_or_default();
        for target in targets {
            let once = (id.to_string(), kind, target.clone());
            if held(&self.said_yes).contains(&once) {
                continue;
            }
            let per_folder = super::permit::PER_FOLDER.contains(&kind);
            let said = self.owner.ask(Question {
                kind,
                title: &title,
                target: Some(&target),
                detail: &detail,
                scope: per_folder.then_some(Path::new(&target)),
                site: None,
            });
            match said {
                Ok(Choice::Once | Choice::Always) => held(&self.said_yes).insert(once),
                Ok(Choice::No) => return Err("You said no.".into()),
                Err(Halt::Stopped) => return Err("Stopped.".into()),
                Err(Halt::Fail(why)) => return Err(why),
            };
        }
        let mut files = held(&self.files);
        let kept = if !cmd.is_empty() || unknown {
            files.keep_all()
        } else if [WRITE_FILES, DELETE].contains(&kind) {
            files.keep(&paths)
        } else {
            Ok(())
        };
        kept.map_err(|e| format!("Brahma could not keep the originals: {}", plain(&e)))?;
        if self.hermes && !cmd.is_empty() && text(call, "name") == Some("terminal") {
            held(&self.done).insert(cmd.into());
        }
        Ok(())
    }
}

/// Hand the job to the agent and wait for it.
pub fn run(job: Job, owner: Arc<dyn Owner>, stop: Stop) -> Outcome {
    run_at(&Place::here(), job, owner, stop)
}

#[doc(hidden)]
pub fn run_at(place: &Place, job: Job, owner: Arc<dyn Owner>, stop: Stop) -> Outcome {
    let mut out = Outcome::default();
    let error = |m: String| owner.emit(json!({"type": "error", "message": m}));
    let mut items = Vec::new();
    match Ready::new(place, &job, &owner, &stop) {
        Err(Halt::Stopped) => {}
        Err(Halt::Fail(why)) => error(why),
        Ok(mut r) => {
            let prompt = with_history(job.prompt, job.history);
            if let Err(Halt::Fail(why)) = r.client.run(&r.argv, &r.env, &prompt) {
                error(why);
            }
            drop(r.door);
            drop(r.home);
            out.text = std::mem::take(&mut r.client.text);
            let made = sandbox::remove_created(&r.root, &r.missing, |p| {
                let is_dir = p.symlink_metadata().is_ok_and(|m| m.is_dir());
                let _ = match is_dir {
                    true => std::fs::remove_dir_all(p),
                    false => std::fs::remove_file(p),
                };
            });
            match made {
                Err(sandbox::Unremovable(why)) => error(why),
                Ok(made) if !made.is_empty() => error(format!(
                    "{} made {}, which sets rules for other tools. Brahma removed it.",
                    r.client.name,
                    made.join(", ")
                )),
                Ok(_) => {}
            }
            items = held(&r.files).changed();
        }
    }
    if items.is_empty() {
        let _ = std::fs::remove_dir_all(job.keep);
    }
    out.changes(items);
    out
}

/// What a run changed whose node ended before it did, of the files whose originals are in `keep`.
pub(super) fn cut_short(keep: &Path) -> Outcome {
    let mut out = Outcome::default();
    out.changes(super::undo::cut_short(keep));
    out
}

impl Outcome {
    fn changes(&mut self, items: Vec<Value>) {
        let is_dir = |p: &Path| p.symlink_metadata().is_ok_and(|m| m.is_dir());
        for i in &items {
            let p = PathBuf::from(i["path"].as_str().unwrap_or_default());
            if i["was"] != "dir" && !(i["was"] == "missing" && is_dir(&p)) {
                self.changed.push(p);
            }
        }
        self.undo = json!({ "items": items });
    }
}

/// A run that can begin. Were it to panic, its parts end in this order: the agent, its way to the
/// model, and then the folder that both use.
struct Ready {
    client: Client,
    door: Door,
    home: Private,
    root: PathBuf,
    /// of the sandbox's read-only names, those that aren't there
    missing: Vec<&'static str>,
    files: Arc<Mutex<Files>>,
    argv: Vec<String>,
    env: Env,
}

impl Ready {
    fn new(place: &Place, job: &Job, owner: &Arc<dyn Owner>, stop: &Stop) -> Result<Ready, Halt> {
        let known = AGENTS.into_iter().find(|a| a.0 == job.agent);
        let Some((agent, name)) = known else {
            return Halt::fail("There is no such agent.");
        };
        let failed =
            |e: io::Error| Halt::Fail(format!("{name} could not be started: {}", plain(&e)));
        let root = folder(job.folder, name, job.home, user_home().as_deref())?;
        let Some(exe) = place.find(agent) else {
            return Halt::fail(format!("{name} is not installed."));
        };
        if let (_, Some(why)) = version(place, agent, name, &exe) {
            return Err(Halt::Fail(why));
        }
        let mut model = job.model.clone();
        door::look(&mut model);
        if let Some(why) = why_model(agent, name, &model) {
            return Err(Halt::Fail(why));
        }
        crate::auth::make_private_dir(job.keep).map_err(failed)?;
        let mut files = Files::new(&root, job.keep)?;
        let secrets = std::mem::take(&mut files.secrets);
        let files = Arc::new(Mutex::new(files));
        let sb = match place.sandbox {
            true => Sandbox::detect(&realpath(job.home)),
            false => Sandbox::default(),
        };
        let (boxed, bwrap) = (sb.kind.is_some(), sb.kind == Some(Kind::Bwrap));
        let home = Private::new().map_err(failed)?;
        let sock = bwrap.then(|| home.0.join("model"));
        let apps = job.apps.clone().map(|a| a as Arc<dyn Apps>);
        let has_apps = apps.is_some();
        let door = Door::open(model.clone(), sock, apps).map_err(failed)?;
        let hermes_runs = agent == "hermes";
        let setup = match hermes_runs {
            true => hermes(&home.0, &door, &model),
            false => opencode(&home.0, &door, &model, boxed),
        };
        let setup = setup.map_err(failed)?;
        let mut env = place.env(&exe, &home.0);
        env.extend(setup.env.into_iter().map(|(k, v)| (k.into(), v.into())));
        if bwrap {
            env.push(("TMPDIR".into(), "/tmp".into()));
        }
        let not_text = || Halt::Fail(format!("{}: a path must be text", exe.display()));
        let mut argv = vec![exe.to_str().ok_or_else(not_text)?.to_string()];
        argv.extend(setup.args);
        if boxed {
            argv = wrap(
                &sb,
                argv,
                &root,
                &home.0,
                [door.port, setup.port],
                &place.program,
                secrets,
            )
            .map_err(|e| Halt::Fail(format!("{name} could not be started: {e}")))?;
        }
        let there = |n: &&str| root.join(n).symlink_metadata().is_ok();
        let missing = READONLY.into_iter().filter(|n| !there(n)).collect();
        let guard = Guard {
            name,
            root: root.clone(),
            boxed,
            hermes: hermes_runs,
            owner: owner.clone(),
            files: files.clone(),
            said_yes: Mutex::default(),
            done: Mutex::default(),
        };
        let permit = Arc::new(move |call: &Args| guard.permit(call));
        let mut client = Client::new(name, &root, owner.clone(), permit, stop.clone());
        client.own_namespace = bwrap;
        client.busy = Box::new(door.busy());
        #[cfg(unix)]
        let mut home = home;
        #[cfg(unix)]
        match home.watch(&place.program) {
            Ok(told) => client.started = told,
            Err(e) => log::warn!("agents: nothing watches over {name}: {e}"),
        }
        client.asks_first = !hermes_runs;
        client.translate = translate;
        client.mark = setup.mark;
        if has_apps {
            client.shown_by_us = &APP_TOOLS;
        }
        if hermes_runs {
            let asks = home.0.join("asks");
            client.ready = Box::new(move || match asks.exists() {
                true => Ok(()),
                false => Halt::fail(
                    "This version of Hermes can't be made to ask Brahma first, so Brahma won't \
                     run it.",
                ),
            });
        }
        Ok(Ready {
            root,
            missing,
            files,
            home,
            door,
            client,
            argv,
            env,
        })
    }
}

/// `brahma-expertd agent-watch [FOLDER]` (tree.rs `watch`).
#[cfg(unix)]
pub fn watch(args: &[String]) -> i32 {
    if args.len() > 1 {
        eprintln!("usage: brahma-expertd agent-watch [FOLDER]");
        return 2;
    }
    super::tree::watch(args.first().map(Path::new))
}

#[cfg(test)]
#[path = "outside_tests.rs"]
mod tests;
