// SPDX-License-Identifier: AGPL-3.0-only
//! The tools the chat's model may call (docs/agents.md): reading a web page, the files of the
//! folder the owner chose, a command in the sandbox, the installed connectors' tools, and the
//! computer's other apps (hands.rs).
//!
//! `Toolbox::plan` turns a call into what it would do (kind, target, a title in plain words, the
//! diff) without doing it. The loop asks permit.rs and the owner about that, and only then calls
//! `Toolbox::run`.
//!
//! The model running on a laptop is small, so it sees at most SHOWN tools. With more to choose
//! from, one of them is `find_tools`. A connector is started only when the owner's message names
//! it or a search points to it.

use super::hands::{Hands, Planned};
use super::{cut, permit, readpage, Args, Halt, Miss, Stop, Tool};
use crate::chatapi::pyjson;
use crate::code::paths::{is_secret, real, resolve, Inside};
use crate::code::policy::{NEVER_RUN, NEVER_WRITE};
use crate::code::sandbox::{Kept, Sandbox, HIDDEN, TOO_LARGE};
use crate::code::tools::{lines_of, Fail, Workspace, LIST_MAX, SEARCH_MAX, WRITE_MAX};
use crate::connectors::catalog::Search;
use crate::connectors::files::{is_document, is_extracted, is_here, read_text, reader};
use crate::connectors::{self, Connectors, Res};
use brahma_media::extract::Extractor;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::future::Future;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, LazyLock};
use std::time::{Duration, Instant};

/// Characters of one tool result sent to the model.
pub const RESULT_CHARS: usize = 12_000;
const SHOWN: usize = 8;
const DESCRIPTION_CHARS: usize = 200;
/// A connector tool with a larger schema is not offered.
const SCHEMA_CHARS: usize = 4_000;
const DIFF_CHARS: usize = 20_000;
const DIFF_FROM: usize = 400_000;
/// How to use the apps' tools, for a model that sees them.
pub const APPS: &str = "To work with an app on this computer: list_apps or open_app, then look_at_app, then press or type_text with a ref from that look. Look again to see what changed. Passwords, and anything the app says only the user may do, are the user's: ask them to do it and say when they are done.";
const COMMAND: Duration = Duration::from_secs(600);
/// When there is no tool for something. The app then offers the user to look it up (chat.html `ofOffer`).
const NO_OTHER_WAY: &str =
    "Don't look for another way, and don't run commands to find one. Tell the \
     user in one short sentence what you can't look up or do.";
/// A search for what to keep from a command that took this long is not done again in the same reply.
const SLOW_SEARCH: Duration = Duration::from_secs(1);
const SEARCH: Duration = Duration::from_secs(20);
const SEARCH_FILE: u64 = 2 << 20;
/// To wait for a connector before the first reply (it goes on starting), and in a search.
const PICK: Duration = Duration::from_secs(8);
const FIND: Duration = Duration::from_secs(120);
/// Started for one message or one search.
const CONNECTORS_AT_ONCE: usize = 2;
const SKIP_DIRS: [&str; 4] = ["node_modules", "__pycache__", ".venv", "venv"];
/// Connectors whose work the tools below do, with the folder and address checks: a "read-only"
/// file or web tool of theirs would read any drive, a secret file or an address on this network
/// without asking.
const REPLACED: [&str; 4] = ["filesystem", "disk", "network-share", "fetch"];

fn tool(name: &str, about: &str, args: &[&str], required: &[&str]) -> Tool {
    let kind = |k: &str| match k {
        "start" | "end" => json!({"type": "integer"}),
        _ => json!({"type": "string"}),
    };
    let props: Args = args.iter().map(|k| (k.to_string(), kind(k))).collect();
    Tool {
        name: name.into(),
        description: about.into(),
        input_schema: json!({"type": "object", "properties": props, "required": required}),
    }
}

/// read_page is the one that needs no folder. The last ones are left out first for want of room.
static BUILTIN: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    vec![
        tool(
            "read_page",
            "Read a web page. url starts with https://",
            &["url"],
            &["url"],
        ),
        tool("list_files", "List what is in a folder.", &["path"], &[]),
        tool(
            "read_file",
            "Read a text, PDF, Word, Excel or PowerPoint file, or measure a 3D model (STL, OBJ, 3MF); start and end pick lines.",
            &["path", "start", "end"],
            &["path"],
        ),
        tool(
            "search_files",
            "Find text in the files and file names of a folder.",
            &["text", "path"],
            &["text"],
        ),
        tool(
            "write_file",
            "Write a whole file, new or existing.",
            &["path", "content"],
            &["path", "content"],
        ),
        tool(
            "edit_file",
            "Replace old with new in a file. old must match exactly once.",
            &["path", "old", "new"],
            &["path", "old", "new"],
        ),
        tool(
            "run_command",
            "Run a shell command in the folder, without network.",
            &["command"],
            &["command"],
        ),
        tool("delete_file", "Delete a file.", &["path"], &["path"]),
    ]
});

fn find_tools() -> Tool {
    tool(
        "find_tools",
        "Find more tools by what they do.",
        &["query"],
        &["query"],
    )
}

// -- the folder -----------------------------------------------------------------------------------

fn user_home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// The real path of a folder the owner chose, or why it can't be used. Not one that holds this
/// app's own files (its permissions among them) or sign-in keys: the home folder, a parent of it,
/// ~/.brahma, ~/.ssh and the like.
pub fn check_folder(home: &Path, path: &str) -> Result<PathBuf, String> {
    let user = user_home().ok_or("this account has no home folder")?;
    let path = match path.strip_prefix('~') {
        Some("") => user.clone(),
        Some(rest) if rest.starts_with(['/', std::path::MAIN_SEPARATOR]) => {
            user.join(rest.trim_start_matches(['/', std::path::MAIN_SEPARATOR]))
        }
        _ => PathBuf::from(path),
    };
    if !path.is_absolute() {
        return Err("choose a folder by its full path".into());
    }
    let full = real(&path).ok().filter(|p| p.is_dir());
    let full = full.ok_or("that folder is not there any more; choose another")?;
    let hidden = HIDDEN.iter().map(|h| user.join(h));
    let mut private = hidden.chain([home.to_path_buf()]);
    if permit::beneath(&user, &full)
        || private.any(|p| permit::beneath(&p, &full) || permit::beneath(&full, &p))
    {
        return Err(
            "that folder holds private files such as sign-in keys; choose a folder inside it"
                .into(),
        );
    }
    if is_secret(&format!("{}/x", full.to_string_lossy().replace('\\', "/"))) {
        return Err("that folder holds private files; choose another".into());
    }
    Ok(full)
}

/// What a call would do. `Toolbox::run` does it.
#[derive(Debug, Default)]
pub struct Plan {
    pub tool: String,
    /// "Edit notes.txt"
    pub title: String,
    /// permit.rs's
    pub kind: String,
    /// what the owner sees: a file, an address, a command, a connector
    pub target: Option<String>,
    /// what a grant is checked against: a real path
    pub scope: Option<PathBuf>,
    /// the website of the page it reads, when that can be allowed for good (permit.rs)
    pub site: Option<String>,
    /// the service on the internet that the arguments go to
    pub sends_to: Option<String>,
    /// for the question: the diff, the whole command, the arguments
    pub detail: String,
    pub diff: Option<String>,
    /// the real path a write or a delete changes (kept for undo first)
    pub touches: Option<PathBuf>,
    pub act: Act,
}

/// What `Toolbox::run` does for a plan; tools.rs's own.
#[derive(Debug, Default)]
pub enum Act {
    #[default]
    None,
    Find(String),
    /// an address, and whether to stay on its website when it leads to another one
    Page(String, bool),
    Connector {
        id: String,
        tool: String,
        args: Args,
        reads: bool,
    },
    App(Planned),
    Command(String),
    List(Inside),
    Read(Inside, Args),
    Search(Inside, String),
    Change(Inside, Change),
}

#[derive(Debug)]
pub enum Change {
    Edit { old: String, new: String },
    Rewrite(String),
    Create(String),
    Delete,
}

type Out = Result<String, Miss>;

/// The diff a change would make, for the owner's yes.
fn diff_of(at: &Inside, change: &Change) -> String {
    let size = at.full.metadata().map_or(0, |m| m.len() as usize);
    let more = match change {
        Change::Rewrite(c) | Change::Create(c) => c.len(),
        Change::Edit { .. } | Change::Delete => 0,
    };
    if size + more > DIFF_FROM {
        return "[too large to show]".into();
    }
    let before = match change {
        Change::Create(_) => String::new(),
        _ => match std::fs::read_to_string(&at.full) {
            Ok(t) => t,
            Err(_) => return String::new(),
        },
    };
    let after = match change {
        Change::Edit { old, new } => before.replacen(old, new, 1),
        Change::Rewrite(c) | Change::Create(c) => c.clone(),
        Change::Delete => String::new(),
    };
    crate::code::tools::diff(&at.rel, &before, &after)
}

fn say<T>(why: impl Into<String>) -> Result<T, Miss> {
    Err(Miss::Say(why.into()))
}

fn said(e: Fail) -> Miss {
    let (Fail::Say(e) | Fail::Stop(e)) = e;
    Miss::Say(e)
}

fn io(e: std::io::Error) -> Miss {
    Miss::Say(e.to_string())
}

/// An argument as text; a number the model wrote without quotes too.
fn arg(args: &Args, k: &str) -> Out {
    match args.get(k) {
        None | Some(Value::Null) => say(format!("{k} is needed")),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(v) => Ok(v.to_string()),
    }
}

/// `path` as the folder's own: a model that was told the folder's name may start with it. A
/// folder of that name inside counts first.
fn without_own_name<'a>(folder: &Path, path: &'a str) -> &'a str {
    let path = path.trim();
    let Some(name) = folder.file_name().and_then(|n| n.to_str()) else {
        return path;
    };
    let sep = |c| c == '/' || (cfg!(windows) && c == '\\');
    let bare = path.strip_prefix("./").unwrap_or(path);
    match bare.strip_prefix(name) {
        Some(_) if folder.join(name).symlink_metadata().is_ok() => path,
        Some("") => ".",
        Some(rest) if rest.starts_with(sep) => match rest.trim_start_matches(sep) {
            "" => ".",
            rest => rest,
        },
        _ => path,
    }
}

/// On one line, cut to `n` characters.
fn short(text: &str, n: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let line = words.join(" ");
    match line.chars().count() <= n {
        true => line,
        false => format!("{}…", cut(&line, n - 1)),
    }
}

/// The names in a folder.
fn list(at: &Inside) -> Out {
    let rel = &at.rel;
    if !at.full.exists() {
        return say(format!("{rel}: no such file or folder"));
    }
    if !at.full.is_dir() {
        return say(format!("{rel} is a file: use read_file"));
    }
    let mut rows = Vec::new();
    for e in std::fs::read_dir(&at.full).map_err(io)? {
        let e = e.map_err(io)?;
        let name = e.file_name().to_string_lossy().into_owned();
        if !is_secret(&within(rel, &name)) {
            let end = if e.path().is_dir() { "/" } else { "" };
            rows.push(name + end);
        }
    }
    if rows.is_empty() {
        return Ok("(empty)".into());
    }
    rows.sort_unstable();
    let more = rows.len().saturating_sub(LIST_MAX);
    rows.truncate(LIST_MAX);
    if more > 0 {
        rows.push(format!("[{more} more]"));
    }
    Ok(rows.join("\n"))
}

fn within(rel: &str, name: &str) -> String {
    match rel {
        "" => name.into(),
        _ => format!("{rel}/{name}"),
    }
}

/// The lines and the file names with `text` in them. Plain text, not a pattern. Links are not
/// followed. PDF and Office files are opened last, because they take longest.
fn search(at: &Inside, text: &str, docs: &Arc<Extractor>, stop: &Stop) -> Out {
    const MORE: &str = "[stopped here: search a smaller folder or a longer text]";
    let (want, end) = (text.to_lowercase(), Instant::now() + SEARCH);
    if want.trim().is_empty() {
        return say("text to find is needed");
    }
    if !at.full.exists() {
        return say(format!("{}: no such file or folder", at.rel));
    }
    let mut rows: Vec<String> = Vec::new();
    let (mut later, mut unread) = (Vec::new(), 0);
    let mut left = vec![(at.full.clone(), at.rel.clone())];
    if at.full.is_file() && !is_secret(&at.rel) {
        left.clear();
        if is_document(&at.full) {
            later.push((at.full.clone(), at.rel.clone()));
        } else if let Some(data) = searched(&at.full) {
            matches(&mut rows, &at.rel, &String::from_utf8_lossy(&data), &want);
        }
    }
    while let Some((dir, rel)) = left.pop() {
        let (mut dirs, mut files) = (Vec::new(), Vec::new());
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let (Ok(kind), Ok(name)) = (e.file_type(), e.file_name().into_string()) else {
                continue;
            };
            if kind.is_dir() && !SKIP_DIRS.contains(&name.as_str()) {
                dirs.push(name);
            } else if kind.is_file() {
                files.push(name);
            }
        }
        files.sort_unstable();
        for name in files {
            stop.check()?;
            if rows.len() >= SEARCH_MAX || Instant::now() > end {
                rows.push(MORE.into());
                return Ok(rows.join("\n"));
            }
            let (path, rel) = (dir.join(&name), within(&rel, &name));
            if is_secret(&rel) {
                continue;
            }
            if name.to_lowercase().contains(&want) {
                rows.push(rel.clone());
            }
            if is_document(&path) {
                later.push((path, rel));
            } else if let Some(data) = searched(&path) {
                matches(&mut rows, &rel, &String::from_utf8_lossy(&data), &want);
            }
        }
        dirs.sort_unstable_by(|a, b| b.cmp(a)); // the last is looked in first
        let dirs = dirs.into_iter().map(|d| (dir.join(&d), within(&rel, &d)));
        left.extend(dirs.filter(|(_, rel)| !is_secret(&format!("{rel}/x"))));
    }
    for (path, rel) in later {
        if rows.len() >= SEARCH_MAX || Instant::now() > end {
            rows.push(MORE.into());
            break;
        }
        let here = path.symlink_metadata().is_ok_and(|m| is_here(&m));
        let (docs, name) = (docs.clone(), rel.clone());
        match here.then(|| stop.wait(move || read_text(&docs, &path, &name))) {
            Some(read) => match read? {
                Ok((text, _)) => matches(&mut rows, &rel, &text, &want),
                Err(_) => unread += 1,
            },
            None => unread += 1,
        }
    }
    if unread > 0 {
        rows.push(format!("[{unread} documents could not be searched]"));
    }
    if rows.is_empty() {
        return Ok("(nothing found)".into());
    }
    Ok(rows.join("\n"))
}

/// Adds the lines of a file that have `want` in them.
fn matches(rows: &mut Vec<String>, rel: &str, text: &str, want: &str) {
    let found = text.lines().enumerate();
    let found = found.filter(|(_, l)| l.to_lowercase().contains(want));
    for (n, line) in found.take(SEARCH_MAX.saturating_sub(rows.len())) {
        rows.push(format!("{rel}:{}:{}", n + 1, cut(line.trim(), 200)));
    }
}

/// A text file's bytes, when it is not too large and is on this computer (not only in iCloud).
fn searched(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if meta.len() > SEARCH_FILE || !is_here(&meta) {
        return None;
    }
    let mut data = Vec::new();
    file.take(SEARCH_FILE).read_to_end(&mut data).ok()?;
    let text = !data[..data.len().min(8192)].contains(&0);
    text.then_some(data)
}

/// A file's text with its line ends as they are.
fn text_of(at: &Inside) -> Out {
    std::fs::read_to_string(&at.full).map_err(|_| format!("{} is not a text file", at.rel).into())
}

fn write(at: &Inside, content: &str) -> Result<(), Miss> {
    if content.chars().count() > WRITE_MAX {
        return say(format!("over {} KB", WRITE_MAX / 1024));
    }
    if let Some(dir) = at.full.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    std::fs::write(&at.full, content).map_err(io)
}

fn once(text: &str, old: &str, rel: &str) -> Result<(), Miss> {
    let n = match old {
        "" => 0,
        _ => text.matches(old).count(),
    };
    match n {
        1 => Ok(()),
        _ => say(format!(
            "old text found {n} times in {rel}; it must match exactly once (read the file again)"
        )),
    }
}

// -- connectors -----------------------------------------------------------------------------------

/// A message with one of these is about the computer's apps: their tools are shown at once, not
/// only through find_tools.
const SCREEN: [&str; 17] = [
    "app",
    "apps",
    "application",
    "browser",
    "button",
    "click",
    "computer",
    "desktop",
    "mouse",
    "open",
    "press",
    "screen",
    "scroll",
    "tab",
    "type",
    "window",
    "windows",
];
/// The ones that count when a folder is chosen or the message has an address: "open notes.txt" and
/// "what type is it" are about files then, and the apps' tools would take all the places.
const APP_WORDS: [&str; 6] = ["app", "apps", "application", "desktop", "mouse", "screen"];
const COMMON: [&str; 30] = [
    "the", "and", "for", "with", "you", "your", "this", "that", "from", "are", "can", "use", "its",
    "any", "all", "what", "how", "one", "not", "please", "file", "files", "folder", "read",
    "write", "make", "server", "local", "tool", "tools",
];
const VERBS: [(&str, &str); 3] = [
    (
        permit::DELETE,
        "delete remove drop destroy erase trash purge clear unlink",
    ),
    (
        "spend",
        "pay buy purchase order checkout charge transfer subscribe donate",
    ),
    (
        "send",
        "send post reply publish forward invite share email message comment tweet submit",
    ),
];

type Words = HashSet<String>;

/// Lower-case words, a plural as its singular.
fn words(text: &str) -> Words {
    let low = text.to_lowercase();
    let all = low.split(|c: char| !c.is_ascii_lowercase() && !c.is_ascii_digit());
    let one = |w: &str| match w.strip_suffix('s') {
        Some(s) if w.len() > 3 => s.to_string(),
        _ => w.to_string(),
    };
    let all = all.filter(|w| w.len() >= 3).map(one);
    all.filter(|w| !COMMON.contains(&w.as_str())).collect()
}

fn shared(a: &Words, b: &Words) -> usize {
    a.intersection(b).count()
}

fn on_screen(words: &Words) -> bool {
    SCREEN.iter().any(|w| words.contains(*w))
}

/// The permission kind of a connector's tool. Reading needs both the catalog's and the server's
/// word (`needs_confirmation`, connectors/catalog.rs). The rest asks every time whatever it is
/// called; its name only picks the words of the question.
fn kind_of(tool: &Value) -> &'static str {
    static HUMP: LazyLock<Regex> = LazyLock::new(|| Regex::new("([a-z])([A-Z])").expect("a regex"));
    if tool["needs_confirmation"] == false {
        return permit::LOOK_UP;
    }
    let name = HUMP.replace_all(tool["name"].as_str().unwrap_or(""), "$1 $2");
    let name = name.to_lowercase();
    for w in name.split(|c: char| !c.is_ascii_lowercase()) {
        let kind = VERBS.iter().find(|(_, all)| all.split(' ').any(|v| v == w));
        if let Some((kind, _)) = kind {
            return kind;
        }
    }
    match tool["annotations"]["destructive_hint"] == true {
        true => permit::DELETE,
        false => permit::OTHER,
    }
}

/// A JSON Schema without the prose: descriptions of every argument cost a small model its
/// context.
fn slim(schema: &Value) -> Value {
    const PROSE: [&str; 5] = ["description", "title", "examples", "default", "$schema"];
    match schema {
        Value::Array(a) => a.iter().map(slim).collect(),
        Value::Object(o) => {
            let kept = o.iter().filter(|(k, _)| !PROSE.contains(&k.as_str()));
            let one = |(k, v): (&String, &Value)| {
                let names = ["properties", "$defs", "definitions"].contains(&k.as_str());
                let v = match v {
                    // these keys are names, a "title" among them
                    Value::Object(named) if names => {
                        named.iter().map(|(n, p)| (n.clone(), slim(p))).collect()
                    }
                    v => slim(v),
                };
                (k.clone(), v)
            };
            Value::Object(kept.map(one).collect())
        }
        v => v.clone(),
    }
}

/// A connector's tool, offered as <connector>__<tool>.
struct Linked {
    connector: String,
    /// as the connector calls it
    name: String,
    kind: &'static str,
    tool: Tool,
}

struct Installed {
    id: String,
    name: String,
    about: Words,
    /// where what it looks up goes, when that is a service open to anybody
    sends_to: Option<String>,
    search: Option<Search>,
}

/// The installed connectors.
struct Links {
    all: Arc<Connectors>,
    handle: tokio::runtime::Handle,
    stop: Stop,
    installed: Vec<Installed>,
    tools: Vec<Linked>,
}

impl Links {
    fn new(all: Arc<Connectors>, handle: tokio::runtime::Handle, stop: Stop) -> Links {
        let mut installed = Vec::new();
        for i in all.installed().as_array().into_iter().flatten() {
            let get = |k: &str| i[k].as_str().unwrap_or("");
            let (id, kind) = (get("id"), get("catalog_id"));
            let Some(entry) = all.catalog.find(kind) else {
                continue;
            };
            if i["enabled"] == false || REPLACED.contains(&kind) {
                continue;
            }
            let public = entry.public();
            let says = public["description"].as_str().unwrap_or("");
            installed.push(Installed {
                id: id.into(),
                name: entry.name.clone(),
                about: words(&format!(
                    "{id} {} {says} {}",
                    entry.name, entry.access.summary
                )),
                sends_to: entry.answers_anybody().map(String::from),
                search: entry.search.clone(),
            });
        }
        Links {
            all,
            handle,
            stop,
            installed,
            tools: Vec::new(),
        }
    }

    /// What `f` comes to. The owner's Stop ends the wait, and `f` with it.
    fn wait<T: Send + 'static>(
        &self,
        f: impl Future<Output = Res<T>> + Send + 'static,
    ) -> Result<Res<T>, Halt> {
        let (tx, rx) = mpsc::channel();
        let task = self.handle.spawn(async move {
            let _ = tx.send(f.await);
        });
        loop {
            if self.stop.is_set() {
                task.abort();
                return Err(Halt::Stopped);
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(v) => return Ok(v),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Halt::fail("Something went wrong in a connector.")
                }
            }
        }
    }

    fn load(&mut self, id: &str, most: Duration) -> Result<(), Halt> {
        let (all, cid) = (self.all.clone(), id.to_string());
        let got = self.wait(async move {
            let got = tokio::time::timeout(most, all.tools(&cid)).await;
            got.unwrap_or_else(|_| Ok(Vec::new())) // it goes on starting
        })?;
        // one that is not installed on this machine, has no network or crashed has no tools
        for t in got.unwrap_or_default() {
            let (Some(name), Some(item)) = (
                t["name"].as_str(),
                self.installed.iter().find(|i| i.id == id),
            ) else {
                continue;
            };
            let schema = match &t["input_schema"] {
                Value::Object(o) if !o.is_empty() => slim(&t["input_schema"]),
                _ => json!({"type": "object", "properties": {}}),
            };
            if pyjson::dumps(&schema).len() > SCHEMA_CHARS {
                continue;
            }
            let safe = |c: char| match c.is_ascii_alphanumeric() || c == '-' {
                true => c,
                false => '_',
            };
            let says = t["description"].as_str().filter(|d| !d.is_empty());
            let says = format!("{}: {}", item.name, says.unwrap_or(name));
            let linked = Linked {
                connector: id.into(),
                name: name.into(),
                kind: kind_of(&t),
                tool: Tool {
                    name: format!("{id}__{name}").chars().map(safe).take(64).collect(),
                    description: cut(&says, DESCRIPTION_CHARS).into(),
                    input_schema: schema,
                },
            };
            self.tools.retain(|t| t.tool.name != linked.tool.name);
            self.tools.push(linked);
        }
        Ok(())
    }

    /// The names of the tools for `query`, best first: the connectors its words fit (`by_name`:
    /// name) are started and asked for theirs.
    fn find(&mut self, query: &str, most: Duration, by_name: bool) -> Result<Vec<String>, Halt> {
        let want = words(query);
        let fit = |i: &Installed| match by_name {
            true => shared(&want, &words(&format!("{} {}", i.id, i.name))),
            false => shared(&want, &i.about),
        };
        let near = self.installed.iter().map(|i| (fit(i), i.id.clone()));
        let mut near: Vec<(usize, String)> = near.filter(|n| n.0 > 0).collect();
        near.sort_by_key(|n| std::cmp::Reverse(n.0));
        near.truncate(CONNECTORS_AT_ONCE);
        for (_, id) in &near {
            if !self.tools.iter().any(|t| t.connector == *id) {
                self.load(id, most)?;
            }
        }
        let asked = |t: &&Linked| near.iter().any(|(_, id)| *id == t.connector);
        let score = |t: &Linked| {
            let about = format!("{} {}", t.tool.name.replace('_', " "), t.tool.description);
            (shared(&want, &words(&about)), t.tool.name.clone())
        };
        // "map directions route distance travel time" is not a question for the clock
        let least = if by_name { 1 } else { want.len().div_ceil(3) };
        let found = self.tools.iter().filter(asked).map(score);
        let mut found: Vec<(usize, String)> = found.filter(|f| f.0 >= least.max(1)).collect();
        found.sort_by_key(|f| std::cmp::Reverse(f.0));
        Ok(found.into_iter().map(|f| f.1).collect())
    }

    fn call(&self, id: &str, tool: &str, args: &Args, reads: bool) -> Out {
        let (all, id) = (self.all.clone(), id.to_string());
        let (tool, args) = (tool.to_string(), args.clone());
        let got = self.wait(async move { all.call(&id, &tool, args, !reads).await })?;
        let r = got.map_err(|e| e.to_string())?;
        if r["needs_confirmation"] == true {
            return say("this tool can change things; it was not run");
        }
        let text = connectors::text_of(&r);
        match (r["is_error"] == true, text.is_empty()) {
            (true, true) => say("the connector reported an error"),
            (true, false) => say(cut(&text, 2000)),
            (false, true) => Ok("(done, with no text)".into()),
            (false, false) => Ok(text),
        }
    }
}

// -- the toolbox ----------------------------------------------------------------------------------

pub struct Toolbox {
    pub folder: Option<PathBuf>,
    pub hands: Option<Arc<Hands>>,
    /// of the last step, as base64 PNG
    pub picture: Option<String>,
    /// the names of the tools the model sees now
    pub shown: Vec<String>,
    stop: Stop,
    sandbox: Sandbox,
    links: Links,
    /// the tools of the computer's apps
    apps: Vec<Tool>,
    /// files read or written in this run: only those are edited
    seen: HashSet<PathBuf>,
    /// opens PDF and Office files
    docs: Arc<Extractor>,
    /// what a command may not read here, once looking for it in a large folder took long
    kept: Option<Kept>,
    /// the folder is too large for commands
    no_commands: bool,
}

impl Toolbox {
    /// `folder` is a real path (`check_folder`); `hands` where Computer use is on.
    pub fn new(
        home: &Path,
        folder: Option<PathBuf>,
        connectors: Arc<Connectors>,
        handle: tokio::runtime::Handle,
        hands: Option<Arc<Hands>>,
        stop: Stop,
    ) -> Toolbox {
        let sandbox = match folder {
            Some(_) => Sandbox::detect(home),
            None => Sandbox::default(),
        };
        let apps = hands.as_ref().map(|h| h.tools());
        Toolbox {
            folder,
            hands,
            picture: None,
            shown: Vec::new(),
            links: Links::new(connectors, handle, stop.clone()),
            stop,
            sandbox,
            apps: apps.unwrap_or_default(),
            seen: HashSet::new(),
            docs: reader(),
            kept: None,
            no_commands: false,
        }
    }

    fn builtin(&self) -> &'static [Tool] {
        match self.folder {
            Some(_) => &BUILTIN,
            None => &BUILTIN[..1],
        }
    }

    // -- what the model sees --

    /// The tools for this message: at most eight, find_tools among them when there are more.
    pub fn pick(&mut self, asked: &str) -> Result<(), Halt> {
        let low = asked.to_lowercase();
        let mut spoken = low.split(|c: char| !c.is_ascii_lowercase());
        let about: &[&str] = match self.folder.is_some() || low.contains("://") {
            true => &APP_WORDS,
            false => &SCREEN,
        };
        if self.has_apps() && spoken.any(|w| about.contains(&w)) {
            self.shown = self.apps.iter().map(|t| t.name.clone()).collect();
            self.shown.push("find_tools".into());
            return Ok(());
        }
        let mut base: Vec<String> = self.builtin().iter().map(|t| t.name.clone()).collect();
        let said = words(asked);
        let deletes = ["delete", "remove", "erase", "clean"];
        if self.folder.is_some() && deletes.iter().any(|w| said.contains(*w)) {
            let last = base.len() - 1;
            base.swap(last - 1, last);
        }
        let linked = !self.links.installed.is_empty();
        let more = linked || self.has_apps();
        let mut found = match linked {
            true => self.links.find(asked, PICK, true)?,
            false => Vec::new(),
        };
        let room = SHOWN - usize::from(more);
        found.truncate(if self.folder.is_some() { 3 } else { room - 1 });
        base.truncate(room - found.len());
        base.append(&mut found);
        if more {
            base.push("find_tools".into());
        }
        self.shown = base;
        Ok(())
    }

    fn installed(&self, id: &str) -> Result<&Installed, Halt> {
        let item = self.links.installed.iter().find(|i| i.id == id);
        item.ok_or(Halt::Fail("It is not connected any more.".into()))
    }

    /// A search for `text`, word for word, with the search service `id`. The owner has seen the
    /// text and said yes to it, so it is not asked about.
    pub fn search(&self, id: &str, text: &str) -> Result<Plan, Halt> {
        let item = self.installed(id)?;
        let Some(s) = &item.search else {
            return Halt::fail(format!("{} does not search the web.", item.name));
        };
        let mut args = s.more.clone();
        args.extend(s.text.iter().map(|k| (k.clone(), text.into())));
        args.extend(s.lists.iter().map(|k| (k.clone(), json!([text]))));
        Ok(Plan {
            tool: format!("{id}__{}", s.tool),
            title: format!("{}: {}", item.name, short(text, 80)),
            kind: permit::LOOK_UP.into(),
            target: Some(item.name.clone()),
            detail: text.into(),
            act: Act::Connector {
                id: id.into(),
                tool: s.tool.clone(),
                args,
                reads: false,
            },
            ..Plan::default()
        })
    }

    /// Show the model what the connector `id` can look up, and nothing else. Its name.
    pub fn look_up_with(&mut self, id: &str) -> Result<String, Halt> {
        let name = self.installed(id)?.name.clone();
        self.links.load(id, FIND)?;
        let its = self.links.tools.iter();
        let its = its.filter(|t| t.connector == id && t.kind == permit::LOOK_UP);
        self.shown = its.map(|t| t.tool.name.clone()).take(SHOWN).collect();
        match self.shown.is_empty() {
            true => Halt::fail(format!("{name} did not answer. Is this computer online?")),
            false => Ok(name),
        }
    }

    /// Every tool that may be called by name.
    pub fn all(&self) -> Vec<Tool> {
        let mut all = self.builtin().to_vec();
        all.extend(self.apps.iter().cloned());
        all.push(find_tools());
        all.extend(self.links.tools.iter().map(|t| t.tool.clone()));
        all
    }

    /// What find_tools looks through.
    fn sources(&self) -> String {
        let mut names: Vec<&str> = self.links.installed.iter().map(|i| &*i.name).collect();
        names.sort_unstable();
        if self.has_apps() {
            names.insert(0, "the apps on this computer");
        }
        names.join(", ")
    }

    /// Those `shown`, as the model's API takes them.
    pub fn specs(&self) -> Vec<Value> {
        let all = self.all();
        let shown = self.shown.iter();
        let shown = shown.filter_map(|n| all.iter().find(|t| t.name == *n));
        let spec = |t: &Tool| {
            let mut about = t.description.clone();
            if t.name == "find_tools" {
                about = format!("{about} There are tools for: {}", self.sources());
                about = cut(&about, 400).into();
            }
            json!({"type": "function", "function": {
                "name": t.name, "description": about, "parameters": t.input_schema}})
        };
        shown.map(spec).collect()
    }

    pub fn is_builtin(name: &str) -> bool {
        BUILTIN.iter().any(|t| t.name == name)
    }

    /// The name is one of the computer's apps' tools.
    pub fn is_app(&self, name: &str) -> bool {
        self.apps.iter().any(|t| t.name == name)
    }

    pub fn has_apps(&self) -> bool {
        !self.apps.is_empty()
    }

    /// The model sees the apps' tools now.
    pub fn shows_apps(&self) -> bool {
        self.shown.iter().any(|n| self.is_app(n))
    }

    fn find(&mut self, query: &str) -> Out {
        let want = words(query);
        let about = |n: &str| words(&n.replace('_', " "));
        let hidden = self.builtin().iter().map(|t| &t.name);
        let hidden = hidden.filter(|n| !self.shown.contains(n) && shared(&want, &about(n)) > 0);
        let mut found: Vec<String> = hidden.cloned().collect();
        found.extend(self.links.find(query, FIND, false)?);
        found.truncate(4);
        let mut apps = self.apps.iter().map(|t| &t.name);
        if found.is_empty()
            && self.has_apps()
            && (on_screen(&want) || apps.any(|n| shared(&want, &about(n)) > 0))
        {
            // one of them is no use without the others
            found = self.apps.iter().map(|t| t.name.clone()).collect();
        }
        if found.is_empty() {
            return Ok(format!(
                "No tool for that. There are tools for: {}. {NO_OTHER_WAY}",
                self.sources()
            ));
        }
        self.shown
            .retain(|n| !found.contains(n) && n != "find_tools");
        self.shown.truncate((SHOWN - 1).saturating_sub(found.len()));
        self.shown.extend(found.iter().cloned());
        self.shown.push("find_tools".into());
        let all = self.all();
        let rows = found
            .iter()
            .filter_map(|n| all.iter().find(|t| t.name == *n));
        let rows = rows.map(|t| format!("\n- {}: {}", t.name, t.description));
        let rows: String = rows.collect();
        let how = match found.iter().any(|n| self.is_app(n)) {
            true => format!("\n{APPS}"),
            false => String::new(),
        };
        Ok(format!(
            "You can call these now:{rows}{how}\nIf none of them does it: {NO_OTHER_WAY}"
        ))
    }

    // -- one call --

    /// What the call would do. `Miss::Say`: it is refused, whoever says yes.
    pub fn plan(&mut self, name: &str, args: &Args) -> Result<Plan, Miss> {
        self.picture = None;
        let look_up = |title: String, target: Option<String>, act: Act| Plan {
            tool: name.into(),
            title,
            kind: permit::LOOK_UP.into(),
            target,
            act,
            ..Plan::default()
        };
        if name == "find_tools" {
            let q = arg(args, "query")?;
            let title = format!("Look for a tool: {}", short(&q, 80));
            return Ok(look_up(title, None, Act::Find(q)));
        }
        if name == "read_page" {
            let url = arg(args, "url")?.trim().to_string();
            let shown = url.strip_prefix("https://").unwrap_or(&url);
            let title = format!("Read {}", short(shown, 80));
            let site = permit::site_of(&url);
            let plan = look_up(title, Some(url.clone()), Act::Page(url, false));
            return Ok(Plan { site, ..plan });
        }
        if let Some(t) = self.links.tools.iter().find(|t| t.tool.name == name) {
            return Ok(self.connector(t, args));
        }
        if let Some(h) = self.hands.as_ref().filter(|_| self.is_app(name)) {
            let p = h.plan(name, args)?;
            return Ok(Plan {
                tool: name.into(),
                title: p.title.clone(),
                kind: p.kind.clone(),
                target: p.app.as_ref().map(|a| a.name.clone()),
                detail: p.detail.clone(),
                act: Act::App(p),
                ..Plan::default()
            });
        }
        let folder = self.folder.as_ref().filter(|_| Self::is_builtin(name));
        let Some(folder) = folder else {
            return say(format!("there is no tool {name} here"));
        };
        match name {
            "run_command" => self.command(folder, &arg(args, "command")?),
            _ => self.file(folder, name, args),
        }
    }

    /// The owner's yes for one of the apps' tools, which hands.rs asks for itself. None for any
    /// other plan: permit.rs's table says whether to ask.
    pub fn may(&self, plan: &Plan) -> Result<Option<bool>, Halt> {
        match (&plan.act, &self.hands) {
            (Act::App(p), Some(h)) => h.may(p).map(Some),
            _ => Ok(None),
        }
    }

    fn connector(&self, t: &Linked, args: &Args) -> Plan {
        let item = self.links.installed.iter().find(|i| i.id == t.connector);
        let who = item.map_or(&t.connector, |i| &i.name);
        let mut detail = Vec::new();
        let indent = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut out = serde_json::Serializer::with_formatter(&mut detail, indent);
        let _ = serde::Serialize::serialize(args, &mut out);
        Plan {
            tool: t.tool.name.clone(),
            title: format!("{who}: {}", t.name.replace('_', " ")),
            kind: t.kind.into(),
            target: Some(who.clone()),
            sends_to: item.and_then(|i| i.sends_to.clone()),
            detail: String::from_utf8_lossy(&detail).into_owned(),
            act: Act::Connector {
                id: t.connector.clone(),
                tool: t.name.clone(),
                args: args.clone(),
                reads: t.kind == permit::LOOK_UP,
            },
            ..Plan::default()
        }
    }

    fn command(&self, folder: &Path, command: &str) -> Result<Plan, Miss> {
        if self.no_commands {
            return say(TOO_LARGE);
        }
        if command.trim().is_empty() {
            return say("a command is needed");
        }
        if NEVER_RUN.is_match(command) {
            return say(
                "that command is never run: no pushing, git settings, network tools or package \
                 installs",
            );
        }
        let mut detail = command.to_string();
        if self.sandbox.kind.is_none() {
            detail += "\n\nThis computer has no sandbox for it: the command runs with everything \
                       your account can do.";
        }
        Ok(Plan {
            tool: "run_command".into(),
            title: format!("Run {}", short(command, 80)),
            kind: permit::RUN_COMMANDS.into(),
            target: Some(command.into()),
            scope: Some(folder.into()),
            detail,
            act: Act::Command(command.into()),
            ..Plan::default()
        })
    }

    fn file(&self, folder: &Path, name: &str, args: &Args) -> Result<Plan, Miss> {
        let path = match args.get("path") {
            None | Some(Value::Null) => ".".into(),
            Some(_) => arg(args, "path")?,
        };
        let path = if path.is_empty() { "." } else { &path };
        let path = without_own_name(folder, path);
        let at = resolve(folder, path).map_err(|e| {
            let e = e.replace("the project root", "the folder");
            e.replace("the project", "the folder")
        })?;
        let (full, rel) = (at.full.clone(), at.rel.clone());
        if is_secret(&rel) {
            return say(format!(
                "{path}: files with keys, passwords and git's own files are never read or changed"
            ));
        }
        if full.exists() && !full.is_file() && !full.is_dir() {
            return say(format!("{path} is not an ordinary file"));
        }
        let base = folder.file_name().map(|n| n.to_string_lossy().into_owned());
        let shown = match rel.is_empty() {
            true => base.unwrap_or_default(),
            false => rel.clone(),
        };
        let looks = match name {
            "list_files" => Some((format!("List {shown}"), Act::List(at.clone()))),
            "read_file" => Some((format!("Read {shown}"), Act::Read(at.clone(), args.clone()))),
            "search_files" => {
                let text = arg(args, "text")?;
                let title = format!("Search {shown} for “{}”", short(&text, 40));
                Some((title, Act::Search(at.clone(), text)))
            }
            _ => None,
        };
        if let Some((title, act)) = looks {
            return Ok(Plan {
                tool: name.into(),
                title,
                kind: permit::READ_FILES.into(),
                target: Some(shown),
                scope: Some(full),
                act,
                ..Plan::default()
            });
        }
        if rel.is_empty() || full.is_dir() {
            return say(format!("{path} is a folder; a file is needed"));
        }
        let low = rel.to_lowercase();
        let ours = |n: &&str| low == n.trim_end_matches('/') || low.starts_with(*n);
        if NEVER_WRITE.iter().any(ours) {
            return say(format!("{rel}: only the owner changes this"));
        }
        let change = self.changes(&at, name, args)?;
        let verb = match &change {
            Change::Edit { .. } => "Edit",
            Change::Rewrite(_) => "Rewrite",
            Change::Create(_) => "Create",
            Change::Delete => "Delete",
        };
        let mut diff = diff_of(&at, &change);
        let start = cut(&diff, DIFF_CHARS).len();
        if start < diff.len() {
            diff.truncate(start);
            diff += "\n[the rest is not shown]";
        }
        let kind = match change {
            Change::Delete => permit::DELETE,
            _ => permit::WRITE_FILES,
        };
        Ok(Plan {
            tool: name.into(),
            title: format!("{verb} {rel}"),
            kind: kind.into(),
            target: Some(rel),
            scope: Some(full.clone()),
            detail: diff.clone(),
            diff: Some(diff),
            touches: Some(full),
            act: Act::Change(at, change),
            ..Plan::default()
        })
    }

    fn changes(&self, at: &Inside, name: &str, args: &Args) -> Result<Change, Miss> {
        let rel = &at.rel;
        if name != "delete_file" && is_document(&at.full) {
            return say(format!("{rel}: only text files can be written"));
        }
        if name == "edit_file" {
            let (mut old, mut new) = (arg(args, "old")?, arg(args, "new")?);
            // what this says about the file is for someone who may read it
            if !self.seen.contains(&at.full) {
                return say(format!("read {rel} with read_file first"));
            }
            let text = text_of(at)?;
            // read_file shows a Windows file's lines without their \r
            if !text.contains(&old) && text.contains("\r\n") {
                let windows = |s: &str| s.replace("\r\n", "\n").replace('\n', "\r\n");
                (old, new) = (windows(&old), windows(&new));
            }
            once(&text, &old, rel)?;
            return Ok(Change::Edit { old, new });
        }
        if name == "write_file" {
            let Some(content) = args.get("content").and_then(Value::as_str) else {
                return say("content must be text");
            };
            return Ok(match at.full.exists() {
                true => Change::Rewrite(content.into()),
                false => Change::Create(content.into()),
            });
        }
        match at.full.is_file() {
            true => Ok(Change::Delete),
            false => say(format!("{rel}: no such file")),
        }
    }

    /// Do what `plan` says. The owner's yes comes first: that is the loop's to get.
    pub fn run(&mut self, plan: &Plan) -> Result<String, Miss> {
        match &plan.act {
            Act::None => say("there is nothing to do"),
            Act::Find(query) => self.find(query),
            Act::Page(url, stay) => {
                let (url, stay) = (url.clone(), *stay);
                let read = move || readpage::read(&url, RESULT_CHARS - 500, stay);
                Ok(self.stop.wait(read)??)
            }
            Act::Connector {
                id,
                tool,
                args,
                reads,
            } => self.links.call(id, tool, args, *reads),
            Act::App(p) => {
                let Some(h) = &self.hands else {
                    return say("there are no apps here");
                };
                let (said, picture) = h.carry_out(p)?;
                self.picture = picture;
                Ok(said)
            }
            Act::Command(line) => self.shell(line),
            Act::List(at) => self.still(at).and_then(|_| list(at)),
            Act::Read(at, args) => {
                self.still(at)?;
                if at.full.is_dir() {
                    let title = plan.target.as_deref().unwrap_or("");
                    return say(format!("{title} is a folder: use list_files"));
                }
                let mut args = args.clone();
                args.insert("path".into(), at.rel.as_str().into());
                let out = match is_extracted(&at.full) {
                    true => self.document(at, &args)?,
                    false => self.workspace("read_file", &args)?,
                };
                self.seen.insert(at.full.clone());
                Ok(out)
            }
            Act::Search(at, text) => {
                self.still(at)?;
                search(at, text, &self.docs, &self.stop)
            }
            Act::Change(at, change) => self.change(at, change),
        }
    }

    /// It is where it was when the question was asked: no link was put there since.
    fn still(&self, at: &Inside) -> Result<(), Miss> {
        let folder = self.folder.as_deref().ok_or("no folder is chosen")?;
        let rel = if at.rel.is_empty() { "." } else { &at.rel };
        match resolve(folder, rel)?.full == at.full {
            true => Ok(()),
            false => say(format!("{} is not the same file any more", at.rel)),
        }
    }

    /// A PDF or Office file as text or a 3D model as measurements, and what its reader should know about it.
    fn document(&self, at: &Inside, args: &Args) -> Out {
        let (docs, path, rel) = (self.docs.clone(), at.full.clone(), at.rel.clone());
        let (text, notes) = self.stop.wait(move || read_text(&docs, &path, &rel))??;
        let mut out = lines_of(&text, args).map_err(said)?;
        for n in notes {
            out += &format!("\n[{n}]");
        }
        Ok(out)
    }

    /// One of Brahma Code's own tools, of those that don't need git.
    fn workspace(&self, name: &str, args: &Args) -> Out {
        let folder = self.folder.clone().unwrap_or_default();
        let mut ws = Workspace::new(folder, None, Sandbox::default());
        ws.call(name, args).map_err(said)
    }

    fn shell(&mut self, line: &str) -> Out {
        let folder = self.folder.as_deref().ok_or("no folder is chosen")?;
        let env = connectors::client::base_env();
        let stopped = || self.stop.is_set();
        let (t0, again) = (Instant::now(), self.kept.is_some());
        let kept = match self.kept.take() {
            Some(kept) => kept,
            None => match self.sandbox.keeps(folder, &stopped) {
                Some(kept) => kept,
                None => {
                    self.stop.check()?;
                    self.no_commands = true;
                    self.shown.retain(|n| n != "run_command");
                    return say(TOO_LARGE);
                }
            },
        };
        let slow = t0.elapsed() > SLOW_SEARCH;
        let done = self
            .sandbox
            .shell(line, folder, &kept, COMMAND, &env, &stopped);
        if slow || again {
            self.kept = Some(kept);
        }
        self.stop.check()?;
        let done = done.map_err(|e| e.0)?;
        Ok(ran(done.code, &done.out))
    }

    fn change(&mut self, at: &Inside, change: &Change) -> Out {
        let (folder, rel) = (self.folder.clone().unwrap_or_default(), &at.rel);
        // a link put there while the question waited
        if resolve(&folder, rel)?.full != at.full {
            return say(format!("{rel} is not the same file any more"));
        }
        let there = at.full.symlink_metadata().is_ok();
        let done = match change {
            Change::Create(_) if there => {
                return say(format!("{rel} is there now; write it again to replace it"));
            }
            Change::Create(content) => {
                write(at, content)?;
                "created"
            }
            _ if !there => return say(format!("{rel}: no such file or folder")),
            Change::Edit { old, new } => {
                let text = text_of(at)?;
                once(&text, old, rel)?;
                write(at, &text.replacen(old, new, 1))?;
                "edited"
            }
            Change::Rewrite(content) => {
                text_of(at)?;
                write(at, content)?;
                "wrote"
            }
            Change::Delete => {
                std::fs::remove_file(&at.full).map_err(io)?;
                "deleted"
            }
        };
        self.seen.insert(at.full.clone());
        Ok(format!("{done} {rel}"))
    }
}

/// The start of what is said of such a command.
pub const NO_OUTPUT: &str = "The command finished and printed nothing.";

/// A command's result. A small model takes a blank one for a failure and tries again in other
/// words, so one that printed nothing says so, and what that means. A search that ends in `| head`
/// finds nothing with exit 0.
fn ran(code: i32, out: &str) -> String {
    // "---" between two searches is no result either
    let rule = |l: &str| l.trim().chars().all(|c| "-=*#_".contains(c));
    if !out.lines().all(rule) {
        return format!("exit {code}\n{out}");
    }
    let means = match code {
        0 => "It worked. If it was a search, nothing was found.",
        1 => "If it was a search or a check, such as grep, which or test, the answer is no: nothing was found.",
        _ => "It failed without saying why.",
    };
    format!("exit {code}\n{NO_OUTPUT} {means}")
}

#[cfg(test)]
#[path = "tools_tests.rs"]
pub(super) mod tests;
