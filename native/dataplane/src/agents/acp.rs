// SPDX-License-Identifier: AGPL-3.0-only
//! An Agent Client Protocol (v1) client over stdio (https://agentclientprotocol.com,
//! docs/agents-outside.md).
//!
//! `Client::run` starts the agent, sends one prompt and handles what comes back:
//!
//!   session/update              text and steps, handed to the owner's side as the run's events
//!   session/request_permission  handed to `permit`; the agent gets "allow once" or "reject", never
//!                               "always", so Brahma's own table decides each time
//!
//! The client offers the agent no file or terminal methods: the agent does its own work, inside the
//! sandbox it was started in. Everything the agent sends is untrusted: titles are cleaned, sizes
//! are capped, and nothing in it can grant a permission.
//!
//! `permit` is called on a helper thread, because it waits for the owner. Stop, a crash or a hang
//! ends the agent and every process it started (tree.rs).

use super::permit::{DELETE, LOOK_UP, OTHER, READ_FILES, RUN_COMMANDS, WRITE_FILES};
use super::tree::Tree;
use super::{cut, held, Args, Halt, Owner, Stop};
use crate::code::paths::follow;
use crate::code::tools::DIFF_TIME;
use regex::Regex;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::io::{BufRead as _, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{ChildStdin, ChildStdout};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

const PROTOCOL: u64 = 1;
/// After Stop, for the agent to end by itself.
const CANCEL: Duration = Duration::from_millis(400);
/// Lines on stdout that are not messages.
const MAX_GARBAGE: usize = 1000;
/// Characters of reply.
const MAX_TEXT: usize = 2_000_000;
pub(crate) const MAX_DETAIL: usize = 4000;
const MAX_DIFF: usize = 60_000;
const MAX_CALLS: usize = 2000;
/// Bytes of text in all calls together.
const MAX_KEPT: usize = 512 << 20;
/// Messages that wait to be read here; the agent waits after that.
const MAX_WAITING: usize = 16;
const TICK: Duration = Duration::from_millis(50);

fn regex(s: &str) -> Regex {
    Regex::new(s).expect("a regex")
}

/// Agent text for a title or a permission question: no control, bidirectional or invisible
/// characters that could make a command look like another one.
pub(crate) fn clean(s: &str, limit: usize) -> String {
    static HIDDEN: LazyLock<Regex> = LazyLock::new(|| regex(r"[\p{Cc}\p{Cf}\p{Co}\p{Zl}\p{Zp}]"));
    let s = HIDDEN.replace_all(cut(s, limit * 2), " ");
    ended(s.split_whitespace().collect::<Vec<_>>().join(" "), limit)
}

/// `clean` that keeps the lines.
pub(crate) fn clean_lines(s: &str, limit: usize) -> String {
    static HIDDEN: LazyLock<Regex> =
        LazyLock::new(|| regex(r"[[\p{Cc}\p{Cf}\p{Co}\p{Zl}\p{Zp}]--[\n\t]]"));
    let s = HIDDEN.replace_all(cut(s, limit * 2), " ");
    ended(s.into_owned(), limit)
}

fn ended(s: String, limit: usize) -> String {
    match s.chars().count() <= limit {
        true => s,
        false => format!("{}…", cut(&s, limit - 1)),
    }
}

/// JSON from an agent. JavaScript cuts a text in the middle of an emoji and sends the half as an
/// escape that no text can hold: it becomes U+FFFD.
pub(crate) fn parse_json(b: &[u8]) -> Option<Value> {
    if let Ok(v) = serde_json::from_slice(b) {
        return Some(v);
    }
    let unit = |at: usize| {
        let hex = b.get(at..at + 6)?.strip_prefix(b"\\u")?;
        u16::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()
    };
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        let n = match (b[i], unit(i)) {
            (b'\\', Some(0xD800..=0xDBFF)) if matches!(unit(i + 6), Some(0xDC00..=0xDFFF)) => 12,
            (b'\\', Some(0xD800..=0xDFFF)) => {
                out.extend(b"\\ufffd");
                i += 6;
                continue;
            }
            (b'\\', _) => 2,
            _ => 1,
        };
        out.extend(&b[i..(i + n).min(b.len())]);
        i += n;
    }
    serde_json::from_slice(&out).ok()
}

// -- paths ----------------------------------------------------------------------------------------

/// Where `p` (absolute) really is, every link on the way followed, whether or not what it points
/// to exists. Links that never end are left as they are.
pub(crate) fn realpath(p: &Path) -> PathBuf {
    follow(p).unwrap_or_else(|p| p)
}

/// `~` and `~/x`, as a path of this computer's user.
pub(crate) fn expand(p: &str) -> PathBuf {
    let rest = p.strip_prefix('~');
    let rest = rest.filter(|r| r.is_empty() || r.starts_with(std::path::is_separator));
    match (rest, super::outside::user_home()) {
        (Some(r), Some(home)) => home.join(r.trim_start_matches(std::path::is_separator)),
        _ => p.into(),
    }
}

/// A path as the owner reads it: relative inside the folder, whole outside it.
pub(crate) fn short(path: &Path, root: &Path) -> String {
    let (full, mut flat) = (root.join(path), PathBuf::new());
    for c in full.components() {
        match c {
            Component::ParentDir => {
                flat.pop();
            }
            c => flat.push(c),
        }
    }
    match flat.strip_prefix(root) {
        Ok(p) if p.as_os_str().is_empty() => ".".into(),
        Ok(p) => p.to_string_lossy().into_owned(),
        Err(_) => full.to_string_lossy().into_owned(),
    }
}

// -- what a tool call does ------------------------------------------------------------------------

const SEND: [&str; 9] = [
    "send", "email", "mail", "reply", "message", "post", "tweet", "publish", "sms",
];
const SPEND: [&str; 8] = [
    "pay", "buy", "purchase", "checkout", "spend", "payment", "transfer", "donate",
];
const DELETES: [&str; 6] = ["delete", "remove", "unlink", "trash", "rmdir", "erase"];

/// The command plainly deletes files. Best effort: a script can delete without saying so.
pub(crate) fn deletes(command: &str) -> bool {
    static RM: LazyLock<Regex> = LazyLock::new(|| {
        regex(concat!(
            r"(?i)(?:^|[;&|\n(`{]|\$\(|\b(?:sudo|xargs|then|do|else|exec|command|env|nohup|time)\s)",
            r"\s*(?:\S*/)?(?:rm|rmdir|unlink|shred|srm|trash|del|erase|rd|remove-item|ri)(?:\s|$)",
            r"|\bfind\b[^;|\n]*\s-(?:delete|exec(?:dir)?\s+(?:\S*/)?rm)\b|\bgit\s+clean\b"
        ))
    });
    RM.is_match(command)
}

pub(crate) fn text<'a>(m: &'a Args, key: &str) -> Option<&'a str> {
    m.get(key)?.as_str()
}

fn list<'a>(m: &'a Args, key: &str) -> &'a [Value] {
    m.get(key).and_then(Value::as_array).map_or(&[], |a| a)
}

/// The texts under `key`: one, or a list of them.
fn strings<'a>(m: &'a Args, key: &str) -> Vec<&'a str> {
    let v = m.get(key).map_or(&[][..], |v| match v {
        Value::Array(a) => a,
        v => std::slice::from_ref(v),
    });
    let texts = v.iter().filter_map(Value::as_str);
    texts.filter(|s| !s.is_empty()).collect()
}

fn empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
        _ => false,
    }
}

/// The tool's input and its own name in it. Hermes wraps the input: {"tool", "arguments"}.
fn raw(call: &Args) -> (&Args, Option<&str>) {
    static NONE: LazyLock<Args> = LazyLock::new(Args::new);
    let raw = call.get("rawInput").and_then(Value::as_object);
    let raw = raw.unwrap_or(&NONE);
    let inner = raw.get("arguments").and_then(Value::as_object);
    (inner.unwrap_or(raw), text(raw, "tool"))
}

pub(crate) fn command_of(call: &Args) -> &str {
    let (raw, _) = raw(call);
    let c = text(raw, "command").or_else(|| text(raw, "cmd"));
    c.unwrap_or_default()
}

/// Every path the call names, as real absolute paths (a link counts as what it points to).
pub(crate) fn paths_of(call: &Args, root: &Path) -> Vec<PathBuf> {
    static NAMED: LazyLock<Regex> = LazyLock::new(|| {
        regex(r"(?m)^\*\*\* (?:Add File|Update File|Delete File|Move to):\s*(.+?)\s*$")
    });
    static MOVED: LazyLock<Regex> =
        LazyLock::new(|| regex(r"(?m)^\*\*\* Move File:\s*(.+?)\s*->\s*(.+?)\s*$"));
    let (raw, _) = raw(call);
    let mut found: Vec<&str> = Vec::new();
    let patch = text(raw, "patch").or_else(|| text(raw, "patchText"));
    // a patch names its files; a joined list doesn't
    if let Some(patch) = patch.filter(|p| p.contains("***")) {
        for re in [&NAMED, &MOVED] {
            for m in re.captures_iter(patch) {
                found.extend(m.iter().skip(1).flatten().map(|g| g.as_str()));
            }
        }
    } else {
        let files = list(raw, "files");
        for f in files.iter().filter_map(Value::as_object) {
            found.extend(strings(f, "filePath"));
            found.extend(strings(f, "movePath"));
        }
        if files.is_empty() {
            for k in ["filePath", "filepath", "file_path", "path"] {
                found.extend(strings(raw, k));
            }
            for k in ["parentDir", "directories"] {
                if found.is_empty() {
                    found = strings(raw, k);
                }
            }
        }
        if found.is_empty() {
            let at = list(call, "locations").iter().filter_map(Value::as_object);
            found.extend(at.flat_map(|x| strings(x, "path")));
        }
        for c in list(call, "content").iter().filter_map(Value::as_object) {
            if text(c, "type") == Some("diff") {
                found.extend(strings(c, "path"));
            }
        }
    }
    let mut out = Vec::new();
    for p in found.into_iter().filter(|p| !p.contains('\0')) {
        let p = realpath(&root.join(expand(p)));
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// What the call does, as permit.rs names it, or "other", which is asked about every time. The
/// tool's own name can only make it stricter.
pub(crate) fn kind_of(call: &Args) -> &'static str {
    static WORD: LazyLock<Regex> = LazyLock::new(|| regex("[A-Z]?[a-z]+|[A-Z]+"));
    let (raw, tool) = raw(call);
    let names = [text(call, "name"), tool];
    let words = names
        .iter()
        .flatten()
        .flat_map(|n| WORD.find_iter(n))
        .map(|w| w.as_str().to_lowercase())
        .collect::<Vec<_>>();
    for (kind, those) in [
        ("spend", &SPEND[..]),
        ("send", &SEND[..]),
        (DELETE, &DELETES[..]),
    ] {
        if words.iter().any(|w| those.contains(&w.as_str())) {
            return kind;
        }
    }
    match text(call, "kind").unwrap_or_default() {
        "read" | "search" => READ_FILES,
        "edit" | "move" => {
            let patch = text(raw, "patch").filter(|p| !p.is_empty());
            let patch = patch.or_else(|| text(raw, "patchText")).unwrap_or_default();
            let gone = |l: &str| l.starts_with("*** Delete File:");
            let files = list(raw, "files").iter();
            match patch.lines().any(gone) || files.clone().any(|f| f["type"] == "delete") {
                true => DELETE,
                false => WRITE_FILES,
            }
        }
        "delete" => DELETE,
        "execute" if deletes(command_of(call)) => DELETE,
        "execute" => RUN_COMMANDS,
        "fetch" => {
            let only_reads = match raw.get("method") {
                None | Some(Value::Null) => true,
                Some(m) => m
                    .as_str()
                    .is_some_and(|m| ["", "GET", "HEAD"].contains(&m.to_uppercase().as_str())),
            };
            match only_reads {
                true => LOOK_UP,
                false => "send",
            }
        }
        // OpenCode: may it look outside the folder?
        _ if ["parentDir", "directories"]
            .iter()
            .any(|k| !strings(raw, k).is_empty()) =>
        {
            READ_FILES
        }
        _ => OTHER,
    }
}

/// The file changes a call reports, as one unified diff.
fn diff_of(call: &Args, root: &Path) -> String {
    let mut out = String::new();
    for c in list(call, "content").iter().filter_map(Value::as_object) {
        let (Some("diff"), Some(new)) = (text(c, "type"), text(c, "newText")) else {
            continue;
        };
        let old = text(c, "oldText").unwrap_or_default();
        if old.len().max(new.len()) > 400_000 {
            continue;
        }
        let path = text(c, "path").unwrap_or_default();
        let name = clean(&short(Path::new(path), root), 300);
        let was = match c.get("oldText") {
            None | Some(Value::Null) => "/dev/null",
            _ => &name,
        };
        let diff = similar::TextDiff::configure()
            .timeout(DIFF_TIME)
            .diff_lines(old, new);
        out += &diff
            .unified_diff()
            .missing_newline_hint(false)
            .header(was, &name)
            .to_string();
    }
    match cut(&out, MAX_DIFF) {
        all if all.len() == out.len() => out,
        start => format!("{start}\n[the rest is cut]\n"),
    }
}

/// What the step does, from its input; the agent's own title only when the input doesn't say.
pub(crate) fn title_of(call: &Args, kind: &str, root: &Path) -> String {
    let command = command_of(call);
    if !command.is_empty() {
        return format!("Run: {}", clean(command, 200));
    }
    let ((raw, _), its) = (raw(call), text(call, "kind"));
    let first = |k: &str| strings(raw, k).into_iter().next();
    if let (true, Some(at)) = (kind == LOOK_UP, first("url").or_else(|| first("query"))) {
        return format!("Look up {}", clean(at, 200));
    }
    if let (Some("search"), Some(what)) = (its, first("pattern")) {
        return format!("Search for {}", clean(what, 200));
    }
    let paths = paths_of(call, root);
    let verb = match kind {
        WRITE_FILES => "Change",
        DELETE if its == Some("edit") => "Change and delete",
        DELETE => "Delete",
        _ if its == Some("search") => "Search",
        _ => "Read",
    };
    if !paths.is_empty() && [WRITE_FILES, DELETE, READ_FILES].contains(&kind) {
        let some = paths.iter().take(3).map(|p| clean(&short(p, root), 200));
        let mut what = some.collect::<Vec<_>>().join(", ");
        if paths.len() > 3 {
            what += &format!(" and {} more", paths.len() - 3);
        }
        let what = if what == "." { "the folder" } else { &what };
        return format!("{verb} {what}");
    }
    let said = ["title", "name"].map(|k| clean(text(call, k).unwrap_or_default(), 200));
    let said = said.into_iter().find(|s| !s.is_empty());
    said.unwrap_or_else(|| "Use a tool".into())
}

/// About how much memory the text in `v` takes.
fn bytes(v: &Value) -> usize {
    match v {
        Value::String(s) => s.len(),
        Value::Array(a) => a.iter().map(|v| 32 + bytes(v)).sum(),
        Value::Object(o) => o.iter().map(|(k, v)| 64 + k.len() + bytes(v)).sum(),
        _ => 0,
    }
}

/// What a step printed.
fn output(call: &Args) -> String {
    let all = list(call, "content").iter();
    let all = all.filter(|c| c["type"] == "content");
    let texts = all.filter_map(|c| c["content"]["text"].as_str());
    texts.collect::<Vec<_>>().join("\n")
}

// -- the client -----------------------------------------------------------------------------------

/// How long it may take over things, and the bytes of one message.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// initialize, and session/new
    pub start: Duration,
    /// nothing from the agent, no model call running and nobody being asked
    pub idle: Duration,
    /// the same while a tool runs
    pub tool_idle: Duration,
    pub line: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            start: Duration::from_secs(90),
            idle: Duration::from_secs(300),
            tool_idle: crate::code::sandbox::TIMEOUT,
            line: 32 << 20,
        }
    }
}

/// Whether the agent may do what the call says, or why not. It may wait for the owner; it is asked
/// one thing at a time.
pub(crate) type Permit = Arc<dyn Fn(&Args) -> Result<(), String> + Send + Sync>;

/// Called with what `tree::watch` needs to know, once the agent runs.
pub(super) type Started = Box<dyn Fn(&str)>;

/// What reaches the thread that runs the client.
enum Msg {
    Line(Vec<u8>),
    TooLong,
    End,
    Answer(Box<Answer>),
}

struct Answer {
    params: Args,
    id: Value,
    cid: String,
    call: Args,
    said: Result<(), String>,
}

/// One agent process and one prompt.
pub(crate) struct Client {
    pub name: String,
    pub root: PathBuf,
    pub owner: Arc<dyn Owner>,
    pub permit: Permit,
    pub stop: Stop,
    pub limits: Limits,
    /// a PID namespace of its own ends all of its processes with it
    pub own_namespace: bool,
    /// (is a model call running, when the newest one began): a slow model is not taken for a hang
    pub busy: Box<dyn Fn() -> (bool, Option<Instant>)>,
    /// called before the prompt is sent, to stop there
    pub ready: Box<dyn Fn() -> Result<(), Halt>>,
    pub started: Started,
    /// the agent asks about an edit under the same id it reports the edit with, so a finished edit
    /// that was never allowed means it ignored its settings, and the run ends
    pub asks_first: bool,
    /// a tool call as it is read here, where that isn't as it came
    pub translate: fn(&Args, &str) -> Option<Args>,
    /// for `translate` (outside.rs)
    pub mark: String,
    /// how the names of the tools start whose steps Brahma shows itself (door.rs)
    pub shown_by_us: &'static [&'static str],
    /// the reply so far
    pub text: String,
    size: usize,
    session: Option<String>,
    /// what is known of each tool call, and since when; `order` is how they came
    calls: HashMap<String, (Instant, Args)>,
    order: Vec<String>,
    /// bytes of text in `calls`
    kept: usize,
    shown: HashMap<String, Value>,
    diffs: HashMap<String, String>,
    allowed: HashSet<String>,
    refused: HashMap<String, String>,
    garbage: usize,
    errors: Arc<Mutex<Vec<u8>>>,
    ids: u64,
    /// waiting permission requests, the first being asked
    asks: VecDeque<(Value, Args)>,
    into: SyncSender<Msg>,
    from: Receiver<Msg>,
    /// to the agent's stdin
    out: Option<Sender<Value>>,
    heard: Instant,
    tree: Option<Tree>,
}

impl Client {
    pub fn new(
        name: &str,
        root: &Path,
        owner: Arc<dyn Owner>,
        permit: Permit,
        stop: Stop,
    ) -> Client {
        let (into, from) = mpsc::sync_channel(MAX_WAITING);
        Client {
            name: name.into(),
            root: root.into(),
            owner,
            permit,
            stop,
            limits: Limits::default(),
            own_namespace: false,
            busy: Box::new(|| (false, None)),
            ready: Box::new(|| Ok(())),
            started: Box::new(|_| ()),
            asks_first: false,
            translate: |_, _| None,
            mark: String::new(),
            shown_by_us: &[],
            text: String::new(),
            size: 0,
            session: None,
            calls: HashMap::new(),
            order: Vec::new(),
            kept: 0,
            shown: HashMap::new(),
            diffs: HashMap::new(),
            allowed: HashSet::new(),
            refused: HashMap::new(),
            garbage: 0,
            errors: Arc::default(),
            ids: 0,
            asks: VecDeque::new(),
            into,
            from,
            out: None,
            heard: Instant::now(),
            tree: None,
        }
    }

    /// Send `prompt` and wait for the end of the reply, which is in `text`. The agent and all its
    /// processes are gone when this returns.
    pub fn run(
        &mut self,
        argv: &[String],
        env: &[(OsString, OsString)],
        prompt: &str,
    ) -> Result<(), Halt> {
        let started = Tree::start(argv, env, &self.root, self.own_namespace);
        let (tree, pipes) = started.map_err(|e| {
            Halt::Fail(format!("{} could not be started: {}", self.name, plain(&e)))
        })?;
        (self.started)(&tree.told());
        self.tree = Some(tree);
        let (out, lines) = mpsc::channel();
        self.out = Some(out);
        let (into, limit, errors) = (self.into.clone(), self.limits.line, self.errors.clone());
        std::thread::spawn(move || write_lines(pipes.stdin, lines));
        std::thread::spawn(move || read_lines(pipes.stdout, limit, into));
        std::thread::spawn(move || {
            let (mut from, mut buf) = (pipes.stderr, [0; 16 << 10]);
            while let Ok(n @ 1..) = from.read(&mut buf) {
                let mut e = held(&errors);
                e.extend(&buf[..n]);
                let over = e.len().saturating_sub(8000);
                e.drain(..over);
            }
        });
        let mut done = self.talk(prompt);
        if done == Err(Halt::Stopped) {
            self.cancel();
        }
        let settled = self.settle(if done.is_ok() { "done" } else { "failed" }, Instant::now());
        done = done.and(settled);
        self.out = None;
        self.tree = None; // which ends it
        done
    }

    fn talk(&mut self, prompt: &str) -> Result<(), Halt> {
        let (name, start) = (self.name.clone(), Some(self.limits.start));
        let hello = json!({
            "protocolVersion": PROTOCOL,
            "clientInfo": {"name": "brahma", "title": "Brahma", "version": "1"},
            "clientCapabilities": {
                "fs": {"readTextFile": false, "writeTextFile": false}, "terminal": false}});
        let hello = self.call("initialize", hello, start)?;
        if hello.get("protocolVersion") != Some(&PROTOCOL.into()) {
            return Halt::fail(format!(
                "{name} speaks another version of the agent protocol. Update Brahma or {name}."
            ));
        }
        let session = json!({"cwd": self.root.to_string_lossy(), "mcpServers": []});
        let session = self.call("session/new", session, start)?;
        let Some(session) = text(&session, "sessionId").filter(|s| !s.is_empty()) else {
            return Halt::fail(format!("{name} did not start: it opened no session."));
        };
        (self.ready)()?;
        self.session = Some(session.into());
        let prompt = json!({"sessionId": session, "prompt": [{"type": "text", "text": prompt}]});
        let done = self.call("session/prompt", prompt, None)?;
        let why = match text(&done, "stopReason").unwrap_or_default() {
            "max_tokens" => "ran out of room for its reply",
            "refusal" => "declined to go on",
            "max_turn_requests" => "reached its step limit",
            "cancelled" => "cancelled the job itself",
            _ => return Ok(()),
        };
        Halt::fail(format!("{name} {why}."))
    }

    fn send(&self, mut m: Value) {
        m["jsonrpc"] = "2.0".into();
        if let Some(out) = &self.out {
            let _ = out.send(m);
        }
    }

    /// Send a request and handle what arrives until its answer. Without `limit`: the idle limits.
    fn call(&mut self, method: &str, params: Value, limit: Option<Duration>) -> Result<Args, Halt> {
        self.ids += 1;
        let id = self.ids;
        self.send(json!({"id": id, "method": method, "params": params}));
        let t0 = Instant::now();
        self.heard = t0;
        loop {
            self.stop.check()?;
            if let Some(t) = &mut self.tree {
                t.look(Duration::from_secs(1), Duration::from_secs(2));
            }
            let (now, (thinking, asked)) = (Instant::now(), (self.busy)());
            if thinking || !self.asks.is_empty() {
                self.heard = now;
            }
            // Hermes reports the start of a read or an edit and not its end: it is over once the
            // model is asked again
            if let (false, true, Some(asked)) = (self.asks_first, self.asks.is_empty(), asked) {
                self.settle("done", asked)?;
            }
            let (name, quiet) = (&self.name, now.duration_since(self.heard));
            let most = match self.calls.values().any(|(_, c)| open(c)) {
                true => self.limits.tool_idle,
                false => self.limits.idle,
            };
            match limit {
                Some(l) if now - t0 > l => {
                    return Halt::fail(format!("{name} did not start: it gave no answer."))
                }
                None if quiet > most => {
                    return Halt::fail(format!("{name} stopped answering, so Brahma ended it."))
                }
                _ => {}
            }
            let line = match self.from.recv_timeout(TICK) {
                Err(RecvTimeoutError::Timeout) => continue,
                Ok(Msg::Answer(a)) => {
                    self.answered(*a)?;
                    continue;
                }
                Ok(Msg::TooLong) => {
                    return Halt::fail(format!(
                        "{name} sent a message that is too long, so Brahma ended it."
                    ))
                }
                Ok(Msg::End) | Err(_) => return Err(Halt::Fail(self.ended())),
                Ok(Msg::Line(line)) => line,
            };
            let Some(mut m) = self.parse(&line)? else {
                continue;
            };
            self.heard = Instant::now();
            if m.contains_key("method") {
                self.incoming(m)?;
            } else if m.get("id").and_then(Value::as_u64) == Some(id) {
                if let Some(e) = m.get("error").filter(|e| !e.is_null()) {
                    let said = [&e["data"]["message"], &e["data"]["details"], &e["message"]];
                    let mut said = said.into_iter().filter_map(Value::as_str);
                    let said = said.find(|s| !s.is_empty()).unwrap_or("no reason given");
                    let said = clean(said, 400);
                    return Halt::fail(format!("{} reported an error: {said}", self.name));
                }
                return Ok(match m.remove("result") {
                    Some(Value::Object(r)) => r,
                    _ => Args::new(),
                });
            }
        }
    }

    fn parse(&mut self, line: &[u8]) -> Result<Option<Args>, Halt> {
        if line.trim_ascii().is_empty() {
            return Ok(None);
        }
        match parse_json(line) {
            Some(Value::Object(m)) if text(&m, "jsonrpc") == Some("2.0") => return Ok(Some(m)),
            _ => self.garbage += 1,
        }
        match self.garbage > MAX_GARBAGE {
            false => Ok(None),
            true => Halt::fail(format!(
                "{} sent output Brahma can't read, so Brahma ended it.",
                self.name
            )),
        }
    }

    fn ended(&mut self) -> String {
        let code = self
            .tree
            .as_mut()
            .and_then(|t| t.wait(Duration::from_secs(1)));
        let Some(code) = code else {
            return format!("{} closed its connection before it was done.", self.name);
        };
        std::thread::sleep(TICK); // the last of stderr
        let errors = String::from_utf8_lossy(&held(&self.errors)).into_owned();
        let last = errors.lines().rfind(|l| !l.trim().is_empty());
        let last = last.map(|l| format!(" Its last words: {}", clean(l, 300)));
        let last = last.unwrap_or_default();
        format!(
            "{} ended before it was done (exit code {code}).{last}",
            self.name
        )
    }

    // what the agent sends

    fn incoming(&mut self, mut m: Args) -> Result<(), Halt> {
        let id = m.remove("id");
        let params = match m.remove("params") {
            Some(Value::Object(p)) => p,
            _ => Args::new(),
        };
        let ours = self.session.is_some() && text(&params, "sessionId") == self.session.as_deref();
        match (text(&m, "method").unwrap_or_default(), id) {
            ("session/update", None) if ours => {
                if let Some(Value::Object(u)) = params.get("update") {
                    self.update(u)?;
                }
            }
            (_, None) => {}
            ("session/request_permission", Some(id)) if ours => {
                self.asks.push_back((id, params));
                if self.asks.len() == 1 {
                    self.ask_next()?;
                }
            }
            ("session/request_permission", Some(id)) => {
                self.send(json!({"id": id, "result": {"outcome": {"outcome": "cancelled"}}}))
            }
            (_, Some(id)) => self
                .send(json!({"id": id, "error": {"code": -32601, "message": "Method not found"}})),
        }
        Ok(())
    }

    fn update(&mut self, u: &Args) -> Result<(), Halt> {
        match text(u, "sessionUpdate") {
            Some("agent_message_chunk") => {
                let mut t = u.get("content").and_then(|c| c["text"].as_str());
                if self.text.is_empty() {
                    t = t.map(|t| t.trim_start_matches('\n'));
                }
                let t = cut(t.unwrap_or_default(), MAX_TEXT - self.size);
                if !t.is_empty() {
                    self.size += t.chars().count();
                    self.text += t;
                    self.owner.emit(json!({"type": "text", "delta": t}));
                }
            }
            Some("tool_call" | "tool_call_update") => {
                let known = |c: &&str| self.calls.contains_key(*c) || self.calls.len() < MAX_CALLS;
                if let Some(cid) = text(u, "toolCallId").filter(known) {
                    self.merge(cid, u)?;
                    self.step(cid, None)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Add what `u` says to what is known of the call.
    fn merge(&mut self, cid: &str, u: &Args) -> Result<(), Halt> {
        const KEYS: [&str; 7] = [
            "title",
            "name",
            "kind",
            "status",
            "content",
            "locations",
            "rawInput",
        ];
        let (_, c) = self.calls.entry(cid.into()).or_insert_with(|| {
            self.order.push(cid.into());
            let new = Args::from_iter([("status".to_string(), "pending".into())]);
            self.kept += "pending".len();
            (Instant::now(), new)
        });
        for k in KEYS {
            let v = u
                .get(k)
                .filter(|v| !v.is_null() && !(k == "rawInput" && empty(v)));
            if let Some(v) = v {
                self.kept += bytes(v);
                let old = c.insert(k.into(), v.clone());
                self.kept -= old.as_ref().map_or(0, bytes);
            }
        }
        match self.kept > MAX_KEPT {
            false => Ok(()),
            true => Halt::fail(format!(
                "{} sent more than Brahma can hold, so Brahma ended it.",
                self.name
            )),
        }
    }

    fn step(&mut self, cid: &str, state: Option<&str>) -> Result<(), Halt> {
        let Some((_, call)) = self.calls.get(cid) else {
            return Ok(());
        };
        let call = (self.translate)(call, &self.mark).map_or(Cow::Borrowed(call), Cow::Owned);
        let ev = self.event(cid, &call, state)?;
        self.show(cid, ev);
        Ok(())
    }

    fn show(&mut self, cid: &str, ev: Option<Value>) {
        let Some(ev) = ev.filter(|e| self.shown.get(cid) != Some(e)) else {
            return;
        };
        if let Some(d) = ev["diff"].as_str() {
            self.diffs.insert(cid.into(), d.into());
        }
        self.shown.insert(cid.into(), ev.clone());
        self.owner.emit(ev);
    }

    /// The step as the chat shows it. None: it isn't shown.
    fn event(&self, cid: &str, call: &Args, state: Option<&str>) -> Result<Option<Value>, Halt> {
        let status = text(call, "status").unwrap_or_default();
        let said = |k: &&str| call.get(*k).is_some_and(|v| !empty(v));
        let said = ["rawInput", "locations", "content"].iter().any(said);
        if state.is_none() && status == "pending" && !said {
            return Ok(None); // the model is still writing the call
        }
        let kind = kind_of(call);
        let title = text(call, "title").unwrap_or_default();
        let ours = self.shown_by_us.iter().any(|a| title.starts_with(a));
        if ours && kind == OTHER && state != Some("refused") {
            return Ok(None);
        }
        let mut state = state.unwrap_or(match status {
            "completed" => "done",
            "failed" => "failed",
            _ => "running",
        });
        let edit = text(call, "kind") == Some("edit");
        if self.refused.contains_key(cid) {
            state = "refused";
        } else if self.asks_first && state == "done" && edit && !self.allowed.contains(cid) {
            return Halt::fail(format!(
                "{} changed a file without asking, so Brahma stopped it.",
                self.name
            ));
        }
        let tool = ["name", "kind"].map(|k| clean(text(call, k).unwrap_or_default(), 80));
        let tool = tool.into_iter().find(|t| !t.is_empty());
        let mut ev = json!({
            "type": "step", "id": clean(cid, 100), "title": title_of(call, kind, &self.root),
            "tool": tool.unwrap_or_else(|| "other".into()), "kind": kind, "state": state});
        if let Some(p) = paths_of(call, &self.root).first() {
            ev["target"] = p.to_string_lossy().into();
        }
        let detail = match (self.refused.get(cid), state) {
            (Some(why), _) => why.clone(),
            (None, "running") => String::new(),
            _ => clean_lines(&output(call), MAX_DETAIL),
        };
        if !detail.is_empty() {
            ev["detail"] = detail.into();
        }
        let diff = Some(diff_of(call, &self.root)).filter(|d| !d.is_empty());
        if let Some(diff) = diff.or_else(|| self.diffs.get(cid).cloned()) {
            ev["diff"] = diff.into();
        }
        Ok(Some(ev))
    }

    /// The calls that began before `before` are over.
    fn settle(&mut self, state: &str, before: Instant) -> Result<(), Halt> {
        let mut over = Vec::new();
        for cid in &self.order {
            if let Some((began, c)) = self.calls.get_mut(cid) {
                if open(c) && *began < before {
                    let status = if state == "done" {
                        "completed"
                    } else {
                        "failed"
                    };
                    c.insert("status".into(), status.into());
                    over.push(cid.clone());
                }
            }
        }
        for cid in over
            .iter()
            .filter(|c| self.shown.contains_key(*c))
            .cloned()
            .collect::<Vec<_>>()
        {
            self.step(&cid, Some(state))?;
        }
        Ok(())
    }

    // permissions

    fn ask_next(&mut self) -> Result<(), Halt> {
        let Some((id, params)) = self.asks.front().cloned() else {
            return Ok(());
        };
        let none = Args::new();
        let asked = params.get("toolCall").and_then(Value::as_object);
        let asked = asked.unwrap_or(&none);
        let mut cid = match text(asked, "toolCallId") {
            Some(c) => c.to_string(),
            None => format!("ask-{id}"),
        };
        if !self.calls.contains_key(&cid) && text(asked, "kind") == Some("edit") {
            // Hermes asks about an edit under another id
            let its = paths_of(asked, &self.root);
            let same = |k: &&String| {
                let (Some((_, c)), k) = (self.calls.get(*k), *k) else {
                    return false;
                };
                let new = !self.allowed.contains(k) && !self.refused.contains_key(k);
                let at = || paths_of(c, &self.root);
                new && open(c)
                    && text(c, "kind") == Some("edit")
                    && (at().is_empty() || at() == its)
            };
            if let Some(k) = self.order.iter().rev().find(same) {
                cid = k.clone();
            }
        }
        let known = self.calls.get(&cid);
        let mut call = known.map(|(_, c)| c.clone()).unwrap_or_default();
        let said = asked.iter().filter(|(_, v)| !empty(v));
        call.extend(said.map(|(k, v)| (k.clone(), v.clone())));
        let call = (self.translate)(&call, &self.mark).unwrap_or(call);
        if known.is_some() {
            // shows the diff the owner is about to be asked about
            let more = asked.iter().filter(|(k, v)| {
                ["content", "locations", "rawInput"].contains(&k.as_str()) && !empty(v)
            });
            let more = more.map(|(k, v)| (k.clone(), v.clone())).collect();
            self.merge(&cid, &more)?;
            self.step(&cid, None)?;
        }
        let (into, permit) = (self.into.clone(), self.permit.clone());
        std::thread::spawn(move || {
            // a failed question is a no
            let ask = std::panic::AssertUnwindSafe(|| permit(&call));
            let said = std::panic::catch_unwind(ask);
            let said = said.unwrap_or_else(|_| Err("Brahma could not ask.".into()));
            let _ = into.send(Msg::Answer(Box::new(Answer {
                params,
                id,
                cid,
                call,
                said,
            })));
        });
        Ok(())
    }

    fn answered(&mut self, a: Answer) -> Result<(), Halt> {
        self.asks.pop_front();
        let options = list(&a.params, "options");
        let pick = |kinds: &[&str]| {
            let of = |k: &&str| {
                let mut those = options.iter().filter(|o| o["kind"] == **k);
                those.find_map(|o| o["optionId"].as_str())
            };
            kinds.iter().find_map(of)
        };
        let mut said = a.said;
        let mut option = None;
        if said.is_ok() {
            option = pick(&["allow_once"]);
            if option.is_none() {
                // never "always": the agent would stop asking
                said = Err(format!("{} offered no one-time yes.", self.name));
            }
        }
        match said {
            Ok(()) => {
                self.allowed.insert(a.cid);
            }
            Err(why) => {
                option = pick(&["reject_once", "reject_always"]);
                self.refused.insert(a.cid.clone(), why);
                if self.calls.contains_key(&a.cid) {
                    self.step(&a.cid, Some("refused"))?;
                } else {
                    let ev = self.event(&a.cid, &a.call, Some("refused"))?;
                    self.show(&a.cid, ev);
                }
            }
        }
        let outcome = match option {
            Some(o) => json!({"outcome": "selected", "optionId": o}),
            None => json!({"outcome": "cancelled"}),
        };
        self.send(json!({"id": a.id, "result": {"outcome": outcome}}));
        self.heard = Instant::now();
        self.ask_next()
    }

    /// The spec's cancel: tell the agent, answer what it is asking, and give it a moment.
    fn cancel(&mut self) {
        let Some(session) = &self.session else {
            return;
        };
        self.send(json!({"method": "session/cancel", "params": {"sessionId": session}}));
        for (id, _) in &self.asks {
            self.send(json!({"id": id, "result": {"outcome": {"outcome": "cancelled"}}}));
        }
        let end = Instant::now() + CANCEL;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            match self.from.recv_timeout(left) {
                Ok(Msg::Line(l)) => match self.parse(&l) {
                    Ok(Some(m)) if m.get("id") == Some(&self.ids.into()) => return,
                    Ok(_) => {}
                    Err(_) => return,
                },
                Ok(Msg::Answer(_)) => {}
                Ok(Msg::TooLong | Msg::End) | Err(_) => return,
            }
        }
    }
}

/// The call isn't over, as far as the agent said.
fn open(call: &Args) -> bool {
    matches!(text(call, "status"), Some("pending" | "in_progress"))
}

/// Why the system refused, without the number.
pub(crate) fn plain(e: &std::io::Error) -> String {
    let s = e.to_string();
    s.split(" (os error").next().unwrap_or_default().into()
}

fn read_lines(from: ChildStdout, limit: usize, into: SyncSender<Msg>) {
    let mut from = BufReader::new(from);
    loop {
        let mut line = Vec::new();
        let most = limit as u64 + 1;
        match from.by_ref().take(most).read_until(b'\n', &mut line) {
            Ok(1..) if line.len() > limit => {
                let _ = into.send(Msg::TooLong);
                return;
            }
            Ok(1..) => {
                if into.send(Msg::Line(line)).is_err() {
                    return;
                }
            }
            _ => break,
        }
    }
    let _ = into.send(Msg::End);
}

/// On its own thread: an agent that stops reading can't block Stop.
fn write_lines(mut to: ChildStdin, lines: Receiver<Value>) {
    for m in lines {
        if to.write_all(format!("{m}\n").as_bytes()).is_err() || to.flush().is_err() {
            return;
        }
    }
}
