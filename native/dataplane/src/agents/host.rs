// SPDX-License-Identifier: AGPL-3.0-only
//! The runs (docs/agents.md). Each is one thread with its events, the question it waits on, and a
//! journal of the files it changed.
//!
//! A run is kept in ~/.brahma/agents/runs/<id>/ (0700): events.jsonl, and undo.json with the files
//! as they were. So after this process dies, the page still gets the events and an end, and Undo
//! still works.

use super::acp::realpath;
use super::hands::{self, Hands};
use super::loops::{with_picture, LookUp, Talk};
use super::model::Model;
use super::tools::{check_folder, Toolbox};
use super::{cut, held, outside, permit, shown, state_dir, Choice, Halt, Owner, Question, Stop};
use crate::auth::{make_private_dir, token_hex, write_private};
use crate::chatapi::context;
use crate::chatapi::senses::{self, NodeAsk};
use crate::chatapi::speak::Splitter;
use crate::code::paths::resolve;
use crate::connectors::Connectors;
use brahma_media::extract::Extractor;
use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{self, Write as _};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// One events request waits at most this long.
pub const POLL: Duration = Duration::from_secs(25);
/// After a first event, to answer with a few tokens at once.
const GATHER: Duration = Duration::from_millis(30);
/// A question nobody answers ends the run.
const ASK_WAIT: Duration = Duration::from_secs(1800);
/// How often a wait looks at Stop.
const LOOK: Duration = Duration::from_millis(100);
/// For a stopped run's programs to end.
const LEAVE: Duration = Duration::from_secs(3);
pub const MAX_RUNS: usize = 4;
pub const KEEP_RUNS: usize = 20;
/// A larger file is not changed: it could not be put back.
const KEEP_FILE: u64 = 100 << 20;
/// What `outside::run` kept, to put back.
const OUTSIDE_UNDO: &str = "outside.json";
/// The originals, which that names.
const OUTSIDE_FILES: &str = "outside";
const OUTSIDE: [(&str, &str); 2] = [("hermes", "Hermes"), ("opencode", "OpenCode")];

/// A request that is wrong: the HTTP status and what to say.
#[derive(Debug, Clone, PartialEq)]
pub struct Bad(pub u16, pub String);

fn bad<T>(status: u16, why: impl Into<String>) -> Result<T, Bad> {
    Err(Bad(status, why.into()))
}

/// What is at `path`: null for nothing, else its contents' SHA-256.
fn digest(path: &Path) -> Value {
    let sum = || {
        let (mut sum, mut from) = (Sha256::new(), File::open(path)?);
        io::copy(&mut from, &mut sum)?;
        Ok::<_, io::Error>(hex::encode(sum.finalize()))
    };
    match sum() {
        Ok(d) => d.into(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Value::Null,
        Err(_) => "unreadable".into(),
    }
}

/// Copy a file with its permissions and its time.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    std::fs::copy(from, to)?;
    if let Ok(at) = from.metadata().and_then(|m| m.modified()) {
        let _ = File::options().write(true).open(to)?.set_modified(at);
    }
    Ok(())
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

// -- undo -----------------------------------------------------------------------------------------

/// The files a run changed, as they were before it: {path: {kept: a copy's name, or made: the
/// folders made for it, after: what the run left there}}.
pub struct Journal {
    folder: PathBuf,
    at: PathBuf,
    files: Map<String, Value>,
}

impl Journal {
    fn new(folder: &Path, at: &Path) -> Journal {
        let files = match read_json(&at.join("undo.json")) {
            Some(Value::Object(m)) => m,
            _ => Map::new(),
        };
        Journal {
            folder: folder.into(),
            at: at.into(),
            files,
        }
    }

    fn save(&self) -> io::Result<()> {
        let doc = json!(self.files).to_string();
        write_private(&self.at.join("undo.json"), doc.as_bytes())
    }

    fn kept(&self, rec: &Value) -> Option<PathBuf> {
        rec["kept"].as_str().map(|name| self.at.join(name))
    }

    /// Keep `full` (a real path in the folder) before its first change.
    pub fn before(&mut self, full: &Path) -> Result<(), String> {
        let rel = shown(full, &self.folder);
        if self.files.contains_key(&rel) {
            return Ok(());
        }
        let rec = if full.is_file() {
            let size = full.metadata().map_or(0, |m| m.len());
            if size > KEEP_FILE {
                return Err(format!(
                    "{rel} is over {} MB: too large to put back, so it is not changed",
                    KEEP_FILE >> 20
                ));
            }
            let name = format!("file-{}", self.files.len());
            copy(full, &self.at.join(&name)).map_err(|e| e.to_string())?;
            json!({ "kept": name })
        } else {
            // folders the write is about to make
            let up = full.ancestors().skip(1);
            let new = up.take_while(|d| d.symlink_metadata().is_err());
            let new: Value = new.map(|d| shown(d, &self.folder)).collect();
            json!({ "made": new })
        };
        self.files.insert(rel, rec);
        self.save().map_err(|e| e.to_string())
    }

    pub fn after(&mut self, full: &Path) -> Result<(), String> {
        if let Some(rec) = self.files.get_mut(&shown(full, &self.folder)) {
            rec["after"] = digest(full);
            self.save().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn changed(&self) -> Vec<String> {
        let is = |rec: &Value| {
            let was = self.kept(rec).map_or(Value::Null, |k| digest(&k));
            rec.get("after") != Some(&was)
        };
        let all = self.files.iter().filter(|(_, rec)| is(rec));
        let mut out: Vec<String> = all.map(|(rel, _)| rel.clone()).collect();
        out.sort();
        out
    }

    /// Put every file back, except one somebody changed since: {restored, kept}.
    pub fn undo(&mut self) -> io::Result<Value> {
        let (mut restored, mut left) = (Vec::new(), Vec::new());
        for rel in self.changed() {
            match self.put_back(&rel) {
                Ok(now) => {
                    self.files[&rel]["after"] = now;
                    restored.push(rel);
                }
                Err(why) => {
                    log::info!("agents: {rel} was not put back: {why}");
                    left.push(rel);
                }
            }
        }
        self.save()?;
        Ok(json!({"restored": restored, "kept": left}))
    }

    fn put_back(&self, rel: &str) -> Result<Value, String> {
        let e = |e: io::Error| e.to_string();
        let (rec, at) = (&self.files[rel], resolve(&self.folder, rel)?);
        let since = rec.get("after").is_some_and(|a| *a != digest(&at.full));
        if at.rel != rel || since {
            return Err("it was changed since".into());
        }
        if let Some(kept) = self.kept(rec) {
            std::fs::create_dir_all(at.full.parent().unwrap_or(&self.folder)).map_err(e)?;
            copy(&kept, &at.full).map_err(e)?;
        } else if at.full.symlink_metadata().is_ok() {
            std::fs::remove_file(&at.full).map_err(e)?;
        }
        let made = rec["made"].as_array().into_iter().flatten();
        for d in made.filter_map(Value::as_str) {
            if std::fs::remove_dir(self.folder.join(d)).is_err() {
                break; // something else is in it
            }
        }
        Ok(digest(&at.full))
    }
}

// -- a run ----------------------------------------------------------------------------------------

#[derive(Default)]
struct State {
    events: Vec<Value>,
    done: bool,
    /// one question at a time
    asking: bool,
    question: Option<Open>,
    log: Option<File>,
    /// cuts the text into the pieces a page that speaks the reply says
    speech: Option<Splitter>,
}

struct Open {
    ask: String,
    always: bool,
    answer: Option<Choice>,
}

impl State {
    /// `ev`, then what of the text can be said by now. What was written before a step, a question
    /// or the end is said before it.
    fn emit(&mut self, ev: Value) {
        if self.done {
            return;
        }
        if ev["type"] == "text" {
            let text = ev["delta"].as_str().unwrap_or_default().to_owned();
            self.put(ev);
            let pieces = self.speech.as_mut().map(|s| s.feed(&text));
            self.say(pieces);
        } else {
            let pieces = self.speech.as_mut().map(Splitter::flush);
            self.say(pieces);
            self.put(ev);
        }
    }

    fn say(&mut self, pieces: Option<Vec<String>>) {
        for text in pieces.into_iter().flatten() {
            self.put(json!({"type": "say", "text": text}));
        }
    }

    fn put(&mut self, mut ev: Value) {
        ev["n"] = (self.events.len() + 1).into();
        ev["t"] = ((crate::auth::now() * 1000.0).round() / 1000.0).into();
        if let Some(log) = &mut self.log {
            if let Err(e) = writeln!(log, "{ev}") {
                log::warn!("agents: a run's events are not kept: {e}");
            }
        }
        self.events.push(ev);
    }
}

pub struct Run {
    pub id: String,
    home: PathBuf,
    folder: Option<PathBuf>,
    dir: PathBuf,
    state: Mutex<State>,
    news: Condvar,
    stop: Stop,
    started: Instant,
    /// seconds of it before this process
    spent: f64,
    journal: Option<Mutex<Journal>>,
}

impl Run {
    fn at(home: &Path, id: &str, folder: Option<PathBuf>, spent: f64, state: State) -> Run {
        let dir = runs(home).join(id);
        Run {
            id: id.into(),
            home: home.into(),
            journal: folder.as_ref().map(|f| Journal::new(f, &dir).into()),
            folder,
            dir,
            state: state.into(),
            news: Condvar::new(),
            stop: Stop::default(),
            started: Instant::now(),
            spent,
        }
    }

    fn create(home: &Path, folder: Option<PathBuf>) -> io::Result<Run> {
        let id = token_hex(12);
        let dir = runs(home).join(&id);
        make_private_dir(&dir)?;
        let doc = json!({ "folder": folder.as_ref().map(|f| f.to_string_lossy()) });
        write_private(&dir.join("run.json"), doc.to_string().as_bytes())?;
        write_private(&dir.join("events.jsonl"), b"")?;
        let state = State {
            log: Some(
                File::options()
                    .append(true)
                    .open(dir.join("events.jsonl"))?,
            ),
            ..State::default()
        };
        Ok(Run::at(home, &id, folder, 0.0, state))
    }

    /// A run of an earlier process, from its files. One that had not ended ended with it.
    fn load(home: &Path, id: &str) -> Option<Run> {
        let dir = runs(home).join(id);
        let folder = read_json(&dir.join("run.json"))?;
        let folder = folder.get("folder")?.as_str().map(PathBuf::from);
        let raw = std::fs::read(dir.join("events.jsonl")).ok()?;
        // the line it was writing when it died can't be read
        let lines = raw.split(|&b| b == b'\n');
        let events: Vec<Value> = lines
            .filter_map(|l| serde_json::from_slice(l).ok())
            .collect();
        let done = events.last().is_some_and(|e| e["type"] == "done");
        let time = |e: Option<&Value>| e.and_then(|e| e["t"].as_f64()).unwrap_or(0.0);
        let spent = time(events.last()) - time(events.first());
        let state = State {
            events,
            done,
            ..State::default()
        };
        let run = Run::at(home, id, folder, spent, state);
        if !done {
            let log = File::options().append(true).open(dir.join("events.jsonl"));
            let mut log = log.ok()?;
            let _ = log.write_all(b"\n");
            held(&run.state).log = Some(log);
            let why = "Stopped: the part of the app that runs tools was restarted.";
            run.emit(json!({"type": "error", "message": why}));
            let mut more = Vec::new();
            let out = outside::cut_short(&run.dir.join(OUTSIDE_FILES));
            if let Err(Halt::Fail(why)) = run.took(out, &mut more) {
                run.emit(json!({"type": "error", "message": why}));
            }
            run.finish(more);
        }
        Some(run)
    }

    pub fn is_done(&self) -> bool {
        held(&self.state).done
    }

    /// The last event. `more`: changed files an outside agent named, some maybe without a kept
    /// copy.
    fn finish(&self, more: Vec<String>) {
        let mine = self.journal.as_ref().map(|j| held(j).changed());
        let mine = mine.unwrap_or_default();
        let undo = !mine.is_empty() || self.dir.join(OUTSIDE_UNDO).exists();
        let changed: BTreeSet<String> = mine.into_iter().chain(more).collect();
        let seconds = self.spent + self.started.elapsed().as_secs_f64();
        let mut st = held(&self.state);
        let of = |kind: &'static str| st.events.iter().filter(move |e| e["type"] == kind);
        let text: String = of("text").filter_map(|e| e["delta"].as_str()).collect();
        let steps: BTreeSet<&str> = of("step").filter_map(|e| e["id"].as_str()).collect();
        let done = json!({"type": "done", "text": text, "steps": steps.len(), "changed": changed,
                          "undo": undo, "seconds": (seconds * 10.0).round() / 10.0});
        st.emit(done);
        st.done = true;
        st.log = None;
        drop(st);
        self.news.notify_all();
    }

    // -- the owner's side --

    /// Wait on the run's news, until `ready` or `end`.
    fn until<'a>(
        &self,
        mut st: std::sync::MutexGuard<'a, State>,
        end: Instant,
        ready: impl Fn(&State) -> bool,
    ) -> std::sync::MutexGuard<'a, State> {
        while !ready(&st) && !self.stop.is_set() && Instant::now() < end {
            let left = end.saturating_duration_since(Instant::now()).min(LOOK);
            st = match self.news.wait_timeout(st, left) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        st
    }

    /// The events after number `after`, once there are any: {events, next, done}.
    pub fn wait(&self, after: usize, time: Duration) -> Value {
        let end = Instant::now() + time;
        let mut st = held(&self.state);
        while st.events.len() <= after && !st.done {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            st = match self.news.wait_timeout(st, left) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        if !st.done {
            drop(st);
            std::thread::sleep(GATHER);
            st = held(&self.state);
        }
        let events = st.events.get(after..).unwrap_or_default();
        json!({"events": events, "next": st.events.len(), "done": st.done})
    }

    /// What an "always" to this would be remembered for: the folder the owner chose, and only for
    /// what is inside it, or one app.
    fn grants(&self, q: &Question) -> Option<PathBuf> {
        if q.kind == permit::USE_APP {
            return q.scope.map(Path::to_path_buf);
        }
        let folder = self.folder.as_ref()?;
        let inside = permit::beneath(q.scope?, folder);
        (inside && permit::can_remember(&self.home, q.kind)).then(|| folder.clone())
    }

    /// Ask, with `asking` taken.
    fn question(&self, q: &Question) -> Result<Choice, Halt> {
        let grants = self.grants(q);
        let always = grants.is_some() || q.site.is_some();
        let choices = match always {
            true => vec!["once", "always", "no"],
            false => vec!["once", "no"],
        };
        let ask = token_hex(8);
        let mut st = held(&self.state);
        st.question = Some(Open {
            ask: ask.clone(),
            always,
            answer: None,
        });
        let mut ev = json!({"type": "ask", "ask": ask, "kind": q.kind, "title": q.title,
                            "target": q.target.unwrap_or(""), "detail": cut(q.detail, 20_000),
                            "choices": choices});
        if let Some(site) = q.site {
            ev["site"] = site.into();
        }
        st.emit(ev);
        self.news.notify_all();
        let answered = |st: &State| st.question.as_ref().is_some_and(|q| q.answer.is_some());
        st = self.until(st, Instant::now() + ASK_WAIT, answered);
        let said = st.question.take().and_then(|q| q.answer);
        drop(st);
        self.stop.check()?;
        let Some(said) = said else {
            return Halt::fail("Stopped: the question was not answered.");
        };
        if said == Choice::Always {
            let kept = match (q.site, grants) {
                (Some(site), _) => permit::grant_site(&self.home, site),
                (None, Some(target)) => permit::grant(&self.home, q.kind, &target),
                (None, None) => Ok(()),
            };
            kept.map_err(Halt::Fail)?;
        }
        self.emit(json!({"type": "answered", "ask": ask, "choice": word(said)}));
        Ok(said)
    }

    /// The owner's click, from the dashboard's own page (web.rs) and nowhere else.
    pub fn answer(&self, ask: &str, choice: &str) -> Result<(), Bad> {
        let mut st = held(&self.state);
        let open = st.question.as_mut();
        let Some(q) = open.filter(|q| q.ask == ask && q.answer.is_none()) else {
            return bad(409, "that question is not open any more");
        };
        q.answer = Some(match choice {
            "once" => Choice::Once,
            "no" => Choice::No,
            "always" if q.always => Choice::Always,
            "always" => return bad(400, "this is asked every time"),
            _ => return bad(400, "choice is once, always or no"),
        });
        self.news.notify_all();
        Ok(())
    }

    pub fn stop(&self) {
        self.stop.set();
        self.news.notify_all();
    }

    pub fn undo(&self) -> Result<Value, Bad> {
        if !self.is_done() {
            return bad(409, "stop the run first");
        }
        let Some(journal) = &self.journal else {
            return Ok(json!({"restored": [], "kept": []}));
        };
        let mut journal = held(journal); // one undo at a time
        let done = match self.dir.join(OUTSIDE_UNDO) {
            p if p.exists() => self.undo_outside(&p),
            _ => journal.undo(),
        };
        done.or_else(|e| bad(502, format!("the files could not be put back: {e}")))
    }

    /// Put back what Hermes or OpenCode changed, except a file somebody changed since.
    fn undo_outside(&self, at: &Path) -> io::Result<Value> {
        let mut kept: Value = serde_json::from_slice(&std::fs::read(at)?)?;
        let path = |i: &Value| i["path"].as_str().unwrap_or_default().to_string();
        let items = kept["items"].as_array().cloned().unwrap_or_default();
        let same = items.iter();
        let same = same.filter(|i| digest(Path::new(&path(i))) == i["after"]);
        let same: Vec<Value> = same.cloned().collect();
        kept["items"] = same.iter().cloned().collect();
        let failed = outside::put_back(&kept);
        let back = same.iter().map(path).filter(|p| !failed.contains(p));
        let back: BTreeSet<String> = back.collect();
        let left: Vec<Value> = items
            .into_iter()
            .filter(|i| !back.contains(&path(i)))
            .collect();
        let name = |p: &String| self.name(Path::new(p));
        let out = json!({"restored": back.iter().map(name).collect::<Vec<_>>(),
                         "kept": left.iter().map(path).map(|p| name(&p)).collect::<BTreeSet<_>>()});
        kept["items"] = left.into();
        write_private(at, kept.to_string().as_bytes())?;
        Ok(out)
    }

    /// What came of an outside agent's run, kept for undo. `more`: the files it changed.
    fn took(&self, mut out: outside::Outcome, more: &mut Vec<String>) -> Result<(), Halt> {
        let spoke = held(&self.state).events.iter().any(|e| e["type"] == "text");
        if !out.text.is_empty() && !spoke {
            self.emit(json!({"type": "text", "delta": out.text}));
        }
        *more = out.changed.iter().map(|p| self.name(p)).collect();
        let items = out.undo["items"].as_array_mut().filter(|i| !i.is_empty());
        if let Some(items) = items {
            for i in items {
                i["after"] = digest(Path::new(i["path"].as_str().unwrap_or_default()));
            }
            let at = self.dir.join(OUTSIDE_UNDO);
            let kept = write_private(&at, out.undo.to_string().as_bytes());
            kept.map_err(|e| Halt::Fail(format!("The changes can't be undone: {e}")))?;
        }
        Ok(())
    }

    /// A changed file as the chat shows it.
    fn name(&self, p: &Path) -> String {
        shown(p, self.folder.as_deref().unwrap_or(Path::new("")))
    }
}

impl Owner for Run {
    fn emit(&self, event: Value) {
        held(&self.state).emit(event);
        self.news.notify_all();
    }

    fn ask(&self, q: Question) -> Result<Choice, Halt> {
        let far = Instant::now() + ASK_WAIT * 48; // each question ends by itself
        let mut st = self.until(held(&self.state), far, |st| !st.asking);
        self.stop.check()?;
        st.asking = true;
        drop(st);
        let said = self.question(&q);
        held(&self.state).asking = false;
        self.news.notify_all();
        said
    }

    fn taken_back(&self) {
        self.emit(json!({"type": "error", "message": "Stopped: you took the computer back."}));
        self.stop();
    }
}

fn word(c: Choice) -> &'static str {
    match c {
        Choice::Once => "once",
        Choice::Always => "always",
        Choice::No => "no",
    }
}

/// The owner, for an agent that runs its own tools: the same table of permissions. A path is
/// checked where it really is; a command is remembered for the chosen folder only.
struct Guest(Arc<Run>);

impl Owner for Guest {
    fn emit(&self, event: Value) {
        // the other kinds of event are this file's to send
        if ["text", "step", "error"]
            .iter()
            .any(|k| event["type"] == *k)
        {
            self.0.emit(event);
        }
    }

    fn ask(&self, q: Question) -> Result<Choice, Halt> {
        let folder = self.0.folder.as_ref();
        let target = q.target.filter(|t| !t.is_empty());
        let full = match (folder, target) {
            (Some(f), Some(t)) if permit::PER_FOLDER.contains(&q.kind) => {
                Some(realpath(&f.join(t))).filter(|p| q.kind != permit::RUN_COMMANDS || p == f)
            }
            _ => None,
        };
        let scope = full.as_deref();
        match permit::allowed(&self.0.home, q.kind, scope) {
            true => Ok(Choice::Once),
            false => self.0.ask(Question { scope, ..q }),
        }
    }

    fn taken_back(&self) {
        self.0.taken_back();
    }
}

// -- all of them ----------------------------------------------------------------------------------

fn runs(home: &Path) -> PathBuf {
    state_dir(home).join("runs")
}

/// A run asked for.
struct Task {
    agent: String,
    /// the chat: [{role, content}], the user's last
    messages: Vec<Value>,
    model: Option<String>,
    /// the camera look the page made for the last message (senses/look.rs)
    eyes: Option<Value>,
    /// what the microphone heard, when the message asks for it (senses/sound.rs)
    sounds: Option<Value>,
    /// the user talks in Ambient mode: with what was said in the room
    ambient: bool,
    /// what the owner chose to look it up with
    look_up: Option<LookUp>,
}

impl Task {
    fn read(req: &Map<String, Value>) -> Result<Task, Bad> {
        let one = |m: &Value| {
            let role = m["role"]
                .as_str()
                .filter(|r| ["user", "assistant"].contains(r))?;
            Some(json!({"role": role, "content": m["content"].as_str()?}))
        };
        let all = req.get("messages").and_then(Value::as_array);
        let messages: Option<Vec<Value>> = all.and_then(|a| a.iter().map(one).collect());
        let Some(messages) = messages.filter(|m| !m.is_empty()) else {
            return bad(
                400,
                "messages is a list of {role: user or assistant, content}",
            );
        };
        if messages.last().is_some_and(|m| m["role"] != "user") {
            return bad(400, "the last message is the user's");
        }
        let text = |k: &str| req.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
        let agent = text("agent").unwrap_or("brahma");
        if agent != "brahma" && !OUTSIDE.iter().any(|(id, _)| *id == agent) {
            return bad(400, "no such agent");
        }
        if req.get("search").is_some() && (text("search").is_none() || text("connector").is_none())
        {
            return bad(400, "search is what to look up, with the connector to use");
        }
        Ok(Task {
            agent: agent.into(),
            messages,
            model: text("model").map(String::from),
            eyes: req.get("eyes").filter(|e| e.is_object()).cloned(),
            sounds: req.get("sounds").filter(|s| s.is_object()).cloned(),
            ambient: req.get("ambient") == Some(&json!(true)),
            look_up: text("connector").map(|c| LookUp {
                connector: c.into(),
                text: text("search").map(String::from),
                backup: text("backup").map(String::from),
            }),
        })
    }
}

/// The camera and the room's microphone, as the chat page has them.
pub struct Senses {
    pub node: Arc<dyn NodeAsk>,
    /// describes the look's picture where the owner wants that
    pub files: Option<Arc<Extractor>>,
}

impl Senses {
    /// Of a node without them.
    #[cfg(test)]
    pub fn none() -> Senses {
        Senses {
            node: Arc::new(tests::Node::default()),
            files: None,
        }
    }

    /// The chat with what the camera sees, what the microphone heard and what was said in the room
    /// in front of its last message, when the page asked for them and they are on in Settings. The
    /// camera's picture goes with it where the model reads pictures (`sees`).
    async fn add(&self, task: &Task, sees: bool) -> Result<Vec<Value>, String> {
        let (node, mut messages) = (self.node.as_ref(), task.messages.clone());
        let (vision, hearing) = ("perception.vision", "perception.hearing");
        let mut refs = Vec::new();
        refs.extend(task.eyes.is_some().then_some(vision));
        refs.extend((task.ambient || task.sounds.is_some()).then_some(hearing));
        if refs.is_empty() {
            return Ok(messages);
        }
        let on = senses::enabled(node, &refs).await?;
        let on = |part: &str| on.get(part) == Some(&true);
        let (mut items, mut frame) = (Vec::new(), None);
        if let Some(eyes) = task.eyes.as_ref().filter(|_| on(vision)) {
            (items, frame) = senses::eyes(node, self.files.clone(), eyes, sees).await?;
        }
        if let Some(sounds) = task.sounds.as_ref() {
            items.extend(senses::sounds(node, sounds, on(hearing)).await?);
        }
        let count = &context::approx_tokens;
        messages = context::attach_to_messages(&messages, &items, None, count);
        if task.ambient && on(hearing) {
            let (said, minutes) = senses::ambient(node).await?;
            messages = context::with_ambient(&messages, &said, minutes);
        }
        if let (Some(jpeg), Some(last)) = (frame, messages.last_mut()) {
            last["content"] = with_picture(&last["content"], &jpeg);
        }
        Ok(messages)
    }
}

pub struct Host {
    pub home: PathBuf,
    senses: Senses,
    connectors: Arc<Connectors>,
    handle: tokio::runtime::Handle,
    /// of the dashboard, where the model answers, with this launch's key
    port: u16,
    key: String,
    runs: Mutex<HashMap<String, Arc<Run>>>,
}

static HOSTS: Mutex<Vec<Weak<Host>>> = Mutex::new(Vec::new());

/// Stop every run of this process, which is about to end.
pub fn stop_all() {
    let all: Vec<_> = held(&HOSTS).iter().filter_map(Weak::upgrade).collect();
    for host in all {
        host.stop();
    }
}

fn unfinished(runs: &HashMap<String, Arc<Run>>) -> usize {
    runs.values().filter(|r| !r.is_done()).count()
}

impl Host {
    pub fn new(
        home: &Path,
        connectors: Arc<Connectors>,
        senses: Senses,
        handle: tokio::runtime::Handle,
        port: u16,
        key: &str,
    ) -> Arc<Host> {
        hands::forget(home);
        let host = Arc::new(Host {
            home: home.into(),
            connectors,
            senses,
            handle,
            port,
            key: key.into(),
            runs: Mutex::default(),
        });
        let mut all = held(&HOSTS);
        all.retain(|h| h.strong_count() > 0);
        all.push(Arc::downgrade(&host));
        host
    }

    pub fn get(&self, id: &str) -> Result<Arc<Run>, Bad> {
        let plain = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if id.len() == 24 && id.bytes().all(plain) {
            let mut all = held(&self.runs);
            if let Some(run) = all.get(id) {
                return Ok(run.clone());
            }
            if let Some(run) = Run::load(&self.home, id).map(Arc::new) {
                all.insert(id.into(), run.clone());
                return Ok(run);
            }
        }
        bad(404, "no such run")
    }

    /// How many runs have not ended (one that waits for an answer among them).
    pub fn running(&self) -> usize {
        unfinished(&held(&self.runs))
    }

    /// Forget all but the last KEEP_RUNS runs, their events and their kept files.
    fn prune(&self, all: &mut HashMap<String, Arc<Run>>) {
        let dirs = std::fs::read_dir(runs(&self.home));
        let dirs = dirs.into_iter().flatten().flatten().map(|e| e.path());
        let mut dirs: Vec<PathBuf> = dirs.collect();
        dirs.sort_by_cached_key(|d| {
            std::cmp::Reverse(d.metadata().and_then(|m| m.modified()).ok())
        });
        for dir in dirs.into_iter().skip(KEEP_RUNS) {
            let id = dir.file_name().unwrap_or_default().to_string_lossy();
            if all.get(&*id).is_some_and(|r| !r.is_done()) {
                continue;
            }
            all.remove(&*id);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Start a run of {messages, agent, model, folder, eyes, sounds, ambient, speak, connector, search}.
    pub fn start(self: &Arc<Host>, req: &Map<String, Value>) -> Result<Arc<Run>, Bad> {
        let task = Task::read(req)?;
        let folder = match req.get("folder") {
            None | Some(Value::Null) => None,
            Some(Value::String(f)) => Some(f.as_str()).filter(|f| !f.is_empty()),
            Some(_) => return bad(400, "a folder is a path"),
        };
        let folder = folder.map(|f| check_folder(&self.home, f)).transpose();
        let folder = folder.map_err(|why| Bad(400, why))?;
        let failed = |e: io::Error| Bad(502, format!("tools are not running: {e}"));
        let mut all = held(&self.runs);
        if unfinished(&all) >= MAX_RUNS {
            let why = "chats are using tools already; wait for one or stop it";
            return bad(429, format!("{MAX_RUNS} {why}"));
        }
        let run = Arc::new(Run::create(&self.home, folder).map_err(failed)?);
        if req.get("speak") == Some(&json!(true)) {
            held(&run.state).speech = Some(Splitter::default());
        }
        let (host, its) = (self.clone(), run.clone());
        let thread = std::thread::Builder::new().name("agent-run".into());
        thread
            .spawn(move || host.work(&its, &task))
            .map_err(failed)?;
        all.insert(run.id.clone(), run.clone());
        self.prune(&mut all);
        Ok(run)
    }

    fn work(&self, run: &Arc<Run>, task: &Task) {
        let mut more = Vec::new();
        let worked = catch_unwind(AssertUnwindSafe(|| self.job(run, task, &mut more)));
        let why = match worked {
            Ok(Ok(()) | Err(Halt::Stopped)) => None,
            Ok(Err(Halt::Fail(why))) => Some(why),
            // the page always gets an end
            Err(_) => Some("Something went wrong in a tool.".into()),
        };
        if let Some(why) = why {
            run.emit(json!({"type": "error", "message": why}));
        }
        run.finish(more);
    }

    fn job(&self, run: &Arc<Run>, task: &Task, more: &mut Vec<String>) -> Result<(), Halt> {
        let (handle, stop) = (self.handle.clone(), run.stop.clone());
        let name = task.model.as_deref();
        let mut model = Model::find(handle.clone(), self.port, &self.key, name, stop.clone())?;
        let who = OUTSIDE.iter().find(|(id, _)| *id == task.agent);
        // an agent of its own gets its prompt as text
        let sees =
            who.is_none() && (task.eyes.is_some() || hands::is_on(&self.home)) && model.sees()?;
        let full = handle
            .block_on(self.senses.add(task, sees))
            .unwrap_or_else(|e| {
                // no reason to leave the message unanswered
                log::warn!("the camera or the room, for an agent: {e}");
                task.messages.clone()
            });
        let (home, folder) = (&self.home, run.folder.as_deref());
        let apps = match hands::is_on(home) {
            false => None,
            true => Some(Hands::new(
                home,
                who.map_or("Brahma", |(_, name)| name),
                run.clone(),
                stop.clone(),
                sees,
            )),
        };
        if who.is_none() {
            let links = self.connectors.clone();
            let folder = run.folder.clone();
            let tools = Toolbox::new(home, folder, links, handle, apps.clone(), stop.clone());
            let talk = Talk {
                home,
                model: &model,
                tools,
                owner: run.clone(),
                journal: run.journal.as_ref(),
                stop,
            };
            return talk.converse(&task.messages, &full, task.look_up.as_ref());
        }
        let (last, history) = full.split_last().expect("Task::read");
        let job = outside::Job {
            home,
            agent: &task.agent,
            prompt: last["content"].as_str().unwrap_or_default(),
            history,
            folder,
            model: std::mem::take(&mut model.served),
            apps,
            keep: &run.dir.join(OUTSIDE_FILES),
        };
        let out = outside::run(job, Arc::new(Guest(run.clone())), stop);
        run.took(out, more)
    }

    /// Brahma's own agent, and the ones installed on this computer.
    pub fn agents(&self) -> Value {
        let mut all = vec![json!({"id": "brahma", "name": "Brahma", "installed": true,
                                  "ready": true})];
        let found = outside::agents(&self.home, None);
        for (id, name) in OUTSIDE {
            let one = found.iter().find(|a| a["id"] == id).cloned();
            let none = json!({"id": id, "name": name, "installed": false, "ready": false});
            all.push(one.unwrap_or(none));
        }
        json!({ "agents": all })
    }

    /// Stop every run and wait a little: a command's processes end with its run.
    pub fn stop(&self) {
        let all: Vec<Arc<Run>> = held(&self.runs).values().cloned().collect();
        for r in &all {
            r.stop();
        }
        let end = Instant::now() + LEAVE;
        while Instant::now() < end && all.iter().any(|r| !r.is_done()) {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
