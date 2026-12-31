// SPDX-License-Identifier: AGPL-3.0-only
//! Tools and agents in the chat (docs/agents.md).
//!
//! Modules: host (the runs), loops (model and tools, turn by turn), model (this node's own model),
//! tools (the built-in tools and the connectors'), readpage (reading a web page safely), permit
//! (what may run without asking), web (the dashboard's /api/agent routes), outside and acp (Hermes
//! and OpenCode), hands (the computer's other apps, docs/computer-use.md).
//!
//! A run is a thread of its own, so everything here but web.rs may block. What a run waits on
//! goes through `Stop`, which ends the wait within a moment of the owner's Stop.

pub mod acp;
mod door;
pub mod hands;
pub mod host;
#[cfg(unix)]
pub mod launch;
pub mod loops;
pub mod model;
pub mod outside;
pub mod permit;
pub mod readpage;
pub mod tools;
pub(crate) mod tree;
mod undo;
pub mod web;

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Why a run ends before its answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Halt {
    /// the owner pressed Stop
    Stopped,
    /// the message is for the owner
    Fail(String),
}

impl Halt {
    pub fn fail<T>(why: impl Into<String>) -> Result<T, Halt> {
        Err(Halt::Fail(why.into()))
    }
}

/// Why one step of a run came to nothing. `Say` goes to the model, which goes on from there.
#[derive(Debug, Clone, PartialEq)]
pub enum Miss {
    Say(String),
    Halt(Halt),
}

impl From<Halt> for Miss {
    fn from(h: Halt) -> Miss {
        Miss::Halt(h)
    }
}

impl From<String> for Miss {
    fn from(why: String) -> Miss {
        Miss::Say(why)
    }
}

impl From<&str> for Miss {
    fn from(why: &str) -> Miss {
        Miss::Say(why.into())
    }
}

pub(crate) fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The owner's Stop for one run. Clones share it.
#[derive(Clone, Default)]
pub struct Stop(Arc<(Mutex<bool>, Condvar)>);

impl Stop {
    pub fn is_set(&self) -> bool {
        *held(&self.0 .0)
    }

    pub fn set(&self) {
        *held(&self.0 .0) = true;
        self.0 .1.notify_all();
    }

    /// Wait `time`, or less when it is stopped. Whether it is.
    pub fn pause(&self, time: Duration) -> bool {
        let (end, mut on) = (Instant::now() + time, held(&self.0 .0));
        while !*on {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            on = match self.0 .1.wait_timeout(on, left) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        true
    }

    /// `Err(Halt::Stopped)` once it is set.
    pub fn check(&self) -> Result<(), Halt> {
        match self.is_set() {
            true => Err(Halt::Stopped),
            false => Ok(()),
        }
    }

    /// `f()` in a thread of its own, given up on within a moment of Stop.
    pub fn wait<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, Halt> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        loop {
            self.check()?;
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(v) => return Ok(v),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Halt::fail("Something went wrong in a tool.")
                }
            }
        }
    }
}

/// The owner's answer to a question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Once,
    Always,
    No,
}

/// What the owner is asked. `kind` is one of permit.rs's.
#[derive(Debug, Clone, Default)]
pub struct Question<'a> {
    pub kind: &'a str,
    pub title: &'a str,
    /// what the owner sees: a file, an address, a command, a connector, an app
    pub target: Option<&'a str>,
    pub detail: &'a str,
    /// what an "always" is for: a real path, or None for what is asked every time
    pub scope: Option<&'a Path>,
    /// for a page: the website an "always" is for (permit.rs `site_of`)
    pub site: Option<&'a str>,
}

/// The owner's side of one run (host.rs `Run`).
pub trait Owner: Send + Sync {
    /// Add an event to the run: {type: text|step|error, ...} (docs/agents.md).
    fn emit(&self, event: Value);
    /// Wait for the owner's answer. Err when the run was stopped or nobody answered.
    fn ask(&self, q: Question) -> Result<Choice, Halt>;
    /// The owner took the computer back (the notice's Stop or key, or the switch): end the run.
    fn taken_back(&self);
}

/// The node's model as an agent reaches it: OpenAI's API on this machine's dashboard.
#[derive(Debug, Clone, Default)]
pub struct Served {
    pub name: String,
    /// tokens it remembers
    pub context: u64,
    /// whether it takes tools (None: not known)
    pub tools: Option<bool>,
    /// of the dashboard, on 127.0.0.1
    pub port: u16,
    /// this launch's key, sent as `auth::local::HEADER`
    pub key: String,
}

/// A tool as the model is told of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// a JSON Schema
    pub input_schema: Value,
}

pub type Args = Map<String, Value>;

/// ~/.brahma/agents (0700): permissions, the switches and the runs.
pub fn state_dir(home: &Path) -> PathBuf {
    let dir = home.join("agents");
    if let Err(e) = crate::auth::make_private_dir(&dir) {
        log::warn!("agents: {}: {e}", dir.display());
    }
    dir
}

/// The owner's switches: Tools by the composer, and Computer use (docs/computer-use.md).
pub const TOOLS: &str = "on";
pub const COMPUTER: &str = "computer";

/// What the owner switched. A file that can't be read may have said off, so both are off then.
fn settings(home: &Path) -> Map<String, Value> {
    let got = match std::fs::read(state_dir(home).join("settings.json")) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Map::new(),
        got => got.ok().and_then(|b| serde_json::from_slice(&b).ok()),
    };
    let off = [TOOLS, COMPUTER].map(|k| (k.to_string(), Value::Bool(false)));
    got.unwrap_or_else(|| off.into_iter().collect())
}

/// Whether a switch is on. One the owner never touched is.
pub fn switched_on(home: &Path, key: &str) -> bool {
    settings(home).get(key).map_or(true, |v| *v == true)
}

pub fn change_setting(home: &Path, key: &str, on: bool) -> std::io::Result<()> {
    // two at once would lose one, and a lost "off" is an "on"
    let _one = crate::filelock::file_lock(&state_dir(home).join("settings.lock"))?;
    let mut all = settings(home);
    all.insert(key.into(), on.into());
    let path = state_dir(home).join("settings.json");
    crate::auth::write_private(&path, Value::Object(all).to_string().as_bytes())
}

/// The first `n` characters.
pub(crate) fn cut(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

/// `path` in `folder` as the chat shows it, with `/`.
pub(crate) fn shown(path: &Path, folder: &Path) -> String {
    let rel = path.strip_prefix(folder).unwrap_or(path);
    let rel = rel.to_string_lossy();
    match cfg!(windows) {
        true => rel.replace('\\', "/"),
        false => rel.into_owned(),
    }
}
