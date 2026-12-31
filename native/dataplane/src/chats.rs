// SPDX-License-Identifier: AGPL-3.0-only
//! Saved chats and their groups, kept on this machine, one file per chat (mode 0600). This is
//! the only implementation of the store: brahma/chats.py is a thin wrapper over it (through
//! brahma._native.Chats, native/py/src/chats.rs). It reads and writes the same files the earlier
//! Python store did, so a store that store wrote opens here as it is:
//!
//! ```text
//! BRAHMA_HOME/chats/index.json     {version: 2, groups: [{id, name, collapsed, icon?}],
//!                                   chats: [{id, title, group, created, updated, n, source?}]}
//! BRAHMA_HOME/chats/<id>.json.gz   one chat in Brahma's chat format: {version: 2, id, title,
//!                                   group, created, updated, source?, messages: [{role, content,
//!                                   display?, privacy?, reaction?, notes?, reply_to?, pictures?,
//!                                   run?, versions?}]},
//!                                   compact JSON (non-ASCII written as \u escapes), gzip
//! BRAHMA_HOME/chats/.lock          the writers' lock (flock; on Windows byte 0, as msvcrt.locking)
//! ```
//!
//! The index is the authority for titles, groups and order; each chat file also carries them, so
//! a chat file stands on its own. Listing reads only the index, and opening or saving a chat
//! touches only its own file. A chat file is written before the index names it, and the index
//! drops a chat before its file goes. Writes are atomic renames of a 0600 temporary file, so
//! readers take no lock; writers take this process's lock and then `chats/.lock`, shared with
//! the Python node, the CLI (`brahma import`) and any other process using the store.
//!
//! An older store, one `chats.json` holding everything (version 1), is moved into this layout the
//! first time it is read and kept as `chats.json.v1` (or `chats.json.v1.<time>` when that is
//! taken). One that appears again beside a store (a process on the old code saved a chat) is
//! merged in: chats the index lacks are added, chats it holds are replaced when the old copy is
//! newer. The move also holds `chats.json.lock`, the lock the old code writes under.
//!
//! The store accepts one of [`REACTIONS`] per message; any other value is dropped. A message may
//! carry a `reply_to`, {index, excerpt}: kept only when index is an int at an earlier place
//! (0 <= index < position) and excerpt is text, which is cut to 200 characters. Titles, names,
//! message counts and sizes are capped ([`MAX_TITLE`], [`MAX_MESSAGES`], [`MAX_CHAT_BYTES`],
//! [`MAX_CHATS`], [`MAX_GROUPS`]).
//!
//! A message that was edited, or a reply that was asked for again, carries the other versions as
//! `versions`, {at, tails}: `messages` is the version on show, `at` is this one's place among them,
//! and each of `tails` is another version, the message at that place with everything that followed
//! it. So a reader of `messages` never sees two versions of a chat mixed, and none is lost. The
//! messages in a tail are checked like any others and may carry versions of their own, at most
//! [`MAX_VERSION_DEPTH`] deep. `pictures` names the pictures that the model looked at itself, which
//! are not kept; `run` is the agent's run that wrote a reply.
//!
//! # Accounts
//!
//! On a node served to a team (auth/web.rs, teamfront.rs) each signed-in account has
//! its own folder, `BRAHMA_HOME/users/<account id>/chats/`, and sees no one else's chats.
//! [`Chats::store`] takes the account: `None` (the machine's own pages, 127.0.0.1) is
//! `BRAHMA_HOME/chats/`; an account id that is not 16 lowercase hex digits is treated as `None`,
//! as `chats.set_scope` does. The router asks [`Chats::account_of`] which account a request is
//! for: by default the id of the [`SignedIn`] extension the sign-in gate (auth/web.rs) puts on
//! the request, so the machine owner's `local` user falls back to the machine's own folder.
//! [`Chats::with_account`] replaces that hook.
//!
//! # HTTP
//!
//! [`router`] serves, with the same JSON bodies and status codes as brahma/dashboard.py's
//! `_chat_ui_route`:
//!
//! ```text
//! GET  /api/chats         {groups: [{id, name, collapsed, icon?}], file,
//!                          chats: [{id, title, group, updated, n}]}  (newest first)
//! GET  /api/chats/<id>    one chat with its messages
//! POST /api/chats         {"op": ...}: new {title?, group?} · save {id, messages, title?, seen?}
//!                         · rename {id, title} · move {id, group|null} · delete {id}
//!                         · group_new {name, icon?} · group_rename {id, name}
//!                         · group_icon {id, icon|null} · group_collapse {id, collapsed}
//!                         · group_delete {id}; answers with the listing (and the chat or group)
//! ```
//!
//! Errors are `{"error": text}` with the status Python gives (400, 404, 409, 413, 415, 500).
//! The dashboard front (native/dataplane/src/dashfront.rs) `.merge()`s this router; it is not
//! wired here. A path under /api/chats that is not one of these (/api/chatsX) is left to the
//! front's own fallback.
//!
//! # Differences from the earlier Python store
//!
//! * Lone UTF-16 surrogates, which Python's JSON reads and keeps (`"\ud83d"`), are held as the
//!   private-use code points U+10F800..U+10FFFF while in memory and written back as the same
//!   escapes, so such a chat round-trips byte for byte. A real U+10F800..U+10FFFF character is
//!   written as a lone surrogate escape.
//! * JSON objects come back with their keys sorted (serde_json's map), not in insertion order;
//!   the values are the same. `NaN`/`Infinity` literals, which Python's JSON accepts, are refused.
//! * Chat files are compressed with LZ77 and fixed Huffman codes (gzip.rs) rather than zlib
//!   level 6: about 10-30% larger, read by Python's `gzip.decompress` like any gzip file.
//! * A write that fails with an OS error is a 500 [`ChatError`] here (Python raises OSError).
//! * Windows: files are not given an explicit ACL (privatefile.make_private); the store relies on
//!   the home folder being private, as under %LOCALAPPDATA%.

use crate::auth::web::SignedIn;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

/// The index lists every chat; chats themselves are separate files.
pub const MAX_CHATS: usize = 5000;
pub const MAX_GROUPS: usize = 60;
pub const MAX_MESSAGES: usize = 400;
pub const MAX_CHAT_BYTES: usize = 2 * (1 << 20);
pub const MAX_TITLE: usize = 120;
/// One per message, set from the chat page.
pub const REACTIONS: [&str; 7] = ["like", "love", "dislike", "done", "laugh", "thanks", "ship"];
pub const GROUP_ICONS: [&str; 6] = ["flask", "book", "code", "chat", "star", "folder"];
/// Names of pictures kept with one message (the page sends at most 5 files).
const MAX_PICTURES: usize = 10;
/// Versions inside versions: a chat file must stay readable (serde_json stops at 128 levels, and
/// one version takes four).
pub const MAX_VERSION_DEPTH: usize = 20;
const NOTE_KINDS: [&str; 7] = [
    "model",
    "privacy",
    "cut",
    "fallback",
    "attachments",
    "speed",
    "steps", // what an agent did for the reply, and the files it changed
];
/// A chat file decompressed: far above what a save can write, a guard against a gzip bomb.
const MAX_CHAT_FILE: usize = 1 << 28;
/// A POST body: a chat at its cap and room for the rest of the request.
pub const MAX_BODY: usize = MAX_CHAT_BYTES + 65536;
/// Lone surrogates are held as U+10F800 + (s - 0xD800) (see the module docs).
const LONE_BASE: u32 = 0x10_F800;

/// With `chats/.lock`: one writer at a time, across threads and processes.
static LOCK: Mutex<()> = Mutex::new(());

/// A refused change or an unreadable store, with the HTTP status the dashboard answers with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatError {
    pub message: String,
    pub status: u16,
}

impl ChatError {
    pub fn new(message: impl Into<String>, status: u16) -> Self {
        ChatError {
            message: message.into(),
            status,
        }
    }
}

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ChatError {}

fn bad(msg: impl Into<String>) -> ChatError {
    ChatError::new(msg, 400)
}

type Res<T> = Result<T, ChatError>;

/// Which account a request's chats belong to: an account id, or `None` for the machine's own.
pub type AccountHook = Arc<dyn Fn(&http::request::Parts) -> Option<String> + Send + Sync>;

/// What `import_chats` did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Imported {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub full: usize,
    pub group: Option<String>,
}

/// What `heal` removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Healed {
    pub tmp: usize,
    pub orphans: usize,
}

/// Test seams standing in for the Python tests' monkeypatching.
#[cfg(test)]
#[derive(Clone, Default)]
#[allow(clippy::type_complexity)]
pub(crate) struct Hooks {
    /// Runs before each index save (the chat files are on disk, the index is not).
    pub before_index_save: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Answers a chat file read instead of the file when it returns Some.
    pub read_messages: Option<Arc<dyn Fn(&Store, &str) -> Option<Res<Vec<Value>>> + Send + Sync>>,
    /// Removing a chat file fails while this is set.
    pub unlink_fails: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// The clock, in seconds since the epoch.
    pub clock: Option<Arc<dyn Fn() -> f64 + Send + Sync>>,
}

/// The chat stores under one BRAHMA_HOME: the machine's own and each account's.
pub struct Chats {
    home: PathBuf,
    account: AccountHook,
    pub(crate) max_chats: usize,
    #[cfg(test)]
    pub(crate) hooks: Hooks,
}

impl Chats {
    /// The stores under `home` (BRAHMA_HOME).
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Chats {
            home: home.into(),
            account: Arc::new(|p: &http::request::Parts| {
                p.extensions.get::<SignedIn>().map(|s| s.0.id.clone())
            }),
            max_chats: MAX_CHATS,
            #[cfg(test)]
            hooks: Hooks::default(),
        }
    }

    /// The stores under BRAHMA_HOME (with ~ expanded), else the platform default: ~/.brahma,
    /// or %LOCALAPPDATA%\Brahma on Windows (osplat.home).
    pub fn from_env() -> Self {
        Self::new(default_home())
    }

    /// Use `hook` to say which account a request is for, instead of its `SignedIn` extension.
    pub fn with_account(mut self, hook: AccountHook) -> Self {
        self.account = hook;
        self
    }

    /// The account a request's chats belong to, as the hook says.
    pub fn account_of(&self, parts: &http::request::Parts) -> Option<String> {
        (self.account)(parts)
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// One account's store (`None`: the machine's own). An id that is not 16 lowercase hex
    /// digits is the machine's own, as chats.set_scope.
    pub fn store(&self, account: Option<&str>) -> Store {
        let uid = account.filter(|u| is_id(u));
        Store {
            root: match uid {
                Some(u) => self.home.join("users").join(u),
                None => self.home.clone(),
            },
            scoped: uid.is_some(),
            max_chats: self.max_chats,
            #[cfg(test)]
            hooks: self.hooks.clone(),
        }
    }
}

/// This machine's Brahma folder: BRAHMA_HOME, else ~/.brahma (%LOCALAPPDATA%\Brahma on Windows).
pub fn default_home() -> PathBuf {
    if let Some(h) = std::env::var_os("BRAHMA_HOME").filter(|h| !h.is_empty()) {
        let s = h.to_string_lossy();
        if s == "~" || s.starts_with("~/") || s.starts_with("~\\") {
            if let Some(user) = user_home() {
                return user.join(s[1..].trim_start_matches(['/', '\\']));
            }
        }
        return PathBuf::from(h);
    }
    if cfg!(windows) {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| user_home().map(|h| h.join("AppData").join("Local")))
            .unwrap_or_else(|| PathBuf::from("."));
        return base.join("Brahma");
    }
    user_home()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".brahma")
}

pub(crate) fn user_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// 16 lowercase hex digits: a chat, group or account id.
fn is_id(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn token_hex8() -> String {
    use rand::RngCore as _;
    let mut b = [0u8; 8];
    rand::rngs::OsRng.fill_bytes(&mut b);
    hex::encode(b)
}

fn now_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// One account's (or the machine's) store.
pub struct Store {
    root: PathBuf,
    scoped: bool,
    max_chats: usize,
    #[cfg(test)]
    hooks: Hooks,
}

/// This process's lock, then the exclusive lock on chats/.lock (released first).
struct Locked {
    _file: FileLock,
    _mutex: MutexGuard<'static, ()>,
}

impl Store {
    /// The chats folder: HOME/chats or HOME/users/<account>/chats.
    pub fn dir(&self) -> PathBuf {
        self.root.join("chats")
    }

    /// The index of this account's chats.
    pub fn index_path(&self) -> PathBuf {
        self.dir().join("index.json")
    }

    fn chat_path(&self, chat_id: &str) -> Res<PathBuf> {
        if !is_id(chat_id) {
            return Err(bad("unknown id"));
        }
        Ok(self.dir().join(format!("{chat_id}.json.gz")))
    }

    fn legacy_path(&self) -> PathBuf {
        self.root.join("chats.json")
    }

    fn now(&self) -> f64 {
        #[cfg(test)]
        if let Some(c) = &self.hooks.clock {
            return round3(c());
        }
        round3(now_s())
    }

    fn read_json(&self, p: &Path, what: &str) -> Res<Option<Value>> {
        let refuse = || {
            ChatError::new(
                format!(
                    "the chat store {what} {} cannot be read; move it aside to start a new one",
                    p.display()
                ),
                500,
            )
        };
        match std::fs::read(p) {
            Ok(raw) => parse_json(&raw).map(Some).map_err(|_| refuse()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(refuse()),
        }
    }

    fn empty() -> Value {
        serde_json::json!({"version": 2, "groups": [], "chats": []})
    }

    fn well_formed(d: &Value) -> bool {
        d.get("chats").is_some_and(Value::is_array) && d.get("groups").is_some_and(Value::is_array)
    }

    /// The index: groups and every chat's metadata, without messages (moving a version 1
    /// store first).
    pub fn load(&self) -> Res<Value> {
        self.migrate()?;
        self.load_unlocked()
    }

    fn load_unlocked(&self) -> Res<Value> {
        let p = self.index_path();
        match self.read_json(&p, "index")? {
            None => Ok(Self::empty()),
            Some(d) if Self::well_formed(&d) => Ok(d),
            Some(_) => Err(ChatError::new(
                format!(
                    "the chat store index {} cannot be read; move it aside to start a new one",
                    p.display()
                ),
                500,
            )),
        }
    }

    /// This process's lock, then an exclusive lock on this account's chats/.lock, shared with
    /// other processes. Not re-entrant: code under the lock never takes it again.
    fn locked(&self) -> Res<Locked> {
        let mutex = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = self.dir();
        crate::auth::make_private_dir(&dir).map_err(|e| io_err(&dir, e))?;
        let lock = dir.join(".lock");
        let file = file_lock(&lock).map_err(|e| io_err(&lock, e))?;
        Ok(Locked {
            _file: file,
            _mutex: mutex,
        })
    }

    /// Write the index (after the chat files it names).
    fn save(&self, d: &mut Value) -> Res<()> {
        #[cfg(test)]
        if let Some(h) = &self.hooks.before_index_save {
            h();
        }
        let dir = self.dir();
        crate::auth::make_private_dir(&dir).map_err(|e| io_err(&dir, e))?;
        if let Some(m) = d.as_object_mut() {
            m.insert("version".into(), 2.into());
        }
        let p = self.index_path();
        write_private(&p, to_json(d, false).as_bytes()).map_err(|e| io_err(&p, e))
    }

    /// One chat file in Brahma's chat format, gzip-compressed.
    fn write_chat(&self, meta: &Map<String, Value>, messages: &[Value]) -> Res<()> {
        let id = meta.get("id").and_then(Value::as_str).unwrap_or("");
        let p = self.chat_path(id)?;
        let mut rec = Map::new();
        rec.insert("version".into(), 2.into());
        for k in ["id", "title", "group", "created", "updated"] {
            if let Some(v) = meta.get(k) {
                rec.insert(k.into(), v.clone());
            }
        }
        if let Some(s) = meta.get("source").filter(|s| truthy(s)) {
            rec.insert("source".into(), s.clone());
        }
        rec.insert("messages".into(), Value::Array(messages.to_vec()));
        let raw = to_json(&Value::Object(rec), false);
        write_private(&p, &crate::gzip::gzip(raw.as_bytes())).map_err(|e| io_err(&p, e))
    }

    /// Several chat files at once, compressed on up to 8 threads.
    fn write_chats(&self, pairs: &[(Map<String, Value>, Vec<Value>)]) -> Res<()> {
        if pairs.len() < 4 {
            for (m, msgs) in pairs {
                self.write_chat(m, msgs)?;
            }
            return Ok(());
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(8);
        let per = pairs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let jobs: Vec<_> = pairs
                .chunks(per)
                .map(|part| {
                    s.spawn(move || {
                        for (m, msgs) in part {
                            self.write_chat(m, msgs)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            let mut res = Ok(());
            for j in jobs {
                let r = j
                    .join()
                    .unwrap_or_else(|_| Err(ChatError::new("a chat file write failed", 500)));
                if res.is_ok() {
                    res = r;
                }
            }
            res
        })
    }

    fn read_chat_file(&self, chat_id: &str) -> Res<Option<Value>> {
        let p = self.chat_path(chat_id)?;
        let refuse = || {
            ChatError::new(
                format!(
                    "the chat file {} cannot be read; move it aside",
                    p.display()
                ),
                500,
            )
        };
        let raw = match std::fs::read(&p) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(refuse()),
        };
        let json = crate::gzip::gunzip(&raw, MAX_CHAT_FILE).map_err(|_| refuse())?;
        parse_json(&json).map(Some).map_err(|_| refuse())
    }

    fn read_messages(&self, chat_id: &str) -> Res<Vec<Value>> {
        #[cfg(test)]
        if let Some(h) = &self.hooks.read_messages {
            if let Some(r) = h(self, chat_id) {
                return r;
            }
        }
        self.read_messages_from_file(chat_id)
    }

    fn read_messages_from_file(&self, chat_id: &str) -> Res<Vec<Value>> {
        let Some(rec) = self.read_chat_file(chat_id)? else {
            return Err(ChatError::new(
                format!(
                    "the chat file for {chat_id} is missing from {}",
                    self.dir().display()
                ),
                500,
            ));
        };
        match rec.get("messages") {
            Some(Value::Array(m)) => Ok(m.clone()),
            _ => Err(ChatError::new(
                format!(
                    "the chat file {} cannot be read; move it aside",
                    self.chat_path(chat_id)?.display()
                ),
                500,
            )),
        }
    }

    /// The messages a write is about to replace: none when the chat file is missing, so the
    /// write makes it again. A chat file that cannot be read is an error, as everywhere.
    fn stored_messages(&self, chat_id: &str) -> Res<Vec<Value>> {
        if self.chat_path(chat_id)?.exists() {
            self.read_messages(chat_id)
        } else {
            Ok(Vec::new())
        }
    }

    /// Remove a chat's file once the index no longer names it. Best effort: a file left behind
    /// is an orphan the next heal() removes.
    fn drop_file(&self, chat_id: &str) {
        #[cfg(test)]
        if let Some(f) = &self.hooks.unlink_fails {
            if f.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
        }
        if let Ok(p) = self.chat_path(chat_id) {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Under the store lock, remove what an interrupted write left: temporary files and chat
    /// files the index does not name. Every writer holds the lock from its first chat file to
    /// its index save, so a write in progress is waited for, never taken for orphans.
    pub fn heal(&self) -> Res<Healed> {
        self.migrate()?;
        let dir = self.dir();
        if !dir.is_dir() {
            return Ok(Healed { tmp: 0, orphans: 0 });
        }
        let _g = self.locked()?;
        let named: HashSet<String> = ids(&self.load_unlocked()?["chats"]);
        let (mut tmp, mut orphans) = (0, 0);
        let entries = std::fs::read_dir(&dir).map_err(|e| io_err(&dir, e))?;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') && name.ends_with(".tmp") {
                remove_if_there(&e.path()).map_err(|err| io_err(&e.path(), err))?;
                tmp += 1;
            } else if name.ends_with(".json.gz") {
                let cid = name.split('.').next().unwrap_or("");
                if is_id(cid) && !named.contains(cid) {
                    remove_if_there(&e.path()).map_err(|err| io_err(&e.path(), err))?;
                    orphans += 1;
                }
            }
        }
        Ok(Healed { tmp, orphans })
    }

    /// A chat named by an index read earlier whose file is gone because it was deleted since:
    /// the current index no longer names it (a delete drops the index entry first).
    fn deleted_since(&self, chat_id: &str) -> Res<bool> {
        Ok(!ids(&self.load_unlocked()?["chats"]).contains(chat_id))
    }

    /// Every chat with its messages, for search. A chat file that cannot be read gives no
    /// messages; a chat deleted while this runs is left out. Takes no lock.
    pub fn all_chats(&self) -> Res<Vec<Value>> {
        let d = self.load()?;
        self.all_chats_from(&d)
    }

    /// `all_chats` over an index read earlier (a reader's snapshot).
    pub(crate) fn all_chats_from(&self, d: &Value) -> Res<Vec<Value>> {
        let mut out = Vec::new();
        for m in rows(&d["chats"]) {
            let mut c = m.clone();
            c.remove("n");
            let id = m.get("id").and_then(Value::as_str).unwrap_or("");
            let msgs = match self.read_messages(id) {
                Ok(msgs) => msgs,
                Err(_) if self.deleted_since(id)? => continue,
                Err(_) => Vec::new(),
            };
            c.insert("messages".into(), Value::Array(msgs));
            out.push(Value::Object(c));
        }
        Ok(out)
    }

    /// The `source` of every imported chat. `read_only` (a dry run): the index and a version 1
    /// chats.json as they are, without moving it.
    pub fn imported_sources(&self, read_only: bool) -> Res<BTreeSet<String>> {
        let d = if read_only {
            self.load_unlocked()?
        } else {
            self.load()?
        };
        let mut rows_: Vec<Value> = d["chats"].as_array().cloned().unwrap_or_default();
        if read_only {
            if let Some(old) = self.read_json(&self.legacy_path(), "file")? {
                if let Some(c) = old.get("chats").and_then(Value::as_array) {
                    rows_.extend(c.iter().cloned());
                }
            }
        }
        Ok(rows_
            .iter()
            .filter_map(|c| c.get("source").and_then(Value::as_str))
            .map(str::to_string)
            .collect())
    }

    /// Move a version 1 chats.json (everything in one file) into one file per chat; see the
    /// module docs. A store that cannot be read is refused and left as it is.
    fn migrate(&self) -> Res<()> {
        let legacy = self.legacy_path();
        if !legacy.exists() {
            return Ok(());
        }
        let _g = self.locked()?;
        // also chats.json.lock, which a process on the old code holds while it writes chats.json
        let mut lp = legacy.clone().into_os_string();
        lp.push(".lock");
        let lp = PathBuf::from(lp);
        let _old_lock = file_lock(&lp).map_err(|e| io_err(&lp, e))?;
        if !legacy.exists() {
            return Ok(()); // another process moved it meanwhile
        }
        let old = self.read_json(&legacy, "file")?;
        let Some(old) = old.filter(Self::well_formed) else {
            return Err(ChatError::new(
                format!(
                    "the chat store file {} cannot be read; move it aside to start a new one",
                    legacy.display()
                ),
                500,
            ));
        };
        let index = self.index_path();
        let mut d = if index.exists() {
            match self.read_json(&index, "index")? {
                Some(d) => d,
                None => Value::Null,
            }
        } else {
            Self::empty()
        };
        if !Self::well_formed(&d) {
            return Err(ChatError::new(
                format!(
                    "the chat store index {} cannot be read; move it aside to start a new one",
                    index.display()
                ),
                500,
            ));
        }
        let have_g: Vec<Value> = d["groups"]
            .as_array()
            .map(|g| {
                g.iter()
                    .filter(|g| g.is_object())
                    .map(|g| g.get("id").cloned().unwrap_or(Value::Null))
                    .collect()
            })
            .unwrap_or_default();
        let add_g: Vec<Value> = rows(&old["groups"])
            .filter(|g| !have_g.contains(g.get("id").unwrap_or(&Value::Null)))
            .map(|g| Value::Object(g.clone()))
            .collect();
        list_mut(&mut d, "groups").extend(add_g);
        let have: HashMap<String, Value> = d["chats"]
            .as_array()
            .map(|c| {
                c.iter()
                    .filter_map(|c| Some((c.get("id")?.as_str()?.to_string(), c.clone())))
                    .collect()
            })
            .unwrap_or_default();
        for c in rows(&old["chats"]) {
            let Some(id) = c.get("id").and_then(Value::as_str).filter(|i| is_id(i)) else {
                continue;
            };
            let mine = have.get(id);
            if let Some(mine) = mine {
                let at = mine.get("updated").map_or(0.0, num);
                if at >= c.get("updated").map_or(0.0, num) {
                    continue;
                }
            }
            let msgs = match c.get("messages") {
                Some(Value::Array(m)) => m.clone(),
                _ => Vec::new(),
            };
            let meta = meta(c, msgs.len());
            self.write_chat(&meta, &msgs)?;
            let chats = list_mut(&mut d, "chats");
            if let Some(mine) = mine {
                if let Some(at) = chats.iter().position(|x| x == mine) {
                    chats.remove(at);
                }
            }
            chats.push(Value::Object(meta));
        }
        self.save(&mut d)?;
        let mut keep = legacy.clone().into_os_string();
        keep.push(".v1");
        if Path::new(&keep).exists() {
            keep.push(format!(".{}", now_s() as u64));
        }
        replace(&legacy, Path::new(&keep)).map_err(|e| io_err(&legacy, e))
    }

    /// The listing: groups, and every chat's {id, title, group, updated, n}, newest first.
    pub fn summary(&self) -> Res<Value> {
        let d = self.load()?;
        Ok(self.summary_of(&d))
    }

    fn summary_of(&self, d: &Value) -> Value {
        let mut chats: Vec<&Map<String, Value>> = rows(&d["chats"]).collect();
        chats.sort_by(|a, b| {
            let (x, y) = (
                a.get("updated").map_or(0.0, num),
                b.get("updated").map_or(0.0, num),
            );
            y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal)
        });
        let listed: Vec<Value> = chats
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.get("id").cloned().unwrap_or(Value::Null),
                    "title": c.get("title").cloned().unwrap_or(Value::Null),
                    "group": c.get("group").cloned().unwrap_or(Value::Null),
                    "updated": c.get("updated").cloned().unwrap_or(Value::Null),
                    "n": c.get("n").cloned().unwrap_or_else(|| 0.into()),
                })
            })
            .collect();
        // the path is for the machine's owner; an account signed in from elsewhere is not shown it
        let file = if self.scoped {
            Value::Null
        } else {
            Value::String(self.dir().to_string_lossy().into_owned())
        };
        serde_json::json!({"groups": d["groups"].clone(), "file": file, "chats": listed})
    }

    /// One chat with its messages. Writes are atomic renames, so reading takes no lock.
    pub fn get(&self, chat_id: &str) -> Res<Value> {
        let d = self.load()?;
        self.get_from(&d, chat_id)
    }

    /// `get` over an index read earlier (a reader's snapshot).
    pub(crate) fn get_from(&self, d: &Value, chat_id: &str) -> Res<Value> {
        if !is_id(chat_id) {
            return Err(bad("unknown id"));
        }
        let id = chat_id;
        let at = find(&d["chats"], id)?;
        let mut c = d["chats"][at].as_object().cloned().unwrap_or_default();
        c.remove("n");
        match self.read_messages(id) {
            Ok(m) => {
                c.insert("messages".into(), Value::Array(m));
                Ok(Value::Object(c))
            }
            Err(_) if self.deleted_since(id)? => Err(ChatError::new("unknown id", 404)),
            Err(e) => Err(e),
        }
    }

    /// One change to the store (`{"op": ...}`, see the module docs). Returns the listing, plus
    /// the chat for new/save and the group for group_new.
    pub fn apply(&self, body: &Value) -> Res<Value> {
        let Some(op) = body
            .get("op")
            .and_then(Value::as_str)
            .filter(|_| body.is_object())
        else {
            return Err(bad(r#"send {"op": ...}"#));
        };
        self.migrate()?; // outside the lock: it takes the lock itself
        let _g = self.locked()?;
        let mut d = self.load_unlocked()?;
        let now = self.now();
        let mut extra: Option<(&str, Value)> = None;
        let arg = |k: &str| body.get(k);
        match op {
            "new" => {
                if list_mut(&mut d, "chats").len() >= self.max_chats {
                    return Err(ChatError::new(
                        format!(
                            "there are {} saved chats; delete some first",
                            self.max_chats
                        ),
                        409,
                    ));
                }
                let title = title(arg("title"), "New chat")?;
                let group = group(&d, arg("group"))?;
                let mut c = Map::new();
                c.insert("id".into(), token_hex8().into());
                c.insert("title".into(), title.into());
                c.insert("group".into(), group.map_or(Value::Null, Value::from));
                c.insert("created".into(), now.into());
                c.insert("updated".into(), now.into());
                self.write_chat(&c, &[])?;
                list_mut(&mut d, "chats").push(Value::Object(meta(&c, 0)));
                c.insert("messages".into(), Value::Array(Vec::new()));
                extra = Some(("chat", Value::Object(c)));
            }
            "save" => {
                let at = find(&d["chats"], check_id(arg("id"))?)?;
                // another window or a paired phone saved it since this page read it: its messages stay
                if let Some(seen) = arg("seen").and_then(Value::as_f64) {
                    if d["chats"][at]["updated"].as_f64() != Some(seen) {
                        return Err(ChatError::new(
                            "this chat has changed since it was read",
                            409,
                        ));
                    }
                }
                let msgs = messages(arg("messages"))?;
                let id = d["chats"][at]["id"].as_str().unwrap_or("").to_string();
                // a reaction alone is not new chatting: the chat keeps its place in the list,
                // and a newer import still lands
                let changed = bare(&msgs) != bare(&self.stored_messages(&id)?);
                let new_title = match arg("title") {
                    Some(t) if !t.is_null() => {
                        Some(title(Some(t), str_of(&d["chats"][at]["title"]))?)
                    }
                    _ => None,
                };
                let c = obj_mut(&mut d["chats"][at]);
                if changed {
                    c.insert("updated".into(), now.into());
                }
                if let Some(t) = new_title {
                    c.insert("title".into(), t.into());
                }
                c.insert("n".into(), msgs.len().into());
                let c = c.clone();
                self.write_chat(&c, &msgs)?;
                let mut out = Map::new();
                for k in ["id", "title", "group", "updated"] {
                    out.insert(k.into(), c.get(k).cloned().unwrap_or(Value::Null));
                }
                extra = Some(("chat", Value::Object(out)));
            }
            "rename" => {
                let at = find(&d["chats"], check_id(arg("id"))?)?;
                let t = title(arg("title"), str_of(&d["chats"][at]["title"]))?;
                let c = obj_mut(&mut d["chats"][at]);
                c.insert("title".into(), t.into());
                let c = c.clone();
                let msgs = self.read_messages(str_of(&c["id"]))?;
                self.write_chat(&c, &msgs)?;
            }
            "move" => {
                let at = find(&d["chats"], check_id(arg("id"))?)?;
                let g = group(&d, arg("group"))?;
                let c = obj_mut(&mut d["chats"][at]);
                c.insert("group".into(), g.map_or(Value::Null, Value::from));
                let c = c.clone();
                let msgs = self.read_messages(str_of(&c["id"]))?;
                self.write_chat(&c, &msgs)?;
            }
            "delete" => {
                let at = find(&d["chats"], check_id(arg("id"))?)?;
                let c = list_mut(&mut d, "chats").remove(at);
                self.save(&mut d)?; // the index drops it before its file goes
                self.drop_file(str_of(&c["id"]));
            }
            "group_new" => {
                if list_mut(&mut d, "groups").len() >= MAX_GROUPS {
                    return Err(ChatError::new(format!("at most {MAX_GROUPS} groups"), 409));
                }
                let icon = icon(arg("icon"))?;
                let mut g = Map::new();
                g.insert("id".into(), token_hex8().into());
                g.insert("name".into(), title(arg("name"), "New group")?.into());
                g.insert("collapsed".into(), false.into());
                if let Some(i) = icon {
                    g.insert("icon".into(), i.into());
                }
                list_mut(&mut d, "groups").push(Value::Object(g.clone()));
                extra = Some(("group", Value::Object(g)));
            }
            "group_rename" => {
                let at = find(&d["groups"], check_id(arg("id"))?)?;
                let name = title(arg("name"), str_of(&d["groups"][at]["name"]))?;
                obj_mut(&mut d["groups"][at]).insert("name".into(), name.into());
            }
            "group_icon" => {
                let at = find(&d["groups"], check_id(arg("id"))?)?;
                let icon = icon(arg("icon"))?;
                let g = obj_mut(&mut d["groups"][at]);
                match icon {
                    Some(i) => {
                        g.insert("icon".into(), i.into());
                    }
                    None => {
                        g.remove("icon");
                    }
                }
            }
            "group_collapse" => {
                let at = find(&d["groups"], check_id(arg("id"))?)?;
                let v = arg("collapsed").is_some_and(truthy);
                obj_mut(&mut d["groups"][at]).insert("collapsed".into(), v.into());
            }
            "group_delete" => {
                let at = find(&d["groups"], check_id(arg("id"))?)?;
                let g = list_mut(&mut d, "groups").remove(at);
                let gid = g.get("id").cloned().unwrap_or(Value::Null);
                for c in list_mut(&mut d, "chats").iter_mut() {
                    if c.get("group") == Some(&gid) {
                        let c = obj_mut(c);
                        c.insert("group".into(), Value::Null);
                        let msgs = self.read_messages(str_of(&c["id"]))?;
                        self.write_chat(c, &msgs)?;
                    }
                }
            }
            _ => {
                let op: String = op.chars().take(40).collect();
                return Err(bad(format!("unknown op {op}")));
            }
        }
        self.save(&mut d)?;
        let mut out = self.summary_of(&d);
        if let (Some((k, v)), Some(m)) = (extra, out.as_object_mut()) {
            m.insert(k.into(), v);
        }
        Ok(out)
    }

    /// Add or update imported chats in one locked write (`brahma import`, claude_import.py).
    /// Each item is {source, title, created, updated, messages}; `source` (text, at most 200
    /// characters) identifies it, and "<base>#<n>" marks part n of one source split into parts.
    /// A chat already imported with the same source gets the new title, messages and time and
    /// stays in whatever group the user moved it to (a chat saved here after the item's
    /// `updated` is left as it is); parts of a base that are no longer sent are removed. New
    /// chats go into the group `group_name` (made if missing), newest first, until the store is
    /// full; the rest are counted in `full`.
    pub fn import_chats(&self, items: &Value, group_name: &str) -> Res<Imported> {
        let Some(items) = items.as_array() else {
            return Err(bad("items: a list"));
        };
        struct Item {
            source: String,
            title: String,
            created: f64,
            updated: f64,
            messages: Vec<Value>,
        }
        let mut clean = Vec::with_capacity(items.len());
        for it in items {
            let src = it
                .get("source")
                .and_then(Value::as_str)
                .filter(|_| it.is_object());
            let Some(src) = src.filter(|s| (1..=200).contains(&s.chars().count())) else {
                return Err(bad("each item has a source"));
            };
            let upd = match it.get("updated").and_then(py_num) {
                Some(u) if u > 0.0 => round3(u),
                _ => self.now(),
            };
            let cr = match it.get("created").and_then(py_num) {
                Some(c) if c > 0.0 && c <= upd => round3(c),
                _ => upd,
            };
            clean.push(Item {
                source: src.to_string(),
                title: title(it.get("title"), "New chat")?,
                created: cr,
                updated: upd,
                messages: messages(it.get("messages"))?,
            });
        }
        clean.sort_by(|a, b| {
            b.updated
                .partial_cmp(&a.updated)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let sources: HashSet<&str> = clean.iter().map(|c| c.source.as_str()).collect();
        let base = |s: &str| s.split('#').next().unwrap_or("").to_string();
        let bases: HashSet<String> = clean.iter().map(|c| base(&c.source)).collect();
        let (mut added, mut updated, mut full) = (0, 0, 0);
        self.migrate()?; // outside the lock: it takes the lock itself
        let _g = self.locked()?;
        let mut d = self.load_unlocked()?;
        let is_stale = |c: &Value| {
            c.get("source")
                .and_then(Value::as_str)
                .is_some_and(|s| !sources.contains(s) && bases.contains(&base(s)))
        };
        let chats = list_mut(&mut d, "chats");
        let stale: Vec<Value> = chats.iter().filter(|c| is_stale(c)).cloned().collect();
        chats.retain(|c| !is_stale(c));
        let removed = stale.len();
        let mut have: HashMap<String, usize> = HashMap::new();
        for (i, c) in chats.iter().enumerate() {
            if let Some(s) = c.get("source").and_then(Value::as_str) {
                have.insert(s.to_string(), i);
            }
        }
        let gname = title(Some(&Value::String(group_name.into())), "New chat")?;
        let mut group: Option<Map<String, Value>> = rows(&d["groups"])
            .find(|g| g.get("name").and_then(Value::as_str) == Some(gname.as_str()))
            .cloned();
        let mut taken: HashSet<String> = ids(&d["chats"]);
        let mut writes: Vec<(Map<String, Value>, Vec<Value>)> = Vec::new();
        for it in clean {
            if let Some(&at) = have.get(&it.source) {
                let c = obj_mut(&mut d["chats"][at]);
                if c.get("updated").map_or(0.0, num) > it.updated {
                    continue; // continued here since: keep the user's replies
                }
                let id = str_of(&c["id"]).to_string();
                // a damaged chat file: the import replaces it
                let old = self.stored_messages(&id).unwrap_or_default();
                let c = obj_mut(&mut d["chats"][at]);
                c.insert("title".into(), it.title.into());
                c.insert("updated".into(), it.updated.into());
                c.insert("n".into(), it.messages.len().into());
                writes.push((c.clone(), keep_reactions(Some(&old), it.messages)));
                updated += 1;
                continue;
            }
            if list_mut(&mut d, "chats").len() >= self.max_chats {
                full += 1;
                continue;
            }
            if group.is_none() && list_mut(&mut d, "groups").len() < MAX_GROUPS {
                let mut g = Map::new();
                g.insert("id".into(), token_hex8().into());
                g.insert("name".into(), gname.clone().into());
                g.insert("collapsed".into(), true.into());
                list_mut(&mut d, "groups").push(Value::Object(g.clone()));
                group = Some(g);
            }
            let id = import_id(&it.source, &taken);
            taken.insert(id.clone());
            let mut c = Map::new();
            c.insert("id".into(), id.into());
            c.insert("title".into(), it.title.into());
            let gid = group.as_ref().and_then(|g| g.get("id").cloned());
            c.insert("group".into(), gid.unwrap_or(Value::Null));
            c.insert("created".into(), it.created.into());
            c.insert("updated".into(), it.updated.into());
            c.insert("source".into(), it.source.into());
            let n = it.messages.len();
            list_mut(&mut d, "chats").push(Value::Object(meta(&c, n)));
            writes.push((c, it.messages));
            added += 1;
        }
        self.write_chats(&writes)?;
        if added > 0 || updated > 0 || removed > 0 {
            self.save(&mut d)?;
        }
        for c in &stale {
            self.drop_file(str_of(&c["id"])); // after the index no longer names them
        }
        Ok(Imported {
            added,
            updated,
            removed,
            full,
            group: group.and_then(|g| g.get("name").and_then(Value::as_str).map(str::to_string)),
        })
    }
}

// -- helpers over the index's JSON --------------------------------------------------------------

/// The objects in a JSON list (anything else in it is skipped).
fn rows(v: &Value) -> impl Iterator<Item = &Map<String, Value>> {
    v.as_array()
        .map(|a| a.as_slice())
        .unwrap_or_default()
        .iter()
        .filter_map(Value::as_object)
}

fn ids(v: &Value) -> HashSet<String> {
    rows(v)
        .filter_map(|c| c.get("id").and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

/// d[key] as a list (load and migrate have checked that it is one).
fn list_mut<'a>(d: &'a mut Value, key: &str) -> &'a mut Vec<Value> {
    if !d[key].is_array() {
        d[key] = Value::Array(Vec::new());
    }
    match &mut d[key] {
        Value::Array(a) => a,
        _ => unreachable!("made a list above"),
    }
}

fn obj_mut(v: &mut Value) -> &mut Map<String, Value> {
    if !v.is_object() {
        *v = Value::Object(Map::new());
    }
    match v {
        Value::Object(m) => m,
        _ => unreachable!("made an object above"),
    }
}

fn str_of(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

/// A JSON number (or bool, which Python counts as an int) as f64.
fn py_num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn num(v: &Value) -> f64 {
    py_num(v).unwrap_or(0.0)
}

/// Python's truth value of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn meta(c: &Map<String, Value>, n: usize) -> Map<String, Value> {
    let mut m = Map::new();
    for k in ["id", "title", "group", "created", "updated"] {
        if let Some(v) = c.get(k) {
            m.insert(k.into(), v.clone());
        }
    }
    m.insert("n".into(), n.into());
    if let Some(s) = c.get("source").filter(|s| truthy(s)) {
        m.insert("source".into(), s.clone());
    }
    m
}

/// The place of the item with this id, or 404.
fn find(items: &Value, id: &str) -> Res<usize> {
    items
        .as_array()
        .and_then(|a| {
            a.iter()
                .position(|x| x.get("id").and_then(Value::as_str) == Some(id))
        })
        .ok_or_else(|| ChatError::new("unknown id", 404))
}

fn check_id(v: Option<&Value>) -> Res<&str> {
    v.and_then(Value::as_str)
        .filter(|s| is_id(s))
        .ok_or_else(|| bad("unknown id"))
}

fn group(d: &Value, g: Option<&Value>) -> Res<Option<String>> {
    match g {
        None | Some(Value::Null) => Ok(None),
        Some(g) => {
            let id = check_id(Some(g))?;
            find(&d["groups"], id)?;
            Ok(Some(id.to_string()))
        }
    }
}

/// An imported chat's id comes from its source, so an import run again after an interruption
/// writes the same file again instead of leaving one the index never named; a clash falls back
/// to a random id.
fn import_id(source: &str, taken: &HashSet<String>) -> String {
    let h = hex::encode(Sha256::digest(format!("brahma-import:{source}").as_bytes()));
    let i = h[..16].to_string();
    if taken.contains(&i) {
        token_hex8()
    } else {
        i
    }
}

/// Python's str.isspace, which str.split() splits on.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn title(v: Option<&Value>, default: &str) -> Res<String> {
    let s = match v {
        None | Some(Value::Null) => return Ok(default.to_string()),
        Some(Value::String(s)) => s,
        Some(_) => return Err(bad("a title is text")),
    };
    let t: String = s
        .split(py_space)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(MAX_TITLE)
        .collect();
    Ok(if t.is_empty() { default.to_string() } else { t })
}

const ICON_ERR: &str = "icon: a built-in name or one emoji";

fn so(c: char) -> bool {
    let c = c as u32;
    SO_RANGES
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn allowed_non_so(c: char) -> bool {
    matches!(c, '\u{200d}' | '\u{fe0f}' | '\u{20e3}') || ('\u{1f3fb}'..='\u{1f3ff}').contains(&c)
}

/// A valid icon or None. A built-in name in GROUP_ICONS, or a single emoji: at most 16 UTF-8
/// bytes with exactly one 'So' (symbol, other) character, ZWJ sequences, skin-tone modifiers,
/// keycaps and regional-indicator pairs counting as one.
fn icon(v: Option<&Value>) -> Res<Option<String>> {
    let s = match v {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(bad(ICON_ERR)),
    };
    if GROUP_ICONS.contains(&s) {
        return Ok(Some(s.to_string()));
    }
    let cs: Vec<char> = s.chars().collect();
    // a keycap: a digit, # or * with an optional VS-16 and U+20E3; its first character is not
    // 'So', so it is matched whole here
    if (cs.len() == 2 || cs.len() == 3)
        && "0123456789#*".contains(cs[0])
        && cs[cs.len() - 1] == '\u{20e3}'
        && (cs.len() == 2 || cs[1] == '\u{fe0f}')
    {
        return Ok(Some(s.to_string()));
    }
    // a lone surrogate (held as a private-use character) is not 'So' and is refused below
    if s.len() > 16 || cs.iter().any(|&c| !so(c) && !allowed_non_so(c)) {
        return Err(bad(ICON_ERR));
    }
    let regional = |c: char| ('\u{1f1e6}'..='\u{1f1ff}').contains(&c);
    let (mut count, mut i) = (0, 0);
    while i < cs.len() {
        let c = cs[i];
        if so(c) {
            if i > 0 && cs[i - 1] == '\u{200d}' {
                i += 1;
                continue;
            }
            if regional(c) && i + 1 < cs.len() && regional(cs[i + 1]) {
                count += 1;
                i += 2;
                continue;
            }
            count += 1;
        }
        i += 1;
    }
    if count != 1 {
        return Err(bad(ICON_ERR));
    }
    Ok(Some(s.to_string()))
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// A message's reply_to, {index, excerpt}: kept only when the index is an int at an earlier
/// place (0 <= index < position) and the excerpt is text, cut to 200 characters. A malformed
/// reply_to is dropped, not an error.
fn reply_to(v: Option<&Value>, position: usize) -> Option<Value> {
    let v = v?.as_object()?;
    let index = v.get("index")?;
    let i = index
        .as_u64()
        .filter(|_| index.is_i64() || index.is_u64())?;
    if i >= position as u64 {
        return None;
    }
    let excerpt = v.get("excerpt")?.as_str()?;
    Some(serde_json::json!({"index": i, "excerpt": cut(excerpt, 200)}))
}

/// A chat's messages, checked and cleaned: {role: user|assistant, content: text} with the
/// optional fields the store keeps (display, privacy, reaction, notes, reply_to, pictures, run,
/// versions); anything else is dropped. More than MAX_MESSAGES, or more than MAX_CHAT_BYTES as Python's json.dumps
/// writes it, is refused.
pub fn messages(v: Option<&Value>) -> Res<Vec<Value>> {
    let out = checked(v, 0, 0)?;
    let all = Value::Array(out);
    if to_json(&all, true).len() > MAX_CHAT_BYTES {
        return Err(ChatError::new(
            format!(
                "this chat is over {} MB and is not saved; start a new one",
                MAX_CHAT_BYTES >> 20
            ),
            413,
        ));
    }
    match all {
        Value::Array(out) => Ok(out),
        _ => unreachable!("built as a list"),
    }
}

/// A message's other versions, {at, tails}. One that is malformed refuses the save: dropping it
/// would lose what somebody wrote.
fn versions(v: &Value, place: usize, depth: usize) -> Res<Value> {
    let wrong =
        || bad("versions: {at: this one's place, tails: the others, each a list of messages}");
    if depth >= MAX_VERSION_DEPTH {
        return Err(bad(format!(
            "versions: at most {MAX_VERSION_DEPTH} inside each other"
        )));
    }
    let tails = v.get("tails").and_then(Value::as_array).ok_or_else(wrong)?;
    let at = v.get("at").and_then(Value::as_u64).ok_or_else(wrong)?;
    if tails.is_empty() || at > tails.len() as u64 {
        return Err(wrong());
    }
    let mut out = Vec::with_capacity(tails.len());
    for t in tails {
        let t = checked(Some(t), place, depth + 1)?;
        // the versions of the message itself are these, so its other tails carry none
        if t.first().map_or(true, |m| m.get("versions").is_some()) {
            return Err(wrong());
        }
        out.push(Value::Array(t));
    }
    Ok(serde_json::json!({"at": at, "tails": out}))
}

/// The messages of one list; the first is at `place` in its chat.
fn checked(v: Option<&Value>, place: usize, depth: usize) -> Res<Vec<Value>> {
    let list = match v {
        Some(Value::Array(a)) if a.len() <= MAX_MESSAGES => a,
        _ => return Err(bad(format!("messages: a list of at most {MAX_MESSAGES}"))),
    };
    let mut out = Vec::with_capacity(list.len());
    for (position, m) in (place..).zip(list) {
        let role = m.get("role").and_then(Value::as_str);
        let content = m.get("content").and_then(Value::as_str);
        let (Some(role @ ("user" | "assistant")), Some(content), true) =
            (role, content, m.is_object())
        else {
            return Err(bad(
                "messages: each one is {role: user|assistant, content: text}",
            ));
        };
        let mut item = Map::new();
        item.insert("role".into(), role.into());
        item.insert("content".into(), content.into());
        if role == "user" {
            if let Some(d) = m.get("display").and_then(Value::as_str) {
                if d != content {
                    // what was typed, when files were folded into content
                    item.insert("display".into(), cut(d, 8000).into());
                }
            }
        }
        if role == "assistant" && m.get("privacy").and_then(Value::as_str) == Some("mesh") {
            item.insert("privacy".into(), "mesh".into()); // the reply ran in mesh privacy mode
        }
        if let Some(r) = m.get("reaction").and_then(Value::as_str) {
            if REACTIONS.contains(&r) {
                item.insert("reaction".into(), r.into());
            }
        }
        if role == "assistant" {
            if let Some(ns) = m.get("notes").and_then(Value::as_array) {
                let mut notes = Vec::new();
                for n in ns {
                    let kind = n.get("kind").and_then(Value::as_str);
                    let Some(kind) = kind.filter(|k| NOTE_KINDS.contains(k)) else {
                        continue;
                    };
                    let t = n.get("title").and_then(Value::as_str);
                    let Some(t) = t.filter(|t| t.chars().count() <= 60) else {
                        continue;
                    };
                    let x = n.get("text").and_then(Value::as_str);
                    let Some(x) = x.filter(|x| x.chars().count() <= 400) else {
                        continue;
                    };
                    notes.push(serde_json::json!({"kind": kind, "title": t, "text": x}));
                    if notes.len() >= 6 {
                        break;
                    }
                }
                if !notes.is_empty() {
                    item.insert("notes".into(), Value::Array(notes));
                }
            }
        }
        if let Some(r) = reply_to(m.get("reply_to"), position) {
            item.insert("reply_to".into(), r); // the earlier message this one answers
        }
        if let Some(p) = m.get("pictures").and_then(Value::as_array) {
            let names: Vec<Value> = p
                .iter()
                .filter_map(Value::as_str)
                .take(MAX_PICTURES)
                .map(|n| cut(n, 200).into())
                .collect();
            if role == "user" && !names.is_empty() {
                item.insert("pictures".into(), Value::Array(names));
            }
        }
        let run = m.get("run").and_then(Value::as_str);
        if let Some(run) = run.filter(|r| role == "assistant" && (1..=64).contains(&r.len())) {
            item.insert("run".into(), run.into());
        }
        if let Some(v) = m.get("versions").filter(|v| !v.is_null()) {
            item.insert("versions".into(), versions(v, position, depth)?);
        }
        out.push(Value::Object(item));
    }
    Ok(out)
}

/// Messages without their reactions and notes: what counts as new chatting.
fn bare(msgs: &[Value]) -> Vec<Value> {
    msgs.iter()
        .map(|m| match m {
            Value::Object(o) => {
                let mut o = o.clone();
                o.remove("reaction");
                o.remove("notes");
                Value::Object(o)
            }
            other => other.clone(),
        })
        .collect()
}

/// `new` with the reactions, notes, reply_to, pictures, run and versions of `old` carried over, message by message,
/// where the message at the same place has the same role and content: saving a chat again does
/// not wipe the owner's reactions, an assistant message's notes or a message's other versions, or
/// drop a reply's link.
pub fn keep_reactions(old: Option<&[Value]>, mut new: Vec<Value>) -> Vec<Value> {
    for (o, n) in old.unwrap_or_default().iter().zip(new.iter_mut()) {
        let same = o.get("role") == n.get("role") && o.get("content") == n.get("content");
        let Some(n) = n.as_object_mut().filter(|_| same) else {
            continue;
        };
        for k in [
            "reaction", "notes", "reply_to", "pictures", "run", "versions",
        ] {
            if let Some(v) = o.get(k).filter(|v| truthy(v)) {
                if !n.contains_key(k) {
                    n.insert(k.into(), v.clone());
                }
            }
        }
    }
    new
}

// -- files and locks ----------------------------------------------------------------------------

fn io_err(p: &Path, e: std::io::Error) -> ChatError {
    ChatError::new(
        format!("the chat store {} cannot be written: {e}", p.display()),
        500,
    )
}

fn remove_if_there(p: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(p) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// os.replace; on Windows a target another process has open is retried for up to a second.
pub(crate) fn replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    let mut tries = 0;
    loop {
        match std::fs::rename(src, dst) {
            Err(e)
                if cfg!(windows)
                    && e.kind() == std::io::ErrorKind::PermissionDenied
                    && tries < 19 =>
            {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            r => return r,
        }
    }
}

/// Atomically replace `path` with `data` as a 0600 file: a temporary `.<name>.<pid>.<hex>.tmp`
/// beside it (O_EXCL, O_NOFOLLOW), renamed over (privatefile.write_private).
fn write_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        name.unwrap_or_default(),
        std::process::id(),
        &token_hex8()[..8]
    ));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let res = o.open(&tmp).and_then(|mut f| {
        f.write_all(data)?;
        drop(f);
        replace(&tmp, path)
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// An exclusive lock on a file, shared with other processes (flock; byte 0 with LockFile on
/// Windows, as msvcrt.locking). Released when dropped.
pub(crate) struct FileLock {
    f: File,
}

pub(crate) fn file_lock(p: &Path) -> std::io::Result<FileLock> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        o.mode(0o600);
    }
    let f = o.open(p)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd as _;
        loop {
            // SAFETY: flock on a descriptor this function owns.
            if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } == 0 {
                break;
            }
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
    }
    #[cfg(windows)]
    win::lock(&f)?;
    Ok(FileLock { f })
}

impl Drop for FileLock {
    fn drop(&mut self) {
        #[cfg(windows)]
        win::unlock(&self.f);
        let _ = &self.f; // closing the file releases a flock
    }
}

#[cfg(windows)]
mod win {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle as _;

    #[link(name = "kernel32")]
    extern "system" {
        fn LockFile(h: *mut core::ffi::c_void, lo: u32, hi: u32, nlo: u32, nhi: u32) -> i32;
        fn UnlockFile(h: *mut core::ffi::c_void, lo: u32, hi: u32, nlo: u32, nhi: u32) -> i32;
    }

    const ERROR_LOCK_VIOLATION: i32 = 33;

    /// Byte 0, as msvcrt.locking(fd, LK_NBLCK, 1) after a seek to 0, retried while another
    /// process or thread holds it.
    pub fn lock(f: &File) -> std::io::Result<()> {
        loop {
            // SAFETY: a handle this process owns, for the call's duration.
            if unsafe { LockFile(f.as_raw_handle() as _, 0, 0, 1, 0) } != 0 {
                return Ok(());
            }
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() != Some(ERROR_LOCK_VIOLATION) {
                return Err(e);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    pub fn unlock(f: &File) {
        // SAFETY: as above; unlocking a byte not locked only fails.
        unsafe {
            UnlockFile(f.as_raw_handle() as _, 0, 0, 1, 0);
        }
    }
}

// -- JSON as Python's json module reads and writes it ---------------------------------------------

fn hex4(s: &[u8], at: usize) -> Option<u32> {
    let h = s.get(at..at + 4)?;
    let h = std::str::from_utf8(h).ok()?;
    u32::from_str_radix(h, 16)
        .ok()
        .filter(|_| h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// JSON text with each lone surrogate escape (`\ud83d` with no low half) replaced by the
/// private-use character standing for it, or None when there are none.
fn lone_surrogates(s: &[u8]) -> Option<Vec<u8>> {
    let mut out: Option<Vec<u8>> = None;
    let (mut i, mut copied, mut in_str) = (0, 0, false);
    while i < s.len() {
        let b = s[i];
        if !in_str {
            in_str = b == b'"';
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_str = false;
                i += 1;
            }
            b'\\' if s.get(i + 1) == Some(&b'u') => {
                let Some(u) = hex4(s, i + 2) else {
                    i += 2;
                    continue;
                };
                if (0xD800..=0xDBFF).contains(&u) {
                    let low = s.get(i + 6) == Some(&b'\\')
                        && s.get(i + 7) == Some(&b'u')
                        && hex4(s, i + 8).is_some_and(|l| (0xDC00..=0xDFFF).contains(&l));
                    if low {
                        i += 12;
                        continue;
                    }
                } else if !(0xDC00..=0xDFFF).contains(&u) {
                    i += 6;
                    continue;
                }
                let o = out.get_or_insert_with(|| Vec::with_capacity(s.len()));
                o.extend_from_slice(&s[copied..i]);
                let c = char::from_u32(LONE_BASE + (u - 0xD800)).unwrap_or('\u{fffd}');
                o.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes());
                i += 6;
                copied = i;
            }
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    out.map(|mut o| {
        o.extend_from_slice(&s[copied..]);
        o
    })
}

/// JSON as Python's json.loads reads it, lone surrogate escapes included (see the module docs).
/// A UTF-8 byte order mark is skipped.
pub fn parse_json(raw: &[u8]) -> Result<Value, serde_json::Error> {
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    match lone_surrogates(raw) {
        Some(fixed) => serde_json::from_slice(&fixed),
        None => serde_json::from_slice(raw),
    }
}

/// A float as Python's repr writes it.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let sign = if f < 0.0 { "-" } else { "" };
    let e = format!("{:e}", f.abs());
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let point = exp as usize + 1;
            if digits.len() > point {
                format!("{sign}{}.{}", &digits[..point], &digits[point..])
            } else {
                format!("{sign}{}{}.0", digits, "0".repeat(point - digits.len()))
            }
        } else {
            format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits)
        }
    } else {
        let m = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        let es = if exp < 0 { '-' } else { '+' };
        format!("{sign}{m}e{es}{:02}", exp.abs())
    }
}

fn write_str(out: &mut String, s: &str) {
    use std::fmt::Write as _;
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='\u{7f}' => out.push(c),
            _ => {
                let u = c as u32;
                if u >= LONE_BASE {
                    let _ = write!(out, "\\u{:04x}", u - LONE_BASE + 0xD800);
                } else if u > 0xFFFF {
                    let v = u - 0x10000;
                    let _ = write!(
                        out,
                        "\\u{:04x}\\u{:04x}",
                        0xD800 + (v >> 10),
                        0xDC00 + (v & 0x3FF)
                    );
                } else {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn write_value(out: &mut String, v: &Value, spaced: bool) {
    let (comma, colon) = if spaced { (", ", ": ") } else { (",", ":") };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap_or(0.0))),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_str(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                write_value(out, x, spaced);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                write_str(out, k);
                out.push_str(colon);
                write_value(out, x, spaced);
            }
            out.push('}');
        }
    }
}

/// JSON as Python's json.dumps writes it (ensure_ascii): `spaced` with its default separators
/// (", " and ": "), else compact (",", ":") as the store's files are.
pub fn to_json(v: &Value, spaced: bool) -> String {
    let mut out = String::new();
    write_value(&mut out, v, spaced);
    out
}

// -- HTTP ---------------------------------------------------------------------------------------

type Req = http::Request<axum::body::Body>;
type Resp = axum::response::Response;

fn reply(status: u16, v: &Value, close: bool) -> Resp {
    let mut r = http::Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "application/json")
        .header(http::header::CACHE_CONTROL, "no-store");
    if close {
        r = r.header(http::header::CONNECTION, "close");
    }
    r.body(axum::body::Body::from(to_json(v, true)))
        .unwrap_or_else(|_| axum::response::Response::new(axum::body::Body::empty()))
}

fn error(status: u16, msg: &str) -> Resp {
    reply(status, &serde_json::json!({ "error": msg }), false)
}

async fn blocking<F>(f: F) -> Resp
where
    F: FnOnce() -> Res<Value> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => reply(200, &v, false),
        Ok(Err(e)) => error(e.status, &e.message),
        Err(_) => error(500, "the chat store failed"),
    }
}

async fn list(axum::extract::State(c): axum::extract::State<Arc<Chats>>, req: Req) -> Resp {
    let (parts, _) = req.into_parts();
    let store = c.store(c.account_of(&parts).as_deref());
    blocking(move || store.summary()).await
}

async fn one(axum::extract::State(c): axum::extract::State<Arc<Chats>>, req: Req) -> Resp {
    let (parts, _) = req.into_parts();
    let store = c.store(c.account_of(&parts).as_deref());
    let id = parts
        .uri
        .path()
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    blocking(move || store.get(&id)).await
}

async fn change(axum::extract::State(c): axum::extract::State<Arc<Chats>>, req: Req) -> Resp {
    let (parts, body) = req.into_parts();
    let ctype = parts
        .headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ctype.contains("json") {
        return error(415, "send application/json");
    }
    let n: usize = parts
        .headers
        .get(http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    if n > MAX_BODY {
        return reply(
            413,
            &serde_json::json!({"error": "request too large"}),
            true,
        );
    }
    let raw = if n == 0 {
        Vec::new()
    } else {
        match axum::body::to_bytes(body, n).await {
            Ok(b) => b.to_vec(),
            Err(_) => {
                return reply(
                    413,
                    &serde_json::json!({"error": "request too large"}),
                    true,
                )
            }
        }
    };
    let parsed = if raw.is_empty() {
        Ok(Value::Object(Map::new()))
    } else {
        parse_json(&raw)
    };
    let Ok(body) = parsed else {
        return error(400, "the body is not JSON");
    };
    let store = c.store(c.account_of(&parts).as_deref());
    blocking(move || store.apply(&body)).await
}

async fn not_found() -> Resp {
    error(404, "not found")
}

/// The saved-chats routes (see the module docs), for the dashboard front to `.merge()`:
/// GET /api/chats, GET /api/chats/<id> and POST /api/chats, each served for the account
/// [`Chats::account_of`] names.
pub fn router(chats: Arc<Chats>) -> axum::Router {
    use axum::routing::get;
    axum::Router::new()
        .route("/api/chats", get(list).post(change))
        .route("/api/chats/", get(one).post(not_found))
        .route("/api/chats/{*rest}", get(one).post(not_found))
        .with_state(chats)
}

/// Unicode general category So (symbol, other), as Python 3.13's unicodedata (Unicode 15.1)
/// has it, in inclusive ranges.
#[rustfmt::skip]
const SO_RANGES: &[(u32, u32)] = &[
    (0xA6, 0xA6), (0xA9, 0xA9), (0xAE, 0xAE), (0xB0, 0xB0), (0x482, 0x482),
    (0x58D, 0x58E), (0x60E, 0x60F), (0x6DE, 0x6DE), (0x6E9, 0x6E9), (0x6FD, 0x6FE),
    (0x7F6, 0x7F6), (0x9FA, 0x9FA), (0xB70, 0xB70), (0xBF3, 0xBF8), (0xBFA, 0xBFA),
    (0xC7F, 0xC7F), (0xD4F, 0xD4F), (0xD79, 0xD79), (0xF01, 0xF03), (0xF13, 0xF13),
    (0xF15, 0xF17), (0xF1A, 0xF1F), (0xF34, 0xF34), (0xF36, 0xF36), (0xF38, 0xF38),
    (0xFBE, 0xFC5), (0xFC7, 0xFCC), (0xFCE, 0xFCF), (0xFD5, 0xFD8), (0x109E, 0x109F),
    (0x1390, 0x1399), (0x166D, 0x166D), (0x1940, 0x1940), (0x19DE, 0x19FF), (0x1B61, 0x1B6A),
    (0x1B74, 0x1B7C), (0x2100, 0x2101), (0x2103, 0x2106), (0x2108, 0x2109), (0x2114, 0x2114),
    (0x2116, 0x2117), (0x211E, 0x2123), (0x2125, 0x2125), (0x2127, 0x2127), (0x2129, 0x2129),
    (0x212E, 0x212E), (0x213A, 0x213B), (0x214A, 0x214A), (0x214C, 0x214D), (0x214F, 0x214F),
    (0x218A, 0x218B), (0x2195, 0x2199), (0x219C, 0x219F), (0x21A1, 0x21A2), (0x21A4, 0x21A5),
    (0x21A7, 0x21AD), (0x21AF, 0x21CD), (0x21D0, 0x21D1), (0x21D3, 0x21D3), (0x21D5, 0x21F3),
    (0x2300, 0x2307), (0x230C, 0x231F), (0x2322, 0x2328), (0x232B, 0x237B), (0x237D, 0x239A),
    (0x23B4, 0x23DB), (0x23E2, 0x2426), (0x2440, 0x244A), (0x249C, 0x24E9), (0x2500, 0x25B6),
    (0x25B8, 0x25C0), (0x25C2, 0x25F7), (0x2600, 0x266E), (0x2670, 0x2767), (0x2794, 0x27BF),
    (0x2800, 0x28FF), (0x2B00, 0x2B2F), (0x2B45, 0x2B46), (0x2B4D, 0x2B73), (0x2B76, 0x2B95),
    (0x2B97, 0x2BFF), (0x2CE5, 0x2CEA), (0x2E50, 0x2E51), (0x2E80, 0x2E99), (0x2E9B, 0x2EF3),
    (0x2F00, 0x2FD5), (0x2FF0, 0x2FFF), (0x3004, 0x3004), (0x3012, 0x3013), (0x3020, 0x3020),
    (0x3036, 0x3037), (0x303E, 0x303F), (0x3190, 0x3191), (0x3196, 0x319F), (0x31C0, 0x31E3),
    (0x31EF, 0x31EF), (0x3200, 0x321E), (0x322A, 0x3247), (0x3250, 0x3250), (0x3260, 0x327F),
    (0x328A, 0x32B0), (0x32C0, 0x33FF), (0x4DC0, 0x4DFF), (0xA490, 0xA4C6), (0xA828, 0xA82B),
    (0xA836, 0xA837), (0xA839, 0xA839), (0xAA77, 0xAA79), (0xFD40, 0xFD4F), (0xFDCF, 0xFDCF),
    (0xFDFD, 0xFDFF), (0xFFE4, 0xFFE4), (0xFFE8, 0xFFE8), (0xFFED, 0xFFEE), (0xFFFC, 0xFFFD),
    (0x10137, 0x1013F), (0x10179, 0x10189), (0x1018C, 0x1018E), (0x10190, 0x1019C), (0x101A0, 0x101A0),
    (0x101D0, 0x101FC), (0x10877, 0x10878), (0x10AC8, 0x10AC8), (0x1173F, 0x1173F), (0x11FD5, 0x11FDC),
    (0x11FE1, 0x11FF1), (0x16B3C, 0x16B3F), (0x16B45, 0x16B45), (0x1BC9C, 0x1BC9C), (0x1CF50, 0x1CFC3),
    (0x1D000, 0x1D0F5), (0x1D100, 0x1D126), (0x1D129, 0x1D164), (0x1D16A, 0x1D16C), (0x1D183, 0x1D184),
    (0x1D18C, 0x1D1A9), (0x1D1AE, 0x1D1EA), (0x1D200, 0x1D241), (0x1D245, 0x1D245), (0x1D300, 0x1D356),
    (0x1D800, 0x1D9FF), (0x1DA37, 0x1DA3A), (0x1DA6D, 0x1DA74), (0x1DA76, 0x1DA83), (0x1DA85, 0x1DA86),
    (0x1E14F, 0x1E14F), (0x1ECAC, 0x1ECAC), (0x1ED2E, 0x1ED2E), (0x1F000, 0x1F02B), (0x1F030, 0x1F093),
    (0x1F0A0, 0x1F0AE), (0x1F0B1, 0x1F0BF), (0x1F0C1, 0x1F0CF), (0x1F0D1, 0x1F0F5), (0x1F10D, 0x1F1AD),
    (0x1F1E6, 0x1F202), (0x1F210, 0x1F23B), (0x1F240, 0x1F248), (0x1F250, 0x1F251), (0x1F260, 0x1F265),
    (0x1F300, 0x1F3FA), (0x1F400, 0x1F6D7), (0x1F6DC, 0x1F6EC), (0x1F6F0, 0x1F6FC), (0x1F700, 0x1F776),
    (0x1F77B, 0x1F7D9), (0x1F7E0, 0x1F7EB), (0x1F7F0, 0x1F7F0), (0x1F800, 0x1F80B), (0x1F810, 0x1F847),
    (0x1F850, 0x1F859), (0x1F860, 0x1F887), (0x1F890, 0x1F8AD), (0x1F8B0, 0x1F8B1), (0x1F900, 0x1FA53),
    (0x1FA60, 0x1FA6D), (0x1FA70, 0x1FA7C), (0x1FA80, 0x1FA88), (0x1FA90, 0x1FABD), (0x1FABF, 0x1FAC5),
    (0x1FACE, 0x1FADB), (0x1FAE0, 0x1FAE8), (0x1FAF0, 0x1FAF8), (0x1FB00, 0x1FB92), (0x1FB94, 0x1FBCA),
];

#[cfg(test)]
#[path = "chats_tests.rs"]
mod tests;
