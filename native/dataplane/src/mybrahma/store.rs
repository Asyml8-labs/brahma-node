// SPDX-License-Identifier: AGPL-3.0-only
//! What an activated node keeps about its Mybrahma account, in BRAHMA_HOME/mybrahma/ (the same
//! files brahma/mybrahma/store.py reads and writes; the CLI and this process share them):
//!
//! ```text
//! certificate.jws   the node certificate (the mothership-signed JWS)
//! state.json        account, devices, heartbeat bookkeeping, pending mesh keys
//! revocations.json  the last signed revocation list ({"jws": ...})
//! directory.json    the last signed directory ({"jws": ...}), for the globe
//! notice.json       why this device was unpaired, kept for the activation screen
//! ```
//!
//! The directory is 0700 and every file 0600 (auth::write_private). Each read-modify-write of the
//! state holds an exclusive lock on state.json.lock, which the Python side takes too (flock, or a
//! one-byte LockFile on Windows, as osplat.lock does). The feature-use counts (BRAHMA_HOME/usage.log,
//! brahma/usage.py) are taken and acknowledged here for the heartbeat, under usage.log.lock, and the
//! heartbeat holds mybrahma/usage.lock from taking them until the mothership answers.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::auth::{make_private_dir, write_private};

pub const DIR: &str = "mybrahma";
pub const CERT: &str = "certificate.jws";
pub const STATE: &str = "state.json";
pub const REVOCATIONS: &str = "revocations.json";
pub const DIRECTORY: &str = "directory.json";
pub const NOTICE: &str = "notice.json";

/// An exclusive lock on a lock file, held until dropped.
pub struct FileLock(File);

impl FileLock {
    pub fn acquire(path: &Path) -> io::Result<FileLock> {
        if let Some(d) = path.parent() {
            make_private_dir(d)?;
        }
        let mut o = OpenOptions::new();
        o.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            o.mode(0o600);
        }
        let f = o.open(path)?;
        lock(&f)?;
        Ok(FileLock(f))
    }
}

#[cfg(unix)]
fn lock(f: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    loop {
        // SAFETY: flock on a descriptor this File owns
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

#[cfg(windows)]
fn lock(f: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Storage::FileSystem::{LockFileEx, LOCKFILE_EXCLUSIVE_LOCK};
    use windows_sys::Win32::System::IO::OVERLAPPED;
    // byte 0, one byte: the range msvcrt.locking takes (osplat.lock)
    // SAFETY: a zeroed OVERLAPPED is offset 0; the handle is this File's
    let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe { LockFileEx(f.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut ov) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

impl Drop for FileLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd as _;
            // SAFETY: as in lock()
            unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle as _;
            // SAFETY: as in lock()
            unsafe {
                windows_sys::Win32::Storage::FileSystem::UnlockFile(
                    self.0.as_raw_handle(),
                    0,
                    0,
                    1,
                    0,
                )
            };
        }
    }
}

fn read_json(path: &Path) -> Map<String, Value> {
    match std::fs::read(path).map(|b| serde_json::from_slice::<Value>(&b)) {
        Ok(Ok(Value::Object(m))) => m,
        _ => Map::new(),
    }
}

pub struct Store {
    pub home: PathBuf,
    pub dir: PathBuf,
}

impl Store {
    pub fn new(home: &Path) -> Store {
        Store {
            home: home.to_path_buf(),
            dir: home.join(DIR),
        }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// The state's lock (state.json.lock): hold it for one read-modify-write, never across a wait.
    pub fn lock(&self) -> io::Result<FileLock> {
        FileLock::acquire(&self.path(&format!("{STATE}.lock")))
    }

    /// Held by a heartbeat from taking the feature-use counts until the mothership answers.
    pub fn usage_lock(&self) -> io::Result<FileLock> {
        FileLock::acquire(&self.path("usage.lock"))
    }

    /// Written by an atomic replace: a read needs no lock.
    pub fn state(&self) -> Map<String, Value> {
        read_json(&self.path(STATE))
    }

    /// Write the state; the caller holds `lock()`.
    pub fn save_state(&self, st: &Map<String, Value>) -> io::Result<()> {
        let raw = serde_json::to_vec_pretty(st).expect("JSON");
        write_private(&self.path(STATE), &raw)
    }

    /// Change some fields of the state, as it is now on disk.
    pub fn update(&self, changes: Map<String, Value>) -> io::Result<Map<String, Value>> {
        let _l = self.lock()?;
        let mut st = self.state();
        st.extend(changes);
        self.save_state(&st)?;
        Ok(st)
    }

    pub fn certificate(&self) -> Option<String> {
        let c = std::fs::read_to_string(self.path(CERT)).ok()?;
        let c = c.trim();
        (!c.is_empty()).then(|| c.to_string())
    }

    pub fn save_certificate(&self, jws: &str) -> io::Result<()> {
        write_private(&self.path(CERT), format!("{}\n", jws.trim()).as_bytes())
    }

    /// Activation is one-time: a node stays activated while it has an account, even with a
    /// lapsed certificate. Only an unpair or evict notice undoes it.
    pub fn activated(&self) -> bool {
        crate::canon::truthy(self.state().get("account")) && self.certificate().is_some()
    }

    pub fn signed(&self, name: &str) -> Map<String, Value> {
        read_json(&self.path(name))
    }

    pub fn save_signed(&self, name: &str, doc: &Value) -> io::Result<()> {
        write_private(&self.path(name), doc.to_string().as_bytes())
    }

    pub fn notice(&self) -> Map<String, Value> {
        read_json(&self.path(NOTICE))
    }

    /// Delete the certificate and pairing state (an unpaired device returns to activation), and
    /// keep `notice` for the activation screen.
    pub fn clear(&self, notice: &Value) -> io::Result<()> {
        let _l = self.lock()?;
        for name in [CERT, STATE, REVOCATIONS, DIRECTORY, NOTICE] {
            let _ = std::fs::remove_file(self.path(name));
        }
        write_private(&self.path(NOTICE), notice.to_string().as_bytes())
    }

    /// config.json, or {} when it is missing or unreadable.
    pub fn config(&self) -> Map<String, Value> {
        read_json(&self.home.join("config.json"))
    }
}

// -- feature-use counts (brahma/usage.py) -------------------------------------------------------

const LOG: &str = "usage.log";
/// usage.log's first line while a batch is out: "#batch <id> <bytes>\n"
const BATCH: &[u8] = b"#batch ";
/// bytes of uses in one heartbeat; a backlog goes out over several
const MAX_BATCH: usize = 64 * 1024;

fn log_lock(home: &Path) -> io::Result<FileLock> {
    FileLock::acquire(&home.join(format!("{LOG}.lock")))
}

/// Counting is on unless config.json says `"usage_stats": false` (an unreadable one may say so).
pub fn usage_enabled(home: &Path) -> bool {
    match std::fs::read(home.join("config.json")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(_) => false,
        Ok(raw) => match serde_json::from_slice::<Value>(&raw) {
            Ok(Value::Object(m)) => m.get("usage_stats") != Some(&Value::Bool(false)),
            _ => false,
        },
    }
}

/// usage.log as (batch id or None, the batch's uses, the uses after it).
fn split(data: &[u8]) -> (Option<String>, &[u8], &[u8]) {
    if !data.starts_with(BATCH) {
        return (None, &[], data);
    }
    let nl = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let rest = &data[(nl + 1).min(data.len())..];
    let head = String::from_utf8_lossy(&data[BATCH.len()..nl]).to_string();
    let parts: Vec<&str> = head.split_whitespace().collect();
    match (
        parts.as_slice(),
        parts.get(1).and_then(|n| n.parse::<usize>().ok()),
    ) {
        ([bid, _], Some(n)) => {
            let n = n.min(rest.len());
            (Some(bid.to_string()), &rest[..n], &rest[n..])
        }
        _ => (None, &[], rest), // a damaged header: its uses count again
    }
}

fn counts(data: &[u8]) -> Map<String, Value> {
    let text = String::from_utf8_lossy(data);
    let mut order: Vec<(String, u64)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for line in text.lines().map(str::trim) {
        let ok = (1..=32).contains(&line.len())
            && line
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_');
        if !ok {
            continue;
        }
        match at.get(line) {
            Some(&i) => order[i].1 += 1,
            None => {
                at.insert(line.to_string(), order.len());
                order.push((line.to_string(), 1));
            }
        }
    }
    // stable: ties keep first-seen order, as Counter does
    order.sort_by_key(|o| std::cmp::Reverse(o.1));
    // the mothership keeps 64 names a day and drops a count over 100000: send a capped count
    order
        .into_iter()
        .take(64)
        .map(|(k, n)| (k, Value::from(n.min(100_000))))
        .collect()
}

/// The next batch of counts and its id, or None. Until `usage_done` acknowledges it, every call
/// returns the same batch with the same id, so a batch the mothership stored but whose reply was
/// lost is not added twice.
pub fn usage_take(home: &Path) -> Option<(Map<String, Value>, String)> {
    let path = home.join(LOG);
    let _l = log_lock(home).ok()?;
    let data = std::fs::read(&path).ok()?;
    let (bid, batch, rest) = split(&data);
    if let Some(bid) = bid {
        return Some((counts(batch), bid));
    }
    let cut = match rest[..rest.len().min(MAX_BATCH)]
        .iter()
        .rposition(|&b| b == b'\n')
    {
        Some(i) => i + 1,
        None => rest
            .iter()
            .position(|&b| b == b'\n')
            .map_or(rest.len(), |i| i + 1),
    };
    let batch = &rest[..cut];
    if batch.is_empty() {
        return None;
    }
    let bid = hex::encode(rand::random::<[u8; 16]>());
    let mut out = BATCH.to_vec();
    out.extend_from_slice(format!("{bid} {}\n", batch.len()).as_bytes());
    out.extend_from_slice(rest);
    write_private(&path, &out).ok()?; // in one step
    Some((counts(batch), bid))
}

/// The mothership accepted batch `batch_id`: drop it, keeping every use counted since.
pub fn usage_done(home: &Path, batch_id: &str) {
    let path = home.join(LOG);
    let Ok(_l) = log_lock(home) else {
        return;
    };
    let Ok(data) = std::fs::read(&path) else {
        return;
    };
    let (bid, _, rest) = split(&data);
    if bid.as_deref() != Some(batch_id) {
        return;
    }
    let _ = if rest.is_empty() {
        std::fs::remove_file(&path)
    } else {
        write_private(&path, rest) // a new file in one step: never half written
    };
}

/// Delete counts that were not sent (this device left its account), after any heartbeat in
/// flight. The caller holds no usage lock.
pub fn usage_discard(store: &Store) {
    let Ok(_h) = store.usage_lock() else {
        return;
    };
    let Ok(_l) = log_lock(&store.home) else {
        return;
    };
    let _ = std::fs::remove_file(store.home.join(LOG));
}

#[cfg(test)]
mod tests {
    use super::*;

    // tests/test_usage.py covers bump/take/done from Python; this is the same log read here
    #[test]
    fn a_batch_goes_out_once_and_later_uses_are_kept() {
        let d = tempfile::tempdir().unwrap();
        let h = d.path();
        assert!(usage_enabled(h) && usage_take(h).is_none());
        std::fs::write(h.join(LOG), "chat\nchat\nsearch\nNOT ok\n").unwrap();
        let (c, bid) = usage_take(h).unwrap();
        assert_eq!(
            Value::Object(c.clone()),
            serde_json::json!({"chat": 2, "search": 1})
        );
        // the same batch again until it is acknowledged, with uses appended meanwhile kept apart
        let mut f = OpenOptions::new().append(true).open(h.join(LOG)).unwrap();
        std::io::Write::write_all(&mut f, b"graph\n").unwrap();
        assert_eq!(usage_take(h).unwrap(), (c, bid.clone()));
        usage_done(h, "another");
        usage_done(h, &bid);
        assert_eq!(std::fs::read_to_string(h.join(LOG)).unwrap(), "graph\n");
        let (c, bid) = usage_take(h).unwrap();
        assert_eq!(c.len(), 1);
        usage_done(h, &bid);
        assert!(!h.join(LOG).exists());
        std::fs::write(h.join("config.json"), r#"{"usage_stats": false}"#).unwrap();
        assert!(!usage_enabled(h));
        std::fs::write(h.join("config.json"), "{").unwrap();
        assert!(!usage_enabled(h));
    }

    #[test]
    fn state_updates_merge_and_clear_keeps_the_notice() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path());
        assert!(s.state().is_empty() && !s.activated());
        let one = |k: &str, v: Value| {
            let mut m = Map::new();
            m.insert(k.into(), v);
            m
        };
        s.update(one("account", "a".into())).unwrap();
        s.update(one("last_ts", 5.into())).unwrap();
        s.save_certificate("x.y.z").unwrap();
        assert!(s.activated() && s.state()["account"] == "a" && s.state()["last_ts"] == 5);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&s.path(STATE)), 0o600);
            assert_eq!(mode(&s.dir), 0o700);
        }
        s.clear(&serde_json::json!({"mode": "unpair"})).unwrap();
        assert!(!s.activated() && s.state().is_empty() && s.notice()["mode"] == "unpair");
    }
}
