// SPDX-License-Identifier: AGPL-3.0-only
//! The files an outside agent changes: the folder before and after a run, and the way back
//! (docs/agents-outside.md).

use super::acp::realpath;
use super::outside::MAX_FILES;
use super::Halt;
use crate::code::paths::is_secret;
use crate::code::sandbox::DEPENDENCY_DIRS;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, Metadata};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Originals kept for undo: one file, and all of them.
const KEEP_FILE: u64 = 20 << 20;
const KEEP_ALL: u64 = 300 << 20;
/// What is kept, a line each.
const LIST: &str = "kept.jsonl";

/// What a path was when the folder was looked at.
#[derive(Debug, Clone, PartialEq)]
enum Was {
    Dir,
    Link(PathBuf),
    File {
        size: u64,
        changed: (Option<SystemTime>, i64, i64),
        mode: u32,
    },
}

/// What a path was before the agent's change.
#[derive(Debug, Clone)]
enum Kept {
    Missing,
    Link(PathBuf),
    /// its permissions and the copy of it, where there is one
    File(Option<u32>, Option<PathBuf>),
}

type Seen = BTreeMap<PathBuf, Was>;

/// A file's original is copied before the owner's yes reaches the agent: the files named in an
/// edit, and every file (up to KEEP_ALL) before the first command, which can change any of them.
pub(super) struct Files {
    root: PathBuf,
    /// where the copies go
    dir: PathBuf,
    before: Seen,
    /// real paths of the files in the folder that hold keys
    pub secrets: Vec<PathBuf>,
    kept: BTreeMap<PathBuf, Kept>,
    size: u64,
    all: bool,
}

impl Files {
    pub fn new(root: &Path, dir: &Path) -> Result<Files, Halt> {
        let mut secrets = Vec::new();
        Ok(Files {
            before: scan(root, &mut |p| {
                let rel = super::shown(p, root);
                if is_secret(&rel) {
                    secrets.push(realpath(p));
                }
            })?,
            root: root.into(),
            dir: dir.into(),
            secrets,
            kept: BTreeMap::new(),
            size: 0,
            all: false,
        })
    }

    /// Keep the originals of `paths`, and write down that they are kept: this process may end before
    /// the run does (`cut_short`).
    pub fn keep(&mut self, paths: &[PathBuf]) -> io::Result<()> {
        let mut lines = String::new();
        for p in paths {
            if let Some(kept) = self.keep_one(p).and_then(|k| item(p, k)) {
                lines += &format!("{kept}\n");
            }
        }
        let mut list = File::options();
        let mut list = list.append(true).create(true).open(self.dir.join(LIST))?;
        list.write_all(lines.as_bytes())
    }

    fn keep_one(&mut self, path: &Path) -> Option<&Kept> {
        if self.kept.contains_key(path) {
            return None;
        }
        let kept = match path.symlink_metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Kept::Missing,
            Err(_) => Kept::File(None, None),
            Ok(m) if m.is_symlink() => match std::fs::read_link(path) {
                Ok(to) => Kept::Link(to),
                Err(_) => Kept::File(None, None),
            },
            Ok(m) if m.is_dir() => return None,
            Ok(m) if m.is_file() => Kept::File(Some(mode(&m)), self.copy(path, m.len())),
            Ok(_) => Kept::Missing,
        };
        Some(self.kept.entry(path.into()).or_insert(kept))
    }

    fn copy(&mut self, path: &Path, size: u64) -> Option<PathBuf> {
        if size > KEEP_FILE || self.size + size > KEEP_ALL {
            return None;
        }
        let to = self.dir.join(self.kept.len().to_string());
        self.size += copy_new(path, &to).ok()?;
        Some(to)
    }

    pub fn keep_all(&mut self) -> io::Result<()> {
        if !self.all {
            self.keep(&self.before.keys().cloned().collect::<Vec<_>>())?;
            self.all = true;
        }
        Ok(())
    }

    /// What changed, as `put_back` takes it.
    pub fn changed(&self) -> Vec<Value> {
        let there = |p: &Path| p.symlink_metadata().is_ok();
        let after = scan(&self.root, &mut |_| {}).unwrap_or_else(|_| {
            // it made a great many files: look only at the known ones
            let known = self.before.iter().filter(|(p, _)| there(p));
            known.map(|(p, w)| (p.clone(), w.clone())).collect()
        });
        let all = self.before.keys().chain(after.keys());
        let all: BTreeSet<&PathBuf> = all.chain(self.kept.keys()).collect();
        let mut out = Vec::new();
        for p in all {
            let (was, now, kept) = (self.before.get(p), after.get(p), self.kept.get(p));
            let same = || matches!(kept, Some(Kept::File(_, Some(copy))) if same(copy, p));
            let untouched = match (was, now, kept) {
                (None, None, Some(Kept::Missing)) => !there(p),
                (None, None, Some(Kept::File(..))) => same(),
                (None, None, _) => there(p),
                // touched, or written back as it was
                (Some(Was::File { mode: a, .. }), Some(Was::File { mode: b, .. }), _) => {
                    was == now || (a == b && same())
                }
                _ => was == now,
            };
            if untouched {
                continue;
            }
            let gone = Kept::File(None, None);
            let kept = match (was, kept) {
                // a name that isn't text can't be told in JSON, so this can't be put back
                _ if p.to_str().is_none() => gone,
                (Some(Was::Dir), _) => {
                    out.push(json!({"path": p.to_string_lossy(), "was": "dir"}));
                    continue;
                }
                (_, Some(kept)) => kept.clone(),
                (Some(Was::Link(to)), None) => Kept::Link(to.clone()),
                (None, None) => Kept::Missing,
                (Some(Was::File { .. }), None) => gone,
            };
            out.push(told(p, &kept));
        }
        out
    }
}

/// A path and what it was, as `put_back` takes it.
fn told(p: &Path, kept: &Kept) -> Value {
    let lossy = |p: &Path| p.to_string_lossy().into_owned();
    let path = lossy(p);
    match kept {
        Kept::Missing => json!({"path": path, "was": "missing"}),
        Kept::Link(to) => json!({"path": path, "was": "link", "to": lossy(to)}),
        Kept::File(mode, copy) => json!({"path": path, "was": "file", "mode": mode,
                                         "copy": copy.as_deref().map(lossy)}),
    }
}

/// `told`, of what can be put back.
fn item(p: &Path, kept: &Kept) -> Option<Value> {
    let back = !matches!(kept, Kept::File(_, None));
    (back && p.to_str().is_some()).then(|| told(p, kept))
}

/// Of the files kept in `dir`, those that aren't as they were. A file that a command made isn't
/// known: only the run that saw the folder before could tell it from the owner's own.
pub(super) fn cut_short(dir: &Path) -> Vec<Value> {
    let all = std::fs::read_to_string(dir.join(LIST)).unwrap_or_default();
    // the last line may not be whole
    let all = all.lines().filter_map(|l| serde_json::from_str(l).ok());
    let changed = |i: &Value| {
        let of = |k: &str| i[k].as_str().map(Path::new);
        let p = of("path").unwrap_or(Path::new(""));
        match (of("copy"), of("to")) {
            (Some(copy), _) => !same(copy, p),
            (_, Some(to)) => std::fs::read_link(p).map_or(true, |now| now != to),
            _ => p.symlink_metadata().is_ok(),
        }
    };
    all.filter(changed).collect()
}

fn scan(root: &Path, file: &mut dyn FnMut(&Path)) -> Result<Seen, Halt> {
    let skip = |n: &std::ffi::OsStr| {
        let n = n.to_str().unwrap_or_default();
        DEPENDENCY_DIRS.contains(&n) || n == ".git" || n == "__pycache__"
    };
    let (mut out, mut todo) = (Seen::new(), vec![root.to_path_buf()]);
    while let Some(dir) = todo.pop() {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let (path, name) = (e.path(), e.file_name());
            let Ok(m) = path.symlink_metadata() else {
                continue;
            };
            let was = if m.is_symlink() {
                Was::Link(std::fs::read_link(&path).unwrap_or_default())
            } else if m.is_dir() {
                if skip(&name) {
                    continue;
                }
                todo.push(path.clone());
                Was::Dir
            } else if m.is_file() {
                file(&path);
                Was::File {
                    size: m.len(),
                    changed: changed(&m),
                    mode: mode(&m),
                }
            } else {
                continue;
            };
            out.insert(path, was);
            if out.len() > MAX_FILES {
                return Halt::fail(format!(
                    "That folder holds more than {} files. Pick a smaller one.",
                    super::outside::thousands(MAX_FILES as u64)
                ));
            }
        }
    }
    Ok(out)
}

#[cfg(unix)]
fn mode(m: &Metadata) -> u32 {
    std::os::unix::fs::MetadataExt::mode(m) & 0o7777
}

#[cfg(windows)]
fn mode(m: &Metadata) -> u32 {
    match m.permissions().readonly() {
        true => 0o444,
        false => 0o666,
    }
}

fn set_mode(p: &Path, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    let new: std::fs::Permissions = std::os::unix::fs::PermissionsExt::from_mode(mode);
    #[cfg(windows)]
    let new = {
        let mut now = p.metadata()?.permissions();
        now.set_readonly(mode & 0o200 == 0);
        now
    };
    std::fs::set_permissions(p, new)
}

/// When it was written, and on Unix also when anything about it changed.
fn changed(m: &Metadata) -> (Option<SystemTime>, i64, i64) {
    #[cfg(unix)]
    let c = {
        use std::os::unix::fs::MetadataExt as _;
        (m.ctime(), m.ctime_nsec())
    };
    #[cfg(windows)]
    let c = (0, 0);
    (m.modified().ok(), c.0, c.1)
}

/// Copy a file, never through a link, to a new one.
fn copy_new(from: &Path, to: &Path) -> io::Result<u64> {
    let mut o = File::options();
    o.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut o, libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let mut from = o.open(from)?;
    let mut to = File::options().write(true).create_new(true).open(to)?;
    io::copy(&mut from, &mut to)
}

fn same(a: &Path, b: &Path) -> bool {
    let size = |p: &Path| p.symlink_metadata().ok().filter(Metadata::is_file);
    let (Some(x), Some(y)) = (size(a), size(b)) else {
        return false;
    };
    x.len() == y.len() && matches!((std::fs::read(a), std::fs::read(b)), (Ok(a), Ok(b)) if a == b)
}

/// Remove a file, a link or an empty folder: never a folder with something of the owner's.
fn clear(p: &Path) -> io::Result<()> {
    match p.symlink_metadata() {
        Err(_) => Ok(()),
        Ok(m) if m.is_dir() => std::fs::remove_dir(p),
        // Windows removes a link to a folder as a folder
        Ok(m) if cfg!(windows) && m.is_symlink() => {
            std::fs::remove_file(p).or_else(|_| std::fs::remove_dir(p))
        }
        Ok(_) => std::fs::remove_file(p),
    }
}

/// Undo a run from its `undo`: the paths that could not be put back (no original was kept).
pub fn put_back(undo: &Value) -> Vec<String> {
    let items = undo["items"].as_array().map_or(&[][..], |a| a);
    let path = |i: &Value| i["path"].as_str().unwrap_or_default().to_string();
    let is_new = |i: &&Value| i["was"] == "missing";
    let (mut new, mut old): (Vec<_>, Vec<_>) = items.iter().partition(is_new);
    new.sort_by_key(|i| std::cmp::Reverse(path(i).len()));
    old.sort_by_key(|i| path(i).len());
    let mut failed = Vec::new();
    for i in new {
        let p = path(i);
        let parent = Path::new(&p).parent().unwrap_or(Path::new(""));
        if realpath(parent) == parent && clear(Path::new(&p)).is_err() {
            failed.push(p);
        }
    }
    for i in old {
        let p = path(i);
        if let Err(e) = restore(i, Path::new(&p)) {
            log::info!("agents: {p} was not put back: {e}");
            failed.push(p);
        }
    }
    failed
}

fn restore(item: &Value, p: &Path) -> io::Result<()> {
    let copy = item["copy"].as_str();
    let is_dir = |p: &Path| p.symlink_metadata().is_ok_and(|m| m.is_dir());
    let parent = p.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let link = || io::Error::other("the folder is a link now");
    let ready = || {
        std::fs::create_dir_all(parent)?;
        // a folder became a link: don't write through it
        (realpath(parent) == parent).then_some(()).ok_or_else(link)
    };
    match (item["was"].as_str(), item["to"].as_str(), copy) {
        (Some("dir"), ..) => {
            ready()?;
            if !is_dir(p) {
                clear(p)?;
                std::fs::create_dir(p)?;
            }
            Ok(())
        }
        (Some("link"), Some(to), _) => {
            ready()?;
            clear(p)?;
            #[cfg(unix)]
            return std::os::unix::fs::symlink(to, p);
            #[cfg(windows)]
            return match parent.join(to).is_dir() {
                true => std::os::windows::fs::symlink_dir(to, p),
                false => std::os::windows::fs::symlink_file(to, p),
            };
        }
        (Some("file"), _, Some(copy)) => {
            ready()?;
            let mut tmp = p.as_os_str().to_owned();
            tmp.push(format!(".{}.tmp", crate::auth::token_hex(4)));
            let tmp = PathBuf::from(tmp);
            let put = || {
                copy_new(Path::new(copy), &tmp)?;
                if let Some(mode) = item["mode"].as_u64() {
                    set_mode(&tmp, mode as u32)?;
                }
                if is_dir(p) {
                    clear(p)?;
                }
                std::fs::rename(&tmp, p)
            };
            put().inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })
        }
        _ => Err(io::Error::other("no original")),
    }
}
