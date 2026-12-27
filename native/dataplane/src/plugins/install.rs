// SPDX-License-Identifier: AGPL-3.0-only
//! Install a catalog pack that isn't bundled: download its pinned commit from GitHub, keep only
//! the listed files, and check the catalog's hash before anything is written.
//!
//! Refused: links, files that aren't plain files, non-UTF-8 text, a file over 64 KB, a pack over
//! 512 KB, a download over 50 MB. Files the catalog doesn't list are never looked at.

use super::{digest, refuse, section, Entry, PackError, Plugins, Res, MAX_FILE, MAX_PACK};
use crate::auth::net::Https;
use crate::gzip::InflateError;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// The tarball is the whole repository: Ponytail 5.3.3's is 10.9 MB, mostly images.
pub const MAX_DOWNLOAD: usize = 50 << 20;
/// The same, unpacked.
const MAX_UNPACKED: usize = 400 << 20;
const TIMEOUT: Duration = Duration::from_secs(300);

pub fn tarball_url(e: &Entry) -> String {
    format!(
        "https://codeload.github.com/{}/tar.gz/{}",
        e.source.repo, e.source.commit
    )
}

/// A NUL-terminated field of a tar header.
fn field(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn octal(b: &[u8]) -> Option<usize> {
    let s = field(b);
    let s = s.trim();
    if s.is_empty() {
        return Some(0);
    }
    usize::from_str_radix(s, 8).ok()
}

/// The `path` record of a pax header ("<length> key=value\n" lines).
fn pax_path(mut b: &[u8]) -> Option<String> {
    let mut path = None;
    while let Some(sp) = b.iter().position(|&c| c == b' ') {
        let n: usize = std::str::from_utf8(&b[..sp]).ok()?.parse().ok()?;
        let rec = b.get(sp + 1..n)?;
        if let Some(v) = rec.strip_prefix(b"path=") {
            path = Some(String::from_utf8_lossy(v.strip_suffix(b"\n").unwrap_or(v)).into_owned());
        }
        b = &b[n..];
    }
    path
}

/// The listed files from a GitHub tarball (one top-level folder, <repo>-<commit>/).
pub fn extract(targz: &[u8], files: &[String]) -> Res<BTreeMap<String, Vec<u8>>> {
    let bad = |why: &str| PackError(format!("the download is not a whole tar.gz file: {why}"));
    let tar = crate::gzip::gunzip(targz, MAX_UNPACKED).map_err(|e| match e {
        InflateError::TooLarge => bad("it is too large unpacked"),
        InflateError::Bad(why) => bad(why),
    })?;
    let want: BTreeSet<&str> = files.iter().map(String::as_str).collect();
    let mut out = BTreeMap::new();
    let mut total = 0;
    let mut at = 0;
    let mut long: Option<String> = None;
    while out.len() < want.len() {
        let Some(h) = tar.get(at..at + 512) else {
            break;
        };
        if h.iter().all(|&c| c == 0) {
            break;
        }
        let size = octal(&h[124..136]).ok_or_else(|| bad("a bad header"))?;
        let data = at
            .checked_add(512)
            .and_then(|a| tar.get(a..a.checked_add(size)?))
            .ok_or_else(|| bad("it ends early"))?;
        at += 512 + size.div_ceil(512) * 512;
        let kind = h[156];
        match kind {
            b'x' => {
                long = pax_path(data);
                continue;
            }
            b'L' => {
                long = Some(field(data));
                continue;
            }
            b'g' => continue,
            _ => {}
        }
        let (name, prefix) = (field(&h[..100]), field(&h[345..500]));
        let name = long.take().unwrap_or(if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        });
        let Some(rel) = name
            .split_once('/')
            .map(|(_, r)| r)
            .filter(|r| want.contains(r))
        else {
            continue;
        };
        if !matches!(kind, 0 | b'0') || name.starts_with('/') || rel.split('/').any(|p| p == "..") {
            return refuse(format!("{rel}: not a plain file"));
        }
        if size > MAX_FILE {
            return refuse(format!("{rel} is too large"));
        }
        total += size;
        if total > MAX_PACK {
            return refuse("pack is too large".into());
        }
        if std::str::from_utf8(data).is_err() {
            return refuse(format!("{rel} is not UTF-8 text"));
        }
        out.insert(rel.to_string(), data.to_vec());
    }
    let missing: Vec<&str> = want.into_iter().filter(|f| !out.contains_key(*f)).collect();
    if !missing.is_empty() {
        return refuse(format!("missing from the commit: {}", missing.join(", ")));
    }
    Ok(out)
}

impl Plugins {
    /// Download and install `id`.
    pub async fn install(&self, id: &str) -> Res<()> {
        let e = self.entry(id)?;
        if e.bundled {
            return Ok(()); // it ships with Brahma
        }
        let data = Https::new()
            .download(&tarball_url(e), MAX_DOWNLOAD, TIMEOUT)
            .await
            .map_err(|x| PackError(format!("{id}: {x}")))?;
        self.install_from(id, &data)
    }

    /// Install `id` from its commit's tarball. Nothing is written unless every file checks out.
    pub fn install_from(&self, id: &str, targz: &[u8]) -> Res<()> {
        let e = self.entry(id)?;
        let files = extract(targz, &e.files).map_err(|x| PackError(format!("{id}: {x}")))?;
        if digest(&files) != e.source.files_sha256 {
            return refuse(format!(
                "{id}: the downloaded files do not match the catalog's hash"
            ));
        }
        let dest = self.root(e);
        let base = self.home.join("plugins");
        let tmp = base.join(format!(".{id}-{}", crate::auth::token_hex(6)));
        let write = || -> std::io::Result<()> {
            for (rel, raw) in &files {
                crate::auth::write_private(&tmp.join(rel), raw)?;
            }
            crate::auth::make_private_dir(dest.parent().unwrap_or(&base))?;
            if dest.exists() {
                std::fs::remove_dir_all(&dest)?;
            }
            std::fs::rename(&tmp, &dest)
        };
        write().map_err(|x| {
            let _ = std::fs::remove_dir_all(&tmp);
            PackError(format!("{id}: {x}"))
        })?;
        let row = json!({"commit": e.source.commit, "installed_at": crate::auth::now() as u64});
        self.update(|d| {
            section(d, "installed").insert(id.into(), row);
        })
    }

    pub fn remove(&self, id: &str) -> Res<()> {
        let e = self.entry(id)?;
        if e.system {
            return refuse(format!("{id} is a system plugin: it can't be removed"));
        }
        if e.bundled {
            return refuse(format!(
                "{id} ships with Brahma; turn it off instead (brahma plugins disable {id})"
            ));
        }
        let _ = std::fs::remove_dir_all(self.home.join("plugins").join(id));
        self.update(|d| {
            section(d, "installed").remove(id);
            section(d, "surfaces").remove(id);
        })
    }
}
