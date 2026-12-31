// SPDX-License-Identifier: AGPL-3.0-only
//! What a tool may do without asking: one table for every tool and every agent (docs/agents.md).
//!
//!   look_up                                  never asks
//!   read_site                                once per website: "always" is for that site's pages
//!   read_files, write_files, run_commands    once per folder: "always" is remembered for it
//!   use_app                                  once per app: "always" is for the app's own file
//!   send, delete, spend, and anything else   every time
//!
//! Grants are in ~/.brahma/agents/permissions.json (0600). It is read on every decision, so taking
//! one back in Settings counts at once. A grant covers real paths beneath its folder: links are
//! followed first. run_commands is remembered only where commands run in a sandbox
//! (code/sandbox.rs).

use super::state_dir;
use crate::code::{paths::real_or_new, sandbox::Sandbox};
use crate::filelock::file_lock;
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

pub const LOOK_UP: &str = "look_up";
pub const READ_FILES: &str = "read_files";
pub const WRITE_FILES: &str = "write_files";
pub const RUN_COMMANDS: &str = "run_commands";
pub const USE_APP: &str = "use_app";
/// pages of one website, at addresses the user did not write
pub const READ_SITE: &str = "read_site";
pub const DELETE: &str = "delete";
/// a tool that can't be told to only read: asked about every time
pub const OTHER: &str = "other";
pub const PER_FOLDER: [&str; 3] = [READ_FILES, WRITE_FILES, RUN_COMMANDS];

#[derive(Debug, Clone, PartialEq)]
pub struct Grant {
    pub kind: String,
    pub target: String,
    pub at: Value,
}

fn file(home: &Path) -> PathBuf {
    state_dir(home).join("permissions.json")
}

/// A file that can't be read grants nothing.
pub fn listing(home: &Path) -> Vec<Grant> {
    let raw = std::fs::read(file(home)).ok();
    let doc: Option<Value> = raw.and_then(|b| serde_json::from_slice(&b).ok());
    let one = |g: &Value| {
        let (kind, target) = (g.get("kind")?.as_str()?, g.get("target")?.as_str()?);
        let known = match kind {
            READ_SITE => is_site(target),
            k => k == USE_APP || PER_FOLDER.contains(&k),
        };
        known.then(|| Grant {
            kind: kind.into(),
            target: target.into(),
            at: g["at"].clone(),
        })
    };
    let all = doc.as_ref().and_then(|d| d.get("grants")?.as_array());
    all.into_iter().flatten().filter_map(one).collect()
}

/// [{kind, target, at}], for Settings.
pub fn shown(home: &Path) -> Value {
    let row = |g: Grant| json!({"kind": g.kind, "target": g.target, "at": g.at});
    listing(home).into_iter().map(row).collect()
}

fn save(home: &Path, grants: Vec<Grant>) -> Result<(), String> {
    let row = |g: Grant| json!({"kind": g.kind, "target": g.target, "at": g.at});
    let doc = json!({"grants": grants.into_iter().map(row).collect::<Value>()});
    crate::auth::write_private(&file(home), format!("{doc:#}").as_bytes())
        .map_err(|e| e.to_string())
}

/// The parts of a path's real location; Windows' disks take a name in either case.
fn parts(p: &Path) -> Vec<String> {
    let full = real_or_new(p);
    let part = |c: Component| {
        let s = c.as_os_str().to_string_lossy();
        match cfg!(windows) {
            true => s.replace('/', "\\").to_lowercase(),
            false => s.into_owned(),
        }
    };
    full.components().map(part).collect()
}

/// `path`'s real location is `folder` or inside it.
pub fn beneath(path: &Path, folder: &Path) -> bool {
    parts(path).starts_with(&parts(folder))
}

pub fn can_remember(home: &Path, kind: &str) -> bool {
    match kind {
        RUN_COMMANDS => Sandbox::detect(home).kind.is_some(),
        k => k == USE_APP || PER_FOLDER.contains(&k),
    }
}

/// Whether it may be done without asking.
pub fn allowed(home: &Path, kind: &str, target: Option<&Path>) -> bool {
    if kind == LOOK_UP {
        return true;
    }
    let Some(target) = target.filter(|t| t.is_absolute()) else {
        return false;
    };
    let covers = |g: &Grant| match kind {
        USE_APP => parts(target) == parts(Path::new(&g.target)),
        _ => beneath(target, Path::new(&g.target)),
    };
    // the sandbox is tried last: that starts a program
    listing(home).iter().any(|g| g.kind == kind && covers(g)) && can_remember(home, kind)
}

/// The website of an address, as a grant names it: its host without "www.". Another host is another
/// site, also beneath the same name: anybody can have a page on some of them. None: not a site
/// that can be allowed for good.
pub fn site_of(url: &str) -> Option<String> {
    let url = reqwest::Url::parse(url.trim()).ok()?;
    let host = url
        .domain()
        .filter(|_| url.scheme() == "https" && url.port().is_none())?;
    let bare = host.strip_prefix("www.").filter(|h| h.contains('.'));
    let host = bare.unwrap_or(host);
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    let part = |p: &str| !p.is_empty() && p.chars().all(plain);
    let whole = host.contains('.') && host.split('.').all(part);
    whole.then(|| host.to_string())
}

fn is_site(s: &str) -> bool {
    site_of(&format!("https://{s}")).as_deref() == Some(s)
}

/// Whether any page of `site` may be read without asking.
pub fn site_allowed(home: &Path, site: &str) -> bool {
    let all = listing(home);
    all.iter().any(|g| g.kind == READ_SITE && g.target == site)
}

/// Remember the owner's "always" for a website.
pub fn grant_site(home: &Path, site: &str) -> Result<(), String> {
    match is_site(site) {
        true => remember(home, READ_SITE, site),
        false => Err(format!("{site} is asked about every time")),
    }
}

/// Remember the owner's "always" for a folder, or for an app by the file or bundle it runs from.
pub fn grant(home: &Path, kind: &str, target: &Path) -> Result<(), String> {
    if !can_remember(home, kind) {
        return Err(format!("{kind} is asked about every time"));
    }
    let there = match kind {
        USE_APP => target.exists(),
        _ => target.is_dir(),
    };
    let full = crate::code::paths::real(target).ok();
    let full = full.filter(|_| target.is_absolute() && there);
    let target = full.as_ref().and_then(|p| p.to_str());
    let target = target.ok_or("a permission is for a folder, or for an app")?;
    remember(home, kind, target)
}

fn remember(home: &Path, kind: &str, target: &str) -> Result<(), String> {
    let _one = lock(home)?;
    let mut all = listing(home);
    all.retain(|g| (g.kind.as_str(), g.target.as_str()) != (kind, target));
    all.push(Grant {
        kind: kind.into(),
        target: target.into(),
        at: (crate::auth::now() as u64).into(),
    });
    save(home, all)
}

/// Whether there was one to take back.
pub fn revoke(home: &Path, kind: &str, target: &str) -> Result<bool, String> {
    let _one = lock(home)?;
    let mut all = listing(home);
    let had = all.len();
    all.retain(|g| (g.kind.as_str(), g.target.as_str()) != (kind, target));
    let gone = all.len() != had;
    if gone {
        save(home, all)?;
    }
    Ok(gone)
}

/// One writer at a time.
fn lock(home: &Path) -> Result<crate::filelock::FileLock, String> {
    file_lock(&state_dir(home).join("permissions.lock")).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grant_covers_its_folder_only() {
        let (h, d) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (home, work) = (h.path(), d.path().join("work"));
        for n in ["work/in", "work2"] {
            std::fs::create_dir_all(d.path().join(n)).unwrap();
        }
        let may = |kind: &str, p: &str| allowed(home, kind, Some(&d.path().join(p)));
        assert!(allowed(home, LOOK_UP, None));
        assert!(!may(READ_FILES, "work"));
        grant(home, READ_FILES, &work).unwrap();
        assert!(may(READ_FILES, "work") && may(READ_FILES, "work/in/new.txt"));
        assert!(!may(READ_FILES, "work2/x") && !may(READ_FILES, "work/../work2/x"));
        assert!(!may(WRITE_FILES, "work") && !allowed(home, READ_FILES, None));
        #[cfg(unix)]
        {
            let link = work.join("out");
            std::os::unix::fs::symlink(d.path().join("work2"), link).unwrap();
            assert!(!may(READ_FILES, "work/out/x"));
        }
        for kind in [DELETE, OTHER, "send", "spend"] {
            assert!(grant(home, kind, &work).is_err());
        }
        assert!(grant(home, READ_FILES, Path::new("work")).is_err());
        assert!(grant(home, READ_FILES, &d.path().join("gone")).is_err());
        let at = listing(home).remove(0).target;
        assert!(revoke(home, READ_FILES, &at).unwrap());
        assert!(!revoke(home, READ_FILES, &at).unwrap());
        assert!(!may(READ_FILES, "work"));
    }

    #[test]
    fn a_site_is_one_host_with_or_without_www() {
        for (url, site) in [
            ("https://www.google.com/maps/dir/A/B", Some("google.com")),
            ("https://GOOGLE.com", Some("google.com")),
            ("https://script.google.com/x", Some("script.google.com")),
            (
                "https://google.com.evil.example/",
                Some("google.com.evil.example"),
            ),
            ("https://google.com@evil.example/", Some("evil.example")),
            ("https://www.com/", Some("www.com")),
            ("https://google.com:900/", None),
            ("https://google.com./", None),
            ("https://1.1.1.1/", None),
            ("https://localhost/", None),
            ("http://google.com/", None),
            ("google.com", None),
        ] {
            assert_eq!(site_of(url).as_deref(), site, "{url}");
        }
        let h = tempfile::tempdir().unwrap();
        let home = h.path();
        grant_site(home, "google.com").unwrap();
        assert!(site_allowed(home, "google.com") && !site_allowed(home, "script.google.com"));
        for bad in [
            "www.google.com",
            "com",
            "",
            "google.com/maps",
            "*.google.com",
        ] {
            assert!(grant_site(home, bad).is_err(), "{bad}");
        }
        // it is for reading pages only
        assert!(!allowed(home, READ_SITE, None) && !allowed(home, OTHER, Some(home)));
        assert!(grant(home, READ_SITE, home).is_err());
        assert!(revoke(home, READ_SITE, "google.com").unwrap());
        assert!(!site_allowed(home, "google.com"));
    }

    #[test]
    fn an_app_is_its_own_file_and_a_broken_file_grants_nothing() {
        let h = tempfile::tempdir().unwrap();
        let (home, app) = (h.path(), h.path().join("app"));
        std::fs::write(&app, "").unwrap();
        grant(home, USE_APP, &app).unwrap();
        assert!(allowed(home, USE_APP, Some(&app)));
        assert!(!allowed(home, USE_APP, Some(&h.path().join("app/in"))));
        // a kind that is asked about every time can't be added by hand
        let by_hand = json!({"grants": [{"kind": "send", "target": h.path()}]});
        std::fs::write(file(home), by_hand.to_string()).unwrap();
        assert!(!allowed(home, "send", Some(h.path())) && listing(home).is_empty());
        std::fs::write(file(home), "{").unwrap();
        assert!(!allowed(home, USE_APP, Some(&app)) && listing(home).is_empty());
    }
}
