// SPDX-License-Identifier: AGPL-3.0-only
//! Windows: the access rules a 0600 file has elsewhere, set with the system's own icacls as
//! brahma/osplat.py and brahma/privatefile.py do. Windows ignores the mode, so a secret under a
//! BRAHMA_HOME of the owner's choice would take that folder's rules, which may let every user of
//! the computer read it.

use super::token_hex;
use std::ffi::{OsStr, OsString};
use std::io::{Error, Result};
use std::os::windows::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Outside %LOCALAPPDATA%, which is this user's alone already: no program is started there.
pub(super) fn needed(path: &Path) -> bool {
    let low = |p: &OsStr| {
        let full = std::path::absolute(p).unwrap_or_else(|_| p.into());
        full.to_string_lossy().to_lowercase()
    };
    let local = std::env::var_os("LOCALAPPDATA").filter(|l| !l.is_empty());
    !local.is_some_and(|l| Path::new(&low(path.as_os_str())).starts_with(low(&l)))
}

/// By full path: Windows looks in the current folder before System32.
fn run(exe: &str, args: &[OsString]) -> Result<String> {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let r = Command::new(Path::new(&root).join("System32").join(exe))
        .args(args)
        .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
        .output()?;
    match r.status.success() {
        true => Ok(String::from_utf8_lossy(&r.stdout).into_owned()),
        false => Err(Error::other(format!("{exe}: {}", r.status))),
    }
}

/// This user's SID.
fn me() -> Result<&'static str> {
    static SID: OnceLock<String> = OnceLock::new();
    if let Some(sid) = SID.get() {
        return Ok(sid);
    }
    let said = run(
        "whoami.exe",
        &["/user", "/fo", "csv", "/nh"].map(Into::into),
    )?;
    let sid = said
        .trim()
        .rsplit(',')
        .next()
        .unwrap_or("")
        .trim_matches('"');
    if !sid.starts_with("S-1-") {
        return Err(Error::other(format!("no SID in whoami's answer {said:?}")));
    }
    Ok(SID.get_or_init(|| sid.into()))
}

/// Only this user, SYSTEM and Administrators (by SID: their names are translated) may use `path`,
/// whatever its folder allows. What is made in a folder gets the same from the start.
pub(super) fn make_private(path: &Path) -> Result<()> {
    if !needed(path) {
        return Ok(());
    }
    let all = if path.is_dir() { "(OI)(CI)F" } else { "F" };
    let set = || {
        let mut args = vec![path.into(), "/inheritance:r".into(), "/grant:r".into()];
        args.extend([me()?, "S-1-5-18", "S-1-5-32-544"].map(|s| format!("*{s}:{all}").into()));
        run("icacls.exe", &args)
    };
    let failed = |e| {
        let at = path.display();
        Error::other(format!("could not make {at} private to this user: {e}"))
    };
    set().map(|_| ()).map_err(failed)
}

/// Where a private file for `dir` is written before it is moved there: `dir\.private`. Windows
/// checks access only when a file is opened, so one that others could open before its rules are
/// set would show them the secret later. The folder gets its name once it is private.
pub(super) fn staging(dir: &Path) -> Result<PathBuf> {
    let stage = dir.join(".private");
    if stage.is_dir() {
        return Ok(stage);
    }
    let new = dir.join(format!(".private.{}", token_hex(6)));
    std::fs::create_dir(&new)?;
    let made = make_private(&new).and_then(|()| std::fs::rename(&new, &stage));
    if let Err(e) = made {
        let _ = std::fs::remove_dir(&new);
        // not when another writer was first
        if !stage.is_dir() {
            return Err(e);
        }
    }
    Ok(stage)
}
