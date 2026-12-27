// SPDX-License-Identifier: AGPL-3.0-only
//! The control channel's published address: BRAHMA_HOME/run/control.json.
//!
//! When the node spawns brahma-expertd it hands the control secret over stdin and keeps it. A
//! binary that nobody spawned (`--control-file HOME`) makes its own secret and writes
//! `{"addr", "pid", "secret"}` here, so other programs of the same user (the CLI, sidecars:
//! brahma/controlclient.py `published`) can reach its control channel. The file is 0600 in a
//! 0700 directory, written atomically, and taken back on exit only while it still holds this
//! start's secret (a newer binary may have replaced it). Publishing and taking back hold
//! run/control.lock, so a start that is leaving cannot remove the record a newer start has just
//! written between its check and its unlink.
//!
//! Who else can write the file: on Unix the record is used only when this user owns it and no one
//! else can read or write it. Windows has no such mode bits, so there a home counts only inside
//! the user's own profile (USERPROFILE or LOCALAPPDATA), which Windows keeps private to that user;
//! a shared BRAHMA_HOME elsewhere gets no control file.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::auth;

pub const FILE: &str = "control.json";

pub fn path(home: &Path) -> PathBuf {
    home.join("run").join(FILE)
}

fn lock(home: &Path) -> std::io::Result<crate::filelock::FileLock> {
    let run = home.join("run");
    auth::make_private_dir(&run)?;
    crate::filelock::file_lock(&run.join("control.lock"))
}

/// Whether a control file under `home` can be trusted to be this user's alone (see the module
/// notes). Always true on Unix, where `read` checks the file's owner and mode.
pub fn private_home(home: &Path) -> bool {
    #[cfg(windows)]
    {
        let Ok(home) = home.canonicalize() else {
            return false;
        };
        ["USERPROFILE", "LOCALAPPDATA"]
            .iter()
            .filter_map(|v| std::env::var_os(v))
            .filter_map(|d| PathBuf::from(d).canonicalize().ok())
            .any(|d| home.starts_with(d))
    }
    #[cfg(not(windows))]
    {
        let _ = home;
        true
    }
}

/// A fresh secret for a binary that makes its own (control.rs MIN_SECRET or more).
pub fn new_secret() -> Vec<u8> {
    auth::random_bytes(32)
}

/// Write this start's record.
pub fn publish(home: &Path, addr: SocketAddr, secret: &[u8]) -> std::io::Result<PathBuf> {
    if !private_home(home) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "a control file is published only under the user's own profile",
        ));
    }
    let p = path(home);
    let _held = lock(home)?;
    let doc =
        json!({"addr": addr.to_string(), "pid": std::process::id(), "secret": hex::encode(secret)});
    auth::write_private(&p, doc.to_string().as_bytes())?;
    Ok(p)
}

/// The published record, or None: none, unreadable, or not this user's own private file (another
/// user could have planted it to collect this user's requests).
pub fn read(home: &Path) -> Option<(SocketAddr, Vec<u8>)> {
    if !private_home(home) {
        return None;
    }
    let p = path(home);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let st = std::fs::metadata(&p).ok()?;
        // SAFETY: getuid has no preconditions and cannot fail.
        let uid = unsafe { libc::getuid() };
        if st.uid() != uid || st.mode() & 0o077 != 0 {
            return None;
        }
    }
    let d: Value = serde_json::from_slice(&std::fs::read(&p).ok()?).ok()?;
    let addr = d.get("addr")?.as_str()?.parse().ok()?;
    let secret = hex::decode(d.get("secret")?.as_str()?).ok()?;
    Some((addr, secret))
}

/// Remove the record if it is still this start's.
pub fn withdraw(home: &Path, secret: &[u8]) {
    let Ok(_held) = lock(home) else {
        return;
    };
    if let Some((_, s)) = read(home) {
        if auth::same(&hex::encode(s), &hex::encode(secret)) {
            let _ = std::fs::remove_file(path(home));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A home of the test's own. On Windows it is in the user's profile, the only place a control
    /// file is published: a service account's temp directory is not (C:\Windows\TEMP).
    fn home() -> PathBuf {
        #[cfg(windows)]
        let base = PathBuf::from(std::env::var_os("USERPROFILE").unwrap());
        #[cfg(not(windows))]
        let base = std::env::temp_dir();
        let d = base.join(format!("brahma-controlfile-{}", auth::token_hex(6)));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_published_record_reads_back_and_is_private() {
        let h = home();
        let addr: SocketAddr = "127.0.0.1:4567".parse().unwrap();
        let p = publish(&h, addr, &[7u8; 32]).unwrap();
        assert_eq!(read(&h), Some((addr, vec![7u8; 32])));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o600
            );
            assert_eq!(
                std::fs::metadata(p.parent().unwrap())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        let _ = std::fs::remove_dir_all(h);
    }

    #[test]
    fn withdraw_leaves_a_newer_start_s_record() {
        let h = home();
        let addr: SocketAddr = "127.0.0.1:4567".parse().unwrap();
        publish(&h, addr, &[1u8; 32]).unwrap();
        publish(&h, addr, &[2u8; 32]).unwrap(); // a newer binary took over
        withdraw(&h, &[1u8; 32]);
        assert!(path(&h).exists());
        withdraw(&h, &[2u8; 32]);
        assert!(!path(&h).exists());
        let _ = std::fs::remove_dir_all(h);
    }

    #[test]
    fn a_start_that_is_leaving_waits_and_keeps_a_newer_record() {
        // A (secret 1) is withdrawing while B (secret 2) publishes: B holds the lock and is
        // mid-publish when A tries to withdraw. A must wait, then see B's record and leave it.
        let h = home();
        let addr: SocketAddr = "127.0.0.1:4567".parse().unwrap();
        publish(&h, addr, &[1u8; 32]).unwrap();
        let held = lock(&h).unwrap(); // B's publish has begun
        let hh = h.clone();
        let a = std::thread::spawn(move || withdraw(&hh, &[1u8; 32]));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!a.is_finished(), "withdraw ran without the lock");
        let doc = json!({"addr": addr.to_string(), "pid": 2, "secret": hex::encode([2u8; 32])});
        auth::write_private(&path(&h), doc.to_string().as_bytes()).unwrap(); // B writes
        drop(held);
        a.join().unwrap();
        assert_eq!(read(&h), Some((addr, vec![2u8; 32])));
        let _ = std::fs::remove_dir_all(h);
    }

    #[cfg(unix)]
    #[test]
    fn a_file_others_can_read_is_not_trusted() {
        use std::os::unix::fs::PermissionsExt as _;
        let h = home();
        let p = publish(&h, "127.0.0.1:1".parse().unwrap(), &[3u8; 32]).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(read(&h), None);
        let _ = std::fs::remove_dir_all(h);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_only_a_home_in_the_user_profile_counts() {
        let profile = PathBuf::from(std::env::var_os("USERPROFILE").unwrap());
        assert!(private_home(&profile.join(".")));
        assert!(!private_home(Path::new("C:\\")));
        assert!(publish(
            Path::new("C:\\"),
            "127.0.0.1:1".parse().unwrap(),
            &[4u8; 32]
        )
        .is_err());
    }
}
