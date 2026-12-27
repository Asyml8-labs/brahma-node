// SPDX-License-Identifier: AGPL-3.0-only
//! Mounted drives for the Disk system connector (catalog `{drives}`): external disks and network
//! shares, never the home folder or the system disk.
//!
//! macOS: each mount point in /Volumes except the boot volume (a link to /, or the same device).
//! Linux: mount points under /media and /run/media (/<user>/<drive>, where udisks2 mounts USB
//! drives) and under /mnt, except on WSL, where /mnt holds the Windows drives, the system drive
//! included. Windows: every drive letter that holds a disk or a network share, except the system
//! drive and optical drives.

#[cfg(unix)]
pub fn mounted() -> Vec<String> {
    let wsl = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .is_ok_and(|s| s.to_lowercase().contains("microsoft"));
    unix::found(&unix::Disk, cfg!(target_os = "macos"), wsl)
}

#[cfg(windows)]
pub fn mounted() -> Vec<String> {
    let system = std::env::var("SYSTEMDRIVE")
        .unwrap_or_else(|_| "C:".into())
        .to_uppercase();
    // a card reader without a card is removable too, but not a folder
    windows::letters()
        .into_iter()
        .filter(|(root, kind)| {
            matches!(kind, 2..=4) && root[..2] != system && std::path::Path::new(root).is_dir()
        })
        .map(|(root, _)| root)
        .collect()
}

#[cfg(unix)]
pub(super) mod unix {
    use std::os::unix::fs::MetadataExt as _;
    use std::path::Path;

    /// The parts of the file system the search asks about (a test gives its own).
    pub trait Tree {
        fn names(&self, dir: &str) -> Vec<String>;
        fn is_link(&self, p: &str) -> bool;
        fn is_dir(&self, p: &str) -> bool;
        /// The device that holds `p`.
        fn device(&self, p: &str) -> Option<u64>;
    }

    pub struct Disk;

    impl Tree for Disk {
        fn names(&self, dir: &str) -> Vec<String> {
            std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .collect()
        }
        fn is_link(&self, p: &str) -> bool {
            Path::new(p).is_symlink()
        }
        fn is_dir(&self, p: &str) -> bool {
            Path::new(p).is_dir()
        }
        fn device(&self, p: &str) -> Option<u64> {
            std::fs::metadata(p).ok().map(|m| m.dev())
        }
    }

    /// A mount point is a folder on another device than the folder that holds it.
    fn under(t: &impl Tree, base: &str, depth: u32, out: &mut Vec<String>) {
        let mut names = t.names(base);
        names.sort();
        for n in names {
            let p = format!("{base}/{n}");
            if t.is_link(&p) || !t.is_dir(&p) {
                continue; // macOS: "Macintosh HD" -> /; links are never followed
            }
            if t.device(&p) != t.device(base) {
                out.push(p);
            } else if depth > 1 {
                under(t, &p, depth - 1, out);
            }
        }
    }

    pub fn found(t: &impl Tree, mac: bool, wsl: bool) -> Vec<String> {
        let mut out = Vec::new();
        if mac {
            under(t, "/Volumes", 1, &mut out);
        } else {
            under(t, "/media", 2, &mut out);
            under(t, "/run/media", 2, &mut out);
            if !wsl {
                under(t, "/mnt", 1, &mut out);
            }
        }
        let root = t.device("/");
        out.retain(|p| t.device(p).is_some_and(|d| Some(d) != root));
        out
    }
}

#[cfg(windows)]
pub(super) mod windows {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    #[link(name = "mpr")]
    extern "system" {
        fn WNetGetConnectionW(local: *const u16, remote: *mut u16, len: *mut u32) -> u32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Each drive in use as (`X:\`, its type: 2 removable, 3 fixed, 4 network, 5 optical).
    pub fn letters() -> Vec<(String, u32)> {
        // SAFETY: no arguments.
        let used = unsafe { GetLogicalDrives() };
        (0..26u8)
            .filter(|i| used >> i & 1 == 1)
            .map(|i| {
                let root = format!("{}:\\", char::from(b'A' + i));
                // SAFETY: a NUL-ended string that outlives the call.
                let kind = unsafe { GetDriveTypeW(wide(&root).as_ptr()) };
                (root, kind)
            })
            .collect()
    }

    /// The share (`\\host\share`) behind a network drive's letter: never a user name or password.
    pub fn share(root: &str) -> Option<String> {
        let mut name = [0u16; 1024];
        let mut len = name.len() as u32;
        let local = wide(root.get(..2)?);
        // SAFETY: `local` is NUL-ended, and `len` is how many characters `name` holds.
        let r = unsafe { WNetGetConnectionW(local.as_ptr(), name.as_mut_ptr(), &mut len) };
        let end = name.iter().position(|&c| c == 0)?;
        (r == 0).then(|| String::from_utf16_lossy(&name[..end]))
    }
}
