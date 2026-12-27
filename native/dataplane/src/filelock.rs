// SPDX-License-Identifier: AGPL-3.0-only
//! An exclusive lock on a file, shared with other processes.

use std::fs::File;
use std::path::Path;

/// An exclusive lock on a file, shared with other processes (flock; byte 0 with LockFile on
/// Windows, as msvcrt.locking). Released when dropped.
pub struct FileLock {
    f: File,
}

/// The lock on `p`, waiting while another holds it.
pub fn file_lock(p: &Path) -> std::io::Result<FileLock> {
    let f = open(p)?;
    #[cfg(unix)]
    flock(&f, 0)?;
    #[cfg(windows)]
    while !win::try_lock(&f)? {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(FileLock { f })
}

/// The lock on `p`, or None while another holds it.
pub fn try_file_lock(p: &Path) -> std::io::Result<Option<FileLock>> {
    let f = open(p)?;
    #[cfg(unix)]
    let ours = match flock(&f, libc::LOCK_NB) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(e) => return Err(e),
    };
    #[cfg(windows)]
    let ours = win::try_lock(&f)?;
    Ok(ours.then_some(FileLock { f }))
}

fn open(p: &Path) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        o.mode(0o600);
    }
    o.open(p)
}

#[cfg(unix)]
fn flock(f: &File, how: libc::c_int) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    loop {
        // SAFETY: flock on a descriptor this module owns.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | how) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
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

    /// Byte 0, as msvcrt.locking(fd, LK_NBLCK, 1) after a seek to 0. False while another process
    /// or thread holds it.
    pub fn try_lock(f: &File) -> std::io::Result<bool> {
        // SAFETY: a handle this process owns, for the call's duration.
        if unsafe { LockFile(f.as_raw_handle() as _, 0, 0, 1, 0) } != 0 {
            return Ok(true);
        }
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() == Some(ERROR_LOCK_VIOLATION) {
            return Ok(false);
        }
        Err(e)
    }

    pub fn unlock(f: &File) {
        // SAFETY: as above; unlocking a byte not locked only fails.
        unsafe {
            UnlockFile(f.as_raw_handle() as _, 0, 0, 1, 0);
        }
    }
}
