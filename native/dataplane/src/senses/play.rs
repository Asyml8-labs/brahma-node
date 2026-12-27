// SPDX-License-Identifier: AGPL-3.0-only
//! This machine's speakers, for when the chat page can't play audio yet (a browser's autoplay
//! rules) and for `brahma senses say`: afplay on macOS, aplay on Linux, PlaySound on Windows.

use std::path::Path;
use std::process::Child;
use std::time::{Duration, Instant};

/// Waits for `child` to end, and ends it after `limit`.
pub fn end(child: &mut Child, limit: Duration) {
    let by = Instant::now() + limit;
    while matches!(child.try_wait(), Ok(None)) {
        if Instant::now() >= by {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The length in seconds of a 16-bit mono or stereo WAV file; None when `wav` isn't one.
pub fn seconds(wav: &[u8]) -> Option<f64> {
    if wav.get(..4)? != b"RIFF" || wav.get(8..12)? != b"WAVE" {
        return None;
    }
    let u32_at = |i: usize| Some(u32::from_le_bytes(wav.get(i..i + 4)?.try_into().ok()?));
    let (mut at, mut rate) = (12usize, 0);
    loop {
        let (id, len) = (wav.get(at..at + 4)?, u32_at(at + 4)? as usize);
        match id {
            b"fmt " => rate = u32_at(at + 16)?, // bytes a second
            b"data" => {
                let there = len.min(wav.len() - at - 8);
                return (rate > 0).then(|| there as f64 / f64::from(rate));
            }
            _ => {}
        }
        at = at.checked_add(8)?.checked_add(len)?.checked_add(len & 1)?;
    }
}

#[cfg(unix)]
mod sys {
    use super::*;
    use std::process::{Command, Stdio};
    use std::sync::Mutex;

    const PLAYERS: [&str; 2] = ["/usr/bin/afplay", "/usr/bin/aplay"];

    pub fn available() -> bool {
        PLAYERS.iter().any(|p| Path::new(p).is_file())
    }

    /// The player while it runs.
    #[derive(Default)]
    pub struct Speakers(Mutex<Option<Child>>);

    impl Speakers {
        /// Plays the file at `path` and returns when it has ended, or `stop` ended it.
        pub fn play(&self, path: &Path) -> std::io::Result<()> {
            let player = PLAYERS.iter().find(|p| Path::new(p).is_file());
            let mut cmd = Command::new(player.ok_or(std::io::ErrorKind::NotFound)?);
            cmd.arg(path).stdin(Stdio::null()).stdout(Stdio::null());
            *self.0.lock().unwrap() = Some(cmd.spawn()?);
            let running = || {
                let mut child = self.0.lock().unwrap();
                child
                    .as_mut()
                    .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
            };
            while running() {
                std::thread::sleep(Duration::from_millis(20)); // unlocked, so `stop` gets in
            }
            *self.0.lock().unwrap() = None;
            Ok(())
        }

        pub fn stop(&self) {
            if let Some(c) = self.0.lock().unwrap().as_mut() {
                let _ = c.kill();
            }
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use std::os::windows::ffi::OsStrExt as _;

    #[link(name = "winmm")]
    extern "system" {
        fn PlaySoundW(name: *const u16, module: *mut core::ffi::c_void, flags: u32) -> i32;
    }

    const SND_NODEFAULT: u32 = 0x0002;
    const SND_FILENAME: u32 = 0x0002_0000;

    pub fn available() -> bool {
        true
    }

    #[derive(Default)]
    pub struct Speakers;

    impl Speakers {
        /// Plays the file at `path` and returns when it has ended, or `stop` ended it.
        pub fn play(&self, path: &Path) -> std::io::Result<()> {
            let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: a zero-terminated name that outlives the call, which plays to the end (no
            // SND_ASYNC).
            let ok = unsafe {
                PlaySoundW(
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    SND_FILENAME | SND_NODEFAULT,
                )
            };
            if ok == 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn stop(&self) {
            // SAFETY: no name stops what this process is playing.
            unsafe { PlaySoundW(std::ptr::null(), std::ptr::null_mut(), 0) };
        }
    }
}

pub use sys::{available, Speakers};
