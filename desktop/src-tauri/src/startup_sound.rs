// SPDX-License-Identifier: AGPL-3.0-only
//! The startup sound (assets/sounds/README.md): once per launch, when the node the app runs first
//! comes up with the node activated. Never on the setup screen, on a failed start, or when the node
//! restarts within the same launch. The node itself stays quiet: the app sets BRAHMA_SIDECAR=1.
//! From assets/sounds/integration/desktop-tauri/startup_sound.rs.

use std::{
    fs::File,
    io::BufReader,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};
use tauri::{path::BaseDirectory, AppHandle, Manager};

static PLAYED: AtomicBool = AtomicBool::new(false);

/// The opt-out: BRAHMA_STARTUP_SOUND=0 (or off, false, no). Later a Settings toggle.
fn muted(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// True exactly once per process, and never when muted.
fn claim(played: &AtomicBool, value: Option<&str>) -> bool {
    !played.swap(true, Ordering::SeqCst) && !muted(value)
}

/// Play the sound if this launch has not played it yet. Returns whether it started.
pub fn play(app: &AppHandle) -> bool {
    if !claim(&PLAYED, std::env::var("BRAHMA_STARTUP_SOUND").ok().as_deref()) {
        return false;
    }
    let Ok(path) = app
        .path()
        .resolve("sounds/brahma_startup_full.ogg", BaseDirectory::Resource)
    else {
        return false;
    };
    // Audio output must outlive playback, so the whole thing runs on its own thread.
    thread::spawn(move || {
        let Ok((_stream, handle)) = rodio::OutputStream::try_default() else { return };
        let Ok(sink) = rodio::Sink::try_new(&handle) else { return };
        let Ok(file) = File::open(&path) else { return };
        let Ok(source) = rodio::Decoder::new(BufReader::new(file)) else { return };
        sink.append(source);
        sink.sleep_until_end();
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn once_per_launch() {
        let played = AtomicBool::new(false);
        assert!(claim(&played, None));
        assert!(!claim(&played, None), "a node restart in the same launch is silent");
    }

    #[test]
    fn opt_out() {
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!claim(&AtomicBool::new(false), Some(v)), "{v}");
        }
        for v in ["1", "on", ""] {
            assert!(claim(&AtomicBool::new(false), Some(v)), "{v}");
        }
    }
}
