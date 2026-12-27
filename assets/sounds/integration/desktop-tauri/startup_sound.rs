// SPDX-License-Identifier: AGPL-3.0-only
// Brahma desktop app (Tauri 2): play the startup sound once per launch, at the
// moment the node sidecar comes up successfully (its first passing health check
// after start, with the node activated), never on failure or on reconnects.
//
// Cargo.toml (src-tauri):
//   rodio = { version = "0.20", default-features = false, features = ["vorbis"] }
//
// tauri.conf.json, bundle section:
//   "resources": { "../assets/sounds/brahma_startup_full.ogg": "sounds/brahma_startup_full.ogg" }
//
// lib.rs: wherever the sidecar supervisor sees the node come up. The node prints
// "chat: http://127.0.0.1:<port>/chat" on stdout once it is up (brahma/dashboard.py);
// that line, or the first passing health check after it, is the trigger:
//   mod startup_sound;
//   if node_healthy && node_activated { startup_sound::play(&app_handle); }
// play() is guarded, so calling it again after a sidecar restart does nothing.
//
// When the app launches the node sidecar, set BRAHMA_SIDECAR=1 in the sidecar's
// environment so the node does not play its own (short) version on top.

use std::{
    fs::File,
    io::BufReader,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};
use tauri::{path::BaseDirectory, AppHandle, Manager};

static PLAYED: AtomicBool = AtomicBool::new(false);

pub fn play(app: &AppHandle) {
    if PLAYED.swap(true, Ordering::SeqCst) {
        return;
    }
    // User setting hook: respect an env override until a Settings toggle exists.
    if matches!(
        std::env::var("BRAHMA_STARTUP_SOUND").as_deref(),
        Ok("0") | Ok("off") | Ok("false") | Ok("no")
    ) {
        return;
    }
    let Ok(path) = app
        .path()
        .resolve("sounds/brahma_startup_full.ogg", BaseDirectory::Resource)
    else {
        return;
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
}
