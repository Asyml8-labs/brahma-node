// SPDX-License-Identifier: AGPL-3.0-only
//! The senses host (docs/voice.md): the one process per machine that owns the microphone, the
//! speech models and the camera.
//!
//! ```text
//! brahma-expertd senses [--parent PID] [--without-kokoro WHY]
//! ```
//!
//! The node's front starts it (client.rs) the first time a chat page asks for voice. It
//! listens on BRAHMA_HOME/run/senses.sock (0600, in a 0700 directory), or on Windows on a loopback
//! port written to run/senses.port, and answers a connection only after a `hello` with the token
//! from run/senses.token (0600). Messages are JSON objects, one per line, at most `MAX_LINE` bytes:
//!
//! ```text
//! -> {"op": "hello", "token": "..."}                  first, on every connection
//! -> {"id": 7, "op": "tts", "args": {"text": "Hi"}}
//! <- {"id": 7, "ok": true, "result": {...}}           or {"id": 7, "ok": false, "code": "...", "error": "..."}
//! <- {"event": "utterance", ...}                      after {"op": "subscribe"}
//! ```
//!
//! The microphone is on only while a chat page is open: the page sends a heartbeat every few
//! seconds, and `HEARTBEAT_S` after the last one the host stops listening. The macOS listener is a
//! child process that ends then, and also on a pause, so the system's microphone light goes off.
//! What is heard stays in memory.
//!
//! * `host`: the ops and the watchdog.
//! * `ears`: the macOS listener's process.
//! * `eyes`: the camera (docs/vision.md), and its commands.
//! * `play`: this machine's speakers.
//! * `plugin`: the interface the camera implements.
//! * `wire`: the socket.
//!
//! And what reaches it from the node's front, another process:
//!
//! * `client`: starts the host and talks to it.
//! * `web`: the dashboard's /api/senses/ routes, and `eyes_web` those of the camera.
//! * `look`: the camera looks kept for the chat.
//! * `eyes_mesh`: the camera for the other nodes of a private mesh.
//! * `speech`: a chat's spoken reply and the room's transcript, and speech for LAN members.

pub mod client;
mod ears;
pub mod eyes;
pub mod eyes_mesh;
mod eyes_web;
pub mod host;
pub mod look;
mod play;
pub mod plugin;
pub mod speech;
pub mod web;
mod wire;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use crate::{auth, filelock};
use host::{Host, Options};

pub use wire::MAX_LINE;

/// Whether `part` of Brahma Perception ("hearing", "vision"; "": either) is on in settings.json
/// (brahma/capabilities/__init__.py writes it). Both are on by default, but an Intel Mac has no
/// hearing; a file that can't be read turns everything off, as there.
pub fn part_on(home: &Path, part: &str) -> bool {
    if part == "hearing" && cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        return false;
    }
    let path = std::env::var_os("BRAHMA_SETTINGS")
        .filter(|p| !p.is_empty())
        .map_or_else(|| home.join("settings.json"), PathBuf::from);
    let settings = match std::fs::read(&path) {
        Ok(b) => serde_json::from_slice(&b).unwrap_or(Value::Null),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return true,
        Err(_) => return false,
    };
    if !settings.is_object() {
        return false;
    }
    match &settings["capabilities"]["perception"] {
        Value::Bool(on) => *on,
        p => p["enabled"].as_bool().unwrap_or(true) && p["parts"][part].as_bool().unwrap_or(true),
    }
}

/// `brahma-expertd senses ...`: runs the host until it is told to stop, its parent is gone, or it
/// has been idle for long. Returns the exit code.
pub fn run(args: &[String]) -> i32 {
    let mut o = Options::new(brahma_senses::models::brahma_home());
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next();
        match (flag.as_str(), value) {
            ("--parent", Some(v)) if v.parse::<u32>().is_ok() => o.parent = v.parse().ok(),
            ("--without-kokoro", Some(v)) => o.without_kokoro = Some(v.clone()),
            _ => {
                eprintln!("usage: brahma-expertd senses [--parent PID] [--without-kokoro WHY]");
                return 2;
            }
        }
    }
    let home = o.home.clone();
    let camera: host::MakePlugin =
        Box::new(move |emit| Arc::new(eyes::EyesPlugin::new(&home, emit)));
    o.plugins.push(("eyes", camera));
    match serve(o) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("brahma-expertd: senses: {e}");
            1
        }
    }
}

/// Serves until `Host::shutdown`.
pub fn serve(o: Options) -> Result<(), String> {
    let run = o.home.join("run");
    let said = |e: std::io::Error| format!("{}: {e}", run.display());
    private_dir(&run)?;
    let _lock = filelock::try_file_lock(&run.join("senses.lock"))
        .map_err(said)?
        .ok_or("another senses host is running")?;
    let host = Host::new(o);
    let wire = wire::Wire::open(&host)?;
    host.start();
    wire.serve(&host);
    log::info!("senses host {} on {}", std::process::id(), wire.address);
    host.wait();
    wire.close();
    Ok(())
}

/// Makes `dir` and keeps everyone else out of it.
fn private_dir(dir: &Path) -> Result<(), String> {
    let said = |e: std::io::Error| format!("{}: {e}", dir.display());
    auth::make_private_dir(dir).map_err(said)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        let m = std::fs::metadata(dir).map_err(said)?;
        // SAFETY: getuid only returns a number.
        if m.uid() != unsafe { libc::getuid() } {
            return Err(format!("{} belongs to another user", dir.display()));
        }
        if m.mode() & 0o077 != 0 {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(said)?;
        }
    }
    Ok(())
}

/// A queue one thread works through: speech to text and text to speech each have one, so a model
/// runs one job at a time and a slow reply never waits for a slow transcript.
struct Queue(std::sync::mpsc::Sender<Job>);

type Job = Box<dyn FnOnce() + Send>;

impl Queue {
    fn new(name: &str) -> Queue {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                for job in rx {
                    // a panic ends the job, not the queue
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            })
            .expect("a thread");
        Queue(tx)
    }

    fn push(&self, job: impl FnOnce() + Send + 'static) {
        let _ = self.0.send(Box::new(job));
    }

    /// Runs `job` in its turn and waits for what it gives.
    fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.push(move || {
            let _ = tx.send(job());
        });
        rx.recv()
            .unwrap_or_else(|_| Err("the speech model failed".into()))
    }
}

/// A model loaded once, by the first call that needs it, and kept while the host runs.
struct Slot<T>(
    std::sync::Mutex<Option<Arc<T>>>,
    std::sync::atomic::AtomicBool,
);

impl<T> Slot<T> {
    fn new() -> Slot<T> {
        Slot(std::sync::Mutex::new(None), false.into())
    }

    fn get(&self, load: impl FnOnce() -> Result<T, String>) -> Result<Arc<T>, String> {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = &*slot {
            return Ok(m.clone());
        }
        let m = Arc::new(load()?);
        *slot = Some(m.clone());
        self.1.store(true, std::sync::atomic::Ordering::Release);
        Ok(m)
    }

    /// Answers at once, also while the model is loading.
    fn loaded(&self) -> bool {
        self.1.load(std::sync::atomic::Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests;
