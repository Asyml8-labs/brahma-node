// SPDX-License-Identifier: AGPL-3.0-only
//! Mybrahma, the desktop app (docs/desktop.md, work package 5 of docs/design/mybrahma-app.md). One
//! app for macOS (Apple silicon and Intel), Windows and Linux. It replaces the "Brahma" desktop app
//! and Mybrahma 0.1.0 (migrate.rs).
//!
//! A shell around the node, which it does not reimplement:
//!   1. First launch: the app's own screen (ui/, over the animated startup scene) asks for the
//!      activation key from the sign-up email, or a pairing link from another device, and runs
//!      `brahma activate` / `brahma pair`.
//!   2. Then the starter model: copied from the app when the build carries it, else
//!      `brahma models add` with it; then `brahma init` (models.rs).
//!   3. Then `brahma run` as a supervised child (node.rs), and the window shows the node's own pages
//!      through the one-time local link (`brahma open --print`). Those pages are remote content: they
//!      get no IPC, and links off the node open in the default browser. On macOS the node's Python
//!      runs as the app's own executable (pyhost.rs), so the Local Network permission covers it.
//!   4. Where the node would load it, the bot model downloads in the background and the node
//!      starts on it the next time (`brahma models use`).
//!
//! A node that already serves this data directory (an install.sh or install.ps1 service) is opened
//! instead of starting a second one, and followed when it restarts. One older than the app is
//! replaced: its service is uninstalled and the app runs the node on the same data. The app stays in the tray when
//! its window closes; the node stops on Pause and on Quit. The app is the login item.

mod code;
mod computer;
mod home;
mod links;
mod migrate;
mod models;
mod node;
#[cfg(unix)]
pub mod pyhost;
mod runtime;
mod startup_sound;
mod updates;

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
use tauri::{
    menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, RunEvent, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as _};
use tauri_plugin_deep_link::DeepLinkExt;
use tauri_plugin_opener::OpenerExt;

/// The app's own screens (ui/).
const MAIN: &str = "main";
/// The node's pages, in a window of their own (node_window).
const NODE: &str = "node";
/// The login item starts the app without its window. Mybrahma 0.1.0's login item says --background.
const HIDDEN_ARGS: [&str; 2] = ["--hidden", "--background"];
/// How long the app waits for an installed service's node to start or to stop.
const SERVICE_WAIT: Duration = Duration::from_secs(60);
/// Returned by a setup step that Pause or Quit ended: not a failure, nothing to show.
const STOPPED: &str = "\u{0}stopped";
/// A setting: this app ran `brahma init` on the starter model (Mybrahma 0.1.0 kept the same key).
const STARTER_BY_APP: &str = "starter_by_app";
/// A setting: the bot model downloaded, and the next node start switches to it. (Not at once: the switch
/// restarts the node, and the user is in a chat.)
const BOT_PENDING: &str = "bot_switch_pending";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum Phase {
    Checking,
    /// No Python runtime with Brahma was found (a development build without one).
    NoRuntime,
    NeedsActivation,
    Working { step: String },
    Starting,
    Running { port: u16, external: bool },
    Paused,
    Failed { message: String, log: String },
}

#[derive(Debug, Clone, Serialize)]
struct Progress {
    label: String,
    bytes: u64,
    /// The whole download, for the bar and the time left.
    total: u64,
    /// Bytes a second over the last RATE_WINDOW.
    rate: f64,
}

/// Long enough to ride out the pauses between files, short enough to show a slower or faster line.
const RATE_WINDOW: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Serialize)]
struct Status {
    #[serde(flatten)]
    phase: Phase,
    link: Option<links::Link>,
    /// The starter download a search for other computers begins with, in GB; none when it is here already.
    find_gb: Option<f64>,
    notice: Option<String>,
    /// Said once: Mybrahma replaces the Brahma app (migrate.rs).
    replaced: Option<String>,
    progress: Option<Progress>,
    home: String,
    version: &'static str,
}

struct Shared {
    home: PathBuf,
    runtime: Option<runtime::Runtime>,
    phase: Mutex<Phase>,
    link: Mutex<Option<links::Link>>,
    notice: Mutex<Option<String>>,
    replaced: Mutex<Option<String>>,
    progress: Mutex<Option<Progress>>,
    settings: Mutex<serde_json::Value>,
    node: Mutex<Option<Arc<node::Supervisor>>>,
    /// The node's dashboard port: the window may show pages from 127.0.0.1 on this port only.
    port: Arc<Mutex<Option<u16>>>,
    busy: Mutex<Busy>,
    /// The running setup step or background download (pid of its process group), for Pause and Quit.
    step: Mutex<Option<u32>>,
    background: Mutex<Option<u32>>,
    paused: AtomicBool,
    quitting: AtomicBool,
    fetching: AtomicBool,
    /// The app's files are being replaced (updates.rs): no node starts.
    updating: AtomicBool,
    updates: updates::State,
    /// When the phase last changed.
    since: Mutex<Instant>,
    /// "Find my other computers" was pressed on the activation screen: set up the node first, whose own
    /// activation page searches the Wi-Fi (stops_at_activation).
    find: AtomicBool,
    /// Bumped whenever the app attaches to a service's node, so an old watcher stops.
    watch: AtomicU64,
    tray: Mutex<Option<TrayItems>>,
    /// What an agent is doing with this computer now (computer.rs).
    computer: Mutex<Option<computer::Use>>,
}

/// The one setup operation at a time (advance, or an activation step).
#[derive(Default)]
struct Busy {
    running: bool,
    /// advance was asked for while it ran (a Resume) and no Pause came after (claim, release).
    again: bool,
}

#[derive(Clone)]
struct TrayItems {
    pause: MenuItem<tauri::Wry>,
    login: CheckMenuItem<tauri::Wry>,
    update: Option<MenuItem<tauri::Wry>>,
}

type S = Arc<Shared>;

impl Shared {
    fn new(home: PathBuf, runtime: Option<runtime::Runtime>) -> Self {
        Shared {
            settings: Mutex::new(home::read_settings(&home)),
            home,
            runtime,
            phase: Mutex::new(Phase::Checking),
            link: Mutex::new(None),
            notice: Mutex::new(None),
            replaced: Mutex::new(None),
            progress: Mutex::new(None),
            node: Mutex::new(None),
            port: Arc::new(Mutex::new(None)),
            busy: Mutex::new(Busy::default()),
            step: Mutex::new(None),
            background: Mutex::new(None),
            paused: AtomicBool::new(false),
            quitting: AtomicBool::new(false),
            fetching: AtomicBool::new(false),
            updating: AtomicBool::new(false),
            updates: updates::State::default(),
            since: Mutex::new(Instant::now()),
            find: AtomicBool::new(false),
            watch: AtomicU64::new(0),
            tray: Mutex::new(None),
            computer: Mutex::new(None),
        }
    }

    /// Err(STOPPED) once Pause or Quit was asked for. Setup checks it before each step, so a step
    /// that cannot be stopped midway (copying the included model) is not followed by the next one.
    fn go_on(&self) -> Result<(), String> {
        if self.paused.load(Ordering::SeqCst) || self.quitting.load(Ordering::SeqCst) {
            Err(STOPPED.into())
        } else {
            Ok(())
        }
    }

    /// Take the setup slot for a new request, which clears an earlier Pause. When an operation holds
    /// it, remember the request instead: a Resume that comes while a paused operation still unwinds
    /// (pause() shows Paused before that) would otherwise be lost (release()).
    fn claim(&self) -> bool {
        let mut b = self.busy.lock().unwrap();
        if b.running {
            b.again = true;
            return false;
        }
        *b = Busy { running: true, again: false };
        self.paused.store(false, Ordering::SeqCst);
        true
    }

    /// Give the setup slot back. True when advance was asked for meanwhile and no Pause came after
    /// it: the caller then runs advance again instead of settling on Paused.
    fn release(&self) -> bool {
        let mut b = self.busy.lock().unwrap();
        let again = b.again && !self.quitting.load(Ordering::SeqCst);
        *b = Busy::default();
        again
    }

    /// Pause: setup stops at its next check, and a request remembered before it no longer stands.
    fn ask_pause(&self) {
        let mut b = self.busy.lock().unwrap();
        b.again = false;
        self.paused.store(true, Ordering::SeqCst);
    }

    fn status(&self) -> Status {
        Status {
            phase: self.phase.lock().unwrap().clone(),
            link: self.link.lock().unwrap().clone(),
            find_gb: self.starter_download_gb(),
            notice: self.notice.lock().unwrap().clone(),
            replaced: self.replaced.lock().unwrap().clone(),
            progress: self.progress.lock().unwrap().clone(),
            home: home::display(&self.home, home::user_dir().as_deref()),
            version: env!("CARGO_PKG_VERSION"),
        }
    }

    fn starter_download_gb(&self) -> Option<f64> {
        let st = models::starter(models::ram_gb());
        let dir = self.runtime.as_ref().and_then(|r| r.dir.as_deref());
        (!models::installed(&self.home, st) && models::bundled_starter(dir, st).is_none()).then_some(st.download_gb)
    }

    fn setting(&self, key: &str, default: bool) -> bool {
        self.settings.lock().unwrap().get(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }

    /// Change a setting. It holds for this launch either way; Err (noted in the node log) when
    /// desktop.json could not be written, so the next launch will not see it.
    fn set(&self, key: &str, value: serde_json::Value) -> std::io::Result<()> {
        let mut s = self.settings.lock().unwrap();
        s[key] = value;
        let r = home::write_settings(&self.home, &s);
        drop(s);
        if let Err(e) = &r {
            self.note(&format!("mybrahma app: could not save the setting {key} in desktop.json: {e}"));
        }
        r
    }

    /// A line of the app's own in the node's log (the log the tray's "Show log file" opens).
    fn note(&self, line: &str) {
        let dir = self.home.join("logs");
        let _ = fs::create_dir_all(&dir);
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(dir.join("node.log")) {
            let _ = writeln!(f, "{line}");
        }
    }
}

fn shared(app: &AppHandle) -> S {
    app.state::<S>().inner().clone()
}

fn emit_status(app: &AppHandle) {
    let _ = app.emit("status", shared(app).status());
}

fn set_phase(app: &AppHandle, phase: Phase) {
    let s = shared(app);
    *s.phase.lock().unwrap() = phase;
    *s.since.lock().unwrap() = Instant::now();
    emit_status(app);
    update_tray(app);
}

/// A step's command line for the log, without the value after `--`: an activation key or a pairing
/// link is a credential, and the log is shown on screen.
fn shown_args(args: &[String]) -> String {
    match args.iter().position(|a| a == "--") {
        Some(i) => format!("{} -- …", args[..i].join(" ")),
        None => args.join(" "),
    }
}

fn log_line(app: &AppHandle, line: &str) {
    let _ = app.emit("log", line.to_string());
}

/// Commands come only from the app's own screens. The node's pages are remote content
/// (127.0.0.1), which Tauri gives no IPC; this check is a second fence.
fn local_only(w: &WebviewWindow) -> Result<(), String> {
    let u = w.url().map_err(|e| e.to_string())?;
    if app_screen(w.label(), &u) {
        Ok(())
    } else {
        Err("not allowed from this page".into())
    }
}

/// The app's screens: the main window, by the label the app gave it (a page cannot change it), on
/// the app's own pages (the only ones that window may navigate to, navigation_allowed).
fn app_screen(label: &str, u: &Url) -> bool {
    label == MAIN && app_page(u)
}

/// A page of the app's own (ui/): tauri://localhost, or http(s)://tauri.localhost on Windows.
fn app_page(u: &Url) -> bool {
    match u.scheme() {
        "tauri" => true,
        "http" | "https" => u.host_str() == Some("tauri.localhost"),
        _ => false,
    }
}

/// Bring Mybrahma forward: the node's window while the node runs, else the app's screens.
fn show_main(app: &AppHandle) {
    shared(app).updates.quiet.store(false, Ordering::SeqCst);
    if let Some(w) = app.get_webview_window(NODE).or_else(|| app.get_webview_window(MAIN)) {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
    startup_sound_once(app); // after a login start, the first time the window opens
}

fn window_visible(app: &AppHandle) -> bool {
    [MAIN, NODE]
        .iter()
        .filter_map(|l| app.get_webview_window(l))
        .any(|w| w.is_visible().unwrap_or(false))
}

/// The startup sound, with the startup screen: once per launch (the player's guard), only on an
/// activated computer (never on the activation screen), unless the tray's "Play startup sound" is
/// off or BRAHMA_STARTUP_SOUND=0.
fn startup_sound_once(app: &AppHandle) {
    let s = shared(app);
    if s.setting("startup_sound", true) && home::setup(&s.home).activated && startup_sound::play(app) {
        log_line(app, "startup sound: playing");
    }
}

// ---- setup steps ---------------------------------------------------------------------------

/// Run one `brahma ...` step, streaming its output to the screen and the node log. Err carries the
/// most useful line: what the CLI printed last on stderr (its sys.exit message), else the last line;
/// or STOPPED when Pause or Quit ended it.
fn run_step(app: &AppHandle, step: &str, args: Vec<String>) -> Result<(), String> {
    let s = shared(app);
    let rt = s.runtime.clone().ok_or("No Brahma runtime in this app")?;
    s.go_on()?;
    set_phase(app, Phase::Working { step: step.into() });
    log_line(app, &format!("$ brahma {}", shown_args(&args)));
    let mut cmd = rt.command(&s.home, &args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| runtime::start_error(&e))?;
    track(&s, &s.step, &child);
    let last_err = Arc::new(Mutex::new(String::new()));
    let last_out = Arc::new(Mutex::new(String::new()));
    let readers: Vec<_> = [(child.stdout.take().map(|o| Box::new(o) as Box<dyn std::io::Read + Send>), last_out.clone()),
                           (child.stderr.take().map(|e| Box::new(e) as Box<dyn std::io::Read + Send>), last_err.clone())]
        .into_iter()
        .filter_map(|(r, last)| r.map(|r| (r, last)))
        .map(|(r, last)| {
            let app = app.clone();
            thread::spawn(move || {
                for l in BufReader::new(r).lines().map_while(Result::ok) {
                    if !l.trim().is_empty() {
                        *last.lock().unwrap() = l.trim().to_string();
                    }
                    log_line(&app, &l);
                }
            })
        })
        .collect();
    let (status, taken) = reap(&s.step, &mut child); // taken: pause() or quit() took it
    for r in readers {
        let _ = r.join();
    }
    let stopped = taken || s.go_on().is_err();
    let (e, o) = (last_err.lock().unwrap().clone(), last_out.lock().unwrap().clone());
    step_outcome(status.map_err(|e| e.to_string()), stopped, &e, &o)
}

/// Publish a child the app just started in `slot` (s.step or s.background), where Pause and Quit
/// find it (stop_everything). Then look again: a Pause or Quit that came between the spawn and here
/// found nothing to stop, so stop the child's group now.
fn track(s: &Shared, slot: &Mutex<Option<u32>>, child: &Child) {
    *slot.lock().unwrap() = Some(child.id());
    if s.go_on().is_err() {
        let mut held = slot.lock().unwrap();
        if *held == Some(child.id()) {
            *held = None;
            stop_group(child.id());
        }
    }
}

/// Wait for a child published in `slot` (track), and reap it only while holding the slot's lock,
/// clearing the slot in the same step. Pause and Quit signal the group from under that lock too
/// (stop_everything), so they only ever signal a child not reaped yet, whose pid and group id
/// cannot have been given to another process. Returns the exit status, and whether the slot no
/// longer held the child: Pause or Quit took it.
fn reap(slot: &Mutex<Option<u32>>, child: &mut Child) -> (std::io::Result<ExitStatus>, bool) {
    loop {
        let mut held = slot.lock().unwrap();
        let r = match child.try_wait() {
            Ok(None) => None,
            Ok(Some(st)) => Some(Ok(st)),
            Err(e) => Some(Err(e)),
        };
        if let Some(r) = r {
            let taken = *held != Some(child.id());
            if !taken {
                *held = None;
            }
            return (r, taken);
        }
        drop(held);
        thread::sleep(Duration::from_millis(50));
    }
}

/// Run a background command (the bot model's download or switch) as s.background, with its output
/// in the node log: Pause and Quit stop it, and it does not start once either was asked for. Ok
/// when it succeeded, even when a stop came as it finished (its work is done; the caller checks
/// go_on before the next step); Err(STOPPED) when a stop ended it.
fn run_background(s: &Shared, mut cmd: Command) -> Result<(), String> {
    s.go_on()?;
    let log = fs::OpenOptions::new().create(true).append(true).open(s.home.join("logs").join("node.log"));
    match log.and_then(|f| Ok((f.try_clone()?, f))) {
        Ok((a, b)) => cmd.stdout(a).stderr(b),
        Err(_) => cmd.stdout(Stdio::null()).stderr(Stdio::null()),
    };
    let child = cmd.spawn().map_err(|e| runtime::start_error(&e))?;
    finish_background(s, child)
}

fn finish_background(s: &Shared, mut child: Child) -> Result<(), String> {
    track(s, &s.background, &child);
    let (status, taken) = reap(&s.background, &mut child);
    step_outcome(status.map_err(|e| e.to_string()), taken || s.go_on().is_err(), "", "")
}

/// What a finished step comes to. One that exited successfully is done, even when Pause or Quit came
/// as it finished: its work is on disk (`brahma init` wrote config.json), so what goes with it (the
/// starter mark) must be recorded; setup honours the stop at its next check (go_on). Otherwise a stop
/// is STOPPED, and a failure the most useful line of output.
fn step_outcome(status: Result<ExitStatus, String>, stopped: bool, last_err: &str, last_out: &str) -> Result<(), String> {
    match status {
        Ok(st) if st.success() => Ok(()),
        _ if stopped => Err(STOPPED.into()),
        Err(e) => Err(e),
        Ok(st) => Err(if !last_err.is_empty() {
            last_err.into()
        } else if !last_out.is_empty() {
            last_out.into()
        } else {
            format!("brahma exited with {st}")
        }),
    }
}

/// Download progress from the model's library download folder while `f` runs: on the app's screen (a bar with
/// the bytes, speed and time left) and, while the node's pages show, a small pill in their corner and the
/// tray tooltip.
fn with_progress<T>(app: &AppHandle, label: &str, m: &models::Model, f: impl FnOnce() -> T) -> T {
    let done = Arc::new(AtomicBool::new(false));
    let (d2, app2, label2, home, dir) = (done.clone(), app.clone(), label.to_string(), shared(app).home.clone(), m.dir);
    let total = (m.download_gb * 1e9) as u64;
    let watcher = thread::spawn(move || {
        let mut seen = std::collections::VecDeque::from([(Instant::now(), models::part_bytes(&home, dir))]);
        while !d2.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_secs(1));
            if d2.load(Ordering::SeqCst) {
                break;                               // the step ended during the sleep: no stale progress
            }
            // never backwards: once the download is renamed into place, <dir>.part is gone (0 bytes)
            // while `models add` still counts the model's graph
            let b = models::part_bytes(&home, dir).max(seen.back().map_or(0, |x| x.1));
            seen.push_back((Instant::now(), b));
            show_progress(&app2, Some(Progress { label: label2.clone(), bytes: b, total: total.max(b), rate: rate(&mut seen) }));
        }
        show_progress(&app2, None);
    });
    let r = f();
    done.store(true, Ordering::SeqCst);
    let _ = watcher.join();
    r
}

/// Bytes a second over the samples, after dropping the ones older than RATE_WINDOW.
fn rate(seen: &mut std::collections::VecDeque<(Instant, u64)>) -> f64 {
    let Some(&(now, bytes)) = seen.back() else { return 0.0 };
    while seen.len() > 2 && now.duration_since(seen[1].0) >= RATE_WINDOW {
        seen.pop_front();
    }
    let (t, b) = seen[0];
    (bytes - b) as f64 / now.duration_since(t).as_secs_f64().max(1.0)
}

/// Whole percent, at most 99 until the download is in place.
fn percent(p: &Progress) -> f64 {
    (p.bytes as f64 * 100.0 / p.total.max(1) as f64).floor().min(99.0)
}

fn show_progress(app: &AppHandle, p: Option<Progress>) {
    let s = shared(app);
    *s.progress.lock().unwrap() = p.clone();
    emit_status(app);
    if let Some(t) = app.tray_by_id("mybrahma") {
        let tip = p.as_ref().map_or("Mybrahma".to_string(), |p| {
            format!("Mybrahma: {} ({:.0}%)", p.label, percent(p))
        });
        let _ = t.set_tooltip(Some(tip));
    }
    if let Some(w) = app.get_webview_window(NODE) {
        let arg = p.map_or("null".to_string(), |p| serde_json::json!(p).to_string());
        let _ = w.eval(format!("({PILL})({arg})"));
    }
}

/// Say `text` in the corner of the node's pages for 20 seconds.
fn say(app: &AppHandle, text: &str) {
    if let Some(w) = app.get_webview_window(NODE) {
        let _ = w.eval(format!("({PILL})({})", serde_json::json!({"text": text})));
    }
    thread::sleep(Duration::from_secs(20));
    if shared(app).progress.lock().unwrap().is_none() {
        if let Some(w) = app.get_webview_window(NODE) {
            let _ = w.eval(format!("({PILL})(null)"));
        }
    }
}

/// A corner pill on the node's pages (remote content: built with the DOM, no markup from outside).
const PILL: &str = "function(p){var e=document.getElementById('mybrahma-dl');if(!p){e&&e.remove();return}\
if(!e){e=document.createElement('div');e.id='mybrahma-dl';var s=e.style;s.position='fixed';s.right='14px';\
s.bottom='14px';s.zIndex=2147483647;s.padding='7px 12px';s.borderRadius='999px';s.background='rgba(19,17,14,.88)';\
s.color='#ece6d7';s.font='12px -apple-system,system-ui,sans-serif';s.border='1px solid rgba(217,184,103,.45)';\
s.pointerEvents='none';s.maxWidth='70vw';document.body.appendChild(e)}\
e.textContent=p.text?p.text:'\\u2193 '+p.label+' \\u00b7 '+Math.min(99,Math.floor(100*p.bytes/p.total))+'%'}";

/// Where the app is now: decide the next step and take it. Runs on its own thread. While another
/// setup operation runs, the request is remembered, and that one runs advance again if a Pause
/// stopped it (claim, release).
fn advance(app: &AppHandle) {
    let s = shared(app);
    loop {
        if s.updating.load(Ordering::SeqCst) {
            return; // a node started now would hold the files the update replaces
        }
        if !s.claim() {
            return;
        }
        let r = advance_inner(app, &s);
        let again = s.release();
        match r {
            Err(m) if m == STOPPED => {
                if again {
                    continue; // Resume came while the paused setup was still unwinding
                }
                if !s.quitting.load(Ordering::SeqCst) && !s.updating.load(Ordering::SeqCst) {
                    set_phase(app, Phase::Paused);
                }
            }
            // The model did not get here: the activation screen again, which also takes a key or a link.
            Err(message) if s.find.swap(false, Ordering::SeqCst) && stops_at_activation(&home::setup(&s.home), false) => {
                *s.notice.lock().unwrap() = Some(message);
                set_phase(app, Phase::NeedsActivation);
            }
            Err(message) => {
                let log = s.node.lock().unwrap().as_ref().map(|n| n.tail()).unwrap_or_default();
                set_phase(app, Phase::Failed { message, log });
            }
            Ok(()) => {}
        }
        return;
    }
}

/// Why this PC can't run Brahma's engine, whose oldest build needs AVX2 (BRAHMA_GGML_CPU=base,
/// native/ggml-sys/build.rs): said before a key is used, in place of a node that crashes. Every Mac on a
/// macOS this app supports has it, and Rosetta doesn't say so.
fn cpu_too_old() -> Option<String> {
    #[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
    {
        use std::arch::is_x86_feature_detected as has;
        if !(has!("avx2") && has!("fma") && has!("f16c") && has!("bmi2")) {
            return Some(
                "This computer's processor is too old for Mybrahma. It needs one with AVX2, which most \
                 PCs made since 2015 have."
                    .into(),
            );
        }
    }
    None
}

/// Wait, up to SERVICE_WAIT, until a node set up elsewhere serves this data directory, or no longer does.
fn wait_for_node(s: &S, record: &std::path::Path, port: u16, up: bool) -> Result<(), String> {
    let t0 = Instant::now();
    while node::running_dashboard(record, port) != up && t0.elapsed() < SERVICE_WAIT {
        s.go_on()?;
        thread::sleep(Duration::from_secs(1));
    }
    Ok(())
}

/// Whether setup waits on the app's activation screen. Only the node says hello on the Wi-Fi and hears
/// the other devices, and it needs a model. So an unactivated computer that has one starts its node,
/// which shows its own activation page (a key, a link or a device it found); one without a model asks
/// here first, unless its owner chose to look for their other computers.
fn stops_at_activation(setup: &home::Setup, find: bool) -> bool {
    !setup.activated && !setup.configured && !find
}

fn advance_inner(app: &AppHandle, s: &S) -> Result<(), String> {
    if let Some(why) = cpu_too_old() {
        return Err(why);
    }
    if s.runtime.is_none() {
        set_phase(app, Phase::NoRuntime);
        return Ok(());
    }
    let setup = home::setup(&s.home);
    if stops_at_activation(&setup, s.find.load(Ordering::SeqCst)) {
        set_phase(app, Phase::NeedsActivation);
        return Ok(());
    }
    let record = home::launch_record(&s.home, setup.dashboard_port);
    // install.sh's login service runs `brahma run` on this same data directory, and two nodes on one
    // directory share an identity and a store: never start a second one beside it.
    let service = home::user_dir().and_then(|u| models::service_for_home(&s.home, &u));
    if service.is_some() && !node::running_dashboard(&record, setup.dashboard_port) {
        set_phase(app, Phase::Working { step: "Waiting for Brahma's background service (installed with install.sh)…".into() });
        wait_for_node(s, &record, setup.dashboard_port, true)?;
    }
    let mut running = node::running_dashboard(&record, setup.dashboard_port);
    // A service older than this app, or one that no longer starts: the app runs the node from now on.
    let replace = if running { node::older_dashboard(&record, setup.dashboard_port) } else { service.is_some() };
    if replace && (service.is_some() || cfg!(windows)) {
        run_step(app, "Replacing an older Brahma on this computer", vec!["service".into(), "uninstall".into()])?;
        wait_for_node(s, &record, setup.dashboard_port, false)?;
        running = node::running_dashboard(&record, setup.dashboard_port);
    }
    if running {
        node_up(app, setup.dashboard_port, true); // a node set up elsewhere serves this data directory: open it
        return Ok(());
    }
    if !setup.configured {
        starter_may_be_set_up(&setup)?;
        let st = models::starter(models::ram_gb());
        if !models::installed(&s.home, st) {
            let bundled = models::bundled_starter(s.runtime.as_ref().and_then(|r| r.dir.as_deref()), st);
            if let Some(src) = bundled {
                set_phase(app, Phase::Working { step: format!("Setting up {} (included with the app)…", st.name) });
                models::copy_model(&src, &s.home.join("models").join(st.dir))
                    .map_err(|e| format!("The included model could not be copied: {e}"))?;
            } else {
                with_progress(app, &format!("Downloading {}", st.name), st, || {
                    run_step(app, &format!("Downloading {}", st.name),
                             vec!["models".into(), "add".into(), st.key.into()])
                })?;
            }
        }
        s.go_on()?; // a Pause during the copy: no `brahma init` after it
        run_step(app, "Setting up this computer", vec!["init".into(), "--model".into(), st.key.into()])?;
        let _ = s.set(STARTER_BY_APP, true.into()); // before a Pause is honoured: Resume skips init
        s.go_on()?;
    }
    if models::BOT.hosted && bot_pending(s) {
        // it downloaded while the starter ran: the node starts on it now
        let bot = &models::BOT;
        run_step(app, &format!("Switching to {}", bot.name), vec!["models".into(), "use".into(), bot.key.into()])?;
        let _ = s.set(BOT_PENDING, false.into());
        s.go_on()?;
    }
    start_node(app, s)
}

/// Setup puts the starter on a node only where no other model is configured: no config.json, one
/// that names no model, or one that names the starter (its folder is fetched again). A node set up
/// with another model whose folder is not there (on a drive that is not plugged in, say) keeps it:
/// `brahma init --model` with the starter would replace it with the starter.
fn starter_may_be_set_up(setup: &home::Setup) -> Result<(), String> {
    match setup.model_dir.as_deref() {
        Some(d) if !setup.configured && !models::is_starter(d) => Err(format!(
            "This node's model folder ({}) is not there. If it is on a drive that is not connected, connect \
             it and choose Try again. To use another model, run `brahma init --model NAME`.",
            home::display(d, home::user_dir().as_deref()))),
        _ => Ok(()),
    }
}

fn activate_or_pair(app: AppHandle, args: Vec<String>, step: &'static str) {
    thread::spawn(move || {
        let s = shared(&app);
        if !s.claim() {
            return;
        }
        let r = run_step(&app, step, args);
        let again = s.release(); // a Resume while a Pause stopped it, or as it succeeded
        match r {
            Ok(()) => {
                *s.link.lock().unwrap() = None;
                if again || s.go_on().is_ok() {
                    advance(&app);
                } else if !s.quitting.load(Ordering::SeqCst) {
                    set_phase(&app, Phase::Paused); // activated; Resume goes on with the setup
                }
            }
            Err(m) if m == STOPPED && again => advance(&app),
            Err(message) => {
                let phase = after_activation_error(&message, s.quitting.load(Ordering::SeqCst));
                if message != STOPPED {
                    *s.notice.lock().unwrap() = Some(message);
                }
                if let Some(p) = phase {
                    set_phase(&app, p);
                }
            }
        }
    });
}

/// The screen after an activation or pairing step that did not succeed: the activation screen again
/// when it failed; Paused when Pause stopped it, as pause() shows, so Resume (advance) brings the
/// activation screen back; nothing while the app quits.
fn after_activation_error(message: &str, quitting: bool) -> Option<Phase> {
    if message != STOPPED {
        Some(Phase::NeedsActivation)
    } else if quitting {
        None
    } else {
        Some(Phase::Paused)
    }
}

// ---- the node ------------------------------------------------------------------------------

fn start_node(app: &AppHandle, s: &S) -> Result<(), String> {
    let Some(rt) = s.runtime.clone() else { return Ok(()) };
    // AGPL section 13: the bundled runtime's source record names the commit this app was built from.
    if let Some(src) = rt.dir.as_ref().map(|d| d.join("source.json")).filter(|p| p.is_file()) {
        let _ = fs::copy(src, s.home.join("source.json"));
    }
    let new = || {
        let home = s.home.clone();
        let app2 = app.clone();
        let updates = updates::said_to_node(app);
        node::Supervisor::new(
            // The marker: at the next launch migrate.rs stops this node, and only this node, if it
            // was left running; one started by hand from the same runtime has none.
            Box::new(move || {
                let mut c = rt.command(&home, ["run", "--mybrahma-node"]);
                c.envs(updates.map(|u| ("BRAHMA_APP_UPDATES", u)));
                c
            }),
            Box::new(move |e| on_node_event(&app2, e)),
            Some(s.home.join("logs").join("node.log")),
        )
    };
    start_unless_stopped(s, new, || set_phase(app, Phase::Starting))
}

/// Start the node's supervisor, made by `new` the first time, unless Pause or Quit was asked for.
/// The check, `starting` (the phase) and the start hold the node lock stop_everything takes: a Pause
/// that came after setup's last check either is seen here (STOPPED), or finds the supervisor started
/// and stops it, and shows Paused after Starting.
fn start_unless_stopped(s: &Shared, new: impl FnOnce() -> Arc<node::Supervisor>, starting: impl FnOnce())
                        -> Result<(), String> {
    let mut slot = s.node.lock().unwrap();
    s.go_on()?;
    starting();
    slot.get_or_insert_with(new).start();
    Ok(())
}

/// An Up from the app's node counts only while no Pause or Quit was asked for: one the node printed
/// as Pause stopped it, delivered after Paused showed, must not bring back Running (node_up).
fn up_counts(s: &Shared) -> bool {
    s.go_on().is_ok()
}

fn on_node_event(app: &AppHandle, e: node::Event) {
    if shared(app).quitting.load(Ordering::SeqCst) {
        return; // nothing to show, and the exiting main thread would not answer (stop_at_exit)
    }
    match e {
        node::Event::Line(l) => log_line(app, &l),
        node::Event::Up(port) => {
            if up_counts(&shared(app)) {
                node_up(app, port, false);
            }
        }
        // The phase first, then the node's window closes: a link opening meanwhile (node_up) sees it.
        node::Event::Exited { restarting: true, .. } => {
            set_phase(app, Phase::Starting);
            show_app_screen(app);
        }
        node::Event::Exited { restarting: false, .. } => {
            let s = shared(app);
            if !matches!(*s.phase.lock().unwrap(), Phase::Failed { .. }) {
                if !s.updating.load(Ordering::SeqCst) {
                    set_phase(app, Phase::Paused);
                }
                show_app_screen(app);
            }
        }
        node::Event::GaveUp(log) => {
            set_phase(app, Phase::Failed { message: "The node stopped and did not start again.".into(), log });
            show_app_screen(app);
        }
    }
}

fn node_up(app: &AppHandle, port: u16, external: bool) {
    let s = shared(app);
    *s.port.lock().unwrap() = Some(port);
    set_phase(app, Phase::Running { port, external });
    if window_visible(app) && !s.updates.quiet.load(Ordering::SeqCst) {
        startup_sound_once(app);
    }
    first_run_login_item(app, &s);
    let gen = s.watch.fetch_add(1, Ordering::SeqCst) + 1; // an older watcher stops
    if external {
        follow_service(app, port, gen);
    }
    let app = app.clone();
    thread::spawn(move || {
        let s = shared(&app);
        // `brahma open` takes a moment: a Pause, a restart or another node_up may come meanwhile.
        // The link that opened the app fills in the node's activation page, as it does the app's screen.
        let link = s.link.lock().unwrap().clone().filter(|_| !home::setup(&s.home).activated);
        match open_link(&app, port, &link.map_or("chat".into(), |l| l.page())) {
            Some(u) => {
                let app2 = app.clone();
                let _ = app.run_on_main_thread(move || {
                    if node_shows(&shared(&app2), gen, port) {
                        node_window(&app2, u);
                    }
                });
            }
            None if node_shows(&s, gen, port) => set_phase(&app, Phase::Failed {
                message: "Mybrahma is running, but its chat could not be opened.".into(),
                log: String::new(),
            }),
            None => {}
        }
        if let Some(text) = s.replaced.lock().unwrap().clone() {
            thread::sleep(Duration::from_secs(1));
            say(&app, &text);
        }
        if !external && home::setup(&s.home).activated {
            fetch_bot_model(&app);
        }
    });
}

/// Whether the node's pages may still open for the node_up numbered `gen` on `port`: no Pause or
/// Quit came since, nor another node_up, and the app still shows that node running (not Paused,
/// Starting after an exit, or Failed).
fn node_shows(s: &Shared, gen: u64, port: u16) -> bool {
    s.go_on().is_ok()
        && s.watch.load(Ordering::SeqCst) == gen
        && matches!(*s.phase.lock().unwrap(), Phase::Running { port: p, .. } if p == port)
}

/// The one-time link the CLI makes (`brahma open --print`) for one of the node's pages; it carries
/// the launch key into the window's cookie, as it does for a browser. The CLI names only the main pages:
/// the activation page with a link filled in (links::Link::page) goes in as where that link leads.
fn open_link(app: &AppHandle, port: u16, page: &str) -> Option<Url> {
    let s = shared(app);
    let rt = s.runtime.clone()?;
    let filled = page.starts_with("activate?");
    let out = rt.command(&s.home, ["open", "--print", "--port", &port.to_string(), if filled { "chat" } else { page }])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let url = String::from_utf8(out.stdout).ok()?.lines().next()?.to_owned();
    let want = format!("http://127.0.0.1:{port}/auth/local?");
    let url = url.starts_with(&want).then(|| Url::parse(&url).ok()).flatten()?;
    Some(if filled { leading_to(url, page) } else { url })
}

/// A one-time link that leads to `page` instead: its code is good for any page.
fn leading_to(mut link: Url, page: &str) -> Url {
    let rest: Vec<(String, String)> = link.query_pairs().filter(|(k, _)| k != "next").map(|(k, v)| (k.into(), v.into())).collect();
    link.query_pairs_mut().clear().extend_pairs(rest).append_pair("next", &format!("/{page}"));
    link
}

/// A tray item for one of the node's pages: open it in the node's window.
fn open_page(app: &AppHandle, page: impl Into<String>) {
    let page = page.into();
    let s = shared(app);
    let port = *s.port.lock().unwrap();
    let gen = s.watch.load(Ordering::SeqCst);
    let Some(port) = port.filter(|p| node_shows(&s, gen, *p)) else {
        show_main(app); // no node running (s.port outlives a Pause): the app's screen
        return;
    };
    let app = app.clone();
    thread::spawn(move || {
        if let Some(u) = open_link(&app, port, &page) {
            let app2 = app.clone();
            let _ = app.run_on_main_thread(move || {
                if node_shows(&shared(&app2), gen, port) {
                    node_window(&app2, u);
                }
                show_main(&app2);
            });
        }
    });
}

/// The service's node is not the app's: while it shows, look every few seconds whether it still
/// serves, and when it goes (launchd or the Task Scheduler restarts it, maybe on another port),
/// find it again.
fn follow_service(app: &AppHandle, port: u16, gen: u64) {
    let app = app.clone();
    thread::spawn(move || {
        let s = shared(&app);
        let record = home::launch_record(&s.home, port);
        loop {
            thread::sleep(Duration::from_secs(3));
            if s.watch.load(Ordering::SeqCst) != gen || s.quitting.load(Ordering::SeqCst) {
                return;
            }
            if !node::running_dashboard(&record, port) {
                break;
            }
        }
        *s.port.lock().unwrap() = None;
        show_app_screen(&app);
        set_phase(&app, Phase::Working { step: "The node stopped. Looking for it again…".into() });
        thread::sleep(Duration::from_secs(5));
        if s.watch.load(Ordering::SeqCst) == gen && !s.quitting.load(Ordering::SeqCst) {
            advance(&app);
        }
    });
}

/// The app replaces only the starter it set up itself: a node set up elsewhere (install.sh, the
/// CLI) keeps its model, and so does one whose user picked another model since.
fn bot_may_replace(starter_by_app: bool, home: &std::path::Path) -> bool {
    starter_by_app && models::on_starter(home)
}

/// Where the node would hold Qwen4-35B-A3B in memory (its RAM rule) and the disk has
/// room, download it beside the running starter node. The node starts on it the next time (bot_pending),
/// or when the user picks it in Settings. Elsewhere say why in the node log and keep the starter.
fn fetch_bot_model(app: &AppHandle) {
    let s = shared(app);
    let bot = &models::BOT;
    if !bot.hosted {
        return;
    }
    let Some(rt) = claim_bot_fetch(&s, models::ram_gb(), models::free_gb(&s.home)) else { return };
    s.note(&format!("mybrahma app: fetching {} in the background", bot.name));
    let label = format!("Getting {}, a stronger model", bot.name);
    match with_progress(app, &label, bot, || get_bot_model(&s, &rt)) {
        Ok(()) => say(app, &format!("{} is ready. Mybrahma will start with it next time, or choose it now in Settings.",
                                    bot.name)),
        Err(e) if e == STOPPED => {}
        Err(e) => s.note(&format!("mybrahma app: fetching {} failed: {e}", bot.name)),
    }
    s.fetching.store(false, Ordering::SeqCst); // stopped or failed: tried again at the next start
}

/// Download the bot model as s.background, so Pause and Quit stop it.
fn get_bot_model(s: &Shared, rt: &runtime::Runtime) -> Result<(), String> {
    run_background(s, rt.command(&s.home, ["models", "add", models::BOT.key]))?;
    let _ = s.set(BOT_PENDING, true.into());
    Ok(())
}

/// The bot model is here and the node is still on the starter the app set up: a node start switches.
fn bot_pending(s: &Shared) -> bool {
    s.setting(BOT_PENDING, false) && models::installed(&s.home, &models::BOT)
        && bot_may_replace(s.setting(STARTER_BY_APP, false), &s.home)
}

/// The runtime to fetch the bot model with, when that should happen now. It takes the `fetching` guard
/// only then: a check that fails now (too little free disk) is made again at the next node start.
fn claim_bot_fetch(s: &Shared, ram: f64, free: f64) -> Option<runtime::Runtime> {
    let bot = &models::BOT;
    if !bot_may_replace(s.setting(STARTER_BY_APP, false), &s.home) || models::installed(&s.home, bot) {
        return None;
    }
    if !models::fits(bot, ram, free) {
        s.note(&format!("mybrahma app: not fetching {}: {ram:.0} GiB RAM, {free:.0} GiB free (the node loads it \
                         from {:.0} GiB of RAM; the download needs {:.0} GiB of disk)",
                        bot.name, bot.ram_gb / 0.85, bot.download_gb * 1.1 + 10.0));
        return None;
    }
    let rt = s.runtime.clone()?;
    (!s.fetching.swap(true, Ordering::SeqCst)).then_some(rt)
}

/// Show the node's pages: open the one-time link as the first page of a window of its own. The
/// launch cookie is SameSite=Strict, and a link followed from the app's tauri:// screen is a
/// cross-site navigation that would drop it; a window whose first page is the link is like
/// `brahma open` opening a new browser tab. After a node restart the link opens in the same window,
/// now from the node's own origin.
fn node_window(app: &AppHandle, link: Url) {
    if let Some(w) = app.get_webview_window(NODE) {
        let _ = w.navigate(link);
    } else {
        let hidden = app.get_webview_window(MAIN).map(|m| !m.is_visible().unwrap_or(true)).unwrap_or(false);
        match guarded_window(app, NODE, WebviewUrl::External(link)).visible(!hidden).build() {
            Ok(w) => enable_media(&w),
            Err(e) => {
                set_phase(app, Phase::Failed { message: format!("Could not open the chat window: {e}"), log: String::new() });
                return;
            }
        }
    }
    if let Some(m) = app.get_webview_window(MAIN) {
        let _ = m.hide();
    }
}

/// Back to the app's own screens (paused, restarting, failed): close the node's window.
fn show_app_screen(app: &AppHandle) {
    let app2 = app.clone();
    let _ = app.run_on_main_thread(move || {
        let was_visible = app2.get_webview_window(NODE).map(|w| w.is_visible().unwrap_or(true));
        if let Some(w) = app2.get_webview_window(NODE) {
            let _ = w.destroy();
        }
        if was_visible == Some(true) {
            if let Some(m) = app2.get_webview_window(MAIN) {
                let _ = m.show();
            }
        }
    });
}

/// A window that stays on the app's screens and this node's pages; other links open in the
/// default browser (navigation_allowed).
fn guarded_window<'a>(app: &'a AppHandle, label: &str, url: WebviewUrl) -> WebviewWindowBuilder<'a, tauri::Wry, AppHandle> {
    let port = shared(app).port.clone();
    let nav_app = app.clone();
    let win_app = app.clone();
    let nav_label = label.to_string();
    let perm_port = shared(app).port.clone();
    let perm_label = label.to_string();
    let window = WebviewWindowBuilder::new(app, label, url);
    // The chat shows its Brahma Code button where the app says that it answers it (chat.html).
    let window = if label == NODE { window.initialization_script(format!("window.__BRAHMA_CODE__='{CODE_LINK}'")) } else { window };
    window
        .title("Mybrahma")
        .inner_size(1180.0, 800.0)
        .min_inner_size(720.0, 520.0)
        .focused(!shared(app).updates.quiet.load(Ordering::SeqCst))
        .on_navigation(move |u| {
            let ok = navigation_allowed(u, &nav_label, *port.lock().unwrap());
            if nav_label == NODE && u.as_str() == CODE_LINK {
                open_code(&nav_app);
            } else if !ok {
                open_outside(&nav_app, u);
            }
            ok
        })
        .on_new_window(move |u, _| {
            open_outside(&win_app, &u);
            tauri::webview::NewWindowResponse::Deny
        })
        // The chat's microphone and camera (getUserMedia): granted to the node's own pages in the node's
        // window, so voice and the camera work without a second prompt inside the app (macOS still asks
        // once, from Info.plist). Anything else keeps the webview's default.
        .on_permission_request(move |w, kind| {
            use tauri::webview::{PermissionKind, PermissionResponse};
            let ours = perm_label == NODE
                && w.url().map(|u| navigation_allowed(&u, NODE, *perm_port.lock().unwrap())).unwrap_or(false);
            match kind {
                PermissionKind::Microphone | PermissionKind::Camera if ours => PermissionResponse::Allow,
                _ => PermissionResponse::Default,
            }
        })
}

/// WebKitGTK ships with getUserMedia off: turn it on for the node's window, or the chat's microphone and
/// camera fail on Linux before any permission request is made.
#[cfg(target_os = "linux")]
fn enable_media(w: &tauri::WebviewWindow) {
    let _ = w.with_webview(|pw| {
        use webkit2gtk::{SettingsExt, WebViewExt};
        if let Some(s) = pw.inner().settings() {
            s.set_enable_media_stream(true);
            s.set_enable_mediasource(true);
        }
    });
}

#[cfg(not(target_os = "linux"))]
fn enable_media(_: &tauri::WebviewWindow) {}

/// Stop what the app runs: a setup step, the bot-model download and the node, each with its
/// process group.
fn stop_everything(s: &S) {
    for slot in [&s.step, &s.background] {
        // Under the slot's lock, which reap() holds to reap the child: it is not reaped yet.
        let mut held = slot.lock().unwrap();
        if let Some(pid) = held.take() {
            stop_group(pid);
        }
    }
    let sup = s.node.lock().unwrap().clone();
    if let Some(sup) = sup {
        sup.stop();
    }
}

/// How long the exiting app waits for what it runs: the node's own grace period and a little more.
const EXIT_WAIT: Duration = Duration::from_secs(20);

/// Stop everything as the app exits. This is the main thread, and Tauri answers calls from other threads
/// (a tray text, a window) only on it: one made meanwhile waits for this function, and stopping can wait
/// for that call (the node's monitor reports the exit). So the stopping runs on its own thread, and the
/// app exits after `wait` whatever happens. Without that, Quit in the Mac's app menu, Cmd+Q and Quit in
/// the Dock hung the app.
fn stop_at_exit(s: &S, wait: Duration) {
    s.quitting.store(true, Ordering::SeqCst);
    let (done, stopped) = mpsc::channel();
    let s = s.clone();
    thread::spawn(move || {
        stop_everything(&s);
        let _ = done.send(());
    });
    let _ = stopped.recv_timeout(wait);
}

fn stop_group(pid: u32) {
    #[cfg(unix)]
    if let Ok(p) = i32::try_from(pid) {
        // SAFETY: the group of a step this app started and has not reaped: the caller holds the
        // slot's lock, and reap() reaps only under it.
        unsafe {
            libc::kill(-p, libc::SIGTERM);
        }
        return;
    }
    node::kill_group(pid);
}

fn pause(app: &AppHandle) {
    let s = shared(app);
    if matches!(*s.phase.lock().unwrap(), Phase::Running { external: true, .. }) {
        return; // a service the app did not start: `brahma stop` controls it
    }
    s.ask_pause();
    let app = app.clone();
    thread::spawn(move || {
        let s = shared(&app);
        stop_everything(&s);
        s.fetching.store(false, Ordering::SeqCst);
        show_app_screen(&app);
        set_phase(&app, Phase::Paused);
    });
}

fn quit(app: &AppHandle) {
    let s = shared(app);
    s.quitting.store(true, Ordering::SeqCst);
    stop_everything(&s);
    app.exit(0);
}

// ---- login item, tray, updates, links -----------------------------------------------------

/// The app makes itself a login item once, at its first successful start; after that the person's
/// choice in the tray stands. A debug build never does: a test run must not start at the next login.
fn first_run_login_item(app: &AppHandle, s: &S) {
    if s.setting("login_item_set", false) || cfg!(debug_assertions) || std::env::var_os("BRAHMA_APP_NO_LOGIN_ITEM").is_some() {
        return;
    }
    if app.autolaunch().enable().is_ok() {
        let _ = s.set("login_item_set", true.into()); // unsaved: the next launch sets it again
    }
    update_tray(app);
}

fn update_tray(app: &AppHandle) {
    let s = shared(app);
    let Some(t) = s.tray.lock().unwrap().clone() else { return };
    let phase = s.phase.lock().unwrap().clone();
    let (text, enabled) = match phase {
        Phase::Running { external: false, .. } | Phase::Starting | Phase::Working { .. } => ("Pause node", true),
        Phase::Running { external: true, .. } => ("Pause node", false),
        Phase::Paused | Phase::Failed { .. } => ("Resume node", true),
        _ => ("Pause node", false),
    };
    let _ = t.pause.set_text(text);
    let _ = t.pause.set_enabled(enabled);
    let _ = t.login.set_checked(app.autolaunch().is_enabled().unwrap_or(false));
}

/// The chat's Brahma Code button, in the node's window only: the same address from anywhere else (a
/// website, another app) goes to handle_links, which opens no terminal.
const CODE_LINK: &str = "mybrahma://code";

/// Brahma Code in a terminal; when none opens, the log that says why.
fn open_code(app: &AppHandle) {
    let s = shared(app);
    let python = s.runtime.as_ref().map(|rt| rt.python.clone());
    let opened = match python {
        Some(python) => code::open(&python, &s.home).map_err(|e| e.to_string()),
        None => Err("this app has no Brahma runtime".into()),
    };
    if let Err(why) = opened {
        s.note(&format!("mybrahma app: Brahma Code did not open: {why}"));
        let _ = app.opener().reveal_item_in_dir(s.home.join("logs").join("node.log"));
    }
}

/// The `brahma` command for Terminal, and what came of it on the window.
#[cfg(target_os = "macos")]
fn set_up_command(app: &AppHandle) {
    let s = shared(app);
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".into());
    let done = match (s.runtime.as_ref(), home::user_home()) {
        (Some(rt), Some(user)) => code::set_up_command(rt, &s.home, &user, &shell).map_err(|e| e.to_string()),
        _ => Err("this app has no Brahma runtime".into()),
    };
    let text = done.unwrap_or_else(|why| format!("The brahma command was not set up: {why}"));
    s.note(&format!("mybrahma app: {text}"));
    show_main(app);
    if app.get_webview_window(NODE).is_some() {
        let app = app.clone();
        thread::spawn(move || say(&app, &text));
    } else {
        *s.notice.lock().unwrap() = Some(text);
        emit_status(app);
    }
}

/// The app's own menu, at the top left of the screen: Brahma Code is in File as well, because macOS
/// hides the menu bar icon behind the notch when the menu bar is full. The tray's handler answers
/// the items of every menu.
#[cfg(target_os = "macos")]
fn build_app_menu(app: &AppHandle) -> tauri::Result<()> {
    let menu = Menu::default(app)?;
    for item in menu.items()? {
        let Some(file) = item.as_submenu().filter(|m| m.text().is_ok_and(|t| t == "File")) else { continue };
        file.prepend_items(&[
            &MenuItem::with_id(app, "code", "Brahma Code", true, Some("Cmd+Shift+B"))?,
            &MenuItem::with_id(app, "command", "Set Up the brahma Command", true, None::<&str>)?,
            &PredefinedMenuItem::separator(app)?,
        ])?;
    }
    app.set_menu(menu)?;
    Ok(())
}

/// An update did not install, after everything was stopped for it (updates.rs): back to how it was.
fn back_from_update(app: &AppHandle, s: &S, before: &Phase) {
    match s.update_failed(before) {
        UpdateFailed::Quitting => {}
        UpdateFailed::Show(p) => set_phase(app, p),
        UpdateFailed::Restart => {
            let app = app.clone();
            thread::spawn(move || advance(&app));
        }
    }
}

/// Stop everything for an update, and stop setup the way Pause does: a step that cannot be stopped
/// midway (copying the included model), or one that finished just then, is not followed by `brahma
/// init` and a node start while the update installs. A failed update's Restart clears it (advance,
/// claim); its Show leaves it, as Paused and Failed have it.
fn stop_for_update(s: &S) {
    s.ask_pause();
    stop_everything(s);
}

/// What the app does after an update failed to install, which stopped everything first.
#[derive(Debug, PartialEq, Eq)]
enum UpdateFailed {
    /// Run setup again, which starts the node (or finds the service's node) as before the update.
    Restart,
    /// Back to this screen: the node was paused or had failed before the update.
    Show(Phase),
    Quitting,
}

impl Shared {
    /// An update failed after `before` was shown: nodes may start again, and how to bring back the
    /// state before it.
    fn update_failed(&self, before: &Phase) -> UpdateFailed {
        self.updating.store(false, Ordering::SeqCst);
        if self.quitting.load(Ordering::SeqCst) {
            UpdateFailed::Quitting
        } else if matches!(before, Phase::Paused | Phase::Failed { .. }) {
            UpdateFailed::Show(before.clone())
        } else {
            UpdateFailed::Restart
        }
    }
}

fn handle_links(app: &AppHandle, urls: Vec<Url>) {
    let s = shared(app);
    for u in urls {
        let Some(link) = links::parse(u.as_str()) else { continue };
        if home::setup(&s.home).activated {
            *s.notice.lock().unwrap() = Some("This computer is already on a Mybrahma account.".into());
        } else {
            *s.link.lock().unwrap() = Some(link);
            *s.notice.lock().unwrap() = None;
        }
        emit_status(app);
        open_link_form(app);
    }
}

/// Show the form a mybrahma:// link fills in: the node's activation page while an unactivated node
/// runs, else the app's own screen. Either way the person presses the button.
fn open_link_form(app: &AppHandle) {
    let s = shared(app);
    let running = matches!(*s.phase.lock().unwrap(), Phase::Running { .. });
    let page = s.link.lock().unwrap().as_ref().filter(|_| running && !home::setup(&s.home).activated).map(links::Link::page);
    match page {
        Some(p) => open_page(app, p),
        None => show_main(app),
    }
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let s = shared(app);
    let open = MenuItem::with_id(app, "open", "Open Mybrahma", true, None::<&str>)?;
    let chat = MenuItem::with_id(app, "page:chat", "Chat", true, None::<&str>)?;
    let network = MenuItem::with_id(app, "page:network", "Network", true, None::<&str>)?;
    let devices = MenuItem::with_id(app, "page:devices", "Devices", true, None::<&str>)?; // on Settings (WP3)
    let code = MenuItem::with_id(app, "code", "Brahma Code", true, None::<&str>)?;
    let settings = MenuItem::with_id(app, "page:settings", "Settings", true, None::<&str>)?;
    let pause_item = MenuItem::with_id(app, "pause", "Pause node", false, None::<&str>)?;
    let login = CheckMenuItem::with_id(app, "login", "Start at login", true, false, None::<&str>)?;
    let sound = CheckMenuItem::with_id(app, "sound", "Play startup sound", true, s.setting("startup_sound", true), None::<&str>)?;
    let update = if updates::enabled(app) {
        Some(MenuItem::with_id(app, "update", "No update available", false, None::<&str>)?)
    } else {
        None
    };
    let logs = MenuItem::with_id(app, "logs", "Show log file", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Mybrahma", true, None::<&str>)?;
    let (sep1, sep2, sep3) = (PredefinedMenuItem::separator(app)?, PredefinedMenuItem::separator(app)?,
                              PredefinedMenuItem::separator(app)?);
    let mut items: Vec<&dyn tauri::menu::IsMenuItem<tauri::Wry>> =
        vec![&open, &sep1, &chat, &code, &network, &devices, &settings, &sep2, &pause_item, &login, &sound];
    if let Some(u) = update.as_ref() {
        items.push(u);
    }
    items.push(&logs);
    items.push(&sep3);
    items.push(&quit_item);
    let menu = Menu::with_items(app, &items)?;
    *s.tray.lock().unwrap() = Some(TrayItems { pause: pause_item, login, update });
    let sound2 = sound.clone();
    let mut tray = TrayIconBuilder::with_id("mybrahma")
        .tooltip("Mybrahma")
        .menu(&menu)
        .show_menu_on_left_click(cfg!(target_os = "macos"))
        .on_menu_event(move |app, e| match e.id().as_ref() {
            "open" => show_main(app),
            "page:chat" => open_page(app, "chat"),
            "page:network" => open_page(app, "network"),
            "page:devices" | "page:settings" => open_page(app, "settings"),
            "code" => open_code(app),
            #[cfg(target_os = "macos")]
            "command" => set_up_command(app),
            "pause" => {
                let paused = matches!(*shared(app).phase.lock().unwrap(), Phase::Paused | Phase::Failed { .. });
                if paused {
                    let app = app.clone();
                    thread::spawn(move || advance(&app));
                } else {
                    pause(app);
                }
            }
            "login" => {
                let al = app.autolaunch();
                let _ = if al.is_enabled().unwrap_or(false) { al.disable() } else { al.enable() };
                let _ = shared(app).set("login_item_set", true.into()); // the person's choice stands
                update_tray(app);
            }
            "sound" => {
                let s = shared(app);
                let on = !s.setting("startup_sound", true);
                let _ = s.set("startup_sound", on.into());
                let _ = sound2.set_checked(on);
            }
            "update" => {
                let app = app.clone();
                thread::spawn(move || updates::install(&app, updates::By::Hand));
            }
            "logs" => {
                let log = shared(app).home.join("logs").join("node.log");
                let _ = app.opener().reveal_item_in_dir(log);
            }
            "quit" => {
                let app = app.clone();
                thread::spawn(move || quit(&app));
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, e| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = e {
                if !cfg!(target_os = "macos") {
                    show_main(tray.app_handle());
                }
            }
        });
    if cfg!(target_os = "macos") {
        // A black template of the mark: macOS tints it for the menu bar's light or dark look.
        tray = tray.icon_templated(tauri::include_image!("icons/tray.png"));
    } else if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    update_tray(app);
    Ok(())
}

/// Pages a window may show. The main window and the notice (computer.rs): the app's own screens only, so a page there always
/// is one of them (local_only). The node's window: the node's dashboard on 127.0.0.1 at its port,
/// and the data: and blob: URLs of its Save links (native/dataplane/src/pages/chat.html). Anything else (documentation, the
/// source link, GitHub) opens in the default browser.
fn navigation_allowed(u: &Url, window: &str, port: Option<u16>) -> bool {
    if window == MAIN || window == computer::NOTICE {
        return app_page(u);
    }
    match u.scheme() {
        // port_or_known_default: Url::port() is None for http on port 80.
        "http" => u.host_str() == Some("127.0.0.1") && port.is_some() && u.port_or_known_default() == port,
        "data" | "blob" => window == NODE,
        _ => false,
    }
}

fn open_outside(app: &AppHandle, u: &Url) {
    if matches!(u.scheme(), "http" | "https" | "mailto") {
        let _ = app.opener().open_url(u.as_str(), None::<&str>);
    }
}

// ---- moving from the old apps ------------------------------------------------------------------

/// Before the first node start of this launch (migrate.rs): quit a running Brahma app, stop nodes the
/// apps left behind, take over the Brahma app's login item, and decide whether to say once that
/// Mybrahma replaces it.
fn move_from_old_apps(app: &AppHandle, s: &S) {
    for line in migrate::stop_leftovers(std::process::id()) {
        s.note(&format!("mybrahma app: {line}"));
    }
    let took = migrate::take_login_item(home::user_dir().as_deref());
    if took {
        s.note("mybrahma app: took over the Brahma app's login item");
        if !cfg!(debug_assertions) && app.autolaunch().enable().is_ok() {
            let _ = s.set("login_item_set", true.into());
        }
    }
    let old_config = app.path().app_config_dir().ok(); // Mybrahma 0.1.0 kept settings.json there
    let settings = s.settings.lock().unwrap().clone();
    let old = old_config.as_ref().and_then(|d| fs::read_to_string(d.join("settings.json")).ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    // 0.1.0's menu choice carries over, and so does its mark that it set the node up on the starter.
    for key in ["startup_sound", STARTER_BY_APP] {
        if settings.get(key).is_none() {
            if let Some(on) = old.as_ref().and_then(|v| v.get(key)).and_then(|b| b.as_bool()) {
                let _ = s.set(key, on.into());
            }
        }
    }
    let used = took || migrate::old_app_used(&settings, old_config.as_deref());
    if used && !s.setting("replaces_brahma_said", false) {
        *s.replaced.lock().unwrap() = Some(migrate::NOTICE.into());
        let _ = s.set("replaces_brahma_said", true.into()); // unsaved: said again next launch
        s.note(&format!("mybrahma app: {}", migrate::NOTICE));
    } else if s.settings.lock().unwrap().get("app").is_none() {
        let v = s.settings.lock().unwrap().clone();
        if let Err(e) = home::write_settings(&s.home, &v) {
            // mark desktop.json as Mybrahma's
            s.note(&format!("mybrahma app: could not write desktop.json: {e}"));
        }
    }
}

// ---- commands from the app's screens ---------------------------------------------------------

#[tauri::command]
fn status(window: WebviewWindow, state: tauri::State<'_, S>) -> Result<Status, String> {
    local_only(&window)?;
    Ok(state.status())
}

#[tauri::command]
fn activate(window: WebviewWindow, app: AppHandle, key: String, name: Option<String>, contribute: bool) -> Result<(), String> {
    local_only(&window)?;
    let key = links::clean_arg(&key).ok_or("That doesn't look like an activation key.")?;
    let mut args = vec!["activate".to_string()];
    if let Some(n) = name.as_deref().and_then(links::clean_name) {
        args.extend(["--name".into(), n]);
    }
    if contribute {
        args.push("--contribute".into());
    }
    args.extend(["--".into(), key]);
    *shared(&app).notice.lock().unwrap() = None;
    activate_or_pair(app, args, "Activating (measuring this computer first)");
    Ok(())
}

/// "Email me a key": one step of `brahma get-key --json`, whose request goes on stdin so that no address or
/// code shows in the process list or the log. An empty `code` asks for one to be emailed. Off the main thread.
#[tauri::command(async)]
fn get_key(window: WebviewWindow, app: AppHandle, email: String, name: String, code: String) -> Result<serde_json::Value, String> {
    local_only(&window)?;
    let s = shared(&app);
    let rt = s.runtime.clone().ok_or("No Brahma runtime in this app")?;
    let mut child = rt
        .command(&s.home, ["get-key", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| runtime::start_error(&e))?;
    let ask = serde_json::json!({"email": email, "name": name, "code": code}).to_string();
    let sent = child.stdin.take().map(|mut i| std::io::Write::write_all(&mut i, ask.as_bytes()));
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    drop(sent); // a child that ended early answers for itself below
    key_answer(&out.stdout)
}

/// What `brahma get-key --json` printed: its last line is the answer, or {"error": why}.
fn key_answer(out: &[u8]) -> Result<serde_json::Value, String> {
    let last = String::from_utf8_lossy(out).trim().lines().last().and_then(|l| serde_json::from_str(l).ok());
    let v: serde_json::Value = last.ok_or("That didn't work. Get your key at mybrahma.com instead.")?;
    match v.get("error").and_then(|e| e.as_str()) {
        Some(e) => Err(e.into()),
        None => Ok(v),
    }
}

#[tauri::command]
fn pair(window: WebviewWindow, app: AppHandle, link: String, name: Option<String>, contribute: bool) -> Result<(), String> {
    local_only(&window)?;
    let link = links::clean_arg(&link).ok_or("That doesn't look like a pairing link.")?;
    let mut args = vec!["pair".to_string()];
    if let Some(n) = name.as_deref().and_then(links::clean_name) {
        args.extend(["--name".into(), n]);
    }
    if contribute {
        args.push("--contribute".into());
    }
    args.extend(["--".into(), link]);
    *shared(&app).notice.lock().unwrap() = None;
    activate_or_pair(app, args, "Pairing (measuring this computer first)");
    Ok(())
}

/// "Find my other computers on this Wi-Fi": set up this computer's node now and activate it from the
/// node's own page, which lists the devices it hears.
#[tauri::command]
fn find_devices(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    local_only(&window)?;
    shared(&app).find.store(true, Ordering::SeqCst);
    thread::spawn(move || advance(&app));
    Ok(())
}

#[tauri::command]
fn retry(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    local_only(&window)?;
    thread::spawn(move || advance(&app));
    Ok(())
}

#[tauri::command]
fn dismiss(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    local_only(&window)?;
    *shared(&app).replaced.lock().unwrap() = None;
    emit_status(&app);
    Ok(())
}

#[tauri::command]
fn show_log(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    local_only(&window)?;
    let log = shared(&app).home.join("logs").join("node.log");
    app.opener().reveal_item_in_dir(log).map_err(|e| e.to_string())
}

/// SIGTERM, SIGINT and SIGHUP (logout, `kill`, Ctrl+C in a terminal) quit the app the way Quit does,
/// so the node stops with it. The handler only sets a flag; a thread watches it.
#[cfg(unix)]
fn quit_on_signals(app: AppHandle) {
    static SIGNALLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn on_signal(_: libc::c_int) {
        SIGNALLED.store(true, Ordering::SeqCst);
    }
    // SAFETY: the handler only stores to an atomic, which is async-signal-safe.
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        unsafe {
            libc::signal(sig, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        }
    }
    thread::spawn(move || loop {
        if SIGNALLED.load(Ordering::SeqCst) {
            quit(&app);
            return;
        }
        thread::sleep(Duration::from_millis(200));
    });
}

pub fn run() {
    let hidden = std::env::args().any(|a| HIDDEN_ARGS.contains(&a.as_str()));
    tauri::Builder::default()
        // First, so a second launch (a mybrahma:// link on Windows and Linux) goes to this one.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| show_main(app)))
        .plugin(tauri_plugin_deep_link::init())
        // Without the plugin's own click script: it cancels a click on a target="_blank" link and asks for
        // the address over IPC, which the node's pages don't have. on_new_window opens those links.
        .plugin(tauri_plugin_opener::Builder::new().open_js_links_on_click(false).build())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_autostart::init(MacosLauncher::LaunchAgent, Some(vec![HIDDEN_ARGS[0]])))
        // Registered always; it checks only when tauri.conf.json has a public key (updates.rs).
        .plugin(tauri_plugin_updater::Builder::new().build())
        .invoke_handler(tauri::generate_handler![status, activate, get_key, pair, find_devices, retry, dismiss, show_log, computer::computer,
                                                 computer::computer_stop, computer::computer_answer])
        .setup(move |app| {
            let handle = app.handle().clone();
            let resource_dir = app.path().resource_dir().ok();
            let home = home::brahma_home();
            let _ = fs::create_dir_all(home.join("logs"));
            let mut rt = runtime::locate(resource_dir.as_deref());
            let mut host_note = None;
            if let (Some(rt), Ok(state)) = (rt.as_mut(), app.path().app_local_data_dir()) {
                host_note = runtime::host_python_as_app(rt, &state);
            }
            let state: S = Arc::new(Shared::new(home, rt));
            if let Some(line) = host_note {
                state.note(&line);
            }
            let back = updates::resume(&state);
            let hidden = hidden || back.hidden;
            state.paused.store(back.paused, Ordering::SeqCst);
            app.manage(state);

            guarded_window(&handle, MAIN, WebviewUrl::App("index.html".into())).visible(!hidden).build()?;
            build_tray(&handle)?;
            #[cfg(target_os = "macos")]
            build_app_menu(&handle)?;
            if !hidden && !back.quiet {
                startup_sound_once(&handle); // with the startup screen
            }

            #[cfg(any(windows, target_os = "linux"))]
            {
                let _ = app.deep_link().register_all();
            }
            let link_app = handle.clone();
            app.deep_link().on_open_url(move |e| handle_links(&link_app, e.urls()));
            if let Ok(Some(urls)) = app.deep_link().get_current() {
                handle_links(&handle, urls);
            }

            #[cfg(unix)]
            quit_on_signals(handle.clone());
            let notice = handle.clone();
            thread::spawn(move || computer::watch(notice));
            let start = handle.clone();
            thread::spawn(move || {
                let s = shared(&start);
                move_from_old_apps(&start, &s);
                emit_status(&start);
                if back.paused {
                    set_phase(&start, Phase::Paused);
                } else {
                    advance(&start);
                }
            });
            let updating = handle.clone();
            thread::spawn(move || updates::watch(&updating));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the Mybrahma app")
        .run(|app, event| match event {
            RunEvent::WindowEvent { label, event: WindowEvent::CloseRequested { api, .. }, .. }
                if label == MAIN || label == NODE =>
            {
                // Closing a window keeps Mybrahma in the tray; Quit stops the node.
                api.prevent_close();
                if let Some(w) = app.get_webview_window(&label) {
                    let _ = w.hide();
                }
            }
            #[cfg(target_os = "macos")]
            RunEvent::Reopen { .. } => show_main(app),
            RunEvent::Exit => {
                if let Some(s) = app.try_state::<S>() {
                    stop_at_exit(s.inner(), EXIT_WAIT);
                }
            }
            _ => {}
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_step_log_never_shows_a_key_or_a_pairing_link() {
        let args: Vec<String> = ["activate", "--name", "mac", "--", "SECRET-KEY"].map(String::from).into();
        assert_eq!(shown_args(&args), "activate --name mac -- …");
        let init: Vec<String> = ["init", "--model", "granite"].map(String::from).into();
        assert_eq!(shown_args(&init), "init --model granite");
    }

    #[test]
    fn the_node_window_stays_on_this_node() {
        let u = |s: &str| Url::parse(s).unwrap();
        let node = |s: &str, port| navigation_allowed(&u(s), NODE, port);
        assert!(node("http://127.0.0.1:8077/chat", Some(8077)));
        assert!(!node(CODE_LINK, Some(8077)), "a button, not a page");
        assert!(links::parse(CODE_LINK).is_none(), "a website's link opens no terminal");
        assert!(!node("http://127.0.0.1:8078/chat", Some(8077)), "another port");
        assert!(!node("http://127.0.0.1:8077/chat", None), "no node yet");
        assert!(node("http://127.0.0.1/chat", Some(80)), "a dashboard on port 80");
        assert!(node("http://127.0.0.1:80/chat", Some(80)));
        assert!(!node("http://127.0.0.1/chat", Some(8077)), "port 80 is not the node's");
        assert!(!node("http://localhost:8077/chat", Some(8077)));
        assert!(!node("http://127.0.0.1.evil.example/chat", Some(8077)));
        assert!(!node("https://github.com/Asyml8-labs/brahma-node", Some(8077)));
        assert!(!node("file:///etc/passwd", Some(8077)));
        assert!(node("data:image/png;base64,iVBORw0KGgo=", Some(8077)), "a Save link");
        assert!(node("blob:http://127.0.0.1:8077/7f0e6c1a-2b4d-4e8f-9a3c-5d6e7f8a9b0c", Some(8077)));
        // The app's screens get IPC: a node page must not load them into its window.
        assert!(!node("tauri://localhost/index.html", Some(8077)));
        assert!(!node("http://tauri.localhost/index.html", Some(8077)));
        assert!(!node("about:blank", Some(8077)));
    }

    #[test]
    fn the_main_window_shows_only_the_app_screens() {
        let u = |s: &str| Url::parse(s).unwrap();
        let main = |s: &str| navigation_allowed(&u(s), MAIN, Some(8077));
        assert!(main("tauri://localhost/index.html"));
        assert!(main("http://tauri.localhost/index.html"));
        assert!(main("https://tauri.localhost/index.html"));
        assert!(!main("http://127.0.0.1:8077/chat"), "the node's pages have a window of their own");
        assert!(!main("about:blank"));
        assert!(!main("data:text/html,<script>alert(1)</script>"));
        assert!(!main("blob:tauri://localhost/7f0e6c1a-2b4d-4e8f-9a3c-5d6e7f8a9b0c"));
        assert!(!main("https://tauri.localhost.evil.example/index.html"));
        assert!(!navigation_allowed(&u("data:text/html,x"), "other", Some(8077)), "an unknown window");
    }

    #[test]
    fn commands_answer_only_the_main_window_on_the_app_screens() {
        let u = |s: &str| Url::parse(s).unwrap();
        assert!(app_screen(MAIN, &u("tauri://localhost/index.html")));
        assert!(app_screen(MAIN, &u("http://tauri.localhost/index.html")));
        assert!(!app_screen(NODE, &u("tauri://localhost/index.html")), "the node's window, whatever its page");
        assert!(!app_screen(NODE, &u("http://tauri.localhost/index.html")));
        assert!(!app_screen(MAIN, &u("http://127.0.0.1:8077/chat")));
        assert!(!app_screen(MAIN, &u("about:blank")));
        assert!(!app_screen(MAIN, &u("ftp://tauri.localhost/index.html")));
    }

    #[test]
    fn the_bot_model_replaces_only_the_starter_the_app_set_up() {
        let home = std::env::temp_dir().join(format!("mybrahma-bot-guard-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(&home).unwrap();
        let on = |dir: &str| {
            let d = home.join("models").join(dir);
            fs::write(home.join("config.json"), serde_json::json!({"model_dir": d}).to_string()).unwrap();
        };
        on(models::STARTER.dir);
        assert!(bot_may_replace(true, &home));
        assert!(!bot_may_replace(false, &home), "set up by install.sh or the CLI: its model stays");
        on("gpt-oss-120b");
        assert!(!bot_may_replace(true, &home), "the user picked another model");
        let _ = fs::remove_dir_all(&home);
    }

    fn temp_home(name: &str) -> PathBuf {
        let home = std::env::temp_dir().join(format!("mybrahma-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(&home).unwrap();
        home
    }

    #[test]
    fn setup_goes_no_further_once_pause_or_quit_is_asked() {
        let home = temp_home("go-on");
        let s = Shared::new(home.clone(), None);
        assert_eq!(s.go_on(), Ok(()));
        s.paused.store(true, Ordering::SeqCst); // Pause during the included model's copy
        assert_eq!(s.go_on(), Err(STOPPED.to_string()), "no `brahma init` after a Pause");
        s.paused.store(false, Ordering::SeqCst);
        s.quitting.store(true, Ordering::SeqCst);
        assert_eq!(s.go_on(), Err(STOPPED.to_string()));
        let _ = fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn a_step_that_succeeded_is_done_even_when_pause_came_as_it_finished() {
        use std::os::unix::process::ExitStatusExt;
        let (ok, failed, killed) = (ExitStatus::from_raw(0), ExitStatus::from_raw(1 << 8), ExitStatus::from_raw(libc::SIGTERM));
        // `brahma init` succeeded, then Pause: it counts, so the starter mark is recorded.
        assert_eq!(step_outcome(Ok(ok), true, "", ""), Ok(()));
        assert_eq!(step_outcome(Ok(ok), false, "", ""), Ok(()));
        assert_eq!(step_outcome(Ok(killed), true, "", ""), Err(STOPPED.to_string()), "Pause ended it");
        assert_eq!(step_outcome(Ok(failed), true, "boom", ""), Err(STOPPED.to_string()));
        assert_eq!(step_outcome(Err("wait failed".into()), true, "", ""), Err(STOPPED.to_string()));
        assert_eq!(step_outcome(Err("wait failed".into()), false, "", ""), Err("wait failed".to_string()));
        assert_eq!(step_outcome(Ok(failed), false, "That key was already used.", "x"), Err("That key was already used.".to_string()));
        assert_eq!(step_outcome(Ok(failed), false, "", "last out"), Err("last out".to_string()));
        assert!(step_outcome(Ok(failed), false, "", "").unwrap_err().starts_with("brahma exited with"));
    }

    #[test]
    fn a_resume_while_paused_setup_unwinds_runs_setup_again() {
        let home = temp_home("resume-busy");
        let s = Shared::new(home.clone(), None);
        assert!(s.claim(), "advance runs a setup step");
        s.ask_pause(); // pause() signals the step and shows Paused while advance still unwinds
        assert!(!s.claim(), "Resume finds advance busy");
        assert!(s.release(), "the old advance runs again instead of settling on Paused");
        assert!(s.claim());
        assert!(!s.paused.load(Ordering::SeqCst), "the new run clears the Pause");
        // Pause, Resume, Pause again: the second Pause stands.
        s.ask_pause();
        assert!(!s.claim());
        s.ask_pause();
        assert!(!s.release());
        // No request meanwhile: nothing more to do.
        assert!(s.claim());
        assert!(!s.release());
        // Quitting: no new run.
        assert!(s.claim());
        assert!(!s.claim());
        s.quitting.store(true, Ordering::SeqCst);
        assert!(!s.release());
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn a_setting_that_could_not_be_saved_is_reported_and_holds_for_this_launch() {
        let dir = temp_home("settings-fail");
        let home = dir.join("not-a-dir");
        fs::write(&home, "x").unwrap();
        let s = Shared::new(home, None);
        assert!(s.set(STARTER_BY_APP, true.into()).is_err());
        assert!(s.setting(STARTER_BY_APP, false));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unactivated_computer_starts_its_node_to_be_found() {
        let at = |activated, configured| home::Setup { activated, configured, ..Default::default() };
        assert!(stops_at_activation(&at(false, false), false), "a new computer asks before the model download");
        assert!(!stops_at_activation(&at(false, false), true), "asked to look for the other computers");
        assert!(!stops_at_activation(&at(false, true), false), "it has a model: its node searches the Wi-Fi");
        assert!(!stops_at_activation(&at(true, false), false));
    }

    #[test]
    fn a_filled_in_activation_page_opens_with_the_one_time_link() {
        let l = Url::parse("http://127.0.0.1:8077/auth/local?code=1.a.b&next=/chat").unwrap();
        let q: Vec<(String, String)> = leading_to(l, "activate?token=mybrahma%3A%2F%2Fpair%3Ftoken%3Dx")
            .query_pairs().map(|(k, v)| (k.into(), v.into())).collect();
        assert_eq!(q, [("code".into(), "1.a.b".into()),
                       ("next".into(), "/activate?token=mybrahma%3A%2F%2Fpair%3Ftoken%3Dx".to_string())]);
    }

    #[test]
    fn a_key_request_says_what_went_wrong() {
        assert_eq!(key_answer(b"a warning\n{\"key\": \"sending\"}\n").unwrap()["key"], "sending");
        assert_eq!(key_answer(b"{\"error\": \"Enter your name.\"}\n"), Err("Enter your name.".into()));
        assert!(key_answer(b"").unwrap_err().contains("mybrahma.com"), "a command that crashed");
    }

    #[test]
    fn a_paused_activation_stays_paused() {
        assert_eq!(after_activation_error(STOPPED, false), Some(Phase::Paused), "Resume can start it again");
        assert_eq!(after_activation_error(STOPPED, true), None, "quitting: nothing to show");
        assert_eq!(after_activation_error("That key was already used.", false), Some(Phase::NeedsActivation));
    }

    #[test]
    fn a_failed_bot_model_check_is_made_again_later() {
        let home = temp_home("bot-claim");
        let d = home.join("models").join(models::STARTER.dir);
        fs::write(home.join("config.json"), serde_json::json!({"model_dir": d}).to_string()).unwrap();
        let rt = runtime::Runtime { program: "python3".into(), python: "python3".into(), prefix: vec![], dir: None,
                                    bundled: false };
        let s = Shared::new(home.clone(), Some(rt));
        s.set(STARTER_BY_APP, true.into()).unwrap();
        assert!(claim_bot_fetch(&s, 128.0, 5.0).is_none(), "too little disk now");
        assert!(!s.fetching.load(Ordering::SeqCst), "the low-disk check must not hold the guard");
        assert!(claim_bot_fetch(&s, 128.0, 500.0).is_some(), "room on disk later: fetch");
        assert!(s.fetching.load(Ordering::SeqCst));
        assert!(claim_bot_fetch(&s, 128.0, 500.0).is_none(), "one fetch at a time");
        let none = Shared::new(home.clone(), None);
        assert!(claim_bot_fetch(&none, 128.0, 500.0).is_none());
        assert!(!none.fetching.load(Ordering::SeqCst), "no runtime: the guard stays free");
        let _ = fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn pause_signals_a_step_only_before_it_is_reaped() {
        use std::os::unix::process::CommandExt;
        let slot = Arc::new(Mutex::new(None));
        let mut child = Command::new("true").process_group(0).spawn().unwrap();
        let pid = child.id();
        *slot.lock().unwrap() = Some(pid);
        // stop_everything takes the slot and signals under its lock; the step exited meanwhile.
        let mut held = slot.lock().unwrap();
        assert_eq!(held.take(), Some(pid));
        thread::sleep(Duration::from_millis(300));
        let slot2 = slot.clone();
        let waiter = thread::spawn(move || reap(&slot2, &mut child));
        thread::sleep(Duration::from_millis(300));
        // SAFETY: kill(pid, 0) only probes.
        let unreaped = unsafe { libc::kill(pid as i32, 0) } == 0;
        drop(held);
        let (st, taken) = waiter.join().unwrap();
        assert!(unreaped, "the step was reaped while Pause held its pid: the pid could be another process's");
        assert!(st.unwrap().success());
        assert!(taken, "Pause took it");
        // Not taken: the slot is cleared as the step is reaped.
        let mut child = Command::new("true").process_group(0).spawn().unwrap();
        *slot.lock().unwrap() = Some(child.id());
        assert!(!reap(&slot, &mut child).1);
        assert!(slot.lock().unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn a_pause_between_the_spawn_and_its_tracking_stops_the_background_command() {
        use std::os::unix::process::CommandExt;
        let home = temp_home("bg-window");
        let s = Shared::new(home.clone(), None);
        let child = Command::new("sleep").arg("5").process_group(0).spawn().unwrap();
        s.ask_pause(); // stop_everything runs now and finds nothing in s.background yet
        let t0 = Instant::now();
        assert_eq!(finish_background(&s, child), Err(STOPPED.to_string()));
        assert!(t0.elapsed() < Duration::from_secs(3), "the download ran on after Pause");
        assert!(s.background.lock().unwrap().is_none());
        let _ = fs::remove_dir_all(&home);
    }

    /// A runtime whose `brahma models add` makes the bot model's folder and whose `brahma models use`
    /// records the model it was asked for in `switched`.
    #[cfg(unix)]
    fn fake_brahma() -> runtime::Runtime {
        let script = format!("case \"$1 $2\" in \
            'models add') mkdir -p models/{d} && echo '{{}}' > models/{d}/arch.json ;; \
            'models use') echo \"$3\" > switched ;; esac", d = models::BOT.dir);
        runtime::Runtime { program: "sh".into(), python: "sh".into(),
                           prefix: vec!["-c".into(), script.into(), "brahma".into()], dir: None, bundled: false }
    }

    #[cfg(unix)]
    #[test]
    fn the_bot_model_waits_for_the_next_start_and_never_replaces_the_users_pick() {
        let home = temp_home("bot-pause");
        fs::create_dir_all(home.join("logs")).unwrap();
        let d = home.join("models").join(models::STARTER.dir);
        fs::write(home.join("config.json"), serde_json::json!({"model_dir": d}).to_string()).unwrap();
        let rt = fake_brahma();
        let s = Shared::new(home.clone(), Some(rt.clone()));
        s.set(STARTER_BY_APP, true.into()).unwrap();
        assert!(!bot_pending(&s), "nothing downloaded yet");
        assert_eq!(get_bot_model(&s, &rt), Ok(()));
        assert!(models::installed(&home, &models::BOT));
        assert!(!home.join("switched").exists(), "the node restarted under the user's chat");
        assert!(bot_pending(&s), "the next node start switches");
        assert!(claim_bot_fetch(&s, 128.0, 500.0).is_none(), "nothing more to download");
        // The user picked another model meanwhile: theirs stays.
        fs::write(home.join("config.json"), serde_json::json!({"model_dir": home.join("models").join("other")}).to_string())
            .unwrap();
        assert!(!bot_pending(&s));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn the_download_rate_is_a_recent_one() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        // 10 MB/s for a minute, then a stall: the rate falls to 0 within the window
        let mut seen: std::collections::VecDeque<_> = [(t0, 0u64)].into();
        let mut r = 0.0;
        for i in 1..=60 {
            seen.push_back((at(i), i * 10_000_000));
            r = rate(&mut seen);
        }
        assert!((r - 1e7).abs() < 1e5, "{r}");
        assert!(seen.len() <= 22);
        for i in 61..=85 {
            seen.push_back((at(i), 600_000_000));
            r = rate(&mut seen);
        }
        assert_eq!(r, 0.0);
        let p = Progress { label: String::new(), bytes: 899, total: 900, rate: 1.0 };
        assert_eq!(percent(&p), 99.0);
    }

    #[test]
    fn a_failed_update_brings_the_node_back() {
        let home = temp_home("update");
        let s = Shared::new(home.clone(), None);
        s.updating.store(true, Ordering::SeqCst);
        assert_eq!(s.update_failed(&Phase::Running { port: 8077, external: false }), UpdateFailed::Restart,
                   "the node runs again");
        assert!(!s.updating.load(Ordering::SeqCst), "a node may start");
        assert_eq!(s.update_failed(&Phase::Starting), UpdateFailed::Restart);
        assert_eq!(s.update_failed(&Phase::Paused), UpdateFailed::Show(Phase::Paused), "a paused node stays paused");
        let failed = Phase::Failed { message: "x".into(), log: String::new() };
        assert_eq!(s.update_failed(&failed), UpdateFailed::Show(failed.clone()));
        s.quitting.store(true, Ordering::SeqCst);
        assert_eq!(s.update_failed(&Phase::Starting), UpdateFailed::Quitting);
        let _ = fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn an_update_stops_setup_too_and_a_failed_one_starts_it_again() {
        use std::os::unix::process::CommandExt;
        let home = temp_home("update-stop");
        let s: S = Arc::new(Shared::new(home.clone(), None));
        assert!(s.claim(), "advance runs the starter's download");
        let mut child = Command::new("sleep").arg("5").process_group(0).spawn().unwrap();
        track(&s, &s.step, &child);
        stop_for_update(&s);
        assert!(reap(&s.step, &mut child).1, "the download was stopped");
        assert_eq!(s.go_on(), Err(STOPPED.to_string()),
                   "no `brahma init` or node start after a step that cannot be stopped (the included model's copy)");
        assert!(!s.release());
        // The update failed: Restart runs advance, whose claim clears the stop, and setup goes on
        // where it was (the download starts again).
        assert_eq!(s.update_failed(&Phase::Working { step: "Downloading".into() }), UpdateFailed::Restart);
        assert!(s.claim());
        assert_eq!(s.go_on(), Ok(()));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn a_configured_model_that_is_not_there_is_not_replaced_by_the_starter() {
        let home = temp_home("model-missing");
        let check = || starter_may_be_set_up(&home::setup(&home));
        assert_eq!(check(), Ok(()), "no config.json: a first launch");
        fs::write(home.join("config.json"), r#"{"usage_stats": false}"#).unwrap();
        assert_eq!(check(), Ok(()), "`brahma telemetry off` before any init: no model yet");
        let cfg = |d: &std::path::Path| {
            fs::write(home.join("config.json"), serde_json::json!({"model_dir": d}).to_string()).unwrap();
        };
        cfg(&home.join("models").join(models::STARTER.dir));
        assert_eq!(check(), Ok(()), "the starter's folder is gone: it is set up again");
        let external = home.join("unplugged").join("models").join("gpt-oss-120b");
        cfg(&external);
        let e = check().unwrap_err();
        assert!(e.contains("gpt-oss-120b") && e.contains("not there"), "{e}");
        fs::create_dir_all(&external).unwrap();
        assert_eq!(check(), Ok(()), "the drive is back: configured");
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn a_node_page_opens_only_while_that_node_still_shows() {
        let home = temp_home("node-shows");
        let s = Shared::new(home.clone(), None);
        *s.phase.lock().unwrap() = Phase::Running { port: 8077, external: false };
        let gen = s.watch.fetch_add(1, Ordering::SeqCst) + 1;
        assert!(node_shows(&s, gen, 8077));
        assert!(!node_shows(&s, gen, 8078), "another port");
        s.ask_pause(); // Pause while `brahma open --print` runs, before Paused shows
        assert!(!node_shows(&s, gen, 8077), "no node window over Paused");
        assert!(s.claim()); // Resume
        let _ = s.release();
        *s.phase.lock().unwrap() = Phase::Starting; // the node exited and restarts
        assert!(!node_shows(&s, gen, 8077));
        *s.phase.lock().unwrap() = Phase::Running { port: 8077, external: false };
        s.watch.fetch_add(1, Ordering::SeqCst); // its new node_up opens its own link
        assert!(!node_shows(&s, gen, 8077), "an older link");
        s.quitting.store(true, Ordering::SeqCst);
        assert!(!node_shows(&s, gen + 1, 8077));
        let _ = fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn a_pause_after_setups_last_check_starts_no_node() {
        let home = temp_home("pause-start");
        let s: S = Arc::new(Shared::new(home.clone(), None));
        let pid_file = home.join("node.pid");
        let new = || {
            let pid_file = pid_file.clone();
            node::Supervisor::new(Box::new(move || {
                                      let mut c = Command::new("sh");
                                      c.args(["-c", "echo $$ > \"$0\"; exec sleep 30"]).arg(&pid_file);
                                      c
                                  }),
                                  Box::new(|_| {}), None)
        };
        // advance_inner's last go_on passed, then Pause: stop_everything found no supervisor yet.
        s.ask_pause();
        stop_everything(&s);
        let mut shown = false;
        assert_eq!(start_unless_stopped(&s, new, || shown = true), Err(STOPPED.to_string()));
        assert!(s.node.lock().unwrap().is_none() && !shown, "the node started after Pause");
        // Resume: it starts; a Pause then finds it under the same lock and stops it.
        assert!(s.claim());
        let _ = s.release();
        assert_eq!(start_unless_stopped(&s, new, || shown = true), Ok(()));
        assert!(shown && s.node.lock().unwrap().is_some());
        s.ask_pause();
        let t0 = Instant::now();
        stop_everything(&s);
        assert!(t0.elapsed() < Duration::from_secs(10), "the node did not stop");
        // stop() waited for the monitor to end: a node it started is gone (none, if it stopped first).
        if let Some(pid) = fs::read_to_string(&pid_file).ok().and_then(|p| p.trim().parse::<i32>().ok()) {
            // SAFETY: kill(pid, 0) only probes.
            assert_ne!(unsafe { libc::kill(pid, 0) }, 0, "the node runs on after Pause");
        }
        let _ = fs::remove_dir_all(&home);
    }

    /// The monitor's report of the node's exit waits for the main thread, which is in stop_at_exit.
    #[cfg(unix)]
    #[test]
    fn the_app_exits_while_a_report_waits_for_its_main_thread() {
        let home = temp_home("exit-deadlock");
        let s: S = Arc::new(Shared::new(home.clone(), None));
        let pid_file = home.join("node.pid");
        let (answer, main_thread) = mpsc::channel::<()>();
        let main_thread = Mutex::new(main_thread);
        let p2 = pid_file.clone();
        let new = || {
            node::Supervisor::new(Box::new(move || {
                                      let mut c = Command::new("sh");
                                      c.args(["-c", "echo $$ > \"$0\"; exec sleep 30"]).arg(&p2);
                                      c
                                  }),
                                  Box::new(move |e| {
                                      if matches!(e, node::Event::Exited { .. }) {
                                          let _ = main_thread.lock().unwrap().recv();
                                      }
                                  }), None)
        };
        assert_eq!(start_unless_stopped(&s, new, || ()), Ok(()));
        let t0 = Instant::now();
        let pid = loop {
            if let Some(pid) = fs::read_to_string(&pid_file).ok().and_then(|p| p.trim().parse::<i32>().ok()) {
                break pid;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "the node did not start");
            thread::sleep(Duration::from_millis(20));
        };
        let t0 = Instant::now();
        stop_at_exit(&s, Duration::from_secs(4));
        assert!(t0.elapsed() < Duration::from_secs(8), "the app hung on quit");
        // SAFETY: kill(pid, 0) only probes.
        assert_ne!(unsafe { libc::kill(pid, 0) }, 0, "the node runs on after the app quit");
        drop(answer);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn an_up_delivered_after_pause_is_ignored() {
        let home = temp_home("late-up");
        let s = Shared::new(home.clone(), None);
        assert!(up_counts(&s));
        s.ask_pause(); // Pause stops the node; its last Up arrives after Paused shows
        assert!(!up_counts(&s), "a late Up would show Running over Paused");
        assert!(s.claim()); // Resume: the new node's Up counts
        let _ = s.release();
        assert!(up_counts(&s));
        s.quitting.store(true, Ordering::SeqCst);
        assert!(!up_counts(&s));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn both_old_login_item_arguments_start_hidden() {
        assert!(HIDDEN_ARGS.contains(&"--hidden"), "the Brahma app's and this app's");
        assert!(HIDDEN_ARGS.contains(&"--background"), "Mybrahma 0.1.0's LaunchAgent");
    }
}
