// SPDX-License-Identifier: AGPL-3.0-only
//! The app's updates (docs/releases.md, "Automatic updates"). Twice a day the app asks its feed for a
//! newer version, which the tray offers. Unless Settings > Updates is off (config.json `auto_update`,
//! the setting brahma/updater.py follows too), it also installs that version by itself, once nobody
//! uses Mybrahma: it downloads while the node still runs, looks again, stops the node, replaces the
//! app and starts again as it was, with its window open or not, and its node paused or not.
//!
//! brahma/updater.py updates nodes installed from a git checkout. The runtime inside this app is no
//! checkout, so there it does nothing, and the two never act on the same node.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use serde_json::json;
use tauri::{AppHandle, Manager};
use tauri_plugin_updater::{Error, Update, UpdaterExt};

use crate::{home, migrate, node, Phase, Shared, S};

/// Twice a day. Each app adds up to SPREAD, so they don't all ask at once.
const EVERY: Duration = Duration::from_secs(12 * 3600);
const SPREAD: Duration = Duration::from_secs(1800);
/// A check or a download that failed (no internet) is tried again after this.
const RETRY: Duration = Duration::from_secs(900);
const TICK: Duration = Duration::from_secs(30);
/// Nobody used the node for this long: the same as brahma/updater.py IDLE_S.
const IDLE: Duration = Duration::from_secs(300);
/// With Mybrahma's window in front, someone may be reading.
const IDLE_IN_FRONT: Duration = Duration::from_secs(1800);
/// A setting: the version this app last tried to install by itself. It tries each one once, so one that
/// doesn't install, or doesn't stay, is left to the tray.
const TRIED: &str = "update_tried";
/// A setting: how Mybrahma was when it stopped for an update, for the next launch (Resume).
const RESUME: &str = "after_update";

/// What the app knows of a newer version.
#[derive(Default)]
pub struct State {
    found: Mutex<Option<Update>>,
    /// The version whose package is in `package()`.
    ready: Mutex<Option<String>>,
    /// An update downloads or installs: a second one is ignored.
    running: AtomicBool,
    /// This launch follows an automatic update: its windows don't take the keyboard from another app.
    pub quiet: AtomicBool,
}

/// How to come back after an update that Mybrahma installed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Resume {
    pub hidden: bool,
    pub paused: bool,
    /// It came by itself: nobody asked, so nothing plays or comes to the front.
    pub quiet: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    Itself,
    Hand,
}

/// Whether this build has the public key its updates must be signed with (tauri.conf.json).
pub fn enabled(app: &AppHandle) -> bool {
    let key = app.config().plugins.0.get("updater").and_then(|u| u.get("pubkey")).and_then(|k| k.as_str());
    key.is_some_and(|k| !k.trim().is_empty())
}

/// What the node's Settings page says about updates (BRAHMA_APP_UPDATES, brahma/updateweb.py).
pub fn said_to_node(app: &AppHandle) -> Option<&'static str> {
    enabled(app).then(|| if replaces_itself() { "self" } else { "offers" })
}

/// Whether this copy can be replaced without a password: a Mac app in a folder this user may change
/// (not one run from its disk image, or from the random folder macOS runs a quarantined app in), an
/// AppImage this user may change, or the Windows app, which is installed per user. A Linux package
/// belongs to the system.
fn replaces_itself() -> bool {
    use tauri::utils::{config::BundleType, platform::bundle_type};
    if cfg!(target_os = "macos") {
        return std::env::current_exe().ok().and_then(|e| mac_bundle(&e)).is_some_and(|b| replaceable(&b));
    }
    if cfg!(windows) {
        return matches!(bundle_type(), Some(BundleType::Nsis));
    }
    matches!(bundle_type(), Some(BundleType::AppImage))
        && std::env::var_os("APPIMAGE").is_some_and(|f| replaceable(Path::new(&f)))
}

/// `X.app` of `X.app/Contents/MacOS/x`, unless it is on a disk image or translocated.
fn mac_bundle(exe: &Path) -> Option<PathBuf> {
    let app = exe.ancestors().nth(3).filter(|a| a.extension().is_some_and(|e| e == "app"))?;
    let moved = app.starts_with("/Volumes") || app.components().any(|c| c.as_os_str() == "AppTranslocation");
    (!moved).then(|| app.to_path_buf())
}

/// This user may change `path` and the folder it is in.
fn replaceable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let may = |p: &Path| {
            // SAFETY: access() reads the NUL-terminated path, which outlives the call.
            std::ffi::CString::new(p.as_os_str().as_bytes()).is_ok_and(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) } == 0)
        };
        may(path) && path.parent().is_some_and(may)
    }
    #[cfg(not(unix))]
    {
        path.exists()
    }
}

/// Settings > Updates, read each time: the page and `config.json` may change it while the app runs.
fn by_itself(home: &Path) -> bool {
    let text = fs::read_to_string(home.join("config.json")).unwrap_or_default();
    let cfg: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    cfg.get("auto_update").and_then(|v| v.as_bool()).unwrap_or(true)
}

/// Checks and installs until the app quits. Its own thread.
pub fn watch(app: &AppHandle) {
    let _ = fs::remove_file(package(&crate::shared(app).home)); // of a launch that ended before it installed
    if !enabled(app) {
        return;
    }
    let mut check_at = SystemTime::now();
    let mut install_at = check_at;
    loop {
        thread::sleep(TICK);
        let s = crate::shared(app);
        if s.quitting.load(Ordering::SeqCst) {
            return;
        }
        let now = SystemTime::now(); // the wall clock: a night's sleep counts
        if due(now, check_at) {
            check_at = now + if check(app, &s) { EVERY + spread(now) } else { RETRY };
        }
        if due(now, install_at) && wanted(&s) && replaces_itself() && unused(app, &s) {
            install(app, By::Itself);
            install_at = now + RETRY; // still here: it failed, or someone came back
        }
    }
}

/// `at` has come, or lies further ahead than any wait: the clock was set back.
fn due(now: SystemTime, at: SystemTime) -> bool {
    at <= now || at > now + EVERY + SPREAD
}

/// Up to SPREAD, by the odd nanoseconds of the clock.
fn spread(now: SystemTime) -> Duration {
    let ns = now.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    SPREAD.mul_f64(f64::from(ns / 1000 % 1000) / 1000.0)
}

/// Asks the feed, and offers a newer version in the tray. False: no answer.
fn check(app: &AppHandle, s: &Shared) -> bool {
    let Ok(updater) = app.updater() else { return false };
    match tauri::async_runtime::block_on(updater.check()) {
        Ok(Some(update)) => {
            let known = s.updates.found.lock().unwrap().as_ref().is_some_and(|u| u.version == update.version);
            if !known {
                s.note(&format!("mybrahma app: version {} is available", update.version));
                offer(s, &format!("Install Mybrahma {}", update.version));
            }
            *s.updates.found.lock().unwrap() = Some(update);
            true
        }
        Ok(None) => true,
        Err(e) => {
            s.note(&format!("mybrahma app: could not look for a new version: {e}"));
            false
        }
    }
}

/// The tray's update item says `text` and can be clicked.
fn offer(s: &Shared, text: &str) {
    if let Some(item) = s.tray.lock().unwrap().as_ref().and_then(|t| t.update.clone()) {
        let _ = item.set_text(text);
        let _ = item.set_enabled(true);
    }
}

/// A version was found that the app may install by itself and has not tried yet.
fn wanted(s: &Shared) -> bool {
    let Some(version) = s.updates.found.lock().unwrap().as_ref().map(|u| u.version.clone()) else { return false };
    let tried = s.settings.lock().unwrap().get(TRIED).and_then(|v| v.as_str()).is_some_and(|v| v == version);
    !tried && by_itself(&s.home)
}

/// Nobody uses Mybrahma, and nothing it does would be cut short.
fn unused(app: &AppHandle, s: &Shared) -> bool {
    let held = |slot: &Mutex<Option<u32>>| slot.lock().unwrap().is_some();
    if s.busy.lock().unwrap().running || s.fetching.load(Ordering::SeqCst) || held(&s.step) || held(&s.background) {
        return false; // setup, or the download of the stronger model
    }
    let quiet_for = if in_front(app) { IDLE_IN_FRONT } else { IDLE };
    let phase = s.phase.lock().unwrap().clone();
    let idle = match phase {
        Phase::Checking | Phase::Working { .. } | Phase::Starting => return false,
        Phase::Running { port, .. } => match node::idle(&home::launch_record(&s.home, port), port) {
            Some(idle) => idle,
            None => return false, // it runs something, or gave no answer
        },
        Phase::NoRuntime | Phase::NeedsActivation | Phase::Paused | Phase::Failed { .. } => Duration::MAX,
    };
    idle.min(s.since.lock().unwrap().elapsed()) >= quiet_for && !migrate::processes().iter().any(|(_, c)| holds_the_app(c))
}

fn in_front(app: &AppHandle) -> bool {
    app.webview_windows().values().any(|w| w.is_visible().unwrap_or(true) && w.is_focused().unwrap_or(true))
}

/// A command line of someone's own work that runs from this app's files, beside its node: Brahma Code,
/// or a `mybrahma` command such as a model's download. Windows can't replace a program that runs, so
/// there the server another app talks to (`mcp serve`) counts too.
fn holds_the_app(cmd: &str) -> bool {
    let words: Vec<&str> = cmd.split_whitespace().map(|w| w.trim_matches('"')).collect();
    let after = |name: &str| {
        let at = words.iter().position(|w| w.rsplit(['/', '\\']).next().is_some_and(|b| b.trim_end_matches(".exe") == name))?;
        words.get(at + 1).copied()
    };
    match after("brahma-expertd") {
        Some("code" | "review") => return true,
        Some("mcp") => return cfg!(windows),
        _ => {}
    }
    migrate::from_app_runtime(cmd) && after("brahma.cli").is_some_and(|c| !matches!(c, "run" | "open" | "mcp"))
}

fn package(home: &Path) -> PathBuf {
    home.join("run").join("update.package")
}

/// Install the version the last check found: `By::Itself` only while nobody uses Mybrahma, `By::Hand`
/// at once. Returns when it did not; an update that installs ends this process. Not on the main thread.
pub fn install(app: &AppHandle, by: By) {
    let s = crate::shared(app);
    if s.updates.running.swap(true, Ordering::SeqCst) {
        return;
    }
    if by == By::Hand {
        check(app, &s); // the newest, if it changed since; without an answer, the one found before
    }
    let found = s.updates.found.lock().unwrap().clone();
    if let Some(update) = found {
        if let Err(why) = install_found(app, &s, &update, by) {
            s.note(&format!("mybrahma app: version {} did not install: {why}", update.version));
            offer(&s, &format!("Install Mybrahma {} (the last try failed)", update.version));
        }
    }
    s.updates.running.store(false, Ordering::SeqCst);
}

/// Err: why not. Ok: someone came back to Mybrahma, so the package waits, or Mybrahma quits.
fn install_found(app: &AppHandle, s: &S, update: &Update, by: By) -> Result<(), String> {
    let file = package(&s.home);
    if s.updates.ready.lock().unwrap().as_ref() != Some(&update.version) {
        *s.updates.ready.lock().unwrap() = None;
        let bytes = download(app, update, by).map_err(|e| {
            if wrong_signature(&e) {
                let _ = s.set(TRIED, update.version.as_str().into()); // it would only be the same again
            }
            e.to_string()
        })?;
        fs::create_dir_all(s.home.join("run")).and_then(|()| fs::write(&file, bytes)).map_err(|e| e.to_string())?;
        *s.updates.ready.lock().unwrap() = Some(update.version.clone());
    }
    let hidden = !crate::window_visible(app);
    let before = s.phase.lock().unwrap().clone();
    if by == By::Itself {
        if !by_itself(&s.home) || !unused(app, s) {
            return Ok(());
        }
        s.set(TRIED, update.version.as_str().into()).map_err(|e| e.to_string())?; // else it could try for ever
    }
    if s.quitting.load(Ordering::SeqCst) {
        return Ok(());
    }
    let resume = Resume { hidden, paused: before == Phase::Paused, quiet: by == By::Itself };
    let _ = s.set(RESUME, json!({"hidden": resume.hidden, "paused": resume.paused, "quiet": resume.quiet}));
    s.note(&format!("mybrahma app: installing version {}", update.version));
    s.updating.store(true, Ordering::SeqCst);
    crate::stop_for_update(s);
    crate::set_phase(app, Phase::Working { step: format!("Installing Mybrahma {}…", update.version) });
    // The plugin checks the package's signature against the public key in tauri.conf.json, and refuses one
    // that does not match. On Windows it starts the installer, which starts the app, and ends this process.
    let done = fs::read(&file).map_err(|e| e.to_string()).and_then(|b| update.install(b).map_err(|e| e.to_string()));
    *s.updates.ready.lock().unwrap() = None;
    let _ = fs::remove_file(&file);
    if done.is_ok() {
        app.restart();
    }
    let _ = s.set(RESUME, serde_json::Value::Null);
    crate::back_from_update(app, s, &before);
    done
}

/// The package, its signature checked. One that was asked for shows how far it is.
fn download(app: &AppHandle, update: &Update, by: By) -> Result<Vec<u8>, Error> {
    let label = format!("Getting Mybrahma {}", update.version);
    let (mut got, mut shown) = (0u64, Instant::now());
    let on_chunk = |n: usize, total: Option<u64>| {
        got += n as u64;
        if let (By::Hand, Some(total), true) = (by, total, shown.elapsed() >= Duration::from_secs(1)) {
            shown = Instant::now();
            crate::show_progress(app, Some(crate::Progress { label: label.clone(), bytes: got, total, rate: 0.0 }));
        }
    };
    let r = tauri::async_runtime::block_on(update.download(on_chunk, || {}));
    if by == By::Hand {
        crate::show_progress(app, None);
    }
    r
}

/// The package arrived, and is not the one that was signed.
fn wrong_signature(e: &Error) -> bool {
    matches!(e, Error::Minisign(_) | Error::Base64(_) | Error::SignatureUtf8(_))
}

/// How to come back, when this launch follows an update; said once.
pub fn resume(s: &Shared) -> Resume {
    let was = s.settings.lock().unwrap().get(RESUME).cloned().unwrap_or_default();
    if !was.is_object() {
        return Resume::default();
    }
    let _ = s.set(RESUME, serde_json::Value::Null);
    let is = |k: &str| was[k] == true;
    let r = Resume { hidden: is("hidden"), paused: is("paused"), quiet: is("quiet") };
    s.note(&format!("mybrahma app: started after an update, now version {}", env!("CARGO_PKG_VERSION")));
    s.updates.quiet.store(r.quiet, Ordering::SeqCst);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mybrahma-updates-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn it_updates_by_itself_unless_the_setting_is_off() {
        let home = temp("setting");
        assert!(by_itself(&home), "no config yet");
        for (text, on) in [(r#"{"auto_update": false}"#, false), (r#"{"auto_update": true}"#, true), ("{}", true)] {
            fs::write(home.join("config.json"), text).unwrap();
            assert_eq!(by_itself(&home), on, "{text}");
        }
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn a_check_comes_when_due_and_after_the_clock_is_set_back() {
        let now = SystemTime::now();
        assert!(due(now, now));
        assert!(due(now, now - EVERY));
        assert!(!due(now, now + EVERY));
        assert!(due(now, now + 3 * EVERY), "the clock was set back a day");
        assert!(spread(now) < SPREAD);
    }

    #[test]
    fn a_package_with_a_wrong_signature_is_not_fetched_again_and_a_lost_connection_is_tried_again() {
        assert!(wrong_signature(&Error::SignatureUtf8("x".into())));
        assert!(!wrong_signature(&Error::Network("the connection was lost".into())));
    }

    #[test]
    fn someones_own_command_from_the_app_holds_the_update() {
        let py = "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -I -u -X utf8 -B -m brahma.cli";
        let bin = "/Applications/Mybrahma.app/Contents/Resources/runtime/python/lib/python3.12/site-packages/brahma/brahma-expertd";
        assert!(!holds_the_app(&format!("{py} run --mybrahma-node")), "the node itself");
        assert!(!holds_the_app(&format!("{py} open --print --port 8077 chat")));
        assert!(holds_the_app(&format!("{py} models add qwen")));
        assert!(!holds_the_app(&format!("{bin} --control stdin")), "the node's own child");
        assert!(holds_the_app(&format!("{bin} code")));
        assert!(holds_the_app(r#""C:\Users\a b\AppData\Local\Mybrahma\runtime\brahma-expertd.exe" code"#));
        assert_eq!(holds_the_app(&format!("{bin} mcp serve")), cfg!(windows));
        assert!(!holds_the_app("/home/me/venv/bin/python -m brahma.cli models add qwen"), "another install");
        assert!(!holds_the_app("vim brahma-expertd"));
    }

    #[test]
    fn a_disk_image_and_a_quarantined_copy_are_not_replaced() {
        let exe = |app: &str| mac_bundle(Path::new(&format!("{app}/Contents/MacOS/mybrahma")));
        assert_eq!(exe("/Applications/Mybrahma.app"), Some("/Applications/Mybrahma.app".into()));
        assert_eq!(exe("/Volumes/Mybrahma/Mybrahma.app"), None);
        assert_eq!(exe("/private/var/folders/x/T/AppTranslocation/1-2/d/Mybrahma.app"), None);
        assert_eq!(mac_bundle(Path::new("/src/target/debug/mybrahma")), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_this_user_may_not_change_is_not_replaced() {
        use std::os::unix::fs::PermissionsExt;
        let d = temp("own");
        let f = d.join("Mybrahma.AppImage");
        assert!(!replaceable(&f), "not there");
        fs::write(&f, "").unwrap();
        assert!(replaceable(&f));
        // SAFETY: geteuid reads this process's user id. Root may change anything.
        if unsafe { libc::geteuid() } != 0 {
            fs::set_permissions(&d, fs::Permissions::from_mode(0o555)).unwrap();
            assert!(!replaceable(&f));
            fs::set_permissions(&d, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_launch_after_an_update_is_as_before_it_once() {
        let home = temp("resume");
        let s = Shared::new(home.clone(), None);
        assert_eq!(resume(&s), Resume::default());
        s.set(RESUME, json!({"hidden": true, "paused": true, "quiet": true})).unwrap();
        let next = Shared::new(home.clone(), None);
        assert_eq!(resume(&next), Resume { hidden: true, paused: true, quiet: true });
        assert!(next.updates.quiet.load(Ordering::SeqCst));
        assert_eq!(resume(&Shared::new(home.clone(), None)), Resume::default(), "the launch after that");
        let _ = fs::remove_dir_all(&home);
    }
}
