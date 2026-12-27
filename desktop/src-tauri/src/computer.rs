// SPDX-License-Identifier: AGPL-3.0-only
//! The notice on the screen while an agent uses the computer's other apps (docs/computer-use.md), with its Stop button,
//! and the keys that stop it. The node (native/dataplane/src/agents/hands.rs) keeps run/computer.json fresh for
//! as long as that lasts, and ends the run once run/computer.stop is there.
//!
//! The notice never takes the focus: the agent is typing into another app. brahma-hands leaves every window of
//! Mybrahma's alone, so an agent can't press these buttons.
use std::{
    fs,
    path::Path,
    thread,
    time::{Duration, SystemTime},
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

/// The notice's window.
pub const NOTICE: &str = "computer";
/// The host touches its file every second. An older one is of a host that was killed.
const FRESH: Duration = Duration::from_secs(5);
const LOOK: Duration = Duration::from_millis(250);
const STOP_KEYS: &str = "Ctrl+Shift+Backspace";
const SIZE: (f64, f64) = (520.0, 64.0);

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Use {
    who: String,
    app: String,
    /// The agent waits for an answer in the chat.
    asking: bool,
    /// The keys that stop it, where the system let the app have them.
    #[serde(skip_deserializing)]
    keys: Option<&'static str>,
}

/// What an agent is doing with the computer now, or None.
fn in_use(run: &Path, now: SystemTime) -> Option<Use> {
    let file = run.join("computer.json");
    let touched = fs::metadata(&file).ok()?.modified().ok()?;
    if now.duration_since(touched).is_ok_and(|old| old > FRESH) {
        return None;
    }
    serde_json::from_slice(&fs::read(file).ok()?).ok()
}

/// Ends the agent's run. The host looks for the file ten times a second and removes it.
fn stop(run: &Path) -> std::io::Result<()> {
    fs::write(run.join("computer.stop"), b"")
}

fn run_dir(app: &AppHandle) -> std::path::PathBuf {
    crate::shared(app).home.join("run")
}

/// Shows the notice while an agent uses the computer, and holds the stop keys for as long.
pub fn watch(app: AppHandle) {
    let run = run_dir(&app);
    let mut shown: Option<Use> = None;
    loop {
        let mut now = in_use(&run, SystemTime::now());
        if let Some(n) = now.as_mut() {
            n.keys = match &shown {
                Some(s) => s.keys,
                None => hold_keys(&app).then_some(if cfg!(target_os = "macos") { "⌃⇧⌫" } else { STOP_KEYS }),
            };
        } else if shown.as_ref().is_some_and(|s| s.keys.is_some()) {
            let _ = app.global_shortcut().unregister(STOP_KEYS);
        }
        if now != shown {
            *crate::shared(&app).computer.lock().unwrap() = now.clone();
            let (app2, next) = (app.clone(), now.clone());
            let _ = app.run_on_main_thread(move || show(&app2, next));
            shown = now;
        }
        thread::sleep(LOOK);
    }
}

/// False where another program has the keys, or the desktop has no such keys (Wayland): the notice then leaves them out.
fn hold_keys(app: &AppHandle) -> bool {
    app.global_shortcut()
        .on_shortcut(STOP_KEYS, |app, _, e| {
            if e.state() == ShortcutState::Pressed {
                stop_or_say(app);
            }
        })
        .is_ok()
}

fn stop_or_say(app: &AppHandle) {
    if let Err(e) = stop(&run_dir(app)) {
        crate::shared(app).note(&format!("could not stop the agent: {e}"));
    }
}

fn show(app: &AppHandle, now: Option<Use>) {
    let window = app.get_webview_window(NOTICE);
    match (now, window) {
        (Some(now), Some(_)) => {
            let _ = app.emit_to(NOTICE, "computer", now);
        }
        (Some(_), None) => {
            if let Err(e) = open(app) {
                crate::shared(app).note(&format!("could not show the notice of computer use: {e}"));
            }
        }
        (None, Some(w)) => {
            let _ = w.destroy();
        }
        (None, None) => {}
    }
}

/// At the top of the main screen, in the middle, on every desktop and over full-screen apps.
fn open(app: &AppHandle) -> tauri::Result<()> {
    let mut b = WebviewWindowBuilder::new(app, NOTICE, WebviewUrl::App("computer.html".into()))
        .title("Mybrahma: an agent is using this computer")
        .inner_size(SIZE.0, SIZE.1)
        .decorations(false)
        .resizable(cfg!(target_os = "linux")) // GTK gives a fixed web view 200 pixels of height at least
        .maximizable(false)
        .minimizable(false)
        .closable(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .skip_taskbar(true)
        .focusable(false)
        .focused(false)
        .accept_first_mouse(true)
        .on_navigation(|u| crate::navigation_allowed(u, NOTICE, None));
    if let Some(m) = app.primary_monitor()? {
        let (at, size) = (m.work_area().position.to_logical::<f64>(m.scale_factor()), m.work_area().size.to_logical::<f64>(m.scale_factor()));
        b = b.position(at.x + (size.width - SIZE.0) / 2.0, at.y + 8.0);
    }
    b.build().map(|_| ())
}

fn notice_only(w: &WebviewWindow) -> Result<(), String> {
    let u = w.url().map_err(|e| e.to_string())?;
    if notice_page(w.label(), &u) {
        Ok(())
    } else {
        Err("not allowed from this page".into())
    }
}

fn notice_page(label: &str, u: &Url) -> bool {
    label == NOTICE && crate::app_page(u)
}

#[tauri::command]
pub fn computer(window: WebviewWindow, app: AppHandle) -> Result<Option<Use>, String> {
    notice_only(&window)?;
    let now = crate::shared(&app).computer.lock().unwrap().clone();
    Ok(now)
}

#[tauri::command]
pub fn computer_stop(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    notice_only(&window)?;
    stop(&run_dir(&app)).map_err(|e| e.to_string())
}

/// The question is in the chat.
#[tauri::command]
pub fn computer_answer(window: WebviewWindow, app: AppHandle) -> Result<(), String> {
    notice_only(&window)?;
    crate::show_main(&app);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_notice_shows_while_the_file_is_fresh_and_stop_reaches_the_host() {
        let run = std::env::temp_dir().join(format!("mybrahma-computer-{}", std::process::id()));
        let _ = fs::remove_dir_all(&run);
        fs::create_dir_all(&run).unwrap();
        let now = SystemTime::now();
        assert_eq!(in_use(&run, now), None);
        fs::write(run.join("computer.json"), r#"{"who": "Hermes", "app": "Notes", "asking": true}"#).unwrap();
        let hermes = Use { who: "Hermes".into(), app: "Notes".into(), asking: true, keys: None };
        assert_eq!(in_use(&run, now), Some(hermes));
        assert_eq!(in_use(&run, now + FRESH * 2), None, "a host that was killed");
        fs::write(run.join("computer.json"), "{").unwrap();
        assert_eq!(in_use(&run, now), None);
        stop(&run).unwrap();
        assert!(run.join("computer.stop").is_file());
        fs::remove_dir_all(&run).unwrap();
    }

    #[test]
    fn only_the_notice_can_use_its_commands() {
        let u = |s: &str| Url::parse(s).unwrap();
        assert!(notice_page(NOTICE, &u("tauri://localhost/computer.html")));
        assert!(!notice_page(crate::NODE, &u("tauri://localhost/computer.html")));
        assert!(!notice_page(NOTICE, &u("http://127.0.0.1:8077/chat")));
        let goes = |s: &str| crate::navigation_allowed(&u(s), NOTICE, Some(8077));
        assert!(goes("tauri://localhost/computer.html"));
        assert!(!goes("http://127.0.0.1:8077/chat"), "the node's pages never load where commands answer");
    }
}
