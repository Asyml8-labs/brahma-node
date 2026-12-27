// SPDX-License-Identifier: AGPL-3.0-only
//! The real desktop: accessibility trees, clicks, keys and pictures through xa11y (AXUIElement on a Mac,
//! UI Automation on Windows, AT-SPI on Linux).

use crate::desktop::{App, Click, Desktop, Installed, Node, Ready, Tree};
use std::process::{Command, Stdio};
use std::time::Duration;
use xa11y::{
    App as XApp, AppExt as _, CaptureOptions, ClickOptions, Element, Error, Key, MouseButton, Role,
    ScrollDelta, Toggled,
};

const NODES: usize = 3000;
const DEPTH: usize = 60;
const READ: Duration = Duration::from_secs(8);
const FIND: Duration = Duration::from_secs(2);

type Res<T> = Result<T, String>;

pub struct Screen;

fn say(e: Error) -> String {
    match e {
        Error::PermissionDenied { .. } => {
            "this computer has not allowed Brahma to do that; the owner turns it on in Settings"
                .into()
        }
        Error::Unsupported { feature } => format!("this desktop can't do that: {feature}"),
        e => e
            .to_string()
            .lines()
            .next()
            .unwrap_or("it did not work")
            .to_string(),
    }
}

fn node(e: &Element, depth: usize) -> Node {
    let s = &e.states;
    // U+FFFC stands for a thing inside the text, which has a line of its own
    let text = |t: &Option<String>| t.as_deref().unwrap_or_default().replace('\u{fffc}', "");
    Node {
        depth,
        role: e.role.to_snake_case().into(),
        name: text(&e.name),
        about: e
            .description
            .clone()
            .or_else(|| e.placeholder.clone())
            .unwrap_or_default(),
        value: if s.password {
            String::new()
        } else {
            text(&e.value)
        },
        visible: s.visible,
        enabled: s.enabled,
        focused: s.focused,
        selected: s.selected,
        editable: s.editable,
        password: s.password,
        active: s.active,
        checked: s.checked.map(|t| t == Toggled::On),
        expanded: s.expanded,
        presses: e.actions.iter().any(|a| a == "press")
            && matches!(
                e.role,
                Role::Button
                    | Role::CheckBox
                    | Role::RadioButton
                    | Role::Switch
                    | Role::MenuItem
                    | Role::Menu
                    | Role::Link
                    | Role::Tab
            ),
    }
}

fn key(name: &str) -> Res<Key> {
    let one = |k: &str| {
        let mut it = k.chars();
        it.next().filter(|_| it.next().is_none())
    };
    Ok(match name {
        "shift" => Key::Shift,
        "ctrl" => Key::Ctrl,
        "alt" => Key::Alt,
        "meta" => Key::Meta,
        "enter" => Key::Enter,
        "escape" => Key::Escape,
        "backspace" => Key::Backspace,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "delete" => Key::Delete,
        "up" => Key::ArrowUp,
        "down" => Key::ArrowDown,
        "left" => Key::ArrowLeft,
        "right" => Key::ArrowRight,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        k => match (one(k), k.strip_prefix('f').and_then(|n| n.parse().ok())) {
            (Some(c), _) => Key::Char(c),
            (None, Some(n)) => Key::F(n),
            _ => return Err(format!("{k} is not a key")),
        },
    })
}

impl Desktop for Screen {
    type Held = Element;

    fn ready(&self, ask_control: bool, ask_pictures: bool) -> Ready {
        system::ready(ask_control, ask_pictures)
    }

    fn apps(&self) -> Res<Vec<App>> {
        let apps = XApp::list().map_err(say)?;
        let front = system::front().map(|(pid, _)| pid);
        Ok(apps
            .into_iter()
            .filter_map(|a| {
                let pid = a.pid?;
                Some(App {
                    pid,
                    path: system::program(pid),
                    front: a.is_foreground() || front == Some(pid),
                    name: a.name,
                })
            })
            .collect())
    }

    fn installed(&self) -> Vec<Installed> {
        system::installed()
    }

    fn open(&self, what: &str) -> Res<()> {
        system::open(what)
    }

    fn read(&self, pid: u32) -> Res<Tree<Element>> {
        let app = XApp::by_pid(pid, FIND).map_err(say)?;
        if cfg!(target_os = "macos") {
            // Electron apps build their tree only when asked; the others refuse, which is fine
            let _ = app.enable_web_accessibility(Duration::ZERO);
        }
        let options = CaptureOptions::new()
            .max_nodes(NODES)
            .max_depth(DEPTH)
            .timeout(READ);
        let got = app.capture(&options).map_err(say)?;
        let mut more = got.truncated.any();
        let mut nodes: Vec<_> = (got.nodes.into_iter())
            .map(|n| (node(&n.element, n.depth), n.element))
            .collect();
        // on Linux a dialog can be registered as an app of its own, with the same process
        for w in app.windows().map_err(say)? {
            if !nodes.iter().any(|(_, e)| e.same_as(&w).unwrap_or(false)) {
                let got = w.capture(&options).map_err(say)?;
                more |= got.truncated.any();
                nodes.extend(
                    (got.nodes.into_iter()).map(|n| (node(&n.element, n.depth + 1), n.element)),
                );
            }
        }
        // Chrome on Linux does not say which of its windows is in use; the window manager does
        let windows = |n: &Node| matches!(n.role.as_str(), "window" | "dialog");
        if !nodes.iter().any(|(n, _)| windows(n) && n.active) {
            if let Some((_, title)) = system::front().filter(|(p, _)| *p == pid) {
                for (n, _) in nodes
                    .iter_mut()
                    .filter(|(n, _)| windows(n) && n.name == title)
                {
                    n.active = true;
                }
            }
        }
        Ok(Tree { nodes, more })
    }

    fn again(&self, held: &Element) -> Res<Node> {
        held.check_alive().map_err(say)?;
        let Some(parent) = held.parent().map_err(say)? else {
            return Ok(node(held, 0));
        };
        parent
            .children()
            .map_err(say)?
            .iter()
            .find(|c| c.same_as(held).unwrap_or(false))
            .map(|c| node(c, 0))
            .ok_or_else(|| "it is gone".into())
    }

    fn front(&self) -> Option<u32> {
        system::front()
            .map(|(pid, _)| pid)
            .or_else(|| XApp::foreground(FIND).ok()?.pid)
    }

    fn raise(&self, window: &Element) -> Res<()> {
        window.activate().map_err(say)
    }

    fn press(&self, held: &Element) -> Res<()> {
        held.press().map_err(say)
    }

    fn click(&self, held: &Element, how: Click) -> Res<()> {
        let _ = held.scroll_into_view();
        let options = match how {
            Click::Once => ClickOptions::new(),
            Click::Twice => ClickOptions::new().count(2),
            Click::Right => ClickOptions::new().button(MouseButton::Right),
        };
        let at = placed(held)?;
        xa11y::input_sim()
            .map_err(say)?
            .mouse()
            .click_with((&at).into(), options)
            .map_err(say)
    }

    fn focus(&self, held: &Element) -> Res<()> {
        held.focus().map_err(say)
    }

    fn set_text(&self, held: &Element, text: &str) -> Res<()> {
        held.set_value(text).map_err(say)
    }

    fn insert_text(&self, held: &Element, text: &str) -> Res<()> {
        held.type_text(text).map_err(say)
    }

    fn type_keys(&self, text: &str) -> Res<()> {
        xa11y::input_sim()
            .map_err(say)?
            .keyboard()
            .type_text(text)
            .map_err(say)
    }

    fn chord(&self, held: &[&str], name: &str) -> Res<()> {
        let held = held.iter().map(|k| key(k)).collect::<Res<Vec<_>>>()?;
        xa11y::input_sim()
            .map_err(say)?
            .keyboard()
            .chord(key(name)?, &held)
            .map_err(say)
    }

    fn scroll(&self, held: &Element, dx: i32, dy: i32) -> Res<()> {
        let at = placed(held)?;
        xa11y::input_sim()
            .map_err(say)?
            .mouse()
            .scroll(&at, ScrollDelta::new(dx, dy))
            .map_err(say)
    }

    fn picture(&self, window: &Element) -> Res<Vec<u8>> {
        xa11y::screenshot_element(&placed(window)?)
            .and_then(|s| s.to_png())
            .map_err(say)
    }
}

/// The element with the place it has now: it may have moved since it was read.
fn placed(held: &Element) -> Res<Element> {
    let now = held
        .parent()
        .map_err(say)?
        .map(|p| p.children())
        .transpose()
        .map_err(say)?;
    let now = now.and_then(|all| all.into_iter().find(|c| c.same_as(held).unwrap_or(false)));
    Ok(now.unwrap_or_else(|| held.clone()))
}

/// Starts a program that goes on without this one, and without Mybrahma, which ends its own process group on Quit.
fn start(program: &str, args: &[&str]) -> Res<()> {
    let mut command = Command::new(program);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let mut child = command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("it did not start: {e}"))?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// Files with the ending `end` in `dirs` and their folders, as apps.
#[cfg(any(target_os = "macos", windows))]
fn files(dirs: Vec<std::path::PathBuf>, end: &str, depth: usize) -> Vec<Installed> {
    let mut out = Vec::new();
    let mut left: Vec<_> = dirs.into_iter().map(|d| (d, 0)).collect();
    while let Some((dir, at)) = left.pop() {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let (path, name) = (e.path(), e.file_name().to_string_lossy().into_owned());
            if let Some(name) = name.strip_suffix(end) {
                let path = path.to_string_lossy().into_owned();
                out.push(Installed {
                    name: name.to_string(),
                    program: path.clone(),
                    what: path,
                });
            } else if at < depth && path.is_dir() {
                left.push((path, at + 1));
            }
        }
    }
    out.sort();
    out
}

#[cfg(target_os = "macos")]
mod system {
    use super::*;
    use core_foundation::base::TCFType as _;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
    use core_foundation::string::CFString;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> u8;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGRequestScreenCaptureAccess() -> bool;
    }

    pub fn ready(ask_control: bool, ask_pictures: bool) -> Ready {
        let options = CFDictionary::from_CFType_pairs(&[(
            CFString::from_static_string("AXTrustedCheckOptionPrompt").as_CFType(),
            CFBoolean::from(ask_control).as_CFType(),
        )]);
        // SAFETY: a valid dictionary, alive for the call; the other two take nothing.
        let (control, mut pictures) = unsafe {
            (
                AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef()) != 0,
                CGPreflightScreenCaptureAccess(),
            )
        };
        if ask_pictures && !pictures {
            pictures = unsafe { CGRequestScreenCaptureAccess() };
        }
        let turn_on = |ok: bool, what: &str| {
            (!ok).then(|| {
                format!("Turn on Mybrahma in System Settings, Privacy & Security, {what}.")
            })
        };
        Ready {
            control: turn_on(control, "Accessibility"),
            pictures: turn_on(pictures, "Screen & System Audio Recording"),
        }
    }

    /// The system's own word is enough here (xa11y asks it).
    pub fn front() -> Option<(u32, String)> {
        None
    }

    pub fn program(pid: u32) -> String {
        let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        // SAFETY: the buffer has the size that is passed.
        let n =
            unsafe { libc::proc_pidpath(pid as i32, buf.as_mut_ptr().cast(), buf.len() as u32) };
        let path = String::from_utf8_lossy(&buf[..usize::try_from(n).unwrap_or(0)]).into_owned();
        match path.find(".app/Contents/") {
            Some(i) => path[..i + 4].to_string(),
            None => path,
        }
    }

    pub fn installed() -> Vec<Installed> {
        let mut dirs = vec!["/Applications".into(), "/System/Applications".into()];
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(std::path::Path::new(&home).join("Applications"));
        }
        let mut all = files(dirs, ".app", 1);
        for (name, path) in [
            ("Safari", "/Applications/Safari.app"),
            ("Finder", "/System/Library/CoreServices/Finder.app"),
        ] {
            if !all.iter().any(|a| a.name == name) && std::path::Path::new(path).exists() {
                all.push(Installed {
                    name: name.into(),
                    program: path.into(),
                    what: path.into(),
                });
            }
        }
        all
    }

    pub fn open(what: &str) -> Res<()> {
        start("/usr/bin/open", &["-a", what])
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    pub fn ready(_: bool, _: bool) -> Ready {
        // Windows has no permission for this; apps that run as administrator stay out of reach
        Ready {
            control: xa11y::provider().err().map(say),
            pictures: None,
        }
    }

    /// The system's own word is enough here (xa11y asks it).
    pub fn front() -> Option<(u32, String)> {
        None
    }

    pub fn program(pid: u32) -> String {
        let mut buf = vec![0u16; 32_768];
        let mut n = buf.len() as u32;
        // SAFETY: the handle is checked and closed; the buffer has the size that is passed.
        let ok = unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return String::new();
            }
            let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut n);
            CloseHandle(h);
            ok
        };
        if ok == 0 {
            String::new()
        } else {
            String::from_utf16_lossy(&buf[..n as usize])
        }
    }

    pub fn installed() -> Vec<Installed> {
        let dirs = ["ProgramData", "APPDATA"]
            .iter()
            .filter_map(std::env::var_os)
            .map(|d| std::path::Path::new(&d).join("Microsoft\\Windows\\Start Menu\\Programs"))
            .collect();
        files(dirs, ".lnk", 3)
    }

    pub fn open(what: &str) -> Res<()> {
        start("explorer.exe", &[what])
    }
}

#[cfg(not(any(target_os = "macos", windows)))]
mod system {
    use super::*;
    use std::path::{Path, PathBuf};

    pub fn ready(_: bool, _: bool) -> Ready {
        Ready {
            control: xa11y::provider().err().map(|_| {
                "This desktop does not share what its apps show: turn on its accessibility support (AT-SPI).".into()
            }),
            pictures: None,
        }
    }

    /// The window with the keyboard as the X11 window manager has it: its process and its title.
    #[cfg(target_os = "linux")]
    pub fn front() -> Option<(u32, String)> {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            return None;
        }
        let (c, screen) = x11rb::connect(None).ok()?;
        let root = c.setup().roots.get(screen)?.root;
        let get = |window: u32, name: &str, kind: u32| {
            let atom = c
                .intern_atom(true, name.as_bytes())
                .ok()?
                .reply()
                .ok()?
                .atom;
            c.get_property(false, window, atom, kind, 0, 1024)
                .ok()?
                .reply()
                .ok()
        };
        let number = |window, name, kind| get(window, name, kind)?.value32()?.next();
        let window = number(root, "_NET_ACTIVE_WINDOW", AtomEnum::WINDOW.into())?;
        let pid = number(window, "_NET_WM_PID", AtomEnum::CARDINAL.into())?;
        let title = get(window, "_NET_WM_NAME", AtomEnum::ANY.into())?.value;
        Some((pid, String::from_utf8_lossy(&title).into_owned()))
    }

    pub fn program(pid: u32) -> String {
        std::fs::read_link(format!("/proc/{pid}/exe"))
            .map(|p| {
                p.to_string_lossy()
                    .trim_end_matches(" (deleted)")
                    .to_string()
            })
            .unwrap_or_default()
    }

    /// The .desktop files that a menu would show. The first with a file name wins, as in a menu.
    pub fn installed() -> Vec<Installed> {
        let home = std::env::var("HOME").unwrap_or_default();
        let var = |n: &str, or: String| {
            std::env::var(n)
                .ok()
                .filter(|v| !v.is_empty())
                .unwrap_or(or)
        };
        let mine = var("XDG_DATA_HOME", format!("{home}/.local/share"));
        let all = var("XDG_DATA_DIRS", "/usr/local/share:/usr/share".into());
        let mut seen: Vec<(std::ffi::OsString, Option<Installed>)> = Vec::new();
        for dir in std::iter::once(mine.as_str()).chain(all.split(':')) {
            for e in std::fs::read_dir(Path::new(dir).join("applications"))
                .into_iter()
                .flatten()
                .flatten()
            {
                let (path, file) = (e.path(), e.file_name());
                if path.extension().is_some_and(|x| x == "desktop")
                    && !seen.iter().any(|(f, _)| *f == file)
                {
                    let app = entry(&path).and_then(|(name, command)| {
                        let program = find(command.first()?)?;
                        Some(Installed {
                            name,
                            program,
                            what: path.to_string_lossy().into_owned(),
                        })
                    });
                    seen.push((file, app));
                }
            }
        }
        let mut out: Vec<_> = seen.into_iter().filter_map(|(_, e)| e).collect();
        out.sort();
        out
    }

    /// One .desktop file: its name and its command. None for what a menu does not show.
    fn entry(path: &Path) -> Option<(String, Vec<String>)> {
        let text = std::fs::read_to_string(path).ok()?;
        let (mut name, mut exec) = (None, None);
        for line in text
            .lines()
            .skip_while(|l| l.trim() != "[Desktop Entry]")
            .skip(1)
        {
            match line.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
                _ if line.starts_with('[') => break,
                Some(("Name", v)) => name = Some(v.to_string()),
                Some(("Exec", v)) => exec = Some(command(v)),
                Some(("Type", v)) if v != "Application" => return None,
                Some(("NoDisplay" | "Hidden" | "Terminal", "true")) => return None,
                _ => {}
            }
        }
        Some((name?, exec?))
    }

    /// The words of an Exec line, without the places for files (%f, %U).
    pub(super) fn command(exec: &str) -> Vec<String> {
        let (mut out, mut word, mut quoted, mut any) = (Vec::new(), String::new(), false, false);
        let mut it = exec.chars();
        while let Some(c) = it.next() {
            match c {
                '"' => (quoted, any) = (!quoted, true),
                '\\' if quoted => word.extend(it.next()),
                '%' => {
                    if it.next() == Some('%') {
                        word.push('%');
                    }
                }
                ' ' | '\t' if !quoted => {
                    if any || !word.is_empty() {
                        out.push(std::mem::take(&mut word));
                    }
                    any = false;
                }
                c => word.push(c),
            }
        }
        if any || !word.is_empty() {
            out.push(word);
        }
        out
    }

    fn find(program: &str) -> Option<String> {
        let at: Option<PathBuf> = if program.contains('/') {
            Some(program.into())
        } else {
            let dirs = std::env::var_os("PATH")?;
            std::env::split_paths(&dirs)
                .map(|d| d.join(program))
                .find(|p| p.is_file())
        };
        Some(at?.canonicalize().ok()?.to_string_lossy().into_owned())
    }

    pub fn open(what: &str) -> Res<()> {
        let (_, command) = entry(Path::new(what)).ok_or("that app is not there any more")?;
        let words: Vec<&str> = command.iter().map(String::as_str).collect();
        let (program, args) = words.split_first().ok_or("that app has no command")?;
        start(program, args)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn a_menu_entrys_command_is_split_as_a_menu_does() {
        let words = |s| super::system::command(s);
        assert_eq!(words("gedit %U"), ["gedit"]);
        assert_eq!(
            words("\"/opt/My App/run\" --new \"a \\\"b\" 5%%"),
            ["/opt/My App/run", "--new", "a \"b", "5%"]
        );
    }
}
