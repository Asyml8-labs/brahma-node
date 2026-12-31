// SPDX-License-Identifier: AGPL-3.0-only
//! The tools the desktop app carries for connectors, so that they need nothing else on the computer
//! (docs/connectors.md; desktop/runtime/build_runtime.py `add_tools` makes the folder):
//!
//! * `uv` and `node`, which run `uvx` and `npx`;
//! * `node_modules/` and `python/`: npm, and the servers of the connectors that are always on, which
//!   start from here and download nothing;
//! * `browser/`: a Chromium without a window, for a computer with neither Chrome nor Edge.
//!
//! A node without the folder (install.sh, a build from source) uses what the computer has.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// A program and the arguments that come before the connector's own.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Start {
    pub program: PathBuf,
    pub first: Vec<OsString>,
    /// how many of the connector's own arguments `first` stands for
    pub instead_of: usize,
}

const EXE: &str = std::env::consts::EXE_SUFFIX;
const PYTHON: &str = if cfg!(windows) {
    "python.exe"
} else {
    "python3"
};
const BROWSER: &str = "browser/chrome-headless-shell";

/// Runs `module:function` from a folder of packages: (folder, module:function, arguments). Python
/// starts with -S, so it sees these packages and not the node's own.
const RUN: &str = "import sys, site, importlib
folder, entry = sys.argv[1:3]
module, function = entry.split(':')
sys.argv = [module] + sys.argv[3:]
site.addsitedir(folder)
sys.exit(getattr(importlib.import_module(module), function)())";

/// The folder beside this program, when the app put it there.
pub(super) fn folder() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.join("tools");
    dir.join(format!("node{EXE}")).is_file().then_some(dir)
}

/// How to run `npx` or `uvx` from the folder: straight from the server's own files when the exact
/// version asked for is there, else through npm or uv, which download it.
pub(super) fn start(tools: &Path, command: &str, args: &[String]) -> Option<Start> {
    let node = tools.join(format!("node{EXE}"));
    let modules = tools.join("node_modules");
    match command {
        "npx" => Some(match npm_server(&modules, args) {
            Some(script) => Start {
                program: node,
                first: vec![script.into()],
                instead_of: 2,
            },
            None => Start {
                program: node,
                first: vec![modules.join("npm/bin/npx-cli.js").into()],
                instead_of: 0,
            },
        }),
        "uvx" => {
            let packages = tools.join("python");
            let python = tools.parent()?.join(PYTHON);
            Some(match python_server(&packages, args) {
                Some(entry) if python.is_file() => Start {
                    program: python,
                    first: vec![
                        "-I".into(),
                        "-S".into(),
                        "-B".into(), // a file written into a Mac's app breaks its signature
                        "-c".into(),
                        RUN.into(),
                        packages.into(),
                        entry.into(),
                    ],
                    instead_of: 1,
                },
                _ => Start {
                    program: tools.join(format!("uv{EXE}")),
                    first: vec!["tool".into(), "run".into()],
                    instead_of: 0,
                },
            })
        }
        _ => None,
    }
}

/// `-y name@version`: the script of that package, when it is that version.
fn npm_server(modules: &Path, args: &[String]) -> Option<PathBuf> {
    let [yes, spec, ..] = args else { return None };
    let (name, version) = spec.rsplit_once('@').filter(|_| yes == "-y")?;
    let dir = modules.join(name);
    let about = std::fs::read(dir.join("package.json")).ok()?;
    let about: serde_json::Value = serde_json::from_slice(&about).ok()?;
    let bin = &about["bin"];
    let script = bin
        .as_str()
        .or_else(|| bin.as_object()?.values().next()?.as_str())?;
    (about["version"] == version).then(|| dir.join(script))
}

/// `name@version`: the `module:function` of that package's program, when it is that version.
fn python_server(packages: &Path, args: &[String]) -> Option<String> {
    let (name, version) = args.first()?.split_once('@')?;
    let info = format!("{}-{version}.dist-info", name.replace('-', "_"));
    let programs = std::fs::read_to_string(packages.join(info).join("entry_points.txt")).ok()?;
    programs.lines().find_map(|l| {
        let (program, entry) = l.split_once('=')?;
        (program.trim() == name).then(|| entry.trim().to_string())
    })
}

/// What uv is told: to use a Python of its own, because the system's may be too old or, on a Mac
/// without Apple's developer tools, only a question whether to install them; and to take a version
/// of `cryptography` that is ready for this computer (the newest has none for Intel Macs, and
/// building it needs a Rust compiler).
pub(super) const UV_ENV: [(&str, &str); 2] = [
    ("UV_PYTHON_PREFERENCE", "only-managed"),
    ("UV_NO_BUILD_PACKAGE", "cryptography"),
];

// -- the browser ----------------------------------------------------------------------------------

/// Chrome, then Edge, where their installers put them.
#[cfg(target_os = "macos")]
const BROWSERS: [(&str, &str); 2] = [
    (
        "",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ),
    (
        "",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ),
];
#[cfg(windows)]
const BROWSERS: [(&str, &str); 6] = [
    ("LOCALAPPDATA", r"Google\Chrome\Application\chrome.exe"),
    ("PROGRAMFILES", r"Google\Chrome\Application\chrome.exe"),
    ("PROGRAMFILES(X86)", r"Google\Chrome\Application\chrome.exe"),
    (
        "PROGRAMFILES(X86)",
        r"Microsoft\Edge\Application\msedge.exe",
    ),
    ("PROGRAMFILES", r"Microsoft\Edge\Application\msedge.exe"),
    ("LOCALAPPDATA", r"Microsoft\Edge\Application\msedge.exe"),
];
#[cfg(not(any(target_os = "macos", windows)))]
const BROWSERS: [(&str, &str); 2] = [
    ("", "/opt/google/chrome/chrome"),
    ("", "/opt/microsoft/msedge/msedge"),
];

/// Catalog `{browser}`: the arguments that tell Playwright's server which browser to use. None when
/// there is no browser: the server then says so itself.
pub(crate) fn browser() -> Vec<String> {
    let installed = BROWSERS.iter().filter_map(|(var, path)| match *var {
        "" => Some(PathBuf::from(path)),
        v => Some(PathBuf::from(std::env::var_os(v)?).join(path)),
    });
    let ours = folder().map(|d| d.join(BROWSER));
    browser_args(installed, ours, sandbox_works())
}

/// Catalog `{browser}` for the Browser connector, whose files are in `dir`. An installed browser gets a
/// profile of its own that lasts, so a site you sign in to in its window stays signed in. It is beside
/// `dir` and not in it, because pages can be sent the files in there. The app's own browser has no
/// window to sign in with, and keeps nothing.
pub(super) fn connector_browser(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut args = browser();
    let program = args.get(1).map(PathBuf::from);
    match program.as_deref().and_then(Path::file_stem) {
        Some(name) if !args.iter().any(|a| a == "--headless") => {
            let profile = dir.with_file_name(format!(".browser-{}", name.to_string_lossy()));
            crate::auth::make_private_dir(&profile)?;
            args.push("--user-data-dir".into());
            args.push(profile.to_string_lossy().into_owned());
        }
        _ => args.push("--isolated".into()),
    }
    Ok(args)
}

/// What a browser needs to open a window on Linux. Only the browser gets it: with it, a program can
/// also see the other windows. Without a screen, Playwright runs the browser hidden.
pub(crate) fn screen() -> impl Iterator<Item = (String, String)> {
    let names: &[&str] = if cfg!(target_os = "linux") {
        &[
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XAUTHORITY",
            "XDG_RUNTIME_DIR",
        ]
    } else {
        &[]
    };
    names
        .iter()
        .filter_map(|n| Some((n.to_string(), std::env::var(n).ok()?)))
}

pub(super) fn browser_args(
    mut installed: impl Iterator<Item = PathBuf>,
    ours: Option<PathBuf>,
    sandbox: bool,
) -> Vec<String> {
    let path = |p: PathBuf| vec!["--executable-path".into(), p.to_string_lossy().into_owned()];
    if let Some(p) = installed.find(|p| p.is_file()) {
        return path(p);
    }
    let Some(ours) = ours.filter(|p| p.is_file()) else {
        return Vec::new();
    };
    let mut args = path(ours);
    args.push("--headless".into());
    if !sandbox {
        args.push("--no-sandbox".into());
    }
    args
}

/// Whether Chromium's sandbox can start: it is built on user namespaces, which a system may refuse.
/// Ubuntu lets a program make one and then gives it no rights in it, unless it knows the program:
/// Chrome's package comes with that permission, and ours can't. Chromium also refuses to sandbox
/// itself as root.
#[cfg(target_os = "linux")]
fn sandbox_works() -> bool {
    use std::os::unix::process::CommandExt as _;
    let ubuntu = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns";
    // SAFETY: geteuid takes nothing and always succeeds
    if unsafe { libc::geteuid() } == 0
        || std::fs::read_to_string(ubuntu).is_ok_and(|s| s.trim() == "1")
    {
        return false;
    }
    let mut probe = std::process::Command::new("/bin/true");
    // SAFETY: unshare is one system call, safe between fork and exec
    unsafe {
        probe.pre_exec(|| match libc::unshare(libc::CLONE_NEWUSER) {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        })
    };
    probe.status().is_ok_and(|s| s.success())
}

#[cfg(not(target_os = "linux"))]
fn sandbox_works() -> bool {
    true
}
