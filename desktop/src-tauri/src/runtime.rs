// SPDX-License-Identifier: AGPL-3.0-only
//! Where the app finds Brahma's Python, and how it runs the `brahma` CLI from it.
//!
//! In a release the runtime is bundled as a resource (desktop/runtime/build_runtime.py):
//! `runtime/python/bin/python3` (macOS, Linux) or `runtime\python\python.exe` (Windows), with
//! Brahma and its locked dependencies installed in it. For development (debug builds only),
//! BRAHMA_APP_PYTHON names a Python that has Brahma installed, or a `brahma` command on PATH is used.
//!
//! On macOS the bundled Python runs as the app's own executable, through the `mybrahma-python` link
//! (pyhost.rs), so macOS's Local Network permission for Mybrahma covers the node.

use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runtime {
    /// What runs: the bundled python3, or on macOS the `mybrahma-python` link to the app (pyhost.rs).
    pub program: PathBuf,
    /// The runtime's own Python executable (what program is when there is no link).
    pub python: PathBuf,
    /// Arguments before the CLI's own: ["-m", "brahma.cli"] for a Python, none for `brahma`.
    pub prefix: Vec<OsString>,
    /// The bundled runtime directory, for source.json (AGPL section 13 source record).
    pub dir: Option<PathBuf>,
    pub bundled: bool,
}

pub fn bundled_python(runtime_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        runtime_dir.join("python").join("python.exe")
    } else {
        runtime_dir.join("python").join("bin").join("python3")
    }
}

fn python(program: PathBuf, dir: Option<PathBuf>, bundled: bool) -> Runtime {
    // -I: isolated, so neither the working directory (the data directory) nor the user's site
    // packages or PYTHON* variables can put other code ahead of Brahma's. -I also ignores
    // PYTHONUNBUFFERED and PYTHONUTF8, hence -u and -X utf8; the variables stay set below for the
    // `brahma run` a model switch re-executes (brahma/models_api.py, reexec).
    let mut prefix: Vec<OsString> = vec!["-I".into(), "-u".into(), "-X".into(), "utf8".into()];
    if bundled {
        prefix.push("-B".into()); // the bundle is read-only (a mounted .dmg, an AppImage)
    }
    prefix.extend(["-m".into(), "brahma.cli".into()]);
    Runtime { python: program.clone(), program, prefix, dir, bundled }
}

/// The first of: BRAHMA_APP_PYTHON, the bundled runtime, `brahma` on PATH. A release build takes
/// only the bundled runtime, as pyhost.rs does: no variable or command elsewhere stands in for it.
pub fn locate(resource_dir: Option<&Path>) -> Option<Runtime> {
    locate_in(resource_dir, cfg!(debug_assertions))
}

fn locate_in(resource_dir: Option<&Path>, development: bool) -> Option<Runtime> {
    if let Some(p) = env::var_os("BRAHMA_APP_PYTHON").filter(|p| !p.is_empty() && development) {
        return Some(python(PathBuf::from(p), None, false));
    }
    if let Some(res) = resource_dir {
        let dir = res.join("runtime");
        let py = bundled_python(&dir);
        if py.is_file() {
            return Some(python(py, Some(dir), true));
        }
    }
    if !development {
        return None;
    }
    which("brahma").map(|program| Runtime { python: program.clone(), program, prefix: vec![], dir: None, bundled: false })
}

/// macOS: run the bundled Python as the app's own executable, through the `mybrahma-python` link in
/// `state_dir/bin` (made or repointed at each launch, so it follows the app when it moves). Returns
/// a line for the node log when that is not possible and the node runs as python3, which macOS's
/// Local Network permission for Mybrahma does not cover. Elsewhere, and for a development runtime,
/// nothing changes.
pub fn host_python_as_app(rt: &mut Runtime, state_dir: &Path) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let dir = rt.dir.as_ref().filter(|_| rt.bundled)?;
        let made = crate::pyhost::libpython(&dir.join("python"))
            .ok_or_else(|| "no libpython in the runtime".to_string())
            .and_then(|_| std::env::current_exe().and_then(|e| e.canonicalize()).map_err(|e| e.to_string()))
            .and_then(|exe| crate::pyhost::link(&state_dir.join("bin"), &exe).map_err(|e| e.to_string()));
        return match made {
            Ok(link) => {
                rt.program = link;
                None
            }
            Err(why) => Some(format!(
                "mybrahma: the node runs as {} ({why}, no {} link): macOS may refuse its LAN traffic",
                rt.python.display(),
                crate::pyhost::LINK
            )),
        };
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (rt, state_dir);
        None
    }
}

pub fn which(name: &str) -> Option<PathBuf> {
    let exts: Vec<String> = if cfg!(windows) {
        env::var("PATHEXT").unwrap_or_else(|_| ".EXE;.CMD;.BAT".into()).split(';').map(|e| e.to_string()).collect()
    } else {
        vec![String::new()]
    };
    let mut dirs: Vec<PathBuf> = env::var_os("PATH").map(|p| env::split_paths(&p).collect()).unwrap_or_default();
    // A GUI app on macOS starts with a short PATH; install.sh links brahma into ~/.local/bin.
    if let Some(h) = env::var_os("HOME") {
        dirs.push(PathBuf::from(h).join(".local").join("bin"));
    }
    for d in dirs {
        for e in &exts {
            let p = d.join(format!("{name}{e}"));
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

impl Runtime {
    /// A `brahma ARGS...` command for the data directory `home`, with no console window on
    /// Windows and none of the user's Python environment leaking in.
    pub fn command<I, S>(&self, home: &Path, args: I) -> Command
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let mut c = Command::new(&self.program);
        c.args(&self.prefix);
        c.args(args.into_iter().map(Into::into));
        let _ = std::fs::create_dir_all(home); // removed while the app was open: no command starts without it
        c.current_dir(home);
        c.env("BRAHMA_HOME", home)
            .env("BRAHMA_SIDECAR", "1") // the node's pages gate on activation; no node-side sound
            // A model switch on Windows exits 75 to be started again instead of nesting a child
            // (brahma/models_api.py, reexec); node.rs restarts it at once.
            .env("BRAHMA_SUPERVISED", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONUTF8", "1")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONSTARTUP");
        if self.bundled {
            c.env("PYTHONDONTWRITEBYTECODE", "1");
        }
        if let Some(url) = builtin_mothership() {
            if env::var_os("BRAHMA_MYBRAHMA_URL").is_none() {
                c.env("BRAHMA_MYBRAHMA_URL", url);
            }
        }
        c.stdin(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Its own process group, so Pause and Quit stop the node and everything it started (the
            // senses host, the media parser), and a step stopped part way leaves nothing behind.
            c.process_group(0);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // If the app dies without stopping it (killed, crashed), the node gets SIGTERM rather
            // than running on with no app to show or stop it. The signal follows the thread that
            // spawned the child, and the supervisor's thread lives as long as the node does.
            // SAFETY: prctl is async-signal-safe; nothing else runs between fork and exec here.
            unsafe {
                c.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    Ok(())
                });
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            c.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
        }
        c
    }
}

/// What to tell the user when a `brahma` command did not start. `command` makes the data directory, so
/// a missing file is the app's own: it was moved or deleted while open.
pub fn start_error(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::NotFound => {
            "Mybrahma was moved or deleted while it was open. Quit it, then open it again from where it is now.".into()
        }
        _ => format!("Could not start Brahma: {e}"),
    }
}

/// The mothership address this build was made for (the MYBRAHMA_URL build variable), if any.
/// config.json's mybrahma_url and a BRAHMA_MYBRAHMA_URL set by the user still win.
pub fn builtin_mothership() -> Option<&'static str> {
    option_env!("MYBRAHMA_URL").map(str::trim).filter(|u| u.starts_with("https://"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn bundled_runtime_is_found_in_resources() {
        let res = env::temp_dir().join(format!("brahma-desktop-rt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&res);
        let py = bundled_python(&res.join("runtime"));
        fs::create_dir_all(py.parent().unwrap()).unwrap();
        fs::write(&py, "").unwrap();
        // BRAHMA_APP_PYTHON would win; the test runner does not set it.
        if env::var_os("BRAHMA_APP_PYTHON").is_none() {
            let rt = locate(Some(&res)).unwrap();
            assert_eq!(rt.program, py);
            assert!(rt.bundled);
            let p: Vec<_> = rt.prefix.iter().map(|a| a.to_string_lossy().into_owned()).collect();
            assert_eq!(p, ["-I", "-u", "-X", "utf8", "-B", "-m", "brahma.cli"]);
            assert_eq!(rt.dir.as_deref(), Some(res.join("runtime").as_path()));
        }
        let _ = fs::remove_dir_all(&res);
    }

    #[test]
    fn a_release_build_runs_only_its_bundled_runtime() {
        let res = env::temp_dir().join(format!("brahma-desktop-rt-release-{}", std::process::id()));
        let _ = fs::remove_dir_all(&res);
        fs::create_dir_all(&res).unwrap();
        // No bundle: a release build has no runtime (the app says so), whatever is on PATH or in
        // BRAHMA_APP_PYTHON; a development build may use either.
        assert_eq!(locate_in(Some(&res), false), None);
        assert_eq!(locate_in(None, false), None);
        let py = bundled_python(&res.join("runtime"));
        fs::create_dir_all(py.parent().unwrap()).unwrap();
        fs::write(&py, "").unwrap();
        assert_eq!(locate_in(Some(&res), false).map(|rt| rt.program), Some(py));
        let _ = fs::remove_dir_all(&res);
    }

    #[test]
    fn a_missing_data_folder_is_made_again_and_a_missing_app_says_what_to_do() {
        let dir = env::temp_dir().join(format!("brahma-desktop-rt-gone-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let e = python(dir.join("app/python3"), None, true).command(&dir.join("home"), ["status"]).spawn().unwrap_err();
        assert!(dir.join("home").is_dir());
        assert!(start_error(&e).contains("moved or deleted"), "{e}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn command_sets_the_data_directory_and_sidecar_flag() {
        let rt = python(PathBuf::from("python3"), None, true);
        let c = rt.command(Path::new("/h"), ["status"]);
        let args: Vec<_> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args, ["-I", "-u", "-X", "utf8", "-B", "-m", "brahma.cli", "status"]);
        let env: Vec<_> = c.get_envs().map(|(k, v)| (k.to_string_lossy().into_owned(),
                                                        v.map(|v| v.to_string_lossy().into_owned()))).collect();
        assert!(env.contains(&("BRAHMA_HOME".into(), Some("/h".into()))));
        assert!(env.contains(&("BRAHMA_SIDECAR".into(), Some("1".into()))));
        assert!(env.contains(&("BRAHMA_SUPERVISED".into(), Some("1".into()))));
        assert!(env.contains(&("PYTHONPATH".into(), None)), "the user's PYTHONPATH is removed");
        assert!(env.contains(&("PYTHONDONTWRITEBYTECODE".into(), Some("1".into()))));
    }
}
