// SPDX-License-Identifier: AGPL-3.0-only
//! The tray's "Brahma Code": the full-screen coding agent (docs/code.md) in the system's own
//! terminal. It is brahma-expertd's `code` command, which lies beside the runtime's Python.

use std::{
    ffi::OsString,
    io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// brahma-expertd beside the runtime's Python (desktop/runtime/build_runtime.py puts it there).
fn program(python: &Path) -> PathBuf {
    python.with_file_name(if cfg!(windows) {
        "brahma-expertd.exe"
    } else {
        "brahma-expertd"
    })
}

/// Open it, on the data directory `home`: an error is why not.
pub fn open(python: &Path, home: &Path) -> io::Result<()> {
    let program = program(python);
    if !program.is_file() {
        return Err(io::Error::other(format!("no {}", program.display())));
    }
    let mut c = terminal(&program, home)?;
    // it offers the projects opened before; a shell's own folder tells it nothing here
    if let Some(user) = crate::home::user_home().filter(|h| h.is_dir()) {
        c.current_dir(user);
    }
    let mut child = c.stdin(Stdio::null()).spawn()?;
    std::thread::spawn(move || child.wait()); // no zombie on Unix
    Ok(())
}

/// Terminal opens a script; it takes no command to run.
#[cfg(target_os = "macos")]
fn terminal(program: &Path, home: &Path) -> io::Result<Command> {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = home.join("code");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("Brahma Code.command");
    std::fs::write(&path, script(program, home))?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))?;
    let mut c = Command::new("/usr/bin/open");
    c.args(["-a", "Terminal"]).arg(path);
    Ok(c)
}

#[cfg(any(target_os = "macos", all(test, unix)))]
fn script(program: &Path, home: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt as _;
    let quoted = |p: &Path| {
        let mut out = vec![b'\''];
        for &b in p.as_os_str().as_bytes() {
            match b {
                b'\'' => out.extend(b"'\\''"),
                b => out.push(b),
            }
        }
        out.push(b'\'');
        out
    };
    [
        b"#!/bin/sh\nBRAHMA_HOME=".to_vec(),
        quoted(home),
        b" exec ".to_vec(),
        quoted(program),
        b" code\n".to_vec(),
    ]
    .concat()
}

/// A console of its own (Windows Terminal, where that is the default).
#[cfg(windows)]
fn terminal(program: &Path, home: &Path) -> io::Result<Command> {
    use std::os::windows::process::CommandExt as _;
    const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
    let mut c = Command::new(program);
    c.arg("code")
        .env("BRAHMA_HOME", home)
        .creation_flags(CREATE_NEW_CONSOLE);
    Ok(c)
}

/// Terminals, and what each wants before a command. The desktop's own choice comes first.
#[cfg(target_os = "linux")]
const TERMINALS: [(&str, &[&str]); 11] = [
    ("xdg-terminal-exec", &[]),
    ("x-terminal-emulator", &["-e"]),
    ("gnome-terminal", &["--"]),
    ("kgx", &["--"]),
    ("konsole", &["-e"]),
    ("xfce4-terminal", &["-x"]),
    ("ptyxis", &["--"]),
    ("kitty", &[]),
    ("alacritty", &["-e"]),
    ("foot", &[]),
    ("xterm", &["-e"]),
];

/// What the AppImage sets for its own libraries: a terminal that inherits it can fail to start.
#[cfg(target_os = "linux")]
const APPIMAGE: [&str; 12] = [
    "LD_LIBRARY_PATH",
    "GDK_PIXBUF_MODULE_FILE",
    "GIO_MODULE_DIR",
    "GIO_EXTRA_MODULES",
    "GSETTINGS_SCHEMA_DIR",
    "GTK_DATA_PREFIX",
    "GTK_EXE_PREFIX",
    "GTK_IM_MODULE_FILE",
    "GTK_PATH",
    "GTK_THEME",
    "PYTHONHOME",
    "PYTHONPATH",
];

#[cfg(target_os = "linux")]
fn terminal(program: &Path, home: &Path) -> io::Result<Command> {
    let found = TERMINALS
        .iter()
        .find_map(|(name, before)| Some((crate::runtime::which(name)?, *before)));
    let (terminal, before) = found.ok_or_else(|| io::Error::other("no terminal program found"))?;
    let mut c = Command::new(terminal);
    c.args(before).args(command(program, home));
    if std::env::var_os("APPIMAGE").is_some() {
        for name in APPIMAGE {
            c.env_remove(name);
        }
    }
    Ok(c)
}

/// The command with its variable in it: a terminal that is open already runs it in its own environment.
#[cfg(target_os = "linux")]
fn command(program: &Path, home: &Path) -> [OsString; 4] {
    let mut set = OsString::from("BRAHMA_HOME=");
    set.push(home);
    ["env".into(), set, program.into(), "code".into()]
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn it_runs_the_program_beside_python_on_the_apps_data() {
        assert_eq!(
            program(Path::new("/r/python/bin/python3")),
            Path::new("/r/python/bin/brahma-expertd")
        );
        let e = open(Path::new("/no/python3"), Path::new("/h")).unwrap_err();
        assert!(e.to_string().contains("brahma-expertd"), "{e}");
    }

    /// The script macOS's Terminal runs, run here with a program that says what it got.
    #[test]
    fn the_script_survives_spaces_and_quotes() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = std::env::temp_dir().join(format!("brahma code's {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let told = dir.join("told");
        std::fs::write(&told, "#!/bin/sh\necho \"$BRAHMA_HOME|$*\"\n").unwrap();
        std::fs::set_permissions(&told, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = dir.join("x.command");
        std::fs::write(&path, script(&told, &dir.join("$HOME"))).unwrap();
        let out = Command::new("sh").arg(&path).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{}/$HOME|code\n", dir.display())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
