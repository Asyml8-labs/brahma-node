// SPDX-License-Identifier: AGPL-3.0-only
//! "Brahma Code" in the menus and the chat: the full-screen coding agent (docs/code.md) in the
//! system's own terminal. It is brahma-expertd's `code` command, which lies beside the runtime's
//! Python. On macOS also "Set Up the brahma Command": the CLI by name in Terminal.

#[cfg(any(target_os = "macos", all(test, unix)))]
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::ffi::OsString;
use std::{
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
    std::fs::write(&path, script(home, &[program.as_os_str()], "code"))?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))?;
    let mut c = Command::new("/usr/bin/open");
    c.args(["-a", "Terminal"]).arg(path);
    Ok(c)
}

/// A script that runs `command`, each word quoted, then `rest` as shell text, on the data directory `home`.
#[cfg(any(target_os = "macos", all(test, unix)))]
fn script(home: &Path, command: &[&OsStr], rest: &str) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt as _;
    let quoted = |word: &OsStr| {
        let mut out = vec![b'\''];
        for &b in word.as_bytes() {
            match b {
                b'\'' => out.extend(b"'\\''"),
                b => out.push(b),
            }
        }
        out.push(b'\'');
        out
    };
    let mut out = [
        b"#!/bin/sh\nBRAHMA_HOME=".to_vec(),
        quoted(home.as_os_str()),
        b" exec".to_vec(),
    ]
    .concat();
    for word in command {
        out.push(b' ');
        out.extend(quoted(word));
    }
    out.extend(format!(" {rest}\n").as_bytes());
    out
}

/// The line that marks a command this app wrote, which it may write again.
#[cfg(any(target_os = "macos", all(test, unix)))]
const OURS: &str = "# Written by the Mybrahma app.\n";

/// `brahma` in ~/.local/bin, where install.sh puts it too, and that directory on the PATH of the
/// person's shell. The answer is what to tell them.
#[cfg(any(target_os = "macos", all(test, unix)))]
pub fn set_up_command(
    rt: &crate::runtime::Runtime,
    home: &Path,
    user: &Path,
    shell: &str,
) -> io::Result<String> {
    use std::os::unix::fs::PermissionsExt as _;
    // A mounted .dmg, or the copy macOS runs an app from before it is moved: gone after this launch.
    let place = rt.python.to_string_lossy();
    if place.starts_with("/Volumes/") || place.contains("/AppTranslocation/") {
        return Err(io::Error::other(
            "move Mybrahma to the Applications folder and open it from there first",
        ));
    }
    let bin = user.join(".local").join("bin");
    let path = bin.join("brahma");
    // symlink_metadata: a link whose target is gone is someone's too
    if path.symlink_metadata().is_ok()
        && !std::fs::read_to_string(&path).is_ok_and(|t| t.contains(OURS))
    {
        return Err(io::Error::other(format!(
            "{} is there already, from another install",
            path.display()
        )));
    }
    std::fs::create_dir_all(&bin)?;
    let mut command = vec![rt.python.as_os_str()];
    command.extend(rt.prefix.iter().map(|a| a.as_os_str()));
    let mut text = script(home, &command, "\"$@\"");
    text.splice(10..10, OURS.bytes()); // after the #!/bin/sh line
    std::fs::write(&path, text)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))?;
    Ok(if on_path(user, shell)? {
        "Open a new Terminal window and type: brahma code".into()
    } else {
        format!(
            "The command is {}. Add its folder to your shell's PATH to use it by name.",
            path.display()
        )
    })
}

/// ~/.local/bin on the PATH of new terminal windows: a line at the end of the shell's login file,
/// unless one of its files has the directory already. False for a shell this doesn't know.
#[cfg(any(target_os = "macos", all(test, unix)))]
fn on_path(user: &Path, shell: &str) -> io::Result<bool> {
    use std::io::Write as _;
    // the first is the one to write where none of a login shell's files is there
    let (login, others): (&[&str], &[&str]) = match shell.rsplit('/').next() {
        Some("zsh") => (&[".zprofile"], &[".zshrc", ".zshenv", ".zlogin"]),
        // bash reads the first of these only
        Some("bash") => (&[".bash_profile", ".bash_login", ".profile"], &[]),
        _ => return Ok(false),
    };
    let has = |name: &&str| {
        std::fs::read_to_string(user.join(name)).is_ok_and(|t| {
            t.lines()
                .any(|l| l.contains(".local/bin") && !l.trim_start().starts_with('#'))
        })
    };
    let file = login
        .iter()
        .find(|n| user.join(n).exists())
        .unwrap_or(&login[0]);
    if has(file) || others.iter().any(has) {
        return Ok(true);
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(user.join(file))?;
    f.write_all(b"\n# Added by the Mybrahma app, for the brahma command\nexport PATH=\"$HOME/.local/bin:$PATH\"\n")?;
    Ok(true)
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
        std::fs::write(
            &path,
            script(&dir.join("$HOME"), &[told.as_os_str()], "code"),
        )
        .unwrap();
        let out = Command::new("sh").arg(&path).output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{}/$HOME|code\n", dir.display())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Set up in a home of its own, then typed by name in a login shell.
    #[test]
    fn the_command_works_in_a_new_shell() {
        use std::os::unix::fs::PermissionsExt as _;
        let user = std::env::temp_dir().join(format!("brahma's command {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&user);
        let python = user.join("My Apps/python3");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, "#!/bin/sh\necho \"$BRAHMA_HOME|$#|$*\"\n").unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();
        let rt = |python: &Path| crate::runtime::Runtime {
            program: "/not/this/one".into(),
            python: python.into(),
            prefix: vec!["-m".into(), "brahma.cli".into()],
            dir: None,
            bundled: true,
        };
        std::fs::write(user.join(".profile"), "# ~/.local/bin is not here\nMINE=1").unwrap();
        for _ in 0..2 {
            // the second time writes the command again and leaves the profile alone
            let said =
                set_up_command(&rt(&python), Path::new("/data"), &user, "/bin/bash").unwrap();
            assert!(said.contains("brahma code"), "{said}");
        }
        let profile = std::fs::read_to_string(user.join(".profile")).unwrap();
        assert!(
            profile.starts_with("# ~/.local/bin is not here\nMINE=1\n"),
            "{profile}"
        );
        assert_eq!(profile.matches("export PATH").count(), 1);
        assert!(
            !user.join(".bash_profile").exists(),
            "it would hide .profile from bash"
        );
        let out = Command::new("bash")
            .args(["-lc", "brahma code 'a b'"])
            .env("HOME", &user)
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "/data|4|-m brahma.cli code a b\n"
        );

        // zsh: a new login file; one that has the directory already is left alone
        assert!(on_path(&user, "/bin/zsh").unwrap());
        assert!(std::fs::read_to_string(user.join(".zprofile"))
            .unwrap()
            .contains("export PATH"));
        std::fs::remove_file(user.join(".zprofile")).unwrap();
        std::fs::write(user.join(".zshrc"), "path+=~/.local/bin\n").unwrap();
        assert!(on_path(&user, "/bin/zsh").unwrap());
        assert!(!user.join(".zprofile").exists());
        // a shell it doesn't know: the path to type
        let said = set_up_command(&rt(&python), Path::new("/data"), &user, "/opt/fish").unwrap();
        assert!(said.contains(".local/bin/brahma"), "{said}");

        // a disk image, and another install's command
        for place in [
            "/Volumes/Mybrahma/python3",
            "/private/var/folders/x/AppTranslocation/y/python3",
        ] {
            let e = set_up_command(&rt(Path::new(place)), Path::new("/data"), &user, "/bin/zsh")
                .unwrap_err();
            assert!(e.to_string().contains("Applications"), "{e}");
        }
        let theirs = user.join(".local/bin/brahma");
        std::fs::remove_file(&theirs).unwrap();
        std::os::unix::fs::symlink("/gone/venv/bin/mybrahma", &theirs).unwrap();
        let e = set_up_command(&rt(&python), Path::new("/data"), &user, "/bin/zsh").unwrap_err();
        assert!(e.to_string().contains("another install"), "{e}");
        assert!(
            theirs.symlink_metadata().unwrap().is_symlink(),
            "left as it was"
        );
        let _ = std::fs::remove_dir_all(&user);
    }
}
