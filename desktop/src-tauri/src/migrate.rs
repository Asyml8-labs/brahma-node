// SPDX-License-Identifier: AGPL-3.0-only
//! Moving from the two apps Mybrahma replaces (docs/desktop.md, "Moving from the Brahma app or
//! Mybrahma 0.1.0"): the "Brahma" desktop app (`com.asyml8.brahma`, package 5) and Mybrahma 0.1.0
//! (macOS only). All three share the node's data directory, so keys, models and chats carry over
//! with nothing to copy. At each launch, before it starts a node, Mybrahma:
//!
//!   1. quits a Brahma app that is still running (SIGTERM: it stops its node and exits), and stops a
//!      node any of the three apps left running after a crash or a force quit. The app marks the
//!      nodes it starts (`--mybrahma-node`), so a node someone started by hand from an app's bundled
//!      runtime is left alone, and so are other commands from that runtime (a `models add`
//!      download);
//!   2. takes over the Brahma app's login item: it removes it, and if it was on, Mybrahma's is;
//!   3. says once, in plain words, that it replaces the Brahma app.

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// A command line of a node one of the desktop apps started: `-m brahma.cli run`, with an app's
/// bundled runtime as the program, and the `--mybrahma-node` marker the app passes when it starts
/// its node. The marker, not the bundled runtime alone, makes it the app's: a node someone started
/// by hand from that runtime has no marker and is left alone, and so are other CLI commands from it
/// (a `models add` download, a conversion).
pub fn app_node(cmd: &str) -> bool {
    let words: Vec<&str> = cmd.split_whitespace().collect();
    let runs_node = words.windows(3).any(|w| w == ["-m", "brahma.cli", "run"]);
    // Only a node the app launched carries its marker; a hand-run one is left alone.
    let app_started = words.contains(&"--mybrahma-node");
    from_app_runtime(cmd) && runs_node && app_started
}

/// The program is the Python of an app's bundled runtime.
pub fn from_app_runtime(cmd: &str) -> bool {
    let prog = first_word(cmd);
    prog.contains("mybrahma-python")
        || prog.contains("runtime/python/bin/python3")
        || prog.contains("runtime\\python\\python.exe")
}

/// A command line of the Brahma desktop app's own executable (not its node, not the CLI), where that
/// app was installed: its macOS bundle, its AppImage, the Linux package's /usr/bin/brahma-desktop, or
/// its Windows folder (%LOCALAPPDATA%\Brahma, docs/desktop.md; Program Files\Brahma for a machine-wide
/// install). A program of the same name anywhere else is someone else's and is left alone.
pub fn brahma_app(cmd: &str) -> bool {
    let exe = first_word(cmd);
    let base = exe.rsplit(['/', '\\']).next().unwrap_or(exe);
    let win = exe.to_ascii_lowercase().replace('/', "\\");
    exe.contains("/Brahma.app/Contents/MacOS/")
        || exe == "/usr/bin/brahma-desktop"
        || ((base == "Brahma" || base == "brahma-desktop") && exe.contains("/.mount_Brahma"))
        || ((win.ends_with("\\appdata\\local\\brahma\\brahma.exe") || win.ends_with("\\program files\\brahma\\brahma.exe"))
            && !cmd.contains("brahma.cli"))
}

/// The program part of a command line: a quoted first word, or everything up to the first " -".
fn first_word(cmd: &str) -> &str {
    let cmd = cmd.trim_start();
    if let Some(rest) = cmd.strip_prefix('"') {
        return rest.split('"').next().unwrap_or(rest);
    }
    // Paths may hold spaces ("Application Support"); arguments start with " -" here.
    cmd.split(" -").next().unwrap_or(cmd).trim_end()
}

/// (pid, command line) of every process this user can see.
pub fn processes() -> Vec<(u32, String)> {
    #[cfg(unix)]
    let out = Command::new("ps").args(["-axww", "-o", "pid=,command="]).stderr(Stdio::null()).output();
    #[cfg(windows)]
    let out = {
        use std::os::windows::process::CommandExt;
        Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command",
                   "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"])
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .stderr(Stdio::null())
            .output()
    };
    let Ok(out) = out else { return vec![] };
    parse_processes(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_processes(text: &str) -> Vec<(u32, String)> {
    text.lines()
        .filter_map(|l| {
            let l = l.trim_start();
            let end = l.find(|c: char| !c.is_ascii_digit())?;
            let pid = l[..end].parse().ok()?;
            Some((pid, l[end..].trim().to_string()))
        })
        .collect()
}

/// Quit a running Brahma app and stop every node an app left running. Returns what it stopped,
/// for the node log.
pub fn stop_leftovers(own: u32) -> Vec<String> {
    let mut done = vec![];
    let procs = processes();
    let apps: Vec<_> = procs.iter().filter(|(p, c)| *p != own && brahma_app(c)).collect();
    for (pid, cmd) in &apps {
        end(*pid, cmd, Duration::from_secs(20)); // it stops its own node first (Quit)
        done.push(format!("quit the Brahma app (pid {pid}: {})", short(cmd)));
    }
    let procs = if apps.is_empty() { procs } else { processes() };
    for (pid, cmd) in procs.iter().filter(|(p, c)| *p != own && app_node(c)) {
        end(*pid, cmd, Duration::from_secs(15));
        done.push(format!("stopped a node an app left running (pid {pid}: {})", short(cmd)));
    }
    done
}

fn short(cmd: &str) -> String {
    cmd.chars().take(160).collect()
}

/// SIGTERM, then SIGKILL after `grace`, to the process that showed `cmd` and to the process group it
/// leads; on Windows, the process tree. Each signal goes only while that pid is alive and still shows
/// the same command line, checked right before it is sent (Target::signal), so a pid freed and reused
/// by another program meanwhile is left alone, and so is a group whose leader is gone (its id may be
/// another program's by then).
fn end(pid: u32, cmd: &str, grace: Duration) {
    #[cfg(unix)]
    {
        let Some(t) = Target::find(pid, cmd) else { return };
        t.signal(libc::SIGTERM);
        let t0 = Instant::now();
        while t0.elapsed() < grace && t.alive() {
            thread::sleep(Duration::from_millis(100));
        }
        t.signal(libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        let _ = (cmd, grace);
        crate::node::kill_group(pid);
    }
}

/// The process end() matched by its command line, held as firmly as the platform allows.
///
/// On Linux a pidfd (pidfd_open(2), Linux 5.3) refers to that very process: a signal sent through
/// it never reaches a program that reused the pid, and "alive" through it before and after a ps
/// check proves ps described this process. macOS has no pidfd: there each signal follows a fresh
/// check (alive, same command line), and kill(2) by pid comes a few microseconds after it.
///
/// The group has no such handle anywhere: kill(-pid) goes only after the leader was seen alive,
/// showing its command line and leading its group, just before. What is left is the moment between
/// that check and kill(2): in it the leader would have to exit and be reaped, every other member of
/// the group exit too (while one remains, the group's id cannot be given out again), and a new
/// process get the same id and lead a group of its own. Closing that fully needs a pidfd that can
/// signal a group (PIDFD_SIGNAL_PROCESS_GROUP, Linux 6.9), which neither macOS nor older Linux has.
#[cfg(unix)]
struct Target {
    pid: i32,
    cmd: String,
    #[cfg(target_os = "linux")]
    fd: Option<std::os::fd::OwnedFd>,
}

#[cfg(unix)]
impl Target {
    /// The process `pid` while it is alive and shows `cmd`.
    fn find(pid: u32, cmd: &str) -> Option<Self> {
        let pid = i32::try_from(pid).ok().filter(|p| *p > 1)?;
        let t = Target {
            pid,
            cmd: cmd.to_string(),
            #[cfg(target_os = "linux")]
            fd: pidfd_open(pid), // before the check, so the check vouches for what it refers to
        };
        t.same().then_some(t)
    }

    /// Not reaped yet (a zombie whose parent has not reaped it counts).
    fn alive(&self) -> bool {
        #[cfg(target_os = "linux")]
        if let Some(fd) = &self.fd {
            return pidfd_send_signal(fd, 0);
        }
        // SAFETY: kill(pid, 0) only probes.
        unsafe { libc::kill(self.pid, 0) == 0 }
    }

    /// Alive and still showing the command line it was matched by (a zombie shows another).
    fn same(&self) -> bool {
        self.alive() && command_of(self.pid as u32).as_deref() == Some(self.cmd.as_str()) && self.alive()
    }

    /// `sig` to the process and to the group it leads, each only after a fresh check. False when
    /// nothing was sent: the process is gone or no longer shows its command line.
    fn signal(&self, sig: libc::c_int) -> bool {
        if !self.same() {
            return false;
        }
        // SAFETY: getpgid(2) and kill(2) on the process just checked, and on the group it leads.
        unsafe {
            if libc::getpgid(self.pid) == self.pid && self.alive() {
                libc::kill(-self.pid, sig);
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(fd) = &self.fd {
            pidfd_send_signal(fd, sig);
            return true;
        }
        // SAFETY: kill(2) on the process just checked.
        unsafe {
            libc::kill(self.pid, sig);
        }
        true
    }
}

/// A pidfd for `pid`, or None (before Linux 5.3, or the process is gone).
#[cfg(target_os = "linux")]
fn pidfd_open(pid: i32) -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::{FromRawFd, RawFd};
    // SAFETY: pidfd_open(2) returns a new descriptor, which the OwnedFd then owns, or -1.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    let fd = RawFd::try_from(fd).ok().filter(|fd| *fd >= 0)?;
    Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

/// pidfd_send_signal(2); signal 0 only checks that the process is still there.
#[cfg(target_os = "linux")]
fn pidfd_send_signal(fd: &std::os::fd::OwnedFd, sig: libc::c_int) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: a pidfd this process owns, no siginfo, no flags.
    unsafe { libc::syscall(libc::SYS_pidfd_send_signal, fd.as_raw_fd(), sig, std::ptr::null::<libc::siginfo_t>(), 0) == 0 }
}

/// A process's command line as processes() shows it, or None when it is gone.
#[cfg(unix)]
fn command_of(pid: u32) -> Option<String> {
    let out = Command::new("ps")
        .args(["-ww", "-o", "command=", "-p", &pid.to_string()])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// The Brahma app's login item, as tauri-plugin-autostart made it for the app name "Brahma".
pub fn brahma_login_item(user_home: &Path) -> Option<PathBuf> {
    let p = if cfg!(target_os = "macos") {
        user_home.join("Library/LaunchAgents/Brahma.plist")
    } else if cfg!(target_os = "linux") {
        user_home.join(".config/autostart/Brahma.desktop")
    } else {
        return None;
    };
    p.is_file().then_some(p)
}

/// Remove the Brahma app's login item: true only when there was one and it is gone, so the caller
/// never turns Mybrahma's on beside an old entry that could not be removed (both would start).
pub fn take_login_item(user_home: Option<&Path>) -> bool {
    #[cfg(windows)]
    {
        let _ = user_home;
        use std::os::windows::process::CommandExt;
        const KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
        take_run_value(|verb| {
            let mut args = vec![verb, KEY, "/v", "Brahma"];
            if verb == "delete" {
                args.push("/f");
            }
            Command::new("reg")
                .args(args)
                .creation_flags(0x0800_0000)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }
    #[cfg(not(windows))]
    {
        let Some(p) = user_home.and_then(brahma_login_item) else { return false };
        std::fs::remove_file(p).is_ok()
    }
}

/// The Windows Run value, through `reg(verb)` ("query" or "delete", true on success): taken only
/// when it was there and its deletion succeeded.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn take_run_value(mut reg: impl FnMut(&'static str) -> bool) -> bool {
    reg("query") && reg("delete")
}

/// Traces of the Brahma app or of Mybrahma 0.1.0 on this computer: their settings. The Brahma app
/// kept `desktop.json` in the data directory (Mybrahma marks its own), 0.1.0 kept `settings.json`
/// in its config folder.
pub fn old_app_used(settings: &serde_json::Value, old_config: Option<&Path>) -> bool {
    let brahma_app = settings.get("login_item_set").is_some() && settings.get("app").is_none();
    brahma_app || old_config.is_some_and(|p| p.join("settings.json").is_file())
}

pub const NOTICE: &str = "Mybrahma now replaces the Brahma app and Mybrahma 0.1.0: one app for macOS, \
Windows and Linux. Your keys, models and chats are where they were, and this computer stays in its \
mesh. If the Brahma app is still installed, you can delete it.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_of_the_apps_are_found_and_others_are_not() {
        for c in [
            "/Applications/Brahma.app/Contents/Resources/runtime/python/bin/python3 -I -u -X utf8 -B -m brahma.cli run --mybrahma-node",
            "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -m brahma.cli run --mybrahma-node",
            "/Users/s/Library/Application Support/com.asyml8.mybrahma/bin/mybrahma-python -m brahma.cli run --mybrahma-node",
            "/tmp/.mount_BrahmaX1/usr/lib/Brahma/runtime/python/bin/python3 -I -m brahma.cli run --mybrahma-node",
            r"C:\Users\s\AppData\Local\Brahma\runtime\python\python.exe -I -m brahma.cli run --mybrahma-node",
            r#""C:\Program Files\Mybrahma\runtime\python\python.exe" -I -m brahma.cli run --mybrahma-node"#,
            r"C:\Users\s\AppData\Local\Brahma\runtime\python\python.exe -X utf8 -m brahma.cli run --mybrahma-node", // its UTF-8 child
        ] {
            assert!(app_node(c), "{c}");
        }
        for c in [
            "/Users/s/.brahma/venv/bin/python -m brahma.cli run",          // install.sh's service
            "/usr/bin/python3 -m brahma.cli run --mybrahma-node",          // not an app's runtime
            "/Applications/Mybrahma.app/Contents/MacOS/Mybrahma --hidden", // an app, not a node
            "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -c pass",
            "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -m brahma.client run",
            // A node someone started by hand in a terminal: no marker, so it is left running.
            "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -m brahma.cli run",
            r"C:\Users\s\AppData\Local\Brahma\runtime\python\python.exe -m brahma.cli run",
        ] {
            assert!(!app_node(c), "{c}");
        }
    }

    #[test]
    fn a_hand_run_node_without_the_apps_launch_marker_is_left_alone() {
        let program = "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3";
        assert!(!app_node(&format!("{program} -m brahma.cli run")));
        assert!(app_node(&format!("{program} -m brahma.cli run --mybrahma-node")));
    }

    #[test]
    fn other_cli_commands_from_an_app_runtime_are_not_nodes() {
        // A download or a conversion someone started on purpose: stopping it would lose the work.
        // Even carrying the marker, none of them is a `run`.
        for c in [
            "/Applications/Mybrahma.app/Contents/Resources/runtime/python/bin/python3 -m brahma.cli models add qwen3 --mybrahma-node",
            "/Users/s/Library/Application Support/com.asyml8.mybrahma/bin/mybrahma-python -m brahma.cli models use qwen3 --mybrahma-node",
            r"C:\Users\s\AppData\Local\Brahma\runtime\python\python.exe -I -m brahma.cli models add granite --mybrahma-node",
            "/tmp/.mount_BrahmaX1/usr/lib/Brahma/runtime/python/bin/python3 -I -m brahma.cli status --mybrahma-node",
        ] {
            assert!(!app_node(c), "{c}");
        }
        // The bundled runtime must be the program, not a word somewhere in the arguments.
        assert!(!app_node("/usr/bin/python3 -m brahma.cli run --mybrahma-node --note /x/runtime/python/bin/python3"));
    }

    #[test]
    fn the_brahma_app_is_found_and_mybrahma_is_not() {
        assert!(brahma_app("/Applications/Brahma.app/Contents/MacOS/Brahma --hidden"));
        assert!(brahma_app("/Applications/Brahma.app/Contents/MacOS/brahma-desktop"));
        assert!(brahma_app("/usr/bin/brahma-desktop --hidden"));
        assert!(brahma_app("/tmp/.mount_BrahmaAb12/usr/bin/Brahma"));
        assert!(brahma_app(r#""C:\Users\s\AppData\Local\Brahma\Brahma.exe" --hidden"#));
        assert!(brahma_app(r"C:\Program Files\Brahma\Brahma.exe --hidden"));
        assert!(brahma_app("/tmp/.mount_BrahmaAb12/usr/bin/brahma-desktop"));
        assert!(!brahma_app("/Applications/Mybrahma.app/Contents/MacOS/Mybrahma"));
        assert!(!brahma_app("/home/s/.local/bin/brahma run"), "the CLI");
        assert!(!brahma_app("/Users/s/.brahma/venv/bin/python -m brahma.cli run"));
        assert!(!brahma_app(r"C:\Users\s\AppData\Local\Brahma\runtime\python\python.exe -m brahma.cli run"));
    }

    #[test]
    fn a_program_of_the_same_name_elsewhere_is_not_the_brahma_app() {
        for c in [
            "/home/s/tools/brahma-desktop --hidden",
            "/opt/other/bin/brahma-desktop",
            "/home/s/Brahma",
            r"C:\Games\Brahma\Brahma.exe",
            r"D:\Downloads\Brahma.exe",
            r"C:\Users\s\dev\brahma\target\debug\brahma-desktop.exe",
            r"C:\Users\s\AppData\Local\Other\Brahma.exe",
        ] {
            assert!(!brahma_app(c), "{c}");
        }
    }

    /// A child the test can reap on another thread, so end() sees it go as soon as it exits.
    #[cfg(unix)]
    fn sleeper() -> (u32, std::sync::mpsc::Receiver<std::process::ExitStatus>) {
        use std::os::unix::process::CommandExt;
        let mut c = Command::new("sleep");
        c.arg("30").process_group(0); // a group leader, as the apps start their nodes
        let mut child = c.spawn().unwrap();
        let pid = child.id();
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(child.wait().unwrap());
        });
        (pid, rx)
    }

    #[cfg(unix)]
    #[test]
    fn end_stops_the_process_it_matched() {
        use std::os::unix::process::ExitStatusExt;
        let (pid, exited) = sleeper();
        let cmd = command_of(pid).expect("ps shows it");
        end(pid, &cmd, Duration::from_secs(5));
        let st = exited.recv_timeout(Duration::from_secs(5)).expect("it exited");
        assert_eq!(st.signal(), Some(libc::SIGTERM));
    }

    #[cfg(unix)]
    #[test]
    fn end_leaves_a_pid_that_now_runs_another_command() {
        // As if the matched process had exited and its pid now belonged to another program.
        let (pid, exited) = sleeper();
        end(pid, "/Applications/Brahma.app/Contents/MacOS/Brahma --hidden", Duration::from_millis(200));
        assert!(exited.recv_timeout(Duration::from_millis(500)).is_err(), "an unrelated process was signalled");
        crate::node::kill_group(pid);
        assert!(exited.recv_timeout(Duration::from_secs(5)).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn a_group_whose_leader_exited_after_the_check_is_not_signalled() {
        use std::{io::BufRead, os::unix::process::CommandExt};
        // A leader with a helper in its group, as an app's node with its senses host.
        let mut c = Command::new("sh");
        c.args(["-c", "sleep 30 & echo $!; wait"]).process_group(0).stdout(Stdio::piped());
        let mut leader = c.spawn().unwrap();
        let mut line = String::new();
        std::io::BufReader::new(leader.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let helper: i32 = line.trim().parse().unwrap();
        let pid = leader.id();
        let cmd = command_of(pid).expect("ps shows it");
        let t = Target::find(pid, &cmd).expect("it matches");
        // Between that check and the escalation the leader exits. Left unreaped (a zombie), its pid
        // still names the group, which a signal by group id would still reach.
        // SAFETY: our own child, not reaped yet.
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        let t0 = Instant::now();
        while command_of(pid).as_deref() == Some(cmd.as_str()) && t0.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!t.signal(libc::SIGKILL), "a signal went to a leader that had exited");
        thread::sleep(Duration::from_millis(200));
        // SAFETY: kill(pid, 0) only probes.
        let helper_alive = unsafe { libc::kill(helper, 0) } == 0;
        // SAFETY: the test's own group, ended either way.
        unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
        let _ = leader.wait();
        assert!(helper_alive, "the group of a leader that had exited was signalled");
    }

    #[test]
    fn process_lists_parse() {
        let got = parse_processes("  12 /usr/bin/a -x\n345\t/Applications/Brahma.app/Contents/MacOS/Brahma\nnoise\n");
        assert_eq!(got, vec![(12, "/usr/bin/a -x".into()), (345, "/Applications/Brahma.app/Contents/MacOS/Brahma".into())]);
    }

    #[test]
    fn old_settings_are_recognised() {
        let d = std::env::temp_dir().join(format!("mybrahma-migrate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        assert!(!old_app_used(&serde_json::json!({}), Some(&d)));
        assert!(old_app_used(&serde_json::json!({"login_item_set": true}), None), "the Brahma app's desktop.json");
        assert!(!old_app_used(&serde_json::json!({"login_item_set": true, "app": "mybrahma"}), None));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("settings.json"), "{}").unwrap();
        assert!(old_app_used(&serde_json::json!({}), Some(&d)), "0.1.0's settings");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_run_value_that_could_not_be_deleted_is_not_taken() {
        let mut asked = vec![];
        let delete_fails = |v| {
            asked.push(v);
            v == "query"
        };
        let taken = take_run_value(delete_fails);
        assert!(!taken, "reg delete failed: the old entry is still there");
        assert_eq!(asked, ["query", "delete"]);
        assert!(take_run_value(|_| true));
        let mut asked = vec![];
        let none = |v| {
            asked.push(v);
            false
        };
        assert!(!take_run_value(none), "no old entry: nothing to take");
        assert_eq!(asked, ["query"]);
    }

    #[cfg(unix)]
    #[test]
    fn the_brahma_apps_login_item_is_taken() {
        let d = std::env::temp_dir().join(format!("mybrahma-login-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        assert!(!take_login_item(Some(&d)));
        let rel = if cfg!(target_os = "macos") { "Library/LaunchAgents/Brahma.plist" } else { ".config/autostart/Brahma.desktop" };
        std::fs::create_dir_all(d.join(rel).parent().unwrap()).unwrap();
        std::fs::write(d.join(rel), "x").unwrap();
        assert!(take_login_item(Some(&d)));
        assert!(!d.join(rel).exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
