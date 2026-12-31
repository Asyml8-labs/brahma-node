// SPDX-License-Identifier: AGPL-3.0-only
//! The node as the app's child process: start `brahma run`, notice when its chat is up, restart it
//! after a crash, and stop it on Pause or Quit.
//!
//! The node prints `chat: http://127.0.0.1:<port>/chat` once its dashboard serves
//! (brahma/dashboard.py). That line is the "up" signal: the app then opens the node's pages and,
//! once per launch, plays the startup sound.

use std::{
    collections::VecDeque,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

/// The port in a node's `chat: http://127.0.0.1:<port>/chat` line (with or without a trailing
/// note), or None for any other line.
pub fn parse_chat_line(line: &str) -> Option<u16> {
    let rest = line.trim().strip_prefix("chat: http://127.0.0.1:")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !rest[digits.len()..].starts_with("/chat") {
        return None;
    }
    digits.parse().ok().filter(|p| *p != 0)
}

/// A dashboard that already serves this data directory (an install.sh or install.ps1 service): its
/// launch record (brahma/auth/local.py) is this user's own and private, as the CLI wants it, names
/// this port and a live process, and the server on the port knows the record's secret: it answers a
/// request with that secret and refuses one with another secret of the same shape. After a crash
/// leaves the record behind, another program that took the port fails this, and the app starts its
/// own node instead of adopting that program.
pub fn running_dashboard(launch_record: &Path, port: u16) -> bool {
    let Some(secret) = launch_secret(launch_record, port) else { return false };
    let decoy = decoy(&secret);
    // In a random order, so a server that does not know the secret cannot tell them apart by turn.
    let (first, second) = if random() & 1 == 0 { (&secret, &decoy) } else { (&decoy, &secret) };
    let Some(a) = dashboard_status(port, first) else { return false }; // no HTTP reply: no second wait
    let (a, b) = (Some(a), dashboard_status(port, second));
    let (right, wrong) = if first == &secret { (a, b) } else { (b, a) };
    matches!(right, Some(200..=299)) && matches!(wrong, Some(401 | 403))
}

/// The secret in a launch record that holds up: owned by this user and readable by no one else
/// (brahma/auth/local.py, read()), for this port, written by a process that is still alive.
fn launch_secret(record: &Path, port: u16) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = fs::metadata(record).ok()?;
        // SAFETY: getuid(2) cannot fail.
        if m.uid() != unsafe { libc::getuid() } || m.mode() & 0o077 != 0 {
            return None;
        }
    }
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(record).ok()?).ok()?;
    let secret = v.get("secret")?.as_str()?;
    let ok = v.get("port")?.as_u64()? == u64::from(port)
        && !secret.is_empty()
        && secret.bytes().all(|b| b.is_ascii_graphic()) // it goes in a header
        && process_alive(v.get("pid")?.as_u64()?);
    ok.then(|| secret.to_string())
}

/// The process exists and belongs to this user (Unix); elsewhere, not checked.
fn process_alive(pid: u64) -> bool {
    #[cfg(unix)]
    {
        // SAFETY: kill(pid, 0) only probes; it fails for another user's process.
        i32::try_from(pid).is_ok_and(|p| p > 1 && unsafe { libc::kill(p, 0) } == 0)
    }
    #[cfg(not(unix))]
    {
        pid > 0
    }
}

/// Whether the running dashboard is of an older version than this app: an install.sh service from
/// before the app. One that doesn't say its version is not taken for older.
pub fn older_dashboard(launch_record: &Path, port: u16) -> bool {
    let Some(secret) = launch_secret(launch_record, port) else { return false };
    let Some((200, body)) = dashboard_get(port, &secret, "/api/info") else { return false };
    let theirs = body.split_once("\"software\"").and_then(|(_, rest)| rest.split('"').nth(1));
    matches!((theirs.and_then(version), version(env!("CARGO_PKG_VERSION"))), (Some(a), Some(b)) if a < b)
}

/// How long nobody has used the node on `port` (brahma/updateweb.py, /api/idle). None: something runs
/// there now, or it gave no answer to count on.
pub fn idle(launch_record: &Path, port: u16) -> Option<Duration> {
    let secret = launch_secret(launch_record, port)?;
    let (200, reply) = dashboard_get(port, &secret, "/api/idle")? else { return None };
    idle_said(&reply)
}

fn idle_said(reply: &str) -> Option<Duration> {
    let v: serde_json::Value = serde_json::from_str(reply.get(reply.find('{')?..=reply.rfind('}')?)?).ok()?;
    let nothing_runs = v.get("busy")?.as_array()?.is_empty();
    nothing_runs.then(|| Duration::try_from_secs_f64(v.get("idle_s")?.as_f64()?).ok())?
}

/// 0.5.1237b as [0, 5, 1237].
fn version(v: &str) -> Option<[u32; 3]> {
    let n: Vec<u32> = v.trim_end_matches(char::is_alphabetic).split('.').map_while(|x| x.parse().ok()).collect();
    n.try_into().ok()
}

/// The HTTP status the dashboard on `port` gives a CLI request with `secret`, or None when nothing
/// answers like an HTTP server.
fn dashboard_status(port: u16, secret: &str) -> Option<u16> {
    dashboard_get(port, secret, "/api/capabilities").map(|(status, _)| status)
}

/// The status and the rest of the reply (headers too) to a CLI request (X-Brahma-Local) for `path`.
fn dashboard_get(port: u16, secret: &str, path: &str) -> Option<(u16, String)> {
    let mut s = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(400)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(3))).ok()?;
    write!(s, "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Brahma-Local: {secret}\r\n\
               Connection: close\r\n\r\n").ok()?;
    let mut r = BufReader::new(s.take(1 << 20));
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let mut rest = Vec::new();
    let _ = r.read_to_end(&mut rest); // all of it, so the server can finish its reply
    let mut words = line.split_whitespace();
    words.next().filter(|v| v.starts_with("HTTP/1."))?;
    Some((words.next()?.parse().ok()?, String::from_utf8_lossy(&rest).into_owned()))
}

/// A random string as long as `like`, from the alphabet of the node's secrets (token_urlsafe).
fn decoy(like: &str) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let n = like.len().max(1);
    loop {
        let mut out = String::with_capacity(n + 10);
        while out.len() < n {
            let mut x = random();
            for _ in 0..10 {
                out.push(ABC[(x % 64) as usize] as char);
                x /= 64;
            }
        }
        out.truncate(n);
        if out != like {
            return out;
        }
    }
}

/// 64 unpredictable bits: each RandomState has its own keys, which std seeds from the operating
/// system's random source.
fn random() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u8(0);
    h.finish()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// One line of the node's output.
    Line(String),
    /// The chat answers on this port (again, after a restart or a model switch).
    Up(u16),
    /// The node stopped. `restarting`: the supervisor starts it again after a pause.
    Exited { code: Option<i32>, restarting: bool },
    /// It kept failing; the last lines of its output.
    GaveUp(String),
}

type Handler = dyn Fn(Event) + Send + Sync;
type Maker = dyn Fn() -> Command + Send + Sync;

/// Restarts within this long of a start count as quick failures.
const QUICK: Duration = Duration::from_secs(60);
const MAX_QUICK_FAILURES: u32 = 4;
const TAIL_LINES: usize = 80;
/// The node asks to be started again at once: a model switch on Windows (brahma/winservice.py).
const RESTART_EXIT: i32 = 75;
/// How long the monitor waits, after the node exits, for the rest of its output.
const READERS_WAIT: Duration = Duration::from_secs(2);
/// How long what is left of the node's process group (a senses host) has, after the node exits,
/// to finish on SIGTERM before SIGKILL ends it.
const GROUP_GRACE: Duration = Duration::from_secs(2);

struct State {
    want: bool,
    child: Option<Child>,
    /// A monitor thread is running for the current start.
    monitoring: bool,
    /// How many times stop() ran. A monitor that sees it change while its node ran knows the exit
    /// was asked for, so a start() since then is a fresh start, not a restart after a failure.
    stops: u64,
    tail: VecDeque<String>,
}

pub struct Supervisor {
    make: Box<Maker>,
    on: Box<Handler>,
    log: Option<PathBuf>,
    state: Mutex<State>,
    changed: Condvar,
    backoff: Vec<Duration>,
    stop_grace: Duration,
}

impl Supervisor {
    pub fn new(make: Box<Maker>, on: Box<Handler>, log: Option<PathBuf>) -> Arc<Self> {
        Arc::new(Self {
            make,
            on,
            log,
            state: Mutex::new(State { want: false, child: None, monitoring: false, stops: 0, tail: VecDeque::new() }),
            changed: Condvar::new(),
            backoff: vec![Duration::from_secs(2), Duration::from_secs(5), Duration::from_secs(20)],
            stop_grace: Duration::from_secs(15),
        })
    }

    #[cfg(test)]
    fn quick(self: Arc<Self>) -> Arc<Self> {
        let mut s = Arc::try_unwrap(self).ok().expect("unshared");
        s.backoff = vec![Duration::from_millis(50)];
        s.stop_grace = Duration::from_secs(3);
        Arc::new(s)
    }

    #[cfg(test)]
    fn running(&self) -> bool {
        self.state.lock().unwrap().want
    }

    pub fn tail(&self) -> String {
        self.state.lock().unwrap().tail.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    /// Start the node (no-op when it is already wanted). A monitor that is still running checks
    /// `want` again before it ends, so it starts the node again.
    pub fn start(self: &Arc<Self>) {
        let mut st = self.state.lock().unwrap();
        st.want = true;
        if st.monitoring {
            return;
        }
        st.monitoring = true;
        drop(st);
        let me = Arc::clone(self);
        thread::spawn(move || me.monitor());
    }

    /// Stop the node and wait for it to exit: SIGTERM to its process group first on macOS and
    /// Linux, so it leaves its mesh cleanly, then SIGKILL to the group after the grace period. Once
    /// the node is gone, the monitor gives what is left of the group (a senses host) GROUP_GRACE
    /// to finish before SIGKILL, and this waits for that too. On Windows the process tree is ended at
    /// once, as the Task Scheduler supervisor does (brahma/winservice.py).
    ///
    /// A start() while this waits wins: stop() still ends the child it found, then returns without
    /// waiting for the monitor, which carries on and starts the node again.
    pub fn stop(&self) {
        let mut st = self.state.lock().unwrap();
        st.want = false;
        st.stops += 1;
        self.changed.notify_all();
        let pid = st.child.as_ref().map(Child::id);
        if let Some(c) = st.child.as_mut() {
            terminate(c);
        }
        let deadline = Instant::now() + self.stop_grace;
        // Wait for the child found above only. A later start() may bring up a new one, not ours to end.
        while pid.is_some() && st.child.as_ref().map(Child::id) == pid {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                if let Some(c) = st.child.as_mut() {
                    kill_group(c.id());
                    let _ = c.kill();
                }
                break;
            }
            st = self.changed.wait_timeout(st, left.min(Duration::from_millis(200))).unwrap().0;
        }
        // The group's stragglers, such as a senses host, are the monitor's (end_group): they got
        // SIGTERM above and have GROUP_GRACE after the node exits before SIGKILL.
        while st.monitoring && !st.want {
            st = self.changed.wait_timeout(st, Duration::from_millis(100)).unwrap().0;
        }
    }

    fn line(&self, text: String, log: &mut Option<fs::File>) {
        if let Some(f) = log.as_mut() {
            let _ = writeln!(f, "{text}");
        }
        {
            let mut st = self.state.lock().unwrap();
            if st.tail.len() == TAIL_LINES {
                st.tail.pop_front();
            }
            st.tail.push_back(text.clone());
        }
        if let Some(port) = parse_chat_line(&text) {
            (self.on)(Event::Up(port));
        }
        (self.on)(Event::Line(text));
    }

    fn open_log(&self) -> Option<fs::File> {
        let p = self.log.as_ref()?;
        if let Some(d) = p.parent() {
            let _ = fs::create_dir_all(d);
        }
        OpenOptions::new().create(true).append(true).open(p).ok()
    }

    /// Every way out goes through the check at the top of the loop, which looks at `want` and clears
    /// `monitoring` under one lock. A start() can then never find a monitor that is about to end
    /// (and return, leaving the node stopped): either this monitor sees `want` and starts the node
    /// again, or start() sees no monitor and starts a new one.
    fn monitor(self: Arc<Self>) {
        let mut quick_failures = 0u32;
        loop {
            {
                let mut st = self.state.lock().unwrap();
                if !st.want {
                    st.monitoring = false;
                    self.changed.notify_all();
                    return;
                }
            }
            let started = Instant::now();
            let mut cmd = (self.make)();
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let msg = crate::runtime::start_error(&e);
                    self.line(msg.clone(), &mut self.open_log());
                    self.state.lock().unwrap().want = false;
                    (self.on)(Event::GaveUp(msg));
                    continue; // ends the monitor, unless start() asked again meanwhile
                }
            };
            let readers: Vec<_> = [child.stdout.take().map(|o| Box::new(o) as Box<dyn Read + Send>),
                                   child.stderr.take().map(|e| Box::new(e) as Box<dyn Read + Send>)]
                .into_iter()
                .flatten()
                .map(|r| {
                    let me = Arc::clone(&self);
                    thread::spawn(move || {
                        let mut log = me.open_log();
                        for l in BufReader::new(r).lines() {
                            match l {
                                Ok(l) => me.line(l, &mut log),
                                Err(_) => break,
                            }
                        }
                    })
                })
                .collect();
            let pid = child.id();
            let stops = {
                let mut st = self.state.lock().unwrap();
                st.child = Some(child);
                if !st.want {
                    // stop() ran between the spawn and here
                    if let Some(c) = st.child.as_mut() {
                        terminate(c);
                    }
                }
                st.stops
            };
            let code = loop {
                let mut st = self.state.lock().unwrap();
                match st.child.as_mut().map(|c| c.try_wait()) {
                    Some(Ok(Some(status))) => {
                        st.child = None;
                        self.changed.notify_all();
                        break status.code();
                    }
                    Some(Ok(None)) => {}
                    _ => {
                        st.child = None;
                        self.changed.notify_all();
                        break None;
                    }
                }
                drop(st);
                thread::sleep(Duration::from_millis(150));
            };
            // What is left of its process group (a senses host) holds its stdout and stderr open:
            // end it, or the readers never see the end of the output. SIGTERM first, so it can finish
            // its work (stop() sent that already when the exit was asked for), and SIGKILL only to
            // what is still there after GROUP_GRACE. Then wait for the readers a short while only; a
            // reader still blocked is left to finish on its own.
            #[cfg(unix)]
            {
                let asked = self.state.lock().unwrap().stops != stops;
                end_group(pid, !asked, GROUP_GRACE);
            }
            #[cfg(not(unix))]
            let _ = pid; // there the pid may be another process's by now
            let deadline = Instant::now() + READERS_WAIT;
            for r in readers {
                while !r.is_finished() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(20));
                }
                if r.is_finished() {
                    let _ = r.join();
                }
            }
            let (want, stopped) = {
                let st = self.state.lock().unwrap();
                (st.want, st.stops != stops)
            };
            if !want {
                (self.on)(Event::Exited { code, restarting: false });
                quick_failures = 0;
                continue; // ends the monitor, unless start() asked again meanwhile
            }
            if stopped {
                // stop() ended it and start() asked for it again (Pause, then Resume, while it shut
                // down): start it at once, and do not count it as a failure.
                (self.on)(Event::Exited { code, restarting: true });
                quick_failures = 0;
                continue;
            }
            if code == Some(RESTART_EXIT) && started.elapsed() >= QUICK {
                // A model switch: start again at once. One asked for soon after a start counts as a
                // quick failure below, so a node that always exits 75 backs off and gives up.
                (self.on)(Event::Exited { code, restarting: true });
                quick_failures = 0;
                continue;
            }
            quick_failures = if started.elapsed() < QUICK { quick_failures + 1 } else { 1 };
            if quick_failures > MAX_QUICK_FAILURES {
                self.state.lock().unwrap().want = false;
                (self.on)(Event::Exited { code, restarting: false });
                (self.on)(Event::GaveUp(self.tail()));
                quick_failures = 0;
                continue; // ends the monitor, unless start() asked again meanwhile
            }
            (self.on)(Event::Exited { code, restarting: true });
            let pause = self.backoff[(quick_failures as usize - 1).min(self.backoff.len() - 1)];
            let st = self.state.lock().unwrap();
            // Wake on a stop() too, not only on want turning false: after Pause and then Resume during
            // the wait, want is true again, and the node starts at once instead of after the pause.
            let stops = st.stops;
            let st = self.changed.wait_timeout_while(st, pause, |s| s.want && s.stops == stops).unwrap().0;
            if st.stops != stops {
                quick_failures = 0; // a fresh start, not a restart after a failure
            }
        }
    }
}

/// SIGTERM to the child's process group (runtime.rs starts every command as a group leader), and
/// to the child itself in case it is not one; on Windows, the process tree.
pub fn terminate(c: &mut Child) {
    #[cfg(unix)]
    {
        if let Ok(pid) = i32::try_from(c.id()) {
            // SAFETY: kill(2) with a pid we spawned and have not reaped yet, and its group.
            unsafe {
                libc::kill(-pid, libc::SIGTERM);
                libc::kill(pid, libc::SIGTERM);
            }
            return;
        }
    }
    #[cfg(windows)]
    {
        end_tree(c.id());
    }
    let _ = c.kill();
}

/// SIGKILL to a process group this app started (its leader's pid); on Windows, the process tree.
pub fn kill_group(pid: u32) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(pid) {
        if pid > 1 {
            // SAFETY: kill(2) on a process group the app made; ESRCH when it is gone already.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    end_tree(pid);
}

/// The rest of the process group of a node that has exited and been reaped (its leader's pid): SIGTERM
/// when `term`, then SIGKILL to whatever is still there once `grace` has passed. While a member
/// remains, the group's id cannot be given to another group, and a probe that finds the group empty
/// ends the wait, so the signals reach only this group.
#[cfg(unix)]
fn end_group(pid: u32, term: bool, grace: Duration) {
    let Ok(id) = i32::try_from(pid) else { return };
    if id <= 1 {
        return;
    }
    // SAFETY: kill(-id, 0) only probes; ESRCH once no process is left in the group.
    let there = || unsafe { libc::kill(-id, 0) } == 0;
    if term && there() {
        // SAFETY: SIGTERM to the group of a node this app started, just seen non-empty.
        unsafe {
            libc::kill(-id, libc::SIGTERM);
        }
    }
    let deadline = Instant::now() + grace;
    while there() {
        if Instant::now() >= deadline {
            kill_group(pid);
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(windows)]
fn end_tree(pid: u32) {
    use std::os::windows::process::CommandExt;
    let _ = Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn only_a_node_that_says_nothing_runs_is_idle() {
        let said = |body: &str| idle_said(&format!("Content-Type: application/json\r\n\r\n{body}"));
        assert_eq!(said(r#"{"idle_s": 301.5, "busy": []}"#), Some(Duration::from_millis(301_500)));
        assert_eq!(said(r#"{"idle_s": 900, "busy": ["agent"]}"#), None);
        for other in ["", "{", r#"{"error": "not found"}"#, r#"{"idle_s": -1, "busy": []}"#, r#"{"idle_s": 9}"#] {
            assert_eq!(said(other), None, "{other}");
        }
    }

    #[test]
    fn chat_line() {
        assert_eq!(parse_chat_line("chat: http://127.0.0.1:8077/chat"), Some(8077));
        assert_eq!(parse_chat_line("chat: http://127.0.0.1:8078/chat (port 8077 was busy)"), Some(8078));
        assert_eq!(parse_chat_line("  chat: http://127.0.0.1:9000/chat\r"), Some(9000));
        assert_eq!(parse_chat_line("chat: http://127.0.0.1:8077/network"), None);
        assert_eq!(parse_chat_line("chat: http://10.0.0.2:8077/chat"), None);
        assert_eq!(parse_chat_line("chat: http://127.0.0.1:99999/chat"), None);
        assert_eq!(parse_chat_line("Brahma node 3 starting"), None);
    }

    fn sh(script: &'static str) -> Box<Maker> {
        Box::new(move || {
            let mut c = Command::new("sh");
            c.arg("-c").arg(script);
            c
        })
    }

    fn collect() -> (Box<Handler>, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        (Box::new(move |e| {
            let _ = tx.lock().unwrap().send(e);
        }), rx)
    }

    fn wait_for(rx: &mpsc::Receiver<Event>, want: impl Fn(&Event) -> bool) -> Vec<Event> {
        let mut seen = vec![];
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Ok(e) = rx.recv_timeout(Duration::from_millis(100)) {
                let hit = want(&e);
                seen.push(e);
                if hit {
                    return seen;
                }
            }
        }
        panic!("timed out; saw {seen:?}");
    }

    #[test]
    fn up_then_stop_terminates_and_logs() {
        let log = std::env::temp_dir().join(format!("brahma-desktop-node-{}.log", std::process::id()));
        let _ = fs::remove_file(&log);
        let (on, rx) = collect();
        // `exec` so SIGTERM reaches the sleeping process; the trap proves it was SIGTERM, not a kill.
        let s = Supervisor::new(sh("echo starting; echo 'chat: http://127.0.0.1:47555/chat'; \
                                    trap 'echo got-term; exit 0' TERM; while :; do sleep 0.1; done"),
                                on, Some(log.clone())).quick();
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47555));
        assert!(s.running());
        s.stop();
        let seen = wait_for(&rx, |e| matches!(e, Event::Exited { restarting: false, .. }));
        assert!(!s.running());
        assert!(seen.iter().any(|e| *e == Event::Line("got-term".into())) || s.tail().contains("got-term"),
                "the node got SIGTERM: {seen:?} / {}", s.tail());
        let text = fs::read_to_string(&log).unwrap();
        assert!(text.contains("starting") && text.contains("chat: http://127.0.0.1:47555/chat"));
        let _ = fs::remove_file(&log);
    }

    #[test]
    fn stop_ends_the_whole_process_group() {
        let (on, rx) = collect();
        let marker = std::env::temp_dir().join(format!("mybrahma-grandchild-{}", std::process::id()));
        let _ = fs::remove_file(&marker);
        // A node that starts a helper (as the senses host is) and ignores SIGTERM in that helper.
        let script: &'static str = Box::leak(format!(
            "(trap '' TERM; while :; do sleep 0.1; done) & echo $! > {m}; echo 'chat: http://127.0.0.1:47557/chat'; \
             trap 'exit 0' TERM; while :; do sleep 0.1; done", m = marker.display()).into_boxed_str());
        let s = Supervisor::new(Box::new(move || {
            let mut c = Command::new("sh");
            c.arg("-c").arg(script);
            {
                use std::os::unix::process::CommandExt;
                c.process_group(0); // as runtime.rs starts it
            }
            c
        }), on, None).quick();
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47557));
        let helper: i32 = fs::read_to_string(&marker).unwrap().trim().parse().unwrap();
        s.stop();
        assert!(gone_soon(helper), "the helper outlived the node");
        let _ = fs::remove_file(&marker);
    }

    /// sh -c `script` as a group leader, as runtime.rs starts the node.
    fn group_sh(script: String) -> Box<Maker> {
        Box::new(move || {
            use std::os::unix::process::CommandExt;
            let mut c = Command::new("sh");
            c.arg("-c").arg(&script).process_group(0);
            c
        })
    }

    #[test]
    fn a_crashed_nodes_helper_gets_sigterm_before_sigkill() {
        let (on, rx) = collect();
        let id = std::process::id();
        let (flag, marker) = (std::env::temp_dir().join(format!("mybrahma-crash-flag-{id}")),
                              std::env::temp_dir().join(format!("mybrahma-crash-flushed-{id}")));
        let _ = fs::remove_file(&flag);
        let _ = fs::remove_file(&marker);
        // The first start leaves a helper that saves its work on SIGTERM, then crashes; the next comes up.
        let s = Supervisor::new(group_sh(format!(
            "if [ -e {f} ]; then echo 'chat: http://127.0.0.1:47561/chat'; trap 'exit 0' TERM; \
             while :; do sleep 0.1; done; fi; touch {f}; \
             (trap 'echo flushed > {m}; exit 0' TERM; while :; do sleep 0.1; done) & sleep 0.3; exit 1",
            f = flag.display(), m = marker.display())), on, None).quick();
        s.start();
        wait_for(&rx, |e| matches!(e, Event::Exited { restarting: true, .. }));
        assert!(marker.exists(), "the helper got SIGKILL without a SIGTERM first");
        s.stop();
        let _ = fs::remove_file(&flag);
        let _ = fs::remove_file(&marker);
    }

    #[test]
    fn pause_gives_the_nodes_helper_time_to_finish() {
        let (on, rx) = collect();
        let marker = std::env::temp_dir().join(format!("mybrahma-pause-flushed-{}", std::process::id()));
        let _ = fs::remove_file(&marker);
        // The node exits at once on SIGTERM; its helper takes half a second to save its work.
        let s = Supervisor::new(group_sh(format!(
            "(trap 'sleep 0.5; echo flushed > {m}; exit 0' TERM; while :; do sleep 0.1; done) & \
             echo 'chat: http://127.0.0.1:47562/chat'; trap 'exit 0' TERM; while :; do sleep 0.1; done",
            m = marker.display())), on, None).quick();
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47562));
        thread::sleep(Duration::from_millis(200)); // the helper has set its trap
        let t0 = Instant::now();
        s.stop();
        assert!(marker.exists(), "the helper got SIGKILL as soon as the node exited");
        assert!(t0.elapsed() < Duration::from_secs(10), "Pause took {:?}", t0.elapsed());
        let _ = fs::remove_file(&marker);
    }

    /// Alive: kill(pid, 0) succeeds and it is not a zombie no one has reaped yet (a container's pid 1).
    fn alive(pid: i32) -> bool {
        // SAFETY: kill(pid, 0) only probes.
        (unsafe { libc::kill(pid, 0) }) == 0
            && !fs::read_to_string(format!("/proc/{pid}/stat"))
                .is_ok_and(|t| t.rsplit(')').next().is_some_and(|r| r.trim_start().starts_with('Z')))
    }

    fn gone_soon(pid: i32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while alive(pid) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(50));
        }
        !alive(pid)
    }

    #[test]
    fn a_crash_that_leaves_a_helper_holding_the_output_still_restarts_and_stops() {
        let (on, rx) = collect();
        let marker = std::env::temp_dir().join(format!("mybrahma-pipe-holder-{}", std::process::id()));
        let _ = fs::remove_file(&marker);
        // The node starts a helper that inherits its stdout and stderr, then crashes.
        let script: &'static str = Box::leak(format!(
            "sleep 60 & echo $! > {m}; echo boom; exit 1", m = marker.display()).into_boxed_str());
        let s = Supervisor::new(Box::new(move || {
            let mut c = Command::new("sh");
            c.arg("-c").arg(script);
            {
                use std::os::unix::process::CommandExt;
                c.process_group(0); // as runtime.rs starts it
            }
            c
        }), on, None).quick();
        s.start();
        wait_for(&rx, |e| matches!(e, Event::Exited { restarting: true, .. }));
        let helper: i32 = fs::read_to_string(&marker).unwrap().trim().parse().unwrap();
        // Pause: stop() returns although the node is already gone.
        let (done_tx, done_rx) = mpsc::channel();
        let s2 = Arc::clone(&s);
        thread::spawn(move || {
            s2.stop();
            let _ = done_tx.send(());
        });
        assert!(done_rx.recv_timeout(Duration::from_secs(10)).is_ok(), "stop() hung on the helper's pipes");
        assert!(!s.running());
        assert!(gone_soon(helper), "the crashed node's helper outlived it");
        let _ = fs::remove_file(&marker);
    }

    #[test]
    fn start_during_stop_brings_the_node_back_and_stop_returns() {
        let (on, rx) = collect();
        // A node that takes a moment to shut down after SIGTERM, so the start() lands inside stop().
        let s = Supervisor::new(sh("echo 'chat: http://127.0.0.1:47558/chat'; \
                                    trap 'echo got-term; sleep 0.5; exit 0' TERM; while :; do sleep 0.1; done"),
                                on, None).quick();
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47558));
        let (done_tx, done_rx) = mpsc::channel();
        let s2 = Arc::clone(&s);
        thread::spawn(move || {
            s2.stop();
            let _ = done_tx.send(());
        });
        wait_for(&rx, |e| *e == Event::Line("got-term".into()));
        s.start(); // Resume while Pause still waits for the node to exit
        assert!(done_rx.recv_timeout(Duration::from_secs(10)).is_ok(), "stop() never returned");
        let seen = wait_for(&rx, |e| *e == Event::Up(47558));
        assert!(seen.contains(&Event::Exited { code: Some(0), restarting: true }), "{seen:?}");
        assert!(s.running());
        s.stop();
        assert!(!s.running());
    }

    #[test]
    fn pause_and_resume_during_the_backoff_restart_the_node_at_once() {
        let (on, rx) = collect();
        let flag = std::env::temp_dir().join(format!("mybrahma-backoff-{}", std::process::id()));
        let _ = fs::remove_file(&flag);
        // The first start crashes; the next one comes up.
        let script: &'static str = Box::leak(format!(
            "if [ -e {f} ]; then echo 'chat: http://127.0.0.1:47560/chat'; trap 'exit 0' TERM; \
             while :; do sleep 0.1; done; else touch {f}; exit 1; fi", f = flag.display()).into_boxed_str());
        let mut s = Arc::try_unwrap(Supervisor::new(sh(script), on, None)).ok().expect("unshared");
        s.backoff = vec![Duration::from_secs(30)];
        s.stop_grace = Duration::from_secs(3);
        let s = Arc::new(s);
        s.start();
        wait_for(&rx, |e| matches!(e, Event::Exited { restarting: true, .. }));
        // The monitor now waits out the 30 s backoff. Pause, then Resume, before it wakes up: what
        // stop() and start() change, done under one lock so the monitor cannot run in between.
        // Repeated, since the monitor may not have begun its wait at the first one.
        let t0 = Instant::now();
        let mut up = false;
        while !up && t0.elapsed() < Duration::from_secs(5) {
            {
                let mut st = s.state.lock().unwrap();
                st.want = false;
                st.stops += 1;
                s.changed.notify_all();
                st.want = true;
            }
            up = rx.recv_timeout(Duration::from_millis(200)).is_ok_and(|e| e == Event::Up(47560))
                || rx.try_iter().any(|e| e == Event::Up(47560));
        }
        assert!(up, "the node waited out the backoff");
        s.stop();
        assert!(!s.running());
        let _ = fs::remove_file(&flag);
    }

    #[test]
    fn a_start_while_the_monitor_ends_is_not_lost() {
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        // The handler is slow on the final Exited, which holds the monitor just before it ends.
        let on: Box<Handler> = Box::new(move |e| {
            let slow = matches!(e, Event::Exited { restarting: false, .. });
            let _ = tx.lock().unwrap().send(e);
            if slow {
                thread::sleep(Duration::from_millis(300));
            }
        });
        let s = Supervisor::new(sh("echo 'chat: http://127.0.0.1:47559/chat'; \
                                    trap 'exit 0' TERM; while :; do sleep 0.1; done"),
                                on, None).quick();
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47559));
        let s2 = Arc::clone(&s);
        let stopper = thread::spawn(move || s2.stop());
        wait_for(&rx, |e| matches!(e, Event::Exited { restarting: false, .. }));
        s.start();
        wait_for(&rx, |e| *e == Event::Up(47559));
        assert!(s.running());
        stopper.join().unwrap();
        s.stop();
        assert!(!s.running());
    }

    #[test]
    fn crash_restarts_then_gives_up() {
        let (on, rx) = collect();
        let s = Supervisor::new(sh("echo boom >&2; exit 3"), on, None).quick();
        s.start();
        let seen = wait_for(&rx, |e| matches!(e, Event::GaveUp(_)));
        let restarts = seen.iter().filter(|e| matches!(e, Event::Exited { restarting: true, .. })).count();
        assert_eq!(restarts, MAX_QUICK_FAILURES as usize);
        assert!(matches!(seen.last(), Some(Event::GaveUp(t)) if t.contains("boom")));
        assert!(!s.running());
    }

    #[test]
    fn a_node_that_always_exits_75_backs_off_and_gives_up() {
        let (on, rx) = collect();
        let s = Supervisor::new(sh("echo boom; exit 75"), on, None).quick();
        s.start();
        let seen = wait_for(&rx, |e| matches!(e, Event::GaveUp(_)));
        assert!(matches!(seen.last(), Some(Event::GaveUp(t)) if t.contains("boom")));
        assert!(!s.running());
    }

    #[test]
    fn exit_75_restarts_the_node() {
        let (on, rx) = collect();
        let flag = std::env::temp_dir().join(format!("brahma-desktop-75-{}", std::process::id()));
        let _ = fs::remove_file(&flag);
        let script: &'static str = Box::leak(format!(
            "if [ -e {f} ]; then echo 'chat: http://127.0.0.1:47556/chat'; trap 'exit 0' TERM; \
             while :; do sleep 0.1; done; else touch {f}; exit 75; fi", f = flag.display()).into_boxed_str());
        let s = Supervisor::new(sh(script), on, None).quick();
        let t0 = Instant::now();
        s.start();
        let seen = wait_for(&rx, |e| *e == Event::Up(47556));
        assert!(seen.contains(&Event::Exited { code: Some(75), restarting: true }));
        assert!(t0.elapsed() < Duration::from_secs(5));
        s.stop();
        let _ = fs::remove_file(&flag);
    }

    #[test]
    fn a_missing_program_gives_up_at_once() {
        let (on, rx) = collect();
        let s = Supervisor::new(Box::new(|| Command::new("/nonexistent/brahma-python")), on, None).quick();
        s.start();
        let seen = wait_for(&rx, |e| matches!(e, Event::GaveUp(_)));
        assert!(matches!(seen.last(), Some(Event::GaveUp(m)) if m.contains("moved or deleted")));
    }

    const SECRET: &str = "6p0Yb3vX9c2QwRz8LkT1nM4aJ7sD5fGhU0iO3eWqZxA";

    /// A launch record as the node writes it (0600), naming this live test process.
    fn record(name: &str, port: u16, secret: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let rec = std::env::temp_dir().join(format!("brahma-desktop-rec-{name}-{}.json", std::process::id()));
        let _ = fs::remove_file(&rec);
        fs::write(&rec, serde_json::json!({"port": port, "pid": std::process::id(), "secret": secret}).to_string()).unwrap();
        fs::set_permissions(&rec, fs::Permissions::from_mode(0o600)).unwrap();
        rec
    }

    /// An HTTP server on 127.0.0.1 that answers each request with the status `reply` gives for its
    /// X-Brahma-Local header.
    fn serve(reply: impl Fn(Option<&str>) -> u16 + Send + 'static) -> u16 {
        serve_body(reply, "{}".into())
    }

    fn serve_body(reply: impl Fn(Option<&str>) -> u16 + Send + 'static, body: String) -> u16 {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                let mut r = BufReader::new(c.try_clone().unwrap());
                let mut key = None;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.strip_prefix("X-Brahma-Local: ") {
                        key = Some(v.trim().to_string());
                    }
                }
                let code = reply(key.as_deref());
                let _ = write!(c, "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        port
    }

    #[test]
    fn a_dashboard_is_adopted_only_when_it_knows_its_records_secret() {
        let port = serve(|k| if k == Some(SECRET) { 200 } else { 401 });
        let rec = record("ok", port, SECRET);
        assert!(running_dashboard(&rec, port));
        let _ = fs::remove_file(&rec);
        assert!(!running_dashboard(&rec, port), "no record");
        // A crash left the record; another program took the port.
        let other = serve(|_| 200);
        let rec = record("other", other, SECRET);
        assert!(!running_dashboard(&rec, other), "a service that answers anything is not the node");
        let locked = serve(|_| 401);
        let rec2 = record("locked", locked, SECRET);
        assert!(!running_dashboard(&rec2, locked), "one that refuses the secret is not either");
        let _ = fs::remove_file(&rec);
        let _ = fs::remove_file(&rec2);
    }

    #[test]
    fn only_a_node_older_than_the_app_is_older() {
        for (body, want) in [(r#"{"software": "0.5.1237b", "protocol": "5.0"}"#.to_string(), true),
                             (format!(r#"{{"software":"{}b"}}"#, env!("CARGO_PKG_VERSION")), false),
                             (r#"{"software": "99.0.1b"}"#.into(), false),
                             (r#"{"software": "dev"}"#.into(), false),
                             ("{}".into(), false)] {
            let port = serve_body(|k| if k == Some(SECRET) { 200 } else { 401 }, body.clone());
            let rec = record("older", port, SECRET);
            assert_eq!(older_dashboard(&rec, port), want, "{body}");
            let _ = fs::remove_file(&rec);
        }
    }

    #[test]
    fn a_launch_record_that_does_not_hold_up_is_not_a_running_node() {
        use std::os::unix::fs::PermissionsExt;
        let port = serve(|k| if k == Some(SECRET) { 200 } else { 401 });
        let rec = record("port", port, SECRET);
        assert!(!running_dashboard(&rec, port.wrapping_add(1)), "the record of another port");
        fs::set_permissions(&rec, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!running_dashboard(&rec, port), "a record others can read (the CLI refuses it too)");
        let mut gone = Command::new("true").spawn().unwrap();
        let _ = gone.wait();
        for (body, why) in [(serde_json::json!({"port": port, "pid": gone.id(), "secret": SECRET}), "its process is gone"),
                            (serde_json::json!({"port": port, "pid": std::process::id()}), "no secret"),
                            (serde_json::json!({"port": port, "pid": std::process::id(), "secret": ""}), "an empty secret"),
                            (serde_json::json!({"port": port, "pid": std::process::id(), "secret": "a\r\nb"}), "not a header value")] {
            fs::write(&rec, body.to_string()).unwrap();
            fs::set_permissions(&rec, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(!running_dashboard(&rec, port), "{why}");
        }
        fs::write(&rec, "{}").unwrap();
        assert!(!running_dashboard(&rec, port), "an empty record");
        let _ = fs::remove_file(&rec);
    }

    #[test]
    fn nothing_listening_is_not_a_running_node() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let rec = record("silent", port, SECRET);
        assert!(!running_dashboard(&rec, port), "a port that accepts and never answers");
        drop(l);
        assert!(!running_dashboard(&rec, port), "nothing listens");
        let _ = fs::remove_file(&rec);
    }

    #[test]
    fn decoys_look_like_secrets_and_are_not_them() {
        let d = decoy(SECRET);
        assert_eq!(d.len(), SECRET.len());
        assert_ne!(d, SECRET);
        assert_ne!(d, decoy(SECRET));
        assert!(d.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'));
    }
}
