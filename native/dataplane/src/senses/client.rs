// SPDX-License-Identifier: AGPL-3.0-only
//! How the node's front, its Python side and the CLI (`brahma._native.SensesClient`) talk to the
//! senses host, and how the host gets started.
//!
//! Starting is never done on a request's time. One background thread starts the host and waits
//! for it (`Client::start`); a caller waits only as long as it chose (`wait`, nothing for the chat
//! page's heartbeats and status polls), so a host that cannot start costs a request nothing.
//! After a failed start the host is not started again for a backoff (5 s, doubling to 60 s):
//! until then every call fails at once with `Error::Unavailable`, which the dashboard answers
//! as 503 "unavailable" (web.rs). The backoff is this process's memory and is never saved.
//!
//! One request per connection (a local connect costs microseconds), so a client is safe to share
//! between threads. Everything here blocks: async callers use `spawn_blocking`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
#[cfg(windows)]
use std::net::TcpStream as Sock;
#[cfg(unix)]
use std::os::unix::net::UnixStream as Sock;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use super::plugin::OpError;

/// How long one start may take before it counts as failed.
pub const START_WAIT: Duration = Duration::from_secs(15);
const BACKOFF_MIN: Duration = Duration::from_secs(5);
const BACKOFF_MAX: Duration = Duration::from_secs(60);
/// How long asking whether the host answers may take.
const PROBE: Duration = Duration::from_secs(2);
/// How often an `Events` says "tick" while the host says nothing.
const TICK: Duration = Duration::from_secs(1);

/// How this machine's host is started (brahma/senses/client.py `launch`: the node knows where the
/// libraries the host loads are, which come in Python packages).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Launch {
    /// BRAHMA_HOME
    pub home: PathBuf,
    /// brahma-expertd; None when it is not on this computer
    pub exe: Option<PathBuf>,
    /// after `senses --parent PID`
    #[serde(default)]
    pub args: Vec<String>,
    /// added to this process's environment
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The host is not running: still starting, or it failed to start and is in its backoff.
    Unavailable {
        /// "starting" or "down"
        state: &'static str,
        message: String,
        retry_after_s: f64,
    },
    /// The host said no, and why: a word for programs and a sentence for people.
    Refused(OpError),
    /// The host did not answer.
    Failed(String),
}

impl Error {
    fn unavailable(state: &'static str, message: impl Into<String>, after: Duration) -> Error {
        Error::Unavailable {
            state,
            message: message.into(),
            retry_after_s: tenths(after).max(1.0),
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Error::Unavailable { message, .. } => message,
            Error::Refused(e) => &e.message,
            Error::Failed(m) => m,
        }
    }
}

/// As the chat page shows it ("TypeName: message", as the node's other errors).
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Error::Unavailable { .. } => "SensesUnavailable",
            Error::Refused(_) | Error::Failed(_) => "SensesError",
        };
        write!(f, "{kind}: {}", self.message())
    }
}

fn tenths(d: Duration) -> f64 {
    (d.as_secs_f64() * 10.0).round() / 10.0
}

/// What the starts so far left.
#[derive(Default)]
struct Starts {
    /// a start is running
    running: bool,
    /// how many have ended
    ended: u64,
    /// no new start before this
    down_until: Option<Instant>,
    error: String,
    fails: u32,
}

impl Starts {
    /// What is left of the backoff.
    fn down(&self) -> Option<Duration> {
        self.down_until?
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
    }

    fn end(&mut self, r: Result<(), String>) {
        self.running = false;
        self.ended += 1;
        match r {
            Ok(()) => (self.fails, self.down_until, self.error) = (0, None, String::new()),
            Err(e) => {
                let wait = BACKOFF_MIN * 2u32.pow(self.fails.min(4));
                self.fails += 1;
                self.down_until = Some(Instant::now() + wait.min(BACKOFF_MAX));
                self.error = e;
            }
        }
    }

    fn down_error(&self) -> Error {
        let why = match self.error.as_str() {
            "" => "the senses host is not running",
            e => e,
        };
        Error::unavailable("down", why, self.down().unwrap_or_default())
    }
}

struct Shared {
    launch: Mutex<Launch>,
    starts: Mutex<Starts>,
    /// a start has ended
    ended: Condvar,
    start_wait: Duration,
}

#[derive(Clone)]
pub struct Client(Arc<Shared>);

impl Client {
    pub fn new(launch: Launch) -> Client {
        Client::with_wait(launch, START_WAIT)
    }

    fn with_wait(launch: Launch, start_wait: Duration) -> Client {
        Client(Arc::new(Shared {
            launch: Mutex::new(launch),
            starts: Mutex::default(),
            ended: Condvar::new(),
            start_wait,
        }))
    }

    pub fn launch(&self) -> Launch {
        self.0.launch.lock().unwrap().clone()
    }

    /// Starts the host this way from now on; one that runs keeps running.
    pub fn relaunch(&self, launch: Launch) {
        *self.0.launch.lock().unwrap() = launch;
    }

    fn home(&self) -> PathBuf {
        self.0.launch.lock().unwrap().home.clone()
    }

    pub fn running(&self) -> bool {
        Conn::open(&self.home(), PROBE).is_ok()
    }

    /// `{"state": "starting" | "down" | "idle", ...}`: what the last start left (no I/O).
    pub fn state(&self) -> Value {
        let s = self.0.starts.lock().unwrap();
        if s.running {
            return json!({"state": "starting"});
        }
        if let Some(left) = s.down() {
            return json!({"state": "down", "error": s.error, "retry_after_s": tenths(left)});
        }
        match s.error.as_str() {
            "" => json!({"state": "idle"}),
            e => json!({"state": "idle", "error": e}),
        }
    }

    /// A host that answers, starting one if needed. Waits at most `wait` for the start.
    fn ensure(&self, wait: Duration) -> Result<(), Error> {
        if self.running() {
            return Ok(());
        }
        let mut s = self.0.starts.lock().unwrap();
        if !s.running {
            if s.down().is_some() {
                return Err(s.down_error());
            }
            s.running = true;
            let me = self.clone();
            let thread = std::thread::Builder::new().name("senses-start".into());
            if let Err(e) = thread.spawn(move || me.start()) {
                s.end(Err(format!("the senses host could not be started ({e})")));
                return Err(s.down_error());
            }
        }
        let asked = s.ended;
        let (s, late) = self
            .0
            .ended
            .wait_timeout_while(s, wait, |s| s.ended == asked)
            .unwrap();
        if late.timed_out() {
            let after = Duration::from_secs(2);
            return Err(Error::unavailable(
                "starting",
                "the senses host is starting",
                after,
            ));
        }
        if s.fails > 0 {
            return Err(s.down_error());
        }
        Ok(())
    }

    /// The one background start: starts the host, then waits until it answers, it exits, or
    /// `start_wait` passes. A failure sets the backoff before anyone is told.
    fn start(&self) {
        if self.running() {
            // an earlier start ended between the caller's look and this thread
            self.0.starts.lock().unwrap().end(Ok(()));
            return self.0.ended.notify_all();
        }
        let launch = self.launch();
        let log = launch.home.join("run").join("senses.log");
        let (child, r) = match spawn(&launch, &log) {
            Ok(mut c) => {
                let r = self.wait_for(&mut c, &log);
                (Some(c), r)
            }
            Err(e) => {
                let e = format!(
                    "the senses host could not be started ({e}); see {}",
                    log.display()
                );
                (None, Err(e))
            }
        };
        if let Err(e) = &r {
            log::warn!("{e}");
        }
        self.0.starts.lock().unwrap().end(r);
        self.0.ended.notify_all();
        if let Some(mut c) = child {
            let _ = c.wait(); // so that it does not stay a zombie
        }
    }

    fn wait_for(&self, child: &mut Child, log: &Path) -> Result<(), String> {
        let t0 = Instant::now();
        loop {
            if self.running() {
                return Ok(());
            }
            // it crashed: no need to wait the start out
            if let Ok(Some(status)) = child.try_wait() {
                let code = status
                    .code()
                    .map_or("none, a signal".to_string(), |c| c.to_string());
                return Err(format!(
                    "the senses host exited during startup (code {code}); see {}",
                    log.display()
                ));
            }
            if t0.elapsed() > self.0.start_wait {
                return Err(format!(
                    "the senses host did not start within {:.0} s; see {}",
                    self.0.start_wait.as_secs_f64(),
                    log.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// `wait`: how long to wait for a host that is not running yet (nothing: start it in the
    /// background and fail at once), or None to never start one.
    fn connect(&self, timeout: Duration, wait: Option<Duration>) -> Result<Conn, Error> {
        let home = self.home();
        match (Conn::open(&home, timeout), wait) {
            (Ok(c), _) => Ok(c),
            (Err(e), None) => Err(Error::Failed(e)),
            (Err(_), Some(wait)) => {
                self.ensure(wait)?;
                Conn::open(&home, timeout).map_err(Error::Failed)
            }
        }
    }

    /// One op, with at most `timeout` for each read of its answer (`wait`: see `connect`).
    pub fn call(
        &self,
        op: &str,
        args: &Value,
        timeout: Duration,
        wait: Option<Duration>,
    ) -> Result<Value, Error> {
        let mut c = self.connect(timeout, wait)?;
        let said = |e: String| Error::Failed(format!("{op}: {e}"));
        c.send(&json!({"id": 1, "op": op, "args": args}))
            .map_err(said)?;
        loop {
            let mut r = c.recv().map_err(said)?;
            if r["id"] != 1 {
                continue;
            }
            if r["ok"] == true {
                return Ok(r["result"].take());
            }
            let e = r["error"].as_str().unwrap_or("the senses host refused");
            let code = r["code"].as_str().unwrap_or("failed");
            return Err(Error::Refused(OpError::new(code, e)));
        }
    }

    /// The host's events from now on. Connects now, so an unavailable host is an error here
    /// rather than a stream that never speaks.
    pub fn events(&self, wait: Option<Duration>) -> Result<Events, Error> {
        let mut c = self.connect(Duration::from_secs(60), wait)?;
        c.send(&json!({"id": 1, "op": "subscribe", "args": {}}))
            .and_then(|()| c.s.set_read_timeout(Some(TICK)).map_err(|e| e.to_string()))
            .map_err(Error::Failed)?;
        Ok(Events(c))
    }
}

/// `{"event": ...}` until the host is gone: first its status, then what it says, and a "tick" for
/// each second in which it says nothing.
pub struct Events(Conn);

impl Iterator for Events {
    type Item = Value;

    fn next(&mut self) -> Option<Value> {
        loop {
            match self.0.line() {
                Ok(None) => return Some(json!({"event": "tick"})),
                Err(_) => return None,
                Ok(Some(mut v)) if v["id"] == 1 => {
                    let mut status = v["result"].take();
                    status["event"] = "status".into();
                    return Some(status);
                }
                Ok(Some(v)) if v.get("event").is_some() => return Some(v),
                Ok(Some(_)) => {}
            }
        }
    }
}

/// A connection the host has let in.
struct Conn {
    s: Sock,
    /// read and not yet given out
    buf: Vec<u8>,
    /// how much of `buf` holds no line's end
    seen: usize,
}

impl Conn {
    fn open(home: &Path, timeout: Duration) -> Result<Conn, String> {
        let run = home.join("run");
        #[cfg(unix)]
        let s = Sock::connect(run.join("senses.sock")).map_err(|e| e.to_string())?;
        #[cfg(windows)]
        let s = {
            let port = std::fs::read_to_string(run.join("senses.port"));
            let port = port.ok().and_then(|p| p.trim().parse::<u16>().ok());
            let port = port.ok_or("the senses host is not running")?;
            Sock::connect_timeout(&([127, 0, 0, 1], port).into(), timeout)
                .map_err(|e| e.to_string())?
        };
        let limits = s
            .set_read_timeout(Some(timeout))
            .and_then(|()| s.set_write_timeout(Some(timeout)));
        limits.map_err(|e| e.to_string())?;
        let mut c = Conn {
            s,
            buf: Vec::new(),
            seen: 0,
        };
        c.send(&json!({"op": "hello", "token": token(&run.join("senses.token"))?}))?;
        let r = c.recv()?;
        if r["ok"] != true {
            let e = r["error"].as_str();
            return Err(e
                .unwrap_or("the senses host refused the connection")
                .to_owned());
        }
        Ok(c)
    }

    fn send(&mut self, v: &Value) -> Result<(), String> {
        self.s
            .write_all(format!("{v}\n").as_bytes())
            .map_err(|e| e.to_string())
    }

    /// The next message; None when nothing came within the read timeout.
    fn line(&mut self) -> Result<Option<Value>, String> {
        let mut chunk = [0; 65536];
        loop {
            if let Some(i) = self.buf[self.seen..].iter().position(|&b| b == b'\n') {
                let end = self.seen + i;
                let v = serde_json::from_slice(&self.buf[..end]);
                self.buf.drain(..=end);
                self.seen = 0;
                return v.map(Some).map_err(|e| e.to_string());
            }
            self.seen = self.buf.len();
            use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
            match self.s.read(&mut chunk) {
                Ok(0) => return Err("the senses host closed the connection".into()),
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e) if matches!(e.kind(), WouldBlock | TimedOut) => return Ok(None),
                Err(e) if e.kind() == Interrupted => {}
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn recv(&mut self) -> Result<Value, String> {
        self.line()?
            .ok_or_else(|| "the senses host did not answer in time".to_owned())
    }
}

/// The host's token, from a file only this user can read.
fn token(path: &Path) -> Result<String, String> {
    let said = |e: std::io::Error| format!("{}: {e}", path.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let m = std::fs::metadata(path).map_err(said)?;
        // SAFETY: getuid only returns a number.
        if m.uid() != unsafe { libc::getuid() } || m.mode() & 0o077 != 0 {
            return Err(format!(
                "{} must belong to this user and be mode 0600",
                path.display()
            ));
        }
    }
    let t = std::fs::read_to_string(path).map_err(said)?;
    Ok(t.trim().to_owned())
}

/// Starts `brahma-expertd senses`, which exits when this process does.
fn spawn(l: &Launch, log: &Path) -> Result<Child, String> {
    let exe = l.exe.as_ref().ok_or(
        "Brahma's program (brahma-expertd) is not on this computer: run the installer again",
    )?;
    super::private_dir(&l.home.join("run"))?;
    let mut o = std::fs::OpenOptions::new();
    o.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let said = |e: std::io::Error| e.to_string();
    let out = o.open(log).map_err(said)?;
    let mut c = Command::new(exe);
    c.arg("senses")
        .args(["--parent", &std::process::id().to_string()])
        .args(&l.args)
        .env("BRAHMA_HOME", &l.home)
        .env_remove("BRAHMA_CLUSTER_KEY") // the front's, and none of the host's business
        .envs(&l.env)
        .stdin(Stdio::null())
        .stderr(out.try_clone().map_err(said)?)
        .stdout(out);
    // a group of its own: a Ctrl+C in the node's terminal is the node's to handle
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut c, 0);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        std::os::windows::process::CommandExt::creation_flags(
            &mut c,
            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
        );
    }
    c.spawn().map_err(|e| format!("{}: {e}", exe.display()))
}

#[cfg(test)]
#[path = "client_tests.rs"]
pub(super) mod tests;
