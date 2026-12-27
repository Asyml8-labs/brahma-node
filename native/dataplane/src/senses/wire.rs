// SPDX-License-Identifier: AGPL-3.0-only
//! The host's door, for this user's own programs with the token: a socket of JSON lines.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::Shutdown;
#[cfg(windows)]
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use super::host::Host;
use crate::auth;

/// One message (a 60 s clip of 16 kHz PCM is 2.6 MB in base64; eyes_web.rs lets a request with a
/// picture be 12 MB).
pub const MAX_LINE: usize = (12 << 20) + (64 << 10);
/// The first line of a connection.
const MAX_HELLO: usize = 64 << 10;
/// For the first message of a connection.
const HELLO: Duration = Duration::from_secs(5);

#[cfg(unix)]
type Listener = UnixListener;
/// A loopback port, where Rust has no Unix sockets.
#[cfg(windows)]
type Listener = TcpListener;

pub struct Wire {
    socket: Listener,
    /// Where it listens, for the log.
    pub address: String,
    /// Written on start, removed on stop.
    files: Vec<PathBuf>,
}

/// A connection's two halves.
trait Stream: Read + Write + Send + Sized + 'static {
    fn split(&self) -> std::io::Result<Self>;
    fn limit(&self, t: Option<Duration>) -> std::io::Result<()>;
    fn end(&self);
}

#[cfg(windows)]
impl Stream for TcpStream {
    fn split(&self) -> std::io::Result<Self> {
        self.try_clone()
    }
    fn limit(&self, t: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(t)
    }
    fn end(&self) {
        let _ = self.shutdown(Shutdown::Both);
    }
}

#[cfg(unix)]
impl Stream for UnixStream {
    fn split(&self) -> std::io::Result<Self> {
        self.try_clone()
    }
    fn limit(&self, t: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(t)
    }
    fn end(&self) {
        let _ = self.shutdown(Shutdown::Both);
    }
}

#[cfg(unix)]
fn unix(path: &Path) -> Result<UnixListener, String> {
    let said = |e: std::io::Error| format!("{}: {e}", path.display());
    if path.as_os_str().len() > 100 {
        return Err(format!(
            "the path is too long for a socket: {}",
            path.display()
        ));
    }
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(said(e)),
        _ => {}
    }
    let l = UnixListener::bind(path).map_err(said)?; // the directory is private already
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(said)?;
    Ok(l)
}

impl Wire {
    /// Listens, and writes where and with which token.
    pub fn open(host: &Host) -> Result<Wire, String> {
        let run = host.home().join("run");
        let mut files = Vec::new();
        let private = |path: PathBuf, text: &str| {
            auth::write_private(&path, text.as_bytes())
                .map_err(|e| format!("{}: {e}", path.display()))?;
            Ok::<_, String>(path)
        };
        #[cfg(unix)]
        let (socket, address) = {
            let path = run.join("senses.sock");
            let l = unix(&path)?;
            files.push(path.clone());
            (l, path.display().to_string())
        };
        #[cfg(windows)]
        let (socket, address) = {
            let l = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| e.to_string())?;
            let port = l.local_addr().map_err(|e| e.to_string())?.port();
            files.push(private(run.join("senses.port"), &port.to_string())?);
            (l, port.to_string())
        };
        files.push(private(run.join("senses.token"), &host.token)?); // last: the host is ready
        Ok(Wire {
            socket,
            address,
            files,
        })
    }

    /// Answers connections, each on a thread of its own, until the process ends.
    pub fn serve(&self, host: &Arc<Host>) {
        let (l, h) = (self.socket.try_clone().expect("a listener"), host.clone());
        std::thread::spawn(move || accept(|| l.accept().map(|(s, _)| s), &h));
    }

    pub fn close(&self) {
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
    }
}

fn accept<S: Stream>(next: impl Fn() -> std::io::Result<S>, host: &Arc<Host>) {
    loop {
        match next() {
            Ok(s) => {
                let h = host.clone();
                let run = std::thread::Builder::new().spawn(move || client(&h, s));
                if let Err(e) = run {
                    log::warn!("a connection was dropped: {e}");
                }
            }
            Err(_) => std::thread::sleep(Duration::from_millis(50)), // no descriptors left
        }
    }
}

/// The next line, without its end; None at the end of the stream or past `most` bytes.
fn line(r: &mut impl BufRead, most: usize) -> std::io::Result<Option<Vec<u8>>> {
    let mut b = Vec::new();
    r.take(most as u64 + 1).read_until(b'\n', &mut b)?;
    if b.pop() != Some(b'\n') {
        return Ok(None);
    }
    Ok(Some(b))
}

fn client<S: Stream>(host: &Arc<Host>, s: S) {
    let Ok(out) = s.split() else { return };
    let out = Arc::new(Mutex::new(out));
    let send = |v: Value| {
        let mut o = out.lock().unwrap();
        writeln!(o, "{v}").and_then(|()| o.flush())
    };
    let _ = talk(host, &s, &out, send);
    s.end(); // the events' thread sees it too
}

fn talk<S: Stream>(
    host: &Arc<Host>,
    s: &S,
    out: &Arc<Mutex<S>>,
    send: impl Fn(Value) -> std::io::Result<()>,
) -> std::io::Result<()> {
    s.limit(Some(HELLO))?;
    let mut r = BufReader::new(s.split()?);
    let Some(first) = line(&mut r, MAX_HELLO)? else {
        return Ok(());
    };
    let Ok(hello) = serde_json::from_slice::<Value>(&first) else {
        return Ok(());
    };
    let token = hello["token"].as_str().unwrap_or("");
    if hello["op"] != "hello" || !auth::same(token, &host.token) {
        return send(json!({"ok": false, "error": "unauthorized"}));
    }
    s.limit(None)?;
    send(json!({"ok": true, "result": {"pid": std::process::id()}}))?;
    let mut subscribed = false;
    while let Some(l) = line(&mut r, MAX_LINE)? {
        let Ok(req) = serde_json::from_slice::<Value>(&l) else {
            send(json!({"ok": false, "error": "bad json"}))?;
            continue;
        };
        let (id, op) = (&req["id"], req["op"].as_str().unwrap_or(""));
        match op {
            "subscribe" => {
                if !std::mem::replace(&mut subscribed, true) {
                    events(host, out);
                }
                send(json!({"id": id, "ok": true, "result": host.status()}))?;
            }
            "shutdown" => {
                send(json!({"id": id, "ok": true, "result": {}}))?;
                host.shutdown();
                return Ok(());
            }
            _ => match host.call(op, &req["args"]) {
                Ok(v) => send(json!({"id": id, "ok": true, "result": v}))?,
                Err(e) => {
                    let (code, m) = (e.code, e.message);
                    send(json!({"id": id, "ok": false, "code": code, "error": m}))?
                }
            },
        }
    }
    Ok(())
}

/// Writes the host's events to `out` until either is gone.
fn events<S: Stream>(host: &Arc<Host>, out: &Arc<Mutex<S>>) {
    let (rx, out) = (host.subscribe(), Arc::downgrade(out));
    std::thread::spawn(move || loop {
        // a quiet host: look now and then whether the connection still stands
        let ev = match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(ev) => Some(ev),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let Some(out) = out.upgrade() else { return };
        if let Some(ev) = ev {
            let mut o = out.lock().unwrap();
            if (o.write_all(ev.as_bytes()).and_then(|()| o.flush())).is_err() {
                o.end();
                return;
            }
        }
    });
}
