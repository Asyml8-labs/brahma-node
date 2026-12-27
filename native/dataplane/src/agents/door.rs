// SPDX-License-Identifier: AGPL-3.0-only
//! An outside agent's only way to the model, for one run, and to the computer's apps where
//! Computer use is on (docs/agents-outside.md).
//!
//! It passes on two requests, the list of models and a chat completion, and holds the node's key,
//! so neither the agent nor a command it runs reaches the rest of the node's API. In the Linux
//! sandbox, which has no network at all, the door is a Unix socket and a small relay inside
//! listens on 127.0.0.1. Where there are apps it has a third route, /mcp: they are an MCP server
//! there (docs/computer-use.md). hands.rs asks the owner about each call, so the agent's own
//! question about it is switched off.

use super::acp::{parse_json, text};
use super::hands::Hands;
use super::{held, Args, Halt, Miss, Served, Tool};
use crate::auth;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{spawn, JoinHandle};
use std::time::{Duration, Instant};

/// The MCP server's name.
pub(super) const APPS: &str = "computer";
/// In the Linux sandbox's own network, where nothing else listens.
pub(super) const INSIDE_PORT: u16 = 18434;
/// Connections from the agent at once.
const MAX_CONNS: usize = 64;
/// Between signs of life while the owner is asked.
const KEEP: Duration = Duration::from_secs(10);
/// For a request to arrive.
const ARRIVE: Duration = Duration::from_secs(60);
/// For the model's next words.
const THINK: Duration = Duration::from_secs(1800);

/// The computer's apps, as the door calls them.
pub(super) trait Apps: Send + Sync {
    fn tools(&self) -> Vec<Tool>;
    fn step(&self, tool: &str, args: &Args, sid: &str) -> Result<String, Miss>;
    /// The run is over: a call that still waits comes to nothing.
    fn close(&self) {}
}

impl Apps for Hands {
    fn tools(&self) -> Vec<Tool> {
        Hands::tools(self)
    }

    fn step(&self, tool: &str, args: &Args, sid: &str) -> Result<String, Miss> {
        Hands::step(self, tool, args, sid)
    }

    fn close(&self) {
        Hands::close(self);
    }
}

// -- HTTP -----------------------------------------------------------------------------------------

/// The first line and the headers, their names in lower case.
fn head(from: &mut impl BufRead) -> io::Result<(String, HashMap<String, String>)> {
    let mut from = from.take(64 << 10);
    let mut line = || {
        let mut l = Vec::new();
        from.read_until(b'\n', &mut l)?;
        match l.pop() {
            Some(b'\n') => Ok(String::from_utf8_lossy(&l).trim_end().to_string()),
            _ => Err(io::Error::from(io::ErrorKind::InvalidData)),
        }
    };
    let (first, mut headers) = (line()?, HashMap::new());
    loop {
        let l = line()?;
        if l.is_empty() {
            return Ok((first, headers));
        }
        if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.to_lowercase(), v.trim().to_string());
        }
    }
}

/// An answer's body as it comes.
struct Body {
    from: BufReader<TcpStream>,
    /// in chunks, each with its length
    chunked: bool,
    /// of the body or the chunk; None: until the connection ends
    left: Option<u64>,
}

impl Read for Body {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.chunked && self.left == Some(0) {
            let mut size = String::new();
            // the line that ends the chunk before
            while size.trim().is_empty() {
                size.clear();
                if self.from.by_ref().take(1024).read_line(&mut size)? == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            let size = size.split(';').next().unwrap_or_default().trim();
            let size = u64::from_str_radix(size, 16);
            self.left = Some(size.map_err(|_| io::ErrorKind::InvalidData)?);
            self.chunked = self.left != Some(0);
        }
        let most = self
            .left
            .map_or(buf.len(), |l| l.min(buf.len() as u64) as usize);
        let n = self.from.read(&mut buf[..most])?;
        if n == 0 && most > 0 && self.left.is_some() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.left = self.left.map(|l| l - n as u64);
        Ok(n)
    }
}

/// Send one request to the node on `to`: the answer's status, its type and its body.
fn ask(
    mut to: TcpStream,
    model: &Served,
    method: &str,
    path: &str,
    body: &[u8],
) -> io::Result<(u16, String, Body)> {
    let start = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}: {}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        model.port,
        auth::local::HEADER,
        model.key,
        body.len()
    );
    to.write_all(start.as_bytes())?;
    to.write_all(body)?;
    let mut from = BufReader::new(to);
    let (first, headers) = head(&mut from)?;
    let status = first.split(' ').nth(1).and_then(|s| s.parse().ok());
    let status = status.ok_or(io::ErrorKind::InvalidData)?;
    let get = |k: &str| headers.get(k).cloned();
    let chunked = get("transfer-encoding").is_some_and(|t| t.eq_ignore_ascii_case("chunked"));
    let left = match chunked {
        true => Some(0),
        false => get("content-length").and_then(|n| n.parse().ok()),
    };
    let kind = get("content-type").unwrap_or_else(|| "application/json".into());
    let body = Body {
        from,
        chunked,
        left,
    };
    Ok((status, kind, body))
}

/// Fill in what the caller didn't know of the model, the tokens it remembers and whether it takes
/// tools, from the node.
pub(super) fn look(model: &mut Served) {
    let get = |method: &str, path: &str, body: Value| -> Option<Value> {
        let to = TcpStream::connect((Ipv4Addr::LOCALHOST, model.port)).ok()?;
        to.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
        to.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
        let body = match body {
            Value::Null => String::new(),
            b => b.to_string(),
        };
        let (status, _, from) = ask(to, model, method, path, body.as_bytes()).ok()?;
        let mut all = Vec::new();
        from.take(1 << 20).read_to_end(&mut all).ok()?;
        serde_json::from_slice(&all).ok().filter(|_| status == 200)
    };
    let context = || {
        let all = get("GET", "/v1/models", Value::Null)?;
        let mut those = all["data"].as_array()?.iter();
        those.find(|m| m["id"] == *model.name)?["context_length"].as_u64()
    };
    let tools = || {
        let got = get("POST", "/api/show", json!({"model": model.name}))?;
        Some(got["capabilities"].as_array()?.iter().any(|c| c == "tools"))
    };
    let context = match model.context {
        0 => context().unwrap_or(0),
        n => n,
    };
    model.tools = model.tools.or_else(tools);
    model.context = context;
}

// -- the door -------------------------------------------------------------------------------------

/// A connection from the agent.
trait Wire: Read + Write + Send {}
impl<T: Read + Write + Send> Wire for T {}
type Conn = BufReader<Box<dyn Wire>>;

#[derive(Default)]
struct State {
    closed: bool,
    /// model requests and app calls now
    running: usize,
    /// when the newest model request began
    last: Option<Instant>,
    /// each app call is a step with a number of its own
    calls: u64,
    /// connections to the model, by the number of their request
    open: HashMap<u64, TcpStream>,
    asked: u64,
    /// connections now
    conns: usize,
}

struct Shared {
    model: Served,
    key: String,
    apps: Option<Arc<dyn Apps>>,
    keep: Duration,
    state: Mutex<State>,
}

/// Dropping it closes it.
pub(super) struct Door {
    shared: Arc<Shared>,
    /// where the agent finds it, on 127.0.0.1
    pub port: u16,
    sock: Option<PathBuf>,
    accepts: Option<JoinHandle<()>>,
}

/// One thing that runs; dropping it is its end.
struct Running<'a>(&'a Shared, Option<u64>);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        let mut s = held(&self.0.state);
        s.running -= 1;
        if let Some(n) = self.1 {
            s.open.remove(&n);
        }
    }
}

impl Door {
    /// On the Unix socket `sock`, or a free port.
    pub fn open(
        model: Served,
        sock: Option<PathBuf>,
        apps: Option<Arc<dyn Apps>>,
    ) -> io::Result<Door> {
        Door::keeping(model, sock, apps, KEEP)
    }

    fn keeping(
        model: Served,
        sock: Option<PathBuf>,
        apps: Option<Arc<dyn Apps>>,
        keep: Duration,
    ) -> io::Result<Door> {
        let shared = Arc::new(Shared {
            model,
            key: auth::token_hex(16),
            apps,
            keep,
            state: Mutex::default(),
        });
        let me = shared.clone();
        #[cfg(unix)]
        if let Some(path) = &sock {
            let l = UnixListener::bind(path)?;
            let next = move || {
                let (s, _) = l.accept()?;
                s.set_read_timeout(Some(ARRIVE))?;
                s.set_write_timeout(Some(ARRIVE))?;
                Ok(Box::new(s) as Box<dyn Wire>)
            };
            return Ok(Door {
                shared,
                port: INSIDE_PORT,
                sock,
                accepts: Some(spawn(move || accept(me, next))),
            });
        }
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = l.local_addr()?.port();
        let next = move || {
            let (s, _) = l.accept()?;
            s.set_read_timeout(Some(ARRIVE))?;
            s.set_write_timeout(Some(ARRIVE))?;
            s.set_nodelay(true)?;
            Ok(Box::new(s) as Box<dyn Wire>)
        };
        Ok(Door {
            shared,
            port,
            sock,
            accepts: Some(spawn(move || accept(me, next))),
        })
    }

    pub fn key(&self) -> &str {
        &self.shared.key
    }

    pub fn has_apps(&self) -> bool {
        self.shared.apps.is_some()
    }

    /// (does the model or an app work now, when the newest model request began)
    pub fn busy(&self) -> impl Fn() -> (bool, Option<Instant>) {
        let shared = self.shared.clone();
        move || {
            let s = held(&shared.state);
            (s.running > 0, s.last)
        }
    }
}

impl Drop for Door {
    /// Hang up on the model too, so it stops generating for a run that is over, and give the apps
    /// back: a call that waits for the owner would keep them.
    fn drop(&mut self) {
        if let Some(apps) = &self.shared.apps {
            apps.close();
        }
        {
            let mut s = held(&self.shared.state);
            s.closed = true;
            for to in s.open.values() {
                hang_up(to);
            }
        }
        // the thread that waits for the next one sees that it is over
        let woken = match &self.sock {
            #[cfg(unix)]
            Some(path) => UnixStream::connect(path).is_ok(),
            _ => TcpStream::connect((Ipv4Addr::LOCALHOST, self.port)).is_ok(),
        };
        if let Some(t) = self.accepts.take().filter(|_| woken) {
            let _ = t.join();
        }
    }
}

fn hang_up(to: &TcpStream) {
    let _ = to.shutdown(Shutdown::Both);
    // there a read that waits goes on until it is cancelled
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket as _;
        // SAFETY: the socket is open: `to` holds it
        unsafe {
            windows_sys::Win32::System::IO::CancelIoEx(to.as_raw_socket() as _, std::ptr::null())
        };
    }
}

/// One connection; dropping it is its end.
struct Room(Arc<Shared>);

impl Room {
    fn take(of: &Arc<Shared>) -> Option<Room> {
        let mut s = held(&of.state);
        (s.conns < MAX_CONNS).then(|| {
            s.conns += 1;
            Room(of.clone())
        })
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        held(&self.0.state).conns -= 1;
    }
}

fn accept(shared: Arc<Shared>, next: impl Fn() -> io::Result<Box<dyn Wire>>) {
    loop {
        let conn = next();
        if held(&shared.state).closed {
            return;
        }
        match conn {
            Ok(c) => {
                // one more than MAX_CONNS is closed at once
                let Some(room) = Room::take(&shared) else {
                    continue;
                };
                let answer = move || {
                    // an error: the agent hung up
                    let _ = room.0.clone().answer(BufReader::new(c));
                };
                if let Err(e) = std::thread::Builder::new().spawn(answer) {
                    log::warn!("agents: a request got no thread: {e}");
                }
            }
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// The start of an answer. HTTP/1.0: it ends when the connection does.
fn begin(to: &mut Conn, status: u16, kind: &str) -> io::Result<()> {
    let why = http::StatusCode::from_u16(status).ok();
    let why = why.and_then(|s| s.canonical_reason()).unwrap_or("Status");
    let head = format!("HTTP/1.0 {status} {why}\r\nContent-Type: {kind}\r\n\r\n");
    to.get_mut().write_all(head.as_bytes())?;
    to.get_mut().flush()
}

/// An answer that is only its status.
fn nod(to: &mut Conn, status: u16) -> io::Result<()> {
    let head = format!("HTTP/1.0 {status} Status\r\nContent-Length: 0\r\n\r\n");
    to.get_mut().write_all(head.as_bytes())
}

fn refuse(to: &mut Conn, status: u16, why: &str) -> io::Result<()> {
    begin(to, status, "application/json")?;
    let body = json!({"error": {"message": why, "type": "invalid_request_error"}});
    to.get_mut().write_all(body.to_string().as_bytes())
}

/// A request's JSON object of at most `most` bytes. Err: the length is wrong.
fn object(
    from: &mut Conn,
    headers: &HashMap<String, String>,
    most: u64,
) -> Result<Option<Args>, ()> {
    let n = headers.get("content-length").and_then(|n| n.parse().ok());
    let n: u64 = n.filter(|n| (1..=most).contains(n)).ok_or(())?;
    let mut b = Vec::new();
    let read = from.take(n).read_to_end(&mut b);
    Ok(match read.ok().and_then(|_| parse_json(&b)) {
        Some(Value::Object(o)) => Some(o),
        _ => None,
    })
}

impl Shared {
    fn answer(self: Arc<Shared>, mut c: Conn) -> io::Result<()> {
        let (first, headers) = head(&mut c)?;
        let mut words = first.split(' ');
        let method = words.next().unwrap_or_default().to_string();
        let path = words.next().unwrap_or_default();
        let path = path.split(['?', '#']).next().unwrap_or_default();
        let auth = headers.get("authorization").map_or("", |a| a);
        let known = auth::same(auth, &format!("Bearer {}", self.key));
        let apps = self.apps.clone();
        if !known {
            // a little of its body, so that a short request's sender gets to read the answer
            let n = headers.get("content-length").and_then(|n| n.parse().ok());
            let _ = io::copy(
                &mut (&mut c).take(n.unwrap_or(0).min(64 << 10)),
                &mut io::sink(),
            );
        }
        match (method.as_str(), path, apps) {
            ("POST", "/mcp", Some(_)) if !known => nod(&mut c, 401),
            ("GET" | "POST", ..) if !known => refuse(&mut c, 401, "wrong key"),
            ("POST", "/mcp", Some(apps)) => {
                match object(&mut c, &headers, 1 << 20).ok().flatten() {
                    None => nod(&mut c, 400),
                    Some(m) => self.work(c, m, apps),
                }
            }
            ("GET", "/v1/models", _) => self.pass(c, "GET", "/v1/models", &[]),
            ("POST", "/v1/chat/completions", _) => match object(&mut c, &headers, 64 << 20) {
                Err(()) => refuse(&mut c, 413, "send a body of up to 64 MB with its length"),
                Ok(None) => refuse(&mut c, 400, "not a JSON object"),
                Ok(Some(mut sent)) => {
                    // this model, whatever it names
                    sent.insert("model".into(), self.model.name.as_str().into());
                    let body = Value::Object(sent).to_string();
                    self.pass(c, "POST", "/v1/chat/completions", body.as_bytes())
                }
            },
            ("GET" | "POST", ..) => refuse(&mut c, 404, "not found"),
            _ => refuse(&mut c, 501, "not a request it takes"),
        }
    }

    /// Hand a request to the model, and its answer back as it comes.
    fn pass(&self, mut c: Conn, method: &str, path: &str, body: &[u8]) -> io::Result<()> {
        const SILENT: &str = "Brahma's model did not answer";
        let to = TcpStream::connect((Ipv4Addr::LOCALHOST, self.model.port));
        let to = to.and_then(|to| {
            to.set_read_timeout(Some(THINK))?;
            to.set_write_timeout(Some(THINK))?;
            to.set_nodelay(true)?;
            Ok((to.try_clone()?, to))
        });
        let Ok((ours, to)) = to else {
            return refuse(&mut c, 502, SILENT);
        };
        let running = {
            let mut s = held(&self.state);
            if s.closed {
                drop(s);
                return refuse(&mut c, 503, "the run is over");
            }
            s.asked += 1;
            s.running += 1;
            s.last = Some(Instant::now());
            let n = s.asked;
            s.open.insert(n, ours);
            Running(self, Some(n))
        };
        let Ok((status, kind, mut from)) = ask(to, &self.model, method, path, body) else {
            drop(running);
            return refuse(&mut c, 502, SILENT);
        };
        begin(&mut c, status, &kind)?;
        let mut buf = vec![0; 64 << 10];
        loop {
            let n = from.read(&mut buf)?;
            if n == 0 {
                return Ok(());
            }
            c.get_mut().write_all(&buf[..n])?;
            c.get_mut().flush()?;
        }
    }

    /// One MCP message (streamable HTTP, without sessions). The reply to a call is a stream, kept
    /// open while the owner is asked.
    fn work(self: Arc<Shared>, mut c: Conn, m: Args, apps: Arc<dyn Apps>) -> io::Result<()> {
        let (Some(id), Some(method)) = (m.get("id"), text(&m, "method")) else {
            return nod(&mut c, 202); // a notification
        };
        let params = m.get("params").and_then(Value::as_object);
        let params = params.cloned().unwrap_or_default();
        let (tx, rx) = mpsc::channel();
        let mut now = match method {
            "tools/call" => {
                let me = self.clone();
                let sid = {
                    let mut s = held(&self.state);
                    s.calls += 1;
                    s.running += 1; // not a hang while it waits (acp.rs)
                    format!("app{}", s.calls)
                };
                spawn(move || {
                    let running = Running(&me, None);
                    let tool = text(&params, "name").unwrap_or_default();
                    let args = params.get("arguments").and_then(Value::as_object);
                    let args = args.cloned().unwrap_or_default();
                    let (said, bad) = match apps.step(tool, &args, &sid) {
                        Ok(said) => (said, false),
                        Err(Miss::Say(why) | Miss::Halt(Halt::Fail(why))) => (why, true),
                        Err(Miss::Halt(Halt::Stopped)) => ("stopped".into(), true),
                    };
                    drop(running);
                    let said = json!([{"type": "text", "text": said}]);
                    let _ = tx.send(json!({"result": {"content": said, "isError": bad}}));
                });
                None
            }
            "initialize" => {
                let version = text(&params, "protocolVersion").filter(|v| !v.is_empty());
                Some(json!({"result": {
                    "protocolVersion": version.unwrap_or("2025-06-18"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": APPS, "version": "1"}}}))
            }
            "tools/list" => {
                let one = |t: Tool| {
                    json!({"name": t.name, "description": t.description,
                           "inputSchema": t.input_schema})
                };
                let tools: Value = apps.tools().into_iter().map(one).collect();
                Some(json!({"result": {"tools": tools}}))
            }
            "ping" => Some(json!({"result": {}})),
            _ => Some(json!({"error": {"code": -32601, "message": "Method not found"}})),
        };
        begin(&mut c, 200, "text/event-stream")?;
        let mut reply = loop {
            match now.take().map_or_else(|| rx.recv_timeout(self.keep), Ok) {
                Ok(r) => break r,
                Err(RecvTimeoutError::Timeout) => {
                    c.get_mut().write_all(b": waiting\n\n")?;
                    c.get_mut().flush()?;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    break json!({"error": {"code": -32603, "message": "it failed"}})
                }
            }
        };
        reply["jsonrpc"] = "2.0".into();
        reply["id"] = id.clone();
        let event = format!("event: message\ndata: {reply}\n\n");
        c.get_mut().write_all(event.as_bytes())?;
        c.get_mut().flush()
    }
}

// -- in the Linux sandbox -------------------------------------------------------------------------

/// `brahma-expertd agent-relay SOCKET PORT -- PROGRAM ARGS...`, inside the sandbox: 127.0.0.1:PORT
/// there is the door's Unix socket outside. The program's exit code.
#[cfg(unix)]
pub fn relay(args: &[String]) -> i32 {
    let [door, port, dashes, program, args @ ..] = args else {
        eprintln!("usage: brahma-expertd agent-relay SOCKET PORT -- PROGRAM [ARGS...]");
        return 2;
    };
    let port = port.parse::<u16>().ok().filter(|_| dashes == "--");
    let Some(Ok(l)) = port.map(|p| TcpListener::bind((Ipv4Addr::LOCALHOST, p))) else {
        eprintln!("agent-relay: it can't listen there");
        return 2;
    };
    let door = PathBuf::from(door);
    spawn(move || {
        for c in l.incoming().flatten() {
            let door = door.clone();
            spawn(move || pass_on(c, &door));
        }
    });
    match std::process::Command::new(program).args(args).status() {
        Ok(s) => {
            let signal = std::os::unix::process::ExitStatusExt::signal(&s);
            s.code().unwrap_or(128 + signal.unwrap_or(0))
        }
        Err(e) => {
            eprintln!("{program} did not start: {e}");
            127
        }
    }
}

#[cfg(unix)]
fn pass_on(c: TcpStream, door: &std::path::Path) -> Option<()> {
    let u = UnixStream::connect(door).ok()?;
    let _ = c.set_nodelay(true);
    let (mut c2, mut u2) = (c.try_clone().ok()?, u.try_clone().ok()?);
    let there = spawn(move || {
        let _ = io::copy(&mut c2, &mut u2);
        let _ = u2.shutdown(Shutdown::Write);
    });
    let _ = io::copy(&mut &u, &mut &c);
    let _ = c.shutdown(Shutdown::Both);
    let _ = u.shutdown(Shutdown::Both);
    there.join().ok()
}

#[cfg(test)]
#[path = "../../tests/common/agentmodel.rs"]
mod agentmodel;

#[cfg(test)]
mod tests {
    use super::agentmodel::Model;
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn served(m: &Model) -> Served {
        Served {
            name: "test-model".into(),
            port: m.port,
            key: "node-key".into(),
            ..Served::default()
        }
    }

    fn post(door: &Door, body: Value, path: &str, key: Option<&str>) -> (u16, String) {
        let mut c = TcpStream::connect((Ipv4Addr::LOCALHOST, door.port)).unwrap();
        let (body, key) = (body.to_string(), key.unwrap_or(door.key()));
        let head = format!("POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\n");
        let head = format!("{head}Content-Length: {}\r\n\r\n{body}", body.len());
        c.write_all(head.as_bytes()).unwrap();
        let mut c = BufReader::new(c);
        let (first, _) = head_of(&mut c);
        let mut all = String::new();
        let _ = c.read_to_string(&mut all);
        (first.split(' ').nth(1).unwrap().parse().unwrap(), all)
    }

    fn head_of(c: &mut impl BufRead) -> (String, HashMap<String, String>) {
        head(c).unwrap()
    }

    fn until(what: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !what() {
            assert!(Instant::now() < end, "it never happened");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    const CHAT: &str = "/v1/chat/completions";

    #[test]
    fn it_passes_on_the_model_and_nothing_else() {
        let m = Model::new(vec![], 131_072, true);
        let door = Door::open(served(&m), None, None).unwrap();
        let sent = json!({"model": "another", "stream": true, "messages": []});
        assert!(post(&door, sent, CHAT, None).1.contains("[DONE]"));
        assert_eq!(m.asked()[0]["model"], "test-model");
        for (path, key, code) in [
            ("/api/agent/answer", None, 404),
            ("/v1/../api/agent/answer", None, 404),
            ("/mcp", None, 404),
            (CHAT, Some("node-key"), 401),
        ] {
            assert_eq!(
                post(&door, json!({"messages": []}), path, key).0,
                code,
                "{path}"
            );
        }
        assert_eq!(post(&door, json!([1]), CHAT, None).0, 400);
        assert_eq!(m.asked().len(), 1);
    }

    #[test]
    fn it_holds_so_many_connections_and_no_more() {
        let m = Model::new(vec![], 131_072, true);
        let door = Door::open(served(&m), None, None).unwrap();
        let open = || TcpStream::connect((Ipv4Addr::LOCALHOST, door.port)).unwrap();
        let all: Vec<TcpStream> = (0..MAX_CONNS).map(|_| open()).collect();
        until(|| held(&door.shared.state).conns == MAX_CONNS);
        let mut more = open();
        assert_eq!(more.read(&mut [0]).unwrap_or(0), 0); // closed at once
        drop(all);
        until(|| held(&door.shared.state).conns == 0);
        let sent = json!({"stream": true, "messages": []});
        assert!(post(&door, sent, CHAT, None).1.contains("[DONE]"));
    }

    #[test]
    fn closing_it_hangs_up_on_the_model() {
        let m = Model::new(vec![], 131_072, true);
        let door = Door::open(served(&m), None, None).unwrap();
        m.hold(true);
        let (busy, port, key) = (door.busy(), door.port, door.key().to_string());
        let t = spawn(move || {
            let mut c = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            let head = format!("POST {CHAT} HTTP/1.1\r\nAuthorization: Bearer {key}\r\n");
            let _ = c.write_all(format!("{head}Content-Length: 2\r\n\r\n{{}}").as_bytes());
            let _ = c.read_to_end(&mut Vec::new());
        });
        until(|| !m.asked().is_empty());
        assert!(busy().0);
        let t0 = Instant::now();
        drop(door);
        t.join().unwrap();
        assert!(t0.elapsed() < Duration::from_secs(3));
        until(|| !busy().0);
        m.hold(false);
    }

    #[test]
    fn a_body_in_chunks() {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let to = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut there = l.accept().unwrap().0;
        there
            .write_all(b"3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\n")
            .unwrap();
        let body = |to: TcpStream| Body {
            from: BufReader::new(to),
            chunked: true,
            left: Some(0),
        };
        let mut all = String::new();
        body(to).read_to_string(&mut all).unwrap();
        assert_eq!(all, "abcde");
        // one that ends early is no answer
        let to = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        l.accept().unwrap().0.write_all(b"5\r\nab").unwrap();
        assert!(body(to).read_to_string(&mut String::new()).is_err());
    }

    #[derive(Default)]
    struct Fake {
        asked: AtomicBool,
        yes: AtomicBool,
    }

    impl Apps for Fake {
        fn tools(&self) -> Vec<Tool> {
            vec![Tool {
                name: "press".into(),
                description: "Press".into(),
                input_schema: json!({"type": "object"}),
            }]
        }

        fn step(&self, tool: &str, args: &Args, sid: &str) -> Result<String, Miss> {
            self.asked.store(true, Ordering::SeqCst);
            until(|| self.yes.load(Ordering::SeqCst));
            match tool {
                "press" => Ok(format!("{sid} pressed {}", args["ref"])),
                "stop" => Err(Halt::Stopped.into()),
                "panic" => panic!("on purpose"),
                _ => Err("The owner said no.".into()),
            }
        }
    }

    #[test]
    fn the_apps() {
        let (m, apps) = (Model::new(vec![], 0, true), Arc::new(Fake::default()));
        let keep = Duration::from_millis(50);
        let door = Door::keeping(served(&m), None, Some(apps.clone()), keep).unwrap();
        let mcp = |method: &str, params: Value| {
            let m = json!({"jsonrpc": "2.0", "id": 7, "method": method, "params": params});
            let (_, raw) = post(&door, m, "/mcp", None);
            let said = raw.split("data: ").nth(1).unwrap().to_string();
            (raw, serde_json::from_str::<Value>(&said).unwrap())
        };
        let list = json!({"jsonrpc": "2.0", "id": 7, "method": "tools/list"});
        assert_eq!(post(&door, list, "/mcp", Some("wrong")).0, 401);
        assert_eq!(post(&door, json!([]), "/mcp", None).0, 400);
        let hello = mcp("initialize", json!({"protocolVersion": "2025-06-18"})).1;
        assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");
        let note = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        assert_eq!(post(&door, note, "/mcp", None), (202, String::new()));
        let tools = mcp("tools/list", json!({})).1;
        assert_eq!(tools["result"]["tools"][0]["name"], "press");
        assert!(tools["result"]["tools"][0]["inputSchema"].is_object());
        assert_eq!(mcp("resources/list", json!({})).1["error"]["code"], -32601);
        let busy = door.busy();
        std::thread::scope(|s| {
            let call = json!({"name": "press", "arguments": {"ref": "e2"}});
            let t = s.spawn(|| mcp("tools/call", call));
            until(|| apps.asked.load(Ordering::SeqCst));
            assert!(busy().0, "the owner is asked: that is not a hang");
            std::thread::sleep(Duration::from_millis(200));
            apps.yes.store(true, Ordering::SeqCst);
            let (raw, said) = t.join().unwrap();
            assert!(raw.contains(": waiting"));
            let content = json!([{"type": "text", "text": "app1 pressed \"e2\""}]);
            let result = json!({"content": content, "isError": false});
            assert_eq!(said, json!({"jsonrpc": "2.0", "id": 7, "result": result}));
        });
        for (tool, why) in [("other", "The owner said no."), ("stop", "stopped")] {
            let said = mcp("tools/call", json!({"name": tool})).1["result"].clone();
            assert_eq!(said["isError"], true);
            assert_eq!(said["content"][0]["text"], why);
        }
        let said = mcp("tools/call", json!({"name": "panic"})).1;
        assert!(said["error"].is_object());
        assert!(!busy().0);
    }
}
