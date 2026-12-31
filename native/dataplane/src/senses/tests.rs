// SPDX-License-Identifier: AGPL-3.0-only
//! The host as its clients see it: files, the token and the socket.

use std::io::{BufRead as _, BufReader, Write as _};
#[cfg(windows)]
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::json;

use super::plugin::{Emit, OpError, Plugin};
use super::*;

/// A home with a short path (a socket's is limited), and its host while the test runs.
pub(super) struct Running {
    pub home: tempfile::TempDir,
    thread: Option<std::thread::JoinHandle<Result<(), String>>>,
}

pub(super) fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let by = Instant::now() + Duration::from_secs(20);
    while !ok() {
        assert!(Instant::now() < by, "waited for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub(super) fn start(edit: impl FnOnce(&mut Options) + Send + 'static) -> Running {
    let base = if cfg!(unix) {
        "/tmp".into()
    } else {
        std::env::temp_dir()
    };
    let home = tempfile::Builder::new()
        .prefix("bs")
        .tempdir_in(base)
        .unwrap();
    let at = home.path().to_owned();
    let thread = std::thread::spawn(move || {
        let mut o = Options::new(at);
        edit(&mut o);
        serve(o)
    });
    let token = home.path().join("run").join("senses.token");
    wait_for("the host", || token.is_file() || thread.is_finished());
    Running {
        home,
        thread: Some(thread),
    }
}

#[cfg(unix)]
type Sock = std::os::unix::net::UnixStream;
#[cfg(windows)]
type Sock = TcpStream;

pub(super) struct Client {
    r: BufReader<Sock>,
    id: u64,
}

impl Client {
    fn dial(home: &Path) -> Client {
        let run = home.join("run");
        #[cfg(unix)]
        let s = Sock::connect(run.join("senses.sock")).unwrap();
        #[cfg(windows)]
        let s = {
            let port = std::fs::read_to_string(run.join("senses.port")).unwrap();
            Sock::connect(("127.0.0.1", port.parse().unwrap())).unwrap()
        };
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        Client {
            r: BufReader::new(s),
            id: 0,
        }
    }

    pub fn open(home: &Path) -> Client {
        let mut c = Client::dial(home);
        let token = std::fs::read_to_string(home.join("run").join("senses.token")).unwrap();
        c.send(&json!({"op": "hello", "token": token}).to_string());
        assert_eq!(c.read()["ok"], true);
        c
    }

    fn send(&mut self, line: &str) {
        writeln!(self.r.get_mut(), "{line}").unwrap();
    }

    /// The next message; null when the host has closed the connection.
    fn read(&mut self) -> Value {
        let mut l = String::new();
        self.r.read_line(&mut l).unwrap();
        serde_json::from_str(&l).unwrap_or(Value::Null)
    }

    pub fn call(&mut self, op: &str, args: Value) -> Result<Value, String> {
        self.id += 1;
        self.send(&json!({"id": self.id, "op": op, "args": args}).to_string());
        loop {
            let mut r = self.read();
            assert!(!r.is_null(), "the host closed the connection");
            if r["id"] == self.id {
                return match r["error"].as_str() {
                    Some(e) => Err(e.to_owned()),
                    None => Ok(r["result"].take()),
                };
            }
        }
    }

    pub fn event(&mut self, name: &str) -> Value {
        loop {
            let r = self.read();
            assert!(!r.is_null(), "the host closed the connection");
            if r["event"] == name {
                return r;
            }
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let Some(t) = self.thread.take() else { return };
        if !std::thread::panicking() {
            Client::open(self.home.path())
                .call("shutdown", json!({}))
                .unwrap();
            t.join().unwrap().unwrap();
        }
    }
}

pub(super) type Asked = Arc<Mutex<Vec<(String, Value)>>>;

/// A plugin that says back what it was asked.
struct Echo(Emit, Asked);

impl Plugin for Echo {
    fn name(&self) -> &str {
        "eyes"
    }
    fn handle(&self, op: &str, args: Value) -> Result<Value, OpError> {
        self.1.lock().unwrap().push((op.to_owned(), args.clone()));
        match op {
            "look" => (self.0)(json!({"event": "looked"})),
            "find" => return Err(OpError::new("camera_off", "The camera is off.")),
            _ => {}
        }
        Ok(json!({"op": op, "args": args}))
    }
}

pub(super) fn with_echo() -> (Running, Asked) {
    let asked = Asked::default();
    let log = asked.clone();
    let r = start(move |o| {
        o.plugins
            .push(("eyes", Box::new(move |emit| Arc::new(Echo(emit, log)))));
    });
    (r, asked)
}

#[cfg(unix)]
fn mode(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

#[test]
fn its_files_are_private_and_go_with_it() {
    let r = start(|_| {});
    let home = r.home.path().to_owned();
    let run = home.join("run");
    #[cfg(unix)]
    {
        assert_eq!(mode(&run), 0o700);
        assert_eq!(mode(&run.join("senses.sock")), 0o600);
        assert_eq!(mode(&run.join("senses.token")), 0o600);
    }
    let second = serve(Options::new(home.clone()));
    assert_eq!(second, Err("another senses host is running".to_owned()));
    assert!(run.join("senses.token").is_file(), "the first one's stay");
    let kept = tempfile::tempdir().unwrap();
    let mut r = r;
    let home = std::mem::replace(&mut r.home, kept);
    Client::open(home.path())
        .call("shutdown", json!({}))
        .unwrap();
    r.thread.take().unwrap().join().unwrap().unwrap();
    for f in ["run/senses.sock", "run/senses.port", "run/senses.token"] {
        assert!(!home.path().join(f).exists(), "{f}");
    }
}

#[test]
fn nothing_answers_without_the_token() {
    let r = start(|_| {});
    let refused = json!({"ok": false, "error": "unauthorized"});
    for first in [
        r#"{"op": "hello", "token": "wrong"}"#,
        r#"{"op": "status"}"#,
    ] {
        let mut c = Client::dial(r.home.path());
        c.send(first);
        assert_eq!(c.read(), refused);
        assert!(c.read().is_null(), "and it is closed");
    }
    let mut c = Client::dial(r.home.path());
    c.send("not json");
    assert!(c.read().is_null());

    let mut c = Client::open(r.home.path());
    assert_eq!(c.call("status", json!({})).unwrap()["listening"], false);
    assert_eq!(c.call("nope", json!({})), Err("unknown op nope".to_owned()));
    c.send("not json");
    assert_eq!(c.read()["error"], "bad json");
}

#[test]
fn it_refuses_what_is_too_long_and_calls_without_consent() {
    let r = start(|_| {});
    let mut c = Client::open(r.home.path());
    let mut refused = |op, args| c.call(op, args).unwrap_err();
    let call = json!({"on": true, "call_capture": "zoom"});
    assert!(refused("listen", call).contains("consent"));
    let call = json!({"on": true, "call_capture": "a b;c", "consent": true});
    assert!(refused("listen", call).contains("a name like zoom"));
    assert!(refused("listen", json!({"mode": "loud"})).contains("direct or ambient"));
    let long = "A".repeat((61 * 32_000usize).div_ceil(3) * 4);
    assert_eq!(
        refused("transcribe", json!({"pcm_b64": long})),
        "audio over 60 s"
    );
    let long = "A".repeat((11 * 32_000usize).div_ceil(3) * 4);
    assert_eq!(
        refused("sounds", json!({"pcm_b64": long})),
        "audio over 10 s"
    );
    assert_eq!(
        refused("sounds", json!({"pcm_b64": "AAAA"})),
        brahma_senses::models::NO_SOUNDS
    );
    assert_eq!(
        refused("tts", json!({"text": "a".repeat(2001)})),
        "text over 2000 characters"
    );
    assert_eq!(refused("tts", json!({"text": " "})), "nothing to say");
    assert_eq!(
        refused("listen", json!({"on": true})),
        brahma_senses::models::NO_VOICE
    );
    assert!(refused("play", json!({"wav_b64": "AAAA"})).contains("send a WAV"));
}

#[test]
fn turning_a_part_off_in_settings_stops_it_at_once() {
    let (r, asked) = with_echo();
    let settings = r.home.path().join("settings.json");
    let mut c = Client::open(r.home.path());
    let parts =
        json!({"capabilities": {"perception": {"parts": {"hearing": false, "vision": false}}}});
    std::fs::write(&settings, parts.to_string()).unwrap();
    assert!(c
        .call("tts", json!({"text": "Hi."}))
        .unwrap_err()
        .contains("(voice) is turned off"));
    assert!(c.call("status", json!({})).is_ok(), "housekeeping goes on");
    let look = json!({"name": "eyes", "op": "look"});
    assert!(c
        .call("plugin", look)
        .unwrap_err()
        .contains("(camera) is turned off"));
    c.call("heartbeat", json!({"want": true})).unwrap();
    assert_eq!(
        asked.lock().unwrap().as_slice(),
        [("heartbeat".to_owned(), json!({"want": false}))],
        "the camera is told to close"
    );
}

#[test]
fn a_part_is_on_unless_settings_say_otherwise() {
    let home = tempfile::tempdir().unwrap();
    let on = |text: &str| {
        std::fs::write(home.path().join("settings.json"), text).unwrap();
        part_on(home.path(), "hearing")
    };
    assert!(part_on(home.path(), "hearing"), "no settings yet");
    assert!(on("{}"));
    assert!(on(
        r#"{"capabilities": {"perception": {"parts": {"vision": false}}}}"#
    ));
    assert!(!on(r#"{"capabilities": {"perception": false}}"#));
    assert!(!on(
        r#"{"capabilities": {"perception": {"enabled": false}}}"#
    ));
    assert!(!on(
        r#"{"capabilities": {"perception": {"parts": {"hearing": false}}}}"#
    ));
    assert!(!on("{"), "a file that can't be read turns everything off");
}

#[test]
fn a_plugin_is_reached_by_its_name_and_only_a_camera_page_beats_for_it() {
    let (r, asked) = with_echo();
    let home = r.home.path();
    let (mut c, mut hears) = (Client::open(home), Client::open(home));
    hears.call("subscribe", json!({})).unwrap();
    let look = json!({"name": "eyes", "op": "look", "args": {"x": 1}});
    let said = c.call("plugin", look);
    assert_eq!(said, Ok(json!({"op": "look", "args": {"x": 1}})));
    assert_eq!(hears.event("looked")["plugin"], "eyes");
    let mut refused = |name, op| {
        c.send(&json!({"id": 99, "op": "plugin", "args": {"name": name, "op": op}}).to_string());
        c.read()
    };
    let off = json!({"id": 99, "ok": false, "code": "camera_off", "error": "The camera is off."});
    assert_eq!(refused("eyes", "find"), off);
    assert_eq!(refused("nose", "smell")["code"], "unknown_op");

    asked.lock().unwrap().clear();
    let beat = c.call("heartbeat", json!({"page": "p"})).unwrap();
    assert!(
        beat.get("eyes").is_none(),
        "the voice page alone never reaches the camera"
    );
    assert!(asked.lock().unwrap().is_empty());
    let beat = c.call("heartbeat", json!({"want": true})).unwrap();
    assert_eq!(beat["eyes"]["args"], json!({"want": true}));
}
