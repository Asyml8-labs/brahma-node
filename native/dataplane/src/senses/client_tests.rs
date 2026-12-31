// SPDX-License-Identifier: AGPL-3.0-only
//! A senses host that cannot start costs its callers nothing. The stand-ins are #! scripts and a
//! Unix socket, so these run where there are both.
#![cfg(unix)]

use std::io::{BufRead as _, BufReader};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::net::UnixListener;

use super::*;

pub(in crate::senses) const TOKEN: &str = "let-me-in";

/// A home short enough for a socket's path.
pub(in crate::senses) fn home() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("bsc")
        .tempdir_in("/tmp")
        .unwrap()
}

/// How to start `script` in place of the host. It notes each start in `starts`.
pub(in crate::senses) fn stand_in(home: &Path, script: &str) -> Launch {
    let exe = home.join("expertd");
    let starts = home.join("starts");
    let text = format!(
        "#!/bin/sh\necho \"$BRAHMA_HOME $*\" >> {}\n{script}\n",
        starts.display()
    );
    std::fs::write(&exe, text).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
    Launch {
        home: home.into(),
        exe: Some(exe),
        args: vec!["--without-kokoro".into(), "no espeak".into()],
        env: BTreeMap::new(),
    }
}

pub(in crate::senses) fn starts(home: &Path) -> Vec<String> {
    let s = std::fs::read_to_string(home.join("starts")).unwrap_or_default();
    s.lines().map(String::from).collect()
}

/// Serves the host's protocol under `home`: each op is answered with what `reply` makes of it
/// (nothing more is said after an Err), and a subscriber hears one event before the end.
pub(in crate::senses) fn serve(
    home: &Path,
    reply: impl Fn(&str, &Value) -> Result<Value, String> + Send + Sync + 'static,
) {
    let run = home.join("run");
    crate::senses::private_dir(&run).unwrap();
    std::fs::write(run.join("senses.token"), format!("{TOKEN}\n")).unwrap();
    let private = std::fs::Permissions::from_mode(0o600);
    std::fs::set_permissions(run.join("senses.token"), private).unwrap();
    let l = UnixListener::bind(run.join("senses.sock")).unwrap();
    let reply = Arc::new(reply);
    std::thread::spawn(move || {
        for s in l.incoming() {
            let (s, reply) = (s.unwrap(), reply.clone());
            std::thread::spawn(move || {
                let mut out = s.try_clone().unwrap();
                for line in BufReader::new(s).lines() {
                    let m: Value = match line {
                        Ok(l) => serde_json::from_str(&l).unwrap(),
                        Err(_) => return,
                    };
                    let op = m["op"].as_str().unwrap();
                    let mut say = |v: Value| out.write_all(format!("{v}\n").as_bytes());
                    let said = match op {
                        "hello" if m["token"] == TOKEN => say(json!({"ok": true})),
                        "hello" => say(json!({"ok": false, "error": "bad token"})),
                        "subscribe" => {
                            say(json!({"event": "early"})).unwrap();
                            say(json!({"id": 1, "ok": true, "result": {"state": "off"}})).unwrap();
                            say(json!({"event": "partial", "text": "hel"})).unwrap();
                            return;
                        }
                        op => match reply(op, &m["args"]) {
                            Ok(r) => say(json!({"id": 1, "ok": true, "result": r})),
                            Err(e) => say(json!({"id": 1, "ok": false, "error": e, "code": e})),
                        },
                    };
                    if said.is_err() {
                        return;
                    }
                }
            });
        }
    });
}

const T: Duration = Duration::from_secs(5);
const NOW: Option<Duration> = Some(Duration::ZERO);

fn unavailable(r: Result<Value, Error>) -> (&'static str, String) {
    match r.unwrap_err() {
        Error::Unavailable { state, message, .. } => (state, message),
        e => panic!("{e}"),
    }
}

fn settle(c: &Client) -> Value {
    let t0 = Instant::now();
    while c.state()["state"] == "starting" && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
    }
    c.state()
}

#[test]
fn a_crash_at_start_fails_every_caller_at_once_and_is_tried_once() {
    let h = home();
    let c = Client::new(stand_in(h.path(), "exit 3"));
    assert_eq!(c.state(), json!({"state": "idle"}));
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let t = Instant::now();
                let (state, _) = unavailable(c.call("heartbeat", &json!({}), T, NOW));
                assert!(["starting", "down"].contains(&state));
                assert!(t.elapsed() < Duration::from_secs(1), "waited for a start");
            });
        }
    });
    let st = settle(&c);
    assert_eq!(st["state"], "down");
    let e = st["error"].as_str().unwrap();
    assert!(e.contains("exited during startup (code 3)"), "{e}");
    assert!((3.0..=5.0).contains(&st["retry_after_s"].as_f64().unwrap()));
    // in the backoff even a caller that would wait is answered at once, and nothing starts
    let t = Instant::now();
    let (state, m) = unavailable(c.call("listen", &json!({}), T, Some(START_WAIT)));
    assert!(state == "down" && m.contains("exited during startup"));
    assert!(t.elapsed() < Duration::from_secs(1));
    let started = starts(h.path());
    let me = std::process::id();
    let want = format!(
        "{} senses --parent {me} --without-kokoro no espeak",
        h.path().display()
    );
    assert_eq!(started, [want]);
    // the backoff is this process's: nothing on disk tells of it but the host's own log
    let left: Vec<_> = std::fs::read_dir(h.path().join("run"))
        .unwrap()
        .map(|f| f.unwrap().file_name())
        .collect();
    assert_eq!(left, ["senses.log"]);
    assert_eq!(Client::new(c.launch()).state(), json!({"state": "idle"}));
}

#[test]
fn a_host_that_never_answers_is_given_up_on() {
    let h = home();
    let launch = stand_in(h.path(), "exec sleep 3");
    let c = Client::with_wait(launch, Duration::from_secs(1));
    let (state, _) = unavailable(c.call("status", &json!({}), T, NOW));
    assert_eq!(state, "starting");
    assert_eq!(c.state(), json!({"state": "starting"}));
    let (state, m) = unavailable(c.call("listen", &json!({}), T, Some(T)));
    assert!(
        state == "down" && m.contains("did not start within 1 s"),
        "{m}"
    );
    assert_eq!(starts(h.path()).len(), 1);
}

#[test]
fn a_missing_program_says_what_to_do() {
    let h = home();
    let mut launch = stand_in(h.path(), "");
    launch.exe = None;
    let (_, m) = unavailable(Client::new(launch).call("tts", &json!({}), T, Some(T)));
    assert!(m.contains("run the installer again"), "{m}");
}

#[test]
fn a_caller_that_waits_gets_the_host_it_started() {
    let h = home();
    let c = Client::new(stand_in(h.path(), "exec sleep 5"));
    let at = h.path().to_owned();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        serve(&at, |op, args| Ok(json!({"op": op, "args": args})));
    });
    let r = c.call("listen", &json!({"on": true}), T, Some(T)).unwrap();
    assert_eq!(r, json!({"op": "listen", "args": {"on": true}}));
    assert!(c.running());
    assert_eq!(c.state(), json!({"state": "idle"}));
}

#[test]
fn the_backoff_doubles_to_a_minute_and_a_good_start_ends_it() {
    let mut s = Starts::default();
    let waits: Vec<u64> = (0..7)
        .map(|_| {
            s.end(Err("no".into()));
            s.down().unwrap().as_secs_f64().round() as u64
        })
        .collect();
    assert_eq!(waits, [5, 10, 20, 40, 60, 60, 60]);
    s.end(Ok(()));
    assert!(s.down().is_none() && s.fails == 0 && s.error.is_empty());
}

#[test]
fn a_caller_that_starts_nothing_starts_nothing() {
    let h = home();
    let c = Client::new(stand_in(h.path(), "exit 0"));
    assert!(matches!(
        c.call("shutdown", &json!({}), T, None),
        Err(Error::Failed(_))
    ));
    assert_eq!(c.state(), json!({"state": "idle"}));
    assert!(starts(h.path()).is_empty());
}

#[test]
fn a_running_host_answers_refuses_and_says_what_it_hears() {
    let h = home();
    serve(h.path(), |op, _| match op {
        "tts" => Err("no text".into()),
        _ => Ok(json!({"text": "é".repeat(100_000)})), // longer than one read
    });
    let c = Client::new(stand_in(h.path(), ""));
    let r = c.call("transcribe", &json!({}), T, None).unwrap();
    assert_eq!(r["text"].as_str().unwrap().chars().count(), 100_000);
    let e = c.call("tts", &json!({}), T, None).unwrap_err();
    assert_eq!(e.to_string(), "SensesError: no text");
    let heard: Vec<Value> = c.events(None).unwrap().collect();
    let kinds: Vec<_> = heard.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["early", "status", "partial"]);
    assert_eq!(heard[1]["state"], "off");
}

#[test]
fn a_token_others_can_read_is_refused() {
    let h = home();
    serve(h.path(), |_, _| Ok(json!({})));
    let c = Client::new(stand_in(h.path(), ""));
    let token = h.path().join("run/senses.token");
    std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o644)).unwrap();
    let e = c.call("status", &json!({}), T, None).unwrap_err();
    assert!(e.message().contains("0600"), "{e}");
}
