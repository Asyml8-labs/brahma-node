// SPDX-License-Identifier: AGPL-3.0-only
//! What the host does with what it hears and says. No microphone is used.

use super::super::tests::wait_for;
use super::*;

fn host(edit: impl FnOnce(&mut Options)) -> (tempfile::TempDir, Arc<Host>) {
    let home = tempfile::tempdir().unwrap();
    std::fs::create_dir(home.path().join("run")).unwrap();
    let mut o = Options::new(home.path().to_owned());
    edit(&mut o);
    (home, Host::new(o))
}

/// The events until now.
fn drain(rx: &Receiver<Arc<str>>) -> Vec<Value> {
    rx.try_iter()
        .map(|l| serde_json::from_str(&l).unwrap())
        .collect()
}

fn next(rx: &Receiver<Arc<str>>, name: &str) -> Value {
    loop {
        let l = rx.recv_timeout(Duration::from_secs(60)).expect(name);
        let ev: Value = serde_json::from_str(&l).unwrap();
        if ev["event"] == name {
            return ev;
        }
    }
}

#[test]
fn it_goes_only_after_half_an_hour_of_nothing() {
    let late = 1000.0 + IDLE_EXIT_S + 1.0;
    assert!(idle(late, 1000.0, false, 0));
    assert!(!idle(late - 2.0, 1000.0, false, 0));
    assert!(!idle(late, 1000.0, true, 0), "listening");
    assert!(!idle(late, 1000.0, false, 1), "a page reads the events");
}

#[test]
fn an_utterance_becomes_a_prompt_a_command_or_a_line() {
    let (_home, h) = host(|_| {});
    let rx = h.subscribe();
    h.utterance("Hello.", "me", json!({}));
    assert!(drain(&rx).is_empty(), "not listening");
    {
        let mut st = h.state();
        (st.listening, st.owner) = (true, Some("p".into()));
    }
    h.utterance(" What time is it? ", "me", json!({"engine": "parakeet"}));
    let ev = next(&rx, "utterance");
    assert_eq!(ev["prompt"], "What time is it?");
    assert_eq!((&ev["kind"], &ev["owner"]), (&json!("prompt"), &json!("p")));
    assert_eq!(ev["engine"], "parakeet");

    h.speaking(&json!({"on": true})).unwrap();
    h.utterance("Stop talking.", "me", json!({}));
    assert_eq!(next(&rx, "command")["command"], "stop_speaking");
    h.speaking(&json!({"on": false})).unwrap();

    // in Ambient mode what is not said to Brahma is neither passed on nor kept
    h.mode(&json!({"mode": "ambient"})).unwrap();
    drain(&rx);
    h.partial("We ship on", "me");
    h.utterance("We ship on Friday.", "me", json!({}));
    let named = |ev: &Value| ["partial", "utterance"].contains(&ev["event"].as_str().unwrap());
    assert!(!drain(&rx).iter().any(named));
    assert_eq!(h.ambient(&json!({})).unwrap()["transcript"], "");
    h.partial("When do we ship, Mybrahma", "me");
    assert_eq!(next(&rx, "partial")["text"], "When do we ship, Mybrahma");
    h.utterance("When do we ship, Mybrahma?", "me", json!({}));
    assert_eq!(
        next(&rx, "utterance")["prompt"],
        "When do we ship, Mybrahma?"
    );

    // while a call is transcribed, both sides are kept
    h.state().want.call = Some("zoom".into());
    h.utterance("And the invoice?", "others", json!({}));
    h.state().interp = Interpreter::new(Mode::Ambient);
    h.utterance("We send it on Friday.", "me", json!({}));
    let room = h.ambient(&json!({})).unwrap();
    let text = room["transcript"].as_str().unwrap();
    assert_eq!(room["items"].as_array().unwrap().len(), 2);
    assert!(text.ends_with("Me: We send it on Friday."), "{text}");
    h.ambient_clear(&json!({})).unwrap();
    assert_eq!(h.ambient(&json!({})).unwrap()["transcript"], "");

    h.utterance("Brahma, stop listening.", "me", json!({}));
    wait_for("the pause", || h.state().paused);
    h.utterance("Still there?", "me", json!({}));
    assert_eq!(h.state().heard, 7, "nothing is heard while paused");
}

#[test]
fn it_stops_listening_when_no_page_is_open() {
    let (_home, h) = host(|o| o.heartbeat_s = 0.2);
    h.heartbeat(&json!({"page": "a"})).unwrap();
    {
        let mut st = h.state();
        (st.listening, st.owner) = (true, Some("gone".into()));
    }
    h.look_after();
    assert_eq!(
        h.state().owner.as_deref(),
        Some("a"),
        "the open page takes over"
    );
    assert!(h.state().listening);
    std::thread::sleep(Duration::from_millis(250));
    h.look_after();
    assert!(!h.state().listening);
    // a page that was only slow, or connects anew, learns why, so it can go on listening
    assert_eq!(h.status()["stopped"], "no chat page open");

    h.heartbeat(&json!({"page": "a"})).unwrap();
    h.state().listening = true;
    let st = h.page_closed(&json!({"page": "a"})).unwrap();
    assert_eq!(st["listening"], false, "at once when the last page closes");
    h.state().listening = true;
    let st = h.listen(&json!({"on": false})).unwrap();
    assert_eq!(st["stopped"], "turned off");
    h.state().listening = true;
    assert!(h.status()["stopped"].is_null());
}

#[test]
fn the_microphone_is_ducked_while_brahma_speaks() {
    let (_home, h) = host(|_| {});
    let rx = h.subscribe();
    let r = h.speaking(&json!({"on": true, "for_s": 5})).unwrap();
    assert_eq!(r["ducked"], true);
    assert_eq!(next(&rx, "duck")["on"], true);
    h.speaking(&json!({"on": false})).unwrap();
    assert!(h.state().ducked, "the room's echo first");
    assert_eq!(next(&rx, "duck")["on"], false);

    h.state().want.headphones = true;
    assert_eq!(h.speaking(&json!({"on": true})).unwrap()["ducked"], false);
    h.partial("wait", "me");
    next(&rx, "barge_in");
}

/// The macOS listener's side of the conversation, played by a script.
#[cfg(unix)]
#[test]
fn the_native_listener_is_started_paused_and_replaced() {
    use std::os::unix::fs::PermissionsExt as _;
    let (home, h) = host(|_| {});
    let exe = home.path().join("bin").join("ears");
    std::fs::create_dir(exe.parent().unwrap()).unwrap();
    let script = r#"#!/bin/sh
echo "$@" >> "$0.args"
echo '{"type": "partial", "text": "what is"}'
echo '{"type": "utterance", "text": "What is two plus two?", "seconds": 1.5}'
while read -r word; do
  echo "$word" >> "$0.words"
  [ "$word" = quit ] && exit 0
  [ "$word" = resume ] && { echo '{"type": "status", "state": "error", "message": "no microphone"}'; exit 1; }
done
"#;
    std::fs::write(&exe, script).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
    let read = |ext: &str| std::fs::read_to_string(exe.with_extension(ext)).unwrap_or_default();
    let rx = h.subscribe();
    {
        let mut st = h.state();
        st.listening = true;
        st.source = Some(Source::Native);
        st.want = Want {
            call: Some("zoom,teams".into()),
            headphones: true,
        };
    }
    h.start_ears().unwrap();
    assert_eq!(next(&rx, "partial")["text"], "what is");
    let ev = next(&rx, "utterance");
    assert_eq!(
        (&ev["engine"], &ev["seconds"]),
        (&json!("apple"), &json!(1.5))
    );
    assert_eq!(
        read("args"),
        "--partial --pause-ms 500 --app zoom --app teams --headphones\n"
    );
    h.pause("paused");
    assert!(h.state().ears.is_none());
    assert_eq!(
        read("words"),
        "quit\n",
        "it ended, so the microphone is off"
    );

    h.resume(&json!({})).unwrap();
    next(&rx, "utterance");
    h.duck(true);
    h.duck(false);
    wait_for("the listener's end", || !h.state().listening);
    assert_eq!(read("words"), "quit\npause\nresume\n");
    assert_eq!(h.state().ears_error.as_deref(), Some("no microphone"));
}

#[test]
fn stopping_playback_drops_what_waits() {
    let (_home, h) = host(|_| {});
    let rx = h.subscribe();
    h.playing.lock().unwrap().0 = 1;
    h.stop_playback(&json!({})).unwrap();
    h.play_one(0, &tts::wav_bytes(&[0.0; 2400], 24_000)); // queued before the stop
    assert_eq!(next(&rx, "playback")["on"], false, "it was never played");
}

/// The real models: BRAHMA_VOICE_MODELS is a BRAHMA_HOME that has them.
fn with_models() -> Option<Arc<Host>> {
    let from = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|p| !p.is_empty());
    let Some(from) = from else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return None;
    };
    Some(Host::new(Options::new(from.into())))
}

fn say(h: &Host, a: Value) -> Vec<u8> {
    let r = h.tts(&a).unwrap();
    assert_eq!(r["sr"], 24_000);
    B64.decode(r["wav_b64"].as_str().unwrap()).unwrap()
}

#[test]
fn it_hears_what_it_says() {
    let Some(h) = with_models() else { return };
    let rx = h.subscribe();
    let listen = json!({"on": true, "page": "p", "mode": "ambient", "source": "browser"});
    let st = h.listen(&listen).unwrap();
    assert_eq!(
        (&st["source"], &st["engine"]),
        (&json!("browser"), &json!("parakeet"))
    );
    for (voice, engine, text) in [
        ("marius", "pocket", "We should ship the release on Friday."),
        ("am_michael", "kokoro", "Brahma, what did we just discuss?"),
    ] {
        let wav = say(&h, json!({"text": text, "voice": voice, "engine": engine}));
        // 24 kHz to 16 kHz, then a pause that ends the utterance
        let x: Vec<f32> = pcm16_to_float(&wav[44..]);
        let at = |i: usize| {
            let p = i as f32 * 1.5;
            let (a, b) = (x[p as usize], x.get(p as usize + 1).copied().unwrap_or(0.0));
            a + (b - a) * p.fract()
        };
        let heard = (0..x.len() * 2 / 3).map(at).chain([0.0; SR]);
        let pcm: Vec<u8> = heard
            .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
            .collect();
        for chunk in pcm.chunks(3200) {
            let r = h.audio(&json!({"pcm_b64": B64.encode(chunk)})).unwrap();
            assert_eq!(r["accepted"], true);
        }
    }
    let said = next(&rx, "utterance"); // the first was not said to Brahma
    assert_eq!(said["kind"], "prompt", "{said}");
    assert_eq!(h.state().heard, 2);
    assert!(
        said["prompt"].as_str().unwrap().contains("discuss"),
        "{said}"
    );
    let st = h.status();
    assert_eq!(
        st["loaded"],
        json!({"stt": true, "tts": true, "pocket": true, "vad": "silero-vad"})
    );
}

#[test]
fn the_voices_are_those_installed() {
    let Some(h) = with_models() else { return };
    let v = h.voices(&json!({})).unwrap();
    assert_eq!(v["default"], "kokoro:af_heart");
    let kokoro: Vec<&str> = v["kokoro"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for name in ["af_heart", "am_michael", "bm_fable"] {
        assert!(kokoro.contains(&name), "{name}");
    }
    let pocket = json!([{"id": "alba", "name": "Alba"}, {"id": "marius", "name": "Marius"}]);
    assert_eq!(v["pocket"], pocket);
}

/// The enterprise build leaves Kokoro out, whatever is on the disk.
#[test]
fn a_build_without_kokoro_never_runs_it() {
    let (home, h) = host(|o| o.without_kokoro = Some("Kokoro is not in this build.".into()));
    for f in models::TTS.need {
        let p = models::TTS.path(home.path()).join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "x").unwrap();
    }
    assert!(models::TTS.installed(home.path()));
    assert_eq!(h.status()["available"]["tts"], false);
    assert_eq!(h.voices(&json!({})).unwrap()["kokoro"], json!([]));
    if !tts::say_available() {
        let e = h
            .tts(&json!({"text": "Hi.", "engine": "kokoro"}))
            .unwrap_err();
        assert_eq!(e.message, models::NO_VOICE);
    }
}

/// A listener that hears "Good night" as its microphone goes off, and logs what it is told.
#[cfg(unix)]
const EARS: &str = r#"#!/bin/sh
echo '{"type":"status","state":"listening"}'
while read w; do
  echo "$w" >> "$0.log"
  case "$w" in
    rest*) echo '{"type":"utterance","speaker":"me","text":"Good night."}'
           [ -e "$0.deaf" ] || echo '{"type":"status","state":"resting","rest":'"${w#rest }"'}';;
    quit) exit;;
  esac
done
"#;

#[cfg(unix)]
#[test]
fn push_to_talk_hears_to_the_end_and_lets_the_listener_rest() {
    use std::os::unix::fs::PermissionsExt as _;
    let (home, h) = host(|_| {});
    let exe = home.path().join("bin").join("ears");
    std::fs::create_dir(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, EARS).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    let rx = h.subscribe();
    h.start_ears().unwrap();
    {
        let mut st = h.state();
        (st.listening, st.source) = (true, Some(Source::Native));
    }
    wait_for("the microphone", || h.state().ready);
    let log = || std::fs::read_to_string(home.path().join("bin/ears.log")).unwrap_or_default();

    let st = h.talk(&json!({"on": false})).unwrap();
    assert_eq!(
        (&st["paused"], &st["finishing"]),
        (&json!(true), &json!(true))
    );
    assert_eq!(next(&rx, "utterance")["prompt"], "Good night.");
    next(&rx, "released");
    h.utterance("Said later.", "me", json!({}));
    assert_eq!(h.state().heard, 1, "nothing after it was let go");
    let st = h.talk(&json!({"on": false})).unwrap();
    assert!(st["finishing"].is_null(), "it is off already");

    // pressed while Brahma talks: it stops, and the same listener goes on at once
    h.speaking(&json!({"on": true, "for_s": 60})).unwrap();
    let st = h.talk(&json!({"on": true})).unwrap();
    assert_eq!(
        (&st["paused"], &st["ducked"], &st["speaking"]),
        (&json!(false), &json!(false), &json!(false))
    );
    wait_for("the listener", || log() == "rest 1\npause\nresume\nwake\n");
    assert_eq!(h.state().ears_run, 1);

    // one that never says that its microphone is off is ended
    // (2.5 s after the last release: a quick press and release in between start the wait again)
    std::fs::write(home.path().join("bin/ears.deaf"), "").unwrap();
    h.talk(&json!({"on": false})).unwrap();
    std::thread::sleep(Duration::from_millis(1500));
    h.talk(&json!({"on": true})).unwrap();
    h.talk(&json!({"on": false})).unwrap();
    // the end of the release before is late: what is said now still counts
    h.ears_said(1, &json!({"type": "status", "state": "resting", "rest": 2}));
    assert!(h.state().finishing);
    std::thread::sleep(Duration::from_millis(1700));
    assert!(h.state().ears.is_some() && h.state().finishing);
    assert_eq!(next(&rx, "released")["rest"], 3);
    assert!(h.state().ears.is_none() && h.state().paused);
}

/// A host that listens through `script`, played by sh.
#[cfg(unix)]
fn native_host(script: &str) -> (tempfile::TempDir, Arc<Host>) {
    use std::os::unix::fs::PermissionsExt as _;
    let (home, h) = host(|_| {});
    let exe = home.path().join("bin").join("ears");
    std::fs::create_dir(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, script).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    h.start_ears().unwrap();
    {
        let mut st = h.state();
        (st.listening, st.source) = (true, Some(Source::Native));
    }
    (home, h)
}

#[cfg(unix)]
#[test]
fn a_press_starts_a_new_listener_when_the_old_one_no_longer_takes_orders() {
    let (_home, h) = native_host(
        r#"#!/bin/sh
echo '{"type":"status","state":"listening"}'
read w
echo '{"type":"status","state":"resting","rest":1}'
exec <&-
exec sleep 30
"#,
    );
    let rx = h.subscribe();
    wait_for("the microphone", || h.state().ready);
    h.talk(&json!({"on": false})).unwrap();
    next(&rx, "released");
    std::thread::sleep(Duration::from_millis(300)); // its stdin is closed, its output is not
    let st = h.talk(&json!({"on": true})).unwrap();
    assert_eq!(st["paused"], false);
    assert_eq!(h.state().ears_run, 2);
    wait_for("the new one's microphone", || h.state().ready);
}

#[cfg(unix)]
#[test]
fn letting_go_does_not_wait_for_a_listener_that_is_still_starting() {
    let (home, h) = native_host(
        r#"#!/bin/sh
until [ -e "$0.go" ]; do sleep 0.05; done
echo '{"type":"status","state":"listening"}'
exec sleep 30
"#,
    );
    let st = h.talk(&json!({"on": false})).unwrap();
    assert_eq!(st["paused"], true);
    assert!(st["finishing"].is_null(), "it has heard nothing");
    assert!(!h.state().finishing);
    // it goes on starting (it may be loading its speech model), but its microphone can't stay on
    std::thread::sleep(Duration::from_secs_f64(REST_S + 0.5));
    assert!(h.state().ears.is_some());
    std::fs::write(home.path().join("bin/ears.go"), "").unwrap();
    wait_for("the listener's end", || h.state().ears.is_none());
    assert!(h.state().paused);
}

#[cfg(unix)]
#[test]
fn a_listener_that_ends_while_it_finishes_leaves_nothing_to_wait_for() {
    let (_home, h) = native_host(
        r#"#!/bin/sh
echo '{"type":"status","state":"listening"}'
read w
echo '{"type":"utterance","speaker":"me","text":"Good night."}'
"#,
    );
    let rx = h.subscribe();
    wait_for("the microphone", || h.state().ready);
    let let_go = Instant::now();
    h.talk(&json!({"on": false})).unwrap();
    assert_eq!(next(&rx, "utterance")["prompt"], "Good night.");
    assert_eq!(next(&rx, "released")["rest"], 1);
    assert!(let_go.elapsed().as_secs_f64() < REST_S);
}
