// SPDX-License-Identifier: AGPL-3.0-only
//! Voice end to end, as the node uses it: the client starts `brahma-expertd senses` and talks to it
//! over its socket (a loopback port on Windows). Needs the speech models: BRAHMA_VOICE_MODELS
//! names the BRAHMA_HOME that has them. To run it on a computer without a compiler, set
//! BRAHMA_VOICE_EXPERTD to the program.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use brahma_dataplane::senses::client::{Client, Launch};
#[cfg(target_os = "macos")]
use brahma_senses::{stt::pcm16_to_float, tts::wav_bytes};
use serde_json::{json, Value};

const SPEECH: &[u8] = include_bytes!("../../senses/tests/data/speech.pcm");
const SLOW: Duration = Duration::from_secs(300);

fn call(c: &Client, op: &str, args: Value) -> Value {
    c.call(op, &args, SLOW, Some(Duration::from_secs(60)))
        .unwrap_or_else(|e| panic!("{op}: {e}"))
}

/// A home that has `from`'s models without copying them where links are allowed.
fn home_with(from: &Path) -> tempfile::TempDir {
    let home = tempfile::Builder::new().prefix("bv").tempdir().unwrap();
    let to = home.path().join("models");
    #[cfg(unix)]
    std::os::unix::fs::symlink(from.join("models"), to).unwrap();
    #[cfg(windows)]
    {
        fn copy(from: &Path, to: &Path) {
            std::fs::create_dir_all(to).unwrap();
            for e in std::fs::read_dir(from).unwrap().map(Result::unwrap) {
                let to = to.join(e.file_name());
                if e.path().is_dir() {
                    copy(&e.path(), &to);
                } else if std::fs::hard_link(e.path(), &to).is_err() {
                    std::fs::copy(e.path(), &to).unwrap();
                }
            }
        }
        copy(&from.join("models"), &to);
    }
    home
}

/// A WAV of 16-bit mono samples as 16 kHz PCM, by linear interpolation.
fn at_16k(wav: &[u8]) -> Vec<u8> {
    assert_eq!(&wav[..4], b"RIFF");
    let sr = u32::from_le_bytes(wav[24..28].try_into().unwrap()) as f64;
    let s: Vec<f64> = wav[44..]
        .chunks_exact(2)
        .map(|b| f64::from(i16::from_le_bytes([b[0], b[1]])))
        .collect();
    let n = (s.len() as f64 * 16_000.0 / sr) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let at = i as f64 * sr / 16_000.0;
        let (a, b) = (at as usize, (at as usize + 1).min(s.len() - 1));
        let v = s[a] + (s[b] - s[a]) * at.fract();
        out.extend_from_slice(&(v as i16).to_le_bytes());
    }
    out
}

fn words(text: &Value) -> String {
    let keep = |c: &char| c.is_alphanumeric() || *c == ' ';
    let text = text.as_str().unwrap().to_lowercase();
    text.chars().filter(keep).collect()
}

#[test]
fn it_hears_speaks_and_listens() {
    let Some(from) = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|h| !h.is_empty()) else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return;
    };
    let home = home_with(&PathBuf::from(from));
    let exe = std::env::var_os("BRAHMA_VOICE_EXPERTD").map_or_else(
        || env!("CARGO_BIN_EXE_brahma-expertd").into(),
        PathBuf::from,
    );
    let c = Client::new(Launch {
        home: home.path().into(),
        exe: Some(exe),
        ..Launch::default()
    });

    let t = Instant::now();
    let status = call(&c, "status", json!({}));
    eprintln!("host up in {:?}: {}", t.elapsed(), status["available"]);
    assert_eq!(status["available"]["stt"], true);

    let heard = call(&c, "transcribe", json!({"pcm_b64": B64.encode(SPEECH)}));
    eprintln!("heard {heard}");
    assert_eq!(heard["text"], "What time is it?");

    let voices = call(&c, "voices", json!({}));
    let mut all = vec![];
    for id in ["af_heart", "am_michael", "bm_fable"] {
        assert!(voices["kokoro"].as_array().unwrap().contains(&json!(id)));
        all.push(("kokoro", id.to_owned()));
    }
    let pocket = voices["pocket"].as_array().unwrap();
    if pocket.is_empty() {
        eprintln!("skipped: the Pocket TTS voices are not installed");
    }
    for v in pocket {
        all.push(("pocket", v["id"].as_str().unwrap().to_owned()));
    }
    for (engine, voice) in all {
        let said = json!({"text": "The meeting is on Friday.", "engine": engine, "voice": voice});
        let said = call(&c, "tts", said);
        let wav = B64.decode(said["wav_b64"].as_str().unwrap()).unwrap();
        let back = json!({"pcm_b64": B64.encode(at_16k(&wav))});
        let back = call(&c, "transcribe", back);
        eprintln!(
            "{engine} {voice}: {} ms, heard {}",
            said["ms"], back["text"]
        );
        assert_eq!(words(&back["text"]), "the meeting is on friday", "{voice}");

        // the recognizer writes some numbers as figures, so only the words are looked for
        let said = json!({"text": "It is 46 F at 7:05 PM ET.", "engine": engine, "voice": voice});
        let said = call(&c, "tts", said);
        let wav = B64.decode(said["wav_b64"].as_str().unwrap()).unwrap();
        let back = json!({"pcm_b64": B64.encode(at_16k(&wav))});
        let back = call(&c, "transcribe", back);
        eprintln!("{engine} {voice}: heard {}", back["text"]);
        let heard = words(&back["text"]);
        assert!(heard.contains("degrees fahrenheit"), "{voice}: {heard}");
        assert!(heard.contains("eastern time"), "{voice}: {heard}");
    }

    // The chat page's microphone: 100 ms pieces, as fast as the page sends them.
    let mut events = c.events(None).unwrap();
    let on = json!({"on": true, "source": "browser", "mode": "direct", "page": "p"});
    assert_eq!(call(&c, "listen", on)["listening"], true);
    let mut sound = vec![0; 16_000];
    sound.extend_from_slice(SPEECH);
    sound.resize(sound.len() + 2 * 32_000, 0);
    for piece in sound.chunks(3_200) {
        let r = call(&c, "audio", json!({"pcm_b64": B64.encode(piece)}));
        assert_eq!(r["accepted"], true, "{r}");
        std::thread::sleep(Duration::from_millis(100));
    }
    let by = Instant::now() + Duration::from_secs(60);
    let heard = events
        .find(|e| e["event"] == "utterance" || Instant::now() > by)
        .unwrap();
    eprintln!("listened: {heard}");
    assert_eq!(heard["prompt"], "What time is it?", "{heard}");

    call(&c, "shutdown", json!({}));
    let by = Instant::now() + Duration::from_secs(20);
    while c.running() {
        assert!(Instant::now() < by, "the host did not go");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Apple's speech-to-text through the listener (brahma/senses/ears_listener), which hears a
/// recording in place of the microphone. BRAHMA_VOICE_EARS names the built listener.
#[cfg(target_os = "macos")]
#[test]
fn the_mac_listener_hears() {
    use std::os::unix::fs::PermissionsExt as _;
    let Some(ears) = std::env::var_os("BRAHMA_VOICE_EARS").filter(|e| !e.is_empty()) else {
        eprintln!("skipped: BRAHMA_VOICE_EARS is not set");
        return;
    };
    let home = tempfile::Builder::new().prefix("bv").tempdir().unwrap();
    let bin = home.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    let mut pcm = vec![0; 32_000];
    pcm.extend_from_slice(SPEECH);
    pcm.resize(pcm.len() + 64_000, 0);
    let wav = home.path().join("speech.wav");
    let samples = pcm16_to_float(&pcm);
    std::fs::write(&wav, wav_bytes(&samples, 16_000)).unwrap();
    let script = format!(
        "#!/bin/sh\nexec '{}' --file '{}' --realtime \"$@\"\n",
        Path::new(&ears).display(),
        wav.display()
    );
    std::fs::write(bin.join("ears"), script).unwrap();
    let all = std::fs::Permissions::from_mode(0o700);
    std::fs::set_permissions(bin.join("ears"), all).unwrap();

    let c = Client::new(Launch {
        home: home.path().into(),
        exe: Some(env!("CARGO_BIN_EXE_brahma-expertd").into()),
        ..Launch::default()
    });
    assert_eq!(
        call(&c, "status", json!({}))["available"]["apple_stt"],
        true
    );
    let mut events = c.events(None).unwrap();
    let on = json!({"on": true, "source": "native", "mode": "direct", "page": "p"});
    assert_eq!(call(&c, "listen", on)["listening"], true);
    let by = Instant::now() + Duration::from_secs(120);
    let heard = events
        .find(|e| {
            assert_ne!(e["event"], "error", "{e}");
            e["event"] == "utterance" || Instant::now() > by
        })
        .unwrap();
    eprintln!("the Mac's listener: {heard}");
    assert_eq!(words(&heard["text"]), "what time is it", "{heard}");
    call(&c, "shutdown", json!({}));
}
