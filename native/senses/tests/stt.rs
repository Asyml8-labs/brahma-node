// SPDX-License-Identifier: AGPL-3.0-only
//! Parakeet on real speech, when the models are installed (BRAHMA_VOICE_MODELS names the
//! BRAHMA_HOME that has them). What needs no model is tested in stt.rs itself.

use std::path::PathBuf;

use brahma_senses::models;
use brahma_senses::stt::{pcm16_to_float, Parakeet, Transcript, NAME, SR};
use serde_json::json;

const WORDS: &str = "What time is it?";

#[test]
fn a_transcript_as_json() {
    let t = Transcript {
        text: "Ready.".into(),
        model: NAME,
        ms: 12.5,
        audio_s: 0.0,
        rtf: None,
    };
    assert_eq!(
        t.to_json(),
        json!({"text": "Ready.", "model": "Parakeet TDT 0.6B v3", "ms": 12.5, "audio_s": 0.0,
               "rtf": null})
    );
}

#[test]
fn a_missing_model_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let error = Parakeet::open(dir.path(), 1).err().unwrap();
    assert!(error.contains("vocab.txt"), "{error}");
}

#[test]
fn parakeet_hears_the_words() {
    fn shared<T: Send + Sync>(t: T) -> T {
        t
    }
    let Some(home) = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|h| !h.is_empty()) else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return;
    };
    let dir = models::STT.path(&PathBuf::from(home));
    let p = shared(Parakeet::open(&dir, 2).unwrap());
    p.warm().unwrap();
    let speech = pcm16_to_float(include_bytes!("data/speech.pcm"));
    let t = p.transcribe(&speech).unwrap();
    assert_eq!(t.text, WORDS);
    assert_eq!(t.audio_s, 1.925);
    assert!(t.ms > 0.0 && t.rtf.unwrap() > 0.0);

    // Over 30 s goes through in windows, joined by a space.
    let mut long = speech.repeat(15);
    long.resize(30 * SR, 0.0);
    long.extend(&speech);
    let text = p.transcribe(&long).unwrap().text;
    assert_eq!(text, [WORDS; 16].join(" "));

    // Too short to hold a word.
    let t = p.transcribe(&speech[..SR / 10 - 1]).unwrap();
    assert_eq!((t.text.as_str(), t.rtf.is_some()), ("", true));
    assert_eq!(p.transcribe(&[]).unwrap().rtf, None);
}
