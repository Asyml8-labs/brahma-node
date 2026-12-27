// SPDX-License-Identifier: AGPL-3.0-only
//! Pocket TTS on the real model. Set BRAHMA_VOICE_MODELS to a BRAHMA_HOME that has it; without
//! that, the tests say so and pass. tests/data/pocket-text.json holds what the reference package
//! (pocket-tts 4.0.1) makes of some texts: for each, the chunks as text, tokens and tail frames.

use brahma_senses::pocket::{Chunk, Pocket, Tokenizer, DIR, FILES, VOICES};
use serde_json::Value;
use std::path::PathBuf;

fn model() -> Option<PathBuf> {
    let home = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|v| !v.is_empty());
    let Some(home) = home else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return None;
    };
    let dir = PathBuf::from(home).join("models").join(DIR);
    if !dir.is_dir() {
        eprintln!("skipped: no {}", dir.display());
        return None;
    }
    Some(dir)
}

#[test]
fn text_becomes_the_reference_tokens() {
    let Some(dir) = model() else { return };
    let t = Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let cases: Value = serde_json::from_str(include_str!("data/pocket-text.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let want: Vec<Chunk> = case[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Chunk {
                text: c[0].as_str().unwrap().into(),
                tokens: serde_json::from_value(c[1].clone()).unwrap(),
                tail: serde_json::from_value(c[2].clone()).unwrap(),
            })
            .collect();
        // 160 tokens: about what the cache has room for
        assert_eq!(t.chunks(case[0].as_str().unwrap(), 160).unwrap(), want);
    }

    // A sentence with no place to stop still fits, and none of it is lost
    let long = "word ".repeat(400);
    let chunks = t.chunks(&long, 160).unwrap();
    assert!(chunks.iter().all(|c| c.tokens.len() <= 160));
    let words: usize = chunks.iter().map(|c| c.text.split(' ').count()).sum();
    assert_eq!(words, 400);
    assert!(t.chunks(&"x".repeat(3000), 160).is_ok());
    assert!(t.chunks(" \n ", 160).is_err());
}

#[test]
fn both_voices_speak() {
    let Some(dir) = model() else { return };
    for f in FILES {
        let size = dir.join(f.to).metadata().unwrap().len();
        assert_eq!(size, f.size, "{}", f.to);
    }
    let p = Pocket::open(&dir, 2).unwrap();
    let text = "The kettle is on, and the tea will be ready soon.";
    let speech = |voice| {
        let s = p
            .synthesize_from(text, voice, &mut |x| x.fill(0.0))
            .unwrap();
        assert_eq!(s.sr, 24_000);
        s.samples
    };
    let said: Vec<Vec<f32>> = VOICES.iter().map(|(id, _)| speech(id)).collect();
    for s in &said {
        let seconds = s.len() as f64 / 24_000.0;
        assert!((1.5..6.0).contains(&seconds), "{seconds} s");
        let power = s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32;
        assert!(power.sqrt() > 0.01 && s.iter().all(|x| x.abs() < 1.5));
        assert_eq!(s[0], 0.0);
    }
    assert_ne!(said[0], said[1]);
    assert_eq!(said[0], speech("alba"));
    assert!(p.synthesize(text, "nobody").is_err());
}
