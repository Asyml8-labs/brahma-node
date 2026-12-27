// SPDX-License-Identifier: AGPL-3.0-only
//! Kokoro end to end. It needs the voice model in BRAHMA_HOME, ONNX Runtime and espeak-ng, and
//! passes without speaking where they are missing.

use brahma_senses::models::{brahma_home, TTS};
use brahma_senses::tts::{voices, wav_bytes, Kokoro, DEFAULT_VOICE};

#[test]
fn kokoro_speaks() {
    let home = brahma_home();
    if !TTS.installed(&home) {
        eprintln!("skipped: the voice model is not installed");
        return;
    }
    let dir = TTS.path(&home);
    let kokoro = match Kokoro::open(&dir, 2) {
        Ok(k) => k,
        Err(why) => {
            eprintln!("skipped: {why}");
            return;
        }
    };
    assert!(voices(&dir).iter().any(|v| v == DEFAULT_VOICE));

    let s = kokoro
        .synthesize("Good morning.", DEFAULT_VOICE, 1.0)
        .unwrap();
    assert_eq!((s.sr, s.engine), (24000, "Kokoro-82M"));
    assert!((0.7..2.5).contains(&s.audio_s), "{} s", s.audio_s);
    let peak = s.samples.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!((0.05..=1.5).contains(&peak), "{peak}");
    assert_eq!(wav_bytes(&s.samples, s.sr).len(), 44 + 2 * s.samples.len());

    let none = kokoro.synthesize(" \n", DEFAULT_VOICE, 1.0).unwrap();
    assert!(none.samples.is_empty() && none.rtf.is_none());
    let error = |voice| kokoro.synthesize("Hi.", voice, 1.0).unwrap_err();
    assert_eq!(error("../../x"), "unknown voice '../../x'");
    assert_eq!(error("zz_nobody"), "voice 'zz_nobody' is not installed");
}
