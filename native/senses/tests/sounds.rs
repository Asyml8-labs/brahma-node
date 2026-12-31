// SPDX-License-Identifier: AGPL-3.0-only
//! CED-Tiny on real sound, when the models are installed (BRAHMA_VOICE_MODELS names the
//! BRAHMA_HOME that has them).

use std::path::PathBuf;

use brahma_senses::models;
use brahma_senses::sounds::Sounds;
use brahma_senses::stt::{pcm16_to_float, SR};

#[test]
fn ced_names_what_it_hears() {
    let Some(home) = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|h| !h.is_empty()) else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return;
    };
    let s = Sounds::open(&models::SOUNDS.path(&PathBuf::from(home))).unwrap();
    let mut speech = pcm16_to_float(include_bytes!("data/speech.pcm"));
    let loud = s.hear(&speech).unwrap().text();
    assert!(loud.starts_with("I hear speech"), "{loud}");
    // across the room
    speech.iter_mut().for_each(|x| *x /= 50.0);
    let faint = s.hear(&speech).unwrap().text();
    assert!(faint.contains("speech"), "{faint}");
    let quiet = s.hear(&vec![0.0; 5 * SR]).unwrap().text();
    assert_eq!(quiet, "I hear nothing that stands out: the room is quiet.");
}
