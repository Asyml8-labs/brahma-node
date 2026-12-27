// SPDX-License-Identifier: AGPL-3.0-only
//! The endpointer on made-up audio, and Silero on real speech when the models are installed
//! (BRAHMA_VOICE_MODELS names the BRAHMA_HOME that has them).

use std::f64::consts::PI;
use std::path::PathBuf;

use brahma_senses::stt::pcm16_to_float;
use brahma_senses::vad::{self, Endpointer, Energy, Segment, Vad, FRAME, SR};

/// Speech is any frame that is loud enough.
struct Loud;

impl Vad for Loud {
    fn prob(&mut self, frame: &[f32]) -> Result<f64, String> {
        let power: f32 = frame.iter().map(|x| x * x).sum();
        Ok(if (power / frame.len() as f32).sqrt() > 0.02 {
            1.0
        } else {
            0.0
        })
    }
}

/// A buzz with a slow wobble, like a voice.
fn tone(seconds: f64) -> Vec<f32> {
    (0..(seconds * SR as f64) as usize)
        .map(|i| {
            let t = i as f64 / SR as f64;
            let buzz: f64 = (1..=5)
                .map(|k| (2.0 * PI * 220.0 * f64::from(k) * t).sin() / f64::from(k))
                .sum();
            (buzz * (0.7 + 0.3 * (2.0 * PI * 3.0 * t).sin()) * 0.15) as f32
        })
        .collect()
}

fn silence(seconds: f64) -> Vec<f32> {
    vec![0.0; (seconds * SR as f64) as usize]
}

/// Feeds `x` in pieces of `step` samples, as a microphone does.
fn feed<V: Vad>(ep: &mut Endpointer<V>, x: &[f32], step: usize) -> Vec<Segment> {
    x.chunks(step).flat_map(|c| ep.feed(c).unwrap()).collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.07
}

#[test]
fn two_utterances() {
    let x = [
        silence(0.5),
        tone(1.0),
        silence(0.8),
        tone(0.6),
        silence(0.8),
    ]
    .concat();
    let mut ep = Endpointer::new(Loud);
    let segs = feed(&mut ep, &x, 777);
    assert_eq!(segs.len(), 2);
    assert!(near(segs[0].start_s, 0.5) && near(segs[0].end_s, 1.5));
    assert!(near(segs[1].start_s, 2.3) && near(segs[1].end_s, 2.9));
    assert!(segs[0].audio.len() >= SR && segs.iter().all(|s| s.is_final));
    // The audio opens with the quiet just before the first word.
    assert!(segs[0].audio[..FRAME].iter().all(|s| *s == 0.0));
    assert!(!ep.in_speech() && ep.current().is_none() && ep.flush().is_none());
}

#[test]
fn how_the_audio_is_cut_up_does_not_matter() {
    let x = [silence(0.3), tone(0.7), silence(0.9), tone(0.4)].concat();
    let run = |step| {
        let mut ep = Endpointer::new(Loud);
        let mut segs = feed(&mut ep, &x, step);
        segs.extend(ep.flush());
        segs
    };
    let whole = run(x.len());
    assert_eq!(whole.len(), 2);
    assert_eq!(run(1), whole);
    assert_eq!(run(1600), whole);
}

#[test]
fn a_short_pause_does_not_split() {
    let mut ep = Endpointer::new(Loud);
    let x = [silence(0.3), tone(0.5), silence(0.25), tone(0.5)].concat();
    assert_eq!(feed(&mut ep, &x, 1600), []);
    assert!(ep.in_speech());
    assert!(ep.current().is_some_and(|c| c.len() > SR));
    let seg = ep.flush().unwrap();
    assert!(seg.end_s > 1.3 && seg.is_final);
}

#[test]
fn clicks_are_ignored_and_long_speech_is_cut() {
    let mut ep = Endpointer::new(Loud);
    let x = [silence(0.3), tone(0.02), silence(1.0)].concat();
    assert_eq!(feed(&mut ep, &x, 1600), []);

    let mut ep = Endpointer::new(Loud);
    ep.max_s = 2.0;
    let segs = feed(&mut ep, &tone(5.0), 1600);
    assert_eq!(segs.len(), 2);
    assert!(segs.iter().all(|s| !s.is_final) && ep.in_speech());
    assert!(near(segs[1].start_s, segs[0].end_s));
    assert!(ep.flush().unwrap().is_final);
}

#[test]
fn a_cut_with_only_silence_after_it_has_no_next_piece() {
    // Speech that ends at the cut, and speech that ends just before it.
    for spoken in [2.0, 1.8] {
        let mut ep = Endpointer::new(Loud);
        ep.max_s = 2.0;
        let segs = feed(&mut ep, &[tone(spoken), silence(1.0)].concat(), 1600);
        assert_eq!(segs.len(), 1, "{spoken} s of speech");
        assert!(near(segs[0].end_s, spoken) && !ep.in_speech());
        // The next words are an utterance of their own.
        let next = feed(&mut ep, &[tone(0.5), silence(0.6)].concat(), 1600);
        assert_eq!(next.len(), 1);
        assert!(near(next[0].start_s, spoken + 1.0) && next[0].end_s > next[0].start_s);
    }
    let mut ep = Endpointer::new(Loud);
    ep.max_s = 2.0;
    feed(&mut ep, &[tone(2.0), silence(0.2)].concat(), 1600);
    assert!(ep.in_speech() && ep.flush().is_none());
}

#[test]
fn the_energy_detector_keeps_long_speech_and_drops_a_steady_sound() {
    // 20 s of words with a tenth of a second between them: cut only at `max_s`.
    let words: Vec<f32> = (0..40)
        .flat_map(|_| [tone(0.4), silence(0.1)].concat())
        .collect();
    let mut ep = Endpointer::new(Energy::default());
    assert_eq!(feed(&mut ep, &words, 1600), []);
    assert!(ep.flush().unwrap().end_s > 19.8);
    // A sound that never pauses is a fan, not a voice: it stops counting within 20 s.
    let mut ep = Endpointer::new(Energy::default());
    assert_eq!(feed(&mut ep, &tone(20.0), 1600).len(), 1);
    assert!(!ep.in_speech());
}

#[test]
fn reset_starts_the_clock_again() {
    let x = [silence(0.5), tone(0.5), silence(0.6)].concat();
    let mut ep = Endpointer::new(Energy::default());
    let first = feed(&mut ep, &x, 1600);
    feed(&mut ep, &tone(1.0), 1600);
    ep.reset();
    assert!(!ep.in_speech());
    assert_eq!(feed(&mut ep, &x, 1600), first);
    assert_eq!(first.len(), 1);
}

#[test]
fn the_energy_detector_follows_the_noise() {
    let mut v = Energy::default();
    let mut seed = 7u32;
    let mut hiss = |amp: f32| -> Vec<f32> {
        (0..FRAME)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    };
    for _ in 0..20 {
        assert_eq!(v.prob(&hiss(0.002)).unwrap(), 0.0);
    }
    assert_eq!(v.prob(&tone(0.032)).unwrap(), 1.0);
    assert_eq!(v.prob(&hiss(0.002)).unwrap(), 0.0);
}

#[test]
fn without_the_model_the_energy_detector_is_used() {
    let home = tempfile::tempdir().unwrap();
    assert_eq!(vad::load(home.path()).unwrap().1, "energy");
}

#[test]
fn silero_finds_the_speech() {
    let Some(home) = std::env::var_os("BRAHMA_VOICE_MODELS").filter(|h| !h.is_empty()) else {
        eprintln!("skipped: BRAHMA_VOICE_MODELS is not set");
        return;
    };
    let (v, name) = vad::load(&PathBuf::from(home)).unwrap();
    assert_eq!(name, "silero-vad");
    let mut ep = Endpointer::new(v);
    let speech = pcm16_to_float(include_bytes!("data/speech.pcm"));
    // Twice, to see that reset clears the model's state.
    let mut run = || {
        ep.reset();
        let mut segs = feed(&mut ep, &speech, 1600);
        segs.extend(feed(&mut ep, &silence(0.6), 1600));
        segs
    };
    let segs = run();
    assert_eq!(segs.len(), 1);
    // The times the Python version gives.
    assert_eq!((segs[0].start_s, segs[0].end_s), (0.384, 1.44));
    assert_eq!(run(), segs);
}
