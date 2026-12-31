// SPDX-License-Identifier: AGPL-3.0-only
//! What a clip sounds like, with CED-Tiny (ONNX, CPU): music and its kind, instruments, voices,
//! animals, machines, weather. It names 527 kinds of sound (AudioSet's), never a song or a person.
//!
//! The graph takes the samples themselves and gives a score for each kind. Several can be high at
//! once: a song is music, singing and a guitar.

use std::path::Path;

use brahma_onnx::{Options, Session, Tensor};
use serde_json::Value;

/// A quieter clip than this (root mean square, full scale 1) has nothing in it to name: a room
/// at night is louder on a laptop's microphone.
const SILENT: f32 = 0.0002;
/// Quiet sound is made this loud, at most `MOST_GAIN` times, before the model hears it.
const LOUD: f32 = 0.05;
const MOST_GAIN: f32 = 30.0;
/// Scores from here are said as heard, and from `MAYBE` as possible. The model's scores are low:
/// a dog's bark gets 0.35 (28 Dec 2026, ESC-50).
const CLEAR: f32 = 0.3;
const MAYBE: f32 = 0.1;
/// The kinds said of each at most.
const MOST: usize = 5;
/// Kinds that say nothing of the sound, only of the recording or of a kind already named.
const VAGUE: [&str; 9] = [
    "Silence",
    "Inside",
    "Outside",
    "Sound effect",
    "Musical instrument",
    "Animal",
    "Noise",
    "Field recording",
    "Speech synthesizer",
];

/// The kinds heard in a clip, the likeliest first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Heard {
    pub clear: Vec<String>,
    pub maybe: Vec<String>,
}

impl Heard {
    /// In words, as the chat's model says them.
    pub fn text(&self) -> String {
        let (clear, maybe) = (list(&self.clear), list(&self.maybe));
        match (clear.is_empty(), maybe.is_empty()) {
            (true, true) => "I hear nothing that stands out: the room is quiet.".into(),
            (false, true) => format!("I hear {clear}."),
            (true, false) => format!("I hear something faint, perhaps {maybe}."),
            (false, false) => format!("I hear {clear}, and perhaps {maybe}."),
        }
    }
}

/// "music, guitar and rain"
fn list(kinds: &[String]) -> String {
    match kinds {
        [some @ .., last] if !some.is_empty() => format!("{} and {last}", some.join(", ")),
        _ => kinds.concat(),
    }
    .to_lowercase()
}

pub struct Sounds {
    session: Session,
    kinds: Vec<String>,
}

impl Sounds {
    /// The model in `dir`: model.onnx, and config.json with the names of its kinds.
    pub fn open(dir: &Path) -> Result<Sounds, String> {
        let path = dir.join("config.json");
        let said = |e: String| format!("{}: {e}", path.display());
        let config = std::fs::read(&path).map_err(|e| said(e.to_string()))?;
        let config: Value = serde_json::from_slice(&config).map_err(|e| said(e.to_string()))?;
        Ok(Sounds {
            kinds: kinds(&config).ok_or_else(|| said("no id2label".into()))?,
            session: Session::open(&dir.join("model.onnx"), &Options { threads: 2 })?,
        })
    }

    /// What is in `audio` (16 kHz mono, a few seconds).
    pub fn hear(&self, audio: &[f32]) -> Result<Heard, String> {
        let Some(x) = level(audio) else {
            return Ok(Heard::default());
        };
        let x = Tensor::new(&[1, x.len() as i64], x)?;
        let out = self.session.run(&[("waveform", &x)], &["logits"])?;
        let scores = out[0].data::<f32>()?;
        if scores.len() != self.kinds.len() {
            let (got, want) = (scores.len(), self.kinds.len());
            return Err(format!("the sound model gave {got} scores, not {want}"));
        }
        Ok(pick(&self.kinds, scores))
    }
}

/// `id2label` in order.
fn kinds(config: &Value) -> Option<Vec<String>> {
    let names = config["id2label"].as_object()?;
    (0..names.len())
        .map(|i| names.get(&i.to_string())?.as_str().map(str::to_owned))
        .collect()
}

/// `audio` about as loud as recordings are; None when it is silent.
fn level(audio: &[f32]) -> Option<Vec<f32>> {
    let n = audio.len().max(1) as f32;
    let mean = audio.iter().sum::<f32>() / n; // some microphones are off centre
    let power = audio.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
    let rms = power.sqrt();
    if rms < SILENT {
        return None;
    }
    let gain = (LOUD / rms).clamp(1.0, MOST_GAIN);
    let x = audio.iter().map(|x| ((x - mean) * gain).clamp(-1.0, 1.0));
    Some(x.collect())
}

fn pick(kinds: &[String], scores: &[f32]) -> Heard {
    let mut all: Vec<(&String, f32)> = kinds.iter().zip(scores.iter().copied()).collect();
    all.retain(|(k, s)| *s >= MAYBE && !VAGUE.contains(&k.as_str()));
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (clear, maybe): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, s)| *s >= CLEAR);
    let names = |l: Vec<(&String, f32)>| l.into_iter().take(MOST).map(|(k, _)| k.clone()).collect();
    Heard {
        clear: names(clear),
        maybe: names(maybe),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn names(l: &[&str]) -> Vec<String> {
        l.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_likeliest_kinds_are_named_and_the_vague_ones_are_not() {
        let kinds = names(&[
            "Dog",
            "Music",
            "Silence",
            "Guitar",
            "Rain",
            "Musical instrument",
        ]);
        let h = pick(&kinds, &[0.01, 0.9, 0.8, 0.35, 0.12, 0.7]);
        assert_eq!(h.clear, ["Music", "Guitar"]);
        assert_eq!(h.maybe, ["Rain"]);
        assert_eq!(h.text(), "I hear music and guitar, and perhaps rain.");
        let many: Vec<String> = (0..9).map(|i| i.to_string()).collect();
        assert_eq!(pick(&many, &[0.5; 9]).clear.len(), MOST);
        let h = pick(&kinds, &[0.0; 6]);
        assert_eq!(
            h.text(),
            "I hear nothing that stands out: the room is quiet."
        );
        let h = pick(&kinds, &[0.2, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(h.text(), "I hear something faint, perhaps dog.");
    }

    #[test]
    fn quiet_sound_is_made_louder_and_silence_is_left() {
        assert_eq!(level(&[]), None);
        assert_eq!(level(&[0.0; 100]), None);
        assert_eq!(level(&[0.3; 100]), None); // off centre, and still silent
        let wave = |a: f32| -> Vec<f32> { (0..100).map(|i| [a, -a][i % 2]).collect() };
        let peak = |a: f32| level(&wave(a)).unwrap()[0];
        assert!((peak(0.01) - LOUD).abs() < 1e-4);
        assert!((peak(0.0005) - 0.0005 * MOST_GAIN).abs() < 1e-4);
        assert!((peak(0.5) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn the_kinds_come_in_the_models_order() {
        let c = json!({"id2label": {"1": "Dog", "0": "Speech", "2": "Cat"}});
        assert_eq!(kinds(&c).unwrap(), ["Speech", "Dog", "Cat"]);
        assert_eq!(kinds(&json!({"id2label": {"1": "Dog"}})), None);
        assert_eq!(kinds(&json!({})), None);
    }
}
