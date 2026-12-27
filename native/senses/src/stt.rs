// SPDX-License-Identifier: AGPL-3.0-only
//! Speech-to-text with NVIDIA Parakeet TDT 0.6B v3 (ONNX, int8 weights, CPU).
//!
//! Parakeet is the engine for audio from the browser microphone and for nodes without Apple's
//! on-device model. On macOS 26+ the ears listener (Apple SpeechAnalyzer) is the default for the
//! native microphone. Parakeet v3 covers 25 European languages and writes punctuation and casing.
//!
//! A clip becomes log-mel features (`Mel`), the encoder turns those into one vector per 80 ms,
//! and the decoder reads them greedily (`decode`): at each vector it names a token or none, and
//! how many vectors to go forward.

use std::f64::consts::PI;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use brahma_onnx::{Options, Session, Tensor};
use serde_json::{json, Value};

pub const SR: usize = 16_000;
/// One call to the model; longer audio is cut into windows of this many seconds.
const MAX_SECONDS: usize = 30;
pub const NAME: &str = "Parakeet TDT 0.6B v3";

/// 16-bit little-endian PCM as samples in -1..1. An odd last byte is dropped.
pub fn pcm16_to_float(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect()
}

/// `x` to `places` decimals.
fn round(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().unwrap_or(x)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub model: &'static str,
    /// Time the transcription took.
    pub ms: f64,
    /// Length of the audio.
    pub audio_s: f64,
    /// Time taken per second of audio; None for no audio.
    pub rtf: Option<f64>,
}

impl Transcript {
    pub fn to_json(&self) -> Value {
        json!({"text": self.text, "model": self.model, "ms": self.ms, "audio_s": self.audio_s,
               "rtf": self.rtf})
    }
}

pub struct Parakeet {
    mel: Mel,
    encoder: Session,
    decoder: Session,
    vocab: Vocab,
    /// How long the models took to load, in seconds.
    pub load_s: f64,
    /// One transcription at a time: each uses every core.
    turn: Mutex<()>,
}

impl Parakeet {
    /// The model in the folder `dir`. `threads` 0 uses the machine's cores.
    pub fn open(dir: &Path, threads: usize) -> Result<Parakeet, String> {
        let t0 = Instant::now();
        let opt = Options { threads };
        let vocab = dir.join("vocab.txt");
        let vocab =
            std::fs::read_to_string(&vocab).map_err(|e| format!("{}: {e}", vocab.display()))?;
        Ok(Parakeet {
            mel: Mel::new(),
            encoder: Session::open(&dir.join("encoder-model.int8.onnx"), &opt)?,
            decoder: Session::open(&dir.join("decoder_joint-model.int8.onnx"), &opt)?,
            vocab: Vocab::parse(&vocab)?,
            load_s: t0.elapsed().as_secs_f64(),
            turn: Mutex::new(()),
        })
    }

    /// Runs once on a second of quiet noise, so the first real request is not slowed by the
    /// library's first-use work. Returns the seconds it took.
    pub fn warm(&self) -> Result<f64, String> {
        let t0 = Instant::now();
        let mut seed = 1u32;
        let noise: Vec<f32> = (0..SR)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f64::from(seed) / f64::from(u32::MAX) - 0.5) as f32 * 0.03
            })
            .collect();
        self.transcribe(&noise)?;
        Ok(t0.elapsed().as_secs_f64())
    }

    /// The words in `samples`, mono at 16 kHz. A window under 0.1 s is left out.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript, String> {
        let t0 = Instant::now();
        let mut parts = Vec::new();
        {
            let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
            for window in samples.chunks(MAX_SECONDS * SR) {
                if window.len() >= SR / 10 {
                    let text = self.window(window)?;
                    if !text.is_empty() {
                        parts.push(text);
                    }
                }
            }
        }
        let s = t0.elapsed().as_secs_f64();
        let audio_s = samples.len() as f64 / SR as f64;
        Ok(Transcript {
            text: parts.join(" "),
            model: NAME,
            ms: round(s * 1e3, 1),
            audio_s: round(audio_s, 3),
            rtf: (!samples.is_empty()).then(|| round(s / audio_s, 4)),
        })
    }

    fn window(&self, samples: &[f32]) -> Result<String, String> {
        let (features, frames) = self.mel.features(samples);
        let columns = (features.len() / MELS) as i64;
        let features = Tensor::new(&[1, MELS as i64, columns], features)?;
        let length = Tensor::new(&[1], vec![frames as i64])?;
        let out = self.encoder.run(
            &[("audio_signal", &features), ("length", &length)],
            &["outputs", "encoded_lengths"],
        )?;
        let &[1, width, steps] = out[0].shape() else {
            return Err(format!("the encoder returned shape {:?}", out[0].shape()));
        };
        let (width, steps) = (width as usize, steps as usize);
        let encoded = out[0].data::<f32>()?;
        let valid = out[1].data::<i64>()?.first().copied().unwrap_or(0);
        let valid = usize::try_from(valid).unwrap_or(0).min(steps);

        let one = Tensor::new(&[1], vec![1i32])?;
        let zeros = || Tensor::new(&[2, 1, STATE], vec![0f32; 2 * STATE as usize]);
        let mut state = (zeros()?, zeros()?);
        let ids = decode(valid, self.vocab.blank, |t, last| {
            let at: Vec<f32> = (0..width).map(|c| encoded[c * steps + t]).collect();
            let at = Tensor::new(&[1, width as i64, 1], at)?;
            let last = Tensor::new(&[1, 1], vec![last as i32])?;
            let mut out = self.decoder.run(
                &[
                    ("encoder_outputs", &at),
                    ("targets", &last),
                    ("target_length", &one),
                    ("input_states_1", &state.0),
                    ("input_states_2", &state.1),
                ],
                &["outputs", "output_states_1", "output_states_2"],
            )?;
            let scores = out[0].data::<f32>()?;
            if scores.len() <= self.vocab.tokens.len() {
                return Err("the decoder and vocab.txt do not match".into());
            }
            // The scores of the tokens, then of going 0, 1, 2, ... vectors forward.
            let (tokens, steps) = scores.split_at(self.vocab.tokens.len());
            let (token, step) = (argmax(tokens), argmax(steps));
            // The decoder's state moves on only with a token.
            if token != self.vocab.blank {
                if let (Some(b), Some(a)) = (out.pop(), out.pop()) {
                    state = (a, b);
                }
            }
            Ok((token, step))
        })?;
        Ok(self.vocab.text(&ids).trim().to_string())
    }
}

/// Width of the decoder's state.
const STATE: i64 = 640;
/// Tokens read from one vector before going on anyway.
const MAX_TOKENS_PER_STEP: usize = 10;

/// The place of the first largest value.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Greedy decoding over `steps` vectors. `read(t, last)` gives, for vector `t` after the token
/// `last` (`blank` at the start), the best token and how far to go forward.
fn decode(
    steps: usize,
    blank: usize,
    mut read: impl FnMut(usize, usize) -> Result<(usize, usize), String>,
) -> Result<Vec<usize>, String> {
    let mut ids = Vec::new();
    let (mut t, mut here) = (0, 0);
    while t < steps {
        let (token, step) = read(t, ids.last().copied().unwrap_or(blank))?;
        if token != blank {
            ids.push(token);
            here += 1;
        }
        if step > 0 {
            t += step;
            here = 0;
        } else if token == blank || here == MAX_TOKENS_PER_STEP {
            t += 1;
            here = 0;
        }
    }
    Ok(ids)
}

/// vocab.txt: a token and its number on each line, a word's start marked with U+2581.
struct Vocab {
    tokens: Vec<String>,
    blank: usize,
}

impl Vocab {
    fn parse(text: &str) -> Result<Vocab, String> {
        let mut tokens = Vec::new();
        for line in text.lines() {
            let entry = line.split_once(' ');
            match entry.map(|(t, n)| (t, n.parse::<usize>())) {
                Some((t, Ok(n))) if n == tokens.len() => tokens.push(t.replace('\u{2581}', " ")),
                _ => return Err(format!("vocab.txt line {}: {line:?}", tokens.len() + 1)),
            }
        }
        let blank = tokens.iter().position(|t| t == "<blk>");
        let blank = blank.ok_or("vocab.txt has no <blk> token")?;
        Ok(Vocab { tokens, blank })
    }

    /// The tokens joined up. A space stays only before a word: not at the start, nor before
    /// punctuation that has a token of its own.
    fn text(&self, ids: &[usize]) -> String {
        let joined: String = ids.iter().map(|i| self.tokens[*i].as_str()).collect();
        let mut out = String::with_capacity(joined.len());
        let mut chars = joined.chars().peekable();
        while let Some(c) = chars.next() {
            if !c.is_whitespace() {
                out.push(c);
            } else if !out.is_empty()
                && chars
                    .peek()
                    .is_some_and(|n| n.is_alphanumeric() || *n == '_')
            {
                out.push(' ');
            }
        }
        out
    }
}

// -- features ------------------------------------------------------------------------------

const MELS: usize = 128;
const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
/// 25 ms windows, 10 ms apart.
const WINDOW: usize = 400;
const HOP: usize = 160;
const PREEMPHASIS: f32 = 0.97;

/// NeMo's log-mel features, as onnx-asr computes them: 128 bands, each with mean 0 and variance 1
/// over the clip.
struct Mel {
    /// A Hann window in the middle of an FFT's length.
    window: Vec<f64>,
    /// Each band's first bin and its weights from there.
    bands: Vec<(usize, Vec<f32>)>,
    /// cos and sin of -2 pi k / FFT.
    turns: Vec<(f64, f64)>,
}

/// Slaney's mel scale: even up to 1 kHz, logarithmic above.
fn mel_to_hz(mel: f64) -> f64 {
    let linear = mel * 200.0 / 3.0;
    if linear < 1000.0 {
        linear
    } else {
        1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

impl Mel {
    fn new() -> Mel {
        let mut window = vec![0.0; FFT];
        for i in 0..WINDOW {
            window[(FFT - WINDOW) / 2 + i] =
                0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos();
        }
        let top = 15.0 + (SR as f64 / 2.0 / 1000.0).ln() * 27.0 / 6.4f64.ln();
        let edges: Vec<f64> = (0..MELS + 2)
            .map(|i| mel_to_hz(top * i as f64 / (MELS + 1) as f64))
            .collect();
        let bands = edges
            .windows(3)
            .map(|e| {
                let weight = |bin: usize| {
                    let hz = (bin * SR) as f64 / FFT as f64;
                    let up = (hz - e[0]) / (e[1] - e[0]);
                    let down = (e[2] - hz) / (e[2] - e[1]);
                    (up.min(down).max(0.0) * 2.0 / (e[2] - e[0])) as f32
                };
                let first = (0..BINS).find(|b| weight(*b) > 0.0).unwrap_or(0);
                let weights = (first..BINS).map(weight).take_while(|w| *w > 0.0);
                (first, weights.collect())
            })
            .collect();
        let turns = (0..FFT / 2)
            .map(|k| {
                let (sin, cos) = (-2.0 * PI * k as f64 / FFT as f64).sin_cos();
                (cos, sin)
            })
            .collect();
        Mel {
            window,
            bands,
            turns,
        }
    }

    /// The features of `x`, MELS rows of one value per 10 ms, and how many of the columns count
    /// (the last one is padding, all zeros).
    fn features(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let valid = x.len() / HOP;
        let columns = valid + 1;
        let mut padded = vec![0f32; x.len() + FFT];
        for (i, s) in x.iter().enumerate() {
            let before = if i == 0 { 0.0 } else { x[i - 1] };
            padded[FFT / 2 + i] = s - PREEMPHASIS * before;
        }
        let mut out = vec![0f32; MELS * columns];
        // Two frames go through each transform, as its real and imaginary parts.
        for t in (0..valid).step_by(2) {
            let frame = |t: usize, i: usize| f64::from(padded[t * HOP + i]) * self.window[i];
            let pair = t + 1 < valid;
            let mut z: Vec<(f64, f64)> = (0..FFT)
                .map(|i| (frame(t, i), if pair { frame(t + 1, i) } else { 0.0 }))
                .collect();
            self.fft(&mut z);
            let (a, b) = power(&z);
            self.column(&a, t, columns, &mut out);
            if pair {
                self.column(&b, t + 1, columns, &mut out);
            }
        }
        for row in out.chunks_exact_mut(columns) {
            normalize(&mut row[..valid]);
        }
        (out, valid)
    }

    fn column(&self, power: &[f32; BINS], t: usize, columns: usize, out: &mut [f32]) {
        for (band, (first, weights)) in self.bands.iter().enumerate() {
            let energy: f32 = weights
                .iter()
                .zip(&power[*first..])
                .map(|(w, p)| w * p)
                .sum();
            out[band * columns + t] = (energy + 2f32.powi(-24)).ln();
        }
    }

    /// An in-place radix-2 transform of FFT complex values.
    fn fft(&self, z: &mut [(f64, f64)]) {
        let bits = FFT.trailing_zeros();
        for i in 0..FFT {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                z.swap(i, j);
            }
        }
        let mut half = 1;
        while half < FFT {
            let stride = FFT / 2 / half;
            for block in z.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                    let (c, s) = self.turns[k * stride];
                    let v = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                    *b = (a.0 - v.0, a.1 - v.1);
                    *a = (a.0 + v.0, a.1 + v.1);
                }
            }
            half *= 2;
        }
    }
}

/// The power spectra of the two real signals transformed together as `z`.
fn power(z: &[(f64, f64)]) -> ([f32; BINS], [f32; BINS]) {
    let (mut a, mut b) = ([0f32; BINS], [0f32; BINS]);
    for k in 0..BINS {
        let (p, q) = (z[k], z[(FFT - k) % FFT]);
        let square = |re: f64, im: f64| ((re * re + im * im) / 4.0) as f32;
        a[k] = square(p.0 + q.0, p.1 - q.1);
        b[k] = square(p.1 + q.1, q.0 - p.0);
    }
    (a, b)
}

/// Shifts and scales one band to mean 0 and (sample) variance 1.
/// Single precision, summed in order, as onnx-asr does it: the int8 encoder can turn a difference in
/// the sixth digit into another spelling.
fn normalize(row: &mut [f32]) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (n - 1.0);
    let scale = var.sqrt() + 1e-5;
    for x in row {
        *x = (*x - mean) / scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_follows_the_steps() {
        const BLANK: usize = 9;
        // (vector, last token) -> (token, step)
        let mut seen = Vec::new();
        let ids = decode(6, BLANK, |t, last| {
            seen.push((t, last));
            Ok(match (t, last) {
                (0, BLANK) => (3, 0), // a token, and stay
                (0, 3) => (4, 2),     // another, and jump
                (2, 4) => (BLANK, 0), // nothing here: go on by one
                (3, 4) => (5, 4),     // past the end
                other => panic!("{other:?}"),
            })
        });
        assert_eq!(ids.unwrap(), [3, 4, 5]);
        assert_eq!(seen, [(0, BLANK), (0, 3), (2, 4), (3, 4)]);
    }

    #[test]
    fn decoding_never_sticks_on_one_vector() {
        let ids = decode(2, 9, |_, _| Ok((1, 0))).unwrap();
        assert_eq!(ids.len(), 2 * MAX_TOKENS_PER_STEP);
        assert!(decode(0, 9, |_, _| panic!()).unwrap().is_empty());
    }

    #[test]
    fn text_keeps_spaces_only_before_words() {
        let v = Vocab::parse(
            "\u{2581}Hey 0\n, 1\n\u{2581}Bra 2\nhma 3\n\u{2581} 4\n? 5\n\u{2581}\u{e9}t 6\n<blk> 7\n",
        )
        .unwrap();
        assert_eq!(v.blank, 7);
        assert_eq!(v.text(&[0, 1, 2, 3, 4, 5, 6]), "Hey, Brahma? \u{e9}t");
        assert_eq!(v.text(&[4, 2, 4, 4, 0, 4]), "Bra Hey");
        assert_eq!(v.text(&[]), "");
        assert!(Vocab::parse("a 0\nb 2\n<blk> 3\n").is_err());
        assert!(Vocab::parse("a 0\n").is_err());
    }

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn a_tone_lands_in_its_band() {
        let mel = Mel::new();
        assert!(mel.bands.iter().all(|(_, w)| !w.is_empty()));
        // 1 kHz is bin 32 of the transform; both frames of a pair must agree with it.
        let tone = |i: usize| (2.0 * PI * i as f64 * 1000.0 / SR as f64).sin();
        let mut z: Vec<(f64, f64)> = (0..FFT).map(|i| (tone(i), 2.0 * tone(i + 5))).collect();
        mel.fft(&mut z);
        let (a, b) = power(&z);
        assert!(
            (a[32] - (FFT as f32 / 2.0).powi(2)).abs() < 1.0,
            "{}",
            a[32]
        );
        assert!((b[32] - (FFT as f32).powi(2)).abs() < 1.0, "{}", b[32]);
        assert!(a.iter().enumerate().all(|(k, p)| k == 32 || *p < 1e-6));
    }

    #[test]
    fn features_are_normalized_and_padded() {
        let x: Vec<f32> = (0..SR)
            .map(|i| ((i * i) as f32 * 1e-4).sin() * 0.3)
            .collect();
        let (f, valid) = Mel::new().features(&x);
        assert_eq!((valid, f.len()), (100, MELS * 101));
        for row in f.chunks_exact(101) {
            let mean = row.iter().sum::<f32>() / 100.0;
            let var = row[..100].iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 99.0;
            assert!(
                mean.abs() < 1e-3 && (var - 1.0).abs() < 1e-2,
                "{mean} {var}"
            );
            assert_eq!(row[100], 0.0);
        }
    }

    #[test]
    fn pcm_becomes_samples() {
        assert_eq!(
            pcm16_to_float(&[0, 0x80, 0, 0x40, 7]),
            [-1.0, 0.5],
            "the odd byte goes"
        );
        assert_eq!(round(12.3456, 1), 12.3);
    }
}
