// SPDX-License-Identifier: AGPL-3.0-only
//! What Whisper hears: the log-mel spectrogram of a 30-second window, as transformers'
//! WhisperFeatureExtractor makes it.

use std::f64::consts::PI;

use crate::audio::SAMPLE_RATE;

/// Mel bands.
pub const BANDS: usize = 80;
/// Frames of a window, one every 10 ms.
pub const FRAMES: usize = 3000;
/// Samples of a window (30 s).
pub const WINDOW: usize = FRAMES * HOP;

const HOP: usize = 160;
/// Samples each frame's spectrum is taken over.
const SPAN: usize = 400;
/// Frequencies of a spectrum, 0 Hz to half the sample rate.
const BINS: usize = SPAN / 2 + 1;
/// The odd factor of SPAN (400 = 16 * 25), where the transform stops halving.
const ODD: usize = 25;

type Complex = (f64, f64);

/// One mel band: the first frequency it covers and the weight of each from there.
struct Band {
    first: usize,
    weights: Vec<f64>,
}

pub struct LogMel {
    hann: [f64; SPAN],
    /// e^(-2 pi i k / SPAN)
    turns: [Complex; SPAN],
    bands: Vec<Band>,
}

/// Hertz of a point on the mel scale: linear to 1000 Hz (mel 15), logarithmic above.
fn hertz(mel: f64) -> f64 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

/// Triangular bands evenly spaced in mel, each of the same area.
fn bands() -> Vec<Band> {
    let top = 15.0 + (f64::from(SAMPLE_RATE) / 2.0 / 1000.0).ln() * 27.0 / 6.4f64.ln();
    let edge = |i: usize| hertz(top * i as f64 / (BANDS + 1) as f64);
    let bin_hz = f64::from(SAMPLE_RATE) / SPAN as f64;
    (0..BANDS)
        .map(|b| {
            let (low, mid, high) = (edge(b), edge(b + 1), edge(b + 2));
            let weight = |bin: usize| {
                let f = bin as f64 * bin_hz;
                let slope = ((f - low) / (mid - low)).min((high - f) / (high - mid));
                slope.max(0.0) * 2.0 / (high - low)
            };
            let first = (low / bin_hz) as usize;
            let last = ((high / bin_hz).ceil() as usize).min(BINS - 1);
            Band {
                first,
                weights: (first..=last).map(weight).collect(),
            }
        })
        .collect()
}

impl Default for LogMel {
    fn default() -> LogMel {
        LogMel::new()
    }
}

impl LogMel {
    pub fn new() -> LogMel {
        let angle = |i: usize| 2.0 * PI * i as f64 / SPAN as f64;
        LogMel {
            hann: std::array::from_fn(|i| 0.5 - 0.5 * angle(i).cos()),
            turns: std::array::from_fn(|i| (angle(i).cos(), -angle(i).sin())),
            bands: bands(),
        }
    }

    /// The discrete Fourier transform of every `step`th value of `x`, into `out`; `spare` is as
    /// long as `out`. It halves down to ODD values, at most four times.
    fn transform(&self, x: &[Complex], step: usize, out: &mut [Complex], spare: &mut [Complex]) {
        let n = out.len();
        if n == ODD {
            for (k, o) in out.iter_mut().enumerate() {
                *o = (0..n).fold((0.0, 0.0), |(re, im), j| {
                    let (a, b) = x[j * step];
                    let (c, s) = self.turns[j * k % n * step];
                    (re + a * c - b * s, im + a * s + b * c)
                });
            }
            return;
        }
        let half = n / 2;
        let (even, odd) = spare.split_at_mut(half);
        let (low, high) = out.split_at_mut(half);
        self.transform(x, 2 * step, even, low);
        self.transform(&x[step..], 2 * step, odd, high);
        for k in 0..half {
            let ((a, b), (c, s)) = (odd[k], self.turns[k * step]);
            let (re, im) = (a * c - b * s, a * s + b * c);
            low[k] = (even[k].0 + re, even[k].1 + im);
            high[k] = (even[k].0 - re, even[k].1 - im);
        }
    }

    /// The features of up to WINDOW samples, silence after them: BANDS rows of FRAMES values.
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        let samples = &samples[..samples.len().min(WINDOW)];
        // Frame `f` is centred on sample `f * HOP`; the sound is mirrored at the start and at the
        // end of the window.
        let at = |frame: usize, i: usize| {
            let p = (frame * HOP + i).abs_diff(SPAN / 2);
            let p = if p < WINDOW { p } else { 2 * (WINDOW - 1) - p };
            samples.get(p).map_or(0.0, |&v| f64::from(v)) * self.hann[i]
        };
        let mut out = vec![0f32; BANDS * FRAMES];
        let (mut spectrum, mut spare) = ([(0.0, 0.0); SPAN], [(0.0, 0.0); SPAN]);
        // Two frames at a time, as the real and the imaginary part of one transform.
        for pair in (0..FRAMES).step_by(2) {
            let x: [Complex; SPAN] = std::array::from_fn(|i| (at(pair, i), at(pair + 1, i)));
            self.transform(&x, 1, &mut spectrum, &mut spare);
            let powers: [(f64, f64); BINS] = std::array::from_fn(|k| {
                let ((a, b), (c, d)) = (spectrum[k], spectrum[(SPAN - k) % SPAN]);
                let power = |re: f64, im: f64| (re * re + im * im) / 4.0;
                (power(a + c, b - d), power(b + d, c - a))
            });
            for (band, row) in self.bands.iter().zip(out.chunks_exact_mut(FRAMES)) {
                let sum = band
                    .weights
                    .iter()
                    .zip(&powers[band.first..])
                    .fold((0.0, 0.0), |s, (w, p)| (s.0 + w * p.0, s.1 + w * p.1));
                row[pair] = sum.0.max(1e-10).log10() as f32;
                row[pair + 1] = sum.1.max(1e-10).log10() as f32;
            }
        }
        let floor = out.iter().copied().fold(f32::MIN, f32::max) - 8.0;
        for v in &mut out {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// testdata/transcribe/make.py wrote the Python's features of the frames that hold sound.
    #[test]
    fn features_agree_with_transformers() {
        let voice = floats(include_bytes!("../testdata/audio/voice.flac.python.f32"));
        let want = floats(include_bytes!("../testdata/transcribe/voice.mel.f32"));
        let got = LogMel::new().features(&voice);
        assert_eq!(got.len(), BANDS * FRAMES);
        for (band, (got, want)) in got
            .chunks_exact(FRAMES)
            .zip(want.chunks_exact(want.len() / BANDS))
            .enumerate()
        {
            for (frame, (a, b)) in got.iter().zip(want).enumerate() {
                assert!((a - b).abs() < 1e-4, "band {band} frame {frame}: {a}, {b}");
            }
        }
    }

    #[test]
    fn silence_and_a_full_window_have_the_same_shape() {
        let mel = LogMel::new();
        assert!(mel.features(&[]).iter().all(|&v| v == -1.5));
        assert_eq!(mel.features(&vec![0.1; WINDOW + 9]).len(), BANDS * FRAMES);
    }
}
