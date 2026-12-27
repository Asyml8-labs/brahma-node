// SPDX-License-Identifier: AGPL-3.0-only
//! Voice activity: Silero VAD (ONNX) and the endpointer that cuts a stream into utterances.
//!
//! Used when audio comes from the browser microphone or goes to Parakeet. (The ears listener on
//! macOS does its own endpointing with Apple's analyzer and an energy detector.)
//!
//! The endpointer works on 32 ms frames (512 samples at 16 kHz). Speech starts after
//! `start_frames` voiced frames in a row, and an utterance ends after `end_ms` of unvoiced frames.
//! It keeps `pad_ms` of audio before the start so the first syllable is not clipped. An utterance
//! longer than `max_s` is cut there (and the next one continues).

use std::path::Path;

use brahma_onnx::{Options, Session, Tensor};

use crate::models;

pub const SR: usize = 16_000;
/// Silero's frame at 16 kHz (32 ms).
pub const FRAME: usize = 512;
/// Samples of the previous frame Silero v5+ expects in front.
const CONTEXT: usize = 64;

/// A detector of speech in 32 ms frames.
pub trait Vad {
    /// The probability that `frame` (FRAME samples) is speech.
    fn prob(&mut self, frame: &[f32]) -> Result<f64, String>;
    /// Forgets the stream so far.
    fn reset(&mut self) {}
}

impl<V: Vad + ?Sized> Vad for Box<V> {
    fn prob(&mut self, frame: &[f32]) -> Result<f64, String> {
        (**self).prob(frame)
    }
    fn reset(&mut self) {
        (**self).reset()
    }
}

/// Speech probability per 32 ms frame. Stateful: call `reset` between streams.
pub struct Silero {
    session: Session,
    rate: Tensor,
    /// The model's own state, from its last output; None at the start of a stream.
    state: Option<Tensor>,
    context: [f32; CONTEXT],
}

impl Silero {
    pub fn open(path: &Path) -> Result<Silero, String> {
        Ok(Silero {
            session: Session::open(path, &Options { threads: 1 })?,
            rate: Tensor::scalar(SR as i64)?,
            state: None,
            context: [0.0; CONTEXT],
        })
    }
}

impl Vad for Silero {
    fn prob(&mut self, frame: &[f32]) -> Result<f64, String> {
        if frame.len() != FRAME {
            return Err(format!("a frame is {FRAME} samples, not {}", frame.len()));
        }
        let x = [&self.context[..], frame].concat();
        let x = Tensor::new(&[1, x.len() as i64], x)?;
        let state = match self.state.take() {
            Some(s) => s,
            None => Tensor::new(&[2, 1, 128], vec![0f32; 256])?,
        };
        let mut out = self.session.run(
            &[("input", &x), ("state", &state), ("sr", &self.rate)],
            &["output", "stateN"],
        )?;
        self.state = out.pop();
        self.context.copy_from_slice(&frame[FRAME - CONTEXT..]);
        let p = out[0].data::<f32>()?.first();
        p.map(|p| f64::from(*p))
            .ok_or_else(|| "Silero VAD gave no probability".into())
    }

    fn reset(&mut self) {
        self.state = None;
        self.context = [0.0; CONTEXT];
    }
}

/// A simple fallback: RMS against a tracked noise floor (the ears approach). Gives 0 or 1.
/// The floor also rises, slowly, under a sound that counts as voiced: a fan that starts stops being
/// speech after some seconds. The short gaps in speech bring it down again.
pub struct Energy {
    noise: f64,
}

const NOISE_FLOOR: f64 = 0.003;

impl Default for Energy {
    fn default() -> Energy {
        Energy { noise: NOISE_FLOOR }
    }
}

impl Vad for Energy {
    fn prob(&mut self, frame: &[f32]) -> Result<f64, String> {
        let power: f64 = frame.iter().map(|x| f64::from(*x).powi(2)).sum();
        let rms = (power / frame.len().max(1) as f64).sqrt();
        let voiced = rms > (self.noise * 3.0).max(0.006);
        self.noise = if rms < self.noise {
            self.noise * 0.7 + rms * 0.3
        } else {
            self.noise + (rms - self.noise) * 0.002
        };
        Ok(if voiced { 1.0 } else { 0.0 })
    }

    fn reset(&mut self) {
        self.noise = NOISE_FLOOR;
    }
}

/// Silero if installed, else the energy detector, with the name the status shows.
pub fn load(home: &Path) -> Result<(Box<dyn Vad + Send>, &'static str), String> {
    if models::VAD.installed(home) {
        let v = Silero::open(&models::VAD.path(home).join("silero_vad.onnx"))?;
        return Ok((Box::new(v), "silero-vad"));
    }
    Ok((Box::new(Energy::default()), "energy"))
}

/// One utterance.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// Mono at 16 kHz, with the audio kept from before the start.
    pub audio: Vec<f32>,
    /// Stream time of the first voiced frame.
    pub start_s: f64,
    /// Stream time of the last voiced frame.
    pub end_s: f64,
    /// False: a cut at `max_s`, more speech follows.
    pub is_final: bool,
}

pub struct Endpointer<V> {
    pub vad: V,
    pub threshold: f64,
    /// Hysteresis: once in speech, a frame stays voiced above this.
    pub neg_threshold: f64,
    /// This many voiced frames in a row start an utterance (2 are 64 ms).
    pub start_frames: usize,
    /// This much silence ends it.
    pub end_ms: usize,
    /// Audio kept before the start.
    pub pad_ms: usize,
    /// The longest utterance (Parakeet handles 30 s windows well).
    pub max_s: f64,
    /// Samples short of a frame.
    buf: Vec<f32>,
    /// The last frames before speech.
    pre: Vec<f32>,
    /// The utterance so far.
    cur: Vec<f32>,
    voiced_run: usize,
    silent_run: usize,
    in_speech: bool,
    /// Samples consumed (the stream's clock).
    t: usize,
    start: usize,
    last_voice: usize,
}

fn frames(ms: usize) -> usize {
    (ms * SR / 1000 / FRAME).max(1)
}

impl<V: Vad> Endpointer<V> {
    pub fn new(vad: V) -> Endpointer<V> {
        Endpointer {
            vad,
            threshold: 0.5,
            neg_threshold: 0.35,
            start_frames: 2,
            end_ms: 480,
            pad_ms: 192,
            max_s: 30.0,
            buf: Vec::new(),
            pre: Vec::new(),
            cur: Vec::new(),
            voiced_run: 0,
            silent_run: 0,
            in_speech: false,
            t: 0,
            start: 0,
            last_voice: 0,
        }
    }

    /// Forgets the stream so far, the detector's state included.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.pre.clear();
        self.cur.clear();
        (self.voiced_run, self.silent_run) = (0, 0);
        self.in_speech = false;
        (self.t, self.start, self.last_voice) = (0, 0, 0);
        self.vad.reset();
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// The utterance so far (for partial transcripts), or None outside speech.
    pub fn current(&self) -> Option<&[f32]> {
        (self.in_speech && !self.cur.is_empty()).then_some(&self.cur)
    }

    /// Takes samples at 16 kHz; returns the utterances that ended in them.
    pub fn feed(&mut self, samples: &[f32]) -> Result<Vec<Segment>, String> {
        self.buf.extend_from_slice(samples);
        let buf = std::mem::take(&mut self.buf);
        let whole = buf.chunks_exact(FRAME);
        self.buf = whole.remainder().to_vec();
        let mut out = Vec::new();
        for frame in whole {
            out.extend(self.frame(frame)?);
        }
        Ok(out)
    }

    fn frame(&mut self, frame: &[f32]) -> Result<Option<Segment>, String> {
        let level = if self.in_speech {
            self.neg_threshold
        } else {
            self.threshold
        };
        let voiced = self.vad.prob(frame)? >= level;
        let t0 = self.t;
        self.t += FRAME;
        if !self.in_speech {
            self.pre.extend_from_slice(frame);
            let keep = (frames(self.pad_ms) + self.start_frames) * FRAME;
            let extra = self.pre.len().saturating_sub(keep);
            self.pre.drain(..extra);
            self.voiced_run = if voiced { self.voiced_run + 1 } else { 0 };
            if self.voiced_run >= self.start_frames {
                self.in_speech = true;
                self.cur = std::mem::take(&mut self.pre);
                self.start = (t0 + FRAME).saturating_sub(self.start_frames * FRAME);
                self.last_voice = self.t;
                self.silent_run = 0;
            }
            return Ok(None);
        }
        self.cur.extend_from_slice(frame);
        if voiced {
            self.silent_run = 0;
            self.last_voice = self.t;
        } else {
            self.silent_run += 1;
        }
        if self.silent_run >= frames(self.end_ms) {
            return Ok(self.finish());
        }
        if (self.t - self.start) as f64 / SR as f64 >= self.max_s {
            let cut = self.close(false);
            self.in_speech = true;
            (self.start, self.last_voice) = (self.t, self.t);
            return Ok(Some(cut));
        }
        Ok(None)
    }

    /// End of stream: closes an utterance in progress.
    pub fn flush(&mut self) -> Option<Segment> {
        (self.in_speech && !self.cur.is_empty())
            .then(|| self.finish())
            .flatten()
    }

    /// The utterance's last piece; None when only silence came after a cut at `max_s`.
    fn finish(&mut self) -> Option<Segment> {
        let spoken = self.last_voice > self.start;
        let seg = self.close(true);
        spoken.then_some(seg)
    }

    fn close(&mut self, is_final: bool) -> Segment {
        self.in_speech = false;
        (self.voiced_run, self.silent_run) = (0, 0);
        Segment {
            audio: std::mem::take(&mut self.cur),
            start_s: self.start as f64 / SR as f64,
            end_s: self.last_voice as f64 / SR as f64,
            is_final,
        }
    }
}
