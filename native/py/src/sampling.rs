// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.Sampler`, `Drafter` and `SpecStats`: one chat's token choice and speculative
//! guesses (brahma-engine `sample` and `draft`).
//!
//! `Sampler(vocab, temperature, top_p, top_k, repetition_penalty, seed, seen)`: `seen` are the
//! ids the repetition penalty starts with (the prompt). `sample(logits)` and `judge(logits, guess)`
//! take a float32 [vocab] buffer (a numpy array); `add(id)` marks a token the chat kept, so the
//! penalty applies to it from then on. The same seed gives the same draws.
//!
//! `Drafter(ids)`: prompt lookup over the chat so far; `extend(ids)`, `propose(k)`, and the guess
//! window (`k`, `update(drafted, kept)`). `SpecStats`: what speculation did on this node.

use std::sync::Mutex;

use brahma_engine::draft;
use brahma_engine::sample as bs;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::typed;

struct Chat {
    rng: bs::Rng,
    seen: Option<bs::Seen>,
}

#[pyclass(name = "Sampler", module = "brahma._native", frozen)]
pub struct Sampler {
    params: bs::Params,
    vocab: usize,
    chat: Mutex<Chat>,
}

impl Sampler {
    fn with<R>(
        &self,
        logits: &Bound<'_, PyAny>,
        f: impl FnOnce(&[f32], &bs::Params, &mut Chat) -> R,
    ) -> PyResult<R> {
        let b = typed::<f32>(logits, "logits")?;
        if b.item_count() != self.vocab {
            return Err(PyValueError::new_err(format!(
                "{} logits for a vocabulary of {}",
                b.item_count(),
                self.vocab
            )));
        }
        let x = unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const f32, self.vocab) };
        let mut c = self.chat.lock().unwrap_or_else(|p| p.into_inner());
        Ok(f(x, &self.params, &mut c))
    }
}

#[pymethods]
impl Sampler {
    #[new]
    #[pyo3(signature = (vocab, temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0, seed=0, seen=Vec::new()))]
    fn new(
        vocab: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        repetition_penalty: f32,
        seed: u64,
        seen: Vec<u32>,
    ) -> Self {
        let params = bs::Params {
            temperature,
            top_p,
            top_k,
            repetition_penalty,
        };
        let seen = params.penalizes().then(|| bs::Seen::new(vocab, &seen));
        Sampler {
            params,
            vocab,
            chat: Mutex::new(Chat {
                rng: bs::Rng::new(seed),
                seen,
            }),
        }
    }

    /// The next token: argmax at temperature 0, else a draw.
    fn sample(&self, logits: &Bound<'_, PyAny>) -> PyResult<u32> {
        self.with(logits, |x, p, c| {
            bs::sample(x, p, c.seen.as_ref(), &mut c.rng)
        })
    }

    /// Keep `guess` at the position these logits predict? -> (kept, token to emit).
    fn judge(&self, logits: &Bound<'_, PyAny>, guess: u32) -> PyResult<(bool, u32)> {
        self.with(logits, |x, p, c| {
            bs::judge(x, guess, p, c.seen.as_ref(), &mut c.rng)
        })
    }

    /// The probabilities `sample` draws from (zero outside the kept set).
    fn distribution(&self, logits: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        self.with(logits, |x, p, c| bs::distribution(x, p, c.seen.as_ref()))
    }

    /// A token the chat kept: the penalty applies to it from now on.
    fn add(&self, id: u32) {
        let mut c = self.chat.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(s) = c.seen.as_mut() {
            s.add(id);
        }
    }
}

#[pyclass(name = "Drafter", module = "brahma._native")]
pub struct Drafter {
    d: draft::Drafter,
    w: draft::Window,
}

#[pymethods]
impl Drafter {
    #[new]
    fn new(ids: Vec<u32>) -> Self {
        Drafter {
            d: draft::Drafter::new(&ids),
            w: draft::Window::default(),
        }
    }

    fn extend(&mut self, ids: Vec<u32>) {
        self.d.extend(&ids);
    }

    /// Up to k guesses to follow the chat so far ([] when nothing matches).
    fn propose(&mut self, k: usize) -> Vec<u32> {
        self.d.propose(k)
    }

    /// How many tokens to guess next.
    #[getter]
    fn k(&self) -> usize {
        self.w.k
    }

    /// After a pass: one more guess next time when all were kept, one fewer when none were.
    fn update(&mut self, drafted: usize, kept: usize) {
        self.w.update(drafted, kept);
    }
}

#[pyclass(name = "SpecStats", module = "brahma._native")]
#[derive(Default)]
pub struct SpecStats(draft::Stats);

#[pymethods]
impl SpecStats {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// A speculative pass that checked `drafted` guesses and kept `kept`.
    fn note(&mut self, drafted: usize, kept: usize) {
        self.0.note(drafted, kept);
    }

    /// A decode step with nothing to guess.
    fn plain(&mut self) {
        self.0.plain += 1;
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.0;
        let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
        let ratio = |a: u64, b: u64| if b > 0 { r3(a as f64 / b as f64) } else { 0.0 };
        let d = PyDict::new(py);
        d.set_item("passes", s.passes)?;
        d.set_item("plain_steps", s.plain)?;
        d.set_item("drafted", s.drafted)?;
        d.set_item("accepted", s.accepted)?;
        d.set_item("acceptance", ratio(s.accepted, s.drafted))?;
        d.set_item("tokens_per_pass", ratio(s.tokens, s.passes))?;
        let by = PyDict::new(py);
        for (k, v) in &s.by_len {
            by.set_item(k, v)?;
        }
        d.set_item("draft_lengths", by)?;
        Ok(d)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_DRAFT", draft::MAX_DRAFT)?;
    m.add_class::<Sampler>()?;
    m.add_class::<Drafter>()?;
    m.add_class::<SpecStats>()?;
    Ok(())
}
