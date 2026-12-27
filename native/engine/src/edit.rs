// SPDX-License-Identifier: AGPL-3.0-only
//! A model variant applied while the stock weights run: the projection overlays of
//! brahma/overlay.py ("brahma-overlay-v1"), such as an abliteration of Qwen4-35B-A3B.
//!
//! A projection W' = W - U diag(s) Uᵀ W changes only what a matrix writes, so it can be applied to
//! the output: y -= U (s ∘ Uᵀ y). Everything a layer's FFN writes (the shared expert and every routed
//! expert) carries the same projection, and the expert mix is a weighted sum, so one application to
//! that sum equals editing every expert. The experts stay the stock ones, here and on other nodes.
//!
//! A session holds its edit (`Session::set_edit`), so chats of different variants run in one pass
//! over one model in memory.

use crate::folder::Tensors;
use crate::model::{Ffn, Mixer, Model};
use crate::{err, Result};
use serde_json::Value;
use std::path::Path;

pub const FORMAT: &str = "brahma-overlay-v1";

/// y -= U (s ∘ Uᵀ y).
#[derive(Debug, Clone, PartialEq)]
struct Projection {
    /// Uᵀ: one direction of `h` values after the other
    u: Vec<f32>,
    s: Vec<f32>,
}

impl Projection {
    fn new(u: &[f32], shape: &[usize], s: Vec<f32>, h: usize, what: &str) -> Result<Projection> {
        let &[rows, k] = shape else {
            return Err(err(format!("{what}: directions of shape {shape:?}")));
        };
        if rows != h || k == 0 || k > h {
            return Err(err(format!(
                "{what}: directions of shape {shape:?} for a hidden size of {h}"
            )));
        }
        let s = match s.len() {
            1 => vec![s[0]; k],
            n if n == k => s,
            n => return Err(err(format!("{what}: {n} strengths for {k} directions"))),
        };
        let ut: Vec<f32> = (0..k)
            .flat_map(|j| (0..h).map(move |i| u[i * k + j]))
            .collect();
        if !ut.iter().chain(&s).all(|v| v.is_finite()) {
            return Err(err(format!("{what}: a value is not finite")));
        }
        for a in 0..k {
            for b in 0..=a {
                let d = dot(&ut[a * h..(a + 1) * h], &ut[b * h..(b + 1) * h]);
                if (d - f32::from(a == b)).abs() > 1e-3 {
                    return Err(err(format!("{what}: the directions are not orthonormal")));
                }
            }
        }
        Ok(Projection { u: ut, s })
    }

    fn apply(&self, y: &mut [f32]) {
        let h = y.len();
        // the directions are orthonormal, so one after the other equals all at once
        for (u, &s) in self.u.chunks_exact(h).zip(&self.s) {
            let c = s * dot(u, y);
            y.iter_mut().zip(u).for_each(|(y, u)| *y -= c * u);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = (a8.remainder().iter().zip(b8.remainder()))
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in a8.zip(b8) {
        for i in 0..8 {
            sum[i] += x[i] * y[i];
        }
    }
    sum.iter().sum::<f32>() + rest
}

/// What a layer writes to the residual stream, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Write {
    Mixer,
    Ffn,
}

/// An overlay's projections, by layer.
#[derive(Debug, PartialEq)]
pub struct Edit {
    pub name: String,
    /// the base model it was made for (overlay.json's "base"); the caller checks it
    pub base: Option<String>,
    layers: Vec<[Option<Projection>; 2]>,
}

impl Edit {
    /// The overlay in `dir`, for `model`. Refuses one that this engine could only apply in part.
    pub fn open(dir: &Path, model: &Model) -> Result<Edit> {
        let c = &model.cfg;
        if c.dsv4.is_some() {
            return Err(err("overlays don't apply to DeepSeek-V4"));
        }
        let path = dir.join("overlay.json");
        let meta: Value = std::fs::read(&path)
            .map_err(|e| err(format!("{}: {e}", path.display())))
            .and_then(|b| {
                serde_json::from_slice(&b).map_err(|e| err(format!("overlay.json: {e}")))
            })?;
        if meta["format"] != FORMAT {
            return Err(err(format!("not a {FORMAT} overlay")));
        }
        let targets = meta["targets"]
            .as_object()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| err("overlay.json names no targets"))?;
        let file = Tensors::open(&dir.join("overlay.safetensors"))?;
        let mut layers = vec![[None, None]; c.layers];
        // the matrices that write an FFN's output seen so far: a mixture has the routed experts'
        // and, in most models, the shared expert's
        let mut writers = vec![0; c.layers];
        for (t, spec) in targets {
            if spec["op"] != "project" {
                return Err(err(format!(
                    "{t}: only projections run over the stock weights"
                )));
            }
            let parts: Vec<&str> = t.split('/').collect();
            let (l, slot) = match parts[..] {
                ["layers", l, "wo" | "wout"] => (l, Write::Mixer),
                ["layers", l, "mlp" | "shared", "down"] | ["experts", l, "down"] => (l, Write::Ffn),
                _ => {
                    return Err(err(format!(
                        "{t}: not a matrix that writes a layer's output"
                    )))
                }
            };
            let l: usize = l
                .parse()
                .ok()
                .filter(|&l| l < c.layers)
                .ok_or_else(|| err(format!("{t}: the model has {} layers", c.layers)))?;
            let layer = &model.layers[l];
            let fits = match (parts[0], parts[2], &layer.mixer, &layer.ffn) {
                (_, "wo", Mixer::Attn(_), _) | (_, "wout", Mixer::Delta(_), _) => true,
                (_, "mlp", _, Ffn::Mlp(_)) | ("experts", _, _, Ffn::Moe(_)) => true,
                (_, "shared", _, Ffn::Moe(m)) => m.shared.is_some(),
                _ => false,
            };
            if !fits {
                return Err(err(format!("{t}: layer {l} has no such matrix")));
            }
            let (u, shape) = file.f32s(&format!("{t}.u"))?;
            let (s, _) = file.f32s(&format!("{t}.s"))?;
            let p = Projection::new(&u, &shape, s, c.hidden, t)?;
            if slot == Write::Ffn {
                writers[l] += 1;
            }
            let at = &mut layers[l][slot as usize];
            match at {
                Some(q) if *q != p => {
                    return Err(err(format!(
                        "layer {l}: its shared expert and routed experts are edited differently"
                    )))
                }
                _ => *at = Some(p),
            }
        }
        for (l, (&w, layer)) in writers.iter().zip(&model.layers).enumerate() {
            let all = match &layer.ffn {
                Ffn::Moe(m) if m.shared.is_some() => 2,
                _ => 1,
            };
            if w != 0 && w != all {
                return Err(err(format!("layer {l}: only part of its FFN is edited")));
            }
        }
        Ok(Edit {
            name: meta["name"].as_str().unwrap_or_default().to_string(),
            base: meta["base"].as_str().map(str::to_string),
            layers,
        })
    }

    #[cfg(test)]
    pub(crate) fn empty(name: &str) -> Edit {
        Edit {
            name: name.to_string(),
            base: None,
            layers: Vec::new(),
        }
    }

    /// Applies the edit to what layer `l` writes: rows of the hidden size.
    pub(crate) fn apply(&self, l: usize, write: Write, y: &mut [f32], h: usize) {
        if let Some(p) = &self.layers[l][write as usize] {
            y.chunks_exact_mut(h).for_each(|row| p.apply(row));
        }
    }
}
