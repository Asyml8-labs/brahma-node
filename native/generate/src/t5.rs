// SPDX-License-Identifier: AGPL-3.0-only
//! The T5 text encoder: T5-XXL for FLUX, and its multilingual sibling umT5-XXL for Wan, where every
//! layer has its own table of position biases.
use std::path::Path;

use brahma_engine::tokenizer::Tokenizer;
use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::graph::Tensors;

use crate::nn::Build;
use crate::{err, read_json, Result};

const BUCKETS: i64 = 32;
const FARTHEST: f32 = 128.0;
const END: i32 = 1;
const PAD: i32 = 0;

pub struct T5 {
    tok: Tokenizer,
    w: Tensors,
    layers: usize,
    heads: i64,
    eps: f32,
}

/// Which of the 32 biases token `from` adds for looking at token `to`: exact distances up to 8,
/// then wider and wider steps, either way.
fn bucket(from: i64, to: i64) -> i32 {
    let exact = BUCKETS / 4;
    let far = (to - from).abs();
    let b = if far < exact {
        far
    } else {
        let step = (exact as f32) / (FARTHEST / exact as f32).ln();
        let b = exact + ((far as f32 / exact as f32).ln() * step) as i64;
        b.min(BUCKETS / 2 - 1)
    };
    (if to > from { b + BUCKETS / 2 } else { b }) as i32
}

impl T5 {
    pub fn new(tokenizer: &Path, config: &Path, w: Tensors) -> Result<T5> {
        let c = read_json(config)?;
        let n = |k: &str| {
            c[k].as_u64()
                .ok_or_else(|| err(format!("T5 config: no {k}")))
        };
        Ok(T5 {
            tok: Tokenizer::from_json(&std::fs::read_to_string(tokenizer)?)?,
            w,
            layers: n("num_layers")? as usize,
            heads: n("num_heads")? as i64,
            eps: c["layer_norm_epsilon"].as_f64().unwrap_or(1e-6) as f32,
        })
    }

    /// At most `max` ids, the end token last.
    pub fn tokens(&self, text: &str, max: usize) -> Vec<i32> {
        let mut ids: Vec<i32> = self
            .tok
            .encode(text, true)
            .iter()
            .map(|&i| i as i32)
            .collect();
        if ids.len() > max {
            ids.truncate(max - 1);
            ids.push(END);
        }
        ids
    }

    /// The features [d, tokens] of `ids`, padded to `pad` tokens that take part like any other.
    pub fn encode(&self, dev: &Device, mut ids: Vec<i32>, pad: usize) -> Result<Vec<f32>> {
        ids.resize(ids.len().max(pad), PAD);
        let n = ids.len() as i64;
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let toks = b.input_i32(&ids);
        let places: Vec<i32> = (0..n * n).map(|i| bucket(i / n, i % n)).collect();
        let places = b.input_i32(&places);
        // a few features are far larger than the rest: rounded together, some tokens are lost
        let matrix = |name: &str| b.unpacked(b.weight(&format!("{name}.weight")));
        let linear = |name: &str, x: T| b.mul_mat(matrix(name), x);
        // [tokens looked at, tokens, heads]
        let bias = |i: usize| -> Option<T> {
            let a = format!("encoder.block.{i}.layer.0.SelfAttention");
            let t = b.w.get(&format!("{a}.relative_attention_bias.weight"))?;
            let t = b.reshape(b.get_rows(t, places), [self.heads, n, n, 1]);
            Some(b.cont(b.permute(t, [2, 0, 1, 3])))
        };
        let mut near = bias(0).ok_or_else(|| err("T5: no position biases"))?;
        let mut x = b.get_rows(b.weight("shared.weight"), toks);
        for i in 0..self.layers {
            let l = format!("encoder.block.{i}.layer");
            if i > 0 {
                near = bias(i).unwrap_or(near);
            }
            let h = b.rms(&format!("{l}.0.layer_norm"), x, self.eps);
            let a = format!("{l}.0.SelfAttention");
            let p = |k: &str| b.heads(linear(&format!("{a}.{k}"), h), self.heads);
            // no division by √d: T5 was trained without it
            let look = b.softmax(b.add(b.mul_mat(b.cont(p("k")), b.cont(p("q"))), near));
            let v = b.cont(b.permute(p("v"), [1, 0, 2, 3]));
            let y = b.cont(b.permute(b.mul_mat(v, look), [0, 2, 1, 3]));
            let y = b.reshape(y, [y.dim(0) * y.dim(1), n, 1, 1]);
            x = b.add(x, linear(&format!("{a}.o"), y));
            let h = b.rms(&format!("{l}.1.layer_norm"), x, self.eps);
            let ff = format!("{l}.1.DenseReluDense");
            let gate = b.gelu_tanh(linear(&format!("{ff}.wi_0"), h));
            let h = b.mul(gate, linear(&format!("{ff}.wi_1"), h));
            // the gated values overflow FP16
            x = b.add(x, b.mul_mat_wide(matrix(&format!("{ff}.wo")), h));
        }
        x = b.rms("encoder.final_layer_norm", x, self.eps);
        b.output(x);
        Ok(b.g.run(None).map_err(err)?.remove(0))
    }
}
