// SPDX-License-Identifier: AGPL-3.0-only
//! Finding things by description ("red mug", "USB cable"): Grounding DINO tiny.
//!
//! Its publisher ships weights and no graph. The graph is ours (scripts/export_grounding.py) and
//! holds no weights: it points into the publisher's own model.safetensors beside it.

use std::path::Path;

use brahma_engine::image::resize_bilinear;
use brahma_engine::tokenizer::Tokenizer;
use brahma_onnx::Tensor;

use crate::gpu::Net;
use crate::objects::{edges, overlap, same, sigmoid, Thing};
use crate::{resize, round, said, Result, Rgb, IMAGENET_MEAN, IMAGENET_STD};

/// [CLS], [SEP], "." and "?", which part one description from the next.
const PARTS: [u32; 4] = [101, 102, 1012, 1029];
/// How many tokens an answer can point at.
const REACH: usize = 256;
/// Descriptions up to this many tokens are made this long, since a new length would be a new model
/// to Apple's GPU.
const SHORT: usize = 32;
/// What the model calls the dimensions of its inputs.
const DIMS: &[&[&str]] = &[&["", "", "height", "width"], &["", "words"]];

pub struct Finder {
    pub(crate) net: Net,
    words: Tokenizer,
}

/// The picture's size with its short side at 800 and its long side at most 1333.
fn size(w: usize, h: usize) -> (usize, usize) {
    let (short, long) = (w.min(h) as f64, w.max(h) as f64);
    let (mut side, mut exact) = (800.0, 800.0);
    if long / short * side > 1333.0 {
        exact = 1333.0 * short / long;
        side = f64::round_ties_even(exact);
    }
    let other = (exact * long / short) as usize;
    if short == side {
        (w, h)
    } else if w < h {
        (side as usize, other)
    } else {
        (other, side as usize)
    }
}

/// Which tokens may look at which (only those of the same description), and each one's place in
/// its description. Both are for `size` tokens, of which the rest are padding.
fn blocks(ids: &[u32], size: usize) -> (Vec<bool>, Vec<i64>) {
    let n = ids.len();
    let mut ends = vec![0; n];
    let mut next = n;
    for i in (0..n).rev() {
        if PARTS.contains(&ids[i]) {
            next = i;
        }
        ends[i] = next;
    }
    let whole = |e: usize| e != 0 && e + 1 != n && e != n;
    let mut mask = vec![false; size * size];
    let mut places = vec![0; size];
    let mut start = 0;
    for i in 0..n {
        for j in 0..n {
            mask[i * size + j] = i == j || (ends[i] == ends[j] && whole(ends[j]));
        }
        if whole(ends[i]) {
            places[i] = (i - start) as i64;
        }
        if PARTS.contains(&ids[i]) {
            start = i + 1;
        }
    }
    for i in n..size {
        mask[i * size + i] = true;
    }
    (mask, places)
}

impl Finder {
    /// `dir` holds the publisher's files and our graph, brahma.onnx, which reads its weights from
    /// model.safetensors.
    pub fn open(dir: &Path) -> Result<Finder> {
        let path = dir.join("brahma.onnx");
        Ok(Finder {
            net: Net::open(&path, &["logits", "pred_boxes"], DIMS, same)?,
            words: Tokenizer::from_dir(dir).map_err(said)?,
        })
    }

    /// The most certain first.
    pub fn find(&self, img: &Rgb, phrases: &[&str], threshold: f32) -> Result<Vec<Thing>> {
        let phrases: Vec<_> = phrases.iter().map(|p| p.trim().to_lowercase()).collect();
        let phrases: Vec<_> = phrases.into_iter().filter(|p| !p.is_empty()).collect();
        if phrases.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = self.words.encode(&format!("{}.", phrases.join(". ")), true);
        let words = ids.len();
        if words > REACH {
            return Err("that is too many words to look for at once".into());
        }
        let all = if words > SHORT { REACH } else { SHORT };
        let (mask, places) = blocks(&ids, all);
        ids.resize(all, 0);
        let n = all as i64;
        let (w, h) = size(img.width, img.height);
        let ready = resize_bilinear(img, w, h);
        let pixels = resize::planes(&ready, IMAGENET_MEAN, IMAGENET_STD);
        let pixels = Tensor::new(&[1, 3, h as i64, w as i64], pixels).map_err(said)?;
        let tokens = ids.iter().map(|&i| i as i64).collect();
        let tokens = Tensor::new::<i64>(&[1, n], tokens).map_err(said)?;
        let mask = Tensor::new(&[1, n, n], mask).map_err(said)?;
        let places = Tensor::new(&[1, n], places).map_err(said)?;
        let out = self.net.run(vec![
            ("pixel_values", pixels),
            ("input_ids", tokens),
            ("text_mask", mask),
            ("position_ids", places),
        ])?;
        let (logits, boxes) = (
            out[0].data::<f32>().map_err(said)?,
            out[1].data::<f32>().map_err(said)?,
        );
        let reach = logits.len() / (boxes.len() / 4).max(1);
        let mut things = Vec::new();
        for (row, b) in logits.chunks_exact(reach.max(1)).zip(boxes.chunks_exact(4)) {
            let score = sigmoid(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            if score <= threshold {
                continue;
            }
            let named = |i: &usize| *i > 0 && *i + 1 < REACH && sigmoid(row[*i]) > threshold;
            let label: Vec<u32> = (0..words).filter(named).map(|i| ids[i]).collect();
            let label = self.words.decode(&label, false);
            things.push(Thing {
                label: if label.is_empty() { "?".into() } else { label },
                confidence: round(score as f64, 3),
                bounds: edges(b),
                also: Vec::new(),
            });
        }
        things.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        let mut kept: Vec<Thing> = Vec::new();
        for t in things {
            let twin = |k: &Thing| k.label == t.label && overlap(&k.bounds, &t.bounds) > 0.6;
            if !kept.iter().any(twin) {
                kept.push(t);
            }
        }
        Ok(kept)
    }
}
