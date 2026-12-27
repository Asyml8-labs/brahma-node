// SPDX-License-Identifier: AGPL-3.0-only
//! Everyday objects: RF-DETR Medium, which knows COCO's 80 kinds.

use std::path::Path;

use brahma_onnx::Tensor;

use crate::gpu::Net;
use crate::{resize, round, said, Result, Rgb, IMAGENET_MEAN, IMAGENET_STD};

const SIDE: usize = 576;
/// The model's kinds by number; the empty ones are never used.
#[rustfmt::skip]
const KINDS: [&str; 91] = [
    "", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "", "backpack",
    "umbrella", "", "", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "", "dining table", "", "", "toilet", "",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
];

/// Something in the picture, by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub label: String,
    pub confidence: f64,
    /// Left, top, right, bottom, 0 to 1 of the picture.
    pub bounds: [f64; 4],
    /// Other names the model gave the same place.
    pub also: Vec<String>,
}

/// The model's box (its middle and size) as edges inside the picture.
pub(crate) fn edges(b: &[f32]) -> [f64; 4] {
    let [x, y, w, h] = [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64];
    let low = |v: f64| round(v.max(0.0), 4);
    let high = |v: f64| round(v.min(1.0), 4);
    [
        low(x - w / 2.0),
        low(y - h / 2.0),
        high(x + w / 2.0),
        high(y + h / 2.0),
    ]
}

/// How much two boxes share, 0 to 1.
pub fn overlap(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let all = area(a) + area(b) - w * h;
    if all > 0.0 {
        w * h / all
    } else {
        0.0
    }
}

pub(crate) fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// A place's best score, its kind (or word) and its box.
type Best = (f32, usize, [f64; 4]);

/// The places a model is surest of, the surest first.
fn surest(out: &[Tensor]) -> Option<Vec<Best>> {
    let (logits, boxes) = (out[0].data::<f32>().ok()?, out[1].data::<f32>().ok()?);
    let kinds = logits.len() / (boxes.len() / 4).max(1);
    let rows = logits.chunks(kinds.max(1)).zip(boxes.chunks(4));
    let mut all: Vec<Best> = rows
        .map(|(row, b)| {
            let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
            let (kind, v) = best.unwrap_or((0, &f32::NAN));
            (sigmoid(*v), kind, edges(b))
        })
        .collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all.truncate(20);
    Some(all)
}

/// Whether two answers show the same: whatever either is surest of has its twin in the other.
pub(crate) fn same(a: &[Tensor], b: &[Tensor]) -> bool {
    let (Some(a), Some(b)) = (surest(a), surest(b)) else {
        return false;
    };
    let twin = |x: &Best, y: &Best| {
        (x.0 - y.0).abs() < 0.05 && (x.0 < 0.4 || x.1 == y.1) && overlap(&x.2, &y.2) > 0.8
    };
    // the last few may have been cut off in the other
    let within = |a: &[Best], b: &[Best]| a.iter().take(10).all(|x| b.iter().any(|y| twin(x, y)));
    a.len() == b.len() && within(&a, &b) && within(&b, &a)
}

pub struct Objects(pub(crate) Net);

impl Objects {
    pub fn open(path: &Path) -> Result<Objects> {
        Net::open(path, &["logits", "pred_boxes"], crate::gpu::PICTURE, same).map(Objects)
    }

    /// The most certain first. Two names for one place become one thing with `also`.
    pub fn find(&self, img: &Rgb, threshold: f32) -> Result<Vec<Thing>> {
        let side = SIDE as i64;
        let pixels = resize::linear_planes(img, SIDE, SIDE, IMAGENET_MEAN, IMAGENET_STD);
        let pixels = Tensor::new(&[1, 3, side, side], pixels).map_err(said)?;
        let out = self.0.run(vec![("pixel_values", pixels)])?;
        let (logits, boxes) = (
            out[0].data::<f32>().map_err(said)?,
            out[1].data::<f32>().map_err(said)?,
        );
        let mut things = Vec::new();
        for (row, b) in logits.chunks_exact(KINDS.len()).zip(boxes.chunks_exact(4)) {
            for (&v, name) in row.iter().zip(KINDS) {
                let score = sigmoid(v);
                if score > threshold && !name.is_empty() {
                    things.push(Thing {
                        label: name.to_string(),
                        confidence: round(score as f64, 3),
                        bounds: edges(b),
                        also: Vec::new(),
                    });
                }
            }
        }
        things.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        let mut kept: Vec<Thing> = Vec::new();
        for t in things {
            let same = |k: &&mut Thing| k.label != t.label && overlap(&k.bounds, &t.bounds) > 0.85;
            match kept.iter_mut().find(same) {
                Some(k) => k.also.push(t.label),
                None => kept.push(t),
            }
        }
        Ok(kept)
    }
}
