// SPDX-License-Identifier: AGPL-3.0-only
//! Pictures into words with SmolVLM-256M-Instruct on ONNX Runtime: what transformers' Idefics3
//! processor and greedy generation do with one picture and one question.

use std::path::Path;

use brahma_engine::image::{resize, Filter, Rgb};
use brahma_engine::tokenizer::Tokenizer;
use brahma_onnx::{Options, Session, Tensor, Type};
use half::f16;
use serde::Deserialize;

use crate::extract::{Caption, Captioned, Want};
use crate::Error;

type Result<T> = std::result::Result<T, String>;

/// The model's name as the chat shows it.
pub const NAME: &str = "SmolVLM-256M";
/// Side of the squares the model looks at.
const TILE: usize = 512;
/// Tokens that stand for one square.
const TILE_TOKENS: usize = 64;

struct Question {
    ask: &'static str,
    /// The picture is first scaled until its longest side is this.
    side: usize,
    max_tokens: usize,
}

const DESCRIBE: Question = Question {
    ask: "Describe this image in detail.",
    side: 1024, // half the time of the model's own 2048
    max_tokens: 160,
};
const READ: Question = Question {
    ask: "Write out any text visible in this image, exactly as written. \
          If there is no text, reply: none.",
    side: 2048,
    max_tokens: 256,
};

/// The parts of generation_config.json that are used.
#[derive(Deserialize)]
struct Config {
    eos_token_id: u32,
}

pub struct SmolVlm {
    vision: Session,
    embed: Session,
    decoder: Session,
    /// The cache inputs (past_key_values.0.key, ...) and the outputs with their next values.
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// The cache before the first token.
    empty: Tensor,
    tokenizer: Tokenizer,
    image_token: u32,
    end: u32,
}

/// The picture as the model takes it: rows and columns of squares, each TILE wide and high, and
/// last the whole picture squeezed into one.
fn tiles(img: &Rgb, side: usize) -> (usize, usize, Vec<Rgb>) {
    let whole = |i: &Rgb| [0.0, 0.0, i.width as f32, i.height as f32];
    let scale = |i: &Rgb, w: usize, h: usize| resize(i, w, h, Filter::Lanczos, whole(i));
    // The size with this longest side and the same shape, the other side a multiple of `n`
    let fit = |i: &Rgb, side: usize, n: usize| {
        let ratio = i.width as f64 / i.height as f64;
        let up = |v: f64| (v as usize).max(1).next_multiple_of(n);
        if ratio >= 1.0 {
            (side, up(side as f64 / ratio))
        } else {
            (up(side as f64 * ratio), side)
        }
    };
    let (w, h) = fit(img, side, 2);
    let img = scale(img, w, h);
    let (w, h) = fit(&img, side.next_multiple_of(TILE), TILE);
    let img = scale(&img, w, h);
    let (rows, cols) = (h / TILE, w / TILE);
    let mut out = Vec::with_capacity(rows * cols + 1);
    for row in 0..rows {
        for col in 0..cols {
            let rgb = (row * TILE..(row + 1) * TILE)
                .flat_map(|y| {
                    let at = 3 * (y * w + col * TILE);
                    &img.rgb[at..at + 3 * TILE]
                })
                .copied()
                .collect();
            out.push(Rgb {
                width: TILE,
                height: TILE,
                rgb,
            });
        }
    }
    out.push(scale(&img, TILE, TILE));
    (rows, cols, out)
}

fn prompt(rows: usize, cols: usize, ask: &str) -> String {
    let tile = "<image>".repeat(TILE_TOKENS);
    let mut p = String::from("<|im_start|>User:");
    for row in 1..=rows {
        for col in 1..=cols {
            p += &format!("<fake_token_around_image><row_{row}_col_{col}>{tile}");
        }
        p += "\n";
    }
    p += &format!("\n<fake_token_around_image><global-img>{tile}<fake_token_around_image>");
    p + ask + "<end_of_utterance>\nAssistant:"
}

/// The most probable token after the last one.
fn next(logits: &Tensor) -> Result<u32> {
    let vocab = usize::try_from(logits.shape().last().copied().unwrap_or(0)).unwrap_or(0);
    let all = logits.data::<f32>()?;
    let last = &all[all.len().saturating_sub(vocab)..];
    let mut best = None;
    for (i, &v) in last.iter().enumerate() {
        if best.map_or(true, |(_, b)| v > b) {
            best = Some((i as u32, v));
        }
    }
    best.map(|(i, _)| i)
        .ok_or_else(|| "the photo model gave no result".into())
}

/// Opens the photo model in `dir`: vision_encoder, embed_tokens and decoder_model_merged in its
/// onnx folder (their fp16 forms), with generation_config.json and the tokenizer's files beside
/// it. `threads` of 0 uses the machine's cores.
pub fn open(dir: &Path, threads: usize) -> Result<SmolVlm> {
    let file = |name: &str| dir.join("onnx").join(format!("{name}_fp16.onnx"));
    let session = |name: &str| Session::open(&file(name), &Options { threads });
    let decoder = session("decoder_model_merged")?;
    let mut inputs = Vec::new();
    let mut first = None;
    for port in decoder.inputs() {
        if port.name.starts_with("past_key_values.") {
            first.get_or_insert(port);
            inputs.push(port.name.clone());
        }
    }
    let first = first.ok_or("the photo model's decoder has no cache")?;
    let &[_, heads, _, width] = first.shape.as_slice() else {
        return Err("the photo model's cache has an unknown shape".into());
    };
    let shape = [1, heads, 0, width];
    let empty = match first.ty {
        Type::F16 => Tensor::new::<f16>(&shape, Vec::new())?,
        _ => Tensor::new::<f32>(&shape, Vec::new())?,
    };
    let path = dir.join("generation_config.json");
    let config: Config = std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let tokenizer = Tokenizer::from_dir(dir).map_err(|e| e.to_string())?;
    Ok(SmolVlm {
        // ONNX Runtime 1.23, the last one for Intel Macs, can't open this model with that optimizer
        // on. Newer versions can, and there the words stay the ones transformers gives.
        vision: session("vision_encoder").or_else(|_| {
            let file = file("vision_encoder");
            Session::open_without(&file, &Options { threads }, c"SimplifiedLayerNormFusion")
        })?,
        embed: session("embed_tokens")?,
        outputs: inputs
            .iter()
            .map(|n| n.replace("past_key_values", "present"))
            .collect(),
        inputs,
        empty,
        image_token: tokenizer
            .token_id("<image>")
            .ok_or("the photo model's tokenizer has no picture token")?,
        end: config.eos_token_id,
        tokenizer,
        decoder,
    })
}

impl SmolVlm {
    /// The model's reading of one square: TILE_TOKENS embeddings.
    fn look(&self, tile: &Rgb) -> Result<Vec<f32>> {
        let mut pixels = Vec::with_capacity(tile.rgb.len());
        for c in 0..3 {
            let channel = tile.rgb.iter().skip(c).step_by(3);
            pixels.extend(channel.map(|&v| f32::from(v) / 127.5 - 1.0));
        }
        let side = TILE as i64;
        let pixels = Tensor::new(&[1, 1, 3, side, side], pixels)?;
        let mask = Tensor::new(&[1, 1, side, side], vec![true; TILE * TILE])?;
        let inputs = [("pixel_values", &pixels), ("pixel_attention_mask", &mask)];
        let out = self.vision.run(&inputs, &["image_features"])?;
        Ok(out[0].data::<f32>()?.to_vec())
    }

    fn embeddings(&self, ids: &[u32]) -> Result<Tensor> {
        let ids: Vec<i64> = ids.iter().map(|&i| i64::from(i)).collect();
        let ids = Tensor::new(&[1, ids.len() as i64], ids)?;
        let mut out = self.embed.run(&[("input_ids", &ids)], &["inputs_embeds"])?;
        Ok(out.remove(0))
    }

    /// The prompt's embeddings, with the picture's in the places kept for them.
    fn begin(&self, ids: &[u32], seen: &[f32]) -> Result<Tensor> {
        let words = self.embeddings(ids)?;
        let shape = words.shape().to_vec();
        let mut all = words.data::<f32>()?.to_vec();
        let width = all.len() / ids.len().max(1);
        let places = ids.iter().filter(|&&i| i == self.image_token).count();
        if width == 0 || places * width != seen.len() {
            return Err("the photo model's parts do not fit together".into());
        }
        let kept = ids.iter().zip(all.chunks_exact_mut(width));
        let kept = kept.filter(|(id, _)| **id == self.image_token);
        for ((_, row), seen) in kept.zip(seen.chunks_exact(width)) {
            row.copy_from_slice(seen);
        }
        Ok(Tensor::new(&shape, all)?)
    }

    fn ask(&self, img: &Rgb, q: &Question) -> Result<String> {
        let (rows, cols, tiles) = tiles(img, q.side);
        let mut seen = Vec::new();
        for tile in &tiles {
            seen.extend(self.look(tile)?);
        }
        let ids = self.tokenizer.encode(&prompt(rows, cols, q.ask), false);
        let mut embeds = self.begin(&ids, &seen)?;
        let mut cache: Vec<Tensor> = Vec::new();
        let mut past = 0;
        let mut words = Vec::new();
        let mut outputs = vec!["logits"];
        outputs.extend(self.outputs.iter().map(String::as_str));
        loop {
            let len = embeds.shape()[1];
            let total = past + len;
            let mask = Tensor::new(&[1, total], vec![1i64; total as usize])?;
            let positions = Tensor::new(&[1, len], (past..total).collect())?;
            let mut inputs = vec![
                ("inputs_embeds", &embeds),
                ("attention_mask", &mask),
                ("position_ids", &positions),
            ];
            for (i, name) in self.inputs.iter().enumerate() {
                inputs.push((name, cache.get(i).unwrap_or(&self.empty)));
            }
            let mut out = self.decoder.run(&inputs, &outputs)?;
            let token = next(&out[0])?;
            if token == self.end {
                break;
            }
            words.push(token);
            if words.len() >= q.max_tokens {
                break;
            }
            cache = out.split_off(1);
            past = total;
            embeds = self.embeddings(&[token])?;
        }
        Ok(self.tokenizer.decode(&words, true).trim().to_string())
    }
}

impl Caption for SmolVlm {
    fn caption(&self, image: &Rgb, want: Want) -> crate::Result<Captioned> {
        let ask = |on: bool, q| match on {
            true => self.ask(image, q).map_err(Error::Unreadable),
            false => Ok(String::new()),
        };
        Ok(Captioned {
            model: NAME.into(),
            description: ask(want != Want::Text, &DESCRIBE)?,
            text: ask(want != Want::Description, &READ)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(width: usize, height: usize) -> Rgb {
        Rgb::new(width, height, vec![0; 3 * width * height]).unwrap()
    }

    /// Rows and columns from transformers 5.23's Idefics3ImageProcessorPil.
    #[test]
    fn a_picture_splits_as_transformers_splits_it() {
        for (w, h, side, grid) in [
            (960, 686, 1024, (2, 2)),
            (960, 686, 2048, (3, 4)),
            (400, 700, 2048, (4, 3)),
            (1024, 3, 1024, (1, 2)),
            (3, 1024, 2048, (4, 1)),
            (777, 776, 2048, (4, 4)),
            (1000, 513, 1024, (2, 2)),
        ] {
            let (rows, cols, all) = tiles(&blank(w, h), side);
            assert_eq!((rows, cols), grid, "{w}x{h}");
            assert_eq!(all.len(), rows * cols + 1);
            assert!(all.iter().all(|t| t.rgb.len() == 3 * TILE * TILE));
        }
    }

    #[test]
    fn the_prompt_is_the_models_own() {
        let short = prompt(1, 2, "Why?").replace(&"<image>".repeat(TILE_TOKENS), "#");
        assert_eq!(
            short,
            "<|im_start|>User:<fake_token_around_image><row_1_col_1>#\
             <fake_token_around_image><row_1_col_2>#\n\n<fake_token_around_image><global-img>#\
             <fake_token_around_image>Why?<end_of_utterance>\nAssistant:"
        );
    }

    /// Runs with BRAHMA_SMOLVLM_DIR naming a folder that holds the model (and BRAHMA_ONNXRUNTIME
    /// the library): a drawn house gets the words transformers gives it.
    #[test]
    fn the_real_model_agrees_with_transformers() {
        let Some(dir) = std::env::var_os("BRAHMA_SMOLVLM_DIR") else {
            eprintln!("skipped: BRAHMA_SMOLVLM_DIR is not set");
            return;
        };
        let house = include_bytes!("../testdata/caption/house.png");
        let (img, _) = crate::image::decode(house, 1 << 20).unwrap();
        let got = open(dir.as_ref(), 0).unwrap().caption(&img, Want::Both);
        let got = got.unwrap();
        assert_eq!(
            got.text,
            "On the blue background of the image there is a house and the sun."
        );
        let start = "The image depicts a simple geometric arrangement of a house and the sun. The \
                     house is positioned on the left side of the image, while the sun";
        assert!(got.description.starts_with(start), "{}", got.description);
    }
}
