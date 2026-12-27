// SPDX-License-Identifier: AGPL-3.0-only
//! The Whisper network on ONNX Runtime: the encoder and the merged decoder of an export with a
//! key-value cache (onnx-community/whisper-base).

use std::path::Path;

use brahma_onnx::{Options, Session, Tensor};

use crate::mel::{BANDS, FRAMES};
use crate::transcribe::{Network, Result, Transcriber};

/// The model's name as the chat shows it.
pub const NAME: &str = "Whisper base";
/// The two halves of each layer's cache. The decoder's grows with each token; the encoder's is
/// the window as that layer attends to it, and stays the same.
const PARTS: [&str; 2] = ["decoder", "encoder"];

pub struct Whisper {
    encoder: Session,
    decoder: Session,
    /// Attention heads, and values of each.
    heads: i64,
    width: i64,
    /// The decoder's cache inputs (past_key_values.0.decoder.key, ...) and the outputs with their
    /// next values, those of PARTS[0] first.
    inputs: Vec<String>,
    outputs: Vec<String>,
}

/// Opens the speech model in `dir`: onnx/encoder_model.onnx and onnx/decoder_model_merged.onnx, with
/// generation_config.json and the tokenizer's files beside the onnx folder. `threads` of 0 uses the
/// machine's cores.
pub fn open(dir: &Path, threads: usize) -> Result<Transcriber<Whisper>> {
    let session = |name: &str| Session::open(&dir.join("onnx").join(name), &Options { threads });
    let (encoder, decoder) = (
        session("encoder_model.onnx")?,
        session("decoder_model_merged.onnx")?,
    );
    let shape = decoder
        .inputs()
        .iter()
        .find(|p| p.name == "past_key_values.0.decoder.key")
        .map(|p| p.shape.clone());
    let Some(&[_, heads, _, width]) = shape.as_deref() else {
        return Err("the speech model's decoder has no cache".into());
    };
    if heads < 1 || width < 1 {
        return Err("the speech model's decoder does not state its size".into());
    }
    let layers = decoder
        .inputs()
        .iter()
        .filter(|p| p.name.ends_with(".decoder.key"))
        .count();
    let names = |prefix: &str| -> Vec<String> {
        PARTS
            .iter()
            .flat_map(|part| (0..layers).map(move |l| (part, l)))
            .flat_map(|(part, l)| ["key", "value"].map(|kv| format!("{prefix}.{l}.{part}.{kv}")))
            .collect()
    };
    let network = Whisper {
        encoder,
        heads,
        width,
        inputs: names("past_key_values"),
        outputs: names("present"),
        decoder,
    };
    Transcriber::new(network, dir)
}

/// The decoder's cache, in the order of Whisper::inputs.
pub struct Cache {
    words: Vec<Tensor>,
    window: Vec<Tensor>,
}

/// `t` with row `rows[i]` of its first dimension as row `i`.
fn pick(t: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let (shape, data) = (t.shape(), t.data::<f32>()?);
    let size = data.len() / shape[0].max(1) as usize;
    let mut out = Vec::with_capacity(size * rows.len());
    for &r in rows {
        out.extend_from_slice(
            data.get(r * size..(r + 1) * size)
                .ok_or("the speech model's cache is short")?,
        );
    }
    let mut shape = shape.to_vec();
    shape[0] = rows.len() as i64;
    Ok(Tensor::new(&shape, out)?)
}

impl Whisper {
    /// One run of the decoder: the logits after each row's last token, and the `present` outputs
    /// asked for.
    fn run(
        &self,
        tokens: &Tensor,
        heard: &Tensor,
        past: &[&Tensor],
        cached: bool,
        present: &[String],
    ) -> Result<(Vec<f32>, Vec<Tensor>)> {
        let cached = Tensor::new(&[1], vec![cached])?;
        let mut inputs = vec![
            ("input_ids", tokens),
            ("encoder_hidden_states", heard),
            ("use_cache_branch", &cached),
        ];
        inputs.extend(
            self.inputs
                .iter()
                .map(String::as_str)
                .zip(past.iter().copied()),
        );
        let mut outputs = vec!["logits"];
        outputs.extend(present.iter().map(String::as_str));
        let mut out = self.decoder.run(&inputs, &outputs)?;
        let present = out.split_off(1);
        let &[rows, len, vocab] = out[0].shape() else {
            return Err("the speech model's logits have the wrong shape".into());
        };
        let (rows, len, vocab) = (rows as usize, len as usize, vocab as usize);
        let logits = out[0].data::<f32>()?;
        let mut last = Vec::with_capacity(rows * vocab);
        for row in logits.chunks_exact((len * vocab).max(1)) {
            last.extend_from_slice(&row[(len - 1) * vocab..]);
        }
        Ok((last, present))
    }
}

impl Network for Whisper {
    type Heard = Tensor;
    type Cache = Cache;

    fn encode(&self, mel: &[f32]) -> Result<Tensor> {
        let mel = Tensor::new(&[1, BANDS as i64, FRAMES as i64], mel.to_vec())?;
        self.encoder
            .run(&[("input_features", &mel)], &["last_hidden_state"])?
            .pop()
            .ok_or_else(|| "the speech model gave no result".into())
    }

    fn start(&self, tokens: &[u32], heard: &Tensor) -> Result<(Vec<f32>, Cache)> {
        let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        let ids = Tensor::new(&[1, ids.len() as i64], ids)?;
        let none = Tensor::new(&[1, self.heads, 0, self.width], Vec::<f32>::new())?;
        let past = vec![&none; self.inputs.len()];
        let (logits, mut words) = self.run(&ids, heard, &past, false, &self.outputs)?;
        let window = words.split_off(words.len() / 2);
        Ok((logits, Cache { words, window }))
    }

    fn step(
        &self,
        next: &[(usize, u32)],
        heard: &Tensor,
        mut cache: Cache,
    ) -> Result<(Vec<f32>, Cache)> {
        let rows: Vec<usize> = next.iter().map(|n| n.0).collect();
        let had = cache.words.first().map_or(0, |t| t.shape()[0]) as usize;
        if !rows.iter().copied().eq(0..had) {
            for t in &mut cache.words {
                *t = pick(t, &rows)?;
            }
        }
        if rows.len() != had {
            for t in &mut cache.window {
                *t = pick(t, &vec![0; rows.len()])?;
            }
        }
        let ids = next.iter().map(|n| i64::from(n.1)).collect();
        let ids = Tensor::new(&[rows.len() as i64, 1], ids)?;
        let past: Vec<&Tensor> = cache.words.iter().chain(&cache.window).collect();
        let grown = &self.outputs[..cache.words.len()];
        let (logits, words) = self.run(&ids, heard, &past, true, grown)?;
        cache.words = words;
        Ok((logits, cache))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_without_the_model_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        assert!(open(dir.path(), 1).is_err());
    }

    /// Runs with BRAHMA_WHISPER_DIR naming a folder that holds the model (and BRAHMA_ONNXRUNTIME
    /// the library): the synthetic voice comes out as it does from transformers.
    #[test]
    fn the_real_model_agrees_with_transformers() {
        let Some(dir) = std::env::var_os("BRAHMA_WHISPER_DIR") else {
            eprintln!("skipped: BRAHMA_WHISPER_DIR is not set");
            return;
        };
        let voice: Vec<f32> = include_bytes!("../testdata/audio/voice.flac.python.f32")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let text = open(dir.as_ref(), 2).unwrap().text(&voice).unwrap();
        assert_eq!(text, "Bye, bye.");
    }
}
