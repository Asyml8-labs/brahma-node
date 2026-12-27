// SPDX-License-Identifier: AGPL-3.0-only
//! FLUX.1 [schnell], 4-bit: a 12B transformer over the prompt's tokens and the picture's 2x2 patches
//! together, distilled to run in four steps.
use std::path::Path;

use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::graph::{Profile, Tensors};
use brahma_ggml_sys::{ggml_type, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K};

use crate::clip::ClipText;
use crate::nn::{sinusoid, Build};
use crate::rng::Rng;
use crate::t5::T5;
use crate::vae::Vae;
use crate::weights::{load, save, usual, Entry, Files, Put};
use crate::{err, from_pixels, to_pixels, Image, ImageJob, Result, Run};

const HEADS: i64 = 24;
/// schnell was trained with 256 T5 tokens
const T5_TOKENS: usize = 256;
const LATENT: usize = 16;

/// The files `convert` writes, which are all a node keeps.
pub const FILES: [&str; 9] = [
    "flow.safetensors",
    "t5.safetensors",
    "clip/model.safetensors",
    "ae.safetensors",
    "t5_config.json",
    "clip/config.json",
    "clip/vocab.json",
    "clip/merges.txt",
    "t5_tokenizer.json",
];

/// 4 bits for every matrix that Q4_K's blocks of 256 fit and that is wide enough to be worth it;
/// the rest is small and stays exact.
fn four_bit(e: &Entry) -> ggml_type {
    let wide = e.shape.len() == 2 && e.shape[1] % 512 == 0;
    if wide {
        GGML_TYPE_Q4_K
    } else {
        GGML_TYPE_F32
    }
}

/// ae.safetensors uses the original names; `Vae` reads diffusers'.
fn vae_name(name: &str) -> String {
    let mut s = name
        .replace("mid.block_1", "mid_block.resnets.0")
        .replace("mid.block_2", "mid_block.resnets.1")
        .replace("mid.attn_1.norm", "mid_block.attentions.0.group_norm")
        .replace("mid.attn_1.proj_out", "mid_block.attentions.0.to_out.0")
        .replace("mid.attn_1.", "mid_block.attentions.0.to_")
        .replace("nin_shortcut", "conv_shortcut")
        .replace("norm_out", "conv_norm_out")
        .replace(".downsample.", ".downsamplers.0.")
        .replace(".upsample.", ".upsamplers.0.")
        .replace("encoder.down.", "encoder.down_blocks.");
    for i in 0..4 {
        // counted from the picture there, from the latents here
        s = s.replace(
            &format!("decoder.up.{i}."),
            &format!("decoder.up_blocks.{}.", 3 - i),
        );
    }
    for i in 0..3 {
        s = s.replace(&format!(".block.{i}."), &format!(".resnets.{i}."));
    }
    s
}

/// Once, after the download in `src`: the files `Flux` loads, in `out`.
pub fn convert(src: &Path, out: &Path, threads: usize, log: &dyn Fn(&str)) -> Result<()> {
    std::fs::create_dir_all(out.join("clip"))?;
    let q4 = |name: &str, e: &Entry| Some(Put::new(name, four_bit(e)));
    log("  flow transformer to 4 bits");
    let flow = Files::open(&[src.join("flux1-schnell.safetensors")])?;
    save(&flow, &out.join("flow.safetensors"), threads, q4)?;
    log("  T5 text encoder to 4 bits");
    let t5 = Files::open_dir(&src.join("text_encoder_2"))?;
    save(&t5, &out.join("t5.safetensors"), threads, q4)?;
    let clip = Files::open_dir(&src.join("text_encoder"))?;
    save(
        &clip,
        &out.join("clip/model.safetensors"),
        threads,
        |name, e| Some(Put::new(name, usual(e, GGML_TYPE_F16, GGML_TYPE_F16))),
    )?;
    let ae = Files::open(&[src.join("ae.safetensors")])?;
    save(&ae, &out.join("ae.safetensors"), threads, |name, e| {
        let mut p = Put::new(&vae_name(name), GGML_TYPE_F32);
        if name.contains("attn_1") && e.shape.len() == 4 {
            p.shape = Some(e.shape[..2].to_vec()); // a 1x1 convolution is a matrix
        }
        Some(p)
    })?;
    for (from, to) in [
        ("text_encoder_2/config.json", "t5_config.json"),
        ("text_encoder/config.json", "clip/config.json"),
        ("tokenizer/vocab.json", "clip/vocab.json"),
        ("tokenizer/merges.txt", "clip/merges.txt"),
        ("tokenizer_2/tokenizer.json", "t5_tokenizer.json"),
    ] {
        std::fs::copy(src.join(from), out.join(to))?;
    }
    Ok(())
}

pub struct Flux {
    t5: T5,
    clip: ClipText,
    flow: Flow,
    vae: Vae,
}

/// The transformer.
pub struct Flow {
    w: Tensors,
}

/// What the time step and prompt do to one block: scale, shift and gate, [features] each.
struct Mods(Vec<T>);

impl Mods {
    fn new(b: &Build, name: &str, vec: T, n: i64) -> Mods {
        let y = b.linear(name, vec);
        let d = y.dim(0) / n;
        Mods((0..n).map(|i| b.slice(y, 0, i * d, d)).collect())
    }

    /// The normalized x, shifted and scaled by the triple starting at `i`.
    fn apply(&self, b: &Build, i: usize, x: T) -> T {
        let x = b.norm(x, 1e-6);
        b.add(b.add(x, b.mul(x, self.0[i + 1])), self.0[i])
    }

    fn gate(&self, b: &Build, i: usize, x: T) -> T {
        b.mul(x, self.0[i + 2])
    }
}

/// Where each token sits: the prompt's all at the corner, the picture's by row and column.
struct Places {
    row: T,
    col: T,
}

/// One stream's queries, keys and values [d, heads, tokens] from `y` [3·features.., tokens].
fn qkv(b: &Build, norm: &str, y: T) -> [T; 3] {
    let y = b.reshape(y, [128, y.dim(0) / 128, y.dim(1), 1]);
    let part = |i| b.slice(y, 1, i * HEADS, HEADS);
    let scaled = |x, k: &str| {
        b.mul(
            b.rms_norm(x, 1e-6),
            b.weight(&format!("{norm}.{k}_norm.scale")),
        )
    };
    [scaled(part(0), "query"), scaled(part(1), "key"), part(2)]
}

fn attend(b: &Build, [q, k, v]: [T; 3], at: &Places) -> T {
    // 16 of a head's 128 numbers would turn with a third axis, which is always 0 here
    let turn = |x| {
        let still = b.slice(x, 0, 0, 16);
        let row = b.rope(b.slice(x, 0, 16, 56), at.row, 1e4, false);
        let col = b.rope(b.slice(x, 0, 72, 56), at.col, 1e4, false);
        b.concat(b.concat(still, row, 0), col, 0)
    };
    let swap = |x| b.permute(x, [0, 2, 1, 3]);
    b.attention(swap(turn(q)), swap(turn(k)), swap(v), None)
}

impl Flow {
    pub fn new(w: Tensors) -> Flow {
        Flow { w }
    }

    /// The direction from noise to picture at time `t` for patches `x` [64, w·h].
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        dev: &Device,
        x: &[f32],
        [w, h]: [usize; 2],
        t: f32,
        text: &[f32],
        pooled: &[f32],
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let context = b.weight("txt_in.weight").dim(0);
        let words = text.len() as i64 / context;
        let cells = (w * h) as i64;
        let x = b.input(x, [4 * LATENT as i64, cells, 1, 1]);
        let text = b.input(text, [context, words, 1, 1]);
        let pooled = b.input(pooled, [pooled.len() as i64, 1, 1, 1]);
        let time = b.input(&sinusoid(&[t * 1000.0], 256), [256, 1, 1, 1]);
        let mut place = |f: &dyn Fn(usize) -> usize| {
            let corner = std::iter::repeat(0).take(words as usize);
            let v: Vec<i32> = corner.chain((0..w * h).map(|i| f(i) as i32)).collect();
            b.input_i32(&v)
        };
        let at = Places {
            row: place(&|i| i / w),
            col: place(&|i| i % w),
        };
        let mlp = |n: &str, x| {
            let h = b.silu(b.linear(&format!("{n}.in_layer"), x));
            b.linear(&format!("{n}.out_layer"), h)
        };
        let vec = b.silu(b.add(mlp("time_in", time), mlp("vector_in", pooled)));
        let mut img = b.linear("img_in", x);
        let mut txt = b.linear("txt_in", text);

        for i in 0.. {
            let n = format!("double_blocks.{i}");
            if !b.has(&format!("{n}.img_mod.lin.weight")) {
                break;
            }
            let sides = [("txt", txt), ("img", img)];
            let mods = sides.map(|(s, _)| Mods::new(&b, &format!("{n}.{s}_mod.lin"), vec, 6));
            let [t, m] = std::array::from_fn(|j| {
                let (s, x) = sides[j];
                let y = b.linear(&format!("{n}.{s}_attn.qkv"), mods[j].apply(&b, 0, x));
                qkv(&b, &format!("{n}.{s}_attn.norm"), y)
            });
            let y = attend(&b, std::array::from_fn(|k| b.concat(t[k], m[k], 2)), &at);
            let split = [(0, words), (words, cells)];
            [txt, img] = std::array::from_fn(|j| {
                let (s, x) = sides[j];
                let y = b.slice(y, 1, split[j].0, split[j].1);
                let y = b.linear(&format!("{n}.{s}_attn.proj"), y);
                let x = b.add(x, mods[j].gate(&b, 0, y));
                let y = b.linear(&format!("{n}.{s}_mlp.0"), mods[j].apply(&b, 3, x));
                let y = b.linear(&format!("{n}.{s}_mlp.2"), b.gelu_tanh(y));
                b.add(x, mods[j].gate(&b, 3, y))
            });
        }
        let mut x = b.concat(txt, img, 1);
        for i in 0.. {
            let n = format!("single_blocks.{i}");
            if !b.has(&format!("{n}.linear1.weight")) {
                break;
            }
            let mods = Mods::new(&b, &format!("{n}.modulation.lin"), vec, 3);
            let y = b.linear(&format!("{n}.linear1"), mods.apply(&b, 0, x));
            let f = x.dim(0);
            let a = attend(&b, qkv(&b, &format!("{n}.norm"), y), &at);
            let m = b.gelu_tanh(b.slice(y, 0, 3 * f, y.dim(0) - 3 * f));
            let y = b.linear(&format!("{n}.linear2"), b.concat(a, m, 0));
            x = b.add(x, mods.gate(&b, 0, y));
        }
        let x = b.slice(x, 1, words, cells);
        let mods = Mods::new(&b, "final_layer.adaLN_modulation.1", vec, 2);
        let x = b.linear("final_layer.linear", mods.apply(&b, 0, x));
        b.output(x);
        Ok(b.g.run(profile).map_err(err)?.remove(0))
    }
}

/// Latents [w, h, 16] as patches [16·2·2, w/2·h/2], and back with `back`.
fn patches(x: &[f32], w: usize, h: usize, back: bool) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    let mut i = 0;
    for row in 0..h / 2 {
        for col in 0..w / 2 {
            for c in 0..LATENT {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let at = (c * h + 2 * row + dy) * w + 2 * col + dx;
                    let (from, to) = if back { (i, at) } else { (at, i) };
                    out[to] = x[from];
                    i += 1;
                }
            }
        }
    }
    out
}

impl Flux {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<Flux> {
        let as_is = |name: &str, e: &Entry| Some(Put::new(name, e.ty));
        let file = |n: &str| Files::open(&[dir.join(n)]);
        let t5 = load(dev, &file("t5.safetensors")?, threads, as_is)?;
        let flow = load(dev, &file("flow.safetensors")?, threads, as_is)?;
        let clip = dir.join("clip");
        let ty = crate::clip::text_type(dev.info.api == "ggml-cpu");
        Ok(Flux {
            t5: T5::new(
                &dir.join("t5_tokenizer.json"),
                &dir.join("t5_config.json"),
                t5,
            )?,
            clip: ClipText::load(dev, &clip, &clip, &Files::open_dir(&clip)?, ty, threads)?,
            flow: Flow::new(flow),
            vae: Vae::load(dev, &file("ae.safetensors")?, 0.3611, 0.1159, threads)?,
        })
    }

    pub fn image(&self, dev: &Device, job: &ImageJob, run: &mut Run) -> Result<Image> {
        run.check()?;
        let (w, h) = (job.width / 8, job.height / 8);
        let (text, pooled) = run.time("text", |_| {
            let ids = self.t5.tokens(&job.prompt, T5_TOKENS);
            let text = self.t5.encode(dev, ids, T5_TOKENS)?;
            Ok((text, self.clip.encode(dev, &job.prompt)?.pooled))
        })?;
        let mut rng = Rng::new(job.seed);
        let (x, start) = match &job.redraw {
            None => (rng.randn(LATENT * w * h), 1.0),
            Some((img, strength)) => {
                let s = strength.clamp(0.05, 1.0);
                let (iw, ih) = (job.width, job.height);
                let z = self.vae.encode(dev, &from_pixels(img), iw, ih, &mut rng)?;
                let noise = rng.randn(z.len());
                let mix = |(z, n): (&f32, f32)| z * (1.0 - s) + s * n;
                (z.iter().zip(noise).map(mix).collect(), s)
            }
        };
        let mut x = patches(&x, w, h, false);
        let time = |i: usize| start * (1.0 - i as f32 / job.steps as f32);
        for i in 0..job.steps {
            run.check()?;
            let v = run.time("denoise", |p| {
                self.flow
                    .run(dev, &x, [w / 2, h / 2], time(i), &text, &pooled, p)
            })?;
            let step = time(i + 1) - time(i);
            for (x, v) in x.iter_mut().zip(v) {
                *x += step * v;
            }
            run.stepped(i + 1, job.steps)?;
        }
        let z = patches(&x, w, h, true);
        let px = run.time("decode", |p| {
            self.vae.decode(dev, &z, job.width, job.height, p)
        })?;
        to_pixels("the picture", &px, job.width, job.height)
    }
}
