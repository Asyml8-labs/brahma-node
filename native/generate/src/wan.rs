// SPDX-License-Identifier: AGPL-3.0-only
//! Wan2.1 1.3B: short clips from a prompt. A transformer over all frames at once, umT5 for the
//! prompt, and an autoencoder that packs four frames in one.
use std::path::Path;

use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::graph::{Profile, Tensors};
use brahma_ggml_sys::{ggml_type, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};

use crate::nn::{sinusoid, Build};
use crate::rng::Rng;
use crate::t5::T5;
use crate::weights::{load, save, usual, Files, Put};
use crate::{err, finite, read_json, to_pixels, Image, Result, Run};

const LATENT: usize = 16;
const TEXT_TOKENS: usize = 512;
const GUIDANCE: f32 = 5.0;
/// What every clip is steered away from.
const NEGATIVE: &str =
    "blurry, low quality, distorted, jpeg artifacts, static, still image, watermark, text";

/// One clip to make: width and height are multiples of 16, frames one more than a multiple of 4.
pub struct VideoJob {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub steps: usize,
    pub seed: u32,
}

pub struct Wan {
    t5: T5,
    flow: Flow,
    vae: VideoVae,
}

/// The transformer.
pub struct Flow {
    w: Tensors,
    heads: i64,
}

const EPS: f32 = 1e-6;

/// A token's place: frame, row and column.
type Places = [T; 3];

impl Flow {
    pub fn load(dev: &Device, dir: &Path, ty: ggml_type, threads: usize) -> Result<Flow> {
        let c = read_json(&dir.join("config.json"))?;
        let heads = c["num_attention_heads"].as_i64();
        let w = load(dev, &Files::open_dir(dir)?, threads, |name, e| {
            let mut p = Put::new(name, ty);
            if name == "patch_embedding.weight" {
                // steps as far as it is wide: a matrix over the patch
                p.shape = Some(vec![e.shape[0], e.shape[1..].iter().product()]);
            } else if name.ends_with("scale_shift_table") {
                p.ty = GGML_TYPE_F32;
            } else {
                p.ty = usual(e, ty, ty);
            }
            Some(p)
        })?;
        Ok(Flow {
            w,
            heads: heads.ok_or_else(|| err("Wan: no num_attention_heads"))?,
        })
    }

    fn attn(&self, b: &Build, name: &str, x: T, from: T, at: Option<&Places>) -> T {
        let split = |k: &str, x: T| {
            let y = b.linear(&format!("{name}.to_{k}"), x);
            let norm = format!("{name}.norm_{k}");
            let y = if k == "v" { y } else { b.rms(&norm, y, EPS) };
            let y = b.reshape(y, [y.dim(0) / self.heads, self.heads, y.dim(1), 1]);
            match at {
                Some(at) if k != "v" => turn(b, y, at),
                _ => y,
            }
        };
        let swap = |x| b.permute(x, [0, 2, 1, 3]);
        let (q, k, v) = (split("q", x), split("k", from), split("v", from));
        let y = b.attention(swap(q), swap(k), swap(v), None);
        b.linear(&format!("{name}.to_out.0"), y)
    }

    /// The direction from noise to clip at step `t` (0 to 1000) for latents `x` [w, h, frames, 16].
    pub fn run(
        &self,
        dev: &Device,
        x: &[f32],
        size: [usize; 3],
        t: f32,
        text: &[f32],
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let [w, h, frames] = size;
        let (pw, ph) = (w / 2, h / 2);
        let cells = frames * ph * pw;
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let x = b.input(&patches(x, size), [4 * LATENT as i64, cells as i64, 1, 1]);
        let width = b
            .weight("condition_embedder.text_embedder.linear_1.weight")
            .dim(0);
        let text = b.input(text, [width, text.len() as i64 / width, 1, 1]);
        let time = b.input(&sinusoid(&[t], 256), [256, 1, 1, 1]);
        let mut place = |f: &dyn Fn(usize) -> usize| {
            b.input_i32(&(0..cells).map(|i| f(i) as i32).collect::<Vec<_>>())
        };
        let at = [
            place(&|i| i / (ph * pw)),
            place(&|i| i / pw % ph),
            place(&|i| i % pw),
        ];
        let c = "condition_embedder";
        let time = b.silu(b.linear(&format!("{c}.time_embedder.linear_1"), time));
        let time = b.linear(&format!("{c}.time_embedder.linear_2"), time);
        let mods = b.linear(&format!("{c}.time_proj"), b.silu(time));
        let d = time.dim(0);
        let mods = b.reshape(mods, [d, 6, 1, 1]);
        let text = b.gelu_tanh(b.linear(&format!("{c}.text_embedder.linear_1"), text));
        let text = b.linear(&format!("{c}.text_embedder.linear_2"), text);

        let mut x = b.linear("patch_embedding", x);
        for i in 0.. {
            let n = format!("blocks.{i}");
            if !b.has(&format!("{n}.scale_shift_table")) {
                break;
            }
            let table = b.reshape(b.weight(&format!("{n}.scale_shift_table")), [d, 6, 1, 1]);
            let m = b.add(mods, table);
            let m = |i| b.slice(m, 1, i, 1);
            let moved = |x, i| {
                let x = b.norm(x, EPS);
                b.add(b.add(x, b.mul(x, m(i + 1))), m(i))
            };
            let h = moved(x, 0);
            let y = self.attn(&b, &format!("{n}.attn1"), h, h, Some(&at));
            x = b.add(x, b.mul(y, m(2)));
            let h = b.layer_norm(&format!("{n}.norm2"), x, EPS);
            x = b.add(x, self.attn(&b, &format!("{n}.attn2"), h, text, None));
            let y = b.gelu_tanh(b.linear(&format!("{n}.ffn.net.0.proj"), moved(x, 3)));
            let y = b.linear(&format!("{n}.ffn.net.2"), y);
            x = b.add(x, b.mul(y, m(5)));
        }
        let table = b.reshape(b.weight("scale_shift_table"), [d, 2, 1, 1]);
        let m = b.add(table, time);
        let x = b.norm(x, EPS);
        let x = b.add(b.add(x, b.mul(x, b.slice(m, 1, 1, 1))), b.slice(m, 1, 0, 1));
        let x = b.linear("proj_out", x);
        b.output(x);
        let y = b.g.run(profile).map_err(err)?.remove(0);
        Ok(unpatch(&y, size))
    }
}

/// Queries or keys [d, heads, tokens] turned by their token's frame, row and column.
fn turn(b: &Build, x: T, at: &Places) -> T {
    let side = 2 * (x.dim(0) / 6);
    let first = x.dim(0) - 2 * side;
    let part = |i: usize, start, len| b.rope(b.slice(x, 0, start, len), at[i], 1e4, false);
    let y = b.concat(part(0, 0, first), part(1, first, side), 0);
    b.concat(y, part(2, first + side, side), 0)
}

/// Where each number of a patch is in latents [w, h, frames, 16], patch by patch and, in a patch,
/// row by row.
fn cells([w, h, frames]: [usize; 3]) -> impl Iterator<Item = [usize; 4]> {
    (0..frames).flat_map(move |t| {
        (0..h / 2).flat_map(move |y| {
            (0..w / 2).map(move |x| {
                let at = (t * h + 2 * y) * w + 2 * x;
                [at, at + 1, at + w, at + w + 1]
            })
        })
    })
}

/// Latents as patches [16·2·2, tokens], channel by channel.
fn patches(x: &[f32], size: [usize; 3]) -> Vec<f32> {
    let n = x.len() / LATENT;
    let of = |at: [usize; 4]| (0..LATENT).flat_map(move |c| at.map(|a| x[c * n + a]));
    cells(size).flat_map(of).collect()
}

/// The transformer's patches back as latents; it gives them pixel by pixel.
fn unpatch(y: &[f32], size: [usize; 3]) -> Vec<f32> {
    let n = y.len() / LATENT;
    let mut out = vec![0.0; y.len()];
    for (y, at) in y.chunks_exact(4 * LATENT).zip(cells(size)) {
        for (y, at) in y.chunks_exact(LATENT).zip(at) {
            for (c, v) in y.iter().enumerate() {
                out[c * n + at] = *v;
            }
        }
    }
    out
}

/// The decoder of Wan's autoencoder. It works through a clip one latent frame at a time; each
/// convolution over time remembers the last two frames it saw.
pub struct VideoVae {
    w: Tensors,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// A graph for one latent frame, with what its convolutions remember.
struct Chunk<'a, 'd> {
    b: Build<'a, 'd>,
    past: &'a Tensors,
}

impl Chunk<'_, '_> {
    /// Root mean square over the channels of [w, h, c, frames], then `gamma`.
    fn norm(&self, name: &str, x: T, then_silu: bool) -> T {
        let b = &self.b;
        let y = b.rms_norm(b.cont(b.permute(x, [1, 2, 0, 3])), 1e-24);
        let y = b.mul(y, b.weight(&format!("{name}.gamma")));
        let y = if then_silu { b.silu(y) } else { y };
        b.cont(b.permute(y, [2, 0, 1, 3]))
    }

    /// A convolution over three frames, this one and the two before, and `pad` pixels around. The
    /// three are laid side by side as channels, and so are the kernel's (see `VideoVae::load`).
    fn conv(&self, name: &str, x: T, pad: i32) -> T {
        let b = &self.b;
        let frames = x.dim(3);
        let past = self
            .past
            .get(name)
            .expect("a memory for every convolution over time");
        let all = b.concat(past, x, 3);
        b.keep(b.slice(all, 3, frames, 2), past);
        let tap = |i| b.slice(all, 3, i, frames);
        b.conv(
            name,
            b.concat(b.concat(tap(0), tap(1), 2), tap(2), 2),
            1,
            pad,
        )
    }

    fn resnet(&self, name: &str, x: T) -> T {
        let b = &self.b;
        let h = self.conv(
            &format!("{name}.conv1"),
            self.norm(&format!("{name}.norm1"), x, true),
            1,
        );
        let h = self.conv(
            &format!("{name}.conv2"),
            self.norm(&format!("{name}.norm2"), h, true),
            1,
        );
        let skip = format!("{name}.conv_shortcut");
        let x = if b.has(&format!("{skip}.weight")) {
            b.conv(&skip, x, 1, 0)
        } else {
            x
        };
        b.add(x, h)
    }

    fn attention(&self, name: &str, x: T) -> T {
        let b = &self.b;
        let s = x.shape();
        let h = b.flatten(self.norm(&format!("{name}.norm"), x, false));
        let y = b.linear(&format!("{name}.to_qkv"), h);
        let part = |i| {
            let y = b.cont(b.slice(y, 0, i * s[2], s[2]));
            b.reshape(y, [s[2], s[0] * s[1], 1, s[3]])
        };
        let y = b.linear(
            &format!("{name}.proj"),
            b.attention(part(0), part(1), part(2), None),
        );
        b.add(x, b.unflatten(y, s[0], s[1]))
    }
}

impl VideoVae {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<VideoVae> {
        let c = read_json(&dir.join("config.json"))?;
        let nums = |k: &str| -> Result<Vec<f32>> {
            let v = c[k].as_array().filter(|v| v.len() == LATENT);
            let v = v.ok_or_else(|| err(format!("Wan's VAE config: no {k}")))?;
            Ok(v.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
        };
        let w = load(dev, &Files::open_dir(dir)?, threads, |name, e| {
            if name.starts_with("encoder.") || name.starts_with("quant_conv.") {
                return None;
            }
            let mut p = Put::new(name, GGML_TYPE_F32);
            let s = &e.shape;
            if name.ends_with(".gamma") {
                p.shape = Some(vec![s[0]]);
            } else if name.contains(".attentions.") && s.len() == 4 {
                p.shape = Some(s[..2].to_vec());
            } else if let [out, ins, taps, h, w] = s[..] {
                p.shape = Some(vec![out, taps * ins, h, w]);
                if taps > 1 {
                    p.edit = Some(Box::new(move |x| {
                        taps_as_channels(x, [ins, taps, h * w]);
                        Ok(())
                    }));
                }
            }
            Some(p)
        })?;
        Ok(VideoVae {
            w,
            mean: nums("latents_mean")?,
            std: nums("latents_std")?,
        })
    }

    /// Empty memories for a clip of latents [w, h]: every convolution over time and its input size.
    fn memories(&self, dev: &Device, w: usize, h: usize) -> Result<Tensors> {
        let mut specs = Vec::new();
        let mut add = |name: String, scale: usize| {
            if let Some(k) = self.w.get(&format!("{name}.weight")) {
                let ne = [(w * scale) as i64, (h * scale) as i64, k.dim(2) / 3, 2];
                specs.push((name, GGML_TYPE_F32, ne));
            }
        };
        add("decoder.conv_in".into(), 1);
        add("decoder.conv_out".into(), 8);
        for i in 0..2 {
            for c in ["conv1", "conv2"] {
                add(format!("decoder.mid_block.resnets.{i}.{c}"), 1);
            }
        }
        for i in 0..4 {
            for j in 0..3 {
                for c in ["conv1", "conv2"] {
                    add(format!("decoder.up_blocks.{i}.resnets.{j}.{c}"), 1 << i);
                }
            }
            add(
                format!("decoder.up_blocks.{i}.upsamplers.0.time_conv"),
                1 << i,
            );
        }
        let t = dev.tensors(&specs).map_err(err)?;
        for (name, _, ne) in &specs {
            let n = ne.iter().product::<i64>() as usize;
            t.set(name, &vec![0; n * 4]).map_err(err)?;
        }
        Ok(t)
    }

    /// Latents [w, h, frames, 16] to the clip's frames, each [8w, 8h, 3] of values from -1 to 1.
    pub fn decode(
        &self,
        dev: &Device,
        z: &[f32],
        [w, h, frames]: [usize; 3],
        run: &mut Run,
    ) -> Result<Vec<Vec<f32>>> {
        let past = self.memories(dev, w, h)?;
        let cells = w * h;
        let mut out = Vec::new();
        for t in 0..frames {
            run.check()?;
            let frame = |c: usize| {
                let z = &z[(c * frames + t) * cells..][..cells];
                z.iter().map(move |v| v * self.std[c] + self.mean[c])
            };
            let z: Vec<f32> = (0..LATENT).flat_map(frame).collect();
            let px = run.time("decode", |p| self.chunk(dev, &past, &z, [w, h], t == 0, p))?;
            out.extend(px.chunks_exact(3 * 64 * cells).map(<[f32]>::to_vec));
        }
        Ok(out)
    }

    /// One latent frame to four frames, or to one if it is the first.
    fn chunk(
        &self,
        dev: &Device,
        past: &Tensors,
        z: &[f32],
        [w, h]: [usize; 2],
        first: bool,
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let z = b.input(z, [w as i64, h as i64, LATENT as i64, 1]);
        let c = Chunk { b, past };
        let b = &c.b;
        let mut x = b.conv("post_quant_conv", z, 1, 0);
        x = c.conv("decoder.conv_in", x, 1);
        x = c.resnet("decoder.mid_block.resnets.0", x);
        x = c.attention("decoder.mid_block.attentions.0", x);
        x = c.resnet("decoder.mid_block.resnets.1", x);
        for i in 0..4 {
            for j in 0..3 {
                x = c.resnet(&format!("decoder.up_blocks.{i}.resnets.{j}"), x);
            }
            let up = format!("decoder.up_blocks.{i}.upsamplers.0");
            if !first && b.has(&format!("{up}.time_conv.weight")) {
                // twice the channels, which are the frames between
                let y = c.conv(&format!("{up}.time_conv"), x, 0);
                x = b.reshape(y, [y.dim(0), y.dim(1), y.dim(2) / 2, y.dim(3) * 2]);
            }
            if b.has(&format!("{up}.resample.1.weight")) {
                x = b.conv(&format!("{up}.resample.1"), b.upscale_nearest(x, 2), 1, 1);
            }
        }
        x = c.conv("decoder.conv_out", c.norm("decoder.norm_out", x, true), 1);
        let mut c = c;
        c.b.output(x);
        Ok(c.b.g.run(profile).map_err(err)?.remove(0))
    }
}

/// Kernels [out, ins, taps, size] reordered to [out, taps, ins, size].
fn taps_as_channels(x: &mut [f32], [ins, taps, size]: [usize; 3]) {
    let mut one = vec![0.0; ins * taps * size];
    for k in x.chunks_exact_mut(one.len()) {
        for (i, tap) in k.chunks_exact(size).enumerate() {
            let (c, t) = (i / taps, i % taps);
            one[(t * ins + c) * size..][..size].copy_from_slice(tap);
        }
        k.copy_from_slice(&one);
    }
}

/// The multistep solver Wan is sampled with (UniPC of order 2 with the B(h) = e^h - 1 rule, in terms
/// of the predicted clip): each step first corrects the last one with what the model now says.
struct UniPc {
    sigmas: Vec<f64>,
    /// the clip as predicted at the last step and the one before
    seen: Vec<Vec<f32>>,
    last: Vec<f32>,
    order: usize,
}

impl UniPc {
    fn new(steps: usize) -> UniPc {
        const SHIFT: f64 = 3.0;
        let mut sigmas: Vec<f64> = (0..steps)
            .map(|i| {
                let s = 1.0 - i as f64 * (1.0 - 1e-3) / steps as f64;
                SHIFT * s / (1.0 + (SHIFT - 1.0) * s)
            })
            .collect();
        sigmas[0] -= 1e-6; // log(1 - sigma) must be finite
        sigmas.push(0.0);
        UniPc {
            sigmas,
            seen: Vec::new(),
            last: Vec::new(),
            order: 0,
        }
    }

    fn time(&self, i: usize) -> f32 {
        (self.sigmas[i] * 1000.0).trunc() as f32
    }

    /// Log signal to noise.
    fn lambda(&self, i: usize) -> f64 {
        (1.0 - self.sigmas[i]).ln() - self.sigmas[i].ln()
    }

    /// From step `from` to the next: x·a + m0·b + (older - m0)·c + (now - m0)·d.
    fn weights(&self, from: usize, order: usize, correct: bool) -> [f64; 4] {
        let (s0, s1) = (self.sigmas[from], self.sigmas[from + 1]);
        let alpha = 1.0 - s1;
        let h = self.lambda(from + 1) - self.lambda(from);
        let phi1 = (-h).exp_m1();
        let ratio = |k: usize| (self.lambda(from - k) - self.lambda(from)) / h;
        let (older, now) = match (order, correct) {
            (1, false) => (0.0, 0.0),
            (1, true) => (0.0, 0.5),
            (_, false) => (0.5 / ratio(1), 0.0),
            (_, true) => {
                let k1 = phi1 / -h - 1.0;
                let k2 = k1 / -h - 0.5;
                let (b1, b2) = (k1 / phi1, 2.0 * k2 / phi1);
                let r = ratio(1);
                let first = (b1 - b2) / (1.0 - r);
                (first / r, b1 - first)
            }
        };
        [
            s1 / s0,
            -alpha * phi1,
            -alpha * phi1 * older,
            -alpha * phi1 * now,
        ]
    }

    /// The latents for step `i + 1` from those of step `i` and the model's direction there.
    fn step(&mut self, i: usize, x: Vec<f32>, v: &[f32]) -> Vec<f32> {
        let s = self.sigmas[i] as f32;
        let now: Vec<f32> = x.iter().zip(v).map(|(x, v)| x - s * v).collect();
        let x = if i > 0 {
            self.mix(
                &self.last,
                Some(&now),
                self.weights(i - 1, self.order, true),
            )
        } else {
            x
        };
        self.seen.insert(0, now);
        self.seen.truncate(2);
        self.order = (self.sigmas.len() - 1 - i).min(i + 1).min(2);
        let next = self.mix(&x, None, self.weights(i, self.order, false));
        self.last = x;
        next
    }

    fn mix(&self, x: &[f32], now: Option<&Vec<f32>>, w: [f64; 4]) -> Vec<f32> {
        let [a, b, c, d] = w.map(|w| w as f32);
        let m0 = &self.seen[0];
        let older = self.seen.get(1).unwrap_or(m0);
        let now = now.unwrap_or(m0);
        (0..x.len())
            .map(|i| a * x[i] + b * m0[i] + c * (older[i] - m0[i]) + d * (now[i] - m0[i]))
            .collect()
    }
}

/// The text encoder as `convert` writes it.
pub const T5: &str = "t5.safetensors";

/// Once, after the download in `dir`: the text encoder, four times the size of the rest together, to
/// 8 bits in a file of its own. Its original files are not read again.
pub fn convert(dir: &Path, threads: usize) -> Result<()> {
    let files = Files::open_dir(&dir.join("text_encoder"))?;
    save(&files, &dir.join(T5), threads, |name, e| {
        let bias = name.contains("relative_attention_bias");
        let ty = if bias { GGML_TYPE_F32 } else { GGML_TYPE_Q8_0 };
        Some(Put::new(name, usual(e, ty, ty)))
    })
}

impl Wan {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<Wan> {
        // as fast as 32 bits on the CPU too, in half the memory
        let ty = GGML_TYPE_F16;
        let t5 = Files::open(&[dir.join(T5)])?;
        let t5 = load(dev, &t5, threads, |name, e| Some(Put::new(name, e.ty)))?;
        Ok(Wan {
            t5: T5::new(
                &dir.join("tokenizer/tokenizer.json"),
                &dir.join("text_encoder/config.json"),
                t5,
            )?,
            flow: Flow::load(dev, &dir.join("transformer"), ty, threads)?,
            vae: VideoVae::load(dev, &dir.join("vae"), threads)?,
        })
    }

    pub fn video(&self, dev: &Device, job: &VideoJob, run: &mut Run) -> Result<Vec<Image>> {
        run.check()?;
        let size = [job.width / 8, job.height / 8, (job.frames - 1) / 4 + 1];
        let (text, avoid) = run.time("text", |_| {
            let encode = |s: &str| -> Result<Vec<f32>> {
                let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
                let ids = self.t5.tokens(&s, TEXT_TOKENS);
                let n = ids.len();
                let mut x = self.t5.encode(dev, ids, 0)?;
                x.resize(x.len() / n * TEXT_TOKENS, 0.0);
                Ok(x)
            };
            Ok((encode(&job.prompt)?, encode(NEGATIVE)?))
        })?;
        let mut x = Rng::new(job.seed).randn(LATENT * size.iter().product::<usize>());
        let mut solver = UniPc::new(job.steps);
        for i in 0..job.steps {
            run.check()?;
            let t = solver.time(i);
            let mut go =
                |text: &[f32]| run.time("denoise", |p| self.flow.run(dev, &x, size, t, text, p));
            let (mut v, away) = (go(&text)?, go(&avoid)?);
            for (v, a) in v.iter_mut().zip(away) {
                *v = a + GUIDANCE * (*v - a);
            }
            x = solver.step(i, x, &v);
            finite("the clip", &x)?;
            run.stepped(i + 1, job.steps)?;
        }
        let frames = self.vae.decode(dev, &x, size, run)?;
        let image = |f: &Vec<f32>| to_pixels("the clip", f, job.width, job.height);
        frames.iter().map(image).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UniPCMultistepScheduler with Wan's settings (diffusers 0.42.1), the model a sine.
    #[test]
    fn the_solver_matches_diffusers() {
        for (steps, times, want) in [
            (1, vec![999.0], [-0.483_326_1, -1.642_520_2, 2.279_415_2]),
            (
                2,
                vec![999.0, 750.0],
                [-0.196_973_6, -1.787_989_1, 2.050_195_3],
            ),
            (
                5,
                vec![999.0, 923.0, 818.0, 667.0, 429.0],
                [-0.163_473_7, -1.879_400_5, 1.952_716_1],
            ),
            (
                20,
                vec![999.0, 982.0, 964.0],
                [-0.500_801_9, -0.697_415_5, 1.552_582_1],
            ),
        ] {
            let mut s = UniPc::new(steps);
            for (i, t) in times.iter().enumerate() {
                assert_eq!(s.time(i), *t);
            }
            let mut x = vec![0.3, -1.2, 2.0];
            for i in 0..steps {
                let v: Vec<f32> = x
                    .iter()
                    .map(|x: &f32| (x * 3.0 + i as f32 * 0.1).sin())
                    .collect();
                x = s.step(i, x, &v);
            }
            for (x, w) in x.iter().zip(want) {
                assert!((x - w).abs() < 1e-3, "{steps} steps: {x} {w}");
            }
        }
    }

    #[test]
    fn patches_come_back() {
        let size = [6, 4, 3];
        let x: Vec<f32> = (0..16 * 72).map(|i| i as f32).collect();
        let p = patches(&x, size);
        assert_eq!(p[..5], [0.0, 1.0, 6.0, 7.0, 72.0]);
        // the model answers pixel by pixel rather than channel by channel
        let y: Vec<f32> = p
            .chunks(64)
            .flat_map(|p| (0..64).map(|i| p[i % 16 * 4 + i / 16]))
            .collect();
        assert_eq!(unpatch(&y, size), x);
    }
}
