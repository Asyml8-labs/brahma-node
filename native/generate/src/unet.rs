// SPDX-License-Identifier: AGPL-3.0-only
//! SDXL's denoiser (diffusers' UNet2DConditionModel) as Segmind Vega cut it down: three sizes, and a
//! middle of one residual block. How many blocks there are at each size is read from the weights.
use std::collections::HashMap;

use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::ggml_type;
use brahma_ggml_sys::graph::{Profile, Tensors};

use crate::nn::{sinusoid, Build};
use crate::weights::{load, usual, Edit, Files, Put};
use crate::{err, Result};

const HEAD: i64 = 64;
const EPS: f32 = 1e-5;

pub struct Unet {
    w: Tensors,
}

/// What a prompt and a size tell the denoiser.
pub struct Cond<'a> {
    /// [2048, tokens]
    pub text: &'a [f32],
    pub pooled: &'a [f32],
    /// original height and width, crop top and left, target height and width
    pub sizes: [f32; 6],
}

fn resnet(b: &Build, name: &str, x: T, time: T) -> T {
    let h = b.silu(b.gnorm(&format!("{name}.norm1"), x, EPS));
    let h = b.conv(&format!("{name}.conv1"), h, 1, 1);
    let t = b.linear(&format!("{name}.time_emb_proj"), time);
    let h = b.add(h, b.reshape(t, [1, 1, t.dim(0), 1]));
    let h = b.silu(b.gnorm(&format!("{name}.norm2"), h, EPS));
    let h = b.conv(&format!("{name}.conv2"), h, 1, 1);
    let skip = format!("{name}.conv_shortcut");
    let x = if b.has(&format!("{skip}.weight")) {
        b.conv(&skip, x, 1, 0)
    } else {
        x
    };
    b.add(x, h)
}

fn attn(b: &Build, name: &str, x: T, from: T) -> T {
    let heads = x.dim(0) / HEAD;
    let q = b.heads(b.linear(&format!("{name}.to_q"), x), heads);
    let k = b.heads(b.linear(&format!("{name}.to_k"), from), heads);
    let v = b.heads(b.linear(&format!("{name}.to_v"), from), heads);
    b.linear(&format!("{name}.to_out.0"), b.attention(q, k, v, None))
}

/// Attention among the picture's cells and from them to the prompt, a few blocks deep.
fn transformer(b: &Build, name: &str, x: T, text: T) -> T {
    let s = x.shape();
    let h = b.flatten(b.gnorm(&format!("{name}.norm"), x, 1e-6));
    let mut h = b.linear(&format!("{name}.proj_in"), h);
    for k in 0.. {
        let t = format!("{name}.transformer_blocks.{k}");
        if !b.has(&format!("{t}.norm1.weight")) {
            break;
        }
        let n = b.layer_norm(&format!("{t}.norm1"), h, 1e-5);
        h = b.add(h, attn(b, &format!("{t}.attn1"), n, n));
        let n = b.layer_norm(&format!("{t}.norm2"), h, 1e-5);
        h = b.add(h, attn(b, &format!("{t}.attn2"), n, text));
        let n = b.layer_norm(&format!("{t}.norm3"), h, 1e-5);
        let ff = b.linear(&format!("{t}.ff.net.0.proj"), n);
        let half = ff.dim(0) / 2;
        let gate = b.gelu(b.slice(ff, 0, half, half));
        let ff = b.mul(gate, b.slice(ff, 0, 0, half));
        h = b.add(h, b.linear(&format!("{t}.ff.net.2"), ff));
    }
    let h = b.linear(&format!("{name}.proj_out"), h);
    b.add(x, b.unflatten(h, s[0], s[1]))
}

/// The residual blocks of one size, with attention where this model has it. `skips` collects their
/// results on the way down and gives them back on the way up.
fn stage(b: &Build, name: &str, mut x: T, time: T, text: T, skips: &mut Vec<T>, up: bool) -> T {
    for j in 0.. {
        let r = format!("{name}.resnets.{j}");
        if !b.has(&format!("{r}.conv1.weight")) {
            break;
        }
        if up {
            x = b.concat(x, skips.pop().expect("a skip for every block up"), 2);
        }
        x = resnet(b, &r, x, time);
        let a = format!("{name}.attentions.{j}");
        if b.has(&format!("{a}.proj_in.weight")) {
            x = transformer(b, &a, x, text);
        }
        if !up {
            skips.push(x);
        }
    }
    x
}

impl Unet {
    /// Loads the denoiser with a LoRA (kohya's names) fused into its weights at full strength.
    pub fn load(
        dev: &Device,
        files: &Files,
        lora: Option<&Files>,
        ty: ggml_type,
        threads: usize,
    ) -> Result<Unet> {
        // a LoRA names a weight with every dot an underscore
        let mut deltas: HashMap<String, String> = HashMap::new();
        if let Some(l) = lora {
            for n in l.entries.keys() {
                if let Some(base) = n.strip_suffix(".lora_down.weight") {
                    let base = base.to_string();
                    let key = base.trim_start_matches("lora_unet_").to_string();
                    deltas.insert(key, base);
                }
            }
        }
        let total = deltas.len();
        let used = std::cell::Cell::new(0);
        let w = load(dev, files, threads, |name, e| {
            let mut p = Put::new(name, usual(e, ty, ty));
            let key = name.trim_end_matches(".weight").replace('.', "_");
            if let (Some(l), true) = (lora, name.ends_with(".weight")) {
                if let Some(base) = deltas.get(&key) {
                    used.set(used.get() + 1);
                    p.edit = Some(fuse(l, base));
                }
            }
            Some(p)
        })?;
        if used.get() != total {
            return Err(err(format!(
                "the LoRA fits {} of the {total} weights it changes",
                used.get()
            )));
        }
        Ok(Unet { w })
    }

    /// The noise in latents [w, h, 4] at step `t`.
    pub fn run(
        &self,
        dev: &Device,
        x: &[f32],
        size: [usize; 2],
        t: f32,
        cond: &Cond,
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let x = b.input(x, [size[0] as i64, size[1] as i64, 4, 1]);
        let text = b.input(cond.text, [2048, (cond.text.len() / 2048) as i64, 1, 1]);
        let first = b.weight("time_embedding.linear_1.weight").dim(0) as usize;
        let time = b.input(&sinusoid(&[t], first), [first as i64, 1, 1, 1]);
        let mut add = cond.pooled.to_vec();
        add.extend(sinusoid(&cond.sizes, 256));
        let add = b.input(&add, [add.len() as i64, 1, 1, 1]);
        let mlp = |n: &str, x| {
            let h = b.silu(b.linear(&format!("{n}.linear_1"), x));
            b.linear(&format!("{n}.linear_2"), h)
        };
        let time = b.silu(b.add(mlp("time_embedding", time), mlp("add_embedding", add)));

        let mut x = b.conv("conv_in", x, 1, 1);
        let mut skips = vec![x];
        for i in 0..3 {
            let d = format!("down_blocks.{i}");
            x = stage(&b, &d, x, time, text, &mut skips, false);
            let down = format!("{d}.downsamplers.0.conv");
            if b.has(&format!("{down}.weight")) {
                x = b.conv(&down, x, 2, 1);
                skips.push(x);
            }
        }
        x = resnet(&b, "mid_block.resnets.0", x, time);
        for i in 0..3 {
            let u = format!("up_blocks.{i}");
            x = stage(&b, &u, x, time, text, &mut skips, true);
            let up = format!("{u}.upsamplers.0.conv");
            if b.has(&format!("{up}.weight")) {
                x = b.conv(&up, b.upscale_nearest(x, 2), 1, 1);
            }
        }
        x = b.silu(b.gnorm("conv_norm_out", x, EPS));
        x = b.conv("conv_out", x, 1, 1);
        b.output(x);
        Ok(b.g.run(profile).map_err(err)?.remove(0))
    }
}

/// weight += up · down · alpha / rank
fn fuse<'a>(l: &'a Files, base: &str) -> Edit<'a> {
    let base = base.to_string();
    Box::new(move |w: &mut Vec<f32>| {
        let down = l.f32(&format!("{base}.lora_down.weight"))?;
        let up = l.f32(&format!("{base}.lora_up.weight"))?;
        let alpha = l.f32(&format!("{base}.alpha"))?[0];
        let rank = l.entry(&format!("{base}.lora_down.weight"))?.shape[0];
        let (rows, cols) = (up.len() / rank, down.len() / rank);
        if rows * cols != w.len() {
            return Err(err("the LoRA doesn't fit"));
        }
        let s = alpha / rank as f32;
        for (row, u) in w.chunks_exact_mut(cols).zip(up.chunks_exact(rank)) {
            for (u, d) in u.iter().zip(down.chunks_exact(cols)) {
                add_scaled(row, u * s, d);
            }
        }
        Ok(())
    })
}

/// y += a · x
fn add_scaled(y: &mut [f32], a: f32, x: &[f32]) {
    #[inline(always)]
    fn go(y: &mut [f32], a: f32, x: &[f32]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y += a * x;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(y: &mut [f32], a: f32, x: &[f32]) {
            go(y, a, x)
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: just checked
            return unsafe { wide(y, a, x) };
        }
    }
    go(y, a, x)
}
