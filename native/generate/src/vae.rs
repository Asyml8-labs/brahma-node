// SPDX-License-Identifier: AGPL-3.0-only
//! The picture autoencoder (diffusers' AutoencoderKL) of Vega and FLUX: pictures to latents, eight
//! times smaller each way, and back.
use brahma_ggml_sys::backend::{Device, T};
use brahma_ggml_sys::graph::{Profile, Tensors};
use brahma_ggml_sys::GGML_TYPE_F32;

use crate::nn::Build;
use crate::rng::Rng;
use crate::weights::{load, Files, Put};
use crate::{err, Result};

pub struct Vae {
    w: Tensors,
    channels: usize,
    scale: f32,
    shift: f32,
}

const EPS: f32 = 1e-6;

/// Two convolutions with a skip around them.
fn resnet(b: &Build, name: &str, x: T) -> T {
    let h = b.silu(b.gnorm(&format!("{name}.norm1"), x, EPS));
    let h = b.conv(&format!("{name}.conv1"), h, 1, 1);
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

fn mid(b: &Build, name: &str, x: T) -> T {
    let x = resnet(b, &format!("{name}.resnets.0"), x);
    let a = format!("{name}.attentions.0");
    let s = x.shape();
    let h = b.flatten(b.gnorm(&format!("{a}.group_norm"), x, EPS));
    let p = |k: &str| b.heads(b.linear(&format!("{a}.{k}"), h), 1);
    let h = b.attention(p("to_q"), p("to_k"), p("to_v"), None);
    let h = b.unflatten(b.linear(&format!("{a}.to_out.0"), h), s[0], s[1]);
    resnet(b, &format!("{name}.resnets.1"), b.add(x, h))
}

impl Vae {
    /// In FP32 on every device: SDXL's decoder overflows FP16.
    pub fn load(
        dev: &Device,
        files: &Files,
        scale: f32,
        shift: f32,
        threads: usize,
    ) -> Result<Vae> {
        let channels = files.entry("decoder.conv_in.weight")?.shape[1];
        let w = load(dev, files, threads, |name, _| {
            Some(Put::new(name, GGML_TYPE_F32))
        })?;
        Ok(Vae {
            w,
            channels,
            scale,
            shift,
        })
    }

    /// Latents [w/8, h/8, channels] to a picture [w, h, 3] of values from -1 to 1.
    pub fn decode(
        &self,
        dev: &Device,
        z: &[f32],
        width: usize,
        height: usize,
        profile: Option<&mut Profile>,
    ) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let shape = [
            (width / 8) as i64,
            (height / 8) as i64,
            self.channels as i64,
            1,
        ];
        let z = b.input(z, shape);
        let mut x = b.affine(z, 1.0 / self.scale, self.shift);
        if b.has("post_quant_conv.weight") {
            x = b.conv("post_quant_conv", x, 1, 0);
        }
        x = b.conv("decoder.conv_in", x, 1, 1);
        x = mid(&b, "decoder.mid_block", x);
        for i in 0..4 {
            for j in 0..3 {
                x = resnet(&b, &format!("decoder.up_blocks.{i}.resnets.{j}"), x);
            }
            let up = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
            if b.has(&format!("{up}.weight")) {
                x = b.conv(&up, b.upscale_nearest(x, 2), 1, 1);
            }
        }
        x = b.silu(b.gnorm("decoder.conv_norm_out", x, EPS));
        x = b.conv("decoder.conv_out", x, 1, 1);
        b.output(x);
        Ok(b.g.run(profile).map_err(err)?.remove(0))
    }

    /// A picture [w, h, 3] of values from -1 to 1 to latents, drawn from the distribution the
    /// encoder gives.
    pub fn encode(
        &self,
        dev: &Device,
        x: &[f32],
        width: usize,
        height: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f32>> {
        let mut b = Build {
            g: dev.net().map_err(err)?,
            w: &self.w,
        };
        let x = b.input(x, [width as i64, height as i64, 3, 1]);
        let mut x = b.conv("encoder.conv_in", x, 1, 1);
        for i in 0..4 {
            for j in 0..2 {
                x = resnet(&b, &format!("encoder.down_blocks.{i}.resnets.{j}"), x);
            }
            let down = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
            if b.has(&format!("{down}.weight")) {
                // one row and column of zeros after the end, none before
                x = b.conv(&down, b.pad(x, [1, 1, 0, 0]), 2, 0);
            }
        }
        x = mid(&b, "encoder.mid_block", x);
        x = b.silu(b.gnorm("encoder.conv_norm_out", x, EPS));
        x = b.conv("encoder.conv_out", x, 1, 1);
        if b.has("quant_conv.weight") {
            x = b.conv("quant_conv", x, 1, 0);
        }
        b.output(x);
        let m = b.g.run(None).map_err(err)?.remove(0);
        let (mean, logvar) = m.split_at(m.len() / 2);
        let noise = rng.randn(mean.len());
        Ok(mean
            .iter()
            .zip(logvar)
            .zip(noise)
            .map(|((m, v), n)| {
                let std = (0.5 * v.clamp(-30.0, 20.0)).exp();
                (m + std * n - self.shift) * self.scale
            })
            .collect())
    }
}
