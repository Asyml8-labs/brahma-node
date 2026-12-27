// SPDX-License-Identifier: AGPL-3.0-only
//! Segmind Vega with the VegaRT LoRA fused: SDXL cut to 745M denoiser parameters, a picture in four
//! steps (latent consistency sampling, no guidance).
use std::path::Path;

use brahma_ggml_sys::backend::Device;
use brahma_ggml_sys::{GGML_TYPE_F16, GGML_TYPE_F32};

use crate::clip::ClipText;
use crate::rng::Rng;
use crate::unet::{Cond, Unet};
use crate::vae::Vae;
use crate::weights::Files;
use crate::{from_pixels, to_pixels, Image, ImageJob, Result, Run};

pub struct Vega {
    clip1: ClipText,
    clip2: ClipText,
    unet: Unet,
    vae: Vae,
    alphas: Vec<f32>,
}

/// SDXL's noise schedule: how much of the picture is left at each of 1,000 steps.
fn alphas() -> Vec<f32> {
    let (a, b) = (0.00085f64.sqrt(), 0.012f64.sqrt());
    let mut left = 1.0f64;
    (0..1000)
        .map(|i| {
            let beta = (a + (b - a) * i as f64 / 999.0).powi(2);
            left *= 1.0 - beta;
            left as f32
        })
        .collect()
}

/// The steps a latent consistency model takes: `n` of the 50 it was distilled at, from the noisiest.
fn timesteps(n: usize) -> Vec<usize> {
    let all: Vec<usize> = (1..=50).rev().map(|i| i * 20 - 1).collect();
    (0..n).map(|i| all[i * 50 / n]).collect()
}

impl Vega {
    pub fn load(dev: &Device, dir: &Path, threads: usize) -> Result<Vega> {
        let cpu = dev.info.api == "ggml-cpu";
        let ty = if cpu { GGML_TYPE_F32 } else { GGML_TYPE_F16 };
        let clip = |n: &str| {
            let d = dir.join(format!("text_encoder{n}"));
            let tok = dir.join(format!("tokenizer{n}"));
            ClipText::load(dev, &tok, &d, &Files::open_dir(&d)?, ty, threads)
        };
        let lora = Files::open(&[dir.join("lora/pytorch_lora_weights.safetensors")])?;
        let unet = Files::open_dir(&dir.join("unet"))?;
        Ok(Vega {
            clip1: clip("")?,
            clip2: clip("_2")?,
            unet: Unet::load(dev, &unet, Some(&lora), ty, threads)?,
            vae: Vae::load(
                dev,
                &Files::open_dir(&dir.join("vae"))?,
                0.13025,
                0.0,
                threads,
            )?,
            alphas: alphas(),
        })
    }

    pub fn image(&self, dev: &Device, job: &ImageJob, run: &mut Run) -> Result<Image> {
        run.check()?;
        let (w, h) = (job.width, job.height);
        let (one, two) = run.time("text", |_| {
            Ok((
                self.clip1.encode(dev, &job.prompt)?,
                self.clip2.encode(dev, &job.prompt)?,
            ))
        })?;
        let (a, b) = (
            one.penultimate.chunks_exact(768),
            two.penultimate.chunks_exact(1280),
        );
        let text: Vec<f32> = a.zip(b).flat_map(|(a, b)| [a, b].concat()).collect();
        let (wf, hf) = (w as f32, h as f32);
        let cond = Cond {
            text: &text,
            pooled: &two.pooled,
            sizes: [hf, wf, 0.0, 0.0, hf, wf],
        };
        let mut rng = Rng::new(job.seed);
        let n = 4 * (w / 8) * (h / 8);
        let noised = |x: &[f32], noise: &[f32], left: f32| -> Vec<f32> {
            let (a, b) = (left.sqrt(), (1.0 - left).sqrt());
            x.iter().zip(noise).map(|(x, n)| a * x + b * n).collect()
        };
        let (mut x, ts) = match &job.redraw {
            None => (rng.randn(n), timesteps(job.steps)),
            Some((img, strength)) => {
                // enough steps that at least one runs, then only the last `strength` of them
                let steps = job.steps.max((1.0 / strength.max(0.05)).ceil() as usize);
                let keep = ((steps as f32 * strength) as usize).min(steps);
                let ts = timesteps(steps).split_off(steps - keep);
                let z = self.vae.encode(dev, &from_pixels(img), w, h, &mut rng)?;
                let noise = rng.randn(n);
                (noised(&z, &noise, self.alphas[ts[0]]), ts)
            }
        };
        for (i, &t) in ts.iter().enumerate() {
            run.check()?;
            let e = run.time("denoise", |p| {
                self.unet.run(dev, &x, [w / 8, h / 8], t as f32, &cond, p)
            })?;
            let left = self.alphas[t];
            let s = t as f32 * 10.0;
            let (skip, out) = (0.25 / (s * s + 0.25), s / (s * s + 0.25).sqrt());
            let (sa, sb) = (left.sqrt(), (1.0 - left).sqrt());
            for (x, e) in x.iter_mut().zip(&e) {
                *x = out * (*x - sb * e) / sa + skip * *x;
            }
            if let Some(&next) = ts.get(i + 1) {
                x = noised(&x, &rng.randn(n), self.alphas[next]);
            }
            run.stepped(i + 1, ts.len())?;
        }
        let px = run.time("decode", |p| self.vae.decode(dev, &x, w, h, p))?;
        to_pixels("the picture", &px, w, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LCMScheduler.from_config(Vega's scheduler).set_timesteps(n).timesteps, diffusers 0.42.1
    #[test]
    fn steps_match_diffusers() {
        assert_eq!(timesteps(1), [999]);
        assert_eq!(timesteps(4), [999, 759, 499, 259]);
        assert_eq!(timesteps(8), [999, 879, 759, 639, 499, 379, 259, 139]);
        assert!((alphas()[999] - 0.004_660_1).abs() < 1e-6);
    }
}
