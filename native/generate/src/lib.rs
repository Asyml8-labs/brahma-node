// SPDX-License-Identifier: AGPL-3.0-only
//! Pictures, video and music made on this machine: FLUX.1 [schnell], Segmind Vega, Wan2.1 and
//! ACE-Step 1.5, written on ggml, so one engine runs them on Apple, NVIDIA, AMD and Intel GPUs and on
//! any CPU. A model runs whole on one machine.
//!
//! References the code was written from: diffusers (Apache-2.0), stable-diffusion.cpp (MIT) and
//! acestep.cpp (MIT). Layout: `weights` (safetensors to device memory), `nn` (shared layers), one
//! module per network, one per pipeline (`vega`, ...), `encode` (files).
pub mod ace;
pub mod clip;
pub mod flux;
pub mod nn;
pub mod rng;
pub mod t5;
pub mod unet;
pub mod vae;
pub mod vega;
pub mod wan;
pub mod webp;
pub mod weights;

use std::path::Path;
use std::time::Instant;

use brahma_ggml_sys::graph::Profile;
use serde_json::Value;

/// Why a generation ended without a result.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Cancelled,
    Timeout,
    /// the model gave NaN or infinite values; nothing is returned rather than a blank result
    BadOutput(String),
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Cancelled => f.write_str("generation cancelled"),
            Error::Timeout => {
                f.write_str("generation took longer than this node allows (generate_timeout_s)")
            }
            Error::BadOutput(s) | Error::Failed(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Failed(e.to_string())
    }
}
impl From<brahma_engine::Error> for Error {
    fn from(e: brahma_engine::Error) -> Error {
        Error::Failed(e.0)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn err(s: impl Into<String>) -> Error {
    Error::Failed(s.into())
}

pub(crate) fn read_json(p: &Path) -> Result<Value> {
    let s = std::fs::read(p).map_err(|e| err(format!("{}: {e}", p.display())))?;
    serde_json::from_slice(&s).map_err(|e| err(format!("{}: {e}", p.display())))
}

/// An RGB picture, 8 bits a channel, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// One picture to make. Width and height are multiples of 16.
pub struct ImageJob {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u32,
    /// a picture of this size to draw over, and how much of it to change (0.05 to 1)
    pub redraw: Option<(Image, f32)>,
}

/// Watches one generation: stops it between steps, reports its progress, and times its parts.
#[derive(Default)]
pub struct Run<'a> {
    pub deadline: Option<Instant>,
    pub cancelled: Option<&'a dyn Fn() -> bool>,
    pub on_step: Option<&'a dyn Fn(usize, usize)>,
    /// seconds by part ("text", "denoise", "decode"), one entry per call
    pub times: Vec<(&'static str, f64)>,
    /// time every operation of every graph (slower), by part
    pub profile: Option<Vec<(&'static str, Profile)>>,
}

impl Run<'_> {
    pub fn check(&self) -> Result<()> {
        if self.cancelled.is_some_and(|c| c()) {
            return Err(Error::Cancelled);
        }
        if self.deadline.is_some_and(|d| Instant::now() > d) {
            return Err(Error::Timeout);
        }
        Ok(())
    }

    pub fn stepped(&self, step: usize, of: usize) -> Result<()> {
        if let Some(f) = self.on_step {
            f(step, of);
        }
        self.check()
    }

    pub fn time<T>(
        &mut self,
        part: &'static str,
        f: impl FnOnce(Option<&mut Profile>) -> Result<T>,
    ) -> Result<T> {
        let t0 = Instant::now();
        let p = self.profile.as_mut().map(|v| {
            let i = v.iter().position(|x| x.0 == part).unwrap_or_else(|| {
                v.push((part, Profile::default()));
                v.len() - 1
            });
            &mut v[i].1
        });
        let r = f(p);
        self.times.push((part, t0.elapsed().as_secs_f64()));
        r
    }
}

pub(crate) fn finite(what: &str, x: &[f32]) -> Result<()> {
    match x.iter().filter(|v| !v.is_finite()).count() {
        0 => Ok(()),
        n => Err(Error::BadOutput(format!(
            "{what} came out with {n} NaN or infinite values of {} on this device; nothing was returned",
            x.len()
        ))),
    }
}

/// Values from -1 to 1 in planes (all red, all green, all blue) to a picture.
pub(crate) fn to_pixels(what: &str, x: &[f32], width: usize, height: usize) -> Result<Image> {
    finite(what, x)?;
    let n = width * height;
    let mut rgb = vec![0u8; 3 * n];
    for (c, plane) in x.chunks_exact(n).enumerate() {
        for (i, v) in plane.iter().enumerate() {
            rgb[3 * i + c] = ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    Ok(Image { width, height, rgb })
}

pub(crate) fn from_pixels(img: &Image) -> Vec<f32> {
    let at = |c: usize| {
        let px = img.rgb.iter().skip(c).step_by(3);
        px.map(|&v| v as f32 / 127.5 - 1.0)
    };
    (0..3).flat_map(at).collect()
}
