// SPDX-License-Identifier: AGPL-3.0-only
//! The vision tower (qwen4_exp, Qwen3-VL style): patch embedding, a learned position grid
//! resampled to each image, ViT blocks with 2D RoPE and full attention within each frame, and the
//! 2x2 patch merger that turns four patches into one text-model embedding.
//!
//! Pixels come in already cut into patches in merge-block order (each run of merge * merge patches
//! is one merged cell), as the Qwen2-VL image processor lays them out (image.rs).

use brahma_kernels::device::Gpu;
use brahma_kernels::{Dtype, Opts};

use crate::config::Vision;
use crate::model::{lin, matrix, Builder, Lin};
use crate::{err, Result};

struct Dense {
    w: Lin,
    b: Vec<f32>,
}

impl Dense {
    fn run(&self, x: &[f32], m: usize, opts: &Opts) -> Result<Vec<f32>> {
        let n = self.w.n();
        let mut out = vec![0f32; m * n];
        self.w.run(x, m, &mut out, opts)?;
        for row in out.chunks_exact_mut(n) {
            row.iter_mut().zip(&self.b).for_each(|(v, b)| *v += b);
        }
        Ok(out)
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    /// LayerNorm (eps 1e-6) of each row of x
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mut out = vec![0f32; x.len()];
        for (r, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mean = r.iter().sum::<f32>() / d as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for j in 0..d {
                o[j] = (r[j] - mean) * inv * self.w[j] + self.b[j];
            }
        }
        out
    }
}

struct Block {
    n1: Norm,
    n2: Norm,
    qkv: Dense,
    proj: Dense,
    fc1: Dense,
    fc2: Dense,
}

pub struct VisionModel {
    pub cfg: Vision,
    patch: Dense,
    pos: Vec<f32>,
    inv_freq: Vec<f32>,
    blocks: Vec<Block>,
    m_norm: Norm,
    m_fc1: Dense,
    m_fc2: Dense,
}

fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// erf to about 1e-7 (W. J. Cody's rational approximations, through erfc for |x| >= 0.5)
#[allow(clippy::excessive_precision)] // the published coefficients, as written
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.5 {
        let t = x * x;
        let p = [
            3.209377589138469472562e3,
            3.774852376853020208137e2,
            1.138641541510501556495e2,
            3.161123743870565596947e0,
            1.857777061846031526730e-1,
        ];
        let q = [
            2.844236833439170622273e3,
            1.282616526077372275645e3,
            2.440246379344441733056e2,
            2.360129095234412093499e1,
            1.0,
        ];
        let num = (((p[4] * t + p[3]) * t + p[2]) * t + p[1]) * t + p[0];
        let den = (((q[4] * t + q[3]) * t + q[2]) * t + q[1]) * t + q[0];
        return x * num / den;
    }
    let c = if ax < 4.0 {
        let p = [
            1.23033935479799725272e3,
            2.05107837782607146532e3,
            1.71204761263407058314e3,
            8.81952221241769090411e2,
            2.98635138197400131132e2,
            6.61191906371416294775e1,
            8.88314979438837594118e0,
            5.64188496988670089180e-1,
            2.15311535474403846343e-8,
        ];
        let q = [
            1.23033935480374942043e3,
            3.43936767414372163696e3,
            4.36261909014324715820e3,
            3.29079923573345962678e3,
            1.62138957456669018874e3,
            5.37181101862009857509e2,
            1.17693950891312499305e2,
            1.57449261107098347253e1,
            1.0,
        ];
        let mut num = p[8];
        let mut den = q[8];
        for i in (0..8).rev() {
            num = num * ax + p[i];
            den = den * ax + q[i];
        }
        (-ax * ax).exp() * num / den
    } else {
        let p = [
            -6.58749161529837803157e-4,
            -1.60837851487422766278e-2,
            -1.25781726111229246204e-1,
            -3.60344899949804439429e-1,
            -3.05326634961232344035e-1,
            -1.63153871373020978498e-2,
        ];
        let q = [
            2.33520497626869185443e-3,
            6.05183413124413191178e-2,
            5.27905102951428412248e-1,
            1.87295284992346725209e0,
            2.56852019228982242072e0,
            1.0,
        ];
        let z = 1.0 / (ax * ax);
        let mut num = p[5];
        let mut den = q[5];
        for i in (0..5).rev() {
            num = num * z + p[i];
            den = den * z + q[i];
        }
        let r = z * num / den;
        (-ax * ax).exp() / ax * (1.0 / std::f64::consts::PI.sqrt() + r)
    };
    if x > 0.0 {
        1.0 - c
    } else {
        c - 1.0
    }
}

fn gelu_erf(x: f32) -> f32 {
    (0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2))) as f32
}

impl Builder {
    fn dense(
        &mut self,
        name: &str,
        n: usize,
        k: usize,
        dtype: Dtype,
        gpu: Option<&Gpu>,
        fb: &mut Vec<String>,
    ) -> Result<Dense> {
        let w = self.vec(&format!("{name}.weight"), n * k)?;
        let b = self.vec(&format!("{name}.bias"), n)?;
        Ok(Dense {
            w: lin(matrix(w, n, k, dtype, gpu, name, fb)?, gpu, name, fb),
            b,
        })
    }

    fn lnorm(&mut self, name: &str, d: usize) -> Result<Norm> {
        Ok(Norm {
            w: self.vec(&format!("{name}.weight"), d)?,
            b: self.vec(&format!("{name}.bias"), d)?,
        })
    }

    /// The vision tower from its "vision.<transformers name>" tensors (the patch embedding's
    /// weight flattened to [hidden][patch_dim]).
    pub(crate) fn vision(
        &mut self,
        v: &Vision,
        dtype: Dtype,
        gpu: Option<&Gpu>,
        fb: &mut Vec<String>,
    ) -> Result<VisionModel> {
        let (h, f) = (v.hidden, v.ffn);
        let mh = h * v.merge * v.merge;
        let hd = h / v.heads;
        let patch = self.dense(
            "vision.patch_embed.proj",
            h,
            v.patch_dim(),
            Dtype::F32,
            None,
            fb,
        )?;
        let pos = self.vec("vision.pos_embed.weight", v.npos * h)?;
        let mut blocks = Vec::with_capacity(v.depth);
        for i in 0..v.depth {
            let p = format!("vision.blocks.{i}");
            blocks.push(Block {
                n1: self.lnorm(&format!("{p}.norm1"), h)?,
                n2: self.lnorm(&format!("{p}.norm2"), h)?,
                qkv: self.dense(&format!("{p}.attn.qkv"), 3 * h, h, dtype, gpu, fb)?,
                proj: self.dense(&format!("{p}.attn.proj"), h, h, dtype, gpu, fb)?,
                fc1: self.dense(&format!("{p}.mlp.linear_fc1"), f, h, dtype, gpu, fb)?,
                fc2: self.dense(&format!("{p}.mlp.linear_fc2"), h, f, dtype, gpu, fb)?,
            });
        }
        let sd = hd / 2;
        let inv_freq = (0..sd / 2)
            .map(|i| 1.0 / v.theta.powf((2 * i) as f32 / sd as f32))
            .collect();
        Ok(VisionModel {
            cfg: v.clone(),
            patch,
            pos,
            inv_freq,
            blocks,
            m_norm: self.lnorm("vision.merger.norm", h)?,
            m_fc1: self.dense("vision.merger.linear_fc1", mh, mh, dtype, gpu, fb)?,
            m_fc2: self.dense("vision.merger.linear_fc2", v.out, mh, dtype, gpu, fb)?,
        })
    }
}

impl VisionModel {
    /// Merged-cell embeddings [cells][out] for images given as patches [patches][patch_dim] in
    /// merge-block order, `grids` each image's (t, h, w) in patches (h and w whole merges).
    pub fn run(&self, pixels: &[f32], grids: &[[usize; 3]], threads: usize) -> Result<Vec<f32>> {
        let v = &self.cfg;
        let (h, m) = (v.hidden, v.merge);
        let hd = h / v.heads;
        let q4 = hd / 4;
        if grids
            .iter()
            .any(|g| g[0] == 0 || g[1] == 0 || g[2] == 0 || g[1] % m != 0 || g[2] % m != 0)
        {
            return Err(err(format!(
                "vision: grids {grids:?} are not whole {m}x{m} merges"
            )));
        }
        let n: usize = grids.iter().map(|g| g[0] * g[1] * g[2]).sum();
        if pixels.len() != n * v.patch_dim() {
            return Err(err(format!(
                "vision: {} pixel values for {n} patches of {}",
                pixels.len(),
                v.patch_dim()
            )));
        }
        let opts = Opts::threads(threads.max(1));
        let mut x = self.patch.run(pixels, n, &opts)?;
        // learned positions (bilinear, align_corners) and rotary angles per patch; frames
        let side = v.side();
        let mut cos = vec![0f32; n * hd / 2];
        let mut sin = vec![0f32; n * hd / 2];
        let mut frames = Vec::new();
        let mut r = 0;
        for &[gt, gh, gw] in grids {
            let taps = |i: usize, size: usize| {
                let src = i as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
                let f = src.floor();
                let fi = f as usize;
                let d = src - f;
                [(fi.min(side - 1), 1.0 - d), ((fi + 1).min(side - 1), d)]
            };
            for _ in 0..gt {
                frames.push((r, gh * gw));
                for within in 0..gh * gw {
                    let (in_col, in_row) = (within % m, (within / m) % m);
                    let bw = gw / m;
                    let (bc, br) = ((within / (m * m)) % bw, within / (m * m * bw));
                    let (row, col) = (br * m + in_row, bc * m + in_col);
                    let dst = &mut x[r * h..(r + 1) * h];
                    for (ty, wy) in taps(row, gh) {
                        for (tx, wx) in taps(col, gw) {
                            let w = wy * wx;
                            if w == 0.0 {
                                continue;
                            }
                            let src = &self.pos[(ty * side + tx) * h..(ty * side + tx + 1) * h];
                            dst.iter_mut().zip(src).for_each(|(d, s)| *d += w * s);
                        }
                    }
                    for j in 0..hd / 2 {
                        let a = if j < q4 {
                            row as f32 * self.inv_freq[j]
                        } else {
                            col as f32 * self.inv_freq[j - q4]
                        };
                        cos[r * hd / 2 + j] = a.cos();
                        sin[r * hd / 2 + j] = a.sin();
                    }
                    r += 1;
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        for b in &self.blocks {
            let xn = b.n1.run(&x);
            let mut qkv = b.qkv.run(&xn, n, &opts)?;
            for r in 0..n {
                let (c, s) = (
                    &cos[r * hd / 2..(r + 1) * hd / 2],
                    &sin[r * hd / 2..(r + 1) * hd / 2],
                );
                for part in 0..2 {
                    for head in 0..v.heads {
                        let o = r * 3 * h + part * h + head * hd;
                        let xh = &mut qkv[o..o + hd];
                        for j in 0..hd / 2 {
                            let (a, bb) = (xh[j], xh[j + hd / 2]);
                            xh[j] = a * c[j] - bb * s[j];
                            xh[j + hd / 2] = bb * c[j] + a * s[j];
                        }
                    }
                }
            }
            let att = attend(&qkv, n, h, v.heads, &frames, scale, threads.max(1));
            let y = b.proj.run(&att, n, &opts)?;
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            let xn = b.n2.run(&x);
            let mut u = b.fc1.run(&xn, n, &opts)?;
            u.iter_mut().for_each(|t| *t = gelu_tanh(*t));
            let y = b.fc2.run(&u, n, &opts)?;
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        let xn = self.m_norm.run(&x);
        let cells = n / (m * m);
        let mut u = self.m_fc1.run(&xn, cells, &opts)?;
        u.iter_mut().for_each(|t| *t = gelu_erf(*t));
        self.m_fc2.run(&u, cells, &opts)
    }

    pub fn nbytes(&self) -> usize {
        let d = |x: &Dense| x.w.nbytes() + 4 * x.b.len();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| d(&b.qkv) + d(&b.proj) + d(&b.fc1) + d(&b.fc2) + 16 * b.n1.w.len())
            .sum();
        blocks + d(&self.patch) + d(&self.m_fc1) + d(&self.m_fc2) + 4 * self.pos.len()
    }
}

/// Full (non-causal) attention within each frame, per head; qkv rows [q | k | v] of h each.
fn attend(
    qkv: &[f32],
    n: usize,
    h: usize,
    heads: usize,
    frames: &[(usize, usize)],
    scale: f32,
    threads: usize,
) -> Vec<f32> {
    let hd = h / heads;
    let mut out = vec![0f32; n * h];
    let per = heads.div_ceil(threads.min(heads));
    let parts: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..heads)
            .step_by(per)
            .map(|h0| {
                sc.spawn(move || {
                    let mut res = Vec::new();
                    for head in h0..(h0 + per).min(heads) {
                        let mut o = vec![0f32; n * hd];
                        let mut sc_ = Vec::new();
                        for &(f0, len) in frames {
                            for i in f0..f0 + len {
                                let q = &qkv[i * 3 * h + head * hd..i * 3 * h + (head + 1) * hd];
                                sc_.clear();
                                let mut mx = f32::NEG_INFINITY;
                                for j in f0..f0 + len {
                                    let k = &qkv[j * 3 * h + h + head * hd
                                        ..j * 3 * h + h + (head + 1) * hd];
                                    let s =
                                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                                    mx = mx.max(s);
                                    sc_.push(s);
                                }
                                let mut tot = 0f32;
                                sc_.iter_mut().for_each(|s| {
                                    *s = (*s - mx).exp();
                                    tot += *s;
                                });
                                let dst = &mut o[i * hd..(i + 1) * hd];
                                for (jj, j) in (f0..f0 + len).enumerate() {
                                    let w = sc_[jj] / tot;
                                    let vv = &qkv[j * 3 * h + 2 * h + head * hd
                                        ..j * 3 * h + 2 * h + (head + 1) * hd];
                                    dst.iter_mut().zip(vv).for_each(|(d, x)| *d += w * x);
                                }
                            }
                        }
                        res.push((head, o));
                    }
                    res
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("vision attention"))
            .collect()
    });
    for (head, o) in parts.into_iter().flatten() {
        for i in 0..n {
            out[i * h + head * hd..i * h + (head + 1) * hd]
                .copy_from_slice(&o[i * hd..(i + 1) * hd]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.3, 0.328626759),
            (0.5, 0.520499878),
            (1.0, 0.842700793),
            (2.5, 0.999593048),
            (-1.7, -0.983790459),
            (5.0, 0.999999999998),
        ] {
            assert!((erf(x) - want).abs() < 1e-8, "{x}: {} vs {want}", erf(x));
        }
    }
}
