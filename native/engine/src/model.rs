// SPDX-License-Identifier: AGPL-3.0-only
//! The token node's dense weights at one precision, built from the FP32 tensors of dense.safetensors.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use brahma_kernels::device::{self, DevFfn, DevMatrix, Gpu};
use brahma_kernels::{Dtype, Expert, Matrix, Opts, Store};

use crate::config::{Config, QkNorm, Router};
use crate::qwen4::{Hash, Hc, Indexer, Ple, Table};
use crate::{err, Result};

/// A projection on the CPU kernels or on the GPU.
pub enum Lin {
    Cpu(Matrix),
    Gpu(DevMatrix),
}

impl Lin {
    pub fn n(&self) -> usize {
        match self {
            Lin::Cpu(m) => m.n,
            Lin::Gpu(m) => m.n,
        }
    }

    pub fn nbytes(&self) -> usize {
        match self {
            Lin::Cpu(m) => m.nbytes(),
            Lin::Gpu(m) => m.nbytes(),
        }
    }

    /// out [m][n] = x [m][k] · wᵀ
    pub fn run(&self, x: &[f32], m: usize, out: &mut [f32], opts: &Opts) -> Result<()> {
        match self {
            Lin::Cpu(w) => brahma_kernels::linear(w, x, m, out, opts),
            Lin::Gpu(w) => w.linear(x, m, out),
        }
        .map_err(|e| err(e.to_string()))
    }

    /// out [m][n] = rmsnorm(x, nw, eps) [m][k] · wᵀ, the norm fused with the product's input
    /// preparation on the CPU kernels: a quantised matrix's activation blocks are written
    /// straight from each normalised row, and the caller's normalised-input buffer is never
    /// written. A GPU matrix normalises into a buffer of its own first, as the unfused call
    /// would. The results are bit for bit what rmsnorm-then-`run` gives.
    pub fn run_normed(
        &self,
        x: &[f32],
        nw: &[f32],
        eps: f32,
        m: usize,
        out: &mut [f32],
        opts: &Opts,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match self {
            Lin::Cpu(w) => brahma_kernels::linear_normed(w, x, nw, eps, m, out, opts),
            Lin::Gpu(w) => {
                let k = x.len() / m;
                let mut xn = vec![0f32; m * k];
                for r in 0..m {
                    xn[r * k..(r + 1) * k].copy_from_slice(&x[r * k..(r + 1) * k]);
                    crate::ops::rmsnorm_inplace(&mut xn[r * k..(r + 1) * k], nw, eps);
                }
                w.linear(&xn, m, out)
            }
        }
        .map_err(|e| err(e.to_string()))
    }
}

/// A dense FFN block: SwiGLU (gate and up fused in `gu`) or ungated ReLU², with an optional output
/// RMSNorm (Ergo's shared expert).
pub struct Block {
    pub body: Body,
    pub glu: bool,
    pub ffn: usize,
    pub norm: Option<(Vec<f32>, f32)>,
}

pub enum Body {
    Cpu {
        gu: Matrix,
        down: Matrix,
    },
    /// the whole block (products, activation, norm) as one GPU graph
    Gpu(Box<DevFfn>),
}

pub struct Attn {
    /// q, k and v rows fused: one product, the input prepared once
    pub qkv: Lin,
    pub bias: Option<Vec<f32>>,
    pub wo: Lin,
    pub bo: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// qwen4_exp: Qwen Sparse Attention's indexer
    pub index: Option<Indexer>,
}

/// A Gated DeltaNet layer (linear attention with a fixed-size state per value head).
pub struct Delta {
    /// q|k|v (the conv input, `Config::lin_conv` wide) then the output gate z, fused
    pub in_proj: Matrix,
    /// FP32 always: the beta and decay inputs b then a, [2 * v_heads][H]
    pub ab: Matrix,
    /// [H][v_heads * v_dim]
    pub wout: Matrix,
    /// the causal depthwise conv, [channels][K]
    pub conv: Vec<f32>,
    /// -exp(A_log) per value head
    pub neg_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// the gated RMSNorm over each value head (not zero-centered)
    pub norm: Vec<f32>,
}

pub enum Mixer {
    Attn(Attn),
    Delta(Delta),
    /// DeepSeek-V4's attention (dsv4.rs)
    V4(Box<crate::dsv4::Attn>),
}

pub struct Moe {
    /// FP32 always: the choice of experts is sensitive to rounding
    pub router: Matrix,
    pub bias: Option<Vec<f32>>,
    pub shared: Option<Block>,
    pub shared_gate: Option<Vec<f32>>,
    /// the routed experts this node holds (None: computed elsewhere, through `Remote`)
    pub experts: RwLock<Vec<Option<Arc<Expert>>>>,
    /// the GPU copies of the hottest of them, and the counts that pick them (hot.rs)
    pub hot: Box<crate::hot::Hot>,
}

pub enum Ffn {
    Mlp(Block),
    Moe(Moe),
}

pub struct Layer {
    /// the input norms of attention and the FFN (empty for qwen4_exp: its read gates norm)
    pub n1: Vec<f32>,
    pub n2: Vec<f32>,
    /// qwen4_exp: the gated residual before attention and before the FFN, and PLE
    pub hca: Option<Hc>,
    pub hcm: Option<Hc>,
    pub ple: Option<Ple>,
    /// DeepSeek-V4: the hyper-connections and the hash layers' expert table
    pub v4: Option<Box<crate::dsv4::Parts>>,
    /// Ergo's sandwich: post norms and residual gates of the attention and FFN branches
    pub post_attn: Option<Vec<f32>>,
    pub post_ffn: Option<Vec<f32>>,
    pub gate_attn: Option<Vec<f32>>,
    pub gate_ffn: Option<Vec<f32>>,
    pub mixer: Mixer,
    pub ffn: Ffn,
}

pub struct Model {
    pub cfg: Config,
    pub dtype: Dtype,
    pub embed: Vec<f32>,
    /// the final norm (empty for qwen4_exp, whose final mixer `mix` takes its place)
    pub norm: Vec<f32>,
    pub mix: Option<Hc>,
    pub lm_head: Lin,
    pub inv_freq: Vec<f32>,
    pub rope_scale: f32,
    pub layers: Vec<Layer>,
    /// how many matrices fell back to another precision because their shape did not fit (or
    /// stayed on the CPU on a GPU host, and why)
    pub fallbacks: Vec<String>,
    /// the GPU the dense layers run on (None: the CPU kernels)
    pub gpu: Option<Gpu>,
    /// long prompts' attention on a GPU (attn_gpu.rs)
    pub gpu_attn: crate::attn_gpu::GpuAttn,
    /// the vision tower (a model with images)
    pub vision: Option<crate::vision::VisionModel>,
    /// DeepSeek-V4: the compressed RoPE and the head that folds the residual streams
    pub v4: Option<Box<crate::dsv4::Head>>,
    /// Qwen4: the multi-token prediction head (mtp.rs), when the model folder has it
    pub mtp: Option<Box<crate::mtp::Head>>,
}

/// FP32 tensors by name: "embed", "norm", "lm_head", "inv_freq", "rope_scale", and per layer
/// "L{l}.{key}" with the keys of hfmoe's dense dict ("L3.wq", "L3.shared.gate", ...).
/// Layers can be built as their tensors arrive (build_layer), so a large model never holds all of
/// its FP32 weights at once: only the layer being built and the embedding.
#[derive(Default)]
pub struct Builder {
    t: HashMap<String, (Vec<f32>, Vec<usize>)>,
    /// qwen4_exp's n-gram tables by layer (memory-mapped: put_table; or FP32 "ngram.L<l>" tensors)
    tables: HashMap<usize, Table>,
    /// DeepSeek-V4.1's engram tables by layer (memory-mapped: put_engram) and their hashing
    pub(crate) engram: HashMap<usize, crate::dsv4::EngramTable>,
    pub(crate) engram_spec: Option<crate::dsv4::EngramSpec>,
    done: Vec<Layer>,
    pub(crate) fb: Vec<String>,
    gpu: Option<Gpu>,
}

impl Builder {
    /// Puts the dense matrices built from now on `gpu` (None: the CPU kernels). INT8 has no GPU
    /// kernel, so on a GPU an INT8 load builds Q8_0, the same bits a weight.
    pub fn set_gpu(&mut self, gpu: Option<Gpu>) {
        self.gpu = gpu;
    }

    pub fn put(&mut self, name: &str, data: Vec<f32>, shape: Vec<usize>) -> Result<()> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(err(format!(
                "{name}: {} values for shape {shape:?}",
                data.len()
            )));
        }
        self.t.insert(name.to_string(), (data, shape));
        Ok(())
    }

    /// Layer l's n-gram table (qwen4_exp), e.g. mapped from ngram.safetensors.
    pub fn put_table(&mut self, l: usize, t: Table) {
        self.tables.insert(l, t);
    }

    /// DeepSeek-V4.1's engram: the hashing parameters and each engram layer's table (e.g. mapped
    /// from engram.safetensors by dsv4::map_engram), for the layers built from now on.
    pub fn put_engram(
        &mut self,
        spec: crate::dsv4::EngramSpec,
        tables: Vec<(usize, crate::dsv4::EngramTable)>,
    ) {
        self.engram_spec = Some(spec);
        self.engram.extend(tables);
    }

    pub(crate) fn gpu(&self) -> Option<Gpu> {
        self.gpu.clone()
    }

    pub(crate) fn take(&mut self, name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
        self.t.remove(name)
    }

    pub(crate) fn need(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.take(name)
            .ok_or_else(|| err(format!("dense weights: {name} missing")))
    }

    pub(crate) fn vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (v, _) = self.need(name)?;
        if v.len() != len {
            return Err(err(format!("{name}: {} values, expected {len}", v.len())));
        }
        Ok(v)
    }

    fn opt_vec(&mut self, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
        match self.t.contains_key(name) {
            true => self.vec(name, len).map(Some),
            false => Ok(None),
        }
    }

    /// Builds the next layer (index: how many are built) from its tensors, put since, and drops
    /// their FP32 copies.
    pub fn build_layer(&mut self, cfg: &Config, dtype: Dtype, shift: f32) -> Result<()> {
        let l = self.done.len();
        if l >= cfg.layers {
            return Err(err(format!("all {} layers are built", cfg.layers)));
        }
        let layer = self.layer(cfg, l, dtype, shift)?;
        self.done.push(layer);
        Ok(())
    }

    pub(crate) fn norm_of(&mut self, name: &str, len: usize, shift: f32) -> Result<Vec<f32>> {
        let mut w = self.vec(name, len)?;
        if shift != 0.0 {
            w.iter_mut().for_each(|x| *x += shift);
        }
        Ok(w)
    }

    fn layer(&mut self, cfg: &Config, l: usize, dtype: Dtype, shift: f32) -> Result<Layer> {
        if cfg.dsv4.is_some() {
            return self.v4_layer(cfg, l, dtype, shift);
        }
        let h = cfg.hidden;
        let mut fb = std::mem::take(&mut self.fb);
        let gpu = self.gpu.clone();
        let gpu = gpu.as_ref();
        let p = |k: &str| format!("L{l}.{k}");
        let q4 = cfg.qwen4.is_some();
        let (n1, n2) = if q4 {
            (Vec::new(), Vec::new())
        } else {
            (
                self.norm_of(&p("n1"), h, shift)?,
                self.norm_of(&p("n2"), h, shift)?,
            )
        };
        let (hca, hcm, ple) = if q4 {
            (
                Some(self.hc(cfg, &p("hca_"), true, dtype, shift, &mut fb)?),
                Some(self.hc(cfg, &p("hcm_"), true, dtype, shift, &mut fb)?),
                self.ple(cfg, l, dtype, shift, &mut fb)?,
            )
        } else {
            (None, None, None)
        };
        let (post_attn, post_ffn, gate_attn, gate_ffn) = if cfg.sandwich {
            (
                Some(self.norm_of(&p("post_attn"), h, shift)?),
                Some(self.norm_of(&p("post_ffn"), h, shift)?),
                Some(self.vec(&p("gate_attn"), h)?),
                Some(self.vec(&p("gate_ffn"), h)?),
            )
        } else {
            (None, None, None, None)
        };
        let mixer = if cfg.linear[l] {
            self.delta(cfg, l, dtype, &mut fb)?
        } else {
            self.attn(cfg, l, dtype, shift, &mut fb)?
        };
        let ffn = if self.t.contains_key(&p("mlp.up")) {
            Ffn::Mlp(block(self, &p("mlp"), h, cfg.rms_eps, dtype, gpu, &mut fb)?)
        } else {
            let e = cfg.experts;
            let router = if cfg.router == Router::Dense {
                Matrix::from_f32(Store::from_vec(vec![0.0; e * h]), e, h, Dtype::F32)
            } else {
                Matrix::from_f32(
                    Store::from_vec(self.vec(&p("router"), e * h)?),
                    e,
                    h,
                    router_dtype(dtype, e, h),
                )
            }
            .map_err(|x| err(format!("{}: {x}", p("router"))))?;
            let bias = self.opt_vec(&p("router_bias"), e)?;
            if cfg.router == Router::SigmoidBias && bias.is_none() {
                return Err(err(format!("{} missing", p("router_bias"))));
            }
            let shared = if self.t.contains_key(&p("shared.up")) {
                Some(block(
                    self,
                    &p("shared"),
                    h,
                    cfg.rms_eps,
                    dtype,
                    gpu,
                    &mut fb,
                )?)
            } else {
                None
            };
            Ffn::Moe(Moe {
                router,
                bias,
                shared,
                shared_gate: self.opt_vec(&p("shared_gate"), h)?,
                experts: RwLock::new(vec![None; e]),
                hot: Box::new(crate::hot::Hot::new(e)),
            })
        };
        self.fb = fb;
        Ok(Layer {
            n1,
            n2,
            hca,
            hcm,
            ple,
            v4: None,
            post_attn,
            post_ffn,
            gate_attn,
            gate_ffn,
            mixer,
            ffn,
        })
    }

    /// Qwen4's multi-token prediction head (mtp.rs) from "mtp.enorm", "mtp.hnorm", "mtp.fe", "mtp.fh",
    /// its layer as "L0.*" and its mixer as "mixer.*": a Builder of its own holds them, since the
    /// model's layers use the same names. Its experts are put with `Expert`s after.
    pub fn mtp_head(
        mut self,
        cfg: &Config,
        dtype: Dtype,
        shift: f32,
    ) -> Result<(crate::mtp::Head, Vec<String>)> {
        let mut one = cfg.clone();
        let q = one
            .qwen4
            .as_mut()
            .ok_or_else(|| err("an MTP head for a model that isn't Qwen4"))?;
        q.ple_layers.clear();
        one.layers = 1;
        one.linear = vec![false];
        let h = cfg.hidden;
        let layer = self.layer(&one, 0, dtype, shift)?;
        let mut fb = std::mem::take(&mut self.fb);
        let gpu = self.gpu.clone();
        let proj = |b: &mut Builder, name: &str, fb: &mut Vec<String>| -> Result<Lin> {
            let w = b.vec(name, h * h)?;
            Ok(lin(
                matrix(w, h, h, dtype, gpu.as_ref(), name, fb)?,
                gpu.as_ref(),
                name,
                fb,
            ))
        };
        let head = crate::mtp::Head {
            fe: proj(&mut self, "mtp.fe", &mut fb)?,
            fh: proj(&mut self, "mtp.fh", &mut fb)?,
            enorm: self.norm_of("mtp.enorm", h, shift)?,
            hnorm: self.norm_of("mtp.hnorm", cfg.resid(), shift)?,
            mix: self.hc(cfg, "mixer.", false, dtype, shift, &mut fb)?,
            layer,
        };
        Ok((head, fb))
    }

    fn attn(
        &mut self,
        cfg: &Config,
        l: usize,
        dtype: Dtype,
        shift: f32,
        fb: &mut Vec<String>,
    ) -> Result<Mixer> {
        let (h, qd, kvd, hd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let gpu = self.gpu.clone();
        let gpu = gpu.as_ref();
        let p = |k: &str| format!("L{l}.{k}");
        let qw = cfg.q_width();
        let mut qkv = self.vec(&p("wq"), qw * h)?;
        qkv.extend(self.vec(&p("wk"), kvd * h)?);
        qkv.extend(self.vec(&p("wv"), kvd * h)?);
        let (bq, bk, bv) = (
            self.opt_vec(&p("bq"), qw)?,
            self.opt_vec(&p("bk"), kvd)?,
            self.opt_vec(&p("bv"), kvd)?,
        );
        let bias = (bq.is_some() || bk.is_some() || bv.is_some()).then(|| {
            let mut b = bq.unwrap_or_else(|| vec![0.0; qw]);
            b.extend(bk.unwrap_or_else(|| vec![0.0; kvd]));
            b.extend(bv.unwrap_or_else(|| vec![0.0; kvd]));
            b
        });
        let (qn, kn) = match cfg.qk_norm {
            QkNorm::None => (0, 0),
            QkNorm::Head => (hd, hd),
            QkNorm::Full => (qd, kvd),
        };
        Ok(Mixer::Attn(Attn {
            qkv: lin(
                matrix(qkv, qw + 2 * kvd, h, dtype, gpu, &p("qkv"), fb)?,
                gpu,
                &p("qkv"),
                fb,
            ),
            bias,
            wo: lin(
                matrix(self.vec(&p("wo"), h * qd)?, h, qd, dtype, gpu, &p("wo"), fb)?,
                gpu,
                &p("wo"),
                fb,
            ),
            bo: self.opt_vec(&p("bo"), h)?,
            q_norm: if qn > 0 {
                Some(self.norm_of(&p("q_norm"), qn, shift)?)
            } else {
                None
            },
            k_norm: if kn > 0 {
                Some(self.norm_of(&p("k_norm"), kn, shift)?)
            } else {
                None
            },
            index: match &cfg.qwen4 {
                None => None,
                Some(q) => {
                    let w = (q.idx_heads + 1) * q.idx_dim;
                    let m = matrix(self.vec(&p("iqk"), w * h)?, w, h, dtype, gpu, &p("iqk"), fb)?;
                    Some(Indexer {
                        qk: lin(m, gpu, &p("iqk"), fb),
                        q_norm: self.norm_of(&p("iq_norm"), q.idx_dim, shift)?,
                        k_norm: self.norm_of(&p("ik_norm"), q.idx_dim, shift)?,
                    })
                }
            },
        }))
    }

    /// A qwen4_exp read gate from "{pre}norm", "{pre}down", "{pre}up" and, with `inj`, "{pre}inj".
    fn hc(
        &mut self,
        cfg: &Config,
        pre: &str,
        inj: bool,
        dtype: Dtype,
        shift: f32,
        fb: &mut Vec<String>,
    ) -> Result<Hc> {
        let q = cfg.qwen4.as_ref().expect("qwen4");
        let (r, rank) = (q.hc * cfg.hidden, q.hc_rank);
        let gpu = self.gpu.clone();
        let gpu = gpu.as_ref();
        let name = |k: &str| format!("{pre}{k}");
        let down = matrix(
            self.vec(&name("down"), rank * r)?,
            rank,
            r,
            dtype,
            gpu,
            &name("down"),
            fb,
        )?;
        let up = matrix(
            self.vec(&name("up"), r * rank)?,
            r,
            rank,
            dtype,
            gpu,
            &name("up"),
            fb,
        )?;
        Ok(Hc {
            norm: self.norm_of(&name("norm"), r, shift)?,
            down: lin(down, gpu, &name("down"), fb),
            up: lin(up, gpu, &name("up"), fb),
            inj: if inj {
                // FP32: hc outputs, sensitive as a router
                Some(
                    Matrix::from_f32(
                        Store::from_vec(self.vec(&name("inj"), q.hc * r)?),
                        q.hc,
                        r,
                        Dtype::F32,
                    )
                    .map_err(|x| err(format!("{}: {x}", name("inj"))))?,
                )
            } else {
                None
            },
        })
    }

    /// Layer l's PLE (qwen4_exp), when it has one.
    fn ple(
        &mut self,
        cfg: &Config,
        l: usize,
        dtype: Dtype,
        shift: f32,
        fb: &mut Vec<String>,
    ) -> Result<Option<Ple>> {
        let q = cfg.qwen4.as_ref().expect("qwen4");
        let Some(index) = q.ple_layers.iter().position(|&x| x == l) else {
            return Ok(None);
        };
        let (h, r, pd) = (cfg.hidden, q.hc * cfg.hidden, q.ple_dim);
        let gpu = self.gpu.clone();
        let gpu = gpu.as_ref();
        let p = |k: &str| format!("L{l}.{k}");
        let dim = pd / q.ngram_heads();
        let table = match self.tables.remove(&l) {
            Some(t) => t,
            None => {
                let (v, shape) = self.take(&format!("ngram.L{l}")).ok_or_else(|| {
                    err(format!("layer {l}: no n-gram table (ngram.safetensors)"))
                })?;
                Table::from_f32(v, shape.first().copied().unwrap_or(0), dim)?
            }
        };
        if table.dim() != dim {
            return Err(err(format!(
                "layer {l}: n-gram rows of {}, expected {dim}",
                table.dim()
            )));
        }
        let key = matrix(
            self.vec(&p("ple_key"), r * pd)?,
            r,
            pd,
            dtype,
            gpu,
            &p("ple_key"),
            fb,
        )?;
        let value = matrix(
            self.vec(&p("ple_value"), h * pd)?,
            h,
            pd,
            dtype,
            gpu,
            &p("ple_value"),
            fb,
        )?;
        Ok(Some(Ple {
            key: lin(key, gpu, &p("ple_key"), fb),
            value: lin(value, gpu, &p("ple_value"), fb),
            nkey: self.norm_of(&p("ple_nkey"), r, shift)?,
            nquery: self.norm_of(&p("ple_nquery"), r, shift)?,
            nconv: self.norm_of(&p("ple_nconv"), r, shift)?,
            conv: self.vec(&p("ple_conv"), r * q.ple_kernel)?,
            table,
            hash: Hash::new(q, cfg.vocab, index),
        }))
    }

    fn delta(
        &mut self,
        cfg: &Config,
        l: usize,
        dtype: Dtype,
        fb: &mut Vec<String>,
    ) -> Result<Mixer> {
        let h = cfg.hidden;
        let p = |k: &str| format!("L{l}.{k}");
        let (ch, vh, vd) = (cfg.lin_conv(), cfg.lin_v_heads, cfg.lin_v_dim);
        let mut inp = self.vec(&p("wqkv"), ch * h)?;
        inp.extend(self.vec(&p("wz"), vh * vd * h)?);
        let mut ab = self.vec(&p("wb"), vh * h)?;
        ab.extend(self.vec(&p("wa"), vh * h)?);
        let ab = Matrix::from_f32(Store::from_vec(ab), 2 * vh, h, Dtype::F32)
            .map_err(|x| err(format!("{}: {x}", p("wb"))))?;
        Ok(Mixer::Delta(Delta {
            in_proj: matrix(inp, ch + vh * vd, h, dtype, None, &p("wqkv_z"), fb)?,
            ab,
            wout: matrix(
                self.vec(&p("wout"), h * vh * vd)?,
                h,
                vh * vd,
                dtype,
                None,
                &p("wout"),
                fb,
            )?,
            conv: self.vec(&p("conv"), ch * cfg.conv_kernel)?,
            neg_a: self
                .vec(&p("A_log"), vh)?
                .into_iter()
                .map(|x| -x.exp())
                .collect(),
            dt_bias: self.vec(&p("dt_bias"), vh)?,
            norm: self.vec(&p("lin_norm"), vd)?,
        }))
    }

    /// Builds every matrix not built yet at `dtype` (a matrix whose columns don't fit the format's
    /// blocks falls back to q8_0, then fp32, and is listed in Model::fallbacks). `shift`:
    /// zero-centered norms (arch norm_shift) are applied to every norm weight here.
    pub fn build(mut self, cfg: Config, dtype: Dtype, shift: f32) -> Result<Model> {
        while self.done.len() < cfg.layers {
            self.build_layer(&cfg, dtype, shift)?;
        }
        let (h, v) = (cfg.hidden, cfg.vocab);
        let mut fb = std::mem::take(&mut self.fb);
        let embed = self.vec("embed", v * h)?;
        let (norm, mix) = if cfg.qwen4.is_some() {
            (
                Vec::new(),
                Some(self.hc(&cfg, "mixer.", false, dtype, shift, &mut fb)?),
            )
        } else {
            (self.norm_of("norm", h, shift)?, None)
        };
        let lm = match self.take("lm_head") {
            Some((w, _)) => w,
            None => embed.clone(),
        };
        let gpu = self.gpu.clone();
        let lm_head = lin(
            matrix(lm, v, h, dtype, gpu.as_ref(), "lm_head", &mut fb)?,
            gpu.as_ref(),
            "lm_head",
            &mut fb,
        );
        let inv_freq = self.vec("inv_freq", cfg.rotary_dim / 2)?;
        let rope_scale = self.take("rope_scale").map(|(x, _)| x[0]).unwrap_or(1.0);
        let v4 = match &cfg.dsv4 {
            Some(_) => Some(Box::new(self.v4_head(&cfg)?)),
            None => None,
        };
        let vision = match &cfg.vision {
            Some(v) => Some(self.vision(v, dtype, gpu.as_ref(), &mut fb)?),
            None => None,
        };
        Ok(Model {
            cfg,
            dtype,
            embed,
            norm,
            mix,
            lm_head,
            inv_freq,
            rope_scale,
            layers: self.done,
            fallbacks: fb,
            gpu_attn: crate::attn_gpu::GpuAttn::new(gpu.clone()),
            gpu,
            vision,
            v4,
            mtp: None,
        })
    }
}

/// The dtype the router is built at: Q8_0 interleaved for ggml's packed GEMV when the dense
/// precision is a ggml format and this CPU can interleave the router's shape (Q8_0 is the one
/// ggml format that needs no importance matrix); otherwise FP32 -- a routing decision is the
/// model's, not a speed trade.
fn router_dtype(dtype: Dtype, e: usize, h: usize) -> Dtype {
    if dtype.ggml().is_some() && brahma_kernels::q8_0_repacks(e, h) {
        Dtype::Q8_0
    } else {
        Dtype::F32
    }
}

/// [n][k] FP32 rows at `dtype`, or the first of q8_0, fp32 whose blocks fit k. For a GPU, INT8
/// is built as Q8_0 (no GPU kernel for qkern's blocks).
pub(crate) fn matrix(
    w: Vec<f32>,
    n: usize,
    k: usize,
    dtype: Dtype,
    gpu: Option<&Gpu>,
    name: &str,
    fb: &mut Vec<String>,
) -> Result<Matrix> {
    let dtype = if gpu.is_some() && dtype == Dtype::Int8 {
        Dtype::Q8_0
    } else {
        dtype
    };
    let mut last = String::new();
    for (i, d) in [dtype, Dtype::Q8_0, Dtype::F32].into_iter().enumerate() {
        if i > 0 && d == dtype {
            continue;
        }
        let fits = match d {
            Dtype::Int8 => n % brahma_kernels::kq8::RG == 0 && k % brahma_kernels::kq8::QB == 0,
            Dtype::F32 | Dtype::F16 | Dtype::Bf16 => true,
            // ggml formats convert activations in whole blocks of the activation type as well
            _ => k % 256 == 0 || (d == Dtype::Q8_0 && k % 32 == 0),
        };
        if !fits {
            last = format!("{} does not fit {n}x{k}", d.name());
            continue;
        }
        match Matrix::from_f32(Store::from_vec(w.clone()), n, k, d) {
            Ok(m) => {
                if i > 0 {
                    fb.push(format!("{name}: {} ({last})", d.name()));
                }
                return Ok(m);
            }
            Err(e) => last = e.to_string(),
        }
    }
    Err(err(format!("{name}: {last}")))
}

/// `m` on the GPU if there is one and it takes it; on the CPU (noted in `fb`) otherwise.
pub(crate) fn lin(m: Matrix, gpu: Option<&Gpu>, name: &str, fb: &mut Vec<String>) -> Lin {
    let Some(g) = gpu else {
        return Lin::Cpu(m);
    };
    match DevMatrix::new(g, &m) {
        Ok(d) => Lin::Gpu(d),
        Err(e) => {
            fb.push(format!("{name}: on the CPU ({e})"));
            Lin::Cpu(m)
        }
    }
}

pub(crate) fn block(
    b: &mut Builder,
    pre: &str,
    h: usize,
    eps: f32,
    dtype: Dtype,
    gpu: Option<&Gpu>,
    fb: &mut Vec<String>,
) -> Result<Block> {
    let (up, us) = b.need(&format!("{pre}.up"))?;
    let ffn = us[0];
    let glu = b.t.contains_key(&format!("{pre}.gate"));
    let gu = if glu {
        let mut g = b.vec(&format!("{pre}.gate"), ffn * h)?;
        g.extend(up);
        matrix(g, 2 * ffn, h, dtype, gpu, &format!("{pre}.gate_up"), fb)?
    } else {
        matrix(up, ffn, h, dtype, gpu, &format!("{pre}.up"), fb)?
    };
    let down = matrix(
        b.vec(&format!("{pre}.down"), h * ffn)?,
        h,
        ffn,
        dtype,
        gpu,
        &format!("{pre}.down"),
        fb,
    )?;
    let norm = b.opt_vec(&format!("{pre}.norm"), h)?.map(|n| (n, eps));
    let body = match gpu {
        None => Body::Cpu { gu, down },
        Some(g) => {
            let nr = norm.as_ref().map(|(w, e)| (w.as_slice(), *e));
            match DevFfn::new(g, &gu, &down, glu, nr) {
                Ok(d) => Body::Gpu(Box::new(d)),
                Err(e) => {
                    fb.push(format!("{pre}: on the CPU ({e})"));
                    Body::Cpu { gu, down }
                }
            }
        }
    };
    Ok(Block {
        body,
        glu,
        ffn,
        norm,
    })
}

/// SiLU(gate) * up, gate and up clamped by `limit` first (0: none).
fn glu(g: f32, u: f32, limit: f32) -> f32 {
    let (g, u) = brahma_kernels::conv::clamp_glu(g, u, limit);
    brahma_kernels::conv::silu_mul(g, u)
}

impl Block {
    /// The intermediate activations of one row x [H]: silu(gate) * up, or relu(up)^2 [ffn].
    /// A block on the GPU runs as one device graph with no intermediate kept, so it has none to give.
    pub fn act(&self, x: &[f32], opts: &Opts) -> Result<Vec<f32>> {
        let Body::Cpu { gu, .. } = &self.body else {
            return Err(err(
                "a GPU FFN block keeps no intermediate activations (probe with --gpu cpu)",
            ));
        };
        let mut t = vec![0f32; gu.n];
        brahma_kernels::linear(gu, x, 1, &mut t, opts).map_err(|e| err(e.to_string()))?;
        let f = self.ffn;
        Ok(if self.glu {
            (0..f)
                .map(|j| glu(t[j], t[f + j], opts.swiglu_limit))
                .collect()
        } else {
            t[..f].iter().map(|v| v.max(0.0) * v.max(0.0)).collect()
        })
    }

    /// out [m][H] = block(x [m][H]). A GPU block has no SwiGLU clamp (a clamped model's blocks are
    /// built on the CPU).
    pub fn run(&self, x: &[f32], m: usize, out: &mut [f32], opts: &Opts) -> Result<()> {
        let (gu, down) = match &self.body {
            Body::Cpu { gu, down } => (gu, down),
            Body::Gpu(d) => {
                return device::run_ffns(&mut [device::FfnJob { ffn: d, x, m, out }])
                    .map_err(|e| err(e.to_string()));
            }
        };
        let mut t = vec![0f32; m * gu.n];
        brahma_kernels::linear(gu, x, m, &mut t, opts).map_err(|e| err(e.to_string()))?;
        let f = self.ffn;
        let mut a = vec![0f32; m * f];
        for r in 0..m {
            let row = &t[r * gu.n..(r + 1) * gu.n];
            let dst = &mut a[r * f..(r + 1) * f];
            if self.glu {
                for j in 0..f {
                    dst[j] = glu(row[j], row[f + j], opts.swiglu_limit);
                }
            } else {
                for j in 0..f {
                    let v = row[j].max(0.0);
                    dst[j] = v * v;
                }
            }
        }
        brahma_kernels::linear(down, &a, m, out, opts).map_err(|e| err(e.to_string()))?;
        if let Some((w, eps)) = &self.norm {
            for row in out.chunks_exact_mut(down.n) {
                crate::ops::rmsnorm_inplace(row, w, *eps);
            }
        }
        Ok(())
    }

    pub fn nbytes(&self) -> usize {
        match &self.body {
            Body::Cpu { gu, down } => gu.nbytes() + down.nbytes(),
            Body::Gpu(d) => d.nbytes(),
        }
    }
}

impl Model {
    /// Puts or removes routed expert e of layer l (None: computed elsewhere).
    pub fn set_expert(&self, l: usize, e: usize, x: Option<Arc<Expert>>) -> Result<()> {
        let layer = self
            .layers
            .get(l)
            .ok_or_else(|| err(format!("layer {l} of {}", self.layers.len())))?;
        let Ffn::Moe(moe) = &layer.ffn else {
            return Err(err(format!("layer {l} has no routed experts")));
        };
        if let Some(ex) = &x {
            if ex.hidden != self.cfg.hidden {
                return Err(err(format!(
                    "expert hidden {} for a {} model",
                    ex.hidden, self.cfg.hidden
                )));
            }
        }
        let mut g = moe.experts.write().unwrap_or_else(|p| p.into_inner());
        let n = g.len();
        *g.get_mut(e)
            .ok_or_else(|| err(format!("expert {e} of {n}")))? = x;
        moe.hot.forget(e); // a GPU copy was of the expert held before
        Ok(())
    }

    /// Which of layer `l`'s experts this model holds (computes in-process).
    pub fn held(&self, l: usize) -> Result<Vec<bool>> {
        let layer = self
            .layers
            .get(l)
            .ok_or_else(|| err(format!("layer {l} of {}", self.layers.len())))?;
        let Ffn::Moe(moe) = &layer.ffn else {
            return Err(err(format!("layer {l} has no routed experts")));
        };
        let g = moe.experts.read().unwrap_or_else(|p| p.into_inner());
        Ok(g.iter().map(Option::is_some).collect())
    }

    /// Bytes of dense weights held.
    pub fn nbytes(&self) -> usize {
        let mut n = self.embed.len() * 4
            + self.lm_head.nbytes()
            + self.vision.as_ref().map_or(0, |v| v.nbytes())
            + self.mtp.as_ref().map_or(0, |m| m.nbytes());
        for l in &self.layers {
            n += match &l.mixer {
                Mixer::Attn(a) => a.qkv.nbytes() + a.wo.nbytes(),
                Mixer::Delta(d) => d.in_proj.nbytes() + d.ab.nbytes() + d.wout.nbytes(),
                Mixer::V4(a) => a.nbytes(),
            };
            n += l.v4.as_ref().map_or(0, |x| x.nbytes());
            n += match &l.ffn {
                Ffn::Mlp(b) => b.nbytes(),
                Ffn::Moe(m) => m.router.nbytes() + m.shared.as_ref().map_or(0, Block::nbytes),
            };
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The router rides the packed GEMV when this CPU can interleave Q8_0 for its shape and the
    /// dense precision is a ggml one; every other combination keeps FP32 -- a routing decision
    /// is the model's, not a speed trade.
    #[test]
    fn the_router_rides_the_packed_gemv_when_it_can_be_interleaved() {
        let repacks = brahma_kernels::q8_0_repacks(32, 1024);
        for dt in [Dtype::Q8_0, Dtype::Q4K] {
            assert_eq!(
                router_dtype(dt, 32, 1024),
                if repacks { Dtype::Q8_0 } else { Dtype::F32 },
                "{}",
                dt.name()
            );
        }
        assert_eq!(router_dtype(Dtype::Q8_0, 6, 256), Dtype::F32); // 6 rows never interleave
        for dt in [Dtype::F32, Dtype::F16, Dtype::Bf16, Dtype::Int8] {
            assert_eq!(router_dtype(dt, 32, 1024), Dtype::F32);
        }
    }
}
