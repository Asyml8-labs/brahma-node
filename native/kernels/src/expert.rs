// SPDX-License-Identifier: AGPL-3.0-only
//! SwiGLU and ReLU² experts and the one-call-per-layer runner.
//!
//! A SwiGLU expert is a fused gate+up matrix `gu` [2F][H] (gate rows, then up rows) and `down`
//! [H][F]: y = down(SiLU(gate x) * up x). SiLU * up is computed in FP32. A ReLU² expert (Amazon
//! Ergo, expert file version 2) has only up [F][H] in `gu` and an output norm:
//! y = RMSNorm_eps(down(relu(up x)²)) * norm, the activation and the norm in FP32. The down projection's input is
//! then prepared for its own weight form: kept FP32 (FP32/FP16 weights), rounded to BF16 (BF16), or
//! quantized to Q8 (INT8), the rounding points of the torch and qkern paths.
//!
//! `run_layer` computes every (expert, rows) job of a layer in three parallel phases on one pool:
//! prepare inputs; gate+up, SiLU * up and the down input's preparation, split over FFN columns;
//! down, split over hidden columns. Tasks of all jobs share each phase, so a decode step's few
//! one-row experts and a prefill's large ones both fill the threads.

use crate::conv::{clamp_glu, silu_mul};
use crate::cpu::Features;
use crate::matrix::{Dtype, Matrix, Prep, PrepKind, Weights};
use crate::pool;
use crate::store::{shape_err, OutPtr, Result, Store};

pub struct Expert {
    /// The same expert on a GPU (`to_gpu`), where a job of at least the GPU's min_rows runs.
    /// Declared first so it drops before the matrices it may read in place.
    pub dev: Option<Box<crate::device::DevFfn>>,
    pub hidden: usize,
    pub ffn: usize,
    pub gu: Matrix,
    pub down: Matrix,
    pub act: Act,
}

/// The expert's activation.
pub enum Act {
    /// SiLU(gate) * up; `gu` holds gate then up rows.
    SwiGlu,
    /// relu(up)², then the output RMS-normalised with eps and scaled by `norm` [H].
    Relu2 { norm: Vec<f32>, eps: f32 },
}

/// How to run: worker threads, which CPU features the kernels may use, the least work (in
/// multiply-adds) worth a task of its own, and whether rows may go four at a time through ggml's
/// GEMM. Only `gemm` changes a result's bits: with it a row's last bits depend on the rows beside
/// it (use it for prompts; decode steps keep it off so each row is its one-row result).
/// `swiglu_limit` > 0 clamps every SwiGLU expert's gate to <= limit and its up to [-limit, limit]
/// before SiLU(gate) * up (DeepSeek-V4's arch.swiglu_limit); such jobs stay on the CPU.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub threads: usize,
    pub features: Features,
    pub min_task_macs: f64,
    pub gemm: bool,
    pub swiglu_limit: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            threads: 1,
            features: Features::detect(),
            min_task_macs: MIN_TASK_MACS,
            gemm: false,
            swiglu_limit: 0.0,
        }
    }
}

impl Opts {
    pub fn threads(threads: usize) -> Self {
        Opts {
            threads: threads.max(1),
            ..Opts::default()
        }
    }
}

impl Expert {
    pub fn new(gu: Matrix, down: Matrix) -> Result<Expert> {
        let (hidden, f2) = (gu.k, gu.n);
        if f2 % 2 != 0 {
            return shape_err(format!("gate+up has {f2} rows (odd)"));
        }
        let ffn = f2 / 2;
        if let Weights::Ggml { dtype, .. } = &down.w {
            if ffn % dtype.k_block().max(down.prep_block()) != 0 {
                return shape_err(format!(
                    "{} down needs ffn in whole blocks, got {ffn}",
                    dtype.name()
                ));
            }
        }
        if matches!(gu.w, Weights::Q8 { .. }) && ffn % 4 != 0 {
            return shape_err(format!(
                "int8 gate+up needs ffn in multiples of 4, got {ffn}"
            ));
        }
        if down.n != hidden || down.k != ffn {
            return shape_err(format!(
                "down is {}x{}, expected {hidden}x{ffn}",
                down.n, down.k
            ));
        }
        Ok(Expert {
            dev: None,
            hidden,
            ffn,
            gu,
            down,
            act: Act::SwiGlu,
        })
    }

    /// A ReLU² expert: up [F][H], down [H][F], the output norm's weight [H] and epsilon.
    pub fn new_relu2(up: Matrix, down: Matrix, norm: Vec<f32>, eps: f32) -> Result<Expert> {
        let (hidden, ffn) = (up.k, up.n);
        if let Weights::Ggml { dtype, .. } = &down.w {
            if ffn % dtype.k_block().max(down.prep_block()) != 0 {
                return shape_err(format!(
                    "{} down needs ffn in whole blocks, got {ffn}",
                    dtype.name()
                ));
            }
        }
        if matches!(up.w, Weights::Q8 { .. } | Weights::F32KMajor(_)) {
            return shape_err("ReLU² experts take row-major or ggml weights".to_string());
        }
        if down.n != hidden || down.k != ffn || norm.len() != hidden {
            return shape_err(format!(
                "down is {}x{} and norm {}, expected {hidden}x{ffn} and {hidden}",
                down.n,
                down.k,
                norm.len()
            ));
        }
        if !(eps.is_finite() && eps >= 0.0) || norm.iter().any(|v| !v.is_finite()) {
            return shape_err("ReLU² norm weight and epsilon must be finite".to_string());
        }
        Ok(Expert {
            dev: None,
            hidden,
            ffn,
            gu: up,
            down,
            act: Act::Relu2 { norm, eps },
        })
    }

    /// Rows of `gu`: 2F for SwiGLU (gate and up), F for ReLU² (up).
    fn gu_rows(&self) -> usize {
        self.gu.n
    }

    /// From an expert file's FP16 tensors (gu [2F][H], down [H][F], row-major) at `dtype`.
    pub fn from_f16(
        gu: Store<u16>,
        down: Store<u16>,
        hidden: usize,
        ffn: usize,
        dtype: Dtype,
    ) -> Result<Expert> {
        Expert::new(
            Matrix::from_f16(gu, 2 * ffn, hidden, dtype)?,
            Matrix::from_f16(down, hidden, ffn, dtype)?,
        )
    }

    pub fn dtype(&self) -> Dtype {
        self.gu.dtype()
    }

    /// Puts a copy of this expert on `gpu` (in place, no copy, on a GPU sharing host memory).
    /// INT8 experts can't go (no GPU kernel for qkern's blocks): load Q8_0 for a GPU host.
    pub fn to_gpu(&mut self, gpu: &crate::device::Gpu) -> Result<()> {
        if gpu.shares_memory() {
            // one copy for both: plain rows, which the GPU reads in place and the CPU's vec_dot runs
            self.gu.uninterleave();
            self.down.uninterleave();
        }
        let (glu, norm) = match &self.act {
            Act::SwiGlu => (true, None),
            Act::Relu2 { norm, eps } => (false, Some((norm.as_slice(), *eps))),
        };
        let d = crate::device::DevFfn::new(gpu, &self.gu, &self.down, glu, norm)?;
        self.dev = Some(Box::new(d));
        Ok(())
    }

    /// The same expert with BF16 matrices run through BFMMLA (inputs rounded to BF16) instead of
    /// widened; other dtypes are unchanged.
    pub fn into_bf16_mmla(self) -> Expert {
        Expert {
            dev: self.dev,
            hidden: self.hidden,
            ffn: self.ffn,
            gu: self.gu.into_bf16_mmla(),
            down: self.down.into_bf16_mmla(),
            act: self.act,
        }
    }

    /// The instructions this expert's kernels use with `f` (as Features::paths names them).
    pub fn path(&self, f: &Features) -> &'static str {
        match self.gu.w {
            Weights::Ggml { pk: Some(_), .. } => "ggml-repack",
            Weights::Ggml { .. } => "ggml",
            Weights::Bf16Mmla(_) if f.bf16 => "neon-bfmmla",
            Weights::Bf16Mmla(_) => "generic-bf16-rounded",
            _ => f
                .paths()
                .iter()
                .find(|(d, _)| *d == self.dtype().name())
                .map(|(_, p)| *p)
                .unwrap_or("generic"),
        }
    }

    pub fn nbytes(&self) -> usize {
        self.gu.nbytes() + self.down.nbytes()
    }

    /// Multiply-adds for one row.
    pub fn macs_per_row(&self) -> usize {
        (self.gu_rows() + self.ffn) * self.hidden
    }

    /// y [m][H] = expert(x [m][H]).
    pub fn forward(&self, x: &[f32], m: usize, out: &mut [f32], opts: &Opts) -> Result<()> {
        run_layer(
            &mut [Job {
                expert: self,
                x,
                m,
                out,
            }],
            opts,
        )
    }
}

/// One expert over some rows: x [m][H] in, out [m][H] written.
pub struct Job<'a> {
    pub expert: &'a Expert,
    pub x: &'a [f32],
    pub m: usize,
    pub out: &'a mut [f32],
}

struct State {
    p1: Prep,
    _h: Vec<f32>, // owned scratch, written through hp
    _a: Vec<f32>, // owned scratch, written through ap
    p2: Prep,
    hp: OutPtr,
    ap: OutPtr,
    out: OutPtr,
    x: *const f32,
    m: usize,
    fchunk: usize,
    hchunk: usize,
}

unsafe impl Send for State {}
unsafe impl Sync for State {}

/// The least work worth a task of its own. The pool's workers spin between regions (pool.rs), so
/// handing a task over is cheap, and a one-row matrix product is limited by
/// memory bandwidth, which grows with every core that streams weights. A larger floor (2M, set for a
/// pool that slept between regions) left a one-row Qwen3-30B attention projection on 4 or 5 threads
/// and a layer's experts in 16 tasks, so most of a 24- or 32-core machine sat idle during decode. At
/// 256K a one-row Qwen3-30B expert runs 1.5x faster on 4 cores (brahma-kbench, 21 Dec 2026).
pub const MIN_TASK_MACS: f64 = 256.0 * 1024.0;

fn round_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// Columns per task so that all jobs together give about `want` tasks.
fn chunk(cols: usize, align: usize, share: f64, want: usize) -> usize {
    if cols % align != 0 {
        return cols;
    }
    let n = ((want as f64 * share).round() as usize).max(1);
    round_up(cols.div_ceil(n), align).min(cols)
}

/// Every job of a layer, on `opts.threads` threads. Inputs and outputs are row-major FP32.
pub fn run_layer(jobs: &mut [Job<'_>], opts: &Opts) -> Result<()> {
    // jobs whose expert is on a GPU and has enough rows there go as one device graph (the device
    // graph has no SwiGLU clamp)
    let on_gpu = |j: &Job<'_>| {
        opts.swiglu_limit <= 0.0
            && j.expert
                .dev
                .as_ref()
                .is_some_and(|d| j.m > 0 && j.m >= d.gpu().min_rows())
    };
    if jobs.iter().any(on_gpu) {
        let (mut gpu, mut cpu) = (Vec::new(), Vec::new());
        for j in jobs.iter_mut() {
            if on_gpu(j) {
                gpu.push(crate::device::FfnJob {
                    ffn: j.expert.dev.as_ref().unwrap(),
                    x: j.x,
                    m: j.m,
                    out: &mut *j.out,
                });
            } else {
                cpu.push(Job {
                    expert: j.expert,
                    x: j.x,
                    m: j.m,
                    out: &mut *j.out,
                });
            }
        }
        crate::device::run_ffns(&mut gpu)?;
        return run_layer_cpu(&mut cpu, opts);
    }
    run_layer_cpu(jobs, opts)
}

fn run_layer_cpu(jobs: &mut [Job<'_>], opts: &Opts) -> Result<()> {
    for (i, j) in jobs.iter().enumerate() {
        let hdim = j.expert.hidden;
        if j.x.len() != j.m * hdim || j.out.len() != j.m * hdim {
            return shape_err(format!(
                "job {i}: {} input and {} output floats for {} rows of {hdim}",
                j.x.len(),
                j.out.len(),
                j.m
            ));
        }
    }
    let f = &opts.features;
    let lim = opts.swiglu_limit;
    let threads = opts.threads.clamp(1, pool::MAX_THREADS);
    let total: f64 = jobs
        .iter()
        .map(|j| (j.m * j.expert.macs_per_row()) as f64)
        .sum::<f64>()
        .max(1.0);
    // Aim for 4 tasks a thread, none smaller than MIN_TASK_MACS.
    let want = if threads == 1 {
        1
    } else {
        (threads * 4).min(((total / opts.min_task_macs.max(1.0)) as usize).max(1))
    };

    let states: Vec<State> = jobs
        .iter_mut()
        .filter(|j| j.m > 0)
        .map(|j| {
            let e = j.expert;
            let (m, hd, ff) = (j.m, e.hidden, e.ffn);
            let share = (m * e.macs_per_row()) as f64 / total;
            let falign = match &e.down.w {
                Weights::Q8 { .. } => 32,
                Weights::Ggml { .. } => e.down.prep_block().max(e.gu.col_align()),
                _ => e.gu.col_align(),
            };
            let mut p1 = Prep::new(&e.gu, m, opts.gemm);
            p1.x = j.x.as_ptr();
            p1.ldx = hd;
            let mut h = vec![0f32; m * e.gu_rows()];
            let mut a = vec![0f32; m * ff];
            let mut p2 = Prep::new(&e.down, m, opts.gemm);
            p2.x = a.as_mut_ptr();
            p2.ldx = ff;
            let hp = OutPtr(h.as_mut_ptr());
            let ap = OutPtr(a.as_mut_ptr());
            State {
                p1,
                _h: h,
                _a: a,
                p2,
                hp,
                ap,
                out: OutPtr(j.out.as_mut_ptr()),
                x: j.x.as_ptr(),
                m,
                fchunk: chunk(ff, falign, share, want),
                hchunk: chunk(hd, e.down.col_align(), share, want),
            }
        })
        .collect();
    let experts: Vec<&Expert> = jobs.iter().filter(|j| j.m > 0).map(|j| j.expert).collect();

    // Phase 1: prepare inputs (BF16 packing, Q8 quantization; FP32 is used as it is).
    let prep_jobs: Vec<usize> = (0..states.len())
        .filter(|&i| states[i].p1.kind != PrepKind::F32)
        .collect();
    pool::for_each(threads, prep_jobs.len(), |t| {
        let i = prep_jobs[t];
        let (s, e) = (&states[i], experts[i]);
        unsafe { s.p1.fill(s.x, e.hidden, s.m, e.hidden, 0, e.hidden) };
    });

    // Phase 2: gate and up for FFN columns [c0, c1), SiLU(gate) * up, the down input's preparation.
    let mut tasks: Vec<(usize, usize)> = Vec::new();
    for (i, s) in states.iter().enumerate() {
        let ff = experts[i].ffn;
        let mut c = 0;
        while c < ff {
            tasks.push((i, c));
            c += s.fchunk;
        }
    }
    pool::for_each(threads, tasks.len(), |t| {
        let (i, c0) = tasks[t];
        let (s, e) = (&states[i], experts[i]);
        let ff = e.ffn;
        let c1 = (c0 + s.fchunk).min(ff);
        unsafe {
            match e.act {
                Act::SwiGlu => {
                    e.gu.run(&s.p1, s.m, c0, c1, s.hp.0, 2 * ff, f);
                    e.gu.run(&s.p1, s.m, ff + c0, ff + c1, s.hp.0, 2 * ff, f);
                    for r in 0..s.m {
                        let hr = s.hp.0.add(r * 2 * ff);
                        let ar = s.ap.0.add(r * ff);
                        for c in c0..c1 {
                            let (g, u) = clamp_glu(*hr.add(c), *hr.add(ff + c), lim);
                            *ar.add(c) = silu_mul(g, u);
                        }
                    }
                }
                Act::Relu2 { .. } => {
                    e.gu.run(&s.p1, s.m, c0, c1, s.hp.0, ff, f);
                    for r in 0..s.m {
                        let hr = s.hp.0.add(r * ff);
                        let ar = s.ap.0.add(r * ff);
                        for c in c0..c1 {
                            let v = (*hr.add(c)).max(0.0);
                            *ar.add(c) = v * v;
                        }
                    }
                }
            }
            s.p2.fill(s.ap.0, ff, s.m, ff, c0, c1);
        }
    });

    // Phase 3: down for hidden columns [d0, d1).
    tasks.clear();
    for (i, s) in states.iter().enumerate() {
        let hd = experts[i].hidden;
        let mut d = 0;
        while d < hd {
            tasks.push((i, d));
            d += s.hchunk;
        }
    }
    pool::for_each(threads, tasks.len(), |t| {
        let (i, d0) = tasks[t];
        let (s, e) = (&states[i], experts[i]);
        let d1 = (d0 + s.hchunk).min(e.hidden);
        unsafe { e.down.run(&s.p2, s.m, d0, d1, s.out.0, e.hidden, f) };
    });

    // Phase 4 (ReLU² experts): each output row RMS-normalised and scaled, in FP32.
    let norm_rows: Vec<(usize, usize)> = (0..states.len())
        .filter(|&i| matches!(experts[i].act, Act::Relu2 { .. }))
        .flat_map(|i| (0..states[i].m).map(move |r| (i, r)))
        .collect();
    pool::for_each(threads, norm_rows.len(), |t| {
        let (i, r) = norm_rows[t];
        let (s, e) = (&states[i], experts[i]);
        if let Act::Relu2 { norm, eps } = &e.act {
            let hd = e.hidden;
            let y = unsafe { std::slice::from_raw_parts_mut(s.out.0.add(r * hd), hd) };
            let ms = y.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / hd as f64;
            let scale = (1.0 / (ms + *eps as f64).sqrt()) as f32;
            for (v, w) in y.iter_mut().zip(norm) {
                *v = *v * scale * w;
            }
        }
    });
    drop(states);
    Ok(())
}

/// Input floats worth a thread of their own when `fill` splits them.
const FILL_TASK: usize = 16 * 1024;

/// Prepares every column of the input rows `x` [m][k], split over the threads when there are enough.
fn fill(w: &Matrix, p: &Prep, x: &[f32], m: usize, threads: usize) {
    if p.kind == PrepKind::F32 {
        return; // used as they are
    }
    let tasks = (m * w.k / FILL_TASK).clamp(1, threads);
    let step = chunk(w.k, w.prep_block().max(4), 1.0, tasks);
    pool::for_each(threads, w.k.div_ceil(step), |t| {
        let c0 = t * step;
        // SAFETY: `x` holds m rows of k floats, and each task prepares its own columns
        unsafe { p.fill(x.as_ptr(), w.k, m, w.k, c0, (c0 + step).min(w.k)) }
    });
}

/// y [m][n] = x [m][k] @ W^T for one matrix, columns split over the threads.
pub fn linear(w: &Matrix, x: &[f32], m: usize, out: &mut [f32], opts: &Opts) -> Result<()> {
    if x.len() != m * w.k || out.len() != m * w.n {
        return shape_err(format!(
            "{} input and {} output floats for {m} rows through a {}x{} matrix",
            x.len(),
            out.len(),
            w.n,
            w.k
        ));
    }
    if m == 0 {
        return Ok(());
    }
    let threads = opts.threads.clamp(1, pool::MAX_THREADS);
    let macs = (m * w.n * w.k) as f64;
    let want = if threads == 1 {
        1
    } else {
        (threads * 4).min(((macs / opts.min_task_macs.max(1.0)) as usize).max(1))
    };
    let mut p = Prep::new(w, m, opts.gemm);
    p.x = x.as_ptr();
    p.ldx = w.k;
    fill(w, &p, x, m, threads);
    let step = chunk(w.n, w.col_align(), 1.0, want);
    let n_tasks = w.n.div_ceil(step);
    let o = OutPtr(out.as_mut_ptr());
    let f = opts.features;
    let p = &p;
    pool::for_each(threads, n_tasks, move |t| {
        let c0 = t * step;
        let c1 = (c0 + step).min(w.n);
        unsafe { w.run(p, m, c0, c1, o.ptr(), w.n, &f) };
    });
    Ok(())
}

/// out = x * rsqrt(mean(x^2) + eps) * w -- the engine's rmsnorm, bit for bit (its f32
/// accumulation and its v * r * g order included), so a fused product and an unfused one agree
/// on every value.
fn rmsnorm_row(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (v, (&xi, &g)) in out.iter_mut().zip(x.iter().zip(w)) {
        *v = xi * r * g;
    }
}

/// y [m][n] = rmsnorm(x, nw, eps) [m][k] @ W^T, the norm fused with the input preparation: a
/// ggml matrix's activation blocks are written straight from each normalised row, which stays
/// in cache while the row is quantised, and the caller's normalised-input buffer is never
/// written. Every other kind normalises into one internal buffer and runs its prep as `linear`
/// does. The prep is the same one `linear` runs, on the same values, and the norm is the
/// engine's rmsnorm bit for bit, so the results are exactly what rmsnorm-then-`linear` gives.
pub fn linear_normed(
    w: &Matrix,
    x: &[f32],
    nw: &[f32],
    eps: f32,
    m: usize,
    out: &mut [f32],
    opts: &Opts,
) -> Result<()> {
    if x.len() != m * w.k || out.len() != m * w.n {
        return shape_err(format!(
            "{} input and {} output floats for {m} rows through a {}x{} matrix",
            x.len(),
            out.len(),
            w.n,
            w.k
        ));
    }
    if nw.len() != w.k {
        return shape_err(format!(
            "{} norm weights for a {}x{} matrix",
            nw.len(),
            w.n,
            w.k
        ));
    }
    if m == 0 {
        return Ok(());
    }
    let threads = opts.threads.clamp(1, pool::MAX_THREADS);
    let macs = (m * w.n * w.k) as f64;
    let want = if threads == 1 {
        1
    } else {
        (threads * 4).min(((macs / opts.min_task_macs.max(1.0)) as usize).max(1))
    };
    let mut p = Prep::new(w, m, opts.gemm);
    // The normalised rows of a non-quantised kind, kept alive across the product: its input
    // points into this buffer. A ggml kind's prep wrote its blocks already; nothing to keep.
    let _rows: Vec<f32> = match p.kind {
        PrepKind::Ggml(t) => {
            // The GEMM's input in groups of four rows, then the rest one at a time -- the same
            // blocks `Prep::fill` writes, each from its normalised row in a scratch that stays
            // in cache while the row is quantised.
            let from = brahma_ggml_sys::traits_act(t);
            let k = w.k;
            let mut first = 0;
            unsafe {
                if let Some(q4) = p.quantize4 {
                    let mut tmp = vec![0f32; 4 * k];
                    let grp = 4 * p.grow;
                    for g in 0..p.groups {
                        for i in 0..4 {
                            rmsnorm_row(
                                &mut tmp[i * k..(i + 1) * k],
                                &x[(4 * g + i) * k..(4 * g + i + 1) * k],
                                nw,
                                eps,
                            );
                        }
                        q4(
                            tmp.as_ptr(),
                            p.g4p.add(g * grp) as *mut std::os::raw::c_void,
                            k as i64,
                        );
                    }
                    first = 4 * p.groups;
                }
                let mut scratch = vec![0f32; k];
                for r in first..m {
                    rmsnorm_row(&mut scratch, &x[r * k..(r + 1) * k], nw, eps);
                    from(
                        scratch.as_ptr(),
                        p.gp.add(r * p.grow) as *mut std::os::raw::c_void,
                        k as i64,
                    );
                }
            }
            p.x = x.as_ptr();
            p.ldx = k;
            Vec::new()
        }
        _ => {
            // Not a quantised kind: one buffer of normalised rows, as the unfused path's input.
            let mut rows = vec![0f32; m * w.k];
            for r in 0..m {
                rmsnorm_row(
                    &mut rows[r * w.k..(r + 1) * w.k],
                    &x[r * w.k..(r + 1) * w.k],
                    nw,
                    eps,
                );
            }
            p.x = rows.as_ptr();
            p.ldx = w.k;
            fill(w, &p, &rows, m, threads);
            rows
        }
    };
    let step = chunk(w.n, w.col_align(), 1.0, want);
    let n_tasks = w.n.div_ceil(step);
    let o = OutPtr(out.as_mut_ptr());
    let f = opts.features;
    let p = &p;
    pool::for_each(threads, n_tasks, move |t| {
        let c0 = t * step;
        let c1 = (c0 + step).min(w.n);
        unsafe { w.run(p, m, c0, c1, o.ptr(), w.n, &f) };
    });
    Ok(())
}
