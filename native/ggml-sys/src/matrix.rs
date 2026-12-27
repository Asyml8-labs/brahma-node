// SPDX-License-Identifier: AGPL-3.0-only
//! Matrix products and attention over long sequences on the CPU, as ggml custom ops. ggml's own
//! read the weights where they lie, a row far from the next, and widen FP16 ones again at every
//! use. Here a piece of the weights that fits the second cache is widened and laid out in the order
//! the processor reads it, once, and used for every row.
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::backend::T;
use crate::graph::{ggml_get_data, Tp};
use crate::{ggml_cpu_fp16_to_fp32, GGML_TYPE_F16, GGML_TYPE_F32};

/// How many inputs and panels of results go together: these packed weights fit the second cache.
const INS: usize = 512;
const PANELS: usize = 8;
/// The fewest rows of a product that pay for packing its weights; below, ggml's own is as fast.
const LEAST: i64 = 512;

/// The innermost loop: R rows of x (each `INS` from the last) times a panel of C results.
pub(crate) struct Kernel<const R: usize, const C: usize> {
    /// x, the panel, how many inputs
    run: unsafe fn(*const f32, *const f32, usize) -> [[f32; C]; R],
}

/// Work that ggml's threads share: each takes the next piece until there are none.
pub(crate) trait Job: Sized + 'static {
    unsafe fn work<const R: usize, const C: usize>(
        &self,
        y: *mut f32,
        threads: usize,
        k: Kernel<R, C>,
    );
}

/// Runs the job `data` with the best kernel this processor has.
pub(crate) unsafe extern "C" fn run<J: Job>(dst: Tp, _: c_int, threads: c_int, data: *mut c_void) {
    let (job, threads) = (&*(data as *const J), threads as usize);
    let y = ggml_get_data(dst) as *mut f32;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return x86::with_avx512(job, y, threads);
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return x86::with_avx2(job, y, threads);
        }
    }
    #[cfg(target_arch = "aarch64")]
    job.work::<8, 8>(y, threads, Kernel { run: block_neon });
    #[cfg(not(target_arch = "aarch64"))]
    job.work::<4, 8>(y, threads, Kernel { run: block_any })
}

/// Each row of x times wᵀ.
pub(crate) struct Product {
    next: AtomicUsize,
    w: Tp,
    half: bool,
    x: Tp,
    ins: usize,
    outs: usize,
    rows: usize,
}

impl Product {
    /// Weights `w` [in, out] times `x` [in, rows..], both without gaps, where that suits this file.
    pub(crate) fn new(w: T, x: T) -> Option<Box<Product>> {
        let rows = x.dim(1) * x.dim(2) * x.dim(3);
        let fits = (w.ty() == GGML_TYPE_F32 || w.ty() == GGML_TYPE_F16)
            && x.ty() == GGML_TYPE_F32
            && w.dim(2) * w.dim(3) == 1
            && w.dim(1) >= 16
            && rows >= LEAST;
        fits.then(|| {
            Box::new(Product {
                next: AtomicUsize::new(0),
                w: w.0,
                half: w.ty() == GGML_TYPE_F16,
                x: x.0,
                ins: w.dim(0) as usize,
                outs: w.dim(1) as usize,
                rows: rows as usize,
            })
        })
    }
}

impl Job for Product {
    #[inline(always)]
    unsafe fn work<const R: usize, const C: usize>(
        &self,
        y: *mut f32,
        threads: usize,
        kernel: Kernel<R, C>,
    ) {
        let (w, x) = (ggml_get_data(self.w), ggml_get_data(self.x) as *const f32);
        // a few pieces for each thread, so that none waits long for the last: cut across the
        // results, then along the rows, but not so short that the packing isn't repaid
        let step = PANELS * C;
        let groups = self.outs.div_ceil(step);
        let bands = (threads * 3).div_ceil(groups).min(self.rows / 256).max(1);
        let band = self.rows.div_ceil(bands).next_multiple_of(R);
        let mut packed = vec![[0.0f32; C]; PANELS * INS];
        let mut wide = [0.0f32; INS];
        loop {
            let piece = self.next.fetch_add(1, Ordering::Relaxed);
            let (first, from) = (piece % groups * step, piece / groups * band);
            if from >= self.rows {
                break;
            }
            let (outs, rows) = (step.min(self.outs - first), band.min(self.rows - from));
            for cut in (0..self.ins).step_by(INS) {
                let n = INS.min(self.ins - cut);
                for o in 0..outs {
                    let at = (first + o) * self.ins + cut;
                    if self.half {
                        let from = (w as *const u16).add(at);
                        ggml_cpu_fp16_to_fp32(from, wide.as_mut_ptr(), n as i64);
                    } else {
                        let from = (w as *const f32).add(at);
                        std::ptr::copy_nonoverlapping(from, wide.as_mut_ptr(), n);
                    }
                    lay(&mut packed[o / C * INS..][..n], o % C, &wide);
                }
                let x = (x.add(from * self.ins + cut), self.ins);
                let y = (y.add(from * self.outs + first), self.outs);
                times(&kernel, &packed, INS, x, y, [rows, n, outs], cut == 0);
            }
        }
    }
}

/// Where a tensor's rows are: the first, and the steps along axes 1 to 3 in numbers.
#[derive(Clone, Copy)]
struct Rows(Tp, [usize; 3]);

impl Rows {
    fn of(t: T) -> Option<Rows> {
        let nb = t.steps();
        (t.ty() == GGML_TYPE_F32 && nb[0] == 4)
            .then(|| Rows(t.0, [nb[1], nb[2], nb[3]].map(|b| b / 4)))
    }

    /// The first row of head `h` of picture `n`.
    unsafe fn head(&self, h: usize, n: usize) -> *const f32 {
        (ggml_get_data(self.0) as *const f32).add(h * self.1[1] + n * self.1[2])
    }
}

/// softmax(q·kᵀ/√d + mask)·v for each head.
pub(crate) struct Attention {
    next: AtomicUsize,
    q: Rows,
    k: Rows,
    v: Rows,
    mask: Option<Tp>,
    d: usize,
    tokens: usize,
    context: usize,
    heads: usize,
    n: usize,
}

impl Attention {
    /// q [d, tokens, heads, n], k and v [d, context, heads, n], mask [context, tokens] in FP16.
    pub(crate) fn new(q: T, k: T, v: T, mask: Option<T>) -> Option<Box<Attention>> {
        let one = |m: T| m.ty() == GGML_TYPE_F16 && m.dim(2) * m.dim(3) == 1 && m.steps()[0] == 2;
        let alike = (2..4).all(|i| q.dim(i) == k.dim(i) && k.dim(i) == v.dim(i));
        if v.dim(0) != q.dim(0) || !alike || !mask.map_or(true, one) {
            return None;
        }
        let [d, tokens, heads, n] = q.shape().map(|d| d as usize);
        Some(Box::new(Attention {
            next: AtomicUsize::new(0),
            q: Rows::of(q)?,
            k: Rows::of(k)?,
            v: Rows::of(v)?,
            mask: mask.map(|m| m.0),
            d,
            tokens,
            context: k.dim(1) as usize,
            heads,
            n,
        }))
    }
}

impl Job for Attention {
    #[inline(always)]
    unsafe fn work<const R: usize, const C: usize>(
        &self,
        y: *mut f32,
        threads: usize,
        kernel: Kernel<R, C>,
    ) {
        let (d, context) = (self.d, self.context);
        let heads = self.heads * self.n;
        // each head in as many pieces as it takes to keep every thread busy to the end
        let pieces = (threads * 3).div_ceil(heads);
        let step = self.tokens.div_ceil(pieces).next_multiple_of(R);
        let pieces = self.tokens.div_ceil(step);
        // rows of scores that fit the second cache
        let some = ((1 << 18) / context).clamp(R, 96) / R * R;
        let mut scores = vec![0.0f32; some * context];
        let mut keys = vec![[0.0f32; C]; context.div_ceil(C) * d];
        let mut values = vec![[0.0f32; C]; d.div_ceil(C) * context];
        let mut wide = vec![0.0f32; if self.mask.is_some() { context } else { 0 }];
        let mut packed = usize::MAX;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let (head, from) = (i / pieces, i % pieces * step);
            if head >= heads {
                break;
            }
            let (h, n) = (head % self.heads, head / self.heads);
            if packed != head {
                packed = head;
                let (k, v) = (self.k.head(h, n), self.v.head(h, n));
                for c in 0..context {
                    let k = std::slice::from_raw_parts(k.add(c * self.k.1[0]), d);
                    lay(&mut keys[c / C * d..][..d], c % C, k);
                    let v = std::slice::from_raw_parts(v.add(c * self.v.1[0]), d);
                    for (p, v) in v.chunks(C).enumerate() {
                        values[p * context + c][..v.len()].copy_from_slice(v);
                    }
                }
            }
            let q = self.q.head(h, n);
            let row = d * self.heads;
            let y = y.add(n * self.tokens * row + h * d);
            for t in (from..self.tokens.min(from + step)).step_by(some) {
                let rows = some.min(self.tokens.min(from + step) - t);
                let q = q.add(t * self.q.1[0]);
                for cut in (0..d).step_by(INS) {
                    let (q, s) = ((q.add(cut), self.q.1[0]), (scores.as_mut_ptr(), context));
                    let size = [rows, INS.min(d - cut), context];
                    times(&kernel, &keys[cut..], d, q, s, size, cut == 0);
                }
                for (r, scores) in scores.chunks_mut(context).take(rows).enumerate() {
                    scores
                        .iter_mut()
                        .for_each(|s| *s *= 1.0 / (d as f32).sqrt());
                    if let Some(m) = self.mask {
                        let m = (ggml_get_data(m) as *const u8).add((t + r) * T(m).steps()[1]);
                        ggml_cpu_fp16_to_fp32(m as *const u16, wide.as_mut_ptr(), context as i64);
                        scores.iter_mut().zip(&wide).for_each(|(s, m)| *s += m);
                    }
                    softmax(scores);
                }
                for cut in (0..context).step_by(INS) {
                    let s = (scores.as_ptr().add(cut), context);
                    let size = [rows, INS.min(context - cut), d];
                    times(
                        &kernel,
                        &values[cut..],
                        context,
                        s,
                        (y.add(t * row), row),
                        size,
                        cut == 0,
                    );
                }
            }
        }
    }
}

/// Writes one result's weights down column `c` of its panel.
#[inline(always)]
fn lay<const C: usize>(panel: &mut [[f32; C]], c: usize, weights: &[f32]) {
    panel.iter_mut().zip(weights).for_each(|(p, w)| p[c] = *w);
}

/// y = x · the packed weights, or y += it: `rows` rows, `n` inputs, `outs` results. The panels
/// start `apart` inputs from one another; x and y come with the step from row to row.
#[inline(always)]
unsafe fn times<const R: usize, const C: usize>(
    kernel: &Kernel<R, C>,
    packed: &[[f32; C]],
    apart: usize,
    (x, x_row): (*const f32, usize),
    (y, y_row): (*mut f32, usize),
    [rows, n, outs]: [usize; 3],
    fresh: bool,
) {
    // R rows side by side, in the first cache while the weights stream past them
    let mut near = [[0.0f32; INS]; R];
    for (group, r) in (0..outs)
        .step_by(PANELS * C)
        .flat_map(|g| (0..rows).step_by(R).map(move |r| (g, r)))
    {
        let some = R.min(rows - r);
        for (i, near) in near.iter_mut().enumerate().take(some) {
            std::ptr::copy_nonoverlapping(x.add((r + i) * x_row), near.as_mut_ptr(), n);
        }
        for o in (group..outs.min(group + PANELS * C)).step_by(C) {
            let panel = &packed[o / C * apart..][..n];
            let sums = (kernel.run)(near.as_ptr() as *const f32, panel.as_ptr() as *const f32, n);
            let wide = C.min(outs - o);
            for (i, sums) in sums.iter().enumerate().take(some) {
                let y = std::slice::from_raw_parts_mut(y.add((r + i) * y_row + o), wide);
                if fresh {
                    y.copy_from_slice(&sums[..wide]);
                } else {
                    y.iter_mut().zip(sums).for_each(|(y, s)| *y += s);
                }
            }
        }
    }
}

/// Written so that the compiler does it 8 or 16 numbers at a time.
#[inline(always)]
fn softmax(x: &mut [f32]) {
    const LANES: usize = 16;
    let (blocks, rest) = x.split_at_mut(x.len() / LANES * LANES);
    let mut most = [f32::NEG_INFINITY; LANES];
    for x in blocks.chunks_exact(LANES) {
        for i in 0..LANES {
            most[i] = if x[i] > most[i] { x[i] } else { most[i] };
        }
    }
    let most = most
        .iter()
        .chain(rest.iter())
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = [0.0f32; LANES];
    for x in blocks.chunks_exact_mut(LANES) {
        for i in 0..LANES {
            x[i] = exp(x[i] - most);
            sum[i] += x[i];
        }
    }
    rest.iter_mut().for_each(|x| *x = exp(*x - most));
    let part = 1.0 / sum.iter().chain(rest.iter()).sum::<f32>();
    x.iter_mut().for_each(|x| *x *= part);
}

/// eˣ for x ≤ 0, to about 2 parts in 10 million. Below e⁻⁶⁰, far under what a sum of FP32 numbers
/// can show, it is 0: products with such weights would be denormal, which processors do slowly.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let seen = x > -60.0;
    let x = if seen { x } else { -60.0 };
    // x = k·ln 2 + r; adding 1.5·2²³ rounds to a whole number and leaves it in the low bits
    let whole = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let k = whole - 12_582_912.0;
    let r = x - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let series = 1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0));
    let series = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * series)));
    let power = f32::from_bits(whole.to_bits().wrapping_sub(0x4B40_0000 - 127) << 23);
    if seen {
        series * power
    } else {
        0.0
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn block_any(x: *const f32, w: *const f32, n: usize) -> [[f32; 8]; 4] {
    let mut sum = [[0.0f32; 8]; 4];
    for i in 0..n {
        let w = &*(w.add(i * 8) as *const [f32; 8]);
        for (r, sum) in sum.iter_mut().enumerate() {
            let x = *x.add(r * INS + i);
            sum.iter_mut().zip(w).for_each(|(s, w)| *s += x * w);
        }
    }
    sum
}

// AVX-512 intrinsics are stable since 1.89; the repository builds with 1.100
#[allow(clippy::incompatible_msrv)]
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Job, Kernel, INS};
    use std::arch::x86_64::*;
    use std::mem::transmute;

    #[target_feature(enable = "avx512f")]
    pub unsafe fn with_avx512<J: Job>(job: &J, y: *mut f32, threads: usize) {
        job.work::<8, 48>(y, threads, Kernel { run: block_avx512 })
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn with_avx2<J: Job>(job: &J, y: *mut f32, threads: usize) {
        job.work::<6, 16>(y, threads, Kernel { run: block_avx2 })
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn block_avx512(x: *const f32, w: *const f32, n: usize) -> [[f32; 48]; 8] {
        let mut sum = [[_mm512_setzero_ps(); 3]; 8];
        for i in 0..n {
            // the weights come from the second cache, faster than the processor foresees
            for at in [0, 16, 32] {
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add((i + 8) * 48 + at) as *const i8);
            }
            let w = [0, 16, 32].map(|at| _mm512_loadu_ps(w.add(i * 48 + at)));
            for (r, sum) in sum.iter_mut().enumerate() {
                let x = _mm512_set1_ps(*x.add(r * INS + i));
                sum[0] = _mm512_fmadd_ps(x, w[0], sum[0]);
                sum[1] = _mm512_fmadd_ps(x, w[1], sum[1]);
                sum[2] = _mm512_fmadd_ps(x, w[2], sum[2]);
            }
        }
        transmute(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block_avx2(x: *const f32, w: *const f32, n: usize) -> [[f32; 16]; 6] {
        let mut sum = [[_mm256_setzero_ps(); 2]; 6];
        for i in 0..n {
            let w = [0, 8].map(|at| _mm256_loadu_ps(w.add(i * 16 + at)));
            for (r, sum) in sum.iter_mut().enumerate() {
                let x = _mm256_set1_ps(*x.add(r * INS + i));
                sum[0] = _mm256_fmadd_ps(x, w[0], sum[0]);
                sum[1] = _mm256_fmadd_ps(x, w[1], sum[1]);
            }
        }
        transmute(sum)
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn block_neon(x: *const f32, w: *const f32, n: usize) -> [[f32; 8]; 8] {
    use std::arch::aarch64::*;
    let mut sum = [[vdupq_n_f32(0.0); 2]; 8];
    for i in 0..n {
        let w = [0, 4].map(|at| vld1q_f32(w.add(i * 8 + at)));
        for (r, sum) in sum.iter_mut().enumerate() {
            let x = *x.add(r * INS + i);
            sum[0] = vfmaq_n_f32(sum[0], w[0], x);
            sum[1] = vfmaq_n_f32(sum[1], w[1], x);
        }
    }
    std::mem::transmute(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{find, Device};
    use crate::graph::as_bytes;
    use crate::graph::tests::{everywhere, placed};

    fn numbers(n: usize, seed: usize) -> Vec<f32> {
        let mix = |i: usize| (i * 7919 + seed) * 104_729 % 1009;
        (0..n).map(|i| mix(i) as f32 / 504.5 - 1.0).collect()
    }

    fn cpu() -> Device {
        let d = Device::open(find("ggml-cpu").unwrap()).unwrap();
        d.set_threads(3);
        d
    }

    fn close(got: f32, want: f64) {
        within(2e-5, got, want);
    }

    fn within(limit: f64, got: f32, want: f64) {
        assert!(
            (got as f64 - want).abs() < limit * (1.0 + want.abs()),
            "{got} {want}"
        );
    }

    /// The plain sums, one after another.
    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum()
    }

    #[test]
    fn a_product_matches_the_sums_written_out() {
        let d = cpu();
        // more inputs than go at once, and results and rows that end within a panel and a block
        let (ins, outs, rows) = (INS + 77, 445usize, LEAST as usize + 5);
        let (w, x) = (numbers(ins * outs, 1), numbers(ins * rows, 2));
        let halves: Vec<u16> = (0..ins * outs)
            .map(|i| [0x3c00, 0xb800, 0x3400, 0][i * 7 % 4])
            .collect();
        let whole: Vec<f32> = (0..ins * outs)
            .map(|i| [1.0, -0.5, 0.25, 0.0][i * 7 % 4])
            .collect();
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        let ne = [ins as i64, outs as i64, 1, 1];
        let ws = [
            ("w".into(), GGML_TYPE_F32, ne),
            ("h".into(), GGML_TYPE_F16, ne),
        ];
        let ws = d.tensors(&ws).unwrap();
        ws.set("w", &as_bytes(&w)).unwrap();
        ws.set("h", &bytes).unwrap();
        let mut g = d.net().unwrap();
        let xi = g.input(&x, [ins as i64, rows as i64, 1, 1]);
        for k in ["w", "h"] {
            let y = g.mul_mat(ws.get(k).unwrap(), xi);
            assert_eq!(y.shape(), [outs as i64, rows as i64, 1, 1]);
            g.output(y);
        }
        for (got, w) in g.run(None).unwrap().iter().zip([w, whole]) {
            for (i, got) in got.iter().enumerate() {
                close(
                    *got,
                    dot(&w[i % outs * ins..][..ins], &x[i / outs * ins..][..ins]),
                );
            }
        }
    }

    #[test]
    fn attention_matches_the_sums_written_out() {
        attend([20, 91, INS + 13, 3, 2], 3);
        // heads wider than what goes at once, and fewer tokens than a kernel's rows
        // (ggml's own kernel for Metal takes heads whose size divides by 4)
        attend_on(&cpu(), [INS + 9, 5, 60, 1, 1], 1);
        // the head sizes of the picture and video models, which Metal has a kernel for
        attend([64, 70, 77, 3, 2], 3);
        attend([128, 40, 49, 2, 1], 2);
        // neighbouring heads that share a head of k and v, as in the music model
        attend([128, 40, 75, 8, 1], 2);
        attend([64, 33, 40, 6, 2], 3);
    }

    fn attend(shape: [usize; 5], shared: usize) {
        for device in everywhere() {
            attend_on(&device, shape, shared);
        }
    }

    /// `shared`: the heads of k and v.
    fn attend_on(device: &Device, [d, tokens, context, heads, n]: [usize; 5], shared: usize) {
        let shape = |rows: usize, heads: usize| [d, heads, rows, n].map(|v| v as i64);
        let q = numbers(d * heads * tokens * n, 3);
        let k = numbers(d * shared * context * n, 4);
        let v = numbers(d * shared * context * n, 5);
        let hidden = |t: usize, c: usize| c > t + 9;
        let mask: Vec<f32> = (0..tokens * context)
            .map(|i| {
                if hidden(i / context, i % context) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        for masked in [false, true] {
            // with a mask, a GPU runs ggml's own kernel, which rounds a little more
            let limit = if masked { 1e-4 } else { 2e-5 };
            // the heads lie between the tokens, as the models leave them
            let ws = placed(
                device,
                &[
                    ("q", &q, shape(tokens, heads)),
                    ("k", &k, shape(context, shared)),
                    ("v", &v, shape(context, shared)),
                ],
            );
            let [qi, ki, vi] = ["q", "k", "v"].map(|name| ws.get(name).unwrap());
            let mut g = device.net().unwrap();
            let m = masked.then(|| g.input(&mask, [context as i64, tokens as i64, 1, 1]));
            let m = m.map(|m| g.cast(m, GGML_TYPE_F16));
            let turn = |t| g.permute(t, [0, 2, 1, 3]);
            let y = g.attention(turn(qi), turn(ki), turn(vi), m);
            assert_eq!(y.shape(), [(d * heads) as i64, tokens as i64, n as i64, 1]);
            g.output(y);
            let got = g.run(None).unwrap().remove(0);
            for (b, t, h) in
                (0..n * tokens * heads).map(|i| (i / heads / tokens, i / heads % tokens, i % heads))
            {
                let at = ((b * tokens + t) * heads + h) * d;
                let theirs = |c: usize| ((b * context + c) * shared + h / (heads / shared)) * d;
                let weigh = |c: usize| {
                    if masked && hidden(t, c) {
                        return 0.0;
                    }
                    (dot(&q[at..][..d], &k[theirs(c)..][..d]) / (d as f64).sqrt()).exp()
                };
                let weights: Vec<f64> = (0..context).map(weigh).collect();
                let sum: f64 = weights.iter().sum();
                for i in 0..d {
                    let want = weights
                        .iter()
                        .enumerate()
                        .map(|(c, w)| w * v[theirs(c) + i] as f64);
                    within(limit, got[at + i], want.sum::<f64>() / sum);
                }
            }
        }
    }

    #[test]
    fn what_attention_cannot_see_weighs_nothing() {
        let mut x: Vec<f32> = (0..40).map(|i| -3.0 * i as f32).collect();
        x[7] = f32::NEG_INFINITY;
        softmax(&mut x);
        let sum: f64 = (0..40)
            .filter(|i| *i != 7)
            .map(|i| (-3.0 * i as f64).exp())
            .sum();
        for (i, got) in x.iter().enumerate() {
            assert!(*got == 0.0 || got.is_normal() && *got > 1e-27);
            let want = if i == 7 {
                0.0
            } else {
                (-3.0 * i as f64).exp() / sum
            };
            assert!(
                (*got as f64 - want).abs() <= 1e-6 * want + 1e-26,
                "{i}: {got} {want}"
            );
        }
    }

    /// The machine that tests runs one of the kernels; the others must give the same.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_kernel_this_processor_has_agrees() {
        fn check<const R: usize, const C: usize>(kernel: Kernel<R, C>) {
            let (x, w, n) = (numbers(R * INS, 6), numbers(C * INS, 7), 301);
            let got = unsafe { (kernel.run)(x.as_ptr(), w.as_ptr(), n) };
            for (r, c) in (0..R * C).map(|i| (i / C, i % C)) {
                let w: Vec<f32> = (0..n).map(|i| w[i * C + c]).collect();
                close(got[r][c], dot(&x[r * INS..][..n], &w));
            }
        }
        check::<4, 8>(Kernel { run: block_any });
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            check::<6, 16>(Kernel {
                run: x86::block_avx2,
            });
        }
        if is_x86_feature_detected!("avx512f") {
            check::<8, 48>(Kernel {
                run: x86::block_avx512,
            });
        }
    }
}
