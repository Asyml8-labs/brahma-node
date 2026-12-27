// SPDX-License-Identifier: AGPL-3.0-only
//! Convolutions on the CPU, as ggml custom ops. ggml's own unroll every patch first, which spends more
//! time moving memory than multiplying (and, for sound, gigabytes of it).
//!
//! Pictures: 3x3 by Winograd's F(4x4, 3x3), 36 multiplications for 16 pixels where the plain way
//! takes 144.
//!
//! The picture is cut in tiles of 4x4 results, each read from 6x6 inputs. A tile, a kernel and a
//! result are each turned into 36 points; at every point the results are the matrix product of
//! kernels and tiles over the input channels. Tiles go in groups of LANES (one vector), results in
//! chunks of as many channels as the CPU has registers for, and the picture in bands small enough to
//! stay in cache.
//!
//! Sound: the plain sum along one axis, 16 moments at a time, over pieces short enough to stay in
//! cache; and the "snake" x + sin²(αx)/β that goes with it.
use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, OnceLock};

use crate::backend::T;
use crate::graph::{ggml_get_data, Tp};

const LANES: usize = 16;
const POINTS: usize = 36;
/// How many numbers the points of one band may take.
const BAND: usize = 4 << 20;
/// The fewest groups of tiles worth transforming the kernels again for.
const PART: usize = 8;

/// What every convolution of a graph shares: they run one after another.
#[derive(Default)]
pub(crate) struct Shared {
    need: AtomicUsize,
    state: OnceLock<State>,
}

struct State {
    barrier: Barrier,
    points: Vec<UnsafeCell<f32>>,
}

// SAFETY: between two waits at the barrier, each thread writes only its own channels' points, or all
// of them only read.
unsafe impl Sync for State {}

pub(crate) struct Conv {
    shared: Arc<Shared>,
    /// the next channel to transform and the next piece of results to make
    next: [AtomicUsize; 2],
    size: Kind,
    x: Tp,
    /// the kernel, or the snake's α and 1/β
    with: [Tp; 2],
}

#[derive(Clone, Copy)]
enum Kind {
    Picture(Size),
    Sound(Sound),
    Snake { len: usize, channels: usize },
}

/// The sizes of a convolution along one axis.
#[derive(Clone, Copy)]
struct Sound {
    len: usize,
    ins: usize,
    taps: usize,
    outs: usize,
    pad: usize,
    dilation: usize,
}

/// A convolution's sizes and how it is cut up.
#[derive(Clone, Copy)]
struct Size {
    w: usize,
    h: usize,
    ins: usize,
    outs: usize,
    n: usize,
    /// tiles across, tile rows in a band
    across: usize,
    rows: usize,
}

impl Size {
    fn groups(&self) -> usize {
        (self.across * self.rows).div_ceil(LANES)
    }
}

/// Whether this way is the faster one: with few tiles the kernels' transform is not paid back.
pub(crate) fn fits(kernel: [i64; 4], x: [i64; 4], stride: i32, pad: i32) -> bool {
    kernel[0] == 3 && kernel[1] == 3 && stride == 1 && pad == 1 && x[0] * x[1] >= 256
}

impl Conv {
    /// For `kernel` [3, 3, ins, outs] over `x` [w, h, ins, n].
    pub(crate) fn new(shared: &Arc<Shared>, kernel: T, x: T) -> Box<Conv> {
        let [w, h, ins, n] = x.shape().map(|d| d as usize);
        let (across, down) = (w.div_ceil(4), h.div_ceil(4));
        let row = POINTS * ins * across;
        let least = (PART * LANES).div_ceil(across);
        let size = Size {
            w,
            h,
            ins,
            outs: kernel.dim(3) as usize,
            n,
            across,
            rows: (BAND / row).max(least).min(down),
        };
        let need = POINTS * ins * size.groups() * LANES;
        Conv::with(shared, need, Kind::Picture(size), x, [kernel; 2])
    }

    fn with(shared: &Arc<Shared>, need: usize, size: Kind, x: T, with: [T; 2]) -> Box<Conv> {
        shared.need.fetch_max(need, Ordering::Relaxed);
        Box::new(Conv {
            shared: shared.clone(),
            next: Default::default(),
            size,
            x: x.0,
            with: with.map(|t| t.0),
        })
    }

    /// For `kernel` [taps, ins, outs] over `x` [len, ins].
    pub(crate) fn sound(
        shared: &Arc<Shared>,
        kernel: T,
        x: T,
        pad: usize,
        dilation: usize,
    ) -> Box<Conv> {
        let [taps, ins, outs, _] = kernel.shape().map(|d| d as usize);
        let len = x.dim(0) as usize;
        let size = Sound {
            len,
            ins,
            taps,
            outs,
            pad,
            dilation,
        };
        // room for whole panels of results, whatever M is
        let need = taps * ins * (outs + 24);
        Conv::with(shared, need, Kind::Sound(size), x, [kernel; 2])
    }

    /// For x [len, channels] with one α and one 1/β a channel.
    pub(crate) fn snake(shared: &Arc<Shared>, x: T, alpha: T, over_beta: T) -> Box<Conv> {
        let [len, channels, ..] = x.shape().map(|d| d as usize);
        Conv::with(
            shared,
            0,
            Kind::Snake { len, channels },
            x,
            [alpha, over_beta],
        )
    }

    pub(crate) unsafe extern "C" fn run(dst: Tp, _ith: c_int, nth: c_int, data: *mut c_void) {
        let me = &*(data as *const Conv);
        let (x, k) = (
            ggml_get_data(me.x) as *const f32,
            ggml_get_data(me.with[0]) as *const f32,
        );
        let y = ggml_get_data(dst) as *mut f32;
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return avx512(me, x, k, y, nth as usize);
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return avx2(me, x, k, y, nth as usize);
            }
        }
        #[cfg(target_arch = "aarch64")]
        return work::<6>(me, x, k, y, nth as usize, product_neon);
        #[cfg(not(target_arch = "aarch64"))]
        work::<6>(me, x, k, y, nth as usize, product_any)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512(c: &Conv, x: *const f32, k: *const f32, y: *mut f32, nth: usize) {
    work::<24>(c, x, k, y, nth, x86::product_avx512)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(c: &Conv, x: *const f32, k: *const f32, y: *mut f32, nth: usize) {
    work::<6>(c, x, k, y, nth, x86::product_avx2)
}

/// Kernels times tiles at one point: a sum over the input channels for M results of LANES tiles.
type Product<const M: usize> = unsafe fn(&[[f32; M]], &[Lane]) -> [Lane; M];

#[cfg(not(target_arch = "aarch64"))]
unsafe fn product_any<const M: usize>(k: &[[f32; M]], x: &[Lane]) -> [Lane; M] {
    let mut sum = [[0.0f32; LANES]; M];
    for (k, x) in k.iter().zip(x) {
        for (sum, k) in sum.iter_mut().zip(k) {
            for (s, x) in sum.iter_mut().zip(x) {
                *s += k * x;
            }
        }
    }
    sum
}

// AVX-512 intrinsics are stable since 1.89; the repository builds with 1.100
#[allow(clippy::incompatible_msrv)]
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lane;
    use std::arch::x86_64::*;
    use std::mem::transmute;

    #[target_feature(enable = "avx512f")]
    pub unsafe fn product_avx512(k: &[[f32; 24]], x: &[Lane]) -> [Lane; 24] {
        let mut sum = [_mm512_setzero_ps(); 24];
        for (k, x) in k.iter().zip(x) {
            let x = _mm512_loadu_ps(x.as_ptr());
            for (s, k) in sum.iter_mut().zip(k) {
                *s = _mm512_fmadd_ps(x, _mm512_set1_ps(*k), *s);
            }
        }
        transmute(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn product_avx2(k: &[[f32; 6]], x: &[Lane]) -> [Lane; 6] {
        let mut sum = [[_mm256_setzero_ps(); 2]; 6];
        for (k, x) in k.iter().zip(x) {
            let (a, b) = (
                _mm256_loadu_ps(x.as_ptr()),
                _mm256_loadu_ps(x.as_ptr().add(8)),
            );
            for (s, k) in sum.iter_mut().zip(k) {
                let k = _mm256_set1_ps(*k);
                s[0] = _mm256_fmadd_ps(a, k, s[0]);
                s[1] = _mm256_fmadd_ps(b, k, s[1]);
            }
        }
        transmute(sum)
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn product_neon(k: &[[f32; 6]], x: &[Lane]) -> [Lane; 6] {
    use std::arch::aarch64::*;
    let mut sum = [[vdupq_n_f32(0.0); 4]; 6];
    for (k, x) in k.iter().zip(x) {
        let x: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)));
        for (s, k) in sum.iter_mut().zip(k) {
            for (s, x) in s.iter_mut().zip(x) {
                *s = vfmaq_n_f32(*s, x, *k);
            }
        }
    }
    std::mem::transmute(sum)
}

type Lane = [f32; LANES];

#[inline(always)]
fn each<const N: usize, const I: usize>(
    x: [&[f32; N]; I],
    f: impl Fn([f32; I]) -> f32,
) -> [f32; N] {
    let mut out = [0.0; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(x.map(|v| v[i]));
    }
    out
}

/// One side of a tile to its points.
#[inline(always)]
fn tile_points([a, b, c, d, e, f]: [&Lane; 6]) -> [Lane; 6] {
    [
        each([a, c, e], |[a, c, e]| 4.0 * a - 5.0 * c + e),
        each([b, c, d, e], |[b, c, d, e]| (e - 4.0 * c) + (d - 4.0 * b)),
        each([b, c, d, e], |[b, c, d, e]| (e - 4.0 * c) - (d - 4.0 * b)),
        each([b, c, d, e], |[b, c, d, e]| (e - c) + 2.0 * (d - b)),
        each([b, c, d, e], |[b, c, d, e]| (e - c) - 2.0 * (d - b)),
        each([b, d, f], |[b, d, f]| 4.0 * b - 5.0 * d + f),
    ]
}

/// One side of a kernel to its points.
#[inline(always)]
fn kernel_points<const M: usize>([a, b, c]: [&[f32; M]; 3]) -> [[f32; M]; 6] {
    let (s, t) = (1.0 / 6.0, 1.0 / 24.0);
    [
        each([a], |[a]| 0.25 * a),
        each([a, b, c], |[a, b, c]| -s * (a + b + c)),
        each([a, b, c], |[a, b, c]| -s * (a - b + c)),
        each([a, b, c], |[a, b, c]| t * a + 2.0 * t * b + s * c),
        each([a, b, c], |[a, b, c]| t * a - 2.0 * t * b + s * c),
        *c,
    ]
}

/// The points of one side of a result back to its pixels.
#[inline(always)]
fn pixels([a, b, c, d, e, f]: [&Lane; 6]) -> [Lane; 4] {
    [
        each([a, b, c, d, e], |[a, b, c, d, e]| a + (b + c) + (d + e)),
        each([b, c, d, e], |[b, c, d, e]| (b - c) + 2.0 * (d - e)),
        each([b, c, d, e], |[b, c, d, e]| (b + c) + 4.0 * (d + e)),
        each([b, c, d, e, f], |[b, c, d, e, f]| {
            (b - c) + 8.0 * (d - e) + f
        }),
    ]
}

#[inline(always)]
unsafe fn work<const M: usize>(
    c: &Conv,
    x: *const f32,
    k: *const f32,
    y: *mut f32,
    nth: usize,
    product: Product<M>,
) {
    match c.size {
        Kind::Picture(s) => picture(c, s, x, k, y, nth, product),
        Kind::Sound(s) => sound(c, s, x, k, y, nth, product),
        Kind::Snake { len, channels } => {
            let over = ggml_get_data(c.with[1]) as *const f32;
            loop {
                let ch = c.next[0].fetch_add(1, Ordering::Relaxed);
                if ch >= channels {
                    break;
                }
                let from = std::slice::from_raw_parts(x.add(ch * len), len);
                let to = std::slice::from_raw_parts_mut(y.add(ch * len), len);
                snake(from, *k.add(ch), *over.add(ch), to);
            }
        }
    }
}

/// x + sin²(αx)/β.
#[inline(always)]
fn snake(x: &[f32], alpha: f32, over_beta: f32, y: &mut [f32]) {
    const PI_HIGH: f32 = 3.140_625;
    const PI_LOW: f32 = 9.676_536e-4;
    // adding and taking away 1.5·2²³ rounds to a whole number
    const ROUND: f32 = 12_582_912.0;
    for (y, &x) in y.iter_mut().zip(x) {
        let a = alpha * x;
        let turns = (a * std::f32::consts::FRAC_1_PI + ROUND) - ROUND;
        let r = (a - turns * PI_HIGH) - turns * PI_LOW; // within ±π/2, where sin² is the same
        let q = r * r;
        let s = r + r
            * q
            * (-1.666_665_7e-1 + q * (8.333_017e-3 + q * (-1.980_662e-4 + q * 2.600_055e-6)));
        *y = x + over_beta * s * s;
    }
}

impl Conv {
    fn state(&self, nth: usize) -> &State {
        self.shared.state.get_or_init(|| State {
            barrier: Barrier::new(nth),
            points: (0..self.shared.need.load(Ordering::Relaxed))
                .map(|_| UnsafeCell::new(0.0))
                .collect(),
        })
    }
}

/// How many products of an input channel and a tap go together: their kernels fit the first cache.
const CUT: usize = 512;
/// How many vectors of moments one piece of work has.
const SPAN: usize = 8;

#[inline(always)]
unsafe fn sound<const M: usize>(
    c: &Conv,
    s: Sound,
    x: *const f32,
    k: *const f32,
    y: *mut f32,
    nth: usize,
    product: Product<M>,
) {
    let state = c.state(nth);
    let (pairs, panels) = (s.ins * s.taps, s.outs.div_ceil(M));
    // the kernels by panel of M results, then channel and tap
    let packed = UnsafeCell::raw_get(state.points.as_ptr()) as *mut [f32; M];
    loop {
        let p = c.next[0].fetch_add(1, Ordering::Relaxed);
        if p >= panels {
            break;
        }
        let outs = M.min(s.outs - p * M);
        for i in 0..pairs {
            let mut row = [0.0; M];
            for (o, r) in row.iter_mut().enumerate().take(outs) {
                *r = *k.add((p * M + o) * pairs + i);
            }
            *packed.add(p * pairs + i) = row;
        }
    }
    state.barrier.wait();
    let packed = std::slice::from_raw_parts(packed, panels * pairs);
    let len = s.len + 2 * s.pad - s.dilation * (s.taps - 1);
    let mut near = vec![[0.0f32; LANES]; CUT * SPAN];
    let mut sums = vec![[[0.0f32; LANES]; M]; panels * SPAN];
    loop {
        let first = c.next[1].fetch_add(1, Ordering::Relaxed) * SPAN * LANES;
        if first >= len {
            break;
        }
        let span = (len - first).div_ceil(LANES).min(SPAN);
        sums.fill([[0.0; LANES]; M]);
        for cut in (0..pairs).step_by(CUT) {
            let n = CUT.min(pairs - cut);
            for g in 0..span {
                for (i, near) in near[g * CUT..][..n].iter_mut().enumerate() {
                    let (ch, tap) = ((cut + i) / s.taps, (cut + i) % s.taps);
                    let row = x.add(ch * s.len);
                    let at = (first + g * LANES + tap * s.dilation) as isize - s.pad as isize;
                    if at >= 0 && at as usize + LANES <= s.len {
                        *near = *(row.offset(at) as *const Lane);
                    } else {
                        for (l, v) in near.iter_mut().enumerate() {
                            let at = at + l as isize;
                            let inside = at >= 0 && (at as usize) < s.len;
                            *v = if inside { *row.offset(at) } else { 0.0 };
                        }
                    }
                }
            }
            for p in 0..panels {
                let k = &packed[p * pairs + cut..][..n];
                for g in 0..span {
                    let more = product(k, &near[g * CUT..][..n]);
                    for (sum, more) in sums[p * SPAN + g].iter_mut().zip(&more) {
                        for (s, m) in sum.iter_mut().zip(more) {
                            *s += m;
                        }
                    }
                }
            }
        }
        for o in 0..s.outs {
            for g in 0..span {
                let at = first + g * LANES;
                let n = LANES.min(len - at);
                let from = sums[o / M * SPAN + g][o % M].as_ptr();
                std::ptr::copy_nonoverlapping(from, y.add(o * len + at), n);
            }
        }
    }
}

#[inline(always)]
unsafe fn picture<const M: usize>(
    c: &Conv,
    s: Size,
    x: *const f32,
    k: *const f32,
    y: *mut f32,
    nth: usize,
    product: Product<M>,
) {
    let state = c.state(nth);
    let points = UnsafeCell::raw_get(state.points.as_ptr());
    // the leader sets the counter the next phase takes its work from while the others wait
    let phase = |next: usize| {
        if state.barrier.wait().is_leader() {
            c.next[next].store(0, Ordering::Relaxed);
        }
        state.barrier.wait();
    };
    let mut plane = vec![0.0f32; (4 * s.across + 2) * (4 * s.rows + 2)];
    let mut kernels = vec![[0.0f32; M]; POINTS * s.ins];
    let mut sums = vec![[[0.0f32; LANES]; M]; POINTS * s.groups()];
    for picture in 0..s.n {
        let x = x.add(picture * s.ins * s.w * s.h);
        let y = y.add(picture * s.outs * s.w * s.h);
        for top in (0..s.h.div_ceil(4)).step_by(s.rows) {
            let rows = s.rows.min(s.h.div_ceil(4) - top);
            let band = Size { rows, ..s };
            let groups = band.groups();
            phase(0);
            loop {
                let ch = c.next[0].fetch_add(1, Ordering::Relaxed);
                if ch >= s.ins {
                    break;
                }
                let src = std::slice::from_raw_parts(x.add(ch * s.w * s.h), s.w * s.h);
                tiles(&band, src, top, &mut plane, |g, p, v| {
                    *(points.add(((p * groups + g) * s.ins + ch) * LANES) as *mut Lane) = v;
                });
            }
            phase(1);
            let parts = (groups / PART).clamp(1, 2 * nth);
            loop {
                let job = c.next[1].fetch_add(1, Ordering::Relaxed);
                let (first, part) = (job / parts * M, job % parts);
                if first >= s.outs {
                    break;
                }
                let outs = M.min(s.outs - first);
                transform_kernels(k.add(first * 9 * s.ins), outs, s.ins, &mut kernels);
                let (from, to) = (part * groups / parts, (part + 1) * groups / parts);
                for (p, k) in kernels.chunks_exact(s.ins).enumerate() {
                    for g in from..to {
                        let at = points.add((p * groups + g) * s.ins * LANES) as *const Lane;
                        let at = std::slice::from_raw_parts(at, s.ins);
                        sums[p * groups + g] = product(k, at);
                    }
                }
                for g in from..to {
                    #[allow(clippy::needless_range_loop)] // `o` is the lane inside each sum
                    for o in 0..outs {
                        let y = y.add((first + o) * s.w * s.h);
                        results(&band, top, g, |p| &sums[p * groups + g][o], y);
                    }
                }
            }
        }
    }
}

/// The points of one channel's tiles in a band, by group and point.
#[inline(always)]
fn tiles(
    s: &Size,
    src: &[f32],
    top: usize,
    plane: &mut [f32],
    mut put: impl FnMut(usize, usize, Lane),
) {
    // the band with the pixel around it, zeros outside the picture
    let wide = 4 * s.across + 2;
    for (i, row) in plane
        .chunks_exact_mut(wide)
        .take(4 * s.rows + 2)
        .enumerate()
    {
        row.fill(0.0);
        if let Some(r) = (4 * top + i).checked_sub(1).filter(|&r| r < s.h) {
            row[1..=s.w].copy_from_slice(&src[r * s.w..][..s.w]);
        }
    }
    for g in 0..s.groups() {
        let mut t = [[[0.0f32; LANES]; 6]; 6];
        for l in 0..LANES.min(s.across * s.rows - g * LANES) {
            let (row, col) = ((g * LANES + l) / s.across, (g * LANES + l) % s.across);
            for (i, t) in t.iter_mut().enumerate() {
                let px = &plane[(4 * row + i) * wide + 4 * col..][..6];
                for (t, px) in t.iter_mut().zip(px) {
                    t[l] = *px;
                }
            }
        }
        let t = t.each_ref().map(|r| tile_points(r.each_ref()));
        for i in 0..6 {
            let col = tile_points(t.each_ref().map(|r| &r[i]));
            for (j, v) in col.into_iter().enumerate() {
                put(g, 6 * j + i, v);
            }
        }
    }
}

/// `outs` kernels [3, 3, ins] to their points, [point][ins][out].
#[inline(always)]
unsafe fn transform_kernels<const M: usize>(
    k: *const f32,
    outs: usize,
    ins: usize,
    to: &mut [[f32; M]],
) {
    for ch in 0..ins {
        let mut t = [[[0.0f32; M]; 3]; 3];
        for o in 0..outs {
            let k = &*(k.add((o * ins + ch) * 9) as *const [[f32; 3]; 3]);
            for (t, k) in t.iter_mut().zip(k) {
                for (t, k) in t.iter_mut().zip(k) {
                    t[o] = *k;
                }
            }
        }
        let t = t.each_ref().map(|r| kernel_points(r.each_ref()));
        for i in 0..6 {
            let col = kernel_points(t.each_ref().map(|r| &r[i]));
            for (j, v) in col.into_iter().enumerate() {
                to[(6 * j + i) * ins + ch] = v;
            }
        }
    }
}

/// Writes one group of a result channel `y` from its points.
#[inline(always)]
unsafe fn results<'a>(s: &Size, top: usize, g: usize, at: impl Fn(usize) -> &'a Lane, y: *mut f32) {
    let rows: [[Lane; 4]; 6] =
        std::array::from_fn(|j| pixels(std::array::from_fn(|i| at(6 * j + i))));
    let px: [[Lane; 4]; 4] = std::array::from_fn(|i| pixels(rows.each_ref().map(|r| &r[i])));
    for l in 0..LANES.min(s.across * s.rows - g * LANES) {
        let (row, col) = ((g * LANES + l) / s.across, (g * LANES + l) % s.across);
        let (left, up) = (4 * col, 4 * (top + row));
        for i in 0..4.min(s.h - up) {
            for (j, px) in px.iter().enumerate().take(s.w - left) {
                *y.add((up + i) * s.w + left + j) = px[i][l];
            }
        }
    }
}
