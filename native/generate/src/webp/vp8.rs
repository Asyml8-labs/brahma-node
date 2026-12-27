// SPDX-License-Identifier: AGPL-3.0-only
//! One VP8 key frame. A macroblock is 16x16 of brightness and 8x8 of each colour, predicted from the
//! pixels above and to the left, and what is left over goes through a 4x4 transform. Pixels are
//! predicted from decoded ones, so the encoder decodes as it goes.
use super::tables::{Probs, AC, CHANGES, COEFFS, DC, MODES};

/// Where a coefficient of a 4x4 block is, in the order they are written.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Which probabilities the coefficient at a place uses.
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// Kinds of block, as the probabilities count them.
const LUMA_REST: usize = 0;
const LUMA_DC: usize = 1;
const COLOUR: usize = 2;
const LUMA_WHOLE: usize = 3;

type Block = [i32; 16];
type Pixels4 = [[u8; 4]; 4];

/// Takes the yes-or-no decisions a frame is made of, each with how likely "no" is (of 256).
trait Sink {
    fn put(&mut self, bit: bool, p: u8);

    /// A decision about a coefficient, at a node of the token tree.
    fn token(&mut self, probs: &Probs, at: [usize; 4], bit: bool) -> bool {
        self.put(bit, probs[at[0]][at[1]][at[2]][at[3]]);
        bit
    }
}

/// The arithmetic coder of RFC 6386, section 7.
struct Bits {
    out: Vec<u8>,
    range: u32,
    bottom: u32,
    left: i32,
}

impl Bits {
    fn new() -> Bits {
        Bits {
            out: Vec::new(),
            range: 255,
            bottom: 0,
            left: 24,
        }
    }

    fn carry(&mut self) {
        for b in self.out.iter_mut().rev() {
            *b = b.wrapping_add(1);
            if *b != 0 {
                break;
            }
        }
    }

    fn number(&mut self, v: u32, bits: u32) {
        (0..bits).rev().for_each(|i| self.put(v >> i & 1 == 1, 128));
    }

    fn signed(&mut self, v: i32, bits: u32) {
        self.put(v != 0, 128);
        if v != 0 {
            self.number(v.unsigned_abs(), bits);
            self.put(v < 0, 128);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        // enough even odds to push out everything that counts
        self.number(0, 32);
        self.out
    }
}

impl Sink for Bits {
    fn put(&mut self, bit: bool, p: u8) {
        let split = 1 + (((self.range - 1) * p as u32) >> 8);
        if bit {
            let (sum, over) = self.bottom.overflowing_add(split);
            debug_assert!(!over);
            self.bottom = sum;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if self.bottom >> 31 == 1 {
                self.carry();
            }
            self.bottom <<= 1;
            self.left -= 1;
            if self.left == 0 {
                self.out.push((self.bottom >> 24) as u8);
                self.bottom &= 0xff_ffff;
                self.left = 8;
            }
        }
    }
}

/// Counts what decisions would cost, in bits.
struct Cost<'a> {
    table: &'a [f32; 257],
    bits: f32,
}

impl Sink for Cost<'_> {
    fn put(&mut self, bit: bool, p: u8) {
        self.bits += self.table[if bit { 256 - p as usize } else { p as usize }];
    }
}

/// Counts how often each token decision was yes, and how often it was made.
type Counts = [[[[[u32; 2]; 11]; 3]; 8]; 4];
struct Tally(Box<Counts>);

impl Sink for Tally {
    fn put(&mut self, _: bool, _: u8) {}
    fn token(&mut self, _: &Probs, [kind, band, near, node]: [usize; 4], bit: bool) -> bool {
        let n = &mut self.0[kind][band][near][node];
        n[0] += bit as u32;
        n[1] += 1;
        bit
    }
}

/// Writes a block's coefficients from place `first` on; says whether there are any.
fn tokens(
    to: &mut impl Sink,
    probs: &Probs,
    kind: usize,
    first: usize,
    near: usize,
    v: &Block,
) -> bool {
    let Some(last) = (first..16).rev().find(|&i| v[i] != 0) else {
        return to.token(probs, [kind, BANDS[first], near, 0], false);
    };
    let mut at = [kind, BANDS[first], near];
    let node = |to: &mut _, at: [usize; 3], n: usize, bit: bool| {
        Sink::token(to, probs, [at[0], at[1], at[2], n], bit)
    };
    node(to, at, 0, true);
    for (i, &c) in v.iter().enumerate().take(last + 1).skip(first) {
        let a = c.unsigned_abs();
        let next = BANDS[i + 1];
        if !node(to, at, 1, a != 0) {
            at = [kind, next, 0];
            continue; // after a zero there must be more
        }
        if !node(to, at, 2, a > 1) {
        } else if !node(to, at, 3, a > 4) {
            if node(to, at, 4, a != 2) {
                node(to, at, 5, a == 4);
            }
        } else if !node(to, at, 6, a > 10) {
            if !node(to, at, 7, a > 6) {
                to.put(a == 6, 159);
            } else {
                to.put(a >= 9, 165);
                to.put(a % 2 == 0, 145);
            }
        } else {
            let (class, odds): (u32, &[u8]) = match a {
                0..=18 => (0, &[173, 148, 140]),
                19..=34 => (1, &[176, 155, 140, 135]),
                35..=66 => (2, &[180, 157, 141, 134, 130]),
                _ => (3, &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129]),
            };
            node(to, at, 8, class > 1);
            node(to, at, 9 + (class > 1) as usize, class % 2 == 1);
            let rest = a - (3 + (8 << class));
            for (i, p) in odds.iter().enumerate() {
                to.put(rest >> (odds.len() - 1 - i) & 1 == 1, *p);
            }
        }
        to.put(c < 0, 128);
        at = [kind, next, if a > 1 { 2 } else { 1 }];
        if i < 15 {
            node(to, at, 0, i < last);
        }
    }
    true
}

/// The steps a kind of coefficient is rounded to, for the first and the others, and how much is
/// added before rounding down (of 256): less than half, as small numbers are cheaper.
#[derive(Clone, Copy)]
struct Quant {
    step: [i32; 2],
    bias: [i32; 2],
}

impl Quant {
    /// Rounds `x` from place `first` on, to levels in writing order, and leaves in `x` what they
    /// stand for.
    fn round(&self, x: &mut Block, first: usize) -> Block {
        let mut levels = [0; 16];
        for (n, &at) in ZIGZAG.iter().enumerate().skip(first) {
            let i = (n > 0) as usize;
            let v = (((x[at].abs() << 8) + self.bias[i] * self.step[i]) / (self.step[i] << 8))
                .min(2047);
            levels[n] = v * x[at].signum();
            x[at] = levels[n] * self.step[i];
        }
        levels
    }
}

fn forward(src: &Pixels4, pred: &Pixels4) -> Block {
    let mut t = [0; 16];
    for i in 0..4 {
        let d: [i32; 4] = std::array::from_fn(|j| src[i][j] as i32 - pred[i][j] as i32);
        let (a0, a1, a2, a3) = (d[0] + d[3], d[1] + d[2], d[1] - d[2], d[0] - d[3]);
        t[i * 4] = (a0 + a1) * 8;
        t[i * 4 + 1] = (a2 * 2217 + a3 * 5352 + 1812) >> 9;
        t[i * 4 + 2] = (a0 - a1) * 8;
        t[i * 4 + 3] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }
    let mut out = [0; 16];
    for i in 0..4 {
        let (a0, a1) = (t[i] + t[12 + i], t[4 + i] + t[8 + i]);
        let (a2, a3) = (t[4 + i] - t[8 + i], t[i] - t[12 + i]);
        out[i] = (a0 + a1 + 7) >> 4;
        out[4 + i] = ((a2 * 2217 + a3 * 5352 + 12000) >> 16) + (a3 != 0) as i32;
        out[8 + i] = (a0 - a1 + 7) >> 4;
        out[12 + i] = (a3 * 2217 - a2 * 5352 + 51000) >> 16;
    }
    out
}

/// The decoder's transform (14.3), added to the prediction.
fn inverse(x: &Block, pred: &Pixels4) -> Pixels4 {
    let one = |v: i32| ((v * 20091) >> 16) + v;
    let two = |v: i32| (v * 35468) >> 16;
    let turn = |v: [i32; 4], round: i32| {
        let (a, b) = (v[0] + round + v[2], v[0] + round - v[2]);
        let (c, d) = (two(v[1]) - one(v[3]), one(v[1]) + two(v[3]));
        [a + d, b + c, b - c, a - d]
    };
    let cols: [[i32; 4]; 4] =
        std::array::from_fn(|i| turn([x[i], x[4 + i], x[8 + i], x[12 + i]], 0));
    std::array::from_fn(|y| {
        let row = turn(std::array::from_fn(|i| cols[i][y]), 4);
        std::array::from_fn(|i| (pred[y][i] as i32 + (row[i] >> 3)).clamp(0, 255) as u8)
    })
}

/// The second transform, over the first coefficients of a macroblock's 16 blocks.
fn forward_dc(x: &Block) -> Block {
    let turn = |v: [i32; 4]| {
        let (a0, a1, a2, a3) = (v[0] + v[2], v[1] + v[3], v[1] - v[3], v[0] - v[2]);
        [a0 + a1, a3 + a2, a3 - a2, a0 - a1]
    };
    let rows: [[i32; 4]; 4] = std::array::from_fn(|i| turn(std::array::from_fn(|j| x[i * 4 + j])));
    let mut out = [0; 16];
    for i in 0..4 {
        let col = turn(std::array::from_fn(|j| rows[j][i]));
        (0..4).for_each(|j| out[j * 4 + i] = col[j] >> 1);
    }
    out
}

fn inverse_dc(x: &Block) -> Block {
    let turn = |v: [i32; 4], round: i32| {
        let (a0, a1) = (v[0] + round + v[3], v[1] + v[2]);
        let (a2, a3) = (v[1] - v[2], v[0] + round - v[3]);
        [a0 + a1, a3 + a2, a0 - a1, a3 - a2]
    };
    let cols: [[i32; 4]; 4] =
        std::array::from_fn(|i| turn(std::array::from_fn(|j| x[j * 4 + i]), 0));
    let mut out = [0; 16];
    for i in 0..4 {
        let row = turn(std::array::from_fn(|j| cols[j][i]), 3);
        (0..4).for_each(|j| out[i * 4 + j] = row[j] >> 3);
    }
    out
}

/// One of a frame's three planes, whole macroblocks. Above the frame everything is 127 and to its
/// left 129.
struct Plane {
    w: usize,
    px: Vec<u8>,
}

impl Plane {
    fn at(&self, x: isize, y: isize) -> u8 {
        match (x, y) {
            (_, ..=-1) => 127,
            (..=-1, _) => 129,
            _ => self.px[y as usize * self.w + x as usize],
        }
    }
    fn get(&self, x: usize, y: usize) -> Pixels4 {
        std::array::from_fn(|i| {
            let at = (y + i) * self.w + x;
            self.px[at..at + 4].try_into().unwrap()
        })
    }
    fn set(&mut self, x: usize, y: usize, v: &Pixels4) {
        for (i, row) in v.iter().enumerate() {
            let at = (y + i) * self.w + x;
            self.px[at..at + 4].copy_from_slice(row);
        }
    }
}

const DC_PRED: usize = 0;
const TRUE_MOTION: usize = 1;
const VERTICAL: usize = 2;
const HORIZONTAL: usize = 3;

/// A square of N pixels at (x, y) predicted whole.
fn predict<const N: usize>(p: &Plane, x: usize, y: usize, mode: usize) -> [[u8; N]; N] {
    let (x, y) = (x as isize, y as isize);
    let top: [u8; N] = std::array::from_fn(|i| p.at(x + i as isize, y - 1));
    let left: [u8; N] = std::array::from_fn(|i| p.at(x - 1, y + i as isize));
    match mode {
        VERTICAL => [top; N],
        HORIZONTAL => left.map(|v| [v; N]),
        TRUE_MOTION => {
            let corner = p.at(x - 1, y - 1) as i32;
            left.map(|l| top.map(|t| (l as i32 + t as i32 - corner).clamp(0, 255) as u8))
        }
        _ => {
            let sum = |v: &[u8]| v.iter().map(|v| *v as usize).sum::<usize>();
            let mean = match (y > 0, x > 0) {
                (true, true) => (sum(&top) + sum(&left) + N) / (2 * N),
                (true, false) => (sum(&top) + N / 2) / N,
                (false, true) => (sum(&left) + N / 2) / N,
                _ => 128,
            };
            [[mean as u8; N]; N]
        }
    }
}

/// A 4x4 block predicted from the 13 pixels around it: up the left side, the corner, and along the
/// top to four pixels past its right.
fn predict4(e: &[u8; 13], mode: usize) -> Pixels4 {
    let e = e.map(|v| v as i32);
    let two = |i: usize| ((e[i] + e[i + 1] + 1) >> 1) as u8;
    let three = |i: usize| ((e[i - 1] + 2 * e[i] + e[i + 1] + 2) >> 2) as u8;
    let fill = |f: &dyn Fn(usize, usize) -> u8| -> Pixels4 {
        std::array::from_fn(|y| std::array::from_fn(|x| f(x, y)))
    };
    let below = |i: usize| ((e[i.max(1) - 1] + 2 * e[i] + e[i + 1] + 2) >> 2) as u8;
    match mode {
        0 => {
            let sum: i32 = e[..4].iter().chain(&e[5..9]).sum();
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        1 => fill(&|x, y| (e[3 - y] + e[5 + x] - e[4]).clamp(0, 255) as u8),
        2 => fill(&|x, _| three(5 + x)),
        3 => fill(&|_, y| below(3 - y)),
        // down to the right
        4 => fill(&|x, y| three(4 + x - y)),
        // steeper
        5 => fill(&|x, y| match (2 * x + 1).checked_sub(y) {
            Some(d) if d % 2 == 1 => two(4 + d / 2),
            Some(d) => three(4 + d / 2),
            None => three(5 + x * 2 - y),
        }),
        // down to the left
        6 => fill(&|x, y| match x + y {
            6 => ((e[11] + 3 * e[12] + 2) >> 2) as u8,
            d => three(6 + d),
        }),
        // steeper
        7 => fill(&|x, y| match (x, y) {
            (3, 2) => three(10),
            (3, 3) => three(11),
            _ if y % 2 == 0 => two(5 + x + y / 2),
            _ => three(6 + x + y / 2),
        }),
        // flatter
        8 => fill(&|x, y| match (2 * y + 1).checked_sub(x) {
            Some(d) if d % 2 == 1 => two(3 - d / 2),
            Some(d) => three(4 - d / 2),
            None => three(3 + x - 2 * y),
        }),
        // up to the right
        _ => fill(&|x, y| match x + 2 * y {
            d @ (0 | 2 | 4) => two(2 - d / 2),
            d @ (1 | 3 | 5) => below(2 - d / 2),
            _ => e[0] as u8,
        }),
    }
}

/// How one macroblock is written.
struct Macro {
    /// the whole square's mode, or none when each 4x4 has its own
    whole: Option<usize>,
    modes: [usize; 16],
    colour: usize,
    dc: Block,
    luma: [Block; 16],
    chroma: [Block; 8],
}

impl Macro {
    fn empty(&self) -> bool {
        let none = |b: &Block| b.iter().all(|v| *v == 0);
        none(&self.dc) && self.luma.iter().chain(&self.chroma).all(none)
    }

    fn residue(&self, to: &mut impl Sink, probs: &Probs, near: &mut Near) {
        let (kind, first) = match self.whole {
            Some(_) => {
                let ctx = near.top[8] as usize + near.left[8] as usize;
                let any = tokens(to, probs, LUMA_DC, 0, ctx, &self.dc);
                (near.top[8], near.left[8]) = (any, any);
                (LUMA_REST, 1)
            }
            None => (LUMA_WHOLE, 0),
        };
        for (i, b) in self.luma.iter().enumerate() {
            near.block(to, probs, kind, first, i % 4, i / 4, b);
        }
        for (i, b) in self.chroma.iter().enumerate() {
            let plane = 4 + i / 4 * 2;
            near.block(to, probs, COLOUR, 0, plane + i % 2, plane + i / 2 % 2, b);
        }
    }
}

/// Which blocks above and to the left had coefficients: four of brightness, two of each colour, and
/// the macroblock's own first coefficients.
#[derive(Clone, Copy, Default)]
struct Near {
    top: [bool; 9],
    left: [bool; 9],
}

impl Near {
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        to: &mut impl Sink,
        probs: &Probs,
        kind: usize,
        first: usize,
        x: usize,
        y: usize,
        b: &Block,
    ) {
        let ctx = self.top[x] as usize + self.left[y] as usize;
        let any = tokens(to, probs, kind, first, ctx, b);
        (self.top[x], self.left[y]) = (any, any);
    }

    fn none(&mut self, whole: bool) {
        let n = if whole { 9 } else { 8 };
        self.top[..n].fill(false);
        self.left[..n].fill(false);
    }
}

fn write_whole_mode(to: &mut impl Sink, mode: usize) {
    let sideways = mode == TRUE_MOTION || mode == HORIZONTAL;
    to.put(sideways, 156);
    if sideways {
        to.put(mode == TRUE_MOTION, 128);
    } else {
        to.put(mode == VERTICAL, 163);
    }
}

fn write_colour_mode(to: &mut impl Sink, mode: usize) {
    to.put(mode != DC_PRED, 142);
    if mode != DC_PRED {
        to.put(mode != VERTICAL, 114);
        if mode != VERTICAL {
            to.put(mode != HORIZONTAL, 183);
        }
    }
}

fn write_mode(to: &mut impl Sink, mode: usize, p: &[u8; 9]) {
    for (i, p) in p.iter().enumerate().take(3) {
        to.put(mode != i, *p);
        if mode == i {
            return;
        }
    }
    to.put(mode >= 6, p[3]);
    if mode < 6 {
        to.put(mode != 3, p[4]);
        if mode != 3 {
            to.put(mode != 4, p[5]);
        }
    } else {
        for (i, p) in p.iter().enumerate().skip(6) {
            to.put(mode != i, *p);
            if mode == i {
                return;
            }
        }
    }
}

fn error(a: &Pixels4, b: &Pixels4) -> f32 {
    let (a, b) = (a.as_flattened(), b.as_flattened());
    let sum: i32 = a
        .iter()
        .zip(b)
        .map(|(a, b)| (*a as i32 - *b as i32).pow(2))
        .sum();
    sum as f32
}

struct Encoder {
    source: [Plane; 3],
    done: [Plane; 3],
    across: usize,
    down: usize,
    luma: Quant,
    dc: Quant,
    chroma: Quant,
    /// how much error one bit is worth
    price: f32,
    bits: [f32; 257],
}

impl Encoder {
    /// Tries the four modes for the whole square; the pixels of the best go to `done`'s copy `to`.
    fn whole(&self, x: usize, y: usize, near: &Near) -> (f32, Macro, [Pixels4; 16]) {
        let mut best: Option<(f32, Macro, [Pixels4; 16])> = None;
        for mode in 0..4 {
            let pred = predict::<16>(&self.done[0], x, y, mode);
            let pred: [Pixels4; 16] = std::array::from_fn(|b| {
                std::array::from_fn(|i| std::array::from_fn(|j| pred[b / 4 * 4 + i][b % 4 * 4 + j]))
            });
            let src: [Pixels4; 16] =
                std::array::from_fn(|b| self.source[0].get(x + b % 4 * 4, y + b / 4 * 4));
            let mut coded: [Block; 16] = std::array::from_fn(|b| forward(&src[b], &pred[b]));
            let mut firsts = forward_dc(&std::array::from_fn(|b| coded[b][0]));
            let mut m = Macro {
                whole: Some(mode),
                modes: [mode; 16],
                colour: 0,
                dc: self.dc.round(&mut firsts, 0),
                luma: std::array::from_fn(|b| self.luma.round(&mut coded[b], 1)),
                chroma: [[0; 16]; 8],
            };
            let firsts = inverse_dc(&firsts);
            let px: [Pixels4; 16] = std::array::from_fn(|b| {
                coded[b][0] = firsts[b];
                inverse(&coded[b], &pred[b])
            });
            let mut cost = self.cost();
            cost.put(true, 145);
            write_whole_mode(&mut cost, mode);
            let (chroma, mut near) = (std::mem::take(&mut m.chroma), *near);
            m.residue(&mut cost, &COEFFS, &mut near);
            m.chroma = chroma;
            let wrong: f32 = src.iter().zip(&px).map(|(a, b)| error(a, b)).sum();
            let score = wrong + self.price * cost.bits;
            if !best.as_ref().is_some_and(|b| score >= b.0) {
                best = Some((score, m, px));
            }
        }
        best.unwrap()
    }

    /// Chooses a mode for each 4x4, writing its pixels to `done`; gives up once worse than `limit`.
    fn parts(
        &mut self,
        x: usize,
        y: usize,
        near: &Near,
        modes: &ModesNear,
        limit: f32,
    ) -> Option<Macro> {
        let mut near = *near;
        let (mut top, mut left) = (modes.top, modes.left);
        let mut m = Macro {
            whole: None,
            modes: [0; 16],
            colour: 0,
            dc: [0; 16],
            luma: [[0; 16]; 16],
            chroma: [[0; 16]; 8],
        };
        let mut start = self.cost();
        start.put(false, 145);
        let mut total = self.price * start.bits;
        // the right column looks past the macroblock, always at the row above it
        let beyond: [u8; 4] = std::array::from_fn(|i| {
            let at = (x + 16 + i).min(if y > 0 {
                self.across * 16 - 1
            } else {
                usize::MAX
            });
            self.done[0].at(at as isize, y as isize - 1)
        });
        for b in 0..16 {
            let (bx, by) = (b % 4, b / 4);
            let (px, py) = ((x + bx * 4) as isize, (y + by * 4) as isize);
            let around: [u8; 13] = std::array::from_fn(|i| match i {
                0..=3 => self.done[0].at(px - 1, py + 3 - i as isize),
                9.. if bx == 3 => beyond[i - 9],
                _ => self.done[0].at(px + i as isize - 5, py - 1),
            });
            let src = self.source[0].get(px as usize, py as usize);
            let ctx = near.top[bx] as usize + near.left[by] as usize;
            let mut best = (f32::INFINITY, 0, [0; 16], src);
            for mode in 0..10 {
                let pred = predict4(&around, mode);
                let mut coded = forward(&src, &pred);
                let levels = self.luma.round(&mut coded, 0);
                let got = inverse(&coded, &pred);
                let mut cost = self.cost();
                write_mode(&mut cost, mode, &MODES[top[bx]][left[by]]);
                tokens(&mut cost, &COEFFS, LUMA_WHOLE, 0, ctx, &levels);
                let score = error(&src, &got) + self.price * cost.bits;
                if score < best.0 {
                    best = (score, mode, levels, got);
                }
            }
            total += best.0;
            if total >= limit {
                return None;
            }
            (m.modes[b], m.luma[b]) = (best.1, best.2);
            (top[bx], left[by]) = (best.1, best.1);
            let any = best.2.iter().any(|v| *v != 0);
            (near.top[bx], near.left[by]) = (any, any);
            self.done[0].set(px as usize, py as usize, &best.3);
        }
        Some(m)
    }

    fn colour(&mut self, x: usize, y: usize, near: &Near, m: &mut Macro) {
        let mut best = (f32::INFINITY, 0, [[0; 16]; 8], [[[0; 4]; 4]; 8]);
        for mode in 0..4 {
            let pred: [_; 2] = std::array::from_fn(|p| predict::<8>(&self.done[1 + p], x, y, mode));
            let (mut near, mut cost, mut wrong) = (*near, self.cost(), 0.0);
            write_colour_mode(&mut cost, mode);
            let (mut levels, mut px) = ([[0; 16]; 8], [[[0; 4]; 4]; 8]);
            for b in 0..8 {
                let (p, bx, by) = (b / 4, b % 2, b / 2 % 2);
                let src = self.source[1 + p].get(x + bx * 4, y + by * 4);
                let pred: Pixels4 = std::array::from_fn(|i| {
                    std::array::from_fn(|j| pred[p][by * 4 + i][bx * 4 + j])
                });
                let mut coded = forward(&src, &pred);
                levels[b] = self.chroma.round(&mut coded, 0);
                px[b] = inverse(&coded, &pred);
                wrong += error(&src, &px[b]);
                near.block(
                    &mut cost,
                    &COEFFS,
                    COLOUR,
                    0,
                    4 + p * 2 + bx,
                    4 + p * 2 + by,
                    &levels[b],
                );
            }
            let score = wrong + self.price * cost.bits;
            if score < best.0 {
                best = (score, mode, levels, px);
            }
        }
        (m.colour, m.chroma) = (best.1, best.2);
        for (b, px) in best.3.iter().enumerate() {
            self.done[1 + b / 4].set(x + b % 2 * 4, y + b / 2 % 2 * 4, px);
        }
    }

    fn cost(&self) -> Cost<'_> {
        Cost {
            table: &self.bits,
            bits: 0.0,
        }
    }
}

/// The modes of the blocks above and to the left of a macroblock.
#[derive(Clone, Copy, Default)]
struct ModesNear {
    top: [usize; 4],
    left: [usize; 4],
}

/// Walks a frame's macroblocks in order with what is above and to the left of each.
fn walk<N: Copy + Default>(
    across: usize,
    count: usize,
    turn: fn(&N, &N) -> N,
    mut f: impl FnMut(usize, &mut N),
) {
    let mut above = vec![N::default(); across];
    let mut left = N::default();
    for i in 0..count {
        if i % across == 0 {
            left = N::default();
        }
        let mut near = turn(&above[i % across], &left);
        f(i, &mut near);
        (above[i % across], left) = (near, near);
    }
}

fn near_blocks(above: &Near, left: &Near) -> Near {
    Near {
        top: above.top,
        left: left.left,
    }
}

fn near_modes(above: &ModesNear, left: &ModesNear) -> ModesNear {
    ModesNear {
        top: above.top,
        left: left.left,
    }
}

fn planes(w: usize, h: usize, rgb: &[u8]) -> [Plane; 3] {
    let (wide, high) = (w.next_multiple_of(16), h.next_multiple_of(16));
    let at = |x: usize, y: usize| {
        let i = (y.min(h - 1) * w + x.min(w - 1)) * 3;
        [rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32]
    };
    let mut y = Vec::with_capacity(wide * high);
    for i in 0..wide * high {
        let [r, g, b] = at(i % wide, i / wide);
        y.push(((16839 * r + 33059 * g + 6420 * b + (16 << 16) + (1 << 15)) >> 16) as u8);
    }
    // one colour for four pixels
    let half = |weights: [i32; 3]| {
        let mut out = Vec::with_capacity(wide * high / 4);
        for i in 0..wide * high / 4 {
            let (x, y) = (i % (wide / 2) * 2, i / (wide / 2) * 2);
            let four = [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
            let sum: i32 = four
                .iter()
                .flat_map(|p| p.iter().zip(weights).map(|(v, w)| v * w))
                .sum();
            out.push(((sum + (128 << 18) + (1 << 17)) >> 18).clamp(0, 255) as u8);
        }
        Plane {
            w: wide / 2,
            px: out,
        }
    };
    [
        Plane { w: wide, px: y },
        half([-9719, -19081, 28800]),
        half([28800, -24116, -4684]),
    ]
}

/// The probabilities that make the counted decisions cheapest, where saying so pays.
fn fitted(seen: &Tally, bits: &[f32; 257]) -> Probs {
    let mut out = COEFFS;
    for (kind, k) in out.iter_mut().enumerate() {
        for (band, b) in k.iter_mut().enumerate() {
            for (near, n) in b.iter_mut().enumerate() {
                for (node, p) in n.iter_mut().enumerate() {
                    let [yes, all] = seen.0[kind][band][near][node];
                    if yes == 0 && all == 0 {
                        continue;
                    }
                    let new = 255 - (yes as u64 * 255 / all as u64) as usize;
                    let new = new.max(1);
                    let cost = |p: usize| yes as f32 * bits[256 - p] + (all - yes) as f32 * bits[p];
                    let change = CHANGES[kind][band][near][node] as usize;
                    if cost(new) + bits[256 - change] + 8.0 < cost(*p as usize) + bits[change] {
                        *p = new as u8;
                    }
                }
            }
        }
    }
    out
}

/// An RGB picture as the contents of a "VP8 " chunk.
pub fn frame(w: usize, h: usize, rgb: &[u8], quality: f32) -> Vec<u8> {
    let q = quality as f64 / 100.0;
    let q = if q < 0.75 {
        q * 2.0 / 3.0
    } else {
        2.0 * q - 1.0
    };
    let index = (127.0 * (1.0 - q.cbrt())) as usize;
    // flat colours show the steps of their first coefficient most
    const COLOUR_DC: i32 = -2;
    let colour_dc = (index as i32 + COLOUR_DC).clamp(0, 117) as usize;
    let steps = |dc: i32, ac: i32| [dc, ac];
    let (dc, ac) = (DC[index] as i32, AC[index] as i32);
    let source = planes(w, h, rgb);
    let done = [0, 1, 2].map(|i| Plane {
        w: source[i].w,
        px: vec![0; source[i].px.len()],
    });
    let mut bits = [16.0; 257];
    (1..257).for_each(|p| bits[p] = -(p as f32 / 256.0).log2());
    let mut e = Encoder {
        source,
        done,
        across: w.div_ceil(16),
        down: h.div_ceil(16),
        luma: Quant {
            step: steps(dc, ac),
            bias: [96, 110],
        },
        dc: Quant {
            step: steps(dc * 2, (ac * 155 / 100).max(8)),
            bias: [96, 108],
        },
        chroma: Quant {
            step: steps(DC[colour_dc] as i32, ac),
            bias: [110, 115],
        },
        price: 0.025 * (ac * ac) as f32,
        bits,
    };
    let count = e.across * e.down;
    let across = e.across;

    let mut macros: Vec<Macro> = Vec::with_capacity(count);
    let mut seen = Tally(Box::default());
    let mut modes = vec![ModesNear::default(); across + 1];
    walk(across, count, near_blocks, |i, near| {
        let (x, y) = (i % across * 16, i / across * 16);
        if x == 0 {
            modes[across] = ModesNear::default();
        }
        let modes_near = near_modes(&modes[i % across], &modes[across]);
        let (score, whole, px) = e.whole(x, y, near);
        let mut m = e.parts(x, y, near, &modes_near, score).unwrap_or_else(|| {
            for (b, px) in px.iter().enumerate() {
                e.done[0].set(x + b % 4 * 4, y + b / 4 * 4, px);
            }
            whole
        });
        e.colour(x / 2, y / 2, near, &mut m);
        if m.empty() {
            near.none(m.whole.is_some());
        } else {
            m.residue(&mut seen, &COEFFS, near);
        }
        let after = ModesNear {
            top: std::array::from_fn(|i| m.modes[12 + i]),
            left: std::array::from_fn(|i| m.modes[i * 4 + 3]),
        };
        (modes[i % across], modes[across]) = (after, after);
        macros.push(m);
    });

    let probs = fitted(&seen, &e.bits);
    let empty = macros.iter().filter(|m| m.empty()).count();
    let full = ((255 * (count - empty) + count / 2) / count).clamp(1, 255) as u8;

    let mut head = Bits::new();
    head.number(0, 2); // the usual colours, and results may need clamping
    head.number(0, 1); // one quantizer for all
                       // the decoder smooths the blocks' edges, more the coarser the steps
    let smooth = (ac / 4 * 300 / 256).min(63);
    head.number(0, 1);
    head.number(if smooth < 2 { 0 } else { smooth as u32 }, 6);
    head.number(0, 3 + 1);
    head.number(0, 2); // the tokens in one part
    head.number(index as u32, 7);
    head.signed(0, 4);
    head.signed(0, 4);
    head.signed(0, 4);
    head.signed(COLOUR_DC, 4);
    head.signed(0, 4);
    head.number(0, 1);
    let nodes = |p: &Probs| {
        p.iter()
            .flatten()
            .flatten()
            .flatten()
            .copied()
            .collect::<Vec<u8>>()
    };
    for ((new, old), change) in nodes(&probs)
        .into_iter()
        .zip(nodes(&COEFFS))
        .zip(nodes(&CHANGES))
    {
        head.put(new != old, change);
        if new != old {
            head.number(new as u32, 8);
        }
    }
    head.number(1, 1);
    head.number(full as u32, 8);
    walk(across, count, near_modes, |i, near: &mut ModesNear| {
        let m = &macros[i];
        head.put(m.empty(), full);
        head.put(m.whole.is_some(), 145);
        if let Some(mode) = m.whole {
            write_whole_mode(&mut head, mode);
            *near = ModesNear {
                top: [mode; 4],
                left: [mode; 4],
            };
        } else {
            for (b, &mode) in m.modes.iter().enumerate() {
                let (top, left) = (&mut near.top[b % 4], &mut near.left[b / 4]);
                write_mode(&mut head, mode, &MODES[*top][*left]);
                (*top, *left) = (mode, mode);
            }
        }
        write_colour_mode(&mut head, m.colour);
    });
    let mut body = Bits::new();
    walk(across, count, near_blocks, |i, near| {
        let m = &macros[i];
        if m.empty() {
            near.none(m.whole.is_some());
        } else {
            m.residue(&mut body, &probs, near);
        }
    });

    let head = head.finish();
    // a key frame, to be shown, and how long its first part is
    let tag = 1 << 4 | head.len() << 5;
    let mut out = vec![
        tag as u8,
        (tag >> 8) as u8,
        (tag >> 16) as u8,
        0x9d,
        0x01,
        0x2a,
    ];
    out.extend((w as u16).to_le_bytes());
    out.extend((h as u16).to_le_bytes());
    out.extend(head);
    out.extend(body.finish());
    out
}
