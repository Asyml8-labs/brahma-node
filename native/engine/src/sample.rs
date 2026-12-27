// SPDX-License-Identifier: AGPL-3.0-only
//! Choosing the next token from a step's logits, and judging a speculative guess.
//!
//! Sampling follows transformers' order: repetition penalty (on the ids already seen: a seen
//! token's logit divided by the penalty when positive, multiplied when negative), temperature,
//! top-k (0 = off), then top-p over what is left, the kept set being the most likely tokens whose
//! preceding mass is under top_p. With top-k, top-p applies to the k renormalized. Temperature 0 is
//! plain argmax with no penalty, so greedy text stays the model's reference text.
//!
//! Draws come from one seeded generator per chat (xoshiro256++, seeded through SplitMix64), so the
//! same seed gives the same text.

/// The settings one chat samples with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl Params {
    pub fn greedy() -> Self {
        Params {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
        }
    }

    /// Whether the penalty applies: only when sampling (greedy text is the reference text).
    pub fn penalizes(&self) -> bool {
        self.temperature > 0.0 && self.repetition_penalty != 1.0
    }
}

/// xoshiro256++: small, fast, and the same stream on every platform for a seed.
#[derive(Debug, Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// The ids the repetition penalty applies to.
#[derive(Debug, Clone, Default)]
pub struct Seen(Vec<bool>);

impl Seen {
    pub fn new(vocab: usize, ids: &[u32]) -> Self {
        let mut s = Seen(vec![false; vocab]);
        s.extend(ids);
        s
    }

    pub fn add(&mut self, id: u32) {
        if let Some(b) = self.0.get_mut(id as usize) {
            *b = true;
        }
    }

    pub fn extend(&mut self, ids: &[u32]) {
        for &i in ids {
            self.add(i);
        }
    }

    fn get(&self, i: usize) -> bool {
        self.0.get(i).copied().unwrap_or(false)
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The tokens a chat may draw at temperature > 0.
enum Pick {
    /// Every token (top-p 1 and no top-k): e^(x - max) and their sum.
    All(Vec<f32>, f64),
    /// The kept set, most likely first, with weights summing to one.
    Kept(Vec<(usize, f64)>),
}

impl Pick {
    fn weight(&self, id: usize) -> f64 {
        match self {
            Pick::All(e, z) => e.get(id).map_or(0.0, |&a| a as f64 / z),
            Pick::Kept(k) => k.iter().find(|e| e.0 == id).map_or(0.0, |e| e.1),
        }
    }

    /// A draw, leaving out `skip` (its weight taken from the total). None when nothing is left.
    fn draw(&self, rng: &mut Rng, skip: Option<usize>) -> Option<u32> {
        match self {
            Pick::All(e, z) => {
                let gone = skip.map_or(0.0, |s| self.weight(s) * z);
                walk(e.iter().map(|&a| a as f64).enumerate(), z - gone, skip, rng)
            }
            Pick::Kept(k) => {
                let gone = skip.map_or(0.0, |s| self.weight(s));
                walk(k.iter().copied(), 1.0 - gone, skip, rng)
            }
        }
    }
}

/// A draw from (id, weight) pairs whose weights, `skip` left out, sum to `total`.
fn walk(
    items: impl Iterator<Item = (usize, f64)>,
    total: f64,
    skip: Option<usize>,
    rng: &mut Rng,
) -> Option<u32> {
    if total <= 1e-12 {
        return None;
    }
    let mut u = rng.uniform() * total;
    let mut last = None;
    for (i, w) in items {
        if w <= 0.0 || Some(i) == skip {
            continue;
        }
        last = Some(i as u32);
        u -= w;
        if u < 0.0 {
            break;
        }
    }
    last
}

/// e^x in f32 to within a few ulp, written without branches so a slice of them vectorizes
/// (Cephes' expf: x = n ln2 + r, e^r by a degree-5 polynomial, times 2^n by the exponent bits).
/// Exactly 0 below -87.3 (and for -inf), so a masked token never has weight.
#[inline(always)]
fn exp(x0: f32) -> f32 {
    let x = x0.clamp(-87.3, 88.3);
    // round to nearest by the 1.5 * 2^23 trick: the low bits of the sum are n
    let t = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let ni = (t.to_bits() as i32).wrapping_sub(0x4B40_0000);
    let n = t - 12_582_912.0;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let r2 = r * r;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_6e-1)
        * r
        + 5e-1;
    let y = p * r2 + r + 1.0;
    let e = y * f32::from_bits(((ni + 127) as u32) << 23);
    if x0 < -87.3 {
        0.0
    } else {
        e
    }
}

/// e^(x - m) for each x.
fn exp_shifted(x: &[f32], m: f32, out: &mut [f32]) {
    for (o, &a) in out.iter_mut().zip(x) {
        *o = exp(a - m);
    }
}

/// Candidates ranked before the whole vocabulary is.
const SAMPLE_K: usize = 256;

/// The `n` largest of `x` by value, ties to the lower id, most likely first. A bounded heap: one
/// pass that mostly compares against the worst kept, no sort of the whole vocabulary.
fn top(x: &[f32], n: usize) -> Vec<usize> {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;
    let rank = |a: &usize, b: &usize| x[*b].total_cmp(&x[*a]).then(a.cmp(b));
    if n >= x.len() {
        let mut o: Vec<usize> = (0..x.len()).collect();
        o.sort_unstable_by(rank);
        return o;
    }
    // ordered so the heap's top is the worst kept: the smallest value, then the larger id
    struct E(f32, usize);
    impl Ord for E {
        fn cmp(&self, o: &Self) -> Ordering {
            o.0.total_cmp(&self.0).then(self.1.cmp(&o.1))
        }
    }
    impl PartialOrd for E {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
            Some(self.cmp(o))
        }
    }
    impl PartialEq for E {
        fn eq(&self, o: &Self) -> bool {
            self.cmp(o) == Ordering::Equal
        }
    }
    impl Eq for E {}
    let mut h = BinaryHeap::with_capacity(n + 1);
    for (i, &v) in x.iter().enumerate() {
        if h.len() < n {
            h.push(E(v, i));
        } else if v > h.peek().map_or(f32::NEG_INFINITY, |e: &E| e.0) {
            // an equal value comes later, so its id is larger: it never displaces the kept one
            h.pop();
            h.push(E(v, i));
        }
    }
    let mut o: Vec<usize> = h.into_iter().map(|e| e.1).collect();
    o.sort_unstable_by(rank);
    o
}

/// The kept prefix of `cand` (most likely first, weights `w` summing to one over what can be
/// kept): each token whose preceding mass is under `top_p`. None when all of `cand` is kept.
fn nucleus(cand: &[usize], w: impl Fn(usize) -> f64, top_p: f64) -> Option<Vec<(usize, f64)>> {
    let mut before = 0.0f64;
    let mut kept = Vec::with_capacity(cand.len().min(64));
    for &i in cand {
        if before >= top_p {
            return Some(kept);
        }
        let q = w(i);
        kept.push((i, q));
        before += q;
    }
    None
}

fn renormalized(mut kept: Vec<(usize, f64)>) -> Pick {
    let total: f64 = kept.iter().map(|e| e.1).sum();
    for e in kept.iter_mut() {
        e.1 /= total;
    }
    Pick::Kept(kept)
}

fn pick(logits: &[f32], p: &Params, seen: Option<&Seen>) -> Pick {
    let t = p.temperature;
    let penal = p.penalizes();
    let r = p.repetition_penalty;
    let x: Vec<f32> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let mut l = l;
            if penal && seen.is_some_and(|s| s.get(i)) {
                l = if l < 0.0 { l * r } else { l / r };
            }
            l / t
        })
        .collect();
    let v = x.len();
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let ex = |i: usize| exp(x[i] - m) as f64;
    let top_p = p.top_p as f64;
    if p.top_k > 0 && p.top_k < v {
        // top-k: top-p over the k renormalized (the softmax's denominator cancels)
        let cand = top(&x, p.top_k);
        let e: Vec<f64> = cand.iter().map(|&i| ex(i)).collect();
        let z: f64 = e.iter().sum();
        let w = |i: usize| ex(i) / z;
        let kept = nucleus(&cand, w, top_p)
            .unwrap_or_else(|| cand.iter().zip(&e).map(|(&i, &q)| (i, q / z)).collect());
        return renormalized(kept);
    }
    let mut e = vec![0f32; v];
    exp_shifted(&x, m, &mut e);
    let z: f64 = e.iter().map(|&a| a as f64).sum();
    let w = |i: usize| e[i] as f64 / z;
    if top_p >= 1.0 {
        return Pick::All(e, z);
    }
    // Only the SAMPLE_K most likely are ranked first; when the nucleus runs past them, the whole
    // vocabulary is, so the kept set is the full sort's either way.
    let cand = top(&x, SAMPLE_K);
    let kept = match nucleus(&cand, w, top_p) {
        Some(k) => k,
        None if cand.len() < v => {
            let all = top(&x, v);
            nucleus(&all, w, top_p).unwrap_or_else(|| all.iter().map(|&i| (i, w(i))).collect())
        }
        None => cand.iter().map(|&i| (i, w(i))).collect(),
    };
    renormalized(kept)
}

/// The probabilities a token is drawn from, over the whole vocabulary (zero outside the kept set).
/// At temperature 0, all of the mass on the argmax.
pub fn distribution(logits: &[f32], p: &Params, seen: Option<&Seen>) -> Vec<f32> {
    let mut out = vec![0f32; logits.len()];
    if logits.is_empty() {
        return out;
    }
    if p.temperature <= 0.0 {
        out[argmax(logits) as usize] = 1.0;
        return out;
    }
    match pick(logits, p, seen) {
        Pick::All(e, z) => {
            for (o, a) in out.iter_mut().zip(e) {
                *o = (a as f64 / z) as f32;
            }
        }
        Pick::Kept(k) => {
            for (i, q) in k {
                out[i] = q as f32;
            }
        }
    }
    out
}

/// One token from `logits` [vocab]: argmax at temperature 0, else a draw from `distribution`.
pub fn sample(logits: &[f32], p: &Params, seen: Option<&Seen>, rng: &mut Rng) -> u32 {
    if p.temperature <= 0.0 || logits.is_empty() {
        return argmax(logits);
    }
    pick(logits, p, seen)
        .draw(rng, None)
        .unwrap_or_else(|| argmax(logits))
}

/// Keep `guess` at the position these logits predict? -> (kept, token): the guess when kept, else
/// the token to emit in its place. Greedy: kept when it is the argmax, else the argmax. Sampled:
/// kept with probability p(guess); else a draw from p without the guess (speculative sampling with
/// a point-mass draft), so each token's distribution is exactly ordinary sampling's.
pub fn judge(
    logits: &[f32],
    guess: u32,
    p: &Params,
    seen: Option<&Seen>,
    rng: &mut Rng,
) -> (bool, u32) {
    if p.temperature <= 0.0 || logits.is_empty() {
        let top = argmax(logits);
        return (top == guess, top);
    }
    let d = pick(logits, p, seen);
    let pg = d.weight(guess as usize);
    if pg > 0.0 && rng.uniform() < pg {
        return (true, guess);
    }
    match d.draw(rng, Some(guess as usize)) {
        Some(t) => (false, t),
        None => (true, guess), // every bit of mass was on the guess (pg rounding below 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(t: f32, top_p: f32, top_k: usize, pen: f32) -> Params {
        Params {
            temperature: t,
            top_p,
            top_k,
            repetition_penalty: pen,
        }
    }

    /// The kept set by a sort of the whole vocabulary, as the reference.
    fn full_sort(logits: &[f32], p: &Params) -> Vec<f32> {
        let t = p.temperature as f64;
        let x: Vec<f64> = logits.iter().map(|&l| l as f64 / t).collect();
        let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = x.iter().map(|a| (a - m).exp()).sum();
        let probs: Vec<f64> = x.iter().map(|a| (a - m).exp() / z).collect();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let cap = if p.top_k > 0 {
            p.top_k.min(order.len())
        } else {
            order.len()
        };
        order.truncate(cap);
        let mass: f64 = order.iter().map(|&i| probs[i]).sum();
        let (mut before, mut kept) = (0.0, vec![]);
        for &i in &order {
            if before >= p.top_p as f64 {
                break;
            }
            kept.push((i, probs[i] / mass));
            before += probs[i] / mass;
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        let mut out = vec![0f32; logits.len()];
        for (i, q) in kept {
            out[i] = (q / total) as f32;
        }
        out
    }

    #[test]
    fn fast_exp_is_within_a_few_ulp() {
        let mut x = -87.0f32;
        while x < 88.0 {
            let (got, want) = (exp(x), (x as f64).exp());
            assert!(
                ((got as f64 - want) / want).abs() < 4e-7,
                "{x}: {got} vs {want}"
            );
            x += 0.013;
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-200.0), 0.0);
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn a_masked_token_has_no_weight_and_is_never_drawn() {
        // a tool-call guard masks refused tokens to -inf; they must stay out of every draw
        let mut x = vec![f32::NEG_INFINITY; 1000];
        x[7] = 1.0;
        x[500] = 1.0;
        let mut rng = Rng::new(11);
        for p in [
            params(1.0, 1.0, 0, 1.0),
            params(1.0, 0.95, 0, 1.0),
            params(1.0, 1.0, 50, 1.0),
        ] {
            let d = distribution(&x, &p, None);
            assert_eq!(d.iter().filter(|&&q| q > 0.0).count(), 2);
            for _ in 0..2000 {
                let t = sample(&x, &p, None, &mut rng);
                assert!(t == 7 || t == 500, "drew masked token {t}");
                let (_, t) = judge(&x, 7, &p, None, &mut rng);
                assert!(t == 7 || t == 500, "judge emitted masked token {t}");
            }
        }
    }

    #[test]
    fn ranking_the_top_candidates_first_keeps_the_full_sorts_set() {
        let mut rng = Rng::new(3);
        // peaked (the nucleus fits in the first candidates) and flat (it runs past them)
        for spread in [8.0f64, 0.05] {
            let logits: Vec<f32> = (0..5000).map(|_| (rng.uniform() * spread) as f32).collect();
            for (top_p, top_k) in [(0.9, 0), (0.99, 0), (0.5, 300), (1.0, 40)] {
                let p = params(0.8, top_p, top_k, 1.0);
                let (got, want) = (distribution(&logits, &p, None), full_sort(&logits, &p));
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g == w) || (*g > 0.0 && (g - w).abs() <= 1e-5 * w),
                        "{g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn greedy_is_argmax_and_ignores_the_penalty() {
        let l = [0.1, 3.0, 2.0];
        let seen = Seen::new(3, &[1]);
        let mut r = Rng::new(0);
        assert_eq!(
            sample(&l, &params(0.0, 1.0, 0, 5.0), Some(&seen), &mut r),
            1
        );
    }

    #[test]
    fn same_seed_same_draws() {
        let l: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let p = params(0.8, 0.95, 0, 1.0);
        let a: Vec<u32> = {
            let mut r = Rng::new(7);
            (0..20).map(|_| sample(&l, &p, None, &mut r)).collect()
        };
        let mut r = Rng::new(7);
        let b: Vec<u32> = (0..20).map(|_| sample(&l, &p, None, &mut r)).collect();
        assert_eq!(a, b);
        let mut r = Rng::new(8);
        let c: Vec<u32> = (0..20).map(|_| sample(&l, &p, None, &mut r)).collect();
        assert_ne!(a, c);
    }

    #[test]
    fn top_k_and_top_p_keep_the_likely_set() {
        let l = [4.0, 3.0, 2.0, 1.0, 0.0];
        let d = distribution(&l, &params(1.0, 1.0, 2, 1.0), None);
        assert!(d[0] > 0.0 && d[1] > 0.0 && d[2..].iter().all(|&q| q == 0.0));
        let d = distribution(&l, &params(1.0, 0.5, 0, 1.0), None);
        assert!(d[0] == 1.0 && d[1..].iter().all(|&q| q == 0.0)); // p(top) = 0.64 > 0.5
        let s: f32 = distribution(&l, &params(1.0, 0.9, 0, 1.0), None)
            .iter()
            .sum();
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn penalty_lowers_seen_tokens() {
        let l = [2.0, 2.0, -1.0];
        let seen = Seen::new(3, &[0, 2]);
        let d = distribution(&l, &params(1.0, 1.0, 0, 2.0), Some(&seen));
        assert!(d[1] > d[0] && d[2] < distribution(&l, &params(1.0, 1.0, 0, 1.0), None)[2]);
    }

    #[test]
    fn sampled_frequencies_follow_the_distribution() {
        let l = [1.0, 0.0, -1.0];
        let p = params(1.0, 1.0, 0, 1.0);
        let d = distribution(&l, &p, None);
        let mut r = Rng::new(1);
        let mut n = [0usize; 3];
        for _ in 0..20000 {
            n[sample(&l, &p, None, &mut r) as usize] += 1;
        }
        for i in 0..3 {
            assert!((n[i] as f32 / 20000.0 - d[i]).abs() < 0.02, "{i}");
        }
    }

    #[test]
    fn judging_a_guess_keeps_the_distribution() {
        let l = [1.0, 0.5, 0.0];
        let p = params(1.0, 1.0, 0, 1.0);
        let d = distribution(&l, &p, None);
        let mut r = Rng::new(3);
        let mut n = [0usize; 3];
        for _ in 0..20000 {
            let (_, t) = judge(&l, 1, &p, None, &mut r);
            n[t as usize] += 1;
        }
        for i in 0..3 {
            assert!((n[i] as f32 / 20000.0 - d[i]).abs() < 0.02, "{i}");
        }
        let mut r = Rng::new(0);
        assert_eq!(judge(&l, 2, &Params::greedy(), None, &mut r), (false, 0));
        assert_eq!(judge(&l, 0, &Params::greedy(), None, &mut r), (true, 0));
    }
}
