// SPDX-License-Identifier: AGPL-3.0-only
//! PyTorch's CPU random numbers: the same seed gives the noise torch.randn gives, so a picture made
//! by the Python path before can be made again.

pub struct Rng {
    mt: [u32; 624],
    at: usize,
}

impl Rng {
    /// The Mersenne Twister, MT19937, as torch.Generator("cpu").manual_seed(seed).
    pub fn new(seed: u32) -> Rng {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Rng { mt, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mag = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.mt[i] = self.mt[(i + 397) % 624] ^ (y >> 1) ^ mag;
            }
            self.at = 0;
        }
        let mut y = self.mt[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn uniform(&mut self) -> f32 {
        (self.next() & 0xff_ffff) as f32 / 16_777_216.0
    }

    /// `n` normal values (n of at least 16, as every latent is).
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        assert!(n >= 16, "randn: {n} values");
        let mut x: Vec<f32> = (0..n).map(|_| self.uniform()).collect();
        let fill = |b: &mut [f32]| {
            for j in 0..8 {
                let r = (-2.0 * (1.0 - b[j]).ln()).sqrt();
                let (s, c) = (2.0 * std::f32::consts::PI * b[j + 8]).sin_cos();
                b[j] = r * c;
                b[j + 8] = r * s;
            }
        };
        x.chunks_exact_mut(16).for_each(fill);
        if n % 16 != 0 {
            let last = &mut x[n - 16..];
            for v in last.iter_mut() {
                *v = self.uniform();
            }
            fill(last);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch.randn(20, generator=torch.Generator().manual_seed(7)), torch 2.15.0
    #[test]
    fn matches_torch() {
        let want = include_str!("testdata/randn_seed7_20.txt");
        let want: Vec<f32> = want
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let got = Rng::new(7).randn(20);
        assert_eq!(want.len(), 20);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{got:?}\n{want:?}");
        }
    }
}
