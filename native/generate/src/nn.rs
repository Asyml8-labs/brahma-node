// SPDX-License-Identifier: AGPL-3.0-only
//! The layers every model here shares, by the names PyTorch gives their weights: `linear("a.b", x)`
//! is x · a.b.weightᵀ + a.b.bias. Shapes are ggml's, fastest axis first.
use std::ops::{Deref, DerefMut};

use brahma_ggml_sys::backend::T;
use brahma_ggml_sys::graph::{Net, Tensors};

/// A graph being built from one model's weights.
pub struct Build<'a, 'd> {
    pub g: Net<'d>,
    pub w: &'a Tensors,
}

impl<'d> Deref for Build<'_, 'd> {
    type Target = Net<'d>;
    fn deref(&self) -> &Net<'d> {
        &self.g
    }
}
impl DerefMut for Build<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.g
    }
}

impl Build<'_, '_> {
    /// A weight that must be there: the files are checked against their pinned hashes before a
    /// model is loaded, so a missing one is a mistake in this code.
    pub fn weight(&self, name: &str) -> T {
        self.w
            .get(name)
            .unwrap_or_else(|| panic!("the model has no weight {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.w.get(name).is_some()
    }

    fn bias(&self, name: &str, y: T, shape: [i64; 4]) -> T {
        match self.w.get(&format!("{name}.bias")) {
            Some(b) => self.add(y, self.reshape(b, shape)),
            None => y,
        }
    }

    pub fn linear(&self, name: &str, x: T) -> T {
        let y = self.mul_mat(self.weight(&format!("{name}.weight")), x);
        self.bias(name, y, [y.dim(0), 1, 1, 1])
    }

    /// Layer norm over the features, with its weights where the model has them.
    pub fn layer_norm(&self, name: &str, x: T, eps: f32) -> T {
        let y = self.norm(x, eps);
        match self.w.get(&format!("{name}.weight")) {
            Some(w) => self.bias(name, self.mul(y, w), [y.dim(0), 1, 1, 1]),
            None => y,
        }
    }

    pub fn rms(&self, name: &str, x: T, eps: f32) -> T {
        self.mul(
            self.rms_norm(x, eps),
            self.weight(&format!("{name}.weight")),
        )
    }

    /// Group norm of a picture [w, h, c, n].
    pub fn gnorm(&self, name: &str, x: T, eps: f32) -> T {
        let c = x.dim(2);
        let y = self.group_norm(x, 32, eps);
        let w = self.reshape(self.weight(&format!("{name}.weight")), [1, 1, c, 1]);
        self.bias(name, self.mul(y, w), [1, 1, c, 1])
    }

    pub fn conv(&self, name: &str, x: T, stride: i32, pad: i32) -> T {
        let y = self.conv_2d(self.weight(&format!("{name}.weight")), x, stride, pad);
        self.bias(name, y, [1, 1, y.dim(2), 1])
    }

    /// [d·heads, tokens, n] to [d, tokens, heads, n], ready for `attention`; no copy.
    pub fn heads(&self, x: T, heads: i64) -> T {
        let s = x.shape();
        let x = self.reshape(x, [s[0] / heads, heads, s[1], s[2]]);
        self.permute(x, [0, 2, 1, 3])
    }

    /// A picture [w, h, c, n] as a sequence [c, w·h, n].
    pub fn flatten(&self, x: T) -> T {
        let s = x.shape();
        let x = self.reshape(x, [s[0] * s[1], s[2], s[3], 1]);
        self.cont(self.permute(x, [1, 0, 2, 3]))
    }

    /// The reverse of `flatten`.
    pub fn unflatten(&self, x: T, w: i64, h: i64) -> T {
        let s = x.shape();
        let x = self.cont(self.permute(x, [1, 0, 2, 3]));
        self.reshape(x, [w, h, s[0], s[2]])
    }
}

/// The sinusoidal embedding of each value in `t`, cosines first (diffusers' flip_sin_to_cos with no
/// frequency shift): `dim` numbers per value.
pub fn sinusoid(t: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = Vec::with_capacity(t.len() * dim);
    for &t in t {
        let arg = |i: usize| t as f64 * (-(10000f64.ln()) * i as f64 / half as f64).exp();
        out.extend((0..half).map(|i| arg(i).cos() as f32));
        out.extend((0..half).map(|i| arg(i).sin() as f32));
    }
    out
}
