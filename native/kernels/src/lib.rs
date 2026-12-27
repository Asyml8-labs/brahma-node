// SPDX-License-Identifier: AGPL-3.0-only
//! Expert kernels for Brahma's CPU inference mesh.
//!
//! A mixture-of-experts layer on a CPU node is a handful of small SwiGLU experts per token. Decode
//! reads every weight once per step, so it is bound by memory bandwidth and by how many bytes a
//! weight takes; prefill reuses each weight across many rows, so it is bound by arithmetic. This
//! crate computes experts and plain linear layers for four weight forms:
//!
//! | dtype | storage                               | arithmetic                                   |
//! |-------|---------------------------------------|----------------------------------------------|
//! | fp32  | `[k][n]` (torch's FP32 kernel layout) | FMA chain per output (NEON; AVX2+FMA; scalar) |
//! | fp16  | `[n][k]` (the expert file itself)     | FCVTL to FP32, FMA in FP32                    |
//! | bf16  | `[n][k]`                              | BFMMLA (inputs rounded to BF16), FP32 sums    |
//! | int8  | qkern's packed Q8 blocks              | SMMLA / SDOT / scalar, exact int32 per block  |
//!
//! Every kernel computes a row's outputs in an order that does not depend on how many rows share
//! the call, on the thread split, or on the tile shape, so a batched decode row is bit for bit the
//! same as that row computed alone (brahma's `ExpertKernel.rows` relies on it). INT8 reproduces
//! qkern's arithmetic exactly. `cpu::Features` picks instructions at run time.
//!
//! Entry points: [`Expert`] (from tensors, or [`safetensors::read_expert`] from an expert file),
//! [`run_layer`] for every (expert, rows) job of a layer on one persistent pool, and [`linear`].

// Kernel code indexes several arrays in lockstep and passes raw shapes explicitly.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord
)]

pub mod blocks;
pub mod conv;
pub mod cpu;
pub mod device;
pub mod expert;
mod kbf16;
mod kdot;
mod kf32;
pub mod kq8;
pub mod matrix;
pub mod pool;
pub mod reference;
pub mod safetensors;
pub mod selfcheck;
pub mod store;

pub use cpu::Features;
pub use expert::{linear, linear_normed, run_layer, Expert, Job, Opts};
pub use matrix::{q8_0_repacks, Dtype, Matrix, Weights};
pub use store::{Error, Keep, Result, Store};

/// Crate version and the kernel arithmetic revision (bumped when any kernel's bits change).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ARITH_REVISION: u32 = 1;

#[cfg(test)]
mod tests;
