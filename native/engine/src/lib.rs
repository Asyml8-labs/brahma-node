// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma's token-node engine: the dense layers (attention with fused QKV, norms, router, shared
//! expert, dense MLP, LM head), each chat's KV cache and the whole layer loop, in Rust.
//!
//! The dense weights sit at one precision chosen at load (fp32, fp16, bf16, q8_0, int8, q6_k,
//! q5_k, q4_k: brahma-kernels matrices, ggml's dot products for the block formats). A prompt pass
//! and a decode step are the same call, `Model::forward`, over items of (session, new tokens):
//! the projections run as one product over every row (each row exactly what it gives alone), the
//! attention per session over its own cache, the routed experts this node holds in one
//! `run_layer` call per layer, the others through a `Remote`. Python makes one call per step with
//! the GIL released.

pub mod about;
pub mod attn;
pub mod attn_gpu;
pub mod chat;
pub mod chattemplate;
pub mod config;
pub mod delta;
pub mod disk;
pub mod draft;
pub mod dsv4;
pub mod edit;
pub mod folder;
pub mod forward;
pub mod gen;
pub mod hot;
pub mod image;
pub mod jinja;
pub mod kv;
pub mod model;
pub mod mtp;
pub mod ops;
pub mod qwen4;
pub mod sample;
pub mod session;
pub mod stops;
pub mod tokenizer;
pub mod toolgrammar;
pub mod vision;

pub use config::Config;
pub use edit::Edit;
pub use forward::{Image, Item, LayerProbe, Out, Remote, RowTag, Rows, Tagged, Times, Vertices};
pub use gen::{Event, Finished, GenOptions, Generator, Load, PromptImage, Request};
pub use kv::KvType;
pub use model::{Builder, Model};
pub use session::{Kv, Session};

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn err(s: impl Into<String>) -> Error {
    Error(s.into())
}
