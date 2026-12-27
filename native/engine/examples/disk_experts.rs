// SPDX-License-Identifier: AGPL-3.0-only
//! Decode speed of a model whose experts don't fit in the RAM they are given:
//! `cargo run --release -p brahma-engine --example disk_experts -- <model dir> <budget MB> [expert dtype] [tokens] [chats]`
//!
//! Greedy replies to a fixed list of prompts in one process, so what stays in RAM carries over
//! from chat to chat as it does in the app. The page cache hides the storage: run it in a
//! memory-limited cgroup with the caches dropped for the speed of a machine whose RAM is full.
//! The hash covers every token: two builds that answer alike print the same one.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use brahma_engine::gen::{Event, GenOptions, Generator, Request};
use brahma_engine::kv::KvType;
use brahma_engine::sample::Params;
use brahma_engine::tokenizer::Tokenizer;
use brahma_kernels::Dtype;

const PROMPTS: [&str; 6] = [
    "Write a Python function that merges two sorted lists, with tests.",
    "Explain how photosynthesis works to a curious teenager.",
    "Draft a polite email asking a landlord to fix a leaking tap.",
    "Compare TCP and UDP for a video call app.",
    "Write a SQL query for the top five customers by revenue, then explain it.",
    "Summarise the causes of the First World War.",
];

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: disk_experts <model dir> <budget MB> [expert dtype] [tokens] [chats]");
        std::process::exit(2);
    }
    let num = |i: usize, or: usize| a.get(i).map_or(or, |s| s.parse().expect("a number"));
    let dtype = a
        .get(3)
        .map_or(Dtype::Q8_0, |d| Dtype::parse(d).expect("dtype"));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let folder = Folder::open(a[1].as_ref()).expect("model folder");
    let tok = Tokenizer::from_dir(&folder.dir.join("tokenizer")).expect("tokenizer");
    let model = Arc::new(folder.model(Dtype::Q8_0).expect("model"));
    let experts = Arc::new(DiskExperts::new(&folder, dtype, num(2, 0) << 20, threads));
    let gen = Generator::new(
        model,
        Some(experts.clone()),
        GenOptions {
            threads,
            kv: KvType::F16,
            max_sessions: 1,
            prompt_chunk_ms: 0.0,
            prefix_cache_bytes: 0,
            speculate: 0,
            mtp: brahma_engine::draft::Mtp::Off,
        },
    );
    let mut hash = 0xcbf2_9ce4_8422_2325u64; // FNV-1a
    let (mut tokens, mut prompt_s, mut decode_s) = (0usize, 0f64, 0f64);
    for p in PROMPTS.iter().cycle().take(num(5, PROMPTS.len())) {
        let before = experts.reads();
        let chat = format!(
            "<|start_of_role|>user<|end_of_role|>{p}<|end_of_text|>\n\
             <|start_of_role|>assistant<|end_of_role|>"
        );
        let rx = gen.submit(Request {
            prompt: tok.encode(&chat, false),
            params: Params::greedy(),
            seed: 0,
            max_new: num(4, 48),
            eos: Vec::new(),
            stop_ids: Vec::new(),
            cache_scope: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tag: 0,
            constraint: None,
            probe: false,
            lens: 0,
            edit: None,
            images: Vec::new(),
        });
        let done = loop {
            match rx.recv().expect("the token loop") {
                Event::Token { id, .. } => {
                    hash = (hash ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3);
                }
                Event::Prefill { .. } => {}
                Event::Done(f) => break f,
            }
        };
        assert!(done.error.is_none(), "{:?}", done.error);
        let secs = done.elapsed_s - done.ttft_s;
        println!(
            "first token {:.2} s, {} tokens at {:.2} tok/s, {} reads",
            done.ttft_s,
            done.new_tokens,
            (done.new_tokens - 1) as f64 / secs,
            experts.reads() - before
        );
        tokens += done.new_tokens - 1;
        prompt_s += done.ttft_s;
        decode_s += secs;
    }
    println!(
        "all: first tokens {prompt_s:.2} s, decode {:.2} tok/s, {} reads, tokens {hash:016x}",
        tokens as f64 / decode_s,
        experts.reads()
    );
}
