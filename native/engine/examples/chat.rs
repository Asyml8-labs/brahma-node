// SPDX-License-Identifier: AGPL-3.0-only
//! Chat with a model folder from the terminal, the way the phone apps run offline:
//! `cargo run --release -p brahma-engine --example chat -- <model dir> "<message>" [dtype] [max]`

use brahma_engine::chat::{Chat, Generate, Options};
use brahma_engine::jinja::{Clock, Map, Value};
use brahma_engine::sample::Params;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: chat <model dir> <message> [dtype] [max tokens]");
        std::process::exit(2);
    }
    let mut o = Options::default();
    if let Some(d) = a.get(3) {
        o.dtype = brahma_kernels::Dtype::parse(d).expect("dtype");
    }
    let max = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let t = std::time::Instant::now();
    let chat = Chat::open(std::path::Path::new(&a[1]), &o).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let g = Generate {
        params: Params::greedy(),
        max_tokens: max,
        seed: 0,
        now: Clock::now_local(),
    };
    let mut user = Map::new();
    user.insert("role", "user");
    user.insert("content", a[2].as_str());
    let msgs = Value::from(vec![Value::from(user)]);
    let done = chat
        .reply(&msgs, &g, |s| {
            print!("{s}");
            std::io::stdout().flush().ok();
            true
        })
        .expect("reply");
    println!();
    eprintln!(
        "{:?}; {:.1} tok/s decode; {} expert reads",
        done,
        done.new_tokens as f64 / done.decode_secs.max(1e-9),
        chat.expert_reads()
    );
}
