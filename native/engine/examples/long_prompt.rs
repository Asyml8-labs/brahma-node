// SPDX-License-Identifier: AGPL-3.0-only
//! A long prompt read twice, its attention on the CPU and then on the GPU: the time of both,
//! chunk by chunk, and how far the odds of the next token move.
//! `cargo run --release -p brahma-engine --example long_prompt -- <model dir> <text file> [device]
//! [tokens] [cache type] [dense dtype] [experts dtype]`

use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use brahma_engine::forward::Item;
use brahma_engine::session::Session;
use brahma_engine::tokenizer::Tokenizer;
use brahma_engine::{KvType, Result};
use brahma_kernels::{device, Dtype};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;

/// Rows per pass, about what a node reads at a time.
const CHUNK: usize = 704;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: long_prompt <model dir> <text file> [device] [tokens] [cache type] [dense dtype] [experts dtype]");
        std::process::exit(2);
    }
    let arg = |i: usize, or: &str| a.get(i).cloned().unwrap_or_else(|| or.into());
    let tokens: usize = arg(4, "8192").parse().expect("tokens");
    let kv = KvType::parse(&arg(5, "fp32"))?;
    let dtype = |s: String| Dtype::parse(&s).expect("dtype");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());

    let folder = Folder::open(Path::new(&a[1]))?;
    let gpu = device::open(&arg(3, "auto")).expect("device");
    let name = gpu
        .as_ref()
        .map_or("none".into(), |g| g.info().description.clone());
    let model = folder.model_on(dtype(arg(6, "q8_0")), gpu)?;
    let experts = DiskExperts::new(&folder, dtype(arg(7, "q4_k")), 64 << 30, threads);
    let text = std::fs::read_to_string(&a[2]).expect("text");
    let mut ids = Tokenizer::from_dir(&Path::new(&a[1]).join("tokenizer"))?.encode(&text, false);
    ids.truncate(tokens);
    println!("{} tokens, cache {}, GPU: {name}", ids.len(), kv.name());

    let mut heads: [Vec<Vec<f32>>; 2] = Default::default();
    let mut attn: [Vec<f64>; 2] = Default::default();
    for (i, on) in [false, true].into_iter().enumerate() {
        model.gpu_attn.on.store(on, Relaxed);
        let mut sess = Session::for_model(&model.cfg, kv);
        let (mut all, mut mine) = (0.0, 0.0);
        for chunk in ids.chunks(CHUNK) {
            let t = std::time::Instant::now();
            let out = model.forward(
                &mut [Item {
                    sess: &mut sess,
                    ids: chunk,
                    images: &[],
                }],
                false,
                Some(&experts),
                threads,
                false,
                false,
                None,
            )?;
            all += t.elapsed().as_secs_f64();
            mine += out.times.attn;
            attn[i].push(out.times.attn);
            heads[i].push(out.logits);
        }
        // the first reading also loads the experts, so only the attention's times compare
        println!(
            "attention on the {}: {mine:.2} s of the prompt's {all:.1} s{}",
            if on { "GPU" } else { "CPU" },
            if on { "" } else { ", loading experts included" }
        );
    }

    // How far apart the odds of the next token are, 0 to 1. Not the raw logits: a 4-bit model rounds
    // its inputs, so a change of one part in a million in the attention already moves those by a
    // fifth (MiniCPM5 15B, CPU against CPU).
    let odds = |l: &[f32]| {
        let m = l.iter().cloned().fold(f32::MIN, f32::max);
        let p: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
        let sum: f32 = p.iter().sum();
        p.into_iter().map(|x| x / sum).collect::<Vec<f32>>()
    };
    let top = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    let mut same = 0;
    println!("depth   attention ms: CPU, GPU   odds moved   same next token");
    for (c, (x, y)) in heads[0].iter().zip(&heads[1]).enumerate() {
        let moved: f32 = odds(x)
            .iter()
            .zip(&odds(y))
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / 2.0;
        same += (top(x) == top(y)) as usize;
        println!(
            "{:6}  {:9.1} {:9.1}   {moved:6.3}   {}",
            ((c + 1) * CHUNK).min(ids.len()),
            attn[0][c] * 1e3,
            attn[1][c] * 1e3,
            top(x) == top(y)
        );
    }
    println!("same next token after {same} of {} chunks", heads[0].len());
    Ok(())
}
