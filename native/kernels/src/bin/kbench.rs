// SPDX-License-Identifier: AGPL-3.0-only
//! Per-expert time for each weight dtype at a few row counts.
//!
//!   brahma-kbench [--hidden 1024] [--ffn 512] [--threads 1] [--experts 64] [--rows 1,8,125]
//!
//! "hot" runs one expert over and over (its weights stay in cache); "cold" cycles through
//! --experts experts, as a decode step does across a layer's experts.
use std::time::Instant;

use brahma_kernels::{conv::f32_to_f16, Dtype, Expert, Features, Opts, Store};

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let hidden: usize = arg(&args, "--hidden", "1024").parse().unwrap();
    let ffn: usize = arg(&args, "--ffn", "512").parse().unwrap();
    let threads: usize = arg(&args, "--threads", "1").parse().unwrap();
    let n_exp: usize = arg(&args, "--experts", "64").parse().unwrap();
    let rows: Vec<usize> = arg(&args, "--rows", "1,8,125")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let dtypes: Vec<Dtype> = arg(&args, "--dtypes", "fp32,fp16,bf16,int8,q8_0,q6_k,q5_k,q4_k")
        .split(',')
        .map(|s| Dtype::parse(s).unwrap())
        .collect();
    println!(
        "features {:?}  hidden {hidden} ffn {ffn} threads {threads}",
        Features::detect().names()
    );
    let mut seed = 1u64;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    };
    let srcs: Vec<(Vec<u16>, Vec<u16>)> = (0..n_exp)
        .map(|_| {
            let g = rnd(2 * ffn * hidden, 0.1)
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect();
            let d = rnd(hidden * ffn, 0.1)
                .iter()
                .map(|&v| f32_to_f16(v))
                .collect();
            (g, d)
        })
        .collect();
    let opts = Opts::threads(threads);
    println!(
        "{:<6} {:>5} {:>10} {:>10} {:>10}",
        "dtype", "rows", "hot ms", "cold ms", "GB/s cold"
    );
    for dt in dtypes {
        let es: Vec<Expert> = srcs
            .iter()
            .map(|(g, d)| {
                Expert::from_f16(
                    Store::from_vec(g.clone()),
                    Store::from_vec(d.clone()),
                    hidden,
                    ffn,
                    dt,
                )
                .unwrap()
            })
            .collect();
        for &m in &rows {
            let x = rnd(m * hidden, 2.0);
            let mut y = vec![0f32; m * hidden];
            let reps = (200_000_000 / (m * es[0].macs_per_row())).clamp(5, 2000);
            es[0].forward(&x, m, &mut y, &opts).unwrap();
            let mut hot = f64::INFINITY;
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..reps {
                    es[0].forward(&x, m, &mut y, &opts).unwrap();
                }
                hot = hot.min(t.elapsed().as_secs_f64() / reps as f64);
            }
            let mut cold = f64::INFINITY;
            for _ in 0..3 {
                let t = Instant::now();
                let n = reps.max(n_exp);
                for i in 0..n {
                    es[i % n_exp].forward(&x, m, &mut y, &opts).unwrap();
                }
                cold = cold.min(t.elapsed().as_secs_f64() / n as f64);
            }
            let gbs = es[0].nbytes() as f64 / cold / 1e9;
            println!(
                "{:<6} {:>5} {:>10.4} {:>10.4} {:>10.1}",
                dt.name(),
                m,
                hot * 1e3,
                cold * 1e3,
                gbs
            );
        }
    }
}
