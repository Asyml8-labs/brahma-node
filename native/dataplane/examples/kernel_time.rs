// SPDX-License-Identifier: AGPL-3.0-only
//! Time the linked LayerCompute on one expert file: `cargo run --release --example kernel_time -- FILE [ROWS]`.
use std::time::Instant;

use brahma_dataplane::compute::default_compute;
use brahma_dataplane::store::{open_expert, Precision};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = args.get(1).and_then(|r| r.parse().ok()).unwrap_or(1);
    let c = default_compute();
    for prec in [
        Precision::Fp32,
        Precision::Fp16,
        Precision::Bf16,
        Precision::Int8,
    ] {
        let w = open_expert("L0.E0", std::path::Path::new(&args[0]), prec, None).unwrap();
        let x = vec![0.01f32; rows * w.hidden];
        let mut y = vec![0f32; rows * w.hidden];
        for _ in 0..20 {
            c.swiglu(&w, &x, rows, &mut y).unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..200 {
            let t = Instant::now();
            c.swiglu(&w, &x, rows, &mut y).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "{} {}x{} rows {rows}: {:.1} us",
            prec.name(),
            w.hidden,
            w.ffn,
            best * 1e6
        );
    }
}
