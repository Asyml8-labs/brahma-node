// SPDX-License-Identifier: AGPL-3.0-only
//! One layer of experts two ways: each expert's `forward` (one thread) on expertd's pool, against
//! brahma-kernels' `run_layer` for the whole layer on its own pool of the same size.
//! `cargo run --release --example layer_time -- EXPERTS_DIR [THREADS]`
use std::sync::Arc;
use std::time::Instant;

use brahma_dataplane::compute::{default_compute, LayerCompute};
use brahma_dataplane::pool::Pool;
use brahma_dataplane::store::{open_expert, Precision, Weights};

fn p50(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2] * 1e6
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = args.get(1).and_then(|t| t.parse().ok()).unwrap_or(8);
    let pool = Pool::new(threads, 1 << 20);
    let compute: Arc<dyn LayerCompute> = Arc::from(default_compute());
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for prec in [Precision::Fp16, Precision::Int8] {
        let experts: Vec<Arc<_>> = (0..8)
            .map(|e| {
                Arc::new(
                    open_expert(
                        &format!("L0.E{e}"),
                        format!("{}/L0.E{e}.safetensors", args[0]).as_ref(),
                        prec,
                        None,
                    )
                    .unwrap(),
                )
            })
            .collect();
        let h = experts[0].hidden;
        for rows in [1usize, 4] {
            let x = Arc::new(vec![0.01f32; rows * h]);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for it in 0..400 {
                let t = Instant::now();
                let rxs: Vec<_> = experts
                    .iter()
                    .map(|e| {
                        let (e, x, c) = (e.clone(), x.clone(), compute.clone());
                        pool.admit(rows, false);
                        pool.run(rows, false, move || {
                            let mut y = vec![0f32; rows * h];
                            c.swiglu(&e, &x, rows, &mut y).unwrap();
                            y
                        })
                    })
                    .collect();
                rt.block_on(async {
                    for r in rxs {
                        r.await.unwrap();
                    }
                });
                if it >= 50 {
                    a.push(t.elapsed().as_secs_f64());
                }
                let t = Instant::now();
                let mut outs: Vec<Vec<f32>> = (0..8).map(|_| vec![0f32; rows * h]).collect();
                let mut jobs: Vec<brahma_kernels::Job> = experts
                    .iter()
                    .zip(outs.iter_mut())
                    .map(|(e, o)| {
                        let Weights::Kernel(k) = &e.weights else {
                            panic!("not a kernel expert")
                        };
                        brahma_kernels::Job {
                            expert: k,
                            x: &x,
                            m: rows,
                            out: o,
                        }
                    })
                    .collect();
                brahma_kernels::run_layer(&mut jobs, &brahma_kernels::Opts::threads(threads))
                    .unwrap();
                if it >= 50 {
                    b.push(t.elapsed().as_secs_f64());
                }
            }
            println!("{} rows {rows}: forward on expertd pool {:.1} us | run_layer {:.1} us (p50, 8 experts, {threads} threads)", prec.name(), p50(a), p50(b));
        }
    }
}
