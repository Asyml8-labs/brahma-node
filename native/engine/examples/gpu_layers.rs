// SPDX-License-Identifier: AGPL-3.0-only
//! What a layer's attention and experts cost on this machine's GPU and on its CPU, without a model.
//!
//!   cargo run --release -p brahma-engine --example gpu_layers -- [--gpu metal] [--threads 10]
//!     [--layers 8] [--weights 13000] [--depths 0,2000,8000,31000] [--rows 1,5,21,64,263,1055]
//!
//! The shapes are MiniCPM5 15B's: 32 heads of 128 with 2 key/value heads, 160 experts of 2048x512.
//! `--weights` puts that many small matrices on the GPU first, as a loaded model's experts are.
//! The last lines read a cache on the CPU before and after the GPU has read it, and a copy of it.
use std::time::Instant;

use brahma_engine::attn::{attend, Seq, Shape};
use brahma_engine::attn_gpu::GpuAttn;
use brahma_engine::kv::KvType;
use brahma_engine::session::Kv;
use brahma_kernels::device::{self, DevFfn, DevMatrix, FfnJob, Gpu};
use brahma_kernels::{Dtype, Matrix, Store};

const SHAPE: Shape = Shape {
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    window: 0,
    scale: 0.088_388_35,
};
const QD: usize = 32 * 128;
const KVD: usize = 2 * 128;
const W: usize = QD + 2 * KVD;
const HIDDEN: usize = 2048;
const FFN: usize = 512;

fn arg(name: &str, default: &str) -> String {
    let mut args = std::env::args().skip_while(|a| a != name);
    args.nth(1).unwrap_or_else(|| default.into())
}

fn list(name: &str, default: &str) -> Vec<usize> {
    let all = arg(name, default);
    all.split(',').map(|x| x.parse().unwrap()).collect()
}

fn rand(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// The middle time of a few calls of `f`, in ms.
fn ms(mut f: impl FnMut()) -> f64 {
    let mut all = Vec::new();
    let start = Instant::now();
    while all.len() < 3 || (all.len() < 50 && start.elapsed().as_millis() < 500) {
        let t = Instant::now();
        f();
        all.push(t.elapsed().as_secs_f64() * 1e3);
    }
    all.sort_by(f64::total_cmp);
    all[all.len() / 2]
}

fn matrix(rows: usize, cols: usize, seed: &mut u64) -> Matrix {
    let w = rand(rows * cols, seed);
    let half = w.iter().map(|&x| brahma_kernels::conv::f32_to_f16(x));
    Matrix::from_f16(Store::from_vec(half.collect()), rows, cols, Dtype::Q4K).unwrap()
}

/// One layer's keys and values, FP16.
type Cache = (Vec<u8>, Vec<u8>);

fn seq(c: &Cache, p0: usize, rows: usize) -> Seq<'_> {
    let kv = |b| Kv::Packed(KvType::F16, b);
    Seq {
        k: kv(&c.0),
        v: kv(&c.1),
        p0,
        rows,
        x0: 0,
    }
}

fn attention(gpu: &Gpu, layers: usize, threads: usize, seed: &mut u64) {
    let (depths, rows) = (
        list("--depths", "0,2000,8000,31000"),
        list("--rows", "1,5,21,64,263,1055"),
    );
    let most = rows.iter().max().unwrap();
    let end = depths.iter().max().unwrap() + most;
    let caches: Vec<Cache> = (0..layers)
        .map(|_| {
            let mut half = || {
                let mut b = Vec::new();
                KvType::F16.encode(&rand(end * KVD, seed), &mut b);
                b
            };
            (half(), half())
        })
        .collect();
    let qkv = rand(most * W, seed);
    let mut out = vec![0f32; most * QD];
    let cpu = |caches: &[Cache], p0, rows, out: &mut [f32]| {
        let one = ms(|| {
            for c in caches {
                attend(&SHAPE, &[seq(c, p0, rows)], &qkv, W, out, threads);
            }
        });
        one / caches.len() as f64
    };
    let deep = end - 1;
    let before = cpu(&caches, deep, 1, &mut out);
    println!("attention, ms a layer: depth, rows, CPU, GPU");
    for &p0 in &depths {
        for &rows in &rows {
            let on_cpu = cpu(&caches[..1], p0, rows, &mut out);
            let g = GpuAttn::new(None);
            let on_gpu = ms(|| {
                for c in &caches {
                    g.attend(gpu, &SHAPE, &seq(c, p0, rows), &qkv, W, &mut out)
                        .unwrap();
                }
            }) / layers as f64;
            println!("{p0:>6} {rows:>5} {on_cpu:>9.2} {on_gpu:>9.2}");
        }
    }
    let after = cpu(&caches, deep, 1, &mut out);
    let copy = caches.clone();
    let copied = cpu(&copy, deep, 1, &mut out);
    println!(
        "one row at {deep} on the CPU, ms a layer: {before:.3} before the GPU read the cache, \
         {after:.3} after, {copied:.3} on a copy of it"
    );
}

fn experts(gpu: &Gpu, seed: &mut u64) {
    let (up, down) = (matrix(2 * FFN, HIDDEN, seed), matrix(HIDDEN, FFN, seed));
    let all: Vec<DevFfn> = (0..160)
        .map(|_| DevFfn::new(gpu, &up, &down, true, None).unwrap())
        .collect();
    println!("experts, ms a layer: rows of the prompt, experts, rows each, GPU");
    for (rows, n) in [(1, 16), (21, 112), (263, 160), (1055, 160)] {
        let m = (rows * 16usize).div_ceil(n);
        let x = rand(m * HIDDEN, seed);
        let mut outs = vec![vec![0f32; m * HIDDEN]; n];
        let t = ms(|| {
            let mut jobs: Vec<FfnJob<'_>> = all
                .iter()
                .zip(outs.iter_mut())
                .map(|(ffn, out)| FfnJob { ffn, x: &x, m, out })
                .collect();
            device::run_ffns(&mut jobs).unwrap();
        });
        println!("{rows:>6} {n:>5} {m:>5} {t:>9.2}");
    }
}

fn main() {
    let gpu = device::open(&arg("--gpu", "metal")).unwrap().unwrap();
    let threads: usize = arg("--threads", "10").parse().unwrap();
    let layers: usize = arg("--layers", "8").parse().unwrap();
    let weights: usize = arg("--weights", "13000").parse().unwrap();
    let mut seed = 7;
    let small = matrix(32, 256, &mut seed);
    let held: Vec<DevMatrix> = (0..weights)
        .map(|_| DevMatrix::new(&gpu, &small).unwrap())
        .collect();
    println!("{:?}, {} small matrices held", gpu.info(), held.len());
    experts(&gpu, &mut seed);
    attention(&gpu, layers, threads, &mut seed);
}
