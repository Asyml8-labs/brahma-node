// SPDX-License-Identifier: AGPL-3.0-only
use crate::conv::{f16_to_f32, f32_to_f16};
use crate::cpu::Features;
use crate::expert::{linear, run_layer, Expert, Job, Opts};
use crate::matrix::{Dtype, Matrix};
use crate::reference;
use crate::safetensors;
use crate::store::Store;

/// Deterministic pseudo-random floats, roughly N(0, scale^2) (sum of 4 uniforms).
fn randn(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / (1u64 << 24) as f32 - 0.5
    };
    (0..n)
        .map(|_| (next() + next() + next() + next()) * scale * 1.732)
        .collect()
}

fn f16s(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

/// FP16-representable weights [n][k] as FP16 bits and as FP32.
fn weights(n: usize, k: usize, seed: u64) -> (Vec<u16>, Vec<f32>) {
    let h = f16s(&randn(n * k, seed, 0.05));
    let f = h.iter().map(|&b| f16_to_f32(b)).collect();
    (h, f)
}

fn transpose(w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut t = vec![0f32; n * k];
    for r in 0..n {
        for c in 0..k {
            t[c * n + r] = w[r * k + c];
        }
    }
    t
}

/// Every stored form of one weight matrix: (name, matrix, tolerance against its own reference).
fn forms(n: usize, k: usize, seed: u64) -> Vec<(&'static str, Matrix, f64)> {
    let (h, f) = weights(n, k, seed);
    let mut v = vec![
        (
            "fp32-kmajor",
            Matrix::f32_kmajor(Store::from_vec(transpose(&f, n, k)), n, k).unwrap(),
            1e-5,
        ),
        (
            "fp32-rows",
            Matrix::f32_rows(Store::from_vec(f.clone()), n, k).unwrap(),
            1e-5,
        ),
        (
            "fp16",
            Matrix::f16_rows(Store::from_vec(h.clone()), n, k).unwrap(),
            1e-5,
        ),
        (
            "bf16",
            Matrix::from_f16(Store::from_vec(h.clone()), n, k, Dtype::Bf16).unwrap(),
            1e-5,
        ),
        (
            "bf16-mmla",
            Matrix::from_f16(Store::from_vec(h.clone()), n, k, Dtype::Bf16)
                .unwrap()
                .into_bf16_mmla(),
            1e-4,
        ),
    ];
    for dt in [Dtype::Q8_0, Dtype::Q6K, Dtype::Q5K, Dtype::Q4K] {
        if let Ok(w) = Matrix::from_f16(Store::from_vec(h.clone()), n, k, dt) {
            v.push((dt.name(), w, 1e-5));
        }
    }
    if n % 4 == 0 && k % 32 == 0 {
        v.push((
            "int8",
            Matrix::from_f16(Store::from_vec(h), n, k, Dtype::Int8).unwrap(),
            1e-5,
        ));
    }
    v
}

fn feature_sets() -> Vec<(&'static str, Features)> {
    let hw = Features::detect();
    let mut v = vec![("detected", hw), ("generic", Features::generic())];
    if hw.i8mm {
        v.push(("no-i8mm", hw.without("i8mm")));
    }
    if hw.bf16 {
        v.push(("no-bf16", hw.without("bf16")));
    }
    v
}

fn run_linear(w: &Matrix, x: &[f32], m: usize, threads: usize, f: Features) -> Vec<f32> {
    let mut y = vec![f32::NAN; m * w.n];
    linear(
        w,
        x,
        m,
        &mut y,
        &Opts {
            threads,
            features: f,
            min_task_macs: 1.0,
            gemm: false,
            swiglu_limit: 0.0,
        },
    )
    .unwrap();
    y
}

const SHAPES: &[(usize, usize)] = &[
    (64, 96),
    (36, 96),
    (100, 64),
    (128, 1024),
    (52, 72),
    (7, 13),
    (130, 37),
    (96, 1056),
];

#[test]
fn linear_matches_reference_every_form_and_isa() {
    for &(n, k) in SHAPES {
        for (name, w, tol) in forms(n, k, (n * 31 + k) as u64) {
            for m in [1usize, 2, 3, 4, 5, 8, 9] {
                let x = randn(m * k, (m * 7 + n) as u64, 1.0);
                let want = reference::matrix(&w, &x, m);
                for (fname, f) in feature_sets() {
                    let y = run_linear(&w, &x, m, 1, f);
                    let e = reference::rel_err(&y, &want);
                    assert!(
                        e < tol * (k as f64).sqrt(),
                        "{name} {n}x{k} m={m} {fname}: rel err {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn simd_and_generic_give_the_same_bits() {
    // FP32, FP16 and INT8: the vector kernels do exactly the generic arithmetic.
    for &(n, k) in SHAPES {
        for (name, w, _) in forms(n, k, (n + k) as u64) {
            if name == "bf16-mmla" {
                continue; // BFMMLA rounds its intermediate sums to odd; checked against tolerance above
            }
            for m in [1usize, 3, 4, 6] {
                let x = randn(m * k, (m + n * k) as u64, 2.0);
                let base = run_linear(&w, &x, m, 1, Features::generic());
                for (fname, f) in feature_sets() {
                    let y = run_linear(&w, &x, m, 1, f);
                    assert!(
                        y.iter().zip(&base).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{name} {n}x{k} m={m}: {fname} differs from generic"
                    );
                }
            }
        }
    }
}

#[test]
fn rows_are_independent_of_batch_and_threads() {
    for &(n, k) in &[
        (128usize, 1024usize),
        (100, 64),
        (36, 96),
        (130, 37),
        (96, 1056),
    ] {
        for (name, w, _) in forms(n, k, (3 * n + k) as u64) {
            for (fname, f) in feature_sets() {
                let m = 37;
                let x = randn(m * k, (n * 5 + k) as u64, 1.0);
                let alone: Vec<f32> = (0..m)
                    .flat_map(|i| run_linear(&w, &x[i * k..(i + 1) * k], 1, 1, f))
                    .collect();
                for threads in [1usize, 3, 8] {
                    for mm in [2usize, 4, 5, 11, 33, 37] {
                        let y = run_linear(&w, &x[..mm * k], mm, threads, f);
                        assert!(
                            y.iter().zip(&alone[..mm * n]).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{name} {n}x{k} {fname}: {mm} rows on {threads} threads differ from one-row calls"
                        );
                    }
                }
            }
        }
    }
}

fn expert_forms(
    hidden: usize,
    ffn: usize,
    seed: u64,
) -> (Vec<(&'static str, Expert)>, Vec<f32>, Vec<f32>) {
    let (gh, gf) = weights(2 * ffn, hidden, seed);
    let (dh, df) = weights(hidden, ffn, seed + 1);
    let mut v = Vec::new();
    for dt in Dtype::ALL {
        if hidden % dt.k_block() != 0 || ffn % dt.k_block() != 0 {
            continue;
        }
        let e = Expert::from_f16(
            Store::from_vec(gh.clone()),
            Store::from_vec(dh.clone()),
            hidden,
            ffn,
            dt,
        )
        .unwrap();
        if dt == Dtype::Bf16 {
            let m = Expert::from_f16(
                Store::from_vec(gh.clone()),
                Store::from_vec(dh.clone()),
                hidden,
                ffn,
                dt,
            )
            .unwrap()
            .into_bf16_mmla();
            v.push(("bf16-mmla", m));
        }
        v.push((dt.name(), e));
    }
    (v, gf, df)
}

#[test]
fn expert_matches_reference() {
    for &(hd, ff) in &[(64usize, 32usize), (1024, 512), (96, 160), (40, 24)] {
        let (es, gf, df) = expert_forms(hd, ff, (hd + ff) as u64);
        for (name, e) in &es {
            let gq = e.gu.to_f32_rows();
            let dq = e.down.to_f32_rows();
            for m in [1usize, 3, 8] {
                let x = randn(m * hd, (m * hd) as u64, 1.0);
                // against the expert's own (dequantized) weights, with its input rounding
                let want = reference::expert(&gq, &dq, hd, ff, &x, m, e.gu.inputs());
                // and against the FP32 weights it was built from (what the quantization costs)
                let exact = reference::expert(&gf, &df, hd, ff, &x, m, Dtype::F32);
                for threads in [1usize, 4] {
                    let mut y = vec![f32::NAN; m * hd];
                    e.forward(
                        &x,
                        m,
                        &mut y,
                        &Opts {
                            min_task_macs: 1.0,
                            gemm: false,
                            swiglu_limit: 0.0,
                            ..Opts::threads(threads)
                        },
                    )
                    .unwrap();
                    let err = reference::rel_err(&y, &want);
                    let tol = match *name {
                        "fp32" | "fp16" | "bf16" => 1e-5,
                        "bf16-mmla" => 1e-3,
                        "int8" => 2e-3,
                        // The down input's Q8_K/Q8_0 blocks can land one step apart from the
                        // f64 reference's, on the largest elements.
                        _ => 1e-2,
                    };
                    assert!(err < tol, "{name} {hd}x{ff} m={m} t={threads}: err {err}");
                    let lossy = reference::rel_err(&y, &exact);
                    let tol = match *name {
                        "fp32" | "fp16" => 1e-5,
                        // ggml block formats: the largest single error is loose on random weights
                        // (no outliers to fit); the RMS error below is the real check.
                        "q8_0" | "q6_k" | "q5_k" => 3e-1,
                        "q4_k" => 6e-1,
                        "mxfp4" => 1.5,
                        _ => 5e-2,
                    };
                    let rms = reference::rms_err(&y, &exact);
                    let rms_tol = match *name {
                        "int8" => 1.5e-2,
                        "q8_0" => 2e-2,
                        "q6_k" => 5e-2,
                        "q5_k" => 8e-2,
                        "q4_k" => 1.5e-1,
                        // power-of-two scales: about 13% per matrix on Gaussian weights
                        "mxfp4" => 3e-1,
                        _ => 1.0,
                    };
                    assert!(
                        rms < rms_tol,
                        "{name} {hd}x{ff} m={m}: rms {rms} from the FP32 expert"
                    );
                    assert!(
                        lossy < tol,
                        "{name} {hd}x{ff} m={m}: {lossy} from the FP32 expert"
                    );
                }
            }
        }
    }
}

#[test]
fn fp16_and_fp32_experts_agree() {
    // The same FP16 weights, widened in the kernel or ahead of time: equal up to summation order.
    let (es, _, _) = expert_forms(1024, 512, 9);
    let x = randn(4 * 1024, 5, 1.0);
    let run = |e: &Expert| {
        let mut y = vec![0f32; 4 * 1024];
        e.forward(&x, 4, &mut y, &Opts::default()).unwrap();
        y
    };
    let y32 = run(&es[0].1);
    let y16 = run(&es[1].1);
    let want: Vec<f64> = y32.iter().map(|&v| v as f64).collect();
    assert!(reference::rel_err(&y16, &want) < 1e-5);
}

/// DeepSeek-V4's SwiGLU clamp: with `swiglu_limit` the gate is clamped to <= limit and up to
/// [-limit, limit] before SiLU(gate) * up, in the FP16 kernel as in an FP64 reference.
#[test]
fn swiglu_limit_clamps_gate_and_up() {
    let (h, f, m, lim) = (64, 32, 3, 0.3f32);
    let (gh, gw) = weights(2 * f, h, 41);
    let (dh, dw) = weights(h, f, 42);
    let x = randn(m * h, 43, 4.0);
    let e = Expert::new(
        Matrix::from_f16(Store::from_vec(gh), 2 * f, h, Dtype::F16).unwrap(),
        Matrix::from_f16(Store::from_vec(dh), h, f, Dtype::F16).unwrap(),
    )
    .unwrap();
    let dot = |w: &[f32], x: &[f32]| {
        w.iter()
            .zip(x)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>()
    };
    let mut want = vec![0f64; m * h];
    let mut bound = 0;
    for r in 0..m {
        let xr = &x[r * h..(r + 1) * h];
        let act: Vec<f64> = (0..f)
            .map(|j| {
                let g = dot(&gw[j * h..(j + 1) * h], xr);
                let u = dot(&gw[(f + j) * h..(f + j + 1) * h], xr);
                bound += (g > lim as f64 || u.abs() > lim as f64) as usize;
                let (g, u) = (g.min(lim as f64), u.clamp(-lim as f64, lim as f64));
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        for c in 0..h {
            want[r * h + c] = (0..f).map(|j| dw[c * f + j] as f64 * act[j]).sum();
        }
    }
    assert!(
        bound > m * f / 4,
        "the clamp must bind on many of the {} values",
        m * f
    );
    let opts = Opts {
        swiglu_limit: lim,
        ..Opts::threads(2)
    };
    let mut y = vec![0f32; m * h];
    e.forward(&x, m, &mut y, &opts).unwrap();
    assert!(reference::rel_err(&y, &want) < 1e-5);
    let mut plain = vec![0f32; m * h];
    e.forward(&x, m, &mut plain, &Opts::threads(2)).unwrap();
    assert!(
        reference::rel_err(&plain, &want) > 1e-2,
        "unclamped must differ"
    );
}

#[test]
fn run_layer_equals_separate_calls() {
    let (es, _, _) = expert_forms(256, 128, 77);
    let rows = [1usize, 3, 1, 8, 0, 2];
    let xs: Vec<Vec<f32>> = rows
        .iter()
        .enumerate()
        .map(|(i, &m)| randn(m * 256, i as u64 + 1, 1.0))
        .collect();
    for (_, e) in &es {
        let alone: Vec<Vec<f32>> = rows
            .iter()
            .zip(&xs)
            .map(|(&m, x)| {
                let mut y = vec![0f32; m * 256];
                e.forward(x, m, &mut y, &Opts::default()).unwrap();
                y
            })
            .collect();
        for threads in [1usize, 2, 6] {
            let mut outs: Vec<Vec<f32>> = rows.iter().map(|&m| vec![f32::NAN; m * 256]).collect();
            {
                let mut jobs: Vec<Job> = outs
                    .iter_mut()
                    .zip(&xs)
                    .zip(&rows)
                    .map(|((o, x), &m)| Job {
                        expert: e,
                        x,
                        m,
                        out: o,
                    })
                    .collect();
                run_layer(
                    &mut jobs,
                    &Opts {
                        min_task_macs: 1.0,
                        gemm: false,
                        swiglu_limit: 0.0,
                        ..Opts::threads(threads)
                    },
                )
                .unwrap();
            }
            for (a, b) in outs.iter().zip(&alone) {
                assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()));
            }
        }
    }
}

#[test]
fn ggml_blocks_round_trip_through_bytes() {
    let (h, _) = weights(4, 512, 6);
    let x = randn(3 * 512, 7, 1.0);
    for dt in [Dtype::Q8_0, Dtype::Q6K, Dtype::Q5K, Dtype::Q4K] {
        let a = Matrix::from_f16(Store::from_vec(h.clone()), 4, 512, dt).unwrap();
        let bytes = a.ggml_bytes().unwrap().to_vec();
        let b = Matrix::ggml_from_bytes(Store::from_vec(bytes.clone()), 4, 512, dt).unwrap();
        let f = Features::detect();
        assert_eq!(run_linear(&a, &x, 3, 1, f), run_linear(&b, &x, 3, 1, f));
        // a row short, or a column count that is not the bytes' shape, is refused
        let short = bytes[..bytes.len() - 1].to_vec();
        assert!(Matrix::ggml_from_bytes(Store::from_vec(short), 4, 512, dt).is_err());
        assert!(Matrix::ggml_from_bytes(Store::from_vec(bytes), 2, 512, dt).is_err());
    }
    let f32s = Matrix::from_f16(Store::from_vec(h), 4, 512, Dtype::F32).unwrap();
    assert!(f32s.ggml_bytes().is_none());
    assert!(Matrix::ggml_from_bytes(Store::from_vec(vec![0u8; 16]), 1, 16, Dtype::F32).is_err());
}

#[test]
fn ggml_shapes_need_whole_blocks() {
    let (h, _) = weights(8, 96, 3);
    // K-quants work in 256-wide blocks, Q8_0 in 32.
    assert!(Matrix::from_f16(Store::from_vec(h.clone()), 8, 96, Dtype::Q4K).is_err());
    assert!(Matrix::from_f16(Store::from_vec(h), 8, 96, Dtype::Q8_0).is_ok());
    // A down projection whose ffn is not whole Q8_K blocks is refused, not mis-run.
    let (gh, _) = weights(2 * 128, 256, 4);
    let (dh, _) = weights(256, 128, 5);
    assert!(Expert::from_f16(
        Store::from_vec(gh),
        Store::from_vec(dh),
        256,
        128,
        Dtype::Q4K
    )
    .is_err());
}

#[test]
fn ggml_bytes_per_weight() {
    assert!((Dtype::Q8_0.bytes_per_weight() - 34.0 / 32.0).abs() < 1e-9);
    assert!((Dtype::Q4K.bytes_per_weight() - 144.0 / 256.0).abs() < 1e-9);
    assert!(Dtype::Q6K.bytes_per_weight() > Dtype::Q5K.bytes_per_weight());
    for d in Dtype::ALL {
        assert_eq!(Dtype::parse(d.name()).unwrap(), d);
    }
}

#[test]
fn shape_errors_are_reported() {
    let (es, _, _) = expert_forms(64, 32, 1);
    let e = &es[0].1;
    let mut y = vec![0f32; 64];
    assert!(e.forward(&[0f32; 63], 1, &mut y, &Opts::default()).is_err());
    assert!(e.forward(&[0f32; 64], 2, &mut y, &Opts::default()).is_err());
    assert!(Matrix::q8(
        Store::from_vec(vec![0i8; 6 * 32]),
        Store::from_vec(vec![0f32; 6]),
        6,
        32
    )
    .is_err());
    assert!(Matrix::f32_rows(Store::from_vec(vec![0f32; 10]), 3, 3).is_err());
    let (gh, _) = weights(64, 64, 1);
    let (dh, _) = weights(64, 16, 2);
    assert!(
        Expert::from_f16(Store::from_vec(gh), Store::from_vec(dh), 64, 32, Dtype::F32).is_err()
    );
}

#[test]
fn int8_quantization_matches_qkern_rules() {
    // q = round_half_even(w / (amax / 127)), packed [n/4][k/32][4][32]
    let w: Vec<f32> = (0..4 * 32).map(|i| ((i as f32) - 60.0) / 10.0).collect();
    let (q, s) = crate::kq8::quantize_weights(&w, 4, 32);
    for r in 0..4 {
        let blk = &w[r * 32..(r + 1) * 32];
        let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        assert_eq!(s[r], amax / 127.0);
        for i in 0..32 {
            assert_eq!(
                q[r * 32 + i],
                (blk[i] / (amax / 127.0)).round_ties_even() as i8
            );
        }
    }
    // an all-zero block has scale 0 and zero weights
    let (q, s) = crate::kq8::quantize_weights(&[0f32; 4 * 32], 4, 32);
    assert!(q.iter().all(|&v| v == 0) && s.iter().all(|&v| v == 0.0));
}

fn test_gpu() -> Option<crate::device::Gpu> {
    let requested = std::env::var("BRAHMA_TEST_DEVICE").ok();
    let force_gpu = std::env::var("BRAHMA_TEST_GPU").as_deref() == Ok("1");
    let spec = if force_gpu {
        "auto"
    } else if let Some(ref s) = requested {
        if s == "auto" {
            "auto"
        } else {
            s
        }
    } else {
        "auto"
    };
    let dev = crate::device::open(spec).unwrap();
    if force_gpu {
        if dev.is_none() {
            panic!("BRAHMA_TEST_GPU=1 but no GPU found");
        }
        if let Some(ref d) = dev {
            if d.info().api == "ggml-cpu" {
                panic!("BRAHMA_TEST_GPU=1 but device is ggml-cpu");
            }
        }
    }
    if let Some(ref d) = dev {
        eprintln!("test_gpu selected device: {}", d.info().api);
    }
    dev
}

fn tmpdir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("brahma-kernels-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn expert_file_bytes(hidden: usize, ffn: usize, gu: &[u16], down: &[u16]) -> Vec<u8> {
    let mut b = safetensors::expert_header(hidden, ffn);
    for v in gu.iter().chain(down) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn expert_header_is_the_canonical_one() {
    // expert_format.header(2, 3), as Python writes it
    let want = br#"{"__metadata__":{"format":"brahma-expert","version":"1"},"down":{"data_offsets":[24,36],"dtype":"F16","shape":[2,3]},"gate_up":{"data_offsets":[0,24],"dtype":"F16","shape":[6,2]}}"#;
    let h = safetensors::expert_header(2, 3);
    let len = u64::from_le_bytes(h[..8].try_into().unwrap()) as usize;
    assert_eq!((8 + len) % 64, 0);
    assert_eq!(h.len(), 8 + len);
    assert_eq!(&h[8..8 + want.len()], &want[..]);
    assert!(h[8 + want.len()..].iter().all(|&c| c == b' '));
}

#[test]
fn expert_files_load_and_bad_ones_are_refused() {
    let (hd, ff) = (64usize, 32usize);
    let (gh, _) = weights(2 * ff, hd, 3);
    let (dh, _) = weights(hd, ff, 4);
    let bytes = expert_file_bytes(hd, ff, &gh, &dh);
    let dir = tmpdir();
    let p = dir.join("L0.E0.safetensors");
    std::fs::write(&p, &bytes).unwrap();
    let x = randn(2 * hd, 8, 1.0);
    for dt in [Dtype::F32, Dtype::F16, Dtype::Bf16, Dtype::Int8] {
        let from_file = safetensors::read_expert(&p, dt).unwrap();
        let from_bytes = safetensors::parse_expert_bytes(bytes.clone(), dt).unwrap();
        let direct = Expert::from_f16(
            Store::from_vec(gh.clone()),
            Store::from_vec(dh.clone()),
            hd,
            ff,
            dt,
        )
        .unwrap();
        let run = |e: &Expert| {
            let mut y = vec![0f32; 2 * hd];
            e.forward(&x, 2, &mut y, &Opts::default()).unwrap();
            y
        };
        let (a, b, c) = (run(&from_file), run(&from_bytes), run(&direct));
        assert!(
            a.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{dt:?}"
        );
        assert!(
            b.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{dt:?}"
        );
    }
    // a changed byte in the header, a short or long file, a different shape
    let mut bad = bytes.clone();
    let i = bytes.iter().position(|&c| c == b'v').unwrap();
    bad[i] = b'w';
    assert!(safetensors::parse_expert_bytes(bad, Dtype::F16).is_err());
    assert!(
        safetensors::parse_expert_bytes(bytes[..bytes.len() - 2].to_vec(), Dtype::F16).is_err()
    );
    let mut long = bytes.clone();
    long.extend_from_slice(&[0, 0]);
    assert!(safetensors::parse_expert_bytes(long, Dtype::F16).is_err());
    assert!(
        safetensors::parse_expert_bytes(b"\x08\0\0\0\0\0\0\0{}      ".to_vec(), Dtype::F16)
            .is_err()
    );
    assert!(safetensors::parse_expert_bytes(vec![0xff; 8], Dtype::F16).is_err());
    std::fs::write(&p, &bytes[..bytes.len() - 1]).unwrap();
    assert!(safetensors::read_expert(&p, Dtype::F16).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// relu(up x)², down, then RMS norm * w, all FP32: the ReLU² expert's definition.
fn relu2_reference(
    up: &[f32],
    down: &[f32],
    norm: &[f32],
    eps: f32,
    x: &[f32],
    h: usize,
    f: usize,
) -> Vec<f32> {
    let a: Vec<f32> = (0..f)
        .map(|r| {
            let v: f32 = (0..h).map(|c| up[r * h + c] * x[c]).sum();
            v.max(0.0) * v.max(0.0)
        })
        .collect();
    let y: Vec<f32> = (0..h)
        .map(|r| (0..f).map(|c| down[r * f + c] * a[c]).sum())
        .collect();
    let ms = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / h as f64;
    let s = (1.0 / (ms + eps as f64).sqrt()) as f32;
    y.iter().zip(norm).map(|(v, w)| v * s * w).collect()
}

#[test]
fn relu2_experts_match_their_definition() {
    let (h, f) = (512, 256);
    let (uh, uf) = weights(f, h, 21);
    let (dh, df) = weights(h, f, 22);
    let norm: Vec<f32> = randn(h, 23, 0.3).iter().map(|v| 1.0 + v).collect();
    let x = randn(2 * h, 24, 1.0);
    let want: Vec<f32> = (0..2)
        .flat_map(|r| relu2_reference(&uf, &df, &norm, 1e-6, &x[r * h..(r + 1) * h], h, f))
        .collect();
    for (dt, tol) in [(Dtype::F16, 1e-4), (Dtype::Q8_0, 0.03), (Dtype::Q4K, 0.2)] {
        let e = Expert::new_relu2(
            Matrix::from_f16(Store::from_vec(uh.clone()), f, h, dt).unwrap(),
            Matrix::from_f16(Store::from_vec(dh.clone()), h, f, dt).unwrap(),
            norm.clone(),
            1e-6,
        )
        .unwrap();
        assert_eq!(e.macs_per_row(), 2 * h * f);
        let mut one = vec![0f32; 2 * h];
        e.forward(&x, 2, &mut one, &Opts::threads(1)).unwrap();
        let mut four = vec![0f32; 2 * h];
        e.forward(&x, 2, &mut four, &Opts::threads(4)).unwrap();
        assert_eq!(one, four, "{dt:?}: bits depend on threads");
        let err = (one
            .iter()
            .zip(&want)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / want.iter().map(|b| (*b as f64).powi(2)).sum::<f64>())
        .sqrt();
        assert!(err < tol, "{dt:?}: relative error {err}");
    }
    // the norm must be [H] and finite
    let up = Matrix::from_f16(Store::from_vec(uh.clone()), f, h, Dtype::F16).unwrap();
    let down = Matrix::from_f16(Store::from_vec(dh.clone()), h, f, Dtype::F16).unwrap();
    assert!(Expert::new_relu2(up, down, vec![1.0; h - 1], 1e-6).is_err());
}

#[test]
fn bf16_read_in_place_from_fp16_matches_a_converted_bf16_copy_bit_for_bit() {
    // weights include values that are not BF16 numbers (FP16 has 3 more mantissa bits), so the
    // in-place form must round each one in the kernel exactly as the converted copy does
    for (n, k) in [(8, 64), (12, 100), (5, 37)] {
        let (h, _) = weights(n, k, 11);
        let copy: Vec<u16> = h
            .iter()
            .map(|&x| crate::conv::f32_to_bf16(crate::conv::f16_to_f32(x)))
            .collect();
        // the source store is kept, not copied: a BF16 expert from an FP16 file costs no
        // anonymous memory (Ergo phase 1 ran out of it with one owned copy per expert)
        let src = Store::from_vec(h.clone());
        let src_ptr = src.as_slice().as_ptr();
        let inplace = Matrix::from_f16(src, n, k, Dtype::Bf16).unwrap();
        match &inplace.w {
            crate::matrix::Weights::F16AsBf16(w) => assert_eq!(w.as_slice().as_ptr(), src_ptr),
            _ => panic!("BF16 from an FP16 store must read it in place"),
        }
        let rows = Matrix::bf16_rows(Store::from_vec(copy), n, k).unwrap();
        assert_eq!(inplace.dtype(), Dtype::Bf16);
        assert_eq!(inplace.nbytes(), 2 * n * k);
        assert_eq!(inplace.to_f32_rows(), rows.to_f32_rows());
        let x = randn(3 * k, 5, 1.0);
        for (name, f) in feature_sets() {
            for threads in [1, 3] {
                let a = run_linear(&inplace, &x, 3, threads, f);
                let b = run_linear(&rows, &x, 3, threads, f);
                assert!(
                    a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                    "{name} {n}x{k} threads {threads}"
                );
            }
        }
        // BFMMLA needs BF16 bits: the in-place form converts and runs the same as the copy
        let m1 = inplace.into_bf16_mmla();
        let m2 = rows.into_bf16_mmla();
        let f = Features::detect();
        assert_eq!(run_linear(&m1, &x, 3, 1, f), run_linear(&m2, &x, 3, 1, f));
    }
}

/// Two chats asking for one expert put it in a GPU batch twice. Batches with equal counts that
/// repeat it at different places must each get their own memory plan (a kept plan crashed).
#[test]
fn gpu_batches_that_repeat_an_expert() {
    let gpu = match test_gpu() {
        Some(g) => g,
        None => {
            assert!(
                std::env::var("BRAHMA_TEST_GPU").as_deref() != Ok("1"),
                "no GPU"
            );
            return;
        }
    };
    let (h, f, m) = (512, 256, 2);
    let experts: Vec<Expert> = (0..2)
        .map(|i| {
            let (gu, _) = weights(2 * f, h, 41 + i);
            let (d, _) = weights(h, f, 51 + i);
            Expert::new(
                Matrix::from_f16(Store::from_vec(gu), 2 * f, h, Dtype::F16).unwrap(),
                Matrix::from_f16(Store::from_vec(d), h, f, Dtype::F16).unwrap(),
            )
            .unwrap()
        })
        .collect();
    let xs: Vec<Vec<f32>> = (0..3).map(|i| randn(m * h, 61 + i, 1.0)).collect();
    let run = |experts: &[Expert], order: [usize; 3]| {
        let mut outs = vec![vec![0f32; m * h]; 3];
        let mut jobs: Vec<Job> = order
            .iter()
            .zip(&xs)
            .zip(outs.iter_mut())
            .map(|((&e, x), out)| Job {
                expert: &experts[e],
                x,
                m,
                out,
            })
            .collect();
        run_layer(&mut jobs, &Opts::threads(1)).unwrap();
        outs.concat()
    };
    let orders = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [0, 0, 1]];
    let cpu: Vec<Vec<f32>> = orders.iter().map(|&o| run(&experts, o)).collect();
    let mut placed = experts;
    for e in placed.iter_mut() {
        e.to_gpu(&gpu).unwrap();
    }
    for (o, want) in orders.iter().zip(&cpu) {
        let got = run(&placed, *o);
        let d: f64 = got
            .iter()
            .zip(want)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        let n: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        assert!((d / n).sqrt() < 5e-3, "{o:?}: GPU vs CPU");
    }
}

/// A layer's experts in one device graph, more rows than it runs side by side, against each expert
/// by itself: on ggml's CPU backend, and on the GPU if there is one.
#[test]
fn gpu_experts_together_match_each_alone() {
    let (h, f) = (64, 96);
    let named = crate::device::open("ggml-cpu").unwrap();
    for gpu in named.into_iter().chain(test_gpu()) {
        let experts: Vec<Expert> = (0..7)
            .map(|i| {
                let up = |rows, seed| {
                    let (w, _) = weights(rows, h, seed);
                    Matrix::from_f16(Store::from_vec(w), rows, h, Dtype::Q8_0).unwrap()
                };
                let (d, _) = weights(h, f, 170 + i);
                let down = Matrix::from_f16(Store::from_vec(d), h, f, Dtype::Q8_0).unwrap();
                let mut e = if i % 3 == 2 {
                    Expert::new_relu2(up(f, 160 + i), down, vec![1.5; h], 1e-6).unwrap()
                } else {
                    Expert::new(up(2 * f, 160 + i), down).unwrap()
                };
                e.to_gpu(&gpu).unwrap();
                e
            })
            .collect();
        let rows = [40usize, 5000, 33, 3500, 64, 9000, 50];
        let xs: Vec<Vec<f32>> = (0u64..)
            .zip(rows)
            .map(|(i, m)| randn(m * h, 180 + i, 1.0))
            .collect();
        let run = |which: std::ops::Range<usize>| -> Vec<Vec<f32>> {
            let mut outs: Vec<_> = rows[which.clone()]
                .iter()
                .map(|m| vec![0f32; m * h])
                .collect();
            let mut jobs: Vec<_> = which
                .zip(outs.iter_mut())
                .map(|(i, out)| crate::device::FfnJob {
                    ffn: experts[i].dev.as_ref().unwrap(),
                    x: &xs[i],
                    m: rows[i],
                    out,
                })
                .collect();
            crate::device::run_ffns(&mut jobs).unwrap();
            outs
        };
        for (i, got) in run(0..rows.len()).iter().enumerate() {
            let want = &run(i..i + 1)[0];
            let peak = want.iter().fold(0f32, |a, b| a.max(b.abs()));
            let gap = got.iter().zip(want).map(|(a, b)| (a - b).abs());
            let worst = gap.fold(0f32, f32::max);
            assert!(peak > 0.0 && worst <= 1e-4 * peak, "expert {i}: {worst}");
        }
    }
}

/// Several chats at once ask a layer for hundreds of experts, each for its own number of rows. Their
/// inputs, steps and outputs leave more gaps in the graph's memory than ggml's own allocator could
/// track (256): it ended the process.
#[test]
fn hundreds_of_gpu_experts_fit_one_graph() {
    let (h, f, n) = (64, 96, 640);
    let named = crate::device::open("ggml-cpu").unwrap();
    for gpu in named.into_iter().chain(test_gpu()) {
        let (u, _) = weights(2 * f, h, 190);
        let (d, _) = weights(h, f, 191);
        let up = Matrix::from_f16(Store::from_vec(u), 2 * f, h, Dtype::Q8_0).unwrap();
        let down = Matrix::from_f16(Store::from_vec(d), h, f, Dtype::Q8_0).unwrap();
        let mut e = Expert::new(up, down).unwrap();
        e.to_gpu(&gpu).unwrap();
        let ffn = e.dev.as_ref().unwrap();
        let rows: Vec<usize> = (0..n).map(|i| 1 + (i * 7919) % 23).collect();
        let xs: Vec<Vec<f32>> = (0u64..)
            .zip(&rows)
            .map(|(i, m)| randn(m * h, 200 + i, 1.0))
            .collect();
        let run = |which: std::ops::Range<usize>| -> Vec<Vec<f32>> {
            let mut outs: Vec<_> = rows[which.clone()]
                .iter()
                .map(|m| vec![0f32; m * h])
                .collect();
            let mut jobs: Vec<_> = which
                .zip(outs.iter_mut())
                .map(|(i, out)| crate::device::FfnJob {
                    ffn,
                    x: &xs[i],
                    m: rows[i],
                    out,
                })
                .collect();
            crate::device::run_ffns(&mut jobs).unwrap();
            outs
        };
        for (i, got) in run(0..n).iter().enumerate() {
            let want = &run(i..i + 1)[0];
            let peak = want.iter().fold(0f32, |a, b| a.max(b.abs()));
            let gap = got.iter().zip(want).map(|(a, b)| (a - b).abs());
            let worst = gap.fold(0f32, f32::max);
            assert!(peak > 0.0 && worst <= 1e-4 * peak, "expert {i}: {worst}");
        }
    }
}

/// The GPU (when this build and machine have one) against the CPU kernels: SwiGLU and ReLU²
/// experts in every format a GPU takes, mixed GPU and CPU jobs in one run_layer, and a plain
/// matrix. BRAHMA_TEST_GPU=1 makes a missing GPU a failure.
#[test]
fn gpu_experts_match_cpu() {
    let gpu = match test_gpu() {
        Some(g) => g,
        None => {
            assert!(
                std::env::var("BRAHMA_TEST_GPU").as_deref() != Ok("1"),
                "no GPU"
            );
            return;
        }
    };
    let (h, f, m) = (512, 256, 6);
    let rel = |a: &[f32], b: &[f32]| {
        (a.iter()
            .zip(b)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum::<f64>()
            / b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>())
        .sqrt()
    };
    let (guh, _) = weights(2 * f, h, 31);
    let (dh, _) = weights(h, f, 32);
    let (uh, _) = weights(f, h, 33);
    let norm: Vec<f32> = randn(h, 34, 0.3).iter().map(|v| 1.0 + v).collect();
    let x = randn(m * h, 35, 1.0);
    for (dt, tol) in [
        (Dtype::F32, 2e-3),
        (Dtype::F16, 5e-3),
        (Dtype::Bf16, 1e-2),
        (Dtype::Q8_0, 2e-2),
        (Dtype::Q4K, 5e-2),
    ] {
        let swiglu = Expert::new(
            Matrix::from_f16(Store::from_vec(guh.clone()), 2 * f, h, dt).unwrap(),
            Matrix::from_f16(Store::from_vec(dh.clone()), h, f, dt).unwrap(),
        )
        .unwrap();
        // FP32 from FP16 is the transposed layout, which ReLU² experts don't take
        let relu2 = Expert::new_relu2(
            Matrix::from_f16(Store::from_vec(uh.clone()), f, h, dt).unwrap(),
            Matrix::from_f16(Store::from_vec(dh.clone()), h, f, dt).unwrap(),
            norm.clone(),
            1e-6,
        );
        for mut e in std::iter::once(swiglu).chain(relu2.ok()) {
            let mut cpu = vec![0f32; m * h];
            e.forward(&x, m, &mut cpu, &Opts::threads(2)).unwrap();
            e.to_gpu(&gpu).unwrap_or_else(|err| panic!("{dt:?}: {err}"));
            let mut dev = vec![0f32; m * h];
            e.forward(&x, m, &mut dev, &Opts::threads(2)).unwrap();
            let err = rel(&dev, &cpu);
            assert!(err < tol, "{dt:?}: GPU vs CPU relative error {err}");
        }
    }
    // one layer, a GPU expert and a CPU one
    let mk = |dt| {
        Expert::new(
            Matrix::from_f16(Store::from_vec(guh.clone()), 2 * f, h, dt).unwrap(),
            Matrix::from_f16(Store::from_vec(dh.clone()), h, f, dt).unwrap(),
        )
        .unwrap()
    };
    let (mut a, b) = (mk(Dtype::F16), mk(Dtype::F16));
    let mut want = vec![0f32; m * h];
    a.forward(&x, m, &mut want, &Opts::threads(1)).unwrap();
    a.to_gpu(&gpu).unwrap();
    let (mut oa, mut ob) = (vec![0f32; m * h], vec![0f32; m * h]);
    run_layer(
        &mut [
            Job {
                expert: &a,
                x: &x,
                m,
                out: &mut oa,
            },
            Job {
                expert: &b,
                x: &x,
                m,
                out: &mut ob,
            },
        ],
        &Opts::threads(2),
    )
    .unwrap();
    assert!(rel(&oa, &want) < 5e-3);
    assert_eq!(ob, want, "the CPU job must be untouched by the GPU one");
    // INT8 has no GPU kernel
    let mut i8e = mk(Dtype::Int8);
    assert!(i8e.to_gpu(&gpu).is_err());
}

/// Interleaved (repacked) Q4_K and Q8_0 weights: the stored bytes come back exactly, every row's
/// output matches ggml's plain vec_dot on the same blocks, and a row's result does not depend on
/// the rows run with it.
#[test]
fn repacked_ggml_matches_plain_rows() {
    use brahma_ggml_sys as gg;
    let (n, k) = (24, 512);
    let (h, _) = weights(n, k, 11);
    let x = randn(6 * k, 12, 1.0);
    for dt in [Dtype::Q4K, Dtype::Q8_0] {
        let t = dt.ggml().unwrap();
        let a = Matrix::from_f16(Store::from_vec(h.clone()), n, k, dt).unwrap();
        let raw = a.ggml_bytes().unwrap().to_vec();
        let mut plain = Matrix::from_f16(Store::from_vec(h.clone()), n, k, dt).unwrap();
        plain.uninterleave();
        assert!(
            matches!(&plain.w, crate::Weights::Ggml { data, pk: None, .. } if data.as_slice() == raw)
        );
        let b = Matrix::ggml_from_bytes(Store::from_vec(raw.clone()), n, k, dt).unwrap();
        assert_eq!(
            b.ggml_bytes().unwrap().as_ref(),
            raw.as_slice(),
            "{}",
            dt.name()
        );
        if gg::packed(t, n, k).is_none() {
            continue; // this CPU runs the plain kernels; nothing else to compare
        }
        assert!(matches!(
            a.w,
            crate::matrix::Weights::Ggml { pk: Some(_), .. }
        ));
        // plain vec_dot over the unpacked rows
        let tr = gg::traits(t).unwrap();
        let rb = gg::row_bytes(t, k);
        let ab = gg::row_bytes(tr.act_type, k);
        let mut want = vec![0f32; 6 * n];
        for m in 0..6 {
            let mut q = vec![0u8; ab];
            unsafe { (tr.act_from_f32)(x[m * k..].as_ptr(), q.as_mut_ptr() as *mut _, k as i64) };
            for c in 0..n {
                unsafe {
                    (tr.vec_dot)(
                        k as i32,
                        &mut want[m * n + c],
                        0,
                        raw[c * rb..].as_ptr() as *const _,
                        0,
                        q.as_ptr() as *const _,
                        0,
                        1,
                    )
                };
            }
        }
        let f = Features::detect();
        for threads in [1, 3] {
            let got = run_linear(&a, &x, 6, threads, f);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "{}: {g} vs {w}",
                    dt.name()
                );
            }
            for m in 0..6 {
                let one = run_linear(&a, &x[m * k..(m + 1) * k], 1, threads, f);
                assert!(one
                    .iter()
                    .zip(&got[m * n..(m + 1) * n])
                    .all(|(p, q)| p.to_bits() == q.to_bits()));
            }
        }
    }
}

/// Q4_K in ggml's 8x4 layout (what NEON dotprod without i8mm runs, e.g. Graviton3): the bytes come
/// back as stored, and the GEMV rows and the GEMM rows give what plain vec_dot gives over the same
/// rows. Forced here so it runs on every CPU (ggml's portable 8x4 code where there's no dotprod).
#[test]
fn q4_k_8x4_layout_matches_plain_rows() {
    use brahma_ggml_sys as gg;
    let (n, k) = (24, 512);
    let (h, _) = weights(n, k, 11);
    let dt = Dtype::Q4K;
    let t = dt.ggml().unwrap();
    let tr = gg::traits(t).unwrap();
    let mut plain = Matrix::from_f16(Store::from_vec(h), n, k, dt).unwrap();
    plain.uninterleave();
    let raw = plain.ggml_bytes().unwrap().to_vec();
    let a = Matrix::ggml(
        Store::from_vec(raw.clone()),
        n,
        k,
        dt,
        t,
        tr,
        Some(&gg::Q4_K_8X4),
    );
    assert!(
        matches!(&a.w, crate::Weights::Ggml { data, pk: Some(_), .. } if data.as_slice() != raw),
        "8x4 rows should be interleaved"
    );
    assert_eq!(a.ggml_bytes().unwrap().as_ref(), raw.as_slice());
    for m in [1, 4, 6, 9] {
        let x = randn(m * k, 12 + m as u64, 1.0);
        let want = run_linear(&plain, &x, m, 1, Features::detect());
        for (gemm, threads) in [(false, 1), (false, 3), (true, 1), (true, 4)] {
            let mut got = vec![f32::NAN; m * n];
            let o = Opts {
                threads,
                features: Features::detect(),
                min_task_macs: 1.0,
                gemm,
                swiglu_limit: 0.0,
            };
            linear(&a, &x, m, &mut got, &o).unwrap();
            // GEMV rows quantize like vec_dot (same bits up to summation order); GEMM rows use
            // quantize_mat, which rounds a few activations the other way (int8 noise)
            let tol = if gemm { 1e-2 } else { 1e-4 };
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "m={m} gemm={gemm} t={threads}: {g} vs {w}"
                );
            }
        }
    }
}

/// With Opts::gemm, rows go four at a time through ggml's GEMM: close to the GEMV rows, for a
/// matrix and for an expert whose down input is prepared in column parts on several threads. The
/// GEMM quantizes activations with ggml's quantize_mat (the generic code on ARM) and the GEMV with
/// quantize_row, which round some values to the other int8, so rows differ by int8 activation
/// noise (about 2e-3 seen on Neoverse N2); a wrong layout or offset is off by O(1).
#[test]
fn gemm_rows_match_gemv_rows() {
    use brahma_ggml_sys as gg;
    let (h, f) = (256, 512);
    for dt in [Dtype::Q4K, Dtype::Q8_0] {
        if gg::packed(dt.ggml().unwrap(), 2 * f, h).is_none() {
            continue;
        }
        let (gu, _) = weights(2 * f, h, 21);
        let (dn, _) = weights(h, f, 22);
        let e = Expert::from_f16(Store::from_vec(gu), Store::from_vec(dn), h, f, dt).unwrap();
        for m in [4, 9, 13] {
            let x = randn(m * h, 23, 1.0);
            let run = |gemm: bool, threads: usize| {
                let mut y = vec![f32::NAN; m * h];
                let o = Opts {
                    threads,
                    features: Features::detect(),
                    min_task_macs: 1.0,
                    gemm,
                    swiglu_limit: 0.0,
                };
                e.forward(&x, m, &mut y, &o).unwrap();
                let mut z = vec![f32::NAN; m * 2 * f];
                linear(&e.gu, &x, m, &mut z, &o).unwrap();
                (y, z)
            };
            let (y0, z0) = run(false, 1);
            for threads in [1, 4] {
                let (y1, z1) = run(true, threads);
                for (a, b) in y1.iter().chain(&z1).zip(y0.iter().chain(&z0)) {
                    assert!(
                        (a - b).abs() <= 1e-2 * b.abs().max(1.0),
                        "{} m={m}: {a} vs {b}",
                        dt.name()
                    );
                }
            }
        }
    }
}

/// The fused norm+prep is bit for bit what rmsnorm-then-linear gives, on every kind and row
/// count, with the GEMM's four-row input on and off: the engine may swap one for the other
/// without a single value moving. The unfused side normalises with the engine's own arithmetic
/// (ops.rs's rmsnorm: an f32 sum of squares, 1.0 / (ms + eps).sqrt(), v * r * g).
#[test]
fn linear_normed_is_bit_exact_against_rmsnorm_then_linear() {
    let (n, k) = (24, 512);
    let (h, _) = weights(n, k, 11);
    let x = randn(8 * k, 12, 1.0);
    let nw = randn(k, 13, 0.5);
    let eps = 1e-6;
    for dt in [
        Dtype::F32,
        Dtype::F16,
        Dtype::Bf16,
        Dtype::Int8,
        Dtype::Q8_0,
        Dtype::Q4K,
    ] {
        let w = Matrix::from_f16(Store::from_vec(h.clone()), n, k, dt).unwrap();
        for m in [1, 4, 8] {
            for gemm in [false, true] {
                let opts = Opts {
                    threads: 2,
                    gemm,
                    ..Opts::threads(2)
                };
                let mut xn = vec![0f32; m * k];
                for r in 0..m {
                    xn[r * k..(r + 1) * k].copy_from_slice(&x[r * k..(r + 1) * k]);
                    let ms = xn[r * k..(r + 1) * k].iter().map(|v| v * v).sum::<f32>() / k as f32;
                    let rr = 1.0 / (ms + eps).sqrt();
                    for (v, &g) in xn[r * k..(r + 1) * k].iter_mut().zip(&nw) {
                        *v = *v * rr * g;
                    }
                }
                let mut want = vec![0f32; m * n];
                linear(&w, &xn, m, &mut want, &opts).unwrap();
                let mut got = vec![0f32; m * n];
                crate::linear_normed(&w, &x[..m * k], &nw, eps, m, &mut got, &opts).unwrap();
                assert_eq!(want, got, "{} m={m} gemm={gemm}", dt.name());
            }
        }
    }
}

/// The repack gate at router shapes: Q8_0 interleaves for ggml's packed GEMV when the rows are
/// a multiple of 4 and the columns whole Q8_0 blocks (and this CPU has the kernel); a router
/// that does not interleave stays plain rows. The engine builds its router through this gate,
/// so a shape that fits and a shape that does not must never swap.
#[test]
fn q8_0_repacks_at_router_shapes() {
    use brahma_ggml_sys as gg;
    let repacks = gg::packed(gg::GGML_TYPE_Q8_0, 8, 256).is_some();
    for (n, k) in [(8, 256), (32, 1024), (128, 2048)] {
        assert_eq!(crate::q8_0_repacks(n, k), repacks, "{n}x{k}");
    }
    assert!(
        !crate::q8_0_repacks(6, 256),
        "6 rows never interleave in groups of 4"
    );
    assert!(
        !crate::q8_0_repacks(8, 100),
        "100 columns are not whole Q8_0 blocks"
    );
    // a matrix at a fitting shape carries the interleaved weights exactly when the gate says so
    let (h, _) = weights(8, 256, 5);
    let m = Matrix::from_f16(Store::from_vec(h), 8, 256, Dtype::Q8_0).unwrap();
    assert!(matches!(m.w, crate::matrix::Weights::Ggml { pk: Some(_), .. }) == repacks);
}

/// The int8 input quantiser's AVX2 form gives the scalar form's bits: ordinary rows, zeros, one large
/// value, tiny values, and a NaN (0, and no part of the scale).
#[cfg(target_arch = "x86_64")]
#[test]
fn int8_inputs_quantise_the_same_with_avx2() {
    use crate::kq8::{quant_block, quant_rows, ABLK, QB};
    let (m, nb) = (3, 70);
    let mut x = randn(m * nb * QB, 11, 3.0);
    x[..QB].fill(0.0);
    x[QB + 3] = 1e20;
    x[2 * QB..3 * QB].iter_mut().for_each(|v| *v *= 1e-30);
    x[3 * QB + 5] = f32::NAN;
    let (mut q, mut s) = (vec![0i8; m * nb * ABLK], vec![0f32; m * nb]);
    unsafe {
        quant_rows(
            x.as_ptr(),
            nb * QB,
            m,
            nb,
            0,
            nb,
            q.as_mut_ptr(),
            s.as_mut_ptr(),
        )
    };
    for b in 0..m * nb {
        let mut want = [0i8; ABLK];
        let d = quant_block(&x[b * QB..(b + 1) * QB], &mut want);
        assert_eq!(d.to_bits(), s[b].to_bits(), "block {b}");
        assert_eq!(want, q[b * ABLK..(b + 1) * ABLK], "block {b}");
    }
}

/// Input rows long and many enough to be prepared by several threads give one thread's bits, for every
/// weight form.
#[test]
fn inputs_prepared_by_threads_give_the_same_bits() {
    let (n, k, m) = (64, 2048, 33);
    let x = randn(m * k, 5, 1.0);
    for (name, w, _) in forms(n, k, 9) {
        let run = |threads| {
            let mut y = vec![0f32; m * n];
            let o = Opts {
                threads,
                ..Opts::default()
            };
            linear(&w, &x, m, &mut y, &o).unwrap();
            y
        };
        assert_eq!(run(1), run(4), "{name}");
    }
}
