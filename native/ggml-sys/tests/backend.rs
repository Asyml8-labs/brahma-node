// SPDX-License-Identifier: AGPL-3.0-only
//! GPU backend products against ggml's own CPU dequantization. Skipped (passes) where the build
//! or machine has no GPU; BRAHMA_TEST_GPU=1 makes a missing GPU a failure (CI lanes with one).
use brahma_ggml_sys as gg;
use gg::backend::{self, Device, Product};

fn device() -> Option<Device> {
    let devs = backend::devices();
    eprintln!("compiled [{}], devices {devs:?}", backend::COMPILED);
    match backend::find("auto") {
        Ok(d) => {
            eprintln!("selected device: {:?}", d);
            Some(Device::open(d).expect("open"))
        }
        Err(_) => {
            if std::env::var("BRAHMA_TEST_GPU").as_deref() == Ok("1") {
                panic!("BRAHMA_TEST_GPU=1 but no GPU device found");
            }
            match backend::find("ggml-cpu") {
                Ok(d) => {
                    eprintln!("no GPU found, falling back to ggml-cpu");
                    Some(Device::open(d).expect("open ggml-cpu"))
                }
                Err(e) => {
                    panic!("no GPU and ggml-cpu unavailable: {e}");
                }
            }
        }
    }
}

fn rand(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn reference(w: &[f32], x: &[f32], n: usize, k: usize, m: usize) -> Vec<f32> {
    let mut o = vec![0f32; m * n];
    for r in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for i in 0..k {
                s += w[j * k + i] as f64 * x[r * k + i] as f64;
            }
            o[r * n + j] = s as f32;
        }
    }
    o
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn f16_bytes(w: &[f32]) -> Vec<u8> {
    gg::quantize(gg::GGML_TYPE_F16, w, 1, w.len()).unwrap()
}

#[test]
fn products_match_cpu_in_every_format() {
    let Some(dev) = device() else { return };
    let (n, k) = (96, 512);
    let w = rand(n * k, 1);
    for (t, tol) in [
        // GPUs multiply larger batches with FP16 activations (ggml's Vulkan and CUDA paths do), so
        // FP32 weights agree to ~1e-4, not FP32 rounding
        (gg::GGML_TYPE_F32, 1e-3),
        (gg::GGML_TYPE_F16, 5e-3),
        (gg::GGML_TYPE_BF16, 1e-2),
        (gg::GGML_TYPE_Q8_0, 1e-2),
        (gg::GGML_TYPE_Q6_K, 3e-2),
        (gg::GGML_TYPE_Q4_K, 8e-2),
    ] {
        let bytes = match t {
            gg::GGML_TYPE_F32 => w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            gg::GGML_TYPE_F16 => f16_bytes(&w),
            _ => gg::quantize(t, &w, n, k).unwrap(),
        };
        // the weights as stored, so the check isolates the device's arithmetic
        let wq = match t {
            gg::GGML_TYPE_F32 => w.clone(),
            _ => gg::dequantize(t, &bytes, n, k),
        };
        let dw = dev
            .upload(t, n, k, &bytes)
            .unwrap_or_else(|e| panic!("type {t}: {e}"));
        for m in [1usize, 7, 64] {
            let x = rand(m * k, 2 + m as u64);
            let mut out = vec![0f32; m * n];
            dev.mul_mats(&mut [Product {
                w: &dw,
                x: &x,
                m,
                out: &mut out,
            }])
            .unwrap();
            let e = rel(&out, &reference(&wq, &x, n, k, m));
            assert!(e < tol, "type {t} m {m}: relative error {e}");
        }
    }
}

#[test]
fn ffn_graph_matches_cpu() {
    let Some(dev) = device() else { return };
    let (h, f, m) = (256, 512, 5);
    let (gate, up, down) = (rand(f * h, 3), rand(f * h, 4), rand(h * f, 5));
    let norm = rand(h, 6);
    let x = rand(m * h, 7);
    let up32 = |w: &[f32], n, k| {
        let b: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(gg::GGML_TYPE_F32, n, k, &b).unwrap()
    };
    let (dg, du, dd) = (up32(&gate, f, h), up32(&up, f, h), up32(&down, h, f));
    let dn = up32(&norm, 1, h);
    // SwiGLU then RMSNorm * norm, as one graph
    let mut out = vec![0f32; m * h];
    {
        let mut g = dev.graph(16).unwrap();
        let xi = g.input(&x, h, m).unwrap();
        let (wg, wu, wd, wn) = (g.weight(&dg), g.weight(&du), g.weight(&dd), g.weight(&dn));
        let a = g.mul_mat(wg, xi);
        let b = g.mul_mat(wu, xi);
        let s = g.silu(a);
        let a = g.mul(s, b);
        let y = g.mul_mat(wd, a);
        let y = g.rms_norm(y, 1e-6);
        let y = g.mul(y, wn);
        g.output(y, &mut out).unwrap();
        g.run().unwrap();
    }
    let a = reference(&gate, &x, f, h, m);
    let b = reference(&up, &x, f, h, m);
    let act: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let mut y = reference(&down, &act, h, f, m);
    for r in y.chunks_exact_mut(h) {
        let ms = r.iter().map(|v| v * v).sum::<f32>() / h as f32;
        let s = 1.0 / (ms + 1e-6).sqrt();
        r.iter_mut().zip(&norm).for_each(|(v, n)| *v = *v * s * n);
    }
    let e = rel(&out, &y);
    // FP16 activations on the device: lavapipe 1e-4, an A10G (CUDA) 5e-4
    assert!(e < 2e-3, "ffn graph relative error {e}");
}

/// A process that ends with weights still on the device ends normally. ggml's Metal backend aborts
/// it unless the memory is given back at exit.
#[test]
fn exit_with_live_weights() {
    const CHILD: &str = "BRAHMA_TEST_EXIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let Some(dev) = device() else { return };
        let (n, k) = (64, 256);
        let w = dev
            .upload(gg::GGML_TYPE_F32, n, k, &vec![0u8; n * k * 4])
            .expect("upload");
        let (x, mut out) = (vec![1f32; k], vec![1f32; n]);
        dev.mul_mats(&mut [Product {
            w: &w,
            x: &x,
            m: 1,
            out: &mut out,
        }])
        .expect("product");
        assert_eq!(out, vec![0f32; n]);
        std::mem::forget((w, dev));
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "exit_with_live_weights", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn auto_never_selects_ggml_cpu() {
    let devs = backend::devices();
    eprintln!("compiled [{}], devices {devs:?}", backend::COMPILED);
    match backend::find("auto") {
        Ok(d) => {
            assert_ne!(d.api, "ggml-cpu", "auto must never select ggml-cpu");
        }
        Err(e) => {
            // No device available; this is acceptable on headless runners
            eprintln!("auto device lookup failed: {e}");
        }
    }
}
