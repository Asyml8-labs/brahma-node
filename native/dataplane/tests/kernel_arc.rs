// SPDX-License-Identifier: AGPL-3.0-only
//! Verify that hosted kernel experts are shared Arc<brahma_kernels::Expert> handles.

use std::path::Path;
use std::sync::Arc;

use brahma_dataplane::compute::default_compute;
use brahma_dataplane::store::open_expert;
use brahma_dataplane::store::write_expert_relu2;
use brahma_dataplane::store::{ExpertWeights, Precision, Weights};
use half::f16;

/// A 256x256 ReLU² expert with deterministic, non-trivial weights.
fn relu2_big(p: &Path, seed: u32) {
    let (h, f) = (256usize, 256usize);
    let mut st = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        (st as f32 / u32::MAX as f32) - 0.5
    };
    let up: Vec<f16> = (0..f * h).map(|_| f16::from_f32(rnd() * 0.2)).collect();
    let down: Vec<f16> = (0..h * f).map(|_| f16::from_f32(rnd() * 0.2)).collect();
    let norm: Vec<f32> = (0..h).map(|_| 1.0 + rnd()).collect();
    write_expert_relu2(p, h, f, &up, &down, &norm, 1e-6).unwrap();
}

fn run(w: &ExpertWeights, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let rows = x.len() / w.hidden;
    let compute = default_compute();
    compute.swiglu(w, x, rows, &mut out).unwrap();
    out
}

#[test]
fn kernel_expert_is_a_shared_handle() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("L0.E1.safetensors");
    relu2_big(&p, 7);
    let x: Vec<f32> = (0..3 * 256)
        .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();

    let w = open_expert("L0.E1", &p, Precision::Q8_0, None).unwrap();
    let want = run(&w, &x);
    let cloned = match &w.weights {
        Weights::Kernel(a) => {
            let cloned = Arc::clone(a);
            assert!(Arc::ptr_eq(a, &cloned));
            cloned
        }
        _ => panic!("Q8_0 expert is not in the kernel layout"),
    };
    let shared = ExpertWeights {
        id: w.id.clone(),
        hidden: w.hidden,
        ffn: w.ffn,
        precision: w.precision,
        digest: w.digest.clone(),
        path: w.path.clone(),
        file_len: w.file_len,
        weights: Weights::Kernel(cloned),
        kernel: w.kernel.clone(),
        swiglu_limit: w.swiglu_limit,
    };
    assert_eq!(run(&shared, &x), want);
}
