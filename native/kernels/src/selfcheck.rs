// SPDX-License-Identifier: AGPL-3.0-only
//! A quick check that this build's kernels compute what they should on this CPU, for callers to
//! run once before trusting them (brahma's `--native-kernels auto`): every dtype's expert, with the
//! detected instructions, against the generic form and an f64 reference, and batched rows against
//! one-row calls.

use crate::conv::f32_to_f16;
use crate::cpu::Features;
use crate::expert::{Expert, Opts};
use crate::matrix::Dtype;
use crate::reference;
use crate::store::Store;

fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

/// Ok(summary) or Err(what failed).
pub fn run() -> Result<String, String> {
    let f = Features::detect();
    let (hd, ff, m) = (96usize, 64usize, 5usize);
    let gu: Vec<u16> = rand(2 * ff * hd, 1, 0.2)
        .iter()
        .map(|&v| f32_to_f16(v))
        .collect();
    let dn: Vec<u16> = rand(hd * ff, 2, 0.2)
        .iter()
        .map(|&v| f32_to_f16(v))
        .collect();
    let x = rand(m * hd, 3, 4.0);
    let run = |e: &Expert,
               x: &[f32],
               m: usize,
               feats: Features,
               threads: usize|
     -> Result<Vec<f32>, String> {
        let mut y = vec![f32::NAN; m * hd];
        e.forward(
            x,
            m,
            &mut y,
            &Opts {
                threads,
                features: feats,
                min_task_macs: 1.0,
                gemm: false,
                swiglu_limit: 0.0,
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(y)
    };
    for (name, dt, mmla) in [
        ("fp32", Dtype::F32, false),
        ("fp16", Dtype::F16, false),
        ("bf16", Dtype::Bf16, false),
        ("bf16-mmla", Dtype::Bf16, true),
        ("int8", Dtype::Int8, false),
    ] {
        let mut e = Expert::from_f16(
            Store::from_vec(gu.clone()),
            Store::from_vec(dn.clone()),
            hd,
            ff,
            dt,
        )
        .map_err(|e| e.to_string())?;
        if mmla {
            e = e.into_bf16_mmla();
        }
        let fast = run(&e, &x, m, f, 2)?;
        let slow = run(&e, &x, m, Features::generic(), 1)?;
        if fast.iter().any(|v| !v.is_finite()) {
            return Err(format!("{name}: non-finite output"));
        }
        if !mmla
            && fast
                .iter()
                .zip(&slow)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("{name}: SIMD and generic kernels differ"));
        }
        let want = reference::expert(
            &e.gu.to_f32_rows(),
            &e.down.to_f32_rows(),
            hd,
            ff,
            &x,
            m,
            e.gu.inputs(),
        );
        let err = reference::rel_err(&fast, &want);
        let tol = if mmla || dt == Dtype::Int8 {
            3e-3
        } else {
            1e-5
        };
        if !(err < tol) {
            return Err(format!(
                "{}: error {err:.2e} against the reference (limit {tol:.0e})",
                name
            ));
        }
        for i in 0..m {
            let one = run(&e, &x[i * hd..(i + 1) * hd], 1, f, 1)?;
            if one
                .iter()
                .zip(&fast[i * hd..(i + 1) * hd])
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(format!(
                    "{}: row {i} of a batch differs from the row alone",
                    name
                ));
            }
        }
    }
    let paths: Vec<String> = f.paths().iter().map(|(d, p)| format!("{d}={p}")).collect();
    Ok(format!("ok ({})", paths.join(", ")))
}
