// SPDX-License-Identifier: AGPL-3.0-only
use brahma_dataplane::store::{open_expert, open_expert_as, write_expert, Layout, Precision};
use half::f16;
use tempfile::tempdir;

#[test]
fn converted_copies_are_anonymous_and_file_reads_are_mapped() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("L0.E0.safetensors");
    let (hidden, ffn) = (256usize, 256usize);
    let value = |i: usize| f16::from_f32((((i * 37 % 101) as f32 / 50.0) - 1.0) * 0.05);
    let gu: Vec<f16> = (0..2 * ffn * hidden).map(value).collect();
    let down: Vec<f16> = (0..hidden * ffn).map(value).collect();
    write_expert(&path, hidden, ffn, &gu, &down).unwrap();

    let opened = [
        open_expert("L0.E0", &path, Precision::Fp16, None).unwrap(),
        open_expert("L0.E0", &path, Precision::Bf16, None).unwrap(),
        open_expert_as("L0.E0", &path, Precision::Fp16, None, Layout::Reference).unwrap(),
        open_expert("L0.E0", &path, Precision::Int8, None).unwrap(),
        open_expert("L0.E0", &path, Precision::Fp32, None).unwrap(),
        open_expert("L0.E0", &path, Precision::Q4K, None).unwrap(),
    ];

    for w in &opened {
        assert_eq!(w.anon_bytes() + w.mapped_bytes(), w.resident_bytes());
    }
    for w in &opened[..3] {
        assert_eq!(w.anon_bytes(), 0);
        assert_eq!(w.mapped_bytes(), w.resident_bytes());
        assert!(w.mapped_bytes() > 0);
    }
    for w in &opened[3..] {
        assert_eq!(w.mapped_bytes(), 0);
        assert_eq!(w.anon_bytes(), w.resident_bytes());
        assert!(w.anon_bytes() > 0);
    }
}
