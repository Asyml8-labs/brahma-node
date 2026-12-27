// SPDX-License-Identifier: AGPL-3.0-only
//! f32 values in (stdin, little-endian) -> exp_sleef out (stdout): for checking against torch.exp.
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new();
    std::io::stdin().read_to_end(&mut b).unwrap();
    let out: Vec<u8> = b
        .chunks_exact(4)
        .flat_map(|c| {
            brahma_dataplane::compute::exp_sleef(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .to_le_bytes()
        })
        .collect();
    std::io::stdout().write_all(&out).unwrap();
}
