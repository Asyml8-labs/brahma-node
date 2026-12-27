// SPDX-License-Identifier: AGPL-3.0-only
//! A process that only reads stored blocks decodes them right: this file is its own test process, and
//! nothing in it calls ggml before the decode.

use brahma_ggml_sys as gg;

#[test]
fn blocks_decode_in_a_process_that_never_quantized() {
    // a Q8_0 block: an FP16 scale of 0.5, then 32 signed bytes
    let mut block = 0x3800u16.to_le_bytes().to_vec();
    block.extend((-16i8..16).map(|v| v as u8));
    let mut row = [0f32; 32];
    gg::dequantize_row(gg::GGML_TYPE_Q8_0, &block, &mut row);
    let want: Vec<f32> = (-16..16).map(|v| v as f32 * 0.5).collect();
    assert_eq!(row[..], want[..]);
}
