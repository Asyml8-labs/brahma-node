// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma expert files (`experts/<eid>.safetensors`, format "brahma-expert" version "1"; the
//! specification is brahma/expert_format.py): two FP16 tensors, `gate_up` [2F][H] then `down`
//! [H][F], behind a header that has exactly one valid form for a given H and F, padded so the data
//! starts at a multiple of 64. A file is accepted only after the specification's checks 1-4: header
//! length, a `down` shape in range, the header equal to the canonical header byte for byte, and the
//! file exactly header + 6*H*F bytes. So nothing in a file can point a tensor outside it, overlap
//! tensors, or smuggle in other tensors or metadata. (Check 5, the release digest, is the caller's.)
//!
//! Files are memory-mapped privately and read-only. A map shares the page cache, so an FP16 expert
//! costs no copy at all; other precisions are converted from the map and the map is dropped. A file
//! truncated by someone else while it is mapped faults on access (SIGBUS): expert files are only ever
//! replaced by rename (weights.write_atomic), never truncated in place.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use crate::expert::Expert;
use crate::matrix::Dtype;
use crate::store::{Error, Result, Store};

pub const EXPERT_FORMAT: &str = "brahma-expert";
pub const EXPERT_VERSION: &str = "1";
/// The data start (8 + header length) is a multiple of this.
pub const ALIGN: usize = 64;
/// No expert matrix side is a million wide (weights.MAX_DIM).
pub const MAX_DIM: usize = 1 << 20;
const MAX_HEADER: usize = 4096;

/// The canonical header, length prefix and padding included (expert_format.header).
pub fn expert_header(hidden: usize, ffn: usize) -> Vec<u8> {
    let gu = 4 * ffn * hidden; // bytes of gate_up
    let d = 2 * hidden * ffn; // bytes of down
    let json = format!(
        "{{\"__metadata__\":{{\"format\":\"{EXPERT_FORMAT}\",\"version\":\"{EXPERT_VERSION}\"}},\
         \"down\":{{\"data_offsets\":[{gu},{}],\"dtype\":\"F16\",\"shape\":[{hidden},{ffn}]}},\
         \"gate_up\":{{\"data_offsets\":[0,{gu}],\"dtype\":\"F16\",\"shape\":[{},{hidden}]}}}}",
        gu + d,
        2 * ffn
    );
    let mut h = json.into_bytes();
    while (8 + h.len()) % ALIGN != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out
}

/// (hidden, ffn, data start) of a canonical expert file, from its first bytes and its length.
pub fn expert_layout(head: &[u8], file_len: u64) -> Result<(usize, usize, usize)> {
    let bad = |m: &str| Error::Format(format!("not a {EXPERT_FORMAT} expert file: {m}"));
    if head.len() < 8 {
        return Err(bad("too short"));
    }
    let hlen = u64::from_le_bytes(head[..8].try_into().unwrap()) as usize;
    if hlen > MAX_HEADER || 8 + hlen > head.len() {
        return Err(bad("header length"));
    }
    let v: serde_json::Value =
        serde_json::from_slice(&head[8..8 + hlen]).map_err(|_| bad("header is not JSON"))?;
    let shape = v
        .get("down")
        .and_then(|d| d.get("shape"))
        .and_then(|s| s.as_array())
        .ok_or_else(|| bad("no down shape"))?;
    if shape.len() != 2 {
        return Err(bad("down shape"));
    }
    let dim = |x: &serde_json::Value| {
        x.as_u64()
            .filter(|&d| d > 0 && d as usize <= MAX_DIM)
            .map(|d| d as usize)
    };
    let (h, f) = match (dim(&shape[0]), dim(&shape[1])) {
        (Some(h), Some(f)) => (h, f),
        _ => return Err(bad("shape")),
    };
    if head[..8 + hlen] != expert_header(h, f)[..] {
        return Err(bad("header is not the canonical header"));
    }
    let want = (8 + hlen) as u64 + 6 * h as u64 * f as u64;
    if file_len != want {
        return Err(bad(&format!("{file_len} bytes, expected {want}")));
    }
    Ok((h, f, 8 + hlen))
}

/// The FP16 tensors of an expert file as stores over a private read-only map: (gate_up, down, H, F).
pub fn map_expert(path: &Path) -> Result<(Store<u16>, Store<u16>, usize, usize)> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut head = vec![0u8; (MAX_HEADER + 8).min(len as usize)];
    file.read_exact(&mut head)?;
    let (h, f, start) = expert_layout(&head, len)?;
    // Safety: a private read-only map; see the module notes on truncation.
    let map = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&file)? };
    if map.len() as u64 != len || map[..start] != head[..start] {
        return Err(Error::Format(
            "expert file changed while it was opened".into(),
        ));
    }
    let map = Arc::new(map);
    let gu = Store::<u16>::from_mmap(map.clone(), start, 2 * f * h)?;
    let down = Store::<u16>::from_mmap(map, start + 4 * f * h, h * f)?;
    Ok((gu, down, h, f))
}

/// An expert file at `dtype`: FP16 uses the map itself, other precisions convert from it. A file
/// stored in blocks runs on them whatever `dtype` says: they are the model's weights.
pub fn read_expert(path: &Path, dtype: Dtype) -> Result<Expert> {
    if let Some(e) = crate::blocks::read_expert(path)? {
        return Ok(e);
    }
    let (gu, down, h, f) = map_expert(path)?;
    Expert::from_f16(gu, down, h, f, dtype)
}

/// An expert file's bytes held in memory instead of mapped (for callers that would rather copy
/// than map): parsed with the same checks.
pub fn parse_expert_bytes(buf: Vec<u8>, dtype: Dtype) -> Result<Expert> {
    let (h, f, start) = expert_layout(&buf, buf.len() as u64)?;
    if start % 2 != 0 {
        return Err(Error::Format("unaligned data".into()));
    }
    // Reinterpret the bytes as u16 (little-endian hosts only: aarch64 and x86_64).
    let halves: Vec<u16> = buf[start..]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let n = 2 * f * h;
    let gu = Store::from_vec(halves[..n].to_vec());
    let down = Store::from_vec(halves[n..].to_vec());
    Expert::from_f16(gu, down, h, f, dtype)
}
