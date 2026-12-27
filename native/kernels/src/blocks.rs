// SPDX-License-Identifier: AGPL-3.0-only
//! Expert files stored in ggml blocks (versions 3 to 5; the specification is brahma/expert_format.py):
//! SwiGLU or ReLU² experts at MXFP4, Q8_0 or Q4_K. A file is accepted only with the one canonical header
//! for its format, shape and activation and its exact size; its rows are then ggml's blocks as they lie
//! in the file, so the kernels can read the mapping in place and the page cache decides what stays in
//! RAM.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::conv::f32_to_f16;
use crate::expert::Expert;
use crate::matrix::{Dtype, Matrix};
use crate::safetensors::{ALIGN, EXPERT_FORMAT, MAX_DIM};
use crate::store::{Error, Result, Store};

/// A block format and the expert file version that stores it.
#[derive(Debug, PartialEq, Eq)]
pub struct Format {
    pub version: &'static str,
    pub dtype: Dtype,
    /// Weights and bytes of one block.
    pub weights: usize,
    pub bytes: usize,
}

pub static MXFP4: Format = Format {
    version: "3",
    dtype: Dtype::Mxfp4,
    weights: 32,
    bytes: 17,
};
pub static Q8_0: Format = Format {
    version: "4",
    dtype: Dtype::Q8_0,
    weights: 32,
    bytes: 34,
};
pub static Q4_K: Format = Format {
    version: "5",
    dtype: Dtype::Q4K,
    weights: 256,
    bytes: 144,
};
static FORMATS: [&Format; 3] = [&MXFP4, &Q8_0, &Q4_K];
const MAX_HEADER: usize = 4096;

impl Format {
    fn row(&self, n: usize) -> usize {
        n / self.weights * self.bytes
    }
}

fn bad(m: impl std::fmt::Display) -> Error {
    Error::Format(format!(
        "not a {EXPERT_FORMAT} file of an expert stored in blocks: {m}"
    ))
}

/// One tensor's place in the file's data.
pub struct Tensor {
    pub name: &'static str,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

/// A checked file's format, shape, activation and data start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub format: &'static Format,
    pub hidden: usize,
    pub ffn: usize,
    pub relu2: bool,
    pub start: usize,
}

fn json_header(buf: &[u8]) -> Option<(serde_json::Value, usize)> {
    let n = usize::try_from(u64::from_le_bytes(buf.get(..8)?.try_into().ok()?)).ok()?;
    if n > MAX_HEADER {
        return None;
    }
    let v = serde_json::from_slice(buf.get(8..8 + n)?).ok()?;
    Some((v, 8 + n))
}

/// The block format the bytes say they are stored in (`Layout::of` checks that they are); None for
/// a file of FP16 weights.
pub fn format_of(buf: &[u8]) -> Option<&'static Format> {
    let (v, _) = json_header(buf)?;
    let version = v["__metadata__"]["version"].as_str()?;
    FORMATS.into_iter().find(|f| f.version == version)
}

/// The tensors of an expert of this shape, in data order.
fn tensors(f: &Format, hidden: usize, ffn: usize, relu2: bool) -> Vec<Tensor> {
    let mut want = if relu2 {
        vec![("up", "U8", vec![ffn, f.row(hidden)])]
    } else {
        vec![("gate_up", "U8", vec![2 * ffn, f.row(hidden)])]
    };
    want.push(("down", "U8", vec![hidden, f.row(ffn)]));
    if relu2 {
        want.push(("norm", "F32", vec![hidden]));
        want.push(("eps", "F32", vec![1]));
    }
    let mut at = 0;
    want.into_iter()
        .map(|(name, dtype, shape)| {
            let n = shape.iter().product::<usize>() * if dtype == "F32" { 4 } else { 1 };
            at += n;
            Tensor {
                name,
                dtype,
                shape,
                begin: at - n,
                end: at,
            }
        })
        .collect()
}

/// The canonical header (`expert_format.header_blocks`), length prefix and padding included.
pub fn header(f: &Format, hidden: usize, ffn: usize, relu2: bool) -> Vec<u8> {
    let mut head = std::collections::BTreeMap::new();
    head.insert(
        "__metadata__",
        serde_json::json!({
            "activation": if relu2 { "relu2-norm" } else { "swiglu" },
            "format": EXPERT_FORMAT,
            "version": f.version,
        }),
    );
    for t in tensors(f, hidden, ffn, relu2) {
        head.insert(
            t.name,
            serde_json::json!({"data_offsets": [t.begin, t.end], "dtype": t.dtype, "shape": t.shape}),
        );
    }
    let mut h = serde_json::to_vec(&head).expect("json");
    while (8 + h.len()) % ALIGN != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out
}

impl Layout {
    /// Checks a whole file's bytes: header, size and epsilon.
    pub fn of(buf: &[u8]) -> Result<Layout> {
        let (v, start) = json_header(buf).ok_or_else(|| bad("header"))?;
        let format = format_of(buf).ok_or_else(|| bad("version"))?;
        let dim = |i: usize| {
            v["down"]["shape"][i]
                .as_u64()
                .map(|d| d as usize)
                .filter(|d| (1..=MAX_DIM).contains(d))
        };
        let (Some(hidden), Some(fb)) = (dim(0), dim(1)) else {
            return Err(bad("shape"));
        };
        let ffn = fb / format.bytes * format.weights;
        if fb % format.bytes != 0 || hidden % format.weights != 0 || ffn > MAX_DIM {
            return Err(bad("shape is not whole blocks"));
        }
        let l = Layout {
            format,
            hidden,
            ffn,
            relu2: v.get("norm").is_some(),
            start,
        };
        if buf[..start] != header(format, hidden, ffn, l.relu2)[..] {
            return Err(bad("header is not the canonical header"));
        }
        let want = start + l.tensors().last().map_or(0, |t| t.end);
        if buf.len() != want {
            return Err(bad(format!("{} bytes, expected {want}", buf.len())));
        }
        if l.relu2 {
            let eps = f32::from_le_bytes(buf[want - 4..].try_into().unwrap());
            if !(eps > 0.0 && eps < 1.0) {
                return Err(bad(format!("norm epsilon {eps} is not in (0, 1)")));
            }
        }
        Ok(l)
    }

    pub fn activation(&self) -> &'static str {
        if self.relu2 {
            "relu2-norm"
        } else {
            "swiglu"
        }
    }

    pub fn tensors(&self) -> Vec<Tensor> {
        tensors(self.format, self.hidden, self.ffn, self.relu2)
    }

    /// The weights of a checked SwiGLU file as little-endian FP16 rows, in a version 1 file's order
    /// (gate, up, down), for a device whose kernels read no blocks. None for a ReLU² expert.
    pub fn to_f16(&self, buf: &[u8]) -> Option<Vec<u8>> {
        if self.relu2 {
            return None;
        }
        let ggml = self.format.dtype.ggml()?;
        let mut out = Vec::with_capacity(6 * self.hidden * self.ffn);
        for (m, k) in self.tensors().iter().zip([self.hidden, self.ffn]) {
            let rows = &buf[self.start + m.begin..self.start + m.end];
            for x in brahma_ggml_sys::dequantize(ggml, rows, m.shape[0], k) {
                out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
        }
        Some(out)
    }
}

/// The expert over a checked mapping. `in_place`: the matrices read the file's own rows, whatever this
/// CPU prefers; otherwise a format it has interleaved kernels for is copied into RAM for them.
pub fn expert(map: Arc<Mmap>, l: &Layout, in_place: bool) -> Result<Expert> {
    let ts = l.tensors();
    let blocks = |t: &Tensor, k: usize| {
        let s = Store::<u8>::from_mmap(map.clone(), l.start + t.begin, t.end - t.begin)?;
        let (n, dtype) = (t.shape[0], l.format.dtype);
        if in_place {
            Matrix::ggml_in_place(s, n, k, dtype)
        } else {
            Matrix::ggml_from_bytes(s, n, k, dtype)
        }
    };
    let (gu, down) = (blocks(&ts[0], l.hidden)?, blocks(&ts[1], l.ffn)?);
    if !l.relu2 {
        return Expert::new(gu, down);
    }
    let floats = |t: &Tensor| -> Vec<f32> {
        map[l.start + t.begin..l.start + t.end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    Expert::new_relu2(gu, down, floats(&ts[2]), floats(&ts[3])[0])
}

/// The expert of a file stored in blocks; None for a file of FP16 weights.
pub fn read_expert(path: &Path) -> Result<Option<Expert>> {
    let file = File::open(path)?;
    // Safety: a private read-only map; expert files are replaced by rename, never truncated.
    let map = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&file)? };
    if format_of(&map).is_none() {
        return Ok(None);
    }
    let l = Layout::of(&map)?;
    expert(Arc::new(map), &l, false).map(Some)
}
