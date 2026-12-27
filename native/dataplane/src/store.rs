// SPDX-License-Identifier: AGPL-3.0-only
//! Expert weight files: the `brahma-expert` format (version 1, SwiGLU; version 2, ReLU² with an
//! output norm, read in `open_relu2`; versions 3 to 5, either one stored in ggml blocks, read in
//! `open_blocks`), specified in `brahma/expert_format.py` (the one definition; this reader follows
//! it check for check). A safetensors file:
//!
//! ```text
//! [0, 8)        N, header length, u64 little-endian
//! [8, 8+N)      canonical JSON header, space-padded so that 8 + N is a multiple of 64
//! gate_up       F16 [2F, H]   data [0, 4FH): gate rows, then up rows
//! down          F16 [H, F]    data [4FH, 6FH)
//! __metadata__  {"format": "brahma-expert", "version": "1"}
//! ```
//!
//! A reader checks, in order: size and N <= 4096; the header names "down" with an [H, F] shape
//! in range; the header bytes equal the canonical header for (H, F); the file is 8 + N + 6FH
//! bytes; the release digest when one is expected. Files are memory-mapped (the data starts
//! 64-byte aligned); FP32 hosting widens and transposes once at host time, FP16 hosting computes
//! straight from the mapping.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brahma_kernels::blocks;
use half::f16;
use memmap2::Mmap;
use sha2::{Digest, Sha256};

pub const EXPERT_FORMAT: &str = "brahma-expert";
pub const EXPERT_VERSION: &str = "1";
/// Version 2: an ungated ReLU² expert with an output RMSNorm (Amazon Ergo), tensors `up` F16
/// [F, H], `down` F16 [H, F], `norm` F32 [H] and `eps` F32 [1] in that data order.
pub const EXPERT_VERSION_RELU2: &str = "2";
pub const ACTIVATION_RELU2: &str = "relu2-norm";
pub const ALIGN: usize = 64;
const MAX_HEADER: u64 = 4096;
const MAX_DIM: usize = 1 << 20;

/// Plan a budgeted prefetch of expert files, preserving candidate order.
///
/// Returns the list of candidate ids whose sizes fit within the budget and their total bytes.
/// Entries that exceed the remaining budget are skipped, but later entries may still fit.
/// Zero-byte entries are accepted. The returned total never exceeds the budget.
pub fn plan_prefetch<'a>(cands: &[(&'a str, u64)], budget: u64) -> (Vec<&'a str>, u64) {
    let mut chosen = Vec::new();
    let mut total: u64 = 0;
    for (id, size) in cands {
        if *size <= budget.saturating_sub(total) {
            chosen.push(*id);
            total = total.saturating_add(*size);
        }
    }
    (chosen, total)
}

/// Prepare a file for readahead by mapping it and advising the kernel.
///
/// On Unix, applies WillNeed advice to the entire mapping. On other platforms, no advice is applied.
/// Returns the file length on success. Returns Ok(0) for an empty file because it cannot be mapped.
pub fn readahead(path: &Path) -> std::io::Result<u64> {
    let f = std::fs::File::open(path)?;
    let meta = f.metadata()?;
    let len = meta.len();
    if len == 0 {
        return Ok(0);
    }
    // SAFETY: The file is opened read-only and never modified in place by this function.
    #[cfg(unix)]
    unsafe { Mmap::map(&f) }?.advise(memmap2::Advice::WillNeed)?;
    Ok(len)
}

#[derive(Debug)]
pub struct StoreError(pub String);
impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for StoreError {}
fn se<E: std::fmt::Display>(e: E) -> StoreError {
    StoreError(e.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    Fp32,
    Fp16,
    Bf16,
    Int8,
    /// ggml block formats (brahma-kernels over ggml): read from a kernel file made by
    /// `brahma quantize` when one matches the expert file, else quantized at host time.
    Q8_0,
    Q6K,
    Q5K,
    Q4K,
    /// Only the blocks of an expert file stored at it; nothing is quantized to it here.
    Mxfp4,
}

/// Which form the weights are kept in. `Native` is what the server uses: brahma-kernels for every
/// precision, except FP32 on macOS, which stays on Accelerate (torch's BLAS there, and torch's
/// bits). `Reference` keeps FP32 transposed and FP16 in the mapping for the plain reference kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Native,
    Reference,
}

impl Precision {
    pub fn parse(s: &str) -> Result<Self, StoreError> {
        match s {
            "fp32" | "FP32" | "auto" => Ok(Precision::Fp32),
            "fp16" | "FP16" => Ok(Precision::Fp16),
            "bf16" | "BF16" => Ok(Precision::Bf16),
            "int8" | "INT8" => Ok(Precision::Int8),
            "q8_0" => Ok(Precision::Q8_0),
            "q6_k" => Ok(Precision::Q6K),
            "q5_k" => Ok(Precision::Q5K),
            "q4_k" => Ok(Precision::Q4K),
            "mxfp4" => Ok(Precision::Mxfp4),
            other => Err(StoreError(format!(
                "precision {other:?} is not served by brahma-expertd"
            ))),
        }
    }
    /// The `KernelPrecision` an answer computed at this precision reports.
    pub fn kernel(self) -> crate::pb::KernelPrecision {
        match self {
            Precision::Fp32 => crate::pb::KernelPrecision::KernelFp32,
            Precision::Fp16 => crate::pb::KernelPrecision::KernelFp16,
            Precision::Bf16 => crate::pb::KernelPrecision::KernelBf16,
            Precision::Int8 => crate::pb::KernelPrecision::KernelInt8,
            Precision::Q8_0 => crate::pb::KernelPrecision::KernelQ80,
            Precision::Q6K => crate::pb::KernelPrecision::KernelQ6K,
            Precision::Q5K => crate::pb::KernelPrecision::KernelQ5K,
            Precision::Q4K => crate::pb::KernelPrecision::KernelQ4K,
            Precision::Mxfp4 => crate::pb::KernelPrecision::KernelMxfp4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Precision::Fp32 => "fp32",
            Precision::Fp16 => "fp16",
            Precision::Bf16 => "bf16",
            Precision::Int8 => "int8",
            Precision::Q8_0 => "q8_0",
            Precision::Q6K => "q6_k",
            Precision::Q5K => "q5_k",
            Precision::Q4K => "q4_k",
            Precision::Mxfp4 => "mxfp4",
        }
    }
    fn dtype(self) -> brahma_kernels::Dtype {
        match self {
            Precision::Fp32 => brahma_kernels::Dtype::F32,
            Precision::Fp16 => brahma_kernels::Dtype::F16,
            Precision::Bf16 => brahma_kernels::Dtype::Bf16,
            Precision::Int8 => brahma_kernels::Dtype::Int8,
            Precision::Q8_0 => brahma_kernels::Dtype::Q8_0,
            Precision::Q6K => brahma_kernels::Dtype::Q6K,
            Precision::Q5K => brahma_kernels::Dtype::Q5K,
            Precision::Q4K => brahma_kernels::Dtype::Q4K,
            Precision::Mxfp4 => brahma_kernels::Dtype::Mxfp4,
        }
    }
    /// A ggml block format (kernel files hold these).
    pub fn is_ggml(self) -> bool {
        matches!(
            self,
            Precision::Q8_0 | Precision::Q6K | Precision::Q5K | Precision::Q4K
        )
    }
}

/// The kernel file `brahma quantize` writes beside an expert file: `<eid>.<fmt>.kernel`.
pub fn kernel_path(expert: &Path, precision: Precision) -> PathBuf {
    let s = expert.to_string_lossy();
    let stem = s.strip_suffix(".safetensors").unwrap_or(&s);
    PathBuf::from(format!("{stem}.{}.kernel", precision.name()))
}

/// A kernel file's ggml matrices (`brahma/weights.py` KERNEL_FORMAT, written by
/// `kernels.quantize_model`): safetensors with `gu` U8 [rows, row bytes of H] (gate+up, or up for
/// ReLU²) and `d` U8 [H, row bytes of F], metadata `dtype`, `ffn` and `src_digest`. It is used only
/// when its `src_digest` is the release digest of the expert file just checked, so a stale or
/// foreign kernel file is never served; None when there is no usable file (the caller quantizes).
fn read_kernel_file(
    path: &Path,
    precision: Precision,
    digest: &str,
    hidden: usize,
    ffn: usize,
    gu_rows: usize,
) -> Option<(brahma_kernels::Matrix, brahma_kernels::Matrix)> {
    let f = File::open(path).ok()?;
    // SAFETY: kernel files are written atomically (write + rename) and never modified in place.
    let map = Arc::new(unsafe { Mmap::map(&f) }.ok()?);
    if map.len() < 8 {
        return None;
    }
    let hlen = u64::from_le_bytes(map[..8].try_into().ok()?) as usize;
    if hlen > 1 << 16 || 8 + hlen > map.len() {
        return None;
    }
    let head: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen]).ok()?;
    let meta = head.get("__metadata__")?;
    let m = |k: &str| meta.get(k).and_then(|v| v.as_str());
    if m("format") != Some("brahma-kernel-v1")
        || m("dtype") != Some(precision.name())
        || m("src_digest") != Some(digest)
        || m("ffn") != Some(ffn.to_string().as_str())
    {
        return None;
    }
    let start = 8 + hlen;
    let tensor = |name: &str, rows: usize| -> Option<brahma_kernels::Store<u8>> {
        let e = head.get(name)?;
        if e.get("dtype")?.as_str()? != "U8" {
            return None;
        }
        let shape: Vec<u64> = e
            .get("shape")?
            .as_array()?
            .iter()
            .filter_map(|d| d.as_u64())
            .collect();
        let o: Vec<u64> = e
            .get("data_offsets")?
            .as_array()?
            .iter()
            .filter_map(|d| d.as_u64())
            .collect();
        let (&[r, _], &[a, b]) = (&shape[..], &o[..]) else {
            return None;
        };
        if r as usize != rows || b < a {
            return None;
        }
        brahma_kernels::Store::<u8>::from_mmap(map.clone(), start + a as usize, (b - a) as usize)
            .ok()
    };
    let dt = precision.dtype();
    let gu = brahma_kernels::Matrix::ggml_from_bytes(tensor("gu", gu_rows)?, gu_rows, hidden, dt)
        .ok()?;
    let d = brahma_kernels::Matrix::ggml_from_bytes(tensor("d", hidden)?, hidden, ffn, dt).ok()?;
    Some((gu, d))
}

pub enum Weights {
    /// A brahma-kernels expert, built once at host time from the mapping (FP16 and BF16 read it in
    /// place, BF16 rounding each weight in the kernel; FP32 and INT8 convert into the crate's own
    /// layout).
    Kernel(Arc<brahma_kernels::Expert>),
    /// Widened from the file's FP16 and transposed once at host time, the layout torch's FP32
    /// ExpertKernel keeps: `gu_t` [H, 2F] and `down_t` [F, H], row-major, so each input value
    /// scales one contiguous weight row into the outputs.
    F32 { gu_t: Vec<f32>, down_t: Vec<f32> },
    /// A version 2 (ReLU²) expert, widened and transposed once at host time whatever the
    /// requested precision: `up_t` [H, F], `down_t` [F, H], the output norm and its epsilon.
    Relu2 {
        up_t: Vec<f32>,
        down_t: Vec<f32>,
        norm: Vec<f32>,
        eps: f32,
    },
    /// Straight from the mapping.
    F16 {
        map: Arc<Mmap>,
        gu: (usize, usize),
        down: (usize, usize),
    },
}

impl Weights {
    /// A brahma-kernels expert, put on the process's GPU when there is one (BRAHMA_GPU); one the
    /// GPU can't take (INT8) stays on the CPU kernels.
    fn on_gpu(mut e: brahma_kernels::Expert) -> Weights {
        if let Some(why) = brahma_kernels::device::place(&mut e) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| eprintln!("brahma-expertd: experts on the CPU kernels: {why}"));
        }
        Weights::Kernel(Arc::new(e))
    }
}

pub struct ExpertWeights {
    pub id: String,
    pub hidden: usize,
    pub ffn: usize,
    pub precision: Precision,
    /// The file's release digest, empty when it was opened without one to match: hashing a whole model takes
    /// many seconds of every core, so a peer's pull hashes its one file (`Hosting::digest_of_open`).
    pub digest: String,
    pub path: PathBuf,
    pub file_len: u64,
    pub weights: Weights,
    /// The kernel file the host set named for this expert (`HostEntry.kernel`), so a later set
    /// that names a different one reloads it (control.rs `needs_load`).
    pub kernel: Option<PathBuf>,
    /// Its model's SwiGLU clamp (`HostEntry.swiglu_limit`, arch.json `swiglu_limit`; 0: none):
    /// compute.rs clamps the gate to <= limit and up to [-limit, limit] before SiLU(gate) * up.
    pub swiglu_limit: f32,
}

impl ExpertWeights {
    pub fn gu_f16(&self) -> Option<&[f16]> {
        match &self.weights {
            Weights::F16 { map, gu, .. } => Some(bytemuck::cast_slice(&map[gu.0..gu.1])),
            _ => None,
        }
    }
    pub fn down_f16(&self) -> Option<&[f16]> {
        match &self.weights {
            Weights::F16 { map, down, .. } => Some(bytemuck::cast_slice(&map[down.0..down.1])),
            _ => None,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        match &self.weights {
            Weights::F32 { gu_t, down_t } => 4 * (gu_t.len() + down_t.len()),
            Weights::Relu2 {
                up_t, down_t, norm, ..
            } => 4 * (up_t.len() + down_t.len() + norm.len() + 1),
            Weights::F16 { .. } => 2 * 3 * self.hidden * self.ffn,
            Weights::Kernel(e) => e.nbytes(),
        }
    }

    /// Anonymous bytes: converted weight copies that count against RAM.
    pub fn anon_bytes(&self) -> usize {
        match &self.weights {
            Weights::F32 { .. } | Weights::Relu2 { .. } => self.resident_bytes(),
            Weights::F16 { .. } => 0,
            Weights::Kernel(e) => {
                let (gu_anon, _) = split(&e.gu);
                let (down_anon, _) = split(&e.down);
                gu_anon + down_anon
            }
        }
    }

    /// Mapped bytes: file-backed page cache that a restart or another process reuses.
    pub fn mapped_bytes(&self) -> usize {
        match &self.weights {
            Weights::F32 { .. } | Weights::Relu2 { .. } => 0,
            Weights::F16 { .. } => self.resident_bytes(),
            Weights::Kernel(e) => {
                let (_, gu_mapped) = split(&e.gu);
                let (_, down_mapped) = split(&e.down);
                gu_mapped + down_mapped
            }
        }
    }
}

fn is_mapped<T: Copy>(s: &brahma_kernels::Store<T>) -> bool {
    s.keep().downcast::<Mmap>().is_ok()
}

fn split(m: &brahma_kernels::Matrix) -> (usize, usize) {
    fn one<T: Copy>(s: &brahma_kernels::Store<T>) -> (usize, usize) {
        if is_mapped(s) {
            (0, s.nbytes())
        } else {
            (s.nbytes(), 0)
        }
    }
    match &m.w {
        brahma_kernels::Weights::F32KMajor(w) | brahma_kernels::Weights::F32Rows(w) => one(w),
        brahma_kernels::Weights::F16Rows(w)
        | brahma_kernels::Weights::Bf16Rows(w)
        | brahma_kernels::Weights::F16AsBf16(w)
        | brahma_kernels::Weights::Bf16Mmla(w) => one(w),
        brahma_kernels::Weights::Q8 { q, s } => {
            let (aq, am) = one(q);
            let (sq, sm) = one(s);
            (aq + sq, am + sm)
        }
        brahma_kernels::Weights::Ggml { data, .. } => one(data),
    }
}

/// The only header a `brahma-expert` v1 file with these shapes may have (`expert_format.header`).
pub fn canonical_header(hidden: usize, ffn: usize) -> Vec<u8> {
    let gu_n = 4 * ffn * hidden;
    let down_n = 2 * hidden * ffn;
    let mut head: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
    head.insert(
        "__metadata__",
        serde_json::json!({ "format": EXPERT_FORMAT, "version": EXPERT_VERSION }),
    );
    head.insert(
        "down",
        serde_json::json!({"data_offsets": [gu_n, gu_n + down_n], "dtype": "F16", "shape": [hidden, ffn]}),
    );
    head.insert(
        "gate_up",
        serde_json::json!({"data_offsets": [0, gu_n], "dtype": "F16", "shape": [2 * ffn, hidden]}),
    );
    let mut h = serde_json::to_vec(&head).expect("json");
    while (8 + h.len()) % ALIGN != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out
}

/// The only header a `brahma-expert` v2 (ReLU²) file with these shapes may have
/// (`expert_format.header_relu2`).
pub fn canonical_header_relu2(hidden: usize, ffn: usize) -> Vec<u8> {
    let m = 2 * ffn * hidden;
    let n = 2 * m + 4 * hidden;
    let mut head: BTreeMap<&str, serde_json::Value> = BTreeMap::new();
    head.insert(
        "__metadata__",
        serde_json::json!({ "activation": ACTIVATION_RELU2, "format": EXPERT_FORMAT, "version": EXPERT_VERSION_RELU2 }),
    );
    head.insert(
        "down",
        serde_json::json!({"data_offsets": [m, 2 * m], "dtype": "F16", "shape": [hidden, ffn]}),
    );
    head.insert(
        "eps",
        serde_json::json!({"data_offsets": [n, n + 4], "dtype": "F32", "shape": [1]}),
    );
    head.insert(
        "norm",
        serde_json::json!({"data_offsets": [2 * m, n], "dtype": "F32", "shape": [hidden]}),
    );
    head.insert(
        "up",
        serde_json::json!({"data_offsets": [0, m], "dtype": "F16", "shape": [ffn, hidden]}),
    );
    let mut h = serde_json::to_vec(&head).expect("json");
    while (8 + h.len()) % ALIGN != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out
}

/// The release digest of a version 2 file (`expert_format.digest`): a `relu2|` tag, then the
/// sorted names down, eps, norm, up, each `name|shape|` then its bytes.
pub fn digest_relu2(
    down: &[u8],
    eps: &[u8],
    norm: &[u8],
    up: &[u8],
    hidden: usize,
    ffn: usize,
) -> String {
    let mut h = Sha256::new();
    h.update(b"relu2|");
    h.update(format!("down|{hidden}x{ffn}|").as_bytes());
    h.update(down);
    h.update(b"eps|1|");
    h.update(eps);
    h.update(format!("norm|{hidden}|").as_bytes());
    h.update(norm);
    h.update(format!("up|{ffn}x{hidden}|").as_bytes());
    h.update(up);
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// (H, F, data start, is version 2) from a file's header; the caller compares it with the
/// canonical header for that version.
fn shapes_of(buf: &[u8]) -> Result<(usize, usize, usize, bool), StoreError> {
    if buf.len() < 8 {
        return Err(StoreError("not an expert file (too short)".into()));
    }
    let hlen = u64::from_le_bytes(buf[..8].try_into().unwrap());
    if hlen > MAX_HEADER || 8 + hlen > buf.len() as u64 {
        return Err(StoreError("not an expert file (header length)".into()));
    }
    let head: serde_json::Value = serde_json::from_slice(&buf[8..8 + hlen as usize])
        .map_err(|e| StoreError(format!("not an expert file: {e}")))?;
    let shape: Vec<u64> = head
        .get("down")
        .and_then(|e| e.get("shape"))
        .and_then(|s| s.as_array())
        .map(|a| a.iter().map(|d| d.as_u64().unwrap_or(0)).collect())
        .ok_or_else(|| StoreError("not an expert file (no down shape)".into()))?;
    let [h, f] = shape[..] else {
        return Err(StoreError("not an expert file (shape)".into()));
    };
    let (hidden, ffn) = (h as usize, f as usize);
    if hidden == 0 || ffn == 0 || hidden > MAX_DIM || ffn > MAX_DIM {
        return Err(StoreError("not an expert file (shape)".into()));
    }
    let relu2 = match head
        .get("__metadata__")
        .and_then(|m| m.get("version"))
        .and_then(|v| v.as_str())
    {
        Some(EXPERT_VERSION) => false,
        Some(EXPERT_VERSION_RELU2) => true,
        _ => {
            return Err(StoreError(
                "not a brahma-expert version this server reads".into(),
            ))
        }
    };
    Ok((hidden, ffn, 8 + hlen as usize, relu2))
}

/// Release digest (`verify.expert_digest`, algo sha256-fp16-tensors-v1): sorted names down, gate,
/// up, each `name|AxB|` then its FP16 bytes. Computed from byte ranges of the file.
pub fn digest(down: &[u8], gate: &[u8], up: &[u8], hidden: usize, ffn: usize) -> String {
    let mut h = Sha256::new();
    h.update(format!("down|{hidden}x{ffn}|").as_bytes());
    h.update(down);
    h.update(format!("gate|{ffn}x{hidden}|").as_bytes());
    h.update(gate);
    h.update(format!("up|{ffn}x{hidden}|").as_bytes());
    h.update(up);
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// (hidden, ffn, release digest) of an expert file's raw bytes of any version, after the
/// reader's checks (canonical header, exact size): `expert_format.digest`, the transfer checksum
/// and the release digest at once, computed without building a tensor.
pub fn inspect(buf: &[u8]) -> Result<(usize, usize, String), StoreError> {
    if blocks::format_of(buf).is_some() {
        let l = blocks::Layout::of(buf).map_err(se)?;
        return Ok((l.hidden, l.ffn, digest_blocks(buf, &l)));
    }
    let (hidden, ffn, start, relu2) = shapes_of(buf)?;
    let (canon, size) = if relu2 {
        let m = 2 * hidden * ffn;
        (
            canonical_header_relu2(hidden, ffn),
            start + 2 * m + 4 * hidden + 4,
        )
    } else {
        (canonical_header(hidden, ffn), start + 6 * hidden * ffn)
    };
    if start != canon.len() || buf[..start] != canon[..] {
        return Err(StoreError(
            "expert header is not the canonical brahma-expert header".into(),
        ));
    }
    if buf.len() != size {
        return Err(StoreError(format!(
            "expert file is {} bytes, want {size}",
            buf.len()
        )));
    }
    let d = if relu2 {
        let m = 2 * hidden * ffn;
        let n0 = start + 2 * m;
        let e0 = n0 + 4 * hidden;
        digest_relu2(
            &buf[start + m..n0],
            &buf[e0..e0 + 4],
            &buf[n0..e0],
            &buf[start..start + m],
            hidden,
            ffn,
        )
    } else {
        let n = hidden * ffn;
        digest(
            &buf[start + 4 * n..start + 6 * n],
            &buf[start..start + 2 * n],
            &buf[start + 2 * n..start + 4 * n],
            hidden,
            ffn,
        )
    };
    Ok((hidden, ffn, d))
}

pub fn check_expert_id(id: &str) -> Result<(), StoreError> {
    // multimodel.EXPERT_ID: "L\d{1,5}\.E\d{1,6}", optionally after "<model slug>:" (an extra
    // model's expert; a slug is 1 to 64 of [a-z0-9-], starting and ending alphanumeric). Never a path.
    let ok = (|| {
        let bare = match id.rsplit_once(':') {
            Some((ns, bare)) => {
                let b = ns.as_bytes();
                let edge = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
                let good = !b.is_empty()
                    && b.len() <= 64
                    && edge(b[0])
                    && edge(b[b.len() - 1])
                    && b.iter().all(|&c| edge(c) || c == b'-');
                if !good {
                    return Some(false);
                }
                bare
            }
            None => id,
        };
        let rest = bare.strip_prefix('L')?;
        let (l, e) = rest.split_once(".E")?;
        let digits = |s: &str, max: usize| {
            !s.is_empty() && s.len() <= max && s.bytes().all(|b| b.is_ascii_digit())
        };
        Some(digits(l, 5) && digits(e, 6))
    })()
    .unwrap_or(false);
    if ok {
        Ok(())
    } else {
        Err(StoreError(format!(
            "bad expert id {:?}",
            id.chars().take(40).collect::<String>()
        )))
    }
}

/// Map and check one expert file, in the server's layout. `want_digest`, when given, must match.
pub fn open_expert(
    id: &str,
    path: &Path,
    precision: Precision,
    want_digest: Option<&str>,
) -> Result<ExpertWeights, StoreError> {
    open_expert_as(id, path, precision, want_digest, Layout::Native)
}

pub fn open_expert_as(
    id: &str,
    path: &Path,
    precision: Precision,
    want_digest: Option<&str>,
    layout: Layout,
) -> Result<ExpertWeights, StoreError> {
    open_full(id, path, precision, want_digest, layout, None, false)
}

/// `open_expert` with the kernel file for a ggml precision named (the model's shipped one, which
/// need not sit beside the hosted expert file); `None` looks beside it (`kernel_path`). `in_place`:
/// an expert stored in blocks is not copied into RAM (`blocks::expert`).
pub fn open_expert_with_kernel(
    id: &str,
    path: &Path,
    precision: Precision,
    want_digest: Option<&str>,
    kernel: Option<&Path>,
    in_place: bool,
) -> Result<ExpertWeights, StoreError> {
    open_full(
        id,
        path,
        precision,
        want_digest,
        Layout::Native,
        kernel,
        in_place,
    )
}

/// Give back the page cache of an expert file read only for its digest. Its kernel file is what
/// runs, and on a machine short of RAM the two sets of pages compete.
fn uncache(f: &File) {
    #[cfg(target_os = "linux")]
    // SAFETY: advice on an open descriptor; it changes no data.
    unsafe {
        use std::os::fd::AsRawFd;
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
}

fn open_full(
    id: &str,
    path: &Path,
    precision: Precision,
    want_digest: Option<&str>,
    layout: Layout,
    kernel: Option<&Path>,
    in_place: bool,
) -> Result<ExpertWeights, StoreError> {
    check_expert_id(id)?;
    let kp = kernel.map_or_else(|| kernel_path(path, precision), Path::to_path_buf);
    let f = File::open(path).map_err(|e| StoreError(format!("{}: {e}", path.display())))?;
    // SAFETY: the node writes expert files atomically (write + rename) and never modifies one in
    // place; a file replaced under us keeps the old inode mapped.
    let map = unsafe { Mmap::map(&f) }.map_err(se)?;
    if blocks::format_of(&map).is_some() {
        return open_blocks(id, path, map, precision, want_digest, in_place);
    }
    let (hidden, ffn, start, relu2) = shapes_of(&map)?;
    if precision == Precision::Mxfp4 {
        return Err(StoreError(format!(
            "{id}: an FP16 expert file; mxfp4 is only for experts stored at it"
        )));
    }
    if relu2 {
        return open_relu2(
            id,
            path,
            map,
            (hidden, ffn, start),
            precision,
            want_digest,
            layout,
            &kp,
        );
    }
    let canon = canonical_header(hidden, ffn);
    if start != canon.len() || map[..start] != canon[..] {
        return Err(StoreError(
            "expert header is not the canonical brahma-expert v1 header".into(),
        ));
    }
    let n = hidden * ffn;
    if map.len() != start + 2 * 3 * n {
        return Err(StoreError(format!(
            "expert file is {} bytes, want {}",
            map.len(),
            start + 6 * n
        )));
    }
    let gu = (start, start + 4 * n);
    let down = (start + 4 * n, start + 6 * n);
    let d = digest(
        &map[down.0..down.1],
        &map[gu.0..gu.0 + 2 * n],
        &map[gu.0 + 2 * n..gu.1],
        hidden,
        ffn,
    );
    if let Some(w) = want_digest {
        if w != d {
            return Err(StoreError(format!(
                "{id}: digest {d} does not match the release ({w})"
            )));
        }
    }
    let file_len = map.len() as u64;
    let accelerate = cfg!(target_os = "macos") && precision == Precision::Fp32;
    let weights = match (layout, precision) {
        (Layout::Native, p) if p.is_ggml() => {
            let e = match read_kernel_file(&kp, p, &d, hidden, ffn, 2 * ffn) {
                Some((gu, down)) => {
                    drop(map);
                    uncache(&f);
                    brahma_kernels::Expert::new(gu, down)
                }
                None => {
                    let map = Arc::new(map);
                    let gs = brahma_kernels::Store::<u16>::from_mmap(map.clone(), gu.0, 4 * n / 2)
                        .map_err(se)?;
                    let ds = brahma_kernels::Store::<u16>::from_mmap(map, down.0, 2 * n / 2)
                        .map_err(se)?;
                    brahma_kernels::Expert::from_f16(gs, ds, hidden, ffn, p.dtype())
                }
            };
            Weights::on_gpu(e.map_err(se)?)
        }
        (Layout::Native, _) if !accelerate => {
            let map = Arc::new(map);
            let gs = brahma_kernels::Store::<u16>::from_mmap(map.clone(), gu.0, (gu.1 - gu.0) / 2)
                .map_err(se)?;
            let ds = brahma_kernels::Store::<u16>::from_mmap(map, down.0, (down.1 - down.0) / 2)
                .map_err(se)?;
            Weights::on_gpu(
                brahma_kernels::Expert::from_f16(gs, ds, hidden, ffn, precision.dtype())
                    .map_err(se)?,
            )
        }
        (_, Precision::Fp32) => {
            // [rows, cols] FP16 -> [cols, rows] FP32
            let wide_t = |r: (usize, usize), rows: usize, cols: usize| -> Vec<f32> {
                let src: &[f16] = bytemuck::cast_slice(&map[r.0..r.1]);
                let mut out = vec![0f32; rows * cols];
                let mut row = vec![0f32; cols];
                for i in 0..rows {
                    half::slice::HalfFloatSliceExt::convert_to_f32_slice(
                        &src[i * cols..(i + 1) * cols],
                        &mut row,
                    );
                    for (j, v) in row.iter().enumerate() {
                        out[j * rows + i] = *v;
                    }
                }
                out
            };
            Weights::F32 {
                gu_t: wide_t(gu, 2 * ffn, hidden),
                down_t: wide_t(down, hidden, ffn),
            }
        }
        (_, Precision::Fp16) => Weights::F16 {
            map: Arc::new(map),
            gu,
            down,
        },
        (_, p) => {
            return Err(StoreError(format!(
                "{} experts need the native layout",
                p.name()
            )));
        }
    };
    Ok(ExpertWeights {
        id: id.to_string(),
        hidden,
        ffn,
        precision,
        digest: d,
        path: path.to_path_buf(),
        file_len,
        weights,
        kernel: None,
        swiglu_limit: 0.0,
    })
}

/// The release digest of a file stored in blocks (`expert_format.digest`): `<format>|<activation>|`,
/// then each tensor in name order, `name|shape|` and its bytes.
fn digest_blocks(buf: &[u8], l: &blocks::Layout) -> String {
    let mut h = Sha256::new();
    h.update(format!("{}|{}|", l.format.dtype.name(), l.activation()).as_bytes());
    let mut ts = l.tensors();
    ts.sort_by_key(|t| t.name);
    for t in ts {
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        h.update(format!("{}|{}|", t.name, shape.join("x")).as_bytes());
        h.update(&buf[l.start + t.begin..l.start + t.end]);
    }
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// An expert stored in blocks: it runs at their format and no other. `in_place` (the model is over the
/// node's RAM budget): from the mapped file, except for what a GPU has room to hold (`Gpu::roomy`).
/// Rows bound for a GPU are read from the file as well.
fn open_blocks(
    id: &str,
    path: &Path,
    map: Mmap,
    precision: Precision,
    want_digest: Option<&str>,
    in_place: bool,
) -> Result<ExpertWeights, StoreError> {
    let l = blocks::Layout::of(&map).map_err(se)?;
    if precision.dtype() != l.format.dtype {
        return Err(StoreError(format!(
            "{id}: stored at {}, asked for {}",
            l.format.dtype.name(),
            precision.name()
        )));
    }
    let mut d = String::new();
    if let Some(w) = want_digest {
        d = digest_blocks(&map, &l);
        if w != d {
            return Err(StoreError(format!(
                "{id}: digest {d} does not match the release ({w})"
            )));
        }
    }
    let file_len = map.len() as u64;
    let gpu = brahma_kernels::device::default_gpu();
    let e = blocks::expert(Arc::new(map), &l, in_place || gpu.is_some()).map_err(se)?;
    let stays = in_place && gpu.is_some_and(|g| !g.roomy(e.nbytes()));
    Ok(ExpertWeights {
        id: id.to_string(),
        hidden: l.hidden,
        ffn: l.ffn,
        precision,
        digest: d,
        path: path.to_path_buf(),
        file_len,
        weights: if stays {
            Weights::Kernel(Arc::new(e))
        } else {
            Weights::on_gpu(e)
        },
        kernel: None,
        swiglu_limit: 0.0,
    })
}

/// A version 2 (ReLU²) expert, checked like version 1. FP32 (and the reference layout) widens and
/// transposes once for the scalar kernel; FP16 and BF16 run brahma-kernels over the file's rows;
/// a ggml format reads its kernel file (`kernel_path`) when that matches the file, else quantizes
/// up and down at host time. INT8 is not offered for ReLU² (Q8_0 is the 8-bit form).
#[allow(clippy::too_many_arguments)]
fn open_relu2(
    id: &str,
    path: &Path,
    map: Mmap,
    (hidden, ffn, start): (usize, usize, usize),
    precision: Precision,
    want_digest: Option<&str>,
    layout: Layout,
    kp: &Path,
) -> Result<ExpertWeights, StoreError> {
    let canon = canonical_header_relu2(hidden, ffn);
    if start != canon.len() || map[..start] != canon[..] {
        return Err(StoreError(
            "expert header is not the canonical brahma-expert v2 header".into(),
        ));
    }
    let m = 2 * hidden * ffn;
    let want = start + 2 * m + 4 * hidden + 4;
    if map.len() != want {
        return Err(StoreError(format!(
            "expert file is {} bytes, want {want}",
            map.len()
        )));
    }
    let (up, down) = ((start, start + m), (start + m, start + 2 * m));
    let norm = (start + 2 * m, start + 2 * m + 4 * hidden);
    let eps = (norm.1, norm.1 + 4);
    let d = digest_relu2(
        &map[down.0..down.1],
        &map[eps.0..eps.1],
        &map[norm.0..norm.1],
        &map[up.0..up.1],
        hidden,
        ffn,
    );
    if let Some(w) = want_digest {
        if w != d {
            return Err(StoreError(format!(
                "{id}: digest {d} does not match the release ({w})"
            )));
        }
    }
    let f32s = |r: (usize, usize)| -> Vec<f32> {
        map[r.0..r.1]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let wide_t = |r: (usize, usize), rows: usize, cols: usize| -> Vec<f32> {
        let src: &[f16] = bytemuck::cast_slice(&map[r.0..r.1]);
        let mut out = vec![0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[j * rows + i] = src[i * cols + j].to_f32();
            }
        }
        out
    };
    let eps_v = f32s(eps)[0];
    if !(eps_v > 0.0 && eps_v < 1.0) {
        return Err(StoreError(format!(
            "{id}: norm epsilon {eps_v} is not in (0, 1)"
        )));
    }
    let file_len = map.len() as u64;
    let (weights, precision) = match (layout, precision) {
        (Layout::Reference, _) | (_, Precision::Fp32) => (
            Weights::Relu2 {
                up_t: wide_t(up, ffn, hidden),
                down_t: wide_t(down, hidden, ffn),
                norm: f32s(norm),
                eps: eps_v,
            },
            Precision::Fp32,
        ),
        (Layout::Native, p) => {
            // INT8 for a ReLU² expert runs as ggml Q8_0 (the same 32-value int8 blocks, an f16
            // scale each): the expert kernels take row-major or ggml weights for ReLU². It keeps
            // reporting the precision it was asked for, so a set at int8 doesn't reload it.
            let k = if p == Precision::Int8 {
                Precision::Q8_0
            } else {
                p
            };
            let norm_v = f32s(norm);
            let kernel = if k.is_ggml() {
                read_kernel_file(
                    &if k == p {
                        kp.to_path_buf()
                    } else {
                        kernel_path(path, k)
                    },
                    k,
                    &d,
                    hidden,
                    ffn,
                    ffn,
                )
            } else {
                None
            };
            let (um, dm) = match kernel {
                Some(m) => m,
                None => {
                    let map = Arc::new(map);
                    let us = brahma_kernels::Store::<u16>::from_mmap(map.clone(), up.0, m / 2)
                        .map_err(se)?;
                    let ds =
                        brahma_kernels::Store::<u16>::from_mmap(map, down.0, m / 2).map_err(se)?;
                    (
                        brahma_kernels::Matrix::from_f16(us, ffn, hidden, k.dtype()).map_err(se)?,
                        brahma_kernels::Matrix::from_f16(ds, hidden, ffn, k.dtype()).map_err(se)?,
                    )
                }
            };
            let e = brahma_kernels::Expert::new_relu2(um, dm, norm_v, eps_v).map_err(se)?;
            (Weights::on_gpu(e), p)
        }
    };
    Ok(ExpertWeights {
        id: id.to_string(),
        hidden,
        ffn,
        precision,
        digest: d,
        path: path.to_path_buf(),
        file_len,
        weights,
        kernel: None,
        swiglu_limit: 0.0,
    })
}

/// Write a version 2 (ReLU²) expert file (tests and tools).
pub fn write_expert_relu2(
    path: &Path,
    hidden: usize,
    ffn: usize,
    up: &[f16],
    down: &[f16],
    norm: &[f32],
    eps: f32,
) -> std::io::Result<()> {
    assert_eq!(up.len(), ffn * hidden);
    assert_eq!(down.len(), hidden * ffn);
    assert_eq!(norm.len(), hidden);
    let mut buf = canonical_header_relu2(hidden, ffn);
    buf.extend_from_slice(bytemuck::cast_slice(up));
    buf.extend_from_slice(bytemuck::cast_slice(down));
    for v in norm {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&eps.to_le_bytes());
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)
}

/// Write an expert file (tests and tools; the node writes them in Python).
pub fn write_expert(
    path: &Path,
    hidden: usize,
    ffn: usize,
    gu: &[f16],
    down: &[f16],
) -> std::io::Result<()> {
    assert_eq!(gu.len(), 2 * ffn * hidden);
    assert_eq!(down.len(), hidden * ffn);
    let mut buf = canonical_header(hidden, ffn);
    buf.extend_from_slice(bytemuck::cast_slice(gu));
    buf.extend_from_slice(bytemuck::cast_slice(down));
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn inspect_gives_the_python_digest_of_either_version() {
        // vectors from brahma.weights.digest_bytes over the same weights (weights.expert_bytes)
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E2.safetensors");
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.25)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(-(i as f32))).collect();
        write_expert(&p, 4, 2, &gu, &down).unwrap();
        let buf = std::fs::read(&p).unwrap();
        assert_eq!(
            hex::encode(Sha256::digest(&buf)),
            "1801195b0d7a33eb816583c7ac09980d605d0ea4396a6c31f1974f8125a75b6d"
        );
        let want = "sha256:b35f6145515bc9f5a77444eaae82dde922bcbf30e9327cd90471540ea25ee1e0";
        assert_eq!(inspect(&buf).unwrap(), (4, 2, want.to_string()));
        assert_eq!(
            open_expert("L0.E2", &p, Precision::Fp16, None)
                .unwrap()
                .digest,
            want
        );
        let q = dir.path().join("L0.E1.safetensors");
        relu2_sample(&q);
        let buf2 = std::fs::read(&q).unwrap();
        assert_eq!(
            hex::encode(Sha256::digest(&buf2)),
            "b1db44aa4eaf1796722b6a65773f85da18dc7ec845eb1bf70f87da46a4badda8"
        );
        let want2 = "sha256:74aac0f55808b85d2372d938d161ee6da2ba785fcd5f9d07b9bf64d2bcee1d04";
        assert_eq!(inspect(&buf2).unwrap(), (4, 2, want2.to_string()));
        // a byte too many, a byte off in the header, not an expert at all
        let mut long = buf.clone();
        long.push(0);
        assert!(inspect(&long).is_err());
        let mut bad = buf.clone();
        bad[20] ^= 1;
        assert!(inspect(&bad).is_err());
        assert!(inspect(b"hello").is_err());
    }

    #[test]
    fn block_files_have_pythons_digest_and_run_only_as_stored() {
        // the digests brahma.weights.digest_bytes gives the same bytes; 32x32, block i of a matrix
        // is the scale 120 + i % 4, then the codes (37 i + 11 j + seed) % 256
        let rows = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    std::iter::once((120 + i % 4) as u8)
                        .chain((0..16).map(move |j| ((i * 37 + j * 11 + seed) % 256) as u8))
                })
                .collect()
        };
        let dir = tempfile::tempdir().unwrap();
        for (relu2, want) in [
            (
                true,
                "sha256:18b07d0fbf8b2103b6a324d6d78272716bff69e5eaca80c71605a12dfe21f2e2",
            ),
            (
                false,
                "sha256:6743d277503b8f0b33b38bbb9c10c919b4b2d4a5141e83a997cde610c85e3316",
            ),
        ] {
            let mut buf = blocks::header(&blocks::MXFP4, 32, 32, relu2);
            buf.extend(rows(if relu2 { 32 } else { 64 }, 1));
            buf.extend(rows(32, 2));
            if relu2 {
                buf.extend((0..32).flat_map(|i| (i as f32 * 0.125 + 1.0).to_le_bytes()));
                buf.extend(1e-6f32.to_le_bytes());
            }
            assert_eq!(inspect(&buf).unwrap(), (32, 32, want.to_string()));
            assert!(inspect(&buf[..buf.len() - 1]).is_err());
            let p = dir.path().join(format!("{relu2}.safetensors"));
            std::fs::write(&p, &buf).unwrap();
            let w = open_expert("L0.E0", &p, Precision::Mxfp4, Some(want)).unwrap();
            assert_eq!((w.hidden, w.ffn, w.precision), (32, 32, Precision::Mxfp4));
            // opened with no digest to match, the file is not hashed
            let w = open_expert("L0.E0", &p, Precision::Mxfp4, None).unwrap();
            assert!(w.digest.is_empty());
            assert!(open_expert("L0.E0", &p, Precision::Q4K, None).is_err());
            // the chat loop's own copy from disk, which asks for FP32, runs the stored blocks too
            let e = brahma_kernels::safetensors::read_expert(&p, brahma_kernels::Dtype::F32);
            assert_eq!(e.unwrap().dtype(), brahma_kernels::Dtype::Mxfp4);
            assert!(open_expert("L0.E0", &p, Precision::Mxfp4, Some("sha256:00")).is_err());
        }
        let v1 = dir.path().join("v1.safetensors");
        relu2_sample(&v1);
        assert!(open_expert("L0.E0", &v1, Precision::Mxfp4, None).is_err());
    }

    #[test]
    fn header_is_python_canonical() {
        // expert_format.header(4, 2), byte for byte (192 bytes: 8 + N is a multiple of 64)
        let h = canonical_header(4, 2);
        assert_eq!(h.len(), 192);
        assert_eq!(&h[..8], &184u64.to_le_bytes());
        let body = std::str::from_utf8(&h[8..]).unwrap();
        assert_eq!(
            body.trim_end(),
            r#"{"__metadata__":{"format":"brahma-expert","version":"1"},"down":{"data_offsets":[32,48],"dtype":"F16","shape":[4,2]},"gate_up":{"data_offsets":[0,32],"dtype":"F16","shape":[4,4]}}"#
        );
        assert_eq!(canonical_header(1024, 512).len(), 256);
    }

    #[test]
    fn open_checks_and_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.25)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(-(i as f32))).collect();
        write_expert(&p, 4, 2, &gu, &down).unwrap();
        let w = open_expert("L0.E1", &p, Precision::Fp32, None).unwrap();
        assert_eq!((w.hidden, w.ffn), (4, 2));
        assert!(open_expert("L0.E1", &p, Precision::Fp16, Some(&w.digest)).is_ok());
        assert!(open_expert("L0.E1", &p, Precision::Int8, Some(&w.digest)).is_err()); // INT8 needs 32-blocks
        assert!(open_expert_as("L0.E1", &p, Precision::Int8, None, Layout::Reference).is_err());
        assert!(open_expert("L0.E1", &p, Precision::Fp32, Some("sha256:00")).is_err());
        let mut bytes = std::fs::read(&p).unwrap();
        bytes.push(0);
        std::fs::write(&p, &bytes).unwrap();
        assert!(open_expert("L0.E1", &p, Precision::Fp32, None).is_err());
        assert!(check_expert_id("../etc/passwd").is_err());
        assert!(check_expert_id("L1.E2x").is_err());
        assert!(check_expert_id("L123456.E1").is_err());
        assert!(check_expert_id("L12.E345").is_ok());
        assert!(check_expert_id("qwen3-30b:L12.E345").is_ok());
        assert!(check_expert_id("Qwen:L1.E2").is_err());
        assert!(check_expert_id("-a:L1.E2").is_err());
        assert!(check_expert_id("a:b:L1.E2").is_err());
        assert!(check_expert_id(":L1.E2").is_err());
        assert!(check_expert_id(&format!("{}:L1.E2", "a".repeat(65))).is_err());
    }

    /// The values tests/test_expert_format.py and compute.rs use: up[i] = i/4 - 1,
    /// down[i] = 1/2 - i/8, norm [1, 1/2, 2, -1], eps 1e-5, at H=4, F=2.
    pub(crate) fn relu2_sample(p: &Path) {
        let up: Vec<f16> = (0..8)
            .map(|i| f16::from_f32(i as f32 * 0.25 - 1.0))
            .collect();
        let down: Vec<f16> = (0..8)
            .map(|i| f16::from_f32(0.5 - i as f32 * 0.125))
            .collect();
        write_expert_relu2(p, 4, 2, &up, &down, &[1.0, 0.5, 2.0, -1.0], 1e-5).unwrap();
    }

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
        use crate::compute::{LayerCompute, Native, Reference};
        let mut out = vec![0f32; x.len()];
        let rows = x.len() / w.hidden;
        match &w.weights {
            Weights::Relu2 { .. } => Reference.swiglu(w, x, rows, &mut out).unwrap(),
            _ => Native.swiglu(w, x, rows, &mut out).unwrap(),
        }
        out
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    /// Write a brahma-kernel-v1 file (as kernels.quantize_model does) from two ggml matrices.
    fn write_kernel(
        p: &Path,
        fmt: &str,
        ffn: usize,
        digest: &str,
        gu: &brahma_kernels::Matrix,
        d: &brahma_kernels::Matrix,
    ) {
        let (g, dd) = (gu.ggml_bytes().unwrap(), d.ggml_bytes().unwrap());
        let head = serde_json::json!({
            "__metadata__": {"format": "brahma-kernel-v1", "dtype": fmt, "ffn": ffn.to_string(),
                             "src_digest": digest, "src_size": "0"},
            "gu": {"dtype": "U8", "shape": [gu.n, g.len() / gu.n], "data_offsets": [0, g.len()]},
            "d": {"dtype": "U8", "shape": [d.n, dd.len() / d.n],
                  "data_offsets": [g.len(), g.len() + dd.len()]},
        });
        let h = serde_json::to_vec(&head).unwrap();
        let mut buf = (h.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(&h);
        buf.extend_from_slice(&g);
        buf.extend_from_slice(&dd);
        std::fs::write(p, buf).unwrap();
    }

    #[test]
    fn relu2_serves_16_8_and_4_bit_close_to_fp32() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        relu2_big(&p, 7);
        let x: Vec<f32> = (0..3 * 256)
            .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
            .collect();
        let fp32 = open_expert("L0.E1", &p, Precision::Fp32, None).unwrap();
        let want = run(&fp32, &x);
        for (prec, tol) in [
            (Precision::Fp16, 1e-3),
            (Precision::Bf16, 2e-2),
            (Precision::Q8_0, 3e-2),
            (Precision::Q4K, 0.2),
        ] {
            let w = open_expert("L0.E1", &p, prec, Some(&fp32.digest)).unwrap();
            assert_eq!(w.precision, prec);
            assert!(matches!(w.weights, Weights::Kernel(_)));
            let e = rel_err(&run(&w, &x), &want);
            assert!(
                e < tol,
                "{}: relative error {e} (tolerance {tol})",
                prec.name()
            );
            assert_ne!(e, 0.0, "{} matched FP32 bit for bit", prec.name());
        }
        // int8 runs as Q8_0, gives Q8_0's answer bit for bit, and keeps reporting int8
        let i8w = open_expert("L0.E1", &p, Precision::Int8, None).unwrap();
        let q8 = open_expert("L0.E1", &p, Precision::Q8_0, None).unwrap();
        assert_eq!(i8w.precision, Precision::Int8);
        assert_eq!(run(&i8w, &x), run(&q8, &x));
    }

    #[test]
    fn relu2_reads_a_matching_kernel_file_and_ignores_a_stale_one() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        let other = dir.path().join("other.safetensors");
        relu2_big(&p, 7);
        relu2_big(&other, 99);
        let x: Vec<f32> = (0..256)
            .map(|i| ((i * 13 % 29) as f32 / 14.0) - 1.0)
            .collect();
        let quantized = open_expert("L0.E1", &p, Precision::Q4K, None).unwrap();
        let fresh = run(&quantized, &x);
        // a kernel file holding the other expert's blocks, bound to this file's digest: read as is
        let o = open_expert("L0.E2", &other, Precision::Q4K, None).unwrap();
        let Weights::Kernel(oe) = &o.weights else {
            panic!()
        };
        let kp = kernel_path(&p, Precision::Q4K);
        assert!(kp.ends_with("L0.E1.q4_k.kernel"));
        write_kernel(&kp, "q4_k", 256, &quantized.digest, &oe.gu, &oe.down);
        let from_file = open_expert("L0.E1", &p, Precision::Q4K, None).unwrap();
        assert_ne!(run(&from_file, &x), fresh);
        // the same file bound to another digest (stale), or another format: quantized afresh
        write_kernel(&kp, "q4_k", 256, "sha256:00", &oe.gu, &oe.down);
        assert_eq!(
            run(&open_expert("L0.E1", &p, Precision::Q4K, None).unwrap(), &x),
            fresh
        );
        write_kernel(&kp, "q8_0", 256, &quantized.digest, &oe.gu, &oe.down);
        assert_eq!(
            run(&open_expert("L0.E1", &p, Precision::Q4K, None).unwrap(), &x),
            fresh
        );
    }

    #[test]
    fn relu2_header_is_python_canonical() {
        // expert_format.header_relu2(4, 2), byte for byte
        let h = canonical_header_relu2(4, 2);
        assert_eq!(h.len(), 384);
        assert_eq!(&h[..8], &376u64.to_le_bytes());
        let body = std::str::from_utf8(&h[8..]).unwrap();
        assert_eq!(
            body.trim_end(),
            r#"{"__metadata__":{"activation":"relu2-norm","format":"brahma-expert","version":"2"},"down":{"data_offsets":[16,32],"dtype":"F16","shape":[4,2]},"eps":{"data_offsets":[48,52],"dtype":"F32","shape":[1]},"norm":{"data_offsets":[32,48],"dtype":"F32","shape":[4]},"up":{"data_offsets":[0,16],"dtype":"F16","shape":[2,4]}}"#
        );
    }

    #[test]
    fn relu2_opens_with_the_python_digest_and_refuses_bad_files() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        relu2_sample(&p);
        // expert_format.digest of the same file
        let want = "sha256:74aac0f55808b85d2372d938d161ee6da2ba785fcd5f9d07b9bf64d2bcee1d04";
        let w = open_expert("L0.E1", &p, Precision::Fp32, Some(want)).unwrap();
        assert_eq!((w.hidden, w.ffn, w.precision), (4, 2, Precision::Fp32));
        assert_eq!(w.digest, want);
        assert_eq!(w.file_len, 436);
        assert!(matches!(w.weights, Weights::Relu2 { .. }));
        assert!(open_expert("L0.E1", &p, Precision::Fp32, Some("sha256:00")).is_err());
        let good = std::fs::read(&p).unwrap();
        // a flipped weight byte, a trailing byte, an epsilon out of range, an unknown version
        let mut bad = good.clone();
        bad[384] ^= 1;
        std::fs::write(&p, &bad).unwrap();
        assert!(open_expert("L0.E1", &p, Precision::Fp32, Some(want)).is_err());
        let mut bad = good.clone();
        bad.push(0);
        std::fs::write(&p, &bad).unwrap();
        assert!(open_expert("L0.E1", &p, Precision::Fp32, None).is_err());
        let mut bad = good.clone();
        bad[432..].copy_from_slice(&1.5f32.to_le_bytes());
        std::fs::write(&p, &bad).unwrap();
        assert!(open_expert("L0.E1", &p, Precision::Fp32, None).is_err());
        let s =
            String::from_utf8_lossy(&good[..384]).replace(r#""version":"2""#, r#""version":"9""#);
        let mut bad = s.into_bytes();
        bad.extend_from_slice(&good[384..]);
        std::fs::write(&p, &bad).unwrap();
        assert!(open_expert("L0.E1", &p, Precision::Fp32, None).is_err());
    }

    #[test]
    fn plan_prefetch_preserves_order_and_skips_overbudget_entries() {
        let cands = [
            ("L1.E1", 100u64),
            ("L1.E2", 200u64),
            ("L1.E3", 300u64),
            ("L1.E4", 50u64),
            ("L1.E5", 400u64),
        ];
        // Exact budget fits first three
        let (ids, total) = plan_prefetch(&cands, 600);
        assert_eq!(ids, vec!["L1.E1", "L1.E2", "L1.E3"]);
        assert_eq!(total, 600);
        // Budget skips L1.E3 but fits L1.E4
        let (ids, total) = plan_prefetch(&cands, 400);
        assert_eq!(ids, vec!["L1.E1", "L1.E2", "L1.E4"]);
        assert_eq!(total, 350);
        // Zero-byte entries are accepted
        let cands = [("L1.E1", 0u64), ("L1.E2", 100u64)];
        let (ids, total) = plan_prefetch(&cands, 100);
        assert_eq!(ids, vec!["L1.E1", "L1.E2"]);
        assert_eq!(total, 100);
        // Empty candidate list
        let cands: [(&str, u64); 0] = [];
        let (ids, total) = plan_prefetch(&cands, 1000);
        assert_eq!(ids, Vec::<&str>::new());
        assert_eq!(total, 0);
        // Budget zero accepts only zero-byte entries
        let cands = [("L1.E1", 0u64), ("L1.E2", 100u64)];
        let (ids, total) = plan_prefetch(&cands, 0);
        assert_eq!(ids, vec!["L1.E1"]);
        assert_eq!(total, 0);
        // Overflow-safe: an entry larger than any budget is skipped and the next one still fits
        let cands = [("L1.E1", u64::MAX), ("L1.E2", 100u64)];
        let (ids, total) = plan_prefetch(&cands, 200);
        assert_eq!(ids, vec!["L1.E2"]);
        assert_eq!(total, 100);
    }

    #[test]
    fn readahead_maps_and_advises() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.25)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(-(i as f32))).collect();
        write_expert(&p, 4, 2, &gu, &down).unwrap();
        let len = readahead(&p).unwrap();
        assert_eq!(len, std::fs::metadata(&p).unwrap().len()); // the header and 48 bytes of weights
        assert_eq!(len, 240);
        // Empty file returns 0
        let empty = dir.path().join("empty.safetensors");
        std::fs::write(&empty, []).unwrap();
        assert_eq!(readahead(&empty).unwrap(), 0);
        // Missing file returns error
        let missing = dir.path().join("missing.safetensors");
        assert!(readahead(&missing).is_err());
    }
}
