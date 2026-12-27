// SPDX-License-Identifier: AGPL-3.0-only
//! A converted model folder opened in Rust alone: arch.json, dense.safetensors (brahma-dense-v1),
//! experts/L{l}.E{e}.safetensors, and the files some families add beside them: the n-gram tables
//! of qwen4_exp (ngram.safetensors), DeepSeek-V4.1's engram tables (engram.safetensors), a
//! vision tower (vision.safetensors) and Qwen4's multi-token prediction head (mtp.safetensors).
//!
//! The dense weights are handed to a `Builder` one layer at a time, as `brahma/rustforward.py`
//! did, so only one layer is ever held in FP32; the n-gram and engram tables stay memory-mapped.
//! Routed experts stay on disk (`disk::DiskExperts`).

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brahma_kernels::device::Gpu;
use brahma_kernels::{Dtype, Expert, Matrix, Store};
use serde_json::Value;

use crate::dsv4::{EngramHash, EngramSpec};
use crate::model::{Builder, Ffn, Model};
use crate::{err, mtp, Config, Result};

pub const DENSE_FILE: &str = "dense.safetensors";
/// qwen4_exp's n-gram tables (brahma/qwen4exp.py NGRAM_FILE)
pub const NGRAM_FILE: &str = "ngram.safetensors";
/// DeepSeek-V4.1's engram tables (brahma/dsv4.py ENGRAM_FILE)
pub const ENGRAM_FILE: &str = "engram.safetensors";
/// the vision tower (brahma/qwen4exp.py VISION_FILE)
pub const VISION_FILE: &str = "vision.safetensors";
const DENSE_FORMAT: &str = "brahma-dense-v1";
const MAX_HEADER: u64 = 16 << 20;

/// A converted model folder.
pub struct Folder {
    pub dir: PathBuf,
    pub cfg: Config,
    /// arch.json as written (for fields the engine's Config doesn't keep)
    pub arch: Value,
    pub norm_shift: f32,
    /// load the multi-token prediction head when the folder has one
    pub mtp: bool,
}

impl Folder {
    pub fn open(dir: &Path) -> Result<Folder> {
        let text = std::fs::read_to_string(dir.join("arch.json"))
            .map_err(|e| err(format!("{}: arch.json: {e}", dir.display())))?;
        let arch: Value =
            serde_json::from_str(&text).map_err(|e| err(format!("arch.json: {e}")))?;
        let cfg = Config::from_json(&text)?;
        let norm_shift = arch
            .get("norm_shift")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        Ok(Folder {
            dir: dir.to_path_buf(),
            cfg,
            arch,
            norm_shift,
            mtp: true,
        })
    }

    /// The dense layers at `dtype` on the CPU kernels: `model_on(dtype, None)`.
    pub fn model(&self, dtype: Dtype) -> Result<Model> {
        self.model_on(dtype, None)
    }

    /// The model at `dtype`, its dense matrices on `gpu` (None: the CPU kernels), built layer by
    /// layer from the memory-mapped dense file, with the family's extra files: n-gram tables
    /// (mapped), engram tables (mapped) and hashing, the vision tower.
    pub fn model_on(&self, dtype: Dtype, gpu: Option<Gpu>) -> Result<Model> {
        let dense = Dense::open(&self.dir.join(DENSE_FILE))?;
        let root = dense
            .tree
            .get("d")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("root"))?;
        let mut b = Builder::default();
        b.set_gpu(gpu);
        if self
            .cfg
            .qwen4
            .as_ref()
            .is_some_and(|q| !q.ple_layers.is_empty())
        {
            for (l, t) in crate::qwen4::map_tables(&self.dir.join(NGRAM_FILE))? {
                b.put_table(l, t);
            }
        }
        if self.cfg.vision.is_some() {
            self.put_vision(&mut b)?;
        }
        if let Some(e) = root.get("engram").filter(|v| !is_none(v)) {
            let spec = self.engram_spec(&dense, e)?;
            let tables = crate::dsv4::map_engram(&self.dir.join(ENGRAM_FILE))?;
            b.put_engram(spec, tables);
        }
        let layers = root
            .get("layers")
            .and_then(|n| n.get("l"))
            .and_then(Value::as_array)
            .ok_or_else(|| bad("layers"))?;
        if layers.len() != self.cfg.layers {
            return Err(err(format!(
                "dense file has {} layers, arch.json {}",
                layers.len(),
                self.cfg.layers
            )));
        }
        for (l, node) in layers.iter().enumerate() {
            let p = node
                .get("d")
                .and_then(Value::as_object)
                .ok_or_else(|| bad("layer"))?;
            for (k, v) in p {
                if let Some(t) = tensor_ref(v) {
                    dense.put(&mut b, &format!("L{l}.{k}"), t)?;
                } else if let Some(sub) = v.get("d").and_then(Value::as_object) {
                    for (kk, vv) in sub {
                        if let (true, Some(t)) = (kk != "eps", tensor_ref(vv)) {
                            dense.put(&mut b, &format!("L{l}.{k}.{kk}"), t)?;
                        }
                    }
                }
            }
            b.build_layer(&self.cfg, dtype, self.norm_shift)?;
        }
        let scale = |k: &str| {
            root.get(k)
                .and_then(|n| n.get("v"))
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32
        };
        b.put("rope_scale", vec![scale("rope_scale")], vec![1])?;
        for k in ["embed", "norm", "lm_head", "inv_freq"] {
            if let Some(t) = root.get(k).and_then(tensor_ref) {
                dense.put(&mut b, k, t)?;
            }
        }
        if self.cfg.dsv4.is_some() {
            // DeepSeek-V4: the main and the compressed RoPE, and the head that folds the residual
            // streams (V4.1 has none)
            let need = |k: &str| root.get(k).and_then(tensor_ref).ok_or_else(|| bad(k));
            dense.put(&mut b, "inv_freq", need("inv_freq_main")?)?;
            b.put("rope_scale", vec![scale("rope_scale_main")], vec![1])?;
            dense.put(&mut b, "inv_freq_compress", need("inv_freq_compress")?)?;
            b.put(
                "rope_scale_compress",
                vec![scale("rope_scale_compress")],
                vec![1],
            )?;
            if let Some(h) = root
                .get("hc_head")
                .and_then(|n| n.get("d"))
                .and_then(Value::as_object)
            {
                for (k, v) in h {
                    if let Some(t) = tensor_ref(v) {
                        dense.put(&mut b, &format!("hc_head.{k}"), t)?;
                    }
                }
            }
        }
        if let Some(m) = root
            .get("mixer")
            .and_then(|n| n.get("d"))
            .and_then(Value::as_object)
        {
            for (k, v) in m {
                if let Some(t) = tensor_ref(v) {
                    dense.put(&mut b, &format!("mixer.{k}"), t)?;
                }
            }
        }
        drop(dense);
        let mut model = b.build(self.cfg.clone(), dtype, self.norm_shift)?;
        self.put_mtp(&mut model)?;
        Ok(model)
    }

    /// The multi-token prediction head, when the folder has one (mtp.rs). Its matrices are built at
    /// the model's precision, its experts run as they are stored: FP16, or in ggml blocks.
    fn put_mtp(&self, model: &mut Model) -> Result<()> {
        let path = self.dir.join(mtp::FILE);
        if !self.mtp || !path.exists() {
            return Ok(());
        }
        let t = Tensors::open(&path)?;
        let file = |what: String| err(format!("{}: {what}", mtp::FILE));
        if t.meta.get("format").and_then(Value::as_str) != Some(mtp::FORMAT) {
            return Err(file(format!("not a {} file", mtp::FORMAT)));
        }
        let mut b = Builder::default();
        b.set_gpu(model.gpu.clone());
        for name in t.index.keys().filter(|k| !k.starts_with("experts.")) {
            let (v, shape) = t.f32s(name)?;
            b.put(name, v, shape)?;
        }
        let (head, fallbacks) = b
            .mtp_head(&self.cfg, model.dtype, self.norm_shift)
            .map_err(|e| file(e.0))?;
        model
            .fallbacks
            .extend(fallbacks.into_iter().map(|f| format!("mtp {f}")));
        let Ffn::Moe(moe) = &head.layer.ffn else {
            return Err(file("no routed experts".into()));
        };
        let experts = t.experts(self.cfg.experts, self.cfg.hidden)?;
        *moe.experts.write().unwrap_or_else(|p| p.into_inner()) =
            experts.into_iter().map(|e| Some(Arc::new(e))).collect();
        model.mtp = Some(Box::new(head));
        Ok(())
    }

    /// The vision tower's tensors from vision.safetensors, as "vision.<name>".
    fn put_vision(&self, b: &mut Builder) -> Result<()> {
        let path = self.dir.join(VISION_FILE);
        if !path.exists() {
            return Err(err(format!(
                "{}: the arch has a vision tower but {VISION_FILE} is missing",
                self.dir.display()
            )));
        }
        let t = Tensors::open(&path)?;
        let mut names: Vec<&String> = t.index.keys().collect();
        names.sort();
        for name in names {
            let (v, shape) = t.f32s(name)?;
            b.put(&format!("vision.{name}"), v, shape)?;
        }
        Ok(())
    }

    /// DeepSeek-V4.1's engram hashing from the dense tree's "engram" node (dsv4.py
    /// engram_hash_params), its layers in arch.json's order.
    fn engram_spec(&self, dense: &Dense, e: &Value) -> Result<EngramSpec> {
        let e = e.get("d").ok_or_else(|| bad("engram"))?;
        let layers: Vec<usize> = self
            .arch
            .get("dsv4")
            .and_then(|v| v.get("engram"))
            .and_then(|v| v.get("layers"))
            .and_then(Value::as_array)
            .ok_or_else(|| err("arch.json: an engram without dsv4.engram.layers"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| bad("engram layers"))
            })
            .collect::<Result<_>>()?;
        let token_map = e
            .get("token_map")
            .and_then(tensor_ref)
            .ok_or_else(|| bad("engram token_map"))?;
        let token_map = dense
            .t
            .ints(token_map)?
            .into_iter()
            .map(|x| u32::try_from(x).map_err(|_| bad("engram token_map")))
            .collect::<Result<_>>()?;
        let pad = e
            .get("pad")
            .and_then(|n| n.get("v"))
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("engram pad"))? as u32;
        let per_layer = |k: &str| -> Result<Vec<Vec<i64>>> {
            let list = e
                .get(k)
                .and_then(|n| n.get("l"))
                .and_then(Value::as_array)
                .ok_or_else(|| bad(k))?;
            list.iter()
                .map(|n| {
                    let mut out = Vec::new();
                    flat_ints(n, &mut out, 0).ok_or_else(|| bad(k))?;
                    Ok(out)
                })
                .collect()
        };
        let (mult, primes, offsets) = (
            per_layer("mult")?,
            per_layer("primes")?,
            per_layer("offsets")?,
        );
        if [mult.len(), primes.len(), offsets.len()] != [layers.len(); 3] {
            return Err(bad("engram layers"));
        }
        let mut spec = EngramSpec {
            token_map,
            pad,
            layers: HashMap::new(),
        };
        for (i, l) in layers.into_iter().enumerate() {
            spec.layers.insert(
                l,
                EngramHash {
                    mult: mult[i].clone(),
                    primes: primes[i].clone(),
                    offsets: offsets[i].clone(),
                },
            );
        }
        Ok(spec)
    }

    /// arch.json's "vision" settings (marker token ids the engine's Config doesn't keep:
    /// vision_start, vision_end), None for a model without a vision tower.
    pub fn vision(&self) -> Option<&Value> {
        self.cfg.vision.as_ref().and(self.arch.get("vision"))
    }

    /// Layers with routed experts.
    pub fn moe_layers(&self) -> Vec<usize> {
        match self.arch.get("moe_layers").and_then(Value::as_array) {
            Some(a) => a
                .iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect(),
            None => (0..self.cfg.layers).collect(),
        }
    }

    pub fn expert_path(&self, l: usize, e: usize) -> PathBuf {
        self.dir
            .join("experts")
            .join(format!("L{l}.E{e}.safetensors"))
    }
}

fn bad(what: &str) -> crate::Error {
    err(format!("{DENSE_FILE}: malformed tree ({what})"))
}

fn tensor_ref(v: &Value) -> Option<&str> {
    v.get("t").and_then(Value::as_str)
}

/// A tree node that holds nothing: absent, or the value None.
fn is_none(v: &Value) -> bool {
    v.get("v").is_some_and(Value::is_null)
}

/// The integers of a tree node of values and lists of them, in order.
fn flat_ints(n: &Value, out: &mut Vec<i64>, depth: usize) -> Option<()> {
    if depth > 8 {
        return None;
    }
    if let Some(x) = n.get("v") {
        out.push(x.as_i64()?);
        return Some(());
    }
    for c in n.get("l")?.as_array()? {
        flat_ints(c, out, depth + 1)?;
    }
    Some(())
}

/// A safetensors file, memory-mapped: its tensors by name (dtype, shape, byte range) and its
/// metadata.
pub(crate) struct Tensors {
    path: PathBuf,
    map: memmap2::Mmap,
    start: usize,
    index: HashMap<String, (String, Vec<usize>, usize, usize)>,
    meta: Value,
}

impl Tensors {
    pub(crate) fn open(path: &Path) -> Result<Tensors> {
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let bad = |what: &str| err(format!("{name}: malformed header ({what})"));
        let io = |e: std::io::Error| err(format!("{}: {e}", path.display()));
        let mut f = File::open(path).map_err(io)?;
        let len = f.metadata().map_err(io)?.len();
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(io)?;
        let hlen = u64::from_le_bytes(n);
        if hlen > MAX_HEADER || 8 + hlen > len {
            return Err(err(format!("{name}: header of {hlen} bytes")));
        }
        // Safety: a read-only private map of a file nothing writes while a model loads.
        let map = unsafe { memmap2::Mmap::map(&f) }.map_err(io)?;
        let start = 8 + hlen as usize;
        let head: Value = serde_json::from_slice(&map[8..start])
            .map_err(|e| err(format!("{name} header: {e}")))?;
        let head = head.as_object().ok_or_else(|| bad("header"))?;
        let meta = head.get("__metadata__").cloned().unwrap_or(Value::Null);
        let data = map.len() - start;
        let mut index = HashMap::new();
        for (k, e) in head.iter().filter(|(k, _)| *k != "__metadata__") {
            let dt = e
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("dtype"))?;
            let shape: Vec<usize> = e
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("shape"))?
                .iter()
                .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("shape")))
                .collect::<Result<_>>()?;
            let off = e
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("offsets"))?;
            let (a, z) = match (
                off.first().and_then(Value::as_u64),
                off.get(1).and_then(Value::as_u64),
            ) {
                (Some(a), Some(z)) if a <= z && z as usize <= data => (a as usize, z as usize),
                _ => return Err(bad("offsets")),
            };
            index.insert(k.clone(), (dt.to_string(), shape, a, z));
        }
        Ok(Tensors {
            path: path.to_path_buf(),
            map,
            start,
            index,
            meta,
        })
    }

    fn raw(&self, key: &str) -> Result<(&str, &[usize], &[u8])> {
        let (dt, shape, a, z) = self.index.get(key).ok_or_else(|| {
            err(format!(
                "{}: no tensor {key}",
                self.path.file_name().unwrap_or_default().to_string_lossy()
            ))
        })?;
        Ok((dt, shape, &self.map[self.start + a..self.start + z]))
    }

    fn wrong(&self, key: &str, dt: &str, len: usize, shape: &[usize]) -> crate::Error {
        err(format!(
            "{}: {key} is {dt} of {len} bytes for shape {shape:?}",
            self.path.file_name().unwrap_or_default().to_string_lossy()
        ))
    }

    /// Tensor `key` as FP32 (as torch's .float() gives any floating tensor), and its shape.
    pub(crate) fn f32s(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (dt, shape, raw) = self.raw(key)?;
        let n: usize = shape.iter().product();
        let v: Vec<f32> = match dt {
            "F32" if raw.len() == 4 * n => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" if raw.len() == 2 * n => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "BF16" if raw.len() == 2 * n => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            // integer tables (DeepSeek-V4's hash routing, tid2eid) go to the builder as the
            // in-memory path hands them over: as FP32 values, exact for any expert id
            "I32" | "I64" => self.ints(key)?.into_iter().map(|x| x as f32).collect(),
            _ => return Err(self.wrong(key, dt, raw.len(), shape)),
        };
        Ok((v, shape.to_vec()))
    }

    /// The `count` SwiGLU experts of "experts.gate_up" [count][2F][H] and "experts.down" [count][H][F]:
    /// FP16, or U8 with each row in the blocks "expert_dtype" names.
    fn experts(&self, count: usize, h: usize) -> Result<Vec<Expert>> {
        let (gu, down) = (self.raw("experts.gate_up")?, self.raw("experts.down")?);
        let blocks = match self.meta.get("expert_dtype").and_then(Value::as_str) {
            Some("fp16") => None,
            Some("q8_0") => Some(&brahma_kernels::blocks::Q8_0),
            Some("q4_k") => Some(&brahma_kernels::blocks::Q4_K),
            x => return Err(err(format!("experts stored as {x:?}"))),
        };
        let kind = if blocks.is_some() { "U8" } else { "F16" };
        // bytes of a row of k weights
        let row = |k: usize| match blocks {
            None => 2 * k,
            Some(b) if k % b.weights == 0 => k / b.weights * b.bytes,
            Some(_) => 0,
        };
        let f = gu.1.get(1).map_or(0, |f2| f2 / 2);
        let wide = |k: usize| if blocks.is_some() { row(k) } else { k };
        for (name, (dt, shape, raw), want, bytes) in [
            (
                "experts.gate_up",
                gu,
                [count, 2 * f, wide(h)],
                2 * f * row(h),
            ),
            ("experts.down", down, [count, h, wide(f)], h * row(f)),
        ] {
            if dt != kind || shape != want || bytes == 0 || raw.len() != count * bytes {
                return Err(self.wrong(name, dt, raw.len(), shape));
            }
        }
        let matrix = |raw: &[u8], n: usize, k: usize| match blocks {
            Some(b) => Matrix::ggml_from_bytes(Store::from_vec(raw.to_vec()), n, k, b.dtype),
            None => {
                let half = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
                let w = raw.chunks_exact(2).map(half).collect();
                Matrix::from_f16(Store::from_vec(w), n, k, Dtype::F16)
            }
        };
        let pairs = (gu.2.chunks_exact(2 * f * row(h))).zip(down.2.chunks_exact(h * row(f)));
        pairs
            .map(|(g, d)| Expert::new(matrix(g, 2 * f, h)?, matrix(d, h, f)?))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| err(e.to_string()))
    }

    /// Integer tensor `key`'s values.
    fn ints(&self, key: &str) -> Result<Vec<i64>> {
        let (dt, shape, raw) = self.raw(key)?;
        let n: usize = shape.iter().product();
        Ok(match dt {
            "I32" if raw.len() == 4 * n => raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                .collect(),
            "I64" if raw.len() == 8 * n => raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            _ => return Err(self.wrong(key, dt, raw.len(), shape)),
        })
    }
}

/// dense.safetensors: its tensors and the brahma tree that names them.
struct Dense {
    t: Tensors,
    tree: Value,
}

impl Dense {
    fn open(path: &Path) -> Result<Dense> {
        let t = Tensors::open(path)?;
        if t.meta.get("format").and_then(Value::as_str) != Some(DENSE_FORMAT) {
            return Err(err(format!("{DENSE_FILE}: not a brahma dense file")));
        }
        let tree: Value = t
            .meta
            .get("brahma.tree")
            .and_then(Value::as_str)
            .and_then(|s| serde_json::from_str(s).ok())
            .ok_or_else(|| bad("brahma.tree"))?;
        Ok(Dense { t, tree })
    }

    /// Tensor `key` as FP32, handed to the builder as `name`.
    fn put(&self, b: &mut Builder, name: &str, key: &str) -> Result<()> {
        let (v, shape) = self
            .t
            .f32s(key)
            .map_err(|e| err(format!("{DENSE_FILE}: tree names {key}: {e}")))?;
        b.put(name, v, shape)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => s | 0x7f80_0000,
        (31, _) => s | 0x7fc0_0000 | (m << 13),
        _ => s | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    #[test]
    fn halves_convert() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0x0000, 0.0),
            (0x3555, 0.333_251_95),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
