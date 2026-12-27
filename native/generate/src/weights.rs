// SPDX-License-Identifier: AGPL-3.0-only
//! Reading safetensors files and putting a model's weights in the device's memory, converted to the
//! type each one runs in. Nothing is executed from a file: a header of names, types and shapes, and
//! the numbers.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use brahma_ggml_sys::backend::Device;
use brahma_ggml_sys::graph::{f32_bytes, Tensors};
use brahma_ggml_sys::{
    ggml_type, quantize, row_bytes, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K,
    GGML_TYPE_Q8_0,
};
use memmap2::Mmap;
use serde_json::{json, Value};

use crate::{err, Result};

/// One tensor of a file: its shape is PyTorch's, slowest axis first.
#[derive(Clone, Debug)]
pub struct Entry {
    pub ty: ggml_type,
    pub shape: Vec<usize>,
    file: usize,
    start: usize,
    end: usize,
}

/// The tensors of one or more safetensors files.
pub struct Files {
    maps: Vec<Mmap>,
    pub entries: BTreeMap<String, Entry>,
}

const TYPES: [(&str, ggml_type); 5] = [
    ("F32", GGML_TYPE_F32),
    ("F16", GGML_TYPE_F16),
    ("BF16", GGML_TYPE_BF16),
    // Brahma's own names, in the files it writes after quantizing a download
    ("GGML_Q4_K", GGML_TYPE_Q4_K),
    ("GGML_Q8_0", GGML_TYPE_Q8_0),
];

impl Files {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Files> {
        let mut out = Files {
            maps: Vec::new(),
            entries: BTreeMap::new(),
        };
        for p in paths {
            out.add(p.as_ref())
                .map_err(|e| err(format!("{}: {e}", p.as_ref().display())))?;
        }
        Ok(out)
    }

    /// Every .safetensors file of a folder (a model split in shards).
    pub fn open_dir(dir: &Path) -> Result<Files> {
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| err(format!("{}: {e}", dir.display())))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        v.sort();
        if v.is_empty() {
            return Err(err(format!("{}: no safetensors files", dir.display())));
        }
        Files::open(&v)
    }

    fn add(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path)?;
        // SAFETY: the model folder is Brahma's own and its files are never changed in place.
        let map = unsafe { Mmap::map(&f)? };
        let n = map
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
            .filter(|n| *n < 100 << 20 && 8 + n <= map.len())
            .ok_or_else(|| err("not a safetensors file"))?;
        let h: Value = serde_json::from_slice(&map[8..8 + n]).map_err(|e| err(e.to_string()))?;
        let h = h.as_object().ok_or_else(|| err("bad header"))?;
        for (name, v) in h {
            if name == "__metadata__" {
                continue;
            }
            let bad = || err(format!("{name}: bad entry"));
            let dtype = v["dtype"].as_str().ok_or_else(bad)?;
            let Some(&(_, ty)) = TYPES.iter().find(|t| t.0 == dtype) else {
                continue; // integer buffers (position ids) are not weights
            };
            let nums = |v: &Value| -> Option<Vec<usize>> {
                v.as_array()?
                    .iter()
                    .map(|x| x.as_u64().map(|x| x as usize))
                    .collect()
            };
            let shape = nums(&v["shape"]).ok_or_else(bad)?;
            let off = nums(&v["data_offsets"])
                .filter(|o| o.len() == 2)
                .ok_or_else(bad)?;
            let (start, end) = (8 + n + off[0], 8 + n + off[1]);
            let cols = shape.last().copied().unwrap_or(1);
            let rows: usize = shape.iter().product::<usize>() / cols.max(1);
            if start > end || end > map.len() || end - start != rows * row_bytes(ty, cols) {
                return Err(bad());
            }
            let e = Entry {
                ty,
                shape,
                file: self.maps.len(),
                start,
                end,
            };
            self.entries.insert(name.clone(), e);
        }
        self.maps.push(map);
        Ok(())
    }

    /// These and another model part's, which has no name in common with them.
    pub fn with(mut self, more: Files) -> Files {
        let n = self.maps.len();
        self.maps.extend(more.maps);
        self.entries
            .extend(more.entries.into_iter().map(|(name, mut e)| {
                e.file += n;
                (name, e)
            }));
        self
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| err(format!("the model has no weight {name}")))
    }

    pub fn bytes(&self, e: &Entry) -> &[u8] {
        &self.maps[e.file][e.start..e.end]
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        Ok(widen(e.ty, self.bytes(e)))
    }
}

/// FP32, FP16 or BF16 bytes as FP32 values.
pub fn widen(ty: ggml_type, b: &[u8]) -> Vec<f32> {
    match ty {
        GGML_TYPE_F32 => b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        GGML_TYPE_BF16 => b
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        GGML_TYPE_F16 => {
            let h: Vec<u16> = b
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut out = vec![0f32; h.len()];
            brahma_ggml_sys::widen_f16(&h, &mut out);
            out
        }
        t => panic!("widen: type {t}"),
    }
}

/// What to do with one weight on its way to the device.
pub struct Put<'a> {
    /// the name the model's code asks for
    pub name: String,
    pub ty: ggml_type,
    /// another shape for the same numbers, slowest axis first (after `edit`)
    pub shape: Option<Vec<usize>>,
    pub edit: Option<Edit<'a>>,
}

/// Changes a weight's FP32 values before they are converted (a LoRA fused in, axes swapped).
pub type Edit<'a> = Box<dyn Fn(&mut Vec<f32>) -> Result<()> + Send + Sync + 'a>;

impl<'a> Put<'a> {
    pub fn new(name: &str, ty: ggml_type) -> Put<'a> {
        Put {
            name: name.to_string(),
            ty,
            shape: None,
            edit: None,
        }
    }
}

/// The type a weight runs in: `ty` for matrices, `conv` for convolution kernels, and FP32 for
/// biases, norms and other vectors, which ggml adds and multiplies in FP32.
pub fn usual(e: &Entry, ty: ggml_type, conv: ggml_type) -> ggml_type {
    match e.shape.len() {
        0 | 1 => GGML_TYPE_F32,
        2 => ty,
        _ => conv,
    }
}

fn ne(shape: &[usize]) -> [i64; 4] {
    let mut out = [1i64; 4];
    for (i, d) in shape.iter().rev().enumerate() {
        out[i] = *d as i64;
    }
    out
}

/// FP32 values in ggml's layout for `ty`, rows of `cols`.
pub fn encode(ty: ggml_type, x: &[f32], cols: usize) -> Result<Vec<u8>> {
    if ty == GGML_TYPE_F32 {
        return Ok(f32_bytes(x));
    }
    quantize(ty, x, x.len() / cols, cols)
        .ok_or_else(|| err(format!("can't convert a weight to ggml type {ty}")))
}

type Planned<'f, 'a> = (&'f Entry, Put<'a>);

fn planned<'f, 'a>(
    files: &'f Files,
    plan: impl Fn(&str, &Entry) -> Option<Put<'a>>,
) -> Vec<Planned<'f, 'a>> {
    let of = |(n, e): (&String, &'f Entry)| plan(n, e).map(|p| (e, p));
    files.entries.iter().filter_map(of).collect()
}

/// Reads and converts the planned weights on `threads` threads, one weight each at a time, and hands
/// each to `take` on the same thread, in whatever order they are ready.
fn convert(
    files: &Files,
    puts: &[Planned],
    threads: usize,
    take: impl Fn(usize, &[u8]) -> Result<()> + Sync,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let one = |i: usize, (e, p): &Planned| {
        if p.edit.is_none() && p.ty == e.ty {
            return take(i, files.bytes(e));
        }
        let mut x = widen(e.ty, files.bytes(e));
        if let Some(f) = &p.edit {
            f(&mut x).map_err(|e| err(format!("{}: {e}", p.name)))?;
        }
        let shape = p.shape.as_ref().unwrap_or(&e.shape);
        take(i, &encode(p.ty, &x, shape.last().copied().unwrap_or(1))?)
    };
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some(put) = puts.get(i) else {
            return Ok(());
        };
        if let Err(e) = one(i, put) {
            next.store(puts.len(), Ordering::Relaxed); // the others needn't go on
            return Err(e);
        }
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..threads.max(1)).map(|_| s.spawn(work)).collect();
        all.into_iter()
            .try_for_each(|t| t.join().expect("converting a weight"))
    })
}

/// Puts the weights `plan` keeps (it returns None for one the model doesn't use) in the device's
/// memory.
pub fn load<'a>(
    dev: &Device,
    files: &Files,
    threads: usize,
    plan: impl Fn(&str, &Entry) -> Option<Put<'a>>,
) -> Result<Tensors> {
    let puts = planned(files, plan);
    let specs: Vec<_> = puts
        .iter()
        .map(|(e, p)| {
            (
                p.name.clone(),
                p.ty,
                ne(p.shape.as_ref().unwrap_or(&e.shape)),
            )
        })
        .collect();
    let out = dev.tensors(&specs).map_err(err)?;
    // main memory can be written from every thread; a GPU's driver gets one write at a time
    let turn = (dev.info.api != "ggml-cpu").then(|| Mutex::new(()));
    convert(files, &puts, threads, |i, bytes| {
        let _turn = turn.as_ref().map(|t| t.lock());
        out.set(&puts[i].1.name, bytes).map_err(err)
    })?;
    Ok(out)
}

/// Writes the weights `plan` keeps to the safetensors file `to`, converted.
pub fn save<'a>(
    files: &Files,
    to: &Path,
    threads: usize,
    plan: impl Fn(&str, &Entry) -> Option<Put<'a>>,
) -> Result<()> {
    let puts = planned(files, plan);
    let mut head = serde_json::Map::new();
    let mut at = 0;
    let mut starts = Vec::with_capacity(puts.len());
    for (e, p) in &puts {
        let shape = p.shape.as_ref().unwrap_or(&e.shape);
        let cols = shape.last().copied().unwrap_or(1);
        let len = shape.iter().product::<usize>() / cols * row_bytes(p.ty, cols);
        let dtype = TYPES.iter().find(|t| t.1 == p.ty).map(|t| t.0);
        starts.push(at as u64);
        head.insert(
            p.name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + len]}),
        );
        at += len;
    }
    let mut head = Value::Object(head).to_string().into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut f = File::create(to)?;
    f.write_all(&(head.len() as u64).to_le_bytes())?;
    f.write_all(&head)?;
    let file = Mutex::new(&mut f);
    convert(files, &puts, threads, |i, bytes| {
        let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
        f.seek(SeekFrom::Start(8 + head.len() as u64 + starts[i]))?;
        Ok(f.write_all(bytes)?)
    })?;
    Ok(f.sync_all()?)
}
