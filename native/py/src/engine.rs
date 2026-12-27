// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.Engine`: the token node's dense layers, KV caches and layer loop (brahma-engine).
//!
//! Build: `Engine(arch_json, dtype, norm_shift, kv)` (kv: the KV cache type, fp32, fp16, q8_0 or
//! q4_0), `put(name, float32 array)` for every dense tensor,
//! `build()`, or `Engine.open(folder, dtype, kv)` for a converted model folder; then
//! `set_expert(layer, expert, Expert | None)` for the routed experts this node holds.
//! Images: `image_patches` and `expand_images` (image.rs) prepare them, `encode_images` runs the
//! vision tower, and `forward` takes the embeddings at their rows.
//! Run: `forward(sessions, ids, all_logits, threads, remote)` for a prompt (one session, many ids),
//! a decode step (several sessions, one id each) or a speculative check (all_logits), with the GIL
//! released for the whole call. `remote(layer, keys, x_bytes) -> bytes` computes the routed experts
//! this node doesn't hold: keys are (expert, row) pairs and x their rows, FP32, in key order.
//! `direct` (a `Direct` from `DataPlane.plan`) sends them through the data plane from
//! the engine's thread first; `remote` gets a layer only when `direct` has no route for one of its
//! experts, and the keys `direct` sent that came back without an answer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use brahma_engine as be;
use brahma_kernels as bk;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::dataplane::Direct;
use crate::{store, PyExpert};

/// forward's image as Python gives it: (row, (t, h, w) merged grid, FP32 embeddings bytes)
type PyImage = (usize, (usize, usize, usize), Vec<u8>);
/// the same, decoded: (row, grid, embeddings)
type OwnedImage = (usize, [usize; 3], Vec<f32>);

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn eerr(e: be::Error) -> PyErr {
    PyValueError::new_err(e.0)
}

type Sessions = HashMap<u64, Arc<Mutex<be::Session>>>;
/// Per layer: a DeltaNet layer's (conv inputs, recurrent state) as bytes, None for attention.
type StateExport<'py> = Vec<Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>>;
type StateImport<'py> = Vec<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>;
type KvExport<'py> = (Vec<Bound<'py, PyBytes>>, Vec<Bound<'py, PyBytes>>, usize);

/// A model variant (engine/src/edit.rs): what open_edit reads and new_session takes.
#[pyclass(module = "brahma._native", frozen)]
pub struct Edit(Arc<be::Edit>);

#[pymethods]
impl Edit {
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The base model it was made for, as overlay.json names it.
    #[getter]
    fn base(&self) -> Option<&str> {
        self.0.base.as_deref()
    }
}

#[pyclass(name = "Engine", module = "brahma._native", frozen)]
pub struct PyEngine {
    cfg: be::Config,
    dtype: bk::Dtype,
    kv: be::KvType,
    shift: f32,
    builder: Mutex<Option<be::Builder>>,
    model: RwLock<Option<Arc<be::Model>>>,
    sessions: Mutex<(u64, Sessions)>,
}

impl PyEngine {
    fn model(&self) -> PyResult<Arc<be::Model>> {
        self.model
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("Engine.build() has not run"))
    }

    /// The image preprocessing of this model's vision tower, with `config` (preprocessor_config.json).
    fn processor(&self, config: Option<&str>) -> PyResult<be::image::Processor> {
        let v = self
            .cfg
            .vision
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("this model has no vision tower"))?;
        let c: Option<serde_json::Value> = config
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| PyValueError::new_err(format!("preprocessor_config.json: {e}")))?;
        be::image::Processor::new(v, c.as_ref()).map_err(eerr)
    }

    fn session(&self, id: u64) -> PyResult<Arc<Mutex<be::Session>>> {
        let g = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        g.1.get(&id)
            .cloned()
            .ok_or_else(|| PyKeyError::new_err(format!("no session {id}")))
    }
}

struct PyRemote(Py<PyAny>);

impl be::Remote for PyRemote {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        Python::attach(|py| {
            let xb = PyBytes::new(py, unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4)
            });
            let ks: Vec<(u32, u32)> = keys.to_vec();
            let got = self
                .0
                .call1(py, (layer, ks, xb))
                .map_err(|e| e.to_string())?;
            let b = got.bind(py).cast::<PyBytes>().map_err(|e| e.to_string())?;
            let bytes = b.as_bytes();
            if bytes.len() != out.len() * 4 {
                return Err(format!(
                    "remote gave {} bytes for {} floats",
                    bytes.len(),
                    out.len()
                ));
            }
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(())
        })
    }
}

/// Vertex compute through a Python callable `f(kind, layer, x_bytes, n, p0) -> bytes`, kind
/// "attn", "mlp" or "shared".
struct PyVertices(Py<PyAny>);

impl PyVertices {
    fn call(
        &self,
        kind: &str,
        layer: usize,
        x: &[f32],
        n: usize,
        p0: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        Python::attach(|py| {
            let xb = PyBytes::new(py, unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4)
            });
            let got = self
                .0
                .call1(py, (kind, layer, xb, n, p0))
                .map_err(|e| e.to_string())?;
            let b = got.bind(py).cast::<PyBytes>().map_err(|e| e.to_string())?;
            let bytes = b.as_bytes();
            if bytes.len() != out.len() * 4 {
                return Err(format!(
                    "{kind} gave {} bytes for {} floats",
                    bytes.len(),
                    out.len()
                ));
            }
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(())
        })
    }
}

impl be::Vertices for PyVertices {
    fn attend(
        &self,
        layer: usize,
        x: &[f32],
        n: usize,
        p0: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.call("attn", layer, x, n, p0, out)
    }

    fn ffn(
        &self,
        layer: usize,
        shared: bool,
        x: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.call(if shared { "shared" } else { "mlp" }, layer, x, n, 0, out)
    }
}

/// The engine's `Remote`: the data plane directly where `direct` can, Python for the rest.
struct Remotes<'a> {
    direct: Option<&'a Direct>,
    py: Option<PyRemote>,
}

impl be::Remote for Remotes<'_> {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let answered = self.direct.and_then(|d| d.run(layer, keys, x, out));
        let todo: Vec<usize> = match &answered {
            Some(a) => (0..keys.len()).filter(|&i| !a[i]).collect(),
            None => (0..keys.len()).collect(),
        };
        if todo.is_empty() {
            return Ok(());
        }
        let py = self.py.as_ref().ok_or("no remote executor")?;
        if todo.len() == keys.len() {
            return py.run(layer, keys, x, out);
        }
        let h = x.len() / keys.len();
        let ks: Vec<(u32, u32)> = todo.iter().map(|&i| keys[i]).collect();
        let mut xs = Vec::with_capacity(todo.len() * h);
        for &i in &todo {
            xs.extend_from_slice(&x[i * h..(i + 1) * h]);
        }
        let mut o = vec![0f32; todo.len() * h];
        py.run(layer, &ks, &xs, &mut o)?;
        for (j, &i) in todo.iter().enumerate() {
            out[i * h..(i + 1) * h].copy_from_slice(&o[j * h..(j + 1) * h]);
        }
        Ok(())
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    /// `gpu`: where the dense layers run: None (the process's GPU, brahma._native.set_gpu /
    /// BRAHMA_GPU), "cpu", "auto", "metal", "vulkan", "cuda", "rocm" or "<api>:<index>".
    #[pyo3(signature = (arch_json, dtype, norm_shift=0.0, kv="fp32", gpu=None))]
    fn new(
        arch_json: &str,
        dtype: &str,
        norm_shift: f32,
        kv: &str,
        gpu: Option<&str>,
    ) -> PyResult<Self> {
        let cfg = be::Config::from_json(arch_json).map_err(eerr)?;
        let dtype = bk::Dtype::parse(dtype).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let kv = be::KvType::parse(kv)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .for_head_dim(cfg.head_dim);
        let gpu = match gpu {
            None => bk::device::default_gpu(),
            Some(s) => bk::device::open(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        let mut builder = be::Builder::default();
        builder.set_gpu(gpu);
        Ok(PyEngine {
            cfg,
            dtype,
            kv,
            shift: norm_shift,
            builder: Mutex::new(Some(builder)),
            model: RwLock::new(None),
            sessions: Mutex::new((1, HashMap::new())),
        })
    }

    /// A converted model folder (brahma-engine folder.rs: arch.json, dense.safetensors and the
    /// family's n-gram, engram and vision files), built at `dtype` and ready to run: no put or
    /// build. `gpu` as for Engine().
    #[staticmethod]
    #[pyo3(signature = (path, dtype, kv="fp32", gpu=None))]
    fn open(
        py: Python<'_>,
        path: &str,
        dtype: &str,
        kv: &str,
        gpu: Option<&str>,
    ) -> PyResult<Self> {
        let dtype = bk::Dtype::parse(dtype).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let gpu = match gpu {
            None => bk::device::default_gpu(),
            Some(s) => bk::device::open(s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        let (folder, m) = py
            .detach(|| {
                let f = be::folder::Folder::open(std::path::Path::new(path))?;
                let m = f.model_on(dtype, gpu)?;
                Ok((f, m))
            })
            .map_err(eerr)?;
        let kv = be::KvType::parse(kv)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .for_head_dim(folder.cfg.head_dim);
        Ok(PyEngine {
            cfg: folder.cfg,
            dtype,
            kv,
            shift: folder.norm_shift,
            builder: Mutex::new(None),
            model: RwLock::new(Some(Arc::new(m))),
            sessions: Mutex::new((1, HashMap::new())),
        })
    }

    /// The matrices that fell back to another precision because their shape doesn't fit the
    /// engine's blocks.
    #[getter]
    fn fallbacks(&self) -> PyResult<Vec<String>> {
        Ok(self.model()?.fallbacks.clone())
    }

    /// A dense FP32 tensor by name ("embed", "L3.wq", "L3.shared.gate", ...): copied in.
    fn put(
        &self,
        py: Python<'_>,
        name: &str,
        w: &Bound<'_, PyAny>,
        shape: Vec<usize>,
    ) -> PyResult<()> {
        let v = store::<f32>(w, name)?.as_slice().to_vec();
        // The builder lock is only ever waited for with the GIL released (see build_layer).
        py.detach(|| {
            let mut g = self.builder.lock().unwrap_or_else(|p| p.into_inner());
            let b = g
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("Engine already built"))?;
            b.put(name, v, shape).map_err(eerr)
        })
    }

    /// DeepSeek-V4.1 given in memory: the engram's hashing (`spec`, JSON: token_map, pad, and per
    /// layer mult, primes, offsets) and its tables as {layer: (uint8 values [rows, dim], uint8
    /// scales [rows, dim / 32])} buffers, kept alive, not copied. For the layers built from now on.
    /// (A model folder's tables are memory-mapped by Engine.open.)
    fn put_engram(&self, py: Python<'_>, spec: &str, tables: &Bound<'_, PyDict>) -> PyResult<()> {
        let v: serde_json::Value =
            serde_json::from_str(spec).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bad = |what: &str| PyValueError::new_err(format!("engram spec: {what}"));
        let ints = |x: Option<&serde_json::Value>, what: &str| -> PyResult<Vec<i64>> {
            x.and_then(|a| a.as_array())
                .ok_or_else(|| bad(what))?
                .iter()
                .map(|x| x.as_i64().ok_or_else(|| bad(what)))
                .collect()
        };
        let mut s = be::dsv4::EngramSpec {
            token_map: ints(v.get("token_map"), "token_map")?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
            pad: v
                .get("pad")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad("pad"))? as u32,
            layers: HashMap::new(),
        };
        for (l, e) in v
            .get("layers")
            .and_then(|x| x.as_object())
            .ok_or_else(|| bad("layers"))?
        {
            let l: usize = l.parse().map_err(|_| bad("layers"))?;
            s.layers.insert(
                l,
                be::dsv4::EngramHash {
                    mult: ints(e.get("mult"), "mult")?,
                    primes: ints(e.get("primes"), "primes")?,
                    offsets: ints(e.get("offsets"), "offsets")?,
                },
            );
        }
        let mut given = Vec::new();
        for (l, t) in tables.iter() {
            let l: usize = l.extract()?;
            let (w, sc): (Bound<'_, PyAny>, Bound<'_, PyAny>) = t.extract()?;
            let shape: Vec<usize> = w.getattr("shape")?.extract()?;
            let [rows, dim] = shape[..] else {
                return Err(bad("tables take [rows, dim] values"));
            };
            let (w, sc) = (
                store::<u8>(&w, "engram values")?,
                store::<u8>(&sc, "engram scales")?,
            );
            given.push((
                l,
                be::dsv4::EngramTable::new(w, sc, rows, dim).map_err(eerr)?,
            ));
        }
        py.detach(|| {
            let mut g = self.builder.lock().unwrap_or_else(|p| p.into_inner());
            let b = g
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("Engine already built"))?;
            b.put_engram(s, given);
            Ok(())
        })
    }

    /// Builds the next layer from the tensors put since the last one and frees their FP32 copies
    /// (a large model then never holds all of its FP32 weights at once).
    fn build_layer(&self, py: Python<'_>) -> PyResult<()> {
        // Locked and released inside the detached closure: a thread holding the builder never
        // waits for the GIL, so another loader waiting for the builder can't deadlock with it.
        py.detach(|| {
            let mut g = self.builder.lock().unwrap_or_else(|p| p.into_inner());
            let b = g
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("Engine already built"))?;
            b.build_layer(&self.cfg, self.dtype, self.shift)
                .map_err(eerr)
        })
    }

    /// Builds the dense matrices at the engine's precision. Returns the matrices that fell back to
    /// another precision because their shape doesn't fit its blocks.
    fn build(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let m = py.detach(|| {
            let b = self
                .builder
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("Engine already built"))?;
            b.build(self.cfg.clone(), self.dtype, self.shift)
                .map_err(eerr)
        })?;
        let fb = m.fallbacks.clone();
        *self.model.write().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(m));
        Ok(fb)
    }

    #[pyo3(signature = (layer, expert, kernel=None))]
    fn set_expert(
        &self,
        layer: usize,
        expert: usize,
        kernel: Option<Py<PyExpert>>,
    ) -> PyResult<()> {
        self.model()?
            .set_expert(layer, expert, kernel.map(|k| k.get().inner.clone()))
            .map_err(eerr)
    }

    /// A new session, of the stock model or of the variant `edit` (open_edit).
    #[pyo3(signature = (edit=None))]
    fn new_session(&self, edit: Option<&Edit>) -> PyResult<u64> {
        let mut s = be::Session::for_model(&self.cfg, self.kv);
        s.set_edit(edit.map(|e| e.0.clone())).map_err(eerr)?;
        let mut g = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let id = g.0;
        g.0 += 1;
        g.1.insert(id, Arc::new(Mutex::new(s)));
        Ok(id)
    }

    /// The overlay in `path` (brahma/overlay.py), as a variant this model's sessions can run. The
    /// caller checks its signature and that it was made for this model.
    fn open_edit(&self, path: &str) -> PyResult<Edit> {
        let model = self.model()?;
        let e = be::Edit::open(std::path::Path::new(path), &model).map_err(eerr)?;
        Ok(Edit(Arc::new(e)))
    }

    /// A new session holding a copy of session `id` (a snapshot to go back to: restore).
    fn snapshot(&self, py: Python<'_>, id: u64) -> PyResult<u64> {
        let s = self.session(id)?;
        let copy = py.detach(|| s.lock().unwrap_or_else(|p| p.into_inner()).clone());
        let mut g = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let nid = g.0;
        g.0 += 1;
        g.1.insert(nid, Arc::new(Mutex::new(copy)));
        Ok(nid)
    }

    /// Session `id` becomes a copy of session `snap` (its snapshot).
    fn restore(&self, py: Python<'_>, id: u64, snap: u64) -> PyResult<()> {
        let (s, src) = (self.session(id)?, self.session(snap)?);
        py.detach(|| {
            let copy = src.lock().unwrap_or_else(|p| p.into_inner()).clone();
            *s.lock().unwrap_or_else(|p| p.into_inner()) = copy;
        });
        Ok(())
    }

    fn drop_session(&self, id: u64) {
        self.sessions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .1
            .remove(&id);
    }

    // A session's lock is waited for with the GIL released: a forward holds it for the whole pass,
    // and its remote callback needs the GIL (and the event loop) to finish.

    /// Bytes of keys and values a session holds.
    fn kv_bytes(&self, py: Python<'_>, id: u64) -> PyResult<usize> {
        let s = self.session(id)?;
        Ok(py.detach(|| s.lock().unwrap_or_else(|p| p.into_inner()).nbytes()))
    }

    fn length(&self, py: Python<'_>, id: u64) -> PyResult<usize> {
        let s = self.session(id)?;
        Ok(py.detach(|| s.lock().unwrap_or_else(|p| p.into_inner()).len))
    }

    /// Keeps a session's first n positions. A DeltaNet state goes back only into the last pass,
    /// and only after a pass with every row's logits (ValueError otherwise).
    fn truncate(&self, py: Python<'_>, id: u64, n: usize) -> PyResult<()> {
        let s = self.session(id)?;
        let m = self.model()?;
        py.detach(|| m.truncate(&mut s.lock().unwrap_or_else(|p| p.into_inner()), n))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Gives a new session the model's multi-token prediction head (brahma-engine mtp.rs), when the
    /// folder has one: mtp_draft then guesses for it.
    fn mtp_start(&self, py: Python<'_>, id: u64) -> PyResult<()> {
        let s = self.session(id)?;
        let m = self.model()?;
        py.detach(|| m.mtp_start(&mut s.lock().unwrap_or_else(|p| p.into_inner()), self.kv));
        Ok(())
    }

    /// The head's guesses for the k tokens after `next`: the tokens after each position the session
    /// has read since the last call, the last of them the one it reads next.
    #[pyo3(signature = (id, next, k, threads=1))]
    fn mtp_draft(
        &self,
        py: Python<'_>,
        id: u64,
        next: Vec<u32>,
        k: usize,
        threads: usize,
    ) -> PyResult<Vec<u32>> {
        let s = self.session(id)?;
        let m = self.model()?;
        py.detach(|| {
            let mut s = s.lock().unwrap_or_else(|p| p.into_inner());
            m.mtp_draft(&mut s, &next, k, threads)
        })
        .map_err(eerr)
    }

    /// A session whose keys and values live elsewhere (vertex compute) moves to length n: its owners
    /// were seeded with n positions (a prompt reader's cache). Refused once it holds keys here.
    fn skip_to(&self, py: Python<'_>, id: u64, n: usize) -> PyResult<()> {
        let s = self.session(id)?;
        py.detach(|| s.lock().unwrap_or_else(|p| p.into_inner()).skip_to(n))
            .map_err(PyValueError::new_err)
    }

    /// Every DeltaNet layer's conv inputs (FP32 [channels][K-1]) and recurrent state (FP32
    /// [v_heads][k_dim][v_dim]) as bytes, None for an attention layer.
    fn export_state<'py>(&self, py: Python<'py>, id: u64) -> PyResult<StateExport<'py>> {
        let s = self.session(id)?;
        let st: Vec<Option<(Vec<f32>, Vec<f32>)>> = py.detach(|| {
            let s = s.lock().unwrap_or_else(|p| p.into_inner());
            (0..s.layers())
                .map(|l| s.hybrid_state(l).map(|x| (x.conv.clone(), x.state.clone())))
                .collect()
        });
        let as_b = |v: &Vec<f32>| {
            PyBytes::new(py, unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            })
        };
        Ok(st
            .iter()
            .map(|x| x.as_ref().map(|(c, v)| (as_b(c), as_b(v))))
            .collect())
    }

    /// Every layer's keys and values as bytes (FP32 [len][kv_heads][head_dim]) and the length.
    fn export_kv<'py>(&self, py: Python<'py>, id: u64) -> PyResult<KvExport<'py>> {
        let s = self.session(id)?;
        let (ks, vs, len) = py.detach(|| {
            let s = s.lock().unwrap_or_else(|p| p.into_inner());
            if s.is_v4() {
                return Err(PyValueError::new_err(
                    "a DeepSeek-V4 session keeps its window and compressed entries, not every position's keys: snapshot it instead",
                ));
            }
            let ks: Vec<Vec<f32>> = (0..s.layers()).map(|l| s.k_f32(l)).collect();
            let vs: Vec<Vec<f32>> = (0..s.layers()).map(|l| s.v_f32(l)).collect();
            Ok((ks, vs, s.len))
        })?;
        let as_b = |v: &Vec<f32>| {
            PyBytes::new(py, unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            })
        };
        Ok((
            ks.iter().map(as_b).collect(),
            vs.iter().map(as_b).collect(),
            len,
        ))
    }

    /// Replaces a session's cache with `n` positions per layer (float32 buffers, export_kv's layout;
    /// empty for a DeltaNet layer) and, for a hybrid model, every DeltaNet layer's state at `n`
    /// (export_state's layout, None for an attention layer).
    #[pyo3(signature = (id, ks, vs, n, states=None))]
    fn load_kv(
        &self,
        py: Python<'_>,
        id: u64,
        ks: Vec<Bound<'_, PyAny>>,
        vs: Vec<Bound<'_, PyAny>>,
        n: usize,
        states: Option<StateImport<'_>>,
    ) -> PyResult<()> {
        let f = |v: &Bound<'_, PyAny>| store::<f32>(v, "kv").map(|s| s.as_slice().to_vec());
        let k = ks.iter().map(f).collect::<PyResult<Vec<_>>>()?;
        let v = vs.iter().map(f).collect::<PyResult<Vec<_>>>()?;
        let lin = match states {
            None => vec![None; k.len()],
            Some(st) => st
                .iter()
                .map(|x| match x {
                    None => Ok(None),
                    Some((c, s)) => Ok(Some((f(c)?, f(s)?))),
                })
                .collect::<PyResult<Vec<_>>>()?,
        };
        let s = self.session(id)?;
        py.detach(move || {
            s.lock()
                .unwrap_or_else(|p| p.into_inner())
                .load(k, v, lin, n)
        })
        .map_err(PyValueError::new_err)
    }

    /// One pass for some sessions' new tokens. Returns (logits bytes [rows][vocab] FP32, rows,
    /// routes bytes [moe layers][N][top_k] uint32). `local=False` sends every routed row to
    /// `remote`, held experts included. `direct`: see the module doc. `probe` (one session): a
    /// fourth item, per layer a dict of what fired for the last row (heads, experts, mlp, shared,
    /// shared_gate, resid; see brahma_engine::LayerProbe). `vertices` (one session): attention and
    /// dense FFN through `vertices(kind, layer, x_bytes, n, p0) -> bytes` (vertex compute on owner
    /// shards); the session then holds no keys or values.
    #[allow(clippy::too_many_arguments)]
    /// `images` (per session, a list): (row, (t, h, w) merged grid, embeddings bytes FP32 from
    /// encode_images) for the image rows among that session's ids.
    #[pyo3(signature = (sessions, ids, all_logits=false, threads=1, remote=None, local=true, direct=None, probe=false, vertices=None, images=None))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        sessions: Vec<u64>,
        ids: Vec<Vec<u32>>,
        all_logits: bool,
        threads: usize,
        remote: Option<Py<PyAny>>,
        local: bool,
        direct: Option<Py<Direct>>,
        probe: bool,
        vertices: Option<Py<PyAny>>,
        images: Option<Vec<Vec<PyImage>>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        if sessions.len() != ids.len() || sessions.is_empty() {
            return Err(PyValueError::new_err(format!(
                "{} sessions, {} id lists",
                sessions.len(),
                ids.len()
            )));
        }
        let mut seen = sessions.clone();
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err(PyValueError::new_err("a session appears twice in one pass"));
        }
        let images = images.unwrap_or_default();
        if !images.is_empty() && images.len() != sessions.len() {
            return Err(PyValueError::new_err(format!(
                "{} image lists for {} sessions",
                images.len(),
                sessions.len()
            )));
        }
        let embeds: Vec<Vec<OwnedImage>> = images
            .into_iter()
            .map(|l| {
                l.into_iter()
                    .map(|(row, (t, h, w), b)| (row, [t, h, w], f32s(&b)))
                    .collect()
            })
            .collect();
        let model = self.model()?;
        let held: Vec<Arc<Mutex<be::Session>>> = sessions
            .iter()
            .map(|&s| self.session(s))
            .collect::<PyResult<_>>()?;
        let rem = Remotes {
            direct: direct.as_ref().map(|d| d.get()),
            py: remote.map(PyRemote),
        };
        let has_remote = rem.direct.is_some() || rem.py.is_some();
        let vx = vertices.map(PyVertices);
        let threads = threads.clamp(1, bk::pool::MAX_THREADS);
        let out = py
            .detach(|| {
                // lock in id order so two concurrent passes never wait on each other in a cycle
                let mut order: Vec<usize> = (0..held.len()).collect();
                order.sort_by_key(|&i| sessions[i]);
                let mut guards: Vec<Option<std::sync::MutexGuard<be::Session>>> =
                    (0..held.len()).map(|_| None).collect();
                for &i in &order {
                    guards[i] = Some(held[i].lock().unwrap_or_else(|p| p.into_inner()));
                }
                let imgs: Vec<Vec<be::Image>> = (0..held.len())
                    .map(|i| {
                        embeds.get(i).map_or_else(Vec::new, |l| {
                            l.iter()
                                .map(|(row, grid, e)| be::Image {
                                    row: *row,
                                    grid: *grid,
                                    embeds: e,
                                })
                                .collect()
                        })
                    })
                    .collect();
                let mut items: Vec<be::Item> = guards
                    .iter_mut()
                    .zip(&ids)
                    .zip(&imgs)
                    .map(|((g, ids), im)| be::Item {
                        sess: g.as_mut().unwrap(),
                        ids,
                        images: im,
                    })
                    .collect();
                model.forward(
                    &mut items,
                    all_logits,
                    has_remote.then_some(&rem as &dyn be::Remote),
                    threads,
                    local,
                    probe,
                    vx.as_ref().map(|v| v as &dyn be::Vertices),
                )
            })
            .map_err(eerr)?;
        let lb = PyBytes::new(py, unsafe {
            std::slice::from_raw_parts(out.logits.as_ptr() as *const u8, out.logits.len() * 4)
        });
        let rb = PyBytes::new(py, unsafe {
            std::slice::from_raw_parts(out.routes.as_ptr() as *const u8, out.routes.len() * 4)
        });
        if !probe {
            return (lb, out.rows, rb).into_pyobject(py);
        }
        let layers = out
            .probe
            .iter()
            .map(|p| -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                d.set_item("heads", &p.heads)?;
                d.set_item("experts", &p.experts)?;
                d.set_item("mlp", &p.mlp)?;
                d.set_item("shared", &p.shared)?;
                d.set_item("shared_gate", p.shared_gate)?;
                d.set_item("resid", &p.resid)?;
                Ok(d)
            })
            .collect::<PyResult<Vec<_>>>()?;
        (lb, out.rows, rb, layers).into_pyobject(py)
    }

    /// The GPU expert cache (engine/src/hot.rs): keeps the held experts with the most decayed
    /// routed rows that fit `budget` bytes on the engine's GPU, at most `max_swaps` new copies
    /// (0: no limit). -> {added, removed, refused, experts, bytes}
    #[pyo3(signature = (budget, decay=0.9, max_swaps=0))]
    fn rebalance_gpu_experts<'py>(
        &self,
        py: Python<'py>,
        budget: usize,
        decay: f64,
        max_swaps: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !(0.0..=1.0).contains(&decay) {
            return Err(PyValueError::new_err(format!(
                "decay {decay} is not in [0, 1]"
            )));
        }
        let m = self.model()?;
        let r = py
            .detach(|| m.rebalance(budget, decay, max_swaps))
            .map_err(eerr)?;
        let d = PyDict::new(py);
        d.set_item("added", r.added)?;
        d.set_item("removed", r.removed)?;
        d.set_item("refused", r.refused)?;
        d.set_item("experts", r.experts)?;
        d.set_item("bytes", r.bytes)?;
        Ok(d)
    }

    /// Starts layer `layer`'s cache scores from a routing profile (rows per expert).
    fn seed_gpu_experts(&self, layer: usize, rows: Vec<f64>) -> PyResult<()> {
        self.model()?.seed_hot(layer, &rows).map_err(eerr)
    }

    /// Which of `layer`'s experts the engine holds (computes in-process).
    fn held_experts(&self, layer: usize) -> PyResult<Vec<bool>> {
        self.model()?.held(layer).map_err(eerr)
    }

    /// Rows routed to each expert of `layer` since load: a routing profile.
    fn expert_hits(&self, layer: usize) -> PyResult<Vec<u64>> {
        self.model()?.hits(layer).map_err(eerr)
    }

    /// Per MoE layer: {layer, experts, bytes} in the GPU cache, `rows` computed here and
    /// `gpu_rows` of them on the cache's copies.
    fn gpu_expert_stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.model()?
            .hot_stats()
            .into_iter()
            .map(|s| {
                let d = PyDict::new(py);
                d.set_item("layer", s.layer)?;
                d.set_item("experts", s.experts)?;
                d.set_item("bytes", s.bytes)?;
                d.set_item("rows", s.rows)?;
                d.set_item("gpu_rows", s.gpu_rows)?;
                Ok(d)
            })
            .collect()
    }

    /// The vision tower's merged-cell embeddings (bytes FP32 [cells][hidden]) for images given as
    /// patches (bytes FP32 [patches][patch_dim], merge-block order) and their (t, h, w) patch grids.
    #[pyo3(signature = (pixels, grids, threads=1))]
    fn encode_images<'py>(
        &self,
        py: Python<'py>,
        pixels: Vec<u8>,
        grids: Vec<(usize, usize, usize)>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let model = self.model()?;
        let px = f32s(&pixels);
        let g: Vec<[usize; 3]> = grids.iter().map(|&(t, h, w)| [t, h, w]).collect();
        let threads = threads.clamp(1, bk::pool::MAX_THREADS);
        let out = py
            .detach(|| match &model.vision {
                Some(v) => v.run(&px, &g, threads),
                None => Err(be::Error("this model has no vision tower".into())),
            })
            .map_err(eerr)?;
        Ok(PyBytes::new(py, unsafe {
            std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 4)
        }))
    }

    /// An RGB image (bytes, row by row) as the vision tower takes it (brahma-engine image.rs, the
    /// Qwen2-VL image processor's steps): (patches, bytes FP32 [patches][patch_dim] in merge-block
    /// order; its (t, h, w) patch grid; the merged grid, one image token per cell). `config`:
    /// the checkpoint's preprocessor_config.json, as text.
    #[pyo3(signature = (rgb, width, height, config=None))]
    #[allow(clippy::type_complexity)]
    fn image_patches<'py>(
        &self,
        py: Python<'py>,
        rgb: Vec<u8>,
        width: usize,
        height: usize,
        config: Option<&str>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        (usize, usize, usize),
        (usize, usize, usize),
    )> {
        let proc = self.processor(config)?;
        let img = be::image::Rgb::new(width, height, rgb).map_err(eerr)?;
        let p = py.detach(|| proc.image(&img)).map_err(eerr)?;
        let c = proc.cells(p.grid);
        let bytes = PyBytes::new(py, unsafe {
            std::slice::from_raw_parts(p.pixels.as_ptr() as *const u8, p.pixels.len() * 4)
        });
        Ok((bytes, (p.grid[0], p.grid[1], p.grid[2]), (c[0], c[1], c[2])))
    }

    /// Each image placeholder (the tower's image token) in `ids` widened to one token per merged
    /// cell of its image (`cells`, in order) -> (the new ids, the row where each image starts).
    fn expand_images(
        &self,
        ids: Vec<u32>,
        cells: Vec<(usize, usize, usize)>,
    ) -> PyResult<(Vec<u32>, Vec<usize>)> {
        let token = self.processor(None)?.image_token;
        let c: Vec<[usize; 3]> = cells.iter().map(|&(t, h, w)| [t, h, w]).collect();
        be::image::expand(&ids, token, &c).map_err(eerr)
    }

    /// The GPU the dense layers run on ("vulkan:0"), None on the CPU kernels.
    #[getter]
    fn gpu(&self) -> PyResult<Option<String>> {
        Ok(self
            .model()?
            .gpu
            .as_ref()
            .map(|g| format!("{}:{}", g.info().api, g.info().index)))
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.name()
    }

    /// The KV cache type sessions get (q8_0 / q4_0 asked for heads that aren't whole 32-value
    /// blocks give fp16).
    #[getter]
    fn kv(&self) -> &'static str {
        self.kv.name()
    }

    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        Ok(self.model()?.nbytes())
    }

    #[getter]
    fn vocab(&self) -> usize {
        self.cfg.vocab
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Edit>()?;
    m.add_class::<PyEngine>()
}
