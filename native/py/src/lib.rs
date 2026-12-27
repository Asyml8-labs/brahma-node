// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native`: brahma-kernels for Python.
//!
//! Weights and activations cross as Python buffers (NumPy arrays, or `tensor.numpy()` views of CPU
//! torch tensors), never copied: an `Expert` keeps the buffers it was built from alive and reads
//! them in place; `forward` and `run_layer` read their inputs and write their preallocated outputs
//! in place, with the GIL released for the whole computation.
//!
//! Every buffer is checked before use: element type (by its buffer format), C-contiguity, length
//! against the shapes, writability of outputs, alignment. A mismatch is a ValueError or TypeError,
//! never a read or write out of bounds.
//!
//! The data-plane work registers its own items here (`dataplane.rs`, one line in `_native`), and
//! so does the token-node engine (`engine.rs`: `Engine`), the coordinator's placement policy
//! (`policy.rs`: `CoordPolicy`), the expert precision plan (`precision.rs`), the routing
//! statistics (`routestats.rs`: `RoutingStats`), the node's report (`telemetry.rs`:
//! `telemetry_report`), the tokenizer, chat template and stop strings (`tokenizer.rs`:
//! `Tokenizer`, `check_stop`, `cut_stop`), the saved-chats store (`chats.rs`: `Chats`, which
//! brahma/chats.py wraps), the sign-in pieces the `brahma remote` CLI uses (`auth.rs`:
//! `AuthStore`, which brahma/auth/store.py wraps), the node's pages (`pages.rs`, which
//! brahma/pages.py wraps), and the skill packs (`plugins.rs`).

use std::path::PathBuf;
use std::sync::Arc;

use brahma_kernels as bk;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn kerr(e: bk::Error) -> PyErr {
    match e {
        bk::Error::Io(e) => PyErr::from(e),
        e => PyValueError::new_err(e.to_string()),
    }
}

fn typed<T: Element + Copy + Send + Sync + 'static>(
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<PyBuffer<T>> {
    let b = PyBuffer::<T>::get(obj).map_err(|e| PyTypeError::new_err(format!("{what}: {e}")))?;
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{what} must be C-contiguous"
        )));
    }
    Ok(b)
}

/// A read-only store over a Python buffer of T, which it keeps alive.
pub(crate) fn store<T: Element + Copy + Send + Sync + 'static>(
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<bk::Store<T>> {
    let b = typed::<T>(obj, what)?;
    let n = b.item_count();
    let ptr = b.buf_ptr() as *const T;
    let keep: bk::Keep = Arc::new(b);
    unsafe { bk::Store::from_raw(ptr, n, keep) }.map_err(kerr)
}

/// 16-bit weights (FP16 or BF16 bits) from a uint16 or int16 buffer.
fn store16(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<bk::Store<u16>> {
    if let Ok(s) = store::<u16>(obj, what) {
        return Ok(s);
    }
    let b = typed::<i16>(obj, what).map_err(|_| {
        PyTypeError::new_err(format!(
            "{what}: expected a uint16 or int16 buffer of FP16/BF16 bits"
        ))
    })?;
    let n = b.item_count();
    let ptr = b.buf_ptr() as *const u16;
    let keep: bk::Keep = Arc::new(b);
    unsafe { bk::Store::from_raw(ptr, n, keep) }.map_err(kerr)
}

/// A ReLU² expert's output norm (float32 [hidden]) and epsilon, given together or not at all.
fn relu2_of(
    norm: Option<&Bound<'_, PyAny>>,
    eps: Option<f32>,
    hidden: usize,
) -> PyResult<Option<(Vec<f32>, f32)>> {
    match (norm, eps) {
        (None, None) => Ok(None),
        (Some(n), Some(e)) => {
            let s = store::<f32>(n, "norm")?;
            want_len(s.len(), hidden, "norm")?;
            Ok(Some((s.as_slice().to_vec(), e)))
        }
        _ => Err(PyValueError::new_err(
            "a ReLU² expert needs both norm and eps",
        )),
    }
}

fn want_len(got: usize, want: usize, what: &str) -> PyResult<()> {
    if got != want {
        return Err(PyValueError::new_err(format!(
            "{what}: {got} elements, expected {want}"
        )));
    }
    Ok(())
}

/// An input (FP32, read) and an output (FP32, written) buffer of whole rows of `width`.
struct Io {
    _x: PyBuffer<f32>,
    _out: PyBuffer<f32>,
    x: usize,
    out: usize,
    m: usize,
}

fn io(
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    width: usize,
    out_width: usize,
) -> PyResult<Io> {
    let xb = typed::<f32>(x, "x")?;
    let ob = typed::<f32>(out, "out")?;
    if ob.readonly() {
        return Err(PyValueError::new_err("out is read-only"));
    }
    let n = xb.item_count();
    if n % width != 0 {
        return Err(PyValueError::new_err(format!(
            "x has {n} floats, not whole rows of {width}"
        )));
    }
    let m = n / width;
    want_len(ob.item_count(), m * out_width, "out")?;
    for (p, what) in [(xb.buf_ptr() as usize, "x"), (ob.buf_ptr() as usize, "out")] {
        if p % std::mem::align_of::<f32>() != 0 {
            return Err(PyValueError::new_err(format!(
                "{what} is not 4-byte aligned"
            )));
        }
    }
    // x is read as &[f32] while out is written as &mut [f32]: the two must not share memory
    // (an aliased &/&mut is undefined behaviour, whatever the kernel happens to do)
    let xs = span(xb.buf_ptr() as usize, n);
    let os = span(ob.buf_ptr() as usize, m * out_width);
    if overlaps(xs, os) {
        return Err(PyValueError::new_err("x and out overlap"));
    }
    Ok(Io {
        x: xb.buf_ptr() as usize,
        out: ob.buf_ptr() as usize,
        m,
        _x: xb,
        _out: ob,
    })
}

/// The byte range [start, end) of `n` floats at `p`.
fn span(p: usize, n: usize) -> (usize, usize) {
    (p, p.saturating_add(n.saturating_mul(4)))
}

/// Whether two byte ranges share a byte (an empty range shares none).
fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

/// A dtype name: fp32, fp16, bf16 (widened to FP32 in the kernel), bf16-mmla (BFMMLA, inputs
/// rounded to BF16) or int8. -> (dtype, BFMMLA)
fn dtype_of(name: &str) -> PyResult<(bk::Dtype, bool)> {
    if name.eq_ignore_ascii_case("bf16-mmla") {
        return Ok((bk::Dtype::Bf16, true));
    }
    Ok((bk::Dtype::parse(name).map_err(kerr)?, false))
}

fn mmla(e: bk::Expert, on: bool) -> bk::Expert {
    if on {
        e.into_bf16_mmla()
    } else {
        e
    }
}

fn opts(threads: usize) -> bk::Opts {
    bk::Opts::threads(threads.clamp(1, bk::pool::MAX_THREADS))
}

/// `opts(threads)` with the model's SwiGLU clamp (arch.swiglu_limit; 0: none).
fn clamped(threads: usize, swiglu_limit: f32) -> bk::Opts {
    bk::Opts {
        swiglu_limit,
        ..opts(threads)
    }
}

/// A SwiGLU expert: gate+up [2F][H] and down [H][F].
#[pyclass(name = "Expert", module = "brahma._native", frozen)]
struct PyExpert {
    pub(crate) inner: Arc<bk::Expert>,
    /// why the expert stayed on the CPU on a host with a GPU
    note: Option<String>,
}

impl PyExpert {
    /// `e`, on the process's GPU (brahma._native.set_gpu, BRAHMA_GPU) when `gpu` and there is one.
    /// Placement is the caller's choice: brahma.kernels asks for it once --gpu has opened a device,
    /// and never for its own CPU checks (self-check, the FP32 timing).
    fn placed(mut e: bk::Expert, gpu: bool) -> PyExpert {
        let note = if gpu { bk::device::place(&mut e) } else { None };
        PyExpert {
            inner: Arc::new(e),
            note,
        }
    }
}

#[pymethods]
impl PyExpert {
    /// From an ExpertKernel's own tensors, in place (no copy):
    ///   fp32: gu [H, 2F] and d [F, H] float32 (torch's pre-transposed FP32 kernel layout)
    ///   fp16, bf16, bf16-mmla: gu [2F, H] and d [H, F] as uint16/int16 bits
    ///   int8: gu, d int8 packed Q8 blocks with gs, ds float32 scales (qkern.quantize)
    ///   q8_0, q6_k, q5_k, q4_k, mxfp4: gu, d uint8 ggml blocks, rows back to back (ggml_weights())
    #[staticmethod]
    #[pyo3(signature = (dtype, hidden, ffn, gu, d, gs=None, ds=None, norm=None, eps=None, gpu=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_kernel(
        dtype: &str,
        hidden: usize,
        ffn: usize,
        gu: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        gs: Option<&Bound<'_, PyAny>>,
        ds: Option<&Bound<'_, PyAny>>,
        norm: Option<&Bound<'_, PyAny>>,
        eps: Option<f32>,
        gpu: bool,
    ) -> PyResult<Self> {
        let (dt, mm) = dtype_of(dtype)?;
        let relu2 = relu2_of(norm, eps, hidden)?;
        let (f2, h) = (if relu2.is_some() { ffn } else { 2 * ffn }, hidden);
        let (g, dm) = match dt {
            bk::Dtype::F32 => (
                bk::Matrix::f32_kmajor(store::<f32>(gu, "gu")?, f2, h),
                bk::Matrix::f32_kmajor(store::<f32>(d, "d")?, h, ffn),
            ),
            bk::Dtype::F16 => (
                bk::Matrix::f16_rows(store16(gu, "gu")?, f2, h),
                bk::Matrix::f16_rows(store16(d, "d")?, h, ffn),
            ),
            bk::Dtype::Bf16 => (
                bk::Matrix::bf16_rows(store16(gu, "gu")?, f2, h),
                bk::Matrix::bf16_rows(store16(d, "d")?, h, ffn),
            ),
            bk::Dtype::Int8 => {
                let (gs, ds) = match (gs, ds) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(PyValueError::new_err("int8 needs the gs and ds scales")),
                };
                (
                    bk::Matrix::q8(store::<i8>(gu, "gu")?, store::<f32>(gs, "gs")?, f2, h),
                    bk::Matrix::q8(store::<i8>(d, "d")?, store::<f32>(ds, "ds")?, h, ffn),
                )
            }
            ggml => (
                // ggml blocks as stored: a kernel file's uint8 rows, read in place
                bk::Matrix::ggml_from_bytes(store::<u8>(gu, "gu")?, f2, h, ggml),
                bk::Matrix::ggml_from_bytes(store::<u8>(d, "d")?, h, ffn, ggml),
            ),
        };
        let (g, dm) = (g.map_err(kerr)?, dm.map_err(kerr)?);
        let e = match relu2 {
            Some((n, eps)) => bk::Expert::new_relu2(g, dm, n, eps),
            None => bk::Expert::new(g, dm),
        }
        .map_err(kerr)?;
        Ok(PyExpert::placed(mmla(e, mm), gpu))
    }

    /// From FP16 weights gu [2F, H] and down [H, F] (uint16/int16 bits), at `dtype`. FP16 reads
    /// them in place; the other dtypes convert into memory of their own. With `norm` [H] (float32)
    /// and `eps`, a ReLU² expert: gu is then up [F, H].
    #[staticmethod]
    #[pyo3(signature = (gu, down, hidden, ffn, dtype, norm=None, eps=None, gpu=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_f16(
        py: Python<'_>,
        gu: &Bound<'_, PyAny>,
        down: &Bound<'_, PyAny>,
        hidden: usize,
        ffn: usize,
        dtype: &str,
        norm: Option<&Bound<'_, PyAny>>,
        eps: Option<f32>,
        gpu: bool,
    ) -> PyResult<Self> {
        let (dt, mm) = dtype_of(dtype)?;
        let relu2 = relu2_of(norm, eps, hidden)?;
        let (g, d) = (store16(gu, "gu")?, store16(down, "down")?);
        let rows = if relu2.is_some() { ffn } else { 2 * ffn };
        want_len(g.len(), rows * hidden, "gu")?;
        want_len(d.len(), hidden * ffn, "down")?;
        let e = py
            .detach(move || match relu2 {
                Some((n, eps)) => bk::Expert::new_relu2(
                    bk::Matrix::from_f16(g, ffn, hidden, dt)?,
                    bk::Matrix::from_f16(d, hidden, ffn, dt)?,
                    n,
                    eps,
                ),
                None => bk::Expert::from_f16(g, d, hidden, ffn, dt),
            })
            .map_err(kerr)?;
        Ok(PyExpert::placed(mmla(e, mm), gpu))
    }

    /// From an expert file (experts/<eid>.safetensors, brahma/expert_format.py), at `dtype`. With mmap
    /// (the default) the file is mapped privately; FP16 then reads the page cache in place.
    #[staticmethod]
    #[pyo3(signature = (path, dtype, mmap=true, gpu=false))]
    fn from_file(
        py: Python<'_>,
        path: PathBuf,
        dtype: &str,
        mmap: bool,
        gpu: bool,
    ) -> PyResult<Self> {
        let (dt, mm) = dtype_of(dtype)?;
        let e = py
            .detach(move || {
                if mmap {
                    bk::safetensors::read_expert(&path, dt)
                } else {
                    bk::safetensors::parse_expert_bytes(std::fs::read(&path)?, dt)
                }
            })
            .map_err(kerr)?;
        Ok(PyExpert::placed(mmla(e, mm), gpu))
    }

    /// A ggml expert's stored blocks (gate+up, down) as bytes, for a kernel file; None for other
    /// dtypes.
    fn ggml_weights<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let (g, d) = (self.inner.gu.ggml_bytes()?, self.inner.down.ggml_bytes()?);
        Some((PyBytes::new(py, &g), PyBytes::new(py, &d)))
    }

    /// The GPU this expert runs on ("metal:0"), None on the CPU kernels.
    #[getter]
    fn gpu(&self) -> Option<String> {
        self.inner
            .dev
            .as_ref()
            .map(|d| format!("{}:{}", d.gpu().info().api, d.gpu().info().index))
    }

    /// Why the expert stayed on the CPU on a host with a GPU (an INT8 expert, say), else None.
    #[getter]
    fn gpu_note(&self) -> Option<String> {
        self.note.clone()
    }

    /// The instructions this expert's kernels run on this CPU.
    #[getter]
    fn path(&self) -> &'static str {
        self.inner.path(&bk::Features::detect())
    }

    #[getter]
    fn hidden(&self) -> usize {
        self.inner.hidden
    }

    #[getter]
    fn ffn(&self) -> usize {
        self.inner.ffn
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }

    /// out [M, H] = expert(x [M, H]), FP32, written in place, the GIL released. `swiglu_limit` > 0
    /// clamps the SwiGLU's gate to <= limit and up to [-limit, limit] (DeepSeek-V4).
    #[pyo3(signature = (x, out, threads=1, swiglu_limit=0.0))]
    fn forward(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
        threads: usize,
        swiglu_limit: f32,
    ) -> PyResult<()> {
        let h = self.inner.hidden;
        let b = io(x, out, h, h)?;
        let (e, xp, op, m, o) = (
            self.inner.clone(),
            b.x,
            b.out,
            b.m,
            clamped(threads, swiglu_limit),
        );
        py.detach(move || {
            let x = unsafe { std::slice::from_raw_parts(xp as *const f32, m * h) };
            let y = unsafe { std::slice::from_raw_parts_mut(op as *mut f32, m * h) };
            e.forward(x, m, y, &o)
        })
        .map_err(kerr)?;
        drop(b);
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "<brahma._native.Expert {} {}x{}>",
            self.inner.dtype().name(),
            self.inner.hidden,
            self.inner.ffn
        )
    }
}

/// Every (expert, rows) job of a layer in one call: experts[i] over xs[i] [M_i, H] into
/// outs[i] [M_i, H], on `threads` threads of a persistent pool, the GIL released, every SwiGLU
/// expert clamped by `swiglu_limit` (their model's; 0: none).
#[pyfunction]
#[pyo3(signature = (experts, xs, outs, threads=1, swiglu_limit=0.0))]
fn run_layer(
    py: Python<'_>,
    experts: Vec<Py<PyExpert>>,
    xs: Vec<Bound<'_, PyAny>>,
    outs: Vec<Bound<'_, PyAny>>,
    threads: usize,
    swiglu_limit: f32,
) -> PyResult<()> {
    if experts.len() != xs.len() || xs.len() != outs.len() {
        return Err(PyValueError::new_err(format!(
            "{} experts, {} inputs, {} outputs",
            experts.len(),
            xs.len(),
            outs.len()
        )));
    }
    let mut bufs = Vec::with_capacity(xs.len());
    let mut jobs: Vec<(Arc<bk::Expert>, usize, usize, usize)> = Vec::with_capacity(xs.len());
    for ((e, x), o) in experts.iter().zip(&xs).zip(&outs) {
        let e = e.get().inner.clone();
        let b = io(x, o, e.hidden, e.hidden)?;
        jobs.push((e, b.x, b.out, b.m));
        bufs.push(b);
    }
    // Two jobs writing the same output would race: refuse overlapping outputs. And no job may
    // read an input that any job writes (io() checks each job's own pair; this checks across
    // jobs): outputs are &mut [f32], inputs & [f32], live at the same time.
    let mut spans: Vec<(usize, usize)> = jobs
        .iter()
        .map(|(e, _, o, m)| span(*o, m * e.hidden))
        .filter(|s| s.0 < s.1)
        .collect();
    spans.sort();
    if spans.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err(PyValueError::new_err("run_layer outputs overlap"));
    }
    for (e, xp, _, m) in &jobs {
        let xs = span(*xp, m * e.hidden);
        // the first output ending after xs starts is the only one that can overlap it first
        let i = spans.partition_point(|o| o.1 <= xs.0);
        if spans.get(i).is_some_and(|o| overlaps(*o, xs)) {
            return Err(PyValueError::new_err(
                "run_layer: an input overlaps an output",
            ));
        }
    }
    let o = clamped(threads, swiglu_limit);
    py.detach(move || {
        let mut outs: Vec<&mut [f32]> = jobs
            .iter()
            .map(|(e, _, op, m)| unsafe {
                std::slice::from_raw_parts_mut(*op as *mut f32, m * e.hidden)
            })
            .collect();
        let mut js: Vec<bk::Job> = jobs
            .iter()
            .zip(outs.iter_mut())
            .map(|((e, xp, _, m), out)| bk::Job {
                expert: e,
                x: unsafe { std::slice::from_raw_parts(*xp as *const f32, m * e.hidden) },
                m: *m,
                out,
            })
            .collect();
        bk::run_layer(&mut js, &o)
    })
    .map_err(kerr)?;
    drop(bufs);
    Ok(())
}

/// A plain linear layer y = x W^T (W [n, k]).
#[pyclass(name = "Linear", module = "brahma._native", frozen)]
struct PyLinear {
    inner: Arc<bk::Matrix>,
}

#[pymethods]
impl PyLinear {
    /// From FP32 rows w [n, k] at `dtype` (fp32 reads w in place; the others convert).
    #[staticmethod]
    fn from_rows(
        py: Python<'_>,
        w: &Bound<'_, PyAny>,
        n: usize,
        k: usize,
        dtype: &str,
    ) -> PyResult<Self> {
        let dt = bk::Dtype::parse(dtype).map_err(kerr)?;
        let s = store::<f32>(w, "w")?;
        let m = py
            .detach(move || bk::Matrix::from_f32(s, n, k, dt))
            .map_err(kerr)?;
        Ok(PyLinear { inner: Arc::new(m) })
    }

    /// From qkern's packed Q8 blocks (QLinear.q, QLinear.s), in place.
    #[staticmethod]
    fn from_q8(q: &Bound<'_, PyAny>, s: &Bound<'_, PyAny>, n: usize, k: usize) -> PyResult<Self> {
        let m = bk::Matrix::q8(store::<i8>(q, "q")?, store::<f32>(s, "s")?, n, k).map_err(kerr)?;
        Ok(PyLinear { inner: Arc::new(m) })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    /// out [M, n] = x [M, k] @ W^T, FP32, in place, the GIL released.
    #[pyo3(signature = (x, out, threads=1))]
    fn forward(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
        threads: usize,
    ) -> PyResult<()> {
        let (n, k) = (self.inner.n, self.inner.k);
        let b = io(x, out, k, n)?;
        let (w, xp, op, m, o) = (self.inner.clone(), b.x, b.out, b.m, opts(threads));
        py.detach(move || {
            let x = unsafe { std::slice::from_raw_parts(xp as *const f32, m * k) };
            let y = unsafe { std::slice::from_raw_parts_mut(op as *mut f32, m * n) };
            bk::linear(&w, x, m, y, &o)
        })
        .map_err(kerr)?;
        drop(b);
        Ok(())
    }
}

/// CPU features in use, the instructions each dtype's kernel runs, and versions.
#[pyfunction]
fn features(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let f = bk::Features::detect();
    d.set_item("features", f.names())?;
    d.set_item("hardware", bk::Features::hardware().names())?;
    let paths = PyDict::new(py);
    for (k, v) in f.paths() {
        paths.set_item(k, v)?;
    }
    d.set_item("paths", paths)?;
    d.set_item("arch", std::env::consts::ARCH)?;
    d.set_item("version", bk::VERSION)?;
    d.set_item("arith_revision", bk::ARITH_REVISION)?;
    Ok(d)
}

/// Run the built-in checks (every dtype's kernel against the generic form and a reference);
/// returns (ok, message).
fn gpu_dict<'py>(py: Python<'py>, d: &bk::device::DeviceInfo) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    o.set_item("id", format!("{}:{}", d.api, d.index))?;
    o.set_item("api", &d.api)?;
    o.set_item("name", &d.description)?;
    o.set_item("integrated", d.integrated)?;
    o.set_item("shares_host_memory", d.integrated && d.host_ptr)?;
    o.set_item("free_bytes", d.free)?;
    o.set_item("total_bytes", d.total)?;
    Ok(o)
}

/// The GPUs this build and machine have: [{id, api, name, integrated, shares_host_memory,
/// free_bytes, total_bytes}], and the backends compiled in under "compiled".
#[pyfunction]
fn gpu_devices(py: Python<'_>) -> PyResult<(Vec<Bound<'_, PyDict>>, String)> {
    let v = bk::device::devices()
        .iter()
        .map(|d| gpu_dict(py, d))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((v, bk::device::COMPILED.to_string()))
}

/// Sets the process's GPU for experts and engines built after: "auto", "cpu", "metal",
/// "vulkan", "cuda", "rocm" or "<api>:<index>". Returns the device, or None for the CPU.
#[pyfunction]
fn set_gpu<'py>(py: Python<'py>, spec: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    let g = py
        .detach(|| bk::device::set_default(spec))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    g.map(|g| gpu_dict(py, g.info())).transpose()
}

/// Whether this CPU runs brahma-expertd-fast (brahma/controlclient.py).
#[pyfunction]
fn fast_ggml() -> bool {
    bk::cpu::fast_ggml()
}

#[pyfunction]
fn self_check(py: Python<'_>) -> (bool, String) {
    match py.detach(bk::selfcheck::run) {
        Ok(msg) => (true, msg),
        Err(msg) => (false, msg),
    }
}

/// `rows` rows of `n` values of ggml type `t` (a GGUF tensor's type id) from `data`, as FP32
/// bytes [rows * n]. Any type ggml can read back (the K-quants, the IQ types, Q8_0, F16, BF16...).
#[pyfunction]
fn ggml_dequantize<'py>(
    py: Python<'py>,
    t: i32,
    data: &Bound<'py, PyAny>,
    rows: usize,
    n: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let buf = PyBuffer::<u8>::get(data)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "ggml_dequantize needs contiguous bytes",
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
    let out = py
        .detach(|| brahma_ggml_sys::try_dequantize(t, bytes, rows, n))
        .ok_or_else(|| {
            let what = brahma_ggml_sys::type_info(t).map_or(format!("type {t}"), |(name, ..)| name);
            PyValueError::new_err(format!(
                "{what}: {} bytes are not {rows} rows of {n} values",
                buf.len_bytes()
            ))
        })?;
    let raw = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 4) };
    Ok(PyBytes::new(py, raw))
}

/// `rows` rows of `n` FP32 values (bytes) quantized to ggml type `t`, as a GGUF file holds them
/// (tests write GGUF files with it). Types that need an importance matrix are refused.
#[pyfunction]
fn ggml_quantize<'py>(
    py: Python<'py>,
    t: i32,
    data: &Bound<'py, PyAny>,
    rows: usize,
    n: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let src = store::<f32>(data, "values")?;
    let blk = brahma_ggml_sys::type_info(t).map(|i| i.1);
    if blk.map_or(true, |b| n == 0 || n % b != 0) || src.len() != rows * n {
        return Err(PyValueError::new_err(format!(
            "ggml type {t}: can't quantize {} values as {rows}x{n}",
            src.len()
        )));
    }
    let q = py
        .detach(|| brahma_ggml_sys::quantize(t, src.as_slice(), rows, n))
        .ok_or_else(|| {
            PyValueError::new_err(format!("ggml type {t} needs an importance matrix"))
        })?;
    Ok(PyBytes::new(py, &q))
}

/// A ggml type id's (name, weights per block, bytes per block); None when it isn't a type ggml
/// reads back to FP32.
#[pyfunction]
fn ggml_type(t: i32) -> Option<(String, usize, usize)> {
    brahma_ggml_sys::type_info(t)
}

mod auth;
mod chats;
mod dataplane;
mod engine;
mod hashring;
mod meshprofile;
mod netplace;
mod nettwin;
mod pages;
mod plugins;
mod policy;
mod precision;
mod pyjson;
mod routestats;
mod routing;
mod sampling;
mod senses;
mod telemetry;
mod tokenizer;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    chats::register(m)?;
    senses::register(m)?;
    auth::register(m)?;
    pages::register(m)?;
    dataplane::register(m)?;
    engine::register(m)?;
    hashring::register(m)?;
    meshprofile::register(m)?;
    netplace::register(m)?;
    nettwin::register(m)?;
    plugins::register(m)?;
    policy::register(m)?;
    precision::register(m)?;
    routing::register(m)?;
    routestats::register(m)?;
    sampling::register(m)?;
    telemetry::register(m)?;
    tokenizer::register(m)?;
    m.add_class::<PyExpert>()?;
    m.add_class::<PyLinear>()?;
    m.add_function(wrap_pyfunction!(run_layer, m)?)?;
    m.add_function(wrap_pyfunction!(features, m)?)?;
    m.add_function(wrap_pyfunction!(self_check, m)?)?;
    m.add_function(wrap_pyfunction!(fast_ggml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_devices, m)?)?;
    m.add_function(wrap_pyfunction!(set_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(ggml_dequantize, m)?)?;
    m.add_function(wrap_pyfunction!(ggml_type, m)?)?;
    m.add_function(wrap_pyfunction!(ggml_quantize, m)?)?;
    m.add("__version__", bk::VERSION)?;
    m.add("QB", bk::kq8::QB)?;
    m.add("RG", bk::kq8::RG)?;
    Ok(())
}
