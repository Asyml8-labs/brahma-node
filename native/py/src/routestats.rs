// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.RoutingStats` and `RoutingRecorder`: the token node's routing statistics
//! (brahma-dataplane `routestats`: the counts, the sampled top-k sets, the export the coordinator
//! merges, the routing profile files). `load_routing_profile(path)` and `CALIBRATION_PROMPTS`.
//!
//! A forward pass records through `stats.recorder()`: `on_layer(layer, ids)` per routed layer
//! (ids: a [tokens, k] integer array, a CPU torch tensor (read through its `.numpy()` view), or
//! a list of ints for one token), then `done()`. The ids are copied in one call; folding them in
//! runs with the GIL released.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use brahma_dataplane::routestats as rs;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::IntoPyObjectExt;
use serde_json::Value;

/// A JSON value as Python objects.
pub(crate) fn to_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    match v {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(b) => b.into_bound_py_any(py),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.into_bound_py_any(py),
            (_, Some(u)) => u.into_bound_py_any(py),
            _ => n.as_f64().unwrap_or(f64::NAN).into_bound_py_any(py),
        },
        Value::String(s) => s.into_bound_py_any(py),
        Value::Array(a) => {
            let items = a
                .iter()
                .map(|x| to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
        Value::Object(m) => {
            let d = PyDict::new(py);
            for (k, x) in m {
                d.set_item(k, to_py(py, x)?)?;
            }
            Ok(d.into_any())
        }
    }
}

fn buffer<T: Element + Copy + Into<i64>>(
    obj: &Bound<'_, PyAny>,
) -> Option<PyResult<(Vec<usize>, Vec<i64>)>> {
    let b = PyBuffer::<T>::get(obj).ok()?;
    let shape = b.shape().to_vec();
    Some(
        b.to_vec(obj.py())
            .map(|v| (shape, v.into_iter().map(Into::into).collect())),
    )
}

/// Integer ids and their shape from a buffer (int64, int32, int16 or uint8), an object with a
/// `.numpy()` view (a CPU torch tensor), or a (nested) list of ints.
fn ids_of(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<i64>)> {
    let from_buffer = |o: &Bound<'_, PyAny>| {
        buffer::<i64>(o)
            .or_else(|| buffer::<i32>(o))
            .or_else(|| buffer::<i16>(o))
            .or_else(|| buffer::<u8>(o))
    };
    if let Some(r) = from_buffer(obj) {
        return r;
    }
    if obj.hasattr("numpy")? {
        // a torch tensor: its CPU copy's numpy view (`cpu()` is the tensor itself on the CPU)
        let host = if obj.hasattr("cpu")? {
            obj.call_method0("cpu")?
        } else {
            obj.clone()
        };
        if let Some(r) = from_buffer(&host.call_method0("numpy")?) {
            return r;
        }
    }
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        return Ok((vec![v.len()], v));
    }
    if let Ok(v) = obj.extract::<Vec<Vec<i64>>>() {
        let k = v.first().map_or(0, Vec::len);
        if v.iter().any(|r| r.len() != k) {
            return Err(PyValueError::new_err("ids: rows of different lengths"));
        }
        return Ok((vec![v.len(), k], v.concat()));
    }
    Err(PyValueError::new_err(
        "ids: expected an integer array, a CPU tensor or a list of ints",
    ))
}

#[pyclass(name = "RoutingStats", module = "brahma._native", frozen)]
pub struct RoutingStats(Arc<Mutex<rs::RoutingStats>>);

impl RoutingStats {
    fn lock(&self) -> std::sync::MutexGuard<'_, rs::RoutingStats> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[pymethods]
impl RoutingStats {
    #[new]
    #[pyo3(signature = (layers, experts, max_mb=32.0, half_life=200_000, enabled=true, edges_per_layer=rs::EDGES_PER_LAYER, seed=None))]
    fn new(
        layers: usize,
        experts: usize,
        max_mb: f64,
        half_life: u64,
        enabled: bool,
        edges_per_layer: usize,
        seed: Option<u64>,
    ) -> Self {
        RoutingStats(Arc::new(Mutex::new(rs::RoutingStats::new(
            layers,
            experts,
            max_mb,
            half_life,
            enabled,
            edges_per_layer,
            seed,
        ))))
    }

    /// One forward pass's recorder, or None when recording is off.
    fn recorder(&self) -> Option<RoutingRecorder> {
        let (pass, experts) = {
            let s = self.lock();
            (s.pass()?, s.experts)
        };
        Some(RoutingRecorder {
            stats: self.0.clone(),
            experts,
            pass,
        })
    }

    /// Record `path`: [tokens, len(layers), k] expert ids, one row per token.
    fn add(&self, py: Python<'_>, layers: Vec<i64>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        let (shape, ids) = ids_of(path)?;
        if shape.len() != 3 || shape[1] != layers.len() {
            return Err(PyValueError::new_err(
                "path: expected [tokens, len(layers), k]",
            ));
        }
        let me = self.0.clone();
        py.detach(move || {
            let mut s = me.lock().unwrap_or_else(|p| p.into_inner());
            s.add(&layers, &ids, shape[0], shape[2]);
        });
        Ok(())
    }

    fn flush(&self, py: Python<'_>) {
        let me = self.0.clone();
        py.detach(move || me.lock().unwrap_or_else(|p| p.into_inner()).flush());
    }

    fn reset(&self) {
        self.lock().reset();
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.lock().summary())
    }

    /// The export the coordinator merges (op `routing_stats`), or `{"on": False}`.
    #[pyo3(signature = (max_pairs=rs::MAX_PAIRS_PER_LAYER))]
    fn export<'py>(&self, py: Python<'py>, max_pairs: usize) -> PyResult<Bound<'py, PyAny>> {
        let me = self.0.clone();
        let v = py.detach(move || {
            me.lock()
                .unwrap_or_else(|p| p.into_inner())
                .export(max_pairs)
        });
        to_py(py, &v)
    }

    /// Save the activation counts as a routing profile. -> whether a file was written.
    fn save_profile(&self, py: Python<'_>, path: PathBuf) -> bool {
        let me = self.0.clone();
        py.detach(move || {
            let snap = me.lock().unwrap_or_else(|p| p.into_inner()).snapshot();
            rs::save_profile(&path, snap.as_ref())
        })
    }

    #[getter]
    fn enabled(&self) -> bool {
        self.lock().enabled
    }

    #[getter]
    fn cross_layer(&self) -> bool {
        self.lock().cross().is_some()
    }

    #[getter]
    fn seen(&self) -> u64 {
        self.lock().seen
    }

    #[getter]
    fn tokens(&self) -> f64 {
        self.lock().tokens
    }

    #[getter]
    fn mb(&self) -> f64 {
        self.lock().mb()
    }
}

#[pyclass(name = "RoutingRecorder", module = "brahma._native")]
pub struct RoutingRecorder {
    stats: Arc<Mutex<rs::RoutingStats>>,
    experts: usize,
    pass: rs::Pass,
}

#[pymethods]
impl RoutingRecorder {
    /// Layer `layer`'s router choices: [tokens, k] expert ids (one token: a flat list).
    fn on_layer(&mut self, layer: i64, ids: &Bound<'_, PyAny>) -> PyResult<()> {
        let (shape, v) = ids_of(ids)?;
        let (t, k) = match shape.as_slice() {
            [t, k] => (*t, *k),
            [k] => (1, *k),
            _ => return Ok(()), // not one row per token: not a router's choice
        };
        self.pass.on_layer(self.experts, layer, t, k, &v);
        Ok(())
    }

    /// Fold the pass into the statistics.
    fn done(&mut self, py: Python<'_>) {
        let pass = std::mem::take(&mut self.pass);
        let stats = self.stats.clone();
        py.detach(move || {
            stats
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .add_pass(&pass)
        });
    }
}

/// A routing profile's `"<layer>.<expert>"` -> count, or None for a missing or bad file.
#[pyfunction]
fn load_routing_profile<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyAny>> {
    match py.detach(move || rs::load_profile(&path)) {
        Some(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(k, v)?;
            }
            Ok(d.into_any())
        }
        None => Ok(py.None().into_bound(py)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RoutingStats>()?;
    m.add_class::<RoutingRecorder>()?;
    m.add_function(wrap_pyfunction!(load_routing_profile, m)?)?;
    m.add("CALIBRATION_PROMPTS", rs::CALIBRATION_PROMPTS.to_vec())?;
    Ok(())
}
