// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.HashRing` and `stable_hash64` (brahma-dataplane `hashring`): the node's ring of
//! members by capacity (hexastore rows) and its expert ring, the prefix mesh's holders. No logic
//! here: the ring is the one the binary builds.

use std::collections::BTreeMap;

use brahma_dataplane::hashring as hr;
use pyo3::exceptions::{PyLookupError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

#[pyclass(name = "HashRing", module = "brahma._native")]
pub struct HashRing(hr::HashRing);

fn empty() -> PyErr {
    PyLookupError::new_err("hash ring is empty")
}

#[pymethods]
impl HashRing {
    #[new]
    #[pyo3(signature = (nodes=None))]
    fn new(nodes: Option<BTreeMap<i64, f64>>) -> Self {
        HashRing(hr::HashRing::new(nodes.unwrap_or_default()))
    }

    /// node id -> capacity (a copy)
    #[getter]
    fn nodes(&self) -> BTreeMap<i64, f64> {
        self.0.nodes.clone()
    }

    #[getter]
    fn min_vnodes(&self) -> usize {
        hr::HashRing::MIN_VNODES
    }

    fn vnode_count(&self, capacity: f64) -> usize {
        hr::HashRing::vnode_count(capacity)
    }

    fn set_nodes(&mut self, nodes: BTreeMap<i64, f64>) {
        self.0.set_nodes(nodes);
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn lookup(&self, key: &str) -> PyResult<i64> {
        self.0.lookup(key).ok_or_else(empty)
    }

    /// The first `n` distinct owners walking clockwise (replicas).
    fn lookup_n(&self, key: &str, n: usize) -> PyResult<Vec<i64>> {
        if self.0.nodes.is_empty() {
            return Err(empty());
        }
        Ok(self.0.lookup_n(key, n))
    }

    fn ownership(&self) -> BTreeMap<i64, f64> {
        self.0.ownership()
    }

    fn fingerprint(&self) -> String {
        self.0.fingerprint()
    }

    fn __repr__(&self) -> String {
        format!("HashRing({} nodes, {})", self.0.len(), self.0.fingerprint())
    }
}

/// BLAKE2b-64 of a str (UTF-8) or bytes, big-endian: the same on every machine.
#[pyfunction]
fn stable_hash64(key: &Bound<'_, PyAny>) -> PyResult<u64> {
    if let Ok(s) = key.cast::<PyString>() {
        return Ok(hr::stable_hash64(s.to_str()?));
    }
    if let Ok(b) = key.cast::<PyBytes>() {
        return Ok(hr::stable_hash64_bytes(b.as_bytes()));
    }
    Err(PyTypeError::new_err("stable_hash64 takes str or bytes"))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HashRing>()?;
    m.add_function(wrap_pyfunction!(stable_hash64, m)?)?;
    Ok(())
}
