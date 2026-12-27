// SPDX-License-Identifier: AGPL-3.0-only
//! Network figures for placement and routing (brahma-dataplane `netplace`): `net_sane_ms`,
//! `net_compact`, `net_carry_full_probe`, `net_bandwidth_mb_s`.

use brahma_dataplane::netplace as np;
use pyo3::prelude::*;
use serde_json::Value;

use crate::pyjson::{to_py, to_value};

/// A round trip in ms, or None if it is missing, not a number, or out of range.
#[pyfunction]
fn net_sane_ms(v: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    Ok(np::sane_ms(Some(&to_value(v)?)))
}

/// The bounded numeric part of a netprobe summary or of a peer's claim.
#[pyfunction]
fn net_compact<'py>(py: Python<'py>, summary: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    to_py(py, &Value::Object(np::compact(&to_value(summary)?)))
}

/// A light refresh with the boot probe's bandwidth and hops carried over.
#[pyfunction]
fn net_carry_full_probe<'py>(
    py: Python<'py>,
    prev: &Bound<'py, PyAny>,
    new: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    to_py(py, &np::carry_full_probe(&to_value(prev)?, &to_value(new)?))
}

/// The smaller of down and up (MB/s), or None.
#[pyfunction]
fn net_bandwidth_mb_s(net: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    Ok(np::bandwidth_mb_s(&to_value(net)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(net_sane_ms, m)?)?;
    m.add_function(wrap_pyfunction!(net_compact, m)?)?;
    m.add_function(wrap_pyfunction!(net_carry_full_probe, m)?)?;
    m.add_function(wrap_pyfunction!(net_bandwidth_mb_s, m)?)?;
    Ok(())
}
