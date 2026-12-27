// SPDX-License-Identifier: AGPL-3.0-only
//! The node's report (brahma-dataplane `telemetry`): `telemetry_report(parts, view)` assembles it
//! from the node's parts (JSON) and this process's host facts, in a view ("full", "peer",
//! "untrusted"); `telemetry_view(report, view)` trims an assembled one.

use brahma_dataplane::telemetry as tm;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

use crate::routestats::to_py;

fn parse(s: &str) -> PyResult<Value> {
    serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("bad JSON: {e}")))
}

fn in_view<'py>(py: Python<'py>, t: &Value, view: &str) -> PyResult<Bound<'py, PyAny>> {
    let v = tm::view(t, view)
        .ok_or_else(|| PyValueError::new_err(format!("no telemetry view {view:?}")))?;
    to_py(py, &v)
}

/// The report from `parts` (JSON), with this process's pid, RSS and CPU, in `view`.
#[pyfunction]
#[pyo3(signature = (parts, view="full"))]
fn telemetry_report<'py>(py: Python<'py>, parts: &str, view: &str) -> PyResult<Bound<'py, PyAny>> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let t = tm::assemble(&parse(parts)?, &tm::host(), now);
    in_view(py, &t, view)
}

/// An assembled report (JSON) in `view`.
#[pyfunction]
fn telemetry_view<'py>(py: Python<'py>, report: &str, view: &str) -> PyResult<Bound<'py, PyAny>> {
    in_view(py, &parse(report)?, view)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(telemetry_report, m)?)?;
    m.add_function(wrap_pyfunction!(telemetry_view, m)?)?;
    Ok(())
}
