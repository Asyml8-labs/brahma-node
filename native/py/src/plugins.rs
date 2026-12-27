// SPDX-License-Identifier: AGPL-3.0-only
//! The skill packs (brahma-dataplane `plugins`) for the draft read-ahead (dashboard.py).

use brahma_dataplane::plugins::Plugins;
use pyo3::prelude::*;
use std::path::PathBuf;

/// The rules of every plugin mode on for `surface` ("chat", "bot" or "code"), one text each.
#[pyfunction]
fn plugin_modes(py: Python<'_>, home: PathBuf, surface: &str) -> Vec<String> {
    py.detach(|| Plugins::from_env(&home).modes(surface))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plugin_modes, m)?)
}
