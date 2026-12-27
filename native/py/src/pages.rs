// SPDX-License-Identifier: AGPL-3.0-only
//! The node's pages (brahma-dataplane `pages`) for the listener that is still Python, a paired
//! phone's (brahma/phone.py). brahma/pages.py wraps these; the 127.0.0.1 port's front
//! (dashfront.rs) and the team listener (teamfront.rs) serve the same pages themselves.

use brahma_dataplane::pages;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// `render_page(path, answer_json)`: GET `path` as (status, content type, body, no_store,
/// location), or None when `path` is not a page or one of the pages' files. `answer_json` is
/// what the front gets from `GET /api/pagefacts`: {"redirect": where} or {"facts": {...}}.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn render_page<'py>(
    py: Python<'py>,
    path: &str,
    answer_json: &str,
) -> PyResult<Option<(u16, &'static str, Bound<'py, PyBytes>, bool, Option<String>)>> {
    let answer: serde_json::Value = serde_json::from_str(answer_json)
        .map_err(|e| PyValueError::new_err(format!("page facts: {e}")))?;
    let got = py.detach(|| pages::get(path, &answer));
    Ok(got.map(|r| {
        (
            r.status,
            r.ctype,
            PyBytes::new(py, &r.body),
            r.no_store,
            r.location,
        )
    }))
}

/// `page_file(path)`: one of the fixed files (the app's manifest and icons, the globe's script
/// and map) as (content type, bytes), or None.
#[pyfunction]
fn page_file<'py>(py: Python<'py>, path: &str) -> Option<(&'static str, Bound<'py, PyBytes>)> {
    pages::file(path).map(|(ctype, b)| (ctype, PyBytes::new(py, &b)))
}

/// `page_route(path)`: "public", "file", "missing", "page", or None (not served by the pages).
#[pyfunction]
fn page_route(path: &str) -> Option<&'static str> {
    Some(match pages::route(path)? {
        pages::Route::Public => "public",
        pages::Route::File => "file",
        pages::Route::Missing => "missing",
        pages::Route::Page(_) => "page",
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(render_page, m)?)?;
    m.add_function(wrap_pyfunction!(page_file, m)?)?;
    m.add_function(wrap_pyfunction!(page_route, m)?)?;
    Ok(())
}
