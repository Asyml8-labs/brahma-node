// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.SensesClient`: how Python reaches the senses host (brahma-dataplane
//! `senses::client`), for the CLI, the updater and the generation service; brahma/senses/client.py
//! wraps it. The node's front has a client of its own. Values cross as JSON text, and every call
//! releases the GIL while it waits.

use std::sync::Mutex;
use std::time::Duration;

use brahma_dataplane::senses::client as sc;
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;

create_exception!(
    _native,
    SensesError,
    PyRuntimeError,
    "The senses host refused, is not running or did not answer."
);

fn err(e: sc::Error) -> PyErr {
    SensesError::new_err(e.message().to_owned())
}

fn parse(text: &str) -> PyResult<Value> {
    serde_json::from_str(text).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn seconds(s: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(s).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(name = "SensesClient", module = "brahma._native", frozen)]
pub struct SensesClient {
    client: sc::Client,
    /// how long to wait for a host that is not running; None never starts one
    wait: Option<Duration>,
}

#[pymethods]
impl SensesClient {
    /// `launch`: `{"home", "exe", "args", "env"}` as JSON.
    #[new]
    fn new(launch: &str, autostart: bool) -> PyResult<Self> {
        let launch = serde_json::from_str::<sc::Launch>(launch)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(SensesClient {
            client: sc::Client::new(launch),
            wait: autostart.then_some(sc::START_WAIT),
        })
    }

    fn running(&self, py: Python<'_>) -> bool {
        py.detach(|| self.client.running())
    }

    fn call(&self, py: Python<'_>, op: &str, args: &str, timeout: f64) -> PyResult<String> {
        let (args, timeout) = (parse(args)?, seconds(timeout)?);
        let r = py.detach(|| self.client.call(op, &args, timeout, self.wait));
        r.map(|v| v.to_string()).map_err(err)
    }

    /// The host's events, as JSON.
    fn events(&self, py: Python<'_>) -> PyResult<SensesEvents> {
        let r = py.detach(|| self.client.events(self.wait));
        r.map(|e| SensesEvents(Mutex::new(e))).map_err(err)
    }
}

#[pyclass(module = "brahma._native", frozen)]
pub struct SensesEvents(Mutex<sc::Events>);

#[pymethods]
impl SensesEvents {
    fn __iter__(me: PyRef<'_, Self>) -> PyRef<'_, Self> {
        me
    }

    fn __next__(&self, py: Python<'_>) -> Option<String> {
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).next())
            .map(|v| v.to_string())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SensesError", m.py().get_type::<SensesError>())?;
    m.add_class::<SensesClient>()
}
