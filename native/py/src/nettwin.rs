// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.NetTwin`: the learned path-latency model (brahma-dataplane `nettwin`). The node
//! trains it every NETTWIN_TRAIN_EVERY_S from its member table and the call latencies its Router
//! timed (`train`, run off the event loop: the training releases the GIL and holds no lock the
//! loop waits on), then pushes the predictions into the Router (`sync`).

use std::collections::BTreeMap;
use std::sync::Mutex;

use brahma_dataplane::nettwin as nt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

use crate::pyjson::{to_py, to_value};
use crate::routing::Router;

#[pyclass(name = "NetTwin", module = "brahma._native", frozen)]
pub struct NetTwin(Mutex<nt::NetTwin>);

fn parse_mode(s: &str) -> PyResult<nt::Mode> {
    nt::Mode::parse(s).ok_or_else(|| PyValueError::new_err(format!("latency model mode {s:?}")))
}

impl NetTwin {
    fn with<R>(&self, f: impl FnOnce(&mut nt::NetTwin) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

#[pymethods]
impl NetTwin {
    /// `mode`: auto (meshes of more than NETTWIN_MIN_NODES members), on, off.
    #[new]
    #[pyo3(signature = (mode="auto", seed=0))]
    fn new(mode: &str, seed: i64) -> PyResult<Self> {
        Ok(NetTwin(Mutex::new(nt::NetTwin::new(
            parse_mode(mode)?,
            seed,
        ))))
    }

    /// One training round over `members` (node id -> member record) and the latencies `router`
    /// timed; nothing when a mesh of this size trains no model. -> whether a round ran.
    fn train(
        &self,
        py: Python<'_>,
        me: i64,
        members: &Bound<'_, PyAny>,
        router: &Bound<'_, Router>,
    ) -> PyResult<bool> {
        let members: BTreeMap<i64, Value> = match to_value(members)? {
            Value::Object(m) => m
                .into_iter()
                .filter_map(|(k, v)| Some((k.parse().ok()?, v)))
                .collect(),
            _ => return Err(PyValueError::new_err("members: a dict")),
        };
        let Some(mut tw) = self.with(|t| {
            t.size = members.len();
            t.wanted(t.size).then(|| t.clone())
        }) else {
            return Ok(false);
        };
        let snap = router
            .get()
            .with(|r, now| nt::snapshot(me, &members, Some(&nt::RouterLive { router: r, now })));
        let tw = py.detach(move || {
            tw.fit(&snap);
            tw
        });
        self.with(|t| {
            let mode = t.mode;
            *t = tw;
            t.mode = mode;
        });
        Ok(true)
    }

    /// Push the predictions for `ids` into `router` (Router.set_twin), or that the model is off.
    fn sync(&self, router: &Bound<'_, Router>, ids: Vec<i64>) {
        let (active, rows) = self.with(|t| t.twin_rows(ids));
        router.get().with(|r, _| r.set_twin(active, rows));
    }

    fn wanted(&self, size: usize) -> bool {
        self.with(|t| t.wanted(size))
    }

    /// (ms, jitter ms) for a call to nid while the model is in use.
    fn predict(&self, nid: i64) -> Option<(f64, f64)> {
        self.with(|t| t.predict(nid))
    }

    #[pyo3(signature = (limit=32))]
    fn stats<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.with(|t| t.stats(limit)))
    }

    #[getter]
    fn active(&self) -> bool {
        self.with(|t| t.active())
    }

    #[getter]
    fn get_mode(&self) -> &'static str {
        self.with(|t| t.mode.name())
    }

    #[setter]
    fn set_mode(&self, m: &str) -> PyResult<()> {
        let m = parse_mode(m)?;
        self.with(|t| t.mode = m);
        Ok(())
    }

    /// Members in the mesh at the last round.
    #[getter]
    fn get_size(&self) -> usize {
        self.with(|t| t.size)
    }

    #[setter]
    fn set_size(&self, n: usize) {
        self.with(|t| t.size = n)
    }

    /// node id -> (ms, jitter ms) from the last round, in use or not.
    #[getter]
    fn preds(&self) -> BTreeMap<i64, (f64, f64)> {
        self.with(|t| t.preds.clone())
    }

    #[getter]
    fn rounds(&self) -> u64 {
        self.with(|t| t.rounds)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NetTwin>()?;
    m.add("NETTWIN_TRAIN_EVERY_S", nt::TRAIN_EVERY_S)?;
    m.add("NETTWIN_MIN_NODES", nt::MIN_NODES)?;
    m.add("NETTWIN_MIN_MEASURED", nt::MIN_MEASURED)?;
    Ok(())
}
