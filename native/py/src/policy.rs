// SPDX-License-Identifier: AGPL-3.0-only
//! `CoordPolicy`: the coordinator's placement policy (brahma-dataplane's policy.rs) in process,
//! answering its read-only ops (`coord_homes`, `coord_exclude`, `coord_graph`, `coord_plan`,
//! `coord_anchor`, `coord_surplus`: coordinator/placer.rs `query`) over routes the caller gives. The front's
//! coordinator answers the same ops from its own registry; this is for tools and tests that run
//! the node's planners without a front (tests/routekit.py).

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

use brahma_dataplane::coordinator::placer;
use brahma_dataplane::policy::Policy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

fn parse(s: &str) -> PyResult<Value> {
    serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("bad JSON: {e}")))
}

#[pyclass(module = "brahma._native", name = "CoordPolicy", frozen)]
pub struct CoordPolicy {
    inner: Mutex<Policy>,
}

#[pymethods]
impl CoordPolicy {
    #[new]
    fn new(me: i64) -> Self {
        CoordPolicy {
            inner: Mutex::new(Policy::new(me)),
        }
    }

    /// Apply a `coord_policy` push (JSON). -> whether the members changed.
    fn update(&self, push: &str) -> PyResult<bool> {
        let p = parse(push)?;
        Ok(self.inner.lock().unwrap().update(&p))
    }

    /// Answer a read-only policy op (JSON request) over `routes` (JSON: expert -> [version, live
    /// hosts, home]); `busy`: experts moving or with a suspect copy. -> the JSON answer.
    #[pyo3(signature = (op, req, routes, busy = Vec::new()))]
    fn query(&self, op: &str, req: &str, routes: &str, busy: Vec<String>) -> PyResult<String> {
        let req = parse(req)?;
        let mut live: placer::Live = BTreeMap::new();
        if let Value::Object(m) = parse(routes)? {
            for (e, r) in m {
                let v = r.get(0).and_then(Value::as_u64).unwrap_or(0);
                let hs = r
                    .get(1)
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_i64).collect())
                    .unwrap_or_default();
                live.insert(e, (v, hs, r.get(2).and_then(Value::as_i64)));
            }
        }
        let pol = self.inner.lock().unwrap();
        let busy: HashSet<String> = busy.into_iter().collect();
        let out = placer::query(&pol, &live, &busy, op, &req)
            .ok_or_else(|| PyValueError::new_err(format!("no policy op {op}")))?;
        Ok(out.to_string())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoordPolicy>()
}
