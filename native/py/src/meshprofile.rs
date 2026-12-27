// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.MeshProfile`: the mesh profile's decision and hold (brahma-dataplane
//! `meshprofile`), fed by the node's loop with its view and the time (time.monotonic()); the node
//! applies the settings and starts the coordinator's top-up and retires (node.py
//! `_mesh_profile_update`). `Profile`: one decision, read-only.

use std::sync::Mutex;

use brahma_dataplane::meshprofile as mp;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;

use crate::pyjson::{to_py, to_value};

#[pyclass(name = "Profile", module = "brahma._native", frozen, get_all)]
pub struct Profile {
    kind: String,
    peers: Vec<i64>,
    far: Vec<i64>,
    zones: usize,
    replicas: usize,
    spread: bool,
}

impl From<&mp::Profile> for Profile {
    fn from(p: &mp::Profile) -> Self {
        Profile {
            kind: p.kind.name().to_string(),
            peers: p.peers.clone(),
            far: p.far.clone(),
            zones: p.zones,
            replicas: p.replicas,
            spread: p.spread,
        }
    }
}

#[pyclass(name = "MeshProfile", module = "brahma._native", frozen)]
pub struct MeshProfile(Mutex<mp::MeshProfile>);

fn view(v: &Bound<'_, PyAny>) -> PyResult<mp::View> {
    Ok(mp::View::from_json(&to_value(v)?))
}

impl MeshProfile {
    fn with<R>(&self, f: impl FnOnce(&mut mp::MeshProfile) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

#[pymethods]
impl MeshProfile {
    /// `cfg`: the node's settings (the two the profile may set are read); `view`: {"me",
    /// "members", "zone_rtt_ms", "wire_policy", "other"}.
    #[new]
    fn new(cfg: &Bound<'_, PyAny>, view_: &Bound<'_, PyAny>, now: f64) -> PyResult<Self> {
        let auto = mp::auto_of(&to_value(cfg)?);
        Ok(MeshProfile(Mutex::new(mp::MeshProfile::new(
            auto,
            &view(view_)?,
            now,
        ))))
    }

    /// Decide again. -> {"kind", "settings", "top_up"} when a profile was applied, else None.
    fn update<'py>(
        &self,
        py: Python<'py>,
        view_: &Bound<'py, PyAny>,
        now: f64,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let v = view(view_)?;
        let Some((a, settings)) = self.with(|p| p.update(&v, now).map(|a| (a, p.settings())))
        else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("old", a.old.kind.name())?;
        d.set_item("kind", a.new.kind.name())?;
        d.set_item("settings", to_py(py, &Value::Object(settings))?)?;
        d.set_item("top_up", a.top_up)?;
        Ok(Some(d))
    }

    /// The node's settings under the current profile, for those left on auto.
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &Value::Object(self.with(|p| p.settings())))
    }

    /// Some(settled) when a surplus copy is due for retiring now (settled: any surplus copy, else
    /// only one on a host over its room); `ready`: this node assigns experts; `busy`: the last
    /// retire still runs.
    fn retire_due(&self, now: f64, ready: bool, busy: bool) -> Option<bool> {
        self.with(|p| p.retire_due(now, ready, busy))
    }

    /// A retire that was started completed.
    fn retired_one(&self) {
        self.with(|p| p.retired_one())
    }

    fn hold_s(&self, now: f64) -> f64 {
        self.with(|p| p.hold_s(now))
    }

    fn stats<'py>(&self, py: Python<'py>, now: f64) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.with(|p| p.stats(now)))
    }

    /// The applied profile.
    #[getter]
    fn current(&self) -> Profile {
        self.with(|p| Profile::from(&p.current))
    }

    /// The latest decision, applied or not.
    #[getter]
    fn last(&self) -> Profile {
        self.with(|p| Profile::from(&p.last))
    }

    /// The decision waiting out its hold, if any.
    #[getter]
    fn pending(&self) -> Option<Profile> {
        self.with(|p| p.pending.as_ref().map(Profile::from))
    }

    #[getter]
    fn applied(&self) -> u64 {
        self.with(|p| p.applied)
    }

    #[getter]
    fn retired(&self) -> u64 {
        self.with(|p| p.retired)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Profile>()?;
    m.add_class::<MeshProfile>()?;
    m.add("MESH_HOLD_S", mp::HOLD_S)?;
    m.add("MESH_TICK_S", mp::TICK_S)?;
    m.add("MESH_RETIRE_AFTER_S", mp::RETIRE_AFTER_S)?;
    Ok(())
}
