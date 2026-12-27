// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.plan_precision`: a node's expert kernel precision plan (brahma-dataplane
//! `precision`). The node passes what only it knows (its hosted set's RAM, the kernel costs it
//! measured on this host, whether it has served) and applies the plan.

use brahma_dataplane::precision::{self as pr, Costs, Inputs, Mode, Outcome};
use brahma_dataplane::store::Precision;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// (fp32 row, fp16 row, reload, bf16 row, (int8 row, int8 reload)), in seconds.
type CostArgs = (f64, f64, f64, f64, Option<(f64, f64)>);

fn prec(s: &str) -> PyResult<Precision> {
    Precision::parse(s).map_err(|e| PyValueError::new_err(e.0))
}

/// -> `{"precision", "locked", "slots", "reason", "ggml"}`, or `{"need": [...]}`: the kernel
/// costs to measure ("fp", "bf16", "int8") before asking again with `costs` =
/// `(fp32_row, fp16_row, reload, bf16_row, int8)`, int8 a (row, reload) pair or None.
#[pyfunction]
#[pyo3(signature = (mode, locked, current, budget_mb, hosted_units, expert_mb, exact, hidden, ffn,
                    native, costs = None))]
#[allow(clippy::too_many_arguments)]
fn plan_precision<'py>(
    py: Python<'py>,
    mode: &str,
    locked: bool,
    current: &str,
    budget_mb: f64,
    hosted_units: f64,
    expert_mb: f64,
    exact: &str,
    hidden: usize,
    ffn: usize,
    native: bool,
    costs: Option<CostArgs>,
) -> PyResult<Bound<'py, PyDict>> {
    let i = Inputs {
        mode: Mode::parse(mode).map_err(PyValueError::new_err)?,
        locked,
        current: prec(current)?,
        budget_mb,
        hosted_units,
        expert_mb,
        exact: prec(exact)?,
        hidden,
        ffn,
        native,
        costs: costs.map(|(fp32_row, fp16_row, reload, bf16_row, int8)| Costs {
            fp32_row,
            fp16_row,
            reload,
            bf16_row,
            int8,
        }),
    };
    let d = PyDict::new(py);
    match pr::plan(&i) {
        Outcome::Need(need) => d.set_item("need", need)?,
        Outcome::Plan(p) => {
            d.set_item("precision", p.precision.name())?;
            d.set_item("locked", p.locked)?;
            d.set_item("slots", p.slots)?;
            d.set_item("reason", p.reason)?;
            d.set_item("ggml", p.ggml)?;
        }
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_precision, m)?)
}
