// SPDX-License-Identifier: AGPL-3.0-only
//! Python bindings of brahma-dataplane: the per-layer fan-out (`DataPlane.dispatch_layer`) and
//! the helpers the interop tests compare with Python (`ca_fingerprint`, `quant_*`).
//!
//! `dispatch_layer` releases the GIL for the whole layer: encoding the rows, every host's call,
//! hedging and decoding the answers run on this module's Tokio runtime while the interpreter (the
//! token engine, other chats) keeps going. Call it from a worker thread
//! (`await asyncio.to_thread(dp.dispatch_layer, ...)`), not on the event loop's thread.
//!
//! `DataPlane.plan` makes a `Direct`: the Rust engine (`Engine.forward(direct=...)`) sends a
//! pass's remote experts through the same `DataPlane` from its own thread, with no Python per
//! layer. A `Direct` is a brahma-dataplane `MeshRemote` (meshremote.rs, the same fan-out the
//! front's own token loop uses) over the node's `Router` and `Hedger`, tried once per layer: a
//! layer with an expert it has no fresh allowed route for, or any item not answered OK, goes to
//! the Python executor (which fetches the route). What each direct layer did is kept for Python
//! to book (`Direct.drain`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::client::{DataPlane as Dp, Host, Item, LayerRequest, Trust};
use brahma_dataplane::meshremote::{self as mr, MeshHost, MeshRemote};
use brahma_dataplane::{client, meshca, quant};

use crate::routing::{Hedger, Router};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rustls_pki_types::CertificateDer;

/// The client and the runtime its calls run on, shared by `DataPlane` and the engine's `Direct`.
pub(crate) struct Plane {
    dp: Arc<Dp>,
    rt: tokio::runtime::Runtime,
}

#[pyclass(module = "brahma._native")]
struct DataPlane {
    p: Arc<Plane>,
}

impl DataPlane {
    fn client(&mut self) -> PyResult<&mut Dp> {
        Arc::get_mut(&mut self.p)
            .and_then(|p| Arc::get_mut(&mut p.dp))
            .ok_or_else(|| PyRuntimeError::new_err("set before the data plane is shared (Direct)"))
    }
}

fn host_of(t: HostTuple) -> Host {
    let (id, addr, quic, encoding, cert, session, max_bytes, via) = t;
    let trust = match cert {
        Some(der) => Trust::Pinned {
            cert: CertificateDer::from(der),
            session,
        },
        None => Trust::Lan,
    };
    Host {
        id,
        addr,
        trust,
        quic,
        encoding,
        hedge_ms: None,
        max_bytes: max_bytes.max(1),
        via,
    }
}

type CallTuple = (
    u32,
    f64,
    bool,
    usize,
    usize,
    Option<String>,
    bool,
    usize,
    Vec<usize>,
    Vec<usize>,
);

fn call_tuple(c: &client::CallRecord) -> CallTuple {
    (
        c.host,
        c.ms,
        c.hedge,
        c.items,
        c.ok,
        c.error.clone(),
        c.quic,
        c.bytes,
        c.idx.clone(),
        c.ok_idx.clone(),
    )
}

type ResTuple<'py> = (
    i32,
    u32,
    bool,
    bool,
    i32,
    Option<(Bound<'py, PyBytes>, i32)>,
);

fn res_tuple<'py>(py: Python<'py>, r: &client::ItemResult) -> ResTuple<'py> {
    let reply = r
        .reply
        .as_ref()
        .map(|t| (PyBytes::new(py, &t.data), t.encoding));
    (r.status, r.host, r.on_device, r.hedged, r.kernel, reply)
}

fn f32_bytes<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
    })
}

/// (out FP32 bytes, per item (status, host, on_device, hedged, kernel, reply), per call records)
type LayerResult<'py> = (Bound<'py, PyBytes>, Py<PyAny>, Py<PyAny>, bool);
/// (expert, first row, rows, routing version, host, alternates, keep the reply)
type ItemTuple = (String, usize, usize, u64, u32, Vec<u32>, bool);
// (id, addr, quic addr, encoding, pinned cert DER, session token, most FP32 row bytes per message,
// far peer id when addr is its leader's LAN port)
type HostTuple = (
    u32,
    String,
    Option<String>,
    i32,
    Option<Vec<u8>>,
    Option<String>,
    usize,
    Option<u32>,
);

#[pymethods]
impl DataPlane {
    #[new]
    #[pyo3(signature = (mesh_key=None, threads=2))]
    fn new(mesh_key: Option<String>, threads: usize) -> PyResult<Self> {
        let dp = Dp::new(mesh_key.as_deref()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(threads.max(1))
            .thread_name("brahma-dataplane")
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(DataPlane {
            p: Arc::new(Plane {
                dp: Arc::new(dp),
                rt,
            }),
        })
    }

    #[setter]
    fn set_use_quic(&mut self, on: bool) -> PyResult<()> {
        self.client()?.use_quic = on;
        Ok(())
    }

    /// --expert-frames: several items to a host go as one tensor.
    #[setter]
    fn set_send_frames(&mut self, on: bool) -> PyResult<()> {
        self.client()?.send_frames = on;
        Ok(())
    }

    #[getter]
    fn fingerprint(&self) -> Option<String> {
        self.p.dp.fingerprint().map(String::from)
    }

    /// One layer: `rows` is FP32 [R, hidden] (bytes), `items` (expert, first row, rows, routing
    /// version, host, alternates, keep), `hosts` (id, addr, quic addr, encoding, pinned cert DER,
    /// session, max FP32 bytes per message, via). `stop_after`: the straggler cut (0: off).
    /// `router`: its hosts count the calls as in flight while they run, and it gets each answered
    /// call's latency. `hedger`: each host's hedge deadline and the round's hedge budget come
    /// from it, and it books the round (without one, nothing is hedged). Returns (out bytes FP32 [R, hidden], [(status, host, on_device, hedged,
    /// kernel, reply)], [(host, ms, hedge, items, ok, error, quic, bytes, item indices, OK item
    /// indices)]). `reply` is (data bytes, encoding) of the answer for an item with `keep`, else
    /// None; and whether `stop_after` cut the layer. Status -1: transport error, -2: no answer.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (layer, hidden, rows, items, hosts, deadline_s=20.0, source_shard=0, source_board=0, stop_after=0.0, router=None, hedger=None))]
    fn dispatch_layer<'py>(
        &self,
        py: Python<'py>,
        layer: u32,
        hidden: usize,
        rows: &[u8],
        items: Vec<ItemTuple>,
        hosts: Vec<HostTuple>,
        deadline_s: f64,
        source_shard: u32,
        source_board: u32,
        stop_after: f64,
        router: Option<Py<Router>>,
        hedger: Option<Py<Hedger>>,
    ) -> PyResult<LayerResult<'py>> {
        if hidden == 0 || rows.len() % (4 * hidden) != 0 {
            return Err(PyValueError::new_err("rows must be FP32 [R, hidden]"));
        }
        let n_rows = rows.len() / (4 * hidden);
        let mut xs = vec![0f32; rows.len() / 4];
        for (d, c) in xs.iter_mut().zip(rows.chunks_exact(4)) {
            *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let items: Vec<Item> = items
            .into_iter()
            .map(
                |(expert, row, nrows, version, host, alternates, keep)| Item {
                    expert,
                    row,
                    rows: nrows,
                    version,
                    host,
                    alternates,
                    keep,
                },
            )
            .collect();
        for it in &items {
            if it.row.checked_add(it.rows).map_or(true, |end| end > n_rows) || it.rows == 0 {
                return Err(PyValueError::new_err(format!(
                    "{}: rows out of range",
                    it.expert
                )));
            }
        }
        let mut hosts: HashMap<u32, Host> = hosts.into_iter().map(|t| (t.0, host_of(t))).collect();
        let router = router.as_ref().map(|r| r.get());
        let hedger = hedger.as_ref().map(|h| h.get());
        let nhosts = items
            .iter()
            .map(|it| it.host)
            .collect::<HashSet<u32>>()
            .len();
        let mut max_hedges = 0;
        if let Some(hg) = hedger.filter(|h| h.with(|h| h.enabled)) {
            for (id, host) in hosts.iter_mut() {
                let prior = router.and_then(|r| r.with(|r, _| r.twin_prior(*id as u64)));
                host.hedge_ms = hg.deadline(*id as u64, prior);
            }
            max_hedges = hg.with(|h| h.budget(nhosts));
        }
        let ids: Vec<u64> = hosts.keys().map(|&h| h as u64).collect();
        if let Some(r) = router {
            r.with(|r, _| ids.iter().for_each(|&h| r.begin(h)));
        }
        let req = LayerRequest {
            layer,
            source_shard,
            source_board,
            hidden,
            rows: &xs,
            items,
            hosts,
            max_hedges,
            deadline: Duration::from_secs_f64(deadline_s.max(0.001)),
            stop_after,
        };
        let p = &self.p;
        let o = py.detach(|| p.rt.block_on(p.dp.dispatch_layer(req)));
        if let Some(r) = router {
            r.with(|r, _| ids.iter().for_each(|&h| r.end(h)));
        }
        mr::book(
            router.map(|r| r.shared()).as_deref(),
            hedger.map(|h| h.shared()).as_deref(),
            nhosts,
            &o,
        );
        let calls: Vec<_> = o.calls.iter().map(call_tuple).collect();
        let items: Vec<_> = o.items.iter().map(|r| res_tuple(py, r)).collect();
        Ok((
            f32_bytes(py, &o.out),
            items.into_pyobject(py)?.into_any().unbind(),
            calls.into_pyobject(py)?.into_any().unbind(),
            o.cut,
        ))
    }

    /// One forward pass's direct route (`Engine.forward(direct=...)`): the hosts it may call (a
    /// layer with an expert whose only allowed copies are elsewhere goes to the node), the
    /// deadline per row, the source ids every message carries, the node's router (it chooses each
    /// layer's hosts and books the calls), the engine's hedger (booked) and expert namespace. No
    /// hedges: each pass would spend the hedge budget on its own, as passes run concurrently.
    #[pyo3(signature = (hosts, row_s, source_shard, source_board, router, hedger=None, ns=String::new()))]
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        hosts: Vec<PassHostTuple>,
        row_s: f64,
        source_shard: u32,
        source_board: u32,
        router: Py<Router>,
        hedger: Option<Py<Hedger>>,
        ns: String,
    ) -> Direct {
        let opts = mr::Options {
            source_shard,
            source_board,
            ns,
            row_s,
            hedge: false,
            trusted_only: false,
            log_layers: true,
            record_calls: false,
        };
        let mesh = MeshRemote::new(
            self.p.dp.clone(),
            self.p.rt.handle().clone(),
            router.get().shared(),
            hedger.as_ref().map(|h| h.get().shared()),
            None,
            opts,
        );
        mesh.set_hosts(hosts.into_iter().map(|(t, rate, base_s, ahead)| MeshHost {
            host: host_of(t),
            rate,
            base_s: Some(base_s),
            ahead,
            trusted: true,
        }));
        Direct {
            _plane: self.p.clone(),
            mesh,
        }
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.p.dp.stats.lock().unwrap();
        let d = PyDict::new(py);
        d.set_item("layers", s.layers)?;
        d.set_item("calls", s.calls)?;
        d.set_item("hedges", s.hedges)?;
        d.set_item("hedge_wins", s.hedge_wins)?;
        d.set_item("cancelled", s.cancelled)?;
        d.set_item("quic_calls", s.quic_calls)?;
        d.set_item("quic_fallbacks", s.quic_fallbacks)?;
        d.set_item("errors", s.errors)?;
        Ok(d)
    }
}

/// (channel, spot-check rate, deadline seconds for no rows, rows already out)
type PassHostTuple = (HostTuple, f64, f64, usize);

/// A forward pass's direct route to the data plane (`DataPlane.plan`), given to `Engine.forward`:
/// each layer's remote experts go to hosts the node's `Router` chooses among its cached copies,
/// through a `MeshRemote` tried once per layer (what it leaves goes to the Python executor).
#[pyclass(module = "brahma._native", frozen)]
pub struct Direct {
    /// keeps the runtime the mesh's calls run on alive
    _plane: Arc<Plane>,
    mesh: MeshRemote,
}

type DrainTuple<'py> = (
    u32,
    Vec<ItemTuple>,
    Vec<(u32, u32)>,
    Vec<Option<Bound<'py, PyBytes>>>,
    Vec<Option<f64>>,
    Vec<ResTuple<'py>>,
    Vec<CallTuple>,
    usize,
);

#[pymethods]
impl Direct {
    /// How this pass's rows group into items, as the executor keys them (meshremote `Grouping`).
    #[pyo3(signature = (per_row, owner=None))]
    fn group(&self, per_row: bool, owner: Option<Vec<u32>>) {
        self.mesh.set_grouping(mr::Grouping { per_row, owner });
    }

    /// The layers sent since the last drain: (layer, items as `dispatch_layer` takes them, each
    /// item's (expert, group) work key (`group`), the kept items' input rows (FP32 bytes), spot-check draws,
    /// per item (status, host, on_device, hedged, kernel, reply), per call records, host count).
    /// Status -3: the answer was not finite.
    fn drain<'py>(&self, py: Python<'py>) -> Vec<DrainTuple<'py>> {
        self.mesh
            .take_log()
            .into_iter()
            .map(|l| {
                let items = l
                    .items
                    .into_iter()
                    .map(|it| {
                        (
                            it.expert,
                            it.row,
                            it.rows,
                            it.version,
                            it.host,
                            it.alternates,
                            it.keep,
                        )
                    })
                    .collect();
                let xs =
                    l.xs.iter()
                        .map(|x| x.as_ref().map(|v| f32_bytes(py, v)))
                        .collect();
                let res = l.outcome.items.iter().map(|r| res_tuple(py, r)).collect();
                let calls = l.outcome.calls.iter().map(call_tuple).collect();
                (l.layer, items, l.keys, xs, l.draws, res, calls, l.hosts)
            })
            .collect()
    }
}

impl Direct {
    /// One layer's remote experts (`keys` (expert, row), `x` their rows in key order), one try
    /// (MeshRemote::dispatch): None when some key has no route to a host of this pass (the caller
    /// sends the whole layer to Python); else which keys were answered OK, their rows in `out`.
    pub(crate) fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Vec<bool>> {
        self.mesh.dispatch(layer, keys, x, out)
    }
}

#[pyfunction]
fn ca_fingerprint(mesh_key: &str) -> PyResult<String> {
    meshca::fingerprint(mesh_key).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn ca_scalar_hex(mesh_key: &str) -> PyResult<String> {
    meshca::ca_scalar(mesh_key)
        .map(|s| s.iter().map(|b| format!("{b:02x}")).collect())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn quant_encode<'py>(
    py: Python<'py>,
    values: &[u8],
    encoding: i32,
) -> PyResult<Bound<'py, PyBytes>> {
    let x: Vec<f32> = values
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let b = quant::encode(&x, encoding).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &b))
}

#[pyfunction]
fn quant_decode<'py>(
    py: Python<'py>,
    data: &[u8],
    encoding: i32,
    numel: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let y =
        quant::decode(data, encoding, numel).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut out = Vec::with_capacity(y.len() * 4);
    for v in y {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new(py, &out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DataPlane>()?;
    m.add_class::<Direct>()?;
    m.add("STATUS_BAD_REPLY", mr::STATUS_BAD_REPLY)?;
    m.add_function(wrap_pyfunction!(ca_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(ca_scalar_hex, m)?)?;
    m.add_function(wrap_pyfunction!(quant_encode, m)?)?;
    m.add_function(wrap_pyfunction!(quant_decode, m)?)?;
    m.add("STATUS_RPC_ERROR", client::STATUS_RPC_ERROR)?;
    m.add("STATUS_NO_ANSWER", client::STATUS_NO_ANSWER)?;
    Ok(())
}
