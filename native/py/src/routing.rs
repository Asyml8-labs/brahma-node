// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.Router`: a token node's route cache and host choice, and the call latencies
//! it times (brahma-dataplane `routing`). `Refused`: every live copy is on a host verification
//! refuses.
//!
//! The node pushes what it knows about each host (`set_hosts` on every membership view,
//! `set_trust`, `set_twin`) and every remote call's latency (`observe_call`); the choice reads
//! only those, so a call does not ask Python anything.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brahma_dataplane::hedging as hg;
use brahma_dataplane::routing as rt;
use pyo3::create_exception;
use pyo3::exceptions::PyLookupError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

create_exception!(
    _native,
    Refused,
    PyLookupError,
    "Every live copy of the expert is on a host verification refuses."
);

/// The node's router, shared with the Rust paths that route with it (`shared`: the engine's direct
/// route, brahma-expertd's token loop), so calls they make book into the same router.
#[pyclass(name = "Router", module = "brahma._native", frozen, subclass)]
pub struct Router(Arc<rt::SharedRouter>);

/// One host's facts as the node passes them: (host, board, capacity, rtt_ms, lan, zone,
/// precision, trust, foreign).
type Row = (
    u64,
    i64,
    f64,
    Option<f64>,
    bool,
    Option<String>,
    i32,
    f64,
    bool,
);

fn facts(r: Row) -> (u64, rt::Facts) {
    let (h, board, capacity, rtt_ms, lan, zone, precision, trust, foreign) = r;
    (
        h,
        rt::Facts {
            board,
            capacity,
            rtt_ms,
            lan,
            zone: zone.filter(|z| !z.is_empty()),
            precision,
            trust: if trust.is_finite() {
                trust.max(0.0)
            } else {
                0.0
            },
            foreign,
        },
    )
}

impl Router {
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut rt::Router, Instant) -> R) -> R {
        self.0.with(f)
    }

    /// The Rust router this wraps.
    pub(crate) fn shared(&self) -> Arc<rt::SharedRouter> {
        self.0.clone()
    }
}

fn refused(_: rt::Refused) -> PyErr {
    Refused::new_err("every live copy is on a refused host")
}

#[pymethods]
impl Router {
    #[new]
    #[pyo3(signature = (node_id, far_ms=0.0, max_age_s=30.0))]
    fn new(node_id: u64, far_ms: f64, max_age_s: f64) -> Self {
        let age = Duration::from_secs_f64(if max_age_s.is_finite() {
            max_age_s.max(0.0)
        } else {
            30.0
        });
        Router(Arc::new(rt::SharedRouter::new(rt::Router::new(
            node_id, far_ms, age,
        ))))
    }

    // -- what the node knows ----------------------------------------------------------------

    /// The whole host table: rows of (host, board, capacity, rtt_ms, lan, zone, precision, trust,
    /// foreign). `rtt_ms`: the federation handshake round trip (None for a LAN member).
    fn set_hosts(&self, rows: Vec<Row>) {
        self.with(|r, _| r.set_hosts(rows.into_iter().map(facts)));
    }

    #[pyo3(signature = (host, board=0, capacity=1.0, rtt_ms=None, lan=true, zone=None, precision=0, trust=1.0, foreign=false))]
    #[allow(clippy::too_many_arguments)]
    fn set_host(
        &self,
        host: u64,
        board: i64,
        capacity: f64,
        rtt_ms: Option<f64>,
        lan: bool,
        zone: Option<String>,
        precision: i32,
        trust: f64,
        foreign: bool,
    ) {
        let (h, f) = facts((
            host, board, capacity, rtt_ms, lan, zone, precision, trust, foreign,
        ));
        self.with(|r, _| r.set_host(h, f));
    }

    /// Verification's routing weight (0 = refused, 1 = full).
    fn set_trust(&self, host: u64, trust: f64) {
        self.with(|r, _| r.set_trust(host, trust));
    }

    /// The path model: whether it is in use, and its predicted (ms, jitter ms) to each member.
    fn set_twin(&self, active: bool, preds: Vec<(u64, f64, f64)>) {
        self.with(|r, _| r.set_twin(active, preds));
    }

    /// Every host some cached route names.
    fn route_hosts(&self) -> Vec<u64> {
        self.with(|r, _| r.route_hosts())
    }

    /// The path model's (ms, jitter ms) for `host` while it is in use, else None.
    fn twin_prior(&self, host: u64) -> Option<(f64, f64)> {
        self.with(|r, _| r.twin_prior(host))
    }

    fn precision(&self, host: u64) -> i32 {
        self.with(|r, _| r.precision(host))
    }

    fn trust(&self, host: u64) -> f64 {
        self.with(|r, _| r.facts(host).map_or(1.0, |f| f.trust))
    }

    // -- call latencies this node timed --------------------------------------------------------

    /// A remote expert call's latency, ms.
    fn observe_call(&self, host: u64, ms: f64) {
        self.with(|r, now| r.observe_call(host, ms, now));
    }

    /// Smoothed live latency to `host`, or None until it has enough fresh samples.
    fn estimate(&self, host: u64) -> Option<f64> {
        self.with(|r, now| r.live.estimate(host, now))
    }

    /// The lowest call latency of the last 10-20 s, or None.
    fn floor(&self, host: u64) -> Option<f64> {
        self.with(|r, now| r.live.floor(host, now))
    }

    /// Smoothed latency once measured enough, however old.
    fn last_known(&self, host: u64) -> Option<f64> {
        self.with(|r, _| r.live.last_known(host))
    }

    /// (ms, jitter ms, samples, seconds since the last) for a host this node timed, or None.
    fn link(&self, host: u64) -> Option<(f64, f64, u64, f64)> {
        self.with(|r, now| {
            r.live.links.get(&host).map(|l| {
                (
                    l.ms,
                    l.jitter_ms,
                    l.samples,
                    now.saturating_duration_since(l.last).as_secs_f64(),
                )
            })
        })
    }

    /// The most recently called hosts' latencies, for the node's pages.
    #[pyo3(signature = (limit=32))]
    fn live_stats<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<Bound<'py, PyDict>> {
        let rows = self.with(|r, now| {
            let mut rows: Vec<(u64, f64, f64, u64, f64, bool)> = r
                .live
                .links
                .iter()
                .map(|(&h, l)| {
                    let age = now.saturating_duration_since(l.last).as_secs_f64();
                    (
                        h,
                        l.ms,
                        l.jitter_ms,
                        l.samples,
                        age,
                        r.live.estimate(h, now).is_some(),
                    )
                })
                .collect();
            rows.sort_by(|a, b| a.4.total_cmp(&b.4));
            rows.truncate(limit);
            rows
        });
        let d = PyDict::new(py);
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        for (h, ms, jit, n, age, used) in rows {
            let e = PyDict::new(py);
            e.set_item("ms", r2(ms))?;
            e.set_item("jitter_ms", r2(jit))?;
            e.set_item("samples", n)?;
            e.set_item("age_s", (age * 10.0).round() / 10.0)?;
            e.set_item("used", used)?;
            d.set_item(h.to_string(), e)?;
        }
        Ok(d)
    }

    // -- choice --------------------------------------------------------------------------------

    #[pyo3(signature = (host, live=false))]
    fn link_penalty(&self, host: u64, live: bool) -> f64 {
        self.with(|r, now| r.link_penalty(host, live, now))
    }

    /// The copies a call may go to (Refused when verification refuses them all).
    fn eligible(&self, hosts: Vec<u64>) -> PyResult<Vec<u64>> {
        self.with(|r, now| r.eligible(&hosts, now)).map_err(refused)
    }

    /// The host for one call to an expert with these live copies.
    fn choose(&self, hosts: Vec<u64>) -> PyResult<u64> {
        self.with(|r, now| r.choose(&hosts, now)).map_err(refused)
    }

    /// Hosts for one layer's experts: one per copy list, None where every copy is refused.
    fn choose_many(&self, items: Vec<Vec<u64>>) -> Vec<Option<u64>> {
        self.with(|r, now| r.choose_many(&items, now))
    }

    /// A host's reply: its queue depth and per-expert compute time of that batch.
    fn observe(&self, host: u64, queue_depth: f64, service_ms: f64) {
        self.with(|r, now| r.observe(host, queue_depth, service_ms, now));
    }

    fn begin(&self, host: u64) {
        self.with(|r, _| r.begin(host));
    }

    fn end(&self, host: u64) {
        self.with(|r, _| r.end(host));
    }

    /// Calls this node has in flight to `host`.
    fn inflight(&self, host: u64) -> u32 {
        self.with(|r, _| r.inflight(host))
    }

    /// The copies a hedge of `host`'s call may race: none less exact than `host`.
    fn as_exact(&self, hosts: Vec<u64>, host: u64) -> Vec<u64> {
        self.with(|r, _| r.as_exact(&hosts, host))
    }

    /// Another cached live copy of the expert at least as exact, for a hedge.
    fn alternate(&self, expert: &str, exclude: u64) -> Option<u64> {
        self.with(|r, now| r.alternate(expert, exclude, now))
    }

    // -- the route cache ---------------------------------------------------------------------

    /// (version, hosts, past max age) for a cached route, or None.
    fn entry(&self, expert: &str) -> Option<(u64, Vec<u64>, bool)> {
        self.with(|r, now| r.entry(expert, now))
    }

    /// The cached route's version, or None.
    fn version(&self, expert: &str) -> Option<u64> {
        self.with(|r, _| r.route(expert).map(|c| c.version))
    }

    /// The cached route's hosts, as the registry listed them.
    fn hosts(&self, expert: &str) -> Vec<u64> {
        self.with(|r, _| r.route(expert).map_or_else(Vec::new, |c| c.hosts.clone()))
    }

    /// The cached copies on hosts that run this model.
    fn cached(&self, expert: &str) -> Vec<u64> {
        self.with(|r, _| r.cached(expert))
    }

    fn usable(&self, hosts: Vec<u64>) -> Vec<u64> {
        self.with(|r, _| r.usable(&hosts))
    }

    /// A route the registry answered (kept unless the cache holds a newer version).
    fn put(&self, expert: &str, version: u64, hosts: Vec<u64>) {
        self.with(|r, now| r.put(expert, version, hosts, now));
    }

    /// A refresh that could not reach the registry: keep the route for another max age.
    fn touch(&self, expert: &str) {
        self.with(|r, now| r.touch(expert, now));
    }

    /// Apply a broadcast; False when it is stale, implausible or another model's.
    fn invalidate(&self, expert: &str, version: i64, hosts: Vec<u64>) -> bool {
        if version <= 0 {
            return false;
        }
        self.with(|r, now| r.invalidate(expert, version as u64, hosts, now))
    }

    fn forget(&self, expert: &str) {
        self.with(|r, _| r.forget(expert));
    }

    /// (copies -> routes, routes with no near copy, up to 5 of those as (expert, hosts)).
    fn route_shape(&self) -> rt::RouteShape {
        self.with(|r, _| r.route_shape(5))
    }

    /// Cached experts with a copy on `host`.
    fn experts_on(&self, host: u64) -> Vec<String> {
        self.with(|r, _| r.experts_on(host))
    }

    fn __len__(&self) -> usize {
        self.with(|r, _| r.cache_len())
    }

    fn __contains__(&self, expert: &str) -> bool {
        self.with(|r, _| r.route(expert).is_some())
    }

    #[getter]
    fn node_id(&self) -> u64 {
        self.with(|r, _| r.node_id)
    }

    #[getter]
    fn far_ms(&self) -> f64 {
        self.with(|r, _| r.far_ms)
    }

    /// Counters: misses, invalidations, generation, stale_served, far_skips, zone_skips.
    #[getter]
    fn misses(&self) -> u64 {
        self.with(|r, _| r.misses)
    }

    #[getter]
    fn invalidations(&self) -> u64 {
        self.with(|r, _| r.invalidations)
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.with(|r, _| r.generation)
    }

    #[getter]
    fn stale_served(&self) -> u64 {
        self.with(|r, _| r.stale_served)
    }

    #[getter]
    fn far_skips(&self) -> u64 {
        self.with(|r, _| r.far_skips)
    }

    #[getter]
    fn zone_skips(&self) -> u64 {
        self.with(|r, _| r.zone_skips)
    }

    /// Step this router's clock forward (tests).
    fn _advance(&self, seconds: f64) {
        self.0.advance(Duration::from_secs_f64(seconds.max(0.0)));
    }
}

// -- hedging --------------------------------------------------------------------------------

/// `brahma._native.Hedger`: one engine's hedged-call state (brahma-dataplane `hedging`): each
/// host's reply time and the hedge budget's counters, shared with the Rust fan-out that reads
/// deadlines and budget from it and books every call into it (`DataPlane.dispatch_layer` with
/// `hedger=`, the engine's direct route); hedging.py runs the Python path's layer with it. `router`
/// is kept here as Python gave it, its Rust router in the shared hedger (the path model's
/// deadlines for hosts with no reply history yet).
#[pyclass(name = "Hedger", module = "brahma._native", frozen, subclass)]
pub struct Hedger {
    h: Arc<hg::SharedHedger>,
    router: Mutex<Option<Py<Router>>>,
}

impl Hedger {
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut hg::Hedger) -> R) -> R {
        self.h.with(f)
    }

    /// The Rust hedger this wraps.
    pub(crate) fn shared(&self) -> Arc<hg::SharedHedger> {
        self.h.clone()
    }

    /// The hedge deadline for `host`; `prior` is the path model's, read beforehand (the router
    /// and the hedger are never locked together).
    pub(crate) fn deadline(&self, host: u64, prior: Option<(f64, f64)>) -> Option<f64> {
        self.with(|h| h.deadline_ms(host, prior))
    }
}

#[pymethods]
impl Hedger {
    #[new]
    #[pyo3(signature = (share=0.1, burst=4, min_ms=hg::MIN_HEDGE_MS, enabled=true, router=None))]
    fn new(share: f64, burst: u64, min_ms: f64, enabled: bool, router: Option<Py<Router>>) -> Self {
        let shared = router.as_ref().map(|r| r.get().shared());
        Hedger {
            h: Arc::new(hg::SharedHedger::new(
                hg::Hedger::new(share, burst, min_ms, enabled),
                shared,
            )),
            router: Mutex::new(router),
        }
    }

    /// The router whose path model gives deadlines to hosts with no reply history yet.
    #[getter(router)]
    fn get_router(&self, py: Python<'_>) -> Option<Py<Router>> {
        let g = self.router.lock().unwrap_or_else(|p| p.into_inner());
        g.as_ref().map(|r| r.clone_ref(py))
    }

    #[setter(router)]
    fn set_router(&self, router: Option<Py<Router>>) {
        self.h.set_router(router.as_ref().map(|r| r.get().shared()));
        *self.router.lock().unwrap_or_else(|p| p.into_inner()) = router;
    }

    /// How long to wait for `host` before hedging (ms); None until its reply time is known.
    fn deadline_ms(&self, host: u64) -> Option<f64> {
        self.h.deadline_ms(host)
    }

    /// A finished call's reply time, ms.
    fn observe(&self, host: u64, ms: f64) {
        self.with(|h| h.observe(host, ms));
    }

    /// (ms, jitter ms) of `host`'s reply time, or None before its first reply.
    fn reply(&self, host: u64) -> Option<(f64, f64)> {
        self.with(|h| h.reply(host).map(|r| (r.ms, r.jitter_ms)))
    }

    fn may_hedge(&self) -> bool {
        self.with(|h| h.may_hedge())
    }

    /// The hedges a round of `nhosts` host batches may send.
    fn budget(&self, nhosts: usize) -> usize {
        self.with(|h| h.budget(nhosts))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let (b, hd, w, c, p, reply) = self.with(|h| {
            let reply: Vec<(u64, f64)> = h
                .replies()
                .map(|(k, r)| (k, (r.p90_ms() * 100.0).round() / 100.0))
                .collect();
            (
                h.batches,
                h.hedges,
                h.wins,
                h.cancelled,
                h.prior_deadlines,
                reply,
            )
        });
        d.set_item("batches", b)?;
        d.set_item("hedges", hd)?;
        d.set_item("hedge_wins", w)?;
        d.set_item("cancelled", c)?;
        d.set_item("prior_deadlines", p)?;
        let r = PyDict::new(py);
        for (k, v) in reply {
            r.set_item(k, v)?;
        }
        d.set_item("reply_ms", r)?;
        Ok(d)
    }

    #[getter]
    fn enabled(&self) -> bool {
        self.with(|h| h.enabled)
    }
    #[setter]
    fn set_enabled(&self, v: bool) {
        self.with(|h| h.enabled = v);
    }
    #[getter]
    fn share(&self) -> f64 {
        self.with(|h| h.share)
    }
    #[getter]
    fn burst(&self) -> u64 {
        self.with(|h| h.burst)
    }
    #[getter]
    fn min_ms(&self) -> f64 {
        self.with(|h| h.min_ms)
    }
    #[getter]
    fn batches(&self) -> u64 {
        self.with(|h| h.batches)
    }
    #[setter]
    fn set_batches(&self, v: u64) {
        self.with(|h| h.batches = v);
    }
    #[getter]
    fn hedges(&self) -> u64 {
        self.with(|h| h.hedges)
    }
    #[setter]
    fn set_hedges(&self, v: u64) {
        self.with(|h| h.hedges = v);
    }
    #[getter]
    fn wins(&self) -> u64 {
        self.with(|h| h.wins)
    }
    #[setter]
    fn set_wins(&self, v: u64) {
        self.with(|h| h.wins = v);
    }
    #[getter]
    fn cancelled(&self) -> u64 {
        self.with(|h| h.cancelled)
    }
    #[setter]
    fn set_cancelled(&self, v: u64) {
        self.with(|h| h.cancelled = v);
    }
    #[getter]
    fn prior_deadlines(&self) -> u64 {
        self.with(|h| h.prior_deadlines)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("Refused", m.py().get_type::<Refused>())?;
    m.add_class::<Router>()?;
    m.add_class::<Hedger>()?;
    Ok(())
}
