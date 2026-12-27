// SPDX-License-Identifier: AGPL-3.0-only
//! The engine's experts on other nodes: `MeshRemote`, a `brahma_engine::Remote` over the data
//! plane, for any process that runs the token loop (brahma-expertd's own, and the Python node's
//! engine through `brahma._native.Direct`, which wraps one per pass).
//!
//! Per layer: the experts this process hosts (the front's store, `server::Engine::hosted`) are
//! computed here, never dialed; those a paired device of this node holds go to the node over the
//! bridge, which hands them to the device (computed here when it does not answer). The others go to hosts the node's `Router` chooses among its
//! cached copies (`Router::plan_layer`), one item per expert (per expert and chat when the rows'
//! grouping asks: `Grouping`), one call per host through the client fan-out (client.rs), hedged
//! to another copy when the engine's `Hedger` says a host is late and its budget allows. Every
//! call is booked where it is made: the router gets each answered call's latency and the calls in
//! flight, the hedger each reply time and the round's batches, hedges and wins.
//!
//! A host that leaves an item unanswered is not chosen again for `BENCH`: later layers do not wait
//! out another deadline on it. `Remote::run` sends what no host answered once more, through the
//! router's next choice without the failed hosts, and fails the pass with the reason when that
//! is not answered either (or when an expert has no fresh route to an allowed host at all). The
//! Python wrapper uses `dispatch` instead: one try, and the node's executor gets what is left.
//!
//! Privacy: only the hosts given (`set_hosts`) are ever sent to, and with `trusted_only` only
//! those marked trusted: the request's rows never reach another operator's node.
//!
//! What each answered item did is kept for the chat page (`take_calls`: the shape of the Python
//! engine's trace entries), and with `log_layers` each layer's items and outcome (`take_log`), for
//! the Python node's bookkeeping (receipts, spot checks).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::client::{CallRecord, DataPlane, Host, Item, LayerOutcome, LayerRequest};
use crate::hedging::SharedHedger;
use crate::routing::SharedRouter;
use crate::server::Engine;
use crate::{pb, quant};

/// An item's status when its answer came back with a NaN or infinity (Python's BAD_REPLY).
pub const STATUS_BAD_REPLY: i32 = -3;
/// How long a host that left an item unanswered is passed over.
pub const BENCH: Duration = Duration::from_secs(10);
/// A call's deadline per row it and the calls ahead of it carry (hfengine DEADLINE_ROW_S).
pub const DEADLINE_ROW_S: f64 = 0.002;
/// hfengine.dispatch_timeout without rows: K x the host's p99 reply time, within MIN..MAX, and MAX
/// before it has replied.
pub const DEADLINE_K: f64 = 10.0;
pub const DEADLINE_MIN_S: f64 = 2.0;
pub const DEADLINE_MAX_S: f64 = 20.0;

/// One host the remote may send to.
#[derive(Clone, Debug)]
pub struct MeshHost {
    /// its channel (address, trust, QUIC, wire encoding, message size, gateway)
    pub host: Host,
    /// the spot-check rate for its answers (verify.py `wants`): a drawn item keeps its reply and
    /// input row in the layer log
    pub rate: f64,
    /// a call's deadline before its rows; None: from the hedger's reply time (`deadline_base_s`)
    pub base_s: Option<f64>,
    /// rows this node already has out to it
    pub ahead: usize,
    /// may see this request's rows under `trusted_only`
    pub trusted: bool,
}

impl MeshHost {
    pub fn new(host: Host) -> MeshHost {
        MeshHost {
            host,
            rate: 0.0,
            base_s: None,
            ahead: 0,
            trusted: true,
        }
    }
}

/// hfengine.dispatch_timeout's base for a host: K x its p99 reply time within MIN..MAX seconds,
/// MAX until it has replied.
pub fn deadline_base_s(hedger: Option<&SharedHedger>, host: u32) -> f64 {
    match hedger.and_then(|h| h.with(|h| h.reply(host as u64))) {
        None => DEADLINE_MAX_S,
        Some(r) => (DEADLINE_K * r.p99_ms() / 1e3).clamp(DEADLINE_MIN_S, DEADLINE_MAX_S),
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// what every message says it comes from
    pub source_shard: u32,
    pub source_board: u32,
    /// the engine's expert-id namespace ("" for the node's primary model)
    pub ns: String,
    pub row_s: f64,
    /// hedge late hosts (needs a hedger). The Python wrapper sends without: its passes run
    /// concurrently and each would spend the hedge budget on its own.
    pub hedge: bool,
    /// only hosts marked trusted (active privacy accounting)
    pub trusted_only: bool,
    /// keep every layer's items and outcome for `take_log`
    pub log_layers: bool,
    /// keep every answered item's record for `take_calls`
    pub record_calls: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            source_shard: 0,
            source_board: 0,
            ns: String::new(),
            row_s: DEADLINE_ROW_S,
            hedge: true,
            trusted_only: false,
            log_layers: false,
            record_calls: true,
        }
    }
}

/// Which of a layer's rows go as one item, as the Python executor keys its work (rustforward
/// `_remote`): an expert's rows of one group. Group 0 for every row when not `per_row` (one
/// chat's pass, or any pass of the Rust loop); else `owner[row]` (several chats share the pass)
/// or the row itself (a speculative check).
#[derive(Clone, Debug, Default)]
pub struct Grouping {
    pub per_row: bool,
    pub owner: Option<Vec<u32>>,
}

impl Grouping {
    pub fn of(&self, row: u32) -> u32 {
        match (&self.owner, self.per_row) {
            (_, false) => 0,
            (Some(o), true) => o.get(row as usize).copied().unwrap_or(row),
            (None, true) => row,
        }
    }
}

/// What one layer sent, for the Python node's bookkeeping (HFEngine._book_direct).
pub struct LayerLog {
    pub layer: u32,
    pub items: Vec<Item>,
    /// each item's (expert, group): its executor work key
    pub keys: Vec<(u32, u32)>,
    /// each item's input rows, for the items whose reply was kept for a spot check
    pub xs: Vec<Option<Vec<f32>>>,
    pub draws: Vec<Option<f64>>,
    pub outcome: LayerOutcome,
    /// hosts the layer's first sends went to
    pub hosts: usize,
}

/// Where one item of a layer goes.
#[derive(Clone, Debug)]
pub enum Place {
    /// an expert this process hosts, computed here
    Here,
    /// a host, the route's version, and the copies a hedge may go to (best first)
    Host {
        host: u32,
        version: u64,
        alternates: Vec<u32>,
    },
}

/// What one item of a layer did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentItem {
    /// (expert, group)
    pub key: (u32, u32),
    /// its keys (indices into the layer's keys)
    pub keys: Vec<usize>,
    /// the host it was sent to first; None: computed in this process
    pub host: Option<u32>,
    /// who answered it (this node's id for an expert computed here), None if nobody did
    pub answered_by: Option<u32>,
    /// every host a call carrying it went to (the first host, and a hedge's)
    pub sent_to: Vec<u32>,
}

/// A layer sent once (`execute`): which keys were answered, why the others were not, and each
/// item.
pub struct Outcome {
    pub answered: Vec<bool>,
    pub problems: Vec<String>,
    pub items: Vec<SentItem>,
}

/// A reply drawn for a spot check (verify.py `offer`): the item's rows as the engine had them
/// (before the wire), the encoding they went in, the reply as it came and the kernel the host
/// says computed it.
pub struct Check {
    pub host: u32,
    pub expert: String,
    pub layer: usize,
    pub e: u32,
    pub x: Vec<f32>,
    pub rows: usize,
    pub encoding: i32,
    pub kernel: i32,
    pub reply: pb::Tensor,
}

/// Where a remote books what its calls did: the answers each host computed (work receipts) and
/// the replies drawn for a spot check.
pub trait Book: Send + Sync {
    fn answered(&self, host: u32, experts: &[&str], rows: usize);
    fn sampled(&self, c: Check);
}

/// One try at a layer: which keys were answered and, for those that were not, why.
pub enum Attempt {
    Done(Vec<bool>, Vec<String>),
    /// some expert has no fresh cached route to an allowed host: these
    NoRoute(Vec<String>),
}

pub struct MeshRemote {
    client: Arc<DataPlane>,
    rt: tokio::runtime::Handle,
    router: Arc<SharedRouter>,
    hedger: Option<Arc<SharedHedger>>,
    local: Option<Arc<Engine>>,
    opts: Options,
    hosts: RwLock<HashMap<u32, MeshHost>>,
    failed: Mutex<HashMap<u32, Instant>>,
    group: Mutex<Grouping>,
    rng: Mutex<u64>,
    log: Mutex<Vec<LayerLog>>,
    calls: Mutex<Vec<(u32, Value)>>,
    book: RwLock<Option<Arc<dyn Book>>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn ok() -> i32 {
    pb::DispatchStatus::Ok as i32
}

/// quant.NAMES
pub fn encoding_name(e: i32) -> &'static str {
    match e {
        quant::FP32 => "FP32",
        quant::FP16 => "FP16",
        quant::INT8 => "INT8",
        quant::INT4 => "INT4",
        quant::INT4H => "INT4H",
        quant::FP8 => "FP8",
        _ => "?",
    }
}

fn status_name(s: i32) -> String {
    match s {
        crate::client::STATUS_RPC_ERROR => "transport error".into(),
        crate::client::STATUS_NO_ANSWER => "no answer in time".into(),
        STATUS_BAD_REPLY => "an answer that is not finite".into(),
        s => pb::DispatchStatus::try_from(s)
            .map(|v| v.as_str_name().to_string())
            .unwrap_or_else(|_| format!("status {s}")),
    }
}

/// What a layer's calls tell routing and hedging, booked where the calls are made: each answered
/// call's latency (Router: live latency, far-copy and path-model inputs) and every finished call's
/// reply time, the round's host batches, its hedges and the items a hedge answered first (Hedger).
pub fn book(
    router: Option<&SharedRouter>,
    hedger: Option<&SharedHedger>,
    nhosts: usize,
    o: &LayerOutcome,
) {
    if let Some(r) = router {
        r.with(|r, now| {
            for c in o.calls.iter().filter(|c| c.ok > 0) {
                r.observe_call(c.host as u64, c.ms, now);
            }
        });
    }
    if let Some(h) = hedger {
        h.with(|h| {
            h.batches += nhosts as u64;
            for c in &o.calls {
                h.hedges += c.hedge as u64;
                if c.error.is_none() {
                    h.observe(c.host as u64, c.ms);
                }
            }
            h.wins += o
                .items
                .iter()
                .filter(|r| r.hedged && r.status == ok())
                .count() as u64;
        });
    }
}

/// Seeds the spot-check draws with values a host can't predict: the OS-seeded keys of std's
/// RandomState and the clock.
fn seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    h.finish() | 1
}

/// A local item's answer: its rows (None: already written to the layer's output at its keys) or
/// why not, and the milliseconds it took.
type LocalAnswer = (Result<Option<Vec<f32>>, String>, f64);
/// Kernel experts of one SwiGLU clamp: their index into the layer's local items and weights.
type KernelGroup = Vec<(usize, Arc<crate::store::ExpertWeights>)>;

impl MeshRemote {
    /// `client` and `rt`: the fan-out and the runtime its calls run on (`run` blocks on `rt`, so it
    /// is called from a thread that is not one of the runtime's). `router`, `hedger`: the node's,
    /// shared with whatever else routes and hedges with them. `local`: the experts this process
    /// hosts and the compute they run on, computed here instead of dialed. Hosts come later
    /// (`set_hosts`).
    pub fn new(
        client: Arc<DataPlane>,
        rt: tokio::runtime::Handle,
        router: Arc<SharedRouter>,
        hedger: Option<Arc<SharedHedger>>,
        local: Option<Arc<Engine>>,
        opts: Options,
    ) -> MeshRemote {
        MeshRemote {
            client,
            rt,
            router,
            hedger,
            local,
            opts,
            hosts: RwLock::new(HashMap::new()),
            failed: Mutex::new(HashMap::new()),
            group: Mutex::new(Grouping::default()),
            rng: Mutex::new(seed()),
            log: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            book: RwLock::new(None),
        }
    }

    /// The hosts it may send to, replacing the last set (the node's members with their channels).
    pub fn set_hosts(&self, hosts: impl IntoIterator<Item = MeshHost>) {
        let m = hosts.into_iter().map(|h| (h.host.id, h)).collect();
        *self.hosts.write().unwrap_or_else(|p| p.into_inner()) = m;
    }

    pub fn set_grouping(&self, g: Grouping) {
        *lock(&self.group) = g;
    }

    pub fn router(&self) -> &Arc<SharedRouter> {
        &self.router
    }

    pub fn hedger(&self) -> Option<&Arc<SharedHedger>> {
        self.hedger.as_ref()
    }

    pub fn options(&self) -> &Options {
        &self.opts
    }

    /// Every answered item since the last call, as the Python engine traced them: {layer, expert,
    /// host, board, enc, ms, rows}, with `device` when a paired phone or tablet answered, `hedged`
    /// when a hedge did, and `here` for an expert computed in this process.
    pub fn take_calls(&self) -> Vec<Value> {
        std::mem::take(&mut *lock(&self.calls))
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }

    /// `take_calls` with each record's group (the item's group, `attempt_with`'s `group`).
    pub fn take_group_calls(&self) -> Vec<(u32, Value)> {
        std::mem::take(&mut *lock(&self.calls))
    }

    /// Where answered calls and sampled replies are booked (None: nowhere).
    pub fn set_book(&self, b: Option<Arc<dyn Book>>) {
        *self.book.write().unwrap_or_else(|p| p.into_inner()) = b;
    }

    /// Every layer sent since the last call (with `log_layers`).
    pub fn take_log(&self) -> Vec<LayerLog> {
        std::mem::take(&mut *lock(&self.log))
    }

    /// Hosts passed over now, having left an item unanswered within `BENCH`.
    pub fn benched(&self) -> Vec<u32> {
        let now = Instant::now();
        let mut f = lock(&self.failed);
        f.retain(|_, t| now.saturating_duration_since(*t) < BENCH);
        let mut v: Vec<u32> = f.keys().copied().collect();
        v.sort_unstable();
        v
    }

    fn eid(&self, layer: usize, e: u32) -> String {
        if self.opts.ns.is_empty() {
            format!("L{layer}.E{e}")
        } else {
            format!("{}:L{layer}.E{e}", self.opts.ns)
        }
    }

    /// Hosted here: computed in this process, or by a paired device of this node that holds it
    /// (`compute_here`), never dialed.
    fn is_local(&self, eid: &str) -> bool {
        self.local
            .as_ref()
            .is_some_and(|e| e.hosted.read().unwrap().contains_key(eid))
    }

    fn uniform(&self) -> f64 {
        let mut s = lock(&self.rng);
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }

    /// One layer's experts (`keys` (expert, row), `x` their rows in key order) through the data
    /// plane once, with no retry: None when some expert has no route to an allowed host (nothing
    /// is sent), else which keys were answered, their rows written to `out`.
    pub fn dispatch(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Vec<bool>> {
        match self.attempt(layer, keys, x, out) {
            Attempt::Done(a, _) => Some(a),
            Attempt::NoRoute(_) => None,
        }
    }

    /// One try at a layer: local experts here, the rest to the router's choice among the allowed
    /// hosts not benched.
    pub fn attempt(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Attempt {
        let grouping = lock(&self.group).clone();
        self.attempt_with(layer, keys, x, out, &|r| grouping.of(r), &|_| true)
            .0
    }

    /// `attempt` with each key's group given (`group(row)`: one item per expert and group, and the
    /// group each record carries) and the hosts limited further by `allow`. What each item did
    /// comes back with the outcome.
    pub fn attempt_with(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        group: &dyn Fn(u32) -> u32,
        allow: &dyn Fn(u32) -> bool,
    ) -> (Attempt, Vec<SentItem>) {
        if keys.is_empty() {
            return (Attempt::Done(Vec::new(), Vec::new()), Vec::new());
        }
        let benched: HashSet<u32> = self.benched().into_iter().collect();
        let mut experts: Vec<u32> = keys.iter().map(|k| k.0).collect();
        experts.sort_unstable();
        experts.dedup();
        let eids: Vec<String> = experts.iter().map(|&e| self.eid(layer, e)).collect();
        let local: Vec<bool> = eids.iter().map(|e| self.is_local(e)).collect();
        let far: Vec<usize> = (0..experts.len()).filter(|&i| !local[i]).collect();
        let far_eids: Vec<String> = far.iter().map(|&i| eids[i].clone()).collect();
        let hedging = self.opts.hedge && self.hedger.is_some();
        // per expert of the layer: its place
        let mut route: Vec<Place> = vec![Place::Here; experts.len()];
        if !far.is_empty() {
            let hosts = self.hosts.read().unwrap_or_else(|p| p.into_inner());
            let allowed = |h: u64| {
                u32::try_from(h).is_ok_and(|h| {
                    !benched.contains(&h)
                        && allow(h)
                        && hosts
                            .get(&h)
                            .is_some_and(|m| m.trusted || !self.opts.trusted_only)
                })
            };
            let planned = self.router.with(|r, now| {
                let Some(chosen) = r.plan_layer(&far_eids, allowed, now) else {
                    let missing: Vec<String> = far_eids
                        .iter()
                        .filter(|e| {
                            r.route(e).map_or(true, |rt| {
                                now.saturating_duration_since(rt.fetched) > r.max_age
                                    || !r.usable(&rt.hosts).into_iter().any(allowed)
                            })
                        })
                        .cloned()
                        .collect();
                    return Err(if missing.is_empty() {
                        far_eids.clone()
                    } else {
                        missing
                    });
                };
                let mut alts = Vec::with_capacity(chosen.len());
                for (e, &(host, _)) in far_eids.iter().zip(&chosen) {
                    if !hedging {
                        alts.push(Vec::new());
                        continue;
                    }
                    let others: Vec<u64> = r
                        .as_exact(&r.cached(e), host)
                        .into_iter()
                        .filter(|&o| o != host && allowed(o))
                        .collect();
                    // the router's pick first, the rest after it
                    let best = r.choose(&others, now).ok();
                    let mut a: Vec<u32> = best.iter().map(|&b| b as u32).collect();
                    a.extend(
                        others
                            .iter()
                            .filter(|&&o| Some(o) != best)
                            .map(|&o| o as u32),
                    );
                    alts.push(a);
                }
                Ok((chosen, alts))
            });
            let (chosen, alts) = match planned {
                Ok(p) => p,
                Err(missing) => return (Attempt::NoRoute(missing), Vec::new()),
            };
            for ((&i, (host, version)), a) in far.iter().zip(chosen).zip(alts) {
                route[i] = Place::Host {
                    host: host as u32,
                    version,
                    alternates: a,
                };
            }
        }
        // one item per (expert, group), its rows in key order
        let mut groups: Vec<((u32, u32), Vec<usize>)> = Vec::new();
        let mut at: HashMap<(u32, u32), usize> = HashMap::new();
        for (i, k) in keys.iter().enumerate() {
            let g = (k.0, group(k.1));
            let j = *at.entry(g).or_insert_with(|| {
                groups.push((g, Vec::new()));
                groups.len() - 1
            });
            groups[j].1.push(i);
        }
        let places = groups
            .iter()
            .map(|(g, _)| route[experts.binary_search(&g.0).unwrap_or(0)].clone())
            .collect();
        let o = self.execute(layer, keys, x, out, groups, places);
        (Attempt::Done(o.answered, o.problems), o.items)
    }

    /// Whether this process answers `layer`'s expert `e` itself (hosted here: computed here or by
    /// a paired device of this node).
    pub fn here(&self, layer: usize, e: u32) -> bool {
        self.is_local(&self.eid(layer, e))
    }

    /// One layer's items, each placed already: `groups[j]` an item's (expert, group) and its keys
    /// (indices into `keys`, rows of `x` in key order), `places[j]` where it goes (a place `Here`
    /// must be an expert this process hosts). Sent once, no retry; answered keys' rows are
    /// written to `out`.
    pub fn execute(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        groups: Vec<((u32, u32), Vec<usize>)>,
        places: Vec<Place>,
    ) -> Outcome {
        let mut res = Outcome {
            answered: vec![false; keys.len()],
            problems: Vec::new(),
            items: Vec::new(),
        };
        if keys.is_empty() {
            return res;
        }
        let h = x.len() / keys.len();
        let hosts = self.hosts.read().unwrap_or_else(|p| p.into_inner());
        let eid_of = |e: u32| self.eid(layer, e);
        let (here, there): (Vec<usize>, Vec<usize>) =
            (0..groups.len()).partition(|&j| matches!(places[j], Place::Here));
        // remote items grouped by host, hosts in order of first appearance
        let host_of = |j: usize| match &places[j] {
            Place::Host { host, .. } => *host,
            Place::Here => 0,
        };
        let mut order: Vec<u32> = Vec::new();
        for &j in &there {
            let host = host_of(j);
            if !order.contains(&host) {
                order.push(host);
            }
        }
        let mut sent: Vec<usize> = Vec::with_capacity(there.len());
        for &host in &order {
            sent.extend(there.iter().copied().filter(|&j| host_of(j) == host));
        }
        let mut rows = Vec::with_capacity(sent.len() * h);
        let mut items = Vec::with_capacity(sent.len());
        let mut xs = Vec::with_capacity(sent.len());
        let mut draws = Vec::with_capacity(sent.len());
        for &j in &sent {
            let ks = &groups[j].1;
            let Place::Host {
                host,
                version,
                alternates,
            } = places[j].clone()
            else {
                continue;
            };
            let row = rows.len() / h.max(1);
            for &i in ks {
                rows.extend_from_slice(&x[i * h..(i + 1) * h]);
            }
            let r = self.uniform();
            let draw = (r < hosts.get(&host).map_or(0.0, |m| m.rate)).then_some(r);
            xs.push(draw.map(|_| rows[row * h..].to_vec()));
            draws.push(draw);
            items.push(Item {
                expert: eid_of(groups[j].0 .0),
                row,
                rows: ks.len(),
                version,
                host,
                alternates,
                keep: draw.is_some(),
            });
        }
        let ahead = order
            .iter()
            .filter_map(|o| hosts.get(o).map(|m| m.ahead))
            .min()
            .unwrap_or(0);
        let hedger = self.hedger.as_deref();
        let deadline = order
            .iter()
            .map(|o| {
                let n: usize = items
                    .iter()
                    .filter(|it| it.host == *o)
                    .map(|it| it.rows)
                    .sum();
                let base = hosts
                    .get(o)
                    .and_then(|m| m.base_s)
                    .unwrap_or_else(|| deadline_base_s(hedger, *o));
                base + self.opts.row_s * (n + ahead) as f64
            })
            .fold(0.0, f64::max);
        let mut call_hosts: HashMap<u32, Host> = HashMap::new();
        for it in &items {
            for id in std::iter::once(&it.host).chain(&it.alternates) {
                if let Some(m) = hosts.get(id) {
                    call_hosts.entry(*id).or_insert_with(|| m.host.clone());
                }
            }
        }
        let hedging = self.opts.hedge && hedger.is_some();
        let mut max_hedges = 0;
        if let (true, Some(hg)) = (hedging, hedger) {
            for (id, host) in call_hosts.iter_mut() {
                host.hedge_ms = hg.deadline_ms(*id as u64);
            }
            max_hedges = hg.with(|h| h.budget(order.len()));
        }
        let encodings: HashMap<u32, i32> =
            call_hosts.iter().map(|(k, v)| (*k, v.encoding)).collect();
        drop(hosts);

        let req = (!items.is_empty()).then(|| LayerRequest {
            layer: layer as u32,
            source_shard: self.opts.source_shard,
            source_board: self.opts.source_board,
            hidden: h,
            rows: &rows,
            items: items.clone(),
            hosts: call_hosts,
            max_hedges,
            deadline: Duration::from_secs_f64(deadline.max(0.001)),
            stop_after: 0.0,
        });
        if req.is_some() {
            self.router
                .with(|r, _| order.iter().for_each(|&o| r.begin(o as u64)));
        }
        let compute_here = |out: &mut [f32]| -> Vec<(LocalAnswer, bool)> {
            let mine: Vec<(String, &[usize])> = here
                .iter()
                .map(|&j| (eid_of(groups[j].0 .0), groups[j].1.as_slice()))
                .collect();
            let devices = self.on_devices(layer, &mine, x, h);
            let todo: Vec<usize> = (0..mine.len()).filter(|&i| devices[i].is_none()).collect();
            let mut here_ans = self.compute_local_layer(&mine, &todo, x, out, h);
            devices
                .into_iter()
                .enumerate()
                .map(|(i, d)| match d {
                    Some(a) => (a, true),
                    None => (here_ans.remove(&i).expect("computed"), false),
                })
                .collect()
        };
        // the far calls run on the runtime while this thread computes the local experts
        let (o, mine) = match req {
            None => (None, compute_here(out)),
            Some(req) if here.is_empty() => (
                Some(self.rt.block_on(self.client.dispatch_layer(req))),
                Vec::new(),
            ),
            Some(req) => std::thread::scope(|s| {
                let t = s.spawn(|| self.rt.block_on(self.client.dispatch_layer(req)));
                let mine = compute_here(out);
                match t.join() {
                    Ok(o) => (Some(o), mine),
                    Err(p) => std::panic::resume_unwind(p),
                }
            }),
        };
        if o.is_some() {
            self.router
                .with(|r, _| order.iter().for_each(|&o| r.end(o as u64)));
        }

        let mut records = Vec::new();
        let node = self.router.with(|r, _| r.node_id);
        for (&j, ((ans, ms), on_device)) in here.iter().zip(mine) {
            let ks = &groups[j].1;
            let eid = eid_of(groups[j].0 .0);
            let ok = ans.is_ok();
            match ans {
                Ok(y) => {
                    for (m, &i) in ks.iter().enumerate() {
                        if let Some(y) = &y {
                            out[i * h..(i + 1) * h].copy_from_slice(&y[m * h..(m + 1) * h]);
                        }
                        res.answered[i] = true;
                    }
                    let mut c = json!({
                        "layer": layer, "expert": eid, "host": node,
                        "board": self.opts.source_board, "enc": "FP32",
                        "ms": (ms * 100.0).round() / 100.0, "rows": ks.len(), "here": true,
                    });
                    if on_device {
                        c["device"] = json!(true);
                    }
                    records.push((groups[j].0 .1, c));
                }
                Err(e) => res.problems.push(format!("{eid} here: {e}")),
            }
            res.items.push(SentItem {
                key: groups[j].0,
                keys: ks.clone(),
                host: None,
                answered_by: ok.then_some(node as u32),
                sent_to: Vec::new(),
            });
        }
        let Some(mut o) = o else {
            self.keep_calls(records);
            return res;
        };
        book(Some(&self.router), hedger, order.len(), &o);
        let boards: HashMap<u32, i64> = self.router.with(|r, _| {
            o.items
                .iter()
                .map(|it| (it.host, r.facts(it.host as u64).map_or(0, |f| f.board)))
                .collect()
        });
        let sink = self.book.read().unwrap_or_else(|p| p.into_inner()).clone();
        let mut failed = Vec::new();
        for (n, it) in items.iter().enumerate() {
            let ks = &groups[sent[n]].1;
            // every host a call carrying this item went to: the first host and any hedge
            let sent_to: Vec<u32> = o
                .calls
                .iter()
                .filter(|c| c.idx.contains(&n))
                .map(|c| c.host)
                .collect();
            let r = &mut o.items[n];
            let mut done = SentItem {
                key: groups[sent[n]].0,
                keys: ks.clone(),
                host: Some(it.host),
                answered_by: None,
                sent_to,
            };
            if r.status == ok() {
                let y = &o.out[it.row * h..(it.row + it.rows) * h];
                if y.iter().all(|v| v.is_finite()) {
                    for (m, &i) in ks.iter().enumerate() {
                        out[i * h..(i + 1) * h].copy_from_slice(&y[m * h..(m + 1) * h]);
                        res.answered[i] = true;
                    }
                    let ms = call_ms(&o.calls, r.host, n);
                    let enc = encodings.get(&r.host).copied().unwrap_or(quant::FP32);
                    let mut c = json!({
                        "layer": layer, "expert": it.expert, "host": r.host,
                        "board": boards.get(&r.host).copied().unwrap_or(0),
                        "enc": encoding_name(enc),
                        "ms": (ms * 100.0).round() / 100.0, "rows": it.rows,
                    });
                    if r.on_device {
                        c["device"] = json!(true);
                    }
                    if r.hedged {
                        c["hedged"] = json!(true);
                    }
                    records.push((groups[sent[n]].0 .1, c));
                    // the log keeps its copy: only drawn items carry a reply, so this is rare
                    if let (Some(b), Some(x), Some(reply)) = (&sink, &xs[n], r.reply.as_ref()) {
                        b.sampled(Check {
                            host: r.host,
                            expert: it.expert.clone(),
                            layer,
                            e: groups[sent[n]].0 .0,
                            x: x.clone(),
                            rows: it.rows,
                            encoding: enc,
                            kernel: r.kernel,
                            reply: reply.clone(),
                        });
                    }
                    done.answered_by = Some(r.host);
                    res.items.push(done);
                    continue;
                }
                r.status = STATUS_BAD_REPLY;
            }
            res.items.push(done);
            failed.push(it.host);
            let why = o
                .calls
                .iter()
                .find(|c| c.host == r.host && c.idx.contains(&n) && c.error.is_some())
                .and_then(|c| c.error.clone());
            res.problems.push(match why {
                Some(e) => format!(
                    "{} on host {}: {} ({e})",
                    it.expert,
                    r.host,
                    status_name(r.status)
                ),
                None => format!(
                    "{} on host {}: {}",
                    it.expert,
                    r.host,
                    status_name(r.status)
                ),
            });
        }
        if let Some(b) = &sink {
            // work receipts: every answer a host computed, per call (a hedge's losing copy too)
            for c in o.calls.iter().filter(|c| !c.ok_idx.is_empty()) {
                let experts: Vec<&str> =
                    c.ok_idx.iter().map(|&i| items[i].expert.as_str()).collect();
                let rows: usize = c.ok_idx.iter().map(|&i| items[i].rows).sum();
                b.answered(c.host, &experts, rows);
            }
        }
        if !failed.is_empty() {
            let now = Instant::now();
            let mut f = lock(&self.failed);
            for host in failed {
                f.insert(host, now);
            }
        }
        self.keep_calls(records);
        if self.opts.log_layers {
            lock(&self.log).push(LayerLog {
                layer: layer as u32,
                keys: sent.iter().map(|&j| groups[j].0).collect(),
                items,
                xs,
                draws,
                outcome: o,
                hosts: order.len(),
            });
        }
        res
    }

    fn keep_calls(&self, records: Vec<(u32, Value)>) {
        if self.opts.record_calls && !records.is_empty() {
            lock(&self.calls).extend(records);
        }
    }

    /// The items among `mine` (expert, its rows `ks` of `x`) whose expert a connected paired
    /// device holds (`Engine::devices`), sent to it in one call (`Engine::on_devices`). An item
    /// the device did not answer OK, with a finite answer of the right size, is None: computed
    /// here instead.
    fn on_devices(
        &self,
        layer: usize,
        mine: &[(String, &[usize])],
        x: &[f32],
        h: usize,
    ) -> Vec<Option<LocalAnswer>> {
        let mut out: Vec<Option<LocalAnswer>> = vec![None; mine.len()];
        let Some(engine) = self.local.as_ref() else {
            return out;
        };
        let Some(hub) = engine.devices.hub().filter(|h| h.serving()) else {
            return out;
        };
        let idx: Vec<usize> = (0..mine.len()).filter(|&i| hub.holds(&mine[i].0)).collect();
        if idx.is_empty() {
            return out;
        }
        let t0 = Instant::now();
        let mut items = Vec::with_capacity(idx.len());
        for &i in &idx {
            let (eid, ks) = &mine[i];
            let mut xs = Vec::with_capacity(ks.len() * h);
            for &k in ks.iter() {
                xs.extend_from_slice(&x[k * h..(k + 1) * h]);
            }
            let Ok(data) = quant::encode(&xs, quant::FP32) else {
                return out;
            };
            items.push(pb::ExpertWork {
                expert_id: eid.clone(),
                tensor: Some(pb::Tensor {
                    data,
                    encoding: quant::FP32,
                    shape: vec![ks.len() as u32, h as u32],
                }),
                ..Default::default()
            });
        }
        let batch = pb::ExpertBatch {
            items,
            source_shard_id: self.opts.source_shard,
            source_board_id: self.opts.source_board,
            layer_index: layer as u32,
            ..Default::default()
        };
        let answers = self.rt.block_on(engine.on_devices(batch));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let ok = pb::DispatchStatus::Ok as i32;
        for (&i, a) in idx.iter().zip(answers) {
            let n = mine[i].1.len() * h;
            let y = a
                .filter(|r| r.status == ok)
                .and_then(|r| r.output)
                .and_then(|t| quant::decode(&t.data, t.encoding, n).ok())
                .filter(|y| y.len() == n && y.iter().all(|v| v.is_finite()));
            out[i] = y.map(|y| (Ok(Some(y)), ms));
        }
        out
    }

    /// The experts `todo` of `mine` this process hosts, each on its rows of `x`. Brahma-kernels
    /// experts run together in one `run_layer` call on this process's compute thread count, as
    /// the engine's held experts did, so a layer's experts share every core; each one alone on one
    /// thread, one after another, left a 32-core box reading prompts at a tenth of the engine's
    /// speed. An expert whose keys are one run (the engine sends a pass's keys expert by expert,
    /// so a prompt's are) reads its rows of `x` and writes its answer into `out` where they lie,
    /// with no copy either way. Any other layout goes through `compute_local`. -> answers by
    /// index into `mine`.
    fn compute_local_layer(
        &self,
        mine: &[(String, &[usize])],
        todo: &[usize],
        x: &[f32],
        out: &mut [f32],
        h: usize,
    ) -> HashMap<usize, LocalAnswer> {
        let mut answers = HashMap::with_capacity(todo.len());
        let Some(engine) = self.local.as_ref() else {
            for &i in todo {
                answers.insert(i, (Err("no local store".to_string()), 0.0));
            }
            return answers;
        };
        let t0 = Instant::now();
        // the kernel experts, grouped by SwiGLU clamp (one model: one group)
        let mut groups: Vec<(f32, KernelGroup)> = Vec::new();
        for &i in todo {
            let (eid, ks) = &mine[i];
            match engine.get(eid) {
                Some(w) if w.hidden == h && !ks.is_empty() => {
                    if let crate::store::Weights::Kernel(_) = w.weights {
                        match groups.iter_mut().find(|g| g.0 == w.swiglu_limit) {
                            Some(g) => g.1.push((i, w)),
                            None => groups.push((w.swiglu_limit, vec![(i, w)])),
                        }
                        continue;
                    }
                    answers.insert(i, self.compute_local(eid, ks, x, h));
                }
                _ => {
                    answers.insert(i, self.compute_local(eid, ks, x, h));
                }
            }
        }
        let threads = match engine
            .kernel_threads
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            0 => engine.pool.threads,
            n => n,
        }
        .max(1);
        // the first key of an expert whose keys are one run
        let run = |ks: &[usize]| {
            ks.iter()
                .enumerate()
                .all(|(m, &k)| k == ks[0] + m)
                .then_some(ks[0])
        };
        for (limit, ws) in groups {
            // per expert: its rows' inputs, gathered only when its keys are not one run
            let gathered: Vec<Option<Vec<f32>>> = ws
                .iter()
                .map(|(i, _)| {
                    let ks = mine[*i].1;
                    run(ks).is_none().then(|| {
                        let mut v = Vec::with_capacity(ks.len() * h);
                        for &k in ks {
                            v.extend_from_slice(&x[k * h..(k + 1) * h]);
                        }
                        v
                    })
                })
                .collect();
            let mut owned: Vec<Vec<f32>> = gathered
                .iter()
                .map(|g| g.as_ref().map_or_else(Vec::new, |v| vec![0f32; v.len()]))
                .collect();
            // the runs' slices of `out`, carved in key order: (position in ws, slice)
            let mut runs: Vec<(usize, usize, usize)> = ws
                .iter()
                .enumerate()
                .filter_map(|(p, (i, _))| run(mine[*i].1).map(|k| (k, mine[*i].1.len(), p)))
                .collect();
            runs.sort_unstable();
            let mut slots: Vec<Option<&mut [f32]>> = (0..ws.len()).map(|_| None).collect();
            let mut rest: &mut [f32] = &mut *out;
            let mut at = 0;
            for &(k, n, p) in &runs {
                let (_, tail) = std::mem::take(&mut rest).split_at_mut((k - at) * h);
                let (mine_out, tail) = tail.split_at_mut(n * h);
                slots[p] = Some(mine_out);
                rest = tail;
                at = k + n;
            }
            let r = {
                let mut jobs: Vec<brahma_kernels::Job<'_>> = ws
                    .iter()
                    .zip(slots.iter_mut())
                    .zip(owned.iter_mut())
                    .zip(&gathered)
                    .map(|((((i, w), slot), own), g)| {
                        let crate::store::Weights::Kernel(e) = &w.weights else {
                            unreachable!("grouped as kernels")
                        };
                        let ks = mine[*i].1;
                        let xv = match g {
                            Some(v) => v.as_slice(),
                            None => &x[ks[0] * h..(ks[0] + ks.len()) * h],
                        };
                        let out = match slot.as_deref_mut() {
                            Some(o) => o,
                            None => own.as_mut_slice(),
                        };
                        brahma_kernels::Job {
                            expert: e,
                            x: xv,
                            m: ks.len(),
                            out,
                        }
                    })
                    .collect();
                let opts = brahma_kernels::Opts {
                    swiglu_limit: limit,
                    ..brahma_kernels::Opts::threads(threads)
                };
                brahma_kernels::run_layer(&mut jobs, &opts).map_err(|e| e.to_string())
            };
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            for (((i, _), slot), own) in ws.iter().zip(slots).zip(owned) {
                let (y, rows) = match slot {
                    Some(o) => (None, &*o),
                    None => (Some(own), &[][..]),
                };
                let finite = y.as_deref().unwrap_or(rows).iter().all(|v| v.is_finite());
                let a = match &r {
                    Err(e) => Err(e.clone()),
                    Ok(()) if !finite => Err("its answer is not finite".to_string()),
                    Ok(()) => Ok(y),
                };
                answers.insert(*i, (a, ms));
            }
        }
        answers
    }

    /// An expert this process hosts, on the rows `ks` of `x`, FP32 throughout.
    fn compute_local(&self, eid: &str, ks: &[usize], x: &[f32], h: usize) -> LocalAnswer {
        let t0 = Instant::now();
        let run = || -> Result<Vec<f32>, String> {
            let engine = self.local.as_ref().ok_or("no local store")?;
            let w = engine
                .get(eid)
                .ok_or_else(|| format!("{eid} is no longer hosted here"))?;
            if w.hidden != h {
                return Err(format!("{eid} takes rows of {}, not {h}", w.hidden));
            }
            let mut xs = Vec::with_capacity(ks.len() * h);
            for &i in ks {
                xs.extend_from_slice(&x[i * h..(i + 1) * h]);
            }
            let mut y = vec![0f32; xs.len()];
            engine.compute.swiglu(&w, &xs, ks.len(), &mut y)?;
            if !y.iter().all(|v| v.is_finite()) {
                return Err("its answer is not finite".into());
            }
            Ok(y)
        };
        let r = run().map(Some);
        (r, t0.elapsed().as_secs_f64() * 1e3)
    }
}

/// The milliseconds of the call from `host` that answered item `n`.
fn call_ms(calls: &[CallRecord], host: u32, n: usize) -> f64 {
    calls
        .iter()
        .find(|c| c.host == host && c.ok_idx.contains(&n))
        .map_or(0.0, |c| c.ms)
}

impl brahma_engine::Remote for MeshRemote {
    /// The layer's experts here and on the mesh; what no host answered goes once more through the
    /// router's next choice (the failed hosts benched), and the pass fails if that is not answered
    /// either.
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if keys.is_empty() {
            return Ok(());
        }
        let h = x.len() / keys.len();
        if h == 0 || x.len() != keys.len() * h || out.len() != x.len() {
            return Err(format!(
                "layer {layer}: {} keys with {} input and {} output floats",
                keys.len(),
                x.len(),
                out.len()
            ));
        }
        let (answered, first) = match self.attempt(layer, keys, x, out) {
            Attempt::Done(a, p) => (a, p),
            Attempt::NoRoute(m) => {
                return Err(format!(
                    "layer {layer}: no fresh route to an allowed host for {}",
                    m.join(", ")
                ))
            }
        };
        let todo: Vec<usize> = (0..keys.len()).filter(|&i| !answered[i]).collect();
        if todo.is_empty() {
            return Ok(());
        }
        let ks: Vec<(u32, u32)> = todo.iter().map(|&i| keys[i]).collect();
        let mut xs = Vec::with_capacity(todo.len() * h);
        for &i in &todo {
            xs.extend_from_slice(&x[i * h..(i + 1) * h]);
        }
        let mut o = vec![0f32; xs.len()];
        let (again, second) = match self.attempt(layer, &ks, &xs, &mut o) {
            Attempt::Done(a, p) => (a, p),
            Attempt::NoRoute(m) => {
                return Err(format!(
                    "layer {layer}: no host answered ({}), and no other allowed copy of {}",
                    first.join("; "),
                    m.join(", ")
                ))
            }
        };
        for (j, &i) in todo.iter().enumerate() {
            if again[j] {
                out[i * h..(i + 1) * h].copy_from_slice(&o[j * h..(j + 1) * h]);
            }
        }
        if again.iter().all(|a| *a) {
            return Ok(());
        }
        Err(format!(
            "layer {layer}: no host answered, twice ({}; then {})",
            first.join("; "),
            second.join("; ")
        ))
    }
}
