// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's control loop in brahma-expertd: the routing registry (registry.rs), lease
//! keeping (leases.rs), batched route invalidations and the two-phase expert move (design review
//! fix #6):
//!
//! 1. copy: the destination pulls the weights straight from the source (or builds them from the
//!    model files when there is no trusted source)
//! 2. confirm: the checksums on both sides must match
//! 3. commit: a registry compare-and-set bumps the routing version
//! 4. notify: an invalidation to every node of the model, with retries
//! 5. drain: the source keeps serving in-flight calls, then evicts
//!
//! A failure before step 3 leaves the old route untouched.
//!
//! Placement is decided here too (policy.rs, the actions in coordinator/placer.rs): the first
//! assignment, re-homing the experts the lease keeper reports with no live copy, replica top-up,
//! the rebalance when the expert ring's members change, reconcile and the edge-layer rule. The
//! node pushes what only it knows (control op `coord_policy`: members with trust, certification
//! and the models they serve, configuration and call-latency floors) and starts a plasticity
//! tick each control tick (`coord_telemetry`, over the members' reports this process keeps:
//! `node_report` on its ports, its own node's `telemetry_push`; `coord_reports` reads them) and
//! asks for what its own planners need (`coord_homes`, `coord_exclude`, `coord_surplus`,
//! `coord_plan`). Co-activation placement (coordinator/graph.rs) and plasticity
//! (coordinator/plasticity.rs) run here; its moves (`coord_move`,
//! `coord_cas`, `coord_retire`) get the same policy. The front answers the hosts' `renew`,
//! `route_get` and `routes_all` itself (server.rs). It calls its members through `NodeLink`
//! (coordinator/nodelink.rs: from this process, on the routes the node gives), and an order
//! about this model's experts never goes to a member of another model (MODEL_OPS). The node gets
//! the live routes, the hosts held suspect, and what happened (events, counters) over the bridge
//! (`front_routes`), at most every PUSH_DEBOUNCE: its pages and plasticity read that copy.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Map, Value};
use tokio::sync::{oneshot, Notify, Semaphore};
use tokio::task::JoinHandle;

use crate::discovery::now_s;
use crate::leases::{LeaseKeeper, LEASE_BEAT_S};
use crate::policy::Policy;
use crate::registry::{LiveRoutes, Registry, RouteRecord};
use crate::server::Engine;

pub mod graph;
pub mod links;
pub mod nodelink;
pub mod placer;
pub mod plasticity;
pub use placer::{ring_key, PLACE_CONCURRENCY};

/// Route changes this close together go out in one call per node.
pub const INVALIDATION_BATCH: Duration = Duration::from_millis(20);
/// Routes per `invalidate_routes` call.
pub const INVALIDATION_CHUNK: usize = 2048;
pub const INVALIDATION_TIMEOUT: Duration = Duration::from_secs(2);
/// A suspect host is probed at most this often.
pub const PROBE_EVERY_S: f64 = 1.0;
/// The node's copy of the routes is brought up to date at most this often.
pub const PUSH_DEBOUNCE: Duration = Duration::from_millis(50);
/// How long one step of a move may take (pulling a large expert).
pub const MOVE_STEP: Duration = Duration::from_secs(60);
/// Coordinator ops the hosts call on the node's ports (federated members: their own id only).
pub const OPS: [&str; 3] = ["renew", "route_get", "routes_all"];
/// Orders about this model's experts: never sent to a member of another model, and they carry
/// the model's id so the member checks the order is for its own.
pub const MODEL_OPS: [&str; 5] = [
    "host_experts",
    "pull_expert",
    "drop_expert",
    "release_expert",
    "invalidate_routes",
];
/// The largest Control body a federated session may send (node.py SESSION_MAX_BYTES).
pub const SESSION_MAX_BYTES: usize = 4 * 1024 * 1024;

/// What the coordinator needs of its node and members (MeshLink; a fake in tests).
pub trait NodeLink: Send + Sync + 'static {
    /// One Control call to member `node` (the node itself included): its JSON answer.
    fn call(
        &self,
        node: i64,
        op: &str,
        payload: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>>;
    /// A hexastore op of this node's store (hexastore.rs: `store_scan`, `store_write`).
    fn store(&self, op: &str, req: Value) -> BoxFuture<'static, Result<Value, String>>;
    /// Ping a suspect host: Some(why) when its process is gone, None when it answers or is slow.
    fn probe(&self, node: i64, addr: &str) -> BoxFuture<'static, Option<String>>;
    /// The node's copy of the routes and the lease keeper's news.
    fn push(&self, update: Value) -> BoxFuture<'static, Result<(), String>>;
}

/// How to start: where the routes persist (None: memory only) and the lease timing.
#[derive(Clone, Debug)]
pub struct Settings {
    pub node_id: i64,
    pub path: Option<PathBuf>,
    pub lease_ttl_s: f64,
    pub hold_s: f64,
    /// None: no lease loop and no stall credit (tests step by hand)
    pub beat_s: Option<f64>,
}

/// A move the node asked for, its policy already applied (which source is trusted and of this
/// model; the destination may hold the expert).
#[derive(Clone, Debug)]
pub struct Move {
    pub eid: String,
    /// the copy that gives way (when !keep_src), and the one copied from when `src_member`
    pub src: Option<i64>,
    /// the source is a member to copy from and release; otherwise the destination builds it
    pub src_member: bool,
    pub dst: i64,
    pub keep_src: bool,
    pub change: String,
    pub quiet: bool,
    pub home: Option<i64>,
}

#[derive(Default)]
struct Outbox {
    events: Vec<Value>,
    counts: BTreeMap<String, f64>,
}

struct St {
    reg: Registry,
    keeper: LeaseKeeper,
    pending: HashSet<String>,
    /// the members whose leases count (this model's); None before the node has a view
    view: Option<BTreeSet<i64>>,
    /// who gets route invalidations: this model's members
    same: Vec<i64>,
    /// every member: a federated caller must be one
    all: HashSet<i64>,
    /// LAN member -> address, remembered for probes
    addrs: HashMap<i64, String>,
    probing: HashSet<i64>,
    probed_at: HashMap<i64, f64>,
    out: Outbox,
    /// experts with no live copy, waiting for members to be placed on
    homeless: Vec<String>,
    /// expert -> when its route last changed here (a cool-down for the next move)
    changed: HashMap<String, f64>,
}

struct Queued {
    version: u64,
    hosts: Vec<i64>,
    change: String,
    waiters: Vec<oneshot::Sender<usize>>,
}

#[derive(Default)]
struct Inval {
    queue: BTreeMap<String, Queued>,
    flushing: bool,
    task: Option<JoinHandle<()>>,
}

/// What the node's copy was last told.
#[derive(Default)]
struct Sent {
    routes: Option<LiveRoutes>,
    held: BTreeSet<String>,
    suspect: BTreeMap<i64, f64>,
}

pub struct Coordinator {
    pub node_id: i64,
    link: Arc<dyn NodeLink>,
    st: Mutex<St>,
    inval: Mutex<Inval>,
    wake: Notify,
    sent: tokio::sync::Mutex<Sent>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
    me: Weak<Coordinator>,
    policy: RwLock<Policy>,
    /// re-homes in flight at once
    place_sem: Arc<Semaphore>,
    /// a rebalance runs; the follow-up (old ring, new ring) folded from changes meanwhile
    #[allow(clippy::type_complexity)]
    rebalancing: Mutex<(bool, Option<(BTreeSet<i64>, BTreeSet<i64>)>)>,
    /// co-activation placement (coordinator/graph.rs)
    graph: Mutex<graph::GraphSt>,
    /// plasticity and homeostasis (coordinator/plasticity.rs)
    plast: Mutex<plasticity::PlastSt>,
    /// the zones' links (coordinator/links.rs)
    links: Mutex<crate::linkwatch::ZoneLinks>,
    /// member -> (when, its last report): `node_report` from members (cleaned, telemetry.rs) and
    /// this node's own from its push
    reports: Mutex<BTreeMap<i64, (f64, Value)>>,
    /// a report older than 3 lease TTLs is no longer fresh
    lease_ttl_s: f64,
}

pub fn event(kind: &str, kv: Value) -> Value {
    let mut e = Map::new();
    e.insert("t".into(), json!((now_s() * 100.0).round() / 100.0));
    e.insert("kind".into(), json!(kind));
    if let Value::Object(m) = kv {
        e.extend(m);
    }
    Value::Object(e)
}

fn route_json(r: &RouteRecord, now: f64) -> Value {
    json!([r.version, r.live_hosts(now), r.home])
}

fn ids(v: Option<&Value>) -> Vec<i64> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Coordinator {
    /// Open the registry and start the lease loop and the pushes to the node.
    pub fn start(s: Settings, link: Arc<dyn NodeLink>) -> Result<Arc<Coordinator>, String> {
        let reg = match &s.path {
            Some(p) => Registry::open(p, s.lease_ttl_s, now_s())?,
            None => Registry::memory(s.lease_ttl_s),
        };
        let c = Arc::new_cyclic(|me| Coordinator {
            node_id: s.node_id,
            link,
            st: Mutex::new(St {
                reg,
                keeper: LeaseKeeper::new(s.lease_ttl_s, s.hold_s, s.beat_s),
                pending: HashSet::new(),
                view: None,
                same: Vec::new(),
                all: HashSet::new(),
                addrs: HashMap::new(),
                probing: HashSet::new(),
                probed_at: HashMap::new(),
                out: Outbox::default(),
                homeless: Vec::new(),
                changed: HashMap::new(),
            }),
            inval: Mutex::new(Inval::default()),
            wake: Notify::new(),
            sent: tokio::sync::Mutex::new(Sent::default()),
            tasks: Mutex::new(Vec::new()),
            me: me.clone(),
            policy: RwLock::new(Policy::new(s.node_id)),
            place_sem: Arc::new(Semaphore::new(PLACE_CONCURRENCY)),
            rebalancing: Mutex::new((false, None)),
            graph: Mutex::new(graph::GraphSt::new()),
            plast: Mutex::new(plasticity::PlastSt::default()),
            links: Mutex::new(crate::linkwatch::ZoneLinks::default()),
            reports: Mutex::new(BTreeMap::new()),
            lease_ttl_s: s.lease_ttl_s,
        });
        let mut tasks = vec![tokio::spawn(push_loop(Arc::downgrade(&c)))];
        if let Some(beat) = s.beat_s {
            tasks.push(tokio::spawn(lease_loop(Arc::downgrade(&c), beat)));
            tasks.push(tokio::spawn(edges_loop(Arc::downgrade(&c))));
            tasks.push(tokio::spawn(graph_loop(Arc::downgrade(&c))));
            tasks.push(tokio::spawn(links_loop(Arc::downgrade(&c))));
        }
        *c.tasks.lock().unwrap() = tasks;
        Ok(c)
    }

    /// Stop the loops and write the last routes to disk. Waiters on a stopped flush read 0.
    pub fn stop(&self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
        if let Some(t) = self.inval.lock().unwrap().task.take() {
            t.abort();
        }
        let mut st = self.st.lock().unwrap();
        st.reg.close();
    }

    /// Run `f` on the registry (tests and the snapshot).
    pub fn with_registry<T>(&self, f: impl FnOnce(&mut Registry) -> T) -> T {
        f(&mut self.st.lock().unwrap().reg)
    }

    /// Run `f` on the lease keeper and the registry (tests).
    pub fn with_keeper<T>(&self, f: impl FnOnce(&mut LeaseKeeper, &mut Registry) -> T) -> T {
        let st = &mut *self.st.lock().unwrap();
        f(&mut st.keeper, &mut st.reg)
    }

    pub fn pending(&self) -> HashSet<String> {
        self.st.lock().unwrap().pending.clone()
    }

    // -- the node's membership ---------------------------------------------------------------

    /// The members as the node sees them: `same` (this model's, who get invalidations), `view`
    /// (there is a view yet: before it only leases count), `all`, and the LAN addresses to
    /// probe. Hosts that `departed` the view are made suspect at once.
    pub fn set_view(
        &self,
        same: Vec<i64>,
        view: bool,
        all: Vec<i64>,
        addrs: HashMap<i64, String>,
        departed: &BTreeSet<i64>,
    ) {
        {
            let mut st = self.st.lock().unwrap();
            st.view = view.then(|| same.iter().copied().collect());
            st.same = same;
            st.all = all.into_iter().collect();
            st.addrs.extend(addrs);
        }
        if !departed.is_empty() {
            self.lease_pass(departed);
        }
        self.wake.notify_one();
    }

    pub fn is_member(&self, node: i64) -> bool {
        self.st.lock().unwrap().all.contains(&node)
    }

    // -- the members' reports (telemetry.rs) ---------------------------------------------------

    /// Keep `node`'s report: a member's `node_report` (cleaned by the caller) or this node's own.
    pub fn report(&self, node: i64, t: Value) {
        self.reports.lock().unwrap().insert(node, (now_s(), t));
    }

    /// The members' reports younger than 3 lease TTLs (older ones are dropped).
    pub fn fresh_reports(&self) -> BTreeMap<i64, Value> {
        let now = now_s();
        let all = self.st.lock().unwrap().all.clone();
        let mut r = self.reports.lock().unwrap();
        r.retain(|_, (at, _)| now - *at < 3.0 * self.lease_ttl_s);
        r.iter()
            .filter(|(n, _)| all.contains(n))
            .map(|(&n, (_, t))| (n, t.clone()))
            .collect()
    }

    // -- leases -----------------------------------------------------------------------------

    /// Apply host liveness: queue the route changes, re-home the experts left with no live copy
    /// and, after a host died, top up the copies it held. Never waits on the network. -> the
    /// number of route changes.
    pub fn lease_pass(&self, departed: &BTreeSet<i64>) -> usize {
        let now = now_s();
        let mut dead = false;
        let (changes, probe, rehome) = {
            let st = &mut *self.st.lock().unwrap();
            let res = st
                .keeper
                .step(&mut st.reg, now, st.view.as_ref(), departed, &st.pending);
            for (kind, kv) in res.events {
                if kind == "LEASE_STALL" {
                    let s = kv["seconds"].as_f64().unwrap_or(0.0);
                    *st.out.counts.entry("lease_stall_s".into()).or_default() += s;
                    log::info!("coordinator loop stalled {s:.1}s; leases credited for it");
                    continue;
                }
                if kind == "LEASE_EXPIRED" {
                    dead = true; // gone for good: copies it held are made again
                }
                log::info!("{kind} {kv}");
                st.out.events.push(event(kind, kv));
            }
            let changes: Vec<(String, u64, Vec<i64>, &str)> = res
                .changes
                .iter()
                .map(|(r, c)| (r.expert_id.clone(), r.version, r.live_hosts(now), *c))
                .collect();
            let mut probe = Vec::new();
            for &h in st.keeper.suspect.keys() {
                if h == self.node_id
                    || st.probing.contains(&h)
                    || now - st.probed_at.get(&h).copied().unwrap_or(0.0) < PROBE_EVERY_S
                {
                    continue;
                }
                if let Some(a) = st.addrs.get(&h) {
                    probe.push((h, a.clone()));
                }
            }
            for (h, _) in &probe {
                st.probing.insert(*h);
                st.probed_at.insert(*h, now);
            }
            (changes, probe, res.rehome)
        };
        let n = changes.len();
        for (eid, v, hosts, change) in changes {
            drop(self.notify(&eid, v, hosts, change));
        }
        for (h, addr) in probe {
            let Some(me) = self.me.upgrade() else { break };
            tokio::spawn(async move { me.probe(h, addr).await });
        }
        self.rehome(rehome);
        if dead {
            let wanted = {
                let p = self.policy();
                p.assigned && (p.replicas > 1 || !p.hot.is_empty())
            };
            if let Some(me) = self.me.upgrade().filter(|_| wanted) {
                tokio::spawn(async move { me.top_up().await });
            }
        }
        self.wake.notify_one();
        n
    }

    /// One Control call to member `node` (the node itself included). An order about this model's
    /// experts is refused for a member of another model and carries the model's id.
    fn call(
        &self,
        node: i64,
        op: &str,
        payload: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>> {
        let mut payload = match payload {
            Value::Null => json!({}),
            p => p,
        };
        if MODEL_OPS.contains(&op) {
            let p = self.policy();
            if p.foreign().contains(&node) {
                let e = format!("{op}: node {node} runs another model");
                return async move { Err(e) }.boxed();
            }
            if let (Some(id), Value::Object(m)) = (&p.model_id, &mut payload) {
                m.insert("model_id".into(), json!(id));
            }
        }
        self.link.call(node, op, payload, timeout)
    }

    async fn probe(&self, h: i64, addr: String) {
        let verdict = self.link.probe(h, &addr).await;
        let dead = {
            let mut st = self.st.lock().unwrap();
            st.probing.remove(&h);
            match &verdict {
                Some(why) if st.keeper.confirm_dead(h, why) => {
                    *st.out.counts.entry("probe_dead".into()).or_default() += 1.0;
                    true
                }
                _ => false,
            }
        };
        if dead {
            self.lease_pass(&BTreeSet::new());
        }
    }

    /// A route read can be the first thing to run after a stall of this process: credit the
    /// stall before answering (a stall-lapsed lease must not answer "no live host").
    fn lease_catchup(st: &mut St) {
        if st.keeper.last_step.is_some() {
            let s = st.keeper.credit_stall(&mut st.reg, now_s());
            if s > 0.0 {
                *st.out.counts.entry("lease_stall_s".into()).or_default() +=
                    (s * 100.0).round() / 100.0;
            }
        }
    }

    // -- the hosts' ops ---------------------------------------------------------------------

    /// `renew`, `route_get`, `routes_all`, as the node's ports answer them. Errors read as the
    /// node's did ("ValueError: ...").
    pub fn serve(&self, op: &str, p: &Value) -> Result<Value, String> {
        let st = &mut *self.st.lock().unwrap();
        match op {
            "renew" => {
                let nid = p
                    .get("node_id")
                    .and_then(|v| v.as_i64().or_else(|| v.as_str()?.trim().parse().ok()))
                    .ok_or("KeyError: 'node_id'")?;
                let now = now_s();
                match p.get("experts").filter(|v| !v.is_null()) {
                    Some(v) => {
                        let list = v
                            .as_array()
                            .ok_or("ValueError: renew: experts must be a list")?;
                        let unknown = st.reg.renew(nid, Some(list), None, now).unwrap_or_default();
                        // a suspect host that comes back claims the routes it was taken off: they
                        // are restored (leases.rs back), so it must not be told to drop them
                        let keep = st.keeper.suspended.get(&nid);
                        let drop: Vec<String> = unknown
                            .into_iter()
                            .filter(|e| {
                                !st.pending.contains(e) && !keep.is_some_and(|k| k.contains(e))
                            })
                            .collect();
                        Ok(json!({"drop": drop}))
                    }
                    None => {
                        let digest = p.get("digest").and_then(Value::as_str);
                        Ok(match st.reg.renew(nid, None, digest, now) {
                            Some(_) => json!({"drop": []}),
                            None => json!({"drop": [], "resend": true}),
                        })
                    }
                }
            }
            "route_get" => {
                Self::lease_catchup(st);
                let eid = p
                    .get("expert_id")
                    .and_then(Value::as_str)
                    .ok_or("KeyError: 'expert_id'")?;
                let now = now_s();
                Ok(st.reg.get(eid).map_or(
                    Value::Null,
                    |r| json!({"version": r.version, "hosts": r.live_hosts(now)}),
                ))
            }
            "routes_all" => {
                Self::lease_catchup(st);
                let live = st.reg.live_routes(now_s());
                let m: Map<String, Value> = live
                    .iter()
                    .map(|(e, (v, hs, _))| (e.clone(), json!({"version": v, "hosts": hs})))
                    .collect();
                Ok(Value::Object(m))
            }
            other => Err(format!("ValueError: unknown coordinator op {other}")),
        }
    }

    // -- invalidations ----------------------------------------------------------------------

    /// Queue a route invalidation without waiting for it. Within INVALIDATION_BATCH every queued
    /// change goes to each node in one `invalidate_routes` call (a newer version of a route
    /// replaces an older one still queued). The receiver gets how many nodes took it (0 when the
    /// flush was stopped).
    pub fn notify(
        &self,
        eid: &str,
        version: u64,
        hosts: Vec<i64>,
        change: &str,
    ) -> oneshot::Receiver<usize> {
        let (tx, rx) = oneshot::channel();
        let start = {
            let mut q = self.inval.lock().unwrap();
            match q.queue.get_mut(eid) {
                Some(cur) => {
                    if version >= cur.version {
                        cur.version = version;
                        cur.hosts = hosts;
                        cur.change = change.to_string();
                    }
                    cur.waiters.push(tx);
                }
                None => {
                    q.queue.insert(
                        eid.to_string(),
                        Queued {
                            version,
                            hosts,
                            change: change.to_string(),
                            waiters: vec![tx],
                        },
                    );
                }
            }
            !std::mem::replace(&mut q.flushing, true)
        };
        if start {
            if let Some(me) = self.me.upgrade() {
                let t = tokio::spawn(async move { me.flush().await });
                self.inval.lock().unwrap().task = Some(t);
            }
        }
        rx
    }

    /// Announce a route change to every node and wait until it is delivered: how many took it.
    pub async fn broadcast(&self, eid: &str, version: u64, hosts: Vec<i64>, change: &str) -> usize {
        self.notify(eid, version, hosts, change).await.unwrap_or(0)
    }

    async fn flush(self: Arc<Self>) {
        loop {
            tokio::time::sleep(INVALIDATION_BATCH).await;
            let batch = {
                let mut q = self.inval.lock().unwrap();
                if q.queue.is_empty() {
                    q.flushing = false;
                    return;
                }
                std::mem::take(&mut q.queue)
            };
            let items: Vec<Value> = batch
                .iter()
                .map(|(e, q)| json!([e, q.version, q.hosts, q.change]))
                .collect();
            let members = self.st.lock().unwrap().same.clone();
            let n = items.len() as f64;
            let results =
                futures::future::join_all(members.iter().map(|&m| self.deliver(m, &items))).await;
            let ok = results.iter().filter(|&&r| r).count();
            {
                let mut st = self.st.lock().unwrap();
                let c = &mut st.out.counts;
                *c.entry("broadcasts".into()).or_default() += n;
                *c.entry("broadcast_failures".into()).or_default() +=
                    (members.len() - ok) as f64 * n;
                *c.entry("invalidation_batches".into()).or_default() += 1.0;
            }
            for q in batch.into_values() {
                for w in q.waiters {
                    let _ = w.send(ok);
                }
            }
            self.wake.notify_one();
        }
    }

    /// Every queued invalidation to one node: one call per INVALIDATION_CHUNK routes, three tries.
    async fn deliver(&self, node: i64, items: &[Value]) -> bool {
        for chunk in items.chunks(INVALIDATION_CHUNK) {
            let mut sent = false;
            for attempt in 0..3 {
                let body = json!({"routes": chunk});
                if self
                    .call(node, "invalidate_routes", body, INVALIDATION_TIMEOUT)
                    .await
                    .is_ok()
                {
                    sent = true;
                    break;
                }
                tokio::time::sleep(Duration::from_secs_f64(0.1 * 2f64.powi(attempt))).await;
            }
            if !sent {
                return false;
            }
        }
        true
    }

    // -- changes the node asks for ----------------------------------------------------------

    /// A route changed here: note when (the next move of the expert waits a cool-down).
    fn stamp(&self, eid: &str) {
        self.st
            .lock()
            .unwrap()
            .changed
            .insert(eid.to_string(), now_s());
        self.wake.notify_one();
    }

    fn route(&self, eid: &str) -> Value {
        let st = self.st.lock().unwrap();
        st.reg
            .get(eid)
            .map_or(Value::Null, |r| route_json(&r, now_s()))
    }

    /// The two-phase move (module note). -> {moved, events, counts, route}.
    pub async fn move_expert(&self, m: Move) -> Value {
        let mut events = Vec::new();
        let mut counts: BTreeMap<String, f64> = BTreeMap::new();
        if !self.st.lock().unwrap().pending.insert(m.eid.clone()) {
            return json!({"moved": false, "events": [], "counts": {}, "route": self.route(&m.eid)});
        }
        let moved = match self.move_steps(&m, &mut events, &mut counts).await {
            Ok(done) => done,
            Err(e) => {
                events.push(event(
                    "MOVE_FAILED",
                    json!({"expert": m.eid, "error": short(&e, 120)}),
                ));
                let _ = self
                    .call(m.dst, "drop_expert", json!({"expert_id": m.eid}), MOVE_STEP)
                    .await;
                false
            }
        };
        self.st.lock().unwrap().pending.remove(&m.eid);
        self.wake.notify_one();
        json!({"moved": moved, "events": events, "counts": counts, "route": self.route(&m.eid)})
    }

    async fn move_steps(
        &self,
        m: &Move,
        events: &mut Vec<Value>,
        counts: &mut BTreeMap<String, f64>,
    ) -> Result<bool, String> {
        let eid = &m.eid;
        let (version, hosts) = {
            let st = self.st.lock().unwrap();
            st.reg
                .get(eid)
                .map_or((0, Vec::new()), |r| (r.version, r.live_hosts(now_s())))
        };
        if hosts.contains(&m.dst) {
            return Ok(false);
        }
        let l = self;
        match m.src.filter(|_| m.src_member) {
            Some(src) => {
                let r = l
                    .call(
                        m.dst,
                        "pull_expert",
                        json!({"expert_id": eid, "src": src}),
                        MOVE_STEP,
                    )
                    .await?;
                let ck = l
                    .call(src, "expert_checksum", json!({"expert_id": eid}), MOVE_STEP)
                    .await?;
                let theirs = ck.get("checksum").ok_or("KeyError: 'checksum'")?;
                if r.get("checksum") != Some(theirs) {
                    l.call(m.dst, "drop_expert", json!({"expert_id": eid}), MOVE_STEP)
                        .await?;
                    events.push(event(
                        "MOVE_ABORT",
                        json!({"expert": eid, "reason": "checksum"}),
                    ));
                    return Ok(false);
                }
            }
            None => {
                l.call(m.dst, "host_experts", json!({"eids": [eid]}), MOVE_STEP)
                    .await?;
            }
        }
        let mut new_hosts = hosts.clone();
        new_hosts.push(m.dst);
        if !m.keep_src {
            if let Some(s) = m.src {
                if let Some(i) = new_hosts.iter().position(|&h| h == s) {
                    new_hosts.remove(i);
                }
            }
        }
        let (ok, new) = {
            let mut st = self.st.lock().unwrap();
            st.reg
                .cas(eid, version, &new_hosts, "ACTIVE", m.home, now_s())
        };
        let new = match (ok, new) {
            (true, Some(n)) => n,
            _ => {
                l.call(m.dst, "drop_expert", json!({"expert_id": eid}), MOVE_STEP)
                    .await?;
                events.push(event(
                    "MOVE_ABORT",
                    json!({"expert": eid, "reason": "version conflict"}),
                ));
                return Ok(false);
            }
        };
        let live = new.live_hosts(now_s());
        self.stamp(eid);
        self.broadcast(eid, new.version, live.clone(), &m.change)
            .await;
        if !m.keep_src && m.src_member {
            if let Some(s) = m.src {
                let _ = l
                    .call(
                        s,
                        "release_expert",
                        json!({"expert_id": eid, "grace": 1.0}),
                        MOVE_STEP,
                    )
                    .await;
            }
        }
        if m.quiet {
            *counts.entry(m.change.clone()).or_default() += 1.0;
        } else {
            events.push(event(
                &m.change,
                json!({"expert": eid, "src": m.src, "dst": m.dst, "version": new.version, "hosts": live}),
            ));
        }
        Ok(true)
    }

    /// Retire a clone: the route without `host` first, then the copy drains. -> {retired,
    /// events, route}; an error when the host did not take the release.
    pub async fn retire_clone(&self, eid: &str, host: i64) -> Result<Value, String> {
        let (version, mut hosts) = {
            let mut st = self.st.lock().unwrap();
            let Some(r) = st.reg.get(eid) else {
                return Ok(json!({"retired": false, "events": [], "route": Value::Null}));
            };
            let hosts = r.live_hosts(now_s());
            if !hosts.contains(&host) || hosts.len() < 2 || !st.pending.insert(eid.to_string()) {
                return Ok(
                    json!({"retired": false, "events": [], "route": route_json(&r, now_s())}),
                );
            }
            (r.version, hosts)
        };
        let r = async {
            hosts.retain(|&h| h != host);
            let ok = {
                let mut st = self.st.lock().unwrap();
                st.reg.cas(eid, version, &hosts, "ACTIVE", None, now_s()).0
            };
            if !ok {
                return Ok(Vec::new());
            }
            self.stamp(eid);
            self.broadcast(eid, version + 1, hosts.clone(), "COOLDOWN")
                .await;
            self.call(
                host,
                "release_expert",
                json!({"expert_id": eid, "grace": 1.0}),
                MOVE_STEP,
            )
            .await?;
            Ok::<_, String>(vec![event(
                "COOLDOWN",
                json!({"expert": eid, "host": host, "hosts": hosts}),
            )])
        }
        .await;
        self.st.lock().unwrap().pending.remove(eid);
        self.wake.notify_one();
        let events = r?;
        Ok(json!({"retired": !events.is_empty(), "events": events, "route": self.route(eid)}))
    }

    /// A route change with no copy to make (a replica becomes the anchor, an untrusted copy
    /// leaves): compare-and-set, then the invalidation, delivered. -> {committed, route, took}.
    pub async fn cas(
        &self,
        eid: &str,
        version: u64,
        hosts: &[i64],
        home: Option<i64>,
        change: &str,
    ) -> Value {
        let (ok, rec) = {
            let mut st = self.st.lock().unwrap();
            st.reg.cas(eid, version, hosts, "ACTIVE", home, now_s())
        };
        let mut took = 0;
        if let (true, Some(r)) = (ok, &rec) {
            self.stamp(eid);
            took = self
                .broadcast(eid, r.version, r.live_hosts(now_s()), change)
                .await;
        }
        json!({"committed": ok, "route": self.route(eid), "took": took})
    }

    /// The first placement: every listed route compare-and-set in one transaction (one write).
    /// `routes`: [expert, expected version, hosts, home].
    pub fn assign(&self, routes: &[Value]) -> Value {
        let now = now_s();
        let mut failed = Vec::new();
        {
            let mut st = self.st.lock().unwrap();
            let _ = st.reg.transaction(|reg| {
                for r in routes {
                    let (Some(eid), Some(v)) = (
                        r.get(0).and_then(Value::as_str),
                        r.get(1).and_then(Value::as_u64),
                    ) else {
                        continue;
                    };
                    let hosts = ids(r.get(2));
                    let home = r.get(3).and_then(Value::as_i64);
                    if !reg.cas(eid, v, &hosts, "ACTIVE", home, now).0 {
                        failed.push(eid.to_string());
                    }
                }
                Ok::<(), ()>(())
            });
        }
        self.wake.notify_one();
        json!({"failed": failed})
    }

    // -- the node's copy ----------------------------------------------------------------------

    /// Every route (version, live hosts, home), the held experts and the suspects.
    pub fn snapshot(&self) -> Value {
        let st = &mut *self.st.lock().unwrap();
        let live = st.reg.live_routes(now_s());
        json!({"routes": routes_value(&live), "held": st.keeper.held(),
               "leases": st.keeper.status(), "pending": st.pending})
    }

    /// One push of what changed since the last (None when nothing did).
    async fn update(&self) -> Option<Value> {
        let mut sent = self.sent.lock().await;
        let (live, held, suspect, out, hold_s) = {
            let st = &mut *self.st.lock().unwrap();
            (
                st.reg.live_routes(now_s()),
                st.keeper.held(),
                st.keeper.suspect.clone(),
                std::mem::take(&mut st.out),
                st.keeper.hold_s,
            )
        };
        let fresh_routes = !sent.routes.as_ref().is_some_and(|s| Arc::ptr_eq(s, &live));
        if !fresh_routes
            && held == sent.held
            && suspect == sent.suspect
            && out.events.is_empty()
            && out.counts.is_empty()
        {
            return None;
        }
        let mut u = json!({
            "held": held, "events": out.events, "counts": out.counts,
            "leases": {"suspect_since": suspect.iter().map(|(h, t)| (h.to_string(), json!(t))).collect::<Map<_, _>>(),
                       "hold_s": hold_s},
        });
        if fresh_routes {
            u["routes"] = routes_value(&live);
        }
        let r = self.link.push(u.clone()).await;
        match r {
            Ok(()) => {
                sent.routes = Some(live);
                sent.held = held;
                sent.suspect = suspect;
                Some(u)
            }
            Err(e) => {
                log::debug!("routes push: {e}");
                // put the news back for the next try
                let mut st = self.st.lock().unwrap();
                let mut events: Vec<Value> = u["events"].as_array().cloned().unwrap_or_default();
                events.append(&mut st.out.events);
                st.out.events = events;
                for (k, v) in u["counts"].as_object().into_iter().flatten() {
                    *st.out.counts.entry(k.clone()).or_default() += v.as_f64().unwrap_or(0.0);
                }
                None
            }
        }
    }

    /// Push now (tests; the push loop debounces).
    pub async fn push_now(&self) -> Option<Value> {
        self.update().await
    }

    // -- the node's control-channel ops ------------------------------------------------------

    /// `coord_*` ops from the node (control.rs). None for any other op.
    pub async fn handle(&self, op: &str, req: &Value) -> Option<Value> {
        let eid = || {
            req.get("expert_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        Some(match op {
            "coord_policy" => self.set_policy(req),
            "coord_snapshot" => {
                let mut s = self.snapshot();
                s["ok"] = json!(true);
                s
            }
            "coord_assign" => {
                let me = self.me.upgrade()?;
                let mut r = me.assign_all().await;
                r["ok"] = json!(true);
                r["snapshot"] = self.snapshot();
                r
            }
            "coord_move" => {
                let Some(dst) = req.get("dst").and_then(Value::as_i64) else {
                    return Some(json!({"ok": false, "error": "coord_move: dst missing"}));
                };
                let flag = |k: &str| req.get(k) == Some(&json!(true));
                let change = req.get("change").and_then(Value::as_str).unwrap_or("MOVE");
                let src = match req.get("src") {
                    Some(v) if v == "anchor" => self.anchor(&eid()),
                    v => v.and_then(Value::as_i64),
                };
                let mut r = self
                    .place_json(
                        &eid(),
                        src,
                        dst,
                        flag("keep_src"),
                        change,
                        flag("quiet"),
                        req.get("home").and_then(Value::as_i64),
                    )
                    .await;
                r["ok"] = json!(true);
                r
            }
            "coord_top_up" => {
                let me = self.me.upgrade()?;
                json!({"ok": true, "added": me.top_up().await})
            }
            "coord_reconcile" => {
                let me = self.me.upgrade()?;
                let passes = req.get("passes").and_then(Value::as_u64).unwrap_or(3) as usize;
                json!({"ok": true, "moved": me.reconcile(passes.clamp(1, 16)).await})
            }
            "coord_graph_plan" => {
                let me = self.me.upgrade()?;
                me.graph_plan_op(req).await
            }
            "coord_graph_state" => self.graph_state(),
            "coord_telemetry" => {
                let me = self.me.upgrade()?;
                me.telemetry()
            }
            "coord_reports" => {
                let r: Map<String, Value> = self
                    .fresh_reports()
                    .into_iter()
                    .map(|(n, t)| (n.to_string(), t))
                    .collect();
                json!({"ok": true, "reports": r})
            }
            "coord_plasticity" => self.plasticity_state(),
            "coord_retire_surplus" => {
                self.retire_surplus(req.get("short_only") == Some(&json!(true)))
                    .await
            }
            "coord_hot" => {
                let me = self.me.upgrade()?;
                let mut r = me.refresh_hot(req.get("force") == Some(&json!(true))).await;
                r["ok"] = json!(true);
                r
            }
            "coord_homes" | "coord_exclude" | "coord_plan" | "coord_anchor" | "coord_surplus" => {
                let (live, busy) = (self.live(), self.busy());
                return placer::query(&self.policy(), &live, &busy, op, req);
            }
            "coord_retire" => {
                let host = req.get("host").and_then(Value::as_i64).unwrap_or(-1);
                match self.retire_clone(&eid(), host).await {
                    Ok(mut r) => {
                        r["ok"] = json!(true);
                        r
                    }
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            "coord_cas" => {
                let v = req.get("version").and_then(Value::as_u64).unwrap_or(0);
                let hosts = ids(req.get("hosts"));
                let home = req.get("home").and_then(Value::as_i64);
                let change = req.get("change").and_then(Value::as_str).unwrap_or("CAS");
                let mut r = self.cas(&eid(), v, &hosts, home, change).await;
                r["ok"] = json!(true);
                r
            }
            "coord_call" => {
                let call = req.get("call").and_then(Value::as_str).unwrap_or("");
                let p = req.get("payload").cloned().unwrap_or(json!({}));
                match self.serve(call, &p) {
                    Ok(v) => json!({"ok": true, "result": v}),
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            _ => return None,
        })
    }
}

fn routes_value(live: &LiveRoutes) -> Value {
    let m: Map<String, Value> = live
        .iter()
        .map(|(e, (v, hs, home))| (e.clone(), json!([v, hs, home])))
        .collect();
    Value::Object(m)
}

async fn lease_loop(c: Weak<Coordinator>, beat: f64) {
    let mut every = tokio::time::interval(Duration::from_secs_f64(beat));
    every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        every.tick().await;
        let Some(c) = c.upgrade() else { return };
        c.lease_pass(&BTreeSet::new());
    }
}

/// Edge-layer experts leave untrusted nodes (enforce_edges), checked every EDGES_EVERY.
async fn edges_loop(c: Weak<Coordinator>) {
    loop {
        tokio::time::sleep(placer::EDGES_EVERY).await;
        let Some(c) = c.upgrade() else { return };
        let due = {
            let p = c.policy();
            p.assigned && p.members.values().any(|m| !m.trusted)
        };
        if due {
            c.enforce_edges().await;
        }
    }
}

/// The zones' links (coordinator/links.rs).
async fn links_loop(c: Weak<Coordinator>) {
    loop {
        tokio::time::sleep(links::LINKS_TICK).await;
        let Some(c) = c.upgrade() else { return };
        c.links_tick().await;
    }
}

/// Co-activation placement's beat (coordinator/graph.rs).
async fn graph_loop(c: Weak<Coordinator>) {
    loop {
        tokio::time::sleep(graph::GRAPH_TICK).await;
        let Some(c) = c.upgrade() else { return };
        c.graph_tick().await;
    }
}

async fn push_loop(c: Weak<Coordinator>) {
    loop {
        // holds the coordinator while it waits: stop() ends this task
        let Some(me) = c.upgrade() else { return };
        me.wake.notified().await;
        tokio::time::sleep(PUSH_DEBOUNCE).await;
        if me.update().await.is_none() && !me.st.lock().unwrap().out.events.is_empty() {
            // a failed push: try again in a moment
            tokio::time::sleep(Duration::from_secs(1)).await;
            me.wake.notify_one();
        }
    }
}

/// Control op `coordinator` from the node: start (once per process) with its settings.
pub fn start_from(engine: &Arc<Engine>, req: &Value) -> Value {
    if let Some(c) = engine.coordinator() {
        let mut s = c.snapshot();
        s["ok"] = json!(true);
        return s;
    }
    let num = |k: &str, d: f64| req.get(k).and_then(Value::as_f64).unwrap_or(d);
    let s = Settings {
        node_id: req.get("node_id").and_then(Value::as_i64).unwrap_or(0),
        path: req.get("path").and_then(Value::as_str).map(PathBuf::from),
        lease_ttl_s: num("lease_ttl_s", 6.0),
        hold_s: num("hold_s", 15.0),
        beat_s: Some(LEASE_BEAT_S),
    };
    let link = Arc::new(nodelink::MeshLink {
        engine: Arc::downgrade(engine),
        node_id: s.node_id,
    });
    match Coordinator::start(s, link) {
        Ok(c) => {
            *engine.coord.lock().unwrap() = Some(c.clone());
            let mut s = c.snapshot();
            s["ok"] = json!(true);
            s
        }
        Err(e) => json!({"ok": false, "error": e}),
    }
}
