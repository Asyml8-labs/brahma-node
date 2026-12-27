// SPDX-License-Identifier: AGPL-3.0-only
//! Where the node's chats get their routed experts: the experts this process hosts (the front's
//! store), copies on the node's members through `MeshRemote`, and the model's own files for an
//! expert no allowed host has (privacy.py: an expert with no trusted copy runs on the token node
//! from the model files).
//!
//! The registry and the membership live with the Python node (routing.py, membership.py), so the
//! node pushes what the chats need with the control op `chat_mesh`, at load and every few seconds:
//! the hosts it has a verified channel to (address, QUIC, wire encoding, pinned certificate and
//! session for a federated peer, the leader for a far one), what routing knows of each (trust,
//! board, zone, precision), what privacy knows (trusted, its operator, whether a call to it
//! crosses a WAN link), its spot-check rate, the node's privacy settings, and the routes of its
//! models' experts. One router and one hedger serve every model's `MeshRemote`, so latencies and
//! load learned on one model's calls steer the others.
//!
//! Each chat routes under its own privacy mode (privacy.rs), row by row: the engine tags every
//! row of a pass with its chat and whether it reads a prompt (`Remote::run_tagged`), and each
//! (expert, chat) is one item, placed for that chat. While every host is trusted nothing is
//! filtered and a layer's experts go to as few hosts as the router can manage (`choose_many`);
//! once one is not, each item picks among the copies its chat may use (`ChatPrivacy`), the share
//! cap counting every row it sends, and hedges go to trusted copies only. Under --decode-wan never
//! a decode row never goes to a host across a WAN link (a prompt row may).
//!
//! What each chat's calls did is kept per chat (`ChatLedger`): the calls shown with its tokens and
//! its privacy report. What the hosts computed (work receipts) and the spot checks' verdicts
//! (verify.rs) go back to the node in the answer to its next push.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use base64::Engine as _;
use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use brahma_engine::{Remote, RowTag, Rows};
use rustls::pki_types::CertificateDer;
use serde_json::{json, Value};

use super::node::{ChatLedger, ExpertSource, Experts, ModelSpec};
use super::privacy::{edge_layers, ChatPrivacy, Mode, Who, EDGE_LAYERS, MAX_OPERATOR_SHARE};
use super::verify::{self, Reference, SpotChecks, Stats, Verdict};
use crate::client::{DataPlane, Host, Trust};
use crate::hedging::{Hedger, SharedHedger};
use crate::meshremote::{Book, Check, MeshHost, MeshRemote, Options, Place, SentItem};
use crate::routing::{Facts, Router, SharedRouter};
use crate::server::Engine;

/// A pushed route is used for this long without a newer push (the node pushes every few seconds;
/// a node that stops pushing has its chats fall back to this process and the model files).
pub const ROUTE_MAX_AGE: Duration = Duration::from_secs(120);
/// Experts kept per host and model in one push's work-receipt tally (receipts.MAX_TRACKED_VERTICES
/// keeps its own bound on the node).
pub const METER_EXPERTS: usize = 256;

/// What privacy knows of a host.
#[derive(Clone, Debug, PartialEq)]
pub struct HostInfo {
    pub trusted: bool,
    /// who runs it, when untrusted (privacy.operator_of): one key, or one /24 or /48
    pub operator: String,
    /// a call to it crosses a WAN link (node.crosses_wan)
    pub wan: bool,
    /// a federated peer, whose routing trust is its reputation (verify.Verifier.trust)
    pub public: bool,
}

impl HostInfo {
    fn who(&self) -> Who {
        Who {
            trusted: self.trusted,
            operator: self.operator.clone(),
        }
    }
}

/// The node's privacy settings (config.py).
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    /// --max-operator-share
    pub max_share: f64,
    /// --trusted-edge-layers
    pub edge: usize,
    /// --decode-wan allow: decode rows may go to hosts across a WAN link
    pub decode_wan: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            max_share: MAX_OPERATOR_SHARE,
            edge: EDGE_LAYERS,
            decode_wan: false,
        }
    }
}

/// One host and model's answered work since the last push (receipts.Meter.record's inputs).
#[derive(Default)]
struct Tally {
    calls: u64,
    rows: u64,
    experts: BTreeSet<String>,
}

/// What every model's calls leave for the node: work receipts, spot-check verdicts and their
/// counters. A verdict moves a public host's routing trust at once.
pub struct Ledger {
    router: Arc<SharedRouter>,
    info: Arc<RwLock<Arc<HashMap<u32, HostInfo>>>>,
    meter: Mutex<HashMap<(u32, String), Tally>>,
    verdicts: Mutex<Vec<Verdict>>,
    pub stats: Arc<Mutex<Stats>>,
}

impl Ledger {
    fn answered(&self, model: &str, host: u32, experts: &[&str], rows: usize) {
        let mut m = lock(&self.meter);
        let t = m.entry((host, model.to_string())).or_default();
        t.calls += 1;
        t.rows += rows as u64;
        for e in experts {
            if t.experts.len() >= METER_EXPERTS {
                break;
            }
            t.experts.insert(e.to_string());
        }
    }

    fn verdict(&self, v: Verdict) {
        self.rescore(&v);
        lock(&self.verdicts).push(v);
    }

    /// A verdict on a public host moves its routing trust (verify.py: the reputation score is
    /// its trust; the own mesh's hosts keep 1).
    fn rescore(&self, v: &Verdict) {
        let public = read(&self.info).get(&v.host).is_some_and(|i| i.public);
        if !public {
            return;
        }
        self.router.with(|r, _| {
            let t = r.facts(v.host as u64).map_or(verify::START, |f| f.trust);
            r.set_trust(v.host as u64, verify::rescore(t, v.ok));
        });
    }

    /// The tally and verdicts since the last take, for the node's push answer.
    fn take(&self) -> (Value, Vec<Verdict>) {
        let meter: Vec<Value> = std::mem::take(&mut *lock(&self.meter))
            .into_iter()
            .map(|((host, model), t)| {
                json!({"host": host, "model": model, "calls": t.calls, "rows": t.rows,
                       "experts": t.experts.into_iter().collect::<Vec<_>>()})
            })
            .collect();
        (json!(meter), std::mem::take(&mut *lock(&self.verdicts)))
    }
}

/// The mesh as the node last described it, and the remotes built on it.
pub struct Mesh {
    engine: Weak<Engine>,
    rt: tokio::runtime::Handle,
    router: Arc<SharedRouter>,
    hedger: Arc<SharedHedger>,
    hosts: RwLock<Vec<MeshHost>>,
    /// privacy's view of the hosts pushed (replaced whole on each push)
    info: Arc<RwLock<Arc<HashMap<u32, HostInfo>>>>,
    policy: Arc<RwLock<Policy>>,
    ledger: Arc<Ledger>,
    shard: AtomicU32,
    board: AtomicU32,
    remotes: Mutex<Vec<Weak<MeshRemote>>>,
    /// threads and RAM budget of a model's experts read from its files
    pub disk_threads: usize,
    pub disk_budget: usize,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn read<T: Clone>(m: &RwLock<T>) -> T {
    m.read().unwrap_or_else(|p| p.into_inner()).clone()
}

impl Mesh {
    pub fn new(
        engine: &Arc<Engine>,
        rt: tokio::runtime::Handle,
        disk_threads: usize,
        disk_budget: usize,
    ) -> Mesh {
        let router = Arc::new(SharedRouter::new(Router::new(0, 0.0, ROUTE_MAX_AGE)));
        let hedger = Arc::new(SharedHedger::new(Hedger::default(), Some(router.clone())));
        let info = Arc::new(RwLock::new(Arc::new(HashMap::new())));
        Mesh {
            engine: Arc::downgrade(engine),
            rt,
            ledger: Arc::new(Ledger {
                router: router.clone(),
                info: info.clone(),
                meter: Mutex::new(HashMap::new()),
                verdicts: Mutex::new(Vec::new()),
                stats: Arc::new(Mutex::new(Stats::default())),
            }),
            router,
            hedger,
            hosts: RwLock::new(Vec::new()),
            info,
            policy: Arc::new(RwLock::new(Policy::default())),
            shard: AtomicU32::new(0),
            board: AtomicU32::new(0),
            remotes: Mutex::new(Vec::new()),
            disk_threads,
            disk_budget,
        }
    }

    /// The node's one client to members (Membership::client), shared with its other calls.
    fn client(&self) -> Result<Arc<DataPlane>, String> {
        let engine = self.engine.upgrade().ok_or("the node is stopping")?;
        let _g = self.rt.enter(); // the QUIC endpoint binds a socket on the runtime
        engine
            .membership
            .client()
            .map_err(|e| format!("the expert client: {e}"))
    }

    /// Apply a `chat_mesh` push: `{"node_id", "board", "max_share", "edge_layers", "decode_wan",
    /// "hosts": [...], "routes": [{"expert", "version", "hosts"}]}`. Routes not in the push are
    /// dropped: the node sends every route of its models each time. The answer carries what the
    /// chats' calls left for the node since the last push: `meter` (work each host computed, per
    /// model), `checks` (spot-check verdicts) and `verify` (their counters).
    pub fn apply(&self, req: &Value) -> Result<Value, String> {
        let node_id = req.get("node_id").and_then(Value::as_u64).unwrap_or(0);
        if node_id > u32::MAX as u64 {
            return Err("chat_mesh: a bad node_id".into());
        }
        let board = req.get("board").and_then(Value::as_u64).unwrap_or(0);
        let mut policy = Policy::default();
        if let Some(m) = req.get("max_share").and_then(Value::as_f64) {
            if !(0.0..=1.0).contains(&m) {
                return Err("chat_mesh: max_share must be from 0 to 1".into());
            }
            policy.max_share = m;
        }
        if let Some(e) = req.get("edge_layers").and_then(Value::as_u64) {
            policy.edge = e as usize;
        }
        policy.decode_wan = match req.get("decode_wan").and_then(Value::as_str) {
            None | Some("never") => false,
            Some("allow") => true,
            Some(o) => return Err(format!("chat_mesh: decode_wan {o:?}")),
        };
        let empty = Vec::new();
        let hosts_v = match req.get("hosts") {
            None | Some(Value::Null) => &empty,
            Some(v) => v.as_array().ok_or("chat_mesh: hosts must be a list")?,
        };
        let mut hosts = Vec::with_capacity(hosts_v.len());
        let mut facts = Vec::with_capacity(hosts_v.len());
        let mut info = HashMap::with_capacity(hosts_v.len());
        for h in hosts_v {
            let (mh, f, i) = host_of(h)?;
            if mh.host.id as u64 == node_id {
                continue;
            }
            facts.push((mh.host.id as u64, f));
            info.insert(mh.host.id, i);
            hosts.push(mh);
        }
        let routes_v = match req.get("routes") {
            None | Some(Value::Null) => &empty,
            Some(v) => v.as_array().ok_or("chat_mesh: routes must be a list")?,
        };
        let mut routes = Vec::with_capacity(routes_v.len());
        for r in routes_v {
            let e = r
                .get("expert")
                .and_then(Value::as_str)
                .ok_or("chat_mesh: a route without its expert")?;
            let version = r.get("version").and_then(Value::as_u64).unwrap_or(0);
            let hs: Vec<u64> = r
                .get("hosts")
                .and_then(Value::as_array)
                .ok_or("chat_mesh: a route without its hosts")?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            routes.push((e.to_string(), version, hs));
        }
        self.shard.store(node_id as u32, Ordering::Relaxed);
        self.board
            .store(board.min(u32::MAX as u64) as u32, Ordering::Relaxed);
        *self.policy.write().unwrap_or_else(|p| p.into_inner()) = policy;
        *self.info.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(info);
        let n_routes = routes.len();
        self.router.with(|r, now| {
            r.node_id = node_id;
            r.set_hosts(facts);
            let keep: HashSet<&str> = routes.iter().map(|(e, _, _)| e.as_str()).collect();
            let gone: Vec<String> = r
                .route_hosts()
                .into_iter()
                .flat_map(|h| r.experts_on(h))
                .filter(|e| !keep.contains(e.as_str()))
                .collect();
            for e in gone {
                r.forget(&e);
            }
            for (e, v, hs) in &routes {
                r.put(e, *v, hs.clone(), now);
            }
        });
        // the trust just pushed predates the verdicts the node is about to read: they still count
        let (meter, verdicts) = self.ledger.take();
        for v in &verdicts {
            self.ledger.rescore(v);
        }
        let n_hosts = hosts.len();
        *self.hosts.write().unwrap_or_else(|p| p.into_inner()) = hosts.clone();
        let mut remotes = lock(&self.remotes);
        remotes.retain(|w| w.strong_count() > 0);
        for m in remotes.iter().filter_map(Weak::upgrade) {
            m.set_hosts(hosts.clone());
        }
        let stats = lock(&self.ledger.stats).json();
        Ok(
            json!({"ok": true, "hosts": n_hosts, "routes": n_routes, "meter": meter,
                  "checks": verdicts.iter().map(Verdict::json).collect::<Vec<_>>(),
                  "verify": stats, "trust": self.trust()}),
        )
    }

    /// Each pushed host's routing trust as it stands (after the verdicts it has had).
    fn trust(&self) -> Value {
        let ids: Vec<u32> = read(&self.info).keys().copied().collect();
        let m: serde_json::Map<String, Value> = self.router.with(|r, _| {
            ids.iter()
                .map(|&h| {
                    let t = r.facts(h as u64).map_or(1.0, |f| f.trust);
                    (h.to_string(), json!((t * 1e4).round() / 1e4))
                })
                .collect()
        });
        Value::Object(m)
    }

    fn remote(&self, ns: &str) -> Result<Arc<MeshRemote>, String> {
        let opts = Options {
            source_shard: self.shard.load(Ordering::Relaxed),
            source_board: self.board.load(Ordering::Relaxed),
            ns: ns.to_string(),
            hedge: true,
            // each item's hosts are chosen per chat here (privacy.rs), not by the remote
            trusted_only: false,
            log_layers: false,
            record_calls: true,
            ..Options::default()
        };
        let m = Arc::new(MeshRemote::new(
            self.client()?,
            self.rt.clone(),
            self.router.clone(),
            Some(self.hedger.clone()),
            self.engine.upgrade(),
            opts,
        ));
        m.set_hosts(self.hosts.read().unwrap_or_else(|p| p.into_inner()).clone());
        lock(&self.remotes).push(Arc::downgrade(&m));
        Ok(m)
    }

    /// Hosts the router and hedger know, and the spot checks, for the status page.
    pub fn status(&self) -> Value {
        let hosts: Vec<u32> = self
            .hosts
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|h| h.host.id)
            .collect();
        let trust = self.trust();
        let routes = self.router.with(|r, _| r.cache_len());
        let (batches, hedges, wins) = self.hedger.with(|h| (h.batches, h.hedges, h.wins));
        json!({"hosts": hosts, "routes": routes, "batches": batches, "hedges": hedges,
               "hedge_wins": wins, "trust": trust, "verify": lock(&self.ledger.stats).json()})
    }
}

fn host_of(h: &Value) -> Result<(MeshHost, Facts, HostInfo), String> {
    let id = h
        .get("id")
        .and_then(Value::as_u64)
        .filter(|&i| i <= u32::MAX as u64)
        .ok_or("chat_mesh: a host without its id")? as u32;
    let s = |k: &str| h.get(k).and_then(Value::as_str).map(str::to_string);
    let addr = s("addr").ok_or("chat_mesh: a host without its address")?;
    let trust = match s("cert") {
        Some(b64) => {
            let der = base64::engine::general_purpose::STANDARD
                .decode(b64.as_bytes())
                .map_err(|e| format!("chat_mesh: host {id}'s certificate: {e}"))?;
            Trust::Pinned {
                cert: CertificateDer::from(der),
                session: s("session"),
            }
        }
        None => Trust::Lan,
    };
    let num = |k: &str| h.get(k).and_then(Value::as_f64);
    let flag = |k: &str| h.get(k).and_then(Value::as_bool).unwrap_or(false);
    let host = Host {
        id,
        addr,
        trust,
        quic: s("quic"),
        encoding: h.get("encoding").and_then(Value::as_i64).unwrap_or(0) as i32,
        hedge_ms: None,
        max_bytes: h
            .get("max_bytes")
            .and_then(Value::as_u64)
            .map_or(usize::MAX, |b| b.max(1) as usize),
        via: h
            .get("via")
            .and_then(Value::as_u64)
            .filter(|&v| v <= u32::MAX as u64)
            .map(|v| v as u32),
    };
    let mut facts = Facts::default();
    if let Some(b) = h.get("board").and_then(Value::as_i64) {
        facts.board = b;
    }
    if let Some(c) = num("capacity") {
        facts.capacity = c;
    }
    facts.rtt_ms = num("rtt_ms");
    facts.lan = h.get("lan").and_then(Value::as_bool).unwrap_or(true);
    facts.zone = s("zone");
    facts.precision = h.get("precision").and_then(Value::as_i64).unwrap_or(0) as i32;
    if let Some(t) = num("trust") {
        facts.trust = t.max(0.0);
    }
    facts.foreign = flag("foreign");
    let trusted = flag("trusted");
    let info = HostInfo {
        trusted,
        operator: s("operator").unwrap_or_else(|| format!("node:{id}")),
        wan: flag("wan"),
        public: flag("public"),
    };
    let rate = num("rate").unwrap_or(0.0).clamp(0.0, 1.0);
    Ok((
        MeshHost {
            host,
            rate,
            base_s: None,
            ahead: 0,
            trusted,
        },
        facts,
        info,
    ))
}

impl ExpertSource for Mesh {
    fn experts(&self, spec: &ModelSpec, folder: &Folder) -> Result<Experts, String> {
        let mesh = self.remote(&spec.ns)?;
        let disk = Arc::new(DiskExperts::new(
            folder,
            // the files' own weights, mapped: nothing to convert on a read, and twice as many
            // in the budget as widened to FP32
            brahma_kernels::matrix::Dtype::F16,
            self.disk_budget,
            self.disk_threads,
        ));
        let d = disk.clone();
        let reference: Reference = Arc::new(move |layer, e, x: &[f32], rows| {
            let keys: Vec<(u32, u32)> = (0..rows as u32).map(|r| (e, r)).collect();
            let mut y = vec![0f32; x.len()];
            d.run(layer, &keys, x, &mut y)?;
            Ok(y)
        });
        let ledger = self.ledger.clone();
        let checks = SpotChecks::start(
            reference,
            self.ledger.stats.clone(),
            Box::new(move |v| ledger.verdict(v)),
        )?;
        mesh.set_book(Some(Arc::new(ModelBook {
            model: spec.name.clone(),
            ledger: self.ledger.clone(),
            checks,
        })));
        let ne = Arc::new(NodeExperts {
            mesh,
            disk,
            router: self.router.clone(),
            info: self.info.clone(),
            policy: self.policy.clone(),
            ns: spec.ns.clone(),
            board: self.board.load(Ordering::Relaxed),
            layers: folder.cfg.layers,
            routed: folder.cfg.top_k * folder.moe_layers().len(),
            chats: Mutex::new(HashMap::new()),
        });
        Ok(Experts {
            remote: ne.clone(),
            ledger: Some(ne),
        })
    }
}

/// One model's work receipts and spot checks, booked by its remote.
struct ModelBook {
    model: String,
    ledger: Arc<Ledger>,
    checks: SpotChecks,
}

impl Book for ModelBook {
    fn answered(&self, host: u32, experts: &[&str], rows: usize) {
        self.ledger.answered(&self.model, host, experts, rows);
    }

    fn sampled(&self, c: Check) {
        self.checks.offer(c);
    }
}

/// One chat's record: its privacy, the calls not yet shown, and the pass its step began in.
struct ChatBook {
    privacy: ChatPrivacy,
    calls: Vec<Value>,
    pass: u64,
    /// made up for a pass's rows of a chat nobody opened (dropped after the layer)
    passing: bool,
}

/// One model's routed experts: each (expert, chat) of a layer to this process, an allowed host
/// through the mesh, or the model's files (and what the mesh leaves unanswered twice, too).
struct NodeExperts {
    mesh: Arc<MeshRemote>,
    disk: Arc<DiskExperts>,
    router: Arc<SharedRouter>,
    info: Arc<RwLock<Arc<HashMap<u32, HostInfo>>>>,
    policy: Arc<RwLock<Policy>>,
    ns: String,
    board: u32,
    /// the model's layers (its edge layers come from them) and routed rows per token
    layers: usize,
    routed: usize,
    chats: Mutex<HashMap<u64, ChatBook>>,
}

/// Rows of `x` (h floats each) at `idx`, in order.
fn gather(x: &[f32], h: usize, idx: &[usize]) -> Vec<f32> {
    let mut v = Vec::with_capacity(idx.len() * h);
    for &i in idx {
        v.extend_from_slice(&x[i * h..(i + 1) * h]);
    }
    v
}

fn scatter(out: &mut [f32], h: usize, idx: &[usize], rows: &[f32]) {
    for (j, &i) in idx.iter().enumerate() {
        out[i * h..(i + 1) * h].copy_from_slice(&rows[j * h..(j + 1) * h]);
    }
}

/// One item of a layer: an expert's rows of one chat.
struct Unit {
    e: u32,
    chat: u64,
    prompt: bool,
    keys: Vec<usize>,
}

impl NodeExperts {
    fn eid(&self, layer: usize, e: u32) -> String {
        if self.ns.is_empty() {
            format!("L{layer}.E{e}")
        } else {
            format!("{}:L{layer}.E{e}", self.ns)
        }
    }

    fn node(&self) -> u32 {
        self.router.with(|r, _| r.node_id as u32)
    }

    /// The copies of `eid` a row may go to before privacy has its say: a fresh route's hosts this
    /// node has a channel to, not benched, not refused by verification (trust 0), and for a
    /// decode row under --decode-wan never not across a WAN link.
    fn copies(
        &self,
        r: &Router,
        now: Instant,
        eid: &str,
        info: &HashMap<u32, HostInfo>,
        benched: &HashSet<u32>,
        near_only: bool,
    ) -> (u64, Vec<u64>) {
        let Some(rt) = r.route(eid) else {
            return (0, Vec::new());
        };
        if now.saturating_duration_since(rt.fetched) > r.max_age {
            return (rt.version, Vec::new());
        }
        let hs = r
            .usable(&rt.hosts)
            .into_iter()
            .filter(|&h| {
                u32::try_from(h).is_ok_and(|h| {
                    info.get(&h).is_some_and(|i| !(near_only && i.wan))
                        && !benched.contains(&h)
                        && r.facts(h as u64).map_or(true, |f| f.trust > 0.0)
                })
            })
            .collect();
        (rt.version, hs)
    }

    /// Where each unit goes this try: here (hosted in this process), a host (its rows recorded as
    /// sent, before the next unit picks, so the share cap sees them), or None: the model's files.
    fn place(
        &self,
        layer: usize,
        units: &[&Unit],
        chats: &mut HashMap<u64, ChatBook>,
    ) -> Vec<Option<Place>> {
        let info = read(&self.info);
        let policy = read(&self.policy);
        let active = info.values().any(|i| !i.trusted);
        let benched: HashSet<u32> = self.mesh.benched().into_iter().collect();
        let hedging = self.mesh.hedger().is_some();
        let mut out: Vec<Option<Place>> = vec![None; units.len()];
        // all trusted: one choice for the layer, fewest hosts (routing.choose_many)
        let mut plain: Vec<(usize, u64, Vec<u64>)> = Vec::new();
        self.router.with(|r, now| {
            for (j, u) in units.iter().enumerate() {
                if self.mesh.here(layer, u.e) {
                    out[j] = Some(Place::Here);
                    continue;
                }
                let near_only = !u.prompt && !policy.decode_wan;
                let eid = self.eid(layer, u.e);
                let (version, hosts) = self.copies(r, now, &eid, &info, &benched, near_only);
                if hosts.is_empty() {
                    continue;
                }
                if !active {
                    plain.push((j, version, hosts));
                    continue;
                }
                let Some(book) = chats.get_mut(&u.chat) else {
                    continue;
                };
                let rows = u.keys.len() as u64;
                let who = |h: u64| {
                    info.get(&(h as u32)).map_or_else(
                        || Who {
                            trusted: false,
                            operator: format!("node:{h}"),
                        },
                        HostInfo::who,
                    )
                };
                let cands: Vec<(u32, Who)> = hosts.iter().map(|&h| (h as u32, who(h))).collect();
                let ok = book.privacy.candidates(&cands, rows, layer, u.prompt);
                let ok64: Vec<u64> = ok.iter().map(|&h| h as u64).collect();
                let Ok(host) = r.choose(&ok64, now) else {
                    continue;
                };
                book.privacy.record(&who(host), rows, u.prompt);
                // a hedge duplicates rows: while any host is untrusted, trusted copies only
                let alternates = if hedging {
                    r.as_exact(&hosts, host)
                        .into_iter()
                        .filter(|&o| o != host && who(o).trusted)
                        .map(|o| o as u32)
                        .collect()
                } else {
                    Vec::new()
                };
                out[j] = Some(Place::Host {
                    host: host as u32,
                    version,
                    alternates,
                });
            }
            if !plain.is_empty() {
                let cands: Vec<Vec<u64>> = plain.iter().map(|p| p.2.clone()).collect();
                let picks = r.choose_many(&cands, now);
                for ((j, version, hosts), pick) in plain.into_iter().zip(picks) {
                    let Some(host) = pick else { continue };
                    let alternates = if hedging {
                        r.as_exact(&hosts, host)
                            .into_iter()
                            .filter(|&o| o != host)
                            .map(|o| o as u32)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    if let Some(book) = chats.get_mut(&units[j].chat) {
                        let w = info.get(&(host as u32)).map_or_else(
                            || Who {
                                trusted: true,
                                operator: String::new(),
                            },
                            HostInfo::who,
                        );
                        book.privacy
                            .record(&w, units[j].keys.len() as u64, units[j].prompt);
                    }
                    out[j] = Some(Place::Host {
                        host: host as u32,
                        version,
                        alternates,
                    });
                }
            }
        });
        out
    }

    /// Books what a try did into each unit's chat: answers as computed rows, a hedge's extra
    /// sends as exposure, and which units are still unanswered.
    fn settle(
        &self,
        units: &[Unit],
        sent: &[usize],
        items: &[SentItem],
        chats: &mut HashMap<u64, ChatBook>,
    ) -> Vec<bool> {
        let info = read(&self.info);
        let who = |h: u32| {
            info.get(&h).map_or_else(
                || Who {
                    trusted: false,
                    operator: format!("node:{h}"),
                },
                HostInfo::who,
            )
        };
        let mut done = vec![false; units.len()];
        for it in items {
            let j = sent[it.key.1 as usize];
            let u = &units[j];
            let Some(book) = chats.get_mut(&u.chat) else {
                done[j] = it.answered_by.is_some();
                continue;
            };
            let rows = u.keys.len() as u64;
            for &h in it.sent_to.iter().filter(|&&h| Some(h) != it.host) {
                book.privacy.record(&who(h), rows, u.prompt);
            }
            match (it.host, it.answered_by) {
                (None, Some(_)) => book.privacy.here(rows, u.prompt, false),
                (Some(_), Some(h)) => book.privacy.done(h, &who(h), rows),
                _ => continue,
            }
            done[j] = true;
        }
        done
    }
}

impl Remote for NodeExperts {
    /// A pass whose rows nobody tagged: one chat that no one opened, decoding (private).
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let n = keys.iter().map(|k| k.1 as usize + 1).max().unwrap_or(0);
        let tags = vec![
            RowTag {
                chat: u64::MAX,
                prompt: false,
            };
            n
        ];
        self.run_tagged(
            layer,
            keys,
            x,
            out,
            &Rows {
                pass: 0,
                tags: &tags,
            },
        )
    }

    fn run_tagged(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        rows: &Rows<'_>,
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
        let tag = |r: u32| {
            rows.tags.get(r as usize).copied().unwrap_or(RowTag {
                chat: u64::MAX,
                prompt: false,
            })
        };
        // the pass's chats in order of their rows, each one group
        let mut order: Vec<u64> = Vec::new();
        let mut units: Vec<Unit> = Vec::new();
        let mut at: HashMap<(u32, u64), usize> = HashMap::new();
        for (i, &(e, r)) in keys.iter().enumerate() {
            let t = tag(r);
            if !order.contains(&t.chat) {
                order.push(t.chat);
            }
            let j = *at.entry((e, t.chat)).or_insert_with(|| {
                units.push(Unit {
                    e,
                    chat: t.chat,
                    prompt: t.prompt,
                    keys: Vec::new(),
                });
                units.len() - 1
            });
            units[j].keys.push(i);
        }
        let node = self.node();
        let policy = read(&self.policy);
        let mut chats = lock(&self.chats);
        // a chat's first layer of a pass begins its step: its rows x routed rows per token
        for &c in &order {
            let n = rows.tags.iter().filter(|t| t.chat == c).count() as u64;
            let book = chats.entry(c).or_insert_with(|| ChatBook {
                privacy: ChatPrivacy::new(Mode::Private, node, policy.max_share, HashSet::new()),
                calls: Vec::new(),
                pass: u64::MAX,
                passing: true,
            });
            if book.pass != rows.pass {
                book.pass = rows.pass;
                book.privacy.begin_step(n * self.routed as u64);
            }
        }
        let mut todo: Vec<usize> = (0..units.len()).collect();
        let mut problems: Vec<String> = Vec::new();
        for _try in 0..2 {
            if todo.is_empty() {
                break;
            }
            let owned: Vec<&Unit> = todo.iter().map(|&j| &units[j]).collect();
            let places = self.place(layer, &owned, &mut chats);
            // the placed units as items: group j (an index into `sent`), its keys indices into
            // `keys` and rows of `x`, so the pass's rows go to the call as they are and answers
            // land in `out` directly (a prompt's layer is megabytes of rows: no copy each way)
            let mut sent: Vec<usize> = Vec::new();
            let mut groups: Vec<((u32, u32), Vec<usize>)> = Vec::new();
            let mut where_: Vec<Place> = Vec::new();
            for (k, p) in places.into_iter().enumerate() {
                let Some(p) = p else { continue };
                let u = &owned[k];
                groups.push(((u.e, sent.len() as u32), u.keys.clone()));
                sent.push(todo[k]);
                where_.push(p);
            }
            if groups.is_empty() {
                break;
            }
            drop(chats);
            let o = self.mesh.execute(layer, keys, x, out, groups, where_);
            chats = lock(&self.chats);
            problems.extend(o.problems);
            let done = self.settle(&units, &sent, &o.items, &mut chats);
            for (g, v) in self.mesh.take_group_calls() {
                let c = units[sent[g as usize]].chat;
                if let Some(b) = chats.get_mut(&c) {
                    b.calls.push(v);
                }
            }
            todo.retain(|j| !done[*j]);
        }
        // the rest from the model's files: no allowed host has them, or none answered twice
        if !todo.is_empty() {
            if !problems.is_empty() {
                log::debug!(
                    "layer {layer}: {}; reading those experts from the model's files",
                    problems.join("; ")
                );
            }
            let idx: Vec<usize> = todo
                .iter()
                .flat_map(|&j| units[j].keys.iter().copied())
                .collect();
            let fk: Vec<(u32, u32)> = idx.iter().map(|&i| keys[i]).collect();
            let fx = gather(x, h, &idx);
            let mut fo = vec![0f32; fx.len()];
            drop(chats);
            let t0 = Instant::now();
            let r = self.disk.run_tagged(layer, &fk, &fx, &mut fo, rows);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            chats = lock(&self.chats);
            r?;
            scatter(out, h, &idx, &fo);
            for &j in &todo {
                let u = &units[j];
                if let Some(b) = chats.get_mut(&u.chat) {
                    let rows = u.keys.len() as u64;
                    b.privacy.here(rows, u.prompt, true);
                    b.calls.push(json!({
                        "layer": layer, "expert": self.eid(layer, u.e), "host": node,
                        "board": self.board, "enc": "FP32", "ms": (ms * 100.0).round() / 100.0,
                        "rows": rows, "here": true,
                    }));
                }
            }
        }
        chats.retain(|_, b| !b.passing);
        Ok(())
    }
}

impl ChatLedger for NodeExperts {
    fn open(&self, chat: u64, mode: &str) {
        let policy = read(&self.policy);
        let mode = Mode::parse(mode).unwrap_or(Mode::Private);
        let node = self.node();
        lock(&self.chats).insert(
            chat,
            ChatBook {
                privacy: ChatPrivacy::new(
                    mode,
                    node,
                    policy.max_share,
                    edge_layers(self.layers, policy.edge),
                ),
                calls: Vec::new(),
                pass: u64::MAX,
                passing: false,
            },
        );
    }

    fn calls(&self, chat: u64) -> Vec<Value> {
        lock(&self.chats)
            .get_mut(&chat)
            .map(|b| std::mem::take(&mut b.calls))
            .unwrap_or_default()
    }

    fn close(&self, chat: u64) -> Option<Value> {
        lock(&self.chats)
            .remove(&chat)
            .map(|mut b| b.privacy.report())
    }
}
