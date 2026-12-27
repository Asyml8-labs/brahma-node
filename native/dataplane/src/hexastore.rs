// SPDX-License-Identifier: AGPL-3.0-only
//! The sharded hexastore across the mesh, owned by brahma-expertd (ported from brahma/hexastore.py,
//! nodestore.py and storeclient.py). This node's slice is a `TripleStore` (triplestore.rs).
//!
//! Placement. Every triple is written in six permutations, each placed on the owners of its
//! *leading* term on the node's ring (hashring.rs, every placeable member by capacity), at the
//! replication factor:
//!
//! * SPO / SOP rows on owners(s): outbound edges;
//! * OPS / OSP rows on owners(o): inbound edges;
//! * PSO / POS rows on owners(`p#k`), k = stable_hash64(second term) % PREDICATE_SALT: the salt
//!   splits hub predicates such as rdf:type across shards, and a predicate scan asks all eight.
//!
//! Writes go to the owners on the current ring. Reads ask the first owner that answers, on the
//! current ring and, within `handoff_window_s` of a ring change, on the last settled ring too, so
//! rows whose handoff has not finished are still found. Deletes go to the owners on both.
//!
//! Handoff. When the ring changes (the node pushes it with `store`), after HANDOFF_SETTLE this
//! node walks its rows: a row it still owns goes to the new owners that did not own it on the
//! settled ring; a row it no longer owns goes to all its new owners and is dropped here. Then the
//! ring is the settled one. A newer ring cancels a running handoff and starts another. Dropped
//! rows leave terms no row uses: a compaction follows (triplestore.rs).
//!
//! Compaction. While the store has been idle for `compact_idle_s`, no handoff runs and the expert
//! pool has nothing to do, a log of at least COMPACT_MIN_BYTES and COMPACT_MIN_SHARE of the files
//! is folded into a new snapshot.
//!
//! Peers. The node tells this process each member's address and whether it is a federated peer
//! (its own checks decide which members it calls directly, `ShardNode.route_of`); a LAN member is
//! dialed with the mesh CA, a federated one with the certificate pinned at the handshake and the
//! session it issued (federation.rs). Rows travel as InsertTriples / ScanIndex and deletes as
//! Control `delete_rows` (server.rs serves all three from this store; on the federation port only
//! for a session the owner trusts).
//!
//! Control ops (control.rs), all JSON:
//!
//! * `store` `{path, node_id, replication, handoff_window_s?, compact_idle_s, nodes: {id: capacity},
//!   peers: {id: {addr, pinned}}}`: open the store once (its directory), then the ring and the
//!   peers as they change -> `{ring}` (the ring's fingerprint)
//! * `store_write` `{add: [[s,p,o]...], drop: [...]}` -> `{added, dropped}`
//! * `store_scan` `{scans: [[perm, lead, second|null], ...], max_rows?}` -> `{rows}`: whole triples
//!   across the mesh, sorted, at most max_rows (default 400000)
//! * `store_counts` -> `{node, rows: {perm: n}}`: this node's slice
//! * `delete_rows` `{perm, rows}`: rows out of this node's slice (a peer's delete)
//!
//! `status` carries `store`: rows, files, reads, the last handoff and compaction.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use futures::future::join_all;
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;

use crate::client::Trust;
use crate::discovery::now_s;
use crate::hashring::{stable_hash64, HashRing};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::Engine;
use crate::triplestore::{perm_index, permute, unpermute, Row, TripleStore, PERMS};

pub const PREDICATE_SALT: u64 = 8;
/// Rows per InsertTriples message.
pub const CHUNK: usize = 5000;
pub const INSERT_TIMEOUT: Duration = Duration::from_secs(30);
pub const SCAN_TIMEOUT: Duration = Duration::from_secs(10);
pub const DELETE_TIMEOUT: Duration = Duration::from_secs(30);
/// A ring change waits this long for the view to settle before its handoff.
pub const HANDOFF_SETTLE: Duration = Duration::from_millis(500);
pub const HANDOFF_WINDOW_S: f64 = 15.0;
/// Idle compaction only when the log holds at least this much ...
pub const COMPACT_MIN_BYTES: u64 = 64 << 20;
/// ... and at least this share of the store's files.
pub const COMPACT_MIN_SHARE: f64 = 0.10;
/// store_scan's default cap.
pub const MAX_SCAN_ROWS: usize = 400_000;
pub const SESSION_HEADER: &str = "brahma-session";

/// The key hashed onto the ring to place a permutation row.
pub fn placement_key(perm: usize, row: &Row) -> String {
    if PERMS[perm].starts_with('p') {
        return format!("{}#{}", row.0, stable_hash64(&row.1) % PREDICATE_SALT);
    }
    row.0.clone()
}

/// Every key a predicate's rows are placed under.
pub fn predicate_keys(predicate: &str) -> Vec<String> {
    (0..PREDICATE_SALT)
        .map(|i| format!("{predicate}#{i}"))
        .collect()
}

/// A channel to a member's port, and the session token its calls carry (federated peers).
pub struct Remote {
    pub channel: Channel,
    pub session: Option<String>,
}

/// What the store needs of its process: channels to members, and whether the node is busy.
pub trait Mesh: Send + Sync + 'static {
    /// A channel to the member at `addr`; `pinned`: a federated peer (pinned certificate).
    fn remote(&self, addr: &str, pinned: bool) -> Result<Remote, String>;
    /// The node is computing (no compaction now).
    fn busy(&self) -> bool;
}

#[derive(Clone, Debug, PartialEq)]
pub struct Peer {
    pub addr: String,
    pub pinned: bool,
}

struct St {
    ring: Arc<HashRing>,
    settled: Arc<HashRing>,
    changed_at: f64,
    rf: usize,
    window_s: f64,
    compact_idle_s: f64,
    peers: HashMap<i64, Peer>,
    handoff: Option<JoinHandle<()>>,
    /// bumped by each ring change: a handoff of an older ring does not settle it
    gen: u64,
    handoff_report: Value,
    compaction: Value,
}

/// The node's view of the sharded store (module note).
pub struct Hexastore {
    pub node_id: i64,
    pub local: TripleStore,
    mesh: Arc<dyn Mesh>,
    st: Mutex<St>,
    handing_off: AtomicBool,
    compacting: AtomicBool,
    pub local_reads: AtomicU64,
    pub remote_reads: AtomicU64,
    me: Weak<Hexastore>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

fn triples(v: Option<&Value>) -> Result<Vec<Row>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    if v.is_null() {
        return Ok(Vec::new());
    }
    serde_json::from_value(v.clone()).map_err(|e| format!("triples: {e}"))
}

fn rpc_err(op: &str, node: i64, e: impl std::fmt::Display) -> String {
    format!("{op} to node {node}: {e}")
}

impl Hexastore {
    /// Open this node's slice in `dir`. The ring starts as this node alone (it owns every row it
    /// holds) until the node pushes the members.
    pub fn open(dir: &Path, node_id: i64, mesh: Arc<dyn Mesh>) -> Result<Arc<Hexastore>, String> {
        let local = TripleStore::open(dir)?;
        let alone = Arc::new(HashRing::new([(node_id, 1.0)]));
        let h = Arc::new_cyclic(|me| Hexastore {
            node_id,
            local,
            mesh,
            st: Mutex::new(St {
                ring: alone.clone(),
                settled: alone,
                changed_at: 0.0,
                rf: 2,
                window_s: HANDOFF_WINDOW_S,
                compact_idle_s: 0.0,
                peers: HashMap::new(),
                handoff: None,
                gen: 0,
                handoff_report: json!({}),
                compaction: json!({}),
            }),
            handing_off: AtomicBool::new(false),
            compacting: AtomicBool::new(false),
            local_reads: AtomicU64::new(0),
            remote_reads: AtomicU64::new(0),
            me: me.clone(),
            tasks: Mutex::new(Vec::new()),
        });
        Ok(h)
    }

    /// Start the idle compaction loop (on the runtime).
    pub fn start(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        self.tasks
            .lock()
            .unwrap()
            .push(tokio::spawn(compact_loop(me)));
    }

    pub fn stop(&self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
        if let Some(t) = self.st.lock().unwrap().handoff.take() {
            t.abort();
        }
    }

    /// The members and settings the node pushes (op `store`). A new ring starts a handoff.
    pub fn configure(&self, req: &Value) -> Result<Value, String> {
        let nodes: BTreeMap<String, f64> =
            serde_json::from_value(req.get("nodes").cloned().unwrap_or(json!({})))
                .map_err(|e| format!("nodes: {e}"))?;
        let mut ring = BTreeMap::new();
        for (k, v) in nodes {
            ring.insert(k.parse::<i64>().map_err(|_| format!("node id {k:?}"))?, v);
        }
        let mut peers = HashMap::new();
        if let Some(m) = req.get("peers").and_then(Value::as_object) {
            for (k, v) in m {
                let id = k.parse::<i64>().map_err(|_| format!("node id {k:?}"))?;
                let Some(addr) = v.get("addr").and_then(Value::as_str) else {
                    continue;
                };
                let pinned = v.get("pinned").and_then(Value::as_bool).unwrap_or(false);
                peers.insert(
                    id,
                    Peer {
                        addr: addr.to_string(),
                        pinned,
                    },
                );
            }
        }
        let ring = HashRing::new(ring);
        let mut st = self.st.lock().unwrap();
        if let Some(rf) = req.get("replication").and_then(Value::as_u64) {
            st.rf = (rf as usize).max(1);
        }
        if let Some(w) = req.get("handoff_window_s").and_then(Value::as_f64) {
            st.window_s = w;
        }
        if let Some(c) = req.get("compact_idle_s").and_then(Value::as_f64) {
            st.compact_idle_s = c;
        }
        st.peers = peers;
        let fp = ring.fingerprint();
        if !ring.is_empty() && fp != st.ring.fingerprint() {
            log::info!(
                "hexastore: ring {fp}, {} members, handoff in {:?}",
                ring.len(),
                HANDOFF_SETTLE
            );
            st.ring = Arc::new(ring);
            st.changed_at = now_s();
            st.gen += 1;
            if let Some(t) = st.handoff.take() {
                t.abort();
            }
            let (me, gen) = (self.me.clone(), st.gen);
            st.handoff = Some(tokio::spawn(async move {
                tokio::time::sleep(HANDOFF_SETTLE).await;
                if let Some(h) = me.upgrade() {
                    h.handoff(gen).await;
                }
            }));
        }
        Ok(json!({"ring": st.ring.fingerprint()}))
    }

    fn owners(&self, key: &str, ring: &HashRing, rf: usize) -> Vec<i64> {
        ring.lookup_n(key, rf)
    }

    /// The rings reads (and deletes) consult: the current one, and the settled one while a
    /// handoff may still be moving rows.
    fn read_rings(&self) -> (Vec<Arc<HashRing>>, usize) {
        let st = self.st.lock().unwrap();
        let mut rings = vec![st.ring.clone()];
        if !Arc::ptr_eq(&st.settled, &st.ring) && now_s() - st.changed_at < st.window_s {
            rings.push(st.settled.clone());
        }
        (rings, st.rf)
    }

    fn client(
        &self,
        node: i64,
    ) -> Result<(ClusterMeshServiceClient<Channel>, Option<String>), String> {
        let peer = self
            .st
            .lock()
            .unwrap()
            .peers
            .get(&node)
            .cloned()
            .ok_or_else(|| format!("no route to node {node}"))?;
        let r = self.mesh.remote(&peer.addr, peer.pinned)?;
        let c = ClusterMeshServiceClient::new(r.channel)
            .max_decoding_message_size(crate::expertd::MAX_MESSAGE)
            .max_encoding_message_size(crate::expertd::MAX_MESSAGE);
        Ok((c, r.session))
    }

    fn request<T>(msg: T, session: &Option<String>, timeout: Duration) -> tonic::Request<T> {
        let mut req = tonic::Request::new(msg);
        req.set_timeout(timeout);
        if let Some(s) = session {
            if let Ok(v) = MetadataValue::try_from(s.as_str()) {
                req.metadata_mut().insert(SESSION_HEADER, v);
            }
        }
        req
    }

    /// Rows of `perm` into `owner`'s slice, in chunks. -> rows written.
    pub async fn insert_rows(
        &self,
        owner: i64,
        perm: usize,
        rows: &[Row],
    ) -> Result<usize, String> {
        let mut n = 0;
        for chunk in rows.chunks(CHUNK) {
            if owner == self.node_id {
                n += self.local.insert(PERMS[perm], chunk)?;
                continue;
            }
            let (mut c, session) = self.client(owner)?;
            let msg = pb::TripleBatch {
                perm: PERMS[perm].into(),
                rows: chunk
                    .iter()
                    .map(|(a, b, c)| pb::Triple {
                        a: a.clone(),
                        b: b.clone(),
                        c: c.clone(),
                    })
                    .collect(),
            };
            let ack = c
                .insert_triples(Self::request(msg, &session, INSERT_TIMEOUT))
                .await
                .map_err(|e| rpc_err("InsertTriples", owner, e.message()))?
                .into_inner();
            if !ack.ok {
                return Err(rpc_err("InsertTriples", owner, ack.error));
            }
            n += ack.count as usize;
        }
        Ok(n)
    }

    /// Facts into every permutation on their owners. -> triples written.
    pub async fn insert_triples(&self, triples: &[Row]) -> Result<usize, String> {
        let ring = self.st.lock().unwrap().ring.clone();
        let rf = self.st.lock().unwrap().rf;
        let mut buckets: BTreeMap<(i64, usize), Vec<Row>> = BTreeMap::new();
        for t in triples {
            for p in 0..PERMS.len() {
                let row = permute(t, p);
                for o in self.owners(&placement_key(p, &row), &ring, rf) {
                    buckets.entry((o, p)).or_default().push(row.clone());
                }
            }
        }
        let calls = buckets
            .iter()
            .map(|((o, p), rows)| self.insert_rows(*o, *p, rows));
        for r in join_all(calls).await {
            r?;
        }
        Ok(triples.len())
    }

    /// Facts out of every permutation on their owners, current and settled ring (a member that
    /// does not answer keeps its copy until its own handoff). -> triples given.
    pub async fn delete_triples(&self, triples: &[Row]) -> usize {
        let (rings, rf) = self.read_rings();
        let mut buckets: BTreeMap<(i64, usize), BTreeSet<Row>> = BTreeMap::new();
        for t in triples {
            for p in 0..PERMS.len() {
                let row = permute(t, p);
                let key = placement_key(p, &row);
                for ring in &rings {
                    for o in self.owners(&key, ring, rf) {
                        buckets.entry((o, p)).or_default().insert(row.clone());
                    }
                }
            }
        }
        let calls = buckets.into_iter().map(|((o, p), rows)| async move {
            let rows: Vec<Row> = rows.into_iter().collect();
            let r = self.delete_rows(o, p, &rows).await;
            if let Err(e) = r {
                log::debug!("hexastore delete: {e}");
            }
        });
        join_all(calls).await;
        triples.len()
    }

    async fn delete_rows(&self, owner: i64, perm: usize, rows: &[Row]) -> Result<(), String> {
        if owner == self.node_id {
            self.local.delete(PERMS[perm], rows)?;
            return Ok(());
        }
        let (mut c, session) = self.client(owner)?;
        let msg = pb::ControlRequest {
            op: "delete_rows".into(),
            json: json!({"perm": PERMS[perm], "rows": rows}).to_string(),
        };
        let r = c
            .control(Self::request(msg, &session, DELETE_TIMEOUT))
            .await
            .map_err(|e| rpc_err("delete_rows", owner, e.message()))?
            .into_inner();
        if !r.ok {
            return Err(rpc_err("delete_rows", owner, r.error));
        }
        Ok(())
    }

    /// One scan from the first of `owners` that answers (none: no rows).
    async fn scan_one(
        &self,
        owners: Vec<i64>,
        perm: usize,
        lead: &str,
        second: Option<&str>,
    ) -> Vec<Row> {
        for o in owners {
            if o == self.node_id {
                match self.local.scan(PERMS[perm], lead, second, 0) {
                    Ok(rows) => {
                        self.local_reads
                            .fetch_add(rows.len() as u64, Ordering::Relaxed);
                        return rows;
                    }
                    Err(e) => {
                        log::warn!("hexastore scan: {e}");
                        continue;
                    }
                }
            }
            let Ok((mut c, session)) = self.client(o) else {
                continue;
            };
            let msg = pb::ScanRequest {
                perm: PERMS[perm].into(),
                lead: lead.into(),
                second: second.unwrap_or("").into(),
                limit: 0,
            };
            match c
                .scan_index(Self::request(msg, &session, SCAN_TIMEOUT))
                .await
            {
                Ok(r) => {
                    let rows: Vec<Row> = r
                        .into_inner()
                        .rows
                        .into_iter()
                        .map(|t| (t.a, t.b, t.c))
                        .collect();
                    self.remote_reads
                        .fetch_add(rows.len() as u64, Ordering::Relaxed);
                    return rows;
                }
                Err(e) => log::debug!("ScanIndex to node {o}: {}", e.message()),
            }
        }
        Vec::new()
    }

    /// The rows of `perm` leading with `lead` (and `second`) across the mesh, sorted, distinct.
    pub async fn scan(
        &self,
        perm: &str,
        lead: &str,
        second: Option<&str>,
    ) -> Result<Vec<Row>, String> {
        let p = perm_index(perm)?;
        let keys = if perm.starts_with('p') {
            predicate_keys(lead)
        } else {
            vec![lead.to_string()]
        };
        let (rings, rf) = self.read_rings();
        let mut calls = Vec::new();
        for k in &keys {
            for ring in &rings {
                calls.push(self.scan_one(self.owners(k, ring, rf), p, lead, second));
            }
        }
        let mut rows = BTreeSet::new();
        for part in join_all(calls).await {
            rows.extend(part);
        }
        Ok(rows.into_iter().collect())
    }

    /// Op `store_scan`: whole triples for several scans, sorted, at most `max_rows`.
    pub async fn store_scan(&self, req: &Value) -> Result<Value, String> {
        let cap = req
            .get("max_rows")
            .and_then(Value::as_u64)
            .map_or(MAX_SCAN_ROWS, |n| n as usize);
        let mut out: BTreeSet<Row> = BTreeSet::new();
        for s in req
            .get("scans")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let a = s.as_array().ok_or("a scan is [perm, lead, second]")?;
            let perm = a.first().and_then(Value::as_str).ok_or("scan perm")?;
            let lead = a.get(1).and_then(Value::as_str).ok_or("scan lead")?;
            let second = a.get(2).and_then(Value::as_str);
            let p = perm_index(perm)?;
            for r in self.scan(perm, lead, second).await? {
                out.insert(unpermute(&r, p));
            }
            if out.len() > cap {
                break;
            }
        }
        let rows: Vec<Row> = out.into_iter().take(cap).collect();
        Ok(json!({"rows": rows}))
    }

    /// Op `store_write`: drops first, then adds.
    pub async fn store_write(&self, req: &Value) -> Result<Value, String> {
        let drop = triples(req.get("drop"))?;
        let add = triples(req.get("add"))?;
        if !drop.is_empty() {
            self.delete_triples(&drop).await;
        }
        if !add.is_empty() {
            self.insert_triples(&add).await?;
        }
        Ok(json!({"added": add.len(), "dropped": drop.len()}))
    }

    /// Op `delete_rows`: rows out of this node's slice.
    pub fn delete_local(&self, req: &Value) -> Result<Value, String> {
        let perm = req
            .get("perm")
            .and_then(Value::as_str)
            .ok_or("delete_rows: perm")?;
        let rows = triples(req.get("rows"))?;
        self.local.delete(perm, &rows)?;
        Ok(json!({"deleted": rows.len()}))
    }

    pub fn counts(&self) -> Value {
        let c = self.local.counts();
        let rows: BTreeMap<&str, usize> = PERMS.iter().copied().zip(c).collect();
        json!({"node": self.node_id, "rows": rows})
    }

    /// What `status` reports of the store.
    pub fn status(&self) -> Value {
        let st = self.st.lock().unwrap();
        let sp = self.local.space();
        let rows: usize = self.local.counts().iter().sum();
        let mb = |b: u64| (b as f64 / 1048576.0 * 10.0).round() / 10.0;
        json!({
            "rows": rows,
            "terms": self.local.terms(),
            "file_mb": mb(sp.snapshot_bytes + sp.log_bytes),
            "log_mb": mb(sp.log_bytes),
            "local_reads": self.local_reads.load(Ordering::Relaxed),
            "remote_reads": self.remote_reads.load(Ordering::Relaxed),
            "idle_s": (self.local.idle_s() * 10.0).round() / 10.0,
            "ring": st.ring.fingerprint(),
            "settled": Arc::ptr_eq(&st.ring, &st.settled),
            "handing_off": self.handing_off.load(Ordering::Relaxed),
            "handoff": st.handoff_report,
            "compaction": st.compaction,
        })
    }

    /// Move rows to their owners on the current ring (module note). `gen`: the ring change this
    /// runs for; a newer one aborts it.
    async fn handoff(&self, gen: u64) {
        let (ring, settled, rf) = {
            let st = self.st.lock().unwrap();
            (st.ring.clone(), st.settled.clone(), st.rf)
        };
        self.handing_off.store(true, Ordering::Relaxed);
        let r = self.move_rows(&ring, &settled, rf).await;
        self.handing_off.store(false, Ordering::Relaxed);
        let (pushed, dropped) = match r {
            Ok(v) => v,
            Err(e) => {
                // tried again at the next ring change
                log::warn!("hexastore handoff failed: {e}");
                return;
            }
        };
        if dropped > 0 && !self.compacting.swap(true, Ordering::AcqRel) {
            // the terms no row uses any more
            if let Some(me) = self.me.upgrade() {
                let r = tokio::task::spawn_blocking(move || me.local.compact()).await;
                if let Ok(Err(e)) = r {
                    log::warn!("hexastore compaction after handoff: {e}");
                }
            }
            self.compacting.store(false, Ordering::Release);
        }
        let mut st = self.st.lock().unwrap();
        if st.gen != gen {
            return;
        }
        st.settled = ring;
        st.handoff_report = json!({"ring": st.ring.fingerprint(), "pushed": pushed,
                                   "dropped": dropped, "at": now_s()});
        if pushed > 0 || dropped > 0 {
            log::info!("hexastore handoff: pushed {pushed} rows, dropped {dropped}");
        }
    }

    async fn move_rows(
        &self,
        ring: &HashRing,
        settled: &HashRing,
        rf: usize,
    ) -> Result<(usize, usize), String> {
        let (mut pushed, mut dropped) = (0, 0);
        for (p, perm) in PERMS.iter().enumerate() {
            let rows = self.local.rows(perm)?;
            let mut push: BTreeMap<i64, Vec<Row>> = BTreeMap::new();
            let mut drop = Vec::new();
            for row in rows {
                let key = placement_key(p, &row);
                let new = ring.lookup_n(&key, rf);
                let old = settled.lookup_n(&key, rf);
                let targets: Vec<i64> = if new.contains(&self.node_id) {
                    new.into_iter()
                        .filter(|o| *o != self.node_id && !old.contains(o))
                        .collect()
                } else {
                    drop.push(row.clone());
                    new
                };
                for t in targets {
                    push.entry(t).or_default().push(row.clone());
                }
            }
            for (t, rs) in push {
                pushed += self.insert_rows(t, p, &rs).await?;
            }
            if !drop.is_empty() {
                dropped += self.local.delete(perm, &drop)?;
            }
        }
        Ok((pushed, dropped))
    }

    /// One idle-compaction check: compacts when the module note's conditions hold.
    pub fn compact_if_idle(&self) -> Option<Value> {
        let idle_s = self.st.lock().unwrap().compact_idle_s;
        if idle_s <= 0.0
            || self.local.idle_s() < idle_s
            || self.handing_off.load(Ordering::Relaxed)
            || self.mesh.busy()
        {
            return None;
        }
        let sp = self.local.space();
        let total = (sp.snapshot_bytes + sp.log_bytes) as f64;
        if sp.log_bytes < COMPACT_MIN_BYTES || (sp.log_bytes as f64) < COMPACT_MIN_SHARE * total {
            return None;
        }
        if self.compacting.swap(true, Ordering::AcqRel) {
            return None;
        }
        let t0 = std::time::Instant::now();
        let r = self.local.compact();
        self.compacting.store(false, Ordering::Release);
        let released = match r {
            Ok(n) => n,
            Err(e) => {
                log::warn!("hexastore compaction: {e}");
                return None;
            }
        };
        let after = self.local.space();
        let mb = |b: f64| (b / 1048576.0 * 10.0).round() / 10.0;
        let rep = json!({"at": now_s(), "released_mb": mb(released as f64),
                         "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                         "file_mb": mb((after.snapshot_bytes + after.log_bytes) as f64)});
        log::info!(
            "hexastore: compacted, released {:.1} MB",
            mb(released as f64)
        );
        self.st.lock().unwrap().compaction = rep.clone();
        Some(rep)
    }
}

/// An op on an open store (control channel, a peer's Control, the coordinator).
pub async fn op_on(h: &Arc<Hexastore>, op: &str, req: &Value) -> Result<Value, String> {
    match op {
        "store_scan" => h.store_scan(req).await,
        "store_write" => h.store_write(req).await,
        "store_counts" => Ok(h.counts()),
        "delete_rows" => h.delete_local(req),
        other => Err(format!("unknown store op {other:?}")),
    }
}

/// The store ops a peer may send this node's Control (server.rs).
pub const PEER_OPS: [&str; 4] = ["store_scan", "store_write", "store_counts", "delete_rows"];

/// Control channel ops (module note): None when `op` is not the store's.
pub async fn handle(engine: &Arc<Engine>, op: &str, req: &Value) -> Option<Value> {
    let r = match op {
        "store" => open_or_configure(engine, req),
        o if PEER_OPS.contains(&o) => match engine.hexastore() {
            Some(h) => op_on(&h, o, req).await,
            None => Err("the hexastore is not open".into()),
        },
        _ => return None,
    };
    Some(match r {
        Ok(mut v) => {
            v["ok"] = json!(true);
            v
        }
        Err(e) => json!({"ok": false, "error": e}),
    })
}

fn open_or_configure(engine: &Arc<Engine>, req: &Value) -> Result<Value, String> {
    let h = {
        let mut slot = engine.hexastore.lock().unwrap();
        match slot.as_ref() {
            Some(h) => h.clone(),
            None => {
                let path = req
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("store: path")?;
                let node_id = req
                    .get("node_id")
                    .and_then(Value::as_i64)
                    .ok_or("store: node_id")?;
                let mesh = Arc::new(EngineMesh {
                    engine: Arc::downgrade(engine),
                });
                let h = Hexastore::open(Path::new(path), node_id, mesh)?;
                h.start();
                *slot = Some(h.clone());
                h
            }
        }
    };
    h.configure(req)
}

/// Channels from this process: LAN members with the mesh CA, federated peers pinned to the
/// certificate of the handshake, with the session they issued (federation.rs).
struct EngineMesh {
    engine: Weak<Engine>,
}

impl Mesh for EngineMesh {
    fn remote(&self, addr: &str, pinned: bool) -> Result<Remote, String> {
        let e = self.engine.upgrade().ok_or("stopping")?;
        let m = &e.membership;
        if pinned {
            let fed = m.federation().ok_or("federation is off")?;
            let (cert, session) = fed
                .pinned(addr)
                .ok_or_else(|| format!("{addr}: no pinned certificate"))?;
            let trust = Trust::Pinned {
                cert,
                session: session.clone(),
            };
            return Ok(Remote {
                channel: m.channel(addr, &trust)?,
                session,
            });
        }
        Ok(Remote {
            channel: m.channel(addr, &Trust::Lan)?,
            session: None,
        })
    }

    fn busy(&self) -> bool {
        self.engine.upgrade().is_some_and(|e| {
            let p = &e.pool.stats;
            p.busy.load(Ordering::Relaxed) > 0 || p.queued_rows.load(Ordering::Relaxed) > 0
        })
    }
}

async fn compact_loop(me: Weak<Hexastore>) {
    loop {
        let wait = match me.upgrade() {
            Some(h) => {
                let idle = h.st.lock().unwrap().compact_idle_s;
                if idle > 0.0 {
                    idle.clamp(0.05, 60.0)
                } else {
                    60.0
                }
            }
            None => return,
        };
        tokio::time::sleep(Duration::from_secs_f64(wait)).await;
        let Some(h) = me.upgrade() else { return };
        let _ = tokio::task::spawn_blocking(move || h.compact_if_idle()).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(a: &str, b: &str, c: &str) -> Row {
        (a.into(), b.into(), c.into())
    }

    // brahma/hexastore.py placement_key, before it was deleted: the salt of rdf:type rows
    #[test]
    fn placement_keys_match_the_python() {
        let row = t("rdf:type", ":Human", ":Socrates");
        let p = perm_index("pos").unwrap();
        assert_eq!(
            placement_key(p, &row),
            format!("rdf:type#{}", stable_hash64(":Human") % 8)
        );
        assert_eq!(placement_key(p, &row), "rdf:type#2");
        assert_eq!(
            placement_key(perm_index("pso").unwrap(), &t("p", ":Socrates", "x")),
            "p#2"
        );
        assert_eq!(placement_key(perm_index("ops").unwrap(), &row), "rdf:type");
        assert_eq!(predicate_keys("p").len(), 8);
        assert_eq!(predicate_keys("p")[7], "p#7");
    }

    struct NoMesh;
    impl Mesh for NoMesh {
        fn remote(&self, _: &str, _: bool) -> Result<Remote, String> {
            Err("no mesh".into())
        }
        fn busy(&self) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn one_node_writes_scans_and_deletes() {
        let d = tempfile::tempdir().unwrap();
        let h = Hexastore::open(d.path(), 1, Arc::new(NoMesh)).unwrap();
        h.configure(&json!({"replication": 2, "nodes": {"1": 1.0}}))
            .unwrap();
        let facts = vec![
            t(":Socrates", "rdf:type", ":Human"),
            t(":Plato", "rdf:type", ":Human"),
        ];
        h.store_write(&json!({"add": facts})).await.unwrap();
        assert_eq!(h.local.counts(), [2; 6]);
        let r = h
            .store_scan(&json!({"scans": [["pos", "rdf:type", ":Human"]]}))
            .await
            .unwrap();
        assert_eq!(
            r["rows"],
            json!([
                [":Plato", "rdf:type", ":Human"],
                [":Socrates", "rdf:type", ":Human"]
            ])
        );
        let r = h
            .store_scan(&json!({"scans": [["pso", "rdf:type", null]], "max_rows": 1}))
            .await
            .unwrap();
        assert_eq!(r["rows"].as_array().unwrap().len(), 1);
        h.store_write(&json!({"drop": [[":Plato", "rdf:type", ":Human"]]}))
            .await
            .unwrap();
        assert_eq!(h.local.counts(), [1; 6]);
        assert_eq!(h.counts()["rows"]["ops"], 1);
        assert!(h
            .store_scan(&json!({"scans": [["nope", "x", null]]}))
            .await
            .is_err());
    }
}
