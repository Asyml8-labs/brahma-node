// SPDX-License-Identifier: AGPL-3.0-only
//! The node's gRPC service: `ClusterMeshService` from `proto/cluster_mesh.proto`, on the node's
//! LAN port and its federation port. brahma-expertd owns both ports; what it does not serve
//! natively yet goes to the Python node over the loopback bridge (bridge.rs, temporary).
//!
//! Native: `DispatchExpertBatch` items for experts hosted here, `FetchExpert` of a hosted expert,
//! the hexastore's `InsertTriples` and `ScanIndex` and Control `delete_rows`, `store_scan`,
//! `store_write`, `store_counts` (hexastore.rs), Control `expertd_status`, the hosting ops
//! (`host_experts`, `pull_expert`, `drop_expert`, `release_expert`, `expert_checksum`,
//! `expert_digest`: hosting.rs, which gates the placement ops of a federated session to the
//! coordinator this node follows), a LAN member's `brahma-via` call, forwarded to the far peer over
//! this node's session (gateway.rs), the chat placement ops `chat_start`, `chat_events`,
//! `chat_cancel`, `chat_load` (chatplace.rs; LAN port only), `telemetry` on the federation port (the node's last report,
//! trimmed for federated peers: telemetry.rs), and on a coordinator the hosts' `renew`,
//! `route_get`, `routes_all` and `node_report` (coordinator.rs). Everything else is bridged once
//! the trust gate below passed it.
//!
//! Trust gate, per listener (the rules of the Python ports it replaces):
//!
//! | call                       | LAN (mesh-CA mTLS)        | federation port (pinned TLS)          |
//! |----------------------------|---------------------------|---------------------------------------|
//! | DispatchExpertBatch        | yes                       | with a live session token             |
//! | FetchExpert                | yes                       | with a live session token             |
//! | Control                    | yes                       | with a session; without one, only the |
//! |                            |                           | node's open ops (handshake, public,   |
//! |                            |                           | seeding), under the stranger limits   |
//! | VertexBlock, store RPCs    | yes                       | only for a session the owner trusts   |
//! | a `brahma-via` call        | DispatchExpertBatch,      | the header is dropped                 |
//! |   (gateway.rs)             | FetchExpert, Control ping/|                                       |
//! |                            | expert_digest/checksum,   |                                       |
//! |                            | forwarded, never bridged  |                                       |
//!
//! On the LAN port the TLS handshake proved the mesh key (a client certificate from the mesh CA
//! is required). On the federation port `FederationGate` (expertd.rs) checks the session token
//! and the method before any request is read; the per-call checks below repeat it on the decoded
//! request and add the op checks. Op-level rules that depend on the node's state (which
//! coordinator it follows, which ops a federated session may call) stay with the Python Control
//! dispatcher until Control is ported. Session tokens are never sent here by the node: it pushes
//! their SHA-256 over the control channel with the expiry, caller id and trust (`control.rs`).

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use futures::{Stream, StreamExt};
use sha2::{Digest, Sha256};
use tonic::{Request, Response, Status};

use crate::bridge::{Bridge, Call, MODEL_HEADER, VIA_HEADER};
use crate::compute::LayerCompute;
use crate::limits::Lease;
use crate::pb;
use crate::pb::cluster_mesh_service_server::ClusterMeshService;
use crate::pool::Pool;
use crate::quant;
use crate::store::ExpertWeights;

pub const SESSION_HEADER: &str = "brahma-session";
pub const CHUNK: usize = 1 << 20;
/// FetchExpert calls served at once (each streams one expert file); more wait for a slot.
pub const FETCHES: usize = 4;
const FETCH_WAIT: std::time::Duration = std::time::Duration::from_secs(30);
/// Control ops a LAN member may send a far peer through this node (gateway.rs).
pub const GATEWAY_OPS: [&str; 3] = ["ping", "expert_digest", "expert_checksum"];
/// What a federated session may call without the owner's trust (the rest needs it).
pub const SESSION_METHODS: [&str; 3] = ["Control", "DispatchExpertBatch", "FetchExpert"];

#[derive(Default)]
pub struct Counters {
    pub batches: AtomicU64,
    pub items: AtomicU64,
    pub served: AtomicU64,
    pub not_hosted: AtomicU64,
    pub overloaded: AtomicU64,
    pub refused: AtomicU64,
    pub fetches: AtomicU64,
    pub bridged: AtomicU64,
}

/// A live federated session this process issued (federation.rs).
#[derive(Clone, Debug)]
pub struct Session {
    /// unix seconds
    pub expires: f64,
    pub node_id: u32,
    /// the owner marked the session's key trusted (brahma peer trust KEY)
    pub trusted: bool,
    /// the peer's Ed25519 key (hex): bridged calls carry it as `brahma-session-key`
    pub key: String,
}

/// Hosted experts, the compute pool, the counters and what the node told this process: shared by
/// every listener.
pub struct Engine {
    pub hosted: RwLock<HashMap<String, Arc<ExpertWeights>>>,
    /// one `set`/`host` load at a time: a node that gives up on a slow load and asks again must
    /// not start a second full load beside the first (two copies of a host's experts in RAM)
    pub loading: tokio::sync::Mutex<()>,
    pub pool: Pool,
    /// Threads for the kernels of a layer's local experts on the chat path (0: pool.threads). Set to
    /// the chat engine's own count, so both run on one spinning kernel pool: two pools of nearly a
    /// thread per core each spin through the other's work and oversubscribe the cores.
    pub kernel_threads: std::sync::atomic::AtomicUsize,
    pub compute: Arc<dyn LayerCompute>,
    pub counters: Counters,
    /// sha256(session token) -> the session
    pub sessions: Mutex<HashMap<[u8; 32], Session>>,
    /// Control ops the federation port takes without a session (the node's federation.open_ops)
    pub open_ops: RwLock<HashSet<String>>,
    /// the node's model id: a FetchExpert naming another model is the node's to refuse
    pub model: RwLock<Option<String>>,
    pub started: Instant,
    /// FetchExpert slots (FETCHES)
    pub fetch_slots: Arc<tokio::sync::Semaphore>,
    /// paired phones and tablets (devices/): a hosted expert a device holds goes to the device,
    /// and is computed here when the device does not answer it OK in time
    pub devices: crate::devices::Devices,
    /// the loopback bridge to the Python node, once it said where it listens
    pub bridge: RwLock<Option<Bridge>>,
    /// what bridged calls carry (bridge::token of the control secret); None without a control
    /// channel (tests), when nothing is bridged
    pub bridge_token: Option<String>,
    /// LAN discovery and the automatic LAN mesh (membership.rs)
    pub membership: crate::membership::Membership,
    /// the routing registry and the move protocol, on a coordinator (coordinator.rs)
    pub coord: Mutex<Option<Arc<crate::coordinator::Coordinator>>>,
    /// the node's dashboard port (dashfront.rs), once the node asked for it
    pub dashboard: tokio::sync::Mutex<Option<crate::dashfront::Running>>,
    /// the compatible API's listener for other apps on this machine (chatapi/compat.rs), while on
    pub compat: tokio::sync::Mutex<Option<crate::chatapi::Listening>>,
    /// the node's own chats (chat/node.rs), when expertd runs its token loop
    pub node_chats: RwLock<Option<Arc<crate::chat::node::NodeChats>>>,
    /// what reads the files attached to a chat, set once at start; without it (tests) a chat
    /// with files says they can't be read
    pub files: std::sync::OnceLock<Arc<brahma_media::extract::Extractor>>,
    /// this machine's senses host, once the node said how to start it (senses/speech.rs)
    pub voice: RwLock<Option<Arc<crate::senses::speech::Voice>>>,
    /// pictures, video, music and speech (generate/), when the node runs them
    pub generate: RwLock<Option<Arc<crate::generate::service::Service>>>,
    /// where those chats' experts are on the mesh (chat/mesh.rs)
    pub chat_mesh: RwLock<Option<Arc<crate::chat::mesh::Mesh>>>,
    /// the chat service and chat placement on the LAN (chatplace.rs)
    pub chats: Arc<crate::chatplace::Chats>,
    /// LAN members' calls for far peers, forwarded over this node's sessions (gateway.rs)
    pub gateway: crate::gateway::Gateway,
    /// the signed work log, once the node turns receipts on (receipts.rs)
    pub receipts: crate::receipts::Receipts,
    /// hash-verified package seeding (seeding/), once the node's federation settings turn it on
    pub seeding: crate::seeding::Seeding,
    /// this node's slice of the sharded hexastore, once the node opened it (hexastore.rs)
    pub hexastore: Mutex<Option<Arc<crate::hexastore::Hexastore>>>,
    /// the node's last report and whom it trusts (telemetry.rs)
    pub telemetry: crate::telemetry::Telemetry,
    /// the hosted set and its files (hosting.rs)
    pub hosting: crate::hosting::Hosting,
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// A paired device reads FP32, FP16, INT8 and INT4 rows of its expert's width, exactly as long
/// as their shape says; anything else computes here (which refuses what is malformed).
fn device_can_take(e: &ExpertWeights, w: &pb::ExpertWork) -> bool {
    let Some(t) = &w.tensor else { return false };
    let numel = quant::numel(&t.shape).unwrap_or(0);
    (0..=3).contains(&t.encoding)
        && numel > 0
        && t.shape.last().map(|d| *d as usize) == Some(e.hidden)
        && quant::encoded_len(t.encoding, numel) == Some(t.data.len())
}

pub fn token_hash(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

fn bridge_down() -> Status {
    Status::unavailable("this node is starting (its Python side is not reachable yet)")
}

impl Engine {
    pub fn new(
        pool: Pool,
        compute: Arc<dyn LayerCompute>,
        bridge_token: Option<String>,
    ) -> Arc<Engine> {
        Arc::new(Engine {
            hosted: RwLock::new(HashMap::new()),
            loading: tokio::sync::Mutex::new(()),
            pool,
            compute,
            counters: Counters::default(),
            sessions: Mutex::new(HashMap::new()),
            open_ops: RwLock::new(HashSet::new()),
            model: RwLock::new(None),
            started: Instant::now(),
            kernel_threads: std::sync::atomic::AtomicUsize::new(0),
            fetch_slots: Arc::new(tokio::sync::Semaphore::new(FETCHES)),
            devices: Default::default(),
            bridge: RwLock::new(None),
            bridge_token,
            membership: crate::membership::Membership::default(),
            coord: Mutex::new(None),
            dashboard: tokio::sync::Mutex::new(None),
            compat: tokio::sync::Mutex::new(None),
            node_chats: RwLock::new(None),
            files: Default::default(),
            voice: RwLock::new(None),
            generate: RwLock::new(None),
            chat_mesh: RwLock::new(None),
            chats: Arc::default(),
            gateway: crate::gateway::Gateway::default(),
            receipts: Default::default(),
            seeding: crate::seeding::Seeding::default(),
            hexastore: Mutex::new(None),
            telemetry: crate::telemetry::Telemetry::default(),
            hosting: crate::hosting::Hosting::default(),
        })
    }

    pub fn node_chats(&self) -> Option<Arc<crate::chat::node::NodeChats>> {
        self.node_chats.read().unwrap().clone()
    }

    pub fn voice(&self) -> Option<Arc<crate::senses::speech::Voice>> {
        self.voice.read().unwrap().clone()
    }

    pub fn generate(&self) -> Option<Arc<crate::generate::service::Service>> {
        self.generate.read().unwrap().clone()
    }

    pub fn hexastore(&self) -> Option<Arc<crate::hexastore::Hexastore>> {
        self.hexastore.lock().unwrap().clone()
    }

    pub fn coordinator(&self) -> Option<Arc<crate::coordinator::Coordinator>> {
        self.coord.lock().unwrap().clone()
    }

    pub fn bridge(&self) -> Option<Bridge> {
        self.bridge.read().unwrap().clone()
    }

    pub fn get(&self, id: &str) -> Option<Arc<ExpertWeights>> {
        self.hosted.read().unwrap().get(id).cloned()
    }

    pub fn session(&self, token: Option<&str>) -> Option<Session> {
        let t = token?;
        let s = self.sessions.lock().unwrap();
        s.get(&token_hash(t))
            .filter(|s| s.expires > now_s())
            .cloned()
    }

    /// A federation-port call's metadata as the node gets it: the caller's session key, when its
    /// token names a live session (bridge::metadata always drops a caller-sent one).
    pub fn stamp(&self, call: &Call, md: &mut tonic::metadata::MetadataMap) {
        if call.listener != Listener::Federation {
            return;
        }
        if let Some(s) = self.session(call.header(SESSION_HEADER)) {
            if let Ok(v) = s.key.parse() {
                md.insert(crate::bridge::SESSION_KEY_HEADER, v);
            }
        }
    }

    /// `msg` for the node over the bridge, with the federation caller's session key.
    pub fn bridged<T>(&self, b: &Bridge, call: &Call, msg: T) -> Request<T> {
        let mut r = b.request(call, msg);
        self.stamp(call, r.metadata_mut());
        r
    }

    pub fn session_ok(&self, token: Option<&str>) -> Option<u32> {
        self.session(token).map(|s| s.node_id)
    }

    /// Items through the node's own `DispatchExpertBatch`: its answers, by index into `items`
    /// (None for every item when the bridge is down or the call failed).
    async fn via_node(
        &self,
        req: &pb::ExpertBatch,
        items: Vec<pb::ExpertWork>,
        call: &Call,
    ) -> Vec<Option<pb::ExpertResult>> {
        let n = items.len();
        let mut out = vec![None; n];
        if n == 0 {
            return out;
        }
        let Some(b) = self.bridge() else {
            return out;
        };
        let batch = pb::ExpertBatch {
            items,
            frame: None,
            ..req.clone()
        };
        self.counters.bridged.fetch_add(1, Ordering::Relaxed);
        match b
            .client()
            .dispatch_expert_batch(self.bridged(&b, call, batch))
            .await
        {
            Ok(res) => {
                let res = res.into_inner();
                if res.items.len() == n {
                    for (o, r) in out.iter_mut().zip(res.items) {
                        *o = Some(r);
                    }
                } else {
                    log::warn!("the node answered {} of {n} items", res.items.len());
                }
            }
            Err(e) => log::warn!("the node's DispatchExpertBatch failed ({e})"),
        }
        out
    }

    /// Items of this process's own chats whose experts a connected paired device holds
    /// (`devices`, devices/hub.rs), sent to the device as this process's own call (meshremote.rs).
    /// Its answers, by index into the batch's items: None for an item the device did not answer
    /// OK in time (the caller computes it), and for every item while no hub is serving.
    pub async fn on_devices(&self, batch: pb::ExpertBatch) -> Vec<Option<pb::ExpertResult>> {
        let n = batch.items.len();
        let Some(hub) = self.devices.hub().filter(|h| h.serving()) else {
            return vec![None; n];
        };
        let ids: Vec<String> = batch.items.iter().map(|w| w.expert_id.clone()).collect();
        let items: Vec<(String, crate::devices::apb::Tensor)> = batch
            .items
            .into_iter()
            .map(|w| {
                let t = w.tensor.unwrap_or_default();
                let t = crate::devices::apb::Tensor {
                    data: t.data,
                    encoding: t.encoding,
                    shape: t.shape,
                };
                (w.expert_id, t)
            })
            .collect();
        let ok = pb::DispatchStatus::Ok as i32;
        let mut answers = hub.call(items).await.into_iter();
        ids.into_iter()
            .map(|id| {
                answers.next().flatten().map(|t| {
                    self.counters.served.fetch_add(1, Ordering::Relaxed);
                    pb::ExpertResult {
                        expert_id: id,
                        status: ok,
                        on_device: true,
                        output: Some(pb::Tensor {
                            data: t.data,
                            encoding: t.encoding,
                            shape: t.shape,
                        }),
                        ..Default::default()
                    }
                })
            })
            .collect()
    }

    /// One layer's experts for this host. Items hosted here are admitted to the pool together or
    /// not at all (OVERLOADED), as the Python node's `_admit` does: admitting them one by one
    /// against the row limit let a long prompt's first expert in and refused the rest, which the
    /// sender then retried one at a time. Items a connected paired device holds go to it
    /// (devices/hub.rs), and compute here when it does not answer them OK in time. Items not
    /// hosted here go to the node (bridge.rs), which answers them as its own port always did
    /// (NOT_HOSTED when it has none either). Output tensors use each item's own input encoding
    /// and shape.
    pub async fn dispatch(
        &self,
        mut req: pb::ExpertBatch,
        call: &Call,
    ) -> Result<pb::ExpertBatchResult, Status> {
        let framed = req.frame.is_some();
        if framed {
            expand_frame(&mut req).map_err(Status::invalid_argument)?;
        }
        let t0 = Instant::now();
        self.counters.batches.fetch_add(1, Ordering::Relaxed);
        self.counters
            .items
            .fetch_add(req.items.len() as u64, Ordering::Relaxed);
        let mut all: Vec<Option<pb::ExpertWork>> = std::mem::take(&mut req.items)
            .into_iter()
            .map(Some)
            .collect();
        let ids: Vec<String> = all
            .iter()
            .map(|w| w.as_ref().unwrap().expert_id.clone())
            .collect();
        // items held by a connected device go to it (a copy stays here for the fallback); items
        // not hosted here go to the node
        let hub = self.devices.hub().filter(|h| h.serving());
        let (mut node_idx, mut here_idx, mut dev_idx) = (Vec::new(), Vec::new(), Vec::new());
        {
            let hosted = self.hosted.read().unwrap();
            for (i, id) in ids.iter().enumerate() {
                match hosted.get(id) {
                    None => node_idx.push(i),
                    Some(e)
                        if hub.as_ref().is_some_and(|h| h.holds(id))
                            && device_can_take(e, all[i].as_ref().unwrap()) =>
                    {
                        dev_idx.push(i)
                    }
                    Some(_) => here_idx.push(i),
                }
            }
        }
        let to_node: Vec<pb::ExpertWork> =
            node_idx.iter().map(|&i| all[i].take().unwrap()).collect();
        let here: Vec<pb::ExpertWork> = here_idx.iter().map(|&i| all[i].take().unwrap()).collect();
        let to_dev: Vec<(String, crate::devices::apb::Tensor)> = dev_idx
            .iter()
            .map(|&i| {
                let w = all[i].as_ref().unwrap();
                let t = w.tensor.clone().unwrap_or_default();
                let t = crate::devices::apb::Tensor {
                    data: t.data,
                    encoding: t.encoding,
                    shape: t.shape,
                };
                (w.expert_id.clone(), t)
            })
            .collect();
        let on_devices = async {
            match &hub {
                Some(h) if !to_dev.is_empty() => h.call(to_dev).await,
                _ => Vec::new(),
            }
        };
        let (answers, computed, from_devices) = tokio::join!(
            self.via_node(&req, to_node, call),
            self.compute(here),
            on_devices
        );
        let mut results = vec![pb::ExpertResult::default(); all.len()];
        for (i, r) in here_idx.into_iter().zip(computed?) {
            results[i] = r;
        }
        let ok = pb::DispatchStatus::Ok as i32;
        for (i, a) in node_idx.into_iter().zip(answers) {
            results[i] = match a {
                Some(r) => {
                    if r.status == ok && r.output.is_some() {
                        self.counters.served.fetch_add(1, Ordering::Relaxed);
                    } else if r.status == pb::DispatchStatus::NotHosted as i32 {
                        self.counters.not_hosted.fetch_add(1, Ordering::Relaxed);
                    }
                    r
                }
                None => {
                    self.counters.not_hosted.fetch_add(1, Ordering::Relaxed);
                    pb::ExpertResult {
                        expert_id: ids[i].clone(),
                        status: pb::DispatchStatus::NotHosted as i32,
                        ..Default::default()
                    }
                }
            };
        }
        let mut again = Vec::new();
        let mut from_devices = from_devices.into_iter();
        for i in dev_idx {
            match from_devices.next().flatten() {
                Some(t) => {
                    self.counters.served.fetch_add(1, Ordering::Relaxed);
                    all[i] = None;
                    results[i] = pb::ExpertResult {
                        expert_id: ids[i].clone(),
                        status: ok,
                        on_device: true,
                        output: Some(pb::Tensor {
                            data: t.data,
                            encoding: t.encoding,
                            shape: t.shape,
                        }),
                        ..Default::default()
                    };
                }
                None => again.push(i), // the device did not answer it OK in time: here
            }
        }
        if !again.is_empty() {
            let w = again.iter().map(|&i| all[i].take().unwrap()).collect();
            for (i, r) in again.into_iter().zip(self.compute(w).await?) {
                results[i] = r;
            }
        }
        let mut res = pb::ExpertBatchResult {
            items: results,
            compute_ms: t0.elapsed().as_secs_f32() * 1e3,
            queue_depth: self.pool.depth() as u32,
            frame: None,
        };
        if framed {
            frame_results(&mut res);
        }
        Ok(res)
    }

    /// The items hosted here, admitted to the pool together or not at all; NOT_HOSTED for the rest.
    async fn compute(&self, items: Vec<pb::ExpertWork>) -> Result<Vec<pb::ExpertResult>, Status> {
        let mut results: Vec<pb::ExpertResult> = Vec::with_capacity(items.len());
        let mut work = Vec::new(); // (index, expert, tensor, numel, rows)
        for (i, w) in items.into_iter().enumerate() {
            let mut r = pb::ExpertResult {
                expert_id: w.expert_id.clone(),
                ..Default::default()
            };
            let Some(e) = self.get(&w.expert_id) else {
                r.status = pb::DispatchStatus::NotHosted as i32;
                self.counters.not_hosted.fetch_add(1, Ordering::Relaxed);
                results.push(r);
                continue;
            };
            let t = w.tensor.unwrap_or_default();
            // Checked: a shape whose product overflows is refused, never wrapped. And the data
            // must be exactly what the shape needs in its encoding, checked here before anything
            // is admitted or allocated, so `numel` can never exceed what the message carried
            // (at least half a byte per value), whatever the shape claims.
            let numel = quant::numel(&t.shape).unwrap_or(0);
            // The last dimension must be this expert's width: a row of another model, twice as
            // wide, would pass as two rows and come back as wrong numbers.
            if numel == 0 || t.shape.last().map(|d| *d as usize) != Some(e.hidden) {
                return Err(Status::invalid_argument(format!(
                    "{}: tensor shape {:?} is not rows x {}",
                    w.expert_id, t.shape, e.hidden
                )));
            }
            if quant::encoded_len(t.encoding, numel) != Some(t.data.len()) {
                return Err(Status::invalid_argument(format!(
                    "{}: {} bytes do not hold shape {:?} in encoding {}",
                    w.expert_id,
                    t.data.len(),
                    t.shape,
                    t.encoding
                )));
            }
            let rows = numel / e.hidden;
            // ExpertResult.kernel: what computes it here (verify.py picks its tolerance by it)
            r.kernel = e.precision.kernel() as i32;
            results.push(r);
            work.push((i, e, t, numel, rows));
        }
        let total: usize = work.iter().fold(0usize, |n, w| n.saturating_add(w.4));
        let small = work.iter().all(|w| w.4 < crate::pool::SMALL_ROWS);
        if !work.is_empty() && !self.pool.admit(total, small) {
            for (i, ..) in work {
                results[i].status = pb::DispatchStatus::Overloaded as i32;
                self.counters.overloaded.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(results);
        }
        let mut pending = Vec::new();
        for (i, e, t, numel, rows) in work {
            let compute = self.compute.clone();
            let rx = self
                .pool
                .run(rows, small, move || -> Result<pb::Tensor, String> {
                    let x = quant::decode(&t.data, t.encoding, numel).map_err(|e| e.to_string())?;
                    let mut y = vec![0f32; numel];
                    compute.swiglu(&e, &x, rows, &mut y)?;
                    let data = quant::encode(&y, t.encoding).map_err(|e| e.to_string())?;
                    Ok(pb::Tensor {
                        data,
                        encoding: t.encoding,
                        shape: t.shape,
                    })
                });
            pending.push((i, rx));
        }
        for (i, rx) in pending {
            match rx.await {
                Ok(Ok(out)) => {
                    results[i].status = pb::DispatchStatus::Ok as i32;
                    results[i].output = Some(out);
                    self.counters.served.fetch_add(1, Ordering::Relaxed);
                }
                Ok(Err(msg)) => {
                    return Err(Status::invalid_argument(format!(
                        "{}: {msg}",
                        results[i].expert_id
                    )))
                }
                // the job panicked (caught on its thread, which goes on serving)
                Err(_) => {
                    return Err(Status::internal(format!(
                        "{}: the compute job failed",
                        results[i].expert_id
                    )))
                }
            }
        }
        Ok(results)
    }
}

/// The items' tensors of a frame, each `rows[i]` rows. The header comes from the wire: every
/// length is checked (no wrapping) against the data before anything is cut.
pub fn split_frame(frame: &pb::Tensor, rows: &[u32]) -> Result<Vec<pb::Tensor>, String> {
    let (enc, [total, hidden]) = (frame.encoding, frame.shape.as_slice()) else {
        return Err("frame shape is not rows x hidden".into());
    };
    if *hidden == 0 || rows.is_empty() || rows.contains(&0) {
        return Err("frame shape does not match its rows".into());
    }
    let sum = rows.iter().try_fold(0u32, |n, r| n.checked_add(*r));
    if sum != Some(*total) {
        return Err("frame shape does not match its rows".into());
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut at = 0usize;
    for r in rows {
        let size = (*r as usize)
            .checked_mul(*hidden as usize)
            .and_then(|numel| quant::encoded_len(enc, numel))
            .ok_or("frame shape overflows or has an unknown encoding")?;
        let end = at.checked_add(size).filter(|e| *e <= frame.data.len());
        let end = end.ok_or("frame data does not match its rows")?;
        out.push(pb::Tensor {
            data: frame.data[at..end].to_vec(),
            encoding: enc,
            shape: vec![*r, *hidden],
        });
        at = end;
    }
    if at != frame.data.len() {
        return Err("frame data does not match its rows".into());
    }
    Ok(out)
}

/// A framed batch into per-item tensors, in place (`quant.expand_frame` in Python).
pub fn expand_frame(batch: &mut pb::ExpertBatch) -> Result<(), String> {
    let Some(frame) = batch.frame.take() else {
        return Ok(());
    };
    if batch.items.iter().any(|w| w.tensor.is_some()) {
        return Err("a framed batch carries no other rows".into());
    }
    let rows: Vec<u32> = batch.items.iter().map(|w| w.frame_rows).collect();
    for (w, t) in batch.items.iter_mut().zip(split_frame(&frame, &rows)?) {
        w.tensor = Some(t);
        w.frame_rows = 0;
    }
    Ok(())
}

/// The OK items' outputs as one frame, in place (left per item if they cannot share one).
pub fn frame_results(res: &mut pb::ExpertBatchResult) {
    let ok = pb::DispatchStatus::Ok as i32;
    let outs: Vec<&pb::Tensor> = res
        .items
        .iter()
        .filter(|r| r.status == ok)
        .filter_map(|r| r.output.as_ref())
        .collect();
    let n_ok = res.items.iter().filter(|r| r.status == ok).count();
    let Some(first) = outs.first() else { return };
    if outs.len() != n_ok
        || outs.iter().any(|t| {
            t.shape.len() != 2
                || t.encoding != first.encoding
                || t.shape[1] != first.shape.get(1).copied().unwrap_or(0)
        })
    {
        return;
    }
    let Some(total) = outs.iter().try_fold(0u32, |n, t| n.checked_add(t.shape[0])) else {
        return;
    };
    let frame = pb::Tensor {
        data: outs.iter().flat_map(|t| t.data.iter().copied()).collect(),
        encoding: first.encoding,
        shape: vec![total, first.shape[1]],
    };
    for r in res.items.iter_mut().filter(|r| r.status == ok) {
        r.output = None;
    }
    res.frame = Some(frame);
}

/// A framed reply into per-item outputs, in place. `rows`: each item's rows, as sent.
pub fn unframe_results(res: &mut pb::ExpertBatchResult, rows: &[u32]) -> Result<(), String> {
    let Some(frame) = res.frame.take() else {
        return Ok(());
    };
    if rows.len() != res.items.len() {
        return Err("framed reply does not match the items sent".into());
    }
    let ok = pb::DispatchStatus::Ok as i32;
    let mut want = Vec::new();
    for (r, n) in res.items.iter().zip(rows) {
        if r.status == ok {
            if r.output.is_some() {
                return Err("framed reply also carries per-item outputs".into());
            }
            want.push(*n);
        }
    }
    let mut parts = split_frame(&frame, &want)?.into_iter();
    for r in res.items.iter_mut().filter(|r| r.status == ok) {
        r.output = parts.next();
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Listener {
    /// mesh-CA mutual TLS (the handshake proved the mesh key)
    Lan,
    /// plaintext: a node without a mesh key, on loopback (or with --insecure-lan), as Python allowed
    Plain,
    /// the node's federation identity; callers need a session token
    Federation,
}

#[derive(Clone)]
pub struct Service {
    pub engine: Arc<Engine>,
    pub listener: Listener,
}

fn short(s: &str) -> String {
    format!("'{}'", s.chars().take(40).collect::<String>())
}

impl Service {
    fn refused(&self, s: Status) -> Status {
        self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
        s
    }

    /// The listener's check for `method`: a mesh certificate on the LAN port; on the federation
    /// port a live session, and the owner's trust for any method outside SESSION_METHODS. A
    /// Control call without a session passes here; `control` then allows only the open ops.
    fn gate<T>(&self, req: &Request<T>, method: &str) -> Result<Option<Session>, Status> {
        match self.listener {
            Listener::Lan => {
                // the TLS acceptor requires a CA-signed client certificate; double-check one came
                if req.peer_certs().map(|c| c.is_empty()).unwrap_or(true) {
                    return Err(self.refused(Status::unauthenticated(
                        "this port needs a mesh certificate",
                    )));
                }
                Ok(None)
            }
            Listener::Plain => Ok(None),
            Listener::Federation => {
                let token = req
                    .metadata()
                    .get(SESSION_HEADER)
                    .and_then(|v| v.to_str().ok());
                match self.engine.session(token) {
                    Some(s) if s.trusted || SESSION_METHODS.contains(&method) => Ok(Some(s)),
                    Some(_) => Err(self.refused(Status::permission_denied(format!(
                        "federation: {method} is offered only to peers this node's owner marked \
                         trusted (brahma peer trust KEY)"
                    )))),
                    None if method == "Control" => Ok(None),
                    None => Err(self.refused(Status::permission_denied(
                        "federation: no session, say peer_hello first",
                    ))),
                }
            }
        }
    }

    /// Whether a call names a far peer for this node to forward it to (gateway.rs: LAN members
    /// only, and only the expert data plane). Such a call is forwarded, never answered here.
    fn via(&self, call: &Call, method: &str, op: Option<&str>) -> Result<bool, Status> {
        if self.listener == Listener::Federation || call.header(VIA_HEADER).is_none() {
            return Ok(false);
        }
        match (method, op) {
            ("DispatchExpertBatch" | "FetchExpert", _) => Ok(true),
            ("Control", Some(op)) if GATEWAY_OPS.contains(&op) => Ok(true),
            ("Control", op) => Err(self.refused(Status::permission_denied(format!(
                "gateway: Control op {} is not forwarded to far peers",
                short(op.unwrap_or(""))
            )))),
            _ => Err(self.refused(Status::permission_denied(format!(
                "gateway: {method} is not forwarded to far peers"
            )))),
        }
    }

    fn bridge(&self) -> Result<Bridge, Status> {
        self.engine.bridge().ok_or_else(bridge_down)
    }

    fn hexastore(&self) -> Result<Arc<crate::hexastore::Hexastore>, Status> {
        self.engine
            .hexastore()
            .ok_or_else(|| Status::unavailable("this node's hexastore is not open yet"))
    }

    /// `msg` to the node's own handler over the bridge, as `call` made it.
    fn to_node<T>(&self, b: &Bridge, call: &Call, msg: T) -> Request<T> {
        self.engine.counters.bridged.fetch_add(1, Ordering::Relaxed);
        self.engine.bridged(b, call, msg)
    }
}

/// The reply of a bridged call, without the node's response headers.
fn reply<T>(r: Result<Response<T>, Status>) -> Result<Response<T>, Status> {
    r.map(|r| Response::new(r.into_inner()))
}

/// Row pieces of one tensor (same encoding and row shape, cut at whole encoding groups) as one
/// Tensor, without decoding: FP32/FP16 data joins as is; grouped encodings keep every piece's
/// scales first, then every piece's values, as `quant::encode` lays out the uncut tensor
/// (`quant.concat_rows` in Python).
pub fn concat_rows(parts: &[pb::Tensor]) -> Result<pb::Tensor, String> {
    let first = parts.first().ok_or("no row pieces")?;
    if parts.len() == 1 {
        return Ok(first.clone());
    }
    if first.shape.is_empty() {
        return Err("row piece without a shape".into());
    }
    let (enc, tail) = (first.encoding, &first.shape[1..]);
    let (mut scales, mut bodies, mut rows) = (Vec::new(), Vec::new(), 0u32);
    for (i, t) in parts.iter().enumerate() {
        if t.encoding != enc || t.shape.is_empty() || &t.shape[1..] != tail {
            return Err("row pieces differ in encoding or row shape".into());
        }
        // checked, as in Engine::dispatch: shapes and lengths come from the wire
        let numel = quant::numel(&t.shape).ok_or("row piece shape overflows")?;
        rows = rows
            .checked_add(t.shape[0])
            .ok_or("row pieces hold too many rows")?;
        let want = quant::encoded_len(enc, numel);
        match enc {
            quant::FP32 | quant::FP16 => {
                if want != Some(t.data.len()) {
                    return Err("row piece data does not match its shape".into());
                }
                bodies.extend_from_slice(&t.data);
            }
            quant::INT8 | quant::INT4 | quant::INT4H | quant::FP8 => {
                if i + 1 < parts.len() && numel % quant::GROUP != 0 {
                    return Err("row piece is not cut at a whole encoding group".into());
                }
                let groups = numel.div_ceil(quant::GROUP);
                if want != Some(t.data.len()) {
                    return Err("row piece data does not match its shape".into());
                }
                scales.extend_from_slice(&t.data[..2 * groups]);
                bodies.extend_from_slice(&t.data[2 * groups..]);
            }
            e => return Err(format!("unknown encoding {e}")),
        }
    }
    scales.extend_from_slice(&bodies);
    let mut shape = vec![rows];
    shape.extend_from_slice(tail);
    Ok(pb::Tensor {
        data: scales,
        encoding: enc,
        shape,
    })
}

type ChunkStream = Pin<Box<dyn Stream<Item = Result<pb::ExpertChunk, Status>> + Send>>;

#[tonic::async_trait]
impl ClusterMeshService for Service {
    async fn dispatch_expert_batch(
        &self,
        req: Request<pb::ExpertBatch>,
    ) -> Result<Response<pb::ExpertBatchResult>, Status> {
        self.gate(&req, "DispatchExpertBatch")?;
        let call = Call::of(self.listener, &req);
        let lease = req.extensions().get::<Lease>().cloned();
        let batch = req.into_inner();
        if let Some(l) = &lease {
            l.keep(prost::Message::encoded_len(&batch)); // held until the reply is sent
        }
        if self.via(&call, "DispatchExpertBatch", None)? {
            return self
                .engine
                .gateway
                .dispatch(&self.engine.membership, &call, batch)
                .await;
        }
        Ok(Response::new(self.engine.dispatch(batch, &call).await?))
    }

    type FetchExpertStream = ChunkStream;

    async fn fetch_expert(
        &self,
        req: Request<pb::ExpertRef>,
    ) -> Result<Response<ChunkStream>, Status> {
        self.gate(&req, "FetchExpert")?;
        let call = Call::of(self.listener, &req);
        let id = req.into_inner().expert_id;
        crate::store::check_expert_id(&id).map_err(|e| Status::invalid_argument(e.to_string()))?;
        // another model's expert, or one not hosted here: the node's (it holds files beyond
        // what it hosts, and refuses another model's request)
        let own_model = match call.header(MODEL_HEADER) {
            None => true,
            Some(m) => self.engine.model.read().unwrap().as_deref() == Some(m),
        };
        if self.via(&call, "FetchExpert", None)? {
            let r = pb::ExpertRef { expert_id: id };
            let m = &self.engine.membership;
            return self.engine.gateway.fetch(m, &call, r).await;
        }
        let Some(e) = self.engine.get(&id).filter(|_| own_model) else {
            let b = self.bridge()?;
            let r = b
                .client()
                .fetch_expert(self.to_node(&b, &call, pb::ExpertRef { expert_id: id }))
                .await?;
            return Ok(Response::new(Box::pin(r.into_inner()) as ChunkStream));
        };
        self.engine.counters.fetches.fetch_add(1, Ordering::Relaxed);
        // At most FETCHES files are streamed at once, each read a chunk at a time as the caller
        // takes them (never the whole file in memory): the canonical file bytes, read again
        // from disk (the hosted copy may be widened to FP32).
        let slot =
            tokio::time::timeout(FETCH_WAIT, self.engine.fetch_slots.clone().acquire_owned())
                .await
                .map_err(|_| Status::resource_exhausted("FetchExpert: busy; try again shortly"))?
                .map_err(|e| Status::internal(e.to_string()))?;
        let file = tokio::fs::File::open(&e.path)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let len = file
            .metadata()
            .await
            .map_err(|e| Status::internal(e.to_string()))?
            .len();
        if len != e.file_len {
            return Err(Status::unavailable(format!("{id}: file changed on disk")));
        }
        struct Fetch {
            file: tokio::fs::File,
            left: u64,
            digest: String,
            done: bool,
            _slot: tokio::sync::OwnedSemaphorePermit,
        }
        // of the copy being sent: the file may be replaced between here and the last chunk
        let same = file
            .try_clone()
            .await
            .map_err(|e| Status::internal(e.to_string()))?
            .into_std()
            .await;
        let digest =
            (self.engine.hosting.digest_of_open(&e.path, same).await).map_err(Status::internal)?;
        let st = Fetch {
            file,
            left: len,
            digest,
            done: false,
            _slot: slot,
        };
        let chunks = futures::stream::unfold(st, |mut st| async move {
            if st.done {
                return None;
            }
            let n = st.left.min(CHUNK as u64) as usize;
            let mut data = vec![0u8; n];
            if let Err(err) = tokio::io::AsyncReadExt::read_exact(&mut st.file, &mut data).await {
                st.done = true;
                return Some((
                    Err(Status::unavailable(format!("file changed on disk: {err}"))),
                    st,
                ));
            }
            st.left -= n as u64;
            let last = st.left == 0;
            st.done = last;
            let chunk = pb::ExpertChunk {
                data,
                checksum: if last {
                    st.digest.clone()
                } else {
                    String::new()
                },
                last,
            };
            Some((Ok(chunk), st))
        });
        Ok(Response::new(Box::pin(chunks.boxed())))
    }

    async fn control(
        &self,
        req: Request<pb::ControlRequest>,
    ) -> Result<Response<pb::ControlResponse>, Status> {
        let session = self.gate(&req, "Control")?;
        let call = Call::of(self.listener, &req);
        let msg = req.into_inner();
        if self.listener == Listener::Federation
            && session.is_none()
            && !self.engine.open_ops.read().unwrap().contains(&msg.op)
        {
            return Err(self.refused(Status::permission_denied(
                "federation: no session, say peer_hello first",
            )));
        }
        if crate::membership::own_op(&msg.op) {
            return Err(self.refused(Status::permission_denied(format!(
                "Control op {} is the node's own",
                msg.op
            ))));
        }
        let via = self.via(&call, "Control", Some(&msg.op))?;
        if !via {
            let peer = call.peer.map(|a| a.ip());
            let s = &self.engine.seeding;
            if let Some(r) = s.control(self.listener, &msg.op, &msg.json, peer).await {
                return Ok(Response::new(r));
            }
        }
        if !via {
            let key = session.as_ref().map(|s| s.key.clone());
            let peer = call.peer.map(|a| a.ip());
            let m = &self.engine.membership;
            if let Some(r) = m.open_op(&msg.op, &msg.json, peer, key).await {
                return Ok(Response::new(match r {
                    Ok(v) => pb::ControlResponse {
                        ok: true,
                        json: v.to_string(),
                        error: String::new(),
                    },
                    Err(e) => {
                        self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
                        pb::ControlResponse {
                            ok: false,
                            json: String::new(),
                            error: e,
                        }
                    }
                }));
            }
        }
        if msg.op == "view" && !via && self.listener != Listener::Federation {
            // the membership view a follower fetches when the leader's beacon names a new digest
            if let Some(v) = self.engine.membership.view() {
                return Ok(Response::new(pb::ControlResponse {
                    ok: true,
                    json: v.to_string(),
                    error: String::new(),
                }));
            }
        }
        if !via && crate::coordinator::OPS.contains(&msg.op.as_str()) {
            if let Some(c) = self.engine.coordinator() {
                let r = coordinator_answer(&c, session.as_ref(), &msg);
                if !r.ok {
                    self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(Response::new(r));
            }
        }
        if !via && self.listener != Listener::Federation {
            if let Some(r) = crate::mybrahma::lan_op(&msg.op, &msg.json) {
                return Ok(Response::new(match r {
                    Ok(v) => pb::ControlResponse {
                        ok: true,
                        json: v.to_string(),
                        error: String::new(),
                    },
                    Err(e) => pb::ControlResponse {
                        ok: false,
                        json: String::new(),
                        error: e,
                    },
                }));
            }
        }
        if !via
            && crate::chatplace::OPS.contains(&msg.op.as_str())
            && self.engine.chats.service().is_some()
        {
            // only a front that runs chats answers them (a node without --chats bridges them)
            // LAN-only: a federated peer never places a chat here nor reads one
            if self.listener == Listener::Federation {
                return Err(self.refused(Status::permission_denied(format!(
                    "federation: {} is offered to this node's own LAN only",
                    msg.op
                ))));
            }
            let r = crate::chatplace::serve(&self.engine, &msg.op, &msg.json, false).await;
            return Ok(Response::new(match r {
                Ok(v) => pb::ControlResponse {
                    ok: true,
                    json: v.to_string(),
                    error: String::new(),
                },
                Err(e) => pb::ControlResponse {
                    ok: false,
                    json: String::new(),
                    error: e,
                },
            }));
        }
        if !via && crate::senses::speech::OPS.contains(&msg.op.as_str()) {
            // what a person says and what Brahma answers never leave the LAN, trusted peer or not
            if self.listener == Listener::Federation {
                return Err(self.refused(Status::permission_denied(
                    "federation: speech services are private: they answer this LAN mesh only, \
                     never federated peers (docs/voice.md)",
                )));
            }
            let r = crate::senses::speech::serve(&self.engine, &msg.op, &msg.json).await;
            return Ok(Response::new(json_reply(r)));
        }
        if !via && crate::generate::OPS.contains(&msg.op.as_str()) {
            if let Some(s) = self.engine.generate() {
                // a LAN mesh member is trusted, a federated peer when its owner is
                let trusted = self.listener != Listener::Federation
                    || session.as_ref().is_some_and(|s| s.trusted);
                let r = crate::generate::serve(&s, &msg.op, &msg.json, trusted).await;
                if r.is_err() {
                    self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(Response::new(json_reply(r)));
            }
        }
        if !via && msg.op == crate::senses::eyes_mesh::OP {
            if self.listener == Listener::Federation {
                return Err(self.refused(Status::permission_denied(
                    "federation: camera services are never served to federated (internet) peers \
                     (docs/vision.md)",
                )));
            }
            let from = call.peer.map(|a| a.ip());
            let r = crate::senses::eyes_mesh::serve(&self.engine, &msg.json, from).await;
            return Ok(Response::new(json_reply(r)));
        }
        if !via && crate::hexastore::PEER_OPS.contains(&msg.op.as_str()) {
            // the graph store spans the ring, federated members included, but only a peer the
            // owner trusts may change this node's rows, and none reads or writes the mesh's store
            // through it
            if self.listener == Listener::Federation
                && !(msg.op == "delete_rows" && session.as_ref().is_some_and(|s| s.trusted))
            {
                return Err(self.refused(Status::permission_denied(format!(
                    "federation: {} is accepted only from peers this node's owner marked \
                     trusted",
                    msg.op
                ))));
            }
            let h = self.hexastore()?;
            let p: serde_json::Value = if msg.json.is_empty() {
                serde_json::json!({})
            } else {
                serde_json::from_str(&msg.json)
                    .map_err(|e| Status::invalid_argument(e.to_string()))?
            };
            let r = crate::hexastore::op_on(&h, &msg.op, &p).await;
            return Ok(Response::new(match r {
                Ok(v) => pb::ControlResponse {
                    ok: true,
                    json: v.to_string(),
                    error: String::new(),
                },
                Err(e) => pb::ControlResponse {
                    ok: false,
                    json: String::new(),
                    error: e,
                },
            }));
        }
        if !via && crate::hosting::OPS.contains(&msg.op.as_str()) {
            let fed = (self.listener == Listener::Federation)
                .then(|| session.as_ref().map(|s| s.node_id));
            let r = crate::hosting::serve(&self.engine, &msg.op, &msg.json, fed).await;
            return Ok(Response::new(match r {
                Ok(v) => pb::ControlResponse {
                    ok: true,
                    json: v.to_string(),
                    error: String::new(),
                },
                Err(e) => {
                    self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
                    pb::ControlResponse {
                        ok: false,
                        json: String::new(),
                        error: e,
                    }
                }
            }));
        }
        if msg.op == "telemetry" && !via && self.listener == Listener::Federation {
            let r = crate::telemetry::answer(&self.engine, session.as_ref());
            return Ok(Response::new(json_reply(r)));
        }
        if msg.op == "node_report" && !via {
            let r = node_report(self.engine.coordinator().as_deref(), session.as_ref(), &msg);
            if r.is_err() {
                self.engine.counters.refused.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Response::new(json_reply(r)));
        }
        if msg.op == "expertd_status" && !via {
            return Ok(Response::new(pb::ControlResponse {
                ok: true,
                json: crate::control::status(&self.engine).to_string(),
                error: String::new(),
            }));
        }
        if via {
            return self
                .engine
                .gateway
                .control(&self.engine.membership, &call, msg)
                .await;
        }
        let e = &self.engine;
        if let Some(r) = crate::receipts::serve_op(e, self.listener, session.is_some(), &msg).await
        {
            return Ok(Response::new(r));
        }
        let b = self.bridge()?;
        reply(b.client().control(self.to_node(&b, &call, msg)).await)
    }

    async fn insert_triples(
        &self,
        req: Request<pb::TripleBatch>,
    ) -> Result<Response<pb::Ack>, Status> {
        self.gate(&req, "InsertTriples")?;
        let call = Call::of(self.listener, &req);
        self.via(&call, "InsertTriples", None)?;
        let h = self.hexastore()?;
        let b = req.into_inner();
        let rows: Vec<(String, String, String)> =
            b.rows.into_iter().map(|t| (t.a, t.b, t.c)).collect();
        let n = tokio::task::spawn_blocking(move || h.local.insert(&b.perm, &rows))
            .await
            .map_err(|e| Status::internal(e.to_string()))?
            .map_err(Status::invalid_argument)?;
        Ok(Response::new(pb::Ack {
            ok: true,
            count: n as u32,
            error: String::new(),
        }))
    }
    async fn scan_index(
        &self,
        req: Request<pb::ScanRequest>,
    ) -> Result<Response<pb::TripleBatch>, Status> {
        self.gate(&req, "ScanIndex")?;
        let call = Call::of(self.listener, &req);
        self.via(&call, "ScanIndex", None)?;
        let h = self.hexastore()?;
        let r = req.into_inner();
        let perm = r.perm.clone();
        let rows = tokio::task::spawn_blocking(move || {
            let second = Some(r.second.as_str()).filter(|s| !s.is_empty());
            h.local.scan(&r.perm, &r.lead, second, r.limit as usize)
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(Status::invalid_argument)?;
        Ok(Response::new(pb::TripleBatch {
            perm,
            rows: rows
                .into_iter()
                .map(|(a, b, c)| pb::Triple { a, b, c })
                .collect(),
        }))
    }
    async fn vertex_block(
        &self,
        req: Request<pb::VertexBlockRequest>,
    ) -> Result<Response<pb::VertexBlockResult>, Status> {
        self.gate(&req, "VertexBlock")?;
        let call = Call::of(self.listener, &req);
        self.via(&call, "VertexBlock", None)?;
        let b = self.bridge()?;
        let r = self.to_node(&b, &call, req.into_inner());
        reply(b.client().vertex_block(r).await)
    }
}
fn json_reply(r: Result<serde_json::Value, String>) -> pb::ControlResponse {
    match r {
        Ok(v) => pb::ControlResponse {
            ok: true,
            json: v.to_string(),
            error: String::new(),
        },
        Err(e) => pb::ControlResponse {
            ok: false,
            json: String::new(),
            error: e,
        },
    }
}

/// A member's `node_report` `{node_id, telemetry}` on a coordinator: cleaned (telemetry.rs) and
/// kept for plasticity and the pages. A federated session must be a member, and reports only
/// its own node id.
pub fn node_report(
    c: Option<&crate::coordinator::Coordinator>,
    session: Option<&Session>,
    msg: &pb::ControlRequest,
) -> Result<serde_json::Value, String> {
    let c = c.ok_or("node_report: the coordinator does not run on this node")?;
    if session.is_some() && msg.json.len() > crate::coordinator::SESSION_MAX_BYTES {
        return Err("PermissionError: node_report: request too large".into());
    }
    let p: serde_json::Value =
        serde_json::from_str(&msg.json).map_err(|e| format!("ValueError: {e}"))?;
    let nid = p
        .get("node_id")
        .and_then(serde_json::Value::as_i64)
        .ok_or("ValueError: node_report: no node_id")?;
    if let Some(s) = session {
        let caller = i64::from(s.node_id);
        if !c.is_member(caller) {
            return Err("PermissionError: node_report: not a member of this mesh".into());
        }
        if nid != caller {
            return Err(
                "PermissionError: node_report is accepted only for the caller's own node id".into(),
            );
        }
    }
    let t = p.get("telemetry").unwrap_or(&serde_json::Value::Null);
    c.report(nid, crate::telemetry::clean(t));
    Ok(serde_json::json!({"ok": true}))
}

/// A host's `renew`, `route_get` or `routes_all` on a coordinator, answered here. A federated
/// session must be a member, and renews only its own node id.
fn coordinator_answer(
    c: &crate::coordinator::Coordinator,
    session: Option<&Session>,
    msg: &pb::ControlRequest,
) -> pb::ControlResponse {
    let refuse = |e: String| pb::ControlResponse {
        ok: false,
        json: String::new(),
        error: e,
    };
    if session.is_some() && msg.json.len() > crate::coordinator::SESSION_MAX_BYTES {
        return refuse(format!("PermissionError: {}: request too large", msg.op));
    }
    let p: serde_json::Value = if msg.json.is_empty() {
        serde_json::json!({})
    } else {
        match serde_json::from_str(&msg.json) {
            Ok(v) => v,
            Err(e) => return refuse(format!("ValueError: {e}")),
        }
    };
    if let Some(s) = session {
        let caller = i64::from(s.node_id);
        if !c.is_member(caller) {
            return refuse(format!(
                "PermissionError: {}: not a member of this mesh",
                msg.op
            ));
        }
        if msg.op == "renew" && p.get("node_id").and_then(serde_json::Value::as_i64) != Some(caller)
        {
            return refuse(
                "PermissionError: renew is accepted only for the caller's own node id".into(),
            );
        }
    }
    match c.serve(&msg.op, &p) {
        Ok(v) => pb::ControlResponse {
            ok: true,
            json: v.to_string(),
            error: String::new(),
        },
        Err(e) => refuse(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_pieces_join_to_the_uncut_encoding() {
        let dim = 96; // 2 rows hold whole groups of 64
        let x: Vec<f32> = (0..7 * dim)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        let t = |a: usize, b: usize, enc: i32| pb::Tensor {
            data: quant::encode(&x[a * dim..b * dim], enc).unwrap(),
            encoding: enc,
            shape: vec![(b - a) as u32, dim as u32],
        };
        for enc in [
            quant::FP32,
            quant::FP16,
            quant::INT8,
            quant::INT4,
            quant::INT4H,
        ] {
            let joined = concat_rows(&[t(0, 2, enc), t(2, 6, enc), t(6, 7, enc)]).unwrap();
            assert_eq!(joined, t(0, 7, enc), "encoding {enc}");
        }
        // a grouped piece that does not end on a whole group is refused
        let bad = concat_rows(&[t(0, 1, quant::INT8), t(1, 2, quant::INT8)]);
        assert!(bad.is_err());
        assert!(concat_rows(&[t(0, 2, quant::FP16), t(2, 4, quant::INT8)]).is_err());
    }
}
