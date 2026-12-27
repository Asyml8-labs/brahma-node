// SPDX-License-Identifier: AGPL-3.0-only
//! The token node's side of the data plane: one layer's expert work, fanned out to every host
//! that serves part of it, concurrently, then gathered.
//!
//! Semantics follow `brahma/hedging.py` and `HFEngine.executor`:
//! * each host gets one `DispatchExpertBatch` with all of its items;
//! * a host still running past its hedge deadline (the Python Hedger's learned reply time, passed
//!   in per call) has its unanswered items re-sent to their alternate copies, grouped by host,
//!   within a hedge budget;
//! * the first OK answer per item wins; once every item has one, the other calls are dropped
//!   (cancelled on the wire);
//! * every call is bounded by the layer deadline (20 s in Python).
//!
//! Channels: LAN hosts get mesh-CA mutual TLS. Federated hosts are reached only with
//! a pinned certificate and their session token, as `PeerPool` does. QUIC is used for a host
//! that advertised it, falling back to HTTP/2 for the rest of the process's life with that host
//! after a failed connect (UDP blocked).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::{FuturesUnordered, StreamExt};
use hyper_util::rt::TokioIo;
use rustls_pki_types::{CertificateDer, ServerName};
use tokio::net::TcpStream;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint, Uri};

use crate::meshca::{Material, TLS_NAME};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::quant;
use crate::tls;

pub const SESSION_HEADER: &str = "brahma-session";
/// A LAN call meant for a far peer, which the leader forwards (gateway.rs, rpc.VIA_HEADER).
pub const VIA_HEADER: &str = "brahma-via";
pub const STATUS_RPC_ERROR: i32 = -1;
pub const STATUS_NO_ANSWER: i32 = -2;

/// (address, pinned certificate DER for a federated peer)
type ChannelKey = (String, Option<Vec<u8>>);

fn channel_key(addr: &str, trust: &Trust) -> ChannelKey {
    let pin = match trust {
        Trust::Pinned { cert, .. } => Some(cert.to_vec()),
        Trust::Lan => None,
    };
    (addr.to_string(), pin)
}

#[derive(Clone, Debug)]
pub enum Trust {
    /// LAN member: mesh-CA mTLS (plaintext only to loopback without a mesh key)
    Lan,
    /// federated peer: exactly this certificate, and this session token on every call
    Pinned {
        cert: CertificateDer<'static>,
        session: Option<String>,
    },
}

#[derive(Clone, Debug)]
pub struct Host {
    pub id: u32,
    pub addr: String,
    pub trust: Trust,
    /// QUIC address when the host advertised the capability
    pub quic: Option<String>,
    /// wire encoding for rows to this host (quant.FP32 / FP16 / INT8 / INT4)
    pub encoding: i32,
    /// hedge after this many ms (None until the host's reply time is known)
    pub hedge_ms: Option<f64>,
    /// most FP32 row bytes one message to this host may carry (HFEngine._link_bytes); a bigger
    /// share goes as several messages, one after another, items cut at whole encoding groups
    pub max_bytes: usize,
    /// a far peer reached through this LAN address's node, its leader (gateway.rs): its node id
    pub via: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub expert: String,
    /// first row and row count in the layer buffer
    pub row: usize,
    pub rows: usize,
    pub version: u64,
    pub host: u32,
    /// other copies, best first (hedges go to the first one that is not the late host)
    pub alternates: Vec<u32>,
    /// keep the answering reply's tensor (`ItemResult::reply`): the token node spot-checks it
    pub keep: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ItemResult {
    pub status: i32,
    pub host: u32,
    pub on_device: bool,
    pub hedged: bool,
    /// ExpertResult.kernel of the answer: what computed it (verify.py picks its tolerance by it)
    pub kernel: i32,
    /// the answer's wire tensor as it came, for an item with `keep`
    pub reply: Option<pb::Tensor>,
}

#[derive(Clone, Debug)]
pub struct CallRecord {
    pub host: u32,
    pub ms: f64,
    pub hedge: bool,
    pub items: usize,
    pub ok: usize,
    pub error: Option<String>,
    pub quic: bool,
    pub bytes: usize,
    /// the call's items (indices into the request's items), and those it answered OK, a copy
    /// another call answered first included: work receipts count what each host computed
    pub idx: Vec<usize>,
    pub ok_idx: Vec<usize>,
}

pub struct LayerOutcome {
    /// [rows, H] FP32, filled for every OK item
    pub out: Vec<f32>,
    pub items: Vec<ItemResult>,
    pub calls: Vec<CallRecord>,
    /// `stop_after` ended the layer with items unanswered
    pub cut: bool,
}

pub struct LayerRequest<'a> {
    pub layer: u32,
    pub source_shard: u32,
    pub source_board: u32,
    pub hidden: usize,
    pub rows: &'a [f32],
    pub items: Vec<Item>,
    pub hosts: HashMap<u32, Host>,
    pub max_hedges: usize,
    pub deadline: Duration,
    /// --prefill-straggler: with two or more hosts, stop waiting at this many times the median
    /// host's reply time once half of them replied (hedging.Hedger.run_layer's `cap`); 0: off
    pub stop_after: f64,
}

#[derive(Default)]
pub struct ClientStats {
    pub layers: u64,
    pub calls: u64,
    pub hedges: u64,
    pub hedge_wins: u64,
    pub cancelled: u64,
    pub quic_calls: u64,
    pub quic_fallbacks: u64,
    pub errors: u64,
}

pub struct DataPlane {
    material: Option<Material>,
    channels: Mutex<HashMap<ChannelKey, Channel>>,
    quic: crate::quic::Client,
    quic_broken: Mutex<HashSet<String>>,
    pub use_quic: bool,
    /// --expert-frames: several items' rows to a host as one ExpertBatch.frame.
    pub send_frames: bool,
    pub stats: Mutex<ClientStats>,
}

/// (item index, first row within the item, rows)
type Piece = (usize, usize, usize);
/// A host's share: its messages, the pieces they carry when the share was cut, encoded bytes.
type Share = (Vec<pb::ExpertBatch>, Option<Vec<Vec<Piece>>>, usize);

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The replies to a share sent as several messages, as one reply in `idx` order: an item's pieces
/// joined (`concat_rows`), OK only when every piece is.
fn join_parts(
    idx: &[usize],
    parts: &[Vec<Piece>],
    replies: Vec<pb::ExpertBatchResult>,
) -> Result<pb::ExpertBatchResult, String> {
    let ok = pb::DispatchStatus::Ok as i32;
    let mut got: HashMap<usize, (Vec<pb::Tensor>, pb::ExpertResult)> = HashMap::new();
    let mut compute_ms = 0f32;
    let mut queue_depth = 0u32;
    for (part, r) in parts.iter().zip(replies) {
        if r.items.len() != part.len() {
            return Err("a reply does not match the items sent".into());
        }
        compute_ms += r.compute_ms;
        queue_depth = queue_depth.max(r.queue_depth);
        for (&(i, _, _), ri) in part.iter().zip(r.items) {
            let e = got.entry(i).or_insert_with(|| {
                (
                    Vec::new(),
                    pb::ExpertResult {
                        expert_id: ri.expert_id.clone(),
                        status: ok,
                        kernel: ri.kernel,
                        ..Default::default()
                    },
                )
            });
            e.1.on_device |= ri.on_device;
            if ri.status != ok {
                e.1.status = ri.status;
            } else if e.1.status == ok {
                e.0.push(ri.output.unwrap_or_default());
            }
        }
    }
    let mut items = Vec::with_capacity(idx.len());
    for i in idx {
        let (pieces, mut r) = got.remove(i).ok_or("an item got no reply")?;
        if r.status == ok {
            r.output = Some(crate::server::concat_rows(&pieces)?);
        }
        items.push(r);
    }
    Ok(pb::ExpertBatchResult {
        items,
        compute_ms,
        queue_depth,
        frame: None,
    })
}

fn io_err<E: std::fmt::Display>(e: E) -> std::io::Error {
    std::io::Error::other(e.to_string())
}

/// A lazily connected HTTP/2 channel to `addr`, over TLS with `cfg` (plaintext without one).
fn build_channel(
    addr: &str,
    cfg: Option<Arc<rustls::ClientConfig>>,
) -> Result<Channel, std::io::Error> {
    let target = addr.to_string();
    let ep = Endpoint::from_shared(format!("http://{addr}"))
        .map_err(io_err)?
        .tcp_nodelay(true)
        .http2_keep_alive_interval(Duration::from_secs(10))
        .keep_alive_while_idle(true)
        .connect_timeout(Duration::from_secs(5))
        .http2_adaptive_window(true);
    let ch = ep.connect_with_connector_lazy(tower::service_fn(move |_uri: Uri| {
        let (target, cfg) = (target.clone(), cfg.clone());
        async move {
            let tcp = TcpStream::connect(&target).await?;
            tcp.set_nodelay(true)?;
            match cfg {
                None => Ok::<_, std::io::Error>(TokioIo::new(Box::new(tcp) as Box<dyn Io>)),
                Some(cfg) => {
                    let name = ServerName::try_from(TLS_NAME).map_err(io_err)?;
                    let s = tokio_rustls::TlsConnector::from(cfg)
                        .connect(name, tcp)
                        .await?;
                    Ok(TokioIo::new(Box::new(s) as Box<dyn Io>))
                }
            }
        }
    }));
    Ok(ch)
}

/// A channel to a peer pinned to exactly `cert`, not kept by any DataPlane: the public pool
/// keeps its own few (publicnet.rs) and closes the least recently used.
pub fn pinned_channel(
    addr: &str,
    cert: CertificateDer<'static>,
) -> Result<Channel, std::io::Error> {
    let cfg = Arc::new(tls::pinned_client(cert, tls::ALPN_H2).map_err(io_err)?);
    build_channel(addr, Some(cfg))
}

impl DataPlane {
    pub fn new(
        mesh_key: Option<&str>,
    ) -> Result<DataPlane, Box<dyn std::error::Error + Send + Sync>> {
        let material = match mesh_key {
            Some(k) if !k.is_empty() => Some(crate::meshca::material(k)?),
            _ => None,
        };
        let quic = crate::quic::Client::new(material.as_ref())?;
        Ok(DataPlane {
            material,
            channels: Mutex::new(HashMap::new()),
            quic,
            quic_broken: Mutex::new(HashSet::new()),
            use_quic: true,
            send_frames: false,
            stats: Mutex::new(ClientStats::default()),
        })
    }

    pub fn fingerprint(&self) -> Option<&str> {
        self.material.as_ref().map(|m| m.fingerprint.as_str())
    }

    fn connector_config(
        &self,
        trust: &Trust,
    ) -> Result<Option<Arc<rustls::ClientConfig>>, std::io::Error> {
        Ok(match trust {
            Trust::Lan => match &self.material {
                Some(m) => Some(Arc::new(tls::lan_client(m, tls::ALPN_H2).map_err(io_err)?)),
                None => None,
            },
            Trust::Pinned { cert, .. } => Some(Arc::new(
                tls::pinned_client(cert.clone(), tls::ALPN_H2).map_err(io_err)?,
            )),
        })
    }

    /// One HTTP/2 channel per (address, pin); gRPC multiplexes the layer's calls over it.
    pub fn channel(&self, addr: &str, trust: &Trust) -> Result<Channel, std::io::Error> {
        let key = channel_key(addr, trust);
        if let Some(c) = self.channels.lock().unwrap().get(&key) {
            return Ok(c.clone());
        }
        let cfg = self.connector_config(trust)?;
        if cfg.is_none() {
            let host = addr
                .rsplit_once(':')
                .map(|(h, _)| h.trim_matches(|c| c == '[' || c == ']'))
                .unwrap_or(addr);
            let loopback = host == "localhost"
                || host
                    .parse::<std::net::IpAddr>()
                    .map(|i| i.is_loopback())
                    .unwrap_or(false);
            if !loopback {
                return Err(io_err(format!(
                    "{addr}: no mesh key, and plaintext is for loopback only"
                )));
            }
        }
        let ch = build_channel(addr, cfg)?;
        self.channels.lock().unwrap().insert(key, ch.clone());
        Ok(ch)
    }

    /// Drop the channel to `addr` under `trust`.
    pub fn forget(&self, addr: &str, trust: &Trust) {
        self.channels
            .lock()
            .unwrap()
            .remove(&channel_key(addr, trust));
    }

    fn request(&self, host: &Host, batch: pb::ExpertBatch) -> tonic::Request<pb::ExpertBatch> {
        let mut req = tonic::Request::new(batch);
        if let Some(v) = host.via {
            if let Ok(v) = MetadataValue::try_from(v.to_string()) {
                req.metadata_mut().insert(VIA_HEADER, v);
            }
        }
        match &host.trust {
            Trust::Lan => {}
            Trust::Pinned {
                session: Some(s), ..
            } => {
                if let Ok(v) = MetadataValue::try_from(s.as_str()) {
                    req.metadata_mut().insert(SESSION_HEADER, v);
                }
            }
            Trust::Pinned { session: None, .. } => {}
        }
        req
    }

    /// One batch to one host, over QUIC when both sides have it, else HTTP/2.
    pub async fn call(
        &self,
        host: &Host,
        batch: pb::ExpertBatch,
        deadline: Duration,
    ) -> (Result<pb::ExpertBatchResult, String>, bool) {
        if let (true, Some(q), Trust::Lan, Some(m), None) = (
            self.use_quic,
            &host.quic,
            &host.trust,
            &self.material,
            host.via,
        ) {
            let _ = m;
            let broken = self.quic_broken.lock().unwrap().contains(q);
            if !broken {
                match tokio::time::timeout(deadline, self.quic.dispatch(q, &batch)).await {
                    Ok(Ok(r)) => return (Ok(r), true),
                    Ok(Err(crate::quic::QuicError::Connect(e))) => {
                        // UDP blocked or no listener: HTTP/2 from now on for this host
                        log::info!("QUIC to {q} failed ({e}); using HTTP/2");
                        self.quic_broken.lock().unwrap().insert(q.clone());
                        self.stats.lock().unwrap().quic_fallbacks += 1;
                    }
                    Ok(Err(e)) => return (Err(e.to_string()), true),
                    Err(_) => return (Err("deadline exceeded".into()), true),
                }
            }
        }
        let ch = match self.channel(&host.addr, &host.trust) {
            Ok(c) => c,
            Err(e) => return (Err(e.to_string()), false),
        };
        let mut client = ClusterMeshServiceClient::new(ch)
            .max_decoding_message_size(crate::expertd::MAX_MESSAGE)
            .max_encoding_message_size(crate::expertd::MAX_MESSAGE);
        let mut req = self.request(host, batch);
        req.set_timeout(deadline);
        match client.dispatch_expert_batch(req).await {
            Ok(r) => (Ok(r.into_inner()), false),
            Err(s) => {
                if s.code() == tonic::Code::Unavailable {
                    // the peer went away (a restarted expertd listens on a new port): its
                    // channel is not kept; a peer that comes back gets a new one
                    self.forget(&host.addr, &host.trust);
                }
                (Err(format!("{:?}: {}", s.code(), s.message())), false)
            }
        }
    }

    /// `host`'s share as messages of at most its `max_bytes` of FP32 rows: whole items packed in
    /// order, an item bigger than one message cut into row pieces of whole encoding groups
    /// (quant.row_step), whose replies `concat_rows` joins. Each piece is (item, first row, rows).
    fn plan(req: &LayerRequest, host: &Host, idx: &[usize]) -> Vec<Vec<Piece>> {
        let row_bytes = 4 * req.hidden.max(1);
        let step = quant::GROUP / gcd(req.hidden.max(1), quant::GROUP);
        let per = (host.max_bytes / row_bytes).max(1);
        let per = if per >= step { per - per % step } else { per }; // whole groups per message
        let (mut parts, mut cur, mut used) = (Vec::new(), Vec::new(), 0usize);
        for &i in idx {
            let mut r0 = 0;
            let n = req.items[i].rows;
            while r0 < n {
                if used == per {
                    parts.push(std::mem::take(&mut cur));
                    used = 0;
                }
                let take = (n - r0).min(per - used);
                // a piece that ends inside an item must end on a whole group
                let take = if r0 + take < n && take >= step {
                    take - take % step
                } else {
                    take
                };
                cur.push((i, r0, take));
                used += take;
                r0 += take;
            }
        }
        if !cur.is_empty() {
            parts.push(cur);
        }
        parts
    }

    /// The messages for `host`'s share: one batch when it fits (`batch`, framed if asked), else
    /// the pieces of `plan`, with the plan to join their replies by. Bytes: encoded rows in all.
    fn prepare(&self, req: &LayerRequest, host: &Host, idx: &[usize]) -> Share {
        let parts = Self::plan(req, host, idx);
        if parts.len() <= 1 {
            let (b, bytes) = self.batch(req, host, idx);
            return (vec![b], None, bytes);
        }
        let mut bytes = 0;
        let msgs = parts
            .iter()
            .map(|p| {
                let (b, n) = self.piece_batch(req, host, p, false);
                bytes += n;
                b
            })
            .collect();
        (msgs, Some(parts), bytes)
    }

    /// A share's messages to one host, one after another under one deadline, the replies joined.
    async fn call_share(
        &self,
        host: &Host,
        idx: &[usize],
        (msgs, parts, _): Share,
        deadline: Duration,
    ) -> (Result<pb::ExpertBatchResult, String>, bool) {
        let Some(parts) = parts else {
            let msg = msgs.into_iter().next().unwrap_or_default();
            return self.call(host, msg, deadline).await;
        };
        let t0 = Instant::now();
        let (mut replies, mut quic) = (Vec::with_capacity(msgs.len()), false);
        for msg in msgs {
            let left = deadline.saturating_sub(t0.elapsed());
            if left.is_zero() {
                return (Err("deadline exceeded".into()), quic);
            }
            match self.call(host, msg, left).await {
                (Ok(r), q) => {
                    quic |= q;
                    replies.push(r);
                }
                (Err(e), q) => return (Err(e), quic || q),
            }
        }
        (join_parts(idx, &parts, replies), quic)
    }

    fn batch(&self, req: &LayerRequest, host: &Host, idx: &[usize]) -> (pb::ExpertBatch, usize) {
        let pieces: Vec<Piece> = idx.iter().map(|&i| (i, 0, req.items[i].rows)).collect();
        self.piece_batch(req, host, &pieces, self.send_frames)
    }

    fn piece_batch(
        &self,
        req: &LayerRequest,
        host: &Host,
        pieces: &[Piece],
        frames: bool,
    ) -> (pb::ExpertBatch, usize) {
        let h = req.hidden;
        let mut bytes = 0;
        let encoding = host.encoding;
        let mut items: Vec<pb::ExpertWork> = pieces
            .iter()
            .map(|&(i, r0, n)| {
                let it = &req.items[i];
                let x = &req.rows[(it.row + r0) * h..(it.row + r0 + n) * h];
                let data = quant::encode(x, encoding).unwrap_or_default();
                bytes += data.len();
                let shape = vec![n as u32, h as u32];
                pb::ExpertWork {
                    expert_id: it.expert.clone(),
                    tensor: Some(pb::Tensor {
                        data,
                        encoding,
                        shape,
                    }),
                    routing_version: it.version,
                    frame_rows: 0,
                }
            })
            .collect();
        let mut frame = None;
        if frames && items.len() > 1 {
            let mut data = Vec::with_capacity(bytes);
            let mut total = 0u32;
            for w in &mut items {
                let t = w.tensor.take().unwrap_or_default();
                w.frame_rows = t.shape[0];
                total += t.shape[0];
                data.extend_from_slice(&t.data);
            }
            frame = Some(pb::Tensor {
                data,
                encoding,
                shape: vec![total, h as u32],
            });
        }
        (
            pb::ExpertBatch {
                items,
                source_shard_id: req.source_shard,
                source_board_id: req.source_board,
                layer_index: req.layer,
                frame,
            },
            bytes,
        )
    }

    /// Fan one layer out, hedge late hosts, gather. Items with no answer keep the last non-OK
    /// status they got (or STATUS_RPC_ERROR / STATUS_NO_ANSWER) and are left to the caller's retry.
    pub async fn dispatch_layer(&self, req: LayerRequest<'_>) -> LayerOutcome {
        let h = req.hidden;
        let n_rows = req.rows.len() / h.max(1);
        let mut out = vec![0f32; n_rows * h];
        let mut results: Vec<ItemResult> = req
            .items
            .iter()
            .map(|it| ItemResult {
                status: STATUS_NO_ANSWER,
                host: it.host,
                ..Default::default()
            })
            .collect();
        let mut answered = vec![false; req.items.len()];
        let mut left = req.items.len();
        let mut calls = Vec::new();
        let t_layer = Instant::now();

        let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, it) in req.items.iter().enumerate() {
            groups.entry(it.host).or_default().push(i);
        }
        type Fut<'f> = std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = (
                            u32,
                            Vec<usize>,
                            bool,
                            Instant,
                            usize,
                            (Result<pb::ExpertBatchResult, String>, bool),
                        ),
                    > + Send
                    + 'f,
            >,
        >;
        let mut inflight: FuturesUnordered<Fut> = FuturesUnordered::new();
        // (host, start, items) of first sends not yet hedged
        let mut watch: Vec<(u32, Instant, Vec<usize>)> = Vec::new();
        let mut hedges = 0usize;
        let mut sent_calls = 0u64;
        let n_groups = groups.len();
        let mut replied: Vec<Duration> = Vec::new(); // first sends whose items all came back
        let mut stop_at: Option<Instant> = None;
        let mut cut = false;
        for (hid, mut idx) in groups {
            idx.sort_by(|a, b| req.items[*a].expert.cmp(&req.items[*b].expert)); // one run per expert
            let Some(host) = req.hosts.get(&hid).cloned() else {
                for i in idx {
                    results[i].status = STATUS_RPC_ERROR;
                }
                continue;
            };
            let share = self.prepare(&req, &host, &idx);
            let bytes = share.2;
            let t0 = Instant::now();
            if host.hedge_ms.is_some() {
                watch.push((hid, t0, idx.clone()));
            }
            let deadline = req.deadline;
            sent_calls += 1;
            inflight.push(Box::pin(async move {
                let r = self.call_share(&host, &idx, share, deadline).await;
                (hid, idx, false, t0, bytes, r)
            }));
        }
        while left > 0 && !inflight.is_empty() {
            // the next hedge point among first sends still running
            let next = watch
                .iter()
                .filter_map(|(hid, t0, _)| {
                    req.hosts[hid]
                        .hedge_ms
                        .map(|ms| *t0 + Duration::from_secs_f64(ms / 1e3))
                })
                .min();
            let next = match (next, stop_at) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            let done = match next {
                Some(at) => tokio::time::timeout_at(at.into(), inflight.next())
                    .await
                    .ok()
                    .flatten(),
                None => inflight.next().await,
            };
            if let Some((hid, idx, hedge, t0, bytes, (res, via_quic))) = done {
                watch.retain(|(w, _, _)| *w != hid || hedge);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut rec = CallRecord {
                    host: hid,
                    ms,
                    hedge,
                    items: idx.len(),
                    ok: 0,
                    error: None,
                    quic: via_quic,
                    bytes,
                    idx: idx.clone(),
                    ok_idx: Vec::new(),
                };
                // a framed reply (if any) into per-item outputs
                let rows: Vec<u32> = idx.iter().map(|&i| req.items[i].rows as u32).collect();
                let res =
                    res.and_then(|mut r| crate::server::unframe_results(&mut r, &rows).map(|()| r));
                match res {
                    Ok(r) => {
                        for (k, &i) in idx.iter().enumerate() {
                            let Some(ri) = r.items.get(k) else { continue };
                            if ri.status == pb::DispatchStatus::Ok as i32 {
                                rec.ok += 1;
                                rec.ok_idx.push(i);
                                if answered[i] {
                                    continue; // the other copy answered first
                                }
                                let it = &req.items[i];
                                let t = ri.output.clone().unwrap_or_default();
                                match quant::decode(&t.data, t.encoding, it.rows * h) {
                                    Ok(y) => {
                                        out[it.row * h..(it.row + it.rows) * h].copy_from_slice(&y);
                                        answered[i] = true;
                                        left -= 1;
                                        results[i] = ItemResult {
                                            status: 0,
                                            host: hid,
                                            on_device: ri.on_device,
                                            hedged: hedge,
                                            kernel: ri.kernel,
                                            reply: it.keep.then_some(t),
                                        };
                                        if hedge {
                                            self.stats.lock().unwrap().hedge_wins += 1;
                                        }
                                    }
                                    Err(e) => {
                                        rec.error = Some(e.to_string());
                                        if !answered[i] {
                                            results[i].status = STATUS_RPC_ERROR;
                                        }
                                    }
                                }
                            } else if !answered[i] {
                                results[i].status = ri.status;
                                results[i].host = hid;
                            }
                        }
                    }
                    Err(e) => {
                        for &i in &idx {
                            if !answered[i] {
                                results[i].status = STATUS_RPC_ERROR;
                                results[i].host = hid;
                            }
                        }
                        rec.error = Some(e);
                        self.stats.lock().unwrap().errors += 1;
                    }
                }
                if !hedge && idx.iter().all(|&i| answered[i]) {
                    replied.push(t_layer.elapsed()); // an error reply says nothing of speed
                }
                if req.stop_after > 0.0
                    && stop_at.is_none()
                    && n_groups > 1
                    && replied.len() >= n_groups.div_ceil(2)
                {
                    replied.sort();
                    let median = replied[(n_groups - 1) / 2].mul_f64(req.stop_after);
                    stop_at = Some(t_layer + median.max(Duration::from_millis(2)));
                }
                calls.push(rec);
                if left > 0 && stop_at.is_some_and(|t| Instant::now() >= t) {
                    cut = true;
                    break;
                }
                continue;
            }
            if left > 0 && stop_at.is_some_and(|t| Instant::now() >= t) {
                cut = true;
                break;
            }
            // a hedge deadline passed: re-send that host's unanswered items to their alternates
            let now = Instant::now();
            let due: Vec<(u32, Instant, Vec<usize>)> = {
                let (due, keep): (Vec<_>, Vec<_>) = watch.drain(..).partition(|(hid, t0, _)| {
                    req.hosts[hid]
                        .hedge_ms
                        .is_some_and(|ms| now >= *t0 + Duration::from_secs_f64(ms / 1e3))
                });
                watch = keep;
                due
            };
            for (late, _, idx) in due {
                let mut by_alt: HashMap<u32, Vec<usize>> = HashMap::new();
                for i in idx.into_iter().filter(|&i| !answered[i]) {
                    if let Some(alt) = req.items[i]
                        .alternates
                        .iter()
                        .find(|a| **a != late && req.hosts.contains_key(a))
                    {
                        by_alt.entry(*alt).or_default().push(i);
                    }
                }
                for (alt, its) in by_alt {
                    if hedges >= req.max_hedges {
                        break;
                    }
                    hedges += 1;
                    let host = req.hosts[&alt].clone();
                    let share = self.prepare(&req, &host, &its);
                    let bytes = share.2;
                    let remaining = req.deadline.saturating_sub(t_layer.elapsed());
                    let t0 = Instant::now();
                    sent_calls += 1;
                    inflight.push(Box::pin(async move {
                        let r = self.call_share(&host, &its, share, remaining).await;
                        (alt, its, true, t0, bytes, r)
                    }));
                }
            }
        }
        let cancelled = inflight.len() as u64;
        drop(inflight); // dropping a tonic call future resets its stream: the host stops caring
        let mut s = self.stats.lock().unwrap();
        s.layers += 1;
        s.calls += sent_calls;
        s.hedges += hedges as u64;
        s.cancelled += cancelled;
        s.quic_calls += calls.iter().filter(|c| c.quic).count() as u64;
        LayerOutcome {
            out,
            items: results,
            calls,
            cut,
        }
    }
}

/// The stream type behind a channel: TCP or TLS over TCP.
pub trait Io: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin + 'static {}
impl<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin + 'static> Io for T {}
