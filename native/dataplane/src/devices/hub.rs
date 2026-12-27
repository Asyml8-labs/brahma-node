// SPDX-License-Identifier: AGPL-3.0-only
//! The devices hub: the parent's end of the attach protocol (docs/attach-protocol.md).
//!
//! A paired phone or tablet connects out to this node over a WebSocket, proves it holds its
//! device key, and receives some of the experts this node hosts. The node stays the host of every
//! one of them: an item for an expert a connected device holds goes to the device, and is
//! computed here when the device is slow, disconnected, or answers anything but OK. Nothing else
//! in the mesh knows devices exist.
//!
//! Assignment. A device is offered this node's hosted SwiGLU experts (not those of a model that
//! clamps its SwiGLU, such as DeepSeek-V4: the protocol's kernels have no clamp) that no other
//! connected device holds, in layer order (L0.E0, L0.E1, ..., L1.E0, ...), until their raw FP16
//! payloads fill its memory budget. Layer order keeps a device's share in as few layers as
//! possible: each layer that needs a device costs a token one Wi-Fi round trip. Experts the node
//! stops hosting, and any that no longer fit a smaller budget, are released. An expert the device
//! refuses (Loaded not ok) is not offered to that session again.
//!
//! Timeouts. Each device has its own call timeout, clamp(4 x EWMA of its reply time, 25 ms,
//! 1.5 s), starting at 500 ms. A late reply still updates the EWMA, so a device that slows down
//! gets a longer timeout instead of failing every call. A call is never sent beyond the device's
//! max_inflight; that batch is computed here instead.
//!
//! Browser device. The same port serves the browser device's page (brahma/devices/browser/) at
//! GET /brahma/host: a tab on the owner's phone, tablet or computer attaches with no install. Its
//! link travels in the URL fragment, which a browser never sends, so the page holds no secret.
//!
//! Secure port (docs/node-https.md). With a node HTTPS name (https.rs), a second port (the
//! devices port + 1) serves the same page and attach endpoint over TLS with the node's
//! certificate, so the page is a secure context. It shares this hub's sessions and limits. A
//! renewed certificate is loaded into the running listener: attached sessions carry on and new
//! connections get the new certificate.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use rand::RngCore;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, ReadHalf};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::AbortHandle;

use super::apb::{self, frame::Kind};
use super::https::{self, Manager};
use super::registry::Registry;
use super::wire::{self, ProtocolError};
use super::ws::{self, Msg};

/// Hello -> Capabilities, all of it
pub const HANDSHAKE: Duration = Duration::from_secs(5);
pub const INITIAL_TIMEOUT: Duration = Duration::from_millis(500);
pub const MIN_TIMEOUT_MS: f64 = 25.0;
pub const MAX_TIMEOUT_MS: f64 = 1500.0;
const EWMA_ALPHA: f64 = 0.2;
/// heartbeats, idle and stuck-call checks
const TICK: Duration = Duration::from_millis(500);
/// registry (revocation), hosted-set and certificate checks
pub const WATCH: Duration = Duration::from_secs(2);
pub const MAX_SESSIONS: usize = 64;
/// unauthenticated connections at once
pub const MAX_HANDSHAKES: usize = 16;
/// before the proof, no message needs more
pub const HANDSHAKE_MAX_MESSAGE: usize = 64 * 1024;
/// a key is never used for more than 2^32 frames
const SEQ_LIMIT: u64 = (1 << 32) - 1024;
/// headroom under MAX_MESSAGE for a Call's framing
const CALL_OVERHEAD: usize = 64 * 1024;

pub const HOST_PATH: &str = "/brahma/host";
/// The browser device page's files, served on the attach port so its WebSocket goes to the same
/// origin. Only these; every other path is 404.
const PAGE_FILES: [(&str, &str, &str); 7] = [
    ("/brahma/host", "host.html", "text/html; charset=utf-8"),
    ("/brahma/host/", "host.html", "text/html; charset=utf-8"),
    (
        "/brahma/host/host.js",
        "host.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/brahma/host/worker.js",
        "worker.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/brahma/host/client.js",
        "client.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/brahma/host/attach.js",
        "attach.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/brahma/host/host.css",
        "host.css",
        "text/css; charset=utf-8",
    ),
];

/// Where the hub's experts come from: the node's hosted set (server.rs Engine).
pub trait Source: Send + Sync {
    /// the experts this node hosts now
    fn hosted(&self) -> Vec<String>;
    fn is_hosted(&self, id: &str) -> bool;
    /// (brahma-expert-raw-v1 payload, hidden, ffn) of a hosted expert a device may hold, checked
    /// against its release digest, or why it cannot go to a device (the Settings page shows it). May
    /// block (file I/O).
    fn payload(&self, id: &str) -> Result<(Vec<u8>, usize, usize), &'static str>;
}

#[derive(Clone, Debug)]
pub struct Config {
    pub bind: String,
    /// 0: any free port (tests)
    pub port: u16,
    /// where devices.json lives
    pub home: PathBuf,
    pub mesh_key: Option<String>,
    pub node_id: u32,
    /// brahma/devices/browser
    pub browser_dir: PathBuf,
    /// put into the page (host.html's __BRAHMA_VERSION__)
    pub version: String,
    pub initial_timeout: Duration,
    pub watch: Duration,
    /// the node's HTTPS name, when a mothership URL is configured
    pub https: Option<https::Config>,
}

fn order(eid: &str) -> (u64, u64, String) {
    let parse = || -> Option<(u64, u64)> {
        let rest = eid.strip_prefix('L')?;
        let (l, e) = rest.split_once(".E")?;
        let num = |s: &str| {
            (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse().ok())
                .flatten()
        };
        Some((num(l)?, num(e)?))
    };
    let (l, e) = parse().unwrap_or((1 << 30, 0));
    (l, e, eid.to_string())
}

fn mono() -> Instant {
    Instant::now()
}

type Writer = Box<dyn AsyncWrite + Send + Unpin>;
type Reader = ws::Reader<BufReader<ReadHalf<Box<dyn Stream>>>>;

pub trait Stream: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> Stream for T {}

/// The session ended; the caller computes locally.
#[derive(Debug)]
pub struct Closed;

struct Pending {
    t0: Instant,
    tx: Option<oneshot::Sender<apb::Result>>,
    /// (expert, encoding, shape) as sent
    items: Vec<(String, i32, Vec<u32>)>,
}

#[derive(Default)]
struct Counts {
    calls: u64,
    ok: u64,
    fallbacks: u64,
    timeouts: u64,
    late: u64,
    busy: u64,
    not_ok: u64,
}

struct SessState {
    caps: apb::Capabilities,
    budget: u64,
    max_inflight: usize,
    /// expert -> payload bytes (Assign sent)
    assigned: HashMap<String, usize>,
    /// Loaded ok: calls are routed here
    loaded: HashSet<String>,
    /// Loaded not ok, or NOT_HOSTED after loading
    refused: HashSet<String>,
    pending: HashMap<u64, Pending>,
    next_call: u64,
    ewma_ms: Option<f64>,
    timeout: Duration,
    lat: VecDeque<f64>,
    n: Counts,
    last_rx: Instant,
    last_tx: Instant,
    closed: bool,
}

struct Out {
    w: Writer,
    sealer: wire::Sealer,
}

/// One attached device: its sealed channel, its experts and its call statistics.
pub struct Session {
    pub device_id: String,
    name: String,
    platform: String,
    app_version: String,
    connected_at: f64,
    out: tokio::sync::Mutex<Out>,
    s: Mutex<SessState>,
    replan: AtomicBool,
    wake: tokio::sync::Notify,
    ending: AtomicBool,
    stop: tokio::sync::watch::Sender<bool>,
    tasks: Mutex<Vec<AbortHandle>>,
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Session {
    fn plan_again(&self) {
        self.replan.store(true, Ordering::SeqCst);
        self.wake.notify_one();
    }

    fn closed(&self) -> bool {
        self.s.lock().unwrap().closed
    }

    async fn send(&self, f: apb::Frame) -> Result<(), Closed> {
        if self.closed() {
            return Err(Closed);
        }
        let mut out = self.out.lock().await;
        if self.closed() || out.sealer.seq >= SEQ_LIMIT {
            return Err(Closed);
        }
        let msg = out.sealer.seal(&f);
        ws::send(&mut out.w, ws::OP_BINARY, &msg)
            .await
            .map_err(|_| Closed)?;
        self.s.lock().unwrap().last_tx = mono();
        Ok(())
    }

    async fn pong(&self, p: &[u8]) {
        let mut out = self.out.lock().await;
        let _ = ws::send(&mut out.w, ws::OP_PONG, p).await;
    }

    fn spawn<F: std::future::Future<Output = ()> + Send + 'static>(&self, f: F) {
        let h = tokio::spawn(f).abort_handle();
        let mut t = self.tasks.lock().unwrap();
        t.retain(|h| !h.is_finished());
        t.push(h);
    }

    fn learn(st: &mut SessState, ms: f64) {
        if st.lat.len() == 256 {
            st.lat.pop_front();
        }
        st.lat.push_back(ms);
        let e = match st.ewma_ms {
            None => ms,
            Some(e) => e + EWMA_ALPHA * (ms - e),
        };
        st.ewma_ms = Some(e);
        st.timeout = Duration::from_secs_f64((4.0 * e).clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS) / 1e3);
    }

    fn on_capabilities(&self, c: apb::Capabilities) -> Result<(), ProtocolError> {
        check_caps(&c)?;
        let mut st = self.s.lock().unwrap();
        let old = st.budget;
        st.budget = c.memory_budget_bytes;
        st.max_inflight = (c.max_inflight.max(1) as usize).min(256);
        st.caps = c;
        let again = st.budget != old || st.assigned.is_empty();
        drop(st);
        if again {
            self.plan_again();
        }
        Ok(())
    }

    fn on_result(&self, r: apb::Result) -> Result<(), ProtocolError> {
        let e = |s: &str| ProtocolError(s.into());
        let mut st = self.s.lock().unwrap();
        let mut p = st
            .pending
            .remove(&r.call_id)
            .ok_or_else(|| e("result for a call that is not pending"))?;
        if r.items.len() != p.items.len() {
            return Err(e("result has the wrong number of items"));
        }
        let ok = apb::Status::Ok as i32;
        for ((eid, enc, shape), ir) in p.items.iter().zip(&r.items) {
            if ir.expert_id != *eid {
                return Err(e("result items out of order"));
            }
            if ir.status == ok {
                let o = ir
                    .output
                    .as_ref()
                    .ok_or_else(|| e("an OK item has no output"))?;
                if o.encoding != *enc || o.shape != *shape {
                    return Err(e("result not in the request's encoding and shape"));
                }
                let numel = shape
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d as usize));
                if numel.and_then(|n| wire::tensor_bytes(n, *enc)) != Some(o.data.len()) {
                    return Err(e("result has the wrong number of bytes"));
                }
            } else if ir.status != apb::Status::NotHosted as i32
                && ir.status != apb::Status::Overloaded as i32
            {
                return Err(e("unknown item status"));
            }
        }
        Self::learn(&mut st, p.t0.elapsed().as_secs_f64() * 1e3);
        match p.tx.take() {
            Some(tx) if !tx.is_closed() => {
                let _ = tx.send(r);
            }
            _ => st.n.late += 1,
        }
        Ok(())
    }

    /// [(expert, tensor)] -> ([tensor or None], reply seconds). Never fails: None means compute
    /// that item here.
    async fn call(
        self: &Arc<Self>,
        hub: &Arc<Hub>,
        items: Vec<(String, apb::Tensor)>,
    ) -> (Vec<Option<apb::Tensor>>, f64) {
        let n = items.len();
        let none = || (vec![None; n], 0.0);
        let (cid, rx, timeout) = {
            let mut st = self.s.lock().unwrap();
            if st.closed || st.pending.len() >= st.max_inflight {
                st.n.busy += 1;
                st.n.fallbacks += n as u64;
                return none();
            }
            let cid = st.next_call;
            st.next_call += 1;
            let (tx, rx) = oneshot::channel();
            let meta = items
                .iter()
                .map(|(e, t)| (e.clone(), t.encoding, t.shape.clone()))
                .collect();
            st.pending.insert(
                cid,
                Pending {
                    t0: mono(),
                    tx: Some(tx),
                    items: meta,
                },
            );
            st.n.calls += 1;
            (cid, rx, st.timeout)
        };
        let ids: Vec<String> = items.iter().map(|(e, _)| e.clone()).collect();
        let f = wire::frame(Kind::Call(apb::Call {
            call_id: cid,
            items: items
                .into_iter()
                .map(|(expert_id, t)| apb::Item {
                    expert_id,
                    tensor: Some(t),
                })
                .collect(),
        }));
        // its own task: a send cut off by the timeout would leave half a frame on the wire
        let me = self.clone();
        self.spawn(async move {
            if me.send(f).await.is_err() {
                me.s.lock().unwrap().pending.remove(&cid);
            }
        });
        let t0 = mono();
        let res = match tokio::time::timeout(timeout, rx).await {
            Err(_) => {
                // the entry stays: the late answer updates the EWMA
                let mut st = self.s.lock().unwrap();
                st.n.timeouts += 1;
                st.n.fallbacks += n as u64;
                return none();
            }
            Ok(Err(_)) => {
                self.s.lock().unwrap().n.fallbacks += n as u64;
                return none();
            }
            Ok(Ok(r)) => r,
        };
        let secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(n);
        let mut forget = Vec::new();
        {
            let mut st = self.s.lock().unwrap();
            for (eid, r) in ids.iter().zip(res.items) {
                if r.status == apb::Status::Ok as i32 {
                    out.push(r.output);
                    st.n.ok += 1;
                } else {
                    out.push(None);
                    st.n.fallbacks += 1;
                    st.n.not_ok += 1;
                    if r.status == apb::Status::NotHosted as i32 && st.loaded.contains(eid) {
                        forget.push(eid.clone()); // it does not hold what it loaded
                    }
                }
            }
        }
        if !forget.is_empty() {
            hub.forget(self, forget);
        }
        (out, secs)
    }

    fn stats(&self) -> Value {
        let st = self.s.lock().unwrap();
        let mut lat: Vec<f64> = st.lat.iter().copied().collect();
        lat.sort_by(f64::total_cmp);
        let r = |x: f64, d: i32| {
            let m = 10f64.powi(d);
            (x * m).round() / m
        };
        let used: usize = st.assigned.values().sum();
        json!({
            "id": self.device_id, "name": self.name, "platform": self.platform,
            "app_version": self.app_version, "model": cut(&st.caps.device_model, 64),
            "connected": !st.closed, "since": self.connected_at as i64,
            "experts": st.loaded.len(), "loading": st.assigned.len() - st.loaded.len().min(st.assigned.len()),
            "budget_mb": r(st.budget as f64 / 1048576.0, 1), "used_mb": r(used as f64 / 1048576.0, 1),
            "cores": st.caps.cores, "max_inflight": st.max_inflight, "inflight": st.pending.len(),
            "calls": st.n.calls, "ok": st.n.ok, "fallbacks": st.n.fallbacks, "timeouts": st.n.timeouts,
            "late": st.n.late, "busy": st.n.busy, "not_ok": st.n.not_ok,
            "p50_ms": lat.get(lat.len() / 2).map(|x| r(*x, 2)),
            "ewma_ms": st.ewma_ms.map(|x| r(x, 2)),
            "timeout_ms": r(st.timeout.as_secs_f64() * 1e3, 1),
            "charging": st.caps.charging, "thermal": st.caps.thermal,
        })
    }
}

#[derive(Default)]
struct State {
    /// device id -> live session
    sessions: HashMap<String, Arc<Session>>,
    /// expert -> session that loaded it
    routes: HashMap<String, Arc<Session>>,
    /// expert -> session it is assigned to
    owner: HashMap<String, Arc<Session>>,
    /// device id -> last stats of an ended session
    history: BTreeMap<String, Value>,
    handshaking: usize,
    refusals: u64,
    /// expert -> payload bytes, once measured
    sizes: HashMap<String, usize>,
    /// expert -> why no device can hold it (`Source::payload`)
    unusable: HashMap<String, &'static str>,
    hosted: HashSet<String>,
}

fn drop_if(m: &mut HashMap<String, Arc<Session>>, eid: &str, s: &Arc<Session>) {
    if m.get(eid).is_some_and(|x| Arc::ptr_eq(x, s)) {
        m.remove(eid);
    }
}

/// The certificate the secure port presents: swapped when a renewed one is on disk.
#[derive(Debug, Default)]
struct Resolver(RwLock<Option<Arc<rustls::sign::CertifiedKey>>>);

impl rustls::server::ResolvesServerCert for Resolver {
    fn resolve(
        &self,
        _: rustls::server::ClientHello<'_>,
    ) -> Option<Arc<rustls::sign::CertifiedKey>> {
        self.0.read().unwrap().clone()
    }
}

struct Secure {
    manager: Arc<Manager>,
    resolver: Arc<Resolver>,
    /// serialises reloads (the watch and a new certificate may both ask)
    lock: tokio::sync::Mutex<()>,
    /// the certificate's mtime last loaded (or found unloadable)
    mtime: Mutex<Option<SystemTime>>,
    /// the bound secure port, once open
    port: Mutex<Option<u16>>,
    error: Mutex<String>,
}

/// The attach endpoint of one node.
pub struct Hub {
    cfg: Config,
    source: Arc<dyn Source>,
    registry: Mutex<Registry>,
    st: Mutex<State>,
    /// the bound devices port
    pub port: u16,
    secure: Option<Secure>,
    tasks: Mutex<Vec<AbortHandle>>,
}

impl Hub {
    /// Open the devices port (and, with a node HTTPS name, start keeping the certificate and
    /// open the secure port once there is one).
    pub async fn start(cfg: Config, source: Arc<dyn Source>) -> Result<Arc<Hub>, String> {
        let listener = TcpListener::bind((cfg.bind.as_str(), cfg.port))
            .await
            .map_err(|e| format!("cannot listen on {}:{}: {e}", cfg.bind, cfg.port))?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let secure = match &cfg.https {
            None => None,
            Some(h) => match Manager::new(h) {
                Ok(m) => Some(Secure {
                    manager: Arc::new(m),
                    resolver: Arc::new(Resolver::default()),
                    lock: tokio::sync::Mutex::new(()),
                    mtime: Mutex::new(None),
                    port: Mutex::new(None),
                    error: Mutex::new(String::new()),
                }),
                Err(e) => {
                    log::error!("devices: secure names are off: {e}");
                    None
                }
            },
        };
        let registry = Registry::new(cfg.home.clone(), cfg.mesh_key.clone());
        let hub = Arc::new(Hub {
            cfg,
            source,
            registry: Mutex::new(registry),
            st: Mutex::new(State::default()),
            port,
            secure,
            tasks: Mutex::new(Vec::new()),
        });
        let h = hub.clone();
        hub.spawn(async move {
            loop {
                let Ok((tcp, peer)) = listener.accept().await else {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                };
                let _ = tcp.set_nodelay(true);
                let h = h.clone();
                tokio::spawn(async move { h.connection(Box::new(tcp), false, peer).await });
            }
        });
        let h = hub.clone();
        hub.spawn(async move { h.ticker().await });
        if let Some(sec) = &hub.secure {
            let m = sec.manager.clone();
            hub.spawn(async move { m.run().await });
            let h = hub.clone();
            hub.spawn(async move {
                loop {
                    h.secure.as_ref().unwrap().manager.new_cert.notified().await;
                    h.reload_tls().await;
                }
            });
            hub.reload_tls().await;
        }
        log::info!(
            "devices: attach endpoint on {}:{} ({} paired)",
            hub.cfg.bind,
            port,
            hub.registry.lock().unwrap().paired()
        );
        Ok(hub)
    }

    fn spawn<F: std::future::Future<Output = ()> + Send + 'static>(&self, f: F) {
        self.tasks
            .lock()
            .unwrap()
            .push(tokio::spawn(f).abort_handle());
    }

    /// Stop listening and end every session (tests; a node's hub lives as long as its process).
    pub async fn stop(&self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
        let live: Vec<Arc<Session>> = self.st.lock().unwrap().sessions.values().cloned().collect();
        for s in live {
            self.end(&s, None, Some("parent stopping")).await;
        }
    }

    /// True when at least one connected device has an expert loaded.
    pub fn serving(&self) -> bool {
        !self.st.lock().unwrap().routes.is_empty()
    }

    pub fn holds(&self, eid: &str) -> bool {
        self.st.lock().unwrap().routes.contains_key(eid)
    }

    // -- calls from the node -------------------------------------------------------------------

    /// [(expert, tensor)] -> [(tensor or None, reply seconds)], one per item, in order. Items go
    /// to the devices that hold them, one Call per device, all at once.
    pub async fn call(
        self: &Arc<Self>,
        items: Vec<(String, apb::Tensor)>,
    ) -> Vec<Option<apb::Tensor>> {
        let n = items.len();
        let mut out: Vec<Option<apb::Tensor>> = vec![None; n];
        let mut groups: Vec<(Arc<Session>, Vec<usize>)> = Vec::new();
        {
            let st = self.st.lock().unwrap();
            for (i, (eid, _)) in items.iter().enumerate() {
                if let Some(s) = st.routes.get(eid) {
                    match groups.iter_mut().find(|(g, _)| Arc::ptr_eq(g, s)) {
                        Some(g) => g.1.push(i),
                        None => groups.push((s.clone(), vec![i])),
                    }
                }
            }
        }
        let mut slots: Vec<Option<(String, apb::Tensor)>> = items.into_iter().map(Some).collect();
        let mut parts = Vec::new();
        for (s, idx) in groups {
            let size: usize = idx
                .iter()
                .map(|&i| slots[i].as_ref().unwrap().1.data.len() + 64)
                .sum();
            if size > wire::MAX_MESSAGE - CALL_OVERHEAD {
                // a large prefill batch: compute here
                let mut st = s.s.lock().unwrap();
                st.n.busy += 1;
                st.n.fallbacks += idx.len() as u64;
                continue;
            }
            let its: Vec<(String, apb::Tensor)> =
                idx.iter().map(|&i| slots[i].take().unwrap()).collect();
            let hub = self.clone();
            parts.push((idx, async move { s.call(&hub, its).await }));
        }
        let (idxs, futs): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        for (idx, (tensors, _)) in idxs.into_iter().zip(futures::future::join_all(futs).await) {
            for (i, t) in idx.into_iter().zip(tensors) {
                out[i] = t;
            }
        }
        out
    }

    // -- connections ---------------------------------------------------------------------------

    async fn connection(self: Arc<Self>, stream: Box<dyn Stream>, secure: bool, peer: SocketAddr) {
        let (r, mut w) = tokio::io::split(stream);
        let mut br = BufReader::new(r);
        let req = match tokio::time::timeout(HANDSHAKE, ws::read_request(&mut br)).await {
            Ok(Ok(r)) => r,
            _ => return,
        };
        if req.path != wire::PATH {
            let resp = self.page(&req, secure);
            let _ = w.write_all(&resp).await;
            let _ = w.shutdown().await;
            return;
        }
        let busy = {
            let st = self.st.lock().unwrap();
            st.handshaking >= MAX_HANDSHAKES || st.sessions.len() >= MAX_SESSIONS
        };
        if busy {
            let _ = w.write_all(&ws::text_response(503, "busy\n")).await;
            return;
        }
        let Some(key) = req.upgrade_key() else {
            let _ = w
                .write_all(&ws::text_response(426, "a WebSocket upgrade is required\n"))
                .await;
            return;
        };
        if w.write_all(&ws::upgrade_response(key)).await.is_err() || w.flush().await.is_err() {
            return;
        }
        let mut w: Writer = Box::new(w);
        let mut reader = ws::Reader::server(br, HANDSHAKE_MAX_MESSAGE);
        self.st.lock().unwrap().handshaking += 1;
        let got = tokio::time::timeout(HANDSHAKE, self.handshake(&mut reader, &mut w)).await;
        self.st.lock().unwrap().handshaking -= 1;
        let hs = match got {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => return self.refused(w, peer, e.0).await,
            Err(_) => return self.refused(w, peer, "TimeoutError".into()).await,
        };
        reader.max = wire::MAX_MESSAGE;
        let (tx, _) = tokio::sync::watch::channel(false);
        let s = Arc::new(Session {
            device_id: hs.hello.device_id.clone(),
            name: cut(&hs.name, 64),
            platform: cut(&hs.hello.platform, 32),
            app_version: cut(&hs.hello.app_version, 32),
            connected_at: https::now(),
            out: tokio::sync::Mutex::new(Out {
                w,
                sealer: hs.sealer,
            }),
            s: Mutex::new(SessState {
                caps: apb::Capabilities::default(),
                budget: 0,
                max_inflight: 1,
                assigned: HashMap::new(),
                loaded: HashSet::new(),
                refused: HashSet::new(),
                pending: HashMap::new(),
                next_call: 1,
                ewma_ms: None,
                timeout: self.cfg.initial_timeout,
                lat: VecDeque::new(),
                n: Counts::default(),
                last_rx: mono(),
                last_tx: mono(),
                closed: false,
            }),
            replan: AtomicBool::new(false),
            wake: tokio::sync::Notify::new(),
            ending: AtomicBool::new(false),
            stop: tx,
            tasks: Mutex::new(Vec::new()),
        });
        s.on_capabilities(hs.caps)
            .expect("checked in the handshake");
        self.serve(s, reader, hs.opener).await;
    }

    async fn refused(&self, mut w: Writer, peer: SocketAddr, why: String) {
        self.st.lock().unwrap().refusals += 1;
        log::info!(
            "devices: handshake from {} refused: {}",
            peer.ip(),
            cut(&why, 120)
        );
        let _ = ws::send(&mut w, ws::OP_CLOSE, &ws::close_payload(1008, "")).await;
        let _ = w.shutdown().await;
    }

    async fn handshake(&self, r: &mut Reader, w: &mut Writer) -> Result<Handshake, ProtocolError> {
        let hello = match wire::open_clear(&recv_binary(r, w).await?)?.kind {
            Some(Kind::Hello(h)) => h,
            _ => return Err(ProtocolError("expected Hello".into())),
        };
        if hello.version != wire::VERSION {
            return Err(refuse(
                w,
                format!(
                    "unsupported version {}; this parent speaks {}",
                    hello.version,
                    wire::VERSION
                ),
            )
            .await);
        }
        let found = self
            .registry
            .lock()
            .unwrap()
            .fresh()
            .lookup(&hello.device_id);
        let Some((key, entry)) = found else {
            return Err(refuse(w, "unknown or revoked device".into()).await);
        };
        if hello.device_nonce.len() != wire::NONCE_BYTES {
            return Err(ProtocolError("device nonce must be 32 bytes".into()));
        }
        let mut pn = [0u8; wire::NONCE_BYTES];
        rand::rngs::OsRng.fill_bytes(&mut pn);
        let node = self.cfg.node_id;
        let pp = wire::parent_proof(&key, &hello.device_id, &hello.device_nonce, &pn, node);
        let ch = wire::frame(Kind::Challenge(apb::Challenge {
            parent_nonce: pn.to_vec(),
            parent_proof: pp.to_vec(),
            parent_node_id: node,
        }));
        ws::send(w, ws::OP_BINARY, &wire::clear(&ch).expect("clear"))
            .await
            .map_err(|e| ProtocolError(e.to_string()))?;
        let proof = match wire::open_clear(&recv_binary(r, w).await?)?.kind {
            Some(Kind::Proof(p)) => p,
            k => {
                return Err(ProtocolError(format!(
                    "expected Proof, got {}",
                    wire::kind_name(&k)
                )))
            }
        };
        let want = wire::device_proof(&key, &hello.device_id, &hello.device_nonce, &pn, node);
        if !bool::from(subtle::ConstantTimeEq::ct_eq(
            &proof.device_proof[..],
            &want[..],
        )) {
            return Err(ProtocolError("device proof does not match".into()));
        }
        let (d2p, p2d) = wire::session_keys(&key, &hello.device_nonce, &pn);
        let mut opener = wire::Opener::new(&d2p, wire::D2P);
        r.max = wire::MAX_MESSAGE;
        let caps = match opener.open(&recv_binary(r, w).await?)?.kind {
            Some(Kind::Capabilities(c)) => c,
            _ => {
                return Err(ProtocolError(
                    "the first sealed frame must be Capabilities".into(),
                ))
            }
        };
        check_caps(&caps)?;
        Ok(Handshake {
            hello,
            name: entry.name,
            sealer: wire::Sealer::new(&p2d, wire::P2D),
            opener,
            caps,
        })
    }

    async fn serve(self: Arc<Self>, s: Arc<Session>, mut reader: Reader, mut opener: wire::Opener) {
        let old = self.st.lock().unwrap().sessions.get(&s.device_id).cloned();
        if let Some(old) = old {
            self.end(&old, Some("replaced by a new connection"), None)
                .await;
        }
        self.st
            .lock()
            .unwrap()
            .sessions
            .insert(s.device_id.clone(), s.clone());
        log::info!(
            "devices: {} ({}, {}) attached, budget {:.0} MB",
            s.device_id,
            if s.name.is_empty() {
                "unnamed"
            } else {
                &s.name
            },
            if s.platform.is_empty() {
                "?"
            } else {
                &s.platform
            },
            s.s.lock().unwrap().budget as f64 / 1048576.0
        );
        let (h, me) = (self.clone(), s.clone());
        s.spawn(async move { h.assigner(me).await });
        let mut stop = s.stop.subscribe();
        let reason = loop {
            let msg = tokio::select! {
                m = reader.recv() => m,
                _ = stop.changed() => break "closed".to_string(),
            };
            let b = match msg {
                Ok(Msg::Binary(b)) => b,
                Ok(Msg::Ping(p)) => {
                    s.pong(&p).await;
                    continue;
                }
                Ok(Msg::Text(_)) => break "protocol violation: text message".into(),
                Ok(Msg::Close(_)) | Err(_) => break "connection closed".into(),
            };
            let f = match opener.open(&b) {
                Ok(f) => f,
                Err(e) => break format!("protocol violation: {e}"),
            };
            s.s.lock().unwrap().last_rx = mono();
            let r = match f.kind {
                Some(Kind::Result(r)) => s.on_result(r),
                Some(Kind::Loaded(m)) => {
                    self.on_loaded(&s, m);
                    Ok(())
                }
                Some(Kind::Heartbeat(hb)) => {
                    let mut st = s.s.lock().unwrap();
                    st.caps.charging = hb.charging;
                    st.caps.thermal = hb.thermal;
                    Ok(())
                }
                Some(Kind::Capabilities(c)) => s.on_capabilities(c),
                Some(Kind::Goodbye(g)) => break format!("goodbye: {}", cut(&g.reason, 80)),
                Some(Kind::Error(e)) => break format!("error: {}", cut(&e.message, 80)),
                k => Err(ProtocolError(format!(
                    "a device may not send {}",
                    wire::kind_name(&k)
                ))),
            };
            if let Err(e) = r {
                break format!("protocol violation: {e}");
            }
        };
        self.end(&s, None, None).await;
        log::info!("devices: {} detached ({reason})", s.device_id);
    }

    /// Close a session: its experts go back to the node, its pending calls fall back.
    async fn end(&self, s: &Arc<Session>, error: Option<&str>, goodbye: Option<&str>) {
        if s.ending.swap(true, Ordering::SeqCst) {
            return;
        }
        let f = match (error, goodbye) {
            (Some(m), _) => Some(Kind::Error(apb::Error {
                message: m.to_string(),
            })),
            (None, Some(r)) => Some(Kind::Goodbye(apb::Goodbye {
                reason: r.to_string(),
            })),
            _ => None,
        };
        if let Some(k) = f {
            let _ = tokio::time::timeout(Duration::from_secs(1), s.send(wire::frame(k))).await;
        }
        let assigned: Vec<String> = {
            let mut st = s.s.lock().unwrap();
            st.closed = true;
            st.pending.clear(); // their callers compute here
            st.assigned.keys().cloned().collect()
        };
        for t in s.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
        {
            let mut st = self.st.lock().unwrap();
            for eid in &assigned {
                drop_if(&mut st.routes, eid, s);
                drop_if(&mut st.owner, eid, s);
            }
            if st
                .sessions
                .get(&s.device_id)
                .is_some_and(|x| Arc::ptr_eq(x, s))
            {
                st.sessions.remove(&s.device_id);
            }
            st.history.insert(s.device_id.clone(), s.stats());
            for other in st.sessions.values() {
                other.plan_again(); // its experts may fit someone else
            }
        }
        let _ = s.stop.send(true);
        let code = if error.is_some() { 1008 } else { 1000 };
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            let mut out = s.out.lock().await;
            let _ = ws::send(&mut out.w, ws::OP_CLOSE, &ws::close_payload(code, "")).await;
            let _ = out.w.shutdown().await;
        })
        .await;
    }

    fn end_later(self: &Arc<Self>, s: &Arc<Session>, error: &str) {
        let (h, s, e) = (self.clone(), s.clone(), error.to_string());
        tokio::spawn(async move { h.end(&s, Some(&e), None).await });
    }

    // -- assignment ----------------------------------------------------------------------------

    fn forget(&self, s: &Arc<Session>, eids: Vec<String>) {
        {
            let mut st = self.st.lock().unwrap();
            let mut ss = s.s.lock().unwrap();
            for eid in &eids {
                drop_if(&mut st.routes, eid, s);
                drop_if(&mut st.owner, eid, s);
                ss.loaded.remove(eid);
                ss.assigned.remove(eid);
                ss.refused.insert(eid.clone());
            }
        }
        let me = s.clone();
        s.spawn(async move {
            let _ = me
                .send(wire::frame(Kind::Release(apb::Release {
                    expert_ids: eids,
                })))
                .await;
        });
    }

    fn on_loaded(&self, s: &Arc<Session>, m: apb::Loaded) {
        let mut st = self.st.lock().unwrap();
        let mut ss = s.s.lock().unwrap();
        if ss.closed || !ss.assigned.contains_key(&m.expert_id) {
            return; // released, or its session ended, while it was loading
        }
        if m.ok {
            ss.loaded.insert(m.expert_id.clone());
            st.routes.insert(m.expert_id, s.clone());
        } else {
            log::warn!(
                "devices: {} refused {}: {}",
                s.device_id,
                m.expert_id,
                cut(&m.error, 120)
            );
            ss.assigned.remove(&m.expert_id);
            drop_if(&mut st.owner, &m.expert_id, s);
            ss.refused.insert(m.expert_id);
        }
    }

    async fn assigner(self: Arc<Self>, s: Arc<Session>) {
        loop {
            if !s.replan.swap(false, Ordering::SeqCst) {
                s.wake.notified().await;
                continue;
            }
            if s.closed() {
                return;
            }
            if self.plan(&s).await.is_err() {
                return; // the session is closing
            }
        }
    }

    async fn plan(&self, s: &Arc<Session>) -> Result<(), Closed> {
        let mut active: Vec<String> = self.source.hosted();
        let set: HashSet<&String> = active.iter().collect();
        let (drop, used, budget) = {
            let mut st = self.st.lock().unwrap();
            let mut ss = s.s.lock().unwrap();
            let mut drop: Vec<String> = ss
                .assigned
                .keys()
                .filter(|e| !set.contains(e))
                .cloned()
                .collect();
            let mut keep: Vec<String> = ss
                .assigned
                .keys()
                .filter(|e| set.contains(e))
                .cloned()
                .collect();
            keep.sort_by_key(|e| order(e));
            let mut used: usize = keep.iter().map(|e| ss.assigned[e]).sum();
            while used as u64 > ss.budget {
                // a smaller budget: release from the end
                let Some(e) = keep.pop() else { break };
                used -= ss.assigned[&e];
                drop.push(e);
            }
            for eid in &drop {
                drop_if(&mut st.routes, eid, s);
                drop_if(&mut st.owner, eid, s);
                ss.loaded.remove(eid);
                ss.assigned.remove(eid);
            }
            (drop, used as u64, ss.budget)
        };
        if !drop.is_empty() {
            s.send(wire::frame(Kind::Release(apb::Release {
                expert_ids: drop,
            })))
            .await?;
        }
        let mut room = budget.saturating_sub(used);
        active.sort_by_key(|e| order(e));
        for eid in active {
            if s.closed() || s.replan.load(Ordering::SeqCst) {
                return Ok(()); // newer information: plan again
            }
            let (known, smallest) = {
                let st = self.st.lock().unwrap();
                let ss = s.s.lock().unwrap();
                if st.owner.contains_key(&eid)
                    || ss.refused.contains(&eid)
                    || st.unusable.contains_key(&eid)
                {
                    continue;
                }
                (
                    st.sizes.get(&eid).copied(),
                    st.sizes.values().min().copied(),
                )
            };
            if known.is_some_and(|k| k as u64 > room) {
                continue;
            }
            if known.is_none() && smallest.is_some_and(|m| room < m as u64) {
                break; // experts of one model are one size
            }
            let src = self.source.clone();
            let id = eid.clone();
            let got = tokio::task::spawn_blocking(move || src.payload(&id))
                .await
                .unwrap_or(Err("reading an expert failed"));
            let (payload, hidden, ffn) = match got {
                Ok(p) => p,
                Err(why) => {
                    self.st.lock().unwrap().unusable.insert(eid, why);
                    continue;
                }
            };
            let len = payload.len();
            {
                let mut st = self.st.lock().unwrap();
                st.sizes.insert(eid.clone(), len);
                if len as u64 > room
                    || s.closed()
                    || st.owner.contains_key(&eid)
                    || !self.source.is_hosted(&eid)
                {
                    continue;
                }
                st.owner.insert(eid.clone(), s.clone());
                s.s.lock().unwrap().assigned.insert(eid.clone(), len);
            }
            room -= len as u64;
            let spec = wire::spec_for(&eid, &payload, hidden, ffn);
            self.stream(s, spec, &payload).await?;
        }
        Ok(())
    }

    async fn stream(
        &self,
        s: &Session,
        spec: apb::ExpertSpec,
        payload: &[u8],
    ) -> Result<(), Closed> {
        let eid = spec.expert_id.clone();
        s.send(wire::frame(Kind::Assign(apb::Assign {
            experts: vec![spec],
        })))
        .await?;
        let n = payload.len();
        let mut off = 0;
        while off < n {
            let end = n.min(off + wire::CHUNK);
            s.send(wire::frame(Kind::WeightChunk(apb::WeightChunk {
                expert_id: eid.clone(),
                offset: off as u64,
                data: payload[off..end].to_vec(),
                last: end == n,
            })))
            .await?;
            off = end;
        }
        Ok(())
    }

    // -- housekeeping --------------------------------------------------------------------------

    async fn ticker(self: Arc<Self>) {
        let mut last_watch = mono();
        let idle = Duration::from_secs_f64(wire::IDLE_CLOSE_S);
        let beat = Duration::from_secs_f64(wire::HEARTBEAT_S);
        loop {
            tokio::time::sleep(TICK).await;
            let live: Vec<Arc<Session>> =
                self.st.lock().unwrap().sessions.values().cloned().collect();
            for s in live {
                let (silent, stuck, quiet) = {
                    let st = s.s.lock().unwrap();
                    (
                        st.last_rx.elapsed() > idle,
                        st.pending.values().any(|p| p.t0.elapsed() > idle),
                        st.last_tx.elapsed() >= beat,
                    )
                };
                if silent {
                    self.end_later(&s, "silent for 10 s");
                } else if stuck {
                    self.end_later(&s, "a call went unanswered for 10 s");
                } else if quiet && s.out.try_lock().is_ok() {
                    let me = s.clone();
                    let ms = (https::now() * 1e3) as u64;
                    s.spawn(async move {
                        let _ = me
                            .send(wire::frame(Kind::Heartbeat(apb::Heartbeat {
                                time_ms: ms,
                                ..Default::default()
                            })))
                            .await;
                    });
                }
            }
            if last_watch.elapsed() >= self.cfg.watch {
                last_watch = mono();
                self.watch().await;
            }
        }
    }

    /// Revoked devices are closed; a changed hosted set re-plans every device; a changed
    /// certificate is loaded into the secure port.
    async fn watch(self: &Arc<Self>) {
        self.reload_tls().await;
        let revoked: Vec<Arc<Session>> = {
            let mut reg = self.registry.lock().unwrap();
            reg.fresh();
            let st = self.st.lock().unwrap();
            st.sessions
                .values()
                .filter(|s| !reg.allowed(&s.device_id))
                .cloned()
                .collect()
        };
        for s in revoked {
            log::info!("devices: {} revoked, closing", s.device_id);
            self.end(&s, Some("revoked"), None).await;
        }
        let hosted: HashSet<String> = self.source.hosted().into_iter().collect();
        let mut st = self.st.lock().unwrap();
        if hosted != st.hosted {
            st.unusable.retain(|e, _| hosted.contains(e));
            st.hosted = hosted;
            for s in st.sessions.values() {
                s.plan_again();
            }
        }
    }

    // -- the secure port -----------------------------------------------------------------------

    /// The certificate's mtime. The key is written first and the certificate last (https.rs), so
    /// a changed certificate means both files are new.
    fn cert_mtime(m: &Manager) -> Option<SystemTime> {
        std::fs::metadata(&m.key_path).ok()?;
        std::fs::metadata(&m.cert_path).ok()?.modified().ok()
    }

    fn load_pair(m: &Manager) -> Result<Arc<rustls::sign::CertifiedKey>, String> {
        let chain =
            crate::tls::certs_from_pem(&std::fs::read(&m.cert_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if chain.is_empty() {
            return Err("no certificate".into());
        }
        let key = rustls_pemfile::private_key(
            &mut &std::fs::read(&m.key_path).map_err(|e| e.to_string())?[..],
        )
        .map_err(|e| e.to_string())?
        .ok_or("no private key")?;
        rustls::sign::CertifiedKey::from_der(chain, key, &crate::tls::provider())
            .map(Arc::new)
            .map_err(|e| e.to_string())
    }

    /// Open the secure port once a certificate is on disk, or load a changed one into it. A pair
    /// that does not load leaves the listener as it was. Attached sessions are not touched.
    pub async fn reload_tls(self: &Arc<Self>) -> bool {
        let Some(sec) = &self.secure else {
            return false;
        };
        let _one = sec.lock.lock().await;
        let mtime = Self::cert_mtime(&sec.manager);
        if mtime.is_none() || mtime == *sec.mtime.lock().unwrap() {
            return false;
        }
        *sec.mtime.lock().unwrap() = mtime;
        let ck = match Self::load_pair(&sec.manager) {
            Ok(k) => k,
            Err(e) => {
                self.tls_problem(&format!("the certificate files do not load: {e}"));
                return false;
            }
        };
        let open = sec.port.lock().unwrap().is_some();
        if !open {
            let want = sec.manager.tls_port;
            let l = match TcpListener::bind((self.cfg.bind.as_str(), want)).await {
                Ok(l) => l,
                Err(e) => {
                    *sec.mtime.lock().unwrap() = None; // try again at the next watch
                    self.tls_problem(&format!("port {want}: {e}"));
                    return false;
                }
            };
            *sec.resolver.0.write().unwrap() = Some(ck);
            let mut cfg = rustls::ServerConfig::builder_with_provider(crate::tls::provider())
                .with_safe_default_protocol_versions()
                .expect("TLS 1.2 and 1.3")
                .with_no_client_auth()
                .with_cert_resolver(sec.resolver.clone());
            cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(cfg));
            let port = l.local_addr().map(|a| a.port()).unwrap_or(want);
            *sec.port.lock().unwrap() = Some(port);
            let h = self.clone();
            self.spawn(async move {
                loop {
                    let Ok((tcp, peer)) = l.accept().await else {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    };
                    let (h, a) = (h.clone(), acceptor.clone());
                    tokio::spawn(async move {
                        if let Ok(Ok(tls)) = tokio::time::timeout(HANDSHAKE, a.accept(tcp)).await {
                            h.connection(Box::new(tls), true, peer).await;
                        }
                    });
                }
            });
            log::info!("devices: secure port {port} for {}", sec.manager.url());
        } else {
            *sec.resolver.0.write().unwrap() = Some(ck);
            log::info!("devices: secure port has a new certificate");
        }
        self.tls_problem("");
        true
    }

    fn tls_problem(&self, msg: &str) {
        let Some(sec) = &self.secure else { return };
        let mut e = sec.error.lock().unwrap();
        if *e != msg {
            *e = msg.to_string();
            if !msg.is_empty() {
                log::warn!("devices: secure port: {msg}");
            }
            sec.manager.set_listen_error(msg);
        }
    }

    /// The secure address as the page sees it (GET /brahma/host/info), or None.
    pub fn secure_info(&self) -> Option<Value> {
        let sec = self.secure.as_ref()?;
        let st = sec.manager.status();
        let mut state = st["state"].as_str().unwrap_or("pending").to_string();
        let mut message = st["message"].as_str().unwrap_or("").to_string();
        let err = sec.error.lock().unwrap().clone();
        if !err.is_empty() {
            state = "error".into();
            message = format!("The secure port could not open: {err}");
        } else if state == "ok" && sec.port.lock().unwrap().is_none() {
            state = "pending".into();
            message = "The secure port is opening.".into();
        }
        let url = sec.manager.url();
        Some(json!({
            "state": state, "message": message, "url": format!("{url}{HOST_PATH}"), "origin": url,
            "name": st["name"].as_str().unwrap_or(""), "domain": st["domain"].as_str().unwrap_or(""),
            "not_after": st["not_after"],
        }))
    }

    // -- the page ------------------------------------------------------------------------------

    fn page_file(&self, path: &str) -> Option<(Vec<u8>, &'static str)> {
        let (_, file, ctype) = PAGE_FILES.iter().find(|(p, _, _)| *p == path)?;
        let mut body = std::fs::read(self.cfg.browser_dir.join(file)).ok()?;
        if *file == "host.html" {
            body = String::from_utf8_lossy(&body)
                .replace("__BRAHMA_VERSION__", &self.cfg.version)
                .into_bytes();
        }
        Some((body, ctype))
    }

    /// Anything but the attach path: the page's files, /info and /ping, with a strict CSP:
    /// scripts, styles, the worker and the WebSocket from this origin only (wss on the secure
    /// port), nothing inline, the empty favicon as a data: URL. The plain page may also fetch the
    /// node's secure origin, to check that it is reachable. A Host header that is not a plain
    /// host[:port] gets 404, so it never reaches the CSP.
    fn page(&self, req: &ws::Request, secure: bool) -> Vec<u8> {
        let path = req.path.split('?').next().unwrap_or("");
        let page = if path == format!("{HOST_PATH}/info") {
            let info = json!({"secure": self.secure_info()});
            Some((info.to_string().into_bytes(), "application/json"))
        } else if path == format!("{HOST_PATH}/ping") {
            Some((b"ok\n".to_vec(), "text/plain; charset=utf-8"))
        } else {
            self.page_file(path)
        };
        let host = req.header("host").unwrap_or("");
        let Some((body, ctype)) = page.filter(|_| plain_host(host)) else {
            return ws::text_response(404, "not found\n");
        };
        let mut connect = if secure {
            format!("wss://{host}")
        } else {
            format!("ws://{host}")
        };
        if let Some(sec) = &self.secure {
            let probe = sec.manager.url();
            if !secure && secure_origin(&probe) {
                connect = format!("{connect} {probe}");
            }
        }
        let csp = format!(
            "default-src 'none'; script-src 'self'; worker-src 'self'; style-src 'self'; img-src 'self' data:; \
             connect-src 'self' {connect}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        );
        ws::response(
            200,
            &[
                ("Content-Type", ctype.to_string()),
                ("Content-Security-Policy", csp),
                ("X-Content-Type-Options", "nosniff".into()),
                ("X-Frame-Options", "DENY".into()),
                ("Referrer-Policy", "no-referrer".into()),
                ("Cache-Control", "no-store".into()),
            ],
            &body,
        )
    }

    // -- stats ---------------------------------------------------------------------------------

    pub fn stats(&self) -> Value {
        let paired = self.registry.lock().unwrap().fresh().paired();
        let tls_port = self.secure.as_ref().and_then(|s| *s.port.lock().unwrap());
        let st = self.st.lock().unwrap();
        let live: Vec<Value> = st.sessions.values().map(|s| s.stats()).collect();
        let gone = st
            .history
            .iter()
            .filter(|(k, _)| !st.sessions.contains_key(*k))
            .map(|(_, v)| v.clone());
        let sum = |k: &str| -> u64 { live.iter().map(|d| d[k].as_u64().unwrap_or(0)).sum() };
        // counts only (no names or ids): for telemetry that leaves this machine
        let summary = json!({
            "connected": live.len(), "experts": st.routes.len(), "calls": sum("calls"),
            "ok": sum("ok"), "fallbacks": sum("fallbacks"), "timeouts": sum("timeouts"),
        });
        let mut unusable: BTreeMap<&str, usize> = BTreeMap::new();
        for why in st.unusable.values() {
            *unusable.entry(why).or_default() += 1;
        }
        json!({
            "on": true, "port": self.port, "tls_port": tls_port, "paired": paired, "unusable": unusable,
            "connected": live.len(), "experts": st.routes.len(), "refused_handshakes": st.refusals,
            "summary": summary, "secure": self.secure_info(),
            "devices": live.iter().cloned().chain(gone).collect::<Vec<Value>>(),
        })
    }
}

struct Handshake {
    hello: apb::Hello,
    name: String,
    sealer: wire::Sealer,
    opener: wire::Opener,
    caps: apb::Capabilities,
}

/// Tell the device why, in the clear, before the connection closes.
async fn refuse(w: &mut Writer, msg: String) -> ProtocolError {
    let f = wire::frame(Kind::Error(apb::Error {
        message: msg.clone(),
    }));
    let _ = ws::send(w, ws::OP_BINARY, &wire::clear(&f).expect("clear")).await;
    ProtocolError(msg)
}

fn check_caps(c: &apb::Capabilities) -> Result<(), ProtocolError> {
    use apb::Encoding as E;
    let all = [E::Fp32, E::Fp16, E::Int8, E::Int4];
    if all.iter().all(|e| c.encodings.contains(&(*e as i32))) {
        Ok(())
    } else {
        Err(ProtocolError(
            "a v1 device must accept all four encodings".into(),
        ))
    }
}

/// The next binary message; pings are answered, anything else is a protocol error.
async fn recv_binary(r: &mut Reader, w: &mut Writer) -> Result<Vec<u8>, ProtocolError> {
    loop {
        match r.recv().await {
            Ok(Msg::Binary(b)) => return Ok(b),
            Ok(Msg::Ping(p)) => {
                let _ = ws::send(w, ws::OP_PONG, &p).await;
            }
            Ok(Msg::Text(_)) => return Err(ProtocolError("text message".into())),
            Ok(Msg::Close(_)) => return Err(ProtocolError("ConnectionClosed".into())),
            Err(e) => return Err(ProtocolError(format!("ConnectionClosed: {e}"))),
        }
    }
}

/// host[:port]: a DNS name or IPv4 address, or a bracketed IPv6 address.
fn plain_host(h: &str) -> bool {
    let (name, port) = if let Some(rest) = h.strip_prefix('[') {
        let Some((inner, after)) = rest.split_once(']') else {
            return false;
        };
        if inner.is_empty()
            || !inner
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return false;
        }
        ("x", after)
    } else {
        match h.find(':') {
            Some(i) => (&h[..i], &h[i..]),
            None => (h, ""),
        }
    };
    let name_ok = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
    let port_ok = port.is_empty()
        || (port.starts_with(':')
            && (2..=6).contains(&port.len())
            && port[1..].bytes().all(|b| b.is_ascii_digit()));
    name_ok && port_ok
}

/// https://<lowercase name>:<port>: the only probe origin the plain page's CSP admits.
fn secure_origin(o: &str) -> bool {
    let Some(rest) = o.strip_prefix("https://") else {
        return false;
    };
    let Some((name, port)) = rest.rsplit_once(':') else {
        return false;
    };
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-')
        && (1..=5).contains(&port.len())
        && port.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests;
