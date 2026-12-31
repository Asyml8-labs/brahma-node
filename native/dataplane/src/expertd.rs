// SPDX-License-Identifier: AGPL-3.0-only
//! Starting the listeners of brahma-expertd (used by the binary and the integration tests): the
//! node's LAN port and federation port, its QUIC port and the control channel.

use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use std::time::Duration;

use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tonic::transport::Server;

use crate::compute::LayerCompute;
pub use crate::control::Control;
use crate::control::{self, Info};
use crate::limits::{self, ByteBudget, ConnLimits, Guarded, Lease};
use crate::meshca;
use crate::pb::cluster_mesh_service_server::ClusterMeshServiceServer;
use crate::pool::Pool;
use crate::server::{Engine, Listener, Service, SESSION_HEADER, SESSION_METHODS};

pub const MAX_MESSAGE: usize = 100 * 1024 * 1024; // the LAN port's limit in rpc.py
pub const FEDERATION_MAX_MESSAGE: usize = 4 * 1024 * 1024 + 64 * 1024; // rpc.FEDERATION_MAX_RECEIVE

/// Memory options for the node's compute layer.
pub struct MemoryOptions {
    pub huge_pages: bool,
    pub numa: bool,
}

/// Memory status for the node's compute layer.
pub struct MemoryStatus {
    /// Page size in bytes, zero on non-Linux or if detection fails.
    pub page_size: usize,
    /// Number of NUMA nodes, zero on non-Linux or if detection fails.
    pub numa_nodes: usize,
    /// NUMA placement is active when numa is enabled and page_size is non-zero.
    pub numa_placement: bool,
}

/// Compute memory options from OS, THP status and NUMA node count.
pub fn memory_defaults(os: &str, thp_enabled: Option<&str>, numa_nodes: usize) -> MemoryOptions {
    if os != "linux" {
        return MemoryOptions {
            huge_pages: false,
            numa: false,
        };
    }

    let huge_pages = thp_enabled.map(|s| !s.contains("[never]")).unwrap_or(false);

    let numa = numa_nodes > 1;

    MemoryOptions { huge_pages, numa }
}

/// Compute memory status from OS, page size, and NUMA node count.
pub fn memory_status(os: &str, page_size: usize, numa_nodes: usize) -> MemoryStatus {
    if os != "linux" {
        return MemoryStatus {
            page_size: 0,
            numa_nodes: 0,
            numa_placement: false,
        };
    }

    let numa = numa_nodes > 1;
    let numa_placement = numa && page_size > 0;

    MemoryStatus {
        page_size,
        numa_nodes,
        numa_placement,
    }
}

/// Detect memory options from the running system.
pub fn detect_memory_defaults() -> MemoryOptions {
    let os = std::env::consts::OS;

    let thp = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .ok()
        .map(|s| s.trim().to_string());

    let numa_nodes = std::fs::read_dir("/sys/devices/system/node")
        .ok()
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter(|e| {
                    let path = e.path();
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default();
                    name.starts_with("node")
                })
                .count()
        })
        .unwrap_or(0);

    memory_defaults(os, thp.as_deref(), numa_nodes)
}

/// Detect memory status from the running system.
pub fn detect_memory_status() -> MemoryStatus {
    let os = std::env::consts::OS;

    let page_size = if os == "linux" {
        #[cfg(target_os = "linux")]
        {
            let res = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if res > 0 {
                res as usize
            } else {
                0
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    } else {
        0
    };

    let numa_nodes = if os == "linux" {
        std::fs::read_dir("/sys/devices/system/node")
            .ok()
            .map(|d| {
                d.filter_map(|e| e.ok())
                    .filter(|e| {
                        let path = e.path();
                        let name = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or_default();
                        name.starts_with("node")
                    })
                    .count()
            })
            .unwrap_or(0)
    } else {
        0
    };

    memory_status(os, page_size, numa_nodes)
}
/// Calls without a session (Control, open ops only) the federation port serves at once, each up to
/// the port's receive limit; more are refused at once.
pub const STRANGER_READS: usize = 8;
/// ... and from one source address.
pub const STRANGER_SOURCE_READS: usize = 2;
/// How long a call without a session may take to send its request: a stranger that sends its
/// headers and then nothing gives its slot back after this.
pub const STRANGER_DEADLINE: Duration = Duration::from_secs(5);
/// What one session key may make this port hold at once (the owner's trusted keys more), and
/// all keys together.
pub const KEY_BYTES: usize = 48 * 1024 * 1024;
pub const TRUSTED_KEY_BYTES: usize = 192 * 1024 * 1024;
pub const SESSION_BYTES: usize = 512 * 1024 * 1024;
/// How long a session's call waits for room in its budget before RESOURCE_EXHAUSTED.
const LEASE_WAIT: Duration = Duration::from_secs(10);
/// A TLS handshake must finish within this.
pub const HANDSHAKE: Duration = Duration::from_secs(5);
/// A unary call must finish within this (a streaming one must return its stream). Control ops
/// the node serves (a whole generation, a hosted set's load) can take long; callers set their
/// own deadlines, which cross the bridge.
const LAN_CALL_TIMEOUT: Duration = Duration::from_secs(3600);
const FEDERATION_CALL_TIMEOUT: Duration = Duration::from_secs(600);
/// HTTP/2 streams open at once on one connection.
const LAN_STREAMS: u32 = 512;
const FEDERATION_STREAMS: u32 = 64;
/// Connections open at once from one address on the federation port.
const FEDERATION_PER_IP: usize = 32;
const SERVICE_PREFIX: &str = "/cluster_mesh.ClusterMeshService/";
const CONTROL_PATH: &str = "/cluster_mesh.ClusterMeshService/Control";

pub struct Config {
    /// the node's LAN port; when another program holds it, a free one (reported in `Running`)
    pub listen: SocketAddr,
    pub mesh_key: Option<String>,
    /// plaintext LAN port off loopback without a mesh key (--insecure-lan: throwaway networks)
    pub insecure_lan: bool,
    /// the control channel: a loopback address (port 0 for any) and the secret clients prove
    pub control: Option<control::Control>,
    pub threads: usize,
    pub queue_rows: usize,
    pub quic: Option<SocketAddr>,
    /// (address, certificate chain PEM, key PEM) of the federation identity: the node's
    /// federation port, which never moves (peers dial that exact port)
    pub federation: Option<(SocketAddr, Vec<u8>, Vec<u8>)>,
    pub compute: Arc<dyn LayerCompute>,
    /// the node's token loop (chat/node.rs): how its models run; None runs no chats
    pub chat: Option<crate::chat::node::Settings>,
    /// reads the files attached to chats; None refuses them
    pub files: Option<Arc<brahma_media::extract::Extractor>>,
    /// pictures, video, music and speech (generate/); None makes none
    pub generate: Option<crate::generate::service::Settings>,
}

pub struct Running {
    pub engine: Arc<Engine>,
    pub listen: SocketAddr,
    pub quic: Option<SocketAddr>,
    pub federation: Option<SocketAddr>,
    pub fingerprint: Option<String>,
    /// the control channel's bound address
    pub control: Option<SocketAddr>,
    pub tasks: Vec<tokio::task::JoinHandle<()>>,
    /// resolves when the control channel asked for shutdown (never, without one)
    pub shutdown: tokio::sync::oneshot::Receiver<()>,
    /// Memory status for the node's compute layer.
    pub memory_status: MemoryStatus,
}

/// `limit` bounds what one request may be; replies may be as large as the LAN port takes (the
/// caller asked for them).
fn grpc_service(
    engine: &Arc<Engine>,
    listener: Listener,
    limit: usize,
) -> ClusterMeshServiceServer<Service> {
    ClusterMeshServiceServer::new(Service {
        engine: engine.clone(),
        listener,
    })
    .max_decoding_message_size(limit)
    .max_encoding_message_size(MAX_MESSAGE)
}

/// The federation port's check before anything is read. A call
/// with a live session token goes on when its method is one a session may call (SESSION_METHODS,
/// or any for a key the owner trusts), once its key's budget holds the port's receive limit for
/// it (waiting up to LEASE_WAIT, then RESOURCE_EXHAUSTED; the handler keeps only the decoded
/// size). Control without a session goes on while fewer than STRANGER_READS such calls are open
/// (STRANGER_SOURCE_READS from one address), holding its slot until the call ends; its request
/// must arrive within STRANGER_DEADLINE, and server.rs then allows only the open ops. Anything
/// else is refused with its body unread.
#[derive(Clone)]
pub struct FederationGate<S> {
    inner: S,
    engine: Arc<Engine>,
    strangers: Arc<tokio::sync::Semaphore>,
    by_source: Arc<std::sync::Mutex<std::collections::HashMap<std::net::IpAddr, usize>>>,
    budget: Arc<ByteBudget>,
}

/// A stranger's slots: the port's and its address's, given back on drop.
struct StrangerSlot {
    _permit: tokio::sync::OwnedSemaphorePermit,
    by_source: Arc<std::sync::Mutex<std::collections::HashMap<std::net::IpAddr, usize>>>,
    ip: Option<std::net::IpAddr>,
}

impl Drop for StrangerSlot {
    fn drop(&mut self) {
        if let Some(ip) = self.ip {
            let mut m = self.by_source.lock().unwrap();
            if let Some(n) = m.get_mut(&ip) {
                *n -= 1;
                if *n == 0 {
                    m.remove(&ip);
                }
            }
        }
    }
}

/// The remote address of a request on a TLS listener.
pub fn remote_addr<B>(req: &http::Request<B>) -> Option<SocketAddr> {
    use tonic::transport::server::{TcpConnectInfo, TlsConnectInfo};
    let ext = req.extensions();
    ext.get::<TlsConnectInfo<TcpConnectInfo>>()
        .and_then(|i| i.get_ref().remote_addr())
        .or_else(|| ext.get::<TcpConnectInfo>().and_then(|i| i.remote_addr()))
}

/// A request body that fails when it has not ended by its deadline.
struct Deadline {
    inner: tonic::body::Body,
    sleep: Pin<Box<tokio::time::Sleep>>,
    done: bool,
}

impl Deadline {
    fn new(inner: tonic::body::Body, within: Duration) -> Self {
        Deadline {
            inner,
            sleep: Box::pin(tokio::time::sleep(within)),
            done: false,
        }
    }
}

impl http_body::Body for Deadline {
    type Data = bytes::Bytes;
    type Error = tonic::Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<bytes::Bytes>, tonic::Status>>> {
        if !self.done && self.sleep.as_mut().poll(cx).is_ready() {
            self.done = true;
            return Poll::Ready(Some(Err(tonic::Status::deadline_exceeded(
                "federation: no request message in time",
            ))));
        }
        let r = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(r, Poll::Ready(None)) {
            self.done = true;
        }
        r
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

impl<S> FederationGate<S> {
    fn refuse(&self, s: tonic::Status) -> http::Response<tonic::body::Body> {
        self.engine
            .counters
            .refused
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        s.into_http()
    }

    fn stranger_slot(&self, ip: Option<std::net::IpAddr>) -> Option<StrangerSlot> {
        let permit = self.strangers.clone().try_acquire_owned().ok()?;
        if let Some(ip) = ip {
            let mut m = self.by_source.lock().unwrap();
            let n = m.entry(ip).or_insert(0);
            if *n >= STRANGER_SOURCE_READS {
                return None;
            }
            *n += 1;
        }
        Some(StrangerSlot {
            _permit: permit,
            by_source: self.by_source.clone(),
            ip,
        })
    }
}

impl<S> tower::Service<http::Request<tonic::body::Body>> for FederationGate<S>
where
    S: tower::Service<
            http::Request<tonic::body::Body>,
            Response = http::Response<tonic::body::Body>,
        > + Clone
        + Send
        + 'static,
    S::Future: Send + 'static,
    S::Error: Send + 'static,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: http::Request<tonic::body::Body>) -> Self::Future {
        let token = req
            .headers()
            .get(SESSION_HEADER)
            .and_then(|v| v.to_str().ok());
        let path = req.uri().path().to_string();
        let method = path
            .strip_prefix(SERVICE_PREFIX)
            .filter(|m| !m.contains('/'));
        if let Some(s) = self.engine.session(token) {
            let refused = match method {
                None => Some("federation: this port serves only the mesh service".to_string()),
                Some(m) if !s.trusted && !SESSION_METHODS.contains(&m) => Some(format!(
                    "federation: {m} is offered only to peers this node's owner marked trusted \
                     (brahma peer trust KEY)"
                )),
                Some(_) => None,
            };
            if let Some(msg) = refused {
                let r = self.refuse(tonic::Status::permission_denied(msg));
                return Box::pin(std::future::ready(Ok(r)));
            }
            let limit = if s.trusted {
                TRUSTED_KEY_BYTES
            } else {
                KEY_BYTES
            };
            // the ready service is the one poll_ready polled; a fresh clone takes its place
            let clone = self.inner.clone();
            let mut inner = std::mem::replace(&mut self.inner, clone);
            let budget = self.budget.clone();
            return Box::pin(async move {
                let Some(lease) = budget
                    .lease(s.node_id, FEDERATION_MAX_MESSAGE, limit, LEASE_WAIT)
                    .await
                else {
                    return Ok(tonic::Status::resource_exhausted(
                        "federation: this session holds too much at once; try again shortly",
                    )
                    .into_http());
                };
                req.extensions_mut().insert::<Lease>(lease.clone());
                let r = inner.call(req).await;
                drop(lease);
                r
            });
        }
        if path != CONTROL_PATH {
            let r = self.refuse(tonic::Status::permission_denied(
                "federation: no session, say peer_hello first",
            ));
            return Box::pin(std::future::ready(Ok(r)));
        }
        let Some(slot) = self.stranger_slot(remote_addr(&req).map(|a| a.ip())) else {
            let r = self.refuse(tonic::Status::resource_exhausted(
                "federation: too many calls without a session; try again shortly",
            ));
            return Box::pin(std::future::ready(Ok(r)));
        };
        let (parts, body) = req.into_parts();
        let body = tonic::body::Body::new(Deadline::new(body, STRANGER_DEADLINE));
        let fut = self.inner.call(http::Request::from_parts(parts, body));
        Box::pin(async move {
            let r = fut.await;
            drop(slot); // held until the call is done
            r
        })
    }
}

fn builder(call_timeout: Duration, streams: u32) -> Server {
    Server::builder()
        .tcp_nodelay(true)
        .timeout(call_timeout)
        .max_concurrent_streams(Some(streams))
        .http2_keepalive_interval(Some(Duration::from_secs(10)))
        .http2_keepalive_timeout(Some(Duration::from_secs(20)))
        .http2_adaptive_window(Some(true))
}

/// The TLS handshake of one accepted connection (on its own task, under the accept deadline).
fn tls_setup(
    acceptor: TlsAcceptor,
) -> impl Fn(
    Guarded,
) -> Pin<
    Box<dyn Future<Output = std::io::Result<tokio_rustls::server::TlsStream<Guarded>>> + Send>,
> + Send
       + Sync
       + 'static {
    move |g| {
        let a = acceptor.clone();
        Box::pin(async move { a.accept(g).await })
    }
}

/// Connection limits for a port: a share of this process's file descriptors, so the limits, not
/// descriptor exhaustion, bound connections.
fn conn_limits(share: usize, cap: usize, per_ip: Option<usize>) -> ConnLimits {
    let fds = limits::nofile().unwrap_or(256) as usize;
    ConnLimits {
        max: (fds / share).clamp(16, cap),
        per_ip,
        handshake: HANDSHAKE,
    }
}

/// The node's LAN port: `addr`, or when another program holds it, a free port the OS picks
/// (peers learn a node's port from its beacon, which the node builds after this).
async fn bind_lan(addr: SocketAddr) -> std::io::Result<TcpListener> {
    match TcpListener::bind(addr).await {
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && addr.port() != 0 => {
            let l = TcpListener::bind(SocketAddr::new(addr.ip(), 0)).await?;
            log::warn!(
                "LAN port {} is in use by another program: listening on {} instead (peers learn \
                 it from this node's beacon)",
                addr.port(),
                l.local_addr()?.port()
            );
            Ok(l)
        }
        r => r,
    }
}

pub async fn start(cfg: Config) -> Result<Running, Box<dyn std::error::Error + Send + Sync>> {
    let pool = Pool::new(cfg.threads, cfg.queue_rows);
    let token = cfg
        .control
        .as_ref()
        .map(|c| crate::bridge::token(&c.secret));
    let engine = Engine::new(pool, cfg.compute.clone(), token);
    engine.membership.set_mesh_key(cfg.mesh_key.clone());
    if let Some(files) = cfg.files.clone() {
        let _ = engine.files.set(files);
    }
    if let Some(settings) = cfg.chat.clone() {
        engine.kernel_threads.store(
            settings.engine_threads(),
            std::sync::atomic::Ordering::Relaxed,
        );
        let source = Arc::new(crate::chat::mesh::Mesh::new(
            &engine,
            tokio::runtime::Handle::current(),
            settings.engine_threads(),
            crate::chat::ops::FOLDER_EXPERT_BUDGET,
        ));
        *engine.chat_mesh.write().unwrap() = Some(source.clone());
        let knowledge = settings.knowledge_on;
        let chats = Arc::new(crate::chat::node::NodeChats::new(0, settings, source));
        if knowledge {
            chats.turn_knowledge(true, false);
        }
        // chat placement (chatplace.rs) runs the chats it keeps here, and the ones LAN members
        // hand to this node, on the same token loop
        chats.set_elsewhere(Arc::new(crate::chatplace::Biggest::new(&engine)));
        engine.chats.set_service(chats.clone());
        *engine.node_chats.write().unwrap() = Some(chats);
    }
    if let Some(settings) = cfg.generate.clone() {
        crate::generate::start(&engine, settings);
    }
    let mut tasks = Vec::new();

    let material = match &cfg.mesh_key {
        Some(k) => Some(meshca::material(k)?),
        None => None,
    };
    // checked before the port is taken: a refused start leaves nothing bound
    let (kind, security) = match &material {
        Some(_) => (Listener::Lan, "mesh-key"),
        None if cfg.listen.ip().is_loopback() || cfg.insecure_lan => (Listener::Plain, "none"),
        None => {
            return Err(format!(
                "refusing to open the LAN port on {} without a mesh key: anyone on the network \
                 could send it work. Set BRAHMA_CLUSTER_KEY (brahma run does), or pass \
                 --insecure-lan for a throwaway test network.",
                cfg.listen
            )
            .into())
        }
    };
    let lan = bind_lan(cfg.listen).await.map_err(|e| {
        format!(
            "could not open a LAN port on {} (asked for {}, then any free port): {e}",
            cfg.listen.ip(),
            cfg.listen.port()
        )
    })?;
    let listen = lan.local_addr()?;
    let lan_limits = conn_limits(2, 4096, None);
    let svc = grpc_service(&engine, kind, MAX_MESSAGE);
    let mut b = builder(LAN_CALL_TIMEOUT, LAN_STREAMS);
    if let Some(m) = &material {
        // mesh-CA mutual TLS, TLS 1.3 only (tls::lan_server, as the QUIC port): the handshake is
        // done here rather than by tonic, whose acceptor also offers TLS 1.2 and has no deadline
        let acceptor = TlsAcceptor::from(Arc::new(crate::tls::lan_server(m, crate::tls::ALPN_H2)?));
        let incoming = limits::accept(lan, lan_limits, tls_setup(acceptor));
        tasks.push(tokio::spawn(async move {
            if let Err(e) = b.add_service(svc).serve_with_incoming(incoming).await {
                log::error!("LAN listener stopped: {e}");
            }
        }));
    } else {
        let incoming = limits::accept(lan, lan_limits, |g: Guarded| async move { Ok(g) });
        tasks.push(tokio::spawn(async move {
            if let Err(e) = b.add_service(svc).serve_with_incoming(incoming).await {
                log::error!("LAN listener stopped: {e}");
            }
        }));
    }

    let mut federation = None;
    if let Some((addr, chain, key)) = cfg.federation {
        // this port does not move when taken: peers allowlist host:port and routers forward it
        let l = TcpListener::bind(addr).await.map_err(|e| {
            format!(
                "the federation port {} is in use by another program ({e}). Brahma does not move \
                 it, because peers dial that exact port: stop the other program, or choose \
                 another with brahma init --federation-port and tell your peers.",
                addr.port()
            )
        })?;
        federation = Some(l.local_addr()?);
        let rcfg = crate::tls::federation_server(
            crate::tls::certs_from_pem(&chain)?,
            crate::tls::key_from_pem(&key)?,
            crate::tls::ALPN_H2,
        )?;
        let acceptor = TlsAcceptor::from(Arc::new(rcfg));
        let strangers = Arc::new(tokio::sync::Semaphore::new(STRANGER_READS));
        let by_source = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        let budget = ByteBudget::new(SESSION_BYTES);
        let gate_engine = engine.clone();
        let mut fb = builder(FEDERATION_CALL_TIMEOUT, FEDERATION_STREAMS).layer(
            tower::layer::layer_fn(move |inner| FederationGate {
                inner,
                engine: gate_engine.clone(),
                strangers: strangers.clone(),
                by_source: by_source.clone(),
                budget: budget.clone(),
            }),
        );
        let svc = grpc_service(&engine, Listener::Federation, FEDERATION_MAX_MESSAGE);
        let incoming = limits::accept(
            l,
            conn_limits(4, 1024, Some(FEDERATION_PER_IP)),
            tls_setup(acceptor),
        );
        tasks.push(tokio::spawn(async move {
            if let Err(e) = fb.add_service(svc).serve_with_incoming(incoming).await {
                log::error!("federation listener stopped: {e}");
            }
        }));
    }

    let mut quic = None;
    if let (Some(addr), Some(m)) = (cfg.quic, &material) {
        let (ep, bound) = crate::quic::server_endpoint(addr, m)?;
        quic = Some(bound);
        let e = engine.clone();
        tasks.push(tokio::spawn(async move { crate::quic::serve(ep, e).await }));
    }

    let memory_status = detect_memory_status();

    let (tx, shutdown) = tokio::sync::oneshot::channel();
    let mut control_addr = None;
    if let Some(c) = &cfg.control {
        if c.secret.len() < control::MIN_SECRET {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "the control secret must be at least {} bytes",
                    control::MIN_SECRET
                ),
            )
            .into());
        }
        let l = control::bind(c.addr)?;
        control_addr = Some(l.local_addr()?);
        let secret = c.secret.clone();
        let info = Info {
            listen: listen.to_string(),
            quic: quic.map(|a| a.to_string()),
            federation: federation.map(|a| a.to_string()),
            security: security.to_string(),
        };
        let e = engine.clone();
        tasks.push(tokio::spawn(async move {
            control::serve(l, secret, e, info).await;
            let _ = tx.send(());
        }));
    } else {
        std::mem::forget(tx);
    }
    Ok(Running {
        engine,
        listen,
        quic,
        federation,
        fingerprint: material.map(|m| m.fingerprint),
        control: control_addr,
        tasks,
        shutdown,
        memory_status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request body that never sends anything: a stranger that sent its headers only.
    struct Silent;

    impl http_body::Body for Silent {
        type Data = bytes::Bytes;
        type Error = tonic::Status;

        fn poll_frame(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<Option<Result<http_body::Frame<bytes::Bytes>, tonic::Status>>> {
            Poll::Pending
        }
    }

    #[tokio::test]
    async fn a_request_that_never_comes_ends_at_the_deadline() {
        use futures::future::poll_fn;
        let mut body = Deadline::new(tonic::body::Body::new(Silent), Duration::from_millis(50));
        let t0 = std::time::Instant::now();
        let frame = poll_fn(|cx| http_body::Body::poll_frame(Pin::new(&mut body), cx)).await;
        let err = frame.expect("a frame").expect_err("an error");
        assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
        assert!(t0.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn memory_defaults_on_linux_with_thp() {
        let opts = memory_defaults("linux", Some("always [madvise] never"), 1);
        assert!(opts.huge_pages);
        assert!(!opts.numa);
    }

    #[test]
    fn memory_defaults_off_when_thp_never() {
        let opts = memory_defaults("linux", Some("[never] madvise always"), 2);
        assert!(!opts.huge_pages);
        assert!(opts.numa);
    }

    #[test]
    fn memory_defaults_off_on_macos_and_windows() {
        let opts_linux = memory_defaults("linux", Some("always [madvise] never"), 1);
        let opts_macos = memory_defaults("macos", Some("always [madvise] never"), 1);
        let opts_windows = memory_defaults("windows", Some("always [madvise] never"), 1);
        assert!(opts_linux.huge_pages);
        assert!(!opts_macos.huge_pages);
        assert!(!opts_windows.huge_pages);
    }

    #[test]
    fn memory_defaults_numa_needs_two_nodes() {
        let opts_one = memory_defaults("linux", Some("always [madvise] never"), 1);
        let opts_two = memory_defaults("linux", Some("always [madvise] never"), 2);
        assert!(!opts_one.numa);
        assert!(opts_two.numa);
    }

    #[test]
    fn memory_status_defaults_on_linux_with_page_size_and_numa() {
        let status = memory_status("linux", 4096, 2);
        assert_eq!(status.page_size, 4096);
        assert_eq!(status.numa_nodes, 2);
        assert!(status.numa_placement);
    }

    #[test]
    fn memory_status_page_size_zero_disables_placement() {
        let status = memory_status("linux", 0, 2);
        assert_eq!(status.page_size, 0);
        assert_eq!(status.numa_nodes, 2);
        assert!(!status.numa_placement);
    }

    #[test]
    fn memory_status_off_on_non_linux() {
        let status_linux = memory_status("linux", 4096, 2);
        let status_macos = memory_status("macos", 4096, 2);
        let status_windows = memory_status("windows", 4096, 2);
        assert_eq!(status_linux.page_size, 4096);
        assert_eq!(status_macos.page_size, 0);
        assert_eq!(status_windows.page_size, 0);
        assert!(!status_macos.numa_placement);
        assert!(!status_windows.numa_placement);
    }

    #[test]
    fn detect_memory_status_fields() {
        let status = detect_memory_status();
        // On non-Linux, page_size and numa_nodes should be 0 and numa_placement false
        if std::env::consts::OS != "linux" {
            assert_eq!(status.page_size, 0);
            assert_eq!(status.numa_nodes, 0);
            assert!(!status.numa_placement);
        }
    }
}
