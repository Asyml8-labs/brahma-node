// SPDX-License-Identifier: AGPL-3.0-only
//! The team listener: the node served to a team over HTTPS, behind sign-in (docs/sign-in.md).
//!
//! brahma-expertd serves it, as it serves the 127.0.0.1 dashboard port (dashfront.rs), from
//! BRAHMA_HOME/auth/config.json (`brahma remote enable`). Two ways to run it:
//!
//! - TLS here: `listen` is any address ("0.0.0.0:8443"), with `tls_cert` and `tls_key` (a full
//!   chain and its key, for example from Let's Encrypt). TLS 1.2 or newer, HTTP/1.1.
//! - Behind a reverse proxy that ends TLS (Caddy, nginx): `behind_proxy` is true, `listen` must be
//!   a loopback address, and the proxy must pass the original Host. The client address is then the
//!   last X-Forwarded-For entry (auth/web.rs).
//!
//! The listener faces the internet: a client gets [`HANDSHAKE_TIMEOUT`] to finish TLS, and after
//! that a connection with a read or write waiting longer than [`IDLE_TIMEOUT`] without progress
//! either way is closed (a chat's event stream writes every few seconds while it runs). At most
//! [`MAX_CONNECTIONS`] are served at once, [`MAX_PER_IP`] from one address unless a reverse proxy
//! is the only client; past the cap a connection is closed at once, before any handshake.
//!
//! Every request goes through the sign-in gate (`auth::web::router`). What it lets through:
//!
//! - the app's manifest and icons, without sign-in (browsers fetch them without cookies);
//!
//! - `/api/chats` is served here (chats.rs), from the signed-in account's own store;
//! - the pages are served here as on 127.0.0.1 (dashfront.rs `rest`, pages.rs), with their facts
//!   asked for the signed-in account, so a member gets the member's chat page;
//! - everything else goes to the Python dashboard with the bridge token, as on 127.0.0.1, and the
//!   account in [`USER_HEADER`] (a header only the fronts set: whatever a request says there is
//!   dropped), so the dashboard's member rules (`_member`, `auth_user`, the role) apply.
//!
//! Every response carries the dashboard's CSP and framing headers (dashfront.rs), and HSTS over
//! HTTPS (the gate).
//!
//! The control op `team` {home, enterprise, authority_keys} builds the sign-in layer for the
//! node's home, gives it to the 127.0.0.1 team page (`LocalTeam`), and starts the listener when
//! the config enables it. The enterprise methods load only for the features the license in the
//! home covers, checked here against the build's authority keys (auth/license.rs).

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use http::{HeaderValue, Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};

use crate::auth::config::{self, Config};
use crate::auth::license::{Edition, Installed};
use crate::auth::net::{Fetch, Https};
use crate::auth::store::FileStore;
use crate::auth::web::{self as signin, Auth, SignedIn};
pub use crate::dashfront::USER_HEADER;
use crate::dashfront::{self, Front, CSP};

pub const MAX_CONNECTIONS: usize = 256;
pub const MAX_PER_IP: usize = 32;
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// How the listener is set up (from the auth config).
pub struct Settings {
    pub public_url: String,
    pub listen: SocketAddr,
    /// None: plain HTTP (behind a proxy, or a *.localhost name on one machine)
    pub tls: Option<Arc<rustls::ServerConfig>>,
    pub behind_proxy: bool,
}

/// "0.0.0.0:8443", "[::]:8443", "localhost:8443".
fn listen_addr(listen: &str) -> Result<SocketAddr, String> {
    let bad = || format!("listen must look like 0.0.0.0:8443, not {listen:?}");
    let (host, port) = listen.rsplit_once(':').ok_or_else(bad)?;
    let port: u16 = port.parse().map_err(|_| bad())?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let ip: IpAddr = match host {
        "" => IpAddr::from([0, 0, 0, 0]),
        "localhost" => IpAddr::from([127, 0, 0, 1]),
        h => h.parse().map_err(|_| bad())?,
    };
    Ok(SocketAddr::new(ip, port))
}

/// The listener's settings, or None when the node is not served to a team.
pub fn settings(cfg: &Config) -> Result<Option<Settings>, String> {
    if !cfg.enabled() {
        return Ok(None);
    }
    let public_url = config::check_public_url(cfg.public_url()).map_err(|e| e.0)?;
    let listen = listen_addr(cfg.str("listen"))?;
    let behind_proxy = cfg
        .0
        .get("behind_proxy")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tls = if behind_proxy {
        if !listen.ip().is_loopback() {
            return Err("behind a proxy, listen on a loopback address (127.0.0.1:…) so only the proxy reaches it".into());
        }
        None
    } else if cfg.secure() {
        let (cert, key) = (cfg.str("tls_cert"), cfg.str("tls_key"));
        if cert.is_empty() || key.is_empty() {
            return Err(
                "serving HTTPS needs tls_cert and tls_key, or behind_proxy with TLS at the proxy"
                    .into(),
            );
        }
        Some(Arc::new(tls_config(Path::new(cert), Path::new(key))?))
    } else {
        None
    };
    Ok(Some(Settings {
        public_url,
        listen,
        tls,
        behind_proxy,
    }))
}

/// The TLS setup for a certificate chain and its key (PEM files): TLS 1.2 and 1.3, HTTP/1.1.
pub fn tls_config(cert: &Path, key: &Path) -> Result<rustls::ServerConfig, String> {
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let chain: Vec<_> = rustls_pemfile::certs(&mut read(cert)?.as_slice())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{}: {e}", cert.display()))?;
    if chain.is_empty() {
        return Err(format!("{} holds no certificate", cert.display()));
    }
    let key_der = rustls_pemfile::private_key(&mut read(key)?.as_slice())
        .map_err(|e| format!("{}: {e}", key.display()))?
        .ok_or_else(|| format!("{} holds no private key", key.display()))?;
    let mut c = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
    .map_err(|e| e.to_string())?
    .with_no_client_auth()
    .with_single_cert(chain, key_der)
    .map_err(|e| format!("{} and {}: {e}", cert.display(), key.display()))?;
    c.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(c)
}

// -- the caps ----------------------------------------------------------------------------------

/// How many connections the listener serves at once, and how long it waits on one.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max: usize,
    /// None: no per-address cap (behind a proxy every client is the proxy)
    pub per_ip: Option<usize>,
    pub handshake: Duration,
    pub idle: Duration,
}

impl Limits {
    pub fn for_settings(s: &Settings) -> Limits {
        Limits {
            max: MAX_CONNECTIONS,
            per_ip: (!s.behind_proxy).then_some(MAX_PER_IP),
            handshake: HANDSHAKE_TIMEOUT,
            idle: IDLE_TIMEOUT,
        }
    }
}

/// The connections open now, by address.
pub struct Caps {
    limits: Limits,
    active: Mutex<HashMap<IpAddr, usize>>,
    refused: std::sync::atomic::AtomicU64,
}

/// One admitted connection; dropping it frees its place.
pub struct Slot {
    caps: Arc<Caps>,
    ip: IpAddr,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut a = self.caps.active.lock().unwrap_or_else(|e| e.into_inner());
        match a.get_mut(&self.ip) {
            Some(n) if *n > 1 => *n -= 1,
            _ => {
                a.remove(&self.ip);
            }
        }
    }
}

impl Caps {
    pub fn new(limits: Limits) -> Arc<Caps> {
        Arc::new(Caps {
            limits,
            active: Mutex::new(HashMap::new()),
            refused: Default::default(),
        })
    }

    /// A place for a connection from `ip`, or None when the listener is full (for it).
    pub fn admit(self: &Arc<Self>, ip: IpAddr) -> Option<Slot> {
        let mut a = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let mine = a.get(&ip).copied().unwrap_or(0);
        if a.values().sum::<usize>() >= self.limits.max
            || self.limits.per_ip.is_some_and(|n| mine >= n)
        {
            self.refused
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        a.insert(ip, mine + 1);
        Some(Slot {
            caps: self.clone(),
            ip,
        })
    }

    /// Connections open now.
    pub fn open(&self) -> usize {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .sum()
    }

    /// Connections closed at once because the listener was full.
    pub fn refused(&self) -> u64 {
        self.refused.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A stream whose waiting reads and writes fail with TimedOut when the connection made no
/// progress either way for `idle`.
pub struct Idle<S> {
    inner: S,
    idle: Duration,
    deadline: Pin<Box<tokio::time::Sleep>>,
}

impl<S> Idle<S> {
    pub fn new(inner: S, idle: Duration) -> Self {
        Idle {
            inner,
            idle,
            deadline: Box::pin(tokio::time::sleep(idle)),
        }
    }

    fn progress(&mut self) {
        let at = tokio::time::Instant::now() + self.idle;
        self.deadline.as_mut().reset(at);
    }

    fn waiting<T>(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<T>> {
        match self.deadline.as_mut().poll(cx) {
            Poll::Ready(()) => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the connection was idle too long",
            ))),
            Poll::Pending => Poll::Pending,
        }
    }
}

use std::future::Future as _;

impl<S: AsyncRead + Unpin> AsyncRead for Idle<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let me = self.get_mut();
        match Pin::new(&mut me.inner).poll_read(cx, buf) {
            Poll::Ready(r) => {
                me.progress();
                Poll::Ready(r)
            }
            Poll::Pending => me.waiting(cx),
        }
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Idle<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let me = self.get_mut();
        match Pin::new(&mut me.inner).poll_write(cx, buf) {
            Poll::Ready(r) => {
                me.progress();
                Poll::Ready(r)
            }
            Poll::Pending => me.waiting(cx),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let me = self.get_mut();
        match Pin::new(&mut me.inner).poll_flush(cx) {
            Poll::Ready(r) => {
                me.progress();
                Poll::Ready(r)
            }
            Poll::Pending => me.waiting(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }
}

// -- the listener ------------------------------------------------------------------------------

/// A team listener being served; dropping it stops accepting (`stop` also waits for that).
pub struct Listener {
    pub addr: SocketAddr,
    pub public_url: String,
    pub caps: Arc<Caps>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Listener {
    /// Stop accepting, and return once the port is free again.
    pub async fn stop(mut self) {
        if let Some(t) = self.task.take() {
            t.abort();
            let _ = t.await;
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if let Some(t) = &self.task {
            t.abort();
        }
    }
}

/// Bind `s.listen` and serve `app` there.
pub async fn start(s: &Settings, app: axum::Router, limits: Limits) -> io::Result<Listener> {
    let listener = TcpListener::bind(s.listen).await?;
    let addr = listener.local_addr()?;
    let caps = Caps::new(limits);
    let tls = s.tls.clone().map(tokio_rustls::TlsAcceptor::from);
    let task = tokio::spawn(accept(listener, tls, app, caps.clone()));
    Ok(Listener {
        addr,
        public_url: s.public_url.clone(),
        caps,
        task: Some(task),
    })
}

async fn accept(
    listener: TcpListener,
    tls: Option<tokio_rustls::TlsAcceptor>,
    app: axum::Router,
    caps: Arc<Caps>,
) {
    loop {
        let (tcp, peer) = match listener.accept().await {
            Ok(c) => c,
            Err(_) => {
                // out of file descriptors and the like: let connections end, then go on
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let Some(slot) = caps.admit(peer.ip()) else {
            drop(tcp); // no handshake, no task: just close
            continue;
        };
        let (tls, app, limits) = (tls.clone(), app.clone(), caps.limits);
        tokio::spawn(async move {
            let _slot = slot;
            connection(tcp, peer, tls, app, limits).await;
        });
    }
}

async fn connection(
    tcp: TcpStream,
    peer: SocketAddr,
    tls: Option<tokio_rustls::TlsAcceptor>,
    app: axum::Router,
    limits: Limits,
) {
    let _ = tcp.set_nodelay(true);
    match tls {
        None => serve_http(Idle::new(tcp, limits.idle), peer, app).await,
        Some(acc) => {
            let Ok(Ok(stream)) = tokio::time::timeout(limits.handshake, acc.accept(tcp)).await
            else {
                return; // a handshake that failed or stalled
            };
            serve_http(Idle::new(stream, limits.idle), peer, app).await
        }
    }
}

async fn serve_http<S>(io: S, peer: SocketAddr, app: axum::Router)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let svc = hyper::service::service_fn(move |req: Request<hyper::body::Incoming>| {
        let app = app.clone();
        async move {
            use tower::ServiceExt as _;
            let mut req = req.map(Body::new);
            req.extensions_mut()
                .insert(axum::extract::ConnectInfo(peer));
            app.oneshot(req).await
        }
    });
    let _ = hyper::server::conn::http1::Builder::new()
        .serve_connection(TokioIo::new(io), svc)
        .await;
}

/// The headers every response of the listener carries beside the gate's: the dashboard's CSP
/// (a sign-in page's own, with its nonce, stays as well; a browser applies both) and no opener.
fn harden(mut r: Response<Body>) -> Response<Body> {
    let h = r.headers_mut();
    h.append("content-security-policy", HeaderValue::from_static(CSP));
    h.insert(
        "cross-origin-opener-policy",
        HeaderValue::from_static("same-origin"),
    );
    r
}

/// The listener's routes: the gate (which lets the app's manifest and icons through without
/// sign-in, as browsers fetch them without cookies), then the account's saved chats here, the
/// chat (`chat`, the dashboard's: chatapi reads the account from [`SignedIn`]), the pages as
/// dashfront.rs serves them (their facts asked for the signed-in account), and the rest to Python
/// as the signed-in account.
pub fn app(auth: Arc<Auth>, front: Arc<Front>, home: &Path, chat: axum::Router) -> axum::Router {
    let used = front.clone();
    let past_gate = axum::routing::any(move |req: Request<Body>| {
        let front = front.clone();
        async move {
            let user = req.extensions().get::<SignedIn>().map(|s| s.0.clone());
            dashfront::rest(&front, req, user.as_ref()).await
        }
    });
    let own = crate::chats::router(Arc::new(crate::chats::Chats::new(home)))
        .merge(chat)
        .merge(crate::senses::web::refused_elsewhere());
    let inner = crate::usage::counted(home.to_path_buf(), own).fallback_service(past_gate);
    let inner = axum::Router::new().fallback(move |req: Request<Body>| {
        let (used, inner) = (used.clone(), inner.clone());
        async move {
            let answer = |req| async move {
                use tower::ServiceExt as _;
                inner
                    .oneshot(req)
                    .await
                    .unwrap_or_else(|never| match never {})
            };
            used.in_use.during(req, answer).await
        }
    });
    signin::router(auth, inner).layer(tower::util::MapResponseLayer::new(harden))
}

// -- the sign-in layer -------------------------------------------------------------------------

/// The build's license facts (brahma/edition.py, sent by licensing.for_sign_in with the `team`
/// op): whether it is the enterprise build, and the license authority keys it trusts.
pub fn edition_from_request(req: &Value) -> Edition {
    Edition {
        enterprise: req.get("enterprise") == Some(&json!(true)),
        authority_keys: req
            .get("authority_keys")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    }
}

/// The sign-in layer for a node's home: its config, its accounts, its sign-in log, and the
/// license installed there (HOME/license.jws, read again whenever it changes: auth/license.rs).
pub fn sign_in(home: &Path, cfg: Config, fetch: Arc<dyn Fetch>, edition: Edition) -> Auth {
    let installed = Arc::new(Installed::at(home.join("license.jws"), edition));
    Auth::new(
        cfg,
        FileStore::new(home.join("auth").join("accounts.json")),
        fetch,
        installed,
    )
    .with_log(home.join("auth").join("signin.log"))
}

/// The team page on 127.0.0.1, where the person at the machine is an owner without signing in.
pub struct LocalTeam {
    home: PathBuf,
    auth: Mutex<Option<Arc<Auth>>>,
}

impl LocalTeam {
    pub fn new(home: &Path) -> Self {
        LocalTeam {
            home: home.to_path_buf(),
            auth: Mutex::new(None),
        }
    }

    /// Answer with this sign-in layer from now on (the team listener's own).
    pub fn set(&self, auth: Arc<Auth>) {
        *self.auth.lock().unwrap_or_else(|e| e.into_inner()) = Some(auth);
    }

    fn get(&self) -> Result<Arc<Auth>, String> {
        let mut a = self.auth.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = a.as_ref() {
            return Ok(a.clone());
        }
        let cfg =
            config::load_from(&self.home.join("auth").join("config.json")).map_err(|e| e.0)?;
        let made = Arc::new(sign_in(
            &self.home,
            cfg,
            Arc::new(Arc::new(Https::new())),
            Edition::default(),
        ));
        *a = Some(made.clone());
        Ok(made)
    }

    /// GET /team, POST /auth/team (`Auth::local_route`).
    pub async fn route(&self, req: Request<Body>) -> Response<Body> {
        let auth = match self.get() {
            Ok(a) => a,
            Err(e) => return signin::to_http(crate::auth::methods::Response::error(&e, 500)),
        };
        let (parts, body) = req.into_parts();
        let Ok(body) = axum::body::to_bytes(body, signin::MAX_AUTH_BODY).await else {
            return signin::to_http(crate::auth::methods::Response::error(
                "the request is too large",
                413,
            ));
        };
        match auth.local_route(
            parts.method.as_str(),
            &parts.uri,
            &parts.headers,
            body.to_vec(),
        ) {
            Some(r) => signin::to_http(r),
            None => signin::to_http(crate::auth::methods::Response::error("not found", 404)),
        }
    }
}

/// Control op `team` {home, enterprise?, authority_keys?}: the
/// sign-in layer for `home`, on the 127.0.0.1 team page and, when BRAHMA_HOME/auth/config.json
/// serves the node to a team, on the team listener (started again if it runs). Needs the
/// dashboard port (op `dashboard`) first. Answers {ok, serving, url?, listen?}, or {ok: false,
/// error} when the setup is bad or the port is taken (the node keeps running on 127.0.0.1).
pub async fn control(engine: &Arc<crate::server::Engine>, req: &Value) -> Value {
    let fail = |e: String| json!({"ok": false, "error": e});
    let home = PathBuf::from(req.get("home").and_then(Value::as_str).unwrap_or(""));
    if !home.is_absolute() {
        return fail(format!("team home {home:?} is not an absolute path"));
    }
    let mut running = engine.dashboard.lock().await;
    let Some(r) = running.as_mut() else {
        return fail("the dashboard port is not up (op dashboard first)".into());
    };
    if let Some(old) = r.team.take() {
        old.stop().await;
    }
    let cfg = match config::load_from(&home.join("auth").join("config.json")) {
        Ok(c) => c,
        Err(e) => return fail(e.0),
    };
    let set = settings(&cfg);
    let edition = edition_from_request(req);
    let auth = Arc::new(sign_in(
        &home,
        cfg,
        Arc::new(Arc::new(Https::new())),
        edition,
    ));
    r.local.set(auth.clone());
    let s = match set {
        Ok(Some(s)) => s,
        Ok(None) => return json!({"ok": true, "serving": false}),
        Err(e) => return fail(e),
    };
    let app = app(auth, r.front.clone(), &home, r.chat.clone());
    match start(&s, app, Limits::for_settings(&s)).await {
        Ok(l) => {
            let out = json!({"ok": true, "serving": true, "url": l.public_url,
                             "listen": l.addr.to_string()});
            r.team = Some(l);
            out
        }
        Err(e) => fail(format!("{}: {e}", s.listen)),
    }
}

#[cfg(test)]
#[path = "teamfront_tests.rs"]
mod tests;
