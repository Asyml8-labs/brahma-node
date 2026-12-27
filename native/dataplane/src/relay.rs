// SPDX-License-Identifier: AGPL-3.0-only
//! Federation relays: TCP forwarding for nodes that cannot accept connections (ported from
//! brahma/relay.py, whose wire this keeps).
//!
//! A node behind NAT (B) keeps one outbound control connection to a relay (R), a public node with
//! an open port. A dialer (A) asks R for B by key; R tells B, B opens a second outbound connection
//! to R, and R splices the two byte streams. A's gRPC channel then runs its pinned TLS (fedcert.rs)
//! through that splice to B's own federation port, so:
//!
//! * the TLS session is end to end between A and B and still pinned to B's key: R relays
//!   ciphertext and cannot read or alter the RPCs (a tampering relay breaks the TLS);
//! * R learns only that someone at A's address asked for B's key, and how many bytes flow.
//!
//! ```text
//! A: gRPC -> 127.0.0.1:<forwarder> --tcp--> R:<relay port> <--tcp-- B (outbound) -> B's federation port
//! ```
//!
//! Wire format before the splice: one JSON object per line (at most MAX_LINE bytes), then raw
//! bytes. B proves it holds its key when it registers (it signs a fresh nonce from R together
//! with R's key), so nobody can register as B and soak up connections meant for B. A circuit id
//! is a random token sent only to B on its control connection; B's accept quotes it.
//!
//! Limits on the relay (all per relay process): listeners, listeners per source IP, circuits,
//! circuits per listener, connect attempts per source IP (token bucket), a shared bandwidth token
//! bucket over all circuits, a byte cap per circuit, and an idle timeout. No UDP hole punching
//! and no QUIC here.

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use tokio::io::BufReader;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt,
};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::lanmesh::{self, Identity};

pub const RELAY_CONTEXT: &[u8] = b"brahma-relay-listen-v1|";
pub const MAX_LINE: usize = 4096;
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const CHUNK: usize = 64 * 1024;

// -- token buckets ------------------------------------------------------------------------------

/// `rate` tokens per second, up to `burst`.
#[derive(Debug)]
pub struct TokenBucket {
    rate: f64,
    burst: f64,
    tokens: f64,
    t: Instant,
}

impl TokenBucket {
    pub fn new(rate: f64, burst: f64) -> TokenBucket {
        TokenBucket {
            rate,
            burst,
            tokens: burst,
            t: Instant::now(),
        }
    }

    fn fill(&mut self) {
        let now = Instant::now();
        self.tokens = (self.tokens + (now - self.t).as_secs_f64() * self.rate).min(self.burst);
        self.t = now;
    }

    pub fn try_take(&mut self, n: f64) -> bool {
        self.fill();
        if self.tokens >= n {
            self.tokens -= n;
            true
        } else {
            false
        }
    }

    /// Take `n` (at most a burst) now, or how long to wait before trying again.
    fn take_or_wait(&mut self, n: f64) -> Option<Duration> {
        let n = n.min(self.burst);
        self.fill();
        if self.tokens >= n {
            self.tokens -= n;
            None
        } else {
            Some(Duration::from_secs_f64((n - self.tokens) / self.rate))
        }
    }
}

/// A bucket shared by tasks: `take` waits for room (a chunk larger than the burst passes slowly).
#[derive(Debug)]
pub struct SharedBucket(Mutex<TokenBucket>);

impl SharedBucket {
    pub fn new(rate: f64, burst: f64) -> SharedBucket {
        SharedBucket(Mutex::new(TokenBucket::new(rate, burst)))
    }

    pub fn try_take(&self, n: f64) -> bool {
        self.0.lock().unwrap().try_take(n)
    }

    pub async fn take(&self, n: f64) {
        loop {
            let wait = self.0.lock().unwrap().take_or_wait(n);
            match wait {
                None => return,
                Some(d) => tokio::time::sleep(d).await,
            }
        }
    }
}

/// Per-source buckets, at most `max` sources (the oldest is forgotten first).
pub struct SourceBuckets {
    rate: f64,
    burst: f64,
    max: usize,
    map: HashMap<String, TokenBucket>,
    order: VecDeque<String>,
}

impl SourceBuckets {
    pub fn new(rate: f64, burst: f64, max: usize) -> SourceBuckets {
        SourceBuckets {
            rate,
            burst,
            max,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn get(&mut self, src: &str) -> &mut TokenBucket {
        if !self.map.contains_key(src) {
            while self.map.len() >= self.max {
                match self.order.pop_front() {
                    Some(old) => {
                        self.map.remove(&old);
                    }
                    None => break,
                }
            }
            self.map
                .insert(src.to_string(), TokenBucket::new(self.rate, self.burst));
            self.order.push_back(src.to_string());
        }
        self.map.get_mut(src).unwrap()
    }

    pub fn try_take(&mut self, src: &str) -> bool {
        self.get(src).try_take(1.0)
    }
}

// -- wire ---------------------------------------------------------------------------------------

pub fn listen_transcript(nonce: &str, key: &str, relay_key: &str) -> Vec<u8> {
    let mut out = RELAY_CONTEXT.to_vec();
    out.extend_from_slice(format!("{nonce}|{key}|{relay_key}").as_bytes());
    out
}

/// "KEY@host:port" or "host:port" -> (key or None, "host:port").
pub fn parse_target(spec: &str) -> (Option<String>, String) {
    match spec.rsplit_once('@') {
        Some((k, a)) if !k.is_empty() => (Some(k.to_string()), a.to_string()),
        Some((_, a)) => (None, a.to_string()),
        None => (None, spec.to_string()),
    }
}

async fn send<W: AsyncWrite + Unpin>(w: &mut W, msg: &Value) -> std::io::Result<()> {
    let mut line = msg.to_string().into_bytes();
    line.push(b'\n');
    w.write_all(&line).await?;
    w.flush().await
}

/// One line, at most MAX_LINE bytes, as a JSON object.
async fn recv_line<R: AsyncBufRead + Unpin>(r: &mut R) -> Result<Map<String, Value>, String> {
    let mut buf = Vec::new();
    (&mut *r)
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut buf)
        .await
        .map_err(|e| e.to_string())?;
    if buf.is_empty() || buf.len() > MAX_LINE || buf.last() != Some(&b'\n') {
        return Err("relay: closed or oversize line".into());
    }
    match serde_json::from_slice(&buf) {
        Ok(Value::Object(m)) => Ok(m),
        _ => Err("relay: bad message".into()),
    }
}

async fn recv<R: AsyncBufRead + Unpin>(
    r: &mut R,
    timeout: Duration,
) -> Result<Map<String, Value>, String> {
    tokio::time::timeout(timeout, recv_line(r))
        .await
        .map_err(|_| "relay: timed out".to_string())?
}

fn field(m: &Map<String, Value>, k: &str) -> String {
    m.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

/// Copy `r` to `w` until EOF, the idle timeout or the shared byte budget runs out.
async fn pipe<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    mut r: R,
    mut w: W,
    bucket: Option<Arc<SharedBucket>>,
    idle: Duration,
    budget: Option<Arc<AtomicI64>>,
) {
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = match tokio::time::timeout(idle, r.read(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => n,
            _ => break,
        };
        if let Some(b) = &budget {
            if b.fetch_sub(n as i64, Ordering::Relaxed) - (n as i64) < 0 {
                break;
            }
        }
        if let Some(b) = &bucket {
            b.take(n as f64).await;
        }
        if w.write_all(&buf[..n]).await.is_err() || w.flush().await.is_err() {
            break;
        }
    }
    let _ = w.shutdown().await;
}

/// Both directions until either ends (then both close, as a closed socket does).
pub async fn splice<R1, W1, R2, W2>(
    a: (R1, W1),
    b: (R2, W2),
    bucket: Option<Arc<SharedBucket>>,
    idle: Duration,
    max_bytes: Option<i64>,
) where
    R1: AsyncRead + Unpin,
    W1: AsyncWrite + Unpin,
    R2: AsyncRead + Unpin,
    W2: AsyncWrite + Unpin,
{
    let budget = max_bytes.map(|n| Arc::new(AtomicI64::new(n)));
    let one = pipe(a.0, b.1, bucket.clone(), idle, budget.clone());
    let two = pipe(b.0, a.1, bucket, idle, budget);
    tokio::select! {
        _ = one => {}
        _ = two => {}
    }
}

type Half = (BufReader<OwnedReadHalf>, OwnedWriteHalf);

fn halves(s: TcpStream) -> Half {
    let (r, w) = s.into_split();
    (BufReader::with_capacity(MAX_LINE, r), w)
}

async fn dial(addr: &str) -> Result<Half, String> {
    let s = tokio::time::timeout(HANDSHAKE_TIMEOUT, TcpStream::connect(addr))
        .await
        .map_err(|_| format!("{addr}: timed out"))?
        .map_err(|e| format!("{addr}: {e}"))?;
    let _ = s.set_nodelay(true);
    Ok(halves(s))
}

// -- the relay (a public node with an open port) ------------------------------------------------

#[derive(Clone, Debug)]
pub struct Limits {
    pub max_listeners: usize,
    pub listeners_per_ip: usize,
    pub max_circuits: usize,
    pub circuits_per_listener: usize,
    pub bytes_per_s: f64,
    pub circuit_bytes: i64,
    pub idle: Duration,
    pub connects_per_s: f64,
    pub connect_burst: f64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_listeners: 256,
            listeners_per_ip: 4,
            max_circuits: 64,
            circuits_per_listener: 8,
            bytes_per_s: 8e6,
            circuit_bytes: 1 << 30,
            idle: Duration::from_secs(300),
            connects_per_s: 2.0,
            connect_burst: 10.0,
        }
    }
}

struct Registered {
    tx: mpsc::UnboundedSender<Value>,
    ip: IpAddr,
    id: u64,
}

type Accepted = (Half, oneshot::Sender<()>);

#[derive(Default)]
struct RelaySt {
    listeners: HashMap<String, Registered>,
    pending: HashMap<String, (String, oneshot::Sender<Accepted>)>,
    circuits: HashMap<String, usize>,
    open: usize,
}

pub struct RelayServer {
    ident: Arc<Identity>,
    limits: Limits,
    bucket: Arc<SharedBucket>,
    st: Mutex<RelaySt>,
    ip_buckets: Mutex<SourceBuckets>,
    next_id: AtomicU64,
    circuits_total: AtomicU64,
    refused: AtomicU64,
    pub addr: SocketAddr,
    task: Mutex<Option<JoinHandle<()>>>,
}

impl RelayServer {
    pub async fn start(
        ident: Arc<Identity>,
        bind: SocketAddr,
        limits: Limits,
    ) -> std::io::Result<Arc<RelayServer>> {
        let l = TcpListener::bind(bind).await?;
        let bucket = Arc::new(SharedBucket::new(
            limits.bytes_per_s,
            limits.bytes_per_s.max(CHUNK as f64),
        ));
        let ip_buckets = SourceBuckets::new(limits.connects_per_s, limits.connect_burst, 4096);
        let r = Arc::new(RelayServer {
            ident,
            limits,
            bucket,
            st: Mutex::new(RelaySt::default()),
            ip_buckets: Mutex::new(ip_buckets),
            next_id: AtomicU64::new(0),
            circuits_total: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            addr: l.local_addr()?,
            task: Mutex::new(None),
        });
        let me = Arc::downgrade(&r);
        let task = tokio::spawn(async move {
            loop {
                let Ok((s, peer)) = l.accept().await else {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                };
                let Some(me) = me.upgrade() else { return };
                tokio::spawn(async move { me.handle(s, peer).await });
            }
        });
        *r.task.lock().unwrap() = Some(task);
        Ok(r)
    }

    pub fn stop(&self) {
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
        self.st.lock().unwrap().listeners.clear();
    }

    /// Counts only: registered listeners, circuits open now and per listener at most, totals.
    pub fn summary(&self) -> Value {
        let st = self.st.lock().unwrap();
        json!({"listeners": st.listeners.len(), "open": st.open,
               "busiest": st.circuits.values().copied().max().unwrap_or(0),
               "circuits": self.circuits_total.load(Ordering::Relaxed),
               "refused": self.refused.load(Ordering::Relaxed), "port": self.addr.port()})
    }

    async fn handle(self: Arc<Self>, s: TcpStream, peer: SocketAddr) {
        let _ = s.set_nodelay(true);
        let (mut r, w) = halves(s);
        let msg = match recv(&mut r, HANDSHAKE_TIMEOUT).await {
            Ok(m) => m,
            Err(e) => return self.refuse(e, Some(w)).await,
        };
        let res = match s_op(&msg).as_str() {
            "listen" => self.listen(r, w, field(&msg, "key"), peer.ip()).await,
            "connect" => self.connect(r, w, field(&msg, "key"), peer.ip()).await,
            "accept" => self.accept(r, w, field(&msg, "id")).await,
            _ => Err(("relay: unknown op".to_string(), Some(w))),
        };
        if let Err((e, back)) = res {
            self.refuse(e, back).await;
        }
    }

    async fn refuse(&self, e: String, back: Option<OwnedWriteHalf>) {
        log::debug!("relay: {e}");
        self.refused.fetch_add(1, Ordering::Relaxed);
        if let Some(mut w) = back {
            let short: String = e.chars().take(200).collect();
            let _ = send(&mut w, &json!({"ok": false, "error": short})).await;
        }
    }
}

fn s_op(m: &Map<String, Value>) -> String {
    field(m, "op")
}

type OpResult = Result<(), (String, Option<OwnedWriteHalf>)>;

impl RelayServer {
    async fn listen(
        &self,
        mut r: BufReader<OwnedReadHalf>,
        mut w: OwnedWriteHalf,
        key: String,
        ip: IpAddr,
    ) -> OpResult {
        if !lanmesh::valid_key(&key) {
            return Err(("relay: key not accepted here".into(), Some(w)));
        }
        let nonce = hex::encode(rand::random::<[u8; 16]>());
        if send(&mut w, &json!({"nonce": nonce, "key": self.ident.key}))
            .await
            .is_err()
        {
            return Ok(());
        }
        let proof = match recv(&mut r, HANDSHAKE_TIMEOUT).await {
            Ok(p) => p,
            Err(e) => return Err((e, Some(w))),
        };
        if !lanmesh::verify(
            &key,
            &field(&proof, "sig"),
            &listen_transcript(&nonce, &key, &self.ident.key),
        ) {
            return Err(("relay: listen signature does not verify".into(), Some(w)));
        }
        let (tx, mut rx) = mpsc::unbounded_channel();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        {
            let mut st = self.st.lock().unwrap();
            if !st.listeners.contains_key(&key) {
                if st.listeners.len() >= self.limits.max_listeners {
                    return Err(("relay: full".into(), Some(w)));
                }
                if st.listeners.values().filter(|l| l.ip == ip).count()
                    >= self.limits.listeners_per_ip
                {
                    return Err((
                        "relay: too many listeners from this address".into(),
                        Some(w),
                    ));
                }
            }
            // the same key registered again: newest wins (the old sender drops, its task ends)
            st.listeners.insert(key.clone(), Registered { tx, ip, id });
        }
        if send(&mut w, &json!({"ok": true})).await.is_ok() {
            let mut buf = vec![0u8; MAX_LINE];
            loop {
                tokio::select! {
                    n = r.read(&mut buf) => match n {
                        Ok(n) if n > 0 => {}           // keepalive newlines
                        _ => break,
                    },
                    m = rx.recv() => match m {
                        Some(m) => if send(&mut w, &m).await.is_err() { break },
                        None => break,
                    },
                }
            }
        }
        let mut st = self.st.lock().unwrap();
        if st.listeners.get(&key).is_some_and(|l| l.id == id) {
            st.listeners.remove(&key);
        }
        Ok(())
    }

    async fn connect(
        &self,
        r: BufReader<OwnedReadHalf>,
        mut w: OwnedWriteHalf,
        key: String,
        ip: IpAddr,
    ) -> OpResult {
        if !self.ip_buckets.lock().unwrap().try_take(&ip.to_string()) {
            return Err(("relay: rate limited".into(), Some(w)));
        }
        let cid = hex::encode(rand::random::<[u8; 18]>());
        let (tx, rx) = oneshot::channel();
        {
            let mut st = self.st.lock().unwrap();
            let Some(l) = st.listeners.get(&key) else {
                return Err(("relay: no such listener".into(), Some(w)));
            };
            let ltx = l.tx.clone();
            if st.open >= self.limits.max_circuits
                || st.circuits.get(&key).copied().unwrap_or(0) >= self.limits.circuits_per_listener
            {
                return Err(("relay: circuit limit".into(), Some(w)));
            }
            if ltx.send(json!({"op": "incoming", "id": cid})).is_err() {
                return Err(("relay: no such listener".into(), Some(w)));
            }
            st.pending.insert(cid.clone(), (key.clone(), tx));
            st.open += 1;
            *st.circuits.entry(key.clone()).or_default() += 1;
        }
        let got = tokio::time::timeout(HANDSHAKE_TIMEOUT, rx).await;
        let res = match got {
            Ok(Ok(((br, bw), done))) => {
                if send(&mut w, &json!({"ok": true})).await.is_ok() {
                    self.circuits_total.fetch_add(1, Ordering::Relaxed);
                    splice(
                        (r, w),
                        (br, bw),
                        Some(self.bucket.clone()),
                        self.limits.idle,
                        Some(self.limits.circuit_bytes),
                    )
                    .await;
                }
                let _ = done.send(());
                Ok(())
            }
            _ => Err(("relay: the listener did not accept".to_string(), Some(w))),
        };
        let mut st = self.st.lock().unwrap();
        st.pending.remove(&cid);
        st.open -= 1;
        if let Some(n) = st.circuits.get_mut(&key) {
            *n -= 1;
            if *n == 0 {
                st.circuits.remove(&key);
            }
        }
        res
    }

    async fn accept(
        &self,
        r: BufReader<OwnedReadHalf>,
        w: OwnedWriteHalf,
        cid: String,
    ) -> OpResult {
        let entry = self.st.lock().unwrap().pending.remove(&cid);
        let Some((_, tx)) = entry else {
            return Err(("relay: unknown circuit".into(), Some(w)));
        };
        let (done_tx, done) = oneshot::channel();
        if tx.send(((r, w), done_tx)).is_err() {
            return Ok(());
        }
        let _ = done.await; // the connect side runs the splice
        Ok(())
    }
}

// -- behind NAT: keep a registration at a relay -------------------------------------------------

/// Registers this node's key at a relay and turns each incoming circuit into a local connection
/// to this node's own federation port (`local`).
pub struct RelayListener {
    ident: Arc<Identity>,
    relay_key: Option<String>,
    relay: String,
    local: String,
    keepalive: Duration,
    max_circuits: usize,
    open: Arc<AtomicUsize>,
    incoming: Mutex<TokenBucket>,
    pub refused: AtomicU64,
    pub registered: std::sync::atomic::AtomicBool,
    task: Mutex<Option<JoinHandle<()>>>,
}

impl RelayListener {
    pub fn start(
        ident: Arc<Identity>,
        relay: &str,
        local: &str,
        keepalive: Duration,
        max_circuits: usize,
        incoming_rate: f64,
    ) -> Arc<RelayListener> {
        let (relay_key, relay) = parse_target(relay);
        let l = Arc::new(RelayListener {
            ident,
            relay_key,
            relay,
            local: local.to_string(),
            keepalive,
            max_circuits,
            open: Arc::new(AtomicUsize::new(0)),
            incoming: Mutex::new(TokenBucket::new(incoming_rate, 2.0 * max_circuits as f64)),
            refused: AtomicU64::new(0),
            registered: std::sync::atomic::AtomicBool::new(false),
            task: Mutex::new(None),
        });
        let me = l.clone();
        let t = tokio::spawn(async move {
            let mut delay = 1.0f64;
            loop {
                match me.session().await {
                    Ok(()) => delay = 1.0,
                    Err(e) => log::info!("relay listener {}: {e}", me.relay),
                }
                me.registered.store(false, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                delay = (delay * 2.0).min(60.0);
            }
        });
        *l.task.lock().unwrap() = Some(t);
        l
    }

    pub fn stop(&self) {
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
    }

    pub fn summary(&self) -> Value {
        json!({"relay": self.relay, "registered": self.registered.load(Ordering::Relaxed),
               "open": self.open.load(Ordering::Relaxed), "refused": self.refused.load(Ordering::Relaxed)})
    }

    async fn session(self: &Arc<Self>) -> Result<(), String> {
        let (mut r, mut w) = dial(&self.relay).await?;
        send(&mut w, &json!({"op": "listen", "key": self.ident.key}))
            .await
            .map_err(|e| e.to_string())?;
        let ch = recv(&mut r, HANDSHAKE_TIMEOUT).await?;
        let Some(nonce) = ch.get("nonce") else {
            return Err(ch
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("relay refused")
                .to_string());
        };
        let rkey = field(&ch, "key");
        if self.relay_key.as_ref().is_some_and(|k| *k != rkey) {
            return Err("relay answered with another key".into());
        }
        let nonce = nonce
            .as_str()
            .map_or_else(|| nonce.to_string(), str::to_string);
        let sig = self
            .ident
            .sign(&listen_transcript(&nonce, &self.ident.key, &rkey));
        send(&mut w, &json!({"sig": sig}))
            .await
            .map_err(|e| e.to_string())?;
        if recv(&mut r, HANDSHAKE_TIMEOUT).await?.get("ok") != Some(&json!(true)) {
            return Err("relay refused the registration".into());
        }
        self.registered.store(true, Ordering::Relaxed);
        let mut tick = tokio::time::interval(self.keepalive);
        tick.tick().await;
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    w.write_all(b"\n").await.map_err(|e| e.to_string())?;
                }
                line = recv_line(&mut r) => {
                    let msg = match line {
                        Ok(m) => m,
                        Err(e) if e.contains("bad message") => continue,
                        Err(_) => return Err("relay closed the registration".into()),
                    };
                    if s_op(&msg) != "incoming" {
                        continue;
                    }
                    // the slot is taken here, before the task runs, so a burst cannot start any
                    // number of accepts
                    if self.open.load(Ordering::Relaxed) >= self.max_circuits
                        || !self.incoming.lock().unwrap().try_take(1.0)
                    {
                        self.refused.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    self.open.fetch_add(1, Ordering::Relaxed);
                    let me = self.clone();
                    let cid = field(&msg, "id");
                    tokio::spawn(async move {
                        me.accept(cid).await;
                        me.open.fetch_sub(1, Ordering::Relaxed);
                    });
                }
            }
        }
    }

    /// Splice one circuit; its slot in `open` was taken by the caller and is freed by it.
    async fn accept(&self, cid: String) {
        let relay = async {
            let (r, mut w) = dial(&self.relay).await?;
            send(&mut w, &json!({"op": "accept", "id": cid}))
                .await
                .map_err(|e| e.to_string())?;
            let local = dial(&self.local).await?;
            Ok::<_, String>(((r, w), local))
        };
        match relay.await {
            Ok((a, b)) => splice(a, b, None, Duration::from_secs(300), None).await,
            Err(e) => log::info!(
                "relay accept {}: {e}",
                cid.chars().take(6).collect::<String>()
            ),
        }
    }
}

// -- dialing a node through its relay -----------------------------------------------------------

/// (relay, key), the local address, its accept task
type Forwarder = ((String, String), String, JoinHandle<()>);

/// A local forwarder per (relay, key): gRPC dials 127.0.0.1:<port>, and every connection to it
/// becomes a circuit through the relay to that key. The TLS inside is end to end.
pub struct RelayDialer {
    max: usize,
    forwarders: Mutex<VecDeque<Forwarder>>,
    making: tokio::sync::Mutex<()>,
}

impl Default for RelayDialer {
    fn default() -> RelayDialer {
        RelayDialer::new(64)
    }
}

impl RelayDialer {
    pub fn new(max: usize) -> RelayDialer {
        RelayDialer {
            max,
            forwarders: Mutex::new(VecDeque::new()),
            making: tokio::sync::Mutex::new(()),
        }
    }

    pub fn address(&self, relay: &str, key: &str) -> Option<String> {
        self.forwarders
            .lock()
            .unwrap()
            .iter()
            .find(|(k, _, _)| k.0 == relay && k.1 == key)
            .map(|(_, a, _)| a.clone())
    }

    pub async fn forwarder(&self, relay: &str, key: &str) -> Result<String, String> {
        let _one = self.making.lock().await;
        if let Some(a) = self.address(relay, key) {
            return Ok(a);
        }
        let (_, addr) = parse_target(relay);
        let l = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| e.to_string())?;
        let local = l.local_addr().map_err(|e| e.to_string())?.to_string();
        let k = key.to_string();
        let task = tokio::spawn(async move {
            loop {
                let Ok((s, _)) = l.accept().await else {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                };
                let (addr, k) = (addr.clone(), k.clone());
                tokio::spawn(async move {
                    let _ = s.set_nodelay(true);
                    let circuit = async {
                        let (mut r, mut w) = dial(&addr).await?;
                        send(&mut w, &json!({"op": "connect", "key": k}))
                            .await
                            .map_err(|e| e.to_string())?;
                        let ok = recv(&mut r, HANDSHAKE_TIMEOUT).await?;
                        if ok.get("ok") != Some(&json!(true)) {
                            return Err(format!(
                                "relay refused the circuit: {}",
                                field(&ok, "error")
                            ));
                        }
                        Ok((r, w))
                    };
                    match circuit.await {
                        Ok(b) => splice(halves(s), b, None, Duration::from_secs(300), None).await,
                        Err(e) => log::info!(
                            "relay dial {} via {addr}: {e}",
                            k.chars().take(12).collect::<String>()
                        ),
                    }
                });
            }
        });
        let mut f = self.forwarders.lock().unwrap();
        f.push_back(((relay.to_string(), key.to_string()), local.clone(), task));
        while f.len() > self.max {
            if let Some((_, _, t)) = f.pop_front() {
                t.abort();
            }
        }
        Ok(local)
    }

    pub fn close(&self) {
        for (_, _, t) in self.forwarders.lock().unwrap().drain(..) {
            t.abort();
        }
    }
}

impl Drop for RelayDialer {
    fn drop(&mut self) {
        self.close();
    }
}
