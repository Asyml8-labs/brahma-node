// SPDX-License-Identifier: AGPL-3.0-only
//! The QUIC transport: one QUIC connection per peer, one bidirectional stream per request,
//! length-delimited protobuf on the stream (the same `ExpertBatch` / `ExpertBatchResult`
//! messages gRPC carries), mutual TLS 1.3 with the mesh CA through rustls, ALPN `brahma-q1`.
//!
//! Why not gRPC over HTTP/3 (tonic-h3): see the PR description. In short, `tonic-h3` is a 0.0.x
//! crate with one maintainer that pins its own h3/tonic versions, HTTP/3 framing adds a QPACK
//! header block and a DATA frame per message that buys nothing between two copies of this code,
//! and only brahma-expertd and this client ever speak this transport: Python peers keep HTTP/2.
//!
//! Frames, both little-endian:
//!   request  = kind:u8 (1 = DispatchExpertBatch) | len:u32 | protobuf
//!   response = code:u8 (0 = OK, else a gRPC status code) | len:u32 | protobuf (OK) or UTF-8 text
//!
//! 0-RTT is never used: the server accepts no early data and the client never sends it (an
//! expert call is a pure function, but a replayed one still costs the host compute).

use std::collections::HashMap;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prost::Message;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Connection, Endpoint, ServerConfig, TransportConfig, VarInt};

use crate::meshca::{Material, TLS_NAME};
use crate::pb;
use crate::server::Engine;
use crate::tls;

pub const KIND_DISPATCH: u8 = 1;
pub const MAX_FRAME: usize = 100 * 1024 * 1024;
/// Request bytes the server holds at once for one connection (frames being read or computed),
/// whatever their declared lengths: a peer that opens many streams and declares large frames
/// only holds what it actually sent, and no more than this.
pub const CONN_FRAME_BYTES: usize = 256 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

/// Frame bytes held for one connection (or one client call).
pub struct FrameBytes {
    used: AtomicUsize,
    cap: usize,
}

impl FrameBytes {
    pub fn new(cap: usize) -> Arc<FrameBytes> {
        Arc::new(FrameBytes {
            used: AtomicUsize::new(0),
            cap,
        })
    }
}

/// What one frame holds of its connection's FrameBytes, given back on drop.
pub struct Held {
    fb: Arc<FrameBytes>,
    n: usize,
}

impl Held {
    fn add(&mut self, n: usize) -> bool {
        let prev = self.fb.used.fetch_add(n, Ordering::AcqRel);
        self.n += n;
        prev.saturating_add(n) <= self.fb.cap
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.fb.used.fetch_sub(self.n, Ordering::AcqRel);
    }
}

#[derive(Debug)]
pub enum QuicError {
    /// no connection could be made (UDP blocked, no listener, handshake refused)
    Connect(String),
    /// the connection or stream failed mid-call
    Stream(String),
    /// the server answered with an error status
    Remote(u8, String),
}

impl std::fmt::Display for QuicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuicError::Connect(e) => write!(f, "QUIC connect: {e}"),
            QuicError::Stream(e) => write!(f, "QUIC stream: {e}"),
            QuicError::Remote(c, m) => write!(f, "QUIC status {c}: {m}"),
        }
    }
}
impl std::error::Error for QuicError {}

fn transport() -> Arc<TransportConfig> {
    let mut t = TransportConfig::default();
    t.keep_alive_interval(Some(Duration::from_secs(5)));
    t.max_idle_timeout(Some(VarInt::from_u32(30_000).into()));
    t.max_concurrent_bidi_streams(VarInt::from_u32(1024));
    t.stream_receive_window(VarInt::from_u32(16 << 20));
    t.receive_window(VarInt::from_u32(64 << 20));
    t.send_window(64 << 20);
    Arc::new(t)
}

pub fn server_endpoint(
    addr: SocketAddr,
    m: &Material,
) -> Result<(Endpoint, SocketAddr), Box<dyn std::error::Error + Send + Sync>> {
    let mut rcfg = tls::lan_server(m, tls::ALPN_QUIC)?;
    rcfg.max_early_data_size = 0; // no 0-RTT
    let mut cfg = ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(rcfg)?));
    cfg.transport_config(transport());
    let ep = Endpoint::server(cfg, addr)?;
    let bound = ep.local_addr()?;
    Ok((ep, bound))
}

/// One frame. The body is gathered as QUIC delivers it (nothing is allocated from the declared
/// length alone), each piece counted against `fb` first, then joined once at its full length:
/// the one copy `read_exact` into a buffer of that length made.
async fn read_frame(
    r: &mut quinn::RecvStream,
    fb: &Arc<FrameBytes>,
) -> Result<(u8, Vec<u8>, Held), String> {
    let mut head = [0u8; 5];
    r.read_exact(&mut head).await.map_err(|e| e.to_string())?;
    let len = u32::from_le_bytes(head[1..5].try_into().unwrap()) as usize;
    if len > MAX_FRAME {
        return Err(format!("frame of {len} bytes is over the limit"));
    }
    let mut held = Held {
        fb: fb.clone(),
        n: 0,
    };
    let mut pieces = Vec::new();
    let mut got = 0;
    while got < len {
        let c = r
            .read_chunk(len - got, true)
            .await
            .map_err(|e| e.to_string())?
            .ok_or("the stream ended inside a frame")?;
        if !held.add(c.bytes.len()) {
            return Err("over the connection's frame bytes".into());
        }
        got += c.bytes.len();
        pieces.push(c.bytes);
    }
    let body = match pieces.len() {
        1 => Vec::from(pieces.pop().unwrap()),
        _ => {
            let mut b = Vec::with_capacity(len);
            for p in &pieces {
                b.extend_from_slice(p);
            }
            b
        }
    };
    Ok((head[0], body, held))
}

async fn write_frame(w: &mut quinn::SendStream, tag: u8, body: &[u8]) -> Result<(), String> {
    let mut head = [0u8; 5];
    head[0] = tag;
    head[1..5].copy_from_slice(&(body.len() as u32).to_le_bytes());
    w.write_all(&head).await.map_err(|e| e.to_string())?;
    w.write_all(body).await.map_err(|e| e.to_string())?;
    w.finish().map_err(|e| e.to_string())
}

async fn serve_stream(
    engine: Arc<Engine>,
    call: Arc<crate::bridge::Call>,
    fb: Arc<FrameBytes>,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
) {
    // `_held` keeps the request's bytes counted until the reply is written
    let (code, body, _held) = match read_frame(&mut recv, &fb).await {
        Ok((KIND_DISPATCH, body, held)) => {
            let (code, out) = match pb::ExpertBatch::decode(&body[..]) {
                Ok(batch) => match engine.dispatch(batch, &call).await {
                    Ok(r) => (0u8, r.encode_to_vec()),
                    Err(s) => (s.code() as u8, s.message().as_bytes().to_vec()),
                },
                Err(e) => (
                    tonic::Code::InvalidArgument as u8,
                    e.to_string().into_bytes(),
                ),
            };
            (code, out, held)
        }
        Ok((k, _, held)) => (
            tonic::Code::Unimplemented as u8,
            format!("request kind {k}").into_bytes(),
            held,
        ),
        Err(_) => return,
    };
    let _ = write_frame(&mut send, code, &body).await;
}

/// Accept connections until the endpoint closes. The TLS handshake (mesh-CA client certificate
/// required) is the only authentication, as on the HTTP/2 LAN port.
pub async fn serve(ep: Endpoint, engine: Arc<Engine>) {
    while let Some(incoming) = ep.accept().await {
        let engine = engine.clone();
        tokio::spawn(async move {
            let Ok(conn) = incoming.await else { return };
            let fb = FrameBytes::new(CONN_FRAME_BYTES);
            // items not hosted here go to the node as a LAN member's call from this address
            let call = Arc::new(crate::bridge::Call {
                listener: crate::server::Listener::Lan,
                peer: Some(conn.remote_address()),
                metadata: Default::default(),
            });
            loop {
                match conn.accept_bi().await {
                    Ok((send, recv)) => {
                        tokio::spawn(serve_stream(
                            engine.clone(),
                            call.clone(),
                            fb.clone(),
                            send,
                            recv,
                        ));
                    }
                    Err(_) => return,
                }
            }
        });
    }
}

pub struct Client {
    endpoint: Mutex<Option<Endpoint>>,
    config: Option<ClientConfig>,
    conns: Mutex<HashMap<String, Connection>>,
}

impl Client {
    /// Without mesh material there is no QUIC (it is mTLS only); calls then return Connect errors.
    pub fn new(m: Option<&Material>) -> Result<Client, Box<dyn std::error::Error + Send + Sync>> {
        let Some(m) = m else {
            return Ok(Client {
                endpoint: Mutex::new(None),
                config: None,
                conns: Mutex::new(HashMap::new()),
            });
        };
        let rcfg = tls::lan_client(m, tls::ALPN_QUIC)?;
        let mut cfg = ClientConfig::new(Arc::new(QuicClientConfig::try_from(rcfg)?));
        cfg.transport_config(transport());
        Ok(Client {
            endpoint: Mutex::new(None),
            config: Some(cfg),
            conns: Mutex::new(HashMap::new()),
        })
    }

    /// The client endpoint, made on first use (it needs a running Tokio runtime).
    fn endpoint(&self) -> Result<Endpoint, QuicError> {
        let mut ep = self.endpoint.lock().unwrap();
        if ep.is_none() {
            let e = Endpoint::client("[::]:0".parse().unwrap())
                .or_else(|_| Endpoint::client("0.0.0.0:0".parse().unwrap()))
                .map_err(|e| QuicError::Connect(e.to_string()))?;
            *ep = Some(e);
        }
        Ok(ep.as_ref().unwrap().clone())
    }

    async fn connection(&self, addr: &str) -> Result<Connection, QuicError> {
        if let Some(c) = self.conns.lock().unwrap().get(addr) {
            if c.close_reason().is_none() {
                return Ok(c.clone());
            }
        }
        let cfg = self
            .config
            .clone()
            .ok_or_else(|| QuicError::Connect("no mesh key".into()))?;
        let sock: SocketAddr = addr
            .to_socket_addrs()
            .map_err(|e| QuicError::Connect(e.to_string()))?
            .next()
            .ok_or_else(|| QuicError::Connect(format!("{addr}: no address")))?;
        let ep = self.endpoint()?;
        let connecting = ep
            .connect_with(cfg, sock, TLS_NAME)
            .map_err(|e| QuicError::Connect(e.to_string()))?;
        let conn = tokio::time::timeout(CONNECT_TIMEOUT, connecting)
            .await
            .map_err(|_| QuicError::Connect("handshake timed out".into()))?
            .map_err(|e| QuicError::Connect(e.to_string()))?;
        {
            let mut conns = self.conns.lock().unwrap();
            // a peer that restarted on a new port leaves a closed connection behind
            conns.retain(|_, c| c.close_reason().is_none());
            conns.insert(addr.to_string(), conn.clone());
        }
        Ok(conn)
    }

    pub async fn dispatch(
        &self,
        addr: &str,
        batch: &pb::ExpertBatch,
    ) -> Result<pb::ExpertBatchResult, QuicError> {
        let conn = self.connection(addr).await?;
        let (mut send, mut recv) = match conn.open_bi().await {
            Ok(s) => s,
            Err(e) => {
                self.conns.lock().unwrap().remove(addr);
                return Err(QuicError::Stream(e.to_string()));
            }
        };
        write_frame(&mut send, KIND_DISPATCH, &batch.encode_to_vec())
            .await
            .map_err(QuicError::Stream)?;
        let (code, body, _) = read_frame(&mut recv, &FrameBytes::new(MAX_FRAME))
            .await
            .map_err(QuicError::Stream)?;
        if code != 0 {
            return Err(QuicError::Remote(
                code,
                String::from_utf8_lossy(&body).into_owned(),
            ));
        }
        pb::ExpertBatchResult::decode(&body[..]).map_err(|e| QuicError::Stream(e.to_string()))
    }
}
