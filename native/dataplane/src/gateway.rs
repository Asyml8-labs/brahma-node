// SPDX-License-Identifier: AGPL-3.0-only
//! Gateway: the LAN members of a site reach a far peer through their leader's session (ported
//! from brahma/gateway.py).
//!
//! A far peer (a node behind NAT reached through a relay, or any allowlisted internet peer) holds
//! a federation session with the leader of a site: the leader's owner allowlisted its key, and it
//! allowlisted the leader's key. The site's other LAN members hold no session with it, and need
//! none. A member sends a call meant for the far peer to the leader's LAN port, with the far
//! peer's node id in the `brahma-via` header (client.rs VIA_HEADER); this process forwards the
//! call over the leader's own pinned channel to that peer, with the session the peer issued the
//! leader (federation.rs keeps both), and the answer back.
//!
//! ```text
//! member --LAN port (mesh key)--> leader --pinned TLS, leader's session--> far peer
//! ```
//!
//! What this keeps:
//!
//! * TLS pinned to keys. The far leg is the leader's own channel, pinned to the certificate bound
//!   to the key the leader allowlisted. The LAN leg is the LAN port, which only mesh-key holders
//!   reach (server.rs refuses the header on the federation port).
//! * Allowlisted keys only. The far peer sees every forwarded call under the leader's session:
//!   its session gate applies the leader's key budget and the methods its owner gave that key,
//!   and its Control filters apply as for any call from the leader. The leader vouches for its
//!   LAN, as a far site's members are keyed under their leader for reputation.
//! * The owner's trust decisions. A member still treats the far peer as untrusted (it never met
//!   its key), so its privacy mode and share cap decide what it sends; trust is never inherited
//!   from the leader.
//! * Bounded forwarding. Only the calls a member needs to use a host's experts are forwarded
//!   (DispatchExpertBatch, FetchExpert, and Control only for server.rs GATEWAY_OPS: server.rs
//!   refuses the rest before they reach this module); only to a peer this node holds sessions
//!   with both ways; never to a public-pool peer; never to a gateway again (the forwarded call
//!   carries no `brahma-via`, and a federation port drops it anyway); no call runs longer than
//!   MAX_CALL.
//!
//! One session and one pair of relay circuits serve the whole site, whatever its size: gRPC
//! multiplexes every member's calls over the leader's channel. The counts (forwarded, refused,
//! failed, by method) are in Control `expertd_status` / control op `status` as `gateway`.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{Stream, StreamExt};
use rustls_pki_types::CertificateDer;
use serde_json::{json, Value};
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

use crate::bridge::Call;
use crate::client::{Trust, VIA_HEADER};
use crate::discovery::now_s;
use crate::federation::Federation;
use crate::membership::Membership;
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::SESSION_HEADER;

/// A forwarded call without a deadline gets this one, and none gets a longer one.
pub const MAX_CALL: Duration = Duration::from_secs(600);

pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<pb::ExpertChunk, Status>> + Send>>;

#[derive(Default)]
struct Counts {
    forwarded: u64,
    refused: u64,
    failed: u64,
    by_method: BTreeMap<String, u64>,
}

/// Where a call for a far peer goes: its pinned address, the certificate pinned there, and the
/// session that peer issued this node.
#[derive(Clone, Debug)]
pub struct Target {
    pub address: String,
    pub cert: CertificateDer<'static>,
    pub session: String,
}

/// The forwarding counts. Calls go out on the node's own pinned channel to the far peer
/// (Membership::channel), the one its expert calls and store use: one relay circuit per peer.
#[derive(Default)]
pub struct Gateway {
    counts: Arc<Mutex<Counts>>,
}

/// The far peer `nid` this node forwards a LAN member's call to: a federated peer it admitted,
/// whose admission has not lapsed, not in the public pool, with sessions both ways, at the
/// address this node pinned for its key.
pub fn target(fed: Option<&Federation>, nid: i64) -> Result<Target, String> {
    let fed = fed.ok_or("federation is off on this node")?;
    let not_federated = || format!("node {nid} is not a federated peer of this node");
    let admitted = fed.admitted();
    let m = admitted.get(&nid).ok_or_else(not_federated)?;
    if m.get("expires").and_then(Value::as_f64).unwrap_or(0.0) <= now_s() {
        return Err(not_federated());
    }
    if crate::canon::truthy(m.get("public")) {
        return Err(format!(
            "node {nid} is in the public pool; it is not reached through a gateway"
        ));
    }
    let key = m.get("key").and_then(Value::as_str).unwrap_or("");
    if !fed.mutual(key) {
        return Err(format!("node {nid}: no session both ways"));
    }
    let host = m.get("host").and_then(Value::as_str).unwrap_or("");
    let port = m.get("port").and_then(Value::as_u64).unwrap_or(0);
    let address = format!("{host}:{port}");
    match fed.pinned_key(&address, key) {
        Some((cert, Some(session))) => Ok(Target {
            address,
            cert,
            session,
        }),
        _ => Err(format!("node {nid} has no pinned channel from this node")),
    }
}

/// How long a forwarded call may run: what the member's deadline (`grpc-timeout`) leaves of it,
/// at most MAX_CALL.
pub fn deadline(call: &Call) -> Duration {
    call.header("grpc-timeout")
        .and_then(grpc_timeout)
        .map_or(MAX_CALL, |d| d.min(MAX_CALL))
}

/// A `grpc-timeout` value: at most 8 digits and a unit (H, M, S, m, u, n).
pub fn grpc_timeout(v: &str) -> Option<Duration> {
    if v.len() < 2 || v.len() > 9 {
        return None;
    }
    let (digits, unit) = v.split_at(v.len() - 1);
    if !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    Some(match unit {
        "H" => Duration::from_secs(n * 3600),
        "M" => Duration::from_secs(n * 60),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    })
}

fn method_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

impl Gateway {
    /// `{forwarded, refused, failed, by_method}`: LAN members' calls this node forwarded.
    pub fn summary(&self) -> Value {
        let c = self.counts.lock().unwrap();
        json!({"forwarded": c.forwarded, "refused": c.refused, "failed": c.failed,
               "by_method": c.by_method})
    }

    /// The far peer `call` names; PERMISSION_DENIED (and counted as refused) when this node does
    /// not forward to it.
    fn route(&self, fed: Option<&Federation>, call: &Call) -> Result<Target, Status> {
        let found = call
            .header(VIA_HEADER)
            .unwrap_or("")
            .parse::<i64>()
            .map_err(|_| "the brahma-via header is not a node id".to_string())
            .and_then(|nid| target(fed, nid));
        let t = match found {
            Ok(t) => t,
            Err(e) => {
                self.counts.lock().unwrap().refused += 1;
                return Err(Status::permission_denied(format!("gateway: {e}")));
            }
        };
        Ok(t)
    }

    /// The far peer and this node's pinned channel to it.
    fn open(&self, m: &Membership, call: &Call) -> Result<(Target, Trust, Channel), Status> {
        let t = self.route(m.federation().as_deref(), call)?;
        let trust = Trust::Pinned {
            cert: t.cert.clone(),
            session: Some(t.session.clone()),
        };
        let ch = m
            .channel(&t.address, &trust)
            .map_err(|e| Status::unavailable(format!("gateway: {}: {e}", t.address)))?;
        Ok((t, trust, ch))
    }

    fn client(ch: Channel) -> ClusterMeshServiceClient<Channel> {
        ClusterMeshServiceClient::new(ch)
            .max_decoding_message_size(crate::expertd::MAX_MESSAGE)
            .max_encoding_message_size(crate::expertd::MAX_MESSAGE)
    }

    /// `msg` for the far peer: this node's session with it and the member's deadline, nothing
    /// else of the member's headers.
    fn request<T>(t: &Target, d: Duration, msg: T) -> Result<Request<T>, Status> {
        let mut r = Request::new(msg);
        let s: MetadataValue<_> = t
            .session
            .parse()
            .map_err(|_| Status::internal("gateway: the session token is not a header value"))?;
        r.metadata_mut().insert(SESSION_HEADER, s);
        r.set_timeout(d);
        Ok(r)
    }

    fn counted(&self, method: &str) {
        let mut c = self.counts.lock().unwrap();
        c.forwarded += 1;
        *c.by_method
            .entry(method_of(method).to_string())
            .or_insert(0) += 1;
    }

    /// A failed forward: counted, and a far peer that went away loses its channel (a restarted
    /// peer listens anew).
    fn failed(&self, m: &Membership, t: &Target, trust: &Trust, s: Status) -> Status {
        self.counts.lock().unwrap().failed += 1;
        if s.code() == tonic::Code::Unavailable {
            m.forget_channel(&t.address, trust);
        }
        s
    }

    async fn unary<T, R, F, Fut>(
        &self,
        m: &Membership,
        call: &Call,
        method: &str,
        msg: T,
        send: F,
    ) -> Result<Response<R>, Status>
    where
        F: FnOnce(ClusterMeshServiceClient<Channel>, Request<T>) -> Fut,
        Fut: std::future::Future<Output = Result<Response<R>, Status>>,
    {
        let (t, trust, ch) = self.open(m, call)?;
        self.counted(method);
        let d = deadline(call);
        let r = Self::request(&t, d, msg)?;
        match tokio::time::timeout(d, send(Self::client(ch), r)).await {
            Ok(Ok(r)) => Ok(Response::new(r.into_inner())),
            Ok(Err(s)) => Err(self.failed(m, &t, &trust, s)),
            Err(_) => Err(self.failed(
                m,
                &t,
                &trust,
                Status::deadline_exceeded("gateway: deadline"),
            )),
        }
    }

    /// DispatchExpertBatch for a far peer.
    pub async fn dispatch(
        &self,
        m: &Membership,
        call: &Call,
        batch: pb::ExpertBatch,
    ) -> Result<Response<pb::ExpertBatchResult>, Status> {
        self.unary(
            m,
            call,
            "DispatchExpertBatch",
            batch,
            |mut c, r| async move { c.dispatch_expert_batch(r).await },
        )
        .await
    }

    /// Control (server.rs GATEWAY_OPS only) for a far peer.
    pub async fn control(
        &self,
        m: &Membership,
        call: &Call,
        msg: pb::ControlRequest,
    ) -> Result<Response<pb::ControlResponse>, Status> {
        self.unary(m, call, "Control", msg, |mut c, r| async move {
            c.control(r).await
        })
        .await
    }

    /// FetchExpert for a far peer: its chunks as they come, the whole stream within the deadline.
    pub async fn fetch(
        &self,
        m: &Membership,
        call: &Call,
        req: pb::ExpertRef,
    ) -> Result<Response<ChunkStream>, Status> {
        let (t, trust, ch) = self.open(m, call)?;
        self.counted("FetchExpert");
        let d = deadline(call);
        let end = tokio::time::Instant::now() + d;
        let r = Self::request(&t, d, req)?;
        let inner = match tokio::time::timeout_at(end, Self::client(ch).fetch_expert(r)).await {
            Ok(Ok(r)) => r.into_inner(),
            Ok(Err(s)) => return Err(self.failed(m, &t, &trust, s)),
            Err(_) => {
                return Err(self.failed(
                    m,
                    &t,
                    &trust,
                    Status::deadline_exceeded("gateway: deadline"),
                ))
            }
        };
        let counts = self.counts.clone();
        let chunks = futures::stream::unfold(Some(inner), move |st| {
            let counts = counts.clone();
            async move {
                let mut inner = st?;
                let item = match tokio::time::timeout_at(end, inner.next()).await {
                    Ok(None) => return None,
                    Ok(Some(Ok(c))) => return Some((Ok(c), Some(inner))),
                    Ok(Some(Err(s))) => s,
                    Err(_) => Status::deadline_exceeded("gateway: deadline"),
                };
                counts.lock().unwrap().failed += 1;
                Some((Err(item), None))
            }
        });
        Ok(Response::new(Box::pin(chunks) as ChunkStream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Listener;
    use tonic::metadata::MetadataMap;

    fn call(timeout: Option<&str>) -> Call {
        let mut md = MetadataMap::new();
        if let Some(t) = timeout {
            md.insert("grpc-timeout", t.parse().unwrap());
        }
        Call {
            listener: Listener::Lan,
            peer: None,
            metadata: md,
        }
    }

    #[test]
    fn deadlines_follow_the_member_up_to_the_cap() {
        assert_eq!(grpc_timeout("5S"), Some(Duration::from_secs(5)));
        assert_eq!(grpc_timeout("250m"), Some(Duration::from_millis(250)));
        assert_eq!(grpc_timeout("2H"), Some(Duration::from_secs(7200)));
        for bad in ["", "S", "5", "5x", "-5S", "123456789S", "1.5S"] {
            assert_eq!(grpc_timeout(bad), None, "{bad}");
        }
        assert_eq!(deadline(&call(Some("30S"))), Duration::from_secs(30));
        assert_eq!(deadline(&call(Some("1H"))), MAX_CALL);
        assert_eq!(deadline(&call(None)), MAX_CALL);
        assert_eq!(deadline(&call(Some("junk"))), MAX_CALL);
    }

    #[test]
    fn nothing_is_forwarded_without_federation_or_a_node_id() {
        let gw = Gateway::default();
        assert!(target(None, 9).unwrap_err().contains("federation is off"));
        let mut c = call(None);
        c.metadata.insert(VIA_HEADER, "nine".parse().unwrap());
        let e = gw.route(None, &c).unwrap_err();
        assert_eq!(e.code(), tonic::Code::PermissionDenied);
        assert!(e.message().contains("not a node id"), "{e:?}");
        c.metadata.insert(VIA_HEADER, "9".parse().unwrap());
        assert!(gw.route(None, &c).is_err());
        assert_eq!(
            gw.summary(),
            json!({"forwarded": 0, "refused": 2, "failed": 0, "by_method": {}})
        );
    }
}
