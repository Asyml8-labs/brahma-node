// SPDX-License-Identifier: AGPL-3.0-only
//! The loopback bridge to the Python node: TEMPORARY, phase 1 of the Rust node runtime.
//!
//! brahma-expertd owns the node's gRPC ports (LAN and federation). Everything it does not serve
//! natively yet (Control ops other than `expertd_status`, VertexBlock, the store RPCs, expert
//! items it does not host) goes to the Python node over ONE loopback gRPC
//! channel, after the trust gate here (server.rs, expertd.rs) has passed the call. The bridge
//! shrinks with every phase of the port and is deleted in phase 6.
//!
//! Why loopback gRPC: it keeps gRPC's own framing, deadlines, cancellation, streaming and status
//! codes, and Python serves it with the handlers it already has; no second wire format. The
//! channel is authenticated with a per-process secret: every call carries `brahma-bridge`, the
//! HMAC of the control channel's secret (which reached this process on its stdin), and the
//! Python side refuses any call without it. The node tells expertd where it listens with the
//! control op `bridge` (control.rs).
//!
//! What crosses with each call: the caller's own metadata (session token, model header,
//! deadline) minus the bridge's names, which a caller can never set, plus `brahma-peer` (the
//! caller's address, as gRPC's `context.peer()` writes it) and `brahma-listener` (`lan` or
//! `federation`). A LAN call that names a far peer (`brahma-via`) is forwarded by gateway.rs and
//! never bridged, and the header is dropped from every bridged call.

use std::net::SocketAddr;

use hmac::{Hmac, Mac};
use sha2::Sha256;
use tonic::metadata::{MetadataMap, MetadataValue};
use tonic::transport::{Channel, Endpoint};

use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::{Engine, Listener};

pub const BRIDGE_HEADER: &str = "brahma-bridge";
pub const PEER_HEADER: &str = "brahma-peer";
pub const LISTENER_HEADER: &str = "brahma-listener";
pub const VIA_HEADER: &str = "brahma-via";
/// The Ed25519 key (hex) of a federation caller's live session, set by this process only
pub const SESSION_KEY_HEADER: &str = "brahma-session-key";
pub const MODEL_HEADER: &str = "x-brahma-model";
/// `brahma-listener` of this process's own calls to the node (Bridge::own).
pub const OWN_LISTENER: &str = "expertd";
/// Control ops the node takes from this process only (Bridge::own); the ports refuse them.
pub const OWN_OPS_PREFIX: &str = "front_";
/// What the bridge token's HMAC covers (brahma/expertd.py BRIDGE_LABEL).
pub const BRIDGE_LABEL: &[u8] = b"brahma-expertd bridge v1";
/// The largest message either way: the LAN port's limit.
const MAX_MESSAGE: usize = crate::expertd::MAX_MESSAGE;

/// `HMAC-SHA256(secret, BRIDGE_LABEL)`, hex: what every bridged call carries.
pub fn token(secret: &[u8]) -> String {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(secret).expect("HMAC takes any key");
    m.update(BRIDGE_LABEL);
    hex::encode(m.finalize().into_bytes())
}

/// The client end: a lazily connected channel to the node's loopback bridge port.
#[derive(Clone)]
pub struct Bridge {
    pub channel: Channel,
    token: MetadataValue<tonic::metadata::Ascii>,
}

impl Bridge {
    /// A bridge to `addr`, which must be loopback: the node's port on this machine.
    pub fn new(addr: SocketAddr, token: &str) -> Result<Bridge, String> {
        if !addr.ip().is_loopback() {
            return Err(format!("the bridge address must be loopback, not {addr}"));
        }
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .map_err(|e| e.to_string())?
            .tcp_nodelay(true)
            .http2_adaptive_window(true)
            .connect_lazy();
        let token = token.parse().map_err(|_| "bad bridge token".to_string())?;
        Ok(Bridge { channel, token })
    }

    pub fn client(&self) -> ClusterMeshServiceClient<Channel> {
        ClusterMeshServiceClient::new(self.channel.clone())
            .max_decoding_message_size(MAX_MESSAGE)
            .max_encoding_message_size(MAX_MESSAGE)
    }

    /// `msg` as the node's port sees it: the caller's metadata and who called.
    pub fn request<T>(&self, call: &Call, msg: T) -> tonic::Request<T> {
        let mut r = tonic::Request::new(msg);
        let mut md = self.metadata(call);
        // the message is encoded again here, uncompressed
        md.remove("grpc-encoding");
        md.remove("grpc-accept-encoding");
        *r.metadata_mut() = md;
        r
    }

    /// A call this process makes to the node itself (membership.rs: what changed, a LAN join's
    /// account check and mesh key): the bridge token and `brahma-listener: expertd`, which no
    /// caller of the node's ports can send (their bridge headers are replaced above), so the node
    /// takes its `front_*` ops from this process only.
    pub fn own<T>(&self, msg: T) -> tonic::Request<T> {
        let mut r = tonic::Request::new(msg);
        r.metadata_mut().insert(BRIDGE_HEADER, self.token.clone());
        r.metadata_mut()
            .insert(LISTENER_HEADER, MetadataValue::from_static(OWN_LISTENER));
        r
    }

    /// The headers of a bridged call.
    pub fn metadata(&self, call: &Call) -> MetadataMap {
        let mut md = call.metadata.clone();
        for k in [
            BRIDGE_HEADER,
            PEER_HEADER,
            LISTENER_HEADER,
            SESSION_KEY_HEADER,
            VIA_HEADER,
        ] {
            md.remove(k);
        }
        md.insert(BRIDGE_HEADER, self.token.clone());
        if let Some(p) = call.peer.map(grpc_peer) {
            if let Ok(v) = p.parse() {
                md.insert(PEER_HEADER, v);
            }
        }
        md.insert(
            LISTENER_HEADER,
            MetadataValue::from_static(match call.listener {
                Listener::Federation => "federation",
                _ => "lan",
            }),
        );
        md
    }
}

/// Who called, on which listener, with which metadata: what a bridged call carries.
#[derive(Clone, Debug)]
pub struct Call {
    pub listener: Listener,
    pub peer: Option<SocketAddr>,
    pub metadata: MetadataMap,
}

impl Call {
    pub fn of<T>(listener: Listener, req: &tonic::Request<T>) -> Call {
        Call {
            listener,
            peer: req.remote_addr(),
            metadata: req.metadata().clone(),
        }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.metadata.get(name).and_then(|v| v.to_str().ok())
    }
}

/// An address as gRPC's `context.peer()` writes it: "ipv4:1.2.3.4:5678", "ipv6:[::1]:5678".
pub fn grpc_peer(a: SocketAddr) -> String {
    match a {
        SocketAddr::V4(v) => format!("ipv4:{v}"),
        SocketAddr::V6(v) => format!("ipv6:[{}]:{}", v.ip(), v.port()),
    }
}

/// One of this process's own calls to the node (`Bridge::own`): its JSON answer, or why not.
pub async fn ask(
    engine: &Engine,
    op: &str,
    payload: &serde_json::Value,
    timeout: std::time::Duration,
) -> Result<serde_json::Value, String> {
    let b = engine
        .bridge()
        .ok_or_else(|| "the node's bridge is not up yet".to_string())?;
    let req = crate::pb::ControlRequest {
        op: op.into(),
        json: payload.to_string(),
    };
    let r = tokio::time::timeout(timeout, b.client().control(b.own(req)))
        .await
        .map_err(|_| format!("{op}: the node did not answer"))?
        .map_err(|e| format!("{op}: {}", e.message()))?
        .into_inner();
    if !r.ok {
        return Err(r.error);
    }
    if r.json.is_empty() {
        return Ok(serde_json::Value::Null);
    }
    serde_json::from_str(&r.json).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peers_are_written_as_grpc_does() {
        assert_eq!(
            grpc_peer("1.2.3.4:5678".parse().unwrap()),
            "ipv4:1.2.3.4:5678"
        );
        assert_eq!(grpc_peer("[::1]:80".parse().unwrap()), "ipv6:[::1]:80");
    }

    #[test]
    fn a_caller_cannot_set_the_bridge_headers() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _g = rt.enter(); // connect_lazy needs a runtime
        let b = Bridge::new("127.0.0.1:9".parse().unwrap(), &token(b"0123456789abcdef")).unwrap();
        let mut md = MetadataMap::new();
        md.insert(BRIDGE_HEADER, "forged".parse().unwrap());
        md.insert(PEER_HEADER, "ipv4:10.0.0.1:1".parse().unwrap());
        md.insert(LISTENER_HEADER, "lan".parse().unwrap());
        md.insert(VIA_HEADER, "7".parse().unwrap());
        md.insert("brahma-session", "tok".parse().unwrap());
        let call = Call {
            listener: Listener::Federation,
            peer: Some("203.0.113.5:4000".parse().unwrap()),
            metadata: md,
        };
        let out = b.metadata(&call);
        assert_eq!(out.get(BRIDGE_HEADER).unwrap(), &token(b"0123456789abcdef"));
        assert_eq!(out.get(PEER_HEADER).unwrap(), "ipv4:203.0.113.5:4000");
        assert_eq!(out.get(LISTENER_HEADER).unwrap(), "federation");
        assert!(
            out.get(VIA_HEADER).is_none(),
            "the federation port forwards for no one"
        );
        assert_eq!(out.get("brahma-session").unwrap(), "tok");
        assert_eq!(out.get_all(BRIDGE_HEADER).iter().count(), 1);
        // a LAN call's gateway target is gateway.rs's, never the node's
        let lan = Call {
            listener: Listener::Lan,
            ..call
        };
        assert!(b.metadata(&lan).get(VIA_HEADER).is_none());
        assert!(Bridge::new("10.0.0.1:9".parse().unwrap(), "t").is_err());
    }
}
