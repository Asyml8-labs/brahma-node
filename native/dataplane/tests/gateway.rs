// SPDX-License-Identifier: AGPL-3.0-only
//! The gateway (gateway.rs) between real fronts: a LAN member's call for a far peer, sent to the
//! leader's LAN port with `brahma-via`, reaches the far peer over the leader's pinned channel
//! with the leader's session, and only the expert data plane does. Refused: a peer in the public
//! pool, a peer this node holds no session with, other methods and ops. A far peer's error comes
//! back as its status. The counts are in the leader's `status`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::blake2b::ring_id;
use brahma_dataplane::bridge;
use brahma_dataplane::client::{DataPlane, Trust, VIA_HEADER};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::fedcert;
use brahma_dataplane::lanmesh::Identity;
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::pb::cluster_mesh_service_server::{
    ClusterMeshService, ClusterMeshServiceServer,
};
use brahma_dataplane::server::SESSION_HEADER;
use ring::rand::SystemRandom;
use ring::signature::Ed25519KeyPair;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

const KEY: &str = "gateway-test-mesh-key";
const SECRET: &[u8] = b"gateway-test-control-secret-32by";
const PROTO: &str = "6.0";

/// Calls the stand-in node received: (method or op, headers).
type Seen = Arc<Mutex<Vec<(String, HashMap<String, String>)>>>;

/// The Python node behind one front's bridge: admits every peer (front_admit echoes the entry),
/// answers expert items, streams three chunks, and fails `ping` as a peer that went away would.
#[derive(Clone)]
struct Node {
    name: &'static str,
    seen: Seen,
}

impl Node {
    fn saw<T>(&self, what: &str, req: &Request<T>) {
        let h = req
            .metadata()
            .iter()
            .filter_map(|kv| match kv {
                tonic::metadata::KeyAndValueRef::Ascii(k, v) => {
                    Some((k.to_string(), v.to_str().unwrap_or("").to_string()))
                }
                _ => None,
            })
            .collect();
        self.seen.lock().unwrap().push((what.to_string(), h));
    }
}

type Chunks = Pin<Box<dyn futures::Stream<Item = Result<pb::ExpertChunk, Status>> + Send>>;

#[tonic::async_trait]
impl ClusterMeshService for Node {
    async fn dispatch_expert_batch(
        &self,
        req: Request<pb::ExpertBatch>,
    ) -> Result<Response<pb::ExpertBatchResult>, Status> {
        self.saw("DispatchExpertBatch", &req);
        let items = req
            .into_inner()
            .items
            .into_iter()
            .map(|w| pb::ExpertResult {
                expert_id: format!("{}:{}", self.name, w.expert_id),
                status: pb::DispatchStatus::Overloaded as i32,
                ..Default::default()
            })
            .collect();
        Ok(Response::new(pb::ExpertBatchResult {
            items,
            ..Default::default()
        }))
    }
    type FetchExpertStream = Chunks;
    async fn fetch_expert(&self, req: Request<pb::ExpertRef>) -> Result<Response<Chunks>, Status> {
        self.saw("FetchExpert", &req);
        let name = self.name;
        let chunks = (0..3).map(move |i| {
            Ok(pb::ExpertChunk {
                data: format!("{name}{i}").into_bytes(),
                checksum: String::new(),
                last: i == 2,
            })
        });
        Ok(Response::new(Box::pin(futures::stream::iter(chunks))))
    }
    async fn control(
        &self,
        req: Request<pb::ControlRequest>,
    ) -> Result<Response<pb::ControlResponse>, Status> {
        let msg = req.get_ref().clone();
        self.saw(&msg.op, &req);
        let v: Value = serde_json::from_str(&msg.json).unwrap_or(Value::Null);
        let json = match msg.op.as_str() {
            "front_admit" => json!({"info": v["info"]}),
            "front_membership" => json!({}),
            "ping" => return Err(Status::unavailable("the far node went away")),
            op => json!({"by": self.name, "op": op}),
        };
        Ok(Response::new(pb::ControlResponse {
            ok: true,
            json: json.to_string(),
            error: String::new(),
        }))
    }
    async fn insert_triples(
        &self,
        req: Request<pb::TripleBatch>,
    ) -> Result<Response<pb::Ack>, Status> {
        self.saw("InsertTriples", &req);
        Ok(Response::new(pb::Ack::default()))
    }
    async fn scan_index(
        &self,
        _: Request<pb::ScanRequest>,
    ) -> Result<Response<pb::TripleBatch>, Status> {
        Err(Status::unimplemented("stand-in"))
    }
    async fn vertex_block(
        &self,
        _: Request<pb::VertexBlockRequest>,
    ) -> Result<Response<pb::VertexBlockResult>, Status> {
        Err(Status::unimplemented("stand-in"))
    }
}

struct Front {
    r: Running,
    ident: Identity,
    key_path: PathBuf,
    seen: Seen,
    beacon_port: u16,
    _dir: tempfile::TempDir,
}

impl Front {
    fn fed(&self) -> String {
        self.r.federation.unwrap().to_string()
    }

    fn id(&self) -> i64 {
        ring_id(&self.ident.key).unwrap()
    }

    fn saw(&self, what: &str) -> Vec<HashMap<String, String>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(w, _)| w == what)
            .map(|(_, h)| h.clone())
            .collect()
    }

    /// Op `membership` with federation on: `allowlist` (key -> address); `public` puts this node
    /// in the public pool (its record says so).
    async fn push(&self, allowlist: Value, public: bool) {
        let id = self.id();
        let mut record = json!({"node_id": id, "addrs": [self.fed()], "capacity": 1.0,
                                "models": [], "software": "0.5.0", "protocol": PROTO});
        if public {
            record["public"] = json!(true);
        }
        let req = json!({
            "op": "membership", "unicast": [], "lan": null,
            "info": {"node_id": id, "host": "127.0.0.1", "port": self.r.listen.port(), "board": 1,
                     "capacity": 1.0, "software": "0.5.0", "protocol": PROTO},
            "config": {"group": "239.255.10.1", "port": self.beacon_port, "interface": "127.0.0.1",
                       "interval_s": 0.5},
            "federation": {"identity": self.key_path, "allowlist": allowlist, "trusted": [],
                           "record": record, "open_ops": []}});
        let v = ctl(&self.r, req).await;
        assert_eq!(v["federation"], "on", "{v}");
    }

    async fn status(&self) -> Value {
        ctl(&self.r, json!({"op": "status"})).await
    }

    /// A LAN member's channel to this front's LAN port (mesh-CA mutual TLS).
    fn lan(&self) -> ClusterMeshServiceClient<Channel> {
        let ch = DataPlane::new(Some(KEY))
            .unwrap()
            .channel(&self.r.listen.to_string(), &Trust::Lan)
            .unwrap();
        ClusterMeshServiceClient::new(ch)
    }
}

fn free_udp() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn ctl(r: &Running, req: Value) -> Value {
    let s = tokio::net::TcpStream::connect(r.control.unwrap())
        .await
        .unwrap();
    let (rd, mut w) = s.into_split();
    let mut lines = BufReader::new(rd).lines();
    let hello: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    let challenge = hex::decode(hello["challenge"].as_str().unwrap()).unwrap();
    let mac = hex::encode(brahma_dataplane::control::answer(SECRET, &challenge));
    w.write_all(format!("{}\n", json!({"auth": mac})).as_bytes())
        .await
        .unwrap();
    lines.next_line().await.unwrap();
    w.write_all(format!("{req}\n").as_bytes()).await.unwrap();
    serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
}

/// A front with a fresh node key, its federation certificate bound to that key, and a stand-in
/// node behind its bridge.
async fn front(name: &'static str) -> Front {
    let dir = tempfile::tempdir().unwrap();
    let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    let key_path = dir.path().join("node.key");
    std::fs::write(
        &key_path,
        pem::encode(&pem::Pem::new("PRIVATE KEY", doc.as_ref().to_vec())),
    )
    .unwrap();
    let ident = Identity::from_pem_file(&key_path).unwrap();
    let (cert_pem, key_pem) = fedcert::make(&ident);
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: Some(expertd::Control {
            addr: "127.0.0.1:0".parse().unwrap(),
            secret: SECRET.to_vec(),
        }),
        threads: 1,
        queue_rows: 16,
        quic: None,
        federation: Some(("127.0.0.1:0".parse().unwrap(), cert_pem, key_pem)),
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    let seen: Seen = Arc::default();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = l.local_addr().unwrap();
    let svc = ClusterMeshServiceServer::new(Node {
        name,
        seen: seen.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(l))
            .await
            .unwrap();
    });
    let v = ctl(&r, json!({"op": "bridge", "addr": addr.to_string()})).await;
    assert_eq!(v["ok"], true, "{v}");
    Front {
        r,
        ident,
        key_path,
        seen,
        beacon_port: free_udp(),
        _dir: dir,
    }
}

async fn until<F, Fut>(mut cond: F, secs: f64) -> bool
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let end = std::time::Instant::now() + Duration::from_secs_f64(secs);
    while std::time::Instant::now() < end {
        if cond().await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    cond().await
}

/// `msg` for far node `nid`, through the gateway it is sent to.
fn via<T>(nid: i64, msg: T) -> Request<T> {
    let mut r = Request::new(msg);
    r.metadata_mut()
        .insert(VIA_HEADER, nid.to_string().parse().unwrap());
    r.set_timeout(Duration::from_secs(10));
    r
}

fn digest(eid: &str) -> pb::ControlRequest {
    pb::ControlRequest {
        op: "expert_digest".into(),
        json: json!({ "expert_id": eid }).to_string(),
    }
}

fn op(op: &str) -> pb::ControlRequest {
    pb::ControlRequest {
        op: op.into(),
        json: "{}".into(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_member_reaches_a_far_peer_through_the_leaders_session_and_only_its_data_plane() {
    // A leads the LAN; B is a far peer A and B allowlist each other; C too, but in the public pool
    let (a, b, c) = (front("a").await, front("b").await, front("c").await);
    a.push(
        json!({b.ident.key.clone(): b.fed(), c.ident.key.clone(): c.fed()}),
        false,
    )
    .await;
    b.push(json!({a.ident.key.clone(): a.fed()}), false).await;
    c.push(json!({a.ident.key.clone(): a.fed()}), true).await;
    let mut ids = vec![b.id(), c.id()];
    ids.sort();
    let both = || async {
        let f = a.status().await["federation"].clone();
        f["admitted"] == json!(ids) && f["reach"] == json!(ids)
    };
    assert!(until(both, 15.0).await, "{}", a.status().await);

    let mut lan = a.lan();
    // the expert data plane goes to B, under A's session; B's node sees A's key, no via header
    let batch = pb::ExpertBatch {
        items: vec![pb::ExpertWork {
            expert_id: "L1.E3".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let r = lan
        .dispatch_expert_batch(via(b.id(), batch))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(r.items[0].expert_id, "b:L1.E3");
    let h = b.saw("DispatchExpertBatch").pop().unwrap();
    assert_eq!(h[bridge::LISTENER_HEADER], "federation");
    assert_eq!(h[bridge::SESSION_KEY_HEADER], a.ident.key);
    assert!(h.contains_key(SESSION_HEADER) && !h.contains_key(VIA_HEADER));
    let ref_ = pb::ExpertRef {
        expert_id: "L1.E3".into(),
    };
    let mut s = lan
        .fetch_expert(via(b.id(), ref_))
        .await
        .unwrap()
        .into_inner();
    let mut chunks = Vec::new();
    while let Some(c) = s.message().await.unwrap() {
        chunks.push(String::from_utf8(c.data).unwrap());
    }
    assert_eq!(chunks, ["b0", "b1", "b2"]);
    // the far peer's front answers the checksum ops itself (hosting.rs); its refusal comes back
    let r = lan
        .control(via(b.id(), digest("L0.E0")))
        .await
        .unwrap()
        .into_inner();
    assert!(
        !r.ok && r.error.contains("no hosting settings yet"),
        "{r:?}"
    );

    // refused: other ops and methods (the front), a public-pool peer and a stranger (the gateway)
    let e = lan
        .control(via(b.id(), op("host_experts")))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
    assert!(e.message().contains("not forwarded"), "{e:?}");
    let e = lan
        .insert_triples(via(b.id(), pb::TripleBatch::default()))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
    let e = lan
        .dispatch_expert_batch(via(c.id(), pb::ExpertBatch::default()))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
    assert!(e.message().contains("public pool"), "{e:?}");
    let e = lan.control(via(8, op("ping"))).await.unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
    assert!(e.message().contains("not a federated peer"), "{e:?}");
    assert!(c.saw("DispatchExpertBatch").is_empty());
    assert!(b.saw("InsertTriples").is_empty() && b.saw("host_experts").is_empty());

    // the far peer's error comes back as its status
    let e = lan.control(via(b.id(), op("ping"))).await.unwrap_err();
    assert_eq!(e.code(), tonic::Code::Unavailable, "{e:?}");

    // none of it reached the leader's own node; without the header, the call is the leader's
    for what in [
        "DispatchExpertBatch",
        "FetchExpert",
        "expert_digest",
        "ping",
    ] {
        assert!(a.saw(what).is_empty(), "{what}");
    }
    let mut own = lan.clone();
    let r = own.control(digest("L0.E0")).await.unwrap().into_inner();
    assert!(
        !r.ok && r.error.contains("no hosting settings yet"),
        "{r:?}"
    );

    let gw = a.status().await["gateway"].clone();
    assert_eq!(
        gw,
        json!({"forwarded": 4, "refused": 2, "failed": 1,
               "by_method": {"Control": 2, "DispatchExpertBatch": 1, "FetchExpert": 1}})
    );
}
