// SPDX-License-Identifier: AGPL-3.0-only
//! brahma-expertd as the node's gRPC front: the trust gate on the LAN and federation ports, and
//! what crosses the loopback bridge to the node (a stand-in for the Python side here).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::bridge;
use brahma_dataplane::client::{DataPlane, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::pb::cluster_mesh_service_server::{
    ClusterMeshService, ClusterMeshServiceServer,
};
use brahma_dataplane::server::{token_hash, Session};
use brahma_dataplane::store::{open_expert, write_expert, Precision};
use brahma_dataplane::{meshca, quant};
use half::f16;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

const H: usize = 64;
const F: usize = 32;
const KEY: &str = "front-mesh-key";
const SECRET: &[u8] = b"front-control-secret-of-32-bytes";

fn make_expert(dir: &Path, id: &str) -> std::path::PathBuf {
    let mut s = 7u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        f16::from_f32(((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4)
    };
    let gu: Vec<f16> = (0..2 * F * H).map(|_| rnd()).collect();
    let down: Vec<f16> = (0..H * F).map(|_| rnd()).collect();
    let p = dir.join(format!("{id}.safetensors"));
    write_expert(&p, H, F, &gu, &down).unwrap();
    p
}

/// One call the stand-in node received: method and headers.
type Seen = Arc<Mutex<Vec<(String, HashMap<String, String>)>>>;

/// The Python node behind the bridge: refuses calls without the bridge token (as
/// brahma/expertd.py's BridgeGate does), records the rest, echoes Dispatch inputs as outputs and
/// says in Control replies what it saw. Control op "slow" takes a second.
#[derive(Clone)]
struct Node {
    seen: Seen,
}

impl Node {
    fn saw<T>(&self, method: &str, req: &Request<T>) -> Result<(), Status> {
        let h: HashMap<String, String> = req
            .metadata()
            .iter()
            .filter_map(|kv| match kv {
                tonic::metadata::KeyAndValueRef::Ascii(k, v) => {
                    Some((k.to_string(), v.to_str().unwrap_or("").to_string()))
                }
                _ => None,
            })
            .collect();
        if h.get(bridge::BRIDGE_HEADER) != Some(&bridge::token(SECRET)) {
            return Err(Status::permission_denied("not the bridge"));
        }
        self.seen.lock().unwrap().push((method.to_string(), h));
        Ok(())
    }
}

type Chunks = Pin<Box<dyn futures::Stream<Item = Result<pb::ExpertChunk, Status>> + Send>>;

#[tonic::async_trait]
impl ClusterMeshService for Node {
    async fn dispatch_expert_batch(
        &self,
        req: Request<pb::ExpertBatch>,
    ) -> Result<Response<pb::ExpertBatchResult>, Status> {
        self.saw("DispatchExpertBatch", &req)?;
        let items = req
            .into_inner()
            .items
            .into_iter()
            .map(|w| pb::ExpertResult {
                expert_id: w.expert_id,
                output: w.tensor,
                status: pb::DispatchStatus::Ok as i32,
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
        self.saw("FetchExpert", &req)?;
        let c = pb::ExpertChunk {
            data: b"from the node".to_vec(),
            checksum: "node".into(),
            last: true,
        };
        Ok(Response::new(Box::pin(futures::stream::iter([Ok(c)]))))
    }
    async fn control(
        &self,
        req: Request<pb::ControlRequest>,
    ) -> Result<Response<pb::ControlResponse>, Status> {
        self.saw("Control", &req)?;
        let op = req.get_ref().op.clone();
        if op == "slow" {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        Ok(Response::new(pb::ControlResponse {
            ok: true,
            json: json!({"op": op}).to_string(),
            error: String::new(),
        }))
    }
    async fn insert_triples(
        &self,
        req: Request<pb::TripleBatch>,
    ) -> Result<Response<pb::Ack>, Status> {
        self.saw("InsertTriples", &req)?;
        Err(Status::internal("the hexastore is the front's"))
    }
    async fn scan_index(
        &self,
        req: Request<pb::ScanRequest>,
    ) -> Result<Response<pb::TripleBatch>, Status> {
        self.saw("ScanIndex", &req)?;
        Err(Status::internal("the hexastore is the front's"))
    }
    async fn vertex_block(
        &self,
        req: Request<pb::VertexBlockRequest>,
    ) -> Result<Response<pb::VertexBlockResult>, Status> {
        self.saw("VertexBlock", &req)?;
        Ok(Response::new(pb::VertexBlockResult::default()))
    }
}

fn self_signed() -> (Vec<u8>, Vec<u8>, rustls_pki_types::CertificateDer<'static>) {
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let params = rcgen::CertificateParams::new(vec![meshca::TLS_NAME.to_string()]).unwrap();
    let cert = params.self_signed(&key).unwrap();
    (
        cert.pem().into_bytes(),
        key.serialize_pem().into_bytes(),
        cert.der().clone(),
    )
}

async fn start(federation: bool) -> (Running, Option<rustls_pki_types::CertificateDer<'static>>) {
    let (fed, der) = if federation {
        let (c, k, der) = self_signed();
        (Some(("127.0.0.1:0".parse().unwrap(), c, k)), Some(der))
    } else {
        (None, None)
    };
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
        federation: fed,
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    (r, der)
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

/// The stand-in node on a loopback port, and expertd told to bridge to it.
async fn bridge_node(r: &Running) -> Seen {
    let seen: Seen = Arc::default();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = l.local_addr().unwrap();
    let svc = ClusterMeshServiceServer::new(Node { seen: seen.clone() });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(l))
            .await
            .unwrap();
    });
    let v = ctl(r, json!({"op": "bridge", "addr": addr.to_string()})).await;
    assert_eq!(v["ok"], true, "{v}");
    seen
}

fn lan(r: &Running) -> ClusterMeshServiceClient<Channel> {
    let dp = DataPlane::new(Some(KEY)).unwrap();
    ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap())
}

fn fed(
    r: &Running,
    der: &rustls_pki_types::CertificateDer<'static>,
) -> ClusterMeshServiceClient<Channel> {
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let t = Trust::Pinned {
        cert: der.clone(),
        session: None,
    };
    ClusterMeshServiceClient::new(dp.channel(&r.federation.unwrap().to_string(), &t).unwrap())
}

fn with<T>(msg: T, headers: &[(&'static str, &str)]) -> Request<T> {
    let mut r = Request::new(msg);
    for (k, v) in headers {
        r.metadata_mut().insert(*k, v.parse().unwrap());
    }
    r
}

fn op(op: &str) -> pb::ControlRequest {
    pb::ControlRequest {
        op: op.into(),
        json: "{}".into(),
    }
}

fn last(seen: &Seen) -> (String, HashMap<String, String>) {
    seen.lock()
        .unwrap()
        .last()
        .cloned()
        .expect("the node saw no call")
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

#[tokio::test(flavor = "multi_thread")]
async fn lan_calls_the_front_does_not_serve_go_to_the_node_with_who_called() {
    let (r, _) = start(false).await;
    let mut c = lan(&r);
    // before the node says where its bridge listens: unavailable, not refused
    let e = c.control(op("ping")).await.unwrap_err();
    assert_eq!(e.code(), tonic::Code::Unavailable);
    let seen = bridge_node(&r).await;
    let resp = c.control(op("ping")).await.unwrap().into_inner();
    assert!(resp.ok && resp.json.contains("ping"), "{resp:?}");
    let (method, h) = last(&seen);
    assert_eq!(method, "Control");
    assert_eq!(h[bridge::LISTENER_HEADER], "lan");
    assert!(
        h[bridge::PEER_HEADER].starts_with("ipv4:127.0.0.1:"),
        "{h:?}"
    );
    // a caller's own bridge headers never reach the node
    let forged = with(
        op("ping"),
        &[
            (bridge::PEER_HEADER, "ipv4:10.9.9.9:1"),
            (bridge::LISTENER_HEADER, "federation"),
        ],
    );
    c.control(forged).await.unwrap();
    let (_, h) = last(&seen);
    assert_eq!(h[bridge::LISTENER_HEADER], "lan");
    assert!(h[bridge::PEER_HEADER].starts_with("ipv4:127.0.0.1:"));
    // the hexastore is the front's own: unavailable until the node opens it, then served here
    let n = seen.lock().unwrap().len();
    let e = c
        .insert_triples(pb::TripleBatch::default())
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::Unavailable);
    let dir = tempfile::tempdir().unwrap();
    let opened = brahma_dataplane::hexastore::handle(
        &r.engine,
        "store",
        &json!({"path": dir.path(), "node_id": 1, "replication": 1, "nodes": {"1": 1.0}}),
    )
    .await
    .unwrap();
    assert_eq!(opened["ok"], json!(true), "{opened}");
    let row = pb::Triple {
        a: ":s".into(),
        b: ":p".into(),
        c: ":o".into(),
    };
    let ack = c
        .insert_triples(pb::TripleBatch {
            perm: "spo".into(),
            rows: vec![row.clone()],
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!((ack.ok, ack.count), (true, 1));
    let got = c
        .scan_index(pb::ScanRequest {
            perm: "spo".into(),
            lead: ":s".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(got.rows, vec![row]);
    let e = c
        .insert_triples(pb::TripleBatch::default())
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument); // no such permutation
    let counts = c.control(op("store_counts")).await.unwrap().into_inner();
    assert!(counts.ok && counts.json.contains("\"spo\":1"), "{counts:?}");
    assert_eq!(
        seen.lock().unwrap().len(),
        n,
        "no store call reached the node"
    );
    c.vertex_block(pb::VertexBlockRequest::default())
        .await
        .unwrap();
    assert_eq!(last(&seen).0, "VertexBlock");
    // the front's own status op is native
    let n = seen.lock().unwrap().len();
    let st = c.control(op("expertd_status")).await.unwrap().into_inner();
    assert!(st.ok && st.json.contains("\"bridged\""), "{st:?}");
    assert_eq!(seen.lock().unwrap().len(), n);
}

#[tokio::test(flavor = "multi_thread")]
async fn hosted_items_compute_here_and_the_rest_go_to_the_node() {
    let dir = tempfile::tempdir().unwrap();
    let (r, _) = start(false).await;
    let seen = bridge_node(&r).await;
    let p = make_expert(dir.path(), "L0.E0");
    let v = ctl(
        &r,
        json!({"op": "set", "model": "model-a", "experts": [{"id": "L0.E0", "path": p, "precision": "fp32"}]}),
    )
    .await;
    assert_eq!(v["ok"], true, "{v}");
    let x: Vec<f32> = (0..H).map(|i| (i as f32 - 30.0) / 50.0).collect();
    let t = pb::Tensor {
        data: quant::encode(&x, quant::FP32).unwrap(),
        encoding: quant::FP32,
        shape: vec![1, H as u32],
    };
    let work = |id: &str| pb::ExpertWork {
        expert_id: id.into(),
        tensor: Some(t.clone()),
        ..Default::default()
    };
    let batch = pb::ExpertBatch {
        items: vec![work("L0.E0"), work("L0.E9")],
        source_shard_id: 3,
        layer_index: 0,
        ..Default::default()
    };
    let res = lan(&r)
        .dispatch_expert_batch(with(batch.clone(), &[("brahma-session", "abc")]))
        .await
        .unwrap()
        .into_inner();
    let w = open_expert("L0.E0", &p, Precision::Fp32, None).unwrap();
    let mut want = vec![0f32; H];
    Native.swiglu(&w, &x, 1, &mut want).unwrap();
    let out = res.items[0].output.as_ref().unwrap();
    assert_eq!(quant::decode(&out.data, out.encoding, H).unwrap(), want);
    // the node answered the one not hosted here (the stand-in echoes its input), and saw only it,
    // with the caller's own headers
    assert_eq!(res.items[1].output.as_ref().unwrap(), &t);
    let (method, h) = last(&seen);
    assert_eq!(method, "DispatchExpertBatch");
    assert_eq!(h["brahma-session"], "abc");
    assert_eq!(seen.lock().unwrap().len(), 1);
    // FetchExpert: a hosted expert streams from here; another model's, or one not hosted, is the node's
    let mut c = lan(&r);
    let first = |req| {
        let mut c = c.clone();
        async move {
            let mut st = c.fetch_expert(req).await.unwrap().into_inner();
            st.message().await.unwrap().unwrap()
        }
    };
    let e0 = || pb::ExpertRef {
        expert_id: "L0.E0".into(),
    };
    assert_eq!(first(Request::new(e0())).await.checksum, w.digest);
    assert_eq!(
        first(with(e0(), &[(bridge::MODEL_HEADER, "model-a")]))
            .await
            .checksum,
        w.digest
    );
    assert_eq!(
        first(with(e0(), &[(bridge::MODEL_HEADER, "model-b")]))
            .await
            .checksum,
        "node"
    );
    let other = pb::ExpertRef {
        expert_id: "L0.E5".into(),
    };
    assert_eq!(first(Request::new(other)).await.checksum, "node");
    assert_eq!(last(&seen).0, "FetchExpert");
    let e = c
        .fetch_expert(pb::ExpertRef {
            expert_id: "../x".into(),
        })
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_gateway_call_forwards_only_the_expert_data_plane() {
    let (r, _) = start(false).await;
    let seen = bridge_node(&r).await;
    let mut c = lan(&r);
    let via = [(bridge::VIA_HEADER, "42")];
    for refused in ["set_routes", "peer_hello", ""] {
        let e = c.control(with(op(refused), &via)).await.unwrap_err();
        assert_eq!(e.code(), tonic::Code::PermissionDenied, "{refused}");
        assert!(e.message().contains("not forwarded to far peers"));
    }
    let e = c
        .insert_triples(with(pb::TripleBatch::default(), &via))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
    assert!(seen.lock().unwrap().is_empty());
    // the calls a gateway forwards (tests/gateway.rs) are never answered here nor bridged, even
    // for an expert hosted here: without federation there is no session to forward them over
    let gone = |e: Status| {
        assert_eq!(e.code(), tonic::Code::PermissionDenied, "{e:?}");
        assert!(e.message().contains("federation is off"), "{e:?}");
    };
    for allowed in ["ping", "expert_digest", "expert_checksum"] {
        gone(c.control(with(op(allowed), &via)).await.unwrap_err());
    }
    let batch = pb::ExpertBatch {
        items: vec![pb::ExpertWork {
            expert_id: "L0.E0".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    gone(
        c.dispatch_expert_batch(with(batch, &via))
            .await
            .unwrap_err(),
    );
    let r = pb::ExpertRef {
        expert_id: "L0.E0".into(),
    };
    gone(c.fetch_expert(with(r, &via)).await.unwrap_err());
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_federation_port_takes_sessions_open_ops_and_trusted_keys_only() {
    let (r, der) = start(true).await;
    let der = der.unwrap();
    let seen = bridge_node(&r).await;
    let sess = |node_id, trusted, key: &str, expires| Session {
        expires,
        node_id,
        trusted,
        key: key.into(),
    };
    {
        // the sessions federation.rs issued
        let mut m = r.engine.sessions.lock().unwrap();
        m.insert(token_hash("untrusted"), sess(7, false, "k7", now() + 60.0));
        m.insert(token_hash("trusted"), sess(8, true, "k8", now() + 60.0));
        m.insert(token_hash("old"), sess(9, true, "k9", now() - 1.0));
    }
    *r.engine.open_ops.write().unwrap() =
        ["open_extra".to_string(), "peer_challenge".to_string()].into();
    let mut c = fed(&r, &der);
    let denied = |e: Status| {
        assert_eq!(e.code(), tonic::Code::PermissionDenied, "{e:?}");
        e.message().to_string()
    };
    // no session: the open ops only, nothing else, and nothing reaches the node
    assert!(denied(c.control(op("ping")).await.unwrap_err()).contains("say peer_hello first"));
    for t in [None, Some("old"), Some("made-up")] {
        let hd: Vec<(&'static str, &str)> = t.map(|t| ("brahma-session", t)).into_iter().collect();
        denied(c.control(with(op("telemetry"), &hd)).await.unwrap_err());
        denied(
            c.insert_triples(with(pb::TripleBatch::default(), &hd))
                .await
                .unwrap_err(),
        );
        denied(
            c.dispatch_expert_batch(with(pb::ExpertBatch::default(), &hd))
                .await
                .unwrap_err(),
        );
    }
    assert!(seen.lock().unwrap().is_empty());
    // the handshake is this process's own: with federation off it says so, the node never sees it
    let resp = c.control(op("peer_challenge")).await.unwrap().into_inner();
    assert!(
        !resp.ok && resp.error.contains("federation is off"),
        "{resp:?}"
    );
    assert!(seen.lock().unwrap().is_empty());
    let forged = [(bridge::SESSION_KEY_HEADER, "forged")];
    let resp = c
        .control(with(op("open_extra"), &forged))
        .await
        .unwrap()
        .into_inner();
    assert!(resp.json.contains("open_extra"));
    let (_, hd) = last(&seen);
    assert_eq!(hd[bridge::LISTENER_HEADER], "federation");
    assert!(hd[bridge::PEER_HEADER].starts_with("ipv4:127.0.0.1:"));
    assert!(
        !hd.contains_key(bridge::SESSION_KEY_HEADER),
        "a caller cannot name its key"
    );
    // a session: Control (any op: the node filters ops by its state) and the data plane; the
    // gateway header is dropped (only LAN members may ask for forwarding)
    let s = [("brahma-session", "untrusted"), (bridge::VIA_HEADER, "5")];
    c.control(with(op("ping"), &s)).await.unwrap();
    let (_, hd) = last(&seen);
    assert_eq!(hd["brahma-session"], "untrusted");
    assert_eq!(
        hd[bridge::SESSION_KEY_HEADER],
        "k7",
        "the node learns whose session"
    );
    assert!(!hd.contains_key(bridge::VIA_HEADER));
    let msg = denied(
        c.insert_triples(with(pb::TripleBatch::default(), &s))
            .await
            .unwrap_err(),
    );
    assert!(msg.contains("marked trusted"), "{msg}");
    denied(
        c.vertex_block(with(pb::VertexBlockRequest::default(), &s))
            .await
            .unwrap_err(),
    );
    // federated sessions never read or write the mesh's store through this node
    let msg = denied(c.control(with(op("store_scan"), &s)).await.unwrap_err());
    assert!(msg.contains("marked trusted"), "{msg}");
    denied(c.control(with(op("delete_rows"), &s)).await.unwrap_err());
    // a trusted session: every method (the store is not open here: unavailable, not refused)
    let t = [("brahma-session", "trusted")];
    let e = c
        .insert_triples(with(pb::TripleBatch::default(), &t))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::Unavailable);
    let e = c.control(with(op("delete_rows"), &t)).await.unwrap_err();
    assert_eq!(e.code(), tonic::Code::Unavailable);
    denied(c.control(with(op("store_write"), &t)).await.unwrap_err());
    c.vertex_block(with(pb::VertexBlockRequest::default(), &t))
        .await
        .unwrap();
    assert_eq!(last(&seen).0, "VertexBlock");
}

#[tokio::test(flavor = "multi_thread")]
async fn strangers_get_two_calls_per_address_at_once() {
    let (r, der) = start(true).await;
    let der = der.unwrap();
    let seen = bridge_node(&r).await;
    *r.engine.open_ops.write().unwrap() = ["slow".to_string()].into();
    let c = fed(&r, &der);
    let call = || {
        let mut c = c.clone();
        async move { c.control(op("slow")).await.map(|_| ()) }
    };
    let (a, b, d) = tokio::join!(call(), call(), async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        call().await
    });
    a.unwrap();
    b.unwrap();
    assert_eq!(d.unwrap_err().code(), tonic::Code::ResourceExhausted);
    assert_eq!(seen.lock().unwrap().len(), 2);
    call().await.unwrap(); // the slots came back
}

#[tokio::test(flavor = "multi_thread")]
async fn the_lan_port_moves_when_taken_and_the_federation_port_does_not() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap();
    let cfg = |listen: SocketAddr, federation| expertd::Config {
        files: None,
        listen,
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: None,
        threads: 1,
        queue_rows: 4,
        quic: None,
        federation,
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
        chat: None,
        generate: None,
    };
    let r = expertd::start(cfg(port, None)).await.unwrap();
    assert_ne!(r.listen.port(), port.port());
    let (c, k, _) = self_signed();
    let e = expertd::start(cfg("127.0.0.1:0".parse().unwrap(), Some((port, c, k))))
        .await
        .err()
        .unwrap();
    assert!(e.to_string().contains("Brahma does not move it"), "{e}");
    // no mesh key: loopback, or --insecure-lan
    let plain = |listen: &str, insecure_lan| expertd::Config {
        files: None,
        mesh_key: None,
        insecure_lan,
        ..cfg(listen.parse().unwrap(), None)
    };
    let e = expertd::start(plain("0.0.0.0:0", false))
        .await
        .err()
        .unwrap();
    assert!(e.to_string().contains("--insecure-lan"), "{e}");
    expertd::start(plain("0.0.0.0:0", true)).await.unwrap();
    expertd::start(plain("127.0.0.1:0", false)).await.unwrap();
}
