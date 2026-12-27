// SPDX-License-Identifier: AGPL-3.0-only
//! Federation in the node's front (federation.rs): signed peer records, the claims they may make,
//! the member entry a verified peer gets, and the handshake on the federation port between two
//! real fronts, with the node behind each bridge played by a stand-in that admits what it is asked
//! to. Then the refusals: not allowlisted, bad signatures, replayed or forged challenges, oversize
//! requests, the rate limits, and refusals logged only for allowlisted keys.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::blake2b::ring_id;
use brahma_dataplane::bridge;
use brahma_dataplane::client::{DataPlane, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::fedcert;
use brahma_dataplane::federation::{
    check_claims, control, member_info, sign_record, transcript, verify_record, Policy, Protocol,
    HANDSHAKE_MAX_BYTES, INTERNET_BOARD,
};
use brahma_dataplane::generate::service::{Mode, Settings};
use brahma_dataplane::lanmesh::Identity;
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::pb::cluster_mesh_service_server::{
    ClusterMeshService, ClusterMeshServiceServer,
};
use brahma_dataplane::server::SESSION_HEADER;
use ring::rand::SystemRandom;
use ring::signature::Ed25519KeyPair;
use rustls_pki_types::CertificateDer;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

const KEY: &str = "federation-test-mesh-key";
const SECRET: &[u8] = b"federation-control-secret-32-byt";
const PROTO: &str = "6.0";
const TIMEOUT: Duration = Duration::from_secs(10);

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn proto() -> Protocol {
    Protocol::of(Some(&json!(PROTO))).unwrap()
}

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

fn fields(i: &Identity, extra: Value) -> Map<String, Value> {
    let mut f = obj(
        json!({"node_id": ring_id(&i.key), "addrs": ["127.0.0.1:1"], "capacity": 1.0,
                           "models": [], "software": "0.5.0", "protocol": PROTO}),
    );
    f.extend(obj(extra));
    f
}

// -- records, claims and member entries ---------------------------------------------------------

#[test]
fn records_verify_only_whole_fresh_bounded_and_of_this_protocol() {
    let i = Identity::generate();
    let p = proto();
    let t = now();
    let rec = sign_record(&i, &fields(&i, json!({})), 120.0, t);
    let body = verify_record(&rec, t, 120.0, &p).unwrap();
    assert_eq!(body["key"], json!(i.key));
    // tampered, unsigned, another key's signature
    let mut bad = rec.clone();
    bad["body"]["capacity"] = json!(2.0);
    assert!(verify_record(&bad, t, 120.0, &p)
        .unwrap_err()
        .contains("signature"));
    let mut bad = rec.clone();
    bad["sig"] = json!("");
    assert_eq!(
        verify_record(&bad, t, 120.0, &p).unwrap_err(),
        "unsigned record"
    );
    let mut bad = rec.clone();
    bad["body"]["key"] = json!(Identity::generate().key);
    assert!(verify_record(&bad, t, 120.0, &p).is_err());
    let mut bad = rec.clone();
    bad["body"]["key"] = json!("not hex");
    assert!(verify_record(&bad, t, 120.0, &p)
        .unwrap_err()
        .contains("not an Ed25519"));
    // a field missing
    let mut f = fields(&i, json!({}));
    f.remove("models");
    let e = verify_record(&sign_record(&i, &f, 120.0, t), t, 120.0, &p).unwrap_err();
    assert_eq!(e, "record lacks models");
    // expired; a lease longer than this node grants (plus clock slack)
    assert_eq!(
        verify_record(&rec, t + 121.0, 120.0, &p).unwrap_err(),
        "record expired"
    );
    let long = sign_record(&i, &fields(&i, json!({})), 200.0, t);
    assert!(verify_record(&long, t, 120.0, &p)
        .unwrap_err()
        .contains("longer"));
    assert!(verify_record(&long, t, 171.0, &p).is_ok());
    // another protocol major is a protocol refusal, named so the node can list it
    for other in ["5.3", "7.0"] {
        let r = sign_record(&i, &fields(&i, json!({"protocol": other})), 120.0, t);
        let e = verify_record(&r, t, 120.0, &p).unwrap_err();
        assert!(e.starts_with("record refused: "), "{e}");
    }
    let newer_minor = sign_record(&i, &fields(&i, json!({"protocol": "6.9"})), 120.0, t);
    assert!(verify_record(&newer_minor, t, 120.0, &p).is_ok());
    // claims are checked in the record too
    let r = sign_record(&i, &fields(&i, json!({"capacity": 1e9})), 120.0, t);
    assert_eq!(verify_record(&r, t, 120.0, &p).unwrap_err(), "bad capacity");
}

#[test]
fn claims_are_bounded() {
    for bad in [
        json!(f64::MAX),
        json!(0),
        json!(-1),
        json!(1e6),
        json!("lots"),
        json!(null),
    ] {
        assert!(
            check_claims(&obj(json!({"capacity": bad}))).is_err(),
            "{bad}"
        );
    }
    assert!(check_claims(&obj(json!({"capacity": 1.0, "max_experts": 1u64 << 30}))).is_err());
    assert!(check_claims(&obj(json!({"capacity": 1.0, "max_experts": true}))).is_err());
    assert!(check_claims(&obj(json!({"capacity": 1.0, "node_id": 1i64 << 31}))).is_err());
    assert!(check_claims(&obj(json!({"capacity": 1.0, "node_id": -1}))).is_err());
    assert!(check_claims(&obj(
        json!({"capacity": 40.6, "max_experts": 512, "node_id": 1234})
    ))
    .is_ok());
    assert!(check_claims(&obj(json!({"capacity": "3.5"}))).is_ok());
    assert!(check_claims(&obj(json!({}))).is_ok());
}

#[test]
fn a_member_entry_is_far_bounded_and_leased_by_this_node() {
    let i = Identity::generate();
    let body = fields(
        &i,
        json!({"tier": "<b>god</b>", "zone": "bad zone!", "mbcert": "c".repeat(3000),
               "net": "not an object", "coordinator": 1, "reach": [3, 4], "public": true}),
    );
    // a body without a key (verify_record never passes one) still gives an entry, not a panic
    assert_eq!(member_info(&body, "h:1", 1.0, 9.0)["zone"], "net-unknown");
    let mut body = body;
    body.insert("key".into(), json!(i.key));
    let m = member_info(&body, "10.0.0.5:7443", 12.346, 99.0);
    assert_eq!(m["board"], json!(INTERNET_BOARD));
    assert_eq!(m["host"], "10.0.0.5");
    assert_eq!(m["port"], 7443);
    assert_eq!(m["tier"], "mid");
    let zone = m["zone"].as_str().unwrap();
    assert!(zone.starts_with("net-") && zone.len() == 12, "{zone}");
    assert_eq!(m["mbcert"], Value::Null);
    assert_eq!(m["net_claim"], Value::Null);
    assert_eq!(m["rtt_ms"], 12.35);
    assert_eq!(m["expires"], 99.0);
    assert_eq!(m["coordinator"], true);
    assert_eq!(m["public"], true);
    assert_eq!(m["reach"], json!([3, 4]));
    assert_eq!(m["protocol"], PROTO);
    assert_eq!(m["node_id"], json!(ring_id(&i.key)));
    let body = fields(
        &i,
        json!({"tier": "high", "zone": "dc-1/rack:2", "mbcert": "c".repeat(2048),
               "net": {"bw": 1}, "key": i.key}),
    );
    let m = member_info(&body, "[::1]:7443", 1.0, 99.0);
    assert_eq!(m["tier"], "high");
    assert_eq!(m["zone"], "dc-1/rack:2");
    assert_eq!(m["mbcert"].as_str().unwrap().len(), 2048);
    assert_eq!(m["net_claim"], json!({"bw": 1}));
    assert_eq!(m["port"], 7443);
}

#[test]
fn hello_transcripts_and_policy() {
    let t = transcript("n", "a", "b");
    assert!(t.starts_with(b"brahma-hello-v1|"));
    assert_ne!(t, transcript("n", "b", "a"));
    let k = Identity::generate().key;
    let p = Policy::from_json(&obj(json!({
        "record": {"protocol": PROTO}, "allowlist": {k.clone(): "1.2.3.4:5", "x": 7},
        "peer_ids": {"old": 42}, "trusted": [k.clone(), 3], "ttl_s": -1})))
    .unwrap();
    assert_eq!(p.allowlist.len(), 1);
    assert!(p.trusted.contains(&k) && p.trusted.len() == 1);
    assert_eq!(p.ttl_s, 120.0);
    assert_eq!(p.node_id_of("old"), Some(42));
    assert_eq!(p.node_id_of(&k), ring_id(&k));
    assert!(Policy::from_json(&obj(json!({}))).is_err());
}

// -- two fronts ---------------------------------------------------------------------------------

/// Control calls the stand-in node received: (op, headers, payload).
type Seen = Arc<Mutex<Vec<(String, HashMap<String, String>, Value)>>>;

/// The Python node behind one front's bridge: admits every peer it is asked about (front_admit
/// echoes the entry), takes membership notices, and answers any other Control op.
#[derive(Clone)]
struct Node {
    seen: Seen,
}

fn headers<T>(req: &Request<T>) -> HashMap<String, String> {
    req.metadata()
        .iter()
        .filter_map(|kv| match kv {
            tonic::metadata::KeyAndValueRef::Ascii(k, v) => {
                Some((k.to_string(), v.to_str().unwrap_or("").to_string()))
            }
            _ => None,
        })
        .collect()
}

type Chunks = Pin<Box<dyn futures::Stream<Item = Result<pb::ExpertChunk, Status>> + Send>>;

#[tonic::async_trait]
impl ClusterMeshService for Node {
    async fn dispatch_expert_batch(
        &self,
        _: Request<pb::ExpertBatch>,
    ) -> Result<Response<pb::ExpertBatchResult>, Status> {
        Err(Status::unimplemented("stand-in"))
    }
    type FetchExpertStream = Chunks;
    async fn fetch_expert(&self, _: Request<pb::ExpertRef>) -> Result<Response<Chunks>, Status> {
        Err(Status::unimplemented("stand-in"))
    }
    async fn control(
        &self,
        req: Request<pb::ControlRequest>,
    ) -> Result<Response<pb::ControlResponse>, Status> {
        let h = headers(&req);
        let msg = req.into_inner();
        let v: Value = serde_json::from_str(&msg.json).unwrap_or(Value::Null);
        self.seen
            .lock()
            .unwrap()
            .push((msg.op.clone(), h, v.clone()));
        let json = match msg.op.as_str() {
            "front_admit" => json!({"info": v["info"]}),
            "front_membership" => json!({}),
            op => json!({"op": op}),
        };
        Ok(Response::new(pb::ControlResponse {
            ok: true,
            json: json.to_string(),
            error: String::new(),
        }))
    }
    async fn insert_triples(
        &self,
        _: Request<pb::TripleBatch>,
    ) -> Result<Response<pb::Ack>, Status> {
        Err(Status::unimplemented("stand-in"))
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
    cert: CertificateDer<'static>,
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

    /// A pinned channel to this front's federation port.
    fn channel(&self) -> Channel {
        let t = Trust::Pinned {
            cert: self.cert.clone(),
            session: None,
        };
        DataPlane::new(None)
            .unwrap()
            .channel(&self.fed(), &t)
            .unwrap()
    }

    fn ops(&self, op: &str) -> Vec<(HashMap<String, String>, Value)> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(o, _, _)| o == op)
            .map(|(_, h, v)| (h.clone(), v.clone()))
            .collect()
    }

    /// Op `membership` with federation on: `allowlist` (key -> address), `trusted` keys.
    async fn push(&self, allowlist: Value, trusted: &[&str]) -> Value {
        let id = self.id();
        let req = json!({
            "op": "membership", "unicast": [], "lan": null,
            "info": {"node_id": id, "host": "127.0.0.1", "port": self.r.listen.port(), "board": 1,
                     "capacity": 1.0, "software": "0.5.0", "protocol": PROTO},
            "config": {"group": "239.255.10.1", "port": self.beacon_port, "interface": "127.0.0.1",
                       "interval_s": 0.5},
            "federation": {"identity": self.key_path, "allowlist": allowlist, "trusted": trusted,
                           "record": {"node_id": id, "addrs": [self.fed()], "capacity": 1.0,
                                      "models": [], "software": "0.5.0", "protocol": PROTO},
                           "open_ops": []}});
        let v = ctl(&self.r, req).await;
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(v["federation"], "on", "{v}");
        v
    }

    async fn status(&self) -> Value {
        ctl(&self.r, json!({"op": "status"})).await["federation"].clone()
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

/// A front with a fresh node key (written as brahma/identity.py writes node.key), its federation
/// certificate bound to that key, and a stand-in node behind its bridge.
async fn front() -> Front {
    front_that_makes(None).await
}

async fn front_that_makes(generate: Option<Settings>) -> Front {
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
    let cert = CertificateDer::from(pem::parse(&cert_pem).unwrap().contents().to_vec());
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
        generate,
    })
    .await
    .unwrap();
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
    let v = ctl(&r, json!({"op": "bridge", "addr": addr.to_string()})).await;
    assert_eq!(v["ok"], true, "{v}");
    Front {
        r,
        ident,
        key_path,
        cert,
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

#[tokio::test(flavor = "multi_thread")]
async fn two_fronts_admit_each_other_and_stamp_the_session_key_on_bridged_calls() {
    let (a, b) = (front().await, front().await);
    // federation off: the handshake ops answer so, with no node behind them
    let e = control(a.channel(), "peer_challenge", &json!({}), None, TIMEOUT)
        .await
        .unwrap_err();
    assert!(
        e.contains("no session") || e.contains("federation is off"),
        "{e}"
    );
    a.push(json!({b.ident.key.clone(): b.fed()}), &[]).await;
    b.push(json!({a.ident.key.clone(): a.fed()}), &[&a.ident.key])
        .await;
    let both = || async {
        let (sa, sb) = (a.status().await, b.status().await);
        sa["admitted"] == json!([b.id()])
            && sb["admitted"] == json!([a.id()])
            && sa["reach"] == json!([b.id()])
            && sb["reach"] == json!([a.id()])
    };
    assert!(
        until(both, 15.0).await,
        "{} / {}",
        a.status().await,
        b.status().await
    );
    // each node was asked to admit the other, as a far, leased entry
    let (_, asked) = a.ops("front_admit").pop().expect("A's node was not asked");
    let info = &asked["info"];
    assert_eq!(info["key"], json!(b.ident.key));
    assert_eq!(info["board"], json!(INTERNET_BOARD));
    assert_eq!(info["node_id"], json!(b.id()));
    assert!(info["expires"].as_f64().unwrap() > now());
    // and told: the peer pinned (its certificate) with the session it issued
    let told = || {
        a.ops("front_membership")
            .into_iter()
            .rev()
            .find_map(|(_, v)| {
                let p = v["federation"]["peers"].get(0)?.clone();
                p["session"].is_string().then_some(p)
            })
    };
    // (the front tells the node just after it admits the peer)
    until(|| async { told().is_some() }, 5.0).await;
    let snap = told().expect("A's node was not told of a session");
    assert_eq!(snap["key"], json!(b.ident.key));
    assert_eq!(snap["address"], json!(b.fed()));
    assert_eq!(
        hex::decode(snap["cert"].as_str().unwrap()).unwrap(),
        b.cert.as_ref()
    );
    let token = snap["session"].as_str().unwrap().to_string();
    // A calls B with that session: B's node sees the call from the federation port, with A's key
    // stamped by the front, and a forged key header from the caller dropped
    let mut c = ClusterMeshServiceClient::new(b.channel());
    let r = c
        .control(with(
            op("ping"),
            &[
                (SESSION_HEADER, token.as_str()),
                (bridge::SESSION_KEY_HEADER, "forged"),
            ],
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(r.ok, "{r:?}");
    let (h, _) = b.ops("ping").pop().unwrap();
    assert_eq!(h[bridge::LISTENER_HEADER], "federation");
    assert_eq!(h[bridge::SESSION_KEY_HEADER], a.ident.key);
    // speech is for B's own LAN: a session gets none, whatever B's node says of its voices
    let home = tempfile::tempdir().unwrap();
    let mut voice = json!({"op": "senses", "home": home.path(), "exe": null, "service": "private"});
    assert_eq!(ctl(&b.r, voice.clone()).await["ok"], true);
    for speech in brahma_dataplane::senses::speech::OPS {
        let e = c
            .control(with(op(speech), &[(SESSION_HEADER, token.as_str())]))
            .await
            .unwrap_err();
        assert_eq!(e.code(), tonic::Code::PermissionDenied, "{e:?}");
        assert!(e.message().contains("this LAN mesh only"), "{e:?}");
        assert!(b.ops(speech).is_empty());
    }
    let lan = || async {
        let lan = DataPlane::new(Some(KEY)).unwrap();
        let ch = lan.channel(&b.r.listen.to_string(), &Trust::Lan).unwrap();
        control(ch, "speech_status", &json!({}), None, TIMEOUT).await
    };
    let v = lan().await.unwrap();
    assert_eq!(v["pocket"], false, "{v}");
    voice["service"] = "off".into();
    assert_eq!(ctl(&b.r, voice).await["ok"], true);
    assert!(lan().await.unwrap_err().contains("speech services are off"));
    // B's owner drops A from the allowlist: its session ends at once, and its membership
    b.push(json!({}), &[]).await;
    let e = c
        .control(with(op("ping"), &[(SESSION_HEADER, token.as_str())]))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied, "{e:?}");
    assert_eq!(b.status().await["admitted"], json!([]));
    assert_eq!(b.ops("ping").len(), 1);
}

/// A hello from `who` answering B's challenge `nonce`.
/// A peer the owner admits but does not trust may ask for its share of the work, not for pictures.
#[tokio::test(flavor = "multi_thread")]
async fn only_a_peer_the_owner_trusts_has_this_node_generate() {
    let makes = Settings {
        service: Mode::Trusted,
        ..Settings::default()
    };
    for trusted in [false, true] {
        let (a, b) = (front().await, front_that_makes(Some(makes.clone())).await);
        a.push(json!({b.ident.key.clone(): b.fed()}), &[]).await;
        let friends = if trusted {
            vec![a.ident.key.as_str()]
        } else {
            vec![]
        };
        b.push(json!({a.ident.key.clone(): a.fed()}), &friends)
            .await;
        let token = || {
            a.ops("front_membership").into_iter().find_map(|(_, v)| {
                let p = v["federation"]["peers"].get(0)?;
                p["session"].as_str().map(str::to_string)
            })
        };
        assert!(until(|| async { token().is_some() }, 15.0).await);
        let token = token().unwrap();
        let mut c = ClusterMeshServiceClient::new(b.channel());
        for name in ["generate_status", "generate"] {
            let ask = with(op(name), &[(SESSION_HEADER, token.as_str())]);
            let r = c.control(ask).await.unwrap().into_inner();
            let refused = r.error.contains("untrusted peers");
            assert_eq!(refused, !trusted, "{name}, trusted: {trusted}: {r:?}");
            assert_eq!(r.ok, trusted && name == "generate_status", "{r:?}");
        }
        assert!(
            b.ops("generate").is_empty(),
            "the node behind was not asked"
        );
    }
}

fn hello(who: &Identity, peer: &str, nonce: &str, rec: Value) -> Value {
    json!({"record": rec, "nonce": nonce, "challenge": "c0ffee", "view": {},
           "sig": who.sign(&transcript(nonce, &who.key, peer))})
}

fn rec(who: &Identity, extra: Value) -> Value {
    sign_record(who, &fields(who, extra), 120.0, now())
}

async fn challenge(b: &Front) -> String {
    let v = control(b.channel(), "peer_challenge", &json!({}), None, TIMEOUT)
        .await
        .unwrap();
    assert_eq!(v["key"], json!(b.ident.key));
    v["nonce"].as_str().unwrap().to_string()
}

async fn say_hello(b: &Front, payload: &Value) -> Result<Value, String> {
    control(b.channel(), "peer_hello", payload, None, TIMEOUT).await
}

#[tokio::test(flavor = "multi_thread")]
async fn the_handshake_refuses_strangers_forgeries_replays_floods_and_logs_only_allowlisted_keys() {
    let b = front().await;
    let (c, d) = (Identity::generate(), Identity::generate()); // c allowlisted (nothing listens), d not
    b.push(json!({c.key.clone(): "127.0.0.1:1"}), &[]).await;
    let bk = b.ident.key.clone();
    // not allowlisted
    let n = challenge(&b).await;
    let e = say_hello(&b, &hello(&d, &bk, &n, rec(&d, json!({}))))
        .await
        .unwrap_err();
    assert!(e.contains("key is not allowlisted"), "{e}");
    // the challenge signed by another key; the node id not the one c's key binds
    let n = challenge(&b).await;
    let mut forged = hello(&c, &bk, &n, rec(&c, json!({})));
    forged["sig"] = json!(d.sign(&transcript(&n, &c.key, &bk)));
    let e = say_hello(&b, &forged).await.unwrap_err();
    assert!(e.contains("challenge signature does not verify"), "{e}");
    let n = challenge(&b).await;
    let e = say_hello(&b, &hello(&c, &bk, &n, rec(&c, json!({"node_id": 7}))))
        .await
        .unwrap_err();
    assert!(e.contains("node id is not the one bound"), "{e}");
    // a good hello: B answers with its own signed record, a session, and its proof
    let n = challenge(&b).await;
    let good = hello(&c, &bk, &n, rec(&c, json!({})));
    let r = say_hello(&b, &good).await.unwrap();
    let body = verify_record(&r["record"], now(), 120.0, &proto()).unwrap();
    assert_eq!(body["key"], json!(bk));
    assert!(brahma_dataplane::lanmesh::verify(
        &bk,
        r["sig"].as_str().unwrap(),
        &transcript("c0ffee", &bk, &c.key)
    ));
    let token = r["session"].as_str().unwrap().to_string();
    // the session reaches the node with c's key (bridged calls are stamped)
    let mut cl = ClusterMeshServiceClient::new(b.channel());
    cl.control(with(op("ping"), &[(SESSION_HEADER, token.as_str())]))
        .await
        .unwrap();
    assert_eq!(
        b.ops("ping").pop().unwrap().0[bridge::SESSION_KEY_HEADER],
        c.key
    );
    // that challenge is spent; one B never issued is refused too
    let e = say_hello(&b, &good).await.unwrap_err();
    assert!(e.contains("unknown, used or stale challenge"), "{e}");
    let fake = format!("{}-00.{}", (now() * 1000.0) as i64, "0".repeat(32));
    let e = say_hello(&b, &hello(&c, &bk, &fake, rec(&c, json!({}))))
        .await
        .unwrap_err();
    assert!(e.contains("unknown, used or stale challenge"), "{e}");
    // oversize
    let big = json!({"pad": "x".repeat(HANDSHAKE_MAX_BYTES)});
    let e = say_hello(&b, &big).await.unwrap_err();
    assert!(e.contains("request too large"), "{e}");
    // a protocol refusal is listed for an allowlisted key only: strangers cannot fill the log
    let n = challenge(&b).await;
    let e = say_hello(&b, &hello(&c, &bk, &n, rec(&c, json!({"protocol": "5.0"}))))
        .await
        .unwrap_err();
    assert!(e.contains("record refused"), "{e}");
    let n = challenge(&b).await;
    let e = say_hello(&b, &hello(&d, &bk, &n, rec(&d, json!({"protocol": "5.0"}))))
        .await
        .unwrap_err();
    assert!(e.contains("record refused"), "{e}");
    let st = b.status().await;
    let refusals = st["refusals"].as_array().unwrap();
    assert_eq!(refusals.len(), 1, "{st}");
    assert!(refusals[0]["peer"]
        .as_str()
        .unwrap()
        .starts_with(&format!("peer {}", &c.key[..16])));
    assert!(st["rejected"].as_u64().unwrap() >= 7, "{st}");
    // the handshake ops are rate limited per source; a live session has its own bucket
    let mut limited = false;
    for _ in 0..40 {
        match control(b.channel(), "peer_challenge", &json!({}), None, TIMEOUT).await {
            Ok(_) => {}
            Err(e) => {
                assert!(e.contains("rate limited"), "{e}");
                limited = true;
                break;
            }
        }
    }
    assert!(limited, "40 challenges from one source were all answered");
    control(
        b.channel(),
        "peer_challenge",
        &json!({}),
        Some(&token),
        TIMEOUT,
    )
    .await
    .unwrap();
    // no admission came of any of this: c's hello back went nowhere
    assert!(b.ops("front_admit").is_empty());
    assert_eq!(b.status().await["admitted"], json!([]));
}
