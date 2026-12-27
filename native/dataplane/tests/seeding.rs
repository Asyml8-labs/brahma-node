// SPDX-License-Identifier: AGPL-3.0-only
//! Seeding between two real fronts (seeding/): each its own mesh, neither allowlisting the other.
//! One holds a package (`seed_add` on its LAN port), the other fetches it from that front's
//! federation port by key (`seed_fetch`), checks every chunk and signs receipts naming the
//! seeder. The seeder gets no session and nothing beyond the open seed ops; the owner's ops are
//! refused on the federation port.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::blake2b::ring_id;
use brahma_dataplane::client::{DataPlane, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::fedcert;
use brahma_dataplane::lanmesh::Identity;
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::pb::cluster_mesh_service_server::{
    ClusterMeshService, ClusterMeshServiceServer,
};
use brahma_dataplane::seeding::manifest::{self, Build};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use rustls_pki_types::CertificateDer;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

const KEY: &str = "seeding-test-mesh-key";
const SECRET: &[u8] = b"seeding-test-control-secret-32-b";
const PROTO: &str = "6.0";

/// The Python node behind a front's bridge: takes the front's notices, answers nothing else.
#[derive(Clone)]
struct Node;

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
        let op = req.into_inner().op;
        Ok(Response::new(pb::ControlResponse {
            ok: op.starts_with("front_"),
            json: "{}".into(),
            error: format!("{op}: not the stand-in's"),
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

struct Front {
    r: Running,
    ident: Identity,
    cert: CertificateDer<'static>,
    dir: tempfile::TempDir,
}

fn free_udp() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

impl Front {
    /// A front with a fresh node key, federation on, seeding on and trusting `release`.
    async fn start(release: &str) -> Front {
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
            files: None,
            generate: None,
        })
        .await
        .unwrap();
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = l.local_addr().unwrap();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(ClusterMeshServiceServer::new(Node))
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(l))
                .await
                .unwrap();
        });
        let v = ctl(&r, json!({"op": "bridge", "addr": addr.to_string()})).await;
        assert_eq!(v["ok"], true, "{v}");
        let f = Front {
            r,
            ident,
            cert,
            dir,
        };
        let id = ring_id(&f.ident.key).unwrap();
        let req = json!({
            "op": "membership", "unicast": [], "lan": null,
            "info": {"node_id": id, "host": "127.0.0.1", "port": f.r.listen.port(), "board": 1,
                     "capacity": 1.0, "software": "0.5.0", "protocol": PROTO},
            "config": {"group": "239.255.10.1", "port": free_udp(), "interface": "127.0.0.1",
                       "interval_s": 0.5},
            "federation": {"identity": key_path, "allowlist": {}, "trusted": [],
                           "record": {"node_id": id, "addrs": [f.fed()], "capacity": 1.0,
                                      "models": [], "software": "0.5.0", "protocol": PROTO},
                           "seeding": {"dir": f.dir.path().join("node"), "release_keys": [release],
                                       "origins": [], "max_mbps": 0}}});
        let v = ctl(&f.r, req).await;
        assert_eq!(v["ok"], true, "{v}");
        f
    }

    fn fed(&self) -> String {
        self.r.federation.unwrap().to_string()
    }

    fn lan(&self) -> Channel {
        DataPlane::new(Some(KEY))
            .unwrap()
            .channel(&self.r.listen.to_string(), &Trust::Lan)
            .unwrap()
    }

    /// A pinned channel to this front's federation port, without a session.
    fn stranger(&self) -> Channel {
        let t = Trust::Pinned {
            cert: self.cert.clone(),
            session: None,
        };
        DataPlane::new(None)
            .unwrap()
            .channel(&self.fed(), &t)
            .unwrap()
    }
}

/// (ok, json or error) of one Control call.
async fn control(ch: Channel, op: &str, payload: Value) -> Result<Value, String> {
    let req = pb::ControlRequest {
        op: op.into(),
        json: payload.to_string(),
    };
    let r = tokio::time::timeout(
        Duration::from_secs(60),
        ClusterMeshServiceClient::new(ch).control(req),
    )
    .await
    .unwrap()
    .map_err(|s| format!("{:?}: {}", s.code(), s.message()))?
    .into_inner();
    if r.ok {
        Ok(serde_json::from_str(&r.json).unwrap())
    } else {
        Err(r.error)
    }
}

fn write_model(d: &Path) {
    let files: [(&str, usize); 4] = [
        ("arch.json", 300),
        ("dense.safetensors", 3 * 65536 + 99),
        ("experts/L0.E0.safetensors", 2 * 65536),
        ("experts/L0.E1.safetensors", 70000),
    ];
    for (i, (p, n)) in files.into_iter().enumerate() {
        let fp = d.join(p);
        std::fs::create_dir_all(fp.parent().unwrap()).unwrap();
        let data: Vec<u8> = (0..n).map(|j| ((j * 31 + i * 7) % 251) as u8).collect();
        std::fs::write(fp, data).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stranger_seeds_a_package_over_the_federation_port_and_gets_nothing_else() {
    let rel = Ed25519KeyPair::from_pkcs8(
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .unwrap()
            .as_ref(),
    )
    .unwrap();
    let release = hex::encode(rel.public_key().as_ref());
    let src = tempfile::tempdir().unwrap();
    let md: PathBuf = src.path().join("m");
    write_model(&md);
    let b = Build {
        name: "testmodel",
        chunk_size: 65536,
        origins: &[],
        created: 1_795_392_000,
    };
    let tokens: Vec<String> = manifest::build_model(&md, &b)
        .unwrap()
        .iter()
        .map(|p| manifest::sign(p, &rel).unwrap())
        .collect();
    let trusted = manifest::trusted_keys(std::slice::from_ref(&release)).unwrap();
    let mans: Vec<_> = tokens
        .iter()
        .map(|t| manifest::verify(t, &trusted).unwrap())
        .collect();
    let seeder = Front::start(&release).await;
    let rx = Front::start(&release).await;
    assert_eq!(
        ctl(&seeder.r, json!({"op": "status"})).await["seeding"]["on"],
        true
    );

    for t in &tokens {
        let r = control(seeder.lan(), "seed_add", json!({"manifest": t, "root": md}))
            .await
            .unwrap();
        assert!(r["manifest"].as_str().unwrap().starts_with("blake3:"));
    }
    let st = control(seeder.lan(), "seed_status", json!({}))
        .await
        .unwrap();
    assert_eq!(st["packages"].as_array().unwrap().len(), tokens.len());

    // the owner's ops are refused on the federation port; the open ones need no session
    for op in ["seed_status", "seed_add", "seed_fetch", "seed_receipts"] {
        let e = control(seeder.stranger(), op, json!({})).await.unwrap_err();
        assert!(e.starts_with("PermissionDenied"), "{op}: {e}");
    }
    let have = control(
        seeder.stranger(),
        "seed_have",
        json!({"manifests": [mans[0].hash]}),
    )
    .await
    .unwrap();
    assert_eq!(have["have"], json!([mans[0].hash]));
    for op in ["telemetry", "host_experts"] {
        let e = control(seeder.stranger(), op, json!({})).await.unwrap_err();
        assert!(e.starts_with("PermissionDenied"), "{op}: {e}");
    }

    let peer = format!("{}@{}", seeder.ident.key, seeder.fed());
    let mut total = 0;
    for (t, m) in tokens.iter().zip(&mans) {
        let r = control(
            rx.lan(),
            "seed_fetch",
            json!({"manifest": t, "peers": [peer]}),
        )
        .await
        .unwrap();
        assert_eq!(
            r["from_peers"],
            json!({seeder.ident.key.clone(): m.total_size})
        );
        assert_eq!(r["from_origin"], 0);
        let dest = PathBuf::from(r["dest"].as_str().unwrap());
        assert!(dest.starts_with(rx.dir.path().join("node").join("seeding").join("packages")));
        for f in &m.files {
            assert_eq!(
                std::fs::read(md.join(&f.path)).unwrap(),
                std::fs::read(dest.join(&f.path)).unwrap()
            );
        }
        total += m.total_size;
    }
    let rc = control(rx.lan(), "seed_receipts", json!({"totals": true}))
        .await
        .unwrap();
    assert_eq!(rc["check"]["ok"], true, "{rc}");
    assert_eq!(rc["totals"][&seeder.ident.key]["bytes"], total);
    let page = control(rx.lan(), "seed_receipts", json!({"after": -1, "limit": 2}))
        .await
        .unwrap();
    assert_eq!(page["entries"].as_array().unwrap().len(), 2);
    let chunks: usize = mans.iter().map(|m| m.chunks.len()).sum();
    assert_eq!(page["count"], chunks);
    let served = &ctl(&seeder.r, json!({"op": "status"})).await["seeding"]["serve"];
    assert_eq!(served["chunks_served"], chunks, "{served}");
    // the receiver now holds the packages too
    let st = control(rx.lan(), "seed_status", json!({})).await.unwrap();
    assert_eq!(st["packages"].as_array().unwrap().len(), tokens.len());

    // a manifest whose signature does not verify is refused before anything is asked
    // (change one character well inside the signature: the last one may carry only padding bits)
    let at = tokens[0].len() - 10;
    let was = &tokens[0][at..at + 1];
    let bad = format!(
        "{}{}{}",
        &tokens[0][..at],
        if was == "A" { "B" } else { "A" },
        &tokens[0][at + 1..]
    );
    let e = control(
        rx.lan(),
        "seed_fetch",
        json!({"manifest": bad, "peers": [peer]}),
    )
    .await
    .unwrap_err();
    assert!(e.starts_with("bad manifest"), "{e}");
    // and nobody joined anybody's federation
    for f in [&seeder, &rx] {
        let fed = &ctl(&f.r, json!({"op": "status"})).await["federation"];
        assert_eq!(fed["admitted"], json!([]), "{fed}");
    }
}
