// SPDX-License-Identifier: AGPL-3.0-only
//! In-process brahma-expertd + the client fan-out: mTLS over HTTP/2 and QUIC, refusals, gating,
//! hedging, the control channel.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::client::{DataPlane, Host, Item, LayerRequest, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::store::{open_expert, write_expert, ExpertWeights, Precision};
use brahma_dataplane::{meshca, quant, tls};
use half::f16;

/// A session federation.rs would have issued.
fn session(r: &Running, token: &str, expires: f64, node_id: u32) {
    r.engine.sessions.lock().unwrap().insert(
        brahma_dataplane::server::token_hash(token),
        brahma_dataplane::server::Session {
            expires,
            node_id,
            trusted: false,
            key: format!("k{node_id}"),
        },
    );
}
use rustls_pki_types::ServerName;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const H: usize = 64;
const F: usize = 32;
const KEY: &str = "integration-mesh-key";

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4
}

fn make_expert(dir: &Path, id: &str, seed: u64) -> std::path::PathBuf {
    let mut s = seed;
    let gu: Vec<f16> = (0..2 * F * H).map(|_| f16::from_f32(rnd(&mut s))).collect();
    let down: Vec<f16> = (0..H * F).map(|_| f16::from_f32(rnd(&mut s))).collect();
    let p = dir.join(format!("{id}.safetensors"));
    write_expert(&p, H, F, &gu, &down).unwrap();
    p
}

struct Slow(Duration);
impl LayerCompute for Slow {
    fn name(&self) -> &'static str {
        "slow"
    }
    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        std::thread::sleep(self.0);
        Native.swiglu(w, x, rows, out)
    }
}

async fn start(
    dir: &Path,
    key: Option<&str>,
    compute: Arc<dyn LayerCompute>,
    quic: bool,
) -> Running {
    let _ = dir;
    expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: key.map(String::from),
        insecure_lan: false,
        control: Some(control()),
        threads: 2,
        queue_rows: 64,
        quic: if quic {
            Some("127.0.0.1:0".parse().unwrap())
        } else {
            None
        },
        federation: None,
        compute,
        chat: None,
        generate: None,
    })
    .await
    .unwrap()
}

const SECRET: &[u8] = b"integration-control-secret-32by";

fn control() -> expertd::Control {
    expertd::Control {
        addr: "127.0.0.1:0".parse().unwrap(),
        secret: SECRET.to_vec(),
    }
}

/// A control connection that answered the challenge with `secret`; -> the reader, the writer and
/// expertd's verdict line.
async fn ctl_connect(
    r: &Running,
    secret: &[u8],
) -> (
    tokio::io::Lines<BufReader<tokio::net::tcp::OwnedReadHalf>>,
    tokio::net::tcp::OwnedWriteHalf,
    Value,
) {
    let s = tokio::net::TcpStream::connect(r.control.unwrap())
        .await
        .unwrap();
    let (rd, mut w) = s.into_split();
    let mut lines = BufReader::new(rd).lines();
    let hello: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    let challenge = hex::decode(hello["challenge"].as_str().unwrap()).unwrap();
    let mac = hex::encode(brahma_dataplane::control::answer(secret, &challenge));
    w.write_all(format!("{}\n", json!({"auth": mac})).as_bytes())
        .await
        .unwrap();
    let verdict = match lines.next_line().await {
        Ok(Some(l)) => serde_json::from_str(&l).unwrap(),
        _ => Value::Null,
    };
    (lines, w, verdict)
}

async fn ctl(r: &Running, req: Value) -> Value {
    let (mut lines, mut w, verdict) = ctl_connect(r, SECRET).await;
    assert_eq!(verdict["ok"], true);
    w.write_all(format!("{req}\n").as_bytes()).await.unwrap();
    serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
}

fn want(path: &Path, x: &[f32], rows: usize) -> Vec<f32> {
    let w = open_expert("L0.E0", path, Precision::Fp32, None).unwrap();
    let mut y = vec![0f32; rows * H];
    Native.swiglu(&w, x, rows, &mut y).unwrap();
    y
}

fn layer<'a>(rows: &'a [f32], items: Vec<Item>, hosts: HashMap<u32, Host>) -> LayerRequest<'a> {
    LayerRequest {
        layer: 0,
        source_shard: 9,
        source_board: 0,
        hidden: H,
        rows,
        items,
        hosts,
        max_hedges: 8,
        deadline: Duration::from_secs(10),
        stop_after: 0.0,
    }
}

fn host(id: u32, r: &Running, quic: bool) -> Host {
    Host {
        id,
        addr: r.listen.to_string(),
        trust: Trust::Lan,
        quic: if quic {
            r.quic.map(|a| a.to_string())
        } else {
            None
        },
        encoding: quant::FP32,
        hedge_ms: None,
        max_bytes: 90 << 20,
        via: None,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn control_channel_needs_the_secret_and_hosts() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    assert!(r.control.unwrap().ip().is_loopback());
    let sock = &r;
    let p = make_expert(dir.path(), "L0.E0", 1);
    let x = ctl(sock, json!({"op": "set", "experts": [{"id": "L0.E0", "path": p, "precision": "fp32"},
                                                        {"id": "L0.E1", "path": "/nonexistent", "precision": "fp32"},
                                                        {"id": "L0.E2", "path": p, "precision": "fp8"}]})).await;
    assert_eq!(x["hosted"], json!(["L0.E0"]));
    assert!(x["errors"]["L0.E1"].is_string() && x["errors"]["L0.E2"].is_string());
    let h = ctl(sock, json!({"op": "hello"})).await;
    assert_eq!(h["security"], "mesh-key");
    let x = ctl(sock, json!({"op": "set", "experts": []})).await;
    assert_eq!(x["hosted"], json!([]));

    // the wrong secret: refused, and nothing sent after it is read
    let (mut lines, mut w, verdict) = ctl_connect(&r, b"not-the-secret-not-the-secret!!").await;
    assert_eq!(verdict, json!({"ok": false, "error": "auth"}));
    let _ = w.write_all(b"{\"op\": \"hello\"}\n").await;
    assert!(!matches!(lines.next_line().await, Ok(Some(_))));
    // a request in place of the answer: refused the same way
    let s = tokio::net::TcpStream::connect(r.control.unwrap())
        .await
        .unwrap();
    let (rd, mut w) = s.into_split();
    let mut lines = BufReader::new(rd).lines();
    lines.next_line().await.unwrap().unwrap();
    w.write_all(b"{\"op\": \"set\", \"experts\": []}\n")
        .await
        .unwrap();
    let v: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(v["error"], "auth");
    assert!(!matches!(lines.next_line().await, Ok(Some(_))));
    // the channel binds loopback only, and takes no short secret
    for c in [
        expertd::Control {
            addr: "0.0.0.0:0".parse().unwrap(),
            secret: SECRET.to_vec(),
        },
        expertd::Control {
            addr: "127.0.0.1:0".parse().unwrap(),
            secret: b"short".to_vec(),
        },
    ] {
        let e = expertd::start(expertd::Config {
            files: None,
            listen: "127.0.0.1:0".parse().unwrap(),
            mesh_key: Some(KEY.into()),
            insecure_lan: false,
            control: Some(c),
            threads: 1,
            queue_rows: 1,
            quic: None,
            federation: None,
            compute: Arc::new(Native),
            chat: None,
            generate: None,
        })
        .await;
        assert!(e.is_err());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn mtls_h2_and_quic_answer_like_the_reference() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), true).await;
    let p = make_expert(dir.path(), "L0.E0", 7);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p, "precision": "fp32"}]}),
    )
    .await;
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let mut s = 3u64;
    let rows: Vec<f32> = (0..3 * H).map(|_| rnd(&mut s)).collect();
    for quic in [false, true] {
        let items = vec![
            Item {
                expert: "L0.E0".into(),
                row: 0,
                rows: 2,
                version: 1,
                host: 1,
                alternates: vec![],
                keep: false,
            },
            Item {
                expert: "L0.E0".into(),
                row: 2,
                rows: 1,
                version: 1,
                host: 1,
                alternates: vec![],
                keep: false,
            },
            Item {
                expert: "L0.E9".into(),
                row: 2,
                rows: 1,
                version: 1,
                host: 1,
                alternates: vec![],
                keep: false,
            },
        ];
        let hosts = HashMap::from([(1, host(1, &r, quic))]);
        let o = dp.dispatch_layer(layer(&rows, items, hosts)).await;
        assert_eq!(o.items[0].status, 0, "{:?}", o.calls);
        assert_eq!(o.items[1].status, 0);
        assert_eq!(o.items[2].status, pb::DispatchStatus::NotHosted as i32);
        assert_eq!(o.calls[0].quic, quic, "{:?}", o.calls);
        let w2 = want(&p, &rows[..2 * H], 2);
        assert_eq!(&o.out[..2 * H], &w2[..]);
        assert_eq!(&o.out[2 * H..3 * H], &want(&p, &rows[2 * H..], 1)[..]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn quic_falls_back_to_h2_when_nothing_listens() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    let p = make_expert(dir.path(), "L0.E0", 7);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let rows = vec![0.1f32; H];
    let mut h = host(1, &r, false);
    // a UDP port with nothing behind it (as if UDP were blocked)
    let dead = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    h.quic = Some(dead.local_addr().unwrap().to_string());
    drop(dead);
    let items = vec![Item {
        expert: "L0.E0".into(),
        row: 0,
        rows: 1,
        version: 1,
        host: 1,
        alternates: vec![],
        keep: false,
    }];
    let o = dp
        .dispatch_layer(layer(&rows, items, HashMap::from([(1, h)])))
        .await;
    assert_eq!(o.items[0].status, 0, "{:?}", o.calls);
    assert!(!o.calls[0].quic);
    assert_eq!(dp.stats.lock().unwrap().quic_fallbacks, 1);
}

async fn raw_tls(addr: std::net::SocketAddr, cfg: rustls::ClientConfig) -> std::io::Result<()> {
    let tcp = tokio::net::TcpStream::connect(addr).await?;
    let mut s = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(ServerName::try_from(meshca::TLS_NAME).unwrap(), tcp)
        .await?;
    // TLS 1.3: a refused client certificate shows up on the first read after the handshake
    s.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").await?;
    let mut buf = [0u8; 64];
    let n = tokio::io::AsyncReadExt::read(&mut s, &mut buf).await?;
    if n == 0 {
        return Err(std::io::Error::other("closed"));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn wrong_ca_and_missing_client_cert_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), true).await;
    let good = meshca::material(KEY).unwrap();
    assert!(
        raw_tls(r.listen, tls::lan_client(&good, tls::ALPN_H2).unwrap())
            .await
            .is_ok()
    );

    // a client from another mesh (another key, so another CA): the server does not trust it,
    // and the client does not trust the server either
    let other = meshca::material("some-other-mesh").unwrap();
    assert!(
        raw_tls(r.listen, tls::lan_client(&other, tls::ALPN_H2).unwrap())
            .await
            .is_err()
    );

    // right CA, no client certificate
    let mut roots = rustls::RootCertStore::empty();
    roots.add(good.ca_der.clone()).unwrap();
    let mut nocert = rustls::ClientConfig::builder_with_provider(tls::provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    nocert.alpn_protocols = vec![b"h2".to_vec()];
    assert!(raw_tls(r.listen, nocert).await.is_err());

    // the same over the client: every call fails, nothing is computed
    let p = make_expert(dir.path(), "L0.E0", 7);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    for quic in [false, true] {
        let dp = DataPlane::new(Some("some-other-mesh")).unwrap();
        let items = vec![Item {
            expert: "L0.E0".into(),
            row: 0,
            rows: 1,
            version: 1,
            host: 1,
            alternates: vec![],
            keep: false,
        }];
        let rows = vec![0.1f32; H];
        let o = dp
            .dispatch_layer(layer(&rows, items, HashMap::from([(1, host(1, &r, quic))])))
            .await;
        assert_eq!(
            o.items[0].status,
            brahma_dataplane::client::STATUS_RPC_ERROR
        );
    }
    let st = ctl(&r, json!({"op": "status"})).await;
    assert_eq!(st["served"], 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn fetch_expert_streams_the_canonical_file() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let ch = dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap();
    let mut c = ClusterMeshServiceClient::new(ch);
    // FetchExpert of a hosted expert streams the canonical file and ends with its digest
    let p = make_expert(dir.path(), "L0.E0", 5);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    let mut st = c
        .fetch_expert(pb::ExpertRef {
            expert_id: "L0.E0".into(),
        })
        .await
        .unwrap()
        .into_inner();
    let mut blob = Vec::new();
    let mut ck = String::new();
    while let Some(ch) = st.message().await.unwrap() {
        blob.extend_from_slice(&ch.data);
        if ch.last {
            ck = ch.checksum;
        }
    }
    assert_eq!(blob, std::fs::read(&p).unwrap());
    assert_eq!(
        ck,
        open_expert("L0.E0", &p, Precision::Fp16, None)
            .unwrap()
            .digest
    );
    let e = c
        .fetch_expert(pb::ExpertRef {
            expert_id: "../x".into(),
        })
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
}

#[tokio::test(flavor = "multi_thread")]
async fn late_host_is_hedged_and_first_answer_wins() {
    let dir = tempfile::tempdir().unwrap();
    let slow = start(
        dir.path(),
        Some(KEY),
        Arc::new(Slow(Duration::from_millis(600))),
        false,
    )
    .await;
    let dir2 = tempfile::tempdir().unwrap();
    let fast = start(dir2.path(), Some(KEY), Arc::new(Native), false).await;
    let p = make_expert(dir.path(), "L0.E0", 11);
    for r in [&slow, &fast] {
        ctl(
            r,
            json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
        )
        .await;
    }
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let rows = vec![0.05f32; H];
    let mut hs = host(1, &slow, false);
    hs.hedge_ms = Some(30.0);
    let hosts = HashMap::from([(1, hs), (2, host(2, &fast, false))]);
    let items = vec![Item {
        expert: "L0.E0".into(),
        row: 0,
        rows: 1,
        version: 1,
        host: 1,
        alternates: vec![1, 2],
        keep: false,
    }];
    let t0 = std::time::Instant::now();
    let o = dp.dispatch_layer(layer(&rows, items, hosts)).await;
    assert!(
        t0.elapsed() < Duration::from_millis(400),
        "took {:?}",
        t0.elapsed()
    );
    assert_eq!(o.items[0].status, 0);
    assert_eq!(o.items[0].host, 2);
    assert!(o.items[0].hedged);
    assert_eq!(&o.out[..], &want(&p, &rows, 1)[..]);
    let s = dp.stats.lock().unwrap();
    assert_eq!((s.hedges, s.hedge_wins, s.cancelled), (1, 1, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn loopback_plaintext_without_a_key_only() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), None, Arc::new(Native), false).await;
    let p = make_expert(dir.path(), "L0.E0", 2);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    let dp = DataPlane::new(None).unwrap();
    let rows = vec![0.2f32; H];
    let items = vec![Item {
        expert: "L0.E0".into(),
        row: 0,
        rows: 1,
        version: 1,
        host: 1,
        alternates: vec![],
        keep: false,
    }];
    let o = dp
        .dispatch_layer(layer(
            &rows,
            items,
            HashMap::from([(1, host(1, &r, false))]),
        ))
        .await;
    assert_eq!(o.items[0].status, 0);
    // and a non-loopback bind without a mesh key is refused at start
    let e = expertd::start(expertd::Config {
        files: None,
        listen: "0.0.0.0:0".parse().unwrap(),
        mesh_key: None,
        insecure_lan: false,
        control: None,
        threads: 1,
        queue_rows: 1,
        quic: None,
        federation: None,
        compute: Arc::new(Native),
        chat: None,
        generate: None,
    })
    .await;
    assert!(e.is_err());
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

#[tokio::test(flavor = "multi_thread")]
async fn federation_port_needs_the_pin_and_a_live_session() {
    let dir = tempfile::tempdir().unwrap();
    let (cert_pem, key_pem, der) = self_signed();
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: Some(control()),
        threads: 1,
        queue_rows: 16,
        quic: None,
        federation: Some(("127.0.0.1:0".parse().unwrap(), cert_pem, key_pem)),
        compute: Arc::new(Native),
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    let p = make_expert(dir.path(), "L0.E0", 4);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    let fed = r.federation.unwrap().to_string();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    session(&r, "live-token", now + 60.0, 7);
    session(&r, "old-token", now - 1.0, 8);
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let rows = vec![0.3f32; H];
    let call = |session: Option<&str>, pin: rustls_pki_types::CertificateDer<'static>| Host {
        id: 1,
        addr: fed.clone(),
        trust: Trust::Pinned {
            cert: pin,
            session: session.map(String::from),
        },
        quic: None,
        encoding: quant::FP16,
        hedge_ms: None,
        max_bytes: 90 << 20,
        via: None,
    };
    let item = || {
        vec![Item {
            expert: "L0.E0".into(),
            row: 0,
            rows: 1,
            version: 1,
            host: 1,
            alternates: vec![],
            keep: false,
        }]
    };
    let o = dp
        .dispatch_layer(layer(
            &rows,
            item(),
            HashMap::from([(1, call(Some("live-token"), der.clone()))]),
        ))
        .await;
    assert_eq!(o.items[0].status, 0, "{:?}", o.calls);
    for (session, why) in [
        (Some("old-token"), "expired"),
        (Some("made-up"), "unknown"),
        (None, "none"),
    ] {
        let o = dp
            .dispatch_layer(layer(
                &rows,
                item(),
                HashMap::from([(1, call(session, der.clone()))]),
            ))
            .await;
        assert_eq!(
            o.items[0].status,
            brahma_dataplane::client::STATUS_RPC_ERROR,
            "{why}"
        );
        assert!(
            o.calls[0]
                .error
                .as_deref()
                .unwrap_or("")
                .contains("PermissionDenied"),
            "{why}: {:?}",
            o.calls
        );
    }
    // a pin that is not the server's certificate: no handshake at all
    let (_, _, other) = self_signed();
    let o = dp
        .dispatch_layer(layer(
            &rows,
            item(),
            HashMap::from([(1, call(Some("live-token"), other))]),
        ))
        .await;
    assert_eq!(
        o.items[0].status,
        brahma_dataplane::client::STATUS_RPC_ERROR
    );
    // the LAN port still wants a mesh certificate, not a session
    let o = dp
        .dispatch_layer(layer(
            &rows,
            item(),
            HashMap::from([(
                1,
                Host {
                    addr: r.listen.to_string(),
                    ..call(Some("live-token"), der.clone())
                },
            )]),
        ))
        .await;
    assert_eq!(
        o.items[0].status,
        brahma_dataplane::client::STATUS_RPC_ERROR
    );
}

fn work(id: &str, x: &[f32], enc: i32) -> pb::ExpertWork {
    pb::ExpertWork {
        expert_id: id.into(),
        tensor: Some(pb::Tensor {
            data: quant::encode(x, enc).unwrap(),
            encoding: enc,
            shape: vec![(x.len() / H) as u32, H as u32],
        }),
        routing_version: 1,
        frame_rows: 0,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_frame_gives_the_bits_of_per_item_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    let (p0, p1) = (
        make_expert(dir.path(), "L0.E0", 5),
        make_expert(dir.path(), "L0.E1", 6),
    );
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p0}, {"id": "L0.E1", "path": p1}]}),
    )
    .await;
    let mut s = 3u64;
    let mut noise = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / 16777216.0 - 0.5) * 4.0
            })
            .collect()
    };
    let (x, y) = (noise(7 * H), noise(3 * H));
    let mut dp = DataPlane::new(Some(KEY)).unwrap();
    dp.send_frames = true;
    let ch = dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap();
    for enc in [
        quant::FP32,
        quant::FP16,
        quant::INT8,
        quant::INT4,
        quant::INT4H,
        quant::FP8,
    ] {
        let items = vec![work("L0.E0", &x, enc), work("L0.E1", &y, enc)];
        let plain = ClusterMeshServiceClient::new(ch.clone())
            .dispatch_expert_batch(pb::ExpertBatch {
                items: items.clone(),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        assert!(plain.frame.is_none(), "{enc}");
        let framed = || {
            let mut data = Vec::new();
            let mut heads = items.clone();
            for w in &mut heads {
                let t = w.tensor.take().unwrap();
                w.frame_rows = t.shape[0];
                data.extend_from_slice(&t.data);
            }
            pb::ExpertBatch {
                items: heads,
                frame: Some(pb::Tensor {
                    data,
                    encoding: enc,
                    shape: vec![10, H as u32],
                }),
                ..Default::default()
            }
        };
        let mut got = ClusterMeshServiceClient::new(ch.clone())
            .dispatch_expert_batch(framed())
            .await
            .unwrap()
            .into_inner();
        assert!(got.frame.is_some(), "{enc}");
        brahma_dataplane::server::unframe_results(&mut got, &[7, 3]).unwrap();
        for (a, b) in got.items.iter().zip(&plain.items) {
            assert_eq!(a.output, b.output, "encoding {enc}: framed");
        }
        // a header that does not match the data is refused, whatever it claims
        for bad in [[7u32, 4], [0, 10], [u32::MAX, 11]] {
            let mut m = framed();
            m.items[0].frame_rows = bad[0];
            m.items[1].frame_rows = bad[1];
            let e = ClusterMeshServiceClient::new(ch.clone())
                .dispatch_expert_batch(m)
                .await
                .unwrap_err();
            assert_eq!(e.code(), tonic::Code::InvalidArgument, "{bad:?}");
        }
    }
    // the Rust sender: per item with frames off, one frame with them on, same answers
    let rows: Vec<f32> = x.iter().chain(&y).copied().collect();
    let item = |expert: &str, row, rows| Item {
        expert: expert.into(),
        row,
        rows,
        version: 1,
        host: 1,
        alternates: vec![],
        keep: false,
    };
    let call = || {
        layer(
            &rows,
            vec![item("L0.E1", 7, 3), item("L0.E0", 0, 7)],
            HashMap::from([(1, host(1, &r, false))]),
        )
    };
    let mut per_item = DataPlane::new(Some(KEY)).unwrap();
    per_item.send_frames = false;
    let first = per_item.dispatch_layer(call()).await;
    let second = dp.dispatch_layer(call()).await;
    assert!(first
        .items
        .iter()
        .chain(&second.items)
        .all(|i| i.status == 0));
    assert_eq!(first.out, second.out);
    // FP8 goes as FP8 from the first call
    let with = |encoding| {
        let mut h = host(1, &r, false);
        h.encoding = encoding;
        let call = layer(
            &rows,
            vec![item("L0.E1", 7, 3), item("L0.E0", 0, 7)],
            HashMap::from([(1, h)]),
        );
        async move {
            DataPlane::new(Some(KEY))
                .unwrap()
                .dispatch_layer(call)
                .await
                .out
        }
    };
    assert_ne!(with(quant::FP8).await, with(quant::INT8).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_federation_port_reads_nothing_without_a_session() {
    let (cert_pem, key_pem, der) = self_signed();
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: Some(control()),
        threads: 1,
        queue_rows: 16,
        quic: None,
        federation: Some(("127.0.0.1:0".parse().unwrap(), cert_pem, key_pem)),
        compute: Arc::new(Native),
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    session(&r, "live-token", now + 60.0, 7);
    let fed = r.federation.unwrap().to_string();
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let ch = dp
        .channel(
            &fed,
            &Trust::Pinned {
                cert: der,
                session: None,
            },
        )
        .unwrap();
    // a request over the port's limit: unread without a session, refused by size with one
    let big = pb::ExpertBatch {
        items: vec![work(
            "L0.E0",
            &vec![0.0f32; (6 << 20) / 4 / H * H],
            quant::FP32,
        )],
        ..Default::default()
    };
    let send = |session: Option<&'static str>| {
        let (ch, big) = (ch.clone(), big.clone());
        async move {
            let mut req = tonic::Request::new(big);
            if let Some(t) = session {
                req.metadata_mut()
                    .insert("brahma-session", t.parse().unwrap());
            }
            ClusterMeshServiceClient::new(ch)
                .max_encoding_message_size(usize::MAX)
                .dispatch_expert_batch(req)
                .await
                .unwrap_err()
                .code()
        }
    };
    assert_eq!(send(None).await, tonic::Code::PermissionDenied);
    assert_ne!(
        send(Some("live-token")).await,
        tonic::Code::PermissionDenied
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_batch_over_the_row_limit_is_admitted_whole() {
    // queue_rows is 64 here (start); three experts of 100 rows each come in one batch, as a long
    // prompt's layer does. Admitted one by one, the first got in and the other two were OVERLOADED.
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    let ids = ["L0.E0", "L0.E1", "L0.E2"];
    let experts: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| json!({"id": id, "path": make_expert(dir.path(), id, 20 + i as u64)}))
        .collect();
    ctl(&r, json!({"op": "set", "experts": experts})).await;
    let mut s = 3u64;
    let x: Vec<f32> = (0..100 * H).map(|_| rnd(&mut s)).collect();
    let item = |id: &str| pb::ExpertWork {
        expert_id: id.into(),
        tensor: Some(pb::Tensor {
            data: quant::encode(&x, quant::FP16).unwrap(),
            encoding: quant::FP16,
            shape: vec![100, H as u32],
        }),
        routing_version: 1,
        frame_rows: 0,
    };
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let ch = dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap();
    let resp = ClusterMeshServiceClient::new(ch)
        .dispatch_expert_batch(pb::ExpertBatch {
            items: ids
                .iter()
                .map(|id| item(id))
                .chain([item("L0.E9")])
                .collect(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let ok = pb::DispatchStatus::Ok as i32;
    let st: Vec<i32> = resp.items.iter().map(|r| r.status).collect();
    assert_eq!(st, vec![ok, ok, ok, pb::DispatchStatus::NotHosted as i32]);
}

/// Panics on a batch of exactly 3 rows (a stand-in for a compute bug), else computes.
struct PanicsOn3;
impl LayerCompute for PanicsOn3 {
    fn name(&self) -> &'static str {
        "panics-on-3"
    }
    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        if rows == 3 {
            panic!("compute bug");
        }
        Native.swiglu(w, x, rows, out)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn crafted_shapes_and_panicking_jobs_leave_the_compute_threads_running() {
    let dir = tempfile::tempdir().unwrap();
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: Some(control()),
        threads: 1,
        queue_rows: 64,
        quic: None,
        federation: None,
        compute: Arc::new(PanicsOn3),
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    let p = make_expert(dir.path(), "L0.E0", 5);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p}]}),
    )
    .await;
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let ch = dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap();
    let call = |t: pb::Tensor| {
        let ch = ch.clone();
        async move {
            ClusterMeshServiceClient::new(ch)
                .dispatch_expert_batch(pb::ExpertBatch {
                    items: vec![pb::ExpertWork {
                        expert_id: "L0.E0".into(),
                        tensor: Some(t),
                        routing_version: 1,
                        frame_rows: 0,
                    }],
                    ..Default::default()
                })
                .await
        }
    };
    // 64 x (2^57 + 1) values: 2^63 + 64, whose FP32 size wraps to 256 bytes in unchecked usize
    // arithmetic; the old server then allocated 2^63 floats on a compute thread and lost it
    let crafted = |data: Vec<u8>, enc: i32| pb::Tensor {
        data,
        encoding: enc,
        shape: vec![9 * 571, 174763, 160465489, H as u32],
    };
    for (data, enc) in [
        (vec![0u8; 256], quant::FP32),
        (vec![0u8; 128], quant::FP16),
        (vec![0u8; 0], quant::INT8),
    ] {
        let e = call(crafted(data, enc)).await.unwrap_err();
        assert_eq!(e.code(), tonic::Code::InvalidArgument, "{e:?}");
    }
    // a product past u64 is refused as well
    let e = call(pb::Tensor {
        data: vec![0u8; 256],
        encoding: quant::FP32,
        shape: vec![u32::MAX, u32::MAX, u32::MAX, H as u32],
    })
    .await
    .unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
    // one row of another model, twice this expert's width, is not two of its rows
    let e = call(pb::Tensor {
        data: quant::encode(&[0.5f32; 2 * H], quant::FP32).unwrap(),
        encoding: quant::FP32,
        shape: vec![1, 2 * H as u32],
    })
    .await
    .unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
    // a job that panics is an error reply, twice over, and the one thread goes on
    let x3 = vec![0.25f32; 3 * H];
    for _ in 0..2 {
        let e = call(pb::Tensor {
            data: quant::encode(&x3, quant::FP32).unwrap(),
            encoding: quant::FP32,
            shape: vec![3, H as u32],
        })
        .await
        .unwrap_err();
        assert_eq!(e.code(), tonic::Code::Internal, "{e:?}");
    }
    let x = vec![0.5f32; 2 * H];
    let ok = tokio::time::timeout(
        Duration::from_secs(5),
        call(pb::Tensor {
            data: quant::encode(&x, quant::FP32).unwrap(),
            encoding: quant::FP32,
            shape: vec![2, H as u32],
        }),
    )
    .await
    .expect("the compute thread still answers")
    .unwrap()
    .into_inner();
    assert_eq!(ok.items[0].status, pb::DispatchStatus::Ok as i32);
    let mut st = ctl(&r, json!({"op": "status"})).await;
    for _ in 0..100 {
        if st["busy"] == 0 {
            break; // the job's counters are restored just after its answer is sent
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        st = ctl(&r, json!({"op": "status"})).await;
    }
    assert_eq!(st["threads_alive"], 1);
    assert_eq!(st["panics"], 2);
    assert_eq!(st["busy"], 0);
    assert_eq!(st["queued_rows"], 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_share_over_the_link_size_goes_as_several_messages_with_the_same_answers() {
    let dir = tempfile::tempdir().unwrap();
    let r = start(dir.path(), Some(KEY), Arc::new(Native), false).await;
    let p0 = make_expert(dir.path(), "L0.E0", 7);
    let p1 = make_expert(dir.path(), "L0.E1", 8);
    ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p0, "precision": "fp32"},
                                        {"id": "L0.E1", "path": p1, "precision": "fp32"}]}),
    )
    .await;
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let mut s = 5u64;
    let n = 37; // E0 takes rows 0..30, E1 rows 30..37
    let rows: Vec<f32> = (0..n * H).map(|_| rnd(&mut s)).collect();
    let items = || {
        vec![
            Item {
                expert: "L0.E0".into(),
                row: 0,
                rows: 30,
                version: 1,
                host: 1,
                alternates: vec![],
                keep: false,
            },
            Item {
                expert: "L0.E1".into(),
                row: 30,
                rows: 7,
                version: 1,
                host: 1,
                alternates: vec![],
                keep: false,
            },
        ]
    };
    let whole = dp
        .dispatch_layer(layer(
            &rows,
            items(),
            HashMap::from([(1, host(1, &r, false))]),
        ))
        .await;
    assert_eq!(whole.calls.len(), 1);
    for enc in [quant::FP32, quant::INT8] {
        let mut h = host(1, &r, false);
        h.encoding = enc;
        let one = dp
            .dispatch_layer(layer(&rows, items(), HashMap::from([(1, h.clone())])))
            .await;
        h.max_bytes = 8 * 4 * H; // eight rows a message: E0 is cut into pieces
        let o = dp
            .dispatch_layer(layer(&rows, items(), HashMap::from([(1, h)])))
            .await;
        assert_eq!(o.items[0].status, 0, "{:?}", o.calls);
        assert_eq!(o.items[1].status, 0, "{:?}", o.calls);
        assert_eq!(o.calls.len(), 1, "one call record for the share");
        // row by row the expert gives the same numbers, and pieces cut at whole groups encode
        // to the bytes the uncut rows do
        if enc == quant::FP32 {
            assert_eq!(o.out, whole.out);
        }
        assert_eq!(o.out, one.out, "encoding {enc}");
    }
}
