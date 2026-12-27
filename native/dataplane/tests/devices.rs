// SPDX-License-Identifier: AGPL-3.0-only
//! The devices hub inside brahma-expertd (devices/): a device attaches over a real WebSocket,
//! proves its key, receives a hosted expert's weights, and answers the expert's items, which a
//! LAN DispatchExpertBatch sends it; what it does not answer computes here. Also the browser
//! page, refusals and revocation.

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::client::{DataPlane, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::devices::apb::{self, frame::Kind};
use brahma_dataplane::devices::{wire, ws};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use brahma_dataplane::quant;
use brahma_dataplane::store::{open_expert, write_expert, Precision};
use half::f16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::TcpStream;

const H: usize = 64;
const F: usize = 32;
const KEY: &str = "devices-mesh-key";
const SECRET: &[u8] = b"devices-control-secret-32-bytes!";
const DEVICE: &str = "d-0123456789ab";
const ROOT: &str = "test-devices-secret";
const MASK: Option<[u8; 4]> = Some([9, 8, 7, 6]);

fn make_expert(dir: &Path, id: &str) -> std::path::PathBuf {
    let mut s = 11u64;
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

fn devices_json(dir: &Path, revoked: bool) {
    let d = json!({"secret": ROOT, "devices": {DEVICE: {"name": "Test tablet", "created": 1,
                    "revoked": if revoked { json!(1700000000) } else { Value::Null }}}});
    std::fs::write(dir.join("devices.json"), d.to_string()).unwrap();
}

async fn start() -> Running {
    expertd::start(expertd::Config {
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
        federation: None,
        chat: None,
        files: None,
        generate: None,
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
    })
    .await
    .unwrap()
}

async fn ctl(r: &Running, req: Value) -> Value {
    let s = TcpStream::connect(r.control.unwrap()).await.unwrap();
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

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// One HTTP exchange on the devices port: (status line, head, body).
async fn http(port: u16, path: &str, host: &str) -> (String, String, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).await.unwrap();
    let (head, body) = out.split_once("\r\n\r\n").unwrap();
    (
        head.lines().next().unwrap().to_string(),
        head.to_string(),
        body.to_string(),
    )
}

struct Dev {
    r: ws::Reader<BufReader<OwnedReadHalf>>,
    w: OwnedWriteHalf,
    sealer: wire::Sealer,
    opener: wire::Opener,
}

impl Dev {
    async fn send(&mut self, f: apb::Frame) {
        let m = self.sealer.seal(&f);
        self.w
            .write_all(&ws::encode(ws::OP_BINARY, &m, MASK))
            .await
            .unwrap();
    }

    /// The next frame that is not a heartbeat; None when the connection closed.
    async fn recv(&mut self) -> Option<apb::Frame> {
        loop {
            match self.r.recv().await {
                Ok(ws::Msg::Binary(b)) => {
                    let f = if b[..8] == [0u8; 8] {
                        wire::open_clear(&b).unwrap()
                    } else {
                        self.opener.open(&b).unwrap()
                    };
                    if !matches!(f.kind, Some(Kind::Heartbeat(_))) {
                        return Some(f);
                    }
                }
                Ok(ws::Msg::Ping(_)) => {}
                _ => return None,
            }
        }
    }
}

async fn clear_recv(r: &mut ws::Reader<BufReader<OwnedReadHalf>>) -> apb::Frame {
    match r.recv().await.unwrap() {
        ws::Msg::Binary(b) => wire::open_clear(&b).unwrap(),
        m => panic!("{m:?}"),
    }
}

/// Attach as `id` with `key`: Ok(the device) or Err(the parent's Error message).
async fn attach(port: u16, id: &str, key: &[u8; 32], budget: u64) -> Result<Dev, String> {
    let s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let (rd, mut w) = s.into_split();
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    w.write_all(format!("GET {} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n", wire::PATH).as_bytes()).await.unwrap();
    let mut br = BufReader::new(rd);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        br.read_line(&mut line).await.unwrap();
        head.push_str(&line);
        if line == "\r\n" {
            break;
        }
    }
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    assert!(head.contains(&ws::accept_key(ws_key)));
    let mut r = ws::Reader::client(br, wire::MAX_MESSAGE);
    let dn = [5u8; 32];
    let hello = wire::frame(Kind::Hello(apb::Hello {
        version: 1,
        device_id: id.into(),
        device_nonce: dn.to_vec(),
        platform: "test".into(),
        app_version: "0.1".into(),
    }));
    let m = wire::clear(&hello).unwrap();
    w.write_all(&ws::encode(ws::OP_BINARY, &m, MASK))
        .await
        .unwrap();
    let ch = match clear_recv(&mut r).await.kind {
        Some(Kind::Challenge(c)) => c,
        Some(Kind::Error(e)) => return Err(e.message),
        k => panic!("{}", wire::kind_name(&k)),
    };
    assert_eq!(ch.parent_node_id, 3);
    // a device with the wrong key sees the parent's proof fail, and its own fails at the parent
    let wrong = ch.parent_proof != wire::parent_proof(key, id, &dn, &ch.parent_nonce, 3).to_vec();
    let dp = wire::device_proof(key, id, &dn, &ch.parent_nonce, 3);
    let proof = wire::frame(Kind::Proof(apb::Proof {
        device_proof: dp.to_vec(),
    }));
    w.write_all(&ws::encode(
        ws::OP_BINARY,
        &wire::clear(&proof).unwrap(),
        MASK,
    ))
    .await
    .unwrap();
    let (d2p, p2d) = wire::session_keys(key, &dn, &ch.parent_nonce);
    let mut dev = Dev {
        r,
        w,
        sealer: wire::Sealer::new(&d2p, wire::D2P),
        opener: wire::Opener::new(&p2d, wire::P2D),
    };
    dev.send(wire::frame(Kind::Capabilities(apb::Capabilities {
        memory_budget_bytes: budget,
        cores: 4,
        encodings: vec![0, 1, 2, 3],
        device_model: "Test-1".into(),
        max_inflight: 2,
        ..Default::default()
    })))
    .await;
    if wrong {
        assert!(
            dev.recv().await.is_none(),
            "the parent closes the connection"
        );
        return Err("wrong key".into());
    }
    Ok(dev)
}

fn lan(r: &Running) -> ClusterMeshServiceClient<tonic::transport::Channel> {
    let dp = DataPlane::new(Some(KEY)).unwrap();
    ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap())
}

async fn until<F: Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send>>>(
    what: &str,
    f: F,
) {
    for _ in 0..100 {
        if f().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("timed out waiting for {what}");
}

const ECHO: u8 = 0;
const SILENT: u8 = 1;

#[tokio::test(flavor = "multi_thread")]
async fn a_device_attaches_holds_an_expert_and_answers_its_items() {
    let dir = tempfile::tempdir().unwrap();
    devices_json(dir.path(), false);
    let r = Arc::new(start().await);
    let p = make_expert(dir.path(), "L0.E0");
    let v = ctl(
        &r,
        json!({"op": "set", "experts": [{"id": "L0.E0", "path": p, "precision": "fp32"}]}),
    )
    .await;
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(
        ctl(&r, json!({"op": "status"})).await["devices"]["on"],
        false
    );
    let port = free_port();
    let browser = concat!(env!("CARGO_MANIFEST_DIR"), "/../../brahma/devices/browser");
    let v = ctl(
        &r,
        json!({"op": "devices", "port": port, "bind": "127.0.0.1", "home": dir.path(), "node_id": 3,
               "browser_dir": browser, "version": "9.9.9"}),
    )
    .await;
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(v["port"], port);
    assert_eq!(v["paired"], 1);
    // a second request finds the running hub
    assert_eq!(
        ctl(&r, json!({"op": "devices", "port": 1})).await["port"],
        port
    );

    // the browser page, with its CSP and the version filled in
    let (line, head, body) = http(port, "/brahma/host", &format!("127.0.0.1:{port}")).await;
    assert!(line.contains("200"), "{line}");
    assert!(
        head.contains(&format!("connect-src 'self' ws://127.0.0.1:{port};")),
        "{head}"
    );
    assert!(body.contains("9.9.9") && !body.contains("__BRAHMA_VERSION__"));
    let (line, _, body) = http(port, "/brahma/host/info", "localhost").await;
    assert!(line.contains("200"));
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({"secure": null})
    );
    assert!(http(port, "/brahma/host", "evil host")
        .await
        .0
        .contains("404"));
    assert!(http(port, "/brahma/host/../../x", "a")
        .await
        .0
        .contains("404"));
    assert!(http(port, wire::PATH, "a").await.0.contains("426"));

    // refusals: an unknown device, a wrong key
    let key = wire::device_key(ROOT, DEVICE);
    let other = "d-ffffffffffff";
    let err = attach(port, other, &wire::device_key(ROOT, other), 1 << 20)
        .await
        .err()
        .unwrap();
    assert_eq!(err, "unknown or revoked device");
    assert!(attach(port, DEVICE, &[1u8; 32], 1 << 20).await.is_err());

    // the paired device gets the expert's raw payload: the file's FP16 body, gate, up, down
    let file = std::fs::read(&p).unwrap();
    let payload = file[file.len() - 6 * H * F..].to_vec();
    let mut dev = attach(port, DEVICE, &key, payload.len() as u64)
        .await
        .unwrap();
    let spec = match dev.recv().await.unwrap().kind {
        Some(Kind::Assign(a)) => a.experts[0].clone(),
        k => panic!("{}", wire::kind_name(&k)),
    };
    assert_eq!(
        (spec.expert_id.as_str(), spec.hidden, spec.ffn),
        ("L0.E0", H as u32, F as u32)
    );
    assert_eq!(spec.size, payload.len() as u64);
    assert_eq!(spec.sha256, Sha256::digest(&payload).to_vec());
    let mut got = Vec::new();
    loop {
        match dev.recv().await.unwrap().kind {
            Some(Kind::WeightChunk(c)) => {
                assert_eq!(c.offset as usize, got.len());
                got.extend_from_slice(&c.data);
                if c.last {
                    break;
                }
            }
            k => panic!("{}", wire::kind_name(&k)),
        }
    }
    assert_eq!(got, payload);
    dev.send(wire::frame(Kind::Loaded(apb::Loaded {
        expert_id: "L0.E0".into(),
        ok: true,
        error: String::new(),
    })))
    .await;
    let rr = r.clone();
    until("the expert on the device", move || {
        let rr = rr.clone();
        Box::pin(async move { ctl(&rr, json!({"op": "status"})).await["devices"]["experts"] == 1 })
    })
    .await;

    // the device answers calls (echoing its input) or stays silent, as the test says
    let mode = Arc::new(AtomicU8::new(ECHO));
    let (tx, mut errors) = tokio::sync::mpsc::unbounded_channel::<String>();
    let m = mode.clone();
    tokio::spawn(async move {
        while let Some(f) = dev.recv().await {
            match f.kind {
                Some(Kind::Call(c)) if m.load(Ordering::SeqCst) == ECHO => {
                    let items = c
                        .items
                        .into_iter()
                        .map(|i| apb::ItemResult {
                            expert_id: i.expert_id,
                            status: apb::Status::Ok as i32,
                            output: i.tensor,
                        })
                        .collect();
                    dev.send(wire::frame(Kind::Result(apb::Result {
                        call_id: c.call_id,
                        items,
                        compute_ms: 0.1,
                    })))
                    .await;
                }
                Some(Kind::Error(e)) => {
                    let _ = tx.send(e.message);
                }
                _ => {}
            }
        }
        let _ = tx.send("closed".into());
    });

    let x: Vec<f32> = (0..H).map(|i| (i as f32 - 30.0) / 50.0).collect();
    let t = pb::Tensor {
        data: quant::encode(&x, quant::FP32).unwrap(),
        encoding: quant::FP32,
        shape: vec![1, H as u32],
    };
    let batch = pb::ExpertBatch {
        items: vec![pb::ExpertWork {
            expert_id: "L0.E0".into(),
            tensor: Some(t.clone()),
            ..Default::default()
        }],
        ..Default::default()
    };
    let res = lan(&r)
        .dispatch_expert_batch(batch.clone())
        .await
        .unwrap()
        .into_inner();
    assert!(res.items[0].on_device, "{res:?}");
    assert_eq!(res.items[0].output.as_ref().unwrap(), &t);

    // silent: the item computes here once the device's timeout passes
    mode.store(SILENT, Ordering::SeqCst);
    let res = lan(&r)
        .dispatch_expert_batch(batch)
        .await
        .unwrap()
        .into_inner();
    let w = open_expert("L0.E0", &p, Precision::Fp32, None).unwrap();
    let mut want = vec![0f32; H];
    Native.swiglu(&w, &x, 1, &mut want).unwrap();
    assert!(!res.items[0].on_device);
    let out = res.items[0].output.as_ref().unwrap();
    assert_eq!(quant::decode(&out.data, out.encoding, H).unwrap(), want);
    let st = ctl(&r, json!({"op": "status"})).await["devices"].clone();
    assert_eq!(st["summary"]["ok"], 1, "{st}");
    assert_eq!(st["summary"]["timeouts"], 1, "{st}");
    assert_eq!(st["devices"][0]["name"], "Test tablet");
    assert_eq!(st["devices"][0]["model"], "Test-1");

    // revoking it closes the session within a watch period, and the expert computes here again
    devices_json(dir.path(), true);
    let why = tokio::time::timeout(Duration::from_secs(10), errors.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(why, "revoked");
    let st = ctl(&r, json!({"op": "status"})).await["devices"].clone();
    assert_eq!(
        (st["connected"].clone(), st["experts"].clone()),
        (json!(0), json!(0)),
        "{st}"
    );
    assert_eq!(st["devices"][0]["connected"], false);
    assert!(attach(port, DEVICE, &key, 1 << 20).await.is_err());
}
