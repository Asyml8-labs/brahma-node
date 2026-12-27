// SPDX-License-Identifier: AGPL-3.0-only
//! Work receipts in brahma-expertd: two nodes' fronts with their receipt books on (control op
//! `receipts`), the token node's counts pushed and signed (`receipts_work`), the worker mirroring
//! the token node's published log over the LAN port (`receipts_mirror`, Control `receipts_log`),
//! both operator views, and who may read a log.

use std::path::Path;
use std::sync::Arc;

use brahma_dataplane::client::{DataPlane, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::pb;
use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use ring::rand::SystemRandom;
use ring::signature::Ed25519KeyPair;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const KEY: &str = "receipts-mesh-key";
const SECRET: &[u8] = b"receipts-control-secret-32-bytes";

fn self_signed() -> (Vec<u8>, Vec<u8>, rustls_pki_types::CertificateDer<'static>) {
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let params =
        rcgen::CertificateParams::new(vec![brahma_dataplane::meshca::TLS_NAME.into()]).unwrap();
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

/// A node key file as brahma/identity.py writes one (PKCS#8 PEM).
fn node_key(dir: &Path) -> String {
    let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    let path = dir.join("node.key");
    std::fs::write(
        &path,
        pem::encode(&pem::Pem::new("PRIVATE KEY", doc.as_ref())),
    )
    .unwrap();
    path.display().to_string()
}

async fn receipts_on(r: &Running, node_id: i64, dir: &Path, publish: bool) -> String {
    let v = ctl(
        r,
        json!({"op": "receipts", "identity": node_key(dir), "node_id": node_id,
               "dir": dir.display().to_string(), "publish": publish, "period_s": 3600,
               "mesh_key": KEY,
               "arch": {"hidden": 64, "head_dim": 16, "heads": 4, "kv_heads": 2, "ffn": 32,
                        "neuron_group": 128}}),
    )
    .await;
    assert_eq!(v["ok"], true, "{v}");
    v["key"].as_str().unwrap().to_string()
}

fn receipts_log(after: i64) -> pb::ControlRequest {
    pb::ControlRequest {
        op: "receipts_log".into(),
        json: json!({"after": after}).to_string(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_worker_mirrors_the_token_nodes_signed_log_over_the_lan_port() {
    let (token, der) = start(true).await;
    let (worker, _) = start(false).await;
    let (d1, d2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let issuer = receipts_on(&token, 1, d1.path(), true).await;
    let worker_key = receipts_on(&worker, 2, d2.path(), false).await;

    // the token node's loop counted work node 2 did; at stop it signs it at once
    let v = ctl(
        &token,
        json!({"op": "receipts_work",
               "work": [{"worker": 2, "key": worker_key, "model": "tiny", "kind": "expert",
                         "calls": 3, "rows": 12, "vertices": ["L0.E1", "L1.E0"], "more": false},
                        {"worker": 2, "key": worker_key, "model": "tiny", "kind": "attn",
                         "calls": 1, "rows": 4, "vertices": ["L0/kv0"], "more": false}],
               "verified": [{"worker": 2, "model": "tiny", "kind": "expert", "rows": 6}]}),
    )
    .await;
    assert_eq!(v["ok"], true, "{v}");
    let pending = ctl(&token, json!({"op": "receipts_operator"})).await;
    assert_eq!(pending["pending_this_period"][0]["worker"], 2);
    let v = ctl(&token, json!({"op": "receipts_work", "flush": true})).await;
    let r = &v["batch"]["receipts"][0]["body"];
    assert_eq!(r["worker"], json!({"node": 2, "key": worker_key}));
    assert_eq!(r["rows"], json!({"attn": 4, "expert": 12}));
    assert_eq!(r["kflop_per_row"], json!({"attn": 12, "expert": 12}));

    let peers = json!([{"node": 1, "key": null, "addr": token.listen.to_string()}]);
    let v = ctl(&worker, json!({"op": "receipts_mirror", "peers": peers})).await;
    let st = &v["mirrors"]["1"];
    assert_eq!(
        (st["head"].clone(), st["added"].clone()),
        (json!(0), json!(1)),
        "{v}"
    );
    assert_eq!(st["key"], issuer);
    let view = ctl(&worker, json!({"op": "receipts_operator"})).await;
    assert_eq!(view["work_i_did_for_others"][0]["rows"], 16, "{view}");
    assert_eq!(view["work_i_did_for_others"][0]["verified_rows"], 6);
    assert_eq!(view["mirrors"]["1"]["head"], 0);
    let rep = json!({worker_key.clone(): 0.75});
    let mine = ctl(
        &token,
        json!({"op": "receipts_operator", "reputation": rep}),
    )
    .await;
    let me = &mine["work_others_did_for_me"][&worker_key];
    assert_eq!(
        (me["receipts"].clone(), me["reputation"].clone()),
        (json!(1), json!(0.75))
    );
    assert_eq!(mine["log"]["ok"], true);

    // a member that does not publish says so; a peer it cannot reach is a status, not a failure
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let lan = |r: &Running| {
        ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap())
    };
    let resp = lan(&worker)
        .control(receipts_log(-1))
        .await
        .unwrap()
        .into_inner();
    assert!(
        !resp.ok && resp.error.contains("receipts_publish is off"),
        "{resp:?}"
    );
    let page = lan(&token)
        .control(receipts_log(-1))
        .await
        .unwrap()
        .into_inner();
    assert!(page.ok && page.json.contains(&issuer));
    let gone = json!([{"node": 9, "error": "no route to node 9"},
                      {"node": 1, "key": issuer, "addr": token.listen.to_string()}]);
    let v = ctl(&worker, json!({"op": "receipts_mirror", "peers": gone})).await;
    assert_eq!(v["mirrors"]["9"]["error"], "no route to node 9");
    assert_eq!(v["mirrors"]["1"]["added"], 0);

    // the federation port: members only (a session), refused before anything is read
    let t = Trust::Pinned {
        cert: der.unwrap(),
        session: None,
    };
    let fed = dp
        .channel(&token.federation.unwrap().to_string(), &t)
        .unwrap();
    let e = ClusterMeshServiceClient::new(fed)
        .control(receipts_log(-1))
        .await
        .unwrap_err();
    assert_eq!(e.code(), tonic::Code::PermissionDenied);
}

#[tokio::test(flavor = "multi_thread")]
async fn receipts_are_off_until_the_node_turns_them_on() {
    let (r, _) = start(false).await;
    let v = ctl(&r, json!({"op": "receipts_operator"})).await;
    assert_eq!(
        v,
        json!({"ok": false, "error": "receipts are off on this node"})
    );
    let dp = DataPlane::new(Some(KEY)).unwrap();
    let mut c =
        ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap());
    let resp = c.control(receipts_log(-1)).await.unwrap().into_inner();
    assert!(
        !resp.ok && resp.error == "receipts are off on this node",
        "{resp:?}"
    );
}
