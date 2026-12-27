// SPDX-License-Identifier: AGPL-3.0-only
//! Federation relays (relay.rs): a node behind NAT registers with its key, a dialer's bytes reach
//! the node's local port through the splice, and the relay's limits hold.

use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::lanmesh::Identity;
use brahma_dataplane::relay::{
    listen_transcript, parse_target, Limits, RelayDialer, RelayListener, RelayServer,
    SourceBuckets, TokenBucket,
};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

/// A local "federation port" that echoes every byte back.
async fn echo() -> String {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else {
                return;
            };
            tokio::spawn(async move {
                let (mut r, mut w) = s.split();
                let _ = tokio::io::copy(&mut r, &mut w).await;
            });
        }
    });
    addr
}

async fn relay(limits: Limits) -> Arc<RelayServer> {
    RelayServer::start(
        Arc::new(Identity::generate()),
        "127.0.0.1:0".parse().unwrap(),
        limits,
    )
    .await
    .unwrap()
}

async fn until(mut cond: impl FnMut() -> bool, secs: f64) -> bool {
    let end = std::time::Instant::now() + Duration::from_secs_f64(secs);
    while std::time::Instant::now() < end {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    cond()
}

/// One line-JSON exchange with the relay: send `msg`, read one answer.
async fn ask(addr: std::net::SocketAddr, msg: Value) -> Value {
    let s = TcpStream::connect(addr).await.unwrap();
    let (r, mut w) = s.into_split();
    w.write_all(format!("{msg}\n").as_bytes()).await.unwrap();
    let mut line = String::new();
    BufReader::new(r).read_line(&mut line).await.unwrap();
    serde_json::from_str(&line).unwrap()
}

async fn round_trip(addr: &str, data: &[u8]) -> Vec<u8> {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(data).await.unwrap();
    let mut got = vec![0u8; data.len()];
    tokio::time::timeout(Duration::from_secs(5), s.read_exact(&mut got))
        .await
        .expect("no answer through the relay")
        .unwrap();
    got
}

#[test]
fn targets_and_transcripts() {
    assert_eq!(
        parse_target("ab@1.2.3.4:5"),
        (Some("ab".into()), "1.2.3.4:5".into())
    );
    assert_eq!(parse_target("1.2.3.4:5"), (None, "1.2.3.4:5".into()));
    assert_eq!(parse_target("@1.2.3.4:5"), (None, "1.2.3.4:5".into()));
    // the listen proof binds the nonce, the node's key and the relay's key
    let t = listen_transcript("n", "k", "r");
    assert!(t.starts_with(b"brahma-relay-listen-v1|"));
    assert_ne!(t, listen_transcript("n", "r", "k"));
}

#[test]
fn token_buckets_refill_and_cap_sources() {
    // an hour-long refill: no pause between these calls on a busy machine can add a token
    let mut b = TokenBucket::new(1.0 / 3600.0, 3.0);
    assert!(b.try_take(1.0) && b.try_take(1.0) && b.try_take(1.0));
    assert!(!b.try_take(1.0));
    // 1 ms refill: after the sleep there is always at least one token
    let mut b = TokenBucket::new(1000.0, 1.0);
    assert!(b.try_take(1.0));
    std::thread::sleep(Duration::from_millis(10));
    assert!(b.try_take(1.0));
    let mut s = SourceBuckets::new(0.001, 2.0, 2);
    assert!(s.try_take("a") && s.try_take("a") && !s.try_take("a"));
    assert!(s.try_take("b"), "each source has its own bucket");
    for i in 0..10 {
        s.try_take(&format!("x{i}")); // bounded: old sources are forgotten, nothing grows
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn bytes_reach_the_node_behind_the_relay_end_to_end() {
    let r = relay(Limits::default()).await;
    let local = echo().await;
    let node = Arc::new(Identity::generate());
    let relay_spec = format!("{}@{}", relay_key(&r).await, r.addr);
    let l = RelayListener::start(
        node.clone(),
        &relay_spec,
        &local,
        Duration::from_secs(30),
        4,
        100.0,
    );
    assert!(
        until(
            || l.registered.load(std::sync::atomic::Ordering::Relaxed),
            5.0
        )
        .await
    );
    assert_eq!(r.summary()["listeners"], 1);
    let d = RelayDialer::new(4);
    let fwd = d.forwarder(&relay_spec, &node.key).await.unwrap();
    assert_eq!(d.address(&relay_spec, &node.key), Some(fwd.clone()));
    assert_eq!(
        round_trip(&fwd, b"through the relay").await,
        b"through the relay"
    );
    // a second connection is a second circuit
    assert_eq!(round_trip(&fwd, b"again").await, b"again");
    assert!(until(|| r.summary()["circuits"].as_u64() >= Some(2), 5.0).await);
    l.stop();
    r.stop();
}

/// The relay's key, as it hands it out in a listen challenge.
async fn relay_key(r: &RelayServer) -> String {
    let v = ask(
        r.addr,
        json!({"op": "listen", "key": Identity::generate().key}),
    )
    .await;
    v["key"].as_str().unwrap().to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_listener_must_prove_its_key_and_a_wrong_relay_key_is_left() {
    let r = relay(Limits::default()).await;
    let victim = Identity::generate();
    // a forged registration: someone else's key, signed with another key
    let s = TcpStream::connect(r.addr).await.unwrap();
    let (rd, mut w) = s.into_split();
    let mut rd = BufReader::new(rd);
    w.write_all(format!("{}\n", json!({"op": "listen", "key": victim.key})).as_bytes())
        .await
        .unwrap();
    let mut line = String::new();
    rd.read_line(&mut line).await.unwrap();
    let ch: Value = serde_json::from_str(&line).unwrap();
    let forger = Identity::generate();
    let sig = forger.sign(&listen_transcript(
        ch["nonce"].as_str().unwrap(),
        &victim.key,
        ch["key"].as_str().unwrap(),
    ));
    w.write_all(format!("{}\n", json!({"sig": sig})).as_bytes())
        .await
        .unwrap();
    line.clear();
    rd.read_line(&mut line).await.unwrap();
    assert!(line.contains("does not verify"), "{line}");
    assert_eq!(r.summary()["listeners"], 0);
    // not a key at all
    let v = ask(r.addr, json!({"op": "listen", "key": "zz"})).await;
    assert_eq!(v["ok"], false);
    // a listener told to expect another relay key does not register
    let l = RelayListener::start(
        Arc::new(Identity::generate()),
        &format!("{}@{}", "ab".repeat(32), r.addr),
        "127.0.0.1:1",
        Duration::from_secs(30),
        4,
        100.0,
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!l.registered.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(r.summary()["listeners"], 0);
    l.stop();
}

#[tokio::test(flavor = "multi_thread")]
async fn no_such_listener_unknown_circuits_and_circuit_and_connect_limits() {
    let limits = Limits {
        circuits_per_listener: 1,
        connects_per_s: 0.001,
        connect_burst: 3.0,
        ..Limits::default()
    };
    let r = relay(limits).await;
    let v = ask(r.addr, json!({"op": "connect", "key": "ab".repeat(32)})).await;
    assert_eq!(v["error"], "relay: no such listener");
    let v = ask(r.addr, json!({"op": "accept", "id": "nope"})).await;
    assert_eq!(v["error"], "relay: unknown circuit");
    let v = ask(r.addr, json!({"op": "dance"})).await;
    assert_eq!(v["error"], "relay: unknown op");
    // one circuit per listener: a second one while the first is open is refused
    let local = echo().await;
    let node = Arc::new(Identity::generate());
    let l = RelayListener::start(
        node.clone(),
        &r.addr.to_string(),
        &local,
        Duration::from_secs(30),
        4,
        100.0,
    );
    assert!(
        until(
            || l.registered.load(std::sync::atomic::Ordering::Relaxed),
            5.0
        )
        .await
    );
    let open = TcpStream::connect(r.addr).await.unwrap();
    let (ord, mut ow) = open.into_split();
    ow.write_all(format!("{}\n", json!({"op": "connect", "key": node.key})).as_bytes())
        .await
        .unwrap();
    let mut ord = BufReader::new(ord);
    let mut line = String::new();
    ord.read_line(&mut line).await.unwrap();
    assert!(line.contains("true"), "{line}");
    let v = ask(r.addr, json!({"op": "connect", "key": node.key})).await;
    assert_eq!(v["error"], "relay: circuit limit");
    // connect attempts per source address: the burst (3) is spent
    let v = ask(r.addr, json!({"op": "connect", "key": node.key})).await;
    assert_eq!(v["error"], "relay: rate limited");
    assert!(r.summary()["refused"].as_u64().unwrap() >= 5);
    drop(ow);
    l.stop();
    r.stop();
}

#[tokio::test(flavor = "multi_thread")]
async fn listeners_per_address_are_capped() {
    let r = relay(Limits {
        listeners_per_ip: 2,
        ..Limits::default()
    })
    .await;
    let ls: Vec<_> = (0..3)
        .map(|_| {
            RelayListener::start(
                Arc::new(Identity::generate()),
                &r.addr.to_string(),
                "127.0.0.1:1",
                Duration::from_secs(30),
                4,
                100.0,
            )
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let registered = ls
        .iter()
        .filter(|l| l.registered.load(std::sync::atomic::Ordering::Relaxed))
        .count();
    assert_eq!(registered, 2);
    assert_eq!(r.summary()["listeners"], 2);
    for l in ls {
        l.stop();
    }
}
