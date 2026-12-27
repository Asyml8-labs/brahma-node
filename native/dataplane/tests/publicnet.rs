// SPDX-License-Identifier: AGPL-3.0-only
//! The public pool (publicnet.rs): record checks, the peer book's and provider store's caps, the
//! rate-limit keys, and the open ops with their per-source buckets.

use std::net::IpAddr;
use std::sync::Arc;

use brahma_dataplane::blake2b::ring_id;
use brahma_dataplane::federation::{sign_record, Protocol};
use brahma_dataplane::lanmesh::Identity;
use brahma_dataplane::publicnet::{
    check_addr, check_peer_record, check_provider_record, is_global, rate_key, subnet, PeerBook,
    ProviderStore, PublicNet, Settings, MAX_RECORD_BYTES,
};
use brahma_dataplane::relay::RelayDialer;
use serde_json::{json, Map, Value};

fn proto() -> Protocol {
    Protocol::of(Some(&json!("6.0"))).unwrap()
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

/// A public peer record of `i` at `addrs`, with `extra` fields over the defaults.
fn peer_rec(i: &Identity, addrs: Value, extra: Value) -> Value {
    let mut f = obj(
        json!({"kind": "peer", "public": true, "node_id": ring_id(&i.key),
                           "addrs": addrs, "capacity": 1.0, "models": [], "protocol": "6.0",
                           "software": "0.5.0"}),
    );
    f.extend(obj(extra));
    sign_record(i, &f, 120.0, now())
}

fn provider_rec(i: &Identity, item: &str, addr: &str) -> Value {
    let f = obj(
        json!({"kind": "provider", "item": item, "node_id": ring_id(&i.key),
                       "addrs": [addr], "capacity": 1.0, "models": [], "protocol": "6.0"}),
    );
    sign_record(i, &f, 600.0, now())
}

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

#[test]
fn rate_keys_subnets_and_global_addresses() {
    assert_eq!(rate_key(ip("1.2.3.4")), "1.2.3.4");
    assert_eq!(rate_key(ip("2001:db8:1:2:3:4:5:6")), "2001:db8:1:2::/64");
    assert_eq!(rate_key(ip("::ffff:1.2.3.4")), "1.2.3.4");
    assert_eq!(subnet("1.2.3.4"), "1.2.3.0/24");
    assert_eq!(subnet("2001:db8:1:2::9"), "2001:db8:1::/48");
    assert_eq!(subnet("relay@x"), "relay@x");
    for g in ["8.8.8.8", "1.1.1.1", "2606:4700::1111"] {
        assert!(is_global(ip(g)), "{g}");
    }
    for p in [
        "10.0.0.1",
        "127.0.0.1",
        "192.168.1.1",
        "172.16.0.1",
        "169.254.1.1",
        "100.64.0.1",
        "224.0.0.1",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fd00::1",
        "2001:db8::1",
        "::ffff:8.8.8.8",
    ] {
        assert!(!is_global(ip(p)), "{p}");
    }
    assert_eq!(
        check_addr(&json!("8.8.8.8:443"), false).unwrap(),
        "8.8.8.8:443"
    );
    assert!(check_addr(&json!("[2606:4700::1111]:443"), false).is_ok());
    assert!(check_addr(&json!("10.0.0.1:443"), false).is_err());
    assert!(check_addr(&json!("10.0.0.1:443"), true).is_ok());
    for bad in [
        json!("example.com:443"),
        json!("8.8.8.8:0"),
        json!("8.8.8.8"),
        json!(5),
    ] {
        assert!(check_addr(&bad, true).is_err(), "{bad}");
    }
}

#[test]
fn public_records_are_small_signed_global_and_name_their_own_id() {
    let i = Identity::generate();
    let p = proto();
    let t = now();
    let good = peer_rec(&i, json!(["8.8.8.8:7000"]), json!({}));
    assert!(check_peer_record(&good, false, t, &p).is_ok());
    // a LAN address: only in a lab
    let lan = peer_rec(&i, json!(["192.168.1.5:7000"]), json!({}));
    assert!(check_peer_record(&lan, false, t, &p)
        .unwrap_err()
        .contains("non-global"));
    assert!(check_peer_record(&lan, true, t, &p).is_ok());
    let cases = [
        (json!({"node_id": 12345}), "node id"),
        (json!({"public": false}), "not a public peer record"),
        (json!({"kind": "provider"}), "not a public peer record"),
        (json!({"capacity": 5000.0}), "capacity"),
        (json!({"models": (0..17).collect::<Vec<_>>()}), "models"),
        (
            json!({"relays": ["1.2.3.4:5"]}),
            "relay must be KEY@IP:port",
        ),
    ];
    for (extra, why) in cases {
        let r = peer_rec(&i, json!(["8.8.8.8:7000"]), extra.clone());
        let e = check_peer_record(&r, false, t, &p).unwrap_err();
        assert!(e.contains(why), "{extra}: {e}");
    }
    let five: Vec<String> = (1..=5).map(|n| format!("8.8.8.{n}:7000")).collect();
    let e = check_peer_record(&peer_rec(&i, json!(five), json!({})), false, t, &p).unwrap_err();
    assert!(e.contains("1..4"), "{e}");
    // reachable through a relay only
    let relayed = peer_rec(
        &i,
        json!([]),
        json!({"relays": [format!("{}@8.8.4.4:7001", "ab".repeat(32))]}),
    );
    assert!(check_peer_record(&relayed, false, t, &p).is_ok());
    // too big to pass around
    let big = peer_rec(
        &i,
        json!(["8.8.8.8:7000"]),
        json!({"zone": "z".repeat(MAX_RECORD_BYTES)}),
    );
    assert!(check_peer_record(&big, false, t, &p)
        .unwrap_err()
        .contains("too large"));
    // tampered after signing
    let mut forged = good.clone();
    forged["body"]["addrs"] = json!(["8.8.4.4:7000"]);
    assert!(check_peer_record(&forged, false, t, &p)
        .unwrap_err()
        .contains("signature"));
    // a lease longer than a record's
    let mut f = obj(good["body"].clone());
    f.remove("key");
    f.remove("expires");
    let long = sign_record(&i, &f, 3600.0, t);
    assert!(check_peer_record(&long, false, t, &p)
        .unwrap_err()
        .contains("longer"));
    // provider records: kind, a bounded item without control characters
    assert!(
        check_provider_record(&provider_rec(&i, "m:L0.E1", "8.8.8.8:7000"), false, t, &p).is_ok()
    );
    for item in ["", "a\nb", &"x".repeat(129)] {
        let r = provider_rec(&i, item, "8.8.8.8:7000");
        assert!(check_provider_record(&r, false, t, &p).is_err(), "{item:?}");
    }
    assert!(check_provider_record(&good, false, t, &p).is_err());
}

#[test]
fn the_peer_book_caps_subnets_its_size_and_k_buckets() {
    let own = Identity::generate();
    let t = now();
    let mut book = PeerBook::new(&own.key, 4, 2, 16, false, proto());
    let ids: Vec<Identity> = (0..6).map(|_| Identity::generate()).collect();
    // two per /24
    assert_eq!(
        book.add(
            &peer_rec(&ids[0], json!(["8.8.8.1:1"]), json!({})),
            false,
            t
        ),
        Ok(true)
    );
    assert_eq!(
        book.add(
            &peer_rec(&ids[1], json!(["8.8.8.2:1"]), json!({})),
            false,
            t
        ),
        Ok(true)
    );
    assert_eq!(
        book.add(
            &peer_rec(&ids[2], json!(["8.8.8.3:1"]), json!({})),
            false,
            t
        ),
        Ok(false)
    );
    assert_eq!(book.refused["subnet"], 1);
    // four in all
    assert_eq!(
        book.add(
            &peer_rec(&ids[3], json!(["9.9.9.1:1"]), json!({})),
            false,
            t
        ),
        Ok(true)
    );
    assert_eq!(
        book.add(
            &peer_rec(&ids[4], json!(["1.1.1.1:1"]), json!({})),
            false,
            t
        ),
        Ok(true)
    );
    assert_eq!(
        book.add(
            &peer_rec(&ids[5], json!(["4.4.4.4:1"]), json!({})),
            false,
            t
        ),
        Ok(false)
    );
    assert_eq!(book.refused["full"], 1);
    // this node's own record is never held
    assert_eq!(
        book.add(&peer_rec(&own, json!(["5.5.5.5:1"]), json!({})), false, t),
        Ok(false)
    );
    // only verified records are passed on; a dial at the same address verifies the entry
    assert!(book.sample(10).is_empty());
    let again = peer_rec(&ids[0], json!(["8.8.8.1:1"]), json!({}));
    book.add(&again, true, t).unwrap();
    assert_eq!(book.verified(), 1);
    assert_eq!(book.sample(10).len(), 1);
    // a move to a full subnet is refused
    std::thread::sleep(std::time::Duration::from_millis(5));
    let moved = peer_rec(&ids[3], json!(["8.8.8.9:1"]), json!({}));
    assert_eq!(book.add(&moved, false, now()), Ok(false));
    // closest() orders by XOR distance in the DHT keyspace
    let target = brahma_dataplane::publicnet::dht_id(&ids[4].key);
    assert_eq!(
        book.closest(target, 1, false)[0].body["key"],
        json!(ids[4].key)
    );
    // k-buckets: newcomers to a full bucket are refused, live entries kept
    let mut book = PeerBook::new(&own.key, 1000, 1000, 2, false, proto());
    for n in 0..24 {
        let i = Identity::generate();
        let _ = book.add(
            &peer_rec(&i, json!([format!("8.{n}.0.1:1")]), json!({})),
            false,
            t,
        );
    }
    assert!(book.refused.get("bucket").copied().unwrap_or(0) > 0);
    let mut per: std::collections::HashMap<u32, usize> = Default::default();
    for k in book.entries.keys() {
        *per.entry(book.bucket(k)).or_default() += 1;
    }
    assert!(per.values().all(|n| *n <= 2), "{per:?}");
}

#[test]
fn provider_records_are_capped_and_verified_ones_evict_unverified() {
    let p = proto();
    let t = now();
    let body = |r: &Value| check_provider_record(r, false, t, &p).unwrap();
    let mut st = ProviderStore::new(2, 2, 100, 1);
    let (a, b, c) = (
        Identity::generate(),
        Identity::generate(),
        Identity::generate(),
    );
    // one per subnet within an item
    let ra = provider_rec(&a, "m:L0.E0", "8.8.8.1:1");
    let rb_same = provider_rec(&b, "m:L0.E0", "8.8.8.2:1");
    assert!(st.put(&ra, &body(&ra), false));
    assert!(!st.put(&rb_same, &body(&rb_same), false));
    // a node's own record is kept even on a full subnet (the store is b's own)
    let mut own = ProviderStore::new(2, 2, 100, 1);
    assert!(own.put(&ra, &body(&ra), true));
    assert!(own.put_own(&rb_same, &body(&rb_same)));
    assert_eq!(own.get("m:L0.E0").len(), 2);
    // per item: a full item takes a verified record in place of an unverified one, never the reverse
    let rb = provider_rec(&b, "m:L0.E0", "9.9.9.1:1");
    let rc = provider_rec(&c, "m:L0.E0", "1.1.1.1:1");
    assert!(st.put(&rb, &body(&rb), false));
    assert!(!st.put(&rc, &body(&rc), false));
    assert!(st.put(&rc, &body(&rc), true));
    assert_eq!(st.count, 2);
    let got = st.get("m:L0.E0");
    assert_eq!(got[0]["body"]["key"], json!(c.key), "verified first");
    // per key across items
    let mut st = ProviderStore::new(16, 2, 100, 16);
    for (n, item) in ["m:L0.E1", "m:L0.E2", "m:L0.E3"].iter().enumerate() {
        let r = provider_rec(&a, item, "8.8.8.1:1");
        assert_eq!(st.put(&r, &body(&r), false), n < 2, "{item}");
    }
    // in all
    let mut st = ProviderStore::new(16, 16, 2, 16);
    for (n, k) in [&a, &b, &c].iter().enumerate() {
        let r = provider_rec(k, &format!("m:L1.E{n}"), &format!("8.8.{n}.1:1"));
        assert_eq!(st.put(&r, &body(&r), false), n < 2);
    }
}

fn pool(describe: Value, limits: (f64, f64, f64, f64)) -> Arc<PublicNet> {
    let s = Settings {
        limits,
        ..Settings::default()
    };
    PublicNet::new(
        Arc::new(Identity::generate()),
        proto(),
        s,
        obj(describe),
        vec![],
        Arc::new(RelayDialer::new(4)),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn the_open_ops_answer_within_per_source_buckets() {
    let net = pool(
        json!({"addrs": ["8.8.8.8:7000", "10.0.0.1:7000"], "capacity": 2.0, "models": ["m"],
               "protocol": "6.0", "software": "0.5.0"}),
        (0.001, 3.0, 0.001, 8.0),
    );
    // its own record lists only global addresses, signed for the record lease
    let own = net.record();
    assert!(check_peer_record(&own, false, now(), &proto()).is_ok());
    assert_eq!(own["body"]["addrs"], json!(["8.8.8.8:7000"]));
    let src = ip("203.0.113.9");
    assert!(net
        .handle("peer_hello", &json!({}), src)
        .await
        .unwrap_err()
        .contains("not a public op"));
    // pex_peers: the caller's record joins the book unverified (its address is not the caller's,
    // so it is not dialled), and only verified records are handed out
    let other = Identity::generate();
    let rec = peer_rec(&other, json!(["8.8.4.4:7000"]), json!({}));
    let r = net
        .handle("pex_peers", &json!({"record": rec}), src)
        .await
        .unwrap();
    assert_eq!(r["records"].as_array().unwrap().len(), 1);
    assert_eq!(r["records"][0]["body"]["key"], own["body"]["key"]);
    assert!(net.book.lock().unwrap().entries.contains_key(&other.key));
    // dht_provide: this node is among the closest it knows of, so it stores; dht_find returns it
    let pr = provider_rec(&other, "m:L0.E0", "8.8.4.4:7000");
    let bad = provider_rec(&other, "", "8.8.4.4:7000");
    let r = net
        .handle("dht_provide", &json!({"records": [pr, bad]}), src)
        .await
        .unwrap();
    assert_eq!(r["stored"], 1);
    let r = net
        .handle("dht_find", &json!({"item": "m:L0.E0"}), src)
        .await
        .unwrap();
    assert_eq!(r["providers"].as_array().unwrap().len(), 1);
    assert_eq!(r["nodes"][0]["body"]["key"], own["body"]["key"]);
    // three requests from this source: the burst is spent; another source still gets answers,
    // and an IPv6 caller is limited by its /64
    let e = net
        .handle("dht_find", &json!({"target": "00ff"}), src)
        .await
        .unwrap_err();
    assert!(e.contains("rate limited"), "{e}");
    assert!(net
        .handle("dht_find", &json!({"target": "00ff"}), ip("198.51.100.7"))
        .await
        .is_ok());
    for n in 0..3 {
        let a = ip(&format!("2001:db8:5:6::{n}"));
        assert!(net
            .handle("dht_find", &json!({"target": "1"}), a)
            .await
            .is_ok());
    }
    assert!(net
        .handle("dht_find", &json!({"target": "1"}), ip("2001:db8:5:6::99"))
        .await
        .is_err());
    assert!(net
        .handle("dht_find", &json!({"target": "not hex"}), ip("192.0.2.200"))
        .await
        .is_err());
}
