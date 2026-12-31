// SPDX-License-Identifier: AGPL-3.0-only
//! Membership in brahma-expertd: LAN discovery (beacons, replay protection, SWIM suspicion, the
//! leader's view) and the automatic LAN mesh (hellos, the handshake, join requests). These were
//! the Python tests of brahma/discovery.py and brahma/lanmesh.py (tests/test_lanmesh.py,
//! test_leases.py, test_components.py, test_security_*.py, test_version.py).

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::discovery::{
    self, members_of, now_s, view_digest, Discovery, Fetch, Link, Settings, State, BEACON_WINDOW_S,
};
use brahma_dataplane::lanmesh::{
    self, code_text, handshake, keeper, lan_peer, lines, make_hello, mesh_id, models_note,
    read_hello, same_model, Account, Hooks, Identity, LanMesh, Mine, Model, PeerInfo, Timing,
};
use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Map, Value};
use tokio::net::{TcpListener, TcpStream};

const PROTOCOL: &str = "6.0";
const GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 10, 1);

fn free_udp() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn free_tcp() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn info(nid: i64, extra: Value) -> Map<String, Value> {
    let mut m = json!({"node_id": nid, "host": "127.0.0.1", "port": 1, "board": 1, "tier": "mid", "capacity": 1.0,
                       "software": "0.5.0", "protocol": PROTOCOL})
    .as_object()
    .cloned()
    .unwrap();
    if let Value::Object(e) = extra {
        m.extend(e);
    }
    m
}

fn settings(nid: i64, key: Option<&str>) -> Settings {
    Settings {
        node_id: nid,
        group: GROUP,
        port: 1,
        interface: Ipv4Addr::LOCALHOST,
        interval_s: 0.5,
        miss_limit: 3,
        suspect_s: 3.0,
        key: key.map(|k| k.as_bytes().to_vec()),
        insecure: false,
    }
}

/// Node 1, a coordinator, with mesh key "k", started.
fn disc() -> State {
    let mut d = State::new(
        settings(1, Some("k")),
        info(1, json!({"coordinator": true})),
        now_s(),
    );
    d.start(now_s());
    d
}

/// Another node's protocol state: it signs beacons as node `nid` would.
fn peer(nid: i64, extra: Value) -> State {
    State::new(settings(nid, Some("k")), info(nid, extra), now_s())
}

fn signed(p: &mut State, kv: Value, now: f64) -> Vec<u8> {
    let mut body = p.payload(now);
    if let Value::Object(m) = kv {
        body.extend(m);
    }
    p.sign(&serde_json::to_vec(&Value::Object(body)).unwrap())
}

fn lan_peer_rec(last_seen: f64, heard: &[(i64, f64)]) -> discovery::Peer {
    discovery::Peer {
        info: Map::new(),
        last_seen,
        suspect_since: None,
        expires: None,
        heard: heard.iter().copied().collect(),
    }
}

// -- discovery: suspicion, indirect evidence, leaving -----------------------------------------

#[test]
fn a_silent_peer_that_others_still_hear_stays_in_the_view() {
    let mut d = disc();
    d.s.suspect_s = 1.0;
    let now = now_s();
    d.peers.insert(2, lan_peer_rec(now - 10.0, &[]));
    d.peers.insert(3, lan_peer_rec(now, &[(2, 0.3)]));
    d.expire(now);
    assert!(
        d.peers.contains_key(&2) && d.suspects().is_empty(),
        "3 hears it: just not reaching us"
    );
    d.peers.get_mut(&3).unwrap().heard.clear();
    d.expire(now);
    assert_eq!(d.suspects(), vec![2]);
    d.expire(now + 1.5);
    assert!(!d.peers.contains_key(&2));
}

#[test]
fn a_stalled_loop_does_not_expire_its_peers() {
    let mut d = disc();
    let now = now_s();
    d.peers.insert(2, lan_peer_rec(now - 4.0, &[]));
    d.last_expire = now - 4.0; // this node's own loop last ran 4 s ago
    d.expire(now);
    assert!(d.peers.contains_key(&2), "kept, and given a fresh window");
    d.peers.get_mut(&2).unwrap().last_seen = now - 4.0;
    d.expire(now + 0.1);
    assert!(d.peers.contains_key(&2) && d.suspects() == vec![2]);
    // Later expiries run on time (gaps under the window), so the suspicion runs out.
    let mut t = now + 0.1;
    while t < now + 0.2 + d.s.suspect_s {
        t += 1.0;
        d.expire(t);
    }
    assert!(!d.peers.contains_key(&2));
}

#[test]
fn beacons_carry_a_bounded_heard_list() {
    let mut d = disc();
    let now = now_s();
    for n in 2..8 {
        d.peers
            .insert(n, lan_peer_rec(now - if n < 5 { 0.1 } else { 9.0 }, &[]));
    }
    let mut fed = lan_peer_rec(now, &[]);
    fed.expires = Some(now + 60.0); // federated: not vouched for
    d.peers.insert(9, fed);
    let heard: Vec<i64> = d.heard(now).into_iter().map(|(n, _)| n).collect();
    assert_eq!(heard, vec![2, 3, 4]);
    let h = State::clean_heard(Some(
        &json!({"2": 0.1, "x": 1, "3": -1, "4": 1e9, "5": true, "6": 2}),
    ));
    assert_eq!(h, BTreeMap::from([(2, 0.1), (6, 2.0)]));
    assert!(State::clean_heard(Some(&json!(["2"]))).is_empty());
}

#[test]
fn a_member_that_does_not_hear_this_node_gets_its_beacons_by_unicast() {
    let mut d = disc();
    let t = now_s();
    let to = |d: &mut State, n: i64, host: &str, heard: &[(i64, f64)], at: f64| {
        let mut p = lan_peer_rec(at, heard);
        p.info.insert("host".into(), json!(host));
        d.peers.insert(n, p);
    };
    let deaf: std::net::Ipv4Addr = "10.0.0.2".parse().unwrap();
    // 3 hears this node; 2 does not, which at first may only mean that it just started
    for i in 0..=6 {
        let at = t + 0.5 * i as f64;
        to(&mut d, 2, "10.0.0.2", &[], at);
        to(&mut d, 3, "10.0.0.3", &[(1, 0.1)], at);
        assert!(d.direct(at).is_empty(), "{i}");
    }
    to(&mut d, 2, "10.0.0.2", &[], t + 3.5);
    assert_eq!(d.direct(t + 3.5), vec![deaf]);
    // it hears the unicast now, and must go on getting it
    to(&mut d, 2, "10.0.0.2", &[(1, 0.1)], t + 4.0);
    assert_eq!(d.direct(t + 4.0), vec![deaf]);
    d.peers.remove(&2);
    assert!(d.direct(t + 4.5).is_empty(), "it left");
}

#[test]
fn a_signed_leave_removes_a_peer_at_once_but_a_replayed_one_does_not() {
    let mut d = disc();
    let mut p = peer(2, json!({}));
    let t = now_s();
    let old_leave = signed(&mut p, json!({"sent": t - 5.0, "leaving": true}), t);
    d.on_packet(&signed(&mut p, json!({"sent": t}), t), t);
    assert!(d.peers.contains_key(&2));
    d.on_packet(&old_leave, t); // recorded earlier, replayed now
    assert!(d.peers.contains_key(&2));
    d.on_packet(
        &signed(&mut p, json!({"sent": t + 1.0, "leaving": true}), t),
        t,
    );
    assert!(!d.peers.contains_key(&2));
}

#[test]
fn a_leave_must_be_fresh_too() {
    let mut d = disc();
    let mut p = peer(2, json!({}));
    let t = now_s();
    d.on_packet(&signed(&mut p, json!({}), t), t);
    let leave = signed(&mut p, json!({"leaving": true, "sent": t + 0.1}), t);
    d.on_packet(&signed(&mut p, json!({"sent": t + 0.2}), t), t);
    d.on_packet(&leave, t); // recorded before the latest beacon
    assert!(d.peers.contains_key(&2));
    d.on_packet(
        &signed(&mut p, json!({"leaving": true, "sent": t + 0.3}), t),
        t,
    );
    assert!(!d.peers.contains_key(&2));
}

// -- replay protection --------------------------------------------------------------------------

#[test]
fn a_replayed_or_downgraded_beacon_is_refused() {
    let mut d = disc();
    let mut p = peer(2, json!({}));
    let t = now_s();
    let first = signed(&mut p, json!({}), t);
    d.on_packet(&first, t);
    assert!(d.peers.contains_key(&2));
    d.on_packet(&first, t); // the same beacon again
    assert_eq!(d.replays, 1);
    d.on_packet(&signed(&mut p, json!({}), t), t);
    p.seq_no -= 5;
    d.on_packet(&signed(&mut p, json!({}), t), t); // a lower counter
    let mut bare = info(2, json!({"kind": "brahma-beacon", "sent": t}));
    bare.remove("boot");
    let bare = p.sign(&serde_json::to_vec(&Value::Object(bare)).unwrap());
    d.on_packet(&bare, t); // no boot and seq
    let mut fresh = disc();
    fresh.on_packet(&bare, t); // refused from a sender never heard before, too
    assert!(d.replays == 3 && fresh.replays == 1 && !fresh.peers.contains_key(&2));
    let old_boot = p.boot.clone();
    p.boot = "f".repeat(16); // it restarts: a new boot, counter from 0
    p.seq_no = 0;
    d.on_packet(&signed(&mut p, json!({}), t + 0.05), t + 0.05);
    assert_eq!(d.replays, 3);
    p.boot = old_boot; // a recording from the earlier boot
    p.seq_no = 999;
    d.on_packet(&signed(&mut p, json!({}), t + 0.1), t + 0.1);
    assert_eq!(d.replays, 4);
}

#[test]
fn a_host_that_rebooted_with_its_clock_reset_is_heard_once_it_was_gone() {
    let mut d = disc();
    let mut p = peer(2, json!({}));
    let t = now_s();
    d.on_packet(&signed(&mut p, json!({}), t), t);
    p.boot = "a".repeat(16);
    p.seq_no = 0;
    let early = signed(&mut p, json!({"sent": 1000.0}), t); // clock not set yet
    d.on_packet(&early, t);
    assert_eq!(d.replays, 1, "still in the view: could be a replay");
    d.peers.remove(&2); // it went silent and left the view
    d.on_packet(&early, t);
    assert!(d.replays == 1 && d.peers.contains_key(&2));
}

#[test]
fn a_recorded_beacon_played_back_later_is_refused() {
    let mut d = disc();
    let t = now_s();
    let b = |seq: i64, sent: f64| {
        json!({"node_id": 2, "boot": "b1", "seq": seq, "sent": sent})
            .as_object()
            .cloned()
            .unwrap()
    };
    assert!(
        !d.fresh(&b(1, t - BEACON_WINDOW_S - 5.0), t),
        "a minute-old recording"
    );
    assert!(!d.fresh(&b(1, t + BEACON_WINDOW_S + 5.0), t));
    assert!(d.fresh(&b(1, t), t));
    assert!(d.fresh(&b(2, t - BEACON_WINDOW_S / 2.0), t));
    // a host whose clock is not set yet (a Pi before NTP) is still heard, under the seq rules alone
    let pi = json!({"node_id": 3, "boot": "b1", "seq": 1, "sent": 1000.0})
        .as_object()
        .cloned()
        .unwrap();
    assert!(d.fresh(&pi, t));
}

#[test]
fn malformed_beacons_are_dropped_without_panicking() {
    let zeros = "0".repeat(64);
    let e = "é".repeat(32);
    let deep = "[".repeat(100_000);
    let cases: Vec<Vec<u8>> = vec![
        format!(r#"{{"b": 5, "mac": "{zeros}"}}"#).into_bytes(),
        br#"{"b": "{}"}"#.to_vec(),
        br#"{"mac": 7, "b": "{}"}"#.to_vec(),
        br#"{"b": "{}", "mac": "x"}"#.to_vec(),
        format!(r#"{{"b": "\ud800", "mac": "{zeros}"}}"#).into_bytes(),
        format!(r#"{{"b": "{{}}", "mac": "{e}"}}"#).into_bytes(),
        deep.into_bytes(),
        b"\xff\xfe".to_vec(),
        br#""just a string""#.to_vec(),
        b"[]".to_vec(),
    ];
    for data in cases {
        let mut d = State::new(settings(1, Some("k")), info(1, json!({})), now_s());
        assert!(d.verify(&data).is_none());
        d.on_packet(&data, now_s());
        assert!(d.rejected == 1 && d.peers.is_empty());
    }
    let a = State::new(settings(1, Some("k")), info(1, json!({})), now_s());
    let mut m = a.payload_clone();
    m.insert("node_id".into(), json!(2));
    let msg = a.sign(&serde_json::to_vec(&Value::Object(m)).unwrap());
    assert_eq!(
        a.verify(&msg).unwrap()["node_id"],
        json!(2),
        "a well-formed keyed beacon still counts"
    );
    let other = State::new(
        settings(1, Some("another key")),
        info(1, json!({})),
        now_s(),
    );
    assert!(other.verify(&msg).is_none(), "a beacon of another mesh");
}

trait PayloadClone {
    fn payload_clone(&self) -> Map<String, Value>;
}

impl PayloadClone for State {
    fn payload_clone(&self) -> Map<String, Value> {
        let mut m = self.info.clone();
        m.insert("kind".into(), json!("brahma-beacon"));
        m
    }
}

#[test]
fn unsigned_beacons_come_only_from_loopback_unless_insecure_lan() {
    let keyless = State::new(settings(1, None), info(1, json!({})), now_s());
    assert!(!keyless.accept_from("192.168.1.20".parse().unwrap()));
    assert!(
        keyless.accept_from("127.0.0.1".parse().unwrap())
            && keyless.accept_from("::1".parse().unwrap())
    );
    let mut s = settings(1, None);
    s.insecure = true;
    assert!(State::new(s, info(1, json!({})), now_s()).accept_from("192.168.1.20".parse().unwrap()));
    assert!(disc().accept_from("192.168.1.20".parse().unwrap()));
}

// -- protocol versions ----------------------------------------------------------------------------

#[test]
fn a_peer_of_another_protocol_major_is_refused_and_listed() {
    let mut d = disc();
    let mut old = peer(2, json!({"protocol": "5.3", "software": "0.4.0\x1b[31m"}));
    let t = now_s();
    d.on_packet(&signed(&mut old, json!({}), t), t);
    assert!(!d.peers.contains_key(&2));
    let r = &d.refused[&2];
    assert_eq!(r["protocol"], json!("5.3"));
    assert!(r["reason"].as_str().unwrap().contains("majors must match"));
    assert_eq!(
        r["software"],
        Value::Null,
        "a version that does not look like one is not shown"
    );
    let mut none = peer(3, json!({}));
    let mut b = none.payload(t);
    b.remove("protocol");
    d.on_packet(
        &none.sign(&serde_json::to_vec(&Value::Object(b)).unwrap()),
        t,
    );
    assert!(d.refused[&3]["reason"]
        .as_str()
        .unwrap()
        .contains("sends no Brahma protocol"));
    // a leader that accepts it lists it in its view: it does not reach this node's ring that way
    d.info.insert("coordinator".into(), json!(false));
    d.peers
        .get_mut(&1)
        .unwrap()
        .info
        .insert("coordinator".into(), json!(false));
    let mut lead = peer(0, json!({"coordinator": true}));
    let view = json!({"epoch": 3, "leader": 0, "members": {
        "0": {"protocol": "6.1", "software": "0.5.1"}, "4": {"protocol": "7.0", "host": "h"}}});
    d.on_packet(&signed(&mut lead, json!({"view": view}), t), t);
    assert_eq!(d.view["epoch"], json!(3));
    let members = d.view["members"].as_object().unwrap();
    assert!(members.contains_key("0") && !members.contains_key("4"));
    assert!(d.refused[&4]["reason"]
        .as_str()
        .unwrap()
        .starts_with("listed in leader 0's view"));
}

#[test]
fn refused_peers_are_bounded_and_an_upgraded_one_is_heard() {
    let mut d = disc();
    let t = now_s();
    for nid in 1000..1300 {
        let mut p = peer(nid, json!({"protocol": "99.0"}));
        d.on_packet(&signed(&mut p, json!({}), t), t);
    }
    assert!(d.refused.len() <= discovery::MAX_REFUSED && d.rejected == 300);
    let mut old = peer(2, json!({"protocol": "99.0", "software": "9.0.0"}));
    for _ in 0..3 {
        d.on_packet(&signed(&mut old, json!({}), t), t);
    }
    assert!(!d.peers.contains_key(&2) && d.rejected == 303);
    let mine = d.info["protocol"].clone();
    let mut new = peer(2, json!({"protocol": mine, "software": "0.2.1"}));
    new.boot = "c".repeat(16);
    d.on_packet(
        &signed(&mut new, json!({"sent": t + 1.0}), t + 1.0),
        t + 1.0,
    );
    assert!(
        d.peers.contains_key(&2) && !d.refused.contains_key(&2),
        "it upgraded"
    );
}

// -- views ----------------------------------------------------------------------------------------

fn members(n: usize) -> Value {
    let mut m = Map::new();
    for i in 1..=n {
        m.insert(
            i.to_string(),
            json!({"host": format!("10.0.{}.{}", i / 250, i % 250), "port": 50051, "board": 1, "tier": "mid",
                   "capacity": 1.0, "coordinator": i == 1, "max_experts": 512, "key": null, "zone": "use1-az1",
                   "rtt_ms": null, "software": "0.3.0", "protocol": PROTOCOL, "public": null, "release": null}),
        );
    }
    Value::Object(m)
}

/// Node 5, not a coordinator.
fn follower() -> State {
    let mut d = State::new(
        settings(5, Some("k")),
        info(5, json!({"coordinator": false})),
        now_s(),
    );
    d.start(now_s());
    d
}

#[test]
fn a_big_view_goes_by_digest_and_is_fetched_and_checked() {
    let mut leader = peer(1, json!({"coordinator": true, "port": 50051}));
    leader.view = json!({"epoch": 7, "leader": 1, "members": members(128)});
    let mut f = follower();
    let t = now_s();
    let digest = view_digest(&leader.view);
    let body = signed(&mut leader, json!({"view_digest": digest}), t);
    assert!(
        body.len() < 1500,
        "was the whole view: ~44 KB at 128 members"
    );
    let job = f.on_packet(&body, t).expect("a fetch");
    assert_eq!(
        job,
        Fetch {
            leader: 1,
            host: "127.0.0.1".into(),
            port: 50051,
            epoch: 7,
            digest: digest.clone()
        }
    );
    assert!(
        f.on_packet(&signed(&mut leader, json!({"view_digest": digest}), t), t)
            .is_none(),
        "one fetch at a time"
    );
    let mut forged = leader.view.clone();
    forged["members"]["666"] = json!({"host": "evil"});
    f.fetched(&job, Ok(forged));
    assert!(
        f.view_fetch_failures == 1 && f.view["epoch"] == json!(0),
        "not the view the signed digest names"
    );
    let job = f
        .on_packet(&signed(&mut leader, json!({"view_digest": digest}), t), t)
        .expect("asked again");
    f.fetched(&job, Ok(leader.view.clone()));
    assert!(f.view_fetches == 1 && f.view["epoch"] == json!(7) && f.view_changed);
    assert!(
        f.on_packet(&signed(&mut leader, json!({"view_digest": digest}), t), t)
            .is_none(),
        "held already"
    );
    // a federated leader's view comes with the handshake, never by fetch
    let mut far = State::new(
        settings(1, Some("k")),
        info(1, json!({"coordinator": true, "key": "ab"})),
        t,
    );
    far.view = json!({"epoch": 9, "leader": 1, "members": members(2)});
    let d2 = view_digest(&far.view);
    let mut g = follower();
    assert!(g
        .on_packet(&signed(&mut far, json!({"view_digest": d2}), t), t)
        .is_none());
}

#[test]
fn an_older_view_or_one_from_a_non_leader_is_not_adopted() {
    let mut d = follower();
    let mut lead = peer(1, json!({"coordinator": true}));
    let t = now_s();
    d.on_packet(
        &signed(
            &mut lead,
            json!({"view": {"epoch": 9, "leader": 1, "members": members(2)}}),
            t,
        ),
        t,
    );
    assert_eq!(d.view["epoch"], json!(9));
    d.on_packet(
        &signed(
            &mut lead,
            json!({"view": {"epoch": 4, "leader": 1, "members": members(3)}}),
            t,
        ),
        t,
    );
    assert!(d.view["epoch"] == json!(9) && d.view["members"].as_object().unwrap().len() == 2);
    let mut other = peer(7, json!({}));
    d.on_packet(
        &signed(
            &mut other,
            json!({"view": {"epoch": 99, "leader": 7, "members": members(1)}}),
            t,
        ),
        t,
    );
    assert_eq!(d.view["epoch"], json!(9), "node 7 does not lead");
}

#[test]
fn the_leader_publishes_past_every_epoch_its_members_hold() {
    let mut d = disc();
    let mut p = peer(2, json!({}));
    let t = now_s();
    p.view = json!({"epoch": 41, "leader": 1, "members": {}}); // it adopted epoch 41 before we restarted
    d.on_packet(&signed(&mut p, json!({}), t), t);
    d.tick(t);
    assert_eq!(d.view["epoch"], json!(42));
    assert_eq!(
        d.view["members"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        vec!["1", "2"]
    );
    let snap = d.snapshot();
    assert!(
        snap["peers"]["2"].get("seq").is_none() && snap["leader"] == json!(1),
        "volatile fields stay here"
    );
}

#[test]
fn views_keep_the_record_fields_routing_reads() {
    let a = info(
        1,
        json!({"xprec": "fp16", "model_id": "A".repeat(16), "xq": 4433, "work": "untrusted",
                            "models": ["qwen", 7, "granite"], "secret": "no"}),
    );
    let b = info(2, json!({"model_id": "a".repeat(16)}));
    let v = members_of([(2, &b), (1, &a)].into_iter());
    assert_eq!(v.keys().collect::<Vec<_>>(), vec!["1", "2"]);
    assert!(
        v["1"]["xprec"] == json!("fp16")
            && v["1"]["xq"] == json!(4433)
            && v["1"]["work"] == json!("untrusted")
    );
    assert_eq!(
        v["1"]["model_id"],
        Value::Null,
        "16 lowercase hex digits or nothing"
    );
    assert_eq!(v["2"]["model_id"], json!("a".repeat(16)));
    assert_eq!(v["1"]["models"], json!(["qwen", "granite"]));
    assert!(v["2"].get("models").is_none() && v["1"].get("secret").is_none());
}

#[test]
fn far_peers_join_the_view_once_every_member_reaches_them() {
    let t = now_s();
    let mut d = State::new(
        settings(1, Some("k")),
        info(1, json!({"coordinator": true, "reach": [50]})),
        t,
    );
    d.start(t);
    let mut p = peer(2, json!({}));
    d.on_packet(&signed(&mut p, json!({}), t), t);
    d.admit(info(50, json!({"key": "ab", "expires": t + 60.0})), None, t);
    d.tick(t);
    let m = d.view["members"].as_object().unwrap();
    assert!(
        m.contains_key("50") && m["50"]["gw"] == json!(1),
        "LAN members reach it through this node"
    );
    d.admit(
        info(
            51,
            json!({"key": "cd", "expires": t + 60.0, "public": true}),
        ),
        None,
        t,
    );
    d.info.insert("reach".into(), json!([50, 51]));
    d.tick(t);
    assert!(
        !d.view["members"].as_object().unwrap().contains_key("51"),
        "a public peer is reached through no one"
    );
    d.forget(51);
    assert!(
        d.peers.contains_key(&50) && !d.peers.contains_key(&51),
        "forgotten peers leave"
    );
    d.expire(t + 61.0);
    assert!(!d.peers.contains_key(&50), "a lapsed record leaves");
    let lone = disc();
    assert_eq!(lone.leader_id(), 1);
}

#[test]
fn far_peers_need_a_session_with_each_other_and_a_lan_coordinator_keeps_the_lead() {
    let t = now_s();
    let far = |nid: i64, extra: Value| {
        let mut m = info(
            nid,
            json!({"board": 99, "key": format!("k{nid}"), "expires": t + 60.0}),
        );
        if let Value::Object(e) = extra {
            m.extend(e);
        }
        m
    };
    let mut d = State::new(
        settings(1, Some("k")),
        info(1, json!({"coordinator": true, "reach": []})),
        t,
    );
    d.start(t);
    for n in 2..40 {
        let mut p = peer(n, json!({}));
        d.on_packet(&signed(&mut p, json!({}), t), t);
    }
    d.admit(far(90, json!({"coordinator": true})), None, t);
    assert_eq!(
        d.leader_id(),
        1,
        "a far coordinator with a lower id does not lead over our LAN"
    );
    d.admit(far(0, json!({"coordinator": true})), None, t);
    assert_eq!(d.leader_id(), 1);
    d.forget(0);
    d.lead();
    let m = d.view["members"].as_object().unwrap();
    assert!(
        !m.contains_key("90") && m.len() == 39,
        "nobody reaches it yet: out of ring and placement"
    );
    d.info.insert("reach".into(), json!([90, 91]));
    d.admit(far(90, json!({"reach": []})), None, t);
    d.admit(far(91, json!({"reach": []})), None, t);
    d.lead();
    let m = d.view["members"].as_object().unwrap();
    assert!(
        !m.contains_key("90") && !m.contains_key("91"),
        "far peers must reach each other directly"
    );
    d.admit(far(90, json!({"reach": [91]})), None, t);
    d.admit(far(91, json!({"reach": [90]})), None, t);
    d.lead();
    let m = d.view["members"].as_object().unwrap();
    assert!(m.contains_key("90") && m.contains_key("91") && m["90"]["key"] == json!("k90"));
    assert!(m
        .iter()
        .all(|(k, v)| (k == "90" || k == "91") == v.get("gw").is_some()));
    // a site with no coordinator of its own follows the far one
    let mut alone = State::new(settings(5, Some("k")), info(5, json!({})), t);
    alone.start(t);
    alone.admit(far(90, json!({"coordinator": true})), None, t);
    assert_eq!(alone.leader_id(), 90);
}

#[test]
fn a_lan_join_sees_how_many_members_and_who_coordinates() {
    let mut d = follower();
    let x = "a".repeat(16);
    d.view = json!({"epoch": 1, "leader": 1, "members": {
        "1": {"coordinator": true, "model_id": "b".repeat(16)}, "5": {"coordinator": false, "model_id": x}}});
    assert_eq!(d.view_members(), 2);
    assert!(
        d.coordinates(Some(&"b".repeat(16))) && !d.coordinates(Some(&x)) && !d.coordinates(None)
    );
    d.info.insert("coordinator".into(), json!(true));
    d.info.insert("model_id".into(), json!(x));
    assert!(d.coordinates(Some(&x)));
}

// -- discovery on sockets -----------------------------------------------------------------------------

struct Rec {
    snaps: Mutex<Vec<Value>>,
}

impl Link for Rec {
    fn fetch_view(&self, _host: String, _port: u16) -> BoxFuture<'static, Result<Value, String>> {
        async { Err("no LAN port in this test".to_string()) }.boxed()
    }
    fn changed(&self, snapshot: Value) -> BoxFuture<'static, bool> {
        self.snaps.lock().unwrap().push(snapshot);
        async { true }.boxed()
    }
}

fn view_of(d: &Discovery) -> (i64, Vec<String>) {
    let st = d.state.lock().unwrap();
    let mut ks: Vec<String> = st.view["members"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    ks.sort();
    (st.view["epoch"].as_i64().unwrap(), ks)
}

async fn until(mut cond: impl FnMut() -> bool, secs: f64) -> bool {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

/// On sockets: a member at 127.0.0.2 that no multicast reaches. (Linux: other systems have no 127.0.0.2.)
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_member_no_multicast_reaches_gets_beacons_at_its_address() {
    let port = free_udp();
    let sock = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::DGRAM, None).unwrap();
    sock.set_reuse_address(true).unwrap();
    sock.set_reuse_port(true).unwrap();
    let at: std::net::SocketAddr = format!("127.0.0.2:{port}").parse().unwrap();
    sock.bind(&at.into()).unwrap();
    sock.set_nonblocking(true).unwrap();
    let deaf = tokio::net::UdpSocket::from_std(sock.into()).unwrap();
    let mut s = settings(1, Some("k"));
    (s.port, s.interval_s) = (port, 0.1);
    let link = Arc::new(Rec {
        snaps: Mutex::new(Vec::new()),
    });
    let d = Discovery::start(s, info(1, json!({"coordinator": true})), vec![], link)
        .await
        .unwrap();
    let mut p = peer(2, json!({"host": "127.0.0.2"}));
    let mut buf = vec![0u8; 65536];
    let mut got = None;
    for _ in 0..100 {
        let beacon = signed(&mut p, json!({"heard": {}}), now_s());
        deaf.send_to(&beacon, ("127.0.0.1", port)).await.unwrap();
        let wait = std::time::Duration::from_millis(50);
        if let Ok(r) = tokio::time::timeout(wait, deaf.recv_from(&mut buf)).await {
            got = Some(r.unwrap().0);
            break;
        }
    }
    let n = got.expect("no beacon came by unicast");
    let said = p.verify(&buf[..n]).expect("signed with the mesh key");
    assert_eq!(said["node_id"], json!(1));
    d.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nodes_join_one_view_and_a_leaving_node_and_a_rogue_do_not_stay() {
    let port = free_udp();
    let mk = |nid: i64, coord: bool, key: &str| {
        let mut s = settings(nid, Some(key));
        s.port = port;
        s.interval_s = 0.1;
        s.suspect_s = 0.6;
        (s, info(nid, json!({"coordinator": coord})))
    };
    let rec = || {
        Arc::new(Rec {
            snaps: Mutex::new(Vec::new()),
        })
    };
    let (ra, rb, rc) = (rec(), rec(), rec());
    let (s, i) = mk(1, true, "k");
    let a = Discovery::start(s, i, vec![], ra.clone()).await.unwrap();
    let (s, i) = mk(2, false, "k");
    let b = Discovery::start(s, i, vec![], rb.clone()).await.unwrap();
    let (s, i) = mk(3, false, "k");
    let c = Discovery::start(s, i, vec![], rc).await.unwrap();
    let all = vec!["1".to_string(), "2".into(), "3".into()];
    assert!(
        until(|| view_of(&b).1 == all && view_of(&b) == view_of(&a), 5.0).await,
        "{:?}",
        view_of(&b)
    );
    let (s, i) = mk(9, false, "wrong");
    let rogue = Discovery::start(s, i, vec![], rec()).await.unwrap();
    c.stop().await; // says it is leaving
    assert!(
        until(|| view_of(&b).1 == vec!["1".to_string(), "2".into()], 3.0).await,
        "{:?}",
        view_of(&b)
    );
    assert!(
        a.state.lock().unwrap().rejected > 0,
        "the rogue's beacons are refused"
    );
    let told = rb.snaps.lock().unwrap().iter().any(|s| {
        s["view"]["members"]
            .as_object()
            .is_some_and(|m| m.len() == 3)
    });
    assert!(told, "the node was told");
    for d in [a, b, rogue] {
        d.stop().await;
    }
}

#[tokio::test]
async fn unicast_beacon_peers_are_resolved_once_without_duplicates_or_this_node() {
    let peers = ["10.9.8.7", "127.0.0.1", "10.9.8.7", "no-such-host.invalid"].map(String::from);
    let got = discovery::resolve(&peers, Ipv4Addr::LOCALHOST).await;
    assert_eq!(got, vec![Ipv4Addr::new(10, 9, 8, 7)]);
}

// -- LAN mesh: hellos -----------------------------------------------------------------------------

#[test]
fn hello_round_trip_and_refusals() {
    let i = Identity::generate();
    let now = now_s();
    let raw = make_hello(&i, "m1", 3, "192.168.1.5", 47105, "Studio\x00 Mac", now);
    let h = read_hello(&raw, now).unwrap();
    assert!(
        h.key == i.key && h.mesh == "m1" && h.n == 3 && h.name == "Studio Mac" && h.port == 47105
    );
    let mut msg: Value = serde_json::from_slice(&raw).unwrap();
    msg["mesh"] = json!("m2");
    assert!(
        read_hello(&serde_json::to_vec(&msg).unwrap(), now).is_none(),
        "tampered"
    );
    assert!(read_hello(&raw, now + 120.0).is_none(), "stale");
    assert!(
        read_hello(&make_hello(&i, "m1", 1, "8.8.8.8", 47105, "x", now), now).is_none(),
        "a public address"
    );
    for (field, bad) in [("t", "NaN"), ("port", "1e999"), ("n", "1e999")] {
        let mut m: Value = serde_json::from_slice(&raw).unwrap();
        m.as_object_mut().unwrap().remove("sig");
        let body = String::from_utf8(brahma_dataplane::canon::canon(&m)).unwrap();
        let v = m[field].to_string();
        let broken = body.replace(&format!("\"{field}\":{v}"), &format!("\"{field}\":{bad}"));
        let mut signed = b"brahma-lan-hello\0".to_vec();
        signed.extend(broken.as_bytes());
        let sig = i.sign(&signed);
        let raw2 = format!("{},\"sig\":\"{sig}\"}}", &broken[..broken.len() - 1]);
        assert!(read_hello(raw2.as_bytes(), now).is_none(), "{field}={bad}");
    }
}

#[test]
fn the_mesh_id_hides_the_key_and_the_bigger_mesh_keeps() {
    let id = mesh_id("secret-mesh-key");
    assert!(
        id.len() == 16
            && !id.contains("secret")
            && id == mesh_id("secret-mesh-key")
            && id != mesh_id("other")
    );
    let p = |n: i64, key: &str| PeerInfo {
        key: key.into(),
        mesh: "m".into(),
        n,
        name: "x".into(),
        model: Model {
            id: None,
            name: "m".into(),
        },
    };
    assert!(keeper(3, "bb", &p(2, "aa")) && !keeper(2, "aa", &p(3, "bb")));
    assert!(
        keeper(2, "aa", &p(2, "bb")) && !keeper(2, "bb", &p(2, "aa")),
        "ties: the lower key"
    );
    assert_eq!(code_text(1_234_567), "234 567");
}

#[test]
fn peers_are_lan_ipv4_addresses_only() {
    assert_eq!(
        lan_peer(" 192.168.68.76 ").as_deref(),
        Some("192.168.68.76")
    );
    assert_eq!(
        lan_peer("10.0.0.2:47110").as_deref(),
        Some("10.0.0.2:47110")
    );
    assert!(lan_peer("169.254.3.4").is_some() && lan_peer("127.0.0.1").is_some());
    for bad in [
        "8.8.8.8",
        "phobos.local",
        "0.0.0.0",
        "192.168.1.5:0",
        "192.168.1.5:70000",
        "fe80::1",
        "",
    ] {
        assert!(lan_peer(bad).is_none(), "{bad}");
    }
}

#[test]
fn a_computer_is_named_with_its_node_number() {
    use brahma_dataplane::{blake2b::ring_id, lanmesh::titled};
    let key = "ab".repeat(32);
    assert_eq!(
        titled("Io", &key),
        format!("Io ({})", ring_id(&key).unwrap())
    );
    assert_eq!(titled("Io", "no key"), "Io");
}

#[test]
fn models_notes_say_when_the_models_differ() {
    let a = Model {
        id: Some("a".repeat(16)),
        name: "Qwen1.5 MoE".into(),
    };
    let b = Model {
        id: Some("b".repeat(16)),
        name: "Granite 3.1 1B".into(),
    };
    assert!(models_note(&a, &a, "phobos").is_none() && same_model(&a, &a));
    let n = models_note(&a, &b, "phobos").unwrap();
    assert!(
        n.contains("phobos runs Granite 3.1 1B, this node runs Qwen1.5 MoE")
            && n.contains("share no experts")
    );
    let same_name = Model {
        id: Some("c".repeat(16)),
        name: "Qwen1.5 MoE".into(),
    };
    assert!(
        models_note(&a, &same_name, "phobos")
            .unwrap()
            .contains("other weights"),
        "one name is not one model"
    );
    let unknown = Model::clean(Some(&json!({"name": "Old"}))); // a 0.3.19 hello: no model identity
    assert!(unknown.id.is_none() && !same_model(&unknown, &unknown));
    assert!(models_note(&a, &unknown, "phobos")
        .unwrap()
        .contains("phobos states no model identity"));
    assert!(models_note(&unknown, &unknown, "phobos")
        .unwrap()
        .contains("neither node states"));
    let dirty = Model::clean(Some(
        &json!({"id": "a".repeat(16), "name": "Qwen\n\x1b[31mevil"}),
    ));
    assert_eq!(dirty.name, "Qwen[31mevil");
    for name in ["   ", "\x1b\n\t", ""] {
        assert_eq!(
            Model::clean(Some(&json!({"id": "b".repeat(64), "name": name}))).name,
            "an unknown model"
        );
    }
}

// -- LAN mesh: the handshake ----------------------------------------------------------------------

fn mine(i: &Identity, mesh: &str) -> Mine {
    Mine {
        key: i.key.clone(),
        mesh: mesh.into(),
        n: 1,
        name: "n".into(),
        model: Model {
            id: None,
            name: "m".into(),
        },
    }
}

async fn pair() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a = TcpStream::connect(l.local_addr().unwrap()).await.unwrap();
    let (b, _) = l.accept().await.unwrap();
    (a, b)
}

const STEP: Duration = Duration::from_secs(3);

#[tokio::test]
async fn both_sides_of_a_handshake_see_the_same_code_and_keys() {
    let (x, y) = pair().await;
    let (ia, ib) = (Identity::generate(), Identity::generate());
    let (ra, wa) = lines(x);
    let (rb, wb) = lines(y);
    let (ma, mb) = (mine(&ia, "m1"), mine(&ib, "m2"));
    let (a, b) = tokio::join!(
        handshake(ra, wa, &ia, &ma, true, STEP),
        handshake(rb, wb, &ib, &mb, false, STEP)
    );
    let (mut a, mut b) = (a.unwrap(), b.unwrap());
    assert!(
        a.code == b.code && a.peer.key == ib.key && b.peer.key == ia.key && b.peer.mesh == "m1"
    );
    a.w.send(&json!({"t": "sealed"})).await.unwrap();
    assert_eq!(b.r.recv(STEP).await.unwrap()["t"], json!("sealed"));
}

/// A responder that plays the protocol by hand up to the auth step.
async fn hand_responder(
    s: TcpStream,
    key: String,
    sign: impl Fn(&[u8]) -> String,
) -> Result<(), lanmesh::HandshakeError> {
    let (mut r, mut w) = lines(s);
    let hi_i = r.recv(STEP).await?;
    let eph = ring::agreement::EphemeralPrivateKey::generate(
        &ring::agreement::X25519,
        &ring::rand::SystemRandom::new(),
    )
    .unwrap();
    let hi_r = json!({"t": "hi", "v": 1, "key": key, "mesh": "m", "n": 1, "name": "x", "model": {},
                      "eph": hex::encode(eph.compute_public_key().unwrap().as_ref()), "nonce": "00".repeat(16)});
    w.send(&hi_r).await?;
    let reveal = r.recv(STEP).await?;
    let transcript: [u8; 32] = {
        use sha2::Digest;
        sha2::Sha256::digest(brahma_dataplane::canon::canon(
            &json!({"i": hi_i, "r": hi_r, "reveal": reveal}),
        ))
        .into()
    };
    let mut signed = b"brahma-lan-auth\0R".to_vec();
    signed.extend(transcript);
    w.send(&json!({"t": "auth", "sig": sign(&signed)})).await?;
    let _ = r.recv(STEP).await;
    Ok(())
}

#[tokio::test]
async fn a_handshake_refuses_a_key_the_peer_cannot_sign_for() {
    let (x, y) = pair().await;
    let (me, victim, liar) = (
        Identity::generate(),
        Identity::generate(),
        Identity::generate(),
    );
    let claimed = victim.key.clone();
    let resp = tokio::spawn(async move { hand_responder(y, claimed, move |d| liar.sign(d)).await });
    let (r, w) = lines(x);
    let got = handshake(r, w, &me, &mine(&me, "m1"), true, STEP).await;
    assert_eq!(got.err().unwrap().0, "the peer's signature does not verify");
    let _ = resp.await;
}

#[tokio::test]
async fn a_handshake_refuses_a_reveal_that_breaks_the_commitment() {
    let (x, y) = pair().await;
    let me = Identity::generate();
    let dialer = tokio::spawn(async move {
        let (mut r, mut w) = lines(x);
        w.send(
            &json!({"t": "hi", "v": 1, "key": "ab".repeat(32), "mesh": "m", "n": 1, "name": "x",
                       "commit": "00".repeat(32)}),
        )
        .await
        .unwrap();
        let _ = r.recv(STEP).await;
        w.send(&json!({"t": "reveal", "eph": "11".repeat(32), "nonce": "22".repeat(16)}))
            .await
            .unwrap();
        let _ = r.recv(STEP).await;
    });
    let (r, w) = lines(y);
    let got = handshake(r, w, &me, &mine(&me, "m1"), false, STEP).await;
    assert_eq!(
        got.err().unwrap().0,
        "the reveal does not match the commitment"
    );
    let _ = dialer.await;
}

#[tokio::test]
async fn malformed_hello_fields_and_lines_are_handshake_errors() {
    for (line, want) in [
        (
            &b"{\"t\": \"hi\", \"v\": 1, \"key\": \"ab\", \"n\": \"x\"}\n"[..],
            "bad hello fields",
        ),
        (b"[1, 2]\n", "not an object"),
        (b"not json\n", "not JSON"),
        (b"{\"t\": \"hi\", \"v\": 2}\n", "not a Brahma LAN handshake"),
    ] {
        let (x, y) = pair().await;
        let me = Identity::generate();
        let line = line.to_vec();
        let other = tokio::spawn(async move {
            let (mut r, mut w) = lines(x);
            let _ = r.recv(STEP).await; // its hi
            w.send_raw(&line).await.unwrap();
            let _ = r.recv(STEP).await;
            let _ = w
                .send(&json!({"t": "reveal", "eph": "", "nonce": ""}))
                .await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let (r, w) = lines(y);
        let mut m = mine(&me, "m1");
        m.n = 1;
        let got = handshake(r, w, &me, &m, true, STEP).await;
        assert_eq!(got.err().unwrap().0, want);
        let _ = other.await;
    }
    let (x, y) = pair().await;
    let long = tokio::spawn(async move {
        let (_r, mut w) = lines(x);
        let _ = w.send_raw(&vec![b'a'; lanmesh::MAX_LINE + 10]).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
    });
    let (mut r, _w) = lines(y);
    assert_eq!(r.recv(STEP).await.err().unwrap().0, "message too long");
    let _ = long.await;
}

// -- LAN mesh: two nodes --------------------------------------------------------------------------

struct Node {
    n: i64,
    same: bool,
    fail: bool,
    adopted: Mutex<Vec<(String, bool)>>,
    model: Option<String>,
    activated: bool,
    /// keys this node made a pairing token for
    gave: Mutex<Vec<String>>,
    /// tokens this node paired with
    took: Mutex<Vec<String>>,
    /// what the account server says to a pairing (None: yes)
    refuses: Option<&'static str>,
}

impl Node {
    fn new(n: i64, same: bool) -> Node {
        Node {
            n,
            same,
            fail: false,
            adopted: Mutex::new(Vec::new()),
            model: Some("a".repeat(16)),
            activated: false,
            gave: Mutex::new(Vec::new()),
            took: Mutex::new(Vec::new()),
            refuses: None,
        }
    }
}

impl Hooks for Node {
    fn members(&self) -> i64 {
        self.n
    }
    fn coordinates(&self, model: Option<&str>) -> bool {
        model.is_some() && model == self.model.as_deref()
    }
    fn account(&self, _key: &str) -> BoxFuture<'static, Account> {
        let a = Account {
            same: self.same,
            activated: self.activated,
        };
        async move { a }.boxed()
    }
    fn link_token(&self, key: &str) -> BoxFuture<'static, Result<String, String>> {
        self.gave.lock().unwrap().push(key.to_string());
        let t = format!("token-for-{key}");
        async move { Ok(t) }.boxed()
    }
    fn pair(&self, token: &str) -> BoxFuture<'static, Result<(), String>> {
        self.took.lock().unwrap().push(token.to_string());
        let r = self.refuses.map_or(Ok(()), |w| Err(w.to_string()));
        async move { r }.boxed()
    }
    fn linked(&self) {}
    fn apply_key(&self, key: &str, coordinated: bool) -> BoxFuture<'static, Result<(), String>> {
        let r = if self.fail {
            Err("disk full".to_string())
        } else {
            Ok(())
        };
        if r.is_ok() {
            self.adopted
                .lock()
                .unwrap()
                .push((key.to_string(), coordinated));
        }
        async move { r }.boxed()
    }
}

struct Lan {
    lm: Arc<LanMesh>,
    hooks: Arc<Node>,
    key: String,
}

async fn lan(hello_port: u16, n: i64, same: bool, fail: bool, ttl: f64) -> Lan {
    lan_model(hello_port, n, same, fail, ttl, "a").await
}

/// A node whose model id is `m` repeated 16 times.
async fn lan_model(hello_port: u16, n: i64, same: bool, fail: bool, ttl: f64, m: &str) -> Lan {
    let mut node = Node::new(n, same);
    node.fail = fail;
    node.model = Some(m.repeat(16));
    lan_node(hello_port, node, ttl, None, false).await
}

/// A node for the search on the Wi-Fi: on a Mybrahma account or new, alone in its mesh.
async fn device(hello_port: u16, activated: bool) -> Lan {
    let mut node = Node::new(1, false);
    node.activated = activated;
    lan_node(hello_port, node, 30.0, None, false).await
}

async fn lan_node(
    hello_port: u16,
    node: Node,
    ttl: f64,
    mesh_key: Option<String>,
    hidden: bool,
) -> Lan {
    lan_full(
        hello_port,
        Identity::generate(),
        node,
        ttl,
        mesh_key,
        hidden,
    )
    .await
}

async fn lan_ident(hello_port: u16, ident: Identity, node: Node) -> Lan {
    lan_full(hello_port, ident, node, 30.0, None, false).await
}

async fn lan_full(
    hello_port: u16,
    ident: Identity,
    node: Node,
    ttl: f64,
    mesh_key: Option<String>,
    hidden: bool,
) -> Lan {
    let key =
        mesh_key.unwrap_or_else(|| format!("mesh-key-{}", hex::encode(rand::random::<[u8; 12]>())));
    let (n, model) = (node.n, node.model.clone());
    let hooks = Arc::new(node);
    let cfg = lanmesh::Config {
        ident,
        mesh_key: key.clone(),
        interface: Ipv4Addr::LOCALHOST,
        host: "127.0.0.1".into(),
        bind_host: "127.0.0.1".parse().unwrap(),
        name: format!("node-{n}"),
        model: Model {
            id: model,
            name: "Qwen1.5 MoE".into(),
        },
        group: GROUP,
        hello_port,
        pair_port: free_tcp(),
        peers: vec![],
        hidden,
        timing: Timing {
            step: Duration::from_secs(3),
            request_ttl: ttl,
            hello_fast: Duration::from_millis(100),
            hello_slow: Duration::from_millis(100),
            fast_for: 60.0,
            dial_back: 0.5,
            link: Duration::from_secs(3),
        },
    };
    let lm = LanMesh::start(cfg, hooks.clone()).await.unwrap();
    Lan { lm, hooks, key }
}

fn waiting(l: &Lan) -> Vec<Value> {
    l.lm.status()["requests"].as_array().unwrap().clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn same_account_nodes_merge_with_no_clicks() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 3, true, false, 30.0).await,
        lan(port, 1, true, false, 30.0).await,
    );
    assert!(until(|| !b.hooks.adopted.lock().unwrap().is_empty(), 10.0).await);
    let got = b.hooks.adopted.lock().unwrap()[0].clone();
    assert_eq!(
        got,
        (a.key.clone(), true),
        "the smaller mesh takes the bigger one's key; its model is coordinated"
    );
    assert!(b.lm.joined() && a.hooks.adopted.lock().unwrap().is_empty());
    assert!(
        until(
            || a.lm
                .history()
                .iter()
                .any(|h| h["outcome"] == json!("joined")),
            3.0
        )
        .await
    );
    assert!(
        waiting(&a).is_empty() && waiting(&b).is_empty(),
        "nobody was asked"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_same_account_merge_of_two_models_records_it_and_the_joiner_keeps_coordinating() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 3, true, false, 30.0).await,
        lan_model(port, 1, true, false, 30.0, "b").await,
    );
    assert!(until(|| !b.hooks.adopted.lock().unwrap().is_empty(), 10.0).await);
    assert_eq!(
        b.hooks.adopted.lock().unwrap()[0],
        (a.key.clone(), false),
        "the mesh does not coordinate its model, so it stays that model's coordinator"
    );
    let last = b.lm.history().last().cloned().unwrap();
    assert!(
        last["why"]
            .as_str()
            .unwrap_or("")
            .contains("The models differ"),
        "{last}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joiner_that_cannot_save_the_key_does_not_say_done() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 3, true, false, 30.0).await,
        lan(port, 1, true, true, 30.0).await,
    );
    assert!(
        until(
            || a.lm
                .history()
                .iter()
                .any(|h| h["outcome"] == json!("failed")),
            10.0
        )
        .await
    );
    assert!(!b.lm.joined());
    assert!(b
        .lm
        .history()
        .iter()
        .any(|h| h["outcome"] == json!("failed")));
    assert!(!a
        .lm
        .history()
        .iter()
        .any(|h| h["outcome"] == json!("joined")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn strangers_need_an_approval_on_both_nodes_and_one_side_on_the_account_is_not_enough() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 2, true, false, 30.0).await,
        lan(port, 1, false, false, 30.0).await,
    );
    assert!(until(|| waiting(&a).len() == 1 && waiting(&b).len() == 1, 10.0).await);
    let (ra, rb) = (waiting(&a)[0].clone(), waiting(&b)[0].clone());
    assert_eq!(ra["code"], rb["code"], "both owners see the same code");
    assert!(rb["we_join"] == json!(true) && ra["we_join"] == json!(false));
    assert_eq!(a.lm.decide(ra["id"].as_str().unwrap(), true), (true, false));
    assert!(
        until(
            || waiting(&b)
                .first()
                .is_some_and(|r| r["approved_there"] == json!(true)),
            3.0
        )
        .await
    );
    assert!(
        b.hooks.adopted.lock().unwrap().is_empty(),
        "one approval is never enough"
    );
    assert_eq!(b.lm.decide(rb["id"].as_str().unwrap(), true), (true, true));
    assert!(until(|| b.lm.joined(), 5.0).await);
    assert_eq!(b.hooks.adopted.lock().unwrap()[0].0, a.key);
    assert!(until(|| waiting(&a).is_empty(), 3.0).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_denial_on_either_node_ends_it_and_is_remembered() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 1, false, false, 30.0).await,
        lan(port, 1, false, false, 30.0).await,
    );
    assert!(until(|| waiting(&a).len() == 1 && waiting(&b).len() == 1, 10.0).await);
    let rb = waiting(&b)[0].clone();
    assert_eq!(
        b.lm.decide(rb["id"].as_str().unwrap(), false),
        (true, false)
    );
    assert!(until(|| waiting(&a).is_empty() && waiting(&b).is_empty(), 5.0).await);
    assert!(b.lm.denied(a.lm.key()) && !a.lm.denied(b.lm.key()));
    let cool = a.lm.cooling(b.lm.key()).unwrap();
    assert!(
        cool > lanmesh::DENY_TTL_S - 60.0,
        "the node that was refused does not ask again for a day: {cool}"
    );
    assert!(a
        .lm
        .history()
        .iter()
        .any(|h| h["why"] == json!("refused on the other device")));
    assert!(
        !b.lm.decide(rb["id"].as_str().unwrap(), true).0,
        "no longer waiting"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unanswered_requests_expire() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 1, false, false, 1.5).await,
        lan(port, 1, false, false, 1.5).await,
    );
    assert!(until(|| waiting(&a).len() == 1, 10.0).await);
    assert!(
        until(
            || a.lm
                .history()
                .iter()
                .any(|h| h["outcome"] == json!("expired")),
            5.0
        )
        .await
    );
    let cool = a.lm.cooling(b.lm.key()).unwrap();
    assert!(
        cool > lanmesh::EXPIRED_RETRY_S - 60.0,
        "not asked again for an hour: {cool}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nodes_of_one_mesh_do_nothing() {
    let port = free_udp();
    let a = lan(port, 1, true, false, 30.0).await;
    let key = a.key.clone();
    // a second node with the same mesh key
    let mut node = Node::new(1, true);
    node.model = None;
    let hooks = Arc::new(node);
    let cfg = lanmesh::Config {
        ident: Identity::generate(),
        mesh_key: key,
        interface: Ipv4Addr::LOCALHOST,
        host: "127.0.0.1".into(),
        bind_host: "127.0.0.1".parse().unwrap(),
        name: "b".into(),
        model: Model {
            id: None,
            name: "m".into(),
        },
        group: GROUP,
        hello_port: port,
        pair_port: free_tcp(),
        peers: vec![],
        hidden: false,
        timing: Timing {
            hello_fast: Duration::from_millis(100),
            ..Timing::default()
        },
    };
    let b = LanMesh::start(cfg, hooks.clone()).await.unwrap();
    assert!(
        until(|| a.lm.heard() > 0 && b.heard() > 0, 5.0).await,
        "they hear each other"
    );
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(
        hooks.adopted.lock().unwrap().is_empty()
            && a.lm.history().is_empty()
            && b.busy_count() == 0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_meshes_reach_a_join_request_by_unicast_and_a_hello_from_off_the_lan_is_dropped() {
    // different hello ports: the group cannot carry their hellos; each lists the other
    let (pa, pb) = (free_udp(), free_udp());
    let (a, b) = (
        lan(pa, 1, false, false, 30.0).await,
        lan(pb, 1, false, false, 30.0).await,
    );
    assert_eq!(
        a.lm.set_peers(&[
            format!("127.0.0.1:{pb}"),
            "8.8.8.8".into(),
            format!("127.0.0.1:{pa}")
        ]),
        vec![format!("127.0.0.1:{pb}")],
        "no public address, not itself"
    );
    b.lm.set_peers(&[format!("127.0.0.1:{pa}")]);
    assert!(until(|| waiting(&a).len() == 1 && waiting(&b).len() == 1, 10.0).await);
    let i = Identity::generate();
    let before = a.lm.heard();
    let h = make_hello(&i, "other", 1, "192.168.1.7", 47105, "x", now_s());
    a.lm.hear(&h, "8.8.8.8:47104".parse::<SocketAddr>().unwrap());
    assert_eq!(
        a.lm.heard(),
        before,
        "a unicast hello from outside the LAN is dropped"
    );
    a.lm.hear(&h, "192.168.1.7:47104".parse::<SocketAddr>().unwrap());
    assert_eq!(a.lm.heard(), before + 1);
}

/// Two nodes on one account that can't hear each other yet: (lower key, its hello port), (higher, its port).
async fn apart() -> ((Lan, u16), (Lan, u16)) {
    let (pa, pb) = (free_udp(), free_udp());
    let a = (lan(pa, 1, true, false, 30.0).await, pa);
    let b = (lan(pb, 1, true, false, 30.0).await, pb);
    if a.0.lm.key() < b.0.lm.key() {
        (a, b)
    } else {
        (b, a)
    }
}

fn joined_once(a: &Lan, b: &Lan) -> bool {
    let n = |l: &Lan| {
        let h = l.lm.history();
        h.iter().filter(|h| h["outcome"] == json!("joined")).count()
    };
    let keys = a.hooks.adopted.lock().unwrap().len() + b.hooks.adopted.lock().unwrap().len();
    keys == 1 && n(a) == 1 && n(b) == 1
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_higher_key_dials_when_the_lower_one_does_not_hear_it() {
    let ((low, _), (high, ph)) = apart().await;
    low.lm.set_peers(&[format!("127.0.0.1:{ph}")]); // only the higher one hears the other
    assert!(until(|| joined_once(&low, &high), 10.0).await);
    assert_eq!(low.lm.heard(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_higher_key_dials_when_the_lower_ones_calls_are_stopped() {
    let port = free_udp();
    let dead = free_tcp(); // nothing listens: the lower key's call to it fails, as behind a firewall
    let (low_id, high_id) = {
        let (a, b) = (Identity::generate(), Identity::generate());
        if a.key < b.key {
            (a, b)
        } else {
            (b, a)
        }
    };
    let high_key = high_id.key.clone();
    let hello = make_hello(&high_id, "other", 1, "127.0.0.1", dead, "high", now_s());
    let mk = |ident, p| lan_ident(p, ident, Node::new(1, true));
    let low = mk(low_id, port).await;
    low.lm
        .hear(&hello, "127.0.0.1:47104".parse::<SocketAddr>().unwrap());
    assert!(
        until(|| low.lm.cooling(&high_key).is_some(), 5.0).await,
        "its call failed, and it waits before the next"
    );
    let failed = &low.lm.status()["found"][0];
    assert_eq!(
        (&failed["tries"], &failed["why"]),
        (&json!(1), &json!(lanmesh::NO_CALL))
    );
    let high = mk(high_id, port).await;
    assert!(until(|| joined_once(&low, &high), 10.0).await);
    let joined = &low.lm.status()["found"][0];
    assert_eq!(
        (&joined["tries"], &joined["why"]),
        (&json!(0), &json!(null))
    );
}

/// A Mac whose firewall blocks Mybrahma takes the call and hangs up at once; one that refuses this
/// computer hangs up after both have proved their keys. The owner is told which.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_that_gets_nowhere_says_how_it_ended() {
    for (answers, why) in [(false, lanmesh::NO_WORD), (true, lanmesh::REFUSED)] {
        let (mut low, mut high) = (Identity::generate(), Identity::generate());
        if low.key > high.key {
            std::mem::swap(&mut low, &mut high);
        }
        let door = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = door.local_addr().unwrap().port();
        let hello = make_hello(&high, "other", 1, "127.0.0.1", port, "high", now_s());
        let there = tokio::spawn(async move {
            let (s, _) = door.accept().await.unwrap();
            if answers {
                let (r, w) = lines(s);
                handshake(r, w, &high, &mine(&high, "other"), false, STEP)
                    .await
                    .unwrap();
            }
        });
        let low = lan_ident(free_udp(), low, Node::new(1, true)).await;
        low.lm
            .hear(&hello, "127.0.0.1:47104".parse::<SocketAddr>().unwrap());
        let last = || low.lm.status()["found"][0]["why"].clone();
        assert!(until(|| last() == json!(why), 5.0).await, "{}", last());
        there.await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_nodes_that_both_dial_join_once() {
    for _ in 0..5 {
        let port = free_udp();
        let (a, b) = (
            lan(port, 1, true, false, 30.0).await,
            lan(port, 1, true, false, 30.0).await,
        );
        assert!(until(|| joined_once(&a, &b), 10.0).await);
        tokio::time::sleep(Duration::from_millis(1500)).await; // past the higher key's turn
        assert!(joined_once(&a, &b), "one call, one key");
        assert!(until(|| a.lm.busy_count() + b.lm.busy_count() == 0, 5.0).await);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_request_is_not_asked_again_from_the_other_end() {
    let port = free_udp();
    let (a, b) = (
        lan(port, 1, false, false, 30.0).await,
        lan(port, 1, false, false, 30.0).await,
    );
    assert!(until(|| waiting(&a).len() == 1 && waiting(&b).len() == 1, 10.0).await);
    let code = waiting(&a)[0]["code"].clone();
    tokio::time::sleep(Duration::from_millis(1500)).await; // the higher key's turn came and went
    assert_eq!((waiting(&a).len(), waiting(&b).len()), (1, 1));
    assert_eq!(waiting(&b)[0]["code"], code);
}

#[tokio::test]
async fn a_flood_of_hellos_starts_at_most_max_dials_handshakes_and_frees_them() {
    let a = lan(free_udp(), 1, false, false, 30.0).await;
    let own = a.lm.key().to_string();
    let mut sent = 0;
    while sent < 3 * lanmesh::MAX_DIALS {
        let i = Identity::generate();
        if i.key <= own {
            continue; // the lower key dials: only hellos this node answers count
        }
        // an unroutable LAN source: each dial holds its slot until its step runs out
        let h = make_hello(
            &i,
            &format!("m-{sent}"),
            1,
            "10.255.255.1",
            47105,
            "x",
            now_s(),
        );
        a.lm.hear(&h, "10.255.255.1:47104".parse::<SocketAddr>().unwrap());
        sent += 1;
    }
    assert_eq!(a.lm.busy_count(), lanmesh::MAX_DIALS);
    assert!(
        until(|| a.lm.busy_count() == 0, 10.0).await,
        "finished dials free their slots"
    );
    a.lm.stop();
}

#[tokio::test]
async fn a_mesh_that_fails_to_start_leaves_nothing_listening() {
    let taken = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pair_port = taken.local_addr().unwrap().port();
    let mut node = Node::new(1, false);
    node.model = None;
    let hooks = Arc::new(node);
    let cfg = lanmesh::Config {
        ident: Identity::generate(),
        mesh_key: "k".repeat(20),
        interface: Ipv4Addr::LOCALHOST,
        host: "127.0.0.1".into(),
        bind_host: "127.0.0.1".parse().unwrap(),
        name: "n".into(),
        model: Model {
            id: None,
            name: "m".into(),
        },
        group: GROUP,
        hello_port: free_udp(),
        pair_port,
        peers: vec![],
        hidden: false,
        timing: Timing::default(),
    };
    assert!(LanMesh::start(cfg, hooks).await.is_err());
}

#[tokio::test]
async fn multicast_on_an_address_the_machine_lost_leaves_the_sockets_up() {
    // 192.0.2.1 (TEST-NET-1) is on no interface: the join fails with EADDRNOTAVAIL, as after a
    // Wi-Fi or VPN change. The node must run on without LAN discovery, not exit.
    let gone = Ipv4Addr::new(192, 0, 2, 1);
    let port = free_udp();
    let listener = discovery::multicast_listener(GROUP, gone, port).unwrap();
    // group beacons stay on loopback, never on the default route (it may be a VPN)
    let send = discovery::multicast_sender(gone).unwrap();
    assert_eq!(
        socket2::SockRef::from(&send).multicast_if_v4().unwrap(),
        Ipv4Addr::LOCALHOST
    );
    // unicast beacons still reach the listener
    let probe = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    probe.send_to(b"hi", ("127.0.0.1", port)).unwrap();
    let mut buf = [0u8; 8];
    let (n, _) = tokio::time::timeout(Duration::from_secs(2), listener.recv_from(&mut buf))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&buf[..n], b"hi");
}

#[test]
fn a_view_keeps_a_clean_device_profile_and_drops_a_bad_one() {
    let rec = |hw: Value| -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("capacity".into(), json!(1.0));
        m.insert("hw".into(), hw);
        m
    };
    let good = rec(json!({"ram_gb": 16.0, "disk_gb": 900, "extra": "dropped"}));
    let bad = rec(json!({"ram_gb": -1, "disk_gb": 10}));
    let partial = rec(json!({"ram_gb": 8}));
    let v = members_of([(1, &good), (2, &bad), (3, &partial)].into_iter());
    assert_eq!(v["1"]["hw"], json!({"ram_gb": 16.0, "disk_gb": 900.0}));
    assert!(v["2"].get("hw").is_none() && v["3"].get("hw").is_none());
}

// -- find a device on your Wi-Fi --------------------------------------------------------------------

fn found(l: &Lan) -> Vec<String> {
    let f = l.lm.found();
    f.iter()
        .map(|f| f["key"].as_str().unwrap().to_string())
        .collect()
}

fn ended(l: &Lan, outcome: &str) -> Option<String> {
    let h = l.lm.history();
    let h = h.iter().rev().find(|h| h["outcome"] == json!(outcome))?;
    h["why"].as_str().map(str::to_string)
}

/// Both owners answer the one request open on their node.
fn answer(l: &Lan, ok: bool) -> bool {
    l.lm.decide(waiting(l)[0]["id"].as_str().unwrap(), ok).0
}

async fn both_asked(a: &Lan, b: &Lan) -> bool {
    until(|| waiting(a).len() == 1 && waiting(b).len() == 1, 10.0).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_device_is_found_and_linked_only_after_both_owners_approve() {
    let port = free_udp();
    let (a, b) = (device(port, true).await, device(port, false).await);
    assert!(until(|| !found(&a).is_empty() && !found(&b).is_empty(), 5.0).await);
    assert_eq!(
        (found(&a), found(&b)),
        (vec![b.lm.key().into()], vec![a.lm.key().into()])
    );
    assert!(both_asked(&a, &b).await);
    let (ra, rb) = (waiting(&a)[0].clone(), waiting(&b)[0].clone());
    assert_eq!(ra["code"], rb["code"], "one code on both screens");
    assert_eq!((&ra["link"], &rb["link"]), (&json!("give"), &json!("take")));
    assert_eq!(
        rb["we_join"],
        json!(true),
        "of two single devices the account's mesh stays"
    );
    assert!(answer(&a, true));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        a.hooks.gave.lock().unwrap().is_empty() && b.hooks.took.lock().unwrap().is_empty(),
        "one approval makes no token"
    );
    assert!(answer(&b, true));
    assert!(until(|| b.lm.joined(), 5.0).await);
    assert_eq!(*a.hooks.gave.lock().unwrap(), vec![b.lm.key().to_string()]);
    assert_eq!(
        *b.hooks.took.lock().unwrap(),
        vec![format!("token-for-{}", b.lm.key())]
    );
    assert_eq!(b.hooks.adopted.lock().unwrap()[0].0, a.key);
    assert!(a.hooks.adopted.lock().unwrap().is_empty());
    assert!(
        until(
            || ended(&a, "linked").is_some() && ended(&b, "linked").is_some(),
            3.0
        )
        .await
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_links_nothing_and_the_owner_who_refused_can_start_again() {
    let port = free_udp();
    let (a, b) = (device(port, true).await, device(port, false).await);
    for refuses in [&b, &a] {
        let other = if std::ptr::eq(refuses, &a) { &b } else { &a };
        assert!(both_asked(&a, &b).await);
        assert!(answer(other, true) && answer(refuses, false));
        assert!(until(|| waiting(&a).is_empty() && waiting(&b).is_empty(), 5.0).await);
        assert!(until(|| a.lm.busy_count() + b.lm.busy_count() == 0, 5.0).await);
        // the other owner asking again gets no request through, and is told
        other.lm.link(refuses.lm.key()).unwrap();
        assert!(until(|| ended(other, "failed").is_some(), 10.0).await);
        assert!(waiting(refuses).is_empty());
        refuses.lm.link(other.lm.key()).unwrap();
    }
    assert!(both_asked(&a, &b).await);
    for l in [&a, &b] {
        assert!(l.hooks.gave.lock().unwrap().is_empty() && l.hooks.took.lock().unwrap().is_empty());
        assert!(l.hooks.adopted.lock().unwrap().is_empty() && !l.lm.joined());
    }
}

/// Someone between the two devices has to answer each with a key and a session of its own, so the
/// two screens show different codes, and an owner who refuses hands over nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_machine_in_the_middle_shows_a_wrong_code_and_gets_no_token() {
    let (a, b) = (
        device(free_udp(), true).await,
        device(free_udp(), false).await,
    );
    let mut sessions = Vec::new();
    for l in [&a, &b] {
        let me = Identity::generate();
        let s = TcpStream::connect(("127.0.0.1", l.lm.pair_port()))
            .await
            .unwrap();
        let (r, w) = lanmesh::lines(s);
        let step = Duration::from_secs(3);
        let m = mine(&me, "middle");
        let mut s = handshake(r, w, &me, &m, true, step).await.unwrap();
        let trust =
            json!({"t": "trust", "same_account": false, "activated": l.lm.key() == b.lm.key()});
        s.w.send(&trust).await.unwrap();
        s.r.recv(step).await.unwrap();
        s.w.send(&json!({"t": "decision", "ok": true}))
            .await
            .unwrap();
        sessions.push(s);
    }
    assert!(both_asked(&a, &b).await);
    assert_ne!(waiting(&a)[0]["code"], waiting(&b)[0]["code"]);
    assert!(answer(&a, false));
    let said = sessions[0].r.recv(Duration::from_secs(3)).await.unwrap();
    assert_eq!(said.get("ok"), Some(&json!(false)));
    assert!(
        sessions[0].r.recv(Duration::from_secs(3)).await.is_err(),
        "nothing follows a no"
    );
    assert!(a.hooks.gave.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_token_the_account_server_refuses_joins_nothing_and_both_say_why() {
    let port = free_udp();
    let mut new = Node::new(1, false);
    new.refuses = Some("The approval ran out before it was used.");
    let (a, b) = (
        device(port, true).await,
        lan_node(port, new, 30.0, None, false).await,
    );
    assert!(both_asked(&a, &b).await);
    assert!(answer(&a, true) && answer(&b, true));
    assert!(
        until(
            || ended(&a, "failed").is_some() && ended(&b, "failed").is_some(),
            5.0
        )
        .await
    );
    for l in [&a, &b] {
        assert_eq!(
            ended(l, "failed").unwrap(),
            "The approval ran out before it was used."
        );
        assert!(l.hooks.adopted.lock().unwrap().is_empty() && !l.lm.joined());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hidden_device_is_not_found_or_reached_but_can_start_itself() {
    let port = free_udp();
    let a = lan_node(port, Node::new(1, false), 30.0, None, true).await;
    let b = device(port, true).await;
    assert!(
        until(|| !found(&a).is_empty(), 5.0).await,
        "it still finds others"
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        found(&b).is_empty() && b.lm.heard() == 0,
        "it says no hello"
    );
    assert!(
        waiting(&a).is_empty() && waiting(&b).is_empty(),
        "and asks nobody by itself"
    );
    let s = TcpStream::connect(("127.0.0.1", a.lm.pair_port()))
        .await
        .unwrap();
    let (mut r, _w) = lanmesh::lines(s);
    assert!(
        r.recv(Duration::from_secs(3)).await.is_err(),
        "its handshake port does not answer"
    );
    assert!(b.lm.link(a.lm.key()).is_err());
    a.lm.link(b.lm.key()).unwrap();
    assert!(both_asked(&a, &b).await);
    a.lm.hide(false);
    assert!(
        until(|| !found(&b).is_empty(), 5.0).await,
        "shown again at once"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replayed_hello_moves_nothing_and_brings_no_device_back() {
    let a = device(free_udp(), true).await;
    let i = Identity::generate();
    let hello = |t: f64| make_hello(&i, "other", 1, "192.168.1.7", 9, "Kitchen", t);
    let from = |ip: &str| format!("{ip}:47104").parse::<SocketAddr>().unwrap();
    let (old, new) = (hello(now_s() - 5.0), hello(now_s()));
    a.lm.hear(&new, from("192.168.1.7"));
    for replay in [&old, &new] {
        a.lm.hear(replay, from("192.168.1.66"));
        assert_eq!(a.lm.found()[0]["host"], json!("192.168.1.7"));
    }
    let b = device(free_udp(), true).await;
    b.lm.hear(
        &hello(now_s() - lanmesh::HELLO_WINDOW_S - 5.0),
        from("192.168.1.66"),
    );
    assert!(b.lm.found().is_empty(), "too old to show at all");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_device_already_in_the_mesh_is_linked_to_the_account_without_a_new_mesh_key() {
    let port = free_udp();
    let a = device(port, true).await;
    let mesh = Some(a.key.clone());
    let b = lan_node(port, Node::new(1, false), 30.0, mesh, false).await;
    assert!(until(|| !found(&a).is_empty() && !found(&b).is_empty(), 5.0).await);
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(waiting(&a).is_empty(), "one mesh asks nothing by itself");
    b.lm.link(a.lm.key()).unwrap();
    a.lm.link(b.lm.key()).unwrap(); // both owners pressed Link
    assert!(both_asked(&a, &b).await);
    assert!(answer(&a, true) && answer(&b, true));
    assert!(
        until(
            || ended(&a, "linked").is_some() && ended(&b, "linked").is_some(),
            5.0
        )
        .await
    );
    assert_eq!(b.hooks.took.lock().unwrap().len(), 1);
    assert!(!b.lm.joined() && b.hooks.adopted.lock().unwrap().is_empty());
}
