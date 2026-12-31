// SPDX-License-Identifier: AGPL-3.0-only
//! Zero-config LAN membership over UDP multicast: signed beacons, SWIM suspicion, the peer table
//! and the leader's view. Ported from brahma/discovery.py (the node's membership now lives in
//! brahma-expertd; the Python node reads it through `membership.rs`).
//!
//! * Every node multicasts a beacon each `interval_s`, HMAC-signed with the mesh key, naming its
//!   record (`info`, which the node pushes), a boot id and a counter (replay protection), and the
//!   LAN peers it heard in its last window (`heard`).
//! * A LAN peer silent for `miss_limit` beacons becomes suspect, not gone (SWIM): it stays while
//!   any peer this node hears still hears it, and leaves only after `suspect_s` more seconds with
//!   no word of it from anyone. A node that shuts down says so (a signed `leaving` beacon).
//! * One leader (the lowest coordinator id, LAN coordinators first, else the lowest id) publishes
//!   a versioned view of the members. Small views ride in its beacon; a bigger one is announced by
//!   digest and fetched once over the LAN port (Control `view`).
//! * Without a mesh key, beacons are unsigned and taken only from loopback senders, unless
//!   `insecure` (--insecure-lan). Where the network carries no multicast the same beacon also goes
//!   by unicast to each listed peer, and to a member whose own beacons keep saying that it does
//!   not hear this node (a router or firewall that drops multicast one way).
//! * Peers outside the LAN are admitted by the federation handshake (the Python node, for now:
//!   phase 2b) and pushed here with the lease (`expires`) of their signed record.
//!
//! The protocol logic is `State` (no sockets, no clock: every call takes `now`), so tests drive
//! it directly; `Discovery` runs it on sockets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use hmac::{Hmac, Mac};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::net::UdpSocket;

use crate::canon::{canon, int, truthy};

pub const MAX_REFUSED: usize = 64;
pub const MAX_HEARD: usize = 512;
pub const INLINE_VIEW_BYTES: usize = 1024;
pub const MAX_SEQ_STATE: usize = 4096;
pub const BEACON_WINDOW_S: f64 = 60.0;
/// 2024-01-01: before this a clock is not set yet (a Pi without RTC before NTP)
pub const CLOCK_SET_AFTER: f64 = 1_704_067_200.0;
pub const MAX_DATAGRAM: usize = 65536;
/// Fields of a peer's record a view carries (not heard or suspect_since: the view stays put).
const VIEW_FIELDS: [&str; 18] = [
    "host",
    "port",
    "board",
    "tier",
    "capacity",
    "coordinator",
    "max_experts",
    "key",
    "zone",
    "rtt_ms",
    "software",
    "protocol",
    "public",
    "release",
    "xq",       // brahma-expertd's QUIC port: 0 or absent = none
    "model_id", // which model its bare expert ids name (multimodel.py)
    "xprec",    // expert kernel precision: routing prefers the most exact copies
    "work",     // mybrahma admission: "untrusted" hosts no experts
];
/// Fields of a beacon that change with every beacon: not part of what the node is told.
const VOLATILE: [&str; 5] = ["sent", "seq", "boot", "epoch", "kind"];

pub fn now_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// -- versions (brahma/version.py) -------------------------------------------------------------

/// (major, minor) of "M.m" (1-4 ASCII digits each), else None.
pub fn parse_protocol(v: Option<&Value>) -> Option<(u32, u32)> {
    let s = v?.as_str()?;
    let (a, b) = s.split_once('.')?;
    let ok = |x: &str| (1..=4).contains(&x.len()) && x.bytes().all(|c| c.is_ascii_digit());
    if !ok(a) || !ok(b) {
        return None;
    }
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// A peer's software version if it looks like one (it is shown in status pages), else null.
pub fn clean_software(v: Option<&Value>) -> Value {
    match v.and_then(Value::as_str) {
        Some(s)
            if !s.is_empty()
                && s.len() <= 32
                && s.as_bytes()[0].is_ascii_alphanumeric()
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'+' | b'-')) =>
        {
            Value::String(s.to_string())
        }
        _ => Value::Null,
    }
}

/// 16 lowercase hex digits (a model identity) or null.
pub fn clean_model_id(v: Option<&Value>) -> Value {
    match v.and_then(Value::as_str) {
        Some(s) if s.len() == 16 && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) => {
            Value::String(s.to_string())
        }
        _ => Value::Null,
    }
}

fn short(v: Option<&Value>, n: usize) -> String {
    let s = match v {
        None => "None".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) => "None".to_string(),
        Some(x) => x.to_string(),
    };
    s.chars().take(n).collect()
}

/// A peer's protocol against ours (`major`, `mine` = "M.m"): Ok, or why it is refused.
pub fn check(remote: Option<&Value>, major: u32, mine: &str) -> Result<(), String> {
    if remote.map_or(true, Value::is_null) {
        return Err(format!(
            "the peer sends no Brahma protocol; this node speaks {mine}"
        ));
    }
    match parse_protocol(remote) {
        None => Err(format!(
            "malformed Brahma protocol {:?}; this node speaks {mine}",
            short(remote, 16)
        )),
        Some((a, b)) if a != major => Err(format!(
            "Brahma protocol {a}.{b} is incompatible with this node's {mine} (majors must match); upgrade the older node"
        )),
        Some(_) => Ok(()),
    }
}

/// A node id as Python's `int()` read one: an integer, an integral float, or a decimal string.
pub fn node_id(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite())
                .map(|f| f.trunc() as i64)
        }),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// 16 hex digits of SHA-256 over the canonical JSON of a view (what beacons sign).
pub fn view_digest(view: &Value) -> String {
    hex::encode(&Sha256::digest(canon(view))[..8])
}

/// A member's device profile, {ram_gb, disk_gb}: two finite numbers in [0, 1e6], else None.
pub fn clean_hw(v: Option<&Value>) -> Option<Value> {
    let o = v?.as_object()?;
    let mut out = Map::new();
    for k in ["ram_gb", "disk_gb"] {
        let x = o.get(k)?.as_f64()?;
        if !x.is_finite() || !(0.0..=1e6).contains(&x) {
            return None;
        }
        out.insert(k.into(), json!(x));
    }
    Some(Value::Object(out))
}

/// The record fields a view keeps of each peer.
pub fn members_of<'a>(
    peers: impl Iterator<Item = (i64, &'a Map<String, Value>)>,
) -> Map<String, Value> {
    let mut sorted: Vec<(i64, &Map<String, Value>)> = peers.collect();
    sorted.sort_by_key(|(n, _)| *n);
    let mut out = Map::new();
    for (n, p) in sorted {
        let mut m = Map::new();
        for k in VIEW_FIELDS {
            m.insert(k.to_string(), p.get(k).cloned().unwrap_or(Value::Null));
        }
        m.insert("model_id".into(), clean_model_id(p.get("model_id")));
        if let Some(hw) = clean_hw(p.get("hw")) {
            m.insert("hw".into(), hw); // the device profile model fit reads (models_api.py)
        }
        // the models a member hosts, only when it says (several models)
        if let Some(Value::Array(ms)) = p.get("models") {
            if !ms.is_empty() {
                let list: Vec<Value> = ms
                    .iter()
                    .take(16)
                    .filter_map(Value::as_str)
                    .map(|s| Value::String(s.chars().take(64).collect()))
                    .collect();
                m.insert("models".into(), Value::Array(list));
            }
        }
        out.insert(n.to_string(), Value::Object(m));
    }
    out
}

// -- the protocol ---------------------------------------------------------------------------------

/// How one node runs discovery.
#[derive(Clone, Debug)]
pub struct Settings {
    pub node_id: i64,
    pub group: Ipv4Addr,
    pub port: u16,
    pub interface: Ipv4Addr,
    pub interval_s: f64,
    pub miss_limit: u32,
    pub suspect_s: f64,
    /// the mesh key: beacons are HMAC-signed with it
    pub key: Option<Vec<u8>>,
    /// unsigned beacons from the network too (--insecure-lan)
    pub insecure: bool,
}

impl Settings {
    pub fn window(&self) -> f64 {
        self.interval_s * self.miss_limit as f64
    }
}

#[derive(Clone, Debug)]
pub struct Peer {
    /// its record, as its last beacon (or the federation handshake) said
    pub info: Map<String, Value>,
    pub last_seen: f64,
    pub suspect_since: Option<f64>,
    /// federated: when its signed record lapses
    pub expires: Option<f64>,
    /// the LAN peers it heard in its last window, with how long ago
    pub heard: BTreeMap<i64, f64>,
}

/// A view announced by digest that this node should fetch from the leader.
#[derive(Clone, Debug, PartialEq)]
pub struct Fetch {
    pub leader: i64,
    pub host: String,
    pub port: u16,
    pub epoch: i64,
    pub digest: String,
}

pub struct State {
    pub s: Settings,
    pub info: Map<String, Value>,
    pub protocol: String,
    pub major: u32,
    pub peers: BTreeMap<i64, Peer>,
    pub view: Value,
    leader_counter: i64,
    pub last_expire: f64,
    pub rejected: u64,
    pub replays: u64,
    pub refused: BTreeMap<i64, Value>,
    warned: HashSet<(i64, String)>,
    pub boot: String,
    pub seq_no: i64,
    last_beacon: HashMap<i64, (String, i64, f64)>,
    /// members heard here whose beacons do not list this node, since when
    deaf_since: HashMap<i64, f64>,
    /// those that stayed so: they get this node's beacons by unicast while they are members
    direct: BTreeMap<i64, Ipv4Addr>,
    past_boots: HashMap<i64, Vec<String>>,
    /// leader -> highest epoch adopted from it, oldest first
    leader_epochs: Vec<(i64, i64)>,
    fetching: Option<(i64, i64, String)>,
    pub view_fetches: u64,
    pub view_fetch_failures: u64,
    /// set when the view changed (the node is told)
    pub view_changed: bool,
    /// more for the node's copy, beside the table (federation.rs: pins, sessions, refusals)
    pub extra: Map<String, Value>,
}

impl State {
    /// `info`: this node's record (node_id, host, port, board, tier, capacity, coordinator, ...,
    /// and the protocol it speaks).
    pub fn new(s: Settings, info: Map<String, Value>, now: f64) -> State {
        let protocol = info
            .get("protocol")
            .and_then(Value::as_str)
            .unwrap_or("0.0")
            .to_string();
        let major = parse_protocol(info.get("protocol")).map_or(0, |p| p.0);
        let node = s.node_id;
        State {
            s,
            info,
            protocol,
            major,
            peers: BTreeMap::new(),
            view: json!({"epoch": 0, "leader": node, "members": {}}),
            leader_counter: 0,
            last_expire: now,
            rejected: 0,
            replays: 0,
            refused: BTreeMap::new(),
            warned: HashSet::new(),
            boot: hex::encode(rand::random::<[u8; 8]>()),
            seq_no: 0,
            last_beacon: HashMap::new(),
            deaf_since: HashMap::new(),
            direct: BTreeMap::new(),
            past_boots: HashMap::new(),
            leader_epochs: Vec::new(),
            fetching: None,
            view_fetches: 0,
            view_fetch_failures: 0,
            view_changed: false,
            extra: Map::new(),
        }
    }

    /// This node joins its own table (Discovery.start).
    pub fn start(&mut self, now: f64) {
        let info = self.info.clone();
        self.seen(info, BTreeMap::new(), None, now);
    }

    /// The node's record changed (a port moved, precision planned): the next beacon says so.
    pub fn set_info(&mut self, info: Map<String, Value>, now: f64) {
        self.info = info;
        self.info.insert("node_id".into(), json!(self.s.node_id));
        let mine = self.info.clone();
        self.seen(mine, BTreeMap::new(), None, now);
    }

    fn seen(
        &mut self,
        info: Map<String, Value>,
        heard: BTreeMap<i64, f64>,
        expires: Option<f64>,
        now: f64,
    ) {
        let Some(nid) = node_id(info.get("node_id")) else {
            return;
        };
        self.peers.insert(
            nid,
            Peer {
                info,
                last_seen: now,
                suspect_since: None,
                expires,
                heard,
            },
        );
    }

    fn view_epoch(&self) -> i64 {
        int(self.view.get("epoch")).unwrap_or(0)
    }

    fn view_leader(&self) -> i64 {
        int(self.view.get("leader")).unwrap_or(-1)
    }

    // -- beacons ----------------------------------------------------------------------------------

    pub fn payload(&mut self, now: f64) -> Map<String, Value> {
        self.seq_no += 1;
        let mut p = Map::new();
        p.insert("kind".into(), json!("brahma-beacon"));
        for (k, v) in &self.info {
            p.insert(k.clone(), v.clone());
        }
        p.insert("sent".into(), json!(now));
        p.insert("boot".into(), json!(self.boot));
        p.insert("seq".into(), json!(self.seq_no));
        p.insert("epoch".into(), json!(self.view_epoch()));
        p
    }

    pub fn sign(&self, body: &[u8]) -> Vec<u8> {
        match &self.s.key {
            Some(k) => {
                let mut m = <Hmac<Sha256> as Mac>::new_from_slice(k).expect("HMAC takes any key");
                m.update(body);
                let mac = hex::encode(m.finalize().into_bytes());
                let b = String::from_utf8_lossy(body).into_owned();
                serde_json::to_vec(&json!({"b": b, "mac": mac})).unwrap_or_default()
            }
            None => body.to_vec(),
        }
    }

    /// A beacon from a datagram, or None for anything unsigned (when signing is on), forged or
    /// malformed.
    pub fn verify(&self, data: &[u8]) -> Option<Map<String, Value>> {
        let msg: Value = serde_json::from_slice(data).ok()?;
        let msg = match &self.s.key {
            Some(k) => {
                let b = msg.get("b")?.as_str()?;
                let mac = msg.get("mac")?.as_str()?;
                if mac.len() != 64 {
                    return None;
                }
                let got = hex::decode(mac).ok()?;
                if mac.bytes().any(|c| c.is_ascii_uppercase()) {
                    return None; // a hexdigest is lowercase: the bytes compared are the hex text
                }
                let mut m = <Hmac<Sha256> as Mac>::new_from_slice(k).expect("HMAC takes any key");
                m.update(b.as_bytes());
                m.verify_slice(&got).ok()?;
                serde_json::from_str::<Value>(b).ok()?
            }
            None => msg,
        };
        match msg {
            Value::Object(m) if m.get("kind").and_then(Value::as_str) == Some("brahma-beacon") => {
                Some(m)
            }
            _ => None,
        }
    }

    /// Whether a datagram from `ip` is read at all: without a mesh key, loopback only (unless
    /// insecure).
    pub fn accept_from(&self, ip: IpAddr) -> bool {
        self.s.key.is_some() || self.s.insecure || ip.is_loopback()
    }

    pub fn is_leader(&self) -> bool {
        self.leader_id() == self.s.node_id
    }

    /// This round's beacon: the record, the peers heard and, from the leader, the view (inline
    /// when small) and its digest.
    pub fn beacon(&mut self, now: f64) -> Vec<u8> {
        let mut p = self.payload(now);
        let heard: Map<String, Value> = self
            .heard(now)
            .into_iter()
            .map(|(n, a)| (n.to_string(), json!(a)))
            .collect();
        p.insert("heard".into(), Value::Object(heard));
        if self.is_leader() {
            p.insert("view_digest".into(), json!(view_digest(&self.view)));
            if canon(&self.view).len() <= INLINE_VIEW_BYTES {
                p.insert("view".into(), self.view.clone());
            }
        }
        self.sign(&serde_json::to_vec(&Value::Object(p)).unwrap_or_default())
    }

    /// The beacon a node sends as it shuts down.
    pub fn leave_beacon(&mut self, now: f64) -> Vec<u8> {
        let mut p = self.payload(now);
        p.insert("leaving".into(), json!(true));
        self.sign(&serde_json::to_vec(&Value::Object(p)).unwrap_or_default())
    }

    /// LAN peers this node heard itself in the last window, with how long ago (s, 2 decimals).
    pub fn heard(&self, now: f64) -> Vec<(i64, f64)> {
        let limit = self.s.window();
        let mut ages: Vec<(f64, i64)> = self
            .peers
            .iter()
            .filter(|(n, p)| {
                **n != self.s.node_id && p.expires.is_none() && now - p.last_seen <= limit
            })
            .map(|(n, p)| (now - p.last_seen, *n))
            .collect();
        ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ages.into_iter()
            .take(MAX_HEARD)
            .map(|(a, n)| (n, (a * 100.0).round() / 100.0))
            .collect()
    }

    pub fn clean_heard(h: Option<&Value>) -> BTreeMap<i64, f64> {
        let mut out = BTreeMap::new();
        if let Some(Value::Object(m)) = h {
            for (k, v) in m.iter().take(MAX_HEARD) {
                if k.is_empty() || !k.bytes().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                if let (Ok(n), Some(f)) = (k.parse::<i64>(), v.as_f64()) {
                    if (0.0..=60.0).contains(&f) {
                        out.insert(n, f);
                    }
                }
            }
        }
        out
    }

    /// Where to send this node's beacons besides the group: the LAN members heard here that have not
    /// heard this node for two windows. Without this they run alone while the others count them in
    /// and give them experts. A member stays on the list until it leaves: once unicast reaches it, it
    /// does list this node, which says nothing about multicast.
    pub fn direct(&mut self, now: f64) -> Vec<Ipv4Addr> {
        let (me, own, limit) = (self.s.node_id, self.s.interface, self.s.window());
        self.deaf_since.retain(|n, _| self.peers.contains_key(n));
        self.direct.retain(|n, _| self.peers.contains_key(n));
        for (&n, p) in &self.peers {
            if n == me || p.expires.is_some() || now - p.last_seen > limit {
                continue;
            }
            // a full list may have left this node out
            if p.heard.contains_key(&me) || p.heard.len() >= MAX_HEARD {
                self.deaf_since.remove(&n);
                if !self.direct.contains_key(&n) {
                    continue;
                }
            } else if now - *self.deaf_since.entry(n).or_insert(now) <= 2.0 * limit {
                continue;
            }
            let host = p.info.get("host").and_then(Value::as_str);
            let Some(ip) = host.and_then(|h| h.parse::<Ipv4Addr>().ok()).filter(|ip| {
                *ip != own && !ip.is_unspecified() && !ip.is_multicast() && !ip.is_broadcast()
            }) else {
                continue;
            };
            if self.direct.insert(n, ip).is_none() {
                log::info!("peer {n} does not hear this node's multicast: beacons go to {ip} too");
            }
        }
        self.direct.values().copied().collect()
    }

    pub fn suspects(&self) -> Vec<i64> {
        self.peers
            .iter()
            .filter(|(_, p)| p.suspect_since.is_some())
            .map(|(n, _)| *n)
            .collect()
    }

    // -- receiving --------------------------------------------------------------------------------

    /// One datagram (already from an accepted sender). -> a view to fetch, when its beacon
    /// announced one this node does not hold.
    pub fn on_packet(&mut self, data: &[u8], now: f64) -> Option<Fetch> {
        let Some(mut msg) = self.verify(data) else {
            self.rejected += 1;
            return None;
        };
        if !self.compatible(&mut msg, now) {
            return None;
        }
        if !self.fresh(&msg, now) {
            self.replays += 1;
            self.rejected += 1;
            return None;
        }
        let view = msg.remove("view");
        let digest = msg.remove("view_digest");
        msg.remove("kind");
        msg.remove("expires"); // only the federation handshake grants a lease
        let heard = Self::clean_heard(msg.remove("heard").as_ref());
        if truthy(msg.remove("leaving").as_ref()) {
            self.leave(&msg);
            return None;
        }
        let nid = node_id(msg.get("node_id"))?;
        let info = msg.clone();
        self.seen(msg, heard, None, now);
        if let Some(v) = view.filter(|v| truthy(Some(v))) {
            if nid == self.leader_id() && nid != self.s.node_id {
                self.adopt(v, false);
            }
            return None;
        }
        match digest {
            Some(Value::String(d)) => self.maybe_fetch(nid, &info, d),
            _ => None,
        }
    }

    /// Refuse a peer whose protocol major is not ours, remembering it for status.
    fn compatible(&mut self, msg: &mut Map<String, Value>, now: f64) -> bool {
        let Some(nid) = node_id(msg.get("node_id")) else {
            self.rejected += 1;
            return false;
        };
        msg.insert("node_id".into(), json!(nid));
        match check(msg.get("protocol"), self.major, &self.protocol) {
            Ok(()) => {
                self.refused.remove(&nid);
                if let Some((a, b)) = parse_protocol(msg.get("protocol")) {
                    msg.insert("protocol".into(), json!(format!("{a}.{b}")));
                }
                if msg.contains_key("software") {
                    let s = clean_software(msg.get("software"));
                    msg.insert("software".into(), s);
                }
                true
            }
            Err(why) => {
                let proto = short(msg.get("protocol"), 16);
                if !self.warned.contains(&(nid, proto.clone()))
                    && self.warned.len() < 4 * MAX_REFUSED
                {
                    self.warned.insert((nid, proto.clone()));
                    log::warn!(
                        "refusing node {nid} at {} (software {}): {why}",
                        short(msg.get("host"), 64),
                        clean_software(msg.get("software")).as_str().unwrap_or("?")
                    );
                }
                self.rejected += 1;
                if self.refused.contains_key(&nid) || self.refused.len() < MAX_REFUSED {
                    self.refused.insert(
                        nid,
                        json!({"node_id": nid, "protocol": proto, "reason": why, "seen": now,
                               "software": clean_software(msg.get("software")),
                               "host": short(msg.get("host"), 64)}),
                    );
                }
                false
            }
        }
    }

    /// Refuse a replayed beacon. When both clocks are set it must have been sent within
    /// BEACON_WINDOW_S of now; per sender, seq must grow within a boot; a new boot must be later
    /// than the last one, or come from a sender that is gone with a boot never seen before (a
    /// host that rebooted with its clock reset).
    pub fn fresh(&mut self, msg: &Map<String, Value>, now: f64) -> bool {
        let Some(nid) = node_id(msg.get("node_id")) else {
            return false;
        };
        let boot = match msg.get("boot") {
            Some(Value::String(b)) if !b.is_empty() && b.chars().count() <= 32 => b.clone(),
            _ => return false,
        };
        let Some(seq) = int(msg.get("seq")).filter(|s| *s >= 0) else {
            return false;
        };
        let Some(sent) = msg.get("sent").and_then(Value::as_f64) else {
            return false;
        };
        if sent >= CLOCK_SET_AFTER && now >= CLOCK_SET_AFTER && (now - sent).abs() > BEACON_WINDOW_S
        {
            return false; // recorded earlier and played back (or a clock far off)
        }
        match self.last_beacon.get(&nid).cloned() {
            Some((lboot, lseq, lsent)) => {
                if boot == lboot {
                    if seq <= lseq {
                        return false;
                    }
                } else if self.past_boots.get(&nid).is_some_and(|p| p.contains(&boot))
                    || !(sent > lsent || !self.peers.contains_key(&nid))
                {
                    return false; // an old boot, or a new one that claims to predate the last
                }
                if boot != lboot {
                    let past = self.past_boots.entry(nid).or_default();
                    past.push(lboot);
                    let n = past.len();
                    if n > 8 {
                        past.drain(..n - 8);
                    }
                }
            }
            None if self.last_beacon.len() >= MAX_SEQ_STATE => {
                let gone = self
                    .last_beacon
                    .keys()
                    .find(|n| !self.peers.contains_key(n))
                    .or_else(|| self.last_beacon.keys().next())
                    .copied();
                if let Some(g) = gone {
                    self.last_beacon.remove(&g);
                }
            }
            None => {}
        }
        self.last_beacon.insert(nid, (boot, seq, sent));
        true
    }

    /// A LAN peer shutting down: honoured only if newer than its latest beacon.
    fn leave(&mut self, msg: &Map<String, Value>) {
        let (Some(nid), sent) = (
            node_id(msg.get("node_id")),
            msg.get("sent").and_then(Value::as_f64).unwrap_or(0.0),
        ) else {
            return;
        };
        let leaves = self.peers.get(&nid).is_some_and(|p| {
            p.expires.is_none() && sent >= p.info.get("sent").and_then(Value::as_f64).unwrap_or(0.0)
        });
        if nid != self.s.node_id && leaves {
            self.peers.remove(&nid);
            log::info!("peer {nid} left the mesh");
        }
    }

    fn maybe_fetch(
        &mut self,
        nid: i64,
        info: &Map<String, Value>,
        digest: String,
    ) -> Option<Fetch> {
        let epoch = match info.get("epoch") {
            None => 0,
            Some(v) => node_id(Some(v))?,
        };
        let known = if nid == self.view_leader() {
            self.view_epoch()
        } else {
            self.leader_epochs
                .iter()
                .find(|(l, _)| *l == nid)
                .map_or(0, |e| e.1)
        };
        let key = (nid, epoch, digest.clone());
        if nid != self.leader_id()
            || nid == self.s.node_id
            || truthy(info.get("key"))
            || epoch <= known
            || digest == view_digest(&self.view)
            || self.fetching.as_ref() == Some(&key)
        {
            return None;
        }
        let host = info
            .get("host")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let port = int(info.get("port")).unwrap_or(0);
        if host.is_empty() || !(1..65536).contains(&port) {
            return None; // a leader beacon without an address
        }
        self.fetching = Some(key);
        Some(Fetch {
            leader: nid,
            host,
            port: port as u16,
            epoch,
            digest,
        })
    }

    /// What a view fetch returned. A view that does not match the digest the leader's beacon
    /// signed is not the leader's.
    pub fn fetched(&mut self, f: &Fetch, got: Result<Value, String>) {
        self.fetching = None;
        let ok = match &got {
            Ok(v) => {
                v.get("members").is_some_and(Value::is_object)
                    && node_id(v.get("epoch")) == Some(f.epoch)
                    && node_id(v.get("leader")) == Some(f.leader)
                    && view_digest(v) == f.digest
            }
            Err(e) => {
                log::debug!("view fetch from {}: {e}", f.leader);
                false
            }
        };
        if !ok {
            self.view_fetch_failures += 1;
            return;
        }
        self.view_fetches += 1;
        if f.leader == self.leader_id() {
            self.adopt(got.unwrap_or_default(), false);
        }
    }

    // -- federated peers (the federation handshake, federation.rs) -------------------------------

    /// A peer met through the federation handshake; `info["expires"]` bounds its stay.
    pub fn admit(&mut self, mut info: Map<String, Value>, view: Option<Value>, now: f64) {
        let Some(nid) = node_id(info.get("node_id")) else {
            return;
        };
        let expires = info.remove("expires").and_then(|v| v.as_f64());
        info.insert("node_id".into(), json!(nid));
        self.seen(info, BTreeMap::new(), expires, now);
        if let Some(v) = view.filter(|v| truthy(Some(v))) {
            if nid == self.leader_id() && nid != self.s.node_id {
                self.adopt(v, false);
            }
        }
    }

    /// Drop a federated peer (its key left the allowlist).
    pub fn forget(&mut self, nid: i64) {
        if self.peers.get(&nid).is_some_and(|p| p.expires.is_some()) {
            self.peers.remove(&nid);
        }
    }

    // -- expiry -----------------------------------------------------------------------------------

    pub fn expire(&mut self, now: f64) {
        let limit = self.s.window();
        let last = std::mem::replace(&mut self.last_expire, now);
        if now - last > limit {
            // This loop stalled, so it was not reading beacons either: silence over that gap says
            // nothing about the peers. Give every LAN peer a fresh window.
            log::info!(
                "discovery loop stalled {:.1}s; not expiring LAN peers for it",
                now - last
            );
            for p in self.peers.values_mut() {
                if p.expires.is_none() {
                    p.last_seen = p.last_seen.max(now);
                }
            }
        }
        self.refused
            .retain(|_, r| now - r.get("seen").and_then(Value::as_f64).unwrap_or(0.0) <= 600.0);
        let ids: Vec<i64> = self.peers.keys().copied().collect();
        for nid in ids {
            if nid == self.s.node_id {
                continue;
            }
            let p = &self.peers[&nid];
            if let Some(exp) = p.expires {
                if now > exp {
                    self.peers.remove(&nid);
                }
                continue;
            }
            let last_seen = p.last_seen;
            if now - last_seen <= limit || self.vouched(nid, now, limit) {
                let p = self.peers.get_mut(&nid).unwrap();
                if p.suspect_since.take().is_some() {
                    log::info!("peer {nid} is back");
                }
                continue;
            }
            let p = self.peers.get_mut(&nid).unwrap();
            let since = *p.suspect_since.get_or_insert(now);
            if since == now {
                log::info!("peer {nid} silent {:.1}s: suspect", now - last_seen);
            }
            if now - since > self.s.suspect_s {
                self.peers.remove(&nid);
                log::info!(
                    "peer {nid} silent {:.1}s and nobody hears it: removed",
                    now - last_seen
                );
            }
        }
    }

    /// Indirect evidence: a LAN peer this node hears now heard `nid` in its last window.
    fn vouched(&self, nid: i64, now: f64, limit: f64) -> bool {
        self.peers.iter().any(|(m, q)| {
            *m != nid
                && *m != self.s.node_id
                && q.expires.is_none()
                && now - q.last_seen <= limit
                && q.heard.contains_key(&nid)
        })
    }

    // -- leader and view --------------------------------------------------------------------------

    /// Lowest coordinator id, LAN coordinators first: a federated peer leads only a LAN without one.
    pub fn leader_id(&self) -> i64 {
        let lan: Vec<i64> = self
            .peers
            .iter()
            .filter(|(_, p)| p.expires.is_none())
            .map(|(n, _)| *n)
            .collect();
        let coords: Vec<i64> = self
            .peers
            .iter()
            .filter(|(_, p)| truthy(p.info.get("coordinator")))
            .map(|(n, _)| *n)
            .collect();
        let lan_coords: Vec<i64> = coords.iter().copied().filter(|n| lan.contains(n)).collect();
        [lan_coords, coords, lan]
            .into_iter()
            .find(|v| !v.is_empty())
            .and_then(|v| v.into_iter().min())
            .unwrap_or(self.s.node_id)
    }

    fn reach_of(info: &Map<String, Value>) -> Vec<i64> {
        match info.get("reach") {
            Some(Value::Array(a)) => a.iter().filter_map(|v| node_id(Some(v))).collect(),
            _ => Vec::new(),
        }
    }

    /// This node (the leader) holds sessions both ways with federated peer `n`, so LAN members
    /// reach `n` through it (gateway.rs). Not for a peer of the public pool.
    fn gateway_for(&self, n: i64) -> bool {
        self.peers.get(&n).is_some_and(|p| {
            n != self.s.node_id
                && p.expires.is_some()
                && !truthy(p.info.get("public"))
                && Self::reach_of(&self.info).contains(&n)
        })
    }

    /// Peers every other peer can call: LAN peers, and a federated peer once each of the others
    /// reaches it, directly (its `reach` lists the peer) or, for a LAN peer, through this node.
    fn reachable(&self) -> Vec<i64> {
        self.peers
            .iter()
            .filter(|(n, p)| {
                if p.expires.is_none() {
                    return true;
                }
                let via = self.gateway_for(**n);
                self.peers.iter().filter(|(m, _)| *m != *n).all(|(_, q)| {
                    Self::reach_of(&q.info).contains(n) || (via && q.expires.is_none())
                })
            })
            .map(|(n, _)| *n)
            .collect()
    }

    /// The leader publishes the members it can vouch for, under a new epoch when they changed.
    pub fn lead(&mut self) {
        if !self.is_leader() {
            return;
        }
        let ids = self.reachable();
        let mut members = members_of(ids.iter().map(|n| (*n, &self.peers[n].info)));
        for (k, m) in members.iter_mut() {
            // `gw`: the node LAN members call this far peer through; only the leader sets it
            if k.parse::<i64>().is_ok_and(|n| self.gateway_for(n)) {
                if let Value::Object(m) = m {
                    m.insert("gw".into(), json!(self.s.node_id));
                }
            }
        }
        // a leader that restarted or took over must publish past every epoch its members hold
        let seen = self
            .peers
            .values()
            .filter_map(|p| int(p.info.get("epoch")))
            .fold(self.view_epoch(), i64::max);
        let members = Value::Object(members);
        if Some(&members) != self.view.get("members")
            || self.view_leader() != self.s.node_id
            || seen > self.leader_counter
        {
            self.leader_counter = self.leader_counter.max(seen) + 1;
            let view =
                json!({"epoch": self.leader_counter, "leader": self.s.node_id, "members": members});
            self.adopt(view, true);
        }
    }

    /// One round of the beacon loop before the beacon: expiry, then the leader's view.
    pub fn tick(&mut self, now: f64) {
        self.expire(now);
        self.lead();
    }

    /// A view replaces ours only if its epoch is higher than any this node adopted from that
    /// leader (epochs count per leader). Callers checked that the sender leads by this node's own
    /// table, and replayed beacons are refused, so an old view cannot come back.
    pub fn adopt(&mut self, view: Value, force: bool) {
        let (Some(leader), Some(epoch)) = (node_id(view.get("leader")), node_id(view.get("epoch")))
        else {
            return;
        };
        if !view.is_object() {
            return;
        }
        let newer = if leader == self.view_leader() {
            epoch > self.view_epoch()
        } else {
            epoch
                > self
                    .leader_epochs
                    .iter()
                    .find(|(l, _)| *l == leader)
                    .map_or(0, |e| e.1)
        };
        if !(force || newer) {
            return;
        }
        match self.leader_epochs.iter_mut().find(|(l, _)| *l == leader) {
            Some(e) => e.1 = e.1.max(epoch),
            None => self.leader_epochs.push((leader, epoch)),
        }
        if self.leader_epochs.len() > 64 {
            self.leader_epochs.remove(0);
        }
        self.view = self.screen_view(view);
        self.view_changed = true;
    }

    /// The view without members whose protocol this node refuses, version fields cleaned: a
    /// leader may accept a protocol this node does not, and that peer must not reach our ring
    /// through it.
    fn screen_view(&mut self, mut view: Value) -> Value {
        let leader = short(view.get("leader"), 32);
        let mut members = Map::new();
        if let Some(Value::Object(ms)) = view.get("members") {
            for (k, m) in ms {
                let Value::Object(m) = m else { continue };
                let mut m = m.clone();
                let proto = m.get("protocol").cloned();
                if let Err(why) = check(proto.as_ref(), self.major, &self.protocol) {
                    if *k != self.s.node_id.to_string() {
                        if let Ok(nid) = k.parse::<i64>() {
                            if self.refused.contains_key(&nid) || self.refused.len() < MAX_REFUSED {
                                self.refused.insert(
                                    nid,
                                    json!({"node_id": nid, "protocol": short(proto.as_ref(), 16),
                                           "seen": now_s(),
                                           "reason": format!("listed in leader {leader}'s view: {why}"),
                                           "software": clean_software(m.get("software")),
                                           "host": short(m.get("host"), 64)}),
                                );
                            }
                        }
                        continue;
                    }
                }
                if proto.as_ref().is_some_and(|p| !p.is_null()) {
                    let p = parse_protocol(proto.as_ref())
                        .map_or(Value::Null, |(a, b)| json!(format!("{a}.{b}")));
                    m.insert("protocol".into(), p);
                }
                if m.get("software").is_some_and(|s| !s.is_null()) {
                    let s = clean_software(m.get("software"));
                    m.insert("software".into(), s);
                }
                members.insert(k.clone(), Value::Object(m));
            }
        }
        view["members"] = Value::Object(members);
        view
    }

    /// What the node is told: the view, the peer table (records without what changes every
    /// beacon), the refused peers and the counters.
    pub fn snapshot(&self) -> Value {
        let peers: Map<String, Value> = self
            .peers
            .iter()
            .map(|(n, p)| {
                let mut m = p.info.clone();
                for k in VOLATILE {
                    m.remove(k);
                }
                if let Some(e) = p.expires {
                    m.insert("expires".into(), json!(e));
                }
                if let Some(s) = p.suspect_since {
                    m.insert("suspect_since".into(), json!(s));
                }
                (n.to_string(), Value::Object(m))
            })
            .collect();
        let refused: Vec<Value> = self.refused.values().cloned().collect();
        let mut out = json!({
            "node_id": self.s.node_id, "view": self.view, "peers": peers, "refused": refused,
            "leader": self.leader_id(), "suspects": self.suspects(),
            "rejected": self.rejected, "replays": self.replays,
            "view_fetches": self.view_fetches, "view_fetch_failures": self.view_fetch_failures,
        });
        for (k, v) in &self.extra {
            out[k] = v.clone();
        }
        out
    }

    /// The members a LAN join sees: how many, and whether one coordinates `model`.
    pub fn view_members(&self) -> usize {
        self.view
            .get("members")
            .and_then(Value::as_object)
            .map_or(0, Map::len)
            .max(1)
    }

    pub fn coordinates(&self, model: Option<&str>) -> bool {
        let Some(model) = model else { return false };
        if truthy(self.info.get("coordinator"))
            && self.info.get("model_id").and_then(Value::as_str) == Some(model)
        {
            return true;
        }
        self.view
            .get("members")
            .and_then(Value::as_object)
            .is_some_and(|ms| {
                ms.values().any(|m| {
                    truthy(m.get("coordinator"))
                        && m.get("model_id").and_then(Value::as_str) == Some(model)
                })
            })
    }
}

// -- sockets ----------------------------------------------------------------------------------

/// A UDP listener on `port`, in multicast `group` on `interface`. It takes every address, except on
/// Windows for a node kept to this machine: the firewall there asks about any program that listens
/// beyond loopback. (Elsewhere a socket bound to 127.0.0.1 gets no multicast.)
pub fn multicast_listener(
    group: Ipv4Addr,
    interface: Ipv4Addr,
    port: u16,
) -> std::io::Result<UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};
    let s = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    s.set_reuse_address(true)?;
    #[cfg(all(unix, not(any(target_os = "solaris", target_os = "illumos"))))]
    s.set_reuse_port(true)?;
    let at = match cfg!(windows) && interface.is_loopback() {
        true => Ipv4Addr::LOCALHOST,
        false => Ipv4Addr::UNSPECIFIED,
    };
    s.bind(&SocketAddr::V4(SocketAddrV4::new(at, port)).into())?;
    // No address on `interface` any more (Wi-Fi off, a VPN or DHCP moved it): EADDRNOTAVAIL. The node
    // runs on without LAN discovery; beacons from unicast peers (brahma lan peer add) still arrive here.
    if let Err(e) = s.join_multicast_v4(&group, &interface) {
        log::warn!(
            "discovery: cannot join multicast {group} on {interface} ({e}); LAN discovery is off, \
             unicast peers still work"
        );
    }
    s.set_nonblocking(true)?;
    UdpSocket::from_std(s.into())
}

/// A UDP sender for multicast on `interface`, kept on the LAN segment (TTL 1).
pub fn multicast_sender(interface: Ipv4Addr) -> std::io::Result<UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};
    let s = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    s.set_multicast_ttl_v4(1)?;
    s.set_multicast_loop_v4(true)?;
    // `interface` gone: group beacons stay on this machine (loopback) rather than take the default
    // route, which may be a VPN. Unicast beacons follow the routing table as before.
    if let Err(e) = s.set_multicast_if_v4(&interface) {
        log::warn!("discovery: cannot send multicast from {interface} ({e}); group beacons stay on loopback");
        s.set_multicast_if_v4(&Ipv4Addr::LOCALHOST)?;
    }
    let at = match interface.is_loopback() {
        true => Ipv4Addr::LOCALHOST,
        false => Ipv4Addr::UNSPECIFIED,
    };
    s.bind(&SocketAddr::V4(SocketAddrV4::new(at, 0)).into())?;
    s.set_nonblocking(true)?;
    UdpSocket::from_std(s.into())
}

/// What discovery needs from around it: the leader's view over the LAN port, and telling the
/// node what changed.
pub trait Link: Send + Sync + 'static {
    fn fetch_view(&self, host: String, port: u16) -> BoxFuture<'static, Result<Value, String>>;
    /// -> whether the node took it (it is told again otherwise)
    fn changed(&self, snapshot: Value) -> BoxFuture<'static, bool>;
}

/// Discovery on sockets: the beacon loop, the listener and the node's notices.
pub struct Discovery {
    pub state: Arc<Mutex<State>>,
    send: UdpSocket,
    unicast: Mutex<Vec<Ipv4Addr>>,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    told: tokio::sync::Notify,
}

/// Peer names to IPv4 addresses, once (no DNS on the beacon path); this node's own dropped.
pub async fn resolve(peers: &[String], own: Ipv4Addr) -> Vec<Ipv4Addr> {
    let mut out = Vec::new();
    for p in peers {
        let ip = match p.parse::<Ipv4Addr>() {
            Ok(ip) => Some(ip),
            Err(_) => tokio::net::lookup_host((p.as_str(), 0))
                .await
                .ok()
                .and_then(|mut it| {
                    it.find_map(|a| match a.ip() {
                        IpAddr::V4(v) => Some(v),
                        IpAddr::V6(_) => None,
                    })
                }),
        };
        match ip {
            Some(ip) if ip != own && !out.contains(&ip) => out.push(ip),
            Some(_) => {}
            None => log::warn!(
                "unicast beacon peer {} does not resolve; skipped",
                short(Some(&json!(p)), 64)
            ),
        }
    }
    out
}

impl Discovery {
    pub async fn start(
        s: Settings,
        info: Map<String, Value>,
        unicast: Vec<String>,
        link: Arc<dyn Link>,
    ) -> std::io::Result<Arc<Discovery>> {
        let listener = multicast_listener(s.group, s.interface, s.port)?;
        let send = multicast_sender(s.interface)?;
        if s.key.is_none() && !s.insecure && !s.interface.is_loopback() {
            log::warn!(
                "discovery on {} without a mesh key: beacons are taken from loopback senders only \
                 (pass --insecure-lan to accept unsigned beacons from the network)",
                s.interface
            );
        }
        let resolved = resolve(&unicast, s.interface).await;
        let interval = Duration::from_secs_f64(s.interval_s.max(0.01));
        let mut st = State::new(s, info, now_s());
        st.start(now_s());
        let d = Arc::new(Discovery {
            state: Arc::new(Mutex::new(st)),
            send,
            unicast: Mutex::new(resolved),
            tasks: Mutex::new(Vec::new()),
            told: tokio::sync::Notify::new(),
        });
        let rx = {
            let d = d.clone();
            let link = link.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; MAX_DATAGRAM];
                loop {
                    let Ok((n, from)) = listener.recv_from(&mut buf).await else {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        continue;
                    };
                    let fetch = {
                        let mut st = d.state.lock().unwrap();
                        if !st.accept_from(from.ip()) {
                            continue;
                        }
                        let f = st.on_packet(&buf[..n], now_s());
                        if st.view_changed {
                            d.told.notify_one();
                        }
                        f
                    };
                    if let Some(f) = fetch {
                        let (d, link) = (d.clone(), link.clone());
                        tokio::spawn(async move {
                            let got = link.fetch_view(f.host.clone(), f.port).await;
                            let mut st = d.state.lock().unwrap();
                            st.fetched(&f, got);
                            if st.view_changed {
                                d.told.notify_one();
                            }
                        });
                    }
                }
            })
        };
        let beacons = {
            let d = d.clone();
            tokio::spawn(async move {
                loop {
                    let (msg, group, port, direct) = {
                        let mut st = d.state.lock().unwrap();
                        let now = now_s();
                        // one bad member must never stop the beacons (membership would freeze)
                        let r =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.tick(now)));
                        if r.is_err() {
                            log::error!("membership update failed");
                        }
                        (st.beacon(now), st.s.group, st.s.port, st.direct(now))
                    };
                    d.send_all(&msg, group, port, &direct).await;
                    d.told.notify_one();
                    tokio::time::sleep(interval).await;
                }
            })
        };
        let notices = {
            let d = d.clone();
            tokio::spawn(async move {
                let mut last: Option<Value> = None;
                loop {
                    d.told.notified().await;
                    let snap = {
                        let mut st = d.state.lock().unwrap();
                        st.view_changed = false;
                        st.snapshot()
                    };
                    if last.as_ref() != Some(&snap) && link.changed(snap.clone()).await {
                        last = Some(snap);
                    }
                }
            })
        };
        d.tasks.lock().unwrap().extend([rx, beacons, notices]);
        Ok(d)
    }

    async fn send_all(&self, msg: &[u8], group: Ipv4Addr, port: u16, direct: &[Ipv4Addr]) {
        let mut dests = vec![group];
        dests.extend(self.unicast.lock().unwrap().iter().copied());
        for ip in direct {
            if !dests.contains(ip) {
                dests.push(*ip);
            }
        }
        for ip in dests {
            let _ = self.send.send_to(msg, SocketAddrV4::new(ip, port)).await;
        }
    }

    /// Replace the unicast beacon addresses (brahma lan peer add|remove).
    pub async fn set_unicast(&self, peers: &[String]) {
        let own = self.state.lock().unwrap().s.interface;
        let r = resolve(peers, own).await;
        *self.unicast.lock().unwrap() = r;
    }

    pub fn unicast(&self) -> Vec<Ipv4Addr> {
        self.unicast.lock().unwrap().clone()
    }

    /// Tell the node now (its record or federated peers changed).
    pub fn tell(&self) {
        self.told.notify_one();
    }

    /// Stop beaconing and tell the others at once rather than make them wait it out.
    pub async fn stop(&self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
        let (msg, group, port, direct) = {
            let mut st = self.state.lock().unwrap();
            let now = now_s();
            (st.leave_beacon(now), st.s.group, st.s.port, st.direct(now))
        };
        self.send_all(&msg, group, port, &direct).await;
    }
}

impl Drop for Discovery {
    fn drop(&mut self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
    }
}
