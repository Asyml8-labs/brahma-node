// SPDX-License-Identifier: AGPL-3.0-only
//! The public pool: seeds, peer exchange, a DHT, and caps against floods and Sybils (ported from
//! brahma/publicnet.py, whose wire this keeps).
//!
//! Opt-in (`brahma join --public`, `--public` on brahma.node). A private mesh never runs any of
//! this: without `public` the node answers none of these ops and dials no public peer.
//!
//! * **Public peer records** are federation records (federation::sign_record, the same 120 s
//!   bounded lease) with `kind: "peer"` and `public: true`. They must be small (MAX_RECORD_BYTES),
//!   carry the node id their key derives, and list only IP-literal addresses that are global (no
//!   loopback, private, link-local or multicast: a record must not make public nodes dial into
//!   someone's LAN), unless `allow_private` is set for a lab or a test.
//! * **Records never grant access.** Being in the public pool is separate from being allowlisted:
//!   a public record lets a node be found and asked DHT questions, and nothing else. Joining a
//!   mesh, receiving hidden vectors or any work still needs `brahma peer add` and the handshake.
//! * **Seeds** are configured addresses (`KEY@host:port`, or `host:port` trusted on first use)
//!   that answer `pex_peers` with signed records. A node may run as a seed (`--seed-node`).
//! * **Peer exchange.** Every round a public node verifies a few records it has not dialled (a
//!   pinned TLS fetch proves the key answers at that address; failures are dropped) and swaps
//!   samples with a few verified peers. Only verified records are passed on, and a record is
//!   verified only at the addresses that were dialled.
//! * **DHT.** Kademlia-style XOR distance over the ring's 64-bit keyspace: an item (an expert
//!   `model:L14.E3`, or any id) sits at `stable_hash64(item)`, the hash the ring uses, and a node
//!   at `stable_hash64("dht:" + key)`. Nodes store signed provider records ("key K hosts item X")
//!   on the K nodes closest to the item; `find_providers` is an iterative lookup with ALPHA
//!   concurrent queries, a per-query and an overall timeout. Answers are claims, not proof: a
//!   provider is dialled with TLS pinned to its key, and work it returns is still spot checked.
//! * **Caps.** Per source (an IPv4 address or an IPv6 /64): a token bucket on requests and another
//!   on records accepted; node-wide buckets on both over all sources. Held records: MAX_RECORDS in
//!   all, PER_SUBNET per /24 (IPv4) or /48 (IPv6), BUCKET_SIZE per k-bucket (live entries are
//!   kept, newcomers refused, as in Kademlia). Provider records: per item, per subnet within an
//!   item, per key and in all; verified providers evict unverified ones. At most CERT_SLOTS
//!   certificate fetches to public peers run at once.
//!
//! Probation (a public peer's share by its reputation) and the per-layer Sybil caps are the
//! node's placement and admission (ShardNode._probation, placement.cap_layer_share): they read
//! the reputation that work verification feeds.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::seq::SliceRandom;
use rustls_pki_types::CertificateDer;
use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tonic::transport::Channel;

use crate::blake2b::{ring_id, stable_hash64};
use crate::discovery::now_s;
use crate::federation::{self, pyfloat, pystr, Protocol, RECORD_TTL_S};
use crate::lanmesh::{self, Identity};
use crate::relay::{parse_target, RelayDialer, SourceBuckets, TokenBucket};

/// reachable without a session on the federation port
pub const OPEN_OPS: [&str; 3] = ["pex_peers", "dht_find", "dht_provide"];
pub const MAX_REQUEST_BYTES: usize = 256 * 1024;
pub const MAX_RECORD_BYTES: usize = 2048;
pub const MAX_PROVIDER_BYTES: usize = 1024;
pub const PROVIDER_TTL_S: f64 = 600.0;
pub const MAX_ADDRS: usize = 4;
pub const MAX_ITEM_LEN: usize = 128;
/// replication and the size of a lookup's answer
pub const K: usize = 8;
/// concurrent queries in a lookup
pub const ALPHA: usize = 3;
pub const BUCKET_SIZE: usize = 16;
pub const MAX_RECORDS: usize = 1024;
pub const SEED_MAX_RECORDS: usize = 4096;
pub const PER_SUBNET: usize = 8;
/// records sent per exchange
pub const PEX_SAMPLE: usize = 16;
/// records read from one answer
pub const PEX_IN: usize = 32;
/// peers exchanged with per round
pub const PEX_FANOUT: usize = 3;
pub const VERIFY_PER_ROUND: usize = 8;
/// pinned channels to public peers, least recently used closed
pub const MAX_CHANNELS: usize = 64;
/// provider records per dht_provide (each is a signature check)
pub const PROVIDE_BATCH: usize = 32;
/// per source (an IPv4 address or an IPv6 /64): requests/s and burst, new records/s and burst
pub const LIMITS: (f64, f64, f64, f64) = (5.0, 20.0, 1.0, 64.0);
/// all sources together: open ops answered, records signature-checked
pub const NODE_LIMITS: (f64, f64, f64, f64) = (50.0, 100.0, 128.0, 256.0);
/// certificate fetches to public peers at once
pub const CERT_SLOTS: usize = 4;
/// provider records per item from one /24 (or /48)
pub const PROVIDERS_PER_SUBNET: usize = 2;

pub fn dht_id(key: &str) -> u64 {
    stable_hash64(&format!("dht:{key}"))
}

/// Where an item sits: the same hash the ring uses for an expert id.
pub fn item_id(item: &str) -> u64 {
    stable_hash64(item)
}

/// The rate-limit bucket of a caller: its IPv4 address, or its IPv6 /64 (one host usually holds
/// a whole /64, so per-address buckets would let it rotate past the limit).
pub fn rate_key(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v) => v.to_string(),
        IpAddr::V6(v) => match v.to_ipv4_mapped() {
            Some(v4) => v4.to_string(),
            None => {
                let s = v.segments();
                let net = std::net::Ipv6Addr::new(s[0], s[1], s[2], s[3], 0, 0, 0, 0);
                format!("{net}/64")
            }
        },
    }
}

/// The /24 (IPv4) or /48 (IPv6) of an address; anything else as it is.
pub fn subnet(host: &str) -> String {
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v)) => {
            let o = v.octets();
            format!("{}.{}.{}.0/24", o[0], o[1], o[2])
        }
        Ok(IpAddr::V6(v)) => {
            let s = v.segments();
            format!(
                "{}/48",
                std::net::Ipv6Addr::new(s[0], s[1], s[2], 0, 0, 0, 0, 0)
            )
        }
        Err(_) => host.to_string(),
    }
}

fn host_of(addr: &str) -> &str {
    addr.rsplit_once(':')
        .map_or("", |(h, _)| h)
        .trim_matches(|c| c == '[' || c == ']')
}

/// Python's `ipaddress` is_global (and not multicast): an address public nodes may dial.
pub fn is_global(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            let private = o[0] == 0
                || o[0] == 10
                || o[0] == 127
                || (o[0] == 169 && o[1] == 254)
                || (o[0] == 172 && (16..32).contains(&o[1]))
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 192 && o[1] == 0 && o[2] == 2)
                || (o[0] == 192 && o[1] == 168)
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
                || (o[0] == 198 && o[1] == 51 && o[2] == 100)
                || (o[0] == 203 && o[1] == 0 && o[2] == 113)
                || o[0] >= 240
                || (o[0] == 100 && (64..128).contains(&o[1]));
            !private && !v.is_multicast()
        }
        IpAddr::V6(v) => {
            if v.to_ipv4_mapped().is_some() {
                return false; // ::ffff:0:0/96 is reserved, as Python's ipaddress has it
            }
            let s = v.segments();
            let private = v.is_loopback()
                || v.is_unspecified()
                || (s[0] & 0xfe00) == 0xfc00 // unique local
                || (s[0] & 0xffc0) == 0xfe80 // link local
                || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
                || (s[0] == 0x2001 && s[1] < 0x0200) // IETF protocol assignments
                || (s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0) // discard
                || (s[0] == 0x0064 && s[1] == 0xff9b); // NAT64
            !private && !v.is_multicast()
        }
    }
}

/// A public address: "IP:port" (IPv6 in brackets), global unless `allow_private`.
pub fn check_addr(addr: &Value, allow_private: bool) -> Result<String, String> {
    let a = match addr.as_str() {
        Some(a) if a.len() <= 64 => a,
        _ => return Err("bad address".into()),
    };
    let (host, port) = a.rsplit_once(':').unwrap_or(("", a));
    let ip: IpAddr = host
        .trim_matches(|c| c == '[' || c == ']')
        .parse()
        .map_err(|_| "public addresses must be IP:port".to_string())?;
    let port: i64 = port
        .parse()
        .map_err(|_| "public addresses must be IP:port".to_string())?;
    if !(1..65536).contains(&port) {
        return Err("bad port".into());
    }
    if !allow_private && !is_global(ip) {
        return Err("public record names a non-global address".into());
    }
    Ok(a.to_string())
}

fn list<'a>(body: &'a Map<String, Value>, k: &str) -> Option<&'a Vec<Value>> {
    match body.get(k) {
        None | Some(Value::Null) => None,
        Some(v) => v.as_array(),
    }
}

fn addrs(body: &Map<String, Value>) -> Vec<String> {
    list(body, "addrs")
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn relays(body: &Map<String, Value>) -> Vec<String> {
    list(body, "relays")
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn key_of(body: &Map<String, Value>) -> String {
    pystr(body.get("key"))
}

fn expires_of(body: &Map<String, Value>) -> f64 {
    pyfloat(body.get("expires")).unwrap_or(0.0)
}

fn check_reach(body: &Map<String, Value>, allow_private: bool) -> Result<(), String> {
    let a = match body.get("addrs") {
        Some(Value::Array(a)) => a.clone(),
        _ => return Err("record needs 1..4 addresses or relays".into()),
    };
    let r = match body.get("relays") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(r)) => r.clone(),
        Some(v) if !federation::pystr(Some(v)).is_empty() && !v.is_array() => {
            return Err("record needs 1..4 addresses or relays".into())
        }
        _ => Vec::new(),
    };
    if a.len() > MAX_ADDRS || r.len() > MAX_ADDRS || (a.is_empty() && r.is_empty()) {
        return Err("record needs 1..4 addresses or relays".into());
    }
    for x in &a {
        check_addr(x, allow_private)?;
    }
    for x in &r {
        let (key, addr) = match x.as_str() {
            Some(s) => parse_target(s),
            None => (None, String::new()),
        };
        if !key.as_deref().is_some_and(lanmesh::valid_key) {
            return Err("relay must be KEY@IP:port".into());
        }
        check_addr(&json!(addr), allow_private)?;
    }
    match body.get("node_id").and_then(Value::as_i64) {
        Some(n) if Some(n) == ring_id(&key_of(body)) => Ok(()),
        Some(_) => Err("node id is not the one its key derives".into()),
        None => Err("bad node id".into()),
    }
}

/// A public peer record's body, or why not: size, signature, lease, kind, addresses.
pub fn check_peer_record(
    rec: &Value,
    allow_private: bool,
    now: f64,
    proto: &Protocol,
) -> Result<Map<String, Value>, String> {
    if rec.to_string().len() > MAX_RECORD_BYTES {
        return Err("record too large".into());
    }
    let body = federation::verify_record(rec, now, RECORD_TTL_S, proto)?;
    if body.get("kind").and_then(Value::as_str) != Some("peer")
        || body.get("public") != Some(&json!(true))
    {
        return Err("not a public peer record".into());
    }
    let cap = pyfloat(body.get("capacity")).ok_or("bad capacity")?;
    let models_ok = body
        .get("models")
        .and_then(Value::as_array)
        .is_some_and(|m| m.len() <= 16);
    if !(cap > 0.0 && cap <= 1000.0) || !models_ok {
        return Err("bad capacity or models".into());
    }
    check_reach(&body, allow_private)?;
    Ok(body)
}

pub fn check_provider_record(
    rec: &Value,
    allow_private: bool,
    now: f64,
    proto: &Protocol,
) -> Result<Map<String, Value>, String> {
    if rec.to_string().len() > MAX_PROVIDER_BYTES {
        return Err("provider record too large".into());
    }
    let body = federation::verify_record(rec, now, PROVIDER_TTL_S, proto)?;
    let item_ok = body.get("item").and_then(Value::as_str).is_some_and(|i| {
        !i.is_empty() && i.chars().count() <= MAX_ITEM_LEN && !i.chars().any(char::is_control)
    });
    if body.get("kind").and_then(Value::as_str) != Some("provider") || !item_ok {
        return Err("not a provider record".into());
    }
    check_reach(&body, allow_private)?;
    Ok(body)
}

// -- the book of public peers -------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Entry {
    pub rec: Value,
    pub body: Map<String, Value>,
    pub verified: bool,
    pub added: f64,
}

/// Verified public records by key, bounded in all, per subnet and per k-bucket.
pub struct PeerBook {
    pub own: String,
    pub own_id: u64,
    pub max_records: usize,
    pub per_subnet: usize,
    pub bucket_size: usize,
    pub allow_private: bool,
    proto: Protocol,
    pub entries: HashMap<String, Entry>,
    pub refused: BTreeMap<String, u64>,
}

impl PeerBook {
    pub fn new(
        own_key: &str,
        max_records: usize,
        per_subnet: usize,
        bucket_size: usize,
        allow_private: bool,
        proto: Protocol,
    ) -> PeerBook {
        PeerBook {
            own: own_key.to_string(),
            own_id: dht_id(own_key),
            max_records,
            per_subnet,
            bucket_size,
            allow_private,
            proto,
            entries: HashMap::new(),
            refused: BTreeMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bucket(&self, key: &str) -> u32 {
        64 - (self.own_id ^ dht_id(key)).leading_zeros()
    }

    pub fn subnet_of(body: &Map<String, Value>) -> String {
        let first = match addrs(body).into_iter().next() {
            Some(a) => a,
            None => format!(
                "relay@{}",
                parse_target(relays(body).first().map_or("", String::as_str)).1
            ),
        };
        subnet(host_of(&first))
    }

    pub fn prune(&mut self, now: f64) {
        self.entries.retain(|_, e| expires_of(&e.body) > now);
    }

    fn refuse(&mut self, why: &str) -> bool {
        *self.refused.entry(why.into()).or_default() += 1;
        false
    }

    /// Add or renew a record: Err if it is bad, Ok(false) if a cap refuses it.
    pub fn add(&mut self, rec: &Value, verified: bool, now: f64) -> Result<bool, String> {
        let body = check_peer_record(rec, self.allow_private, now, &self.proto)?;
        let key = key_of(&body);
        if key == self.own {
            return Ok(false);
        }
        if let Some(old) = self.entries.get(&key) {
            let same_place = old.body.get("addrs") == body.get("addrs")
                && old.body.get("relays") == body.get("relays");
            if expires_of(&body) <= expires_of(&old.body) {
                if verified && same_place {
                    // dialled where the entry says: verified, renewed or not
                    self.entries.get_mut(&key).unwrap().verified = true;
                }
                return Ok(false);
            }
            if !same_place {
                // a move must fit the subnet cap of where it moves to
                let sn = Self::subnet_of(&body);
                let n = self
                    .entries
                    .iter()
                    .filter(|(k, e)| **k != key && Self::subnet_of(&e.body) == sn)
                    .count();
                if n >= self.per_subnet {
                    return Ok(self.refuse("subnet"));
                }
            }
            let e = self.entries.get_mut(&key).unwrap();
            e.verified = (e.verified && same_place) || verified;
            e.rec = rec.clone();
            e.body = body;
            return Ok(true);
        }
        self.prune(now);
        if self.entries.len() >= self.max_records {
            return Ok(self.refuse("full"));
        }
        let sn = Self::subnet_of(&body);
        if self
            .entries
            .values()
            .filter(|e| Self::subnet_of(&e.body) == sn)
            .count()
            >= self.per_subnet
        {
            return Ok(self.refuse("subnet"));
        }
        let b = self.bucket(&key);
        if self.entries.keys().filter(|k| self.bucket(k) == b).count() >= self.bucket_size {
            return Ok(self.refuse("bucket"));
        }
        self.entries.insert(
            key,
            Entry {
                rec: rec.clone(),
                body,
                verified,
                added: now_s(),
            },
        );
        Ok(true)
    }

    pub fn drop_key(&mut self, key: &str) {
        self.entries.remove(key);
    }

    pub fn closest(&self, target: u64, n: usize, verified_only: bool) -> Vec<Entry> {
        let now = now_s();
        let mut live: Vec<&Entry> = self
            .entries
            .values()
            .filter(|e| expires_of(&e.body) > now && (e.verified || !verified_only))
            .collect();
        live.sort_by_key(|e| dht_id(&key_of(&e.body)) ^ target);
        live.into_iter().take(n).cloned().collect()
    }

    pub fn sample(&self, n: usize) -> Vec<Value> {
        let now = now_s();
        let live: Vec<&Value> = self
            .entries
            .values()
            .filter(|e| e.verified && expires_of(&e.body) > now)
            .map(|e| &e.rec)
            .collect();
        live.choose_multiple(&mut rand::thread_rng(), n.min(live.len()))
            .map(|v| (*v).clone())
            .collect()
    }

    pub fn verified(&self) -> usize {
        self.entries.values().filter(|e| e.verified).count()
    }
}

/// A provider record as stored: (record, expires, verified, subnet).
type Stored = (Value, f64, bool, String);

/// Provider records this node keeps for items it is close to: per item, per key, per subnet
/// within an item, and in all. A record is `verified` when its key has a verified peer-book entry
/// at the same addresses. When a cap is reached a verified record evicts an unverified one, so
/// free keys cannot fill an item's slots ahead of a real host; unverified records never evict.
pub struct ProviderStore {
    pub per_item: usize,
    pub per_key: usize,
    pub max_entries: usize,
    pub per_subnet: usize,
    /// item -> key -> (record, expires, verified, subnet)
    items: HashMap<String, HashMap<String, Stored>>,
    by_key: HashMap<String, usize>,
    pub count: usize,
}

impl Default for ProviderStore {
    fn default() -> ProviderStore {
        ProviderStore::new(16, 4096, 20_000, PROVIDERS_PER_SUBNET)
    }
}

impl ProviderStore {
    pub fn new(per_item: usize, per_key: usize, max_entries: usize, per_subnet: usize) -> Self {
        ProviderStore {
            per_item,
            per_key,
            max_entries,
            per_subnet,
            items: HashMap::new(),
            by_key: HashMap::new(),
            count: 0,
        }
    }

    pub fn prune(&mut self, now: f64) {
        let mut gone = Vec::new();
        for (item, held) in self.items.iter_mut() {
            held.retain(|k, v| {
                let keep = v.1 > now;
                if !keep {
                    gone.push(k.clone());
                }
                keep
            });
            let _ = item;
        }
        for k in gone {
            self.dec(&k);
        }
        self.items.retain(|_, h| !h.is_empty());
    }

    fn dec(&mut self, key: &str) {
        if let Some(n) = self.by_key.get_mut(key) {
            *n -= 1;
            if *n == 0 {
                self.by_key.remove(key);
            }
        }
        self.count -= 1;
    }

    fn remove(&mut self, item: &str, key: &str) {
        if let Some(h) = self.items.get_mut(item) {
            if h.remove(key).is_some() {
                if h.is_empty() {
                    self.items.remove(item);
                }
                self.dec(key);
            }
        }
    }

    /// Drop the unverified record closest to expiry, in `item` (or anywhere if None).
    fn evict_unverified(&mut self, item: Option<&str>) -> bool {
        let mut best: Option<(f64, String, String)> = None;
        for (i, h) in &self.items {
            if item.is_some_and(|it| it != i) {
                continue;
            }
            for (k, v) in h {
                if !v.2 && best.as_ref().map_or(true, |b| v.1 < b.0) {
                    best = Some((v.1, i.clone(), k.clone()));
                }
            }
        }
        match best {
            Some((_, i, k)) => {
                self.remove(&i, &k);
                true
            }
            None => false,
        }
    }

    pub fn put(&mut self, rec: &Value, body: &Map<String, Value>, verified: bool) -> bool {
        self.insert(rec, body, verified, true)
    }

    /// This node's own record for an item it hosts. The subnet and per-item caps guard against
    /// other keys crowding out real hosts; they must not drop the node's own record, or a node
    /// on a shared subnet (a LAN, a lab, loopback) could not answer for what it hosts itself.
    pub fn put_own(&mut self, rec: &Value, body: &Map<String, Value>) -> bool {
        self.insert(rec, body, true, false)
    }

    fn insert(
        &mut self,
        rec: &Value,
        body: &Map<String, Value>,
        verified: bool,
        capped: bool,
    ) -> bool {
        let item = pystr(body.get("item"));
        let key = key_of(body);
        let exp = expires_of(body);
        let a = addrs(body);
        let sn = match a.first() {
            Some(x) => subnet(host_of(x)),
            None => format!(
                "relay@{}",
                relays(body).first().cloned().unwrap_or_else(|| "?".into())
            ),
        };
        if let Some(held) = self.items.get_mut(&item) {
            if let Some(v) = held.get_mut(&key) {
                if exp > v.1 {
                    *v = (rec.clone(), exp, verified, sn);
                }
                return true;
            }
        }
        let held_n = self.items.get(&item).map_or(0, HashMap::len);
        let same_subnet = self
            .items
            .get(&item)
            .map_or(0, |h| h.values().filter(|v| v.3 == sn).count());
        if (capped && same_subnet >= self.per_subnet)
            || self.by_key.get(&key).copied().unwrap_or(0) >= self.per_key
        {
            return false;
        }
        if capped && held_n >= self.per_item && !(verified && self.evict_unverified(Some(&item))) {
            return false;
        }
        if self.count >= self.max_entries && !(verified && self.evict_unverified(None)) {
            return false;
        }
        self.items
            .entry(item)
            .or_default()
            .insert(key.clone(), (rec.clone(), exp, verified, sn));
        *self.by_key.entry(key).or_default() += 1;
        self.count += 1;
        true
    }

    /// Live records for `item`, verified ones first.
    pub fn get(&self, item: &str) -> Vec<Value> {
        let now = now_s();
        let mut live: Vec<&(Value, f64, bool, String)> = self
            .items
            .get(item)
            .map(|h| h.values().filter(|v| v.1 > now).collect())
            .unwrap_or_default();
        live.sort_by_key(|v| !v.2);
        live.into_iter().map(|v| v.0.clone()).collect()
    }
}

// -- the public pool on one node ----------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Settings {
    pub seeds: Vec<String>,
    pub seed_node: bool,
    pub relays: Vec<String>,
    pub allow_private: bool,
    pub interval_s: f64,
    pub provide_every_s: f64,
    pub rpc_timeout_s: f64,
    pub limits: (f64, f64, f64, f64),
    pub node_limits: (f64, f64, f64, f64),
    pub per_subnet: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            seeds: Vec::new(),
            seed_node: false,
            relays: Vec::new(),
            allow_private: false,
            interval_s: RECORD_TTL_S / 3.0,
            provide_every_s: PROVIDER_TTL_S / 3.0,
            rpc_timeout_s: 3.0,
            limits: LIMITS,
            node_limits: NODE_LIMITS,
            per_subnet: PER_SUBNET,
        }
    }
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

impl Settings {
    /// The node's `public` settings (op `membership`).
    pub fn from_json(v: &Map<String, Value>) -> Settings {
        let mut s = Settings {
            seeds: strings(v.get("seeds")),
            seed_node: v.get("seed_node") == Some(&json!(true)),
            relays: strings(v.get("relays")),
            allow_private: v.get("allow_private") == Some(&json!(true)),
            ..Settings::default()
        };
        if let Some(i) = v
            .get("interval_s")
            .and_then(Value::as_f64)
            .filter(|i| *i > 0.0)
        {
            s.interval_s = i;
        }
        s
    }
}

struct Limits {
    requests: SourceBuckets,
    records: SourceBuckets,
    node_requests: TokenBucket,
    node_records: TokenBucket,
}

#[derive(Default)]
struct Provided {
    at: f64,
    items: Vec<String>,
    /// verified peers when the records were last stored
    peers: usize,
    /// a dht_provide call failed (a busy or slow peer): store again next round
    failed: bool,
}

pub struct PublicNet {
    ident: Arc<Identity>,
    proto: Protocol,
    settings: Mutex<Settings>,
    /// this node's record fields (ShardNode._describe)
    describe: Mutex<Map<String, Value>>,
    items: Mutex<Vec<String>>,
    /// items this process adds itself (seeding's `seed:<manifest hash>`)
    extra_items: Mutex<Vec<String>>,
    pub book: Mutex<PeerBook>,
    pub providers: Mutex<ProviderStore>,
    channels: Mutex<VecDeque<(String, String, Channel)>>,
    limits: Mutex<Limits>,
    cert_slots: Arc<Semaphore>,
    own: Mutex<Option<(f64, Value)>>,
    provided: Mutex<Provided>,
    stats: Mutex<BTreeMap<String, u64>>,
    dialer: Arc<RelayDialer>,
    task: Mutex<Option<JoinHandle<()>>>,
}

type Res<T> = Result<T, String>;

impl PublicNet {
    pub fn new(
        ident: Arc<Identity>,
        proto: Protocol,
        settings: Settings,
        describe: Map<String, Value>,
        items: Vec<String>,
        dialer: Arc<RelayDialer>,
    ) -> Arc<PublicNet> {
        let max = if settings.seed_node {
            SEED_MAX_RECORDS
        } else {
            MAX_RECORDS
        };
        let book = PeerBook::new(
            &ident.key,
            max,
            settings.per_subnet,
            BUCKET_SIZE,
            settings.allow_private,
            proto.clone(),
        );
        let (rq, rb, cq, cb) = settings.limits;
        let (nq, nb, nrq, nrb) = settings.node_limits;
        Arc::new(PublicNet {
            ident,
            proto,
            book: Mutex::new(book),
            providers: Mutex::new(ProviderStore::default()),
            channels: Mutex::new(VecDeque::new()),
            limits: Mutex::new(Limits {
                requests: SourceBuckets::new(rq, rb, 4096),
                records: SourceBuckets::new(cq, cb, 4096),
                node_requests: TokenBucket::new(nq, nb),
                node_records: TokenBucket::new(nrq, nrb),
            }),
            cert_slots: Arc::new(Semaphore::new(CERT_SLOTS)),
            own: Mutex::new(None),
            provided: Mutex::new(Provided::default()),
            stats: Mutex::new(BTreeMap::new()),
            settings: Mutex::new(settings),
            describe: Mutex::new(describe),
            items: Mutex::new(items),
            extra_items: Mutex::new(Vec::new()),
            dialer,
            task: Mutex::new(None),
        })
    }

    fn stat(&self, k: &str) {
        *self.stats.lock().unwrap().entry(k.into()).or_default() += 1;
    }

    fn allow_private(&self) -> bool {
        self.settings.lock().unwrap().allow_private
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs_f64(self.settings.lock().unwrap().rpc_timeout_s)
    }

    /// The node's record fields and the items it hosts changed.
    pub fn update(&self, describe: Map<String, Value>, items: Vec<String>) {
        let mut d = self.describe.lock().unwrap();
        if *d != describe {
            *d = describe;
            *self.own.lock().unwrap() = None;
        }
        *self.items.lock().unwrap() = items;
    }

    /// The items this process provides besides the node's (seeding).
    pub fn set_extra_items(&self, items: Vec<String>) {
        *self.extra_items.lock().unwrap() = items;
    }

    pub fn set_settings(&self, s: Settings) {
        *self.settings.lock().unwrap() = s;
    }

    // -- own records ------------------------------------------------------------------------

    /// What this node's public record says: its global addresses only, its relays, capacity,
    /// models, zone, and its Mybrahma certificate when the record still fits with it.
    pub fn fields(&self) -> Map<String, Value> {
        let d = self.describe.lock().unwrap().clone();
        let s = self.settings.lock().unwrap().clone();
        let mut ok = Vec::new();
        for a in list(&d, "addrs").cloned().unwrap_or_default() {
            match check_addr(&a, s.allow_private) {
                Ok(a) => ok.push(json!(a)),
                Err(_) => {
                    let first = !self.stats.lock().unwrap().contains_key("own_addr_refused");
                    if first {
                        log::warn!(
                            "public: {a} is not a global IP:port, so it is left out of this node's \
                             record (set --public-host to a public IP, or use --relay-via)"
                        );
                    }
                    self.stat("own_addr_refused");
                }
            }
        }
        ok.truncate(MAX_ADDRS);
        let models: Vec<Value> = list(&d, "models")
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(16)
            .collect();
        let mut out = Map::new();
        out.insert("kind".into(), json!("peer"));
        out.insert("public".into(), json!(true));
        out.insert("node_id".into(), json!(ring_id(&self.ident.key)));
        out.insert("addrs".into(), Value::Array(ok));
        out.insert("relays".into(), json!(s.relays));
        out.insert(
            "capacity".into(),
            json!(pyfloat(d.get("capacity")).unwrap_or(1.0)),
        );
        out.insert("models".into(), Value::Array(models));
        out.insert("zone".into(), d.get("zone").cloned().unwrap_or(Value::Null));
        out.insert("seed".into(), json!(s.seed_node));
        for k in ["software", "protocol"] {
            if let Some(v) = d.get(k) {
                out.insert(k.into(), v.clone());
            }
        }
        if let Some(Value::String(c)) = d.get("mbcert") {
            if Value::Object(out.clone()).to_string().len() + c.len() + 600 <= MAX_RECORD_BYTES {
                out.insert("mbcert".into(), json!(c));
            }
        }
        out
    }

    pub fn record(&self) -> Value {
        let now = now_s();
        let mut own = self.own.lock().unwrap();
        if own
            .as_ref()
            .map_or(true, |(exp, _)| *exp < now + RECORD_TTL_S / 2.0)
        {
            let rec = federation::sign_record(&self.ident, &self.fields(), RECORD_TTL_S, now);
            let exp = pyfloat(rec["body"].get("expires")).unwrap_or(0.0);
            *own = Some((exp, rec));
        }
        own.as_ref().unwrap().1.clone()
    }

    pub fn provider_record(&self, item: &str) -> Value {
        let f = self.fields();
        let mut m = Map::new();
        m.insert("kind".into(), json!("provider"));
        m.insert("item".into(), json!(item));
        for k in [
            "node_id", "addrs", "relays", "capacity", "software", "protocol",
        ] {
            if let Some(v) = f.get(k) {
                m.insert(k.into(), v.clone());
            }
        }
        let first: Vec<Value> = list(&f, "models")
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(1)
            .collect();
        m.insert("models".into(), Value::Array(first));
        federation::sign_record(&self.ident, &m, PROVIDER_TTL_S, now_s())
    }

    // -- server side ------------------------------------------------------------------------

    /// One open op from a caller at `src`, after the per-source and node-wide request buckets.
    pub async fn handle(&self, op: &str, p: &Value, src: IpAddr) -> Res<Value> {
        if !OPEN_OPS.contains(&op) || !p.is_object() {
            return Err("not a public op".into());
        }
        let allowed = {
            let mut l = self.limits.lock().unwrap();
            l.requests.try_take(&rate_key(src)) && l.node_requests.try_take(1.0)
        };
        if !allowed {
            self.stat("rate_limited");
            return Err("rate limited".into());
        }
        match op {
            "pex_peers" => Ok(self.op_pex_peers(p, src).await),
            "dht_find" => self.op_dht_find(p),
            _ => self.op_dht_provide(p, src),
        }
    }

    /// Check and add peer records. `served`: they arrived in a request to this node, so they are
    /// charged to the caller's budget and the node-wide one; records in answers to this node's
    /// own calls (served=false) only to the answering peer's budget.
    fn take_records(&self, recs: &[Value], src: &str, limit: usize, served: bool) -> usize {
        let mut added = 0;
        for rec in recs.iter().take(limit) {
            let Some(key) = rec
                .get("body")
                .and_then(|b| b.get("key"))
                .and_then(Value::as_str)
            else {
                self.stat("bad_records");
                continue;
            };
            let known = self.book.lock().unwrap().entries.contains_key(key);
            let charged = {
                let mut l = self.limits.lock().unwrap();
                (known || l.records.try_take(src)) && (!served || l.node_records.try_take(1.0))
            };
            if !charged {
                self.stat("records_rate_limited");
                continue;
            }
            match self.book.lock().unwrap().add(rec, false, now_s()) {
                Ok(true) => added += 1,
                Ok(false) => {}
                Err(e) => {
                    self.stat("bad_records");
                    log::debug!("public: record from {src} refused: {e}");
                }
            }
        }
        added
    }

    async fn op_pex_peers(&self, p: &Value, src: IpAddr) -> Value {
        if let Some(rec) = p.get("record").filter(|r| !r.is_null()) {
            if self.take_records(std::slice::from_ref(rec), &rate_key(src), 1, true) > 0 {
                if let Some(body) = rec.get("body").and_then(Value::as_object) {
                    self.verify_announcer(body, src).await;
                }
            }
        }
        let seed = self.settings.lock().unwrap().seed_node;
        let cap = PEX_SAMPLE * if seed { 4 } else { 1 };
        let n = match p.get("n") {
            None => PEX_SAMPLE,
            v => pyfloat(v).map_or(PEX_SAMPLE, |n| n.max(0.0) as usize),
        }
        .min(cap);
        let mut records = vec![self.record()];
        records.extend(self.book.lock().unwrap().sample(n));
        json!({"records": records})
    }

    fn op_dht_find(&self, p: &Value) -> Res<Value> {
        let item = p.get("item").filter(|i| !i.is_null());
        let target = match item {
            Some(i) => match i.as_str() {
                Some(s) if s.chars().count() <= MAX_ITEM_LEN => item_id(s),
                _ => return Err("bad item".into()),
            },
            None => u64::from_str_radix(&pystr(p.get("target")), 16)
                .map_err(|_| "target must be hex".to_string())?,
        };
        let mut nodes = vec![self.record()];
        nodes.extend(
            self.book
                .lock()
                .unwrap()
                .closest(target, K, true)
                .into_iter()
                .map(|e| e.rec),
        );
        let mut out = json!({"nodes": nodes});
        if let Some(i) = item.and_then(Value::as_str) {
            let pr = self.providers.lock().unwrap();
            let mut got = pr.get(i);
            got.truncate(pr.per_item);
            out["providers"] = json!(got);
        }
        Ok(out)
    }

    /// Dial a caller's own record at once, but only at the address it called from (this dial
    /// cannot be aimed at a third party), and only if a certificate slot is free: an
    /// unauthenticated caller never queues dials. Otherwise the record waits for verify_some.
    async fn verify_announcer(&self, body: &Map<String, Value>, src: IpAddr) {
        let Some(first) = addrs(body).into_iter().next() else {
            return;
        };
        let same = host_of(&first).parse::<IpAddr>().is_ok_and(|h| h == src);
        if !same || self.cert_slots.available_permits() == 0 {
            return;
        }
        let key = key_of(body);
        let unverified = self
            .book
            .lock()
            .unwrap()
            .entries
            .get(&key)
            .is_some_and(|e| !e.verified);
        if unverified {
            self.verify(&key).await;
        }
    }

    /// Is this node among the K closest it knows of to `item`?
    pub fn responsible(&self, item: &str) -> bool {
        let t = item_id(item);
        let book = self.book.lock().unwrap();
        let mine = book.own_id ^ t;
        book.closest(t, K, false)
            .iter()
            .filter(|e| dht_id(&key_of(&e.body)) ^ t < mine)
            .count()
            < K
    }

    fn op_dht_provide(&self, p: &Value, src: IpAddr) -> Res<Value> {
        let recs = p
            .get("records")
            .and_then(Value::as_array)
            .ok_or("records must be a list")?;
        let rk = rate_key(src);
        let allow_private = self.allow_private();
        let mut stored = 0;
        for rec in recs.iter().take(PROVIDE_BATCH) {
            let charged = {
                // charged before the signature check
                let mut l = self.limits.lock().unwrap();
                l.records.try_take(&rk) && l.node_records.try_take(1.0)
            };
            if !charged {
                self.stat("providers_rate_limited");
                break;
            }
            let body = match check_provider_record(rec, allow_private, now_s(), &self.proto) {
                Ok(b) => b,
                Err(_) => {
                    self.stat("bad_providers");
                    continue;
                }
            };
            if self.responsible(&pystr(body.get("item"))) {
                let v = self.provider_verified(&body);
                stored += self.providers.lock().unwrap().put(rec, &body, v) as usize;
            }
        }
        Ok(json!({"stored": stored}))
    }

    /// The provider's key was dialled at these same addresses and answered (peer book).
    fn provider_verified(&self, body: &Map<String, Value>) -> bool {
        self.book
            .lock()
            .unwrap()
            .entries
            .get(&key_of(body))
            .is_some_and(|e| {
                e.verified
                    && e.body.get("addrs") == body.get("addrs")
                    && e.body.get("relays") == body.get("relays")
            })
    }

    // -- client side ------------------------------------------------------------------------

    async fn address(&self, body: &Map<String, Value>) -> Res<String> {
        if let Some(a) = addrs(body).into_iter().next() {
            return Ok(a);
        }
        if let Some(r) = relays(body).into_iter().next() {
            return self.dialer.forwarder(&r, &key_of(body)).await;
        }
        Err("record has no address".into())
    }

    /// A certificate fetch on one of CERT_SLOTS slots.
    async fn cert(&self, address: &str, key: Option<&str>) -> Res<CertificateDer<'static>> {
        let _slot = self
            .cert_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| e.to_string())?;
        let t = self.timeout();
        match key {
            Some(k) => crate::fedcert::pinned(address, k, t).await,
            None => crate::fedcert::fetch(address, t).await,
        }
    }

    /// A pinned channel to `key` at `address` (fetched and checked once, least recently used
    /// closed past MAX_CHANNELS).
    pub async fn stub(&self, address: &str, key: &str) -> Res<Channel> {
        {
            let mut ch = self.channels.lock().unwrap();
            if let Some(i) = ch.iter().position(|(a, k, _)| a == address && k == key) {
                let e = ch.remove(i).unwrap();
                let c = e.2.clone();
                ch.push_back(e);
                return Ok(c);
            }
        }
        let cert = self.cert(address, Some(key)).await?;
        let c = crate::client::pinned_channel(address, cert).map_err(|e| e.to_string())?;
        let mut ch = self.channels.lock().unwrap();
        ch.retain(|(a, _, _)| a != address);
        ch.push_back((address.to_string(), key.to_string(), c.clone()));
        while ch.len() > MAX_CHANNELS {
            ch.pop_front();
        }
        Ok(c)
    }

    pub async fn call(
        &self,
        body: &Map<String, Value>,
        op: &str,
        payload: &Value,
        timeout: Option<Duration>,
    ) -> Res<Value> {
        let timeout = timeout.unwrap_or_else(|| self.timeout());
        let go = async {
            let address = self.address(body).await?;
            let ch = self.stub(&address, &key_of(body)).await?;
            federation::control(ch, op, payload, None, timeout).await
        };
        tokio::time::timeout(timeout + Duration::from_secs(2), go)
            .await
            .map_err(|_| format!("{op}: timed out"))?
    }

    /// Ask every seed for peers. A seed given without a key is trusted on first use: the key its
    /// certificate is bound to is pinned from then on.
    pub async fn bootstrap(&self) -> usize {
        let seeds = self.settings.lock().unwrap().seeds.clone();
        let mut added = 0;
        for spec in seeds {
            let (key, address) = parse_target(&spec);
            let got = async {
                let key = match key {
                    Some(k) => k,
                    None => {
                        let cert = self.cert(&address, None).await?;
                        let k = crate::fedcert::bound_key(&cert)?;
                        let mut s = self.settings.lock().unwrap();
                        if let Some(x) = s.seeds.iter_mut().find(|x| **x == spec) {
                            *x = format!("{k}@{address}");
                        }
                        k
                    }
                };
                let ch = self.stub(&address, &key).await?;
                let r = federation::control(
                    ch,
                    "pex_peers",
                    &json!({"record": self.record(), "n": PEX_SAMPLE * 4}),
                    None,
                    self.timeout(),
                )
                .await?;
                Ok::<_, String>((key, r))
            };
            let (key, r) = match got.await {
                Ok(x) => x,
                Err(e) => {
                    self.stat("seed_failures");
                    log::info!("public: seed {address} failed: {e}");
                    continue;
                }
            };
            let recs = r
                .get("records")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for rec in recs.iter().take(PEX_IN * 4) {
                let b = rec.get("body").and_then(Value::as_object);
                // the seed's own record counts as verified only at the address just dialled
                let here = b.is_some_and(|b| {
                    key_of(b) == key && addrs(b).first().is_some_and(|a| *a == address)
                });
                match self.book.lock().unwrap().add(rec, here, now_s()) {
                    Ok(ok) => added += ok as usize,
                    Err(_) => self.stat("bad_records"),
                }
            }
        }
        self.stat("bootstraps");
        added
    }

    /// Dial a few unverified records: the key must answer at the address.
    pub async fn verify_some(&self, n: usize) -> usize {
        let todo: Vec<String> = self
            .book
            .lock()
            .unwrap()
            .entries
            .iter()
            .filter(|(_, e)| !e.verified)
            .map(|(k, _)| k.clone())
            .take(n)
            .collect();
        futures::future::join_all(todo.iter().map(|k| self.verify(k)))
            .await
            .into_iter()
            .sum()
    }

    async fn verify(&self, key: &str) -> usize {
        let Some(body) = self
            .book
            .lock()
            .unwrap()
            .entries
            .get(key)
            .map(|e| e.body.clone())
        else {
            return 0;
        };
        let go = async {
            let a = self.address(&body).await?;
            self.stub(&a, key).await
        };
        match tokio::time::timeout(self.timeout() + Duration::from_secs(2), go).await {
            Ok(Ok(_)) => {
                if let Some(e) = self.book.lock().unwrap().entries.get_mut(key) {
                    e.verified = true;
                }
                1
            }
            _ => {
                self.book.lock().unwrap().drop_key(key);
                self.stat("unreachable");
                0
            }
        }
    }

    pub async fn exchange(&self, fanout: usize) -> usize {
        let peers: Vec<Map<String, Value>> = {
            let book = self.book.lock().unwrap();
            let v: Vec<&Entry> = book.entries.values().filter(|e| e.verified).collect();
            v.choose_multiple(&mut rand::thread_rng(), fanout.min(v.len()))
                .map(|e| e.body.clone())
                .collect()
        };
        let mut added = 0;
        for b in peers {
            let payload = json!({"record": self.record(), "n": PEX_SAMPLE});
            match self.call(&b, "pex_peers", &payload, None).await {
                Ok(r) => {
                    let recs = r
                        .get("records")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    added += self.take_records(&recs, &key_of(&b), PEX_IN, false);
                }
                Err(_) => self.stat("pex_failures"),
            }
        }
        added
    }

    /// Iterative lookup: the k closest public nodes to `target`, and the providers of `item`.
    pub async fn lookup(
        &self,
        target: u64,
        item: Option<&str>,
        k: usize,
        alpha: usize,
        timeout: Duration,
    ) -> (Vec<Map<String, Value>>, Vec<Map<String, Value>>) {
        let deadline = Instant::now() + timeout;
        let mut seen: HashMap<String, Map<String, Value>> = self
            .book
            .lock()
            .unwrap()
            .closest(target, 2 * k, false)
            .into_iter()
            .map(|e| (key_of(&e.body), e.body))
            .collect();
        let (mut queried, mut failed) = (HashSet::new(), HashSet::new());
        let mut providers: HashMap<String, Map<String, Value>> = HashMap::new();
        let allow_private = self.allow_private();
        if let Some(i) = item {
            for rec in self.providers.lock().unwrap().get(i) {
                if let Some(b) = rec.get("body").and_then(Value::as_object) {
                    providers.insert(key_of(b), b.clone());
                }
            }
        }
        let dist = |b: &Map<String, Value>| dht_id(&key_of(b)) ^ target;
        let payload = match item {
            Some(i) => json!({"item": i}),
            None => json!({"target": format!("{target:016x}")}),
        };
        let per_item = self.providers.lock().unwrap().per_item;
        for _ in 0..32 {
            let mut live: Vec<&Map<String, Value>> = seen
                .values()
                .filter(|b| !failed.contains(&key_of(b)))
                .collect();
            live.sort_by_key(|b| dist(b));
            let todo: Vec<Map<String, Value>> = live
                .into_iter()
                .take(k)
                .filter(|b| !queried.contains(&key_of(b)))
                .take(alpha)
                .cloned()
                .collect();
            let left = deadline.saturating_duration_since(Instant::now());
            if todo.is_empty() || left.is_zero() {
                break;
            }
            let t = left.min(self.timeout());
            let res = futures::future::join_all(
                todo.iter()
                    .map(|b| self.call(b, "dht_find", &payload, Some(t))),
            )
            .await;
            for (b, r) in todo.iter().zip(res) {
                let bk = key_of(b);
                queried.insert(bk.clone());
                let r = match r {
                    Ok(r) if r.is_object() => r,
                    _ => {
                        failed.insert(bk);
                        continue;
                    }
                };
                let nodes = r
                    .get("nodes")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for rec in nodes.iter().take(2 * k + 1) {
                    let body = match check_peer_record(rec, allow_private, now_s(), &self.proto) {
                        Ok(b) => b,
                        Err(_) => {
                            self.stat("bad_records");
                            continue;
                        }
                    };
                    let key = key_of(&body);
                    if key != self.ident.key {
                        // verified only where it was dialled
                        let same = key == bk
                            && body.get("addrs") == b.get("addrs")
                            && body.get("relays") == b.get("relays");
                        seen.entry(key).or_insert(body);
                        let _ = self.book.lock().unwrap().add(rec, same, now_s());
                    }
                }
                let got = r
                    .get("providers")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for rec in got.iter().take(per_item) {
                    match check_provider_record(rec, allow_private, now_s(), &self.proto) {
                        Ok(body) => {
                            if item.is_some_and(|i| body.get("item") == Some(&json!(i))) {
                                providers.insert(key_of(&body), body);
                            }
                        }
                        Err(_) => self.stat("bad_providers"),
                    }
                }
            }
        }
        self.stat("lookups");
        let mut found: Vec<Map<String, Value>> = providers.into_values().collect();
        found.sort_by_key(|b| !self.provider_verified(b)); // dialled ones first
        let mut nodes: Vec<Map<String, Value>> = seen
            .into_values()
            .filter(|b| !failed.contains(&key_of(b)))
            .collect();
        nodes.sort_by_key(|b| dist(b));
        nodes.truncate(k);
        (nodes, found)
    }

    pub async fn find_providers(&self, item: &str) -> Vec<Map<String, Value>> {
        self.lookup(item_id(item), Some(item), K, ALPHA, Duration::from_secs(10))
            .await
            .1
    }

    /// Store a provider record for each item on the K nodes closest to it (this node included
    /// if it is one). Targets come from this node's book after a lookup of its own id, so in a
    /// pool larger than the book they are the closest it knows, not always the true K closest.
    pub async fn provide(&self, items: &[String]) -> usize {
        let items: Vec<&String> = items
            .iter()
            .filter(|i| !i.is_empty() && i.chars().count() <= MAX_ITEM_LEN)
            .take(4096)
            .collect();
        if items.is_empty() {
            return 0;
        }
        let own = self.book.lock().unwrap().own_id;
        self.lookup(own, None, K, ALPHA, Duration::from_secs(10))
            .await;
        let mut batches: HashMap<String, (Map<String, Value>, Vec<Value>)> = HashMap::new();
        let mut stored = 0;
        let mut failed = false;
        for i in items {
            let rec = self.provider_record(i);
            let t = item_id(i);
            let near = self.book.lock().unwrap().closest(t, K, true);
            let mut ranked: Vec<(u64, Option<Map<String, Value>>)> = near
                .into_iter()
                .map(|e| (dht_id(&key_of(&e.body)) ^ t, Some(e.body)))
                .collect();
            ranked.push((own ^ t, None));
            ranked.sort_by_key(|x| x.0);
            ranked.truncate(K);
            for (_, b) in ranked {
                match b {
                    None => {
                        let body = rec["body"].as_object().cloned().unwrap_or_default();
                        stored += self.providers.lock().unwrap().put_own(&rec, &body) as usize;
                    }
                    Some(b) => {
                        batches
                            .entry(key_of(&b))
                            .or_insert_with(|| (b.clone(), Vec::new()))
                            .1
                            .push(rec.clone());
                    }
                }
            }
        }
        for (_, (b, recs)) in batches {
            for chunk in recs.chunks(PROVIDE_BATCH) {
                match self
                    .call(&b, "dht_provide", &json!({"records": chunk}), None)
                    .await
                {
                    Ok(r) => {
                        stored += r.get("stored").and_then(Value::as_u64).unwrap_or(0) as usize
                    }
                    Err(_) => {
                        failed = true;
                        self.stat("provide_failures")
                    }
                }
            }
        }
        let mut p = self.provided.lock().unwrap();
        p.at = now_s();
        p.failed = failed;
        stored
    }

    pub async fn round(&self) {
        let now = now_s();
        self.book.lock().unwrap().prune(now);
        self.providers.lock().unwrap().prune(now);
        let has_seeds = !self.settings.lock().unwrap().seeds.is_empty();
        if has_seeds && self.book.lock().unwrap().verified() < K {
            self.bootstrap().await;
        }
        self.verify_some(VERIFY_PER_ROUND).await;
        self.exchange(PEX_FANOUT).await;
        let mut items = self.items.lock().unwrap().clone();
        items.extend(self.extra_items.lock().unwrap().iter().cloned());
        let peers = self.book.lock().unwrap().verified();
        let every = self.settings.lock().unwrap().provide_every_s;
        let due = {
            let p = self.provided.lock().unwrap();
            // announced before this node knew K verified peers, the records reached only the
            // peers it knew (at first only itself): store them again as it learns more, and
            // again next round if a peer did not take them
            let grown = peers > p.peers && p.peers < K;
            now_s() - p.at >= every || items != p.items || grown || p.failed
        };
        if due {
            self.provide(&items).await;
            let mut p = self.provided.lock().unwrap();
            p.items = items;
            p.peers = peers;
        }
    }

    pub fn start(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        let t = tokio::spawn(async move {
            loop {
                let Some(p) = me.upgrade() else { return };
                p.round().await;
                let wait = p.settings.lock().unwrap().interval_s;
                drop(p);
                tokio::time::sleep(Duration::from_secs_f64(wait)).await;
            }
        });
        *self.task.lock().unwrap() = Some(t);
    }

    pub fn stop(&self) {
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
    }

    pub fn summary(&self) -> Value {
        let book = self.book.lock().unwrap();
        let s = self.settings.lock().unwrap();
        let mut out = json!({"key": self.ident.key, "records": book.len(), "verified": book.verified(),
            "provider_entries": self.providers.lock().unwrap().count, "seeds": s.seeds.len(),
            "seed_node": s.seed_node, "relays": s.relays, "refused": book.refused});
        for (k, v) in self.stats.lock().unwrap().iter() {
            out[k] = json!(v);
        }
        out
    }

    /// The owner's view of the pool (Control `public_peers`): counts and up to 200 entries.
    pub fn peers(&self) -> Value {
        let mut out = self.summary();
        let book = self.book.lock().unwrap();
        let peers: Vec<Value> = book
            .entries
            .values()
            .take(200)
            .map(|e| {
                let mut row = json!({"key": key_of(&e.body), "verified": e.verified});
                // what the Network page draws of a record (brahma/netmap)
                for k in ["addrs", "node_id", "geo", "software", "mbcert"] {
                    row[k] = json!(e.body.get(k));
                }
                row
            })
            .collect();
        out["peers"] = json!(peers);
        out
    }
}

impl Drop for PublicNet {
    fn drop(&mut self) {
        self.stop();
    }
}
