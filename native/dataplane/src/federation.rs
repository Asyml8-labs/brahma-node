// SPDX-License-Identifier: AGPL-3.0-only
//! Federation: signed peer records, allowlisted internet peers and the hello handshake (ported
//! from brahma/federation.py; the bytes on the wire are the ones it sent).
//!
//! LAN nodes find each other through signed beacons (discovery.rs). A peer outside the LAN joins
//! membership through a direct handshake over Control on the federation port (TLS pinned to the
//! peer's key, fedcert.rs):
//!
//! ```text
//! A -> B  peer_challenge                         B returns a fresh nonce nb
//! A -> B  peer_hello {record_A, sig_A(nb), na}   B checks record_A (signature, expiry),
//!                                                that key_A is allowlisted, and sig_A
//! B -> A  {record_B, sig_B(na), session}         A checks record_B carries the key it
//!                                                allowlisted for that address, and sig_B
//! ```
//!
//! A peer enters membership only once this node holds a session to it as well, so when B has no
//! live session to A (never met, or A restarted and forgot it) B says hello back before admitting
//! A: every member is reachable both ways. Admission lasts until the record expires, and the
//! hellos repeat every ttl/3. Each side also passes its membership view, so a member across the
//! internet follows the leader's view the way LAN members follow it from beacons. The session
//! token from the hello gates every other RPC on the federation port (server.rs, expertd.rs).
//!
//! This node, not the peer, bounds every lease: a record may not last longer than this node's
//! ttl (plus clock slack), a session and an admission last at most ttl from now, and a key that
//! leaves the allowlist loses its sessions at once and its membership within ttl/3. A peer's node
//! id must be the one its key derives (blake2b::ring_id) or the one the allowlist binds.
//! Challenges are stateless (an HMAC over the issue time), so the open port keeps no state for
//! callers that never complete a hello.
//!
//! Mybrahma admission (the public-pool decision and the certificate table, mybrahma::admit) runs
//! here first. What stays with the Python node: the rest of its admission policy (probation by
//! reputation, the capacity bound for untrusted peers, coordinator claims), asked over the bridge
//! for each verified peer (`front_admit`, membership.rs), and the allowlist itself (config.json,
//! pushed with op `membership`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use hmac::{Hmac, Mac};
use rustls_pki_types::CertificateDer;
use serde_json::{json, Map, Value};
use sha2::Sha256;
use tokio::task::JoinHandle;
use tonic::transport::Channel;

use crate::blake2b;
use crate::canon::{canon, truthy};
use crate::client::{DataPlane, Trust};
use crate::discovery::{self, now_s};
use crate::lanmesh::{self, Identity};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::relay::{RelayDialer, SourceBuckets, TokenBucket};
use crate::server::{token_hash, Session};

pub const RECORD_TTL_S: f64 = 120.0;
pub const CHALLENGE_TTL_S: f64 = 30.0;
/// a peer's clock may run this far ahead of ours
pub const CLOCK_SLACK_S: f64 = 30.0;
/// a peer that did not answer is tried again this soon
pub const RETRY_S: f64 = 5.0;
/// Control ops the federation port takes without a session
pub const OPEN_OPS: [&str; 2] = ["peer_challenge", "peer_hello"];
/// a peer_challenge / peer_hello body (a record is ~2 KB), refused unread when larger
pub const HANDSHAKE_MAX_BYTES: usize = 64 * 1024;
pub const RECORD_FIELDS: [&str; 5] = ["key", "addrs", "capacity", "models", "expires"];
pub const RECORD_CONTEXT: &[u8] = b"brahma-peer-record-v1|";
pub const HELLO_CONTEXT: &[u8] = b"brahma-hello-v1|";
/// the ring builds round(128 * capacity) slots per node: bound what a peer may claim
pub const MAX_CAPACITY: f64 = 1000.0;
pub const MAX_EXPERTS_CLAIM: i64 = 1 << 20;
/// the board id of peers met over the internet (config.INTERNET_BOARD)
pub const INTERNET_BOARD: i64 = 99;
pub const TIERS: [&str; 5] = ["super", "threadripper", "high", "mid", "low"];
const CALL_TIMEOUT: Duration = Duration::from_secs(10);
const CERT_TIMEOUT: Duration = Duration::from_secs(5);
const REFUSALS: usize = 8;

/// This node's protocol, which records are checked against (from the node's version.describe()).
#[derive(Clone, Debug)]
pub struct Protocol {
    pub major: u32,
    pub mine: String,
}

impl Protocol {
    pub fn of(v: Option<&Value>) -> Option<Protocol> {
        let (major, minor) = discovery::parse_protocol(v)?;
        Some(Protocol {
            major,
            mine: format!("{major}.{minor}"),
        })
    }
}

// -- values as Python read them -----------------------------------------------------------------

/// Python's `float(v)` of a JSON value: a number, a bool, or a numeric string.
pub fn pyfloat(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Python's `str(v)` of a JSON value (a missing one is "None").
pub fn pystr(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => (if *b { "True" } else { "False" }).into(),
        Some(x) => x.to_string(),
    }
}

/// A JSON integer that is not a bool.
fn plain_int(v: &Value) -> Option<i64> {
    v.as_i64()
}

fn round_to(x: f64, places: i32) -> f64 {
    let p = 10f64.powi(places);
    (x * p).round() / p
}

// -- signed peer records ------------------------------------------------------------------------

/// A record this node signs: its fields, its key, and an expiry `ttl_s` from `now`. The version
/// fields (software, protocol) come with `fields`, as the node described itself.
pub fn sign_record(ident: &Identity, fields: &Map<String, Value>, ttl_s: f64, now: f64) -> Value {
    let mut body = fields.clone();
    body.insert("key".into(), json!(ident.key));
    body.insert("expires".into(), json!(round_to(now + ttl_s, 3)));
    let mut msg = RECORD_CONTEXT.to_vec();
    let body = Value::Object(body);
    msg.extend(canon(&body));
    json!({"body": body, "sig": ident.sign(&msg)})
}

/// The record's body if it is signed by its own key, not expired and not signed to outlive
/// `max_ttl_s` (plus clock slack), else why not. "record refused: " marks a protocol refusal.
pub fn verify_record(
    rec: &Value,
    now: f64,
    max_ttl_s: f64,
    proto: &Protocol,
) -> Result<Map<String, Value>, String> {
    let (Some(body), Some(sig)) = (
        rec.get("body").and_then(Value::as_object),
        rec.get("sig").filter(|s| truthy(Some(s))),
    ) else {
        return Err("unsigned record".into());
    };
    let missing: Vec<&str> = RECORD_FIELDS
        .iter()
        .copied()
        .filter(|k| !body.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        return Err(format!("record lacks {}", missing.join(", ")));
    }
    let key = pystr(body.get("key"));
    if !lanmesh::valid_key(&key) {
        return Err("record key is not an Ed25519 public key".into());
    }
    let mut msg = RECORD_CONTEXT.to_vec();
    msg.extend(canon(&Value::Object(body.clone())));
    if !lanmesh::verify(&key, &pystr(Some(sig)), &msg) {
        return Err("record signature does not verify".into());
    }
    if let Err(why) = discovery::check(body.get("protocol"), proto.major, &proto.mine) {
        return Err(format!("record refused: {why}"));
    }
    check_claims(body)?;
    let expires = pyfloat(body.get("expires")).ok_or("record expiry is not a time")?;
    if expires <= now {
        return Err("record expired".into());
    }
    if expires > now + max_ttl_s + CLOCK_SLACK_S {
        return Err("record lasts longer than a lease may".into());
    }
    Ok(body.clone())
}

/// A peer's self-reported sizes, bounded before they reach the ring or placement: a finite
/// capacity in (0, MAX_CAPACITY] and a sane integer max_experts and node_id.
pub fn check_claims(body: &Map<String, Value>) -> Result<(), String> {
    let cap = match body.get("capacity") {
        None => Some(1.0),
        v => pyfloat(v),
    };
    match cap {
        Some(c) if c.is_finite() && c > 0.0 && c <= MAX_CAPACITY => {}
        _ => return Err("bad capacity".into()),
    }
    match body.get("max_experts") {
        None | Some(Value::Null) => {}
        Some(v) => match plain_int(v) {
            Some(n) if (0..=MAX_EXPERTS_CLAIM).contains(&n) => {}
            _ => return Err("bad max_experts".into()),
        },
    }
    match body.get("node_id") {
        None | Some(Value::Null) => {}
        Some(v) => match plain_int(v) {
            Some(n) if (0..1 << 31).contains(&n) => {}
            _ => return Err("bad node_id".into()),
        },
    }
    Ok(())
}

/// What a hello signature covers: the challenge and both keys, so it can't be replayed elsewhere.
pub fn transcript(nonce: &str, signer: &str, peer: &str) -> Vec<u8> {
    let mut out = HELLO_CONTEXT.to_vec();
    out.extend_from_slice(format!("{nonce}|{signer}|{peer}").as_bytes());
    out
}

/// A zone label as placement takes it: 1-64 of `[A-Za-z0-9._:/-]`.
pub fn zone_ok(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._:/-".contains(&c))
}

/// A membership entry for a verified peer: far board, its own zone, the measured round trip,
/// admitted until `expires` (this node's lease, not the peer's word). The peer's calibration
/// (`net_claim`) and Mybrahma certificate are its word too; the node bounds and checks them.
pub fn member_info(
    body: &Map<String, Value>,
    address: &str,
    rtt_ms: f64,
    expires: f64,
) -> Map<String, Value> {
    let (host, port) = address.rsplit_once(':').unwrap_or((address, "0"));
    let key = pystr(body.get("key"));
    let tier = body
        .get("tier")
        .and_then(Value::as_str)
        .filter(|t| TIERS.contains(t))
        .unwrap_or("mid");
    let zone = match body.get("zone").and_then(Value::as_str) {
        Some(z) if zone_ok(z) => z.to_string(),
        _ => {
            let id = blake2b::key_id(&key).unwrap_or_default();
            format!("net-{}", id.get(..8).unwrap_or("unknown"))
        }
    };
    let protocol = discovery::parse_protocol(body.get("protocol"))
        .map_or(Value::Null, |(a, b)| json!(format!("{a}.{b}")));
    let reach = match body.get("reach") {
        Some(Value::Array(a)) => Value::Array(a.clone()),
        _ => json!([]),
    };
    let mbcert = match body.get("mbcert") {
        Some(Value::String(c)) if c.len() <= 2048 => json!(c),
        _ => Value::Null,
    };
    let mut m = Map::new();
    m.insert(
        "node_id".into(),
        json!(discovery::node_id(body.get("node_id")).unwrap_or(0)),
    );
    m.insert("host".into(), json!(host));
    m.insert("port".into(), json!(port.parse::<u16>().unwrap_or(0)));
    m.insert("board".into(), json!(INTERNET_BOARD));
    m.insert("tier".into(), json!(tier));
    m.insert(
        "capacity".into(),
        json!(pyfloat(body.get("capacity")).unwrap_or(1.0)),
    );
    m.insert("coordinator".into(), json!(truthy(body.get("coordinator"))));
    m.insert(
        "max_experts".into(),
        body.get("max_experts").cloned().unwrap_or(Value::Null),
    );
    m.insert("key".into(), json!(key));
    m.insert("zone".into(), json!(zone));
    m.insert("rtt_ms".into(), json!(round_to(rtt_ms, 2)));
    m.insert(
        "models".into(),
        body.get("models").cloned().unwrap_or(json!([])),
    );
    m.insert("reach".into(), reach);
    m.insert(
        "model_id".into(),
        discovery::clean_model_id(body.get("model_id")),
    );
    m.insert(
        "software".into(),
        discovery::clean_software(body.get("software")),
    );
    m.insert("protocol".into(), protocol);
    m.insert(
        "release".into(),
        body.get("release").cloned().unwrap_or(Value::Null),
    );
    m.insert("expires".into(), json!(expires));
    m.insert("public".into(), json!(truthy(body.get("public"))));
    m.insert(
        "net_claim".into(),
        body.get("net")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or(Value::Null),
    );
    m.insert("mbcert".into(), mbcert);
    m
}

// -- Control over a pinned channel --------------------------------------------------------------

/// One Control call; its JSON answer, or why it failed.
pub async fn control(
    ch: Channel,
    op: &str,
    payload: &Value,
    session: Option<&str>,
    timeout: Duration,
) -> Result<Value, String> {
    let mut req = tonic::Request::new(pb::ControlRequest {
        op: op.into(),
        json: payload.to_string(),
    });
    if let Some(s) = session.and_then(|s| s.parse().ok()) {
        req.metadata_mut().insert(crate::server::SESSION_HEADER, s);
    }
    let r = tokio::time::timeout(timeout, ClusterMeshServiceClient::new(ch).control(req))
        .await
        .map_err(|_| format!("{op}: timed out"))?
        .map_err(|e| format!("{op}: {}", e.message()))?
        .into_inner();
    if !r.ok {
        return Err(format!("{op} failed: {}", r.error));
    }
    if r.json.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&r.json).map_err(|e| format!("{op}: {e}"))
}

// -- the handshake ------------------------------------------------------------------------------

/// What the node decides and keeps (membership.rs implements it over the bridge and discovery).
pub trait Hooks: Send + Sync {
    /// The node's admission policy for a verified peer: the entry to admit, or why not.
    fn admit(
        &self,
        info: Map<String, Value>,
    ) -> BoxFuture<'static, Result<Map<String, Value>, String>>;
    /// Put an admitted peer (and the view it handed over) into membership.
    fn join(&self, info: Map<String, Value>, view: Option<Value>);
    /// Drop a peer from membership (its key left the allowlist).
    fn forget(&self, node_id: i64);
    /// This node's membership view, passed in each hello.
    fn view(&self) -> Value;
    /// The live sessions this node issued, as the federation port checks them.
    fn sessions(&self, sessions: HashMap<[u8; 32], Session>);
    /// Sessions or admissions changed: the peers reached both ways, and the node's copy.
    fn changed(&self, reach: Vec<i64>, snapshot: Value);
}

/// What the node pushes: the allowlist and this node's record fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Policy {
    /// key -> address ("host:port", or "relay:KEY@host:port" through a relay)
    pub allowlist: BTreeMap<String, String>,
    /// older configs bind a node id to a key; otherwise the key derives it
    pub peer_ids: HashMap<String, i64>,
    /// keys the owner marked trusted
    pub trusted: HashSet<String>,
    /// keys the owner marked public (`brahma peer add --public`): the public pool's rules
    pub public_peers: HashSet<String>,
    /// this node's record fields (ShardNode._describe), versions included
    pub record: Map<String, Value>,
    pub ttl_s: f64,
}

fn str_map(v: Option<&Value>) -> BTreeMap<String, String> {
    v.and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, a)| Some((k.clone(), a.as_str()?.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

impl Policy {
    pub fn from_json(v: &Map<String, Value>) -> Result<Policy, String> {
        let record = v
            .get("record")
            .and_then(Value::as_object)
            .cloned()
            .ok_or("federation.record missing")?;
        let peer_ids = v
            .get("peer_ids")
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .filter_map(|(k, n)| Some((k.clone(), discovery::node_id(Some(n))?)))
                    .collect()
            })
            .unwrap_or_default();
        let keys = |k: &str| -> HashSet<String> {
            v.get(k)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(Policy {
            allowlist: str_map(v.get("allowlist")),
            peer_ids,
            trusted: keys("trusted"),
            public_peers: keys("public_peers"),
            record,
            ttl_s: v
                .get("ttl_s")
                .and_then(Value::as_f64)
                .filter(|t| *t > 0.0)
                .unwrap_or(RECORD_TTL_S),
        })
    }

    /// The node id `key` may use: bound in the allowlist (older configs), else derived from it.
    pub fn node_id_of(&self, key: &str) -> Option<i64> {
        self.peer_ids
            .get(key)
            .copied()
            .or_else(|| blake2b::ring_id(key))
    }
}

struct Out {
    key: String,
    cert: CertificateDer<'static>,
    session: Option<String>,
}

#[derive(Default)]
struct St {
    /// nonce -> issued at, for answered challenges
    spent: HashMap<String, f64>,
    /// sha256(token) -> (peer key, expires): sessions this node issued
    sessions: HashMap<[u8; 32], (String, f64)>,
    /// peer key -> address this node holds a session to
    met: HashMap<String, String>,
    /// peer key -> boot of its process we hold a session to
    boots: HashMap<String, Value>,
    /// address -> its pinned certificate and the session the peer issued us
    out: HashMap<String, Out>,
    /// node id -> admitted entry (until its `expires`)
    admitted: BTreeMap<i64, Map<String, Value>>,
    /// allowlist entries with a hello back in flight
    calling_back: HashSet<String>,
    rejected: u64,
    refusals: VecDeque<Value>,
    /// handshake rate limits
    by_source: Option<SourceBuckets>,
    by_session: Option<SourceBuckets>,
    node_bucket: Option<TokenBucket>,
}

pub struct Federation {
    ident: Arc<Identity>,
    proto: Protocol,
    /// signs challenges, so they need no state
    secret: [u8; 32],
    /// tells peers this process restarted
    boot: String,
    hooks: Arc<dyn Hooks>,
    client: DataPlane,
    dialer: Arc<RelayDialer>,
    policy: Mutex<Policy>,
    st: Mutex<St>,
    wake: tokio::sync::Notify,
    task: Mutex<Option<JoinHandle<()>>>,
}

fn hmac32(secret: &[u8], text: &str) -> String {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(secret).expect("HMAC takes any key");
    m.update(text.as_bytes());
    hex::encode(m.finalize().into_bytes())[..32].to_string()
}

impl Federation {
    pub fn new(
        ident: Arc<Identity>,
        proto: Protocol,
        policy: Policy,
        hooks: Arc<dyn Hooks>,
        dialer: Arc<RelayDialer>,
    ) -> Result<Arc<Federation>, String> {
        let client = DataPlane::new(None).map_err(|e| e.to_string())?;
        Ok(Arc::new(Federation {
            ident,
            proto,
            secret: rand::random(),
            boot: hex::encode(rand::random::<[u8; 8]>()),
            hooks,
            client,
            dialer,
            policy: Mutex::new(policy),
            st: Mutex::new(St {
                by_source: Some(SourceBuckets::new(5.0, 20.0, 4096)),
                by_session: Some(SourceBuckets::new(5.0, 20.0, 4096)),
                node_bucket: Some(TokenBucket::new(100.0, 200.0)),
                ..St::default()
            }),
            wake: tokio::sync::Notify::new(),
            task: Mutex::new(None),
        }))
    }

    pub fn key(&self) -> &str {
        &self.ident.key
    }

    pub fn ttl_s(&self) -> f64 {
        self.policy.lock().unwrap().ttl_s
    }

    pub fn set_ttl(&self, ttl_s: f64) {
        self.policy.lock().unwrap().ttl_s = ttl_s;
    }

    /// Keep every allowlisted peer admitted: hello now, then renew every ttl/3.
    pub fn start(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        let t = tokio::spawn(async move {
            loop {
                let Some(f) = me.upgrade() else { return };
                let wait = f.round().await;
                let woken = f.clone();
                drop(f);
                tokio::select! {
                    _ = tokio::time::sleep(wait) => {}
                    _ = woken.wake.notified() => {}
                }
            }
        });
        *self.task.lock().unwrap() = Some(t);
    }

    pub fn stop(&self) {
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
    }

    /// A new allowlist, trust or record from the node: revoked keys lose their sessions at once.
    pub fn set_policy(&self, policy: Policy) {
        let changed = {
            let mut p = self.policy.lock().unwrap();
            let allow_changed = p.allowlist != policy.allowlist;
            let trust_changed = p.trusted != policy.trusted || p.peer_ids != policy.peer_ids;
            *p = policy;
            allow_changed || trust_changed
        };
        if changed {
            self.publish();
            self.wake.notify_one();
        }
    }

    /// This node's record, signed now.
    pub fn record(&self) -> Value {
        let (mut fields, ttl) = {
            let p = self.policy.lock().unwrap();
            (p.record.clone(), p.ttl_s)
        };
        fields.insert("boot".into(), json!(self.boot));
        fields.insert("reach".into(), json!(self.reach()));
        sign_record(&self.ident, &fields, ttl, now_s())
    }

    fn refused(&self, peer: &str, e: &str) {
        if e.contains("record refused") {
            log::warn!("federation: {peer}: {e}");
            let mut st = self.st.lock().unwrap();
            if st.refusals.len() >= REFUSALS {
                st.refusals.pop_front();
            }
            st.refusals
                .push_back(json!({"peer": peer.chars().take(80).collect::<String>(),
                "reason": e.chars().take(240).collect::<String>(), "t": round_to(now_s(), 1)}));
        }
    }

    /// The handshake's rate limits (the port is open to anyone for these two ops): per source
    /// address and node-wide, or per session for a caller that has one (relayed callers share one
    /// source, and a stranger's flood through the relay must not stop a member renewing).
    pub fn allow(&self, src: &str, session: Option<&str>) -> bool {
        let mut st = self.st.lock().unwrap();
        if let Some(s) = session {
            return st.by_session.as_mut().unwrap().try_take(s);
        }
        st.by_source.as_mut().unwrap().try_take(src)
            && st.node_bucket.as_mut().unwrap().try_take(1.0)
    }

    fn prune(st: &mut St, now: f64) {
        st.spent.retain(|_, t| now - *t <= CHALLENGE_TTL_S);
        st.sessions.retain(|_, (_, exp)| *exp > now);
        st.admitted.retain(|_, m| {
            m.get("expires")
                .and_then(Value::as_f64)
                .is_some_and(|e| e > now)
        });
    }

    /// The peer key behind a session token this node issued (None if unknown or expired).
    pub fn session_key(&self, token: &str) -> Option<String> {
        let allowed = self.policy.lock().unwrap().allowlist.clone();
        let st = self.st.lock().unwrap();
        st.sessions
            .get(&token_hash(token))
            .filter(|(k, exp)| *exp > now_s() && allowed.contains_key(k))
            .map(|(k, _)| k.clone())
    }

    /// Sessions both ways: we hold one to the peer and it holds a live one we issued.
    pub fn mutual(&self, key: &str) -> bool {
        let st = self.st.lock().unwrap();
        Self::mutual_in(&st, key, now_s())
    }

    /// The certificate pinned at `address` for `key`, and the session that peer issued this node
    /// (gateway.rs forwards over them).
    pub fn pinned_key(
        &self,
        address: &str,
        key: &str,
    ) -> Option<(CertificateDer<'static>, Option<String>)> {
        let st = self.st.lock().unwrap();
        st.out
            .get(address)
            .filter(|o| o.key == key)
            .map(|o| (o.cert.clone(), o.session.clone()))
    }

    fn mutual_in(st: &St, key: &str, now: f64) -> bool {
        st.met
            .get(key)
            .and_then(|a| st.out.get(a))
            .is_some_and(|o| o.session.is_some())
            && st.sessions.values().any(|(k, exp)| k == key && *exp > now)
    }

    /// Federated peers this node holds sessions with both ways (its record's `reach`).
    pub fn reach(&self) -> Vec<i64> {
        let st = self.st.lock().unwrap();
        let now = now_s();
        st.admitted
            .iter()
            .filter(|(_, m)| {
                m.get("expires").and_then(Value::as_f64).unwrap_or(0.0) > now
                    && Self::mutual_in(&st, m.get("key").and_then(Value::as_str).unwrap_or(""), now)
            })
            .map(|(n, _)| *n)
            .collect()
    }

    /// The node's copy: pinned peers (certificate and the session they issued us), admitted
    /// peers, refusals and counters.
    pub fn snapshot(&self) -> Value {
        let st = self.st.lock().unwrap();
        let now = now_s();
        let mut peers: Vec<Value> = st
            .out
            .iter()
            .map(|(a, o)| {
                json!({"key": o.key, "address": a, "cert": hex::encode(o.cert.as_ref()),
                       "session": o.session, "mutual": Self::mutual_in(&st, &o.key, now)})
            })
            .collect();
        peers.sort_by(|a, b| a["address"].as_str().cmp(&b["address"].as_str()));
        let admitted: Vec<i64> = st
            .admitted
            .iter()
            .filter(|(_, m)| m.get("expires").and_then(Value::as_f64).unwrap_or(0.0) > now)
            .map(|(n, _)| *n)
            .collect();
        json!({"key": self.ident.key, "peers": peers, "admitted": admitted,
               "rejected": st.rejected, "refusals": st.refusals.iter().cloned().collect::<Vec<_>>()})
    }

    pub fn rejected(&self) -> u64 {
        self.st.lock().unwrap().rejected
    }

    /// The certificate pinned for `address` at the handshake and the session the peer issued
    /// this node (hexastore.rs dials federated members with them).
    pub fn pinned(&self, address: &str) -> Option<(CertificateDer<'static>, Option<String>)> {
        let st = self.st.lock().unwrap();
        st.out
            .get(address)
            .map(|o| (o.cert.clone(), o.session.clone()))
    }

    pub fn admitted(&self) -> BTreeMap<i64, Map<String, Value>> {
        self.st.lock().unwrap().admitted.clone()
    }

    /// The sessions this node issued, to the federation port's gate, and the node told.
    fn publish(&self) {
        let p = self.policy.lock().unwrap().clone();
        let now = now_s();
        let sessions: HashMap<[u8; 32], Session> = {
            let mut st = self.st.lock().unwrap();
            Self::prune(&mut st, now);
            st.sessions
                .iter()
                .filter(|(_, (k, _))| p.allowlist.contains_key(k))
                .filter_map(|(h, (k, exp))| {
                    Some((
                        *h,
                        Session {
                            expires: *exp,
                            node_id: u32::try_from(p.node_id_of(k)?).ok()?,
                            trusted: p.trusted.contains(k),
                            key: k.clone(),
                        },
                    ))
                })
                .collect()
        };
        self.hooks.sessions(sessions);
        self.hooks.changed(self.reach(), self.snapshot());
    }

    fn lease(&self, body: &Map<String, Value>) -> f64 {
        let exp = pyfloat(body.get("expires")).unwrap_or(0.0);
        exp.min(now_s() + self.ttl_s())
    }

    fn check_id(&self, body: &Map<String, Value>) -> Result<(), String> {
        let want = self
            .policy
            .lock()
            .unwrap()
            .node_id_of(&pystr(body.get("key")));
        let got = body.get("node_id").and_then(Value::as_i64);
        if want.is_none() || got != want {
            return Err("node id is not the one bound to its key".into());
        }
        Ok(())
    }

    /// When this node issued `nonce`, or why it does not take it (not ours, stale or spent).
    fn issued(&self, st: &St, nonce: &str) -> Result<f64, String> {
        let (text, mac) = nonce.rsplit_once('.').unwrap_or(("", nonce));
        let issued = text
            .split('-')
            .next()
            .and_then(|t| t.parse::<i64>().ok())
            .map_or(0.0, |ms| ms as f64 / 1000.0);
        let age = now_s() - issued;
        let want = hmac32(&self.secret, text);
        let ours = mac.len() == want.len()
            && mac
                .bytes()
                .zip(want.bytes())
                .fold(0u8, |a, (x, y)| a | (x ^ y))
                == 0;
        if !ours || st.spent.contains_key(nonce) || !(0.0..=CHALLENGE_TTL_S).contains(&age) {
            return Err("unknown, used or stale challenge".into());
        }
        Ok(issued)
    }

    /// Control `peer_challenge`: a fresh nonce, the issue time in ms under an HMAC.
    pub fn op_peer_challenge(&self) -> Value {
        let text = format!(
            "{}-{}",
            (now_s() * 1000.0) as i64,
            hex::encode(rand::random::<[u8; 8]>())
        );
        json!({"nonce": format!("{text}.{}", hmac32(&self.secret, &text)), "key": self.ident.key})
    }

    /// The address an allowlist entry is dialled at now (a relay's forwarder once made).
    fn address_now(&self, spec: &str, key: &str) -> Option<String> {
        match spec.strip_prefix("relay:") {
            Some(relay) => self.dialer.address(relay, key),
            None => Some(spec.to_string()),
        }
    }

    async fn address(&self, spec: &str, key: &str) -> Result<String, String> {
        match spec.strip_prefix("relay:") {
            Some(relay) => self.dialer.forwarder(relay, key).await,
            None => Ok(spec.to_string()),
        }
    }

    /// Control `peer_hello`.
    pub async fn op_peer_hello(self: &Arc<Self>, p: &Value) -> Result<Value, String> {
        let r = self.hello_in(p).await;
        if let Err(e) = &r {
            self.st.lock().unwrap().rejected += 1;
            let claimed = p
                .get("record")
                .and_then(|r| r.get("body"))
                .and_then(|b| b.get("key"))
                .and_then(Value::as_str);
            if let Some(k) = claimed {
                // strangers cannot fill the log
                if self.policy.lock().unwrap().allowlist.contains_key(k) {
                    self.refused(&format!("peer {}", &k[..16.min(k.len())]), e);
                }
            }
        }
        r
    }

    async fn hello_in(self: &Arc<Self>, p: &Value) -> Result<Value, String> {
        let nonce = pystr(p.get("nonce"));
        let issued = {
            let st = self.st.lock().unwrap();
            self.issued(&st, &nonce)?
        };
        let rec = p.get("record").cloned().unwrap_or(Value::Null);
        let body = verify_record(&rec, now_s(), self.ttl_s(), &self.proto)?;
        let key = pystr(body.get("key"));
        let spec = self
            .policy
            .lock()
            .unwrap()
            .allowlist
            .get(&key)
            .cloned()
            .ok_or("key is not allowlisted")?;
        self.check_id(&body)?;
        if !lanmesh::verify(
            &key,
            &pystr(p.get("sig")),
            &transcript(&nonce, &key, &self.ident.key),
        ) {
            return Err("challenge signature does not verify".into());
        }
        let lease = self.lease(&body);
        let address = self.address_now(&spec, &key);
        let renew = {
            let mut st = self.st.lock().unwrap();
            Self::prune(&mut st, now_s());
            st.spent.insert(nonce.clone(), issued);
            address.as_ref().is_some_and(|a| {
                st.out.get(a).is_some_and(|o| o.session.is_some())
                    && st.boots.get(&key) == Some(body.get("boot").unwrap_or(&Value::Null))
            })
        };
        if renew {
            // we hold a session to this very process: renew its admission now
            let address = address.unwrap();
            let rtt = (now_s() - issued) * 1000.0;
            self.admit(
                member_info(&body, &address, rtt, lease),
                p.get("view").cloned(),
            )
            .await?;
        } else {
            let start = self.st.lock().unwrap().calling_back.insert(spec.clone());
            if start {
                let me = self.clone();
                let (spec, key) = (spec.clone(), key.clone());
                tokio::spawn(async move {
                    if let Err(e) = me.hello(&spec, &key).await {
                        log::info!("federation: hello back to {spec} failed: {e}");
                    }
                    me.st.lock().unwrap().calling_back.remove(&spec);
                });
            }
        }
        let token = hex::encode(rand::random::<[u8; 24]>());
        self.st
            .lock()
            .unwrap()
            .sessions
            .insert(token_hash(&token), (key.clone(), lease));
        self.publish();
        Ok(
            json!({"record": self.record(), "session": token, "view": self.hooks.view(),
                  "sig": self.ident.sign(&transcript(&pystr(p.get("challenge")), &self.ident.key, &key))}),
        )
    }

    async fn admit(&self, info: Map<String, Value>, view: Option<Value>) -> Result<(), String> {
        let mut info = info;
        {
            let p = self.policy.lock().unwrap();
            let public_mode = truthy(p.record.get("public"));
            crate::mybrahma::admit(&mut info, &p.trusted, &p.public_peers, public_mode)?;
        }
        let info = self.hooks.admit(info).await?;
        let Some(nid) = discovery::node_id(info.get("node_id")) else {
            return Err("the node admitted an entry without a node id".into());
        };
        self.st.lock().unwrap().admitted.insert(nid, info.clone());
        self.hooks.join(info, view);
        Ok(())
    }

    fn channel(&self, address: &str, cert: &CertificateDer<'static>) -> Result<Channel, String> {
        let t = Trust::Pinned {
            cert: cert.clone(),
            session: None,
        };
        self.client.channel(address, &t).map_err(|e| e.to_string())
    }

    /// Handshake with an allowlisted peer (`spec` as the allowlist gives it); returns the
    /// member entry admitted for it.
    pub async fn hello(&self, spec: &str, key: &str) -> Result<Map<String, Value>, String> {
        let address = self.address(spec, key).await?;
        let cert = {
            let st = self.st.lock().unwrap();
            st.out
                .get(&address)
                .filter(|o| o.key == key)
                .map(|o| o.cert.clone())
        };
        let cert = match cert {
            Some(c) => c,
            None => {
                let c = crate::fedcert::pinned(&address, key, CERT_TIMEOUT).await?;
                self.st.lock().unwrap().out.insert(
                    address.clone(),
                    Out {
                        key: key.to_string(),
                        cert: c.clone(),
                        session: None,
                    },
                );
                c
            }
        };
        let ch = self.channel(&address, &cert)?;
        let t0 = now_s();
        let challenge =
            control(ch.clone(), "peer_challenge", &json!({}), None, CALL_TIMEOUT).await?;
        let rtt_ms = (now_s() - t0) * 1000.0;
        let nb = pystr(challenge.get("nonce"));
        let mine = hex::encode(rand::random::<[u8; 16]>());
        let hello = json!({"record": self.record(), "nonce": nb, "challenge": mine,
                           "view": self.hooks.view(),
                           "sig": self.ident.sign(&transcript(&nb, &self.ident.key, key))});
        let r = control(ch, "peer_hello", &hello, None, CALL_TIMEOUT).await?;
        let body = verify_record(
            r.get("record").unwrap_or(&Value::Null),
            now_s(),
            self.ttl_s(),
            &self.proto,
        )?;
        if pystr(body.get("key")) != key
            || !lanmesh::verify(
                key,
                &pystr(r.get("sig")),
                &transcript(&mine, key, &self.ident.key),
            )
        {
            return Err(format!(
                "{address} did not prove it holds the allowlisted key"
            ));
        }
        self.check_id(&body)?;
        let session = r.get("session").and_then(Value::as_str).map(str::to_string);
        {
            let mut st = self.st.lock().unwrap();
            if let Some(o) = st.out.get_mut(&address) {
                o.session = session;
            }
            st.met.insert(key.to_string(), address.clone());
            st.boots.insert(
                key.to_string(),
                body.get("boot").cloned().unwrap_or(Value::Null),
            );
        }
        let info = member_info(&body, &address, rtt_ms, self.lease(&body));
        let admitted = self.admit(info.clone(), r.get("view").cloned()).await;
        self.publish();
        admitted?;
        Ok(self
            .st
            .lock()
            .unwrap()
            .admitted
            .get(&discovery::node_id(info.get("node_id")).unwrap_or(0))
            .cloned()
            .unwrap_or(info))
    }

    /// Forget a pinned address: its certificate is fetched again next time.
    fn unpin(&self, address: &str) {
        self.st.lock().unwrap().out.remove(address);
    }

    /// Forget every peer whose key left the allowlist: sessions, pinned channel, membership.
    pub fn drop_revoked(&self) {
        let allowed = self.policy.lock().unwrap().allowlist.clone();
        let gone: Vec<i64> = {
            let mut st = self.st.lock().unwrap();
            st.sessions.retain(|_, (k, _)| allowed.contains_key(k));
            let keys: Vec<String> = st
                .met
                .keys()
                .filter(|k| !allowed.contains_key(*k))
                .cloned()
                .collect();
            for k in &keys {
                if let Some(a) = st.met.remove(k) {
                    st.out.remove(&a);
                }
                st.boots.remove(k);
            }
            st.out.retain(|_, o| allowed.contains_key(&o.key));
            let gone: Vec<i64> = st
                .admitted
                .iter()
                .filter(|(_, m)| {
                    !allowed.contains_key(m.get("key").and_then(Value::as_str).unwrap_or(""))
                })
                .map(|(n, _)| *n)
                .collect();
            for n in &gone {
                st.admitted.remove(n);
            }
            gone
        };
        for n in gone {
            self.hooks.forget(n);
        }
        self.publish();
    }

    /// One round: drop revoked keys, hello every allowlisted peer. -> how long until the next.
    async fn round(&self) -> Duration {
        self.drop_revoked();
        let (list, ttl) = {
            let p = self.policy.lock().unwrap();
            (p.allowlist.clone(), p.ttl_s)
        };
        let mut failed = false;
        for (key, spec) in list {
            if let Err(e) = self.hello(&spec, &key).await {
                log::info!("federation: hello to {spec} failed: {e}");
                self.refused(&spec, &e);
                if let Some(a) = self.address_now(&spec, &key) {
                    self.unpin(&a); // re-fetch its certificate next round
                }
                failed = true;
            }
        }
        self.publish();
        Duration::from_secs_f64(if failed {
            RETRY_S.min(ttl / 3.0)
        } else {
            ttl / 3.0
        })
    }
}

impl Drop for Federation {
    fn drop(&mut self) {
        self.stop();
    }
}

/// `{"ok": false, "error": ...}` as the node's Control errors read.
pub fn refusal(e: &str) -> Value {
    json!({"ok": false, "error": e.chars().take(500).collect::<String>()})
}
