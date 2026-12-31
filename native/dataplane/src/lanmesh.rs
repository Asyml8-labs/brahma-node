// SPDX-License-Identifier: AGPL-3.0-only
//! LAN meshes that form by themselves (docs/network.md, "Meshes that form by themselves"), ported
//! from brahma/lanmesh.py.
//!
//! Every node on a LAN multicasts a signed hello (UDP 47104, the LAN discovery group). When two
//! nodes in different meshes hear each other, the one with the lower key dials the other's
//! handshake port (TCP 47105) and they authenticate. When the lower key does not get through (it may
//! not hear this node, or a firewall may stop its calls), the other end dials after `Timing::dial_back`:
//!
//!   1. Each side proves its Ed25519 node key (brahma/identity.py) by signing the transcript.
//!   2. Both run X25519 for a session key. The dialing side commits to its share before it sees
//!      the other's, so neither side can choose a share that steers the confirmation code.
//!   3. The code (6 digits) comes from the session secret: both nodes show the same code when no
//!      one sits in the middle. After the key exchange every line is ChaCha20-Poly1305 sealed.
//!
//! Same Mybrahma account (each side finds the other's key in its account's devices and the other
//! proved it holds it): they merge with no action from anyone. Anything else: both owners approve,
//! each on their own node; one approval is never enough. To merge, the side whose mesh has more
//! members (ties: the lower key) sends its mesh key over the session, and the other side saves it
//! (the node's mesh-key path, `Hooks::apply_key`) and restarts. Hellos also go by unicast to each
//! listed peer, for routers that drop multicast between their clients; those are taken only from
//! LAN source addresses. Two meshes may run different models: each side names its model in the
//! handshake and the request says when they differ.
//!
//! The same request links a new device to a Mybrahma account (docs/network.md, "Find a device on
//! your Wi-Fi"). Settings lists the devices whose hellos this node heard (`found`), and either
//! end may start (`link`). When exactly one side is activated and both owners approve, the
//! activated side sends a pairing token made for the other's key over the sealed session, and the
//! other pairs with it. A hidden node says no hello and answers no handshake; it still finds others.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use ring::aead::{LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
use ring::agreement::{self, EphemeralPrivateKey, X25519};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, ED25519};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream, UdpSocket};

use crate::blake2b::ring_id;
use crate::canon::{canon, truthy};
use crate::discovery::{clean_model_id, multicast_listener, multicast_sender, now_s};

pub const HELLO_PORT: u16 = 47104;
pub const PAIR_PORT: u16 = 47105;
pub const VERSION: i64 = 1;
pub const MAX_LINE: usize = 16384;
pub const HELLO_WINDOW_S: f64 = 60.0;
pub const REQUEST_TTL_S: f64 = 600.0;
pub const MAX_REQUESTS: usize = 4;
pub const MAX_DIALS: usize = 8;
pub const DENY_TTL_S: f64 = 86400.0;
pub const RETRY_S: f64 = 60.0;
pub const EXPIRED_RETRY_S: f64 = 3600.0;
pub const BUSY_RETRY_S: f64 = 300.0;
pub const MAX_INBOUND_PER_MIN: usize = 30;
pub const MAX_INBOUND_PER_IP_PER_MIN: usize = 6;
pub const NAME_LEN: usize = 64;
pub const MAX_PEERS: usize = 64;
pub const QUIET_S: f64 = 180.0;
pub const MAX_HELLO: usize = 2048;
/// A device whose last hello is older than this is no longer shown (three slow hellos).
pub const FOUND_S: f64 = 45.0;
/// Its newest hello is remembered past the replay window, so an older copy never brings it back.
pub const FOUND_KEEP_S: f64 = 2.0 * HELLO_WINDOW_S;
pub const MAX_FOUND: usize = 64;
/// How long a search says hello quickly, so the other end sees this node soon.
pub const SEARCH_S: f64 = 20.0;
pub const LINK_TRIES: usize = 3;

/// How long things take (tests shorten them).
#[derive(Clone, Debug)]
pub struct Timing {
    /// each handshake step before the approvals
    pub step: Duration,
    /// how long a join request waits for both owners
    pub request_ttl: f64,
    pub hello_fast: Duration,
    pub hello_slow: Duration,
    pub fast_for: f64,
    /// how long the higher key hears a node of another mesh, with nothing under way between them,
    /// before it dials in the lower key's place (seconds)
    pub dial_back: f64,
    /// how long the activated side waits for the other to pair with the account server
    pub link: Duration,
}

impl Default for Timing {
    fn default() -> Timing {
        Timing {
            step: Duration::from_secs(10),
            request_ttl: REQUEST_TTL_S,
            hello_fast: Duration::from_secs(2),
            hello_slow: Duration::from_secs(15),
            fast_for: 60.0,
            dial_back: 20.0,
            link: Duration::from_secs(120),
        }
    }
}

// -- small rules ------------------------------------------------------------------------------

/// A LAN address: private, loopback or link-local (Python's ipaddress rules), the only kind a
/// hello may name.
pub fn lan_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_documentation()
                || v.is_broadcast()
                || o[0] == 0
                || o[0] >= 240
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
        }
        IpAddr::V6(v) => {
            let s = v.segments();
            v.is_loopback() || (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80
        }
    }
}

/// A peer address for unicast hellos, normalized: an IPv4 LAN address, optionally ":PORT". None
/// for anything else, names included: no DNS on the hello path.
pub fn lan_peer(text: &str) -> Option<String> {
    let t = text.trim();
    let (host, port) = match t.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (t, None),
    };
    let ip: Ipv4Addr = host.parse().ok()?;
    let n = match port {
        Some(p) if !p.is_empty() => Some(p.parse::<u32>().ok().filter(|n| (1..65536).contains(n))?),
        _ => None,
    };
    if !lan_address(IpAddr::V4(ip)) || ip.is_unspecified() {
        return None;
    }
    Some(match n {
        Some(n) => format!("{ip}:{n}"),
        None => ip.to_string(),
    })
}

/// Which mesh a node is in, without revealing the key: two nodes compare these in their hellos.
pub fn mesh_id(mesh_key: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"brahma-lan-mesh-id\0");
    h.update(mesh_key.as_bytes());
    hex::encode(&h.finalize()[..8])
}

fn printable(c: char) -> bool {
    !(c.is_control()
        || (c.is_whitespace() && c != ' ')
        || matches!(c, '\u{ad}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{feff}'))
}

/// A name as status pages show it: printable, trimmed, at most NAME_LEN characters.
pub fn clean_name(v: Option<&Value>, blank: &str) -> String {
    clean_text(v, blank, NAME_LEN)
}

fn clean_text(v: Option<&Value>, blank: &str, len: usize) -> String {
    let s = match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(x) => x.to_string(),
    };
    let s: String = s.chars().filter(|c| printable(*c)).collect();
    let s: String = s.trim().chars().take(len).collect();
    if s.is_empty() {
        blank.to_string()
    } else {
        s
    }
}

pub fn code_text(n: u64) -> String {
    let s = format!("{:06}", n % 1_000_000);
    format!("{} {}", &s[..3], &s[3..])
}

fn text(v: Option<&Value>) -> String {
    match v {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(x) => x.to_string(),
    }
}

/// Python's `int()` of a JSON value: integers, floats (truncated) and decimal strings.
fn pyint(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite())
                .map(|f| f.trunc() as i64)
        }),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

// -- node keys (brahma/identity.py) -----------------------------------------------------------

/// This node's Ed25519 key (`<identity home>/node.key`, PKCS#8 PEM, as brahma/identity.py writes it).
pub struct Identity {
    pair: Ed25519KeyPair,
    /// the public key, hex: what peers know this node by
    pub key: String,
}

impl Identity {
    pub fn from_pkcs8(der: &[u8]) -> Result<Identity, String> {
        let pair = Ed25519KeyPair::from_pkcs8_maybe_unchecked(der)
            .map_err(|e| format!("node key: {e}"))?;
        let key = hex::encode(pair.public_key().as_ref());
        Ok(Identity { pair, key })
    }

    pub fn from_pem_file(path: &std::path::Path) -> Result<Identity, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let p = pem::parse(raw).map_err(|e| format!("{}: {e}", path.display()))?;
        Identity::from_pkcs8(p.contents())
    }

    /// A fresh key (tests).
    pub fn generate() -> Identity {
        let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("a key");
        Identity::from_pkcs8(doc.as_ref()).expect("a key")
    }

    pub fn sign(&self, data: &[u8]) -> String {
        hex::encode(self.pair.sign(data).as_ref())
    }
}

pub fn valid_key(key: &str) -> bool {
    hex::decode(key).is_ok_and(|k| k.len() == 32)
}

pub fn verify(key: &str, sig: &str, data: &[u8]) -> bool {
    match (hex::decode(key), hex::decode(sig)) {
        (Ok(k), Ok(s)) => ring::signature::UnparsedPublicKey::new(&ED25519, k)
            .verify(data, &s)
            .is_ok(),
        _ => false,
    }
}

// -- hellos -----------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub key: String,
    pub mesh: String,
    pub n: i64,
    pub host: String,
    pub port: u16,
    pub name: String,
    /// when it was signed
    pub t: f64,
}

pub fn make_hello(
    ident: &Identity,
    mesh: &str,
    members: i64,
    host: &str,
    port: u16,
    name: &str,
    now: f64,
) -> Vec<u8> {
    let body = json!({"kind": "brahma-lan-hello", "v": VERSION, "key": ident.key, "mesh": mesh, "n": members,
                      "host": host, "port": port, "name": clean_name(Some(&json!(name)), "a Brahma node"),
                      "t": (now * 1000.0).round() / 1000.0});
    let mut signed = b"brahma-lan-hello\0".to_vec();
    signed.extend(canon(&body));
    let mut msg = body;
    msg["sig"] = json!(ident.sign(&signed));
    canon(&msg)
}

/// A verified hello, or None (malformed, unsigned, stale, or not naming a LAN address).
pub fn read_hello(data: &[u8], now: f64) -> Option<Hello> {
    let Value::Object(mut msg) = serde_json::from_slice::<Value>(data).ok()? else {
        return None;
    };
    if msg.get("kind").and_then(Value::as_str) != Some("brahma-lan-hello")
        || msg.get("v").and_then(pyint_ref) != Some(VERSION)
    {
        return None;
    }
    let sig = msg.remove("sig")?;
    let key = text(msg.get("key"));
    let host = text(msg.get("host"));
    let port = pyint(msg.get("port")?)?;
    let mut signed = b"brahma-lan-hello\0".to_vec();
    signed.extend(canon(&Value::Object(msg.clone())));
    if !valid_key(&key) || !verify(&key, &text(Some(&sig)), &signed) {
        return None;
    }
    let t = match msg.get("t")? {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if !t.is_finite() || (t - now).abs() > HELLO_WINDOW_S || !(1..65536).contains(&port) {
        return None;
    }
    if !lan_address(host.parse().ok()?) {
        return None;
    }
    let n = pyint(msg.get("n")?)?.max(1);
    Some(Hello {
        key,
        mesh: text(msg.get("mesh")).chars().take(32).collect(),
        n,
        host,
        port: port as u16,
        name: clean_name(msg.get("name"), "a Brahma node"),
        t,
    })
}

fn pyint_ref(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(_) => None,
        _ => pyint(v),
    }
}

// -- the handshake ----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct HandshakeError(pub String);

impl std::fmt::Display for HandshakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(s: &str) -> Result<T, HandshakeError> {
    Err(HandshakeError(s.to_string()))
}

/// How `LineReader::recv` ends when the other side hangs up.
const CLOSED: &str = "connection closed";
/// The call was taken and hung up on before a word: the app there never saw it (macOS's firewall does
/// this to an app it blocks, and an antivirus's or VPN's network filter can), or `inbound` takes no
/// calls (hidden, joining a mesh).
pub const NO_WORD: &str = "the connection closed without an answer. A firewall, antivirus or VPN on either \
                           computer may be cutting it, that computer may be hidden in its Settings, or \
                           Mybrahma there needs a restart";
/// It answered, proved its key and hung up: `run` refuses a denied or busy peer this way.
pub const REFUSED: &str =
    "it answered, then refused: this computer was refused there in the last day, or a \
                           request between the two is still open";
pub const NO_CALL: &str =
    "it could not be reached. Its firewall, antivirus or VPN, or the router, may be blocking \
                           Mybrahma";

/// Says what a hang-up at this point means.
fn closed_means(why: &'static str) -> impl Fn(HandshakeError) -> HandshakeError {
    move |e| {
        if e.0 == CLOSED {
            HandshakeError(why.into())
        } else {
            e
        }
    }
}

fn nonce(n: u64) -> Nonce {
    let mut b = [0u8; 12];
    b[4..].copy_from_slice(&n.to_be_bytes());
    Nonce::assume_unique_for_key(b)
}

fn aead_key(k: &[u8]) -> LessSafeKey {
    LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, k).expect("a 32-byte key"))
}

/// The reading half: newline-framed JSON, then AEAD-sealed (hex) once the session key exists.
pub struct LineReader {
    r: BufReader<OwnedReadHalf>,
    open: Option<LessSafeKey>,
    n: u64,
}

/// The writing half.
pub struct LineWriter {
    w: OwnedWriteHalf,
    seal: Option<LessSafeKey>,
    n: u64,
}

impl LineWriter {
    pub async fn send(&mut self, obj: &Value) -> Result<(), HandshakeError> {
        let mut data = canon(obj);
        if let Some(k) = &self.seal {
            k.seal_in_place_append_tag(nonce(self.n), ring::aead::Aad::empty(), &mut data)
                .map_err(|_| HandshakeError("seal failed".into()))?;
            self.n += 1;
            data = hex::encode(data).into_bytes();
        }
        data.push(b'\n');
        self.w
            .write_all(&data)
            .await
            .map_err(|e| HandshakeError(format!("lost: {e}")))
    }

    /// Raw bytes (tests send malformed lines).
    pub async fn send_raw(&mut self, line: &[u8]) -> std::io::Result<()> {
        self.w.write_all(line).await
    }
}

impl LineReader {
    pub async fn recv(&mut self, timeout: Duration) -> Result<Map<String, Value>, HandshakeError> {
        let mut line = Vec::new();
        let read = async {
            let mut lim = (&mut self.r).take(MAX_LINE as u64 + 1);
            lim.read_until(b'\n', &mut line).await
        };
        match tokio::time::timeout(timeout, read).await {
            Err(_) => return err("it did not answer in time"),
            Ok(Err(_)) => return err(CLOSED),
            Ok(Ok(_)) => {}
        }
        if line.last() != Some(&b'\n') {
            return err(if line.len() > MAX_LINE {
                "message too long"
            } else {
                CLOSED
            });
        }
        line.pop();
        let data = match &self.open {
            Some(k) => {
                let mut buf = hex::decode(&line)
                    .map_err(|_| HandshakeError("a sealed message did not open".into()))?;
                let n = nonce(self.n);
                self.n += 1;
                let plain = k
                    .open_in_place(n, ring::aead::Aad::empty(), &mut buf)
                    .map_err(|_| HandshakeError("a sealed message did not open".into()))?;
                plain.to_vec()
            }
            None => line,
        };
        match serde_json::from_slice::<Value>(&data) {
            Ok(Value::Object(m)) => Ok(m),
            Ok(_) => err("not an object"),
            Err(_) => err("not JSON"),
        }
    }
}

pub fn lines(s: TcpStream) -> (LineReader, LineWriter) {
    let (r, w) = s.into_split();
    (
        LineReader {
            r: BufReader::with_capacity(MAX_LINE + 1, r),
            open: None,
            n: 0,
        },
        LineWriter {
            w,
            seal: None,
            n: 0,
        },
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: Option<String>,
    pub name: String,
}

impl Model {
    pub fn clean(v: Option<&Value>) -> Model {
        let empty = Map::new();
        let m = v.and_then(Value::as_object).unwrap_or(&empty);
        Model {
            id: clean_model_id(m.get("id")).as_str().map(str::to_string),
            name: clean_name(m.get("name"), "an unknown model"),
        }
    }

    fn json(&self) -> Value {
        json!({"id": self.id, "name": self.name})
    }
}

/// One model, by content identity. A side that states none is never the same model.
pub fn same_model(a: &Model, b: &Model) -> bool {
    a.id.is_some() && a.id == b.id
}

/// What the owners should know about the two models before they approve; None when they are one.
pub fn models_note(mine: &Model, theirs: &Model, who: &str) -> Option<String> {
    if same_model(mine, theirs) {
        return None;
    }
    let (mut here, mut there) = (mine.name.clone(), theirs.name.clone());
    if mine.id.is_none() || theirs.id.is_none() {
        let silent = if mine.id.is_none() && theirs.id.is_none() {
            "neither node states".to_string()
        } else if mine.id.is_none() {
            "this node states no".to_string()
        } else {
            format!("{who} states no")
        };
        return Some(format!(
            "The models may differ: {who} runs {there}, this node runs {here}, and {silent} model identity. \
             They can join, but share no experts: each keeps running its own model alone."
        ));
    }
    if here == there {
        here = format!("{here} ({})", mine.id.as_deref().unwrap_or(""));
        there = format!(
            "{there} ({}, other weights)",
            theirs.id.as_deref().unwrap_or("")
        );
    }
    Some(format!(
        "The models differ: {who} runs {there}, this node runs {here}. They can join, but share no \
         experts: each keeps running its own model alone."
    ))
}

/// What a node says about itself in the handshake.
#[derive(Clone, Debug)]
pub struct Mine {
    pub key: String,
    pub mesh: String,
    pub n: i64,
    pub name: String,
    pub model: Model,
}

/// The other side, as its signed hello in the handshake said.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerInfo {
    pub key: String,
    pub mesh: String,
    pub n: i64,
    pub name: String,
    pub model: Model,
}

impl PeerInfo {
    fn title(&self) -> String {
        titled(&self.name, &self.key)
    }
}

/// A computer as a person reads it: its name with its node number, "Io (12602)" (brahma/nodename.py).
pub fn titled(name: &str, key: &str) -> String {
    match ring_id(key) {
        Some(n) => format!("{name} ({n})"),
        None => name.to_string(),
    }
}

fn hello_fields(m: &Map<String, Value>) -> Option<PeerInfo> {
    let n = match m.get("n") {
        Some(v) if truthy(Some(v)) => pyint(v)?,
        _ => 1,
    };
    Some(PeerInfo {
        key: text(m.get("key")),
        mesh: text(m.get("mesh")).chars().take(32).collect(),
        n: n.max(1),
        name: clean_name(m.get("name"), "a Brahma node"),
        model: Model::clean(m.get("model")),
    })
}

/// True when this node's mesh is the one both keep: more members, ties to the lower key.
pub fn keeper(mine_n: i64, mine_key: &str, peer: &PeerInfo) -> bool {
    if mine_n != peer.n {
        return mine_n > peer.n;
    }
    mine_key < peer.key.as_str()
}

/// What approving does for the two accounts: one side activated and the other not is a link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Link {
    /// this node is activated: it sends the other a pairing token
    Give,
    /// the other node is activated: this one pairs with its token
    Take,
    /// neither or both are: only the meshes merge
    No,
}

impl Link {
    fn json(self) -> Value {
        match self {
            Link::Give => json!("give"),
            Link::Take => json!("take"),
            Link::No => Value::Null,
        }
    }
}

/// `keeper`, but of two meshes of one size the account's stays: its other devices hold that key.
fn keeps(mine: &Mine, peer: &PeerInfo, link: Link) -> bool {
    match link {
        Link::Give if mine.n == peer.n => true,
        Link::Take if mine.n == peer.n => false,
        _ => keeper(mine.n, &mine.key, peer),
    }
}

pub struct Session {
    pub peer: PeerInfo,
    pub code: String,
    pub r: LineReader,
    pub w: LineWriter,
    pub initiator: bool,
    pub host: String,
}

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// Authenticate both node keys, agree a session key and the confirmation code.
pub async fn handshake(
    mut r: LineReader,
    mut w: LineWriter,
    ident: &Identity,
    mine: &Mine,
    initiator: bool,
    step: Duration,
) -> Result<Session, HandshakeError> {
    let rng = SystemRandom::new();
    let eph = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| HandshakeError("no randomness".into()))?;
    let eph_pub = hex::encode(
        eph.compute_public_key()
            .map_err(|_| HandshakeError("no X25519 key".into()))?
            .as_ref(),
    );
    let nonce_hex = hex::encode(rand::random::<[u8; 16]>());
    let mut me = Map::new();
    me.insert("key".into(), json!(ident.key));
    me.insert("mesh".into(), json!(mine.mesh));
    me.insert("n".into(), json!(mine.n));
    me.insert("name".into(), json!(mine.name));
    me.insert("model".into(), mine.model.json());
    let hi = |extra: &[(&str, Value)]| {
        let mut m = Map::new();
        m.insert("t".into(), json!("hi"));
        m.insert("v".into(), json!(VERSION));
        for (k, v) in &me {
            m.insert(k.clone(), v.clone());
        }
        for (k, v) in extra {
            m.insert(k.to_string(), v.clone());
        }
        m
    };
    let is_hi = |m: &Map<String, Value>| {
        m.get("t").and_then(Value::as_str) == Some("hi")
            && m.get("v").and_then(pyint_ref) == Some(VERSION)
    };
    let (hi_i, hi_r, reveal) = if initiator {
        let commit = hex::encode(sha256(&[
            &hex::decode(&eph_pub).unwrap(),
            &hex::decode(&nonce_hex).unwrap(),
        ]));
        let hi_i = hi(&[("commit", json!(commit))]);
        w.send(&Value::Object(hi_i.clone())).await?;
        let hi_r = r.recv(step).await.map_err(closed_means(NO_WORD))?;
        if !is_hi(&hi_r) {
            return err("not a Brahma LAN handshake");
        }
        let reveal: Map<String, Value> = json!({"t": "reveal", "eph": eph_pub, "nonce": nonce_hex})
            .as_object()
            .cloned()
            .unwrap();
        w.send(&Value::Object(reveal.clone())).await?;
        (hi_i, hi_r, reveal)
    } else {
        let hi_i = r.recv(step).await?;
        if !is_hi(&hi_i) {
            return err("not a Brahma LAN handshake");
        }
        let hi_r = hi(&[("eph", json!(eph_pub)), ("nonce", json!(nonce_hex))]);
        w.send(&Value::Object(hi_r.clone())).await?;
        let reveal = r.recv(step).await?;
        let (Some(e), Some(n)) = (reveal.get("eph"), reveal.get("nonce")) else {
            return err("bad reveal");
        };
        let (Ok(e), Ok(n)) = (hex::decode(text(Some(e))), hex::decode(text(Some(n)))) else {
            return err("bad reveal");
        };
        let want = hex::encode(sha256(&[&e, &n]));
        if reveal.get("t").and_then(Value::as_str) != Some("reveal")
            || Some(want.as_str()) != hi_i.get("commit").and_then(Value::as_str)
        {
            return err("the reveal does not match the commitment");
        }
        (hi_i, hi_r, reveal)
    };
    let Some(peer) = hello_fields(if initiator { &hi_r } else { &hi_i }) else {
        return err("bad hello fields");
    };
    if !valid_key(&peer.key) || peer.key == ident.key {
        return err("bad node key");
    }
    let transcript = sha256(&[&canon(&json!({"i": hi_i, "r": hi_r, "reveal": reveal}))]);
    let (role, other): (&[u8], &[u8]) = if initiator {
        (b"I", b"R")
    } else {
        (b"R", b"I")
    };
    let signed = |role: &[u8]| [b"brahma-lan-auth\0".as_slice(), role, &transcript].concat();
    w.send(&json!({"t": "auth", "sig": ident.sign(&signed(role))}))
        .await?;
    let auth = r.recv(step).await?;
    if auth.get("t").and_then(Value::as_str) != Some("auth")
        || !verify(&peer.key, &text(auth.get("sig")), &signed(other))
    {
        return err("the peer's signature does not verify");
    }
    let theirs = if initiator {
        hi_r.get("eph")
    } else {
        reveal.get("eph")
    };
    let theirs =
        hex::decode(text(theirs)).map_err(|_| HandshakeError("bad X25519 share".into()))?;
    if theirs.len() != 32 {
        return err("bad X25519 share");
    }
    let okm = agreement::agree_ephemeral(
        eph,
        &agreement::UnparsedPublicKey::new(&X25519, &theirs),
        |shared| {
            let hk = hkdf::Hkdf::<Sha256>::new(Some(&transcript), shared);
            let mut okm = [0u8; 96];
            hk.expand(b"brahma-lan-mesh v1", &mut okm)
                .expect("96 bytes of HKDF");
            okm
        },
    )
    .map_err(|_| HandshakeError("bad X25519 share".into()))?; // a low-order point: no shared secret
    let (k_i2r, k_r2i, sas) = (&okm[..32], &okm[32..64], &okm[64..]);
    let (send_k, recv_k) = if initiator {
        (k_i2r, k_r2i)
    } else {
        (k_r2i, k_i2r)
    };
    w.seal = Some(aead_key(send_k));
    r.open = Some(aead_key(recv_k));
    let code = code_text(u64::from_be_bytes(sas[..8].try_into().unwrap()));
    Ok(Session {
        peer,
        code,
        r,
        w,
        initiator,
        host: String::new(),
    })
}

// -- the service ------------------------------------------------------------------------------

/// This node's Mybrahma account, as one handshake needs it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Account {
    /// the peer's key is one of the account's devices
    pub same: bool,
    /// this node is activated, so it can vouch for a new device
    pub activated: bool,
}

/// What the mesh needs from the node: its member count and coordinators (the view), its Mybrahma
/// account (a pairing token to give, or pairing with one), and saving a new mesh key.
pub trait Hooks: Send + Sync + 'static {
    fn members(&self) -> i64;
    fn coordinates(&self, model: Option<&str>) -> bool;
    fn account(&self, key: &str) -> BoxFuture<'static, Account>;
    /// A pairing token only the device with this key can use. Errors are for the owner to read.
    fn link_token(&self, key: &str) -> BoxFuture<'static, Result<String, String>>;
    /// Pair this node with a token from an activated one. Errors are for the owner to read.
    fn pair(&self, token: &str) -> BoxFuture<'static, Result<(), String>>;
    /// A device paired with this node's token: refresh the account's device list.
    fn linked(&self);
    fn apply_key(
        &self,
        mesh_key: &str,
        coordinated: bool,
    ) -> BoxFuture<'static, Result<(), String>>;
}

pub struct Config {
    pub ident: Identity,
    pub mesh_key: String,
    /// multicast interface
    pub interface: Ipv4Addr,
    /// this node's LAN address (hellos name it)
    pub host: String,
    pub bind_host: IpAddr,
    pub name: String,
    pub model: Model,
    pub group: Ipv4Addr,
    pub hello_port: u16,
    pub pair_port: u16,
    pub peers: Vec<String>,
    /// keep this node out of other devices' searches
    pub hidden: bool,
    pub timing: Timing,
}

struct Request {
    peer: PeerInfo,
    host: String,
    code: String,
    since: f64,
    decide: Option<tokio::sync::oneshot::Sender<bool>>,
    state: &'static str,
    peer_ok: bool,
    we_join: bool,
    link: Link,
    note: Option<String>,
}

/// A device whose hello this node heard.
struct Found {
    hello: Hello,
    last: f64,
    /// since when it could have been dialed: another mesh, and no call, wait or refusal between them
    free: f64,
}

#[derive(Default)]
struct Inner {
    peers: Vec<String>,
    requests: BTreeMap<String, Request>,
    denied: HashMap<String, f64>,
    busy: HashSet<String>,
    cooldown: HashMap<String, f64>,
    inbound: Vec<(f64, IpAddr)>,
    history: Vec<Value>,
    joined: Option<String>,
    started: f64,
    sent: u64,
    send_error: Option<Value>,
    failing: bool,
    heard: u64,
    last_heard: f64,
    found: BTreeMap<String, Found>,
    hidden: bool,
    fast_until: f64,
    /// calls to a device that got nowhere, since the last that did: how many in a row, and why the last
    failed: HashMap<String, (u64, String)>,
}

impl Inner {
    fn open_requests(&self) -> usize {
        self.requests
            .values()
            .filter(|r| matches!(r.state, "waiting" | "approved here"))
            .count()
    }
}

/// Hellos, handshakes and join requests for one node.
pub struct LanMesh {
    cfg: Config,
    mesh: String,
    hooks: Arc<dyn Hooks>,
    inner: Mutex<Inner>,
    send: UdpSocket,
    hello_now: tokio::sync::Notify,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

/// What a failed hello send most likely means, in plain words.
pub fn send_hint(e: &std::io::Error) -> &'static str {
    #[cfg(unix)]
    {
        let n = e.raw_os_error().unwrap_or(0);
        if cfg!(target_os = "macos") && n == libc::EHOSTUNREACH {
            return "macOS refuses this app the local network (errno 65): allow it in System Settings > \
                    Privacy & Security > Local Network, then restart Mybrahma";
        }
        if n == libc::ENETUNREACH || n == libc::EHOSTUNREACH || n == libc::EADDRNOTAVAIL {
            return "this machine has no route for multicast on its LAN address: check the network connection";
        }
        if n == libc::EPERM || n == libc::EACCES {
            return "a firewall refused the send: allow UDP 47104 for this node";
        }
    }
    let _ = e;
    "see the node log"
}

impl LanMesh {
    /// Start listening (handshake port, hellos) and saying hello. Errors when a port is taken or
    /// multicast is refused, with nothing left listening.
    pub async fn start(cfg: Config, hooks: Arc<dyn Hooks>) -> std::io::Result<Arc<LanMesh>> {
        let server = TcpListener::bind(SocketAddr::new(cfg.bind_host, cfg.pair_port)).await?;
        let listener = multicast_listener(cfg.group, cfg.interface, cfg.hello_port)?;
        let send = multicast_sender(cfg.interface)?;
        let mesh = mesh_id(&cfg.mesh_key);
        let lm = Arc::new(LanMesh {
            mesh,
            hooks,
            inner: Mutex::new(Inner {
                started: now_s(),
                hidden: cfg.hidden,
                ..Inner::default()
            }),
            send,
            hello_now: tokio::sync::Notify::new(),
            tasks: Mutex::new(Vec::new()),
            cfg,
        });
        let peers = lm.cfg.peers.clone();
        lm.set_peers(&peers);
        let hello = tokio::spawn(lm.clone().hello_loop());
        let hear = {
            let lm = lm.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65536];
                loop {
                    match listener.recv_from(&mut buf).await {
                        Ok((n, from)) if n <= MAX_HELLO => lm.clone().on_hello(&buf[..n], from),
                        Ok(_) => {}
                        Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                    }
                }
            })
        };
        let accept = {
            let lm = lm.clone();
            tokio::spawn(async move {
                loop {
                    if let Ok((s, from)) = server.accept().await {
                        let lm2 = lm.clone();
                        let t = tokio::spawn(async move { lm2.inbound(s, from).await });
                        lm.track(t);
                    }
                }
            })
        };
        lm.tasks.lock().unwrap().extend([hello, hear, accept]);
        log::info!(
            "lan: automatic LAN mesh on (hello UDP {}, handshake TCP {}, mesh {})",
            lm.cfg.hello_port,
            lm.cfg.pair_port,
            lm.mesh
        );
        Ok(lm)
    }

    fn track(&self, t: tokio::task::JoinHandle<()>) {
        let mut ts = self.tasks.lock().unwrap();
        ts.retain(|t| !t.is_finished()); // finished handshakes do not pile up
        ts.push(t);
    }

    pub fn stop(&self) {
        for t in self.tasks.lock().unwrap().drain(..) {
            t.abort();
        }
    }

    pub fn mesh(&self) -> &str {
        &self.mesh
    }

    pub fn pair_port(&self) -> u16 {
        self.cfg.pair_port
    }

    pub fn key(&self) -> &str {
        &self.cfg.ident.key
    }

    /// The addresses this node also sends its hello to by unicast. Entries that are not LAN IPv4
    /// addresses are skipped, and so is this node's own address.
    pub fn set_peers(&self, peers: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for p in peers {
            match lan_peer(p) {
                None => log::info!(
                    "lan: peer {} skipped: hellos go to LAN IPv4 addresses only",
                    p.chars().take(64).collect::<String>()
                ),
                Some(a) => {
                    if !out.contains(&a)
                        && self.dest(&a)
                            != Some(SocketAddr::new(self.host_ip(), self.cfg.hello_port))
                    {
                        out.push(a);
                    }
                }
            }
        }
        out.truncate(MAX_PEERS);
        self.inner.lock().unwrap().peers = out.clone();
        out
    }

    pub fn peers(&self) -> Vec<String> {
        self.inner.lock().unwrap().peers.clone()
    }

    fn host_ip(&self) -> IpAddr {
        self.cfg
            .host
            .parse()
            .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
    }

    fn dest(&self, peer: &str) -> Option<SocketAddr> {
        let (h, p) = match peer.split_once(':') {
            Some((h, p)) => (h, p.parse().ok()?),
            None => (peer, self.cfg.hello_port),
        };
        Some(SocketAddr::new(h.parse().ok()?, p))
    }

    fn mine(&self) -> Mine {
        Mine {
            key: self.cfg.ident.key.clone(),
            mesh: self.mesh.clone(),
            n: self.hooks.members().max(1),
            name: self.cfg.name.clone(),
            model: self.cfg.model.clone(),
        }
    }

    async fn hello_loop(self: Arc<Self>) {
        loop {
            let quiet = {
                let i = self.inner.lock().unwrap();
                i.joined.is_some() || i.hidden
            };
            if !quiet {
                let m = self.mine();
                let data = make_hello(
                    &self.cfg.ident,
                    &m.mesh,
                    m.n,
                    &self.cfg.host,
                    self.cfg.pair_port,
                    &self.cfg.name,
                    now_s(),
                );
                match self
                    .send
                    .send_to(
                        &data,
                        SocketAddr::new(IpAddr::V4(self.cfg.group), self.cfg.hello_port),
                    )
                    .await
                {
                    Err(e) => self.send_failed(&e),
                    Ok(_) => {
                        let mut i = self.inner.lock().unwrap();
                        i.sent += 1;
                        if i.failing {
                            i.failing = false;
                            log::info!("lan: hellos are sent again");
                        }
                    }
                }
                // and by unicast to each peer: some routers drop multicast between clients
                for dest in self.peers().iter().filter_map(|p| self.dest(p)) {
                    if let Err(e) = self.send.send_to(&data, dest).await {
                        log::debug!("lan: hello to {} not sent: {e}", dest.ip());
                    }
                }
            }
            self.expire();
            let fast = {
                let (i, now) = (self.inner.lock().unwrap(), now_s());
                now - i.started < self.cfg.timing.fast_for || now < i.fast_until
            };
            let wait = if fast {
                self.cfg.timing.hello_fast
            } else {
                self.cfg.timing.hello_slow
            };
            let _ = tokio::time::timeout(wait, self.hello_now.notified()).await;
        }
    }

    /// Warn the first time a hello cannot be sent and whenever the error changes.
    fn send_failed(&self, e: &std::io::Error) {
        let mut i = self.inner.lock().unwrap();
        let errno = e.raw_os_error();
        let same = i.send_error.as_ref().is_some_and(|s| {
            s.get("errno") == Some(&json!(errno)) && s.get("error") == Some(&json!(e.to_string()))
        });
        i.send_error = Some(
            json!({"errno": errno, "error": e.to_string(), "hint": send_hint(e), "at": now_s() as i64}),
        );
        i.failing = true;
        if same {
            log::debug!("lan: hello not sent: {e}");
        } else {
            log::warn!(
                "lan: hello not sent to {}:{} ({e}). {}",
                self.cfg.group,
                self.cfg.hello_port,
                send_hint(e)
            );
        }
    }

    fn on_hello(self: Arc<Self>, data: &[u8], from: SocketAddr) {
        if !lan_address(from.ip()) {
            return; // a unicast hello can come from anywhere the port is open
        }
        let now = now_s();
        let h = read_hello(data, now);
        let mut i = self.inner.lock().unwrap();
        if let Some(h) = &h {
            if h.key != self.cfg.ident.key {
                i.heard += 1; // any other node, this mesh's too: we are not alone
                i.last_heard = now;
            }
        }
        let Some(mut h) = h else { return };
        if h.key == self.cfg.ident.key {
            return;
        }
        if !from.ip().is_loopback() {
            // dial the address the hello came from, never the one it names: a hello cannot send
            // this node to a third host
            h.host = from.ip().to_string();
        }
        let key = h.key.clone();
        i.found.retain(|_, f| now - f.last <= FOUND_KEEP_S);
        let Inner { failed, found, .. } = &mut *i;
        failed.retain(|k, _| found.contains_key(k));
        let free = i.found.get(&key).map_or(now, |f| f.free);
        match i.found.get(&key) {
            Some(f) if h.t <= f.hello.t => return, // a copy: the unicast twin, or a replay
            None if i.found.len() >= MAX_FOUND => {}
            _ => {
                let f = Found {
                    hello: h.clone(),
                    last: now,
                    free,
                };
                i.found.insert(key.clone(), f);
            }
        }
        if h.mesh == self.mesh
            || i.joined.is_some()
            || i.denied.get(&key).is_some_and(|t| *t > now)
            || i.busy.contains(&key)
            || i.cooldown.get(&key).is_some_and(|t| *t > now)
        {
            if let Some(f) = i.found.get_mut(&key) {
                f.free = now;
            }
            return;
        }
        if i.hidden {
            // nobody hears a hidden node, so it dials whatever the keys, but only its own account's devices
            i.cooldown.insert(key, now + RETRY_S);
            drop(i);
            let lm = self.clone();
            let t = tokio::spawn(async move {
                if lm.hooks.account(&h.key).await.same && lm.take_dial(&h.key) {
                    let _ = lm.dial(h).await;
                }
            });
            self.track(t);
            return;
        }
        // The lower key dials. The higher one waits, so both don't call at once, and dials only when no
        // call came: each end refuses a second call while one is under way (`run`), so one stays.
        if self.cfg.ident.key > key && now - free < self.cfg.timing.dial_back {
            return;
        }
        drop(i);
        if !self.take_dial(&key) {
            return;
        }
        let lm = self.clone();
        let t = tokio::spawn(async move {
            let _ = lm.dial(h).await; // the log has why
        });
        self.track(t);
    }

    /// Mark a peer as being dialed. False when it already is, or too many are: a flood of fresh
    /// keys cannot exhaust sockets.
    fn take_dial(&self, key: &str) -> bool {
        let mut i = self.inner.lock().unwrap();
        i.busy.len() < MAX_DIALS && i.busy.insert(key.to_string())
    }

    /// Say hello now and quickly for a while, so the devices this owner looks for see this one too.
    pub fn search(&self) {
        self.inner.lock().unwrap().fast_until = now_s() + SEARCH_S;
        self.hello_now.notify_one();
    }

    pub fn hide(&self, hidden: bool) {
        self.inner.lock().unwrap().hidden = hidden;
        if !hidden {
            self.search();
        }
    }

    /// The owner picked a found device: open a request with it now, whichever key is lower and
    /// whatever was refused or timed out here before. Nothing is linked until both owners approve.
    pub fn link(self: &Arc<Self>, key: &str) -> Result<(), String> {
        let h = {
            let mut i = self.inner.lock().unwrap();
            if i.joined.is_some() {
                return Err("This device is restarting. Try again in a minute.".into());
            }
            let now = now_s();
            let Some(f) = i.found.get(key).filter(|f| now - f.last <= FOUND_S) else {
                return Err(
                    "That device can't be seen any more. Check that Mybrahma is open on it.".into(),
                );
            };
            let h = f.hello.clone();
            if i.busy.contains(key) {
                return Ok(()); // already being asked
            }
            if i.open_requests() >= MAX_REQUESTS {
                return Err("Too many requests are waiting. Answer those first.".into());
            }
            i.denied.remove(key);
            h
        };
        let lm = self.clone();
        let t = tokio::spawn(async move { lm.link_dial(h).await });
        self.track(t);
        Ok(())
    }

    /// Two owners may press Link at once and each node refuse the other's call as busy: try again
    /// after a random moment, unless a request is open by then.
    async fn link_dial(self: Arc<Self>, h: Hello) {
        let since = now_s();
        for n in 0..LINK_TRIES {
            if n > 0 {
                let ms = 300 + rand::random::<u64>() % 1200;
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
            if !self.take_dial(&h.key) || self.clone().dial(h.clone()).await.is_ok() {
                return;
            }
            let asked = |i: &Inner| {
                let mut r = i.requests.values();
                r.any(|r| r.peer.key == h.key && r.since >= since)
            };
            if asked(&self.inner.lock().unwrap()) {
                return; // it was asked, and that request says how it ended
            }
        }
        let peer = PeerInfo {
            key: h.key,
            mesh: h.mesh,
            n: h.n,
            name: h.name,
            model: Model::clean(None),
        };
        self.note(
            &peer,
            &h.host,
            "failed",
            "it did not answer. Check that Mybrahma is open on it, or start from that device",
        );
    }

    async fn dial(self: Arc<Self>, h: Hello) -> Result<(), HandshakeError> {
        let key = h.key.clone();
        let r = self.clone().call(h).await;
        if let Err(e) = &r {
            let mut i = self.inner.lock().unwrap();
            let f = i.failed.entry(key).or_default();
            *f = (f.0 + 1, e.0.clone());
        }
        r
    }

    async fn call(self: Arc<Self>, h: Hello) -> Result<(), HandshakeError> {
        let addr = format!("{}:{}", h.host, h.port);
        let s = match tokio::time::timeout(self.cfg.timing.step, TcpStream::connect(&addr)).await {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => {
                log::info!(
                    "lan: could not reach {} at {addr} ({e})",
                    titled(&h.name, &h.key)
                );
                self.done(&h.key);
                return err(NO_CALL);
            }
            Err(_) => {
                log::info!(
                    "lan: could not reach {} at {addr} (timed out)",
                    titled(&h.name, &h.key)
                );
                self.done(&h.key);
                return err(NO_CALL);
            }
        };
        self.run(s, true, h.host.clone(), Some(h.key.clone())).await
    }

    async fn inbound(self: Arc<Self>, s: TcpStream, from: SocketAddr) {
        let now = now_s();
        let addr = from.ip();
        if !lan_address(addr) {
            return; // the handshake port answers this network only
        }
        {
            let mut i = self.inner.lock().unwrap();
            i.inbound.retain(|(t, _)| now - t < 60.0);
            if i.inbound.len() >= MAX_INBOUND_PER_MIN
                || i.inbound.iter().filter(|(_, a)| *a == addr).count()
                    >= MAX_INBOUND_PER_IP_PER_MIN
                || i.joined.is_some()
                || i.hidden
            {
                return;
            }
            i.inbound.push((now, addr));
        }
        let _ = self.run(s, false, addr.to_string(), None).await;
    }

    async fn run(
        self: &Arc<Self>,
        s: TcpStream,
        initiator: bool,
        host: String,
        expect: Option<String>,
    ) -> Result<(), HandshakeError> {
        let mut key = expect.clone();
        let mut owned = initiator; // the dialer marked the peer busy in on_hello
        let r = async {
            let (r, w) = lines(s);
            let mut sess = handshake(
                r,
                w,
                &self.cfg.ident,
                &self.mine(),
                initiator,
                self.cfg.timing.step,
            )
            .await?;
            if expect.as_ref().is_some_and(|e| *e != sess.peer.key) {
                return err("the node that answered is not the one that said hello");
            }
            key = Some(sess.peer.key.clone());
            if !initiator {
                let mut i = self.inner.lock().unwrap();
                if i.busy.contains(&sess.peer.key)
                    || i.denied.get(&sess.peer.key).is_some_and(|t| *t > now_s())
                {
                    return err("already talking to that node, or it was denied");
                }
                i.busy.insert(sess.peer.key.clone());
                owned = true;
            }
            sess.host = host.clone();
            self.decide_session(sess).await
        }
        .await;
        if let Err(e) = &r {
            let way = if initiator { "to" } else { "from" };
            log::info!("lan: call {way} {host} ended: {e}");
        }
        if let (Some(k), true) = (key, owned) {
            if r.is_ok() {
                self.inner.lock().unwrap().failed.remove(&k); // whichever side called
            }
            self.done(&k);
        }
        r
    }

    async fn decide_session(self: &Arc<Self>, mut s: Session) -> Result<(), HandshakeError> {
        let mine = self.mine();
        let account = self.hooks.account(&s.peer.key).await;
        s.w.send(
            &json!({"t": "trust", "same_account": account.same, "activated": account.activated}),
        )
        .await?;
        let their = s.r.recv(self.cfg.timing.step).await;
        let their = their.map_err(closed_means(REFUSED))?;
        if their.get("t").and_then(Value::as_str) != Some("trust") {
            return err("expected the trust message");
        }
        let one_mesh = s.peer.mesh == self.mesh; // a hello raced a merge, or the owner asked to link
        if account.same && their.get("same_account") == Some(&json!(true)) {
            if one_mesh {
                return Ok(());
            }
            let note = models_note(&self.cfg.model, &s.peer.model, &s.peer.title());
            if let Some(n) = &note {
                log::warn!("lan: {n}");
            }
            self.merge_noted(&mut s, &mine, Link::No).await?; // only a finished merge is "joined"
            let why = match note {
                Some(n) => format!("same Mybrahma account: joined with no approval. {n}"),
                None => "same Mybrahma account: joined with no approval".to_string(),
            };
            self.note(&s.peer, &s.host, "joined", &why);
            return Ok(());
        }
        let link = match (
            account.activated,
            their.get("activated").and_then(Value::as_bool),
        ) {
            (true, Some(false)) => Link::Give,
            (false, Some(true)) => Link::Take,
            _ => Link::No,
        };
        if one_mesh && link == Link::No {
            if s.initiator {
                self.note(
                    &s.peer,
                    &s.host,
                    "not changed",
                    "it already shares work with this device, and there is no account to add either to",
                );
            }
            return Ok(());
        }
        self.ask(s, &mine, link).await
    }

    /// Both owners approve, each on their own node, or nothing happens.
    async fn ask(
        self: &Arc<Self>,
        s: Session,
        mine: &Mine,
        link: Link,
    ) -> Result<(), HandshakeError> {
        let ttl = self.cfg.timing.request_ttl;
        let Session {
            peer,
            code,
            r,
            mut w,
            initiator,
            host,
        } = s;
        let (tx, mut rx) = tokio::sync::oneshot::channel::<bool>();
        let id = hex::encode(rand::random::<[u8; 6]>());
        let since = now_s();
        let we_join = peer.mesh != self.mesh && !keeps(mine, &peer, link);
        let note = models_note(&self.cfg.model, &peer.model, &peer.title());
        let full = {
            let mut i = self.inner.lock().unwrap();
            let open = i.open_requests();
            if open < MAX_REQUESTS {
                i.requests.insert(
                    id.clone(),
                    Request {
                        peer: peer.clone(),
                        host: host.clone(),
                        code: code.clone(),
                        since,
                        decide: Some(tx),
                        state: "waiting",
                        peer_ok: false,
                        we_join,
                        link,
                        note: note.clone(),
                    },
                );
            }
            open >= MAX_REQUESTS
        };
        if full {
            w.send(&json!({"t": "decision", "ok": false, "why": "busy"}))
                .await?;
            return err("too many open join requests");
        }
        log::warn!(
            "lan: {} ({host}) asks to join ({}): code {code}. Approve on both nodes: Settings, or brahma lan approve {id}{}",
            peer.title(),
            if we_join { "this node would move into theirs" } else { "it would join this node's mesh" },
            note.as_ref().map(|n| format!(". {n}")).unwrap_or_default()
        );
        let set = |state: &'static str| {
            if let Some(r) = self.inner.lock().unwrap().requests.get_mut(&id) {
                r.state = state;
            }
        };
        let deadline = since + ttl;
        let mut local: Option<bool> = None;
        let mut peer_ok = false;
        let mut reader: Option<LineReader> = None;
        let peer_msg = async move {
            let mut r = r;
            let m = r.recv(Duration::from_secs_f64(ttl.max(0.001))).await;
            (m, r)
        };
        tokio::pin!(peer_msg);
        let outcome: Result<&'static str, HandshakeError> = 'wait: loop {
            if local == Some(true) && peer_ok {
                break 'wait Ok("merge");
            }
            let left = (deadline - now_s()).max(0.0);
            tokio::select! {
                d = &mut rx, if local.is_none() => {
                    let ok = d.unwrap_or(false);
                    local = Some(ok);
                    if let Err(e) = w.send(&json!({"t": "decision", "ok": ok})).await {
                        break 'wait Err(e);
                    }
                    if !ok {
                        set("declined");
                        self.inner.lock().unwrap().denied.insert(peer.key.clone(), now_s() + DENY_TTL_S);
                        break 'wait Ok("declined here");
                    }
                    set("approved here");
                }
                (m, rd) = &mut peer_msg, if !peer_ok => {
                    reader = Some(rd);
                    let m = match m {
                        Ok(m) => m,
                        // the other node's wait can end first and close the connection just before
                        // ours does: that is this request expiring too
                        Err(_) if deadline - now_s() <= 2.0f64.min(ttl / 2.0) => break 'wait Ok("expired"),
                        Err(e) => break 'wait Err(e),
                    };
                    if m.get("t").and_then(Value::as_str) != Some("decision") {
                        break 'wait err("expected a decision");
                    }
                    let ok = m.get("ok").is_some_and(|v| truthy(Some(v)));
                    if !ok && m.get("why").and_then(Value::as_str) == Some("busy") {
                        // nobody declined: ask again soon
                        set("failed");
                        self.inner.lock().unwrap().cooldown.insert(peer.key.clone(), now_s() + BUSY_RETRY_S);
                        break 'wait Ok("busy");
                    }
                    if !ok {
                        // that owner's no: this node does not ask again for a day, but it still
                        // answers if they change their mind and start from there
                        set("declined");
                        self.inner.lock().unwrap().cooldown.insert(peer.key.clone(), now_s() + DENY_TTL_S);
                        break 'wait Ok("declined there");
                    }
                    peer_ok = true;
                    if let Some(r) = self.inner.lock().unwrap().requests.get_mut(&id) {
                        r.peer_ok = true;
                    }
                }
                _ = tokio::time::sleep(Duration::from_secs_f64(left)) => break 'wait Ok("expired"),
            }
        };
        let outcome = match outcome {
            Ok(o) => o,
            Err(e) => {
                set("failed");
                return Err(e);
            }
        };
        match outcome {
            "declined here" => self.note(&peer, &host, "declined", "refused on this device"),
            "declined there" => self.note(&peer, &host, "declined", "refused on the other device"),
            "busy" => self.note(&peer, &host, "failed", "it is busy with other requests"),
            "expired" => {
                set("expired");
                self.inner
                    .lock()
                    .unwrap()
                    .cooldown
                    .insert(peer.key.clone(), now_s() + EXPIRED_RETRY_S);
                self.note(
                    &peer,
                    &host,
                    "expired",
                    "not approved on both devices in time",
                );
            }
            _ => {
                let r = reader.expect("the peer's decision was read");
                let mut s = Session {
                    peer,
                    code,
                    r,
                    w,
                    initiator,
                    host,
                };
                match self.approved(&mut s, mine, link).await {
                    Ok(()) => {
                        set("joined");
                        let (outcome, why) = match link {
                            Link::Give => ("linked", "it is on your Mybrahma account now"),
                            Link::Take => ("linked", "this device is on its Mybrahma account now"),
                            Link::No => ("joined", "approved on both devices"),
                        };
                        self.note(&s.peer, &s.host, outcome, why);
                    }
                    Err(e) => {
                        set("failed");
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }

    /// Both owners approved: link the new device to the account, then make the two meshes one.
    async fn approved(
        self: &Arc<Self>,
        s: &mut Session,
        mine: &Mine,
        link: Link,
    ) -> Result<(), HandshakeError> {
        let linked = match link {
            Link::Give => self.give(s).await,
            Link::Take => self.take(s).await,
            Link::No => Ok(()),
        };
        if let Err(why) = linked {
            self.note(&s.peer, &s.host, "failed", &why);
            return Err(HandshakeError(why));
        }
        if s.peer.mesh == self.mesh {
            return Ok(());
        }
        self.merge_noted(s, mine, link).await
    }

    /// The activated side: a pairing token for the other's key, only now and only inside the session.
    async fn give(self: &Arc<Self>, s: &mut Session) -> Result<(), String> {
        const LOST: &str = "the connection to it was lost before it was linked";
        let token = match self.hooks.link_token(&s.peer.key).await {
            Ok(t) => t,
            Err(why) => {
                let _ = s.w.send(&json!({"t": "link"})).await;
                return Err(why);
            }
        };
        let sent = s.w.send(&json!({"t": "link", "token": token})).await;
        sent.map_err(|_| LOST.to_string())?;
        let r = s.r.recv(self.cfg.timing.link).await;
        let r = r.map_err(|_| LOST.to_string())?;
        if r.get("t").and_then(Value::as_str) != Some("linked") || r.get("ok") != Some(&json!(true))
        {
            return Err(clean_text(r.get("why"), "it could not be linked", 200));
        }
        self.hooks.linked();
        Ok(())
    }

    /// The new side: pair with the token and say how it went.
    async fn take(self: &Arc<Self>, s: &mut Session) -> Result<(), String> {
        let m = s.r.recv(self.cfg.timing.link).await;
        let m = m.map_err(|_| "the connection to it was lost before this device was linked")?;
        let token = match (m.get("t").and_then(Value::as_str), m.get("token")) {
            (Some("link"), Some(Value::String(t))) => t.clone(),
            _ => return Err("it could not make a pairing code. See that device".into()),
        };
        let paired = self.hooks.pair(&token).await;
        let said = match &paired {
            Ok(()) => json!({"t": "linked", "ok": true}),
            Err(why) => json!({"t": "linked", "ok": false, "why": why}),
        };
        let _ = s.w.send(&said).await; // paired or not, that stands: a lost answer shows in the merge
        paired
    }

    async fn merge_noted(
        self: &Arc<Self>,
        s: &mut Session,
        mine: &Mine,
        link: Link,
    ) -> Result<(), HandshakeError> {
        let r = self.merge(s, mine, link).await;
        if r.is_err() {
            self.note(
                &s.peer,
                &s.host,
                "failed",
                "the mesh key exchange did not finish",
            );
        }
        r
    }

    async fn merge(
        self: &Arc<Self>,
        s: &mut Session,
        mine: &Mine,
        link: Link,
    ) -> Result<(), HandshakeError> {
        if keeps(mine, &s.peer, link) {
            // the joiner stays a coordinator only if nobody in this mesh coordinates its model yet
            let coordinated = self.hooks.coordinates(s.peer.model.id.as_deref());
            s.w.send(
                &json!({"t": "key", "mesh_key": self.cfg.mesh_key, "coordinated": coordinated}),
            )
            .await?;
            let done = s.r.recv(self.cfg.timing.step).await?;
            if done.get("t").and_then(Value::as_str) != Some("done") {
                return err("the other node did not take the mesh key");
            }
            log::warn!("lan: {} joined this node's mesh", s.peer.title());
        } else {
            let m = s.r.recv(self.cfg.timing.step).await?;
            let new_key = match m.get("mesh_key") {
                Some(Value::String(k)) if (16..=256).contains(&k.chars().count()) => k.clone(),
                _ => return err("expected the mesh key"),
            };
            if m.get("t").and_then(Value::as_str) != Some("key") {
                return err("expected the mesh key");
            }
            // saved first: "done" means this node really took it
            if let Err(e) = self
                .hooks
                .apply_key(&new_key, m.get("coordinated") == Some(&json!(true)))
                .await
            {
                log::warn!("lan: could not take {}'s mesh key: {e}", s.peer.title());
                s.w.send(&json!({"t": "failed"})).await?;
                return err("could not save the new mesh key");
            }
            self.inner.lock().unwrap().joined = Some(s.peer.key.clone());
            s.w.send(&json!({"t": "done"})).await?;
            log::warn!(
                "lan: joining {}'s mesh; restarting with its mesh key",
                s.peer.title()
            );
        }
        Ok(())
    }

    // -- requests and bookkeeping -----------------------------------------------------------------

    /// The owner approves or denies a waiting request. -> (whether it was waiting, whether the
    /// other node had approved already).
    pub fn decide(&self, id: &str, ok: bool) -> (bool, bool) {
        let mut i = self.inner.lock().unwrap();
        let Some(r) = i.requests.get_mut(id) else {
            return (false, false);
        };
        let there = r.peer_ok;
        if r.state != "waiting" {
            return (false, there);
        }
        match r.decide.take() {
            Some(tx) => (tx.send(ok).is_ok(), there),
            None => (false, there),
        }
    }

    pub fn pending(&self) -> Vec<Value> {
        let now = now_s();
        let ttl = self.cfg.timing.request_ttl;
        let i = self.inner.lock().unwrap();
        i.requests
            .iter()
            .filter(|(_, r)| matches!(r.state, "waiting" | "approved here"))
            .map(|(id, r)| {
                json!({"id": id, "title": r.peer.title(), "key": r.peer.key.chars().take(16).collect::<String>(),
                       "host": r.host, "code": r.code, "state": r.state, "approved_there": r.peer_ok,
                       "model": r.peer.model.name, "models_note": r.note, "we_join": r.we_join,
                       "link": r.link.json(),
                       "expires_in_s": (r.since + ttl - now).max(0.0) as i64})
            })
            .collect()
    }

    /// The devices heard lately. Being on this list links nothing.
    pub fn found(&self) -> Vec<Value> {
        let now = now_s();
        let i = self.inner.lock().unwrap();
        let mut out: Vec<&Found> = i.found.values().collect();
        out.retain(|f| now - f.last <= FOUND_S);
        out.sort_by(|a, b| (&a.hello.name, &a.hello.key).cmp(&(&b.hello.name, &b.hello.key)));
        out.iter()
            .map(|f| {
                let same = f.hello.mesh == self.mesh;
                let failed = i.failed.get(&f.hello.key).filter(|_| !same);
                json!({"key": f.hello.key, "name": f.hello.name, "title": titled(&f.hello.name, &f.hello.key), "host": f.hello.host,
                       "same_mesh": same, "tries": failed.map_or(0, |f| f.0),
                       "why": failed.map(|f| &f.1)})
            })
            .collect()
    }

    pub fn status(&self) -> Value {
        let (recent, joined, peers, hidden) = {
            let i = self.inner.lock().unwrap();
            let n = i.history.len();
            (
                i.history[n.saturating_sub(10)..].to_vec(),
                i.joined.is_some(),
                i.peers.clone(),
                i.hidden,
            )
        };
        json!({"on": true, "mesh": self.mesh, "members": self.hooks.members().max(1), "title": titled(&self.cfg.name, &self.cfg.ident.key),
               "requests": self.pending(), "recent": recent, "joined": joined, "peers": peers,
               "found": self.found(), "hidden": hidden,
               "hellos": self.hellos(), "model": self.cfg.model.name})
    }

    /// Hellos sent, the last send error, hellos heard from other nodes, and a hint when this node
    /// has sent fine for QUIET_S and heard nobody: the router may block multicast.
    pub fn hellos(&self) -> Value {
        let now = now_s();
        let i = self.inner.lock().unwrap();
        let quiet_since = if i.last_heard > 0.0 {
            i.last_heard
        } else {
            i.started
        };
        let hint = if i.failing && i.send_error.is_some() {
            i.send_error
                .as_ref()
                .and_then(|e| e.get("hint"))
                .cloned()
                .unwrap_or(Value::Null)
        } else if i.sent > 0 && i.started > 0.0 && now - quiet_since >= QUIET_S {
            json!(format!(
                "No hellos from other Brahma machines in {} minutes. If there are others on this network, your \
                 router may block multicast: add each machine by its IP address on the other one, brahma lan peer add IP",
                ((now - quiet_since) / 60.0) as i64
            ))
        } else {
            Value::Null
        };
        json!({"sent": i.sent, "failing": i.failing, "last_error": i.send_error, "heard": i.heard,
               "last_heard_s": if i.last_heard > 0.0 { json!((now - i.last_heard) as i64) } else { Value::Null },
               "hint": hint})
    }

    fn note(&self, peer: &PeerInfo, host: &str, outcome: &str, why: &str) {
        let mut i = self.inner.lock().unwrap();
        i.history.push(json!({"title": peer.title(), "key": peer.key.chars().take(16).collect::<String>(),
                              "host": host, "model": peer.model.name, "outcome": outcome, "why": why,
                              "at": now_s() as i64}));
        let n = i.history.len();
        if n > 50 {
            i.history.drain(..n - 50);
        }
    }

    fn done(&self, key: &str) {
        let mut i = self.inner.lock().unwrap();
        i.busy.remove(key);
        let t = now_s() + RETRY_S;
        let c = i.cooldown.entry(key.to_string()).or_insert(0.0);
        *c = c.max(t);
    }

    fn expire(&self) {
        let now = now_s();
        let ttl = self.cfg.timing.request_ttl;
        let mut i = self.inner.lock().unwrap();
        i.requests
            .retain(|_, r| matches!(r.state, "waiting" | "approved here") || now - r.since <= ttl);
        i.denied.retain(|_, t| *t > now);
        i.cooldown.retain(|_, t| *t > now);
    }

    /// Test and status hooks.
    pub fn joined(&self) -> bool {
        self.inner.lock().unwrap().joined.is_some()
    }

    pub fn history(&self) -> Vec<Value> {
        self.inner.lock().unwrap().history.clone()
    }

    pub fn denied(&self, key: &str) -> bool {
        self.inner
            .lock()
            .unwrap()
            .denied
            .get(key)
            .is_some_and(|t| *t > now_s())
    }

    pub fn cooling(&self, key: &str) -> Option<f64> {
        self.inner
            .lock()
            .unwrap()
            .cooldown
            .get(key)
            .map(|t| t - now_s())
    }

    pub fn busy_count(&self) -> usize {
        self.inner.lock().unwrap().busy.len()
    }

    pub fn heard(&self) -> u64 {
        self.inner.lock().unwrap().heard
    }

    /// A hello as if it arrived from `from` (tests).
    pub fn hear(self: &Arc<Self>, data: &[u8], from: SocketAddr) {
        self.clone().on_hello(data, from)
    }
}

impl Drop for LanMesh {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The node's own name when Mybrahma gives none (BRAHMA_NODE_NAME, else the host name), cleaned.
pub fn default_name(given: Option<&str>) -> String {
    clean_name(given.map(|s| json!(s)).as_ref(), "a Brahma node")
}
