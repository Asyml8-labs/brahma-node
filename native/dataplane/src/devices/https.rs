// SPDX-License-Identifier: AGPL-3.0-only
//! Node HTTPS names (docs/node-https.md): a name and a publicly trusted certificate for the
//! devices hub's secure port.
//!
//! Each node gets `<label>.<domain>`, where the label is a hash of its Ed25519 identity key. The
//! node publishes its LAN addresses for that name and gets a certificate for it through the
//! mothership's `node-dns` and `node-cert` Edge Functions, signing each request with its identity
//! key. The mothership holds the ACME account and answers Let's Encrypt's DNS-01 challenge; the
//! node speaks no ACME itself except the public, unauthenticated Renewal Information (ARI, RFC
//! 9773) GET for its current certificate. The TLS key is ECDSA P-256, made here, a new one for
//! each certificate, and never sent anywhere. Everything here is optional: when it fails, the
//! plain page and the native apps work as before, and the failure is kept in `state.json` for
//! `brahma device https` and the page.
//!
//! Files, in `<home>/https/`: `key.pem` (0600) and `cert.pem` (the chain, leaf first), which the
//! hub loads; `key.next.pem` while a renewal is in flight; `state.json`. The running node's loop
//! and `brahma-expertd https --renew` (the CLI) share them: each picks up the other's
//! `state.json` when its text changes.

use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::net;
use crate::lanmesh::Identity;

pub const DEFAULT_DOMAIN: &str = "node.example";
pub const LABEL_CHARS: usize = 26;
pub const MAX_PER_FAMILY: usize = 4;
pub const DIR: &str = "https";
/// the secure port is the devices port + 1 (47181 by default)
pub const TLS_PORT_OFFSET: u16 = 1;
pub const DNS_REFRESH_S: f64 = 24.0 * 3600.0;
pub const ADDRESS_CHECK_S: f64 = 60.0;
pub const ARI_MIN_S: f64 = 3600.0;
pub const ARI_MAX_S: f64 = 24.0 * 3600.0;
pub const ARI_DEFAULT_S: f64 = 6.0 * 3600.0;
pub const RETRY_FIRST_S: f64 = 15.0 * 60.0;
pub const RETRY_MAX_S: f64 = 6.0 * 3600.0;
pub const NO_ADDRESS: &str = "this node has no private LAN address to publish";
/// node-cert may take up to 120 s on the mothership
pub const TIMEOUT: Duration = Duration::from_secs(150);
const ARI_TIMEOUT: Duration = Duration::from_secs(20);

pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// -- names -------------------------------------------------------------------------------------

fn base32_lower(b: &[u8]) -> String {
    const A: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut out = String::new();
    let (mut acc, mut bits) = (0u32, 0u32);
    for &x in b {
        acc = (acc << 8) | x as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(A[((acc >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(A[((acc << (5 - bits)) & 31) as usize] as char);
    }
    out
}

/// base32(SHA-256(raw 32-byte Ed25519 public key)).lower()[:26]
pub fn label(pubkey: &[u8]) -> Result<String, String> {
    if pubkey.len() != 32 {
        return Err("public key must be 32 bytes".into());
    }
    let mut s = base32_lower(&Sha256::digest(pubkey));
    s.truncate(LABEL_CHARS);
    Ok(s)
}

/// The node domain: `value`, else BRAHMA_NODE_DOMAIN, else the placeholder. Lowercase, no
/// trailing dot.
pub fn node_domain(value: Option<&str>) -> Result<String, String> {
    let env = std::env::var("BRAHMA_NODE_DOMAIN").ok();
    let raw = value
        .filter(|v| !v.is_empty())
        .or(env.as_deref().filter(|v| !v.is_empty()))
        .unwrap_or(DEFAULT_DOMAIN);
    let d = raw.trim().to_lowercase();
    let d = d.trim_end_matches('.').to_string();
    let parts: Vec<&str> = d.split('.').collect();
    let ok = parts.len() >= 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.len() <= 63
                && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && p.bytes().any(|b| b != b'-')
                && !p.starts_with('-')
                && !p.ends_with('-')
        });
    if !ok {
        return Err(format!("not a domain name: {d:?}"));
    }
    Ok(d)
}

// -- addresses ---------------------------------------------------------------------------------

fn in_v4(ip: std::net::Ipv4Addr, net: [u8; 4], bits: u32) -> bool {
    let m = if bits == 0 {
        0
    } else {
        u32::MAX << (32 - bits)
    };
    u32::from(ip) & m == u32::from(std::net::Ipv4Addr::from(net)) & m
}

fn in_v6(ip: std::net::Ipv6Addr, first: u16, bits: u32) -> bool {
    let m = u16::MAX << (16 - bits);
    ip.segments()[0] & m == first & m
}

/// The mothership's rule (docs/node-https.md, "Addresses"): private, link-local, ULA or
/// carrier-grade NAT, written in canonical form (supabase/functions/_shared/node_names.ts).
pub fn allowed_address(s: &str, cgnat: bool) -> bool {
    if s.contains('%') {
        return false;
    }
    let Ok(ip) = s.parse::<IpAddr>() else {
        return false;
    };
    if ip.to_string() != s {
        return false; // leading zeros, uppercase, uncompressed, ...
    }
    match ip {
        IpAddr::V4(v) => {
            in_v4(v, [10, 0, 0, 0], 8)
                || in_v4(v, [172, 16, 0, 0], 12)
                || in_v4(v, [192, 168, 0, 0], 16)
                || in_v4(v, [169, 254, 0, 0], 16)
                || (cgnat && in_v4(v, [100, 64, 0, 0], 10))
        }
        IpAddr::V6(v) => in_v6(v, 0xfc00, 7) || in_v6(v, 0xfe80, 10),
    }
}

#[cfg(unix)]
fn interface_addresses() -> Vec<String> {
    let mut out = Vec::new();
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills `head` with a list we only read, then free with freeifaddrs.
    unsafe {
        if libc::getifaddrs(&mut head) != 0 {
            return out;
        }
        let mut p = head;
        while !p.is_null() {
            let a = (*p).ifa_addr;
            if !a.is_null() {
                match (*a).sa_family as i32 {
                    libc::AF_INET => {
                        let sin = &*(a as *const libc::sockaddr_in);
                        let ip = std::net::Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                        out.push(ip.to_string());
                    }
                    libc::AF_INET6 => {
                        let sin6 = &*(a as *const libc::sockaddr_in6);
                        out.push(std::net::Ipv6Addr::from(sin6.sin6_addr.s6_addr).to_string());
                    }
                    _ => {}
                }
            }
            p = (*p).ifa_next;
        }
        libc::freeifaddrs(head);
    }
    out
}

/// The outbound interfaces' addresses: connecting a UDP socket sends nothing and picks one.
#[cfg(not(unix))]
fn interface_addresses() -> Vec<String> {
    let mut out = Vec::new();
    for (bind, probe) in [("0.0.0.0:0", "10.255.255.255:1"), ("[::]:0", "[fd00::1]:1")] {
        if let Ok(s) = std::net::UdpSocket::bind(bind) {
            if s.connect(probe).is_ok() {
                if let Ok(a) = s.local_addr() {
                    out.push(a.ip().to_string());
                }
            }
        }
    }
    out
}

/// The addresses to publish: private IPv4 and ULA IPv6 of this machine (or only `bind`, when
/// the devices port is bound to one address). fe80:: is left out: a browser cannot use it
/// without a zone. -> (A, AAAA), sorted, at most MAX_PER_FAMILY each.
pub fn lan_addresses(
    bind: Option<&str>,
    found: Option<Vec<String>>,
    cgnat: bool,
) -> (Vec<String>, Vec<String>) {
    let found = match bind {
        Some(b) if !matches!(b, "0.0.0.0" | "::" | "") => vec![b.to_string()],
        _ => found.unwrap_or_else(interface_addresses),
    };
    let (mut a, mut aaaa) = (Vec::new(), Vec::new());
    for s in found {
        let Ok(ip) = s.parse::<IpAddr>() else {
            continue;
        };
        let s = ip.to_string();
        if !allowed_address(&s, cgnat) {
            continue;
        }
        match ip {
            IpAddr::V4(_) => a.push(s),
            IpAddr::V6(v) if !in_v6(v, 0xfe80, 10) => aaaa.push(s),
            IpAddr::V6(_) => {}
        }
    }
    for v in [&mut a, &mut aaaa] {
        v.sort();
        v.dedup();
        v.truncate(MAX_PER_FAMILY);
    }
    (a, aaaa)
}

// -- keys, CSR, certificates -------------------------------------------------------------------

pub fn b64url(b: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(b)
}

/// DER PKCS#10 for exactly `name`: empty subject, one subjectAltName dNSName, signed with
/// ecdsa-with-SHA256.
pub fn make_csr(key: &rcgen::KeyPair, name: &str) -> Result<Vec<u8>, String> {
    let mut p = rcgen::CertificateParams::new(vec![name.to_string()]).map_err(|e| e.to_string())?;
    p.distinguished_name = rcgen::DistinguishedName::new();
    let csr = p.serialize_request(key).map_err(|e| e.to_string())?;
    Ok(csr.der().to_vec())
}

/// The DER certificates of a PEM chain, in order.
pub fn load_chain(pem: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let certs: Vec<Vec<u8>> = pem::parse_many(pem)
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|p| p.tag() == "CERTIFICATE")
        .map(|p| p.into_contents())
        .collect();
    if certs.is_empty() {
        return Err("no certificate in the chain".into());
    }
    Ok(certs)
}

/// What renewal needs from a leaf: (SPKI DER, not before, not after, ARI certificate id).
pub struct Leaf {
    pub spki: Vec<u8>,
    pub not_before: f64,
    pub not_after: f64,
    /// base64url(AKI keyIdentifier) "." base64url(serial as DER INTEGER content)
    pub cert_id: Option<String>,
}

pub fn parse_leaf(der: &[u8]) -> Result<Leaf, String> {
    let (_, c) = x509_parser::parse_x509_certificate(der).map_err(|e| e.to_string())?;
    let aki = c
        .extensions()
        .iter()
        .find_map(|e| match e.parsed_extension() {
            x509_parser::extensions::ParsedExtension::AuthorityKeyIdentifier(a) => {
                a.key_identifier.as_ref().map(|k| k.0.to_vec())
            }
            _ => None,
        });
    Ok(Leaf {
        spki: c.public_key().raw.to_vec(),
        not_before: c.validity().not_before.timestamp() as f64,
        not_after: c.validity().not_after.timestamp() as f64,
        cert_id: aki
            .filter(|k| !k.is_empty())
            .map(|k| format!("{}.{}", b64url(&k), b64url(c.raw_serial()))),
    })
}

/// Write a file only its owner can read, atomically (a temporary file renamed over it).
pub fn write_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension(format!(
        "{}.tmp{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or(""),
        std::process::id()
    ));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp)?;
    f.write_all(data)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)
}

/// The node's identity key (`node.key`, as brahma/identity.py writes it), made on first use.
pub fn load_or_create_identity(home: &Path) -> Result<Identity, String> {
    let path = home.join("node.key");
    if path.exists() {
        return Identity::from_pem_file(&path);
    }
    std::fs::create_dir_all(home).map_err(|e| format!("{}: {e}", home.display()))?;
    // PKCS#8 v1 (the seed only), as brahma/identity.py writes it: its reader refuses ring's v2
    let mut seed = [0u8; 32];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut seed)
        .map_err(|_| "could not make a key".to_string())?;
    let mut doc = hex::decode("302e020100300506032b657004220420").expect("hex");
    doc.extend_from_slice(&seed);
    let pem = pem::encode(&pem::Pem::new("PRIVATE KEY", doc.clone()));
    write_private(&path, pem.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Identity::from_pkcs8(&doc)
}

// -- signed requests ---------------------------------------------------------------------------

/// What the node signs (docs/node-https.md, "Mothership API").
pub fn request_message(func: &str, method: &str, ts: u64, body: &[u8]) -> Vec<u8> {
    format!(
        "mybrahma-request-v1\n{func}\n{}\n{ts}\n{}",
        method.to_uppercase(),
        hex::encode(Sha256::digest(body))
    )
    .into_bytes()
}

/// The mothership refused or could not be reached. `code` is its error code, or "unreachable".
#[derive(Debug, Clone)]
pub struct ApiError {
    pub code: String,
    pub message: String,
    pub status: u16,
    pub body: Value,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

fn describe(code: &str, b: &Value, status: u16) -> String {
    let s = |k: &str| match b.get(k) {
        Some(Value::String(v)) => v.clone(),
        Some(Value::Null) | None => String::new(),
        Some(v) => v.to_string(),
    };
    let mut msg = match code {
        "rate_limited" => "the mothership's limit for this node was reached".to_string(),
        "not_private" => format!(
            "the mothership refused the address {}: it is not a private address",
            s("address")
        ),
        "wrong_name" => format!(
            "the mothership expected the name {}; check BRAHMA_NODE_DOMAIN",
            b.get("expected").and_then(Value::as_str).unwrap_or("?")
        ),
        "invalid_csr" => format!(
            "the mothership refused the certificate request: {}",
            s("detail")
        ),
        "acme_error" => format!("the certificate authority refused: {}", s("detail")),
        "dns_error" => "the mothership's DNS provider failed".to_string(),
        "timeout" => "the certificate took too long; the node will try again".to_string(),
        "not_configured" => "the mothership is not set up for node names yet".to_string(),
        "clock_skew" => "this machine's clock is more than 5 minutes off".to_string(),
        "bad_signature" => "the mothership did not accept this node's signature".to_string(),
        "replayed" => "the mothership saw this request already".to_string(),
        _ => format!("the mothership answered {status} {code}"),
    };
    if code == "rate_limited" {
        if let Some(r) = retry_after(b) {
            msg += &format!("; next try in {} s", r as i64);
        }
    }
    msg
}

/// The body's `retry_after`, in seconds, when it gives a positive one.
fn retry_after(b: &Value) -> Option<f64> {
    let v = b.get("retry_after")?;
    let x = v
        .as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))?;
    (x > 0.0).then_some(x)
}

/// The two Edge Functions under `base` (e.g. https://<project>.supabase.co/functions/v1).
pub struct NodeApi {
    pub base: String,
    last_ts: Mutex<u64>,
}

impl NodeApi {
    pub fn new(base: &str) -> NodeApi {
        NodeApi {
            base: base.trim_end_matches('/').to_string(),
            last_ts: Mutex::new(0),
        }
    }

    /// Each request's ts is after the last one's.
    fn ts(&self) -> u64 {
        let mut last = self.last_ts.lock().unwrap();
        let ts = (now() as u64).max(*last + 1);
        *last = ts;
        ts
    }

    pub async fn post(
        &self,
        ident: &Identity,
        func: &str,
        payload: &Value,
    ) -> Result<Value, ApiError> {
        let body = serde_json::to_vec(payload).expect("JSON");
        let ts = self.ts();
        let headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("x-brahma-node".to_string(), ident.key.clone()),
            ("x-brahma-ts".to_string(), ts.to_string()),
            (
                "x-brahma-sig".to_string(),
                ident.sign(&request_message(func, "POST", ts, &body)),
            ),
        ];
        let url = format!("{}/{func}", self.base);
        let unreachable = |why: String| ApiError {
            code: "unreachable".into(),
            message: format!("could not reach the mothership: {why}"),
            status: 0,
            body: json!({}),
        };
        let a = net::request("POST", &url, &headers, body, TIMEOUT)
            .await
            .map_err(unreachable)?;
        let parsed: Option<Value> = if a.body.is_empty() {
            Some(json!({}))
        } else {
            serde_json::from_slice(&a.body).ok()
        };
        if a.status >= 400 {
            let b = parsed.filter(Value::is_object).unwrap_or_else(|| json!({}));
            let code = b
                .get("error")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("http_{}", a.status));
            return Err(ApiError {
                message: describe(&code, &b, a.status),
                code,
                status: a.status,
                body: b,
            });
        }
        parsed
            .filter(Value::is_object)
            .ok_or_else(|| unreachable("the answer is not a JSON object".into()))
    }
}

/// ARI: (suggestedWindow, Retry-After), or None when it cannot be had. Public and
/// unauthenticated (RFC 9773).
pub async fn ari_get(url: &str) -> Option<(Option<Value>, Option<String>)> {
    let a = net::request("GET", url, &[], Vec::new(), ARI_TIMEOUT)
        .await
        .ok()?;
    if a.status >= 300 {
        return None;
    }
    let body: Value = if a.body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&a.body).ok()?
    };
    let w = body.get("suggestedWindow");
    let window = match (
        w.and_then(|w| w.get("start")).and_then(Value::as_str),
        w.and_then(|w| w.get("end")).and_then(Value::as_str),
    ) {
        (Some(s), Some(e)) => Some(json!({"start": s, "end": e})),
        _ => None,
    };
    Some((window, a.retry_after))
}

// -- renewal timing ----------------------------------------------------------------------------

fn parse_time(v: Option<&Value>) -> Option<f64> {
    let s = v?.as_str()?;
    let t = time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339).ok()?;
    Some(t.unix_timestamp_nanos() as f64 / 1e9)
}

/// When to renew: a random moment in ARI's suggested window when there is a usable one, else
/// when a third of the lifetime is left. Never after expiry.
pub fn renew_at(not_before: f64, not_after: f64, window: Option<&Value>, rnd: f64) -> f64 {
    if let Some(w) = window {
        if let (Some(start), Some(end)) = (parse_time(w.get("start")), parse_time(w.get("end"))) {
            if start <= end {
                return (start + rnd * (end - start)).min(not_after);
            }
        }
    }
    not_before + (not_after - not_before) * 2.0 / 3.0
}

/// After the n-th failure in a row: 15 min doubling to 6 h, with +-20% jitter.
pub fn retry_delay(failures: u32, rnd: f64) -> f64 {
    let base =
        (RETRY_FIRST_S * 2f64.powi(failures.saturating_sub(1).min(30) as i32)).min(RETRY_MAX_S);
    base * (0.8 + 0.4 * rnd)
}

pub fn ari_interval(retry_after: Option<&str>) -> f64 {
    let v = retry_after
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse::<f64>().unwrap_or(ARI_DEFAULT_S))
        .unwrap_or(ARI_DEFAULT_S);
    v.clamp(ARI_MIN_S, ARI_MAX_S)
}

// -- state -------------------------------------------------------------------------------------

/// `state.json`. Fields in alphabetical order: the file is written with sorted keys.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct State {
    pub a: Vec<String>,
    pub aaaa: Vec<String>,
    pub ari_next: f64,
    pub cert_id: Option<String>,
    pub dns_at: f64,
    pub dns_error: String,
    pub dns_failures: u32,
    /// no node-dns call before this after a failure
    pub dns_next: f64,
    pub domain: String,
    pub failures: u32,
    pub last_attempt: f64,
    /// the last certificate failure, cleared on success
    pub last_error: String,
    /// when the current certificate arrived
    pub last_renewal: f64,
    /// set by the hub when the secure port cannot open
    pub listen_error: String,
    pub name: String,
    pub next_attempt: f64,
    pub not_after: f64,
    pub not_before: f64,
    pub renew_at: f64,
    pub renewal_info: Option<String>,
    pub tls_port: u16,
    pub window: Option<Value>,
}

impl State {
    pub fn load(path: &Path) -> State {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn text(&self) -> String {
        let mut out = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
        self.serialize(&mut ser).expect("JSON");
        String::from_utf8(out).expect("UTF-8")
    }
}

fn utc(t: f64) -> String {
    let fd = time::macros::format_description!("[year]-[month]-[day] [hour]:[minute]");
    time::OffsetDateTime::from_unix_timestamp(t as i64)
        .ok()
        .and_then(|d| d.format(&fd).ok())
        .unwrap_or_else(|| "?".into())
}

fn some_f(x: f64) -> Value {
    if x != 0.0 {
        json!(x)
    } else {
        Value::Null
    }
}

fn some_s(s: &str) -> Value {
    if s.is_empty() {
        Value::Null
    } else {
        json!(s)
    }
}

/// What `brahma device https` and the page show: state (off, pending, ok, expired, error) and a
/// plain message.
pub fn status_of(st: &State, has_cert: bool, now: f64, configured: bool) -> Value {
    let url = (!st.name.is_empty() && st.tls_port != 0)
        .then(|| format!("https://{}:{}", st.name, st.tls_port));
    let mut out = json!({
        "name": st.name, "url": url, "not_after": some_f(st.not_after),
        "last_renewal": some_f(st.last_renewal), "last_error": some_s(&st.last_error),
        "next_attempt": some_f(st.next_attempt), "renew_at": some_f(st.renew_at),
        "a": st.a, "aaaa": st.aaaa, "dns_error": some_s(&st.dns_error),
        "listen_error": some_s(&st.listen_error), "domain": st.domain,
    });
    let (state, message) = if !configured {
        (
            "off",
            "Secure names are off: BRAHMA_NODE_API is not set.".to_string(),
        )
    } else if !st.listen_error.is_empty() {
        (
            "error",
            format!("The secure port could not open: {}", st.listen_error),
        )
    } else if has_cert && st.not_before <= now && now < st.not_after {
        if !st.dns_error.is_empty() && st.a.is_empty() && st.aaaa.is_empty() {
            (
                "error",
                format!("The name has no addresses: {}", st.dns_error),
            )
        } else {
            ("ok", String::new())
        }
    } else if has_cert && now >= st.not_after {
        let why = if st.last_error.is_empty() {
            String::new()
        } else {
            format!(" Last error: {}", st.last_error)
        };
        (
            "expired",
            format!(
                "The secure address's certificate expired on {} UTC. The node keeps trying to renew it.{why}",
                utc(st.not_after)
            ),
        )
    } else if !st.last_error.is_empty() {
        (
            "error",
            format!("The node has no certificate yet: {}", st.last_error),
        )
    } else {
        (
            "pending",
            "The node is getting its certificate.".to_string(),
        )
    };
    out["state"] = json!(state);
    out["message"] = json!(message);
    out
}

/// Where the node's name comes from.
#[derive(Clone, Debug)]
pub struct Config {
    /// where `https/` lives ($BRAHMA_HOME, or the node's devices home)
    pub home: PathBuf,
    /// where `node.key` lives
    pub identity_home: PathBuf,
    /// the Edge Functions base URL; None: secure names are off (status only)
    pub api: Option<String>,
    /// the node domain (None: BRAHMA_NODE_DOMAIN, else the placeholder)
    pub domain: Option<String>,
    pub tls_port: u16,
    /// the devices port's listen address: only it is published when it is one address
    pub bind: Option<String>,
    /// carrier-grade NAT addresses (100.64/10) may be published
    pub cgnat: bool,
}

struct Inner {
    state: State,
    saved: String,
}

/// Keeps the node's name published and its certificate fresh. `run` is the node's loop;
/// `publish` and `renew` also work on their own (`brahma-expertd https --renew`).
pub struct Manager {
    ident: Identity,
    pub api: Option<NodeApi>,
    pub name: String,
    pub tls_port: u16,
    pub cert_path: PathBuf,
    pub key_path: PathBuf,
    next_key_path: PathBuf,
    state_path: PathBuf,
    inner: Mutex<Inner>,
    /// LAN addresses to publish (tests replace it)
    pub addresses: Box<dyn Fn() -> (Vec<String>, Vec<String>) + Send + Sync>,
    /// notified after a new certificate is on disk (the hub reloads its secure port)
    pub new_cert: tokio::sync::Notify,
}

impl Manager {
    pub fn new(cfg: &Config) -> Result<Manager, String> {
        let dir = cfg.home.join(DIR);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let ident = load_or_create_identity(&cfg.identity_home)?;
        let domain = node_domain(cfg.domain.as_deref())?;
        let name = format!(
            "{}.{domain}",
            label(&hex::decode(&ident.key).expect("hex"))?
        );
        let state_path = dir.join("state.json");
        let mut state = State::load(&state_path);
        if state.name != name {
            // a new domain or key: the old certificate is for another name
            state = State {
                name: name.clone(),
                domain,
                ..State::default()
            };
        }
        state.tls_port = cfg.tls_port;
        let (bind, cgnat) = (cfg.bind.clone(), cfg.cgnat);
        let m = Manager {
            ident,
            api: cfg
                .api
                .as_deref()
                .filter(|a| !a.is_empty())
                .map(NodeApi::new),
            name,
            tls_port: cfg.tls_port,
            cert_path: dir.join("cert.pem"),
            key_path: dir.join("key.pem"),
            next_key_path: dir.join("key.next.pem"),
            state_path,
            inner: Mutex::new(Inner {
                state,
                saved: String::new(),
            }),
            addresses: Box::new(move || lan_addresses(bind.as_deref(), None, cgnat)),
            new_cert: tokio::sync::Notify::new(),
        };
        m.save(&mut m.inner.lock().unwrap());
        Ok(m)
    }

    fn save(&self, inner: &mut Inner) {
        let text = inner.state.text();
        let tmp = self.state_path.with_extension("json.tmp");
        if std::fs::write(&tmp, &text).is_ok() && std::fs::rename(&tmp, &self.state_path).is_ok() {
            inner.saved = text;
        } else {
            log::warn!(
                "devices: https: could not write {}",
                self.state_path.display()
            );
        }
    }

    /// Pick up state.json when another process wrote it. The text is compared, not the mtime.
    fn sync(&self, inner: &mut Inner) {
        if let Ok(text) = std::fs::read_to_string(&self.state_path) {
            if text != inner.saved {
                let st: State = serde_json::from_str(&text).unwrap_or_default();
                if st.name == self.name {
                    inner.state = State {
                        tls_port: self.tls_port,
                        ..st
                    };
                }
                inner.saved = text;
            }
        }
    }

    pub fn state(&self) -> State {
        let mut i = self.inner.lock().unwrap();
        self.sync(&mut i);
        i.state.clone()
    }

    fn has_cert_with(&self, st: &State) -> bool {
        self.cert_path.exists() && self.key_path.exists() && st.not_after > 0.0
    }

    pub fn url(&self) -> String {
        format!("https://{}:{}", self.name, self.tls_port)
    }

    pub fn status(&self) -> Value {
        let st = self.state();
        status_of(&st, self.has_cert_with(&st), now(), self.api.is_some())
    }

    /// The hub could not open the secure port (or can again: "").
    pub fn set_listen_error(&self, msg: &str) {
        let mut i = self.inner.lock().unwrap();
        self.sync(&mut i);
        if i.state.listen_error != msg {
            i.state.listen_error = msg.to_string();
            self.save(&mut i);
        }
    }

    /// Send this node's addresses to node-dns when they changed, when forced, or once a day.
    pub async fn publish(&self, force: bool) -> bool {
        let Some(api) = &self.api else {
            return false;
        };
        let (a, aaaa) = (self.addresses)();
        let t = now();
        {
            let mut i = self.inner.lock().unwrap();
            self.sync(&mut i);
            let st = &mut i.state;
            if !force
                && a == st.a
                && aaaa == st.aaaa
                && t - st.dns_at < DNS_REFRESH_S
                && st.dns_error.is_empty()
            {
                return false;
            }
            if a.is_empty() && aaaa.is_empty() {
                if st.dns_error != NO_ADDRESS {
                    st.dns_error = NO_ADDRESS.into();
                    self.save(&mut i);
                }
                return false;
            }
            if !force && t < st.dns_next {
                return false;
            }
        }
        let r = api
            .post(&self.ident, "node-dns", &json!({"a": a, "aaaa": aaaa}))
            .await;
        let mut i = self.inner.lock().unwrap();
        self.sync(&mut i);
        let st = &mut i.state;
        match r {
            Err(e) => {
                st.dns_error = e.message.clone();
                st.dns_failures += 1;
                let wait = if e.code == "rate_limited" {
                    retry_after(&e.body).unwrap_or(0.0)
                } else {
                    0.0
                };
                st.dns_next = t + retry_delay(st.dns_failures, rand::random()).max(wait);
                self.save(&mut i);
                log::warn!("devices: https: address update failed: {e}");
                false
            }
            Ok(r) => {
                let list = |k: &str, dflt: &Vec<String>| -> Vec<String> {
                    r.get(k)
                        .and_then(|v| serde_json::from_value(v.clone()).ok())
                        .unwrap_or_else(|| dflt.clone())
                };
                st.a = list("a", &a);
                st.aaaa = list("aaaa", &aaaa);
                st.dns_at = t;
                st.dns_error.clear();
                st.dns_failures = 0;
                st.dns_next = 0.0;
                self.save(&mut i);
                true
            }
        }
    }

    pub fn due(&self) -> bool {
        let st = self.state();
        let t = now();
        if t < st.next_attempt {
            return false;
        }
        !self.has_cert_with(&st) || t >= st.renew_at
    }

    /// Ask for a certificate now. On success the new pair is on disk and `new_cert` notified.
    pub async fn renew(&self) -> bool {
        let Some(api) = &self.api else {
            return false;
        };
        let t = now();
        let replaces = {
            let mut i = self.inner.lock().unwrap();
            self.sync(&mut i);
            i.state.last_attempt = t;
            let have = self.has_cert_with(&i.state);
            i.state.cert_id.clone().filter(|_| have)
        };
        let got = self.request_cert(api, replaces).await;
        let mut i = self.inner.lock().unwrap();
        self.sync(&mut i);
        let st = &mut i.state;
        st.last_attempt = t;
        let (chain, leaf, r) = match got {
            Ok(x) => x,
            Err(e) => {
                st.failures += 1;
                st.last_error = if e.code == "unusable" {
                    format!("the mothership's reply was not usable: {}", e.message)
                } else {
                    e.message.clone()
                };
                let mut delay = retry_delay(st.failures, rand::random());
                if e.code == "rate_limited" {
                    if let Some(r) = retry_after(&e.body) {
                        delay = delay.max(r);
                    }
                }
                st.next_attempt = t + delay;
                let msg = st.last_error.clone();
                self.save(&mut i);
                let _ = std::fs::remove_file(&self.next_key_path);
                log::warn!(
                    "devices: https: certificate for {} failed: {msg}",
                    self.name
                );
                return false;
            }
        };
        // key first, then its certificate: a changed certificate means both files are new
        let new_cert = self.cert_path.with_extension("pem.new");
        let written = write_private(&new_cert, chain.as_bytes())
            .and_then(|_| std::fs::rename(&self.next_key_path, &self.key_path))
            .and_then(|_| std::fs::rename(&new_cert, &self.cert_path));
        if let Err(e) = written {
            st.failures += 1;
            st.last_error = format!("the certificate could not be saved: {e}");
            st.next_attempt = t + retry_delay(st.failures, rand::random());
            self.save(&mut i);
            return false;
        }
        st.not_before = leaf.not_before;
        st.not_after = leaf.not_after;
        st.cert_id = r
            .get("cert_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or(leaf.cert_id);
        st.renewal_info = r
            .get("renewal_info")
            .and_then(Value::as_str)
            .map(str::to_string);
        st.window = r.get("renewal_window").filter(|v| !v.is_null()).cloned();
        st.renew_at = renew_at(
            leaf.not_before,
            leaf.not_after,
            st.window.as_ref(),
            rand::random(),
        );
        st.ari_next = t + ari_interval(None);
        st.last_renewal = t;
        st.last_error.clear();
        st.failures = 0;
        st.next_attempt = 0.0;
        self.save(&mut i);
        log::info!(
            "devices: https: certificate for {} until {} UTC",
            self.name,
            utc(leaf.not_after)
        );
        self.new_cert.notify_one();
        true
    }

    /// A fresh key, a CSR, node-cert, and the chain checked against the key.
    /// The key waits in key.next.pem. -> (chain PEM, leaf, the reply)
    async fn request_cert(
        &self,
        api: &NodeApi,
        replaces: Option<String>,
    ) -> Result<(String, Leaf, Value), ApiError> {
        let unusable = |m: String| ApiError {
            code: "unusable".into(),
            message: m,
            status: 0,
            body: json!({}),
        };
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)
            .map_err(|e| unusable(e.to_string()))?;
        write_private(&self.next_key_path, key.serialize_pem().as_bytes())
            .map_err(|e| unusable(format!("{}: {e}", self.next_key_path.display())))?;
        let csr = make_csr(&key, &self.name).map_err(unusable)?;
        let mut body = json!({"csr": b64url(&csr)});
        if let Some(r) = replaces {
            body["replaces"] = json!(r);
        }
        let r = api.post(&self.ident, "node-cert", &body).await?;
        let chain = r
            .get("certificate")
            .and_then(Value::as_str)
            .ok_or_else(|| unusable("no certificate".into()))?
            .to_string();
        let certs = load_chain(chain.as_bytes()).map_err(unusable)?;
        let leaf = parse_leaf(&certs[0]).map_err(unusable)?;
        if leaf.spki != key.public_key_der() {
            return Err(ApiError {
                code: "mismatch".into(),
                message: "the mothership returned a certificate for another key".into(),
                status: 0,
                body: json!({}),
            });
        }
        Ok((chain, leaf, r))
    }

    /// Ask the ACME server's renewal info for the current certificate; move renew_at into its
    /// window.
    pub async fn check_ari(&self) {
        let t = now();
        let st = self.state();
        let (Some(info), Some(id)) = (st.renewal_info.clone(), st.cert_id.clone()) else {
            return;
        };
        if t < st.ari_next {
            return;
        }
        let got = ari_get(&format!("{}/{id}", info.trim_end_matches('/'))).await;
        let mut i = self.inner.lock().unwrap();
        self.sync(&mut i);
        let st = &mut i.state;
        match got {
            None => st.ari_next = t + ARI_DEFAULT_S,
            Some((window, retry)) => {
                st.ari_next = t + ari_interval(retry.as_deref());
                if window.is_some() && window != st.window {
                    st.window = window;
                    st.renew_at = renew_at(
                        st.not_before,
                        st.not_after,
                        st.window.as_ref(),
                        rand::random(),
                    );
                }
            }
        }
        self.save(&mut i);
    }

    /// Seconds until the loop has something to do.
    pub fn next_wake(&self) -> f64 {
        let st = self.state();
        let t = now();
        let mut times = vec![
            t + ADDRESS_CHECK_S,
            st.next_attempt.max(if self.has_cert_with(&st) {
                st.renew_at
            } else {
                t
            }),
        ];
        if st.renewal_info.is_some() && st.cert_id.is_some() {
            times.push(st.ari_next);
        }
        (times.into_iter().fold(f64::INFINITY, f64::min) - t).max(1.0)
    }

    pub async fn step(&self) {
        self.publish(false).await;
        if self.due() {
            self.renew().await;
        }
        self.check_ari().await;
    }

    /// The node's loop: publish, renew and check ARI when due, forever.
    pub async fn run(self: std::sync::Arc<Self>) {
        loop {
            self.step().await;
            tokio::time::sleep(Duration::from_secs_f64(self.next_wake())).await;
        }
    }
}

#[cfg(test)]
mod tests;
