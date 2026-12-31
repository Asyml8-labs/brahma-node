// SPDX-License-Identifier: AGPL-3.0-only
//! The mothership wire format (docs/mybrahma-api.md) for what the running node calls: the signed
//! heartbeat, unpair and speed test, and the open directory and revocation list.
//! brahma/mybrahma/api.py keeps the same contract for the CLI's activation and pairing.
//!
//! The base URL is the Supabase functions address or a Mybrahma domain that routes to it: the one
//! the node activated with (state.json `base_url`), else BRAHMA_MYBRAHMA_URL, config.json
//! `mybrahma_url`, or the production address. Plain http is accepted only for this machine (the
//! tests' mock mothership). The mothership never redirects, so a 3xx is an error, never followed.
//! HTTP/1.1, one connection per request, a 20 s timeout and a 16 MB cap on an answer.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use http_body_util::{BodyExt as _, Full, Limited};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use super::seal::Ident;

pub const ENV_URL: &str = "BRAHMA_MYBRAHMA_URL";
/// the production mothership
pub const DEFAULT_URL: &str = "https://objcclsdpubwjwmkltsr.supabase.co/functions/v1";
const TIMEOUT: Duration = Duration::from_secs(20);
const MAX_ANSWER: usize = 16 << 20;

/// The Edge Functions this process calls.
pub const HEARTBEAT: &str = "node-heartbeat";
pub const UNPAIR: &str = "node-unpair";
pub const SPEEDTEST: &str = "node-speedtest";
pub const DIRECTORY: &str = "directory";
pub const REVOCATIONS: &str = "revocations";
pub const SUGGEST_CONNECTOR: &str = "suggest-connector";

/// Request body caps the mothership enforces (bytes).
fn cap(function: &str) -> usize {
    match function {
        HEARTBEAT => 65536,
        UNPAIR => 262144,
        SUGGEST_CONNECTOR => 8192,
        _ => usize::MAX,
    }
}

/// A refusal with the mothership's error code (or "unreachable"), its HTTP status and body.
#[derive(Clone, Debug)]
pub struct MsError {
    pub code: String,
    pub status: u16,
    pub body: Map<String, Value>,
}

impl MsError {
    pub fn new(code: &str) -> MsError {
        MsError {
            code: code.into(),
            status: 0,
            body: Map::new(),
        }
    }
}

/// The plain-words message for an error code (api.MESSAGES), for the CLI and the pages.
pub fn message(code: &str) -> String {
    match code {
        "revoked" => "That key or this device was revoked.",
        "account_banned" => "This account is suspended. Contact Asyml8.",
        "rate_limited" => "Too many attempts from this address. Try again in an hour.",
        "bad_signature" => "This device's signature didn't verify.",
        "not_same_account" => "That device belongs to another account.",
        "last_device" => "This is the only device on your account, and no activation key could be made ready to bring it back, so it stays registered. Write to help@asyml8.com for a new key.",
        "unknown_node" => "The mothership doesn't know that device.",
        "unpaired" => "This device was unpaired from its account.",
        "expired" => "That pairing code ran out (they last 10 minutes). Make a new one.",
        "clock_skew" => "This machine's clock is more than five minutes off. Set the time and try again.",
        "replayed" => "The mothership saw that request already. Try again.",
        "unreachable" => "The mothership can't be reached right now.",
        "not_configured" => "The mothership isn't set up yet.",
        "server_error" => "The mothership had a problem. Try again later.",
        other => return format!("the mothership refused: {other}"),
    }
    .into()
}

/// One HTTP exchange: (method, url, headers, body) -> (status, body). Tests give a fake.
pub trait Transport: Send + Sync {
    fn send(
        &self,
        method: &'static str,
        url: String,
        headers: Vec<(&'static str, String)>,
        body: Option<Vec<u8>>,
    ) -> BoxFuture<'static, Result<(u16, Vec<u8>), String>>;
}

/// A mothership address, checked: https, or http to this machine; no query or fragment.
pub fn check_url(url: &str) -> Result<String, String> {
    let bad = || format!("not a mothership address: {url:?}");
    let uri: http::Uri = url.parse().map_err(|_| bad())?;
    let host = uri.host().ok_or_else(bad)?.trim_matches(['[', ']']);
    let local = matches!(host, "127.0.0.1" | "localhost" | "::1");
    match uri.scheme_str() {
        Some("https") => {}
        Some("http") if local => {}
        _ => {
            return Err(format!(
                "the mothership address must be https:// (got {url:?})"
            ))
        }
    }
    if url.contains(['?', '#']) {
        return Err(bad());
    }
    Ok(url.trim_end_matches('/').to_string())
}

/// The base URL: the one the node activated with, else the environment, config.json, the default.
pub fn base_url(cfg: &Map<String, Value>, activated_with: Option<&str>) -> Result<String, String> {
    let env = std::env::var(ENV_URL).ok();
    let url = activated_with
        .filter(|s| !s.is_empty())
        .or(env.as_deref().filter(|s| !s.is_empty()))
        .or(cfg
            .get("mybrahma_url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty()))
        .unwrap_or(DEFAULT_URL)
        .trim();
    check_url(url)
}

pub fn request_text(function: &str, method: &str, ts: i64, content: &[u8]) -> String {
    format!(
        "mybrahma-request-v1\n{function}\n{method}\n{ts}\n{}",
        hex::encode(Sha256::digest(content))
    )
}

fn signed_headers(
    ident: &Ident,
    function: &str,
    method: &str,
    ts: i64,
    content: &[u8],
) -> Vec<(&'static str, String)> {
    vec![
        ("x-brahma-node", ident.key.clone()),
        ("x-brahma-ts", format!("{ts:010}")),
        (
            "x-brahma-sig",
            ident.sign(request_text(function, method, ts, content).as_bytes()),
        ),
    ]
}

/// Calls to one mothership.
pub struct Client {
    pub base: String,
    transport: Arc<dyn Transport>,
}

impl Client {
    pub fn new(base: String, transport: Arc<dyn Transport>) -> Client {
        Client { base, transport }
    }

    async fn call(
        &self,
        method: &'static str,
        function: &str,
        query: &str,
        headers: Vec<(&'static str, String)>,
        body: Option<Vec<u8>>,
    ) -> Result<(u16, Vec<u8>), MsError> {
        if body.as_ref().is_some_and(|b| b.len() > cap(function)) {
            return Err(MsError::new("too_large"));
        }
        let mut h = vec![("Accept", "application/json".to_string())];
        h.extend(headers);
        let url = if query.is_empty() {
            format!("{}/{function}", self.base)
        } else {
            format!("{}/{function}?{query}", self.base)
        };
        self.transport
            .send(method, url, h, body)
            .await
            .map_err(|e| MsError {
                code: "unreachable".into(),
                status: 0,
                body: json!({"detail": e.chars().take(200).collect::<String>()})
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
            })
    }

    fn parse(status: u16, raw: &[u8]) -> Result<Map<String, Value>, MsError> {
        let parsed = match serde_json::from_slice::<Value>(if raw.is_empty() { b"{}" } else { raw })
        {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        };
        if status >= 300 || parsed.contains_key("error") {
            let code = match parsed.get("error") {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                Some(v) if !v.is_null() && v != &json!(false) => v.to_string(),
                _ if status >= 500 => "server_error".into(),
                _ => "refused".into(),
            };
            return Err(MsError {
                code,
                status,
                body: parsed,
            });
        }
        Ok(parsed)
    }

    pub async fn get(&self, function: &str) -> Result<Map<String, Value>, MsError> {
        let (s, raw) = self.call("GET", function, "", vec![], None).await?;
        Self::parse(s, &raw)
    }

    /// A POST of a JSON body with nothing in it or its headers that says which node sent it.
    pub async fn unsigned(
        &self,
        function: &str,
        body: &Value,
    ) -> Result<Map<String, Value>, MsError> {
        let h = vec![("Content-Type", "application/json".to_string())];
        let data = body.to_string().into_bytes();
        let (s, raw) = self.call("POST", function, "", h, Some(data)).await?;
        Self::parse(s, &raw)
    }

    /// A signed POST of a JSON body.
    pub async fn signed(
        &self,
        ident: &Ident,
        function: &str,
        body: &Value,
        ts: i64,
    ) -> Result<Map<String, Value>, MsError> {
        let data = body.to_string().into_bytes();
        let mut h = vec![("Content-Type", "application/json".to_string())];
        h.extend(signed_headers(ident, function, "POST", ts, &data));
        let (s, raw) = self.call("POST", function, "", h, Some(data)).await?;
        Self::parse(s, &raw)
    }

    /// The median of `n` round trips to the speed test, in ms.
    pub async fn rtt_ms(&self, n: usize) -> Result<f64, MsError> {
        let mut all = Vec::new();
        for _ in 0..n {
            let t0 = Instant::now();
            let (s, raw) = self
                .call("GET", SPEEDTEST, "mode=rtt", vec![], None)
                .await?;
            Self::parse(s, &raw)?;
            all.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        all.sort_by(f64::total_cmp);
        Ok(round1(all[all.len() / 2]))
    }

    pub async fn speed_down(&self, ident: &Ident, nbytes: usize, ts: i64) -> Result<f64, MsError> {
        let q = format!("mode=down&bytes={nbytes}");
        let h = signed_headers(ident, SPEEDTEST, "GET", ts, q.as_bytes());
        let t0 = Instant::now();
        let (s, raw) = self.call("GET", SPEEDTEST, &q, h, None).await?;
        if s != 200 {
            Self::parse(s, &raw)?;
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-3);
        Ok(round1(raw.len() as f64 * 8.0 / dt / 1e6))
    }

    pub async fn speed_up(&self, ident: &Ident, nbytes: usize, ts: i64) -> Result<f64, MsError> {
        let q = "mode=up";
        let data: Vec<u8> = (0..nbytes).map(|_| rand::random::<u8>()).collect();
        let mut h = vec![("Content-Type", "application/octet-stream".to_string())];
        h.extend(signed_headers(ident, SPEEDTEST, "POST", ts, q.as_bytes()));
        let t0 = Instant::now();
        let (s, raw) = self.call("POST", SPEEDTEST, q, h, Some(data)).await?;
        Self::parse(s, &raw)?;
        let dt = t0.elapsed().as_secs_f64().max(1e-3);
        Ok(round1(nbytes as f64 * 8.0 / dt / 1e6))
    }
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

// -- the network -------------------------------------------------------------------------------

/// Where a node finds its trusted CA certificates: SSL_CERT_FILE, else the system bundle.
const CA_FILES: [&str; 6] = [
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/pki/tls/cacert.pem",
    "/etc/ssl/cert.pem",
    "/usr/local/share/certs/ca-root-nss.crt",
];

fn roots() -> Result<rustls::RootCertStore, String> {
    let path = std::env::var("SSL_CERT_FILE")
        .ok()
        .filter(|p| !p.is_empty())
        .or_else(|| {
            CA_FILES
                .iter()
                .find(|p| std::path::Path::new(p).is_file())
                .map(|p| p.to_string())
        })
        .ok_or("no CA certificates found: set SSL_CERT_FILE to a PEM bundle")?;
    let pem = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut store = rustls::RootCertStore::empty();
    for c in rustls_pemfile::certs(&mut pem.as_slice()).flatten() {
        let _ = store.add(c);
    }
    if store.is_empty() {
        return Err(format!("{path} holds no CA certificates"));
    }
    Ok(store)
}

/// HTTPS (web PKI roots), or plain HTTP to this machine.
pub struct Http {
    tls: Result<tokio_rustls::TlsConnector, String>,
}

impl Http {
    pub fn new() -> Http {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let tls = roots().map(|r| {
            let cfg = rustls::ClientConfig::builder()
                .with_root_certificates(r)
                .with_no_client_auth();
            tokio_rustls::TlsConnector::from(Arc::new(cfg))
        });
        Http { tls }
    }

    async fn exchange(
        &self,
        method: &'static str,
        url: String,
        headers: Vec<(&'static str, String)>,
        body: Option<Vec<u8>>,
    ) -> Result<(u16, Vec<u8>), String> {
        // the base must be a mothership address; the speed test adds a query to it
        check_url(url.split('?').next().unwrap_or_default())?;
        let uri: http::Uri = url
            .parse()
            .map_err(|e: http::uri::InvalidUri| e.to_string())?;
        let https = uri.scheme_str() == Some("https");
        let host = uri
            .host()
            .ok_or("no host")?
            .trim_matches(['[', ']'])
            .to_string();
        let port = uri.port_u16().unwrap_or(if https { 443 } else { 80 });
        let mut b = http::Request::builder()
            .method(method)
            .uri(uri.path_and_query().map_or("/", |p| p.as_str()))
            .header(
                "Host",
                match uri.port_u16() {
                    Some(p) => format!("{}:{p}", uri.host().unwrap_or_default()),
                    None => uri.host().unwrap_or_default().to_string(),
                },
            )
            .header("User-Agent", "brahma-node");
        for (k, v) in headers {
            b = b.header(k, v);
        }
        let req = b
            .body(Full::new(bytes::Bytes::from(body.unwrap_or_default())))
            .map_err(|e| e.to_string())?;
        let tcp = tokio::net::TcpStream::connect((host.as_str(), port))
            .await
            .map_err(|e| e.to_string())?;
        let resp = if https {
            let tls = self.tls.as_ref().map_err(String::clone)?;
            let name =
                rustls_pki_types::ServerName::try_from(host.clone()).map_err(|e| e.to_string())?;
            let stream = tls.connect(name, tcp).await.map_err(|e| e.to_string())?;
            send(hyper_util::rt::TokioIo::new(stream), req).await?
        } else {
            send(hyper_util::rt::TokioIo::new(tcp), req).await?
        };
        let status = resp.status().as_u16();
        let raw = Limited::new(resp.into_body(), MAX_ANSWER)
            .collect()
            .await
            .map_err(|_| "the answer is over 16 MB".to_string())?
            .to_bytes()
            .to_vec();
        Ok((status, raw))
    }
}

impl Default for Http {
    fn default() -> Self {
        Self::new()
    }
}

async fn send<I>(
    io: I,
    req: http::Request<Full<bytes::Bytes>>,
) -> Result<http::Response<hyper::body::Incoming>, String>
where
    I: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
{
    let (mut s, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| e.to_string())?;
    tokio::spawn(conn);
    s.send_request(req).await.map_err(|e| e.to_string())
}

impl Transport for Http {
    fn send(
        &self,
        method: &'static str,
        url: String,
        headers: Vec<(&'static str, String)>,
        body: Option<Vec<u8>>,
    ) -> BoxFuture<'static, Result<(u16, Vec<u8>), String>> {
        let tls = self.tls.clone();
        Box::pin(async move {
            let me = Http { tls };
            tokio::time::timeout(TIMEOUT, me.exchange(method, url, headers, body))
                .await
                .map_err(|_| "timed out".to_string())?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signing_strings_and_addresses_follow_the_contract() {
        let t = request_text(
            "node-heartbeat",
            "POST",
            1_764_000_000,
            b"{\"online\":true}",
        );
        let lines: Vec<&str> = t.split('\n').collect();
        assert_eq!(
            lines[..4],
            [
                "mybrahma-request-v1",
                "node-heartbeat",
                "POST",
                "1764000000"
            ]
        );
        assert_eq!(lines[4], hex::encode(Sha256::digest(b"{\"online\":true}")));
        assert!(check_url("http://mothership.example/functions/v1").is_err()); // plain http only here
        assert!(check_url("https://m.example/f?x=1").is_err());
        assert_eq!(
            check_url("http://127.0.0.1:9/").unwrap(),
            "http://127.0.0.1:9"
        );
        let cfg = Map::new();
        assert_eq!(
            base_url(&cfg, Some("https://a.example")).unwrap(),
            "https://a.example"
        );
    }

    #[tokio::test]
    async fn a_redirect_is_an_error_never_followed() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = tokio::io::AsyncReadExt::read(&mut s, &mut buf).await;
            let r = b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/x\r\nContent-Length: 0\r\n\r\n";
            tokio::io::AsyncWriteExt::write_all(&mut s, r)
                .await
                .unwrap();
        });
        let c = Client::new(format!("http://{addr}"), Arc::new(Http::new()));
        let e = c.get(REVOCATIONS).await.unwrap_err();
        assert_eq!((e.status, e.code.as_str()), (302, "refused"));
    }
}
