// SPDX-License-Identifier: AGPL-3.0-only
//! Outbound HTTPS for sign-in: discovery documents, key sets, token endpoints, status lists.
//!
//! HTTPS only (certificate checked against the web PKI roots), a short timeout, a size cap, and
//! redirects followed only to https. Tests give the Router a fake `Fetch` instead of the network.

use super::methods::urlencode;
use futures::future::BoxFuture;
use http_body_util::{BodyExt as _, Full, Limited};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

pub const MAX_BYTES: usize = 1 << 20;
pub const TIMEOUT_S: u64 = 10;
const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetError(pub String);

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NetError {}

/// An answer: status, body, Content-Type.
pub type Answer = (u16, Vec<u8>, String);

/// One HTTPS request: a GET, or a POST of a urlencoded form when `form` is given.
pub trait Fetch: Send + Sync {
    fn fetch(
        &self,
        url: String,
        form: Option<Vec<(String, String)>>,
    ) -> BoxFuture<'static, Result<Answer, NetError>>;

    /// A GET that asks for `accept` (status lists, credentials) instead of JSON.
    fn get_accept(
        &self,
        url: String,
        accept: &'static str,
    ) -> BoxFuture<'static, Result<Answer, NetError>> {
        let _ = accept;
        self.fetch(url, None)
    }
}

/// A JSON object from `url` (a form POST when `form` is given).
pub async fn get_json(
    f: &dyn Fetch,
    url: &str,
    form: Option<Vec<(String, String)>>,
) -> Result<Value, NetError> {
    let (status, raw, _) = f.fetch(url.to_string(), form).await?;
    let doc: Value = serde_json::from_slice(&raw).map_err(|_| {
        NetError(format!(
            "{url} answered {status} with something that is not JSON"
        ))
    })?;
    if status >= 400 {
        let msg = doc
            .get("error_description")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| doc.get("error").and_then(Value::as_str));
        return Err(NetError(match msg {
            Some(m) => format!("{url} answered {status}: {m}"),
            None => format!("{url} answered {status}"),
        }));
    }
    if !doc.is_object() {
        return Err(NetError(format!("{url} did not answer with a JSON object")));
    }
    Ok(doc)
}

/// Where a node finds its trusted CA certificates: SSL_CERT_FILE, else the system bundle.
const CA_FILES: [&str; 6] = [
    "/etc/ssl/certs/ca-certificates.crt", // Debian, Ubuntu, Arch, Alpine
    "/etc/pki/tls/certs/ca-bundle.crt",   // Fedora, RHEL
    "/etc/ssl/ca-bundle.pem",             // openSUSE
    "/etc/pki/tls/cacert.pem",            // OpenELEC
    "/etc/ssl/cert.pem",                  // macOS, BSDs
    "/usr/local/share/certs/ca-root-nss.crt", // FreeBSD
];

/// A TLS client that trusts this machine's roots.
pub(crate) fn client_config() -> Result<rustls::ClientConfig, String> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    Ok(rustls::ClientConfig::builder()
        .with_root_certificates(roots()?)
        .with_no_client_auth())
}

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

/// The HTTPS_PROXY to reach `host` through, "HOST:PORT", unless NO_PROXY names the host.
fn proxy_for(host: &str, port: u16, var: impl Fn(&str) -> Option<String>) -> Option<String> {
    let get = |k: &str| {
        let set = |k: &str| var(k).filter(|v| !v.is_empty());
        set(k).or_else(|| set(&k.to_lowercase()))
    };
    let skip = get("NO_PROXY").unwrap_or_default();
    let named = |s: &str| {
        let s = match s.trim().rsplit_once(':') {
            Some((s, p)) if p.parse() == Ok(port) => s,
            _ => s.trim(),
        };
        let s = s.trim_start_matches(['*', '.']);
        !s.is_empty() && (host == s || host.ends_with(&format!(".{s}")))
    };
    if skip.trim() == "*" || (!skip.is_empty() && skip.split(',').any(named)) {
        return None;
    }
    let p = get("HTTPS_PROXY")?;
    let p = p
        .strip_prefix("http://")
        .unwrap_or(&p)
        .trim_end_matches('/');
    Some(p.to_string())
}

/// A connection to `host`, through the proxy where the environment names one.
async fn connect(host: &str, port: u16) -> Result<tokio::net::TcpStream, String> {
    use base64::Engine as _;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let e = |e: std::io::Error| e.to_string();
    let Some(proxy) = proxy_for(host, port, |k| std::env::var(k).ok()) else {
        return tokio::net::TcpStream::connect((host, port))
            .await
            .map_err(e);
    };
    let (login, proxy) = match proxy.rsplit_once('@') {
        Some((l, p)) => (Some(l.to_string()), p.to_string()),
        None => (None, proxy),
    };
    let mut tcp = tokio::net::TcpStream::connect(&proxy).await.map_err(e)?;
    let mut ask = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n");
    if let Some(l) = login {
        let l = base64::engine::general_purpose::STANDARD.encode(l);
        ask += &format!("Proxy-Authorization: Basic {l}\r\n");
    }
    tcp.write_all((ask + "\r\n").as_bytes()).await.map_err(e)?;
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        if head.len() > 8192 {
            return Err(format!("the proxy {proxy} did not answer"));
        }
        head.push(tcp.read_u8().await.map_err(e)?);
    }
    let head = String::from_utf8_lossy(&head);
    let line = head.lines().next().unwrap_or("");
    match line.split(' ').nth(1) {
        Some("200") => Ok(tcp),
        _ => Err(format!("the proxy {proxy} refused {host}: {line}")),
    }
}

/// The network over HTTPS (HTTP/1.1, one connection per request: sign-in fetches are rare).
pub struct Https {
    tls: Result<tokio_rustls::TlsConnector, String>,
}

impl Https {
    pub fn new() -> Self {
        let _ = rustls::crypto::ring::default_provider().install_default();
        Self::trusting(roots())
    }

    fn trusting(roots: Result<rustls::RootCertStore, String>) -> Self {
        let tls = roots.map(|r| {
            let cfg = rustls::ClientConfig::builder()
                .with_root_certificates(r)
                .with_no_client_auth();
            tokio_rustls::TlsConnector::from(Arc::new(cfg))
        });
        Https { tls }
    }

    async fn send(
        &self,
        req: http::Request<Full<bytes::Bytes>>,
    ) -> Result<http::Response<hyper::body::Incoming>, String> {
        let tls = self.tls.as_ref().map_err(String::clone)?;
        let uri = req.uri();
        let host = uri.host().ok_or("no host")?.to_string();
        let port = uri.port_u16().unwrap_or(443);
        let name =
            rustls_pki_types::ServerName::try_from(host.trim_matches(['[', ']']).to_string())
                .map_err(|e| e.to_string())?;
        let tcp = connect(host.trim_matches(['[', ']']), port).await?;
        let stream = tls.connect(name, tcp).await.map_err(|e| e.to_string())?;
        let (mut send, conn) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                .await
                .map_err(|e| e.to_string())?;
        tokio::spawn(conn);
        let mut req = req;
        let auth = match port {
            443 => host,
            p => format!("{host}:{p}"),
        };
        req.headers_mut().insert(
            http::header::HOST,
            http::HeaderValue::from_str(&auth).map_err(|e| e.to_string())?,
        );
        *req.uri_mut() = req
            .uri()
            .path_and_query()
            .map(|p| p.as_str())
            .unwrap_or("/")
            .parse()
            .map_err(|e: http::uri::InvalidUri| e.to_string())?;
        send.send_request(req).await.map_err(|e| e.to_string())
    }

    async fn once(
        &self,
        url: &str,
        form: Option<&str>,
        accept: &str,
        max: usize,
        timeout: Duration,
    ) -> Result<(Answer, Option<String>), NetError> {
        let e = |x: &dyn std::fmt::Display| NetError(format!("{url}: {x}"));
        let mut b = http::Request::builder()
            .uri(url)
            .header("Accept", accept)
            .header("User-Agent", "brahma-mesh");
        let body = match form {
            Some(f) => {
                b = b
                    .method("POST")
                    .header("Content-Type", "application/x-www-form-urlencoded");
                Full::new(bytes::Bytes::from(f.to_string()))
            }
            None => Full::new(bytes::Bytes::new()),
        };
        let req = b.body(body).map_err(|x| e(&x))?;
        let resp = tokio::time::timeout(timeout, self.send(req))
            .await
            .map_err(|_| e(&"timed out"))?
            .map_err(|x| e(&x))?;
        let status = resp.status().as_u16();
        let hdr = |n: &str| {
            resp.headers()
                .get(n)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        };
        let (ctype, location) = (hdr("content-type").unwrap_or_default(), hdr("location"));
        let body = tokio::time::timeout(timeout, Limited::new(resp.into_body(), max).collect())
            .await
            .map_err(|_| e(&"timed out"))?
            .map_err(|_| NetError(format!("{url}: the answer is over {} KB", max >> 10)))?
            .to_bytes()
            .to_vec();
        let redirect = matches!(status, 301 | 302 | 303 | 307 | 308)
            .then_some(location)
            .flatten();
        Ok(((status, body, ctype), redirect))
    }
}

impl Default for Https {
    fn default() -> Self {
        Self::new()
    }
}

impl Https {
    /// The answer to a GET with its body still to be read, for downloads. `private` headers go to
    /// the first host only, never where it redirects.
    pub async fn open(
        &self,
        url: &str,
        headers: &[(&'static str, String)],
        private: &[(&'static str, String)],
    ) -> Result<http::Response<hyper::body::Incoming>, NetError> {
        let mut at = url.to_string();
        for _ in 0..=MAX_REDIRECTS {
            if !at.starts_with("https://") {
                return Err(NetError(format!("only https:// is fetched, not {at}")));
            }
            let e = |x: &dyn std::fmt::Display| NetError(format!("{url}: {x}"));
            let mut b = http::Request::builder()
                .uri(&at)
                .header("User-Agent", "brahma-mesh");
            let own = private.iter().filter(|_| at == url);
            for (k, v) in headers.iter().chain(own) {
                b = b.header(*k, v);
            }
            let req = b.body(Full::default()).map_err(|x| e(&x))?;
            let r = tokio::time::timeout(Duration::from_secs(60), self.send(req))
                .await
                .map_err(|_| e(&"timed out"))?
                .map_err(|x| e(&x))?;
            let next = r.headers().get("location").and_then(|v| v.to_str().ok());
            match next.filter(|_| r.status().is_redirection()) {
                Some(next) => at = absolute(&at, next),
                None => return Ok(r),
            }
        }
        Err(NetError(format!("{url}: too many redirects")))
    }

    /// A file at `url`, at most `max` bytes. A redirect is an error: the caller names the file's
    /// own address.
    pub async fn download(
        &self,
        url: &str,
        max: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, NetError> {
        if !url.starts_with("https://") {
            return Err(NetError(format!("only https:// is fetched, not {url}")));
        }
        let ((status, body, _), _) = self.once(url, None, "*/*", max, timeout).await?;
        if status != 200 {
            return Err(NetError(format!("{url} answered {status}")));
        }
        Ok(body)
    }

    fn go(
        self: &Arc<Self>,
        url: String,
        form: Option<Vec<(String, String)>>,
        accept: &'static str,
    ) -> BoxFuture<'static, Result<Answer, NetError>> {
        let me = self.clone();
        Box::pin(async move {
            let form = form.map(|f| {
                let pairs: Vec<(&str, &str)> =
                    f.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                urlencode(&pairs)
            });
            let mut url = url;
            let mut form = form;
            for _ in 0..=MAX_REDIRECTS {
                if !url.starts_with("https://") {
                    return Err(NetError(format!("only https:// is fetched, not {url}")));
                }
                let (answer, redirect) = me
                    .once(
                        &url,
                        form.as_deref(),
                        accept,
                        MAX_BYTES,
                        Duration::from_secs(TIMEOUT_S),
                    )
                    .await?;
                match redirect {
                    None => return Ok(answer),
                    Some(next) => {
                        let next = absolute(&url, &next);
                        if !next.starts_with("https://") {
                            return Err(NetError(format!("refused a redirect to {next}")));
                        }
                        if answer.0 == 303 {
                            form = None;
                        }
                        url = next;
                    }
                }
            }
            Err(NetError(format!("{url}: too many redirects")))
        })
    }
}

impl Fetch for Arc<Https> {
    fn fetch(
        &self,
        url: String,
        form: Option<Vec<(String, String)>>,
    ) -> BoxFuture<'static, Result<Answer, NetError>> {
        self.go(url, form, "application/json")
    }

    fn get_accept(
        &self,
        url: String,
        accept: &'static str,
    ) -> BoxFuture<'static, Result<Answer, NetError>> {
        self.go(url, None, accept)
    }
}

/// A redirect's Location against the URL it came from.
fn absolute(base: &str, loc: &str) -> String {
    if loc.contains("://") {
        return loc.to_string();
    }
    let origin_end = base
        .find("://")
        .map(|i| i + 3)
        .and_then(|i| base[i..].find('/').map(|j| i + j))
        .unwrap_or(base.len());
    if loc.starts_with('/') {
        format!("{}{loc}", &base[..origin_end])
    } else {
        let dir = base
            .rfind('/')
            .filter(|&i| i >= origin_end)
            .unwrap_or(origin_end);
        format!("{}/{loc}", &base[..dir])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_proxy_is_used_except_for_hosts_named() {
        let at = |host: &str, no: &'static str| {
            proxy_for(host, 443, |k| match k {
                "NO_PROXY" => Some(String::new()), // empty is not set
                "HTTPS_PROXY" => Some("http://proxy.local:3128/".into()),
                "no_proxy" => Some(no.into()),
                _ => None,
            })
        };
        let through = Some("proxy.local:3128".to_string());
        assert_eq!(at("huggingface.co", ""), through);
        assert_eq!(at("huggingface.co", "localhost,.example.com"), through);
        assert_eq!(at("a.example.com", "localhost,.example.com"), None);
        assert_eq!(at("notexample.com", "example.com"), through);
        assert_eq!(at("huggingface.co", "*"), None);
        assert_eq!(at("huggingface.co", "huggingface.co:443"), None);
        assert_eq!(at("huggingface.co", "huggingface.co:8443"), through);
        assert_eq!(proxy_for("huggingface.co", 443, |_| None), None);
    }
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// One request the fake saw: its URL and form, if any.
    pub type Asked = (String, Option<Vec<(String, String)>>);

    /// Answers by URL (and records what was asked).
    #[derive(Default)]
    pub struct Fake {
        pub answers: Mutex<HashMap<String, Answer>>,
        pub asked: Mutex<Vec<Asked>>,
    }

    impl Fake {
        pub fn json(&self, url: &str, status: u16, v: Value) {
            self.answers.lock().unwrap().insert(
                url.into(),
                (
                    status,
                    v.to_string().into_bytes(),
                    "application/json".into(),
                ),
            );
        }
    }

    impl Fetch for Arc<Fake> {
        fn fetch(
            &self,
            url: String,
            form: Option<Vec<(String, String)>>,
        ) -> BoxFuture<'static, Result<Answer, NetError>> {
            self.asked.lock().unwrap().push((url.clone(), form));
            let a = self.answers.lock().unwrap().get(&url).cloned();
            Box::pin(async move { a.ok_or_else(|| NetError(format!("{url}: unreachable"))) })
        }
    }

    #[tokio::test]
    async fn get_json_reads_errors_and_refuses_what_is_not_an_object() {
        let f = Arc::new(Fake::default());
        f.json("https://a/ok", 200, serde_json::json!({"x": 1}));
        f.json(
            "https://a/bad",
            400,
            serde_json::json!({"error": "invalid_grant", "error_description": "code used"}),
        );
        f.json("https://a/list", 200, serde_json::json!([1]));
        assert_eq!(get_json(&f, "https://a/ok", None).await.unwrap()["x"], 1);
        assert_eq!(
            get_json(&f, "https://a/bad", None).await.unwrap_err().0,
            "https://a/bad answered 400: code used"
        );
        assert!(get_json(&f, "https://a/list", None).await.is_err());
        assert!(get_json(&f, "https://a/none", None).await.is_err());
    }

    #[test]
    fn redirects_resolve_against_the_url() {
        assert_eq!(absolute("https://a.com/x/y", "/z"), "https://a.com/z");
        assert_eq!(absolute("https://a.com/x/y", "z"), "https://a.com/x/z");
        assert_eq!(absolute("https://a.com", "z"), "https://a.com/z");
        assert_eq!(
            absolute("https://a.com/x", "http://b.com/"),
            "http://b.com/"
        );
    }

    #[tokio::test]
    async fn plain_http_is_never_fetched() {
        let h = Arc::new(Https::new());
        assert!(h
            .fetch("http://example.com/".into(), None)
            .await
            .unwrap_err()
            .0
            .contains("only https://"));
    }

    #[tokio::test]
    async fn https_fetches_follow_redirects_and_check_the_certificate() {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let ck = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let der = ck.cert.der().clone();
        let key = rustls_pki_types::PrivateKeyDer::Pkcs8(ck.key_pair.serialize_der().into());
        let scfg = rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![der.clone()], key)
            .unwrap();
        let acc = tokio_rustls::TlsAcceptor::from(Arc::new(scfg));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((tcp, _)) = l.accept().await {
                let Ok(mut s) = acc.accept(tcp).await else {
                    continue;
                };
                let mut buf = vec![0u8; 4096];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let host_ok = req.contains(&format!("host: localhost:{port}"))
                    || req.contains(&format!("Host: localhost:{port}"));
                let resp = if req.starts_with("GET /old ") {
                    "HTTP/1.1 302 Found\r\nLocation: /new\r\nContent-Length: 0\r\n\r\n".to_string()
                } else {
                    let body = format!("{{\"host_ok\": {host_ok}}}");
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = s.write_all(resp.as_bytes()).await;
                let _ = s.shutdown().await;
            }
        });
        let mut store = rustls::RootCertStore::empty();
        store.add(der).unwrap();
        let h = Arc::new(Https::trusting(Ok(store)));
        let url = format!("https://localhost:{port}/old");
        assert_eq!(get_json(&h, &url, None).await.unwrap()["host_ok"], true);
        let stranger = Arc::new(Https::trusting(Ok(rustls::RootCertStore::empty())));
        assert!(get_json(&stranger, &url, None).await.is_err());
        let none = Arc::new(Https::trusting(Err("no CA certificates".into())));
        assert!(get_json(&none, &url, None)
            .await
            .unwrap_err()
            .0
            .contains("no CA certificates"));
    }
}
