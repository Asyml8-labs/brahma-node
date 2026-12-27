// SPDX-License-Identifier: AGPL-3.0-only
//! One HTTP/1.1 request at a time, for node HTTPS names (https.rs): the signed POSTs to the
//! mothership's Edge Functions and the ACME Renewal Information GET. `https://` checks the server
//! against the system CA bundle (SSL_CERT_FILE first); `http://` is plain, as Python's urllib
//! allowed (a mothership on a test box). One connection per request: these are rare.

use std::sync::Arc;
use std::time::Duration;

use http_body_util::{BodyExt as _, Full, Limited};

/// Answers larger than this are refused.
pub const MAX_BYTES: usize = 1 << 20;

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

/// An answer: status, the Retry-After header, the body.
#[derive(Debug)]
pub struct Answer {
    pub status: u16,
    pub retry_after: Option<String>,
    pub body: Vec<u8>,
}

trait Io: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin {}
impl<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin> Io for T {}

async fn connect(https: bool, host: &str, port: u16) -> Result<Box<dyn Io>, String> {
    let bare = host.trim_matches(['[', ']']);
    let tcp = tokio::net::TcpStream::connect((bare, port))
        .await
        .map_err(|e| e.to_string())?;
    if !https {
        return Ok(Box::new(tcp));
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let cfg = rustls::ClientConfig::builder()
        .with_root_certificates(roots()?)
        .with_no_client_auth();
    let name =
        rustls_pki_types::ServerName::try_from(bare.to_string()).map_err(|e| e.to_string())?;
    let tls = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(name, tcp)
        .await
        .map_err(|e| e.to_string())?;
    Ok(Box::new(tls))
}

async fn once(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Vec<u8>,
) -> Result<Answer, String> {
    let uri: http::Uri = url
        .parse()
        .map_err(|e: http::uri::InvalidUri| e.to_string())?;
    let https = match uri.scheme_str() {
        Some("https") => true,
        Some("http") => false,
        _ => return Err("only http:// and https:// URLs".into()),
    };
    let host = uri.host().ok_or("no host")?.to_string();
    let port = uri.port_u16().unwrap_or(if https { 443 } else { 80 });
    let io = connect(https, &host, port).await?;
    let (mut send, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(io))
        .await
        .map_err(|e| e.to_string())?;
    tokio::spawn(conn);
    let authority = match (https, port) {
        (true, 443) | (false, 80) => host,
        (_, p) => format!("{host}:{p}"),
    };
    let mut b = http::Request::builder()
        .method(method)
        .uri(uri.path_and_query().map_or("/", |p| p.as_str()))
        .header(http::header::HOST, authority)
        .header("User-Agent", "brahma-mesh")
        .header("Accept", "application/json");
    for (k, v) in headers {
        b = b.header(k.as_str(), v.as_str());
    }
    let req = b
        .body(Full::new(bytes::Bytes::from(body)))
        .map_err(|e| e.to_string())?;
    let resp = send.send_request(req).await.map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let retry_after = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = Limited::new(resp.into_body(), MAX_BYTES)
        .collect()
        .await
        .map_err(|_| format!("the answer is over {} KB", MAX_BYTES >> 10))?
        .to_bytes()
        .to_vec();
    Ok(Answer {
        status,
        retry_after,
        body,
    })
}

/// One request with a deadline for the whole exchange. Err is a transport failure (no answer).
pub async fn request(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Vec<u8>,
    timeout: Duration,
) -> Result<Answer, String> {
    tokio::time::timeout(timeout, once(method, url, headers, body))
        .await
        .map_err(|_| "timed out".to_string())?
}
