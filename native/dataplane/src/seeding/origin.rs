// SPDX-License-Identifier: AGPL-3.0-only
//! Origins: where chunks come from when no peer can serve them.
//!
//! An origin is a base URL under which the package's files sit at their package paths: object
//! storage behind a CDN (https://cdn.example/models/<name>/<release>) or a Hugging Face mirror
//! (https://huggingface.co/<org>/<repo>/resolve/<revision>). Chunks are read with HTTP Range
//! requests over HTTP/1.1, the certificate checked against the system's CA bundle (SSL_CERT_FILE
//! or the usual paths). Redirects are followed, never off https. Data from an origin is checked
//! against the manifest like any peer's (fetch.rs).

use std::sync::Arc;
use std::time::Duration;

use http_body_util::{BodyExt as _, Empty};

use super::fetch::SourceError;

const MAX_REDIRECTS: usize = 5;

/// Where a node finds its trusted CA certificates: SSL_CERT_FILE, else the system bundle.
const CA_FILES: [&str; 6] = [
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/pki/tls/cacert.pem",
    "/etc/ssl/cert.pem",
    "/usr/local/share/certs/ca-root-nss.crt",
];

fn tls() -> Result<tokio_rustls::TlsConnector, String> {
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
    let mut roots = rustls::RootCertStore::empty();
    for c in rustls_pemfile::certs(&mut pem.as_slice()).flatten() {
        let _ = roots.add(c);
    }
    if roots.is_empty() {
        return Err(format!("{path} holds no CA certificates"));
    }
    let cfg = rustls::ClientConfig::builder_with_provider(crate::tls::provider())
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(tokio_rustls::TlsConnector::from(Arc::new(cfg)))
}

/// A package path as a URL path (urllib.parse.quote: unreserved characters and '/' kept).
pub fn quote(path: &str) -> String {
    let mut out = String::new();
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The files of a package under `base`, read by HTTP Range.
pub struct Origin {
    pub base: String,
    allow_http: bool,
}

impl Origin {
    /// An https base URL (`allow_http`: plain http too, for a test server).
    pub fn new(base: &str, allow_http: bool) -> Result<Origin, String> {
        let base = base.trim_end_matches('/');
        let ok = base.starts_with("https://") || (allow_http && base.starts_with("http://"));
        if !ok || base.parse::<http::Uri>().is_err() {
            let shown: String = base.chars().take(80).collect();
            return Err(format!("origin {shown:?} is not an https URL"));
        }
        Ok(Origin {
            base: base.to_string(),
            allow_http,
        })
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}/{}", self.base, quote(path))
    }

    /// `length` bytes of `path` at `off`.
    pub async fn chunk(
        &self,
        path: &str,
        off: u64,
        length: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, SourceError> {
        tokio::time::timeout(timeout, self.get(path, off, length))
            .await
            .map_err(|_| SourceError::Transport("origin: timed out".into()))?
    }

    async fn get(&self, path: &str, off: u64, length: usize) -> Result<Vec<u8>, SourceError> {
        let t = |m: String| SourceError::Transport(format!("origin: {m}"));
        let mut url = self.url(path);
        let range = format!("bytes={off}-{}", off + length.max(1) as u64 - 1);
        for _ in 0..=MAX_REDIRECTS {
            let resp = self.send(&url, &range).await.map_err(t)?;
            let status = resp.status().as_u16();
            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let loc = resp
                    .headers()
                    .get(http::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| t("a redirect without a location".into()))?;
                url = absolute(&url, loc);
                let https = url.starts_with("https://");
                if !https && !(self.allow_http && url.starts_with("http://")) {
                    return Err(t("origin redirected off https".into()));
                }
                continue;
            }
            if status == 206 || (status == 200 && off == 0) {
                // at most one byte more than asked: a longer answer then fails the length check
                let mut data = read_up_to(resp.into_body(), length + 1).await.map_err(t)?;
                if data.len() < length {
                    return Err(t(format!("sent {} of {length} bytes", data.len())));
                }
                if status == 200 {
                    data.truncate(length); // the whole file: only its first `length` bytes count
                }
                return Ok(data);
            }
            return Err(match status {
                404 | 410 => SourceError::NotHeld(format!("origin {status}")),
                416 if length == 0 => return Ok(Vec::new()),
                s => t(format!("HTTP {s} to a range request")),
            });
        }
        Err(t("too many redirects".into()))
    }

    async fn send(
        &self,
        url: &str,
        range: &str,
    ) -> Result<http::Response<hyper::body::Incoming>, String> {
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
        let tcp = tokio::net::TcpStream::connect((host.as_str(), port))
            .await
            .map_err(|e| e.to_string())?;
        let auth = match (https, port) {
            (true, 443) | (false, 80) => host.clone(),
            _ => format!("{host}:{port}"),
        };
        let req = http::Request::builder()
            .uri(uri.path_and_query().map_or("/", |p| p.as_str()))
            .header(http::header::HOST, auth)
            .header(http::header::RANGE, range)
            .header(http::header::USER_AGENT, "brahma-seeding/1")
            .body(Empty::<bytes::Bytes>::new())
            .map_err(|e| e.to_string())?;
        if https {
            let name = rustls_pki_types::ServerName::try_from(host).map_err(|e| e.to_string())?;
            let s = tls()?.connect(name, tcp).await.map_err(|e| e.to_string())?;
            let (mut send, conn) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(s))
                    .await
                    .map_err(|e| e.to_string())?;
            tokio::spawn(conn);
            send.send_request(req).await.map_err(|e| e.to_string())
        } else {
            let (mut send, conn) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tcp))
                    .await
                    .map_err(|e| e.to_string())?;
            tokio::spawn(conn);
            send.send_request(req).await.map_err(|e| e.to_string())
        }
    }
}

/// The first `max` bytes of a body (all of it when shorter).
async fn read_up_to(mut body: hyper::body::Incoming, max: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while out.len() < max {
        match body.frame().await {
            None => break,
            Some(Err(e)) => return Err(e.to_string()),
            Some(Ok(f)) => {
                if let Some(d) = f.data_ref() {
                    out.extend_from_slice(&d[..d.len().min(max - out.len())]);
                }
            }
        }
    }
    Ok(out)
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
mod tests {
    use super::*;

    #[test]
    fn origins_must_be_https() {
        assert!(Origin::new("http://cdn.example/m", false).is_err());
        assert!(Origin::new("ftp://cdn.example/m", false).is_err());
        assert!(Origin::new("http://127.0.0.1:1/m", true).is_ok());
        let o = Origin::new("https://cdn.example/m/", false).unwrap();
        assert_eq!(o.base, "https://cdn.example/m");
        assert_eq!(
            o.url("experts/L0 E0+x.safetensors"),
            "https://cdn.example/m/experts/L0%20E0%2Bx.safetensors"
        );
        assert_eq!(
            absolute("https://a.example/x/y", "/z"),
            "https://a.example/z"
        );
        assert_eq!(
            absolute("https://a.example/x/y", "z"),
            "https://a.example/x/z"
        );
        assert_eq!(
            absolute("https://a.example/x", "http://b.example/"),
            "http://b.example/"
        );
    }
}
