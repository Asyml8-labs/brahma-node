// SPDX-License-Identifier: AGPL-3.0-only
//! A model call on this machine's running node, for the command-line tools (`brahma review`, `brahma bot`):
//! POST /api/chat on its 127.0.0.1 dashboard, always in private mode, so no node outside the
//! owner's trusted set computes any of it (docs/privacy.md).
//!
//! The dashboard's port is the one the node took (<data dir>/node_NN/ports.json), else the
//! configured one. Before the launch key is sent, whatever answers there must prove it is this
//! launch's dashboard (/api/local/challenge), so a stale port file can't hand the key to another
//! program.

use crate::auth::local;
use http_body_util::{BodyExt as _, Full, Limited};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;
use tokio::net::TcpStream;

/// Characters of a reply that are kept.
const MAX_REPLY: usize = 200_000;
const PROVE: Duration = Duration::from_secs(5);

/// What to ask.
pub struct Ask<'a> {
    pub messages: Vec<Value>,
    /// the chat's effort level (None: its default)
    pub effort: Option<&'a str>,
    /// reply tokens (None: the chat's default)
    pub max_new: Option<u64>,
    /// function specs the reply may call (toolcalls.rs reads the calls)
    pub tools: Vec<Value>,
    /// strings that end the reply
    pub stop: &'a [&'a str],
    /// who asks, for the node's activity view
    pub source: &'a str,
    pub timeout: Duration,
}

/// A whole reply and its `done` event (tokens, node, stop).
pub struct Reply {
    pub text: String,
    pub done: Value,
}

impl Reply {
    pub fn count(&self, key: &str) -> u64 {
        self.done.get(key).and_then(Value::as_u64).unwrap_or(0)
    }
}

pub(crate) type Incoming = http::Response<hyper::body::Incoming>;

/// One request to 127.0.0.1:`port`.
pub(crate) async fn send(
    port: u16,
    method: &str,
    path: &str,
    secret: &str,
    body: String,
) -> Result<Incoming, String> {
    let tcp = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| e.to_string())?;
    let (mut tx, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tcp))
        .await
        .map_err(|e| e.to_string())?;
    tokio::spawn(conn);
    let mut req = http::Request::builder()
        .method(method)
        .uri(path)
        .header("Host", format!("127.0.0.1:{port}"))
        .header("Content-Type", "application/json");
    if !secret.is_empty() {
        req = req.header(local::HEADER, secret);
    }
    let req = req
        .body(Full::new(bytes::Bytes::from(body)))
        .map_err(|e| e.to_string())?;
    tx.send_request(req).await.map_err(|e| e.to_string())
}

/// Whether this launch's dashboard is what listens on `port`.
async fn proves(port: u16, secret: &str) -> bool {
    let nonce = crate::auth::token_hex(32);
    let path = format!("/api/local/challenge?nonce={nonce}");
    let ask = async {
        let r = send(port, "GET", &path, "", String::new()).await.ok()?;
        let raw = Limited::new(r.into_body(), 4096).collect().await.ok()?;
        let v: Value = serde_json::from_slice(&raw.to_bytes()).ok()?;
        let given = v.get("answer")?.as_str()?.to_string();
        Some(crate::auth::same(&given, &local::answer(secret, &nonce)?))
    };
    matches!(tokio::time::timeout(PROVE, ask).await, Ok(Some(true)))
}

/// The running node's dashboard port and launch key.
async fn dashboard(home: &Path) -> Result<(u16, String), String> {
    let doc = |p: &Path| -> Option<Value> { serde_json::from_slice(&std::fs::read(p).ok()?).ok() };
    let port_of = |v: Option<&Value>| v?.as_u64().and_then(|p| u16::try_from(p).ok());
    let cfg = doc(&home.join("config.json"));
    let wanted = cfg
        .as_ref()
        .and_then(|c| port_of(c.get("dashboard_port")))
        .ok_or(
            "no Brahma node is configured on this machine: run `brahma init`, then `brahma run`",
        )?;
    let held = cfg.as_ref().and_then(|c| {
        let dir = c.get("data_dir")?.as_str().filter(|d| !d.is_empty())?;
        let node = format!("node_{:02}", c.get("node_id")?.as_u64()?);
        port_of(doc(&Path::new(dir).join(node).join("ports.json"))?.get("dashboard"))
    });
    for port in held.into_iter().chain([wanted]) {
        let key = local::read(port, home);
        if let Some(secret) = key.as_ref().and_then(|k| k["secret"].as_str()) {
            if proves(port, secret).await {
                return Ok((port, secret.to_string()));
            }
        }
    }
    Err(format!(
        "the Brahma node is not running (no dashboard on port {}): start it with `brahma run` or \
         `brahma service install`",
        held.unwrap_or(wanted)
    ))
}

/// GET `path` on this machine's node: its JSON.
pub async fn get(home: &Path, path: &str) -> Result<Value, String> {
    call(home, "GET", path, String::new()).await
}

/// POST `body` to `path` on this machine's node: its JSON.
pub async fn post(home: &Path, path: &str, body: &Value) -> Result<Value, String> {
    call(home, "POST", path, body.to_string()).await
}

async fn call(home: &Path, method: &str, path: &str, body: String) -> Result<Value, String> {
    let (port, secret) = dashboard(home).await?;
    let ask = async {
        let r = send(port, method, path, &secret, body).await?;
        let status = r.status().as_u16();
        if status != 200 {
            let why = reason(r).await;
            return Err(format!("the node answered HTTP {status}{why}"));
        }
        let raw = Limited::new(r.into_body(), 4 << 20).collect().await;
        let raw = raw.map_err(|e| e.to_string())?.to_bytes();
        serde_json::from_slice(&raw).map_err(|e| e.to_string())
    };
    tokio::time::timeout(PROVE, ask)
        .await
        .unwrap_or_else(|_| Err("the node did not answer".into()))
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// What a refusal says after its status.
async fn reason(r: Incoming) -> String {
    let raw = Limited::new(r.into_body(), 64 << 10).collect().await;
    raw.ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b.to_bytes()).ok())
        .and_then(|v| Some(format!(": {}", cut(v.get("error")?.as_str()?, 300))))
        .unwrap_or_default()
}

/// `ask.messages` on this machine's node.
pub async fn chat(home: &Path, ask: &Ask<'_>) -> Result<Reply, String> {
    chat_live(home, ask, &|_| {}).await
}

/// The same, with each of the reply's events given to `live` as it comes.
pub async fn chat_live(
    home: &Path,
    ask: &Ask<'_>,
    live: &(dyn Fn(&Value) + Send + Sync),
) -> Result<Reply, String> {
    let (port, secret) = dashboard(home).await?;
    let mut body =
        json!({"messages": ask.messages, "source": ask.source, "privacy_mode": "private"});
    if let Some(e) = ask.effort.filter(|e| !e.is_empty()) {
        body["effort"] = e.into();
    }
    if let Some(n) = ask.max_new {
        body["max_new"] = n.into();
    }
    if !ask.tools.is_empty() {
        body["tools"] = ask.tools.clone().into();
    }
    if !ask.stop.is_empty() {
        body["stop"] = ask.stop.into();
    }
    let lost = |e: String| {
        format!("could not reach the Brahma node on 127.0.0.1:{port} ({e}); is it running?")
    };
    let run = async {
        let r = send(port, "POST", "/api/chat", &secret, body.to_string())
            .await
            .map_err(lost)?;
        let status = r.status().as_u16();
        if status != 200 {
            let msg = reason(r).await;
            return Err(format!("the node refused the prompt (HTTP {status}){msg}"));
        }
        read_events(r.into_body(), lost, live).await
    };
    tokio::time::timeout(ask.timeout, run)
        .await
        .unwrap_or_else(|_| Err(format!("no full reply within {} s", ask.timeout.as_secs())))
}

/// The reply's `data:` events, up to its `done`.
async fn read_events(
    mut body: hyper::body::Incoming,
    lost: impl Fn(String) -> String,
    live: &(dyn Fn(&Value) + Send + Sync),
) -> Result<Reply, String> {
    let (mut text, mut size) = (String::new(), 0);
    let mut buf: Vec<u8> = Vec::new();
    while let Some(frame) = body.frame().await {
        let Ok(data) = frame.map_err(|e| lost(e.to_string()))?.into_data() else {
            continue;
        };
        buf.extend_from_slice(&data);
        while let Some(end) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=end).collect();
            let Some(ev) = line
                .strip_prefix(b"data:")
                .and_then(|l| crate::chats::parse_json(l).ok())
            else {
                continue;
            };
            live(&ev);
            match ev.get("type").and_then(Value::as_str) {
                Some("token") if size < MAX_REPLY => {
                    let s = ev.get("text").and_then(Value::as_str).unwrap_or("");
                    size += s.chars().count();
                    text.push_str(s);
                }
                Some("error") => {
                    let e = ev
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("no reason");
                    return Err(format!("the node could not answer: {}", cut(e, 300)));
                }
                Some("done") => return Ok(Reply { text, done: ev }),
                _ => {}
            }
        }
    }
    Err("the node stopped before the reply was finished".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use std::sync::Arc;

    /// A dashboard for `key` whose chat answers `events`, and the bodies it was sent.
    async fn node(
        home: &Path,
        events: &'static str,
        honest: bool,
    ) -> Arc<std::sync::Mutex<Vec<Value>>> {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        let key = local::LocalKey::new(port, home, None);
        key.publish().unwrap();
        let secret = key.secret.clone();
        let sent = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = sent.clone();
        let app = axum::Router::new()
            .route(
                "/api/local/challenge",
                get(move |uri: http::Uri| async move {
                    let nonce = uri.query().unwrap().strip_prefix("nonce=").unwrap();
                    let with = if honest { secret } else { "another".into() };
                    json!({"answer": local::answer(&with, nonce)}).to_string()
                }),
            )
            .route(
                "/api/chat",
                post(move |req: crate::jsonapi::Req| async move {
                    assert_eq!(req.headers()[local::HEADER], key.secret.as_str());
                    let body = crate::jsonapi::read(req, crate::jsonapi::MAX_BODY)
                        .await
                        .unwrap();
                    seen.lock().unwrap().push(Value::Object(body));
                    events
                }),
            );
        tokio::spawn(async move { axum::serve(l, app).await });
        // the node took another port than the configured one
        let data = home.join("data");
        std::fs::create_dir_all(data.join("node_03")).unwrap();
        std::fs::write(
            data.join("node_03/ports.json"),
            json!({"dashboard": port, "pid": 1}).to_string(),
        )
        .unwrap();
        std::fs::write(
            home.join("config.json"),
            json!({"dashboard_port": 9, "node_id": 3, "data_dir": data}).to_string(),
        )
        .unwrap();
        sent
    }

    fn ask() -> Ask<'static> {
        Ask {
            messages: vec![json!({"role": "user", "content": "hi"})],
            effort: Some("high"),
            max_new: Some(7),
            tools: vec![json!({"name": "t"})],
            stop: &["END"],
            source: "review",
            timeout: Duration::from_secs(10),
        }
    }

    #[tokio::test]
    async fn a_reply_is_put_together_from_its_events() {
        let home = tempfile::tempdir().unwrap();
        let sent = node(
            home.path(),
            "data: {\"type\":\"token\",\"text\":\"a \"}\n\n: ping\ndata: {\"type\":\"token\",\"text\":\"b\"}\n\ndata: {\"type\":\"done\",\"new_tokens\":2}\n\n",
            true,
        )
        .await;
        let r = chat(home.path(), &ask()).await.unwrap();
        assert_eq!(
            (r.text.as_str(), r.count("new_tokens"), r.count("x")),
            ("a b", 2, 0)
        );
        assert_eq!(
            sent.lock().unwrap()[0],
            json!({"messages": [{"role": "user", "content": "hi"}], "source": "review",
                   "privacy_mode": "private", "effort": "high", "max_new": 7,
                   "tools": [{"name": "t"}], "stop": ["END"]})
        );
    }

    #[tokio::test]
    async fn every_failure_says_what_happened() {
        let home = tempfile::tempdir().unwrap();
        let err = |h: std::path::PathBuf| async move { chat(&h, &ask()).await.err().unwrap() };
        let h = home.path().to_path_buf();
        assert!(err(h.clone()).await.contains("run `brahma init`"));
        node(
            &h,
            "data: {\"type\":\"error\",\"error\":\"no room\"}\n\n",
            true,
        )
        .await;
        assert_eq!(err(h.clone()).await, "the node could not answer: no room");
        node(&h, "data: {\"type\":\"token\",\"text\":\"a\"}\n\n", true).await;
        assert!(err(h.clone()).await.contains("stopped before the reply"));
        // another program on the port never gets the key
        let sent = node(&h, "", false).await;
        assert!(err(h).await.contains("is not running"));
        assert!(sent.lock().unwrap().is_empty());
    }
}
