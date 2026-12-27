// SPDX-License-Identifier: AGPL-3.0-only
//! JSON over HTTP for the dashboard's own APIs (/api/plugins): a POST's body, and replies.
//!
//! Who may ask is decided before a request gets here (dashfront.rs `gate`: loopback Host, own
//! Origin, no cross-site fetch, this launch's key).

use axum::body::Body;
use serde_json::{json, Map, Value};

pub type Req = http::Request<Body>;
pub type Resp = axum::response::Response;

pub const MAX_BODY: usize = 256 << 10;

pub fn reply(status: u16, v: &Value) -> Resp {
    http::Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "application/json")
        .header(http::header::CACHE_CONTROL, "no-store")
        .body(Body::from(v.to_string()))
        .unwrap_or_else(|_| axum::response::Response::new(Body::empty()))
}

pub fn error(status: u16, msg: &str) -> Resp {
    reply(status, &json!({ "error": msg }))
}

/// A POST's JSON object of at most `most` bytes (an empty body is an empty one), or the refusal to
/// send: (status, why).
pub async fn read(req: Req, most: usize) -> Result<Map<String, Value>, (u16, &'static str)> {
    let ctype = req
        .headers()
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ctype.starts_with("application/json") {
        return Err((415, "POST must be application/json"));
    }
    let raw = axum::body::to_bytes(req.into_body(), most)
        .await
        .map_err(|_| (413, "request too large"))?;
    if raw.is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_slice(&raw) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err((400, "expected a JSON object")),
        Err(_) => Err((400, "invalid JSON")),
    }
}

/// `body[key]` as text (a number or a bool as it is written); Err names a key that is missing.
pub fn text(body: &Map<String, Value>, key: &str) -> Result<String, String> {
    match body.get(key) {
        None => Err(format!("missing '{key}'")),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(v) => Ok(v.to_string()),
    }
}
