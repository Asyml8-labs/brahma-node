// SPDX-License-Identifier: AGPL-3.0-only
//! Feature-use counts for the Mybrahma heartbeat (brahma/usage.py), for the routes served here.
//!
//! One feature name per use goes to `<home>/usage.log`, which the Python heartbeat drains under
//! the same lock file. Only names from this code are written, only on an activated node, and only
//! while config.json's "usage_stats" is not false.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use axum::body::Body;
use http::{Method, Request};
use serde_json::Value;

/// brahma/usage.py MAX_LOG: uses past this are not counted until heartbeats drain the log.
const MAX_LOG: u64 = 4 * 1024 * 1024;

fn counts(home: &Path) -> bool {
    if !home.join("mybrahma").join("certificate.jws").exists() {
        return false;
    }
    match std::fs::read(home.join("config.json")) {
        Ok(b) => serde_json::from_slice::<Value>(&b)
            .is_ok_and(|v| v.is_object() && v.get("usage_stats") != Some(&Value::Bool(false))),
        // unreadable: it may say off
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Count one use. A failure is dropped: counting must not break the feature.
fn bump(home: &Path, feature: &str) {
    if !counts(home) {
        return;
    }
    let Ok(_held) = crate::filelock::file_lock(&home.join("usage.log.lock")) else {
        return;
    };
    // again under the lock: telemetry off or an unpair may have finished while this waited
    let log = home.join("usage.log");
    if counts(home) && std::fs::metadata(&log).map_or(true, |m| m.len() <= MAX_LOG) {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
        {
            let _ = f.write_all(format!("{feature}\n").as_bytes());
        }
    }
}

/// The feature a request to a route served here is (brahma/usage.py ACTIONS).
fn feature(method: &Method, path: &str) -> Option<&'static str> {
    if method != Method::POST {
        return None;
    }
    match path {
        "/api/chat" => Some("chat"),
        "/api/chats" => Some("chat_save"),
        "/api/attach/preview" => Some("attachments"),
        _ => None,
    }
}

/// `routes`, with each use of a feature counted.
pub fn counted(home: PathBuf, routes: axum::Router) -> axum::Router {
    routes.layer(tower::util::MapRequestLayer::new(
        move |req: Request<Body>| {
            if let Some(name) = feature(req.method(), req.uri().path()) {
                let home = home.clone();
                tokio::task::spawn_blocking(move || bump(&home, name));
            }
            req
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_activated_node_that_allows_it_counts_its_uses() {
        let home = tempfile::tempdir().unwrap();
        let p = home.path();
        let log = || std::fs::read_to_string(p.join("usage.log")).unwrap_or_default();
        bump(p, "chat");
        assert_eq!(log(), "", "not activated");
        std::fs::create_dir(p.join("mybrahma")).unwrap();
        std::fs::write(p.join("mybrahma/certificate.jws"), "x").unwrap();
        bump(p, "chat");
        std::fs::write(p.join("config.json"), "{\"usage_stats\": true}").unwrap();
        bump(p, "attachments");
        for off in ["{\"usage_stats\": false}", "not json"] {
            std::fs::write(p.join("config.json"), off).unwrap();
            bump(p, "chat");
        }
        assert_eq!(log(), "chat\nattachments\n");
    }

    #[test]
    fn only_uses_are_features() {
        assert_eq!(feature(&Method::POST, "/api/chat"), Some("chat"));
        assert_eq!(feature(&Method::GET, "/api/chats"), None);
        assert_eq!(feature(&Method::POST, "/api/plugins/set"), None);
    }
}
