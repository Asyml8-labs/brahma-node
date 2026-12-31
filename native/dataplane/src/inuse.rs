// SPDX-License-Identifier: AGPL-3.0-only
//! Whether someone uses this node now, as an update that restarts it asks (brahma/updater.py
//! `in_use`, docs/releases.md "Automatic updates"): how long since the last request a person or
//! their program made, and what still runs.
//!
//! The dashboard's fronts (dashfront.rs, teamfront.rs) pass every request they let in through
//! [`InUse::during`]. An open page asks for things by itself every few seconds; that is not use.

use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use axum::body::Body;
use http::{Method, Request, Response, Uri};
use serde_json::{json, Value};

use crate::pages;

/// What an open page sends without anyone at it.
const QUIET: [&str; 3] = [
    "/api/senses/heartbeat",
    "/api/senses/page_closed",
    // the starter ideas, read before anyone picks one; without a model an open chat asks for ever
    "/api/read_ahead?ideas",
];

/// Marks the answer to a quiet request that found the microphone or the camera on (senses/web.rs).
#[derive(Clone, Copy)]
pub struct Live;

pub struct InUse {
    born: Instant,
    /// the last use, in ms after `born`
    last: AtomicU64,
    running: AtomicUsize,
}

impl Default for InUse {
    fn default() -> Self {
        InUse {
            born: Instant::now(),
            last: AtomicU64::new(0),
            running: AtomicUsize::new(0),
        }
    }
}

/// A request someone made, until it is answered.
struct Running<'a>(&'a InUse);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.touch();
        self.0.running.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Whether a person or their program asks this: anything that is sent or changed, a page that opens,
/// and the camera's picture, which is asked for only while it shows.
fn used(method: &Method, uri: &Uri) -> bool {
    let path = uri.path();
    if method == Method::GET || method == Method::HEAD {
        matches!(pages::route(path), Some(pages::Route::Page(_)))
            || path == "/api/senses/eyes/preview"
    } else {
        !uri.path_and_query()
            .is_some_and(|p| QUIET.contains(&p.as_str()))
    }
}

impl InUse {
    fn touch(&self) {
        let ms = self.born.elapsed().as_millis() as u64;
        self.last.fetch_max(ms, Ordering::SeqCst);
    }

    /// Answers `req` with `inner`, and remembers it when it is use.
    pub async fn during<F, Fut>(&self, req: Request<Body>, inner: F) -> Response<Body>
    where
        F: FnOnce(Request<Body>) -> Fut,
        Fut: Future<Output = Response<Body>>,
    {
        let _running = used(req.method(), req.uri()).then(|| {
            self.running.fetch_add(1, Ordering::SeqCst);
            self.touch();
            Running(self)
        });
        let r = inner(req).await;
        if r.extensions().get::<Live>().is_some() {
            self.touch();
        }
        r
    }

    /// {idle_s, busy}: `busy` names what runs now, `more` with it.
    pub fn report(&self, more: &[(&str, bool)]) -> Value {
        let asked = ("request", self.running.load(Ordering::SeqCst) > 0);
        let busy: Vec<&str> = std::iter::once(&asked)
            .chain(more)
            .filter(|(_, on)| *on)
            .map(|(what, _)| *what)
            .collect();
        let now = self.born.elapsed().as_millis() as u64;
        let idle = now.saturating_sub(self.last.load(Ordering::SeqCst));
        json!({"idle_s": idle as f64 / 1000.0, "busy": busy})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn ask(method: &str, path: &str) -> Request<Body> {
        let b = Request::builder().method(method).uri(path);
        b.body(Body::empty()).unwrap()
    }

    async fn wait() {
        tokio::time::sleep(Duration::from_millis(60)).await;
    }

    fn idle(u: &InUse) -> bool {
        u.report(&[])["idle_s"].as_f64().unwrap() >= 0.05
    }

    #[tokio::test]
    async fn a_page_left_open_is_not_use_and_a_person_is() {
        let u = InUse::default();
        for (method, path, uses) in [
            ("GET", "/api/state", false),
            ("GET", "/api/info", false),
            ("GET", "/api/idle", false),
            ("GET", "/app.webmanifest", false),
            ("POST", "/api/senses/heartbeat", false),
            ("POST", "/api/senses/page_closed", false),
            ("POST", "/api/read_ahead?ideas", false),
            ("POST", "/api/read_ahead", true),
            ("GET", "/api/senses/eyes/preview", true),
            ("GET", "/chat", true),
            ("POST", "/api/chat", true),
            ("POST", "/api/senses/audio", true),
            ("DELETE", "/api/chats/1", true),
        ] {
            wait().await;
            u.during(ask(method, path), |_| async { Response::default() })
                .await;
            assert_eq!(!idle(&u), uses, "{method} {path}");
        }
    }

    #[tokio::test]
    async fn an_open_microphone_is_use_though_its_heartbeat_is_quiet() {
        let u = InUse::default();
        wait().await;
        u.during(ask("POST", "/api/senses/heartbeat"), |_| async {
            let mut r = Response::default();
            r.extensions_mut().insert(Live);
            r
        })
        .await;
        assert!(!idle(&u));
    }

    #[tokio::test]
    async fn a_request_not_answered_yet_is_busy_and_a_dropped_one_is_not() {
        let u = InUse::default();
        assert_eq!(u.report(&[("chat", false)])["busy"], json!([]));
        {
            let slow = u.during(ask("POST", "/api/attach/preview"), |_| async {
                std::future::pending().await
            });
            tokio::pin!(slow);
            let t = tokio::time::timeout(Duration::from_millis(5), &mut slow).await;
            assert!(t.is_err());
            let r = u.report(&[("chat", true), ("agent", false)]);
            assert_eq!(r["busy"], json!(["request", "chat"]));
        }
        assert_eq!(u.report(&[])["busy"], json!([]));
    }
}
