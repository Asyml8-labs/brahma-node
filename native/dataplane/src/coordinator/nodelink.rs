// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's link to its members, from this process (`MeshLink`).
//!
//! A call to a member goes out on the route the node gives for it (`front_route`, the same one a
//! pull's source is reached by: hosting.rs `Route`): its LAN address, or a federated peer's
//! pinned certificate and the session it issued, or a far peer through the gateway that leads the
//! view (`brahma-via`). A call to the node itself never leaves the process: a hosting order goes
//! to this process's hosted set (hosting.rs, as the LAN port would serve it), anything else to
//! the node over the bridge (Bridge::own).
//!
//! A suspect host's probe is one `ping` on its route (or at the address the lease keeper has for
//! it when the node has no route): only a refused connection, or another node answering, counts
//! against it; a slow or silent host may only be stalled.
//!
//! The node's own calls to a member (`member_call`, control.rs) take the same way out.
//!
//! The routes and lease keeper's news still go to the node over the bridge (`front_routes`):
//! its pages and plasticity read that copy.

use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::FutureExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::NodeLink;
use crate::hosting::{self, Route};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::Engine;

/// A suspect host's ping: refused = gone; slow or silent = maybe stalled.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// How long the node may take to give a member's route.
const ROUTE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long the node's copy of the routes may take to take a push.
const PUSH_TIMEOUT: Duration = Duration::from_secs(30);

/// NodeLink of a running node: members over their routes, the node itself in-process.
pub struct MeshLink {
    pub engine: Weak<Engine>,
    pub node_id: i64,
}

/// Why a call to a member did not answer.
#[derive(Debug)]
enum Failed {
    /// no route or channel to it
    Unreachable(String),
    Rpc(tonic::Status),
    Timeout,
}

impl Failed {
    fn text(&self, op: &str) -> String {
        match self {
            Failed::Unreachable(e) => format!("{op}: {e}"),
            Failed::Rpc(s) => format!("{op}: {}", s.message()),
            Failed::Timeout => format!("{op}: timed out"),
        }
    }
}

/// The connection was refused: nothing listens at the address (the host's process is gone).
fn refused(s: &tonic::Status) -> bool {
    if s.code() != tonic::Code::Unavailable {
        return false;
    }
    let mut text = s.message().to_lowercase();
    let mut cause = std::error::Error::source(s);
    while let Some(e) = cause {
        text.push(' ');
        text.push_str(&e.to_string().to_lowercase());
        cause = e.source();
    }
    text.contains("refused")
}

fn engine_of(w: &Weak<Engine>) -> Result<Arc<Engine>, String> {
    w.upgrade()
        .ok_or_else(|| "the node is stopping".to_string())
}

/// How this process reaches member `node`, as the node decides it.
pub async fn route_to(engine: &Engine, node: i64) -> Result<Route, String> {
    let v = crate::bridge::ask(
        engine,
        "front_route",
        &json!({ "node": node }),
        ROUTE_TIMEOUT,
    )
    .await?;
    Route::deserialize(&v).map_err(|e| format!("front_route: {e}"))
}

/// One Control call on `route`.
async fn control(
    engine: &Engine,
    route: &Route,
    op: &str,
    payload: &Value,
    timeout: Duration,
) -> Result<pb::ControlResponse, Failed> {
    let trust = route.trust().map_err(Failed::Unreachable)?;
    let ch = engine
        .membership
        .channel(&route.address, &trust)
        .map_err(Failed::Unreachable)?;
    let mut req = tonic::Request::new(pb::ControlRequest {
        op: op.into(),
        json: payload.to_string(),
    });
    req.set_timeout(timeout);
    route.stamp(&mut req);
    match tokio::time::timeout(timeout, ClusterMeshServiceClient::new(ch).control(req)).await {
        Err(_) => Err(Failed::Timeout),
        Ok(Err(s)) => Err(Failed::Rpc(s)),
        Ok(Ok(r)) => Ok(r.into_inner()),
    }
}

fn answer(op: &str, r: pb::ControlResponse) -> Result<Value, String> {
    if !r.ok {
        return Err(format!("{op} failed: {}", r.error));
    }
    if r.json.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&r.json).map_err(|e| format!("{op}: {e}"))
}

/// A Control op on member `node`, on the route the node gives for it: the coordinator's calls,
/// and the node's own (`member_call`).
pub async fn call_member(
    engine: &Engine,
    node: i64,
    op: &str,
    payload: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    let route = route_to(engine, node)
        .await
        .map_err(|why| format!("{op}: no route to node {node}: {why}"))?;
    call_on(engine, &route, op, payload, timeout).await
}

/// `call_member` on a route already asked for.
pub async fn call_on(
    engine: &Engine,
    route: &Route,
    op: &str,
    payload: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    let r = control(engine, route, op, payload, timeout)
        .await
        .map_err(|f| f.text(op))?;
    answer(op, r)
}

impl NodeLink for MeshLink {
    fn call(
        &self,
        node: i64,
        op: &str,
        payload: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>> {
        let (w, me, op) = (self.engine.clone(), self.node_id, op.to_string());
        async move {
            let e = engine_of(&w)?;
            if node == me {
                if hosting::OPS.contains(&op.as_str()) {
                    let body = payload.to_string();
                    return tokio::time::timeout(timeout, hosting::serve(&e, &op, &body, None))
                        .await
                        .map_err(|_| format!("{op}: timed out"))?;
                }
                return crate::bridge::ask(&e, &op, &payload, timeout).await;
            }
            call_member(&e, node, &op, &payload, timeout).await
        }
        .boxed()
    }

    fn store(&self, op: &str, req: Value) -> BoxFuture<'static, Result<Value, String>> {
        let h = self.engine.upgrade().and_then(|e| e.hexastore());
        let op = op.to_string();
        async move {
            let h = h.ok_or_else(|| "the hexastore is not open".to_string())?;
            crate::hexastore::op_on(&h, &op, &req).await
        }
        .boxed()
    }

    fn probe(&self, node: i64, addr: &str) -> BoxFuture<'static, Option<String>> {
        let (w, addr) = (self.engine.clone(), addr.to_string());
        async move {
            let e = w.upgrade()?;
            // a member on its route; a host the view no longer has at the address its lease gave
            let route = route_to(&e, node).await.unwrap_or(Route {
                address: addr,
                ..Route::default()
            });
            match control(&e, &route, "ping", &json!({}), PROBE_TIMEOUT).await {
                Ok(r) => {
                    let id = answer("ping", r)
                        .ok()?
                        .get("node_id")
                        .and_then(Value::as_i64);
                    (id != Some(node)).then(|| "another node answers at its address".to_string())
                }
                Err(Failed::Rpc(s)) if refused(&s) => Some("refuses connections".to_string()),
                Err(_) => None,
            }
        }
        .boxed()
    }

    fn push(&self, update: Value) -> BoxFuture<'static, Result<(), String>> {
        let w = self.engine.clone();
        async move {
            let e = engine_of(&w)?;
            crate::bridge::ask(&e, "front_routes", &update, PUSH_TIMEOUT)
                .await
                .map(|_| ())
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_closed_port_reads_as_refused_and_a_status_alone_does_not() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        drop(l); // nothing listens there now
        let ch = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_lazy();
        let s = ClusterMeshServiceClient::new(ch)
            .control(pb::ControlRequest {
                op: "ping".into(),
                json: "{}".into(),
            })
            .await
            .unwrap_err();
        assert!(refused(&s), "{s:?}");
        assert!(!refused(&tonic::Status::unavailable("busy")));
        assert!(!refused(&tonic::Status::deadline_exceeded("refused")));
    }
}
