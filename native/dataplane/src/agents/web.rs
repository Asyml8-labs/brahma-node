// SPDX-License-Identifier: AGPL-3.0-only
//! /api/agent (docs/agents.md), on this machine's own dashboard only.
//!
//! These routes start programs and change files. dashfront.rs `gate` refuses another site's page,
//! and the team and phone listeners do not carry them, so an account of the team is refused
//! whatever its role. An owner's answer to a question comes in here and nowhere else.

use super::host::{Bad, Host, POLL};
use super::{change_setting, hands, permit, switched_on, COMPUTER, TOOLS};
use crate::auth::methods::parse_qs;
use crate::jsonapi::{self, error, reply, Req, Resp};
use axum::extract::{Path, RawQuery, State};
use serde_json::{json, Map, Value};
use std::sync::Arc;

type Shared = State<Arc<Host>>;

/// A long chat is sent whole.
const MAX_BODY: usize = 2 << 20;

type Res = Result<Value, Bad>;

fn wrong(why: impl Into<String>) -> Bad {
    Bad(400, why.into())
}

fn failed(e: impl std::fmt::Display) -> Bad {
    Bad(502, format!("tools are not running: {e}"))
}

/// Everything here may wait on a run, a file or a program.
async fn answer(f: impl FnOnce() -> Res + Send + 'static) -> Resp {
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => reply(200, &v),
        Ok(Err(Bad(status, why))) => error(status, &why),
        Err(e) => error(502, &failed(e).1),
    }
}

/// The Computer use switch, and what the owner still has to turn on in the system's own settings.
/// `ask` shows macOS's questions about it.
fn computer(host: &Host, ask: bool) -> Value {
    let on = hands::is_on(&host.home);
    let mut missing = Vec::new();
    if on {
        let r = hands::ready(&host.home, ask);
        let why = [r["control"].clone(), r["pictures"].clone()];
        missing.extend(why.into_iter().filter(|w| !w.is_null()));
    }
    json!({"here": hands::find_binary().is_some(), "on": on, "missing": missing})
}

fn unknown() -> Bad {
    Bad(404, "unknown agent route".into())
}

async fn get(State(host): Shared, Path(route): Path<String>, RawQuery(q): RawQuery) -> Resp {
    let q = parse_qs(&q.unwrap_or_default(), false);
    answer(move || {
        Ok(match route.trim_matches('/') {
            "events" => {
                let after = q.get("after").map_or("0", |a| a.trim());
                let after: i64 = after.parse().map_err(|_| wrong("after is a number"))?;
                let run = host.get(q.get("run").map_or("", |r| r.as_str()))?;
                run.wait(after.max(0) as usize, POLL)
            }
            "agents" => host.agents(),
            "permissions" => json!({"grants": permit::shown(&host.home)}),
            "settings" => json!({"on": switched_on(&host.home, TOOLS)}),
            "computer" => computer(&host, false),
            _ => return Err(unknown()),
        })
    })
    .await
}

fn change(host: &Arc<Host>, route: &str, body: &Map<String, Value>) -> Res {
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or_default();
    let on = || {
        let on = body.get("on").and_then(Value::as_bool);
        on.ok_or_else(|| wrong("on is true or false"))
    };
    let set = |key: &str, on: bool| change_setting(&host.home, key, on).map_err(failed);
    Ok(match route {
        "run" => json!({"run": host.start(body)?.id}),
        "answer" => {
            host.get(text("run"))?.answer(text("ask"), text("choice"))?;
            json!({"ok": true})
        }
        "stop" => {
            host.get(text("run"))?.stop();
            json!({"ok": true})
        }
        "undo" => host.get(text("run"))?.undo()?,
        "permissions" if text("op") != "revoke" => return Err(wrong("op is revoke")),
        "permissions" => {
            let gone = permit::revoke(&host.home, text("kind"), text("target"));
            json!({"revoked": gone.map_err(wrong)?})
        }
        "settings" => {
            let on = on()?;
            set(TOOLS, on)?;
            json!({ "on": on })
        }
        // asked again from Settings: the switch stays as it is
        "computer" if body.get("ask") == Some(&json!(true)) => computer(host, true),
        "computer" => {
            set(COMPUTER, on()?)?;
            computer(host, true)
        }
        _ => return Err(unknown()),
    })
}

async fn post(State(host): Shared, Path(route): Path<String>, req: Req) -> Resp {
    let body = match jsonapi::read(req, MAX_BODY).await {
        Ok(b) => b,
        Err((status, why)) => return error(status, why),
    };
    answer(move || change(&host, route.trim_matches('/'), &body)).await
}

/// GET /api/agent/events|agents|permissions|settings|computer, and POST
/// /api/agent/run|answer|stop|undo|permissions|settings|computer, for the dashboard front.
pub fn router(host: Arc<Host>) -> axum::Router {
    axum::Router::new()
        .route("/api/agent/{*route}", axum::routing::get(get).post(post))
        .with_state(host)
}
