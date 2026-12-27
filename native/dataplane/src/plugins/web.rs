// SPDX-License-Identifier: AGPL-3.0-only
//! /api/plugins: the marketplace page's list and switches, on this machine's dashboard only.

use super::{PackError, Plugins, SURFACES};
use crate::jsonapi::{self, error, reply, Req, Resp};
use axum::extract::{Path, State};
use serde_json::{json, Map, Value};
use std::sync::Arc;

/// Every catalog plugin with its state, and the text it gives the model.
pub fn listing(p: &Plugins) -> Value {
    let s = p.state();
    let rows: Vec<Value> = p
        .catalog
        .iter()
        .map(|e| {
            let level = s
                .level(&e.id)
                .or(e.mode.as_ref().and_then(|m| m.default_level.as_deref()));
            let on: Map<String, Value> = SURFACES
                .iter()
                .map(|x| (x.to_string(), s.is_on(e, x).into()))
                .collect();
            let names: Vec<&str> = e.commands.iter().map(|c| c.name.as_str()).collect();
            let installed = s.installed(e);
            let mut row = json!({
                "id": e.id, "name": e.name, "summary": e.summary, "publisher": e.publisher,
                "trust": e.trust, "license": e.license, "version": e.version,
                "homepage": e.homepage, "bundled": e.bundled, "system": e.system,
                "locked": e.locked, "commit": e.source.commit, "repo": e.source.repo,
                "installed": installed, "surfaces": on, "levels": e.levels(), "level": level,
                "commands": names,
            });
            if installed {
                match p.load(e, &s) {
                    Ok(pack) => {
                        let texts: Map<String, Value> = names
                            .iter()
                            .map(|n| (n.to_string(), pack.command_text(n).into()))
                            .collect();
                        row["mode_text"] = pack.mode_text(level).into();
                        row["command_text"] = texts.into();
                    }
                    Err(x) => row["error"] = x.0.into(),
                }
            }
            row
        })
        .collect();
    let band = s.doc.get("band").cloned().unwrap_or(json!({}));
    json!({"plugins": rows, "band": band, "broken": s.broken, "surfaces": SURFACES})
}

async fn list(State(p): State<Arc<Plugins>>) -> Resp {
    reply(200, &listing(&p))
}

async fn unknown() -> Resp {
    error(404, "unknown plugins route")
}

async fn change(State(p): State<Arc<Plugins>>, Path(route): Path<String>, req: Req) -> Resp {
    let body = match jsonapi::read(req, jsonapi::MAX_BODY).await {
        Ok(b) => b,
        Err((status, why)) => return error(status, why),
    };
    match apply(&p, route.trim_matches('/'), &body).await {
        None => unknown().await,
        Some(Err(e)) => error(400, &e.0),
        Some(Ok(())) => reply(200, &listing(&p)),
    }
}

/// None: no such route.
async fn apply(
    p: &Plugins,
    route: &str,
    body: &Map<String, Value>,
) -> Option<Result<(), PackError>> {
    let text = |k: &str| jsonapi::text(body, k).map_err(PackError);
    let done = async {
        match route {
            "set" => {
                let on = body.get("on") == Some(&json!(true));
                p.set_surface(&text("id")?, &text("surface")?, on)
            }
            "level" => p.set_level(&text("id")?, &text("level")?),
            "install" => p.install(&text("id")?).await,
            _ => p.set_hosted_price(body.get("hosted_usd_per_mtok")),
        }
    };
    match route {
        "set" | "level" | "install" | "band" => Some(done.await),
        _ => None,
    }
}

/// GET /api/plugins, and POST /api/plugins/set|level|install|band, for the dashboard front.
pub fn router(plugins: Arc<Plugins>) -> axum::Router {
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/api/plugins", get(list).post(unknown))
        .route("/api/plugins/{*route}", post(change).get(unknown))
        .with_state(plugins)
}
