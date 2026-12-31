// SPDX-License-Identifier: AGPL-3.0-only
//! /api/connectors: the marketplace page and the chat's picker, on this machine's dashboard only
//! (dashfront.rs `gate` refuses another site's page, since these routes start programs).

use super::{discovery, Connectors, Refusal, Res};
use crate::auth::methods::parse_qs;
use crate::jsonapi::{self, error, reply, Req, Resp};
use axum::extract::{Path, RawQuery, State};
use serde_json::{json, Map, Value};
use std::sync::Arc;

type Shared = State<Arc<Connectors>>;

fn answer(r: Option<Res<Value>>) -> Resp {
    match r {
        Some(Ok(v)) => reply(200, &v),
        Some(Err(Refusal::Bad(e))) => error(400, &e),
        Some(Err(Refusal::Failed(e))) => error(502, &e),
        None => error(404, "unknown connectors route"),
    }
}

async fn get(State(c): Shared, Path(route): Path<String>, RawQuery(q): RawQuery) -> Resp {
    let q = parse_qs(&q.unwrap_or_default(), false);
    let id = || {
        q.get("id")
            .ok_or_else(|| Refusal::Bad("missing 'id'".into()))
    };
    let r = async {
        Ok(match route.trim_matches('/') {
            "catalog" => c.public_catalog(),
            "installed" => c.installed(),
            "discover" => json!(discovery::discover(&c.catalog).await),
            "tools" => c.tools(id()?).await?.into(),
            "resources" => c.resources(id()?).await?,
            _ => return Err(None),
        })
    };
    answer(match r.await {
        Ok(v) => Some(Ok(v)),
        Err(None) => None,
        Err(Some(e)) => Some(Err(e)),
    })
}

async fn post(State(c): Shared, Path(route): Path<String>, req: Req) -> Resp {
    let body = match jsonapi::read(req, jsonapi::MAX_BODY).await {
        Ok(b) => b,
        Err((status, why)) => return error(status, why),
    };
    answer(change(&c, route.trim_matches('/'), &body).await)
}

/// None: no such route.
async fn change(c: &Arc<Connectors>, route: &str, body: &Map<String, Value>) -> Option<Res<Value>> {
    let text = |k: &str| jsonapi::text(body, k).map_err(Refusal::Bad);
    let object = |k: &str| match body.get(k) {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(m)) => Ok(m.clone()),
        Some(_) => Err(Refusal::Bad(format!("{k} must be an object"))),
    };
    let run = async {
        match route {
            "install" => {
                let (me, id) = (c.clone(), text("catalog_id")?);
                let (config, secrets) = (object("config")?, object("secrets")?);
                super::blocking(move || me.install(&id, &config, &secrets)).await
            }
            "remove" => Ok(json!({"removed": c.remove(&text("id")?).await?})),
            "signin" => c.sign_in(&text("id")?).await,
            "start" => c.start(&text("id")?).await,
            "suggest" => {
                let (name, why, email) = (text("name")?, text("why")?, text("email")?);
                super::suggest::send(&c.home, &name, &why, &email).await
            }
            "read" => c.read(&text("id")?, &text("uri")?).await,
            _ => {
                let yes = body.get("confirmed") == Some(&json!(true));
                c.call(&text("id")?, &text("tool")?, object("args")?, yes)
                    .await
            }
        }
    };
    match route {
        "install" | "remove" | "signin" | "start" | "suggest" | "read" | "call" => Some(run.await),
        _ => None,
    }
}

/// GET /api/connectors/catalog|installed|discover|tools|resources, and POST
/// /api/connectors/install|remove|signin|start|suggest|read|call, for the dashboard front.
pub fn router(connectors: Arc<Connectors>) -> axum::Router {
    axum::Router::new()
        .route(
            "/api/connectors/{*route}",
            axum::routing::get(get).post(post),
        )
        .with_state(connectors)
}
