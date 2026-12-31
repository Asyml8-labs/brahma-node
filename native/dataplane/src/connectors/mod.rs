// SPDX-License-Identifier: AGPL-3.0-only
//! Connectors: MCP servers the user connected (docs/connectors.md).
//!
//! catalog.rs is the marketplace, store.rs what is installed, client.rs a connection to one
//! server, oauth.rs the sign-in to a service, discovery.rs what could be connected, suggest.rs a suggestion for the
//! marketplace, web.rs the dashboard's API and cli.rs the `brahma connectors` command. This file is what they and the chat call.
//!
//! Whatever a connector returns is marked `"untrusted": true`: it is data from third-party code
//! and from what that code read (files, web pages, messages), and the chat frames it as data,
//! never as instructions. A tool that can change something runs only with the user's yes.

pub(crate) mod bundled;
pub mod catalog;
pub mod cli;
pub(crate) mod client;
pub mod discovery;
mod drives;
pub mod files;
mod oauth;
pub mod store;
mod suggest;
pub mod web;

#[cfg(test)]
mod tests;

pub use client::Limits;

use crate::chatapi::pyjson;
use catalog::{requires_confirmation, Catalog, Entry};
use client::Conn;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use store::{Item, Store};

/// Characters of one block handed to the chat, and of all of them.
const CONTEXT_BLOCK: usize = 32_000;
const CONTEXT_TOTAL: usize = 96_000;

/// Why something was not done, in words for the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// what was asked for can't be: the asker can change it
    Bad(String),
    /// a server or this machine failed
    Failed(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Refusal::Bad(s) | Refusal::Failed(s)) = self;
        f.write_str(s)
    }
}

impl std::error::Error for Refusal {}

pub type Res<T> = Result<T, Refusal>;

fn bad<T>(msg: String) -> Res<T> {
    Err(Refusal::Bad(msg))
}

fn user_home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Run what may wait on the disk, the Keychain or a network share.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Res<T> + Send + 'static) -> Res<T> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|e| Err(Refusal::Failed(e.to_string())))
}

/// A sign-in under way, or how the last one failed.
enum Signing {
    Waiting(tokio::task::AbortHandle),
    Failed(String),
}

/// This machine's connectors.
pub struct Connectors {
    pub catalog: Catalog,
    store: Store,
    limits: Limits,
    home: PathBuf,
    log: PathBuf,
    conns: Mutex<HashMap<String, Arc<Conn>>>,
    signing: Mutex<HashMap<String, Signing>>,
    /// the task that stops unused servers runs
    watched: AtomicBool,
}

impl Connectors {
    pub fn new(home: &Path, catalog: Catalog, keychain: bool, limits: Limits) -> Connectors {
        Connectors {
            catalog,
            store: Store::new(home, keychain),
            limits,
            home: home.to_path_buf(),
            log: home.join("logs").join("connectors.log"),
            conns: Mutex::default(),
            signing: Mutex::default(),
            watched: AtomicBool::new(false),
        }
    }

    /// With this process's settings (`BRAHMA_CONNECTOR_*`).
    pub fn from_env(home: &Path) -> Connectors {
        let extra = std::env::var_os(catalog::EXTRA_ENV).map(PathBuf::from);
        let catalog = Catalog::load(extra.as_deref())
            .or_else(|e| {
                log::warn!("connectors: {e}; using Brahma's own catalog alone");
                Catalog::load(None)
            })
            .expect("catalog.json");
        let mut limits = Limits::default();
        let idle = std::env::var("BRAHMA_CONNECTOR_IDLE_S").ok();
        if let Some(s) = idle.and_then(|v| Duration::try_from_secs_f64(v.parse().ok()?).ok()) {
            limits.idle = s;
        }
        Connectors::new(home, catalog, Store::has_keychain(), limits)
    }

    fn conns(&self) -> MutexGuard<'_, HashMap<String, Arc<Conn>>> {
        self.conns.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn signing(&self) -> MutexGuard<'_, HashMap<String, Signing>> {
        self.signing.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn item(&self, id: &str) -> Res<(Item, &Entry)> {
        let item = self
            .store
            .get(&self.catalog, id)
            .ok_or_else(|| Refusal::Bad(format!("connector '{id}' is not installed")))?;
        let entry = self.catalog.get(&item.catalog_id)?;
        Ok((item, entry))
    }

    /// The connection for an installed connector, and its catalog entry. The list on disk is read
    /// each time, because `brahma connectors` changes it too.
    async fn conn(self: &Arc<Self>, id: &str) -> Res<(Arc<Conn>, &Entry)> {
        let (me, id) = (self.clone(), id.to_string());
        let (conn, old) = blocking(move || {
            let (item, entry) = me.item(&id)?;
            if !item.enabled {
                return bad(format!("connector '{id}' is disabled"));
            }
            if let Some(c) = me.conns().get(&id).filter(|c| c.item == item) {
                return Ok((c.clone(), None));
            }
            let dir = me.store.work_dir(&id)?;
            let run = entry.render(&item.config, &me.store.secrets_for(&item), &dir)?;
            let mut conns = me.conns();
            if let Some(c) = conns.get(&id).filter(|c| c.item == item) {
                return Ok((c.clone(), None)); // another request was first
            }
            let mut limits = me.limits;
            if entry.has_window() {
                limits.idle *= 6; // half an hour: the user may be signing in, code and all
            }
            let new = Arc::new(Conn::new(
                item,
                run,
                me.store.clone(),
                limits,
                me.log.clone(),
            ));
            let old = conns.insert(id, new.clone());
            Ok((new, old))
        })
        .await?;
        if let Some(old) = old {
            old.close().await;
        }
        self.watch();
        let entry = self.catalog.get(&conn.item.catalog_id)?;
        Ok((conn, entry))
    }

    /// Stop the servers nobody used for a while, and those `brahma connectors` removed.
    fn watch(self: &Arc<Self>) {
        if self.watched.swap(true, Ordering::Relaxed) {
            return;
        }
        let every =
            (self.limits.idle / 4).clamp(Duration::from_millis(200), Duration::from_secs(30));
        let me = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                let Some(me) = me.upgrade() else { return };
                if me.conns().is_empty() {
                    continue;
                }
                let kept = me.store.installed(&me.catalog);
                let mut done = Vec::new();
                me.conns().retain(|_, c| {
                    let keep = !c.idle() && kept.contains(&c.item);
                    if !keep {
                        done.push(c.clone());
                    }
                    keep
                });
                for c in done {
                    c.close().await;
                }
            }
        });
    }

    // -- the API ----------------------------------------------------------------------------------

    pub fn public_catalog(&self) -> Value {
        self.catalog.iter().map(Entry::public).collect()
    }

    pub fn installed(&self) -> Value {
        let conns = self.conns();
        let signing = self.signing();
        let rows = self.store.installed(&self.catalog).into_iter().map(|i| {
            let entry = self.catalog.find(&i.catalog_id);
            let conn = conns.get(&i.id);
            let signed_in = self.store.signed_in(&i.id);
            let sign_in = entry
                .filter(|e| e.signs_in())
                .map(|_| match signing.get(&i.id) {
                    Some(Signing::Waiting(_)) => "waiting",
                    _ if signed_in => "done",
                    _ => "needed",
                });
            let failed = signing.get(&i.id).and_then(|s| match s {
                Signing::Failed(e) => Some(e.clone()),
                Signing::Waiting(_) => None,
            });
            json!({
                "id": i.id, "catalog_id": i.catalog_id, "config": i.config,
                "name": entry.map_or(i.catalog_id.as_str(), |e| e.name.as_str()),
                "enabled": i.enabled, "installed_at": i.installed_at, "system": i.system,
                // the user gave it a key of their own
                "keyed": !i.secret_fields.is_empty(),
                // one that left the catalog: assume the most
                "writes": entry.map_or(true, |e| e.access.writes),
                "remote_service": entry.and_then(|e| e.access.remote_service.as_ref()),
                "running": conn.is_some_and(|c| c.running()),
                // null: there is nothing to sign in to
                "sign_in": sign_in,
                "error": failed.or_else(|| conn.and_then(|c| c.error())),
            })
        });
        rows.collect()
    }

    /// Record a connector the user consented to. Every field is checked; secrets go to the
    /// Keychain (or a 0600 file) and are never returned.
    pub fn install(
        &self,
        catalog_id: &str,
        config: &Map<String, Value>,
        secrets: &Map<String, Value>,
    ) -> Res<Value> {
        let (cfg, sec) = self.catalog.get(catalog_id)?.validate(config, secrets)?;
        let i = self.store.add(catalog_id, cfg, &sec)?;
        Ok(
            json!({"id": i.id, "catalog_id": i.catalog_id, "config": i.config,
                  "enabled": i.enabled, "installed_at": i.installed_at}),
        )
    }

    /// Start signing in to a connector's service: the address of its page, for the user's browser.
    /// `installed` tells when it is done. One asked for again starts over.
    pub async fn sign_in(self: &Arc<Self>, id: &str) -> Res<Value> {
        let (me, i) = (self.clone(), id.to_string());
        let (run, name) = blocking(move || {
            let (item, entry) = me.item(&i)?;
            let dir = me.store.work_dir(&i)?;
            let run = entry.render(&item.config, &me.store.secrets_for(&item), &dir)?;
            Ok((run, entry.name.clone()))
        })
        .await?;
        let catalog::Run::Http {
            url,
            sign_in: Some(ask),
            ..
        } = run
        else {
            return bad(format!("{id} has nothing to sign in to"));
        };
        let waiting = oauth::begin(&self.store, id, &url, &ask)
            .await
            .map_err(|e| Refusal::Failed(format!("{name}: {e}")))?;
        let page = waiting.url.clone();
        let (me, i) = (self.clone(), id.to_string());
        // held until the task is noted, so that it can't end before that
        let mut signing = self.signing();
        let task = tokio::spawn(async move {
            let done = waiting.finish(&name).await;
            // the connection with the old sign-in, or the failure to have one
            let old = me.conns().remove(&i);
            match done {
                Ok(()) => me.signing().remove(&i),
                Err(e) => me.signing().insert(i, Signing::Failed(e)),
            };
            if let Some(old) = old {
                old.close().await;
            }
        });
        let new = Signing::Waiting(task.abort_handle());
        if let Some(Signing::Waiting(old)) = signing.insert(id.into(), new) {
            old.abort();
        }
        Ok(json!({ "url": page }))
    }

    /// Whether there was one to remove.
    pub async fn remove(self: &Arc<Self>, id: &str) -> Res<bool> {
        if self.store.get(&self.catalog, id).is_some_and(|i| i.system) {
            return bad(format!(
                "{id} is a system connector: it is always on and can't be removed"
            ));
        }
        if let Some(Signing::Waiting(task)) = self.signing().remove(id) {
            task.abort();
        }
        let conn = self.conns().remove(id);
        if let Some(c) = conn {
            c.close().await;
        }
        let (me, id) = (self.clone(), id.to_string());
        blocking(move || me.store.remove(&id)).await
    }

    pub async fn start(self: &Arc<Self>, id: &str) -> Res<Value> {
        let (conn, _) = self.conn(id).await?;
        conn.start().await?;
        Ok(json!({"running": true, "server": conn.server()}))
    }

    pub async fn tools(self: &Arc<Self>, id: &str) -> Res<Vec<Value>> {
        let (conn, entry) = self.conn(id).await?;
        let mut tools = conn.tools().await?.to_vec();
        for t in &mut tools {
            t["needs_confirmation"] = needs_yes(entry, t).into();
        }
        Ok(tools)
    }

    pub async fn resources(self: &Arc<Self>, id: &str) -> Res<Value> {
        let (conn, _) = self.conn(id).await?;
        Ok(untrusted(id, json!({"resources": conn.resources().await?})))
    }

    pub async fn read(self: &Arc<Self>, id: &str, uri: &str) -> Res<Value> {
        let (conn, _) = self.conn(id).await?;
        Ok(untrusted(id, conn.read(uri).await?))
    }

    /// Call a tool. One that can change something (catalog.rs `requires_confirmation`) is not
    /// called, and `needs_confirmation` is the answer, unless the user `confirmed` it.
    pub async fn call(
        self: &Arc<Self>,
        id: &str,
        tool: &str,
        args: Map<String, Value>,
        confirmed: bool,
    ) -> Res<Value> {
        let (conn, entry) = self.conn(id).await?;
        let tools = conn.known_tools().await?;
        let Some(t) = tools.iter().find(|t| t["name"] == *tool) else {
            return bad(format!("{id} has no tool '{tool}'"));
        };
        if !confirmed && needs_yes(entry, t) {
            return Ok(
                json!({"needs_confirmation": true, "connector": id, "tool": tool,
                             "args": args, "description": t["description"]}),
            );
        }
        Ok(untrusted(id, conn.call(tool, args).await?))
    }

    /// What the chat attaches for its picks, `{connector_id, uri}` or `{connector_id, tool,
    /// args}`: one block each, `{connector_id, name, source, body, truncated}`, with an `error`
    /// in place of a body for one that failed. Only read-only tools run here.
    pub async fn context(self: &Arc<Self>, selections: &[Value]) -> Vec<Value> {
        let mut out = Vec::new();
        let mut room = CONTEXT_TOTAL;
        for sel in selections {
            let get = |k: &str| sel.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
            let (id, tool) = (get("connector_id").unwrap_or(""), get("tool").unwrap_or(""));
            let source = match get("uri") {
                Some(u) => u.to_string(),
                None => format!("tool:{tool}"),
            };
            let name = self.item(id).ok().map(|(_, e)| e.name.clone());
            let mut block = json!({"connector_id": id, "source": source, "untrusted": true,
                                   "name": name, "body": "", "truncated": false});
            let got = async {
                if let Some(uri) = get("uri") {
                    return self.read(id, uri).await;
                }
                let args = sel.get("args").and_then(Value::as_object).cloned();
                let r = self.call(id, tool, args.unwrap_or_default(), false).await?;
                if r["needs_confirmation"] == true {
                    return bad(format!(
                        "{tool} can change things; the chat runs read-only tools only"
                    ));
                }
                Ok(r)
            };
            match got.await {
                Ok(r) => {
                    let body = text_of(&r);
                    let cut = pyjson::cut(&body, room.min(CONTEXT_BLOCK));
                    room -= cut.chars().count();
                    block["truncated"] = (cut.len() < body.len() || r["truncated"] == true).into();
                    block["body"] = cut.into();
                }
                Err(e) => block["error"] = pyjson::cut(&e.to_string(), 300).into(),
            }
            out.push(block);
        }
        out
    }
}

fn needs_yes(entry: &Entry, tool: &Value) -> bool {
    let name = tool["name"].as_str().unwrap_or("");
    requires_confirmation(entry, name, &tool["annotations"])
}

fn untrusted(id: &str, mut v: Value) -> Value {
    v["untrusted"] = true.into();
    v["connector"] = id.into();
    v
}

/// The text of a read or a call; what is not text is named, not shown.
pub(crate) fn text_of(r: &Value) -> String {
    let items = r.get("contents").or(r.get("content"));
    let parts: Vec<String> = items
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|c| {
            if let Some(t) = c["text"].as_str() {
                return Some(t.to_string());
            }
            let n = c["bytes"].as_u64()?;
            let kind = c["mime_type"].as_str().or(c["type"].as_str());
            Some(format!(
                "[{} content, {n} bytes, not shown]",
                kind.unwrap_or("binary")
            ))
        })
        .collect();
    match r.get("structured") {
        Some(s) if parts.is_empty() => s.to_string(),
        _ => parts.join("\n"),
    }
}
