// SPDX-License-Identifier: AGPL-3.0-only
//! The seeding-only public pool: model and expert packages served by any node (docs/seeding.md).
//!
//! A package (a model's base files, or one expert file) is described by a manifest signed by the
//! Asyml8 release key: the package's files, cut into fixed-size chunks, and the BLAKE3 hash of
//! every chunk. A receiver checks the manifest's signature against the release keys it ships with,
//! then fetches chunks from several peers at once and checks each chunk's hash before writing it.
//! No trust in the serving peer is needed, so any node, certified or not, may seed.
//!
//! * blake3.rs    the hash
//! * manifest.rs  build, sign and verify manifests (Ed25519 JWS, auth/jose.rs)
//! * fetch.rs     parallel chunk fetch with per-chunk checks, resume and origin fallback
//! * origin.rs    origins over HTTPS (Range requests)
//! * peers.rs     the penalty book: bad peers lose selection weight, then are blocked a while
//! * store.rs     the packages held, and serving their verified chunks under the policy
//! * policy.rs    the contribution policy (idle, battery, link type, thermal)
//! * receipts.rs  seeding receipts signed by the receiver, kept for the credits ledger
//! * cli.rs       the release tooling's commands (`brahma-expertd seed-manifest`, `seed-keys`)
//!
//! Seeding grants no other access: a seeding peer is not allowlisted, admitted or given any work
//! (publicnet.rs, "Records never grant access").
//!
//! The node turns it on with its federation settings (op `membership`, membership.rs): a
//! `seeding` object `{"dir": <node dir>, "release_keys": [JWK or 64 hex], "origins": [https URL],
//! "max_mbps": n}` next to the node key path. Files: `<node dir>/seeding/seeds/` (held packages,
//! manifest and root per package), `<node dir>/seeding/peers.json` (penalty book),
//! `<node dir>/seeding/packages/<package>` (fetched packages) and
//! `<node dir>/receipts/seeding.jsonl` (receipts this node signed as a receiver).
//!
//! Ops, served natively on the node's ports (server.rs):
//!
//! * open, on every port, without a session on the federation port (OPEN_OPS): `seed_have`
//!   `{"manifests": [hash]}` -> `{"have": [...]}`, `seed_chunk` `{"manifest", "chunk"}` ->
//!   `{"data": base64}`;
//! * the owner's, on the LAN port only (OWNER_OPS): `seed_fetch` `{"manifest": jws, "peers":
//!   ["KEY@host:port"]}` (no peers: the DHT's providers of `seed:<manifest hash>`), `seed_add`
//!   `{"manifest", "root"}`, `seed_status`, `seed_receipts` `{"after", "limit"}` or `{"totals"}`.
//!
//! The node's telemetry reads `seeding` in control `status`. Every bad chunk is told to the node
//! over the bridge (`front_seed_bad` `{key, reason}`: its compute reputation records a mismatch).
//! While the policy allows serving, a public node advertises `seed:<manifest hash>` in the DHT for
//! each package it holds (PublicNet::set_extra_items), checked every POLICY_EVERY.

pub mod blake3;
pub mod cli;
pub mod fetch;
pub mod manifest;
pub mod origin;
pub mod peers;
pub mod policy;
pub mod receipts;
pub mod store;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use serde_json::{json, Value};
use tonic::transport::Channel;

use crate::lanmesh::{self, Identity};
use crate::pb;
use crate::server::{Engine, Listener};
use fetch::{Fetcher, GrpcPeer, Peer};
use manifest::Trusted;
use origin::Origin;
use peers::PeerBook;
use receipts::ReceiptLog;
use store::{SeedStore, Server};

/// Reachable on every port, without a session on the federation port.
pub const OPEN_OPS: [&str; 2] = ["seed_have", "seed_chunk"];
/// The owner's: the LAN port only.
pub const OWNER_OPS: [&str; 4] = ["seed_fetch", "seed_add", "seed_status", "seed_receipts"];
pub const MAX_REQUEST_BYTES: usize = 16 * 1024;
/// How often the policy is asked when nobody asks for chunks (the DHT advertisement follows it).
pub const POLICY_EVERY: Duration = Duration::from_secs(30);
/// Peers dialled for one fetch at most.
const MAX_PEERS: usize = 64;
const DIAL_TIMEOUT: Duration = Duration::from_secs(10);

/// Seeding on this node: off until the node's federation settings turn it on.
#[derive(Default)]
pub struct Seeding {
    node: Mutex<Option<(Value, Arc<Node>)>>,
}

impl Seeding {
    pub fn get(&self) -> Option<Arc<Node>> {
        self.node.lock().unwrap().as_ref().map(|(_, n)| n.clone())
    }

    /// Turn seeding on with `settings` (or off with None); the same settings again change nothing.
    pub fn configure(
        &self,
        engine: &Arc<Engine>,
        identity: &Path,
        settings: Option<&Value>,
    ) -> Result<(), String> {
        let mut cur = self.node.lock().unwrap();
        if cur.as_ref().map(|(s, _)| s) == settings {
            return Ok(());
        }
        if let Some((_, old)) = cur.take() {
            old.stop();
        }
        let Some(s) = settings else {
            return Ok(());
        };
        let node = Node::start(engine, identity, s)?;
        log::info!(
            "seeding: on ({} trusted release keys, {} packages held, {} origins)",
            node.fetcher.trusted.len(),
            node.store.hashes().len(),
            node.origins.len()
        );
        *cur = Some((s.clone(), node));
        Ok(())
    }

    /// For control `status`: null while off.
    pub fn status(&self) -> Value {
        self.get().map_or(Value::Null, |n| n.summary())
    }

    /// The answer to a seed op on `listener` (None for any other op).
    pub async fn control(
        &self,
        listener: Listener,
        op: &str,
        raw: &str,
        peer: Option<IpAddr>,
    ) -> Option<pb::ControlResponse> {
        let r = self.op(listener, op, raw, peer).await?;
        Some(match r {
            Ok(v) => pb::ControlResponse {
                ok: true,
                json: v.to_string(),
                error: String::new(),
            },
            Err(error) => pb::ControlResponse {
                ok: false,
                json: String::new(),
                error,
            },
        })
    }

    async fn op(
        &self,
        listener: Listener,
        op: &str,
        raw: &str,
        peer: Option<IpAddr>,
    ) -> Option<Result<Value, String>> {
        let open = OPEN_OPS.contains(&op);
        if !open && !OWNER_OPS.contains(&op) {
            return None;
        }
        if !open && listener == Listener::Federation {
            return Some(Err(format!("{op} is the owner's (LAN port only)")));
        }
        let node = self.get();
        if op == "seed_status" && node.is_none() {
            return Some(Ok(json!({"on": false})));
        }
        let Some(node) = node else {
            return Some(Err("seeding is off on this node".into()));
        };
        if open && raw.len() > MAX_REQUEST_BYTES {
            return Some(Err("request too large".into()));
        }
        let p: Value = if raw.is_empty() {
            json!({})
        } else {
            match serde_json::from_str(raw) {
                Ok(v) => v,
                Err(e) => return Some(Err(format!("bad request: {e}"))),
            }
        };
        Some(match op {
            "seed_have" | "seed_chunk" => node.server.handle(op, &p, peer).await,
            "seed_fetch" => node.fetch(&p).await,
            "seed_add" => node.add(&p).await,
            "seed_status" => Ok(node.summary()),
            _ => Ok(node.receipts_op(&p)),
        })
    }
}

/// Seeding while on: the store and its server, the fetcher, the receipt log.
pub struct Node {
    dir: PathBuf,
    store: Arc<SeedStore>,
    server: Server,
    fetcher: Fetcher,
    receipts: Arc<ReceiptLog>,
    origins: Vec<Origin>,
    engine: Weak<Engine>,
    /// address -> (key, channel pinned to it)
    channels: Mutex<HashMap<String, (String, Channel)>>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

/// A package name as one directory name.
fn safe_name(package: &str) -> String {
    package
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .take(200)
        .collect()
}

impl Node {
    fn start(engine: &Arc<Engine>, identity: &Path, s: &Value) -> Result<Arc<Node>, String> {
        let dir = PathBuf::from(
            s.get("dir")
                .and_then(Value::as_str)
                .ok_or("seeding.dir missing")?,
        );
        let trusted: Trusted = manifest::trusted_keys(&strings(s.get("release_keys")))?;
        let origins = strings(s.get("origins"))
            .iter()
            .map(|o| Origin::new(o, false))
            .collect::<Result<Vec<_>, _>>()?;
        let mbps = s
            .get("max_mbps")
            .and_then(Value::as_f64)
            .filter(|m| *m > 0.0);
        let ident = Arc::new(Identity::from_pem_file(identity)?);
        let io = |e: std::io::Error| format!("seeding: {e}");
        let sd = dir.join("seeding");
        store::private_dir(&sd).map_err(io)?;
        let store = Arc::new(SeedStore::open(&sd.join("seeds"), &trusted).map_err(io)?);
        let receipts =
            Arc::new(ReceiptLog::open(&dir.join("receipts").join("seeding.jsonl")).map_err(io)?);
        let book = Arc::new(Mutex::new(PeerBook::open(Some(sd.join("peers.json")))));
        let mut fetcher = Fetcher::new(ident, trusted, book);
        fetcher.receipts = Some(receipts.clone());
        fetcher.store = Some(store.clone());
        let weak = Arc::downgrade(engine);
        fetcher.on_bad = Some(Box::new(move |key, why| tell_node(&weak, key, why)));
        let node = Arc::new(Node {
            dir,
            server: Server::new(
                store.clone(),
                Box::new(policy::default_probe),
                mbps.map(|m| m * 1e6),
            ),
            store,
            fetcher,
            receipts,
            origins,
            engine: Arc::downgrade(engine),
            channels: Mutex::new(HashMap::new()),
            task: Mutex::new(None),
        });
        let me = Arc::downgrade(&node);
        *node.task.lock().unwrap() = Some(tokio::spawn(async move {
            loop {
                let Some(n) = me.upgrade() else {
                    return;
                };
                n.server.serving(true).await;
                n.advertise();
                drop(n);
                tokio::time::sleep(POLICY_EVERY).await;
            }
        }));
        Ok(node)
    }

    fn stop(&self) {
        if let Some(t) = self.task.lock().unwrap().take() {
            t.abort();
        }
        if let Some(net) = self.engine.upgrade().and_then(|e| e.membership.public()) {
            net.set_extra_items(Vec::new());
        }
    }

    /// What the DHT hears this node provides: its packages while the policy allows serving.
    fn advertise(&self) {
        let Some(net) = self.engine.upgrade().and_then(|e| e.membership.public()) else {
            return;
        };
        let serving = self.server.last().is_some_and(|(ok, _)| ok);
        let items = if serving {
            self.store
                .hashes()
                .iter()
                .map(|h| format!("seed:{h}"))
                .collect()
        } else {
            Vec::new()
        };
        net.set_extra_items(items);
    }

    pub fn summary(&self) -> Value {
        let f = &self.fetcher;
        json!({"on": true, "trusted_keys": f.trusted.len(), "serve": self.server.summary(),
               "peers": f.book.lock().unwrap().summary(), "fetch": *f.stats.lock().unwrap(),
               "receipts": self.receipts.count(),
               "origins": self.origins.iter().map(|o| o.base.clone()).collect::<Vec<_>>(),
               "packages": self.store.packages()})
    }

    fn receipts_op(&self, p: &Value) -> Value {
        if crate::canon::truthy(p.get("totals")) {
            return json!({"totals": self.receipts.totals(), "check": self.receipts.verify()});
        }
        let after = p.get("after").and_then(Value::as_i64).unwrap_or(-1);
        let limit = p
            .get("limit")
            .and_then(Value::as_i64)
            .unwrap_or(500)
            .clamp(1, 1000);
        json!({"entries": self.receipts.page(after, limit as usize), "count": self.receipts.count()})
    }

    async fn add(&self, p: &Value) -> Result<Value, String> {
        let token = p.get("manifest").and_then(Value::as_str).unwrap_or("");
        let man = manifest::verify(token, &self.fetcher.trusted)
            .map_err(|e| format!("bad manifest: {e}"))?;
        let root = std::path::absolute(p.get("root").and_then(Value::as_str).unwrap_or(""))
            .map_err(|e| e.to_string())?;
        let (store, m) = (self.store.clone(), man.clone());
        tokio::task::spawn_blocking(move || store.add(&m, &root, false))
            .await
            .map_err(|e| e.to_string())??;
        self.advertise();
        Ok(json!({"manifest": man.hash, "package": man.package, "bytes": man.total_size}))
    }

    async fn fetch(&self, p: &Value) -> Result<Value, String> {
        let token = p.get("manifest").and_then(Value::as_str).unwrap_or("");
        // refused before any path is made
        let man = manifest::verify(token, &self.fetcher.trusted)
            .map_err(|e| format!("bad manifest: {e}"))?;
        let dest = self
            .dir
            .join("seeding")
            .join("packages")
            .join(safe_name(&man.package));
        let peers = self.peers(&man.hash, &strings(p.get("peers"))).await;
        let mut origins: Vec<Origin> = Vec::new();
        for o in self
            .origins
            .iter()
            .map(|o| o.base.clone())
            .chain(man.origins())
        {
            let o = Origin::new(&o, false)?;
            if !origins.iter().any(|x| x.base == o.base) {
                origins.push(o);
            }
        }
        let r = self
            .fetcher
            .fetch(token, &dest, &peers, &origins)
            .await
            .map_err(|e| e.message)?;
        self.advertise();
        let mut v = r.to_json();
        v["dest"] = json!(dest.to_string_lossy());
        Ok(v)
    }

    /// The peers for `KEY@host:port` entries, or the DHT's providers of seed:<manifest hash>, each
    /// on a channel pinned to its key (a peer that cannot be reached is left out).
    async fn peers(&self, mhash: &str, given: &[String]) -> Vec<Arc<dyn Peer>> {
        let mut entries: Vec<(String, String)> = given
            .iter()
            .filter_map(|e| e.split_once('@'))
            .filter(|(k, a)| lanmesh::valid_key(k) && !a.is_empty())
            .map(|(k, a)| (k.to_string(), a.to_string()))
            .collect();
        let net = self.engine.upgrade().and_then(|e| e.membership.public());
        if let (true, Some(net)) = (entries.is_empty(), net) {
            for b in net.find_providers(&format!("seed:{mhash}")).await {
                let key = b.get("key").and_then(Value::as_str);
                let addr = b
                    .get("addrs")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first());
                if let (Some(k), Some(a)) = (key, addr.and_then(Value::as_str)) {
                    entries.push((k.to_string(), a.to_string()));
                }
            }
        }
        let mut out: Vec<Arc<dyn Peer>> = Vec::new();
        for (key, addr) in entries.into_iter().take(MAX_PEERS) {
            match self.channel(&addr, &key).await {
                Ok(channel) => out.push(Arc::new(GrpcPeer {
                    key,
                    address: addr,
                    channel,
                })),
                Err(e) => log::info!(
                    "seeding: peer {} at {addr} unreachable: {e}",
                    peers::short(&key)
                ),
            }
        }
        out
    }

    /// A channel to `address` pinned to `key` (its own few, never a mesh peer's).
    async fn channel(&self, address: &str, key: &str) -> Result<Channel, String> {
        if let Some((k, c)) = self.channels.lock().unwrap().get(address) {
            if k == key {
                return Ok(c.clone());
            }
        }
        let cert = crate::fedcert::pinned(address, key, DIAL_TIMEOUT).await?;
        let c = crate::client::pinned_channel(address, cert).map_err(|e| e.to_string())?;
        let mut ch = self.channels.lock().unwrap();
        if ch.len() >= MAX_PEERS {
            ch.clear();
        }
        ch.insert(address.to_string(), (key.to_string(), c.clone()));
        Ok(c)
    }
}

/// A bad chunk, told to the node (its compute reputation records a mismatch).
fn tell_node(engine: &Weak<Engine>, key: &str, why: &str) {
    let Some(b) = engine.upgrade().and_then(|e| e.bridge()) else {
        return;
    };
    let req = crate::pb::ControlRequest {
        op: "front_seed_bad".into(),
        json: json!({"key": key, "reason": why}).to_string(),
    };
    tokio::spawn(async move {
        if let Err(e) = b.client().control(b.own(req)).await {
            log::info!(
                "seeding: could not tell the node of a bad chunk: {}",
                e.message()
            );
        }
    });
}
