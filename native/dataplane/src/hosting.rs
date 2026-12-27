// SPDX-License-Identifier: AGPL-3.0-only
//! Which experts this node hosts, and how their files got here: brahma-expertd owns the hosted
//! set and the expert files under the node's experts directory (the files store.rs maps and
//! `FetchExpert` streams).
//!
//! Control ops served here, natively, for the coordinator and peers over the mesh (server.rs; a
//! federated session may send the placement ops only when it is the coordinator this node
//! follows, and the two checksum ops always):
//!
//! * `host_experts` `{eids, model_id}` -> `{hosted}`: every id must be an expert of a model this
//!   node runs (the whole batch is refused before any is marked otherwise); each is marked
//!   active, its file made from the model source (a hard link, else a copy) and, with a signed
//!   release, its digest checked (a refused one is not hosted).
//! * `pull_expert` `{expert_id, src, model_id}` -> `{checksum, bytes}`: the file from member
//!   `src` (`FetchExpert`), checked on its raw bytes before it replaces anything: the canonical
//!   header and size, the checksum the source sent, this node's model's shape, the file in this
//!   node's model directory when it has one, the signed release. From a source this node does not
//!   trust and with no release to check against, or with no channel to it, the copy proves
//!   nothing: the file is made from this node's own model files instead (`"source": "local"`).
//! * `drop_expert` `{expert_id, model_id}`, `release_expert` `{expert_id, model_id, grace}`: no
//!   longer hosted, now or after `grace` seconds of draining; the file and its kernel files are
//!   removed (not a local copy's, `keep`).
//! * `expert_checksum`, `expert_digest` `{expert_id}` -> the release digest of a hosted expert's
//!   file (expert_format.digest, the same function as verify.expert_digest), one hash per copy of
//!   a file (cached by inode, size and mtime) and one at a time.
//!
//! What only the node knows comes over the control channel (control.rs): `hosting` (its experts
//! directory, model id and models with their source directories, expert ids and shapes, the
//! signed release's digests or why it was refused, the fetch limit, the coordinator it follows,
//! its local copies; on this process's first push also its hosted set, so a restart keeps it),
//! `hosted` (the set and its generation) and `unhost` `{experts, delete}` (experts the node gave
//! up itself: a lease the coordinator dropped, a file its own checks refused). The node's own
//! orders (its coordinator's to itself, a node alone with its model) are the ops above, sent on
//! the control channel too.
//!
//! What the node is told back over the bridge (Bridge::own): `front_hosted` `{hosted, gen,
//! dropped, checked, fresh, pulled}` after every change, so it updates its copy of the set, drops
//! the experts' entries from its own kernel cache, plans precision and pushes `set` (control.rs)
//! for what this process computes; `front_route` `{node}` -> `{address, via, cert, session,
//! trusted}`: how to reach a pull's source (the node's member routing and trust).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use rustls_pki_types::CertificateDer;
use serde::Deserialize;
use serde_json::{json, Value};
use tonic::metadata::MetadataValue;

use crate::bridge::{MODEL_HEADER, VIA_HEADER};
use crate::client::{DataPlane, Trust, SESSION_HEADER};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::Engine;
use crate::store::{check_expert_id, inspect};

/// Every op this module serves for callers over the mesh.
pub const OPS: [&str; 6] = [
    "host_experts",
    "pull_expert",
    "drop_expert",
    "release_expert",
    "expert_checksum",
    "expert_digest",
];
/// Placement ops: from a federated session only the coordinator this node follows.
pub const PLACEMENT_OPS: [&str; 4] = [
    "host_experts",
    "pull_expert",
    "drop_expert",
    "release_expert",
];
/// Kernel files a node keeps beside an expert file (kernels.KERNEL_FILE_NAMES).
const KERNEL_NAMES: [&str; 6] = ["fp32", "int8", "q8_0", "q6_k", "q5_k", "q4_k"];
pub const EXPERT_EXT: &str = ".safetensors";
/// Ids in one `host_experts` order.
const MAX_IDS: usize = 1 << 16;
/// A pull's whole fetch.
const FETCH_TIMEOUT: Duration = Duration::from_secs(60);
/// The longest drain a `release_expert` may ask for.
const MAX_GRACE_S: f64 = 300.0;
/// Digests remembered.
const DIGEST_CACHE: usize = 4096;
/// How long the node may take to take news of a change, or to name a route.
const ASK_NODE: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Active,
    Draining,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            State::Active => "active",
            State::Draining => "draining",
        }
    }
    fn parse(s: &str) -> Option<State> {
        match s {
            "active" => Some(State::Active),
            "draining" => Some(State::Draining),
            _ => None,
        }
    }
}

/// One model the node runs: "" is the primary (bare ids), an extra model its slug.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Model {
    /// the model source's experts directory
    pub source: PathBuf,
    /// the model's expert ids (bare); None: not checked
    #[serde(default)]
    pub ids: Option<HashSet<String>>,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub layers: Value,
    #[serde(default)]
    pub experts_per_layer: Value,
    /// 0 when unknown (no shape check)
    #[serde(default)]
    pub hidden: usize,
    #[serde(default)]
    pub ffn: usize,
}

/// What the node tells this process (`hosting`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Config {
    /// the node's experts directory (extra models' files in its subdirectories)
    pub dir: PathBuf,
    #[serde(default)]
    pub model_id: Option<String>,
    pub models: HashMap<String, Model>,
    /// the signed release's expert digests, when the model has a release that verified
    #[serde(default)]
    pub release: Option<HashMap<String, String>>,
    /// why the model's release was refused (then no expert is served)
    #[serde(default)]
    pub release_error: Option<String>,
    /// the most bytes a pulled file may have
    #[serde(default)]
    pub fetch_limit: u64,
    /// the coordinator this node follows (None when it is one)
    #[serde(default)]
    pub followed: Option<i64>,
    /// local copies (--local-chats): their files stay when placement takes them away
    #[serde(default)]
    pub keep: HashSet<String>,
}

/// (inode, size, mtime ns) of a file: one copy of it.
type Tag = (u64, u64, i128);

fn tag(f: &std::fs::File) -> Option<Tag> {
    let m = f.metadata().ok()?;
    #[cfg(unix)]
    let ino = std::os::unix::fs::MetadataExt::ino(&m);
    #[cfg(windows)]
    let ino = file_index(f)?;
    #[cfg(not(any(unix, windows)))]
    let ino = 0u64;
    let mtime = m
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as i128);
    Some((ino, m.len(), mtime))
}

/// The NTFS file index (Python's `st_ino` on Windows): a replaced file gets a new one even when its
/// size and write time match the old copy's.
#[cfg(windows)]
fn file_index(f: &std::fs::File) -> Option<u64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
    };
    // SAFETY: a live file handle, and a pointer to a zeroed struct of the type the call fills
    let (ok, info) = unsafe {
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        (
            GetFileInformationByHandle(f.as_raw_handle() as _, &mut info),
            info,
        )
    };
    (ok != 0).then(|| (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow))
}

/// A refusal as the node's Control answers one: `<Python exception name>: <why>`.
fn err(kind: &str, why: impl std::fmt::Display) -> String {
    format!("{kind}: {why}")
}

fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// (namespace, bare id): "slug:L1.E2" -> ("slug", "L1.E2"); a bare id has namespace "".
pub fn split(eid: &str) -> (&str, &str) {
    eid.rsplit_once(':').unwrap_or(("", eid))
}

/// The hosted set and what this module knows about the node.
#[derive(Default)]
pub struct Hosting {
    cfg: RwLock<Option<Arc<Config>>>,
    state: Mutex<BTreeMap<String, State>>,
    /// bumped on every change of `state`
    gen: AtomicU64,
    /// the node pushed its set once (later pushes leave this process's own)
    seeded: AtomicBool,
    /// one change and its news at a time, so the node hears them in order
    changes: tokio::sync::Mutex<()>,
    digests: Mutex<HashMap<PathBuf, (Tag, String)>>,
    /// one digest computed at a time (any session peer can ask)
    hashing: tokio::sync::Mutex<()>,
    client: OnceLock<Option<DataPlane>>,
    /// release_expert's drains: the generation of each expert's latest release
    drains: Mutex<HashMap<String, u64>>,
}

/// How to reach a pull's source, from the node (`front_route`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Route {
    pub address: String,
    /// a far peer reached through this LAN address's node (gateway.py): its node id
    #[serde(default)]
    pub via: Option<i64>,
    /// a federated peer's pinned certificate, DER as hex
    #[serde(default)]
    pub cert: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
    /// the node trusts the source (privacy.Trust)
    #[serde(default)]
    pub trusted: bool,
}

impl Route {
    /// The channel's trust: exactly a federated peer's pinned certificate, else the LAN's.
    pub fn trust(&self) -> Result<Trust, String> {
        Ok(match &self.cert {
            Some(c) => Trust::Pinned {
                cert: CertificateDer::from(hex::decode(c).map_err(|e| e.to_string())?),
                session: self.session.clone(),
            },
            None => Trust::Lan,
        })
    }

    /// The headers a call on this route carries: the far peer a gateway forwards it to, and a
    /// pinned peer's session.
    pub fn stamp<T>(&self, req: &mut tonic::Request<T>) {
        let md = req.metadata_mut();
        if let Some(v) = self
            .via
            .and_then(|v| MetadataValue::try_from(v.to_string()).ok())
        {
            md.insert(VIA_HEADER, v);
        }
        if let (Some(s), Some(_)) = (&self.session, &self.cert) {
            if let Ok(v) = MetadataValue::try_from(s.as_str()) {
                md.insert(SESSION_HEADER, v);
            }
        }
    }
}

/// What `front_hosted` carries besides the set.
#[derive(Default)]
struct News {
    dropped: Vec<String>,
    checked: Vec<String>,
    fresh: Vec<String>,
    pulled: Option<(i64, usize)>,
}

impl Hosting {
    pub fn config(&self) -> Result<Arc<Config>, String> {
        self.cfg.read().unwrap().clone().ok_or_else(|| {
            err(
                "RuntimeError",
                "this node is starting (no hosting settings yet)",
            )
        })
    }

    /// The hosted set: id -> "active" | "draining".
    pub fn snapshot(&self) -> BTreeMap<String, &'static str> {
        self.state
            .lock()
            .unwrap()
            .iter()
            .map(|(e, s)| (e.clone(), s.name()))
            .collect()
    }

    pub fn gen(&self) -> u64 {
        self.gen.load(Ordering::SeqCst)
    }

    pub fn state_of(&self, eid: &str) -> Option<State> {
        self.state.lock().unwrap().get(eid).copied()
    }

    fn set(&self, eid: &str, s: State) {
        self.state.lock().unwrap().insert(eid.to_string(), s);
        self.gen.fetch_add(1, Ordering::SeqCst);
    }

    fn remove(&self, eid: &str) -> bool {
        let gone = self.state.lock().unwrap().remove(eid).is_some();
        if gone {
            self.gen.fetch_add(1, Ordering::SeqCst);
        }
        gone
    }

    fn reply(&self) -> Value {
        json!({"ok": true, "hosted": self.snapshot(), "gen": self.gen()})
    }

    /// `hosting`: the node's settings; on the first push also its hosted set.
    pub fn configure(&self, req: &Value) -> Value {
        let cfg: Config = match Config::deserialize(req) {
            Ok(c) => c,
            Err(e) => return json!({"ok": false, "error": format!("hosting: {e}")}),
        };
        *self.cfg.write().unwrap() = Some(Arc::new(cfg));
        if !self.seeded.swap(true, Ordering::SeqCst) {
            if let Some(Value::Object(m)) = req.get("hosted") {
                let mut st = self.state.lock().unwrap();
                for (e, s) in m {
                    if let (Ok(()), Some(s)) =
                        (check_expert_id(e), s.as_str().and_then(State::parse))
                    {
                        st.insert(e.clone(), s);
                    }
                }
                self.gen.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.reply()
    }

    /// `unhost`: experts the node gave up itself (their files removed with `delete`).
    pub fn unhost(&self, req: &Value) -> Value {
        let ids: Vec<String> = req
            .get("experts")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let delete = req.get("delete").and_then(Value::as_bool).unwrap_or(false);
        let cfg = self.config().ok();
        for e in ids.iter().filter(|e| check_expert_id(e).is_ok()) {
            if self.remove(e) && delete {
                if let Some(c) = &cfg {
                    remove_files(c, e);
                }
            }
        }
        self.reply()
    }

    /// The control channel's ops (`hosting`, `hosted`, `unhost`); None for any other.
    pub fn control(&self, op: &str, req: &Value) -> Option<Value> {
        match op {
            "hosting" => Some(self.configure(req)),
            "hosted" => Some(self.reply()),
            "unhost" => Some(self.unhost(req)),
            _ => None,
        }
    }

    fn data_plane(&self, engine: &Engine) -> Result<&DataPlane, String> {
        self.client
            .get_or_init(|| {
                DataPlane::new(engine.membership.mesh_key().as_deref())
                    .map_err(|e| log::warn!("hosting: no client for pulls: {e}"))
                    .ok()
            })
            .as_ref()
            .ok_or_else(|| err("ConnectionError", "no client for pulls"))
    }

    /// The release digest of an expert file, one copy hashed once, one hash at a time.
    async fn digest_of(&self, path: &Path) -> Result<String, String> {
        let f = std::fs::File::open(path)
            .map_err(|e| err("OSError", format!("{}: {e}", path.display())))?;
        self.digest_of_open(path, f).await
    }

    /// `digest_of` for the copy of `path` that `f` has open, whatever has replaced it since.
    pub async fn digest_of_open(&self, path: &Path, f: std::fs::File) -> Result<String, String> {
        let t = tag(&f);
        let known = || {
            let c = self.digests.lock().unwrap();
            c.get(path)
                .filter(|(ct, _)| Some(*ct) == t)
                .map(|(_, d)| d.clone())
        };
        if let Some(d) = known() {
            return Ok(d);
        }
        let _one = self.hashing.lock().await;
        if let Some(d) = known() {
            return Ok(d); // hashed for another caller while this one waited
        }
        let d = tokio::task::spawn_blocking(move || -> Result<String, String> {
            // SAFETY: as in store.rs: expert files are replaced by rename, never changed in place.
            let buf = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| err("OSError", e))?;
            inspect(&buf)
                .map(|(_, _, d)| d)
                .map_err(|e| err("WeightsError", e))
        })
        .await
        .map_err(|e| err("RuntimeError", e))??;
        if let Some(t) = t {
            let mut c = self.digests.lock().unwrap();
            if c.len() >= DIGEST_CACHE {
                c.clear();
            }
            c.insert(path.to_path_buf(), (t, d.clone()));
        }
        Ok(d)
    }
}

/// The directory an expert's files live in: the experts directory, or for an extra model's
/// expert its subdirectory.
pub fn dir_of(cfg: &Config, eid: &str) -> PathBuf {
    match split(eid).0 {
        "" => cfg.dir.clone(),
        ns => cfg.dir.join(ns),
    }
}

/// The node's own file of an expert.
pub fn path_of(cfg: &Config, eid: &str) -> PathBuf {
    dir_of(cfg, eid).join(format!("{}{EXPERT_EXT}", split(eid).1))
}

/// The model's spec for an expert id, or the refusal for a model this node does not run.
fn model_of<'a>(cfg: &'a Config, eid: &str) -> Result<&'a Model, String> {
    cfg.models.get(split(eid).0).ok_or_else(|| {
        err(
            "ValueError",
            format!("this node does not host the model of '{}'", short(eid, 80)),
        )
    })
}

/// The model source's file of an expert.
pub fn source_of(cfg: &Config, eid: &str) -> Result<PathBuf, String> {
    let m = model_of(cfg, eid)?;
    Ok(m.source.join(format!("{}{EXPERT_EXT}", split(eid).1)))
}

/// A placement order names this node's model (or it has none).
fn check_model(cfg: &Config, p: &Value) -> Result<(), String> {
    let Some(own) = &cfg.model_id else {
        return Ok(());
    };
    let theirs = p.get("model_id").and_then(Value::as_str);
    if theirs != Some(own.as_str()) {
        let shown = theirs.map_or("None".to_string(), |t| short(t, 32));
        return Err(err(
            "ValueError",
            format!("for model {shown}; this node runs model {own}"),
        ));
    }
    Ok(())
}

/// `eid` is an expert of its model (its layer and index exist there): another model's ids use
/// the same names, and this node would build them from its own files, the wrong weights.
fn check_in_model(cfg: &Config, eid: &str) -> Result<(), String> {
    let m = model_of(cfg, eid)?;
    match &m.ids {
        Some(ids) if !ids.contains(split(eid).1) => {
            let name = if m.name.is_empty() {
                "this node's model"
            } else {
                &m.name
            };
            let n = |v: &Value| match v {
                Value::Null => "?".to_string(),
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            Err(err(
                "ValueError",
                format!(
                    "{} is not an expert of {name} ({} layers x {} experts): it belongs to another model",
                    short(eid, 80),
                    n(&m.layers),
                    n(&m.experts_per_layer)
                ),
            ))
        }
        _ => Ok(()),
    }
}

fn expert_id(p: &Value, key: &str) -> Result<String, String> {
    let id = p.get(key).and_then(Value::as_str).unwrap_or("");
    check_expert_id(id).map_err(|e| err("ValueError", e))?;
    Ok(id.to_string())
}

/// Make the node's file of an expert from the model source: a hard link (no extra space on the
/// same disk), else a copy.
fn materialize(cfg: &Config, eid: &str) -> Result<(), String> {
    let dst = path_of(cfg, eid);
    if dst.exists() {
        return Ok(());
    }
    let src = source_of(cfg, eid)?;
    std::fs::create_dir_all(dir_of(cfg, eid)).map_err(|e| err("OSError", e))?;
    let src = std::fs::canonicalize(&src).unwrap_or(src);
    if std::fs::hard_link(&src, &dst).is_ok() {
        return Ok(());
    }
    let tmp = tmp_beside(&dst);
    std::fs::copy(&src, &tmp)
        .and_then(|_| std::fs::rename(&tmp, &dst))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            err("FileNotFoundError", format!("{}: {e}", src.display()))
        })
}

fn tmp_beside(p: &Path) -> PathBuf {
    let r: u64 = rand::random();
    let mut s = p.as_os_str().to_owned();
    s.push(format!(".{}.{r:016x}.tmp", std::process::id()));
    PathBuf::from(s)
}

/// Write a file as a new inode (never a truncate: the old path may be a hard link to the model
/// source, or mapped).
fn write_atomic(p: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| err("OSError", e))?;
    }
    let tmp = tmp_beside(p);
    std::fs::write(&tmp, data)
        .and_then(|_| std::fs::rename(&tmp, p))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            err("OSError", format!("{}: {e}", p.display()))
        })
}

/// The expert's file and its kernel files, unless it is a local copy.
fn remove_files(cfg: &Config, eid: &str) {
    if cfg.keep.contains(eid) {
        return;
    }
    let d = dir_of(cfg, eid);
    let bare = split(eid).1;
    for k in KERNEL_NAMES {
        let _ = std::fs::remove_file(d.join(format!("{bare}.{k}.kernel")));
    }
    let _ = std::fs::remove_file(path_of(cfg, eid));
}

/// The release check of an expert file's digest.
fn check_release(cfg: &Config, eid: &str, got: &str) -> Result<(), String> {
    if let Some(e) = &cfg.release_error {
        return Err(err("IntegrityError", e));
    }
    if let Some(rel) = &cfg.release {
        let want = rel.get(eid);
        if want.map(String::as_str) != Some(got) {
            return Err(err(
                "IntegrityError",
                format!(
                    "{eid}: digest {} is not the release's {}",
                    short(got, 23),
                    want.map_or("None".to_string(), |w| short(w, 23))
                ),
            ));
        }
    }
    Ok(())
}

fn checked_release(cfg: &Config) -> bool {
    cfg.release.is_some() || cfg.release_error.is_some()
}

/// Ask the node over the bridge (Bridge::own).
async fn ask_node(engine: &Engine, op: &str, payload: Value) -> Result<Value, String> {
    crate::bridge::ask(engine, op, &payload, ASK_NODE).await
}

/// Tell the node the set changed (it applies it to its own kernel cache and `set`).
async fn tell(engine: &Engine, news: News) {
    let h = &engine.hosting;
    let mut body = json!({
        "hosted": h.snapshot(), "gen": h.gen(), "dropped": news.dropped, "checked": news.checked,
        "fresh": news.fresh,
    });
    if let Some((src, bytes)) = news.pulled {
        body["pulled"] = json!({"src": src, "bytes": bytes});
    }
    if engine.bridge().is_none() {
        return; // no node (tests): it reads `hosted` when it comes
    }
    if let Err(e) = ask_node(engine, "front_hosted", body).await {
        log::warn!("hosting: the node did not take the change ({e}); it reads `hosted` next round");
    }
}

/// Serve one of `OPS`. `federated`: Some(session caller) for a call on the federation port.
pub async fn serve(
    engine: &Arc<Engine>,
    op: &str,
    json: &str,
    federated: Option<Option<u32>>,
) -> Result<Value, String> {
    let p: Value = if json.is_empty() {
        json!({})
    } else {
        serde_json::from_str(json).map_err(|e| err("ValueError", e))?
    };
    let cfg = engine.hosting.config()?;
    if let Some(caller) = federated {
        if PLACEMENT_OPS.contains(&op)
            && (caller.is_none() || caller.map(i64::from) != cfg.followed)
        {
            return Err(err(
                "PermissionError",
                format!("{op} is accepted only from the coordinator this node follows"),
            ));
        }
    }
    match op {
        "host_experts" => host_experts(engine, &cfg, &p).await,
        "pull_expert" => pull_expert(engine, &cfg, &p).await,
        "drop_expert" => drop_expert(engine, &cfg, &p).await,
        "release_expert" => release_expert(engine, &cfg, &p).await,
        "expert_checksum" => checksum(engine, &cfg, &p)
            .await
            .map(|d| json!({ "checksum": d })),
        "expert_digest" => checksum(engine, &cfg, &p)
            .await
            .map(|d| json!({ "digest": d })),
        other => Err(err("ValueError", format!("unknown op {other}"))),
    }
}

async fn host_experts(engine: &Arc<Engine>, cfg: &Config, p: &Value) -> Result<Value, String> {
    let raw = p
        .get("eids")
        .and_then(Value::as_array)
        .ok_or_else(|| err("KeyError", "'eids'"))?;
    if raw.len() > MAX_IDS {
        return Err(err("ValueError", "too many experts in one order"));
    }
    let mut eids = Vec::with_capacity(raw.len());
    for v in raw {
        let id = v.as_str().unwrap_or("");
        check_expert_id(id).map_err(|e| err("ValueError", e))?;
        eids.push(id.to_string());
    }
    if let Some(e) = eids.iter().find(|e| model_of(cfg, e).is_err()) {
        return Err(model_of(cfg, e).unwrap_err());
    }
    check_model(cfg, p)?;
    // a mixed mesh: refuse the whole batch before marking any hosted
    if let Some(e) = eids.iter().find(|e| check_in_model(cfg, e).is_err()) {
        log::warn!(
            "refused expert ids outside this node's model, e.g. {}",
            short(e, 80)
        );
        return Err(check_in_model(cfg, e).unwrap_err());
    }
    let h = &engine.hosting;
    let _one = h.changes.lock().await;
    for e in &eids {
        h.set(e, State::Active);
    }
    let made = {
        let (c, ids) = (cfg.clone(), eids.clone());
        tokio::task::spawn_blocking(move || ids.iter().try_for_each(|e| materialize(&c, e)))
            .await
            .map_err(|e| err("RuntimeError", e))?
    };
    let mut news = News::default();
    if made.is_ok() && checked_release(cfg) {
        let mut refused = Vec::new();
        for e in &eids {
            let ok = match h.digest_of(&path_of(cfg, e)).await {
                Ok(d) => check_release(cfg, e, &d),
                Err(why) => Err(why),
            };
            match ok {
                Ok(()) => news.checked.push(e.clone()),
                Err(why) => {
                    h.remove(e);
                    refused.push((e.clone(), why));
                }
            }
        }
        if !refused.is_empty() {
            log::error!(
                "refused {} experts that do not match the release: {:?}",
                refused.len(),
                &refused[..refused.len().min(5)]
            );
        }
    }
    tell(engine, news).await;
    made?;
    Ok(json!({ "hosted": h.state.lock().unwrap().len() }))
}

/// A pulled file's checks besides the checksum: this node's model's shape, and the file in this
/// node's model directory when it has that expert.
async fn check_pulled(
    h: &Hosting,
    cfg: &Config,
    eid: &str,
    got: (usize, usize),
    digest: &str,
) -> Result<(), String> {
    let m = model_of(cfg, eid)?;
    if m.hidden == 0 || m.ffn == 0 {
        return Ok(());
    }
    if got != (m.hidden, m.ffn) {
        return Err(err(
            "ValueError",
            format!(
                "{eid}: hidden x ffn {}x{}, this node's model has {}x{}: another model's file",
                got.0, got.1, m.hidden, m.ffn
            ),
        ));
    }
    let own = source_of(cfg, eid)?;
    if own.exists() && h.digest_of(&own).await? != digest {
        return Err(err(
            "ValueError",
            format!("{eid} is not the one in this node's model directory"),
        ));
    }
    Ok(())
}

/// One chunk of a FetchExpert stream into `blob`: the sender's checksum once the chunk marked
/// last arrives (anything after it is not part of the file), an error past `limit` bytes.
fn take_chunk(
    blob: &mut Vec<u8>,
    ch: pb::ExpertChunk,
    limit: u64,
    eid: &str,
) -> Result<Option<String>, String> {
    if (blob.len() + ch.data.len()) as u64 > limit {
        return Err(err("ValueError", format!("{eid} is over {limit} bytes")));
    }
    blob.extend_from_slice(&ch.data);
    Ok(ch.last.then_some(ch.checksum))
}

async fn fetch(
    engine: &Engine,
    route: &Route,
    eid: &str,
    model: Option<&str>,
    limit: u64,
) -> Result<(Vec<u8>, Option<String>), String> {
    let dp = engine.hosting.data_plane(engine)?;
    let trust = route.trust().map_err(|e| err("ValueError", e))?;
    let ch = dp
        .channel(&route.address, &trust)
        .map_err(|e| err("ConnectionError", e))?;
    let mut client =
        ClusterMeshServiceClient::new(ch).max_decoding_message_size(crate::expertd::MAX_MESSAGE);
    let mut req = tonic::Request::new(pb::ExpertRef {
        expert_id: eid.to_string(),
    });
    req.set_timeout(FETCH_TIMEOUT);
    route.stamp(&mut req);
    if let Some(m) = model.and_then(|m| MetadataValue::try_from(m).ok()) {
        req.metadata_mut().insert(MODEL_HEADER, m);
    }
    let rpc = |s: tonic::Status| err("RpcError", format!("{:?}: {}", s.code(), s.message()));
    let mut stream = client.fetch_expert(req).await.map_err(rpc)?.into_inner();
    let mut blob = Vec::new();
    // the stream is dropped (cancelled on the wire) as soon as the file ends or is refused
    let got = tokio::time::timeout(FETCH_TIMEOUT, async {
        while let Some(ch) = stream.message().await.map_err(rpc)? {
            if let Some(sum) = take_chunk(&mut blob, ch, limit, eid)? {
                return Ok(Some(sum));
            }
        }
        Ok::<_, String>(None)
    })
    .await
    .map_err(|_| err("TimeoutError", format!("{eid}: the fetch took too long")))??;
    Ok((blob, got))
}

async fn pull_expert(engine: &Arc<Engine>, cfg: &Config, p: &Value) -> Result<Value, String> {
    let eid = expert_id(p, "expert_id")?;
    let src = p
        .get("src")
        .and_then(Value::as_i64)
        .ok_or_else(|| err("KeyError", "'src'"))?;
    model_of(cfg, &eid)?;
    check_model(cfg, p)?;
    check_in_model(cfg, &eid)?;
    let h = &engine.hosting;
    let route = match ask_node(engine, "front_route", json!({ "node": src })).await {
        Ok(v) => Route::deserialize(&v).ok(),
        Err(e) => {
            log::debug!("pull {eid}: no route to node {src}: {e}");
            None
        }
    };
    let route = route.filter(|r| checked_release(cfg) || r.trusted);
    let Some(route) = route else {
        // The source sends both the weights and their checksum, so from a node this one does not
        // trust (and with no signed release to check against) the copy proves nothing, whoever
        // asked for the move: build it from this node's own model files instead (the
        // coordinator still compares the result with the source's checksum). The same with no
        // channel to the source: the fetch would fail.
        let _one = h.changes.lock().await;
        h.set(&eid, State::Active);
        let made = {
            let (c, e) = (cfg.clone(), eid.clone());
            tokio::task::spawn_blocking(move || materialize(&c, &e))
                .await
                .map_err(|e| err("RuntimeError", e))?
        };
        tell(engine, News::default()).await;
        made?;
        let d = h.digest_of(&path_of(cfg, &eid)).await?;
        return Ok(json!({"checksum": d, "bytes": 0, "source": "local"}));
    };
    let limit = if cfg.fetch_limit > 0 {
        cfg.fetch_limit
    } else {
        u64::MAX
    };
    let (blob, sent) = fetch(engine, &route, &eid, cfg.model_id.as_deref(), limit).await?;
    accept_pulled(engine, cfg, &eid, src, blob, sent).await
}

/// A pulled file, as received from `src` with the checksum it sent: hosted only once every check
/// passed on the raw bytes; nothing is written or replaced before that.
async fn accept_pulled(
    engine: &Arc<Engine>,
    cfg: &Config,
    eid: &str,
    src: i64,
    blob: Vec<u8>,
    sent: Option<String>,
) -> Result<Value, String> {
    let h = &engine.hosting;
    let eid = eid.to_string();
    // raw bytes first: the canonical header, the checksum and the signed release digest are all
    // checked on the bytes as received, before anything is built or replaced
    let (hidden, ffn, local) = {
        let b = blob.clone();
        tokio::task::spawn_blocking(move || inspect(&b))
            .await
            .map_err(|e| err("RuntimeError", e))?
            .map_err(|e| err("WeightsError", e))?
    };
    if sent.as_deref() != Some(local.as_str()) {
        return Err(err("ValueError", format!("checksum mismatch for {eid}")));
    }
    check_pulled(h, cfg, &eid, (hidden, ffn), &local).await?;
    let _one = h.changes.lock().await;
    if let Err(e) = check_release(cfg, &eid, &local) {
        if cfg.release_error.is_none() && h.remove(&eid) {
            remove_files(cfg, &eid);
            tell(
                engine,
                News {
                    dropped: vec![eid.clone()],
                    ..News::default()
                },
            )
            .await;
        }
        return Err(e);
    }
    let bytes = blob.len();
    let dst = path_of(cfg, &eid);
    tokio::task::spawn_blocking(move || write_atomic(&dst, &blob))
        .await
        .map_err(|e| err("RuntimeError", e))??;
    h.set(&eid, State::Active);
    tell(
        engine,
        News {
            checked: vec![eid.clone()],
            fresh: vec![eid.clone()],
            pulled: Some((src, bytes)),
            ..News::default()
        },
    )
    .await;
    Ok(json!({"checksum": local, "bytes": bytes}))
}

async fn drop_expert(engine: &Arc<Engine>, cfg: &Config, p: &Value) -> Result<Value, String> {
    let eid = expert_id(p, "expert_id")?;
    check_model(cfg, p)?;
    let h = &engine.hosting;
    let _one = h.changes.lock().await;
    if h.remove(&eid) {
        remove_files(cfg, &eid);
        tell(
            engine,
            News {
                dropped: vec![eid.clone()],
                ..News::default()
            },
        )
        .await;
    }
    Ok(json!({ "dropped": eid }))
}

async fn release_expert(engine: &Arc<Engine>, cfg: &Config, p: &Value) -> Result<Value, String> {
    let eid = expert_id(p, "expert_id")?;
    check_model(cfg, p)?;
    let grace = p
        .get("grace")
        .and_then(Value::as_f64)
        .unwrap_or(1.0)
        .clamp(0.0, MAX_GRACE_S);
    let h = &engine.hosting;
    let _one = h.changes.lock().await;
    if h.state_of(&eid).is_some() {
        h.set(&eid, State::Draining);
        let mine = h.gen();
        h.drains.lock().unwrap().insert(eid.clone(), mine);
        // callers that reach this process stop seeing it now (the node's next `set`)
        tell(engine, News::default()).await;
        let (engine, cfg) = (engine.clone(), Arc::new(cfg.clone()));
        let e = eid.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs_f64(grace)).await;
            let h = &engine.hosting;
            let _one = h.changes.lock().await;
            let latest = h.drains.lock().unwrap().get(&e) == Some(&mine);
            if !latest || h.state_of(&e) != Some(State::Draining) {
                return; // hosted again, dropped, or released again meanwhile
            }
            h.drains.lock().unwrap().remove(&e);
            h.remove(&e);
            remove_files(&cfg, &e);
            tell(
                &engine,
                News {
                    dropped: vec![e],
                    ..News::default()
                },
            )
            .await;
        });
    }
    Ok(json!({ "draining": eid }))
}

/// The release digest of a hosted expert: its file's, or its model source's when the node has
/// no file of it. Any session peer can ask: never builds or loads one that is not hosted.
async fn checksum(engine: &Arc<Engine>, cfg: &Config, p: &Value) -> Result<String, String> {
    let eid = expert_id(p, "expert_id")?;
    let h = &engine.hosting;
    if h.state_of(&eid).is_none() {
        return Err(err("KeyError", format!("'{eid} is not hosted here'")));
    }
    let own = path_of(cfg, &eid);
    let file = if own.exists() {
        own
    } else {
        source_of(cfg, &eid)?
    };
    h.digest_of(&file).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::write_expert;
    use half::f16;

    const V1: &str = "sha256:b35f6145515bc9f5a77444eaae82dde922bcbf30e9327cd90471540ea25ee1e0";

    fn sample(p: &Path) {
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.25)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(-(i as f32))).collect();
        write_expert(p, 4, 2, &gu, &down).unwrap();
    }

    fn other(p: &Path) {
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(i as f32)).collect();
        write_expert(p, 4, 2, &gu, &down).unwrap();
    }

    struct Node {
        _dir: tempfile::TempDir,
        engine: Arc<Engine>,
        root: PathBuf,
    }

    /// A node with a 2-layer x 2-expert model of 4x2 experts in `<root>/model/experts`, every
    /// expert file present, and an extra model "b" of one expert.
    fn node(release: Option<HashMap<String, String>>) -> Node {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let src = root.join("model/experts");
        std::fs::create_dir_all(&src).unwrap();
        for l in 0..2 {
            for e in 0..2 {
                sample(&src.join(format!("L{l}.E{e}.safetensors")));
            }
        }
        let bsrc = root.join("b/experts");
        std::fs::create_dir_all(&bsrc).unwrap();
        other(&bsrc.join("L0.E0.safetensors"));
        let cfg = json!({
            "dir": root.join("node/experts"), "model_id": "m1",
            "models": {
                "": {"source": src, "ids": ["L0.E0", "L0.E1", "L1.E0", "L1.E1"], "name": "tiny",
                     "layers": 2, "experts_per_layer": 2, "hidden": 4, "ffn": 2},
                "b": {"source": bsrc, "ids": ["L0.E0"], "name": "bee", "hidden": 4, "ffn": 2},
            },
            "release": release, "fetch_limit": 1 << 20, "followed": 7, "keep": ["L1.E1"],
            "hosted": {"L1.E1": "active", "../x": "active"},
        });
        let engine = Engine::new(
            crate::pool::Pool::new(1, 4),
            Arc::new(crate::compute::Reference),
            None,
        );
        let r = engine.hosting.configure(&cfg);
        assert_eq!(r["hosted"], json!({"L1.E1": "active"})); // the node's set, its bad ids dropped
        Node {
            _dir: dir,
            engine,
            root,
        }
    }

    async fn call(n: &Node, op: &str, p: Value) -> Result<Value, String> {
        serve(&n.engine, op, &p.to_string(), None).await
    }

    #[tokio::test]
    async fn host_makes_the_files_from_the_model_and_refuses_other_models_whole() {
        let n = node(None);
        let r = call(
            &n,
            "host_experts",
            json!({"eids": ["L0.E0", "L0.E1"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        assert_eq!(r, json!({"hosted": 3}));
        let f = n.root.join("node/experts/L0.E0.safetensors");
        assert_eq!(
            inspect(&std::fs::read(&f).unwrap()).unwrap().2,
            V1,
            "a link to (or copy of) the model's file"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let src = n.root.join("model/experts/L0.E0.safetensors");
            assert_eq!(
                std::fs::metadata(&f).unwrap().ino(),
                std::fs::metadata(&src).unwrap().ino()
            );
        }
        // an extra model's expert lives in its subdirectory
        call(
            &n,
            "host_experts",
            json!({"eids": ["b:L0.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        assert!(n.root.join("node/experts/b/L0.E0.safetensors").exists());
        // ids of another model's layer or index: the whole batch refused, none marked
        let why = call(
            &n,
            "host_experts",
            json!({"eids": ["L1.E0", "L2.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert!(
            why.starts_with("ValueError: L2.E0 is not an expert of tiny (2 layers x 2 experts)")
        );
        assert_eq!(n.engine.hosting.state_of("L1.E0"), None);
        let why = call(
            &n,
            "host_experts",
            json!({"eids": ["c:L0.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert_eq!(
            why,
            "ValueError: this node does not host the model of 'c:L0.E0'"
        );
        // an order for another model, a malformed id
        let why = call(
            &n,
            "host_experts",
            json!({"eids": ["L1.E0"], "model_id": "m2"}),
        )
        .await
        .unwrap_err();
        assert_eq!(why, "ValueError: for model m2; this node runs model m1");
        let why = call(&n, "host_experts", json!({"eids": ["L1.E0"]}))
            .await
            .unwrap_err();
        assert_eq!(why, "ValueError: for model None; this node runs model m1");
        assert!(call(
            &n,
            "host_experts",
            json!({"eids": ["../L1.E0"], "model_id": "m1"})
        )
        .await
        .unwrap_err()
        .starts_with("ValueError: bad expert id"));
    }

    #[tokio::test]
    async fn a_release_refuses_files_that_do_not_match_it() {
        let mut rel = HashMap::new();
        rel.insert("L0.E0".to_string(), V1.to_string());
        rel.insert("L0.E1".to_string(), "sha256:00".to_string());
        let n = node(Some(rel));
        call(
            &n,
            "host_experts",
            json!({"eids": ["L0.E0", "L0.E1"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        let h = &n.engine.hosting;
        assert_eq!(h.state_of("L0.E0"), Some(State::Active));
        assert_eq!(h.state_of("L0.E1"), None);
        // a refused release refuses everything
        let mut cfg = (*h.config().unwrap()).clone();
        cfg.release = None;
        cfg.release_error = Some("release manifest refused: bad signature".into());
        *h.cfg.write().unwrap() = Some(Arc::new(cfg));
        call(
            &n,
            "host_experts",
            json!({"eids": ["L1.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        assert_eq!(h.state_of("L1.E0"), None);
    }

    #[tokio::test]
    async fn an_open_copy_keeps_its_own_digest_when_the_file_is_replaced() {
        // a pull streams the copy it opened: the digest must be that copy's, not its successor's
        let dir = tempfile::tempdir().unwrap();
        let (p, next) = (dir.path().join("e"), dir.path().join("next"));
        for (f, x) in [(&p, 1.0), (&next, 2.0)] {
            let w = half::f16::from_f32(x);
            crate::store::write_expert(f, 4, 2, &[w; 16], &[w; 8]).unwrap();
        }
        let h = Hosting::default();
        let old = std::fs::File::open(&p).unwrap();
        let first = h.digest_of(&p).await.unwrap();
        std::fs::rename(&next, &p).unwrap();
        assert_eq!(h.digest_of_open(&p, old).await.unwrap(), first);
        assert_ne!(h.digest_of(&p).await.unwrap(), first);
    }

    #[tokio::test]
    async fn checksums_are_the_python_digest_of_hosted_files_only() {
        let n = node(None);
        let r = call(&n, "expert_checksum", json!({"expert_id": "L0.E0"})).await;
        assert_eq!(r.unwrap_err(), "KeyError: 'L0.E0 is not hosted here'");
        // L1.E1 is hosted (the node's set) but has no file here yet: its model's file answers
        let r = call(&n, "expert_digest", json!({"expert_id": "L1.E1"})).await;
        assert_eq!(r.unwrap(), json!({ "digest": V1 }));
        call(
            &n,
            "host_experts",
            json!({"eids": ["b:L0.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        let a = call(&n, "expert_checksum", json!({"expert_id": "b:L0.E0"}))
            .await
            .unwrap();
        assert_ne!(a["checksum"], json!(V1));
        // one hash per copy of a file: a new file (new inode) is hashed again
        let f = n.root.join("node/experts/b/L0.E0.safetensors");
        let tmp = f.with_extension("new");
        sample(&tmp);
        std::fs::rename(&tmp, &f).unwrap();
        let b = call(&n, "expert_checksum", json!({"expert_id": "b:L0.E0"}))
            .await
            .unwrap();
        assert_eq!(b["checksum"], json!(V1));
    }

    #[tokio::test]
    async fn drop_and_release_remove_the_files_but_not_a_local_copys() {
        let n = node(None);
        call(
            &n,
            "host_experts",
            json!({"eids": ["L0.E0", "L1.E1"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        let d = n.root.join("node/experts");
        std::fs::write(d.join("L0.E0.fp32.kernel"), b"k").unwrap();
        let r = call(
            &n,
            "drop_expert",
            json!({"expert_id": "L0.E0", "model_id": "m1"}),
        )
        .await
        .unwrap();
        assert_eq!(r, json!({"dropped": "L0.E0"}));
        assert!(!d.join("L0.E0.safetensors").exists() && !d.join("L0.E0.fp32.kernel").exists());
        assert!(n.root.join("model/experts/L0.E0.safetensors").exists()); // the source stays

        // an id from a peer never names a path outside the experts directory
        let victim = n.root.join("node/victim.safetensors");
        std::fs::write(&victim, b"x").unwrap();
        let why = call(
            &n,
            "drop_expert",
            json!({"expert_id": "../victim", "model_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert!(why.starts_with("ValueError: bad expert id"), "{why}");
        assert!(victim.exists());
        let h = &n.engine.hosting;
        let g = h.gen();
        call(
            &n,
            "release_expert",
            json!({"expert_id": "L1.E1", "model_id": "m1", "grace": 0.05}),
        )
        .await
        .unwrap();
        assert_eq!(h.state_of("L1.E1"), Some(State::Draining));
        assert!(h.gen() > g);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(h.state_of("L1.E1"), None);
        assert!(
            d.join("L1.E1.safetensors").exists(),
            "a local copy's file stays"
        );
        // released, then hosted again before the drain ends: it stays
        call(
            &n,
            "host_experts",
            json!({"eids": ["L1.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        call(
            &n,
            "release_expert",
            json!({"expert_id": "L1.E0", "model_id": "m1", "grace": 0.05}),
        )
        .await
        .unwrap();
        call(
            &n,
            "host_experts",
            json!({"eids": ["L1.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(h.state_of("L1.E0"), Some(State::Active));
        // the model id is checked first
        assert!(call(
            &n,
            "drop_expert",
            json!({"expert_id": "L1.E0", "model_id": "zz"})
        )
        .await
        .is_err());
        assert_eq!(h.state_of("L1.E0"), Some(State::Active));
    }

    #[tokio::test]
    async fn placement_from_a_federated_session_only_from_the_followed_coordinator() {
        let n = node(None);
        let p = json!({"eids": ["L0.E0"], "model_id": "m1"}).to_string();
        for caller in [None, Some(3)] {
            let why = serve(&n.engine, "host_experts", &p, Some(caller))
                .await
                .unwrap_err();
            assert!(why.starts_with("PermissionError: host_experts is accepted only from"));
        }
        serve(&n.engine, "host_experts", &p, Some(Some(7)))
            .await
            .unwrap();
        // the checksum ops are open to any session peer
        let q = json!({"expert_id": "L0.E0"}).to_string();
        assert!(serve(&n.engine, "expert_digest", &q, Some(Some(3)))
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn without_a_route_a_pull_builds_from_the_models_own_files() {
        // no bridge, so no route to the source: the copy is this node's own model file
        let n = node(None);
        let r = call(
            &n,
            "pull_expert",
            json!({"expert_id": "L0.E1", "src": 2, "model_id": "m1"}),
        )
        .await
        .unwrap();
        assert_eq!(r, json!({"checksum": V1, "bytes": 0, "source": "local"}));
        assert_eq!(n.engine.hosting.state_of("L0.E1"), Some(State::Active));
        let why = call(
            &n,
            "pull_expert",
            json!({"expert_id": "L3.E0", "src": 2, "model_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert!(why.contains("is not an expert of tiny"));
    }

    #[tokio::test]
    async fn pulled_files_are_checked_before_they_replace_anything() {
        let n = node(None);
        let h = &n.engine.hosting;
        let cfg = h.config().unwrap();
        let buf = |f: fn(&Path)| {
            let d = tempfile::tempdir().unwrap();
            let p = d.path().join("x.safetensors");
            f(&p);
            std::fs::read(&p).unwrap()
        };
        // the same file as the model's: accepted
        let (hh, ff, d) = inspect(&buf(sample)).unwrap();
        check_pulled(h, &cfg, "L0.E0", (hh, ff), &d).await.unwrap();
        // another file under the same id: not the one in this node's model directory
        let (hh, ff, d) = inspect(&buf(other)).unwrap();
        let why = check_pulled(h, &cfg, "L0.E0", (hh, ff), &d)
            .await
            .unwrap_err();
        assert_eq!(
            why,
            "ValueError: L0.E0 is not the one in this node's model directory"
        );
        // another model's shape
        let why = check_pulled(h, &cfg, "L0.E0", (8, 2), &d)
            .await
            .unwrap_err();
        assert_eq!(
            why,
            "ValueError: L0.E0: hidden x ffn 8x2, this node's model has 4x2: another model's file"
        );
        // the release, when there is one
        let mut c = (*cfg).clone();
        c.release = Some(HashMap::from([("L0.E0".to_string(), V1.to_string())]));
        assert!(check_release(&c, "L0.E0", V1).is_ok());
        assert_eq!(
            check_release(&c, "L0.E1", V1).unwrap_err(),
            "IntegrityError: L0.E1: digest sha256:b35f6145515bc9f5 is not the release's None"
        );
    }

    #[tokio::test]
    async fn a_model_that_lists_no_experts_takes_none() {
        // two models of one shape; this node's lists no expert: the other's L0.E0 is not its own
        let n = node(None);
        let h = &n.engine.hosting;
        let mut cfg = (*h.config().unwrap()).clone();
        cfg.models.get_mut("").unwrap().ids = Some(HashSet::new());
        *h.cfg.write().unwrap() = Some(Arc::new(cfg));
        let why = call(
            &n,
            "host_experts",
            json!({"eids": ["L0.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert!(why.contains("L0.E0 is not an expert of tiny"), "{why}");
        assert_eq!(h.state_of("L0.E0"), None);
        assert!(!n.root.join("node/experts/L0.E0.safetensors").exists());
    }

    #[test]
    fn a_pull_stream_ends_at_its_last_chunk_and_at_the_size_cap() {
        let chunk = |data: &[u8], last: bool| pb::ExpertChunk {
            data: data.to_vec(),
            checksum: if last { "sum".into() } else { String::new() },
            last,
        };
        let mut blob = Vec::new();
        assert_eq!(
            take_chunk(&mut blob, chunk(b"ab", false), 4, "L0.E0"),
            Ok(None)
        );
        assert_eq!(
            take_chunk(&mut blob, chunk(b"cd", true), 4, "L0.E0"),
            Ok(Some("sum".into()))
        );
        assert_eq!(blob, b"abcd"); // fetch stops reading here: trailing chunks are not the file
        let why = take_chunk(&mut blob, chunk(b"e", false), 4, "L0.E0").unwrap_err();
        assert_eq!(why, "ValueError: L0.E0 is over 4 bytes");
        assert_eq!(blob, b"abcd");
    }

    #[tokio::test]
    async fn a_pulled_file_is_hosted_only_after_every_check_on_its_raw_bytes() {
        let release = HashMap::from([("L0.E1".to_string(), V1.to_string())]);
        let n = node(Some(release));
        // no model file for L0.E1 here: only the checksum and the release vouch for a pull
        std::fs::remove_file(n.root.join("model/experts/L0.E1.safetensors")).unwrap();
        let h = &n.engine.hosting;
        let cfg = h.config().unwrap();
        let dst = n.root.join("node/experts/L0.E1.safetensors");
        let good = {
            let d = tempfile::tempdir().unwrap();
            let p = d.path().join("x.safetensors");
            sample(&p);
            std::fs::read(&p).unwrap()
        };
        let mut flipped = good.clone();
        let at = flipped.len() - 7;
        flipped[at] ^= 0x01; // one bit in the down matrix
        let flipped_sum = inspect(&flipped).unwrap().2;
        // in transit: the sender's checksum no longer matches
        let why = accept_pulled(
            &n.engine,
            &cfg,
            "L0.E1",
            2,
            flipped.clone(),
            Some(V1.into()),
        )
        .await
        .unwrap_err();
        assert_eq!(why, "ValueError: checksum mismatch for L0.E1");
        // a lying sender recomputes the checksum: the signed release refuses it
        let why = accept_pulled(&n.engine, &cfg, "L0.E1", 2, flipped, Some(flipped_sum))
            .await
            .unwrap_err();
        assert!(why.starts_with("IntegrityError: L0.E1: digest"), "{why}");
        // malformed: refused before anything is built from it
        let mut short = good.clone();
        short.truncate(good.len() - 1);
        for bad in [short, b"not an expert file".to_vec(), Vec::new()] {
            let why = accept_pulled(&n.engine, &cfg, "L0.E1", 2, bad, Some(V1.into()))
                .await
                .unwrap_err();
            assert!(why.starts_with("WeightsError: "), "{why}");
        }
        assert_eq!(h.state_of("L0.E1"), None);
        assert!(!dst.exists());
        // the file the release names, with its checksum: hosted, written as received
        let r = accept_pulled(&n.engine, &cfg, "L0.E1", 2, good.clone(), Some(V1.into()))
            .await
            .unwrap();
        assert_eq!(r, json!({"checksum": V1, "bytes": good.len()}));
        assert_eq!(h.state_of("L0.E1"), Some(State::Active));
        assert_eq!(std::fs::read(&dst).unwrap(), good);
    }

    #[tokio::test]
    async fn unhost_and_the_node_set_survive_as_the_node_says() {
        let n = node(None);
        let h = &n.engine.hosting;
        call(
            &n,
            "host_experts",
            json!({"eids": ["L0.E0"], "model_id": "m1"}),
        )
        .await
        .unwrap();
        // a later push keeps this process's set
        let mut again = json!({"dir": n.root.join("node/experts"), "models": {}});
        again["hosted"] = json!({});
        h.configure(&again);
        assert_eq!(h.state_of("L0.E0"), Some(State::Active));
        let r = h.unhost(&json!({"experts": ["L0.E0"], "delete": false}));
        assert_eq!(r["hosted"], json!({"L1.E1": "active"}));
        assert!(n.root.join("node/experts/L0.E0.safetensors").exists());
        assert!(h.control("hosted", &json!({})).is_some());
        assert!(h.control("set", &json!({})).is_none());
    }
}
