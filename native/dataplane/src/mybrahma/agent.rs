// SPDX-License-Identifier: AGPL-3.0-only
//! The running node's side of Mybrahma: the heartbeat, certificate renewal, the revocation list
//! and directory, the daily speed test, unpair and evict, and LAN mesh keys.
//!
//! One Agent per BRAHMA_HOME. In the node it runs `run`: a heartbeat every 15 minutes (the
//! mothership's `next_heartbeat_s`), which renews the certificate silently, the revocation list
//! every hour, a speed test once a day, and the directory for the globe when the Network page
//! asks for it. The CLI runs one heartbeat or one unpair through `brahma-expertd mybrahma`
//! (mod.rs). Activation and pairing stay with brahma/mybrahma/agent.py, which writes the same
//! files (store.rs).
//!
//! Nothing here gates the node. A node that was never activated, whose mothership can't be
//! reached, or whose certificate has lapsed keeps chatting and serving on its LAN and with its
//! allowlisted peers; it only shows as unverified on other nodes' maps.
//!
//! Mesh keys. Evicting a device replaces the account's LAN mesh key, because the evicted device
//! holds the old one and LAN beacons need no certificate. The evicting device makes the new key,
//! seals it to every other device (seal.rs), sends the blobs with node-unpair (the mothership
//! relays them), hands them to its LAN members directly (op `mybrahma_mesh_key`), and applies the
//! key itself. A device applies a relayed key from its heartbeat when the sender is in that
//! heartbeat's device list; a key handed over on the LAN waits until a heartbeat confirms the
//! sender is still an active device, so an evicted device on the same LAN can't plant one. A key
//! that lands in config.json restarts the node onto it (Link::restart).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use serde_json::{json, Map, Value};

use super::api::{self, Client, MsError, Transport};
use super::cert;
use super::seal::{self, Ident, MeshKey};
use super::store::{self, Store, DIRECTORY, REVOCATIONS};
use crate::auth::jose;
use crate::canon::truthy;
use crate::lanmesh;

pub const HEARTBEAT_S: i64 = 900;
const REVOCATIONS_S: f64 = 3600.0;
const DIRECTORY_S: f64 = 60.0;
const SPEED_S: f64 = 86400.0;
/// devices take turns answering an admin rekey request, in key order
const REKEY_STAGGER_S: f64 = 1800.0;
/// A held key of this device's own (evict, rekey) is left alone this long by heartbeats: the call
/// that made it may still be in flight in another process (the CLI) while the node heartbeats.
const OWN_KEY_GRACE_S: f64 = 120.0;
/// how often an unknown key refreshes the device list for a LAN account check
const DEVICES_REFRESH_S: f64 = 600.0;

/// Something the user should read (plain words), with the mothership's code when there is one.
#[derive(Clone, Debug)]
pub struct AgentError {
    pub code: String,
    pub message: String,
}

impl AgentError {
    fn new(code: &str, message: impl Into<String>) -> AgentError {
        AgentError {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl From<MsError> for AgentError {
    fn from(e: MsError) -> AgentError {
        AgentError::new(&e.code, api::message(&e.code))
    }
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// What the agent needs from the process it runs in.
pub trait Link: Send + Sync {
    /// expert calls this node served (the heartbeat's activity)
    fn expert_calls(&self) -> Option<u64>;
    /// Send a Control op to every LAN member; how many answered.
    fn lan_send(&self, op: &'static str, payload: Value) -> BoxFuture<'static, usize>;
    /// The LAN mesh key in config.json changed: the node restarts onto it.
    fn restart(&self, reason: &str);
}

pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

pub struct Agent {
    pub home: PathBuf,
    pub store: Store,
    pub ident: Ident,
    transport: Arc<dyn Transport>,
    clock: Clock,
    link: Arc<dyn Link>,
    /// one mothership exchange at a time (heartbeat, unpair, speed test)
    busy: tokio::sync::Mutex<()>,
    pub(crate) wake: tokio::sync::Notify,
    beat_soon: AtomicBool,
    directory_wanted: Mutex<f64>,
    devices_refreshed: Mutex<f64>,
    /// the node's profile (profile.collect without benchmarks), sent as changed fields
    profile: Mutex<Option<Map<String, Value>>>,
    app_version: Mutex<String>,
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

fn pk_of(d: &Value) -> Option<&str> {
    d.get("public_key").and_then(Value::as_str)
}

fn num(v: Option<&Value>) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(0.0)
}

/// The mothership's device list, keeping only entries with a valid public key: one bad entry must
/// not break sealing mesh keys for the rest on every heartbeat.
pub fn good_devices(devices: Option<&Value>) -> Vec<Value> {
    devices
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|d| d.is_object() && pk_of(d).is_some_and(lanmesh::valid_key))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn device_keys(devices: &[Value]) -> HashSet<String> {
    devices
        .iter()
        .filter_map(|d| pk_of(d).map(str::to_string))
        .collect()
}

fn new_mesh_key() -> String {
    hex::encode(rand::random::<[u8; 24]>())
}

fn mesh_key_of(v: &Value) -> Option<MeshKey> {
    Some(MeshKey {
        mesh_key: v.get("mesh_key")?.as_str()?.into(),
        from: v.get("from")?.as_str()?.into(),
        ts: v.get("ts")?.as_i64()?,
    })
}

fn mesh_key_json(p: &MeshKey) -> Value {
    json!({"mesh_key": p.mesh_key, "from": p.from, "ts": p.ts})
}

// -- the device profile (brahma/mybrahma/profile.py) ---------------------------------------------

const STRINGS: [&str; 8] = [
    "os",
    "os_version",
    "device",
    "arch",
    "cpu",
    "gpu",
    "npu",
    "tz",
];

fn bounds(k: &str) -> Option<(f64, f64)> {
    Some(match k {
        "cores" => (1.0, 1024.0),
        "threads" => (1.0, 4096.0),
        "ram_gb" | "accel_mem_gb" => (0.0, 4096.0),
        "disk_free_gb" => (0.0, 1e6),
        "cpu_bench_s" => (0.002, 1000.0),
        "disk_read_mb_s" | "down_mbps" | "up_mbps" | "rtt_ms" => (0.0, 1e5),
        _ => return None,
    })
}

/// The profile as the mothership will store it: known keys, strings cut to 80, numbers clamped.
fn clean(p: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, v) in p {
        match v {
            Value::String(s) if STRINGS.contains(&k.as_str()) && !s.trim().is_empty() => {
                out.insert(
                    k.clone(),
                    s.trim().chars().take(80).collect::<String>().into(),
                );
            }
            Value::Number(n) => {
                if let (Some((lo, hi)), Some(x)) = (bounds(k), n.as_f64()) {
                    let c = x.clamp(lo, hi);
                    out.insert(
                        k.clone(),
                        if n.is_f64() || c != x {
                            json!(c)
                        } else {
                            v.clone()
                        },
                    );
                }
            }
            Value::Bool(_) if k == "battery" => {
                out.insert(k.clone(), v.clone());
            }
            _ => {}
        }
    }
    out
}

/// The fields of `new` that differ from `old`; numbers count as changed past 10%.
fn changed(old: &Map<String, Value>, new: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, v) in new {
        let o = old.get(k);
        let differs = match (v.as_f64(), o.and_then(Value::as_f64)) {
            (Some(x), Some(y)) if y != 0.0 => (x - y).abs() / y.abs() > 0.10,
            (Some(x), Some(y)) => x != y,
            _ => o != Some(v),
        };
        if differs {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

/// Free space where the node keeps its files, in GB.
fn disk_free_gb(path: &Path) -> Option<f64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: statvfs fills the struct it is given
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
            return None;
        }
        let free = s.f_bavail as f64 * s.f_frsize as f64;
        Some((free / (1u64 << 30) as f64 * 10.0).round() / 10.0)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        let w: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0u64;
        // SAFETY: a NUL-terminated path and a u64 to fill
        let ok = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                w.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then(|| (free as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0)
    }
}

impl Agent {
    pub fn new(
        home: &Path,
        transport: Arc<dyn Transport>,
        clock: Clock,
        link: Arc<dyn Link>,
    ) -> Result<Agent, String> {
        Ok(Agent {
            home: home.to_path_buf(),
            store: Store::new(home),
            ident: Ident::load(&home.join("node.key"))?,
            transport,
            clock,
            link,
            busy: tokio::sync::Mutex::new(()),
            wake: tokio::sync::Notify::new(),
            beat_soon: AtomicBool::new(false),
            directory_wanted: Mutex::new(0.0),
            devices_refreshed: Mutex::new(0.0),
            profile: Mutex::new(None),
            app_version: Mutex::new("brahma".into()),
        })
    }

    /// What the node pushes: its version and its profile.
    pub fn configure(&self, app_version: Option<&str>, profile: Option<Map<String, Value>>) {
        if let Some(v) = app_version {
            *self.app_version.lock().unwrap() = v.chars().take(32).collect();
        }
        if profile.is_some() {
            *self.profile.lock().unwrap() = profile;
        }
    }

    fn now(&self) -> f64 {
        (self.clock)()
    }

    fn update(&self, changes: Value) -> Map<String, Value> {
        self.store.update(obj(changes)).unwrap_or_else(|e| {
            log::warn!("mybrahma: the state could not be saved: {e}");
            self.store.state()
        })
    }

    fn client(&self) -> Result<Client, AgentError> {
        let st = self.store.state();
        let base = api::base_url(
            &self.store.config(),
            st.get("base_url").and_then(Value::as_str),
        )
        .map_err(|e| AgentError::new("not_configured", e))?;
        Ok(Client::new(base, self.transport.clone()))
    }

    /// Signed-request time: whole seconds, always after the last one sent (the CLI signs too).
    fn ts(&self) -> i64 {
        let Ok(_l) = self.store.lock() else {
            return self.now() as i64;
        };
        let mut st = self.store.state();
        let last = st.get("last_ts").and_then(Value::as_i64).unwrap_or(0);
        let ts = (self.now() as i64).max(last + 1);
        if !st.is_empty() {
            st.insert("last_ts".into(), ts.into());
            let _ = self.store.save_state(&st);
        }
        ts
    }

    pub fn activated(&self) -> bool {
        self.store.activated()
    }

    /// This device can add another: activated, and its certificate has not lapsed.
    pub fn can_vouch(&self) -> bool {
        self.activated() && self.store.state().get("last_error") != Some(&json!("expired"))
    }

    pub fn revoked(&self) -> Option<HashSet<String>> {
        let doc = self.store.signed(REVOCATIONS);
        if doc.is_empty() {
            return None;
        }
        cert::revoked_set(&Value::Object(doc), self.now())
    }

    fn contribution(&self) -> bool {
        match self.store.state().get("contribution") {
            Some(v) => truthy(Some(v)),
            None => truthy(self.store.config().get("contribution")),
        }
    }

    fn accept_certificate(&self, jws: Option<&Value>) -> Result<(), AgentError> {
        let jws = jws.and_then(Value::as_str).ok_or_else(|| {
            AgentError::new("server_error", "The mothership sent no certificate.")
        })?;
        cert::check_certificate(jws, Some(&self.ident.key), None, self.now(), true)
            .map(|_| ())
            .map_err(|e| {
                AgentError::new(
                    "bad_certificate",
                    format!("The mothership's certificate didn't verify ({e})."),
                )
            })
    }

    /// The light profile for a heartbeat: what the node pushed, with the disk's free space now.
    fn light_profile(&self) -> Option<Map<String, Value>> {
        let mut p = self.profile.lock().unwrap().clone()?;
        if let Some(gb) = disk_free_gb(&self.home) {
            p.insert("disk_free_gb".into(), json!(gb));
        }
        Some(p)
    }

    // -- heartbeat ------------------------------------------------------------------------------

    /// One heartbeat. Returns the mothership's reply; an error with its code when refused.
    pub async fn heartbeat(
        &self,
        profile: Option<Map<String, Value>>,
    ) -> Result<Map<String, Value>, AgentError> {
        let _busy = self.busy.lock().await;
        self.beat(profile).await
    }

    async fn beat(
        &self,
        profile: Option<Map<String, Value>>,
    ) -> Result<Map<String, Value>, AgentError> {
        if !self.activated() {
            return Err(AgentError::new(
                "not_activated",
                "This device isn't activated.",
            ));
        }
        // the CLI's count too: the node waits its minute
        let st = self.update(json!({"last_try": self.now() as i64}));
        let client = self.client()?;
        let mut body = json!({"online": true, "app_version": *self.app_version.lock().unwrap()});
        if truthy(st.get("name_pending")) {
            body["name"] = st["name_pending"].clone();
        }
        let delta = match profile {
            Some(p) => {
                let mut p = p;
                if let Some(Value::Object(speed)) = st.get("speed") {
                    p.extend(speed.clone());
                }
                let old = st.get("profile").cloned().map(obj).unwrap_or_default();
                changed(&old, &clean(&p))
            }
            None => Map::new(),
        };
        if !delta.is_empty() {
            body["profile"] = Value::Object(delta.clone());
        }
        let mut activity = json!({"contribution": self.contribution()});
        if let Some(n) = self.link.expert_calls() {
            activity["expert_calls"] = n.into();
        }
        body["activity"] = activity;
        if truthy(st.get("acks")) {
            body["mesh_keys_ack"] = st["acks"].clone();
        }
        // the CLI and the node both send: each count goes out once
        let usage_lock = {
            let s = Store::new(&self.home);
            tokio::task::spawn_blocking(move || s.usage_lock())
                .await
                .map_err(|e| AgentError::new("server_error", e.to_string()))?
                .map_err(|e| AgentError::new("server_error", e.to_string()))?
        };
        let batch = if store::usage_enabled(&self.home) {
            store::usage_take(&self.home)
        } else {
            None
        };
        if let Some((counts, id)) = &batch {
            body["usage"] = Value::Object(counts.clone());
            body["usage_id"] = id.clone().into();
        }
        let r = match client
            .signed(&self.ident, api::HEARTBEAT, &body, self.ts())
            .await
        {
            Ok(r) => r,
            Err(e) => {
                drop(usage_lock);
                self.refused(&e);
                return Err(e.into());
            }
        };
        if let Some((_, id)) = &batch {
            store::usage_done(&self.home, id);
        }
        drop(usage_lock);
        let devices = good_devices(r.get("devices"));
        let next = r
            .get("next_heartbeat_s")
            .and_then(Value::as_f64)
            .filter(|n| *n >= 1.0)
            .map_or(HEARTBEAT_S, |n| n as i64);
        let mut ch = json!({"last_ok": self.now() as i64, "last_error": null, "devices": devices,
                            "next_heartbeat_s": next, "rekey": r.get("rekey").cloned().unwrap_or(Value::Null),
                            "acks": []});
        if truthy(r.get("directory")) {
            ch["directory"] = r["directory"].clone();
        }
        if truthy(r.get("renew")) && truthy(r.get("certificate")) {
            match self.accept_certificate(r.get("certificate")) {
                Ok(()) => {
                    let jws = r["certificate"].as_str().unwrap_or_default();
                    if let Err(e) = self.store.save_certificate(jws) {
                        log::warn!("mybrahma: the renewed certificate could not be saved: {e}");
                    }
                    ch["ca_kid"] = r.get("ca_kid").cloned().unwrap_or(Value::Null);
                }
                Err(e) => log::warn!("mybrahma: renewed certificate refused: {e}"),
            }
        }
        // only the fields this heartbeat changes, merged into the state as it is now: a LAN key,
        // a mesh key or a rename written meanwhile, by this process or the CLI, is kept
        let st = {
            let _l = self.store.lock();
            let cur = self.store.state();
            let or = |k: &str| {
                if truthy(r.get(k)) {
                    r[k].clone()
                } else {
                    cur.get(k).cloned().unwrap_or(Value::Null)
                }
            };
            ch["node"] = or("node");
            ch["expires_at"] = or("expires_at");
            let mut prof = cur.get("profile").cloned().map(obj).unwrap_or_default();
            prof.extend(delta);
            ch["profile"] = Value::Object(prof);
            if body.get("name").is_some() && cur.get("name_pending") == body.get("name") {
                ch["name_pending"] = Value::Null;
            }
            let mut st = cur;
            st.extend(obj(ch));
            if let Err(e) = self.store.save_state(&st) {
                log::warn!("mybrahma: the state could not be saved: {e}");
            }
            st
        };
        let devices = good_devices(st.get("devices"));
        let entries = r
            .get("mesh_keys")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let (relay, held) = self.relayed_keys(&entries, &devices);
        let lan = self.lan_key(&devices);
        let own = self.own_key(&devices, r.get("rekey"), relay.is_some());
        // newest only; on a tie the first of relay, LAN, own
        let mut best: Option<(MeshKey, String)> = None;
        for (p, why) in [
            relay.map(|p| (p, "relay".to_string())),
            lan.map(|p| (p, "lan".to_string())),
            own,
        ]
        .into_iter()
        .flatten()
        {
            if best.as_ref().is_none_or_ts_below(p.ts) {
                best = Some((p, why));
            }
        }
        if let Some((p, why)) = best {
            let _ = self.apply_mesh_key(&p.mesh_key, &why, Some(p.ts), Some(&p.from));
        }
        // saved, or no newer than the key in use: the relay may drop them
        if !held.is_empty() && !self.store.config().is_empty() {
            let mut acks = self
                .store
                .state()
                .get("acks")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            acks.extend(held);
            self.update(json!({"acks": acks}));
        }
        if truthy(r.get("rekey")) {
            self.answer_rekey(&r["rekey"], &devices).await;
        }
        Ok(r)
    }

    fn refused(&self, e: &MsError) {
        if e.code == "unpaired" {
            let notice = match e.body.get("notice") {
                Some(Value::Object(n)) => Value::Object(n.clone()),
                _ => json!({"mode": "unpair"}),
            };
            self.left(notice);
            return;
        }
        if e.code == "rate_limited" {
            return; // another heartbeat just went through: nothing is wrong
        }
        if let Err(err) = self.store.update(obj(json!({"last_error": e.code}))) {
            log::debug!("mybrahma: {err}");
        }
    }

    /// Unpaired or evicted: delete the certificate and pairing state, leave the account's LAN
    /// mesh (a fresh mesh key of its own) and return to the activation screen.
    fn left(&self, notice: Value) {
        let evicted = notice.get("mode") == Some(&json!("evict"));
        log::warn!(
            "mybrahma: this device was {}; back to the activation screen",
            if evicted { "evicted" } else { "unpaired" }
        );
        // the notice keeps the newest mesh key's time and sender, so a replayed older key stays
        // refused after pairing again
        let st = self.store.state();
        let mut n = obj(notice);
        n.insert("seen_at".into(), json!(self.now() as i64));
        n.insert(
            "mesh_key_ts".into(),
            json!(st.get("mesh_key_ts").and_then(Value::as_i64).unwrap_or(0)),
        );
        n.insert(
            "mesh_key_from".into(),
            st.get("mesh_key_from").cloned().unwrap_or(Value::Null),
        );
        if let Err(e) = self.store.clear(&Value::Object(n)) {
            log::warn!("mybrahma: the pairing state could not be cleared: {e}");
        }
        store::usage_discard(&self.store); // never sent under the next account
        let _ = self.apply_mesh_key(&new_mesh_key(), "left", None, None);
    }

    // -- revocations, directory, speed ----------------------------------------------------------

    async fn refresh_signed(&self, function: &str, typ: &str, name: &str) -> Result<(), String> {
        let doc = self
            .client()
            .map_err(|e| e.message)?
            .get(function)
            .await
            .map_err(|e| api::message(&e.code))?;
        let doc = Value::Object(doc);
        cert::check_list(&doc, typ, self.now())?;
        self.store
            .save_signed(
                name,
                &json!({"jws": doc["jws"], "kid": doc.get("kid"), "at": self.now() as i64}),
            )
            .map_err(|e| e.to_string())
    }

    fn signed_age(&self, name: &str) -> f64 {
        self.now() - num(self.store.signed(name).get("at"))
    }

    /// The Network page wants the directory (at most once a minute from the mothership).
    pub fn want_directory(&self) {
        *self.directory_wanted.lock().unwrap() = self.now();
        if self.signed_age(DIRECTORY) > DIRECTORY_S {
            self.wake.notify_one();
        }
    }

    pub async fn speed_test(&self) -> Result<Value, AgentError> {
        let _busy = self.busy.lock().await;
        let c = self.client()?;
        let out = json!({"rtt_ms": c.rtt_ms(5).await?,
                         "down_mbps": c.speed_down(&self.ident, 2 << 20, self.ts()).await?,
                         "up_mbps": c.speed_up(&self.ident, 1 << 20, self.ts()).await?});
        self.update(json!({"speed": out, "speed_at": self.now() as i64}));
        Ok(out)
    }

    // -- unpair and evict -----------------------------------------------------------------------

    async fn devices(&self, refresh: bool) -> Result<Vec<Value>, AgentError> {
        if refresh || good_devices(self.store.state().get("devices")).is_empty() {
            if let Err(e) = self.beat(None).await {
                if e.code == "unpaired" || e.code == "not_activated" {
                    return Err(e);
                }
            }
        }
        Ok(good_devices(self.store.state().get("devices")))
    }

    fn find<'a>(&self, target: &str, devices: &'a [Value]) -> Result<&'a Value, AgentError> {
        let t = target.trim();
        if t.is_empty() {
            // "" would match a device with no name
            return Err(AgentError::new(
                "unknown_node",
                "Say which device (brahma device list).",
            ));
        }
        let t = if t.eq_ignore_ascii_case("self") || t.eq_ignore_ascii_case("this") {
            self.ident.key.as_str()
        } else {
            t
        };
        let field = |d: &Value, k: &str| -> String {
            match d.get(k) {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(v) => v.to_string(),
            }
        };
        let mut exact: Vec<&Value> = devices
            .iter()
            .filter(|d| field(d, "public_key") == t || field(d, "k") == t)
            .collect();
        if exact.is_empty() && t.len() >= 8 {
            let low = t.to_lowercase();
            exact = devices
                .iter()
                .filter(|d| field(d, "public_key").starts_with(&low))
                .collect();
        }
        if exact.is_empty() {
            let folded = t.to_lowercase();
            exact = devices
                .iter()
                .filter(|d| field(d, "name").to_lowercase() == folded)
                .collect();
        }
        match exact.as_slice() {
            [one] => Ok(one),
            [] => Err(AgentError::new(
                "unknown_node",
                format!("No device {target:?} on this account (brahma device list)."),
            )),
            _ => Err(AgentError::new(
                "ambiguous",
                format!(
                    "More than one device is called {target:?}; use its ID (brahma device list)."
                ),
            )),
        }
    }

    /// Unpair (`evict` false) or evict a device of this account.
    pub async fn remove(
        &self,
        target: &str,
        evict: bool,
    ) -> Result<Map<String, Value>, AgentError> {
        let _busy = self.busy.lock().await;
        let mode = if evict { "evict" } else { "unpair" };
        let mut devices = self.devices(true).await?;
        let pk = pk_of(self.find(target, &devices)?)
            .unwrap_or_default()
            .to_string();
        let me = self.ident.key.clone();
        if evict && pk == me {
            return Err(AgentError::new(
                "invalid_request",
                "A device can't evict itself. Unpair it instead.",
            ));
        }
        let mut attempt = 0;
        let (r, sent) = loop {
            let mut body = json!({"mode": mode, "target": pk});
            let ts = self.next_mesh_key_ts(Some(&pk));
            let mut sent = None;
            if evict {
                let new_key = new_mesh_key();
                let others: Vec<Value> = devices
                    .iter()
                    .filter(|d| pk_of(d) != Some(&me) && pk_of(d) != Some(&pk))
                    .cloned()
                    .collect();
                let keys = self.seal_for(&new_key, &others, ts)?;
                body["mesh_keys"] = keys.clone();
                self.hold_own_key(&new_key, ts, "evict", Some(&pk));
                sent = Some((new_key, ts, keys));
            }
            match self
                .client()?
                .signed(&self.ident, api::UNPAIR, &body, self.ts())
                .await
            {
                Ok(r) => break (r, sent),
                Err(e) => {
                    self.drop_own_key(&e);
                    let moved = truthy(e.body.get("missing")) || truthy(e.body.get("unexpected"));
                    if attempt == 0 && e.code == "invalid_request" && moved {
                        attempt += 1;
                        devices = self.devices(true).await?; // a pairing in between: seal to the new list
                        continue;
                    }
                    if e.code == "unpaired" {
                        self.refused(&e);
                    }
                    return Err(e.into());
                }
            }
        };
        if pk == me {
            // unpaired itself
            self.left(json!({"mode": "unpair", "by": "self", "at": r.get("revoked_at")}));
            return Ok(r);
        }
        let mut left = good_devices(r.get("devices"));
        if left.is_empty() {
            left = devices
                .into_iter()
                .filter(|d| pk_of(d) != Some(&pk))
                .collect();
        }
        self.update(json!({"devices": left}));
        match sent {
            Some((new_key, ts, keys)) => self.own_key_taken(&new_key, "evict", ts, keys).await?,
            None => {
                self.lan_send("mybrahma_nudge", json!({})).await; // an online LAN target learns at once
            }
        }
        Ok(r)
    }

    fn seal_for(&self, new_key: &str, devices: &[Value], ts: i64) -> Result<Value, AgentError> {
        let mut out = Map::new();
        for d in devices {
            let pk = pk_of(d).unwrap_or_default();
            let blob = seal::seal_mesh_key(&self.ident, pk, new_key, ts)
                .map_err(|e| AgentError::new("invalid_request", e))?;
            out.insert(pk.into(), jose::b64e(&blob).into());
        }
        Ok(Value::Object(out))
    }

    async fn lan_send(&self, op: &'static str, payload: Value) -> usize {
        self.link.lan_send(op, payload).await
    }

    /// After an admin eviction the mothership asks for a new mesh key. Devices take turns by key
    /// order so two don't send different keys at once; the next one steps in if the first stays
    /// silent.
    async fn answer_rekey(&self, req: &Value, devices: &[Value]) {
        let me = self.ident.key.clone();
        let mut order: Vec<&str> = devices.iter().filter_map(pk_of).collect();
        order.sort_unstable();
        let Some(i) = order.iter().position(|k| *k == me) else {
            return;
        };
        if self.now() - num(req.get("at")) < i as f64 * REKEY_STAGGER_S {
            return;
        }
        let (new_key, ts) = (new_mesh_key(), self.next_mesh_key_ts(None));
        let others: Vec<Value> = devices
            .iter()
            .filter(|d| pk_of(d) != Some(&me))
            .cloned()
            .collect();
        let keys = match self.seal_for(&new_key, &others, ts) {
            Ok(k) => k,
            Err(e) => {
                log::info!("mybrahma: rekey not sent: {e}");
                return;
            }
        };
        self.hold_own_key(&new_key, ts, "rekey", None);
        let body = json!({"mode": "rekey", "mesh_keys": keys});
        let sent = match self.client() {
            Ok(c) => c.signed(&self.ident, api::UNPAIR, &body, self.ts()).await,
            Err(e) => Err(MsError::new(&e.code)),
        };
        if let Err(e) = sent {
            self.drop_own_key(&e);
            if e.code == "nothing_to_rekey" {
                // another device answered first: nothing left to do
                self.update(json!({"rekey": null}));
            }
            log::info!("mybrahma: rekey not sent: {}", e.code);
            return;
        }
        self.update(json!({"rekey": null}));
        if let Err(e) = self.own_key_taken(&new_key, "rekey", ts, keys).await {
            log::warn!("mybrahma: {e}");
        }
    }

    // A key this device makes (evict, rekey) is kept in the state before the signed call: if the
    // mothership takes it but the reply is lost, or the process dies, the other devices get it and
    // this one must too.
    fn hold_own_key(&self, new_key: &str, ts: i64, reason: &str, target: Option<&str>) {
        self.update(
            json!({"own_mesh_key": {"mesh_key": new_key, "ts": ts, "reason": reason,
                                            "target": target, "at": self.now() as i64}}),
        );
    }

    fn drop_own_key(&self, e: &MsError) {
        if e.status > 0 && e.status < 500 {
            // refused: nothing was taken
            self.update(json!({"own_mesh_key": null}));
        }
    }

    /// The mothership took the key: apply it here before the LAN send (up to 20 s), so a crash
    /// there cannot leave this device behind.
    async fn own_key_taken(
        &self,
        new_key: &str,
        reason: &str,
        ts: i64,
        mesh_keys: Value,
    ) -> Result<(), AgentError> {
        let saved = self.apply_own_mesh_key(new_key, reason, ts);
        self.update(json!({"own_mesh_key": null}));
        self.lan_send(
            "mybrahma_mesh_key",
            json!({"from": self.ident.key, "mesh_keys": mesh_keys}),
        )
        .await;
        saved
    }

    /// A held key of this device's own whose reply never came, settled by this heartbeat: taken if
    /// the evicted device is off the list, or the rekey request is gone and no other device's key
    /// came instead; dropped otherwise.
    fn own_key(
        &self,
        devices: &[Value],
        rekey: Option<&Value>,
        relayed: bool,
    ) -> Option<(MeshKey, String)> {
        let p = match self.store.state().get("own_mesh_key") {
            Some(Value::Object(p)) => p.clone(),
            _ => return None,
        };
        let taken = match p
            .get("target")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            Some(t) => !device_keys(devices).contains(t),
            None => !truthy(rekey) && !relayed,
        };
        if !taken && self.now() - num(p.get("at")) < OWN_KEY_GRACE_S {
            return None; // a call still in flight (the CLI, while this node heartbeats)
        }
        self.update(json!({"own_mesh_key": null}));
        if !taken {
            return None;
        }
        let reason = p
            .get("reason")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty())
            .unwrap_or("own");
        Some((
            MeshKey {
                mesh_key: p.get("mesh_key")?.as_str()?.into(),
                from: self.ident.key.clone(),
                ts: p.get("ts")?.as_i64()?,
            },
            reason.into(),
        ))
    }

    /// The sealed time for a key this device makes: after the one in use, so a second eviction in
    /// the same second is newer (here and on the receivers), not refused as a replay. Not after one
    /// the device being evicted (`leaving`) sent: its stamp may sit at the edge of the leeway.
    fn next_mesh_key_ts(&self, leaving: Option<&str>) -> i64 {
        let from = self.store.state().get("mesh_key_from").cloned();
        let floor = match (leaving, from.as_ref().and_then(Value::as_str)) {
            (Some(l), Some(f)) if l == f => 0,
            _ => self.mesh_key_ts(),
        };
        (self.now() as i64).max(floor + 1)
    }

    fn apply_own_mesh_key(&self, new_key: &str, reason: &str, ts: i64) -> Result<(), AgentError> {
        let me = self.ident.key.clone();
        let saved = self
            .apply_mesh_key(new_key, reason, Some(ts), Some(&me))
            .unwrap_or(false);
        if !saved && self.store.config().get("mesh_key").and_then(Value::as_str) != Some(new_key) {
            return Err(AgentError::new(
                "mesh_key_not_saved",
                format!(
                    "The {reason} went through and your other devices got the new LAN mesh key, \
                     but this device could not save it (config.json is missing or unreadable), so \
                     it is off the account's LAN mesh."
                ),
            ));
        }
        Ok(())
    }

    // -- receiving mesh keys --------------------------------------------------------------------

    /// The sealed `ts` of the mesh key in use; an older key payload is a replay and is refused.
    /// Dropped once the device that sent it is no longer in the device list: one about to be
    /// evicted could otherwise stamp a key just inside the leeway and keep this device on it.
    fn mesh_key_ts(&self) -> i64 {
        let st = self.store.state();
        let devices = good_devices(st.get("devices"));
        if let Some(from) = st.get("mesh_key_from").and_then(Value::as_str) {
            if !from.is_empty()
                && !devices.is_empty()
                && from != self.ident.key
                && !device_keys(&devices).contains(from)
            {
                return 0;
            }
        }
        st.get("mesh_key_ts").and_then(Value::as_i64).unwrap_or(0)
    }

    /// A sender picks `ts`: one past the clock's leeway would make every later, honest key look
    /// older (an about-to-be-evicted device could pin the others to a key it knows).
    fn future(&self, ts: i64) -> bool {
        ts as f64 > self.now() + cert::LEEWAY_S
    }

    /// The newest relayed key payload from a device on this account, and the ids of the good
    /// entries (acknowledged once the key is saved; refused entries are acknowledged here).
    fn relayed_keys(&self, entries: &[Value], devices: &[Value]) -> (Option<MeshKey>, Vec<Value>) {
        let mut senders = device_keys(devices);
        senders.remove(&self.ident.key);
        let (mut acks, mut held, mut best) = (Vec::new(), Vec::new(), None::<MeshKey>);
        for e in entries.iter().filter(|e| e.is_object()) {
            let id = e.get("id").cloned().unwrap_or(Value::Null);
            let blob = match e.get("blob") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(v) => v.to_string(),
            };
            let opened = jose::b64d(&blob)
                .map_err(|e| e.0)
                .and_then(|b| seal::open_mesh_key(&self.ident, &b));
            let p = match opened {
                Ok(p) => p,
                Err(err) => {
                    log::warn!("mybrahma: a relayed mesh key was refused ({err})");
                    acks.push(id); // unreadable or not for us: let the relay drop it
                    continue;
                }
            };
            if !senders.contains(&p.from) {
                log::warn!(
                    "mybrahma: a relayed mesh key from a device not on this account was refused"
                );
                acks.push(id);
                continue;
            }
            if self.future(p.ts) {
                log::warn!("mybrahma: a relayed mesh key stamped in the future was refused");
                acks.push(id);
                continue;
            }
            held.push(id);
            if best.as_ref().is_none_or_ts_below(p.ts) {
                best = Some(p);
            }
        }
        if !acks.is_empty() {
            let acks: Vec<Value> = acks.into_iter().filter(|a| !a.is_null()).collect();
            self.update(json!({"acks": acks}));
        }
        (best, held.into_iter().filter(|a| !a.is_null()).collect())
    }

    /// op mybrahma_mesh_key from a LAN member: keep this device's blob until a heartbeat vouches
    /// for the sender.
    pub fn receive_lan(&self, payload: &Value) -> Value {
        let no = json!({"ok": false});
        let blob = payload
            .get("mesh_keys")
            .and_then(|k| k.get(&self.ident.key))
            .and_then(Value::as_str);
        let from = payload.get("from").and_then(Value::as_str).unwrap_or("");
        let Some(blob) = blob else {
            return no;
        };
        if !self.activated() {
            return no;
        }
        // only a device on this account's list (before the slow unsealing), and one slot per
        // sender: a device about to be evicted can't push out the honest key with one of its own
        let devices = good_devices(self.store.state().get("devices"));
        if from == self.ident.key || !device_keys(&devices).contains(from) {
            return no;
        }
        let Ok(p) = jose::b64d(blob)
            .map_err(|e| e.0)
            .and_then(|b| seal::open_mesh_key(&self.ident, &b))
        else {
            return no;
        };
        if p.from != from || p.ts <= self.mesh_key_ts() || self.future(p.ts) {
            return no; // replayed, say
        }
        {
            let Ok(_l) = self.store.lock() else {
                return no;
            };
            let mut st = self.store.state();
            let mut waiting = st
                .get("lan_mesh_keys")
                .cloned()
                .map(obj)
                .unwrap_or_default();
            let had = waiting
                .get(from)
                .and_then(|w| w.get("ts"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if p.ts <= had {
                return no;
            }
            waiting.insert(from.into(), mesh_key_json(&p));
            st.insert("lan_mesh_keys".into(), Value::Object(waiting));
            if self.store.save_state(&st).is_err() {
                return no;
            }
        }
        self.wake.notify_one();
        json!({"ok": true, "pending": true})
    }

    /// The pending LAN key payload, if a device still on this account sent it and it is newer.
    fn lan_key(&self, devices: &[Value]) -> Option<MeshKey> {
        let waiting = {
            let _l = self.store.lock().ok()?; // read and clear at once: receive_lan writes it too
            let mut st = self.store.state();
            let waiting = st
                .get("lan_mesh_keys")
                .cloned()
                .map(obj)
                .unwrap_or_default();
            if waiting.is_empty() {
                return None;
            }
            st.insert("lan_mesh_keys".into(), Value::Null);
            let _ = self.store.save_state(&st);
            waiting
        };
        let mut senders = device_keys(devices);
        senders.remove(&self.ident.key);
        let good: Vec<MeshKey> = waiting
            .iter()
            .filter(|(from, _)| senders.contains(*from))
            .filter_map(|(from, p)| mesh_key_of(p).filter(|p| &p.from == from))
            .collect();
        if good.len() < waiting.len() {
            log::warn!(
                "mybrahma: a mesh key handed over on the LAN came from a device that is no longer \
                 on this account; ignored"
            );
        }
        let p = good.into_iter().max_by_key(|p| p.ts)?;
        (p.ts > self.mesh_key_ts()).then_some(p)
    }

    /// Write the new LAN mesh key into config.json and restart the node onto it. `ts` is the key's
    /// sealed time: a key no newer than the one in use is refused (None: a key of this device's
    /// own, on leaving or a LAN join). `sender` is the device that made it, kept as
    /// `mesh_key_from`. Ok(false): refused or unchanged; Err: config.json could not be written.
    pub fn apply_mesh_key(
        &self,
        new_key: &str,
        reason: &str,
        ts: Option<i64>,
        sender: Option<&str>,
    ) -> Result<bool, String> {
        {
            // check and record at once: the CLI may apply a newer key meanwhile
            let _l = self.store.lock().map_err(|e| e.to_string())?;
            let mut cfg = self.store.config();
            if ts.is_some_and(|ts| ts <= self.mesh_key_ts() || self.future(ts)) {
                log::warn!(
                    "mybrahma: a mesh key older than the one in use, or stamped in the future, \
                     was refused ({reason})"
                );
                return Ok(false);
            }
            if cfg.is_empty() || cfg.get("mesh_key").and_then(Value::as_str) == Some(new_key) {
                return Ok(false);
            }
            cfg.insert("mesh_key".into(), new_key.into());
            let raw = serde_json::to_vec_pretty(&cfg).expect("JSON");
            crate::auth::write_private(&self.home.join("config.json"), &raw).map_err(|e| {
                log::error!("mybrahma: config.json could not be written: {e}");
                e.to_string()
            })?;
            let mut st = self.store.state();
            if !st.is_empty() {
                st.insert("mesh_key_changed_at".into(), json!(self.now() as i64));
                st.insert("mesh_key_reason".into(), reason.into());
                if let Some(ts) = ts {
                    st.insert("mesh_key_ts".into(), ts.into());
                    st.insert("mesh_key_from".into(), json!(sender));
                }
                let _ = self.store.save_state(&st);
            }
        }
        log::warn!(
            "mybrahma: LAN mesh key replaced ({reason}). Phones and tablets attached for expert \
             hosting pair again: brahma device pair"
        );
        self.link.restart(reason);
        Ok(true)
    }

    // -- what the node's LAN mesh asks ------------------------------------------------------------

    /// The peer's key is one of this account's devices (the mothership's list). Unknown keys
    /// refresh the list at most every 10 minutes.
    pub async fn same_account(&self, key: &str) -> bool {
        if !self.activated() {
            return false;
        }
        let _busy = self.busy.lock().await;
        let Ok(devices) = self.devices(false).await else {
            return false;
        };
        if device_keys(&devices).contains(key) {
            return true;
        }
        {
            let mut at = self.devices_refreshed.lock().unwrap();
            if self.now() - *at < DEVICES_REFRESH_S {
                return false;
            }
            *at = self.now();
        }
        self.devices(true)
            .await
            .is_ok_and(|d| device_keys(&d).contains(key))
    }

    /// Join another LAN mesh: its key into config.json, then the restart a new mesh key needs.
    /// When the keeper says its mesh already coordinates this node's model, this node stops being
    /// a coordinator, as `brahma join KEY` makes it, so each model has one. Otherwise it is one
    /// (docs/network.md, Mixed models).
    pub fn adopt_key(&self, new_key: &str, coordinated: bool) -> Result<(), String> {
        let path = self.home.join("config.json");
        let before = std::fs::read(&path)
            .map_err(|e| format!("no readable config.json to write the new mesh key into ({e})"))?;
        let mut cfg =
            match serde_json::from_slice::<Value>(&before) {
                Ok(Value::Object(m)) => m,
                _ => return Err(
                    "no readable config.json to write the new mesh key into (not a JSON object)"
                        .into(),
                ),
            };
        let was = cfg.get("coordinator") != Some(&Value::Bool(false));
        if coordinated && was {
            log::warn!(
                "lan: joining another mesh as a member: this node stops being a coordinator"
            );
        } else if !coordinated && !was {
            log::warn!(
                "lan: the mesh it joins has no coordinator for this model: this node becomes one"
            );
        }
        cfg.insert("coordinator".into(), (!coordinated).into());
        let raw = serde_json::to_vec_pretty(&cfg).expect("JSON");
        crate::auth::write_private(&path, &raw).map_err(|e| e.to_string())?; // before the key
        if let Err(e) = self.apply_mesh_key(new_key, "lan", None, None) {
            let _ = crate::auth::write_private(&path, &before); // not joined: stay the node it was
            return Err(e);
        }
        Ok(())
    }

    // -- the node's loop --------------------------------------------------------------------------

    /// Heartbeat soon (a LAN nudge after an unpair, a contribution switch), at most once a minute.
    pub fn wake(&self) {
        self.beat_soon.store(true, Ordering::Relaxed);
        self.wake.notify_one();
    }

    /// Do whatever is due; returns seconds until the next thing is due.
    pub async fn step(&self) -> f64 {
        let now = self.now();
        let st = self.store.state();
        let mut next = 300.0;
        let activated = self.activated();
        if activated {
            let last_try = num(st.get("last_try"));
            let every = |st: &Map<String, Value>| {
                st.get("next_heartbeat_s")
                    .and_then(Value::as_f64)
                    .filter(|n| *n >= 1.0)
                    .unwrap_or(HEARTBEAT_S as f64)
                    .floor()
            };
            let mut due = last_try + every(&st);
            // sooner than due, but at most once a minute
            let pending = self.beat_soon.load(Ordering::Relaxed)
                || truthy(st.get("lan_mesh_keys"))
                || truthy(st.get("name_pending"))
                || truthy(st.get("own_mesh_key"));
            if now >= due || (pending && now - last_try > 60.0) {
                self.beat_soon.store(false, Ordering::Relaxed);
                self.update(json!({"last_try": now as i64}));
                if now - num(st.get("speed_at")) > SPEED_S {
                    if let Err(e) = self.speed_test().await {
                        log::info!("mybrahma: speed test skipped: {e}");
                    }
                }
                if let Err(e) = self.heartbeat(self.light_profile()).await {
                    log::info!("mybrahma: heartbeat: {e}");
                }
                due = now + every(&self.store.state());
            }
            next = (due - now).max(5.0);
        }
        // an unactivated node admits public peers by certificate too, so it needs the list as much
        let rev = self.store.signed(REVOCATIONS);
        let has_url = self.client().is_ok();
        if (activated || has_url) && now - num(rev.get("at")) > REVOCATIONS_S {
            if let Err(e) = self
                .refresh_signed(api::REVOCATIONS, cert::TYP_REVOCATIONS, REVOCATIONS)
                .await
            {
                log::info!("mybrahma: revocation list: {e}");
                let mut rev = rev;
                rev.insert("at".into(), json!(now as i64 - REVOCATIONS_S as i64 + 300));
                let _ = self.store.save_signed(REVOCATIONS, &Value::Object(rev));
            }
        }
        let wanted = *self.directory_wanted.lock().unwrap();
        if now - wanted < 120.0 && self.signed_age(DIRECTORY) > DIRECTORY_S {
            if let Err(e) = self
                .refresh_signed(api::DIRECTORY, cert::TYP_DIRECTORY, DIRECTORY)
                .await
            {
                log::info!("mybrahma: directory: {e}");
                let mut d = self.store.signed(DIRECTORY);
                d.insert("at".into(), json!(now as i64));
                let _ = self.store.save_signed(DIRECTORY, &Value::Object(d));
            }
        }
        next
    }

    /// The node's loop: `step`, then sleep until the next thing is due (at most 30 s) or a wake.
    pub async fn run(self: Arc<Self>) {
        loop {
            let wait = self.step().await;
            let woken = self.wake.notified();
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs_f64(wait.min(30.0))) => {}
                _ = woken => {}
            }
        }
    }
}

/// `best.is_none_or(|b| b.ts < ts)` (Option::is_none_or is newer than this crate's MSRV).
trait NewerThan {
    fn is_none_or_ts_below(&self, ts: i64) -> bool;
}

impl NewerThan for Option<&MeshKey> {
    fn is_none_or_ts_below(&self, ts: i64) -> bool {
        self.map_or(true, |b| b.ts < ts)
    }
}

impl NewerThan for Option<&(MeshKey, String)> {
    fn is_none_or_ts_below(&self, ts: i64) -> bool {
        self.map_or(true, |b| b.0.ts < ts)
    }
}
