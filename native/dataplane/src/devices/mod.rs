// SPDX-License-Identifier: AGPL-3.0-only
//! Phones, tablets and browser tabs that hold some of this node's experts (docs/devices.md,
//! docs/attach-protocol.md), and the node's HTTPS name for their page (docs/node-https.md).
//!
//! * `hub`: the devices port (WebSocket attach endpoint and the browser host page), assignment,
//!   calls and fallbacks; `ws`: the HTTP/1.1 + RFC 6455 framing it speaks; `wire`: the attach
//!   protocol's keys, proofs and sealing; `registry`: devices.json, read-only.
//! * `https`: the node's name, its LAN addresses and its certificate through the mothership;
//!   `net`: the small HTTP(S) client it uses.
//!
//! The node turns the hub on with the control op `devices` (control.rs), once per start of this
//! process; it stays up as long as the process. server.rs sends a hosted expert's items to the
//! device that holds it and computes here whatever a device does not answer OK in time.
//! Pairing (brahma/devices/registry.py) and the reference device (brahma/devices/client.py)
//! stay in Python.

pub mod https;
pub mod hub;
pub mod net;
pub mod registry;
pub mod wire;
pub mod ws;

use std::path::PathBuf;
use std::sync::{Arc, RwLock, Weak};

use brahma_kernels::blocks;
use serde_json::{json, Value};

use crate::server::Engine;
use crate::store::{canonical_header, inspect, Weights};

#[allow(clippy::all)]
pub mod apb {
    tonic::include_proto!("brahma.attach.v1");
}

pub use hub::Hub;

/// The node's hub, once the node turned it on.
#[derive(Default)]
pub struct Devices {
    hub: RwLock<Option<Arc<Hub>>>,
    /// one start at a time: a second request waits, then finds the first one's hub
    starting: tokio::sync::Mutex<()>,
}

impl Devices {
    pub fn hub(&self) -> Option<Arc<Hub>> {
        self.hub.read().unwrap().clone()
    }

    /// The hub's stats for `status` (summary counts and per-device rows), or {"on": false}.
    pub fn status(&self) -> Value {
        match self.hub() {
            Some(h) => h.stats(),
            None => json!({"on": false}),
        }
    }
}

/// The engine's hosted experts as the hub's source. Weak: the engine holds the hub.
pub struct EngineSource(pub Weak<Engine>);

impl hub::Source for EngineSource {
    fn hosted(&self) -> Vec<String> {
        self.0
            .upgrade()
            .map(|e| e.hosted.read().unwrap().keys().cloned().collect())
            .unwrap_or_default()
    }

    fn is_hosted(&self, id: &str) -> bool {
        self.0
            .upgrade()
            .is_some_and(|e| e.hosted.read().unwrap().contains_key(id))
    }

    /// The expert file's FP16 body is the raw payload as it is (gate, up, down); one stored in
    /// blocks (versions 3 to 5) is unpacked to FP16. Not offered: a ReLU² expert, one whose model
    /// clamps its SwiGLU, or a file that no longer matches the digest it was hosted with.
    fn payload(&self, id: &str) -> Result<(Vec<u8>, usize, usize), &'static str> {
        const RELU2: &str = "its experts use ReLU², which phones and tablets can't run yet";
        const CHANGED: &str = "an expert's file can't be read or no longer matches its digest";
        let e = (self.0.upgrade())
            .and_then(|e| e.get(id))
            .ok_or("this computer no longer holds the expert")?;
        if e.swiglu_limit != 0.0 {
            return Err(
                "its experts limit their values in a way phones and tablets don't support yet",
            );
        }
        if matches!(e.weights, Weights::Relu2 { .. }) {
            return Err(RELU2);
        }
        let raw = std::fs::read(&e.path).map_err(|_| CHANGED)?;
        // no digest: hosted from a model without a release manifest, so there is none to check
        let same = |d: &str| e.digest.is_empty() || d == e.digest;
        let Some((h, f, _)) = inspect(&raw).ok().filter(|i| same(&i.2)) else {
            log::warn!("devices: {id} not offered: its file no longer matches its digest");
            return Err(CHANGED);
        };
        let p = if blocks::format_of(&raw).is_some() {
            let l = blocks::Layout::of(&raw).map_err(|_| CHANGED)?;
            l.to_f16(&raw).ok_or(RELU2)?
        } else {
            let head = canonical_header(h, f);
            if !raw.starts_with(&head) {
                return Err(RELU2); // version 2, the only other FP16 file
            }
            raw[head.len()..].to_vec()
        };
        Ok((p, h, f))
    }
}

/// Control op `devices`: start the hub with the node's settings, or answer its stats when it
/// runs. `{port, bind, home, node_id, browser_dir, version, https?: {api, domain?, tls_port?,
/// identity_home}}`; the mesh key comes from this process's BRAHMA_CLUSTER_KEY.
pub async fn control(engine: &Arc<Engine>, req: &Value) -> Value {
    let _one = engine.devices.starting.lock().await;
    if let Some(h) = engine.devices.hub() {
        return ok(h.stats());
    }
    let s = |k: &str| req.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let port = req.get("port").and_then(Value::as_u64).unwrap_or(0);
    if port == 0 || port > 65535 {
        return json!({"ok": false, "error": "devices: a port is required"});
    }
    let port = port as u16;
    let bind = Some(s("bind"))
        .filter(|b| !b.is_empty())
        .unwrap_or("0.0.0.0".into());
    let https = req.get("https").filter(|v| v.is_object()).map(|h| {
        let hs = |k: &str| h.get(k).and_then(Value::as_str).map(str::to_string);
        let tls = h.get("tls_port").and_then(Value::as_u64).unwrap_or(0) as u16;
        https::Config {
            home: PathBuf::from(s("home")),
            identity_home: PathBuf::from(hs("identity_home").unwrap_or_else(|| s("home"))),
            api: hs("api"),
            domain: hs("domain"),
            tls_port: if tls == 0 {
                port.saturating_add(https::TLS_PORT_OFFSET)
            } else {
                tls
            },
            bind: Some(bind.clone()),
            cgnat: true,
        }
    });
    let cfg = hub::Config {
        bind,
        port,
        home: PathBuf::from(s("home")),
        mesh_key: std::env::var("BRAHMA_CLUSTER_KEY").ok(),
        node_id: req.get("node_id").and_then(Value::as_u64).unwrap_or(0) as u32,
        browser_dir: PathBuf::from(s("browser_dir")),
        version: s("version"),
        initial_timeout: hub::INITIAL_TIMEOUT,
        watch: hub::WATCH,
        https,
    };
    let source = Arc::new(EngineSource(Arc::downgrade(engine)));
    match Hub::start(cfg, source).await {
        Ok(h) => {
            let st = h.stats();
            *engine.devices.hub.write().unwrap() = Some(h);
            ok(st)
        }
        Err(e) => {
            log::error!("devices: {e}");
            json!({"ok": false, "error": e})
        }
    }
}

fn ok(mut v: Value) -> Value {
    v["ok"] = json!(true);
    v
}
