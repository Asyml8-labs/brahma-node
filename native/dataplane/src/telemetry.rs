// SPDX-License-Identifier: AGPL-3.0-only
//! What a node reports about itself: the coordinator's `node_report`, the `telemetry` op, and the
//! trimmed views a federated peer gets.
//!
//! The report is assembled here from the parts only the Python node still knows (its engine and
//! model counters, routing, caches, generate and senses announcements, the hexastore counters,
//! versions and refusals: plain JSON, [`assemble`]) and the host facts this code measures itself
//! (process id, peak RSS, CPU time, logical CPUs, OS: [`host`]). The node assembles its report
//! in process (`brahma._native.telemetry_report`) and pushes it to brahma-expertd, which keeps
//! the last one, overlays its own counters (control `status`) and serves it:
//!
//! * control `telemetry_push` `{"report", "trusted": [node ids]}`: the node's last report, and the
//!   members privacy.Trust trusts (who gets the trusted peer view). On a coordinator the report is
//!   also this node's entry in the members' reports (coordinator.rs `report`).
//! * control `telemetry` `{"view": "full" | "peer" | "untrusted"}` -> the report in that view.
//! * Control `telemetry` on the federation port (server.rs): the peer view for a session whose
//!   key the owner trusts and whose node id is a trusted member, else the untrusted view. On the
//!   LAN the op reaches the node, which answers with a fresh full report (assembled here too).
//! * Control `node_report` `{node_id, telemetry}` on a coordinator's ports (server.rs): a member's
//!   report, cleaned ([`clean`]) and kept for `coord_telemetry` (plasticity) and `coord_reports`.
//!
//! Views. A federated peer (the telemetry op over a session, or a node_report to a far
//! coordinator) gets [`peer_view`]: no pid, no network calibration report (interfaces, LAN
//! address, gateway: `network` is null, `net` is the compact figures as in the peer record), no
//! audio device names, no addresses of refused peers, and of the public-pool status only its key,
//! record count, verification and provider and seed counts. A session peer this node does not
//! trust gets [`untrusted_view`]: only [`UNTRUSTED`] (what this node is and what it hosts), the
//! federation key and the verification switch and release. Not which experts fired, in what
//! order, how many tokens were read or written, latencies, cache, route or prompt-reader counters,
//! or load over time: polled during a private chat, those describe the chat, and private
//! requests never leave the trusted set.

use std::collections::HashSet;
use std::sync::{Mutex, RwLock};

use serde_json::{json, Map, Value};

use crate::placement::py_round;

/// What a session peer this node does not trust gets (besides the federation key and the
/// verification switch and release).
pub const UNTRUSTED: [&str; 21] = [
    "node_id",
    "board",
    "tier",
    "capacity",
    "emulated",
    "ram_gb",
    "label",
    "status",
    "cores",
    "max_queue_depth",
    "max_ram_experts",
    "hosted",
    "kernel",
    "net",
    "public",
    "vertex_compute",
    "software",
    "protocol",
    "refused_peers",
    "generate",
    "geo",
];

/// A node's statuses the plasticity loop acts on; any other reported status is cleaned to null.
pub const NODE_STATUSES: [&str; 2] = ["ACTIVE", "HIBERNATING"];
/// Longest string kept from a peer's report (characters).
pub const TELEMETRY_STR: usize = 200;
/// Most entries kept of each object or list in a peer's report.
pub const TELEMETRY_ITEMS: usize = 4096;
/// Deepest nesting kept from a peer's report.
pub const TELEMETRY_DEPTH: usize = 6;
/// Calls per expert kept from a peer's `by_board`.
pub const BY_BOARD_ITEMS: usize = 16;

/// The keys of expertd's `status` a report's `performance.data_plane.expertd` carries.
pub const EXPERTD_STATUS: [&str; 15] = [
    "hosted",
    "served",
    "not_hosted",
    "overloaded",
    "refused",
    "bridged",
    "threads",
    "busy_s",
    "compute",
    "resident_mb",
    "threads_alive",
    "panics",
    "federation",
    "public",
    "relay",
];

// -- host facts ------------------------------------------------------------------------------

/// What this process measures about itself and its machine: pid, peak resident set (MB), CPU
/// time (user + system, s), logical CPUs, OS and architecture.
pub fn host() -> Value {
    let (rss_mb, cpu_s) = usage();
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    json!({
        "pid": std::process::id(),
        "rss_mb": rss_mb.map(|m| py_round(m, 0) as i64),
        "host": {"os": std::env::consts::OS, "arch": std::env::consts::ARCH, "logical_cpus": cpus,
                 "cpu_s": cpu_s.map(|s| py_round(s, 2))},
        "native_version": crate::VERSION,
    })
}

/// (peak RSS in MB, CPU seconds) of this process.
#[cfg(unix)]
fn usage() -> (Option<f64>, Option<f64>) {
    // SAFETY: getrusage writes the struct it is given; a zeroed rusage is a valid value.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
        return (None, None);
    }
    let max = u.ru_maxrss as f64; // bytes on macOS, KiB elsewhere
    let mb = if cfg!(target_os = "macos") {
        max / 1048576.0
    } else {
        max / 1024.0
    };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    (Some(mb), Some(tv(u.ru_utime) + tv(u.ru_stime)))
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    pub struct MemoryCounters {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set_size: usize,
        pub working_set_size: usize,
        pub quota_peak_paged_pool_usage: usize,
        pub quota_paged_pool_usage: usize,
        pub quota_peak_non_paged_pool_usage: usize,
        pub quota_non_paged_pool_usage: usize,
        pub pagefile_usage: usize,
        pub peak_pagefile_usage: usize,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub struct FileTime {
        pub low: u32,
        pub high: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn K32GetProcessMemoryInfo(p: *mut c_void, c: *mut MemoryCounters, cb: u32) -> i32;
        pub fn GetProcessTimes(
            p: *mut c_void,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
}

/// (peak working set in MB, CPU seconds) of this process: Windows' counterparts of ru_maxrss
/// and ru_utime + ru_stime.
#[cfg(windows)]
fn usage() -> (Option<f64>, Option<f64>) {
    let mut c = win::MemoryCounters {
        cb: std::mem::size_of::<win::MemoryCounters>() as u32,
        ..Default::default()
    };
    let mut t = [win::FileTime::default(); 4];
    // SAFETY: the pseudo-handle of this process, and pointers to structs of the sizes given.
    unsafe {
        let p = win::GetCurrentProcess();
        let rss = (win::K32GetProcessMemoryInfo(p, &mut c, c.cb) != 0)
            .then(|| c.peak_working_set_size as f64 / 1048576.0);
        let [a, b, k, u] = &mut t;
        let cpu = (win::GetProcessTimes(p, a, b, k, u) != 0).then(|| {
            let s = |f: &win::FileTime| ((f.high as u64) << 32 | f.low as u64) as f64 / 1e7;
            s(k) + s(u)
        });
        (rss, cpu)
    }
}

#[cfg(not(any(unix, windows)))]
fn usage() -> (Option<f64>, Option<f64>) {
    (None, None)
}

// -- assembly ----------------------------------------------------------------------------------

fn f(v: Option<&Value>) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(0.0)
}

fn floats(v: Option<&Value>) -> Vec<f64> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}

/// Per expert over the window: calls, mean concurrent requests (busy, Little's law), calls by
/// caller board and backpressure rejections. -> (the stats, the summed service time).
fn expert_stats(calls: Option<&Value>, rejects: Option<&Value>, window: f64) -> (Value, f64) {
    struct S {
        calls: u64,
        busy: f64,
        by_board: Map<String, Value>,
        rejects: u64,
    }
    let mut per: std::collections::BTreeMap<String, S> = Default::default();
    let new = || S {
        calls: 0,
        busy: 0.0,
        by_board: Map::new(),
        rejects: 0,
    };
    let mut total = 0.0;
    for c in calls.and_then(Value::as_array).into_iter().flatten() {
        // [t, expert, caller board, service s]
        let (Some(eid), board, svc) = (c.get(1).and_then(Value::as_str), c.get(2), f(c.get(3)))
        else {
            continue;
        };
        let s = per.entry(eid.to_string()).or_insert_with(new);
        s.calls += 1;
        s.busy += svc;
        let b = match board {
            Some(Value::String(b)) => b.clone(),
            Some(b) => b.to_string(),
            None => "null".into(),
        };
        let n = s.by_board.get(&b).and_then(Value::as_u64).unwrap_or(0);
        s.by_board.insert(b, json!(n + 1));
        total += svc;
    }
    for r in rejects.and_then(Value::as_array).into_iter().flatten() {
        if let Some(eid) = r.get(1).and_then(Value::as_str) {
            per.entry(eid.to_string()).or_insert_with(new).rejects += 1;
        }
    }
    let out: Map<String, Value> = per
        .into_iter()
        .map(|(eid, s)| {
            let mut o = json!({"calls": s.calls, "busy": py_round(s.busy / window, 3),
                               "by_board": s.by_board});
            if s.rejects > 0 {
                o["rejects"] = json!(s.rejects);
            }
            (eid, o)
        })
        .collect();
    (Value::Object(out), total)
}

/// `Router.route_shape()` (`[[copies, routes], ...], no_near_copy, [[expert, hosts], ...]`) as
/// the report shows it: cached routes by copy count, how many have no near copy, and examples.
fn route_shape(v: &Value) -> Value {
    let by: Map<String, Value> = v
        .get(0)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|p| Some((p.get(0)?.to_string(), p.get(1)?.clone())))
        .collect();
    json!({"by_copies": by,
           "no_near_copy": v.get(1).cloned().unwrap_or(json!(0)),
           "examples": v.get(2).cloned().unwrap_or_else(|| json!([]))})
}

/// The node's report from what it pushes and this process's [`host`] facts at `now` (unix s).
///
/// Input-only parts: `calls` (`[t, expert, caller board, service s]` in the window), `rejects`
/// (`[t, expert]`), `window_s`, `last_active` (unix s), `token_latency` (s), `int4_errors`, and
/// under `performance.routing`, `live` (`{host: {"ms", "samples"}}`, the calls this node timed)
/// and `routes` (`[by_copies, no_near_copy, examples]`). Everything else is the node's own
/// figures and goes into the report as it came.
pub fn assemble(parts: &Value, host: &Value, now: f64) -> Value {
    let mut t = match parts {
        Value::Object(m) => m.clone(),
        _ => Map::new(),
    };
    let window = f(parts.get("window_s"));
    let window = if window > 0.0 { window } else { 1.0 };
    let (experts, busy) = expert_stats(parts.get("calls"), parts.get("rejects"), window);
    let cores = f(parts.get("cores"));
    let mut lat = floats(parts.get("token_latency"));
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |q: f64| -> Value {
        if lat.is_empty() {
            return Value::Null;
        }
        let i = ((lat.len() as f64 * q) as usize).min(lat.len() - 1);
        json!(py_round(lat[i] * 1e3, 2))
    };
    let mae = floats(parts.get("int4_errors"));
    for k in [
        "calls",
        "rejects",
        "window_s",
        "last_active",
        "token_latency",
        "int4_errors",
    ] {
        t.remove(k);
    }
    t.insert("experts".into(), experts);
    t.insert("busy".into(), json!(py_round(busy / window, 3)));
    t.insert(
        "pressure".into(),
        json!(py_round(
            busy / window / if cores > 0.0 { cores } else { 1.0 },
            3
        )),
    );
    if let Some(a) = parts.get("last_active").and_then(Value::as_f64) {
        t.insert("idle_s".into(), json!(py_round(now - a, 1)));
    }
    t.insert("token_p50_ms".into(), pct(0.5));
    t.insert("token_p95_ms".into(), pct(0.95));
    t.insert(
        "int4_mae".into(),
        if mae.is_empty() {
            Value::Null
        } else {
            json!(py_round(mae.iter().sum::<f64>() / mae.len() as f64, 4))
        },
    );
    if let Some(r) = t
        .get_mut("performance")
        .and_then(|p| p.get_mut("routing"))
        .and_then(Value::as_object_mut)
    {
        if let Some(live) = r.remove("live") {
            let (mut ms, mut n) = (Map::new(), Map::new());
            for (h, s) in live.as_object().into_iter().flatten() {
                ms.insert(h.clone(), s.get("ms").cloned().unwrap_or(Value::Null));
                n.insert(h.clone(), s.get("samples").cloned().unwrap_or(Value::Null));
            }
            r.insert("call_ms".into(), Value::Object(ms));
            r.insert("calls_by_host".into(), Value::Object(n));
        }
        if let Some(shape) = r.remove("routes") {
            r.insert("routes".into(), route_shape(&shape));
        }
    }
    if let Value::Object(h) = host {
        for (k, v) in h {
            t.insert(k.clone(), v.clone());
        }
    }
    Value::Object(t)
}

// -- views -------------------------------------------------------------------------------------

/// The report for a federated peer (a session the owner trusts, or a node_report to a far
/// coordinator): no pid, no network calibration report, no audio device names, no addresses of
/// refused peers, and only the public pool's key and counts.
pub fn peer_view(t: &Value) -> Value {
    let mut t = match t {
        Value::Object(m) => m.clone(),
        _ => Map::new(),
    };
    t.remove("pid");
    t.insert("network".into(), Value::Null);
    if let Some(Value::Object(s)) = t.get_mut("senses") {
        s.remove("devices");
    }
    let refused: Vec<Value> = t
        .get("refused_peers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|r| keep(r, &["node_id", "protocol", "software", "reason"]))
        .collect();
    t.insert("refused_peers".into(), Value::Array(refused));
    if let Some(p @ Value::Object(_)) = t.get_mut("public") {
        *p = keep(
            p,
            &[
                "key",
                "records",
                "verified",
                "provider_entries",
                "seed_node",
            ],
        );
    }
    Value::Object(t)
}

/// `v`'s entries named in `keys` (an empty object when `v` is not one).
fn keep(v: &Value, keys: &[&str]) -> Value {
    let m: Map<String, Value> = v
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| keys.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Value::Object(m)
}

/// The peer view cut to [`UNTRUSTED`], for a session peer this node does not trust.
pub fn untrusted_view(t: &Value) -> Value {
    let p = peer_view(t);
    let mut out: Map<String, Value> = p
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| UNTRUSTED.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let fed = match p.get("federation") {
        Some(f @ Value::Object(_)) => json!({"key": f.get("key").cloned().unwrap_or(Value::Null)}),
        _ => Value::Null,
    };
    let ver = match p.get("verification") {
        Some(v @ Value::Object(_)) => json!({"on": v.get("on").cloned().unwrap_or(Value::Null),
                                            "release": v.get("release").cloned().unwrap_or(Value::Null)}),
        _ => Value::Null,
    };
    out.insert("federation".into(), fed);
    out.insert("verification".into(), ver);
    Value::Object(out)
}

/// The report in `view`: "full", "peer" or "untrusted"; None for another name.
pub fn view(t: &Value, view: &str) -> Option<Value> {
    match view {
        "full" => Some(t.clone()),
        "peer" => Some(peer_view(t)),
        "untrusted" => Some(untrusted_view(t)),
        _ => None,
    }
}

// -- a peer's report on the coordinator ----------------------------------------------------------

fn clean_value(v: &Value, depth: usize) -> Value {
    match v {
        Value::Null | Value::Bool(_) => v.clone(),
        Value::Number(n) => match n.as_f64() {
            Some(x) if x.is_finite() && x.abs() < 1e15 => v.clone(),
            _ => Value::Null,
        },
        Value::String(s) => Value::String(s.chars().take(TELEMETRY_STR).collect()),
        _ if depth >= TELEMETRY_DEPTH => Value::Null,
        Value::Object(m) => Value::Object(
            m.iter()
                .take(TELEMETRY_ITEMS)
                .map(|(k, x)| {
                    (
                        k.chars().take(TELEMETRY_STR).collect(),
                        clean_value(x, depth + 1),
                    )
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(
            a.iter()
                .take(TELEMETRY_ITEMS)
                .map(|x| clean_value(x, depth + 1))
                .collect(),
        ),
    }
}

/// A finite number clamped to [0, 1e12]; 0 for anything else (bools included).
fn num(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => match n.as_f64() {
            Some(x) if x.is_finite() => x.clamp(0.0, 1e12),
            _ => 0.0,
        },
        _ => 0.0,
    }
}

/// A report from a peer, as the plasticity loop and the pages may read it. A federated member
/// reports whatever it likes, so only well-formed values stay: finite bounded numbers, short
/// strings, bounded containers, a known status, and per-expert stats in the shape [`assemble`]
/// makes. A peer's process id is dropped (never acted on).
pub fn clean(t: &Value) -> Value {
    let Value::Object(src) = t else {
        return json!({});
    };
    let Value::Object(mut out) = clean_value(t, 0) else {
        return json!({});
    };
    out.remove("pid");
    let status = out
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| NODE_STATUSES.contains(s))
        .map(str::to_string);
    out.insert("status".into(), json!(status));
    for k in [
        "busy", "pressure", "idle_s", "inflight", "served", "rejected",
    ] {
        let x = num(out.get(k));
        out.insert(k.into(), json!(x));
    }
    if !out.get("resident").is_some_and(Value::is_array) {
        out.insert("resident".into(), json!([]));
    }
    let mut experts = Map::new();
    for (eid, s) in src
        .get("experts")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        if crate::store::check_expert_id(eid).is_err() || !s.is_object() {
            continue;
        }
        let by_board: Map<String, Value> = s
            .get("by_board")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .take(BY_BOARD_ITEMS)
            .filter_map(|(b, n)| {
                let digits = b.trim_start_matches('-');
                if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
                    return None;
                }
                let b: i64 = b.parse().ok()?;
                Some((b.to_string(), json!(num(Some(n)) as i64)))
            })
            .collect();
        experts.insert(
            eid.clone(),
            json!({"calls": num(s.get("calls")) as i64, "busy": num(s.get("busy")),
                   "rejects": num(s.get("rejects")) as i64, "by_board": by_board}),
        );
        if experts.len() >= TELEMETRY_ITEMS {
            break;
        }
    }
    out.insert("experts".into(), Value::Object(experts));
    let hosted: Vec<Value> = src
        .get("hosted")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .take(TELEMETRY_ITEMS)
                .filter(|h| h.is_string())
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    out.insert("hosted".into(), Value::Array(hosted));
    Value::Object(out)
}

// -- brahma-expertd's copy -----------------------------------------------------------------------

/// The node's last report and whom it trusts, as brahma-expertd keeps them.
#[derive(Default)]
pub struct Telemetry {
    report: Mutex<Option<Value>>,
    trusted: RwLock<HashSet<i64>>,
}

impl Telemetry {
    /// Keep the node's report and the members it trusts.
    pub fn push(&self, report: Value, trusted: HashSet<i64>) {
        *self.report.lock().unwrap() = Some(report);
        *self.trusted.write().unwrap() = trusted;
    }

    /// Whether a federated session from `node` gets the trusted peer view.
    pub fn trusts(&self, node: i64) -> bool {
        self.trusted.read().unwrap().contains(&node)
    }

    /// The node's last report with this process's counters (`status`) brought up to date, or
    /// None before the node's first push.
    pub fn report(&self, status: &Value, public: Value, relay: Value) -> Option<Value> {
        let mut t = self.report.lock().unwrap().clone()?;
        if let Some(x) = t
            .get_mut("performance")
            .and_then(|p| p.get_mut("data_plane"))
            .and_then(|d| d.get_mut("expertd"))
            .and_then(Value::as_object_mut)
        {
            for k in EXPERTD_STATUS {
                if let Some(v) = status.get(k) {
                    x.insert(k.into(), v.clone());
                }
            }
        }
        if let Value::Object(m) = &mut t {
            if !matches!(m.get("public"), None | Some(Value::Null)) {
                m.insert("public".into(), public);
            }
            m.insert("relay".into(), relay);
        }
        Some(t)
    }
}

/// The node's report as this process serves it (`Telemetry::report` with its own counters).
pub fn served(engine: &crate::server::Engine) -> Option<Value> {
    let m = &engine.membership;
    let status = crate::control::status(engine);
    engine
        .telemetry
        .report(&status, m.public_status(), m.relay_status())
}

/// Control ops (control.rs): `telemetry_push`, `telemetry`. None for any other op.
pub fn handle(engine: &crate::server::Engine, op: &str, req: &Value) -> Option<Value> {
    match op {
        "telemetry_push" => {
            let Some(report) = req.get("report").filter(|r| r.is_object()) else {
                return Some(json!({"ok": false, "error": "telemetry_push: no report"}));
            };
            let trusted = req
                .get("trusted")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default();
            engine.telemetry.push(report.clone(), trusted);
            if let Some(c) = engine.coordinator() {
                c.report(c.node_id, report.clone());
            }
            Some(json!({"ok": true}))
        }
        "telemetry" => {
            let name = req.get("view").and_then(Value::as_str).unwrap_or("full");
            Some(match served(engine) {
                None => json!({"ok": false, "error": "the node has not reported yet"}),
                Some(t) => match view(&t, name) {
                    Some(v) => json!({"ok": true, "telemetry": v}),
                    None => json!({"ok": false, "error": format!("no telemetry view {name:?}")}),
                },
            })
        }
        _ => None,
    }
}

/// The Control `telemetry` op from a caller on the federation port, answered from the last push:
/// the peer view for `session` when the owner trusts its key and the node trusts its node id,
/// else the untrusted view. (On the LAN the op goes to the node, which assembles a fresh full
/// report with telemetry_report: the operator and the dashboard read it right after acting.)
pub fn answer(
    engine: &crate::server::Engine,
    session: Option<&crate::server::Session>,
) -> Result<Value, String> {
    let t = served(engine).ok_or("the node has not reported yet")?;
    let trusted = session.is_some_and(|s| s.trusted && engine.telemetry.trusts(s.node_id.into()));
    Ok(if trusted {
        peer_view(&t)
    } else {
        untrusted_view(&t)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Value {
        json!({"node_id": 3, "board": 1, "tier": "laptop", "capacity": 1.0, "status": "ACTIVE",
               "hosted": ["L0.E0"], "software": "1.0", "protocol": "1.0", "pid": 1, "network": null,
               "net": {}, "refused_peers": [], "experts": {"L0.E1": {"calls": 9}},
               "resident": ["L0.E1", "L0.E0"], "busy": 0.4, "inflight": 2, "tokens_generated": 17,
               "tokens_prefilled": 431, "token_p50_ms": 12.0, "expert_calls": 99, "lru": {"hits": 3},
               "routing": {"cached": 4}, "hedging": {}, "vertex_shard": {"calls": 2},
               "performance": {"prefix_cache": {"longest": 431}, "prompt_reader": {"tokens": 431}},
               "federation": {"key": "k3", "peers": [9], "rejected": 0},
               "verification": {"on": true, "checks": 5, "release": "d1", "refused": 0}})
    }

    #[test]
    fn untrusted_peers_get_no_request_activity() {
        // polled during a private chat, per-expert calls, the resident order, token counts and the
        // cache and reader counters would describe that chat to a peer outside the trusted set
        let t = untrusted_view(&full());
        for gone in [
            "experts",
            "resident",
            "busy",
            "inflight",
            "tokens_generated",
            "tokens_prefilled",
            "token_p50_ms",
            "expert_calls",
            "lru",
            "routing",
            "hedging",
            "vertex_shard",
            "performance",
            "pid",
            "network",
        ] {
            assert!(t.get(gone).is_none(), "{gone}");
        }
        assert_eq!(t["hosted"], json!(["L0.E0"]));
        assert_eq!(t["node_id"], json!(3));
        assert_eq!(t["status"], json!("ACTIVE"));
        assert_eq!(t["federation"], json!({"key": "k3"}));
        assert_eq!(t["verification"], json!({"on": true, "release": "d1"}));
        assert!(!t.to_string().contains("431"));
        let keys: HashSet<&str> = t.as_object().unwrap().keys().map(String::as_str).collect();
        let allowed: HashSet<&str> = UNTRUSTED
            .iter()
            .copied()
            .chain(["federation", "verification"])
            .collect();
        assert!(keys.is_subset(&allowed), "{keys:?}");
        // no federation or verification part: null, not left out
        let bare = untrusted_view(&json!({"node_id": 1}));
        assert_eq!(bare["federation"], Value::Null);
        assert_eq!(bare["verification"], Value::Null);
    }

    #[test]
    fn peer_view_leaves_out_devices_network_pid_and_peer_hosts() {
        let network =
            json!({"links": [{"name": "en0", "addr": "192.168.1.5", "gateway": "192.168.1.1"}]});
        let full = json!({"node_id": 3, "pid": 4242, "network": network, "net": {"up_mbps": 9},
                          "senses": {"stt": true, "devices": {"input": "Sunil's AirPods"}},
                          "refused_peers": [{"node_id": 9, "host": "10.0.0.9", "reason": "protocol"},
                                            {"peer": "1.2.3.4:5", "reason": "x"}],
                          "public": {"key": "k", "records": 3, "relays": ["KEY@5.6.7.8:47103"]},
                          "hosted": ["L0.E0"]});
        let t = peer_view(&full);
        let blob = t.to_string();
        for leak in [
            "4242", "192.168", "AirPods", "10.0.0.9", "1.2.3.4", "5.6.7.8",
        ] {
            assert!(!blob.contains(leak), "{leak}");
        }
        assert_eq!(t["hosted"], json!(["L0.E0"]));
        assert_eq!(t["senses"], json!({"stt": true}));
        assert_eq!(t["net"], json!({"up_mbps": 9}));
        assert_eq!(t["network"], Value::Null);
        assert_eq!(
            t["refused_peers"],
            json!([{"node_id": 9, "reason": "protocol"}, {"reason": "x"}])
        );
        assert_eq!(t["public"], json!({"key": "k", "records": 3}));
        assert_eq!(full["pid"], json!(4242));
        assert_eq!(view(&full, "full"), Some(full.clone()));
        assert_eq!(view(&full, "bogus"), None);
    }

    #[test]
    fn telemetry_from_a_peer_is_cleaned() {
        let mut nested = json!({"g": 1});
        for k in ["f", "e", "d", "c", "b", "a"] {
            nested = json!({k: nested});
        }
        let t = clean(&json!({
            "status": "<img src=x onerror=alert(1)>", "busy": 1e300, "served": 5e11, "pressure": "high",
            "label": "x".repeat(5000), "pid": 1,
            "experts": {"L1.E2": {"calls": 1e30, "busy": -3, "by_board": {"1": 3, "evil": 9, "-2": 1}},
                        "<b>": {"calls": 5}, "L0.E0": "not a dict", "../x": {"calls": 1}},
            "hosted": ["L1.E2", 7], "nested": nested}));
        assert_eq!(t["status"], Value::Null);
        assert_eq!(t["busy"], json!(0.0)); // past 1e15 (inf and nan never parse as JSON): 0
        assert_eq!(t["served"], json!(5e11));
        assert_eq!(t["pressure"], json!(0.0));
        assert_eq!(t["label"].as_str().unwrap().len(), TELEMETRY_STR);
        assert!(t.get("pid").is_none()); // a peer's word about a process id is never acted on
        let experts = t["experts"].as_object().unwrap();
        assert_eq!(experts.keys().collect::<Vec<_>>(), ["L1.E2"]);
        let e = &experts["L1.E2"];
        assert_eq!(e["by_board"], json!({"1": 3, "-2": 1}));
        assert_eq!(e["busy"], json!(0.0));
        assert_eq!(e["calls"], json!(1_000_000_000_000i64));
        assert_eq!(t["hosted"], json!(["L1.E2"]));
        assert_eq!(t["resident"], json!([]));
        // past the depth limit: null
        assert_eq!(t["nested"]["a"]["b"]["c"]["d"]["e"], Value::Null);
        assert_eq!(clean(&json!("nope")), json!({}));
        assert_eq!(
            clean(&json!({"status": "ACTIVE"}))["status"],
            json!("ACTIVE")
        );
        assert_eq!(clean(&json!({"n": 1e16}))["n"], Value::Null);
        assert!(serde_json::to_string(&t).is_ok());
    }

    #[test]
    fn the_report_is_assembled_from_the_nodes_parts_and_this_process() {
        let now = 1000.0;
        let parts = json!({
            "node_id": 2, "cores": 4, "window_s": 2.0, "last_active": 990.04,
            "calls": [[999.0, "L0.E1", 1, 0.5], [999.5, "L0.E1", 2, 0.25], [999.9, "L1.E0", 1, 1.0]],
            "rejects": [[999.0, "L1.E0"], [999.1, "L2.E2"]],
            "token_latency": [0.010, 0.030, 0.020, 0.040], "int4_errors": [0.001, 0.002],
            "performance": {"routing": {"live": {"5": {"ms": 3.5, "samples": 7}},
                                        "routes": [[[2, 4], [1, 3]], 1, [["L0.E1", [5, 6]]]], "far_ms": 0.0}},
            "devices": null});
        let t = assemble(&parts, &host(), now);
        for gone in [
            "calls",
            "rejects",
            "window_s",
            "last_active",
            "token_latency",
            "int4_errors",
        ] {
            assert!(t.get(gone).is_none(), "{gone}");
        }
        assert_eq!(
            t["experts"]["L0.E1"],
            json!({"calls": 2, "busy": 0.375, "by_board": {"1": 1, "2": 1}})
        );
        assert_eq!(
            t["experts"]["L1.E0"],
            json!({"calls": 1, "busy": 0.5, "by_board": {"1": 1}, "rejects": 1})
        );
        assert_eq!(
            t["experts"]["L2.E2"],
            json!({"calls": 0, "busy": 0.0, "by_board": {}, "rejects": 1})
        );
        assert_eq!(t["busy"], json!(0.875));
        assert_eq!(t["pressure"], json!(0.219));
        assert_eq!(t["idle_s"], json!(10.0));
        assert_eq!(t["token_p50_ms"], json!(30.0));
        assert_eq!(t["token_p95_ms"], json!(40.0));
        assert_eq!(t["int4_mae"], json!(0.0015));
        let r = &t["performance"]["routing"];
        assert_eq!(r["call_ms"], json!({"5": 3.5}));
        assert_eq!(r["calls_by_host"], json!({"5": 7}));
        assert!(r.get("live").is_none());
        assert_eq!(
            r["routes"],
            json!({"by_copies": {"1": 3, "2": 4}, "no_near_copy": 1, "examples": [["L0.E1", [5, 6]]]})
        );
        assert_eq!(t["pid"], json!(std::process::id()));
        assert!(t["rss_mb"].as_i64().unwrap() > 0);
        assert!(t["host"]["logical_cpus"].as_u64().unwrap() >= 1);
        assert_eq!(t["host"]["os"], json!(std::env::consts::OS));
        assert_eq!(t["devices"], Value::Null);
        // no samples: null figures, and no division by a window or core count of zero
        let t = assemble(&json!({"cores": 0, "window_s": 0}), &json!({}), now);
        assert_eq!(t["token_p50_ms"], Value::Null);
        assert_eq!(t["int4_mae"], Value::Null);
        assert_eq!(t["pressure"], json!(0.0));
        assert!(t.get("idle_s").is_none());
    }

    #[test]
    fn peers_get_the_view_their_session_and_the_nodes_trust_allow() {
        use crate::server::{Engine, Session};
        let engine = Engine::new(
            crate::pool::Pool::new(1, 4),
            std::sync::Arc::new(crate::compute::Reference),
            None,
        );
        let session = |node_id, trusted| Session {
            expires: f64::MAX,
            node_id,
            trusted,
            key: "ab".into(),
        };
        assert!(answer(&engine, None).is_err()); // nothing pushed yet
        let r = handle(
            &engine,
            "telemetry_push",
            &json!({"report": full(), "trusted": [7]}),
        );
        assert_eq!(r, Some(json!({"ok": true})));
        assert_eq!(
            handle(&engine, "telemetry_push", &json!({"report": 3}))
                .unwrap()
                .get("ok"),
            Some(&json!(false))
        );
        let peer = answer(&engine, Some(&session(7, true))).unwrap();
        assert!(peer.get("pid").is_none() && peer.get("experts").is_some());
        // the owner trusts the key but the node does not trust the member, or the reverse, or no
        // session at all (an open op): the untrusted view
        for s in [Some(session(8, true)), Some(session(7, false)), None] {
            let t = answer(&engine, s.as_ref()).unwrap();
            assert!(t.get("experts").is_none() && t.get("performance").is_none());
            assert_eq!(t["hosted"], json!(["L0.E0"]));
        }
        let v = handle(&engine, "telemetry", &json!({"view": "untrusted"})).unwrap();
        assert!(v["telemetry"].get("resident").is_none());
        assert_eq!(
            handle(&engine, "telemetry", &json!({})).unwrap()["telemetry"]["pid"],
            json!(1)
        );
        assert_eq!(
            handle(&engine, "telemetry", &json!({"view": "x"})).unwrap()["ok"],
            json!(false)
        );
        assert!(handle(&engine, "status", &json!({})).is_none());
    }

    #[test]
    fn the_served_report_carries_this_processs_counters() {
        let tel = Telemetry::default();
        let st = json!({"served": 9, "bridged": 2, "uptime_s": 5.0});
        assert!(tel.report(&st, Value::Null, Value::Null).is_none());
        let r = json!({"node_id": 1, "public": null,
                       "performance": {"data_plane": {"expertd": {"served": 1, "restarts": 0}}}});
        tel.push(r, [4].into_iter().collect());
        let t = tel
            .report(&st, json!({"key": "k"}), json!({"listeners": 1}))
            .unwrap();
        assert_eq!(
            t["performance"]["data_plane"]["expertd"],
            json!({"served": 9, "bridged": 2, "restarts": 0})
        );
        assert_eq!(t["public"], Value::Null); // not in the public pool: stays null
        assert_eq!(t["relay"], json!({"listeners": 1}));
        assert!(tel.trusts(4) && !tel.trusts(5));
        tel.push(json!({"public": {"key": "old"}}), HashSet::new());
        let t = tel.report(&st, json!({"key": "k"}), Value::Null).unwrap();
        assert_eq!(t["public"], json!({"key": "k"}));
        assert!(!tel.trusts(4));
    }
}
