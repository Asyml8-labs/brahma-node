// SPDX-License-Identifier: AGPL-3.0-only
//! The mesh profile: the settings a node picks for the mesh it is in now, retuned as members join
//! and leave (docs/architecture.md, "Mesh profile").
//!
//! A mesh usually starts as one machine the owner talks to, and grows. Settings that suit one node
//! alone (one copy of each expert) are wrong for the mesh it grows into, where every chat still
//! enters at that first node. So each node decides, from its view of the members and their round
//! trips, which of three shapes it is in:
//!
//! * `alone`: no other member. One copy of each expert.
//! * `lan`: LAN members, all in this node's zone. One copy of each expert.
//! * `far`: some member is far: a federated peer whose handshake round trip is over --zone-rtt-ms
//!   (or was never measured), or a LAN member that declares another --zone. When a LAN member is
//!   far (another --zone), one copy of each expert per zone (--replica-zones spread), so a token
//!   node finds every expert in its own zone; federated peers never hold copies, so they add none.
//!
//! Only members that run this node's model count (`View::other` lists the rest): a member on
//! another model shares no experts and makes the mesh neither lan nor far.
//!
//! Only options left on auto follow the profile: --expert-replicas 0 and --replica-zones auto
//! (`auto_of`). Neither changes a reply: an extra copy is placed only where its host has room for
//! full-precision kernels (policy.rs `Policy::replica_targets`), and spread copies are made only
//! under --wire-policy auto or fp32, where every LAN link is exact.
//!
//! No flapping: a new profile is applied only after the mesh has called for it for a hold time,
//! HOLD_S, which doubles with each change in the last FLAP_WINDOW_S (up to 2**MAX_BACKOFF times).
//! A far peer stays far until its round trip drops under NEAR_SHARE of --zone-rtt-ms.
//!
//! Placement is not redone here. Joins and departures already move experts; a profile that wants
//! more copies starts the coordinator's top-up (`Applied::top_up`). Copies beyond what each expert
//! now wants (made while the mesh was far) are retired one per TICK_S through the coordinator's
//! `coord_retire_surplus` (`retire_due`), once the profile has wanted no extra copies for
//! RETIRE_AFTER_S, or at once from a host that holds more experts than its advertised room.
//!
//! This is the decision and its state machine; times are seconds on a monotonic clock, passed in.
//! The node applies the result (brahma._native.MeshProfile; node.py `_mesh_profile_update`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{json, Map, Value};

use crate::netplace::sane_ms;
use crate::placement::Zone;

/// A new profile is applied once the mesh has called for it this long...
pub const HOLD_S: f64 = 10.0;
/// ...doubled for each change applied within this window...
pub const FLAP_WINDOW_S: f64 = 600.0;
/// ...up to 2**MAX_BACKOFF times.
pub const MAX_BACKOFF: usize = 4;
/// A far peer is near again under this share of --zone-rtt-ms.
pub const NEAR_SHARE: f64 = 0.8;
/// --expert-replicas' range.
pub const MAX_REPLICAS: usize = 8;
/// Wire policies that are exact on every LAN link (quant.choose_encoding).
pub const EXACT_WIRES: [&str; 2] = ["auto", "fp32"];
/// Surplus copies are retired once the profile has wanted none for this long...
pub const RETIRE_AFTER_S: f64 = 1800.0;
/// ...one per tick (the node's loop).
pub const TICK_S: f64 = 2.0;
/// The settings the profile sets, and their auto values.
pub const SETTINGS: [&str; 2] = ["expert_replicas", "replica_zones"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Alone,
    Lan,
    Far,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Alone => "alone",
            Kind::Lan => "lan",
            Kind::Far => "far",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub kind: Kind,
    /// other members (of this model, not hibernating)
    pub peers: Vec<i64>,
    /// of those, the far ones
    pub far: Vec<i64>,
    /// zones that can hold copies: this node's and LAN peers'
    pub zones: usize,
    /// --expert-replicas under 0
    pub replicas: usize,
    /// --replica-zones under auto
    pub spread: bool,
}

impl Default for Profile {
    fn default() -> Self {
        Profile {
            kind: Kind::Alone,
            peers: Vec::new(),
            far: Vec::new(),
            zones: 1,
            replicas: 1,
            spread: false,
        }
    }
}

impl Profile {
    /// What applying this profile changes: not the peer lists, so LAN joins do not use up the
    /// hold's backoff.
    pub fn key(&self) -> (Kind, usize, bool) {
        (self.kind, self.replicas, self.spread)
    }

    pub fn to_json(&self) -> Value {
        json!({"kind": self.kind.name(), "peers": self.peers, "far": self.far, "zones": self.zones,
               "replicas": self.replicas, "spread": self.spread})
    }
}

/// What the decision reads of the node: its member table as it sees it (records keyed by node id)
/// and its settings.
#[derive(Clone, Debug, Default)]
pub struct View {
    pub me: i64,
    pub members: BTreeMap<i64, Value>,
    pub zone_rtt_ms: f64,
    pub wire_policy: String,
    /// members that run another model: they count for nothing here
    pub other: BTreeSet<i64>,
}

impl View {
    /// `{"me", "members": {id: record}, "zone_rtt_ms", "wire_policy", "other": [ids]}`.
    pub fn from_json(v: &Value) -> View {
        let members = v["members"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, m)| Some((k.parse().ok()?, m.clone())))
            .collect();
        View {
            me: v["me"].as_i64().unwrap_or(0),
            members,
            zone_rtt_ms: v["zone_rtt_ms"]
                .as_f64()
                .filter(|x| x.is_finite())
                .unwrap_or(5.0),
            wire_policy: v["wire_policy"].as_str().unwrap_or("auto").to_string(),
            other: v["other"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_i64)
                .collect(),
        }
    }
}

/// Python truthiness of a record field.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// A record's declared --zone (None when it declares none).
fn zone_label(m: &Value) -> Option<String> {
    let z = m.get("zone");
    truthy(z).then(|| match z {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => String::new(),
    })
}

/// A member's placement zone: its --zone, else its board (membership.zone_of).
fn zone_of(m: &Value) -> Zone {
    match zone_label(m) {
        Some(z) => Zone::Named(z),
        None => Zone::Board(int(m.get("board"))),
    }
}

/// A non-negative integer field, 0 for garbage.
fn int(v: Option<&Value>) -> i64 {
    let n = match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|x| x.is_finite()).map(|x| x as i64)),
        Some(Value::Bool(b)) => Some(*b as i64),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    };
    n.unwrap_or(0).max(0)
}

/// A federated peer past --zone-rtt-ms (unmeasured counts as far), with a band under it before it
/// is near again; a LAN member with another declared --zone.
fn is_far(m: &Value, mine: &Value, zone_rtt_ms: f64, was_far: bool) -> bool {
    if truthy(m.get("key")) {
        let share = if was_far { NEAR_SHARE } else { 1.0 };
        return sane_ms(m.get("rtt_ms")).map_or(true, |rtt| rtt > zone_rtt_ms * share);
    }
    zone_label(m) != zone_label(mine)
}

/// The profile for this membership view. `was_far`: peers far in the last decision (hysteresis).
pub fn decide(v: &View, was_far: &[i64]) -> Profile {
    let empty = Value::Null;
    let mine = v.members.get(&v.me).unwrap_or(&empty);
    let (mut peers, mut far) = (Vec::new(), Vec::new());
    for (&nid, m) in &v.members {
        if nid == v.me
            || v.other.contains(&nid)
            || m.get("status").and_then(Value::as_str) == Some("HIBERNATING")
        {
            continue;
        }
        peers.push(nid);
        if is_far(m, mine, v.zone_rtt_ms, was_far.contains(&nid)) {
            far.push(nid);
        }
    }
    if peers.is_empty() {
        return Profile::default();
    }
    let lan = |n: &i64| v.members.get(n).filter(|m| !truthy(m.get("key")));
    // zones that can hold a copy: federated peers never get one (policy.rs Policy::replica_room), so
    // a far federated peer alone would only double the copies on this LAN for nobody
    let zones = std::iter::once(&v.me)
        .chain(&peers)
        .filter_map(lan)
        .map(zone_of)
        .collect::<BTreeSet<Zone>>()
        .len();
    // only a far LAN member's zone can take copies: with far federated peers alone, extra LAN zones
    // (boards, when no --zone is given) are near, and a copy in each would only double the experts
    let lan_far = far.iter().any(|n| lan(n).is_some());
    let spread = lan_far && zones > 1 && EXACT_WIRES.contains(&v.wire_policy.as_str());
    Profile {
        kind: if far.is_empty() { Kind::Lan } else { Kind::Far },
        peers,
        far,
        zones,
        replicas: if spread { zones.min(MAX_REPLICAS) } else { 1 },
        spread,
    }
}

/// The settings the user left on auto, from the node's configuration (SETTINGS' fields).
pub fn auto_of(cfg: &Value) -> BTreeSet<String> {
    let is = |k: &str, want: &Value| cfg.get(k).is_some_and(|v| v == want);
    let mut out = BTreeSet::new();
    for (k, want) in [
        ("expert_replicas", json!(0)),
        ("replica_zones", json!("auto")),
    ] {
        if is(k, &want) {
            out.insert(k.to_string());
        }
    }
    out
}

/// A profile change that was applied.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    pub old: Profile,
    pub new: Profile,
    /// the profile wants more copies than before and the copies are on auto: the coordinator
    /// tops them up
    pub top_up: bool,
}

/// One node's profile: decided from its view on every view change and tick, applied with a hold.
#[derive(Clone, Debug)]
pub struct MeshProfile {
    /// what the user left on auto
    pub auto: BTreeSet<String>,
    pub current: Profile,
    /// the latest decision, applied or not (far hysteresis)
    pub last: Profile,
    pub pending: Option<Profile>,
    since: f64,
    /// when applied changes happened
    changes: VecDeque<f64>,
    pub applied: u64,
    /// when the applied profile last stopped wanting extra copies
    pub lan_since: Option<f64>,
    /// surplus copies retired
    pub retired: u64,
    retired_at: f64,
}

impl MeshProfile {
    /// The profile for the first view, applied at once.
    pub fn new(auto: BTreeSet<String>, view: &View, now: f64) -> Self {
        let mut p = MeshProfile {
            auto,
            current: Profile::default(),
            last: Profile::default(),
            pending: None,
            since: 0.0,
            changes: VecDeque::new(),
            applied: 0,
            lan_since: None,
            retired: 0,
            retired_at: f64::NEG_INFINITY,
        };
        p.last = decide(view, &[]);
        p.apply(p.last.clone(), true, now);
        p
    }

    /// The hold before a new profile applies: doubled for each change in the last FLAP_WINDOW_S.
    pub fn hold_s(&self, now: f64) -> f64 {
        let n = self
            .changes
            .iter()
            .filter(|t| now - **t <= FLAP_WINDOW_S)
            .count();
        HOLD_S * 2f64.powi(n.min(MAX_BACKOFF) as i32)
    }

    /// Decide again; apply when the new profile has held long enough. Some when one was applied.
    pub fn update(&mut self, view: &View, now: f64) -> Option<Applied> {
        while self
            .changes
            .front()
            .is_some_and(|t| now - t > FLAP_WINDOW_S)
        {
            self.changes.pop_front();
        }
        let want = decide(view, &self.last.far);
        self.last = want.clone();
        if want.key() == self.current.key() {
            // same settings (fresher peer lists)
            self.pending = None;
            self.current = want;
            return None;
        }
        if self.pending.as_ref().map(Profile::key) != Some(want.key()) {
            self.pending = Some(want.clone());
            self.since = now;
        }
        if now - self.since < self.hold_s(now) {
            return None;
        }
        let a = self.apply(want, false, now);
        self.changes.push_back(now);
        a
    }

    fn apply(&mut self, p: Profile, initial: bool, now: f64) -> Option<Applied> {
        let old = std::mem::replace(&mut self.current, p.clone());
        self.pending = None;
        if p.spread || p.replicas > 1 {
            // a far federated peer alone wants no extra copies
            self.lan_since = None;
        } else if old.spread || old.replicas > 1 || initial || self.lan_since.is_none() {
            self.lan_since = Some(now);
        }
        if initial {
            return None;
        }
        self.applied += 1;
        let more = p.replicas > old.replicas || (p.spread && !old.spread);
        let copies_auto =
            self.auto.contains("expert_replicas") || self.auto.contains("replica_zones");
        Some(Applied {
            top_up: more && copies_auto,
            old,
            new: p,
        })
    }

    /// The node's settings under the current profile, for those left on auto.
    pub fn settings(&self) -> Map<String, Value> {
        let p = &self.current;
        let mut out = Map::new();
        if self.auto.contains("expert_replicas") {
            out.insert("expert_replicas".into(), json!(p.replicas));
        }
        if self.auto.contains("replica_zones") {
            let z = if p.spread { "spread" } else { "same" };
            out.insert("replica_zones".into(), json!(z));
        }
        out
    }

    /// Whether to retire a surplus copy now: Some(settled) when one is due, where `settled` means
    /// the profile has wanted no extra copies for RETIRE_AFTER_S (any surplus copy), else only a
    /// copy on a host over its room goes. At most one per TICK_S and one at a time (`busy`: the
    /// last is still running); only while the profile sets --expert-replicas and `ready` (this
    /// node assigns experts).
    pub fn retire_due(&mut self, now: f64, ready: bool, busy: bool) -> Option<bool> {
        if !self.auto.contains("expert_replicas") || !ready || busy {
            return None;
        }
        if now - self.retired_at < TICK_S {
            return None;
        }
        // not while a change (far again?) is held
        let settled = !self.current.spread
            && self.pending.is_none()
            && self.lan_since.is_some_and(|t| now - t >= RETIRE_AFTER_S);
        self.retired_at = now;
        Some(settled)
    }

    /// A retire that was started completed.
    pub fn retired_one(&mut self) {
        self.retired += 1;
    }

    pub fn stats(&self, now: f64) -> Value {
        let p = &self.current;
        json!({"kind": p.kind.name(), "peers": p.peers.len(), "far": p.far, "zones": p.zones,
               "replicas": p.replicas,
               "spread": p.spread, "auto": self.auto, "applied": self.applied,
               "retired": self.retired, "pending": self.pending.as_ref().map(|p| p.kind.name()),
               "hold_s": self.hold_s(now)})
    }
}

#[cfg(test)]
#[path = "meshprofile_tests.rs"]
mod tests;
