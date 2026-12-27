// SPDX-License-Identifier: AGPL-3.0-only
//! Where experts live: the capacity-weighted consistent ring, rendezvous hashing and the
//! board-aware plan, with the network factors that weight a zone.
//!
//! A token waits, at every layer, for the slowest node holding one of that layer's chosen
//! experts, and the layers run in sequence. Hashing experts independently (the ring) means nearly
//! every layer touches a remote board, so nearly every layer pays the trunk round trip.
//! Board-aware placement keeps each layer inside one *zone* (a board, or the uplink tier), so all
//! of a layer's experts share one network distance from the token node:
//!
//! 1. zones get layers in proportion to capacity x locality bonus (token node's board 1.5x,
//!    uplink 1.2x, other boards 1.0x, internet 0.5x), by largest remainder;
//! 2. nearest zones take the first layers, so the mapping is deterministic;
//! 3. inside a zone each expert goes to a node by capacity-weighted rendezvous hashing, so adding
//!    or removing a node only moves that node's share.
//!
//! Federated peers are zones of their own, keyed by the zone in their record. Network calibration
//! scales an internet zone's bonus: x (50 ms / its round trip), clamped to 0.25..2, and
//! x (bandwidth / 10 MB/s), clamped to 0.25..1, both snapped to powers of sqrt(2) so measurement
//! noise does not re-plan. The factors are per member (the zone label is self-declared): the round
//! trip this node measured at the handshake, and the smaller of this node's own uplink and the
//! member's claim. LAN boards keep their fixed bonuses.
//!
//! Links that change: `link_factor` scales a zone's weight (1.0 at its normal, down to 0.25), so a
//! zone whose link degrades gives layers to the others. Link factors never give a zone more layers
//! than its members' RAM holds (`max_experts`) beyond what it had, and with encoding classes (zone
//! -> the wire encoding the token node reaches it with) no layer changes encoding because of them.
//!
//! The arithmetic follows the node's Python where it was first written (float sums with Python's
//! compensated `sum`, `round` half to even), so every coordinator places the same way.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::net::IpAddr;

use serde_json::{json, Value};

use crate::blake2b::stable_hash64;

pub const SERVER_BOARD: i64 = 0;
const INTRA_BOARD_LATENCY_S: f64 = 0.001;
const INTER_BOARD_LATENCY_S: f64 = 0.005;
const SERVER_UPLINK_LATENCY_S: f64 = 0.002;
/// planning value when no round trip is measured
pub const INTERNET_RTT_MS: f64 = 50.0;
const MIN_MS: f64 = 0.01;
const MAX_MS: f64 = 10_000.0;
/// below this (80 Mbit/s) a zone's weight shrinks with its bandwidth
const BW_REF_MB_S: f64 = 10.0;
const RTT_FACTOR: (f64, f64) = (0.25, 2.0);
const BW_FACTOR: (f64, f64) = (0.25, 1.0);

// -- Python's float arithmetic ---------------------------------------------------------------

/// Python's `sum` of floats (3.12+): Neumaier's compensated summation, left to right.
pub fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut f, mut c) = (0.0f64, 0.0f64);
    for x in xs {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// Python's `round(x, n)`: the decimal rounding of the exact value, read back.
pub fn py_round(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.n$}").parse().unwrap_or(x)
}

/// `(stable_hash64(key) + 1) / 2**64`: a uniform draw in (0, 1].
pub fn unit(key: &str) -> f64 {
    ((stable_hash64(key) as u128 + 1) as f64) / 18446744073709551616.0
}

// -- the consistent ring -----------------------------------------------------------------

/// The consistent ring (hashring.rs): placement reads the same ring the node builds.
pub use crate::hashring::HashRing as Ring;

/// Capacity-weighted rendezvous hashing: the node with the highest cap / -ln(u(eid|node)).
pub fn rendezvous(eid: &str, nodes: &[(i64, f64)]) -> i64 {
    let (mut best, mut best_score) = (nodes[0].0, -1.0);
    for &(nid, cap) in nodes {
        let score = cap / -unit(&format!("{eid}|{nid}")).ln();
        if score > best_score {
            best = nid;
            best_score = score;
        }
    }
    best
}

// -- members and zones -------------------------------------------------------------------

/// A zone: a LAN board, or the zone a federated peer names in its record.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Zone {
    Board(i64),
    Named(String),
}

impl fmt::Display for Zone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Zone::Board(b) => write!(f, "{b}"),
            Zone::Named(s) => f.write_str(s),
        }
    }
}

/// What placement reads of a member (the node pushes it: Policy::update).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Member {
    pub board: i64,
    pub capacity: f64,
    /// a federated peer's zone (None: zoned by board)
    pub zone: Option<String>,
    /// the round trip this node measured at the handshake
    pub rtt_ms: Option<f64>,
    /// the bandwidth the member claims (MB/s)
    pub bw_mb_s: Option<f64>,
    /// the experts its RAM holds at full precision
    pub max_experts: Option<i64>,
    /// a federated member (it has a key)
    pub key: Option<String>,
    pub public: bool,
    pub host: String,
    pub trusted: bool,
    /// not an uncertified public peer (mybrahma admission)
    pub may_host: bool,
    /// runs another primary model than this node
    pub foreign: bool,
    /// the model namespaces it hosts of this coordinator's ("" = the primary)
    pub models: BTreeSet<String>,
    /// LAN address for lease probes
    pub addr: Option<String>,
}

impl Member {
    /// A member as the node pushes it (Coordinator::policy_inputs): missing fields take the
    /// defaults of a trusted, certified LAN member of this model that serves the primary.
    pub fn from_json(v: &Value) -> Member {
        let opt_f64 = |v: Option<&Value>| v.and_then(Value::as_f64).filter(|x| x.is_finite());
        Member {
            board: v.get("board").and_then(Value::as_i64).unwrap_or(0),
            capacity: opt_f64(v.get("capacity")).unwrap_or(1.0),
            zone: v
                .get("zone")
                .and_then(Value::as_str)
                .filter(|z| !z.is_empty())
                .map(str::to_string),
            rtt_ms: opt_f64(v.get("rtt_ms")),
            bw_mb_s: opt_f64(v.get("bw_mb_s")),
            max_experts: v
                .get("max_experts")
                .and_then(Value::as_i64)
                .filter(|r| *r > 0),
            key: v
                .get("key")
                .and_then(Value::as_str)
                .filter(|k| !k.is_empty())
                .map(str::to_string),
            public: v.get("public") == Some(&json!(true)),
            host: v
                .get("host")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            trusted: v.get("trusted") != Some(&json!(false)),
            may_host: v.get("may_host") != Some(&json!(false)),
            foreign: v.get("foreign") == Some(&json!(true)),
            models: v
                .get("models")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_else(|| BTreeSet::from([String::new()])),
            addr: v.get("addr").and_then(Value::as_str).map(str::to_string),
        }
    }

    pub fn zone(&self) -> Zone {
        match &self.zone {
            Some(z) if !z.is_empty() => Zone::Named(z.clone()),
            _ => Zone::Board(self.board),
        }
    }
}

pub type Members = BTreeMap<i64, Member>;

pub fn relation(token_board: i64, board: i64) -> &'static str {
    if board == token_board {
        "same"
    } else if board == SERVER_BOARD || token_board == SERVER_BOARD {
        "uplink"
    } else {
        "far"
    }
}

pub fn round_trip_ms(token_board: i64, board: i64) -> f64 {
    let one_way = match relation(token_board, board) {
        "same" => INTRA_BOARD_LATENCY_S,
        "uplink" => SERVER_UPLINK_LATENCY_S,
        _ => INTER_BOARD_LATENCY_S,
    };
    2.0 * one_way * 1000.0
}

pub fn sane_ms(v: Option<f64>) -> Option<f64> {
    v.filter(|v| v.is_finite() && (MIN_MS..=MAX_MS).contains(v))
}

fn zone_round_trip_ms(token_board: i64, zone: &Zone, ms: &[&Member]) -> f64 {
    match zone {
        Zone::Named(_) => ms
            .iter()
            .map(|m| sane_ms(m.rtt_ms).unwrap_or(INTERNET_RTT_MS))
            .fold(f64::NEG_INFINITY, f64::max),
        Zone::Board(b) => round_trip_ms(token_board, *b),
    }
}

fn zone_bonus(token_board: i64, zone: &Zone) -> f64 {
    match zone {
        Zone::Named(_) => 0.5,
        Zone::Board(b) => match relation(token_board, *b) {
            "same" => 1.5,
            "uplink" => 1.2,
            _ => 1.0,
        },
    }
}

/// Clamp, then snap to a power of sqrt(2) (3 decimals).
fn ladder(x: f64, lo: f64, hi: f64) -> f64 {
    let x = x.max(lo).min(hi);
    py_round(2f64.powf((2.0 * x.log2()).round_ties_even() / 2.0), 3)
}

pub fn rtt_factor(rtt_ms: Option<f64>) -> f64 {
    let rtt = sane_ms(rtt_ms).unwrap_or(INTERNET_RTT_MS);
    ladder(INTERNET_RTT_MS / rtt, RTT_FACTOR.0, RTT_FACTOR.1)
}

pub fn bw_factor(bw_mb_s: Option<f64>) -> f64 {
    match bw_mb_s {
        Some(bw) if bw.is_finite() && bw > 0.0 => {
            ladder(bw / BW_REF_MB_S, BW_FACTOR.0, BW_FACTOR.1)
        }
        _ => 1.0,
    }
}

/// The slower of this node's own uplink and the member's claimed link (a claim only lowers it).
pub fn member_bandwidth_mb_s(m: &Member, own_bw: Option<f64>) -> Option<f64> {
    [own_bw, m.bw_mb_s]
        .into_iter()
        .flatten()
        .filter(|v| *v != 0.0)
        .reduce(f64::min)
}

/// rtt factor x bandwidth factor for one federated member.
pub fn member_net_factor(m: &Member, own_bw: Option<f64>) -> f64 {
    rtt_factor(m.rtt_ms) * bw_factor(member_bandwidth_mb_s(m, own_bw))
}

#[derive(Clone, Debug, PartialEq)]
pub struct NetFactors {
    pub net_factor: f64,
    pub rtt_factor: f64,
    pub bw_factor: f64,
    pub bw_mb_s: Option<f64>,
}

/// Weight factors from measurements: 1.0 for LAN boards and for anything not measured.
/// `net_factor` is the capacity-weighted mean of the members' factors.
pub fn zone_net_factors(zone: &Zone, ms: &[&Member], own_bw: Option<f64>) -> NetFactors {
    if let Zone::Board(_) = zone {
        return NetFactors {
            net_factor: 1.0,
            rtt_factor: 1.0,
            bw_factor: 1.0,
            bw_mb_s: None,
        };
    }
    let caps: Vec<f64> = ms.iter().map(|m| m.capacity.max(0.0)).collect();
    #[allow(clippy::redundant_guards)]
    let total = match py_sum(caps.iter().copied()) {
        t if t == 0.0 => 1.0,
        t => t,
    };
    let f = py_sum(
        caps.iter()
            .zip(ms)
            .map(|(c, m)| c * member_net_factor(m, own_bw)),
    ) / total;
    let rf = py_sum(caps.iter().zip(ms).map(|(c, m)| c * rtt_factor(m.rtt_ms))) / total;
    let bws: Vec<f64> = ms
        .iter()
        .filter_map(|m| member_bandwidth_mb_s(m, own_bw))
        .collect();
    NetFactors {
        net_factor: py_round(f, 4),
        rtt_factor: py_round(rf, 3),
        bw_factor: if rf != 0.0 { py_round(f / rf, 3) } else { 1.0 },
        bw_mb_s: bws.into_iter().reduce(f64::min),
    }
}

/// The layer of a primary expert id ("L3.E7" -> 3).
pub fn layer(eid: &str) -> i64 {
    eid.split('.')
        .next()
        .and_then(|s| s.get(1..))
        .and_then(|s| s.parse().ok())
        .unwrap_or(-1)
}

/// The layer of any expert or vertex id (privacy.layer_of): "L3.E7", "m:L3.E7", "m:L3/attn".
pub fn layer_of(entity: &str) -> Option<i64> {
    let b = entity.as_bytes();
    for i in 0..b.len() {
        if b[i] != b'L' || !(i == 0 || b[i - 1] == b':' || b[i - 1] == b'/') {
            continue;
        }
        let digits = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        if digits > 0 && matches!(b.get(i + 1 + digits), Some(b'.') | Some(b'/')) {
            return entity[i + 1..i + 1 + digits].parse().ok();
        }
    }
    None
}

/// n layers in proportion to weight, by largest remainder, each zone within its cap.
fn quotas(
    zones: &[Zone],
    weight: &HashMap<Zone, f64>,
    n: usize,
    cap: &HashMap<Zone, usize>,
) -> HashMap<Zone, usize> {
    #[allow(clippy::redundant_guards)]
    let total = match py_sum(zones.iter().map(|b| weight[b])) {
        t if t == 0.0 => 1.0,
        t => t,
    };
    let exact: HashMap<&Zone, f64> = zones
        .iter()
        .map(|b| (b, n as f64 * weight[b] / total))
        .collect();
    let mut quota: HashMap<Zone, usize> = zones
        .iter()
        .map(|b| (b.clone(), (exact[b] as usize).min(cap[b])))
        .collect();
    while quota.values().sum::<usize>() < n {
        let mut room: Vec<&Zone> = zones.iter().filter(|b| quota[*b] < cap[*b]).collect();
        if room.is_empty() {
            room = zones.iter().collect(); // the RAM caps cannot all hold: ignore them
        }
        let key = |b: &Zone| (exact[b] - quota[b] as f64, weight[b], b.to_string());
        let mut best = room[0];
        for &b in &room[1..] {
            let (kb, kbest) = (key(b), key(best));
            if kb.0 > kbest.0
                || (kb.0 == kbest.0 && (kb.1 > kbest.1 || (kb.1 == kbest.1 && kb.2 > kbest.2)))
            {
                best = b;
            }
        }
        *quota.get_mut(best).unwrap() += 1;
    }
    quota
}

/// Within each encoding class, its zones share the class's layers (from `base`) by `weight`.
fn class_quotas(
    zones: &[Zone],
    base: &HashMap<Zone, usize>,
    weight: &HashMap<Zone, f64>,
    cls: &HashMap<Zone, i64>,
    cap: &HashMap<Zone, usize>,
) -> HashMap<Zone, usize> {
    let mut out = HashMap::new();
    let classes: BTreeSet<String> = zones.iter().map(|b| cls[b].to_string()).collect();
    for c in classes {
        let zs: Vec<Zone> = zones
            .iter()
            .filter(|b| cls[*b].to_string() == c)
            .cloned()
            .collect();
        let n = zs.iter().map(|b| base[b]).sum();
        out.extend(quotas(&zs, weight, n, cap));
    }
    out
}

/// Privacy: an edge layer (first or last N) whose zone holds no trusted node trades zones with
/// the nearest middle layer that has one, so quotas are kept; with no such middle layer it goes
/// to the token node's zone.
fn keep_edges_trusted(
    layer_zone: &mut BTreeMap<i64, Zone>,
    zones: &HashMap<Zone, Vec<(i64, f64)>>,
    edge: &BTreeSet<i64>,
    trusted: &BTreeSet<i64>,
    home_zone: &Zone,
) {
    let has_trusted = |z: &Zone| zones[z].iter().any(|(n, _)| trusted.contains(n));
    let edges: Vec<i64> = edge
        .iter()
        .copied()
        .filter(|l| layer_zone.contains_key(l))
        .collect();
    for l in edges {
        if has_trusted(&layer_zone[&l]) {
            continue;
        }
        let swap = layer_zone
            .iter()
            .filter(|(m, z)| !edge.contains(m) && has_trusted(z))
            .map(|(m, _)| *m)
            .min_by_key(|m| ((m - l).abs(), *m));
        match swap {
            Some(m) => {
                let a = layer_zone[&l].clone();
                let b = layer_zone[&m].clone();
                layer_zone.insert(l, b);
                layer_zone.insert(m, a);
            }
            None => {
                layer_zone.insert(l, home_zone.clone());
            }
        }
    }
}

/// What a plan is given: the members (all may host), the token node and the inputs that weight
/// the zones.
pub struct PlanInput<'a> {
    pub members: &'a Members,
    pub expert_ids: &'a [String],
    pub token_node: i64,
    /// None: every member is trusted
    pub trusted: Option<&'a BTreeSet<i64>>,
    pub edge: &'a BTreeSet<i64>,
    pub own_bw: Option<f64>,
    /// str(zone) -> 0.25..1 from the link watch (linkwatch.rs, coordinator/links.rs)
    pub link_factor: &'a HashMap<String, f64>,
    /// str(zone) -> the encoding the token node reaches it with (None: any zone may trade)
    pub enc_class: Option<&'a HashMap<String, i64>>,
}

/// Expert -> node, and the summary the pages show.
pub fn plan(p: &PlanInput) -> (HashMap<String, i64>, Value) {
    let members = p.members;
    let tb = members.get(&p.token_node).map_or(0, |m| m.board);
    let mut order_zones: Vec<Zone> = Vec::new();
    let mut zones: HashMap<Zone, Vec<(i64, f64)>> = HashMap::new();
    let mut zone_members: HashMap<Zone, Vec<&Member>> = HashMap::new();
    for (&nid, m) in members {
        let z = m.zone();
        if !zones.contains_key(&z) {
            order_zones.push(z.clone());
        }
        zones.entry(z.clone()).or_default().push((nid, m.capacity));
        zone_members.entry(z).or_default().push(m);
    }
    let rtt: HashMap<Zone, f64> = order_zones
        .iter()
        .map(|b| (b.clone(), zone_round_trip_ms(tb, b, &zone_members[b])))
        .collect();
    let net: HashMap<Zone, NetFactors> = order_zones
        .iter()
        .map(|b| (b.clone(), zone_net_factors(b, &zone_members[b], p.own_bw)))
        .collect();
    let weight: HashMap<Zone, f64> = order_zones
        .iter()
        .map(|b| {
            let caps = py_sum(zones[b].iter().map(|(_, c)| *c));
            (b.clone(), caps * zone_bonus(tb, b) * net[b].net_factor)
        })
        .collect();
    let layers: Vec<i64> = p
        .expert_ids
        .iter()
        .map(|e| layer(e))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let per_layer = (p.expert_ids.len() / layers.len().max(1)).max(1);
    let nl = layers.len();
    let mut cap: HashMap<Zone, usize> = HashMap::new();
    for b in &order_zones {
        let ms = &zone_members[b];
        let all_known = ms.iter().all(|m| m.max_experts.is_some_and(|r| r > 0));
        cap.insert(
            b.clone(),
            if all_known {
                ms.iter()
                    .map(|m| m.max_experts.unwrap() as usize)
                    .sum::<usize>()
                    / per_layer
            } else {
                nl
            },
        );
    }
    let mut order = order_zones.clone();
    order.sort_by(|a, b| {
        rtt[a]
            .partial_cmp(&rtt[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                (-weight[a])
                    .partial_cmp(&-weight[b])
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.to_string().cmp(&b.to_string()))
    });
    let assign = |quota: &HashMap<Zone, usize>| -> BTreeMap<i64, Zone> {
        let mut out = BTreeMap::new();
        let mut it = layers.iter();
        for b in &order {
            for _ in 0..quota[b] {
                if let Some(&l) = it.next() {
                    out.insert(l, b.clone());
                }
            }
        }
        out
    };
    let full: HashMap<Zone, usize> = order_zones.iter().map(|b| (b.clone(), nl)).collect();
    let base_quota = quotas(&order_zones, &weight, nl, &full);
    for b in &order_zones {
        let c = cap[b].max(base_quota[b]);
        cap.insert(b.clone(), c);
    }
    let lf: HashMap<Zone, f64> = order_zones
        .iter()
        .map(|b| {
            (
                b.clone(),
                p.link_factor.get(&b.to_string()).copied().unwrap_or(1.0),
            )
        })
        .collect();
    let mut link_note = None;
    let (quota, mut layer_zone) = if lf.values().any(|f| *f != 1.0) {
        let lw: HashMap<Zone, f64> = order_zones
            .iter()
            .map(|b| (b.clone(), weight[b] * lf[b]))
            .collect();
        let cls: Option<HashMap<Zone, i64>> = p.enc_class.map(|ec| {
            order_zones
                .iter()
                .map(|b| (b.clone(), ec.get(&b.to_string()).copied().unwrap_or(0)))
                .collect()
        });
        let quota = match &cls {
            Some(cls) => class_quotas(&order_zones, &base_quota, &lw, cls, &cap),
            None => quotas(&order_zones, &lw, nl, &cap),
        };
        let lz = assign(&quota);
        match &cls {
            Some(cls) => {
                let before = assign(&base_quota);
                if layers.iter().any(|l| cls[&lz[l]] != cls[&before[l]]) {
                    link_note = Some("held: a layer would change encoding");
                    (base_quota.clone(), before)
                } else {
                    (quota, lz)
                }
            }
            None => (quota, lz),
        }
    } else {
        (base_quota.clone(), assign(&base_quota))
    };
    let _ = quota;
    let guard = p
        .trusted
        .is_some_and(|t| !p.edge.is_empty() && members.keys().any(|n| !t.contains(n)));
    let empty = BTreeSet::new();
    let trusted = p.trusted.unwrap_or(&empty);
    if guard {
        let home = members
            .get(&p.token_node)
            .map_or(Zone::Board(tb), Member::zone);
        keep_edges_trusted(&mut layer_zone, &zones, p.edge, trusted, &home);
    }
    let token_cap = members.get(&p.token_node).map_or(1.0, |m| m.capacity);
    let mut out: HashMap<String, i64> = HashMap::new();
    for e in p.expert_ids {
        let l = layer(e);
        let Some(z) = layer_zone.get(&l) else {
            continue;
        };
        let mut ns = zones[z].clone();
        if guard && p.edge.contains(&l) {
            ns.retain(|(n, _)| trusted.contains(n));
            if ns.is_empty() {
                ns = vec![(p.token_node, token_cap)];
            }
        }
        out.insert(e.clone(), rendezvous(e, &ns));
    }
    let mut sybil = None;
    if members.values().any(|m| m.public) {
        let allowed =
            |e: &str, n: i64| !(guard && p.edge.contains(&layer(e))) || trusted.contains(&n);
        let (o, s) = cap_layer_share(&out, members, 0.25, 0.5, &allowed);
        out = o;
        sybil = Some(s);
    }
    let zones_v: Vec<Value> = order
        .iter()
        .map(|b| {
            let n = &net[b];
            json!({"board": zone_members[b][0].board, "zone": b.to_string(),
                   "nodes": zones[b].iter().map(|(n, _)| *n).collect::<Vec<_>>(),
                   "capacity": py_round(py_sum(zones[b].iter().map(|(_, c)| *c)), 2),
                   "layers": layer_zone.iter().filter(|(_, z)| *z == b).map(|(l, _)| *l).collect::<Vec<_>>(),
                   "round_trip_ms": py_round(rtt[b], 2), "link_factor": lf[b], "max_layers": cap[b],
                   "net_factor": n.net_factor, "rtt_factor": n.rtt_factor, "bw_factor": n.bw_factor,
                   "bw_mb_s": n.bw_mb_s})
        })
        .collect();
    let ms_per_token = py_round(
        py_sum(
            layers
                .iter()
                .filter_map(|l| layer_zone.get(l))
                .map(|z| rtt[z]),
        ),
        1,
    );
    let mut summary = json!({"token_node": p.token_node, "token_board": tb, "zones": zones_v,
                             "network_ms_per_token": ms_per_token});
    if let Some(n) = link_note {
        summary["link_adapt"] = json!(n);
    }
    if let Some(s) = sybil {
        summary["sybil_caps"] = s;
    }
    (out, summary)
}

// -- Sybil caps for public operators ------------------------------------------------------

/// A host's /24 (IPv4) or /48 (IPv6) network; a name stays as it is.
pub fn subnet(host: &str) -> String {
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(a)) => {
            let o = a.octets();
            format!("{}.{}.{}.0/24", o[0], o[1], o[2])
        }
        Ok(IpAddr::V6(a)) => {
            let s = a.segments();
            let net = std::net::Ipv6Addr::new(s[0], s[1], s[2], 0, 0, 0, 0, 0);
            format!("{net}/48")
        }
        Err(_) => host.to_string(),
    }
}

/// Move experts so no public key hosts more than `max_key_share` of a layer and no subnet more
/// than `max_subnet_share`. Members that are not public are not capped. A capped expert goes to
/// the best-scoring member, same zone first, that is under both caps and `allowed` to host it; if
/// none is, it stays and the layer is reported.
pub fn cap_layer_share(
    out: &HashMap<String, i64>,
    members: &Members,
    max_key_share: f64,
    max_subnet_share: f64,
    allowed: &dyn Fn(&str, i64) -> bool,
) -> (HashMap<String, i64>, Value) {
    let mut out = out.clone();
    let mut layers: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    let mut ids: Vec<&String> = out.keys().collect();
    ids.sort();
    let mut order: Vec<i64> = Vec::new();
    for e in ids {
        let l = layer(e);
        if !layers.contains_key(&l) {
            order.push(l);
        }
        layers.entry(l).or_default().push(e.clone());
    }
    let who = |n: i64| -> Option<(Option<String>, String)> {
        let m = &members[&n];
        m.public.then(|| (m.key.clone(), subnet(&m.host)))
    };
    let (mut moved, mut unmet) = (0, Vec::new());
    for l in order {
        let eids = &layers[&l];
        let lk = ((max_key_share * eids.len() as f64).floor() as usize).max(1);
        let ls = ((max_subnet_share * eids.len() as f64).floor() as usize).max(1);
        let mut nk: HashMap<Option<String>, usize> = HashMap::new();
        let mut ns: HashMap<String, usize> = HashMap::new();
        for e in eids {
            let mut host = out[e];
            let fits = |n: i64,
                        nk: &HashMap<Option<String>, usize>,
                        ns: &HashMap<String, usize>| match who(n) {
                None => true,
                Some((k, s)) => {
                    k.is_none()
                        || (nk.get(&k).copied().unwrap_or(0) < lk
                            && ns.get(&s).copied().unwrap_or(0) < ls)
                }
            };
            if !fits(host, &nk, &ns) {
                let zone = members[&host].zone();
                let mut cands: Vec<(bool, f64, i64)> = members
                    .iter()
                    .map(|(&n, m)| {
                        let u = unit(&format!("{e}|{n}"));
                        (m.zone() != zone, -m.capacity / -u.ln(), n)
                    })
                    .collect();
                cands.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .then(a.2.cmp(&b.2))
                });
                let alt = cands
                    .iter()
                    .map(|c| c.2)
                    .find(|&n| n != host && fits(n, &nk, &ns) && allowed(e, n));
                match alt {
                    Some(n) => {
                        out.insert(e.clone(), n);
                        host = n;
                        moved += 1;
                    }
                    None => {
                        if !unmet.contains(&l) {
                            unmet.push(l);
                        }
                    }
                }
            }
            if let Some((Some(k), s)) = who(host) {
                *nk.entry(Some(k)).or_default() += 1;
                *ns.entry(s).or_default() += 1;
            }
        }
    }
    (out, json!({"moved": moved, "unmet_layers": unmet}))
}
