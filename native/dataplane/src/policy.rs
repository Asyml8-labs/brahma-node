// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's placement policy: where each expert should live, where its extra copies go,
//! which copies are surplus, and who may hold what.
//!
//! Its inputs are what only the node knows and pushes (control op `coord_policy`, Policy::update):
//! the members with what placement reads of them (board, capacity, zone, measured round trip,
//! claimed bandwidth, RAM room, trust, Mybrahma certification, the models each serves, whether it
//! runs another primary model), the models' expert ids and edge layers, the configuration (ring or
//! board placement, the wire policy's uniformity, replicas, hot copies, replica zones), the wire
//! encodings per zone, the co-activation homes the graph planner chose, the experts plasticity
//! pinned or cloned, and the hot experts. The zones' link factors are the coordinator's own
//! (coordinator/links.rs, Policy::set_links).
//!
//! Rules:
//! * privacy: an edge-layer expert (first or last layers) is held by trusted nodes only;
//! * several models: an expert is held only by members that serve its model; an extra model's
//!   only by trusted, non-public ones; a member that runs another primary model holds none;
//! * Mybrahma: an uncertified public peer holds no experts;
//! * replicas never go to federated members, and stay within a host's advertised room.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::placement::{plan, unit, Member, Members, PlanInput, Ring, Zone};

pub const SEP: char = ':';

/// The model namespace of an expert id ("" for the primary's bare ids).
pub fn ns_of(eid: &str) -> &str {
    eid.rsplit_once(SEP).map_or("", |(ns, _)| ns)
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub ids: Vec<String>,
    pub edge: BTreeSet<i64>,
}

/// Where a group of nodes sits for co-activation placement (Policy::group_key).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    Zone(String),
    Lan,
    Board(i64),
}

impl Group {
    /// As the node's Python wrote the key (its sort order and the pages' label).
    pub fn label(&self) -> String {
        match self {
            Group::Zone(z) => format!("('zone', '{z}')"),
            Group::Lan => "('lan',)".into(),
            Group::Board(b) => format!("('board', {b})"),
        }
    }
}

#[derive(Default)]
struct Caches {
    #[allow(clippy::type_complexity)]
    plan: Option<(String, Arc<HashMap<String, i64>>, Arc<Value>)>,
    rings: HashMap<String, Arc<Ring>>,
}

/// Co-activation placement's settings (the node's --graph-* flags).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphCfg {
    pub on: bool,
    /// the pair solver (graphplace.rs) instead of fewest hosts per top-k set (hyperplace.rs)
    pub pairs: bool,
    pub min_tokens: f64,
    pub min_gain: f64,
    /// the share of a group's experts one plan may move
    pub max_moves: f64,
    pub moves_per_tick: usize,
    pub cross_weight: f64,
    pub interval_s: f64,
    /// slow links get smaller shares (node_link_factors)
    pub link_adapt: bool,
    /// an expert that changed waits this long before another move
    pub cooldown_s: f64,
}

impl Default for GraphCfg {
    fn default() -> Self {
        GraphCfg {
            on: true,
            pairs: false,
            min_tokens: 2000.0,
            min_gain: 0.02,
            max_moves: 0.25,
            moves_per_tick: 4,
            cross_weight: crate::graphplace::CROSS_WEIGHT,
            interval_s: 120.0,
            link_adapt: true,
            cooldown_s: 30.0,
        }
    }
}

impl GraphCfg {
    fn update(&mut self, v: &Value) {
        let f = |k: &str, cur: f64| opt_f64(v.get(k)).unwrap_or(cur);
        if let Some(s) = v.get("placement").and_then(Value::as_str) {
            self.on = s != "off";
        }
        if let Some(s) = v.get("objective").and_then(Value::as_str) {
            self.pairs = s == "pairs";
        }
        if let Some(s) = v.get("link_adapt").and_then(Value::as_str) {
            self.link_adapt = s != "off";
        }
        self.min_tokens = f("min_tokens", self.min_tokens);
        self.min_gain = f("min_gain", self.min_gain);
        self.max_moves = f("max_moves", self.max_moves);
        self.moves_per_tick = f("moves_per_tick", self.moves_per_tick as f64).max(1.0) as usize;
        self.cross_weight = f("cross_weight", self.cross_weight);
        self.interval_s = f("interval_s", self.interval_s);
        self.cooldown_s = f("cooldown_s", self.cooldown_s);
    }
}

#[derive(Default)]
pub struct Policy {
    pub me: i64,
    pub members: Members,
    /// board-aware placement (else the consistent ring)
    pub board: bool,
    /// the wire policy reaches every LAN host with the same encoding (fp16, fp32, auto)
    pub uniform: bool,
    /// --replica-zones spread
    pub spread: bool,
    pub replicas: usize,
    pub hot_copies: usize,
    pub hot: HashSet<String>,
    pub rebalance_on_join: bool,
    /// a signed release checks copies: an untrusted source may be copied from
    pub release: bool,
    /// "" (the primary) and each extra model's namespace
    pub models: BTreeMap<String, Model>,
    pub own_bw: Option<f64>,
    /// zone -> layer-share factor from the coordinator's link watch (coordinator/links.rs)
    pub links: HashMap<String, f64>,
    pub enc: Option<HashMap<String, i64>>,
    /// where co-activation placement put experts (coordinator/graph.rs keeps them)
    pub graph_homes: HashMap<String, i64>,
    /// co-activation placement's settings (pushed under "graph")
    pub graph: GraphCfg,
    /// member -> its call-latency floor as this node sees it (ms), for slow-link shares
    pub floors: HashMap<i64, f64>,
    /// the primary model's id in the graph (coact.rs facts)
    pub coact_model: String,
    /// this node's model id (multimodel.py), stamped on the orders about its experts
    pub model_id: Option<String>,
    /// plasticity's thresholds (pushed under "plasticity")
    pub plasticity: crate::coordinator::plasticity::PlasticityCfg,
    /// experts plasticity pinned to a board: rebalance leaves them alone
    pub pinned: HashSet<String>,
    /// experts plasticity cloned (their extra copies are the clone cool-down's)
    pub cloned: HashSet<String>,
    /// the first assignment was made
    pub assigned: bool,
    /// the node has a view (before it only leases count)
    pub view: bool,
    /// bumped by every update that changes the members
    pub epoch: u64,
    caches: Mutex<Caches>,
}

fn opt_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64).filter(|x| x.is_finite())
}
fn strs(v: &Value) -> impl Iterator<Item = String> + '_ {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(str::to_string))
}

impl Policy {
    pub fn new(me: i64) -> Policy {
        Policy {
            me,
            replicas: 1,
            hot_copies: 1,
            rebalance_on_join: true,
            view: true,
            ..Default::default()
        }
    }

    /// Apply a push: every key present replaces that part. -> whether the members changed.
    pub fn update(&mut self, p: &Value) -> bool {
        let mut members_changed = false;
        if let Some(ms) = p.get("members").and_then(Value::as_object) {
            let new: Members = ms
                .iter()
                .filter_map(|(k, v)| Some((k.parse().ok()?, Member::from_json(v))))
                .collect();
            if new != self.members {
                self.members = new;
                self.epoch += 1;
                members_changed = true;
            }
        }
        let b = |k: &str, cur: bool| p.get(k).and_then(Value::as_bool).unwrap_or(cur);
        if let Some(s) = p.get("placement").and_then(Value::as_str) {
            self.board = s == "board";
        }
        self.uniform = b("uniform", self.uniform);
        if let Some(s) = p.get("replica_zones").and_then(Value::as_str) {
            self.spread = s == "spread";
        }
        if let Some(n) = p.get("replicas").and_then(Value::as_u64) {
            self.replicas = (n as usize).max(1);
        }
        if let Some(n) = p.get("hot_copies").and_then(Value::as_u64) {
            self.hot_copies = (n as usize).max(1);
        }
        if let Some(h) = p.get("hot") {
            self.hot = strs(h).collect();
        }
        self.rebalance_on_join = b("rebalance_on_join", self.rebalance_on_join);
        self.release = b("release", self.release);
        self.assigned |= b("assigned", false); // only the node's word that it assigned: never back
        self.view = b("view", self.view);
        if let Some(ms) = p.get("models").and_then(Value::as_object) {
            self.models = ms
                .iter()
                .map(|(ns, m)| {
                    let edge = m
                        .get("edge")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_i64).collect());
                    (
                        ns.clone(),
                        Model {
                            ids: m.get("ids").map(|v| strs(v).collect()).unwrap_or_default(),
                            edge: edge.unwrap_or_default(),
                        },
                    )
                })
                .collect();
        }
        if p.get("own_bw").is_some() {
            self.own_bw = opt_f64(p.get("own_bw")).filter(|v| *v > 0.0);
        }
        if let Some(e) = p.get("enc") {
            self.enc = e.as_object().map(|m| {
                m.iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_i64()?)))
                    .collect()
            });
        }
        if let Some(g) = p.get("graph") {
            self.graph.update(g);
        }
        if let Some(f) = p.get("floors").and_then(Value::as_object) {
            self.floors = f
                .iter()
                .filter_map(|(k, v)| Some((k.parse().ok()?, opt_f64(Some(v))?)))
                .collect();
        }
        if let Some(v) = p.get("plasticity") {
            self.plasticity.update(v);
        }
        if let Some(m) = p.get("coact_model").and_then(Value::as_str) {
            self.coact_model = m.to_string();
        }
        if let Some(m) = p.get("model_id") {
            self.model_id = m.as_str().filter(|m| !m.is_empty()).map(str::to_string);
        }
        if let Some(f) = p.get("pinned") {
            self.pinned = strs(f).collect();
        }
        if let Some(f) = p.get("cloned") {
            self.cloned = strs(f).collect();
        }
        self.caches.lock().unwrap().plan = None;
        members_changed
    }

    /// The zone -> layer-share factors the board plan reads (coordinator/links.rs). -> whether
    /// they changed.
    pub fn set_links(&mut self, links: HashMap<String, f64>) -> bool {
        if links == self.links {
            return false;
        }
        self.links = links;
        self.caches.lock().unwrap().plan = None;
        true
    }

    // -- who may hold what ----------------------------------------------------------------

    pub fn n_models(&self) -> usize {
        self.models.len().max(1)
    }

    pub fn primary_ids(&self) -> &[String] {
        self.models.get("").map_or(&[], |m| &m.ids)
    }

    /// Every model's experts: the primary's bare ids, then each extra model's.
    pub fn expert_ids(&self) -> Vec<String> {
        let mut out: Vec<String> = self.primary_ids().to_vec();
        for (ns, m) in &self.models {
            if !ns.is_empty() {
                out.extend(m.ids.iter().cloned());
            }
        }
        out
    }

    pub fn is_edge(&self, eid: &str) -> bool {
        let ns = ns_of(eid);
        let Some(l) = crate::placement::layer_of(eid) else {
            return false;
        };
        self.models.get(ns).is_some_and(|m| m.edge.contains(&l))
    }

    pub fn trusted(&self, n: i64) -> bool {
        n == self.me || self.members.get(&n).is_some_and(|m| m.trusted)
    }

    pub fn untrusted(&self, ms: &Members) -> BTreeSet<i64> {
        ms.iter()
            .filter(|(_, m)| !m.trusted)
            .map(|(n, _)| *n)
            .collect()
    }

    pub fn foreign(&self) -> BTreeSet<i64> {
        self.members
            .iter()
            .filter(|(n, m)| m.foreign && **n != self.me)
            .map(|(n, _)| *n)
            .collect()
    }

    /// The members that run this node's primary model.
    pub fn same_model(&self, ms: &Members) -> Members {
        ms.iter()
            .filter(|(n, m)| !m.foreign || **n == self.me)
            .map(|(n, m)| (*n, m.clone()))
            .collect()
    }

    /// The members expert placement may use: certified ones (all, when none is).
    pub fn placeable(ms: &Members) -> Members {
        let out: Members = ms
            .iter()
            .filter(|(_, m)| m.may_host)
            .map(|(n, m)| (*n, m.clone()))
            .collect();
        if out.is_empty() {
            ms.clone()
        } else {
            out
        }
    }

    /// The members that may host model `ns`'s experts ("" = the primary): those that run this
    /// node's primary model and serve `ns`; an extra model's, only trusted non-public ones.
    pub fn model_members(&self, ns: &str, ms: &Members) -> Members {
        let same = self.same_model(ms);
        if ns.is_empty() && self.n_models() <= 1 {
            return same;
        }
        same.into_iter()
            .filter(|(_, m)| m.models.contains(ns))
            .filter(|(n, m)| ns.is_empty() || (m.trusted && !m.public) || *n == self.me)
            .collect()
    }

    /// Members that may not hold `eid`: they do not host its model (or, for an extra model, are
    /// not trusted), or are uncertified public peers.
    pub fn cannot_host(&self, eid: &str, ms: &Members) -> BTreeSet<i64> {
        let uncertified: BTreeSet<i64> = ms
            .iter()
            .filter(|(_, m)| !m.may_host)
            .map(|(n, _)| *n)
            .collect();
        let ns = ns_of(eid);
        if ns.is_empty() && self.n_models() <= 1 {
            let foreign = self.foreign();
            return uncertified
                .into_iter()
                .chain(ms.keys().copied().filter(|n| foreign.contains(n)))
                .collect();
        }
        let ok = self.model_members(ns, ms);
        ms.keys()
            .copied()
            .filter(|n| !ok.contains_key(n))
            .chain(uncertified)
            .collect()
    }

    /// Nodes that may not take a copy of `eid`: untrusted ones for an edge-layer expert, and
    /// those that may not host it.
    pub fn exclude(&self, eid: &str) -> BTreeSet<i64> {
        let mut out = if self.is_edge(eid) {
            self.untrusted(&self.members)
        } else {
            BTreeSet::new()
        };
        out.extend(self.cannot_host(eid, &self.members));
        out
    }

    // -- homes ----------------------------------------------------------------------------

    fn ring_of(&self, ms: &Members) -> Arc<Ring> {
        let key: String = ms
            .iter()
            .map(|(n, m)| format!("{n}:{},", m.capacity))
            .collect();
        let mut c = self.caches.lock().unwrap();
        if let Some(r) = c.rings.get(&key) {
            return r.clone();
        }
        if c.rings.len() > 16 {
            c.rings.clear();
        }
        let r = Arc::new(Ring::new(ms.iter().map(|(n, m)| (*n, m.capacity))));
        c.rings.insert(key, r.clone());
        r
    }

    /// The board plan over `ms` (None: the members): expert -> node, and its summary.
    pub fn plan(&self, ms: Option<&Members>) -> (Arc<HashMap<String, i64>>, Arc<Value>) {
        let ms = Self::placeable(&self.same_model(ms.unwrap_or(&self.members)));
        let key: String = ms
            .iter()
            .map(|(n, m)| {
                format!(
                    "{n}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{}:{};",
                    m.board,
                    m.capacity,
                    m.zone,
                    m.rtt_ms,
                    m.bw_mb_s,
                    m.max_experts,
                    m.trusted,
                    m.public
                )
            })
            .collect();
        if let Some((k, p, s)) = &self.caches.lock().unwrap().plan {
            if *k == key {
                return (p.clone(), s.clone());
            }
        }
        let trusted: BTreeSet<i64> = ms
            .iter()
            .filter(|(_, m)| m.trusted)
            .map(|(n, _)| *n)
            .collect();
        let empty = Model::default();
        let primary = self.models.get("").unwrap_or(&empty);
        let mut with_me = ms.clone();
        if let Some(m) = self.members.get(&self.me) {
            with_me.entry(self.me).or_insert_with(|| m.clone());
        }
        let (out, summary) = plan(&PlanInput {
            members: if ms.contains_key(&self.me) {
                &ms
            } else {
                &with_me
            },
            expert_ids: &primary.ids,
            token_node: self.me,
            trusted: Some(&trusted),
            edge: &primary.edge,
            own_bw: self.own_bw,
            link_factor: &self.links,
            enc_class: if self.links.is_empty() {
                None
            } else {
                self.enc.as_ref()
            },
        });
        let (p, s) = (Arc::new(out), Arc::new(summary));
        self.caches.lock().unwrap().plan = Some((key, p.clone(), s.clone()));
        (p, s)
    }

    /// Where an expert lives under the placement policy (ring or board) alone, over `ms` (None:
    /// the members). An extra model's experts: capacity-weighted consistent hash over the members
    /// that host that model.
    pub fn base_home(&self, eid: &str, ms: Option<&Members>) -> i64 {
        let ns = ns_of(eid);
        let all = ms.unwrap_or(&self.members);
        let mut members: Option<Members> = ms.map(|m| self.same_model(m));
        if !ns.is_empty() || self.n_models() > 1 {
            let ok = self.model_members(ns, all);
            if !ns.is_empty() {
                let ring_ms = if ok.is_empty() {
                    let mut m = Members::new();
                    m.insert(
                        self.me,
                        all.get(&self.me).cloned().unwrap_or(Member {
                            capacity: 1.0,
                            ..Default::default()
                        }),
                    );
                    m
                } else {
                    ok
                };
                return self.ring_of(&ring_ms).lookup(eid).unwrap_or(self.me);
            }
            if ok.len() != all.len() {
                members = Some(ok);
            }
        }
        if self.board {
            let (p, _) = self.plan(members.as_ref());
            if let Some(&h) = p.get(eid) {
                return h;
            }
        }
        let cur = members.clone().unwrap_or_else(|| self.members.clone());
        if self.is_edge(eid) && !self.untrusted(&cur).is_empty() {
            let same = self.same_model(&cur);
            let trusted: Members = same.into_iter().filter(|(_, m)| m.trusted).collect();
            return self.ring_of(&trusted).lookup(eid).unwrap_or(self.me);
        }
        let ring_ms = match members {
            // the node's expert ring: certified members, less those of another model
            None => Self::placeable(&self.members)
                .into_iter()
                .filter(|(n, m)| !m.foreign || *n == self.me)
                .collect(),
            Some(m) => Self::placeable(&m),
        };
        self.ring_of(&ring_ms).lookup(eid).unwrap_or(self.me)
    }

    /// Where an expert should live: where co-activation placement put it, else the policy's hash.
    pub fn home(&self, eid: &str, ms: Option<&Members>) -> i64 {
        self.graph_home(eid, ms)
            .unwrap_or_else(|| self.base_home(eid, ms))
    }

    /// Co-activation placement's homes changed (coordinator/graph.rs).
    pub fn set_graph_homes(&mut self, homes: HashMap<String, i64>) {
        self.graph_homes = homes;
        self.caches.lock().unwrap().plan = None;
    }

    /// Where co-activation placement put `eid`, while that node is still in the group the policy
    /// gives its layer.
    pub fn graph_home(&self, eid: &str, ms: Option<&Members>) -> Option<i64> {
        let &h = self.graph_homes.get(eid)?;
        let all = ms.unwrap_or(&self.members);
        if !all.contains_key(&h)
            || self.foreign().contains(&h)
            || (self.is_edge(eid) && self.untrusted(all).contains(&h))
        {
            return None;
        }
        let base = self.base_home(eid, ms);
        (self.group_key(h, all) == self.group_key(base, all)).then_some(h)
    }

    /// The group a node belongs to for co-activation placement: inside a group every node is
    /// reached with the same wire encoding from any token node.
    pub fn group_key(&self, nid: i64, ms: &Members) -> Option<Group> {
        let m = ms.get(&nid).or_else(|| self.members.get(&nid))?;
        Some(if self.board {
            Group::Zone(m.zone().to_string())
        } else if self.uniform {
            Group::Lan
        } else {
            Group::Board(m.board)
        })
    }

    /// Groups inside which experts may move without changing any token's results; federated and
    /// public members' groups are left out. Each: (key, nodes, experts).
    pub fn graph_groups(&self) -> Vec<(Group, Vec<i64>, Vec<String>)> {
        let members = self.same_model(&self.members);
        let mut by_key: BTreeMap<Group, Vec<i64>> = BTreeMap::new();
        for &n in members.keys() {
            if let Some(k) = self.group_key(n, &members) {
                by_key.entry(k).or_default().push(n);
            }
        }
        let excluded: BTreeSet<Group> = by_key
            .iter()
            .filter(|(_, ns)| {
                ns.iter()
                    .any(|n| members[n].key.is_some() || members[n].public)
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut experts: BTreeMap<Group, Vec<String>> = BTreeMap::new();
        for e in self.primary_ids() {
            if let Some(k) = self.group_key(self.base_home(e, None), &members) {
                if !excluded.contains(&k) {
                    experts.entry(k).or_default().push(e.clone());
                }
            }
        }
        let mut keys: Vec<&Group> = by_key.keys().collect();
        keys.sort_by_key(|k| k.label());
        keys.into_iter()
            .filter(|k| {
                !excluded.contains(*k)
                    && by_key[*k].len() > 1
                    && experts.get(*k).is_some_and(|e| !e.is_empty())
            })
            .map(|k| (k.clone(), by_key[k].clone(), experts[k].clone()))
            .collect()
    }

    // -- copies ---------------------------------------------------------------------------

    pub fn copies_wanted(&self, eid: &str) -> usize {
        if self.hot.contains(eid) {
            self.replicas.max(self.hot_copies)
        } else {
            self.replicas
        }
    }

    /// A LAN member whose hosted count is below its advertised room.
    pub fn replica_room(m: &Member, hosted: i64) -> bool {
        m.key.is_none() && m.max_experts.is_some_and(|r| hosted < r)
    }

    /// Hosts for the copies an expert is missing, up to copies_wanted in all, counted in `counts`.
    /// `have[0]` is the zone anchor. A host qualifies while its hosted count stays within its
    /// `max_experts`. Under a non-uniform wire policy replicas stay in the anchor's zone; under a
    /// uniform one the same zone comes first, or with --replica-zones spread one copy per zone
    /// that has none first. Within that, capacity-weighted rendezvous. Federated members never
    /// get replicas, nor untrusted ones for edge-layer experts.
    pub fn replica_targets(
        &self,
        eid: &str,
        have: &[i64],
        counts: &mut HashMap<i64, i64>,
    ) -> Vec<i64> {
        let want = self.copies_wanted(eid);
        if want <= have.len() {
            return Vec::new();
        }
        let members = &self.members;
        let home_zone = have.first().and_then(|h| members.get(h)).map(Member::zone);
        let same_only = !self.uniform;
        let spread = self.spread && !same_only;
        let mut covered: BTreeSet<Zone> = have
            .iter()
            .filter_map(|h| members.get(h))
            .map(Member::zone)
            .collect();
        let own = members.get(&self.me).map(Member::zone);
        let excluded = self.exclude(eid);
        let mut cands: Vec<(bool, bool, f64, i64)> = Vec::new();
        for (&nid, m) in members {
            if have.contains(&nid)
                || excluded.contains(&nid)
                || !Self::replica_room(m, counts.get(&nid).copied().unwrap_or(0))
            {
                continue;
            }
            let z = m.zone();
            let other = if spread {
                covered.contains(&z)
            } else {
                Some(&z) != home_zone.as_ref()
            };
            if !spread && other && same_only {
                continue;
            }
            let u = unit(&format!("{eid}|{nid}"));
            let away = spread && Some(&z) != own.as_ref();
            cands.push((other, away, -m.capacity / -u.ln(), nid));
        }
        cands.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.3.cmp(&b.3))
        });
        let need = want - have.len();
        let picks: Vec<i64> = if spread {
            let mut picks = Vec::new();
            for &(other, _, _, nid) in &cands {
                if picks.len() >= need {
                    break;
                }
                let z = members[&nid].zone();
                if other || !covered.contains(&z) {
                    picks.push(nid);
                    covered.insert(z);
                }
            }
            picks
        } else {
            cands.iter().map(|c| c.3).take(need).collect()
        };
        for &n in &picks {
            *counts.entry(n).or_default() += 1;
        }
        picks
    }

    /// `hosts` with the zone anchor first: the recorded home while it is live, else as given.
    pub fn anchor_first(home: Option<i64>, hosts: &[i64]) -> Vec<i64> {
        match home {
            Some(h) if hosts.contains(&h) => std::iter::once(h)
                .chain(hosts.iter().copied().filter(|&x| x != h))
                .collect(),
            _ => hosts.to_vec(),
        }
    }

    /// For an expert with several copies whose new home `dst` just joined: one non-anchor copy to
    /// move there (the copy count stays the same), if `dst` passes the replica rules.
    pub fn replica_rebalance_src(
        &self,
        home: Option<i64>,
        hosts: &[i64],
        dst: i64,
        counts: &mut HashMap<i64, i64>,
    ) -> Option<i64> {
        if hosts.len() < 2 {
            return None;
        }
        let members = &self.members;
        let hosts = Self::anchor_first(home, hosts);
        let (Some(md), Some(ma)) = (members.get(&dst), members.get(&hosts[0])) else {
            return None;
        };
        if !Self::replica_room(md, counts.get(&dst).copied().unwrap_or(0)) {
            return None;
        }
        if !self.uniform && md.zone() != ma.zone() {
            return None;
        }
        let mut cands: Vec<i64> = hosts[1..].to_vec();
        if self.spread {
            let zones = |hs: &[i64]| -> BTreeSet<Zone> {
                hs.iter()
                    .filter_map(|h| members.get(h))
                    .map(Member::zone)
                    .collect()
            };
            let before = zones(&hosts);
            cands.retain(|&src| {
                let after: Vec<i64> = hosts
                    .iter()
                    .copied()
                    .filter(|&h| h != src)
                    .chain([dst])
                    .collect();
                zones(&after).is_superset(&before)
            });
            if cands.is_empty() {
                return None;
            }
        }
        let src = *cands
            .iter()
            .max_by_key(|&&h| (counts.get(&h).copied().unwrap_or(0), h))?;
        *counts.entry(dst).or_default() += 1;
        *counts.entry(src).or_default() -= 1;
        Some(src)
    }
}
