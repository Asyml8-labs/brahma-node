// SPDX-License-Identifier: AGPL-3.0-only
//! Co-activation placement in the coordinator: the routing statistics of this node and its
//! trusted LAN members merged (routestats.rs), their heaviest edges kept as hexastore facts
//! (coact.rs), the plan over them (hyperplace.rs, or graphplace.rs with --graph-objective pairs),
//! the moves that carry it out a few per tick, the homes they leave (persisted in the registry's
//! `graph` section) and the hot experts that get extra copies (--hot-expert-copies).
//!
//! Two levels decide where an expert goes. Level 1: under board placement, an expert whose anchor
//! sits outside the zone its layer now has (the zone plan moved the layer) moves to its policy home
//! in the new zone; these moves always go first. Level 2: inside each group (policy.rs
//! `graph_groups`), the solver from where each expert is, or will be; its moves are kept only if
//! they gain `min_gain` of the graph's weight, and at most `max_moves` of a group's experts move
//! per plan. Without enough statistics level 2 keeps the policy's hash.
//!
//! Each member's `routing_stats` (the token loop records them) come from the node over the
//! bridge; the hexastore is this process's own (hexastore.rs, `store_scan` and `store_write`
//! called directly). Slow links come from the call-latency floors the node pushes (`floors`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value};

use super::placer::{anchor, Live};
use super::Coordinator;
use crate::coact::{self, Triple};
use crate::discovery::now_s;
use crate::graphplace::{self, NodeSpec, Options};
use crate::hyperplace;
use crate::policy::Policy;
use crate::routestats::{self, Merged};

/// The graph loop's beat.
pub const GRAPH_TICK: Duration = Duration::from_secs(1);
/// After the members change, a plan comes this soon (s) rather than at the interval.
pub const REPLAN_AFTER_CHANGE_S: f64 = 10.0;
/// --hot-expert-copies: an expert firing on this share of its layer's tokens is hot.
pub const HOT_SHARE: f64 = 0.5;
pub const STATS_TIMEOUT: Duration = Duration::from_secs(10);
pub const STORE_TIMEOUT: Duration = Duration::from_secs(60);
/// a planned move's priority over level-2 moves
const ZONE_GAIN: f64 = 1e12;

/// The loop's state (one per coordinator).
#[derive(Default)]
pub struct GraphSt {
    /// expert -> the node the plan moved it to (mirrored into the policy)
    pub homes: HashMap<String, i64>,
    /// moves still to make
    pub target: BTreeMap<String, i64>,
    gain: HashMap<String, f64>,
    quota: HashMap<i64, i64>,
    /// where each expert's anchor was at the plan
    anchors: HashMap<String, i64>,
    /// this model's members at the plan
    members: Vec<i64>,
    pub report: Value,
    pub(super) at: f64,
    hot_at: f64,
    migrating: bool,
    /// the facts this coordinator last wrote (None: not read yet)
    facts: Option<BTreeSet<Triple>>,
    node_factors: BTreeMap<i64, f64>,
    /// the placement the homes belong to; None until loaded
    board: Option<bool>,
    pub counts: BTreeMap<String, f64>,
}

impl GraphSt {
    pub fn new() -> GraphSt {
        GraphSt {
            at: now_s(),
            hot_at: now_s(),
            ..Default::default()
        }
    }
}

fn hosted_counts(live: &Live) -> HashMap<i64, i64> {
    let mut c = HashMap::new();
    for (_, hs, _) in live.values() {
        for &h in hs {
            *c.entry(h).or_default() += 1;
        }
    }
    c
}

/// The primary model's shape (layers, experts per layer) from its ids.
fn shape(pol: &Policy) -> (usize, usize) {
    let (mut l, mut e) = (0, 0);
    for id in pol.primary_ids() {
        let (a, b) = graphplace::parse_eid(id);
        l = l.max(a + 1);
        e = e.max(b + 1);
    }
    (l, e)
}

/// What the plan reads of the policy and the routes, per group.
pub struct GroupIn {
    pub nodes: Vec<i64>,
    pub experts: Vec<String>,
    /// edge-layer experts that only trusted nodes may take
    pub edge: HashSet<String>,
    pub untrusted: HashSet<i64>,
}

/// The planner's inputs: groups, each primary expert's policy home (`base`) and anchor, and under
/// board placement the experts whose anchor sits outside the zone their layer now has (`level1`,
/// to their policy home first).
pub struct GraphInputs {
    pub groups: Vec<GroupIn>,
    pub base: HashMap<String, i64>,
    pub level1: BTreeMap<String, i64>,
    pub anchors: HashMap<String, i64>,
}

pub fn graph_inputs(pol: &Policy, live: &Live) -> GraphInputs {
    let same = pol.same_model(&pol.members);
    let untrusted = pol.untrusted(&same);
    let groups = pol
        .graph_groups()
        .into_iter()
        .map(|(_, nodes, experts)| GroupIn {
            edge: if untrusted.is_empty() {
                HashSet::new()
            } else {
                experts.iter().filter(|e| pol.is_edge(e)).cloned().collect()
            },
            untrusted: untrusted.iter().copied().collect(),
            nodes,
            experts,
        })
        .collect();
    let base: HashMap<String, i64> = pol
        .primary_ids()
        .iter()
        .map(|e| (e.clone(), pol.base_home(e, None)))
        .collect();
    let (mut level1, mut anchors) = (BTreeMap::new(), HashMap::new());
    for e in pol.primary_ids() {
        let Some((_, hs, home)) = live.get(e) else {
            continue;
        };
        let ms: Vec<i64> = hs
            .iter()
            .copied()
            .filter(|h| same.contains_key(h))
            .collect();
        let Some(&a) = Policy::anchor_first(*home, &ms).first() else {
            continue;
        };
        anchors.insert(e.clone(), a);
        let want = base[e];
        if pol.board && pol.group_key(a, &same) != pol.group_key(want, &same) {
            level1.insert(e.clone(), want);
        }
    }
    GraphInputs {
        groups,
        base,
        level1,
        anchors,
    }
}

/// Within one group: a node whose call-latency floor is far above the group's median gets a
/// smaller share of experts and activations, by median/floor snapped to powers of two (1/16 at
/// least). Its few experts are then cold ones grouped together, so few tokens wait on its link.
/// A node with no measurement keeps 1.
pub fn node_link_factors(pol: &Policy, nodes: &[i64]) -> BTreeMap<i64, f64> {
    if !pol.graph.link_adapt {
        return BTreeMap::new();
    }
    let floors: Vec<(i64, f64)> = nodes
        .iter()
        .filter(|&&n| n != pol.me)
        .filter_map(|&n| Some((n, *pol.floors.get(&n)?)))
        .collect();
    if floors.len() < 2 {
        return BTreeMap::new();
    }
    let mut known: Vec<f64> = floors.iter().map(|x| x.1).collect();
    known.sort_by(f64::total_cmp);
    let med = known[known.len() / 2];
    floors
        .into_iter()
        .filter(|&(_, f)| f - med > 2.0 && f > 1.5 * med)
        .map(|(n, f)| {
            (
                n,
                (2f64.powf(((med / f).log2() + 0.5).floor())).max(1.0 / 16.0),
            )
        })
        .collect()
}

fn get_f(r: &Value, k: &str) -> f64 {
    r.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

impl Coordinator {
    pub(super) fn graph(&self) -> std::sync::MutexGuard<'_, GraphSt> {
        self.graph.lock().unwrap()
    }

    /// Mirror the homes into the policy (its `home` follows them) and the registry's file.
    fn publish_homes(&self) {
        let (homes, board) = {
            let g = self.graph();
            (g.homes.clone(), g.board.unwrap_or(false))
        };
        let saved = json!({"placement": if board { "board" } else { "ring" }, "homes": homes});
        self.policy.write().unwrap().set_graph_homes(homes);
        self.st.lock().unwrap().reg.save_graph(saved);
    }

    fn set_graph_home(&self, eid: &str, nid: i64) {
        let changed = self.graph().homes.insert(eid.to_string(), nid) != Some(nid);
        if changed {
            self.publish_homes();
        }
    }

    /// Back to the policy's hash: homes and pending moves go (the placement policy changed).
    pub fn clear_graph(&self) {
        {
            let mut g = self.graph();
            g.homes.clear();
            g.target.clear();
            g.gain.clear();
            g.quota.clear();
        }
        self.publish_homes();
    }

    /// The placement policy changed (ring <-> board): back to its hash.
    pub(super) fn placement_changed(&self) {
        let board = self.policy().board;
        let loaded = {
            let mut g = self.graph();
            let l = g.board.is_some();
            g.board = Some(board);
            l
        };
        if loaded {
            self.clear_graph();
        }
    }

    /// The homes saved for this placement, once the node has told which placement runs.
    fn load_graph_homes(&self) {
        let board = self.policy().board;
        let saved = self.st.lock().unwrap().reg.graph().clone();
        let mine = saved.get("placement").and_then(Value::as_str)
            == Some(if board { "board" } else { "ring" });
        let ids: HashSet<String> = self.policy().primary_ids().iter().cloned().collect();
        let homes: HashMap<String, i64> = if mine {
            saved
                .get("homes")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .filter(|(e, _)| ids.contains(*e))
                .filter_map(|(e, n)| Some((e.clone(), n.as_i64()?)))
                .collect()
        } else {
            HashMap::new()
        };
        {
            let mut g = self.graph();
            g.board = Some(board);
            g.homes = homes;
        }
        self.publish_homes();
    }

    // -- statistics -----------------------------------------------------------------------------

    /// This node's routing counts plus every trusted LAN member's of this model, merged.
    pub async fn gather_routing_stats(&self) -> Merged {
        let (peers, l, e) = {
            let pol = self.policy();
            let peers: Vec<i64> = pol
                .same_model(&pol.members)
                .iter()
                .filter(|(&n, m)| n == self.node_id || (m.key.is_none() && !m.public && m.trusted))
                .map(|(n, _)| *n)
                .chain(std::iter::once(self.node_id))
                .collect::<BTreeSet<i64>>()
                .into_iter()
                .collect();
            let (l, e) = shape(&pol);
            (peers, l, e)
        };
        let calls = peers
            .iter()
            .map(|&n| self.call(n, "routing_stats", json!({}), STATS_TIMEOUT));
        let parts: Vec<Value> = futures::future::join_all(calls)
            .await
            .into_iter()
            .filter_map(Result::ok)
            .collect();
        tokio::task::spawn_blocking(move || routestats::merge(&parts, l, e))
            .await
            .unwrap_or_else(|_| Merged::new(l, e))
    }

    async fn read_coact_facts(&self, m: &str) -> Result<BTreeSet<Triple>, String> {
        let mut scans = vec![
            json!(["pos", coact::RDF_TYPE, coact::COACT]),
            json!(["pos", coact::RDF_TYPE, coact::FOLLOWS]),
        ];
        for p in [
            coact::EDGE_OF,
            coact::EDGE_FROM,
            coact::EDGE_TO,
            coact::RATE,
            coact::ACT_RATE,
            coact::TOKENS,
        ] {
            scans.push(json!(["pso", p, null]));
        }
        let r = tokio::time::timeout(
            STORE_TIMEOUT,
            self.link.store(
                "store_scan",
                json!({"scans": scans, "max_rows": coact::MAX_ROWS}),
            ),
        )
        .await
        .map_err(|_| "store_scan timed out".to_string())??;
        let pre = format!("{m}:");
        Ok(r.get("rows")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|t| {
                let a = t.as_array()?;
                let s = |i: usize| a.get(i).and_then(Value::as_str).map(str::to_string);
                Some((s(0)?, s(1)?, s(2)?))
            })
            .filter(|t| t.0.starts_with(&pre))
            .collect())
    }

    /// Write the merged statistics' heaviest edges into the hexastore as facts (only what
    /// changed), then return the statistics read back from those facts: the graph the partition
    /// uses. A coordinator that restarted plans from the facts before new statistics arrive. If
    /// the store cannot be read, the fresh statistics are used.
    pub async fn coactivation_graph(&self, fresh: Merged) -> Merged {
        let (m, min_tokens) = {
            let pol = self.policy();
            let m = if pol.coact_model.is_empty() {
                "model".to_string()
            } else {
                pol.coact_model.clone()
            };
            (m, pol.graph.min_tokens)
        };
        let (l, e) = (fresh.layers, fresh.experts);
        let r: Result<Merged, String> = async {
            let known = self.graph().facts.clone();
            let known = match known {
                Some(k) => k,
                None => self.read_coact_facts(&m).await?, // what an earlier run left
            };
            let mut facts = known.clone();
            if !fresh.empty() && fresh.tokens >= min_tokens {
                let keep = coact::edge_entities(&known);
                let want = coact::facts(&fresh, &m, None, &keep);
                let add: Vec<&Triple> = want.difference(&known).collect();
                let drop: Vec<&Triple> = known.difference(&want).collect();
                if !add.is_empty() || !drop.is_empty() {
                    tokio::time::timeout(
                        STORE_TIMEOUT,
                        self.link
                            .store("store_write", json!({"add": add, "drop": drop})),
                    )
                    .await
                    .map_err(|_| "store_write timed out".to_string())??;
                }
                *self
                    .graph()
                    .counts
                    .entry("coact_facts_written".into())
                    .or_default() += (add.len() + drop.len()) as f64;
                facts = want;
            }
            self.graph().facts = Some(facts);
            let back = self.read_coact_facts(&m).await?;
            Ok(coact::merged(&back, &m, l, e))
        }
        .await;
        match r {
            Ok(mut g) if !g.empty() => {
                g.edges = fresh.edges; // top-k sets are not facts
                g
            }
            Ok(_) => fresh,
            Err(err) => {
                log::warn!(
                    "co-activation facts unavailable ({err}); planning from fresh statistics"
                );
                fresh
            }
        }
    }

    // -- the plan -------------------------------------------------------------------------------

    /// Queue the moves that bring experts to where the two placement levels want them (module
    /// note). `force`: even with fewer tokens than `min_tokens`. -> the plan's report.
    pub async fn graph_plan(&self, force: bool) -> Value {
        let (cfg, inputs, members, fixed) = {
            let live = self.live();
            let pol = self.policy();
            let pending = self.st.lock().unwrap().pending.clone();
            let fixed: HashSet<String> = pending
                .into_iter()
                .chain(pol.pinned.iter().cloned())
                .chain(pol.cloned.iter().cloned())
                .collect();
            (
                pol.graph.clone(),
                graph_inputs(&pol, &live),
                pol.same_model(&pol.members),
                fixed,
            )
        };
        let level1: BTreeMap<String, i64> = inputs
            .level1
            .iter()
            .filter(|(e, _)| !fixed.contains(*e))
            .map(|(e, n)| (e.clone(), *n))
            .collect();
        let stats = if cfg.on {
            let fresh = self.gather_routing_stats().await;
            Some(self.coactivation_graph(fresh).await)
        } else {
            None
        };
        let tokens = stats.as_ref().map_or(0.0, |s| s.tokens.round());
        let enough = stats
            .as_ref()
            .is_some_and(|s| !s.empty() && (tokens >= cfg.min_tokens || force));
        struct Job {
            eids: Vec<String>,
            spec: BTreeMap<i64, NodeSpec>,
            start: HashMap<String, i64>,
            edge: HashSet<String>,
            untrusted: HashSet<i64>,
            cap: i64,
        }
        let mut jobs = Vec::new();
        let mut factors = BTreeMap::new();
        if enough {
            let hosted = hosted_counts(&self.live());
            let anchors = &inputs.anchors;
            for g in &inputs.groups {
                let nodes: HashSet<i64> = g.nodes.iter().copied().collect();
                let eids: Vec<String> = g
                    .experts
                    .iter()
                    .filter(|e| !fixed.contains(*e) && anchors.contains_key(*e))
                    .cloned()
                    .collect();
                if eids.is_empty() {
                    continue;
                }
                let start: HashMap<String, i64> = eids
                    .iter()
                    .map(|e| {
                        let a = anchors[e];
                        let s = if nodes.contains(&a) {
                            a
                        } else {
                            level1.get(e).or(inputs.base.get(e)).copied().unwrap_or(a)
                        };
                        (e.clone(), s)
                    })
                    .collect();
                let mut busy = hosted.clone(); // copies that are not anchors of these experts
                for e in &eids {
                    if nodes.contains(&anchors[e]) {
                        *busy.entry(anchors[e]).or_default() -= 1;
                    }
                }
                let slow = node_link_factors(&self.policy(), &g.nodes);
                factors.extend(slow.iter().map(|(n, f)| (*n, *f)));
                let spec = g
                    .nodes
                    .iter()
                    .map(|n| {
                        let m = &members[n];
                        let b = busy.get(n).copied().unwrap_or(0).max(0);
                        let ns = NodeSpec {
                            capacity: m.capacity * slow.get(n).copied().unwrap_or(1.0),
                            max_experts: m.max_experts.map(|r| (r - b).max(1)),
                        };
                        (*n, ns)
                    })
                    .collect();
                let cap = ((cfg.max_moves * eids.len() as f64) as i64).max(1);
                jobs.push(Job {
                    eids,
                    spec,
                    start,
                    edge: g.edge.clone(),
                    untrusted: g.untrusted.clone(),
                    cap,
                });
            }
        }
        let t0 = now_s();
        let (cross, pairs) = (cfg.cross_weight, cfg.pairs);
        let n_jobs = jobs.len();
        let stats_for = stats.clone();
        let (solved, reports) = tokio::task::spawn_blocking(move || {
            let mut out_all = BTreeMap::new();
            let mut reports = Vec::new();
            for j in &jobs {
                let eligible = |e: &str, n: i64| !j.edge.contains(e) || !j.untrusted.contains(&n);
                let opts = Options {
                    eligible: Some(&eligible),
                    cross_weight: cross,
                    max_moves: Some(j.cap),
                    ..Options::default()
                };
                let (out, rep) = if pairs {
                    graphplace::solve(&j.eids, &j.spec, stats_for.as_ref(), &j.start, &opts)
                } else {
                    hyperplace::solve(&j.eids, &j.spec, stats_for.as_ref(), &j.start, &opts)
                };
                out_all.extend(out);
                reports.push(serde_json::to_value(&rep).unwrap_or(Value::Null));
            }
            (out_all, reports)
        })
        .await
        .unwrap_or_default();
        let total: f64 = reports.iter().map(|r| get_f(r, "total_weight")).sum();
        let gain: f64 = reports
            .iter()
            .map(|r| get_f(r, "objective") - get_f(r, "objective_start"))
            .sum();
        let improvement = if total != 0.0 { gain / total } else { 0.0 };
        let level2_ok = !solved.is_empty() && improvement >= cfg.min_gain;
        let mut target = level1.clone();
        if level2_ok {
            for (e, n) in &solved {
                if inputs.anchors.get(e) != Some(n) {
                    target.insert(e.clone(), *n);
                }
            }
        } else {
            // level 1 still lands where level 2 would start it
            for e in level1.keys() {
                if let Some(n) = solved.get(e) {
                    target.insert(e.clone(), *n);
                }
            }
        }
        target.retain(|e, n| inputs.anchors.get(e) != Some(n));
        let mut gains: HashMap<String, f64> = target
            .keys()
            .map(|e| {
                (
                    e.clone(),
                    if level1.contains_key(e) {
                        ZONE_GAIN
                    } else {
                        0.0
                    },
                )
            })
            .collect();
        if level2_ok {
            for r in &reports {
                for (e, g) in r
                    .get("gain")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                {
                    if gains.contains_key(e) && !level1.contains_key(e) {
                        gains.insert(e.clone(), g.as_f64().unwrap_or(0.0));
                    }
                }
            }
        }
        let quota: HashMap<i64, i64> = reports
            .iter()
            .flat_map(|r| {
                r.get("quota")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
            })
            .filter_map(|(n, q)| Some((n.parse().ok()?, q.as_i64()?)))
            .collect();
        let col = |k: &str| -> Vec<Value> {
            reports
                .iter()
                .map(|r| r.get(k).cloned().unwrap_or(Value::Null))
                .collect()
        };
        let solver: Vec<Value> = reports
            .iter()
            .map(|r| r.get("solver").cloned().unwrap_or(json!("pairs")))
            .collect();
        let report = json!({
            "t": now_s(), "tokens": tokens, "sources": stats.as_ref().map_or(0, |s| s.sources),
            "seconds": ((now_s() - t0) * 100.0).round() / 100.0, "groups": n_jobs,
            "moves": target.len(), "zone_moves": level1.len(),
            "improvement": (improvement * 1e4).round() / 1e4, "accepted": level2_ok,
            "skipped": if enough || !cfg.on { Value::Null } else { json!("not enough routing statistics") },
            "coact_inside": col("coact_inside"), "coact_inside_start": col("coact_inside_start"),
            "cross_inside": col("cross_inside"), "cross_inside_start": col("cross_inside_start"),
            "solver": solver, "hosts_per_set": col("hosts_per_set"),
            "hosts_per_set_start": col("hosts_per_set_start"),
        });
        let n_moves = target.len();
        {
            let mut g = self.graph();
            g.anchors = inputs.anchors;
            g.members = members.keys().copied().collect();
            g.target = target;
            g.gain = gains;
            g.quota = quota;
            g.report = report.clone();
            g.node_factors = factors;
        }
        if n_moves > 0 || level2_ok {
            self.note(
                "GRAPH_PLAN",
                json!({"moves": n_moves, "zone_moves": level1.len(),
                       "improvement": report["improvement"], "tokens": tokens}),
            );
        }
        report
    }

    // -- the moves ------------------------------------------------------------------------------

    /// Start up to `budget` of the plan's moves through the two-phase move, so in-flight calls on
    /// the old host still complete. A move waits while its destination is at its quota (+1 for a
    /// swap in progress) or the expert cooled down from another change; a plasticity pin or clone
    /// drops it from the plan. -> moves made.
    pub async fn graph_migrate(self: &Arc<Self>, mut budget: usize) -> usize {
        let now = now_s();
        let live = self.live();
        let mut counts = hosted_counts(&live);
        let (order, quota, anchors) = {
            let g = self.graph();
            let mut order: Vec<(String, i64)> =
                g.target.iter().map(|(e, n)| (e.clone(), *n)).collect();
            order.sort_by(|a, b| {
                let ga = g.gain.get(&a.0).copied().unwrap_or(0.0);
                let gb = g.gain.get(&b.0).copied().unwrap_or(0.0);
                gb.total_cmp(&ga).then_with(|| a.0.cmp(&b.0))
            });
            (order, g.quota.clone(), g.anchors.clone())
        };
        let (excluded, members, pinned, cloned, cooldown): (
            HashMap<String, BTreeSet<i64>>,
            BTreeSet<i64>,
            _,
            _,
            f64,
        ) = {
            let pol = self.policy();
            let ex = order
                .iter()
                .take(4 * budget + 16)
                .map(|(e, _)| (e.clone(), pol.exclude(e)))
                .collect();
            (
                ex,
                pol.members.keys().copied().collect(),
                pol.pinned.clone(),
                pol.cloned.clone(),
                pol.graph.cooldown_s,
            )
        };
        let (pending, changed) = {
            let st = self.st.lock().unwrap();
            (st.pending.clone(), st.changed.clone())
        };
        let mut jobs = Vec::new();
        let mut drop = Vec::new();
        for (eid, dst) in order {
            if budget == 0 {
                break;
            }
            let Some((v, hs, home)) = live.get(&eid).cloned() else {
                drop.push(eid);
                continue;
            };
            let hosts: Vec<i64> = hs.into_iter().filter(|h| members.contains(h)).collect();
            if hosts.is_empty()
                || !members.contains(&dst)
                || pinned.contains(&eid)
                || cloned.contains(&eid)
                || excluded.get(&eid).is_some_and(|x| x.contains(&dst))
            {
                drop.push(eid);
                continue;
            }
            if pending.contains(&eid) || now - changed.get(&eid).copied().unwrap_or(0.0) < cooldown
            {
                continue;
            }
            if hosts.contains(&dst) {
                // a copy is there already: it becomes the anchor
                drop.push(eid.clone());
                if home == Some(dst)
                    || self.cas(&eid, v, &hosts, Some(dst), "COACTIVATION").await["committed"]
                        == json!(true)
                {
                    self.set_graph_home(&eid, dst);
                }
                continue;
            }
            if !excluded.contains_key(&eid) {
                continue; // beyond this pass's look-ahead
            }
            let c = counts.get(&dst).copied().unwrap_or(0);
            if c > quota.get(&dst).copied().unwrap_or(c + 1) {
                continue;
            }
            *counts.entry(dst).or_default() += 1;
            if let Some(src) = anchors.get(&eid) {
                *counts.entry(*src).or_default() -= 1;
            }
            let me = self.clone();
            jobs.push(async move { me.graph_move(&eid, dst).await });
            budget -= 1;
        }
        {
            let mut g = self.graph();
            for e in drop {
                g.target.remove(&e);
            }
        }
        let done = futures::future::join_all(jobs)
            .await
            .into_iter()
            .filter(|&ok| ok)
            .count();
        let (empty, homes) = {
            let g = self.graph();
            (g.target.is_empty(), g.homes.len())
        };
        if empty {
            self.note("GRAPH_DONE", json!({"homes": homes}));
        }
        done
    }

    /// One move of the plan, from the expert's anchor copy as the registry has it then.
    async fn graph_move(&self, eid: &str, dst: i64) -> bool {
        let src = anchor(&self.live(), eid);
        let r = self
            .place_json(eid, src, dst, false, "COACTIVATION", true, Some(dst))
            .await;
        self.record(&r);
        {
            let mut g = self.graph();
            if g.target.get(eid) == Some(&dst) {
                g.target.remove(eid);
            }
        }
        let ok = r["moved"] == json!(true);
        if ok {
            self.set_graph_home(eid, dst);
        }
        ok
    }

    // -- hot experts ----------------------------------------------------------------------------

    /// --hot-expert-copies: the experts firing on at least HOT_SHARE of their layer's tokens get
    /// their extra copies. A copy stays once made.
    pub async fn refresh_hot(self: &Arc<Self>, force: bool) -> Value {
        let (copies, min_tokens) = {
            let p = self.policy();
            (p.hot_copies, p.graph.min_tokens)
        };
        if copies <= 1 {
            return json!({"on": false});
        }
        let stats = self.gather_routing_stats().await;
        let hot_n = || self.policy().hot.len();
        if stats.tokens <= 0.0 || (stats.tokens < min_tokens && !force) {
            return json!({"on": true, "hot": hot_n(), "added": 0, "tokens": stats.tokens});
        }
        {
            let mut pol = self.policy.write().unwrap();
            let known: HashSet<String> = pol.expert_ids().into_iter().collect();
            for l in 0..stats.layers {
                for e in 0..stats.experts {
                    let id = format!("L{l}.E{e}");
                    if stats.act(l, e) >= HOT_SHARE * stats.tokens && known.contains(&id) {
                        pol.hot.insert(id);
                    }
                }
            }
        }
        let added = self.top_up().await;
        json!({"on": true, "hot": hot_n(), "added": added, "tokens": stats.tokens})
    }

    // -- the loop and the node's ops ------------------------------------------------------------

    /// One beat: load the saved homes (once the placement is known), start a few of the queued
    /// moves, and plan again every `interval_s`, or soon after the members change.
    pub async fn graph_tick(self: &Arc<Self>) {
        let (assigned, cfg, hot_copies, same) = {
            let p = self.policy();
            (
                p.assigned,
                p.graph.clone(),
                p.hot_copies,
                p.same_model(&p.members)
                    .keys()
                    .copied()
                    .collect::<Vec<i64>>(),
            )
        };
        if !assigned {
            return;
        }
        if self.graph().board.is_none() {
            self.load_graph_homes();
        }
        let start = {
            let mut g = self.graph();
            let go = !g.target.is_empty() && !g.migrating;
            if go {
                g.migrating = true;
            }
            go
        };
        if start {
            // in the background: a move copies weights, and the beat must go on
            let me = self.clone();
            let n = cfg.moves_per_tick;
            tokio::spawn(async move {
                me.graph_migrate(n).await;
                me.graph().migrating = false;
            });
        }
        let now = now_s();
        let (plan, hot) = {
            let mut g = self.graph();
            let changed = !g.members.is_empty() && g.members != same;
            let plan = (cfg.on && now - g.at >= cfg.interval_s)
                || (changed && now - g.at >= REPLAN_AFTER_CHANGE_S);
            if plan {
                g.at = now;
            }
            let hot = hot_copies > 1 && now - g.hot_at >= cfg.interval_s;
            if hot {
                g.hot_at = now;
            }
            (plan, hot)
        };
        if plan {
            self.graph_plan(false).await;
        }
        if hot {
            let me = self.clone();
            tokio::spawn(async move {
                me.refresh_hot(false).await;
            });
        }
    }

    /// `coord_graph_plan`: plan now (`force`: even with few tokens); with `wait`, also make every
    /// move before answering; `rounds` (with wait): plan again after each round's moves, up to N
    /// plans, until a plan has nothing to move.
    pub async fn graph_plan_op(self: &Arc<Self>, p: &Value) -> Value {
        let wait = p.get("wait") == Some(&json!(true));
        let force = p.get("force") == Some(&json!(true));
        let rounds = if wait {
            p.get("rounds")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .clamp(1, 16)
        } else {
            1
        };
        let timeout = p.get("timeout").and_then(Value::as_f64).unwrap_or(600.0);
        let mut summary = Vec::new();
        let mut rep = Value::Null;
        for _ in 0..rounds {
            self.graph().at = now_s();
            rep = self.graph_plan(force).await;
            if wait {
                let (t0, n) = (now_s(), self.policy().graph.moves_per_tick);
                while !self.graph().target.is_empty() && now_s() - t0 < timeout {
                    if self.graph().migrating {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        continue;
                    }
                    if self.graph_migrate(n).await == 0 {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
            }
            let mut s = Map::new();
            for k in [
                "moves",
                "improvement",
                "accepted",
                "coact_inside",
                "coact_inside_start",
                "cross_inside",
                "cross_inside_start",
            ] {
                s.insert(k.into(), rep.get(k).cloned().unwrap_or(Value::Null));
            }
            summary.push(Value::Object(s));
            if rep["accepted"] != json!(true) || rep["moves"].as_u64().unwrap_or(0) == 0 {
                break;
            }
        }
        let g = self.graph();
        rep["pending_moves"] = json!(g.target.len());
        rep["homes"] = json!(g.homes.len());
        rep["rounds"] = json!(summary);
        rep["ok"] = json!(true);
        rep
    }

    /// The moves the plan still has to make (expert -> destination).
    pub fn graph_targets(&self) -> BTreeMap<String, i64> {
        self.graph().target.clone()
    }

    /// `coord_graph_state`: on or off, homes, pending moves, the last report, slow-link factors,
    /// the zones' links (coordinator/links.rs).
    pub fn graph_state(&self) -> Value {
        let pol = self.policy();
        let g = self.graph();
        json!({"ok": true, "on": pol.graph.on, "homes": g.homes.len(), "pending_moves": g.target.len(),
               "report": g.report, "placement": if pol.board { "board" } else { "ring" },
               "coactivation_facts": g.facts.as_ref().map_or(0, |f| f.len()),
               "node_factors": g.node_factors.iter().map(|(n, f)| (n.to_string(), json!(f))).collect::<Map<_, _>>(),
               "counts": g.counts, "hot": pol.hot.len(), "links": self.links().stats()})
    }
}
