// SPDX-License-Identifier: AGPL-3.0-only
//! Plasticity and homeostasis in the coordinator, from the members' fresh reports (`node_report`
//! and the node's own push, telemetry.rs), a tick each time the node asks (`coord_telemetry`):
//!
//! 1. sprouting: a hot expert whose host queues calls gets a clone on an idle node, near the
//!    board that calls it most;
//! 2. cool-down: a clone whose traffic stayed below the low-water mark retires (routes first,
//!    then the copy drains);
//! 3. migration: a single-copy expert called mostly from one remote board moves there, and is
//!    pinned (rebalance leaves it alone);
//! 4. hibernation: an idle node flushes its RAM to disk and joins the available pool.
//!
//! Every move goes through `place` (placer.rs): the policy decides what may go where. Each expert
//! waits `migrate_cooldown_s` after any change before another; at most `max_moves_per_tick` start
//! per tick. A clone or pin whose move fails is taken off again.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde_json::{json, Value};

use super::Coordinator;
use crate::discovery::now_s;

/// The thresholds (the node's PlasticityConfig), pushed under "plasticity".
#[derive(Clone, Debug, PartialEq)]
pub struct PlasticityCfg {
    pub plasticity: bool,
    pub homeostasis: bool,
    pub window_s: f64,
    pub migrate_min_calls: f64,
    pub migrate_affinity: f64,
    pub migrate_cooldown_s: f64,
    pub max_moves_per_tick: usize,
    pub sprout_queue_depth: f64,
    pub sprout_min_rate: f64,
    pub max_clones: usize,
    pub clone_idle_rate: f64,
    pub clone_retire_after_s: f64,
    pub hibernate_idle_s: f64,
}

impl Default for PlasticityCfg {
    fn default() -> Self {
        PlasticityCfg {
            plasticity: true,
            homeostasis: true,
            window_s: 6.0,
            migrate_min_calls: 40.0,
            migrate_affinity: 0.70,
            migrate_cooldown_s: 15.0,
            max_moves_per_tick: 4,
            sprout_queue_depth: 3.0,
            sprout_min_rate: 25.0,
            max_clones: 3,
            clone_idle_rate: 2.0,
            clone_retire_after_s: 10.0,
            hibernate_idle_s: 8.0,
        }
    }
}

impl PlasticityCfg {
    pub fn update(&mut self, v: &Value) {
        let f = |k: &str, cur: f64| {
            v.get(k)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .unwrap_or(cur)
        };
        let b = |k: &str, cur: bool| v.get(k).and_then(Value::as_bool).unwrap_or(cur);
        self.plasticity = b("plasticity", self.plasticity);
        self.homeostasis = b("homeostasis", self.homeostasis);
        self.window_s = f("window_s", self.window_s).max(1e-3);
        self.migrate_min_calls = f("migrate_min_calls", self.migrate_min_calls);
        self.migrate_affinity = f("migrate_affinity", self.migrate_affinity);
        self.migrate_cooldown_s = f("migrate_cooldown_s", self.migrate_cooldown_s);
        self.max_moves_per_tick =
            f("max_moves_per_tick", self.max_moves_per_tick as f64).max(0.0) as usize;
        self.sprout_queue_depth = f("sprout_queue_depth", self.sprout_queue_depth);
        self.sprout_min_rate = f("sprout_min_rate", self.sprout_min_rate);
        self.max_clones = f("max_clones", self.max_clones as f64).max(0.0) as usize;
        self.clone_idle_rate = f("clone_idle_rate", self.clone_idle_rate);
        self.clone_retire_after_s = f("clone_retire_after_s", self.clone_retire_after_s);
        self.hibernate_idle_s = f("hibernate_idle_s", self.hibernate_idle_s);
    }
}

/// One member's telemetry as the loop reads it.
#[derive(Clone, Debug, Default)]
pub struct Tele {
    pub status: Option<String>,
    pub busy: f64,
    pub pressure: f64,
    pub idle_s: f64,
    pub resident: bool,
    /// expert -> (calls, busy, rejects, calls by caller board)
    pub experts: BTreeMap<String, ExpertTele>,
}

#[derive(Clone, Debug, Default)]
pub struct ExpertTele {
    pub calls: f64,
    pub busy: f64,
    pub rejects: f64,
    pub by_board: BTreeMap<i64, f64>,
}

fn num(v: Option<&Value>) -> f64 {
    v.and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .map_or(0.0, |x| x.clamp(0.0, 1e12))
}

impl Tele {
    /// From the node's cleaned report (telemetry.rs `clean`).
    pub fn from_json(v: &Value) -> Tele {
        let experts = v
            .get("experts")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .map(|(e, s)| {
                let by_board = s
                    .get("by_board")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .filter_map(|(b, n)| Some((b.parse().ok()?, num(Some(n)))))
                    .collect();
                let t = ExpertTele {
                    calls: num(s.get("calls")),
                    busy: num(s.get("busy")),
                    rejects: num(s.get("rejects")),
                    by_board,
                };
                (e.clone(), t)
            })
            .collect();
        Tele {
            status: v.get("status").and_then(Value::as_str).map(str::to_string),
            busy: num(v.get("busy")),
            pressure: num(v.get("pressure")),
            idle_s: num(v.get("idle_s")),
            resident: v
                .get("resident")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty()),
            experts,
        }
    }
}

/// The loop's state.
#[derive(Default)]
pub struct PlastSt {
    /// expert -> nodes holding a clone of it
    pub clones: BTreeMap<String, BTreeSet<i64>>,
    /// experts migrated toward their callers' board
    pub pinned: BTreeSet<String>,
    low_since: HashMap<(String, i64), f64>,
    pub fresh: BTreeMap<i64, Tele>,
    running: bool,
}

/// One expert's calls summed over the hosts the registry lists it on.
#[derive(Default)]
struct Stat {
    calls: f64,
    by_board: BTreeMap<i64, f64>,
    hosts: BTreeMap<i64, ExpertTele>,
}

/// The board calling most (the lowest board on a tie).
fn top_board(by_board: &BTreeMap<i64, f64>) -> Option<i64> {
    let mut best: Option<(i64, f64)> = None;
    for (&b, &c) in by_board {
        if best.map_or(true, |(_, bc)| c > bc) {
            best = Some((b, c));
        }
    }
    best.map(|x| x.0)
}

impl Coordinator {
    pub(super) fn plast(&self) -> std::sync::MutexGuard<'_, PlastSt> {
        self.plast.lock().unwrap()
    }

    /// Mirror the pins and clones into the policy (rebalance and the graph plan leave them be).
    fn publish_marks(&self) {
        let (pinned, cloned) = {
            let p = self.plast();
            (
                p.pinned.iter().cloned().collect(),
                p.clones
                    .iter()
                    .filter(|(_, hs)| !hs.is_empty())
                    .map(|(e, _)| e.clone())
                    .collect(),
            )
        };
        let mut pol = self.policy.write().unwrap();
        pol.pinned = pinned;
        pol.cloned = cloned;
    }

    /// `coord_telemetry`: a plasticity tick over the members' fresh reports starts unless one
    /// runs. -> the clones (the node's pages show them).
    pub fn telemetry(self: &Arc<Self>) -> Value {
        let fresh: BTreeMap<i64, Tele> = self
            .fresh_reports()
            .iter()
            .map(|(&n, t)| (n, Tele::from_json(t)))
            .collect();
        let start = {
            let mut p = self.plast();
            p.fresh = fresh;
            !std::mem::replace(&mut p.running, true)
        };
        if start {
            let me = self.clone();
            tokio::spawn(async move {
                me.plasticity_tick().await;
                me.plast().running = false;
            });
        }
        self.plasticity_state()
    }

    /// A plasticity tick is running (tests wait for it).
    pub fn plasticity_running(&self) -> bool {
        self.plast().running
    }

    pub fn plasticity_state(&self) -> Value {
        let p = self.plast();
        let clones: serde_json::Map<String, Value> = p
            .clones
            .iter()
            .filter(|(_, hs)| !hs.is_empty())
            .map(|(e, hs)| (e.clone(), json!(hs)))
            .collect();
        let cfg = self.policy().plasticity.clone();
        json!({"ok": true, "clones": clones, "pinned": p.pinned,
               "plasticity": cfg.plasticity, "homeostasis": cfg.homeostasis})
    }

    /// A clone whose copy left its route (its host died, or an edge-layer copy left an untrusted
    /// host) is no clone any more.
    fn prune_clones(&self) {
        let live = self.live();
        let changed = {
            let mut p = self.plast();
            let mut changed = false;
            for (eid, hs) in p.clones.iter_mut() {
                let keep: BTreeSet<i64> = live
                    .get(eid)
                    .map(|r| r.1.iter().copied().filter(|h| hs.contains(h)).collect())
                    .unwrap_or_default();
                if keep != *hs {
                    *hs = keep;
                    changed = true;
                }
            }
            p.clones.retain(|_, hs| !hs.is_empty());
            changed
        };
        if changed {
            self.publish_marks();
        }
    }

    /// One tick of the four steps (module note).
    pub async fn plasticity_tick(self: &Arc<Self>) {
        self.prune_clones();
        let (cfg, assigned, n_members) = {
            let pol = self.policy();
            (pol.plasticity.clone(), pol.assigned, pol.members.len())
        };
        // alone, there is nowhere to move or copy an expert
        if !assigned || !(cfg.plasticity || cfg.homeostasis) || n_members < 2 {
            return;
        }
        let now = now_s();
        let live = self.live();
        let fresh = self.plast().fresh.clone();
        let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
        for (nid, t) in &fresh {
            for (eid, s) in &t.experts {
                // a node's word counts only for experts the registry has on it
                if !live.get(eid).is_some_and(|r| r.1.contains(nid)) {
                    continue;
                }
                let st = stats.entry(eid.clone()).or_default();
                st.calls += s.calls;
                for (b, n) in &s.by_board {
                    *st.by_board.entry(*b).or_default() += n;
                }
                st.hosts.insert(*nid, s.clone());
            }
        }
        let mut order: Vec<&String> = stats.keys().collect();
        order.sort_by(|a, b| stats[*b].calls.total_cmp(&stats[*a].calls));
        let (pending, changed) = {
            let st = self.st.lock().unwrap();
            (st.pending.clone(), st.changed.clone())
        };
        let cooled =
            |eid: &str| now - changed.get(eid).copied().unwrap_or(0.0) >= cfg.migrate_cooldown_s;
        let (excluded, members, foreign): (HashMap<String, BTreeSet<i64>>, _, _) = {
            let pol = self.policy();
            (
                stats.keys().map(|e| (e.clone(), pol.exclude(e))).collect(),
                pol.members.clone(),
                pol.foreign(),
            )
        };
        let mut budget = cfg.max_moves_per_tick;
        let mut planned: HashMap<i64, i64> = HashMap::new();
        let mut moves: Vec<(String, i64, i64, bool, &'static str)> = Vec::new();
        let mut retires: Vec<(String, i64)> = Vec::new();
        let mut hibernate: Vec<i64> = Vec::new();
        if cfg.homeostasis {
            // 1. sprouting onto an idle or super-compute node
            for eid in &order {
                if budget == 0 {
                    break;
                }
                let st = &stats[*eid];
                let Some(hosts) = live.get(*eid).map(|r| r.1.clone()) else {
                    continue;
                };
                if pending.contains(*eid) || !cooled(eid) {
                    continue;
                }
                let rate = st.calls / cfg.window_s;
                let mut hottest: Option<(i64, f64)> = None;
                for (&h, s) in &st.hosts {
                    if hottest.map_or(true, |(_, b)| s.busy > b) {
                        hottest = Some((h, s.busy));
                    }
                }
                let Some((hot_host, hot_busy)) = hottest else {
                    continue;
                };
                let overloaded = st.hosts.values().map(|s| s.rejects).sum::<f64>() > 0.0;
                if rate < cfg.sprout_min_rate || (hot_busy < cfg.sprout_queue_depth && !overloaded)
                {
                    continue;
                }
                let Some(board) = top_board(&st.by_board).filter(|_| hosts.len() <= cfg.max_clones)
                else {
                    continue; // a peer may report calls from no board
                };
                let mut exclude: BTreeSet<i64> = hosts.iter().copied().collect();
                exclude.extend(excluded.get(*eid).into_iter().flatten());
                let Some(b) = self.pick_borrower(&fresh, &exclude, board, &planned) else {
                    continue;
                };
                *planned.entry(b).or_default() += 1;
                self.plast()
                    .clones
                    .entry((*eid).clone())
                    .or_default()
                    .insert(b);
                moves.push(((*eid).clone(), hot_host, b, true, "SPROUTING"));
                budget -= 1;
            }
            // 2. cool-down: clones whose traffic stayed below the low-water mark retire
            let clones = self.plast().clones.clone();
            for (eid, hs) in clones {
                for h in hs {
                    let calls = stats
                        .get(&eid)
                        .and_then(|s| s.hosts.get(&h))
                        .map_or(0.0, |s| s.calls);
                    let key = (eid.clone(), h);
                    let mut p = self.plast();
                    if calls / cfg.window_s < cfg.clone_idle_rate {
                        let since = *p.low_since.entry(key.clone()).or_insert(now);
                        if now - since >= cfg.clone_retire_after_s && budget > 0 {
                            p.low_since.remove(&key);
                            retires.push(key);
                            budget -= 1;
                        }
                    } else {
                        p.low_since.remove(&key);
                    }
                }
            }
            // 4. hibernation of idle nodes (flush RAM to NVMe, join the available pool)
            for (&nid, t) in &fresh {
                if nid != self.node_id
                    && !foreign.contains(&nid)
                    && t.status.as_deref() == Some("ACTIVE")
                    && t.resident
                    && t.idle_s >= cfg.hibernate_idle_s
                {
                    hibernate.push(nid);
                }
            }
        }
        if cfg.plasticity {
            // 3. migration toward the board that calls an expert most
            let clones = self.plast().clones.clone();
            for eid in &order {
                if budget == 0 {
                    break;
                }
                let st = &stats[*eid];
                let Some(hosts) = live.get(*eid).map(|r| r.1.clone()) else {
                    continue;
                };
                if pending.contains(*eid)
                    || clones.get(*eid).is_some_and(|c| !c.is_empty())
                    || !cooled(eid)
                    || hosts.len() != 1
                    || st.calls < cfg.migrate_min_calls
                {
                    continue;
                }
                let host = hosts[0];
                let hb = members.get(&host).map(|m| m.board);
                let remote: BTreeMap<i64, f64> = st
                    .by_board
                    .iter()
                    .filter(|(b, _)| Some(**b) != hb)
                    .map(|(b, c)| (*b, *c))
                    .collect();
                let Some(b) = top_board(&remote) else {
                    continue;
                };
                if remote[&b] / st.calls < cfg.migrate_affinity {
                    continue;
                }
                let mut exclude: BTreeSet<i64> = BTreeSet::from([host]);
                exclude.extend(excluded.get(*eid).into_iter().flatten());
                let Some(t) = self.pick_on_board(&fresh, b, &exclude, &planned, &live) else {
                    continue;
                };
                *planned.entry(t).or_default() += 1;
                self.plast().pinned.insert((*eid).clone());
                moves.push(((*eid).clone(), host, t, false, "MIGRATION"));
                budget -= 1;
            }
        }
        if moves.is_empty() && retires.is_empty() && hibernate.is_empty() {
            return;
        }
        self.publish_marks();
        let mv = moves.into_iter().map(|(eid, src, dst, keep, change)| {
            let me = self.clone();
            async move {
                let ok = me.place(&eid, Some(src), dst, keep, change, false).await;
                if !ok {
                    // the mark set before the move comes off, or every later pass leaves it alone
                    let mut p = me.plast();
                    if keep {
                        if let Some(hs) = p.clones.get_mut(&eid) {
                            hs.remove(&dst);
                        }
                    } else {
                        p.pinned.remove(&eid);
                    }
                }
            }
        });
        let rt = retires.into_iter().map(|(eid, h)| {
            let me = self.clone();
            async move {
                if let Ok(r) = me.retire_clone(&eid, h).await {
                    me.record(&r);
                    if r["retired"] == json!(true) {
                        if let Some(hs) = me.plast().clones.get_mut(&eid) {
                            hs.remove(&h);
                        }
                    }
                }
            }
        });
        let hb = hibernate.into_iter().map(|nid| {
            let me = self.clone();
            async move {
                match me.call(nid, "hibernate", json!({}), super::MOVE_STEP).await {
                    Ok(r) => {
                        if let Some(t) = me.plast().fresh.get_mut(&nid) {
                            t.status = Some("HIBERNATING".into());
                        }
                        me.note(
                            "HIBERNATION",
                            json!({"node": nid, "flushed": r.get("flushed")}),
                        );
                    }
                    Err(e) => log::debug!("hibernate {nid}: {e}"),
                }
            }
        });
        futures::join!(
            futures::future::join_all(mv),
            futures::future::join_all(rt),
            futures::future::join_all(hb)
        );
        self.publish_marks();
    }

    /// The node a clone goes to: capacity over load, the available pool first, near the callers
    /// (or the server uplink, board 0) preferred; never a node under memory pressure.
    pub fn pick_borrower(
        &self,
        fresh: &BTreeMap<i64, Tele>,
        exclude: &BTreeSet<i64>,
        board: i64,
        planned: &HashMap<i64, i64>,
    ) -> Option<i64> {
        let pol = self.policy();
        let mut best: Option<(i64, f64)> = None;
        for (&nid, t) in fresh {
            if exclude.contains(&nid) || t.pressure > 0.3 {
                continue;
            }
            let m = pol.members.get(&nid);
            let cap = m.map_or(1.0, |m| m.capacity);
            let mut score =
                cap / (1.0 + t.busy + 2.0 * planned.get(&nid).copied().unwrap_or(0) as f64);
            if t.status.as_deref() == Some("HIBERNATING") || t.idle_s > 2.0 {
                score *= 1.5; // available pool first
            }
            if m.is_some_and(|m| m.board == board || m.board == 0) {
                score *= 1.3; // near the callers, or the server uplink
            }
            if score > best.map_or(0.0, |b| b.1) {
                best = Some((nid, score));
            }
        }
        best.map(|b| b.0)
    }

    /// The least loaded member of `board` for a migrating expert.
    pub fn pick_on_board(
        &self,
        fresh: &BTreeMap<i64, Tele>,
        board: i64,
        exclude: &BTreeSet<i64>,
        planned: &HashMap<i64, i64>,
        live: &super::placer::Live,
    ) -> Option<i64> {
        let mut counts: HashMap<i64, i64> = planned.clone();
        for (_, hs, _) in live.values() {
            for h in hs {
                *counts.entry(*h).or_default() += 1;
            }
        }
        let pol = self.policy();
        let mut best: Option<(i64, f64)> = None;
        for (&nid, m) in &pol.members {
            if m.board != board || exclude.contains(&nid) {
                continue;
            }
            let p = fresh.get(&nid).map_or(0.0, |t| t.pressure);
            let s = (p + 0.1) * (1.0 + counts.get(&nid).copied().unwrap_or(0) as f64) / m.capacity;
            if best.map_or(true, |b| s < b.1) {
                best = Some((nid, s));
            }
        }
        best.map(|b| b.0)
    }

    /// `coord_retire_surplus`: one copy beyond what its expert wants (placer.rs surplus_copy),
    /// retired through the clone cool-down's path. -> the copy, when it was retired.
    pub async fn retire_surplus(&self, short_only: bool) -> Value {
        let pick = {
            let (live, busy) = (self.live(), self.busy());
            super::placer::surplus_copy(&self.policy(), &live, &busy, short_only)
        };
        let Some((eid, host)) = pick else {
            return json!({"ok": true, "copy": null});
        };
        match self.retire_clone(&eid, host).await {
            Ok(r) => {
                self.record(&r);
                let done = r["retired"] == json!(true);
                json!({"ok": true, "copy": if done { json!([eid, host]) } else { Value::Null },
                       "picked": [eid, host]})
            }
            Err(e) => json!({"ok": false, "error": e}),
        }
    }
}
