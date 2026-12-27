// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's watch of the zones' links (linkwatch.rs), for the layer-to-zone plan.
//!
//! Every LINKS_TICK, under board placement with --link-adapt on and once the first assignment is
//! made: one sample per zone of the round trip from here, the median of the zone members'
//! call-latency floors the node pushes (`floors`, routing.rs `LiveRtt::floor`: the lowest recent
//! call, so load and queueing are not read as link), else a ping now and then (a `ping` to the
//! zone's lowest member; one that fails counts as FAILED_PING_MS). When the watch
//! decides the links changed past their margin, the factors go into the policy
//! (`Policy::set_links`), a `LINKS_CHANGED` event goes to the node, and the graph plan runs at
//! once (its level 1 moves layers between zones). The factors are kept in step with the watch on
//! every tick; under ring placement or --link-adapt off there are none. `coord_graph_state`
//! carries the watch's stats under `links`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use serde_json::json;

use super::Coordinator;
use crate::discovery::now_s;
use crate::linkwatch::{zone_sample, Change, Source, ZoneLinks};
use crate::policy::Policy;

/// The watch's beat (the node's control-loop tick before).
pub const LINKS_TICK: Duration = Duration::from_secs(1);
pub const PING_TIMEOUT: Duration = Duration::from_secs(2);
/// A ping that fails counts as a very slow link.
pub const FAILED_PING_MS: f64 = 2000.0;

/// Seconds on a monotonic clock (the watch's time base).
pub fn mono_s() -> f64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// The zone plan follows the links: board placement with --link-adapt on.
pub fn links_on(pol: &Policy) -> bool {
    pol.board && pol.graph.link_adapt
}

/// Zone -> layer-share factor the plan reads: the watch's factors other than 1.0; none when the
/// plan does not follow the links.
pub fn plan_factors(pol: &Policy, links: &ZoneLinks) -> HashMap<String, f64> {
    if !links_on(pol) {
        return HashMap::new();
    }
    links
        .factors()
        .into_iter()
        .filter(|(_, f)| *f != 1.0)
        .collect()
}

impl Coordinator {
    pub(super) fn links(&self) -> MutexGuard<'_, ZoneLinks> {
        self.links.lock().unwrap()
    }

    /// Put the watch's factors into the policy when they differ. -> whether they changed.
    pub fn sync_link_factors(&self) -> bool {
        let f = {
            let pol = self.policy();
            plan_factors(&pol, &self.links())
        };
        self.set_link_factors(f)
    }

    /// The zone -> factor map the plan reads (Policy::set_links). -> whether it changed.
    pub fn set_link_factors(&self, f: HashMap<String, f64>) -> bool {
        if self.policy().links == f {
            return false;
        }
        self.policy.write().unwrap().set_links(f)
    }

    /// One sample per zone (the members' floors, else a ping when due), then the watch's re-plan
    /// decision at `now` (mono_s). On a change the factors go into the policy and an event to the
    /// node.
    pub async fn watch_links(&self, now: f64) -> Option<Change> {
        let (by_zone, floors) = {
            let pol = self.policy();
            let mut by_zone: BTreeMap<String, Vec<i64>> = BTreeMap::new();
            for (n, m) in &pol.members {
                if *n != self.node_id {
                    by_zone.entry(m.zone().to_string()).or_default().push(*n);
                }
            }
            (by_zone, pol.floors.clone())
        };
        let mut pings = Vec::new();
        {
            let mut l = self.links();
            l.forget(&by_zone.keys().cloned().collect::<BTreeSet<_>>());
            for (z, ns) in &by_zone {
                match zone_sample(ns.iter().map(|n| floors.get(n).copied())) {
                    Some(s) => l.observe(z, s, Source::Traffic, now),
                    None if l.probe_due(z, now) => pings.push((z.clone(), ns[0])),
                    None => {}
                }
            }
        }
        for (z, n) in pings {
            let t = Instant::now();
            let ms = match self.call(n, "ping", json!({}), PING_TIMEOUT).await {
                Ok(_) => t.elapsed().as_secs_f64() * 1e3,
                Err(_) => FAILED_PING_MS,
            };
            self.links().observe(&z, ms, Source::Probe, now);
        }
        let (kind, factors) = {
            let mut l = self.links();
            let kind = l.update(now);
            (kind, l.factors())
        };
        self.sync_link_factors();
        let kind = kind?;
        self.note(
            "LINKS_CHANGED",
            json!({"change": kind.name(), "factors": factors}),
        );
        Some(kind)
    }

    /// One beat: watch the links while the plan follows them, and plan again at once when they
    /// changed past their margin (the graph loop plans on its own interval otherwise).
    pub async fn links_tick(self: &Arc<Self>) {
        let (on, assigned) = {
            let p = self.policy();
            (links_on(&p), p.assigned)
        };
        if !on || !assigned {
            self.sync_link_factors();
            return;
        }
        if self.watch_links(mono_s()).await.is_some() {
            self.graph().at = now_s();
            self.graph_plan(false).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const L: usize = 24;
    const E: usize = 8;

    fn zoned() -> Value {
        let mut m = json!({});
        for (n, z) in [(1, "a"), (2, "a"), (3, "b"), (4, "b"), (5, "c"), (6, "c")] {
            m[n.to_string()] = json!({"board": 1, "capacity": 1.0, "zone": z});
        }
        m
    }

    fn policy(placement: &str, link_adapt: &str) -> Policy {
        let ids: Vec<String> = (0..L)
            .flat_map(|l| (0..E).map(move |e| format!("L{l}.E{e}")))
            .collect();
        let mut p = Policy::new(1);
        p.update(&json!({"members": zoned(), "placement": placement,
                         "graph": {"link_adapt": link_adapt},
                         "models": {"": {"ids": ids, "edge": []}}}));
        p
    }

    fn layers(p: &Policy) -> Vec<(String, Vec<i64>)> {
        let (_, s) = p.plan(None);
        let mut out: Vec<(String, Vec<i64>)> = s["zones"]
            .as_array()
            .unwrap()
            .iter()
            .map(|z| {
                let ls = z["layers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_i64)
                    .collect();
                (z["zone"].as_str().unwrap().to_string(), ls)
            })
            .collect();
        out.sort();
        out
    }

    struct Lcg(u64);
    impl Lcg {
        fn jitter(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            -0.1 + 0.2 * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    /// Per second: jittery samples to zones b and c; c is 5x slower from t=200 to t=500. The plan
    /// changes once when c degrades and once after it has stayed recovered, and stays put otherwise.
    #[test]
    fn plan_converges_on_a_topology_whose_links_change_mid_run() {
        let mut rng = Lcg(11);
        let mut links = ZoneLinks::default();
        let mut pol = policy("board", "on");
        let mut history = Vec::new();
        for t in 0..900 {
            let slow = if (200..500).contains(&t) { 5.0 } else { 1.0 };
            let t = t as f64;
            links.observe("b", 3.0 * (1.0 + rng.jitter()), Source::Traffic, t);
            links.observe("c", 3.0 * slow * (1.0 + rng.jitter()), Source::Traffic, t);
            links.update(t);
            let f = plan_factors(&pol, &links);
            pol.set_links(f);
            history.push(layers(&pol));
        }
        let changes: Vec<usize> = (1..900).filter(|&t| history[t] != history[t - 1]).collect();
        assert_eq!(changes.len(), 2, "{changes:?}");
        assert!((200..=205).contains(&changes[0]));
        assert!(changes[1] >= 500 + 60);
        assert_eq!(history[899], history[0]); // back where it started
        let c_at = |t: usize| {
            history[t]
                .iter()
                .find(|(z, _)| z == "c")
                .map_or(0, |(_, l)| l.len())
        };
        assert!(c_at(300) < c_at(100));
    }

    #[test]
    fn link_adapt_off_and_ring_placement_give_no_factors() {
        let mut links = ZoneLinks::new(
            crate::linkwatch::UP,
            crate::linkwatch::DOWN,
            crate::linkwatch::MARGIN,
            crate::linkwatch::MIN_MS,
            crate::linkwatch::HOLD_S,
            0.0,
            crate::linkwatch::MIN_SAMPLES,
        );
        for _ in 0..3 {
            links.observe("c", 3.0, Source::Traffic, 0.0);
        }
        links.update(0.0);
        for _ in 0..6 {
            links.observe("c", 30.0, Source::Traffic, 1.0);
        }
        links.update(1.0);
        assert!(!plan_factors(&policy("board", "on"), &links).is_empty());
        assert!(plan_factors(&policy("board", "off"), &links).is_empty());
        assert!(plan_factors(&policy("ring", "on"), &links).is_empty());
    }
}
