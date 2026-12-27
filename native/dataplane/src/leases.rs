// SPDX-License-Identifier: AGPL-3.0-only
//! Host liveness on the coordinator: live -> suspect -> dead (SWIM-style suspicion).
//!
//! A host is live while its own renewals keep its lease (Registry::renew) and it is in the
//! membership view. When either lapses the host becomes suspect, not dead: a GC pause, a loop
//! stall or a burst of load on the host looks the same as a crash for a few seconds, and treating
//! it as a crash re-homes every expert it holds (a full migration, and broken chats meanwhile).
//!
//! * suspect: the host leaves every route that keeps another live copy, so token nodes stop
//!   waiting on it. Routes it is the only copy of stay, held routable, for up to `hold_s`.
//! * back: a suspect host that renews again (and is in the view) goes back on the routes it left,
//!   for the experts its latest full list still claims. Nothing moved; no weights copied.
//! * probe: the coordinator pings a suspect LAN host (an indirect check, as SWIM does). A process
//!   that is gone refuses the connection: that ends the hold at once (`confirm_dead`). A host that
//!   answers, or does not answer in time, stays suspect: it may only be stalled.
//! * dead: after `hold_s` (or a refused probe) the host leaves its remaining routes; the ones left
//!   with no live copy are re-homed. Its soft state is forgotten.
//!
//! `step` is pure bookkeeping on the registry: it returns the route changes to announce, the
//! experts to re-home and one event per host transition. It does no I/O and runs in
//! O(hosts + changed routes), so the coordinator runs it every LEASE_BEAT_S.
//!
//! Stall credit: if the coordinator's own loop stalled (no step for a while), it read no renewals
//! either, so every lease live when the stall began gets the gap back, and suspicion timers do not
//! count it. Without that, one long stall would make every host suspect.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::{json, Value};

use crate::registry::{Registry, RouteRecord};

/// How often the coordinator runs `step` (seconds).
pub const LEASE_BEAT_S: f64 = 0.5;
/// A step this much later than the beat means the loop itself stalled.
pub const STALL_S: f64 = 1.0;

fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[derive(Default, Debug)]
pub struct StepResult {
    /// (route, change type)
    pub changes: Vec<(RouteRecord, &'static str)>,
    pub rehome: Vec<String>,
    pub events: Vec<(&'static str, Value)>,
}

pub struct LeaseKeeper {
    pub ttl_s: f64,
    pub hold_s: f64,
    /// None: steps come at no fixed beat, so no stall credit
    pub beat_s: Option<f64>,
    /// host -> when it became suspect
    pub suspect: BTreeMap<i64, f64>,
    /// host -> routes it left while suspect
    pub suspended: HashMap<i64, BTreeSet<String>>,
    pub why: HashMap<i64, String>,
    /// suspect host renewing again, waiting for its list
    back_since: HashMap<i64, f64>,
    /// suspects a probe found dead
    confirmed: HashSet<i64>,
    pub last_step: Option<f64>,
    pub stall_credit_s: f64,
}

impl LeaseKeeper {
    pub fn new(ttl_s: f64, hold_s: f64, beat_s: Option<f64>) -> LeaseKeeper {
        LeaseKeeper {
            ttl_s,
            hold_s: hold_s.max(0.0),
            beat_s,
            suspect: BTreeMap::new(),
            suspended: HashMap::new(),
            why: HashMap::new(),
            back_since: HashMap::new(),
            confirmed: HashSet::new(),
            last_step: None,
            stall_credit_s: 0.0,
        }
    }

    /// Give back a stall of this process's own loop (see the module note). -> seconds credited.
    pub fn credit_stall(&mut self, reg: &mut Registry, now: f64) -> f64 {
        let last = self.last_step.replace(now);
        let (Some(beat), Some(last)) = (self.beat_s, last) else {
            return 0.0;
        };
        let stall = now - last - beat;
        if stall <= STALL_S {
            return 0.0;
        }
        let began = now - stall;
        for d in [&mut reg.leases, &mut reg.holds] {
            for exp in d.values_mut() {
                if *exp > began {
                    *exp += stall;
                }
            }
        }
        for t in self.suspect.values_mut() {
            *t += stall;
        }
        self.stall_credit_s += stall;
        stall
    }

    /// A probe found the suspect host's process gone: end its hold at the next step.
    pub fn confirm_dead(&mut self, h: i64, why: &str) -> bool {
        if !self.suspect.contains_key(&h) {
            return false;
        }
        self.confirmed.insert(h);
        self.why.insert(h, why.to_string());
        true
    }

    /// The experts suspect hosts left (they may come back to them).
    pub fn held(&self) -> BTreeSet<String> {
        self.suspended.values().flatten().cloned().collect()
    }

    fn drop_state(&mut self, h: i64) {
        self.suspect.remove(&h);
        self.suspended.remove(&h);
        self.back_since.remove(&h);
        self.confirmed.remove(&h);
    }

    /// `members` is the membership view, or None while there is none yet (a coordinator that
    /// just started): then only leases count.
    pub fn step(
        &mut self,
        reg: &mut Registry,
        now: f64,
        members: Option<&BTreeSet<i64>>,
        departed: &BTreeSet<i64>,
        pending: &HashSet<String>,
    ) -> StepResult {
        let mut out = StepResult::default();
        let stall = self.credit_stall(reg, now);
        if stall > 0.0 {
            out.events
                .push(("LEASE_STALL", json!({"seconds": r2(stall)})));
        }
        let mut hosts = reg.hosts();
        hosts.extend(self.suspect.keys().copied());
        for h in hosts {
            let in_view = members.map_or(true, |m| m.contains(&h)) && !departed.contains(&h);
            if reg.lease_live(h, now) && in_view {
                if self.suspect.contains_key(&h) {
                    self.back(reg, h, now, pending, &mut out);
                }
                continue;
            }
            if reg.routes_of(h).is_empty() && !self.suspect.contains_key(&h) {
                // nothing to hold: a host no route lists. (A suspect host whose every copy had
                // another copy has no routes left either; it stays suspect, so it is put back on
                // them if it returns within the hold.)
                self.drop_state(h);
                reg.release(h);
                if !reg.lease_live(h, now) {
                    reg.forget(h);
                }
                continue;
            }
            self.back_since.remove(&h);
            let since = match self.suspect.get(&h) {
                Some(&t) => t,
                None => {
                    self.suspect.insert(h, now);
                    let why = if in_view {
                        "lease lapsed"
                    } else {
                        "left the view"
                    };
                    self.why.insert(h, why.to_string());
                    let off = reg.remove_host(h, true, now);
                    self.suspended
                        .insert(h, off.iter().map(|r| r.expert_id.clone()).collect());
                    out.events.push((
                        "HOST_SUSPECT",
                        json!({"host": h, "why": why, "off_routes": off.len(),
                               "held": reg.routes_of(h).len(), "hold_s": self.hold_s}),
                    ));
                    out.changes.extend(off.into_iter().map(|r| (r, "SUSPECT")));
                    now
                }
            };
            if now - since < self.hold_s && !self.confirmed.contains(&h) {
                reg.hold(h, now + self.ttl_s); // its sole copies stay routable while it may come back
                continue;
            }
            reg.release(h);
            let gone = reg.remove_host(h, false, now);
            let empty: Vec<String> = gone
                .iter()
                .filter(|r| r.live_hosts(now).is_empty())
                .map(|r| r.expert_id.clone())
                .collect();
            out.events.push((
                "LEASE_EXPIRED",
                json!({"host": h, "why": self.why.remove(&h).unwrap_or_default(),
                       "experts": gone.len(), "rehome": empty.len(), "suspect_s": r1(now - since)}),
            ));
            out.changes.extend(gone.into_iter().map(|r| (r, "PRUNE")));
            out.rehome.extend(empty);
            self.drop_state(h);
            if !reg.lease_live(h, now) {
                reg.forget(h);
            }
        }
        for r in reg.prune_unclaimed(now) {
            if r.live_hosts(now).is_empty() {
                out.rehome.push(r.expert_id.clone());
            }
            out.changes.push((r, "PRUNE"));
        }
        out
    }

    fn back(
        &mut self,
        reg: &mut Registry,
        h: i64,
        now: f64,
        pending: &HashSet<String>,
        out: &mut StepResult,
    ) {
        reg.release(h);
        let since = self.suspect[&h];
        let want = self.suspended.get(&h).cloned().unwrap_or_default();
        let first = *self.back_since.entry(h).or_insert(now);
        let claims = reg.claims(h).cloned();
        let fresh = claims.as_ref().is_some_and(|(_, at)| *at >= since);
        if !want.is_empty() && !fresh && now - first < self.ttl_s {
            return; // wait (up to a lease) for a full list newer than the suspicion
        }
        let claimed = claims.map(|(c, _)| c).unwrap_or_default();
        let mut restored = 0;
        for eid in want.iter().filter(|e| claimed.contains(*e)) {
            if pending.contains(eid) {
                continue;
            }
            if let Some(rec) = reg.add_host(eid, h, now) {
                out.changes.push((rec, "RECOVER"));
                restored += 1;
            }
        }
        out.events.push((
            "HOST_RECOVERED",
            json!({"host": h, "why": self.why.remove(&h).unwrap_or_default(),
                   "restored": restored, "suspect_s": r1(now - since)}),
        ));
        self.drop_state(h);
    }

    /// For the node's pages: who is suspect since when, and the hold.
    pub fn status(&self) -> Value {
        let since: serde_json::Map<String, Value> = self
            .suspect
            .iter()
            .map(|(h, t)| (h.to_string(), json!(t)))
            .collect();
        json!({"suspect_since": since, "hold_s": self.hold_s})
    }
}
