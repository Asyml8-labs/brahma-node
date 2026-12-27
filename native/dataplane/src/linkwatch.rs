// SPDX-License-Identifier: AGPL-3.0-only
//! Link quality to each placement zone, as it changes, for the layer-to-zone plan (placement.rs).
//!
//! The coordinator plans from its own seat: every layer's routed experts go from the token node to
//! the zone that layer was given and back, so what matters is the round trip from here to each
//! zone. A zone's sample is the median, over the zone's members, of this node's recent
//! call-latency floor (routing.rs `LiveRtt::floor`, fed by expert calls already flowing: the lowest
//! call in a short window, so queueing under load does not read as a slower link); a zone with no
//! fresh traffic is pinged now and then instead (`probe_due`). Each source keeps its own estimate
//! and its own normal, so a switch between traffic and pings is not read as a change, and a call's
//! compute time is not read as link.
//!
//! Smoothing is asymmetric: a sample above the estimate pulls it up fast (`up`), one below pulls
//! it down slowly (`down`). A link that degrades shows within a few samples; one that recovers has
//! to stay recovered. The plan uses the estimates as of the last re-plan, and those change only
//! when a zone moves past `margin` (and `min_ms`) from them: at once for worse (at most one change
//! per `min_interval_s`), only after `hold_s` of staying better for better. Small changes never
//! re-plan, so placement does not flap.
//!
//! `factors()` is what the plan reads: per zone, its normal round trip (the best it has been
//! planned at) over its planned one, clamped to 0.25..1 and snapped to powers of sqrt(2). A zone
//! at its normal keeps its full share of layers; a zone running at twice its normal gets about 0.7
//! of it.
//!
//! Times are seconds on a monotonic clock, passed in. The coordinator runs the watch
//! (coordinator/links.rs).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{json, Map, Value};

/// EWMA weights for a sample above / below the estimate.
pub const UP: f64 = 0.5;
pub const DOWN: f64 = 0.05;
/// Re-plan when an estimate is this share away from the planned value...
pub const MARGIN: f64 = 0.3;
/// ...and at least this many ms away.
pub const MIN_MS: f64 = 0.5;
/// A better link must stay better this long.
pub const HOLD_S: f64 = 60.0;
/// At most one re-plan per this long.
pub const MIN_INTERVAL_S: f64 = 5.0;
pub const MIN_SAMPLES: u32 = 3;
/// A traffic estimate older than this gives way to pings.
pub const FRESH_S: f64 = 15.0;
/// A zone with no fresh traffic is pinged this often.
pub const PROBE_EVERY_S: f64 = 5.0;
pub const FACTOR: (f64, f64) = (0.25, 1.0);
pub const MAX_ZONES: usize = 256;

/// Where a sample comes from: calls already flowing, or a ping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Source {
    Traffic,
    Probe,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Traffic => "traffic",
            Source::Probe => "probe",
        }
    }
}

/// A re-plan decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Worse,
    Better,
}

impl Change {
    pub fn name(self) -> &'static str {
        match self {
            Change::Worse => "worse",
            Change::Better => "better",
        }
    }
}

#[derive(Clone, Debug)]
struct Est {
    ms: f64,
    n: u32,
    at: f64,
    last: f64,
}

/// x rounded to `d` decimals as Python's round(x, d) does.
fn round_to(x: f64, d: usize) -> f64 {
    format!("{x:.d$}").parse().unwrap_or(x)
}

/// Clamp to lo..hi and snap to the nearest power of sqrt(2), so noise does not move a factor.
pub fn snap(x: f64, lo: f64, hi: f64) -> f64 {
    let x = x.clamp(lo, hi);
    let r2 = std::f64::consts::SQRT_2;
    let p = (x.ln() / r2.ln()).round_ties_even();
    round_to(r2.powf(p).clamp(lo, hi), 4)
}

/// One sample for a zone: the median of its members' fresh live estimates (None if none).
pub fn zone_sample(estimates: impl IntoIterator<Item = Option<f64>>) -> Option<f64> {
    let mut xs: Vec<f64> = estimates.into_iter().flatten().collect();
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    Some(if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    })
}

#[derive(Clone, Debug)]
pub struct ZoneLinks {
    pub up: f64,
    pub down: f64,
    pub margin: f64,
    pub min_ms: f64,
    pub hold_s: f64,
    pub min_interval_s: f64,
    pub min_samples: u32,
    est: BTreeMap<(String, Source), Est>,
    /// zone -> (source, ms) the plan uses
    plan: BTreeMap<String, (Source, f64)>,
    /// (zone, source) -> the best planned ms
    normal: HashMap<(String, Source), f64>,
    better_since: HashMap<String, f64>,
    probed_at: HashMap<String, f64>,
    changed_at: f64,
    pub changes: u64,
}

impl Default for ZoneLinks {
    fn default() -> Self {
        ZoneLinks::new(
            UP,
            DOWN,
            MARGIN,
            MIN_MS,
            HOLD_S,
            MIN_INTERVAL_S,
            MIN_SAMPLES,
        )
    }
}

impl ZoneLinks {
    pub fn new(
        up: f64,
        down: f64,
        margin: f64,
        min_ms: f64,
        hold_s: f64,
        min_interval_s: f64,
        min_samples: u32,
    ) -> Self {
        ZoneLinks {
            up,
            down,
            margin,
            min_ms,
            hold_s,
            min_interval_s,
            min_samples,
            est: BTreeMap::new(),
            plan: BTreeMap::new(),
            normal: HashMap::new(),
            better_since: HashMap::new(),
            probed_at: HashMap::new(),
            changed_at: f64::NEG_INFINITY,
            changes: 0,
        }
    }

    /// One sample of the round trip to `zone`; garbage (not finite, not in 0..1e5 ms) is ignored.
    pub fn observe(&mut self, zone: &str, ms: f64, source: Source, now: f64) {
        if !ms.is_finite() || ms <= 0.0 || ms >= 1e5 {
            return;
        }
        let key = (zone.to_string(), source);
        let (up, down) = (self.up, self.down);
        let e = match self.est.get_mut(&key) {
            Some(e) => {
                e.ms += if ms > e.ms { up } else { down } * (ms - e.ms);
                e
            }
            None => {
                if self.est.len() >= 2 * MAX_ZONES {
                    return;
                }
                self.est.entry(key).or_insert(Est {
                    ms,
                    n: 0,
                    at: 0.0,
                    last: ms,
                })
            }
        };
        e.last = ms;
        e.n += 1;
        e.at = now;
    }

    /// (source, smoothed ms, latest sample): fresh traffic if there is any, else pings.
    fn current(&self, zone: &str, now: f64) -> Option<(Source, f64, f64)> {
        let get = |s| self.est.get(&(zone.to_string(), s));
        if let Some(t) = get(Source::Traffic) {
            if t.n >= self.min_samples && now - t.at < FRESH_S {
                return Some((Source::Traffic, t.ms, t.last));
            }
        }
        get(Source::Probe)
            .filter(|p| p.n >= self.min_samples)
            .map(|p| (Source::Probe, p.ms, p.last))
    }

    /// Every zone with an estimate, sorted.
    pub fn zones(&self) -> Vec<String> {
        self.est
            .keys()
            .map(|(z, _)| z.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Drop zones that are gone (a membership change).
    pub fn forget(&mut self, keep: &BTreeSet<String>) {
        self.est.retain(|(z, _), _| keep.contains(z));
        self.normal.retain(|(z, _), _| keep.contains(z));
        self.plan.retain(|z, _| keep.contains(z));
        self.better_since.retain(|z, _| keep.contains(z));
        self.probed_at.retain(|z, _| keep.contains(z));
    }

    /// The re-plan decision: Some when the planned values changed (worse or better), else None. A
    /// zone or source seen for the first time sets its normal and changes nothing.
    pub fn update(&mut self, now: f64) -> Option<Change> {
        let mut worse = Vec::new();
        let mut better = Vec::new();
        let mut first = Vec::new();
        for zone in self.zones() {
            let Some((src, e, last)) = self.current(&zone, now) else {
                continue;
            };
            let p = self.plan.get(&zone).copied();
            match p {
                Some((psrc, pm)) if psrc == src => {
                    if e > pm * (1.0 + self.margin) && e - pm > self.min_ms {
                        // confirmed worse: plan at the latest sample if it is higher still, so a
                        // step change is one re-plan, not several while the estimate catches up
                        worse.push((zone.clone(), src, e.max(last)));
                        self.better_since.remove(&zone);
                    } else if e * (1.0 + self.margin) < pm && pm - e > self.min_ms {
                        let since = *self.better_since.entry(zone.clone()).or_insert(now);
                        if now - since >= self.hold_s {
                            better.push((zone, src, e));
                        }
                    } else {
                        self.better_since.remove(&zone);
                    }
                }
                _ => match (p, self.normal.get(&(zone.clone(), src)).copied()) {
                    // back on a source seen before: its own normal
                    (Some(_), Some(n)) => {
                        self.plan.insert(zone, (src, n));
                    }
                    _ => first.push((zone, src, e)),
                },
            }
        }
        if !first.is_empty() && worse.is_empty() && better.is_empty() {
            for (zone, src, e) in first {
                self.set(&zone, src, e);
            }
            return None;
        }
        if (worse.is_empty() && better.is_empty()) || now - self.changed_at < self.min_interval_s {
            return None;
        }
        let kind = if worse.is_empty() {
            Change::Better
        } else {
            Change::Worse
        };
        for (zone, src, e) in first.into_iter().chain(better).chain(worse) {
            self.set(&zone, src, e);
            self.better_since.remove(&zone);
        }
        self.changed_at = now;
        self.changes += 1;
        Some(kind)
    }

    fn set(&mut self, zone: &str, src: Source, ms: f64) {
        let ms = round_to(ms, 3);
        self.plan.insert(zone.to_string(), (src, ms));
        let n = self
            .normal
            .entry((zone.to_string(), src))
            .or_insert(f64::INFINITY);
        *n = n.min(ms);
    }

    /// Zone -> share factor for the plan (1.0: at its normal). Zones never measured are absent.
    pub fn factors(&self) -> BTreeMap<String, f64> {
        self.plan
            .iter()
            .filter_map(|(zone, (src, ms))| {
                let n = *self.normal.get(&(zone.clone(), *src))?;
                (n != 0.0 && *ms > 0.0).then(|| (zone.clone(), snap(n / ms, FACTOR.0, FACTOR.1)))
            })
            .collect()
    }

    /// True when `zone` has no fresh traffic estimate and was not pinged in PROBE_EVERY_S (and
    /// then it counts as pinged now).
    pub fn probe_due(&mut self, zone: &str, now: f64) -> bool {
        if let Some(t) = self.est.get(&(zone.to_string(), Source::Traffic)) {
            if now - t.at < FRESH_S {
                return false;
            }
        }
        if let Some(at) = self.probed_at.get(zone) {
            if now - at < PROBE_EVERY_S {
                return false;
            }
        }
        self.probed_at.insert(zone.to_string(), now);
        true
    }

    /// For the pages: re-plans so far, and per zone its planned ms and source, its factor and its
    /// estimates by source.
    pub fn stats(&self) -> Value {
        let f = self.factors();
        let mut zones = Map::new();
        for z in self.zones() {
            let p = self.plan.get(&z);
            let ms: Map<String, Value> = self
                .est
                .iter()
                .filter(|((zz, _), _)| *zz == z)
                .map(|((_, s), e)| (s.name().to_string(), json!(round_to(e.ms, 2))))
                .collect();
            zones.insert(
                z.clone(),
                json!({"planned_ms": p.map(|p| p.1), "source": p.map(|p| p.0.name()),
                       "factor": f.get(&z).copied().unwrap_or(1.0), "ms": ms}),
            );
        }
        json!({"changes": self.changes, "zones": zones})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python's random.Random is not needed: a small LCG gives the jitter.
    struct Lcg(u64);
    impl Lcg {
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    fn feed(l: &mut ZoneLinks, zone: &str, ms: f64, t: f64, n: usize, src: Source) {
        for _ in 0..n {
            l.observe(zone, ms, src, t);
        }
    }

    fn with(hold_s: f64, min_interval_s: f64) -> ZoneLinks {
        ZoneLinks::new(
            UP,
            DOWN,
            MARGIN,
            MIN_MS,
            hold_s,
            min_interval_s,
            MIN_SAMPLES,
        )
    }

    #[test]
    fn small_changes_never_replan() {
        let mut rng = Lcg(3);
        let mut links = ZoneLinks::default();
        for t in 0..600 {
            for (z, base) in [("b", 4.0), ("c", 6.0)] {
                let ms = base * (1.0 + rng.uniform(-0.15, 0.15));
                feed(&mut links, z, ms, t as f64, 1, Source::Traffic);
            }
            assert_eq!(links.update(t as f64), None);
        }
        let want: BTreeMap<String, f64> = [("b".into(), 1.0), ("c".into(), 1.0)].into();
        assert_eq!(links.factors(), want);
    }

    #[test]
    fn a_degraded_link_counts_fast_and_a_recovery_only_after_holding() {
        let mut links = with(60.0, 5.0);
        let (mut worse_at, mut better_at) = (None, None);
        for t in 0..400 {
            let ms = if !(100..200).contains(&t) { 4.0 } else { 16.0 }; // c slows 4x for 100 s
            let t = t as f64;
            feed(&mut links, "c", ms, t, 1, Source::Traffic);
            feed(&mut links, "b", 4.0, t, 1, Source::Traffic);
            match links.update(t) {
                Some(Change::Worse) if worse_at.is_none() => worse_at = Some(t),
                Some(Change::Better) if better_at.is_none() => better_at = Some(t),
                _ => {}
            }
        }
        let w = worse_at.unwrap();
        assert!((100.0..=103.0).contains(&w), "{w}"); // within a few samples
        assert!(better_at.unwrap() >= 200.0 + 60.0); // recovered, then held
        assert_eq!(links.factors()["c"], 1.0);
        assert!(links.changes <= 4);
    }

    #[test]
    fn degraded_factor_and_failed_probe() {
        let mut links = with(HOLD_S, 0.0);
        feed(&mut links, "b", 5.0, 0.0, 3, Source::Traffic);
        links.update(0.0);
        feed(&mut links, "b", 20.0, 1.0, 4, Source::Traffic);
        assert_eq!(links.update(1.0), Some(Change::Worse));
        assert!(links.factors()["b"] <= 0.5);
        feed(&mut links, "z", 2000.0, 2.0, 3, Source::Probe); // a zone that only answers pings
        links.update(2.0);
        assert!(links.stats()["zones"].get("z").is_some());
        assert!(links.probe_due("q", 10.0) && !links.probe_due("q", 11.0));
        feed(&mut links, "q", 3.0, 12.0, 1, Source::Traffic);
        assert!(!links.probe_due("q", 13.0)); // fresh traffic: no ping needed
        links.forget(&["b".to_string()].into());
        assert_eq!(links.zones(), vec!["b".to_string()]);
    }

    #[test]
    fn switching_between_pings_and_traffic_is_not_a_change() {
        let mut links = with(HOLD_S, 0.0);
        feed(&mut links, "b", 1.0, 0.0, 3, Source::Probe);
        assert_eq!(links.update(0.0), None); // first sight sets the normal
        feed(&mut links, "b", 6.0, 1.0, 3, Source::Traffic); // traffic: includes compute, higher
        assert_eq!(links.update(1.0), None);
        assert_eq!(links.factors().get("b").copied().unwrap_or(1.0), 1.0);
        assert_eq!(
            zone_sample([None, Some(3.0), Some(5.0), Some(4.0)]),
            Some(4.0)
        );
        assert_eq!(zone_sample([None]), None);
        assert_eq!(zone_sample([Some(3.0), Some(5.0)]), Some(4.0));
    }

    #[test]
    #[allow(clippy::approx_constant)] // 0.7071 is sqrt(2)^-1 rounded to 4 places, as the Python returned
    fn garbage_samples_are_ignored_and_factors_snap() {
        let mut links = ZoneLinks::default();
        for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e6] {
            links.observe("b", bad, Source::Traffic, 0.0);
        }
        assert!(links.zones().is_empty());
        assert_eq!(snap(0.5, 0.25, 1.0), 0.5);
        assert_eq!(snap(0.6, 0.25, 1.0), 0.7071);
        assert_eq!(snap(0.1, 0.25, 1.0), 0.25);
        assert_eq!(snap(3.0, 0.25, 1.0), 1.0);
    }
}
