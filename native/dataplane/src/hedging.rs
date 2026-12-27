// SPDX-License-Identifier: AGPL-3.0-only
//! Hedged expert calls: when one copy of an expert answers late, ask another copy too.
//!
//! A layer's experts go out as one batch per host. Each host has a learned reply time (mean +
//! 2 x jitter, smoothed as TCP does, RFC 6298). If a host's batch is still running past that
//! point, its unanswered experts that have another live copy are re-sent there, grouped by host;
//! the first answer per expert wins (client.rs does the racing).
//!
//! Hedges are capped at a share of batches (default 10%, plus a small burst) so duplicate work
//! stays bounded. They only help when a second copy exists. Expert calls are pure functions of
//! their input, so running one twice is safe.
//!
//! Before a host has a reply history, the path model's prediction (Router::twin_prior) gives its
//! deadline, so a host is hedged on its first calls too; its own history replaces it at once.

use std::collections::HashMap;

/// Never hedge faster than this: a race costs a duplicate call.
pub const MIN_HEDGE_MS: f64 = 2.0;
/// The reply-time EWMA's gain (RFC 6298's 1/8 would be slower to follow a host that slows down).
const ALPHA: f64 = 0.2;

/// One host's reply time: smoothed mean and mean deviation (RFC 6298).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reply {
    pub ms: f64,
    pub jitter_ms: f64,
}

impl Reply {
    fn observe(&mut self, ms: f64) {
        self.jitter_ms += ALPHA * ((ms - self.ms).abs() - self.jitter_ms);
        self.ms += ALPHA * (ms - self.ms);
    }

    /// Mean + 2 x jitter: the hedge point.
    pub fn p90_ms(&self) -> f64 {
        self.ms + 2.0 * self.jitter_ms
    }

    /// Mean + 4 x jitter: what a call's deadline is scaled from.
    pub fn p99_ms(&self) -> f64 {
        self.ms + 4.0 * self.jitter_ms
    }
}

/// One engine's hedging state: reply times per host and the hedge budget's counters.
#[derive(Clone, Debug)]
pub struct Hedger {
    pub share: f64,
    pub burst: u64,
    pub min_ms: f64,
    pub enabled: bool,
    hosts: HashMap<u64, Reply>,
    /// Host batches sent (one per host per layer round).
    pub batches: u64,
    pub hedges: u64,
    /// Items a hedge answered first.
    pub wins: u64,
    pub cancelled: u64,
    /// Deadlines taken from the path model's prediction.
    pub prior_deadlines: u64,
}

impl Default for Hedger {
    fn default() -> Self {
        Hedger::new(0.1, 4, MIN_HEDGE_MS, true)
    }
}

impl Hedger {
    pub fn new(share: f64, burst: u64, min_ms: f64, enabled: bool) -> Self {
        Hedger {
            share: if share.is_finite() {
                share.max(0.0)
            } else {
                0.0
            },
            burst,
            min_ms: if min_ms.is_finite() {
                min_ms.max(0.0)
            } else {
                MIN_HEDGE_MS
            },
            enabled,
            hosts: HashMap::new(),
            batches: 0,
            hedges: 0,
            wins: 0,
            cancelled: 0,
            prior_deadlines: 0,
        }
    }

    /// A finished call's reply time (errors say nothing of speed: not observed).
    pub fn observe(&mut self, host: u64, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.hosts
            .entry(host)
            .and_modify(|r| r.observe(ms))
            .or_insert(Reply {
                ms,
                jitter_ms: ms / 2.0,
            });
    }

    pub fn reply(&self, host: u64) -> Option<Reply> {
        self.hosts.get(&host).copied()
    }

    /// Every host's reply time.
    pub fn replies(&self) -> impl Iterator<Item = (u64, Reply)> + '_ {
        self.hosts.iter().map(|(h, r)| (*h, *r))
    }

    /// How long to wait for `host` before hedging: its p90 reply time, else `prior` (the path
    /// model's (ms, jitter ms)); None when neither is known.
    pub fn deadline_ms(&mut self, host: u64, prior: Option<(f64, f64)>) -> Option<f64> {
        if let Some(r) = self.hosts.get(&host) {
            return Some(self.min_ms.max(r.p90_ms()));
        }
        let (ms, jitter) = prior?;
        self.prior_deadlines += 1;
        Some(self.min_ms.max(ms + 2.0 * jitter))
    }

    /// Whether one more hedge fits the budget.
    pub fn may_hedge(&self) -> bool {
        self.enabled && (self.hedges as f64) < self.share * self.batches as f64 + self.burst as f64
    }

    /// The hedges a round of `nhosts` batches may send.
    pub fn budget(&self, nhosts: usize) -> usize {
        if !self.enabled {
            return 0;
        }
        let cap = self.share * (self.batches + nhosts as u64) as f64 + self.burst as f64;
        (cap - self.hedges as f64).max(0.0) as usize
    }
}

/// One engine's [`Hedger`] shared by the node's Python side (`brahma._native.Hedger`) and the Rust
/// fan-out that hedges with it, with the router whose path model gives deadlines to hosts that have
/// no reply history yet.
#[derive(Default)]
pub struct SharedHedger {
    h: std::sync::Mutex<Hedger>,
    router: std::sync::Mutex<Option<std::sync::Arc<crate::routing::SharedRouter>>>,
}

impl SharedHedger {
    pub fn new(h: Hedger, router: Option<std::sync::Arc<crate::routing::SharedRouter>>) -> Self {
        SharedHedger {
            h: std::sync::Mutex::new(h),
            router: std::sync::Mutex::new(router),
        }
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut Hedger) -> R) -> R {
        let mut g = self.h.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut g)
    }

    pub fn router(&self) -> Option<std::sync::Arc<crate::routing::SharedRouter>> {
        self.router
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn set_router(&self, r: Option<std::sync::Arc<crate::routing::SharedRouter>>) {
        *self.router.lock().unwrap_or_else(|p| p.into_inner()) = r;
    }

    /// The path model's (ms, jitter ms) for `host`, from this hedger's router.
    pub fn prior(&self, host: u64) -> Option<(f64, f64)> {
        self.router()
            .and_then(|r| r.with(|r, _| r.twin_prior(host)))
    }

    /// How long to wait for `host` before hedging: its reply history, else the path model's
    /// prediction (read first: the router and the hedger are never locked together).
    pub fn deadline_ms(&self, host: u64) -> Option<f64> {
        let prior = self.prior(host);
        self.with(|h| h.deadline_ms(host, prior))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_reply_sets_mean_and_half_of_it_as_jitter() {
        let mut h = Hedger::default();
        assert_eq!(h.deadline_ms(2, None), None);
        h.observe(2, 10.0);
        assert_eq!(
            h.reply(2),
            Some(Reply {
                ms: 10.0,
                jitter_ms: 5.0
            })
        );
        assert_eq!(h.deadline_ms(2, None), Some(20.0));
        h.observe(2, 20.0);
        let r = h.reply(2).unwrap();
        assert!((r.ms - 12.0).abs() < 1e-9 && (r.jitter_ms - 6.0).abs() < 1e-9);
    }

    #[test]
    fn a_prediction_is_used_only_until_the_host_has_a_history() {
        let mut h = Hedger::new(0.1, 4, 2.0, true);
        assert_eq!(h.deadline_ms(3, Some((5.0, 1.0))), Some(7.0));
        assert_eq!(h.prior_deadlines, 1);
        assert_eq!(h.deadline_ms(3, Some((0.1, 0.0))), Some(2.0)); // never under min_ms
        h.observe(3, 40.0);
        assert_eq!(h.deadline_ms(3, Some((5.0, 1.0))), Some(80.0));
        assert_eq!(h.prior_deadlines, 2);
    }

    #[test]
    fn the_budget_is_a_share_of_batches_plus_a_burst() {
        let mut h = Hedger::new(0.1, 1, 1.0, true);
        assert!(h.may_hedge());
        assert_eq!(h.budget(10), 2);
        h.batches = 10;
        h.hedges = 2;
        assert!(!h.may_hedge());
        assert_eq!(h.budget(10), 1);
        h.enabled = false;
        assert_eq!(h.budget(100), 0);
    }

    #[test]
    fn nonsense_times_are_not_observed() {
        let mut h = Hedger::default();
        h.observe(1, f64::NAN);
        h.observe(1, -1.0);
        assert_eq!(h.reply(1), None);
    }
}
