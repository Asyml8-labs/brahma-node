// SPDX-License-Identifier: AGPL-3.0-only
//! Sign-in attempts per address: `n` in `window_s`, then 429 until the window moves on.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// Addresses a limiter remembers at most.
pub const MAX_ADDRESSES: usize = 10_000;

pub struct RateLimit {
    n: usize,
    window_s: f64,
    hits: Mutex<HashMap<String, VecDeque<f64>>>,
}

impl RateLimit {
    pub fn new(n: usize, window_s: f64) -> Self {
        RateLimit {
            n,
            window_s,
            hits: Mutex::new(HashMap::new()),
        }
    }

    pub fn allow(&self, ip: &str) -> bool {
        self.allow_at(ip, super::now())
    }

    pub fn allow_at(&self, ip: &str, now: f64) -> bool {
        let mut hits = self.hits.lock().unwrap_or_else(|e| e.into_inner());
        if hits.len() >= MAX_ADDRESSES && !hits.contains_key(ip) {
            // Full: forget the addresses whose attempts all left the window, then, if that is not
            // enough, the one least recently seen. Never all of them, which would let a caller
            // with many addresses wipe everyone's count.
            let cutoff = now - self.window_s;
            hits.retain(|_, q| q.back().is_some_and(|&t| t >= cutoff));
            if hits.len() >= MAX_ADDRESSES {
                let last = |q: &VecDeque<f64>| q.back().copied().unwrap_or(f64::MIN);
                if let Some(k) = hits
                    .iter()
                    .min_by(|a, b| last(a.1).total_cmp(&last(b.1)))
                    .map(|(k, _)| k.clone())
                {
                    hits.remove(&k);
                }
            }
        }
        let q = hits.entry(ip.to_string()).or_default();
        while q.front().is_some_and(|&t| t < now - self.window_s) {
            q.pop_front();
        }
        if q.len() >= self.n {
            return false;
        }
        q.push_back(now);
        true
    }
}

impl Default for RateLimit {
    /// 40 sign-in attempts per address per 5 minutes.
    fn default() -> Self {
        Self::new(40, 300.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forty_attempts_then_wait_for_the_window() {
        let r = RateLimit::default();
        for _ in 0..40 {
            assert!(r.allow_at("1.2.3.4", 1000.0));
        }
        assert!(!r.allow_at("1.2.3.4", 1000.0));
        assert!(r.allow_at("5.6.7.8", 1000.0));
        assert!(r.allow_at("1.2.3.4", 1301.0));
    }

    #[test]
    fn many_addresses_do_not_wipe_a_busy_one() {
        let r = RateLimit::new(2, 300.0);
        assert!(r.allow_at("victim", 1000.0));
        assert!(r.allow_at("victim", 1000.0));
        for i in 0..MAX_ADDRESSES + 50 {
            r.allow_at(&format!("spray-{i}"), 999.0);
        }
        assert!(!r.allow_at("victim", 1001.0)); // still counted
        assert!(r.hits.lock().unwrap().len() <= MAX_ADDRESSES);
    }
}
