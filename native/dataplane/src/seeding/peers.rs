// SPDX-License-Identifier: AGPL-3.0-only
//! The seeding penalty book: who served bad chunks, how much to pick them, who is blocked.
//!
//! Per peer key (the Ed25519 key the pinned TLS certificate is bound to, fedcert.rs):
//!
//! * score in (0, 1], 1.0 for a peer never seen. Selection among peers that offer a package is
//!   weighted by score, so a penalized peer is picked less often.
//! * A chunk whose BLAKE3 hash is wrong: the fetch drops the peer for the rest of that fetch
//!   (fetch.rs), its score is multiplied by BAD_FACTOR and it takes one strike.
//! * A timeout, refusal or transport error: score multiplied by FAIL_FACTOR and FAIL_STRIKE
//!   strikes. (A peer that says it no longer holds a chunk is not penalized.)
//! * A good chunk: score rises by GOOD_STEP of the way back to 1.
//! * STRIKES strikes inside STRIKE_WINDOW_S block the peer for a cooling-off period, COOL_S the
//!   first time and doubling each time after, up to COOL_MAX_S. A blocked peer has weight 0.
//!   Strikes are cleared when a block starts; the block count is kept.
//!
//! Every bad chunk and every block is logged and counted in `stats`, and the last EVENTS events
//! are kept for the node's telemetry. The node also hears of every bad chunk (`on_bad`: its compute
//! reputation records a mismatch). The book persists to `<node dir>/seeding/peers.json`: written
//! at once on a penalty, and by `flush` (end of a fetch) for the good chunks.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const BAD_FACTOR: f64 = 0.25;
pub const FAIL_FACTOR: f64 = 0.9;
pub const GOOD_STEP: f64 = 0.05;
pub const FLOOR: f64 = 0.01;
pub const STRIKES: f64 = 3.0;
pub const FAIL_STRIKE: f64 = 0.25;
pub const STRIKE_WINDOW_S: f64 = 86400.0;
pub const COOL_S: f64 = 3600.0;
pub const COOL_MAX_S: f64 = 86400.0;
pub const EVENTS: usize = 64;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Row {
    pub score: f64,
    /// (unix seconds, amount)
    pub strikes: Vec<(f64, f64)>,
    pub bad: u64,
    pub fails: u64,
    pub good: u64,
    pub blocked_until: f64,
    pub blocks: u32,
}

impl Default for Row {
    fn default() -> Self {
        Row {
            score: 1.0,
            strikes: Vec::new(),
            bad: 0,
            fails: 0,
            good: 0,
            blocked_until: 0.0,
            blocks: 0,
        }
    }
}

pub type Clock = Box<dyn Fn() -> f64 + Send + Sync>;

fn wall() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

pub struct PeerBook {
    path: Option<PathBuf>,
    clock: Clock,
    rows: BTreeMap<String, Row>,
    pub stats: BTreeMap<String, u64>,
    events: VecDeque<Value>,
    dirty: bool,
}

impl PeerBook {
    /// The book kept at `path` (None: in memory only).
    pub fn open(path: Option<PathBuf>) -> PeerBook {
        Self::with_clock(path, Box::new(wall))
    }

    pub fn with_clock(path: Option<PathBuf>, clock: Clock) -> PeerBook {
        let rows = path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .unwrap_or_default();
        PeerBook {
            path,
            clock,
            rows,
            stats: BTreeMap::new(),
            events: VecDeque::new(),
            dirty: false,
        }
    }

    fn row(&self, key: &str) -> Row {
        self.rows.get(key).cloned().unwrap_or_default()
    }

    /// Write the book out if anything changed since the last write.
    pub fn flush(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(p) = &self.path {
            let raw = serde_json::to_vec(&self.rows).unwrap_or_default();
            if let Err(e) = super::store::write_private(p, &raw) {
                log::warn!("seeding: cannot save the penalty book {}: {e}", p.display());
                return;
            }
        }
        self.dirty = false;
    }

    fn put(&mut self, key: &str, row: Row) {
        self.rows.insert(key.to_string(), row);
        self.dirty = true;
    }

    fn stat(&mut self, k: &str) {
        *self.stats.entry(k.into()).or_default() += 1;
    }

    fn event(&mut self, v: Value) {
        if self.events.len() == EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(v);
    }

    pub fn score(&self, key: &str) -> f64 {
        self.row(key).score
    }

    pub fn blocked(&self, key: &str) -> bool {
        (self.clock)() < self.row(key).blocked_until
    }

    pub fn weight(&self, key: &str) -> f64 {
        if self.blocked(key) {
            0.0
        } else {
            self.score(key)
        }
    }

    fn strike(&mut self, key: &str, row: &mut Row, amount: f64, reason: &str) {
        let now = (self.clock)();
        row.strikes.retain(|s| now - s.0 < STRIKE_WINDOW_S);
        row.strikes.push((now, amount));
        if row.strikes.iter().map(|s| s.1).sum::<f64>() >= STRIKES - 1e-9 {
            let cool = COOL_MAX_S.min(COOL_S * 2f64.powi(row.blocks as i32));
            row.blocked_until = now + cool;
            row.strikes.clear();
            row.blocks += 1;
            self.stat("blocks");
            self.event(json!({"t": (now * 10.0).round() / 10.0, "peer": short(key),
                              "event": "blocked", "for_s": cool, "reason": reason}));
            log::warn!(
                "seeding: peer {} blocked for {cool:.0} s after repeated failures (last: {reason})",
                short(key)
            );
        }
    }

    /// The peer served a chunk whose hash is wrong.
    pub fn bad(&mut self, key: &str, reason: &str) {
        let mut row = self.row(key);
        row.score = FLOOR.max(row.score * BAD_FACTOR);
        row.bad += 1;
        self.stat("bad_chunks");
        let now = (self.clock)();
        self.event(json!({"t": (now * 10.0).round() / 10.0, "peer": short(key),
                          "event": "bad_chunk", "reason": reason}));
        log::warn!(
            "seeding: peer {} served a bad chunk ({reason}); score now {:.3}",
            short(key),
            row.score
        );
        self.strike(key, &mut row, 1.0, reason);
        self.put(key, row);
        self.flush();
    }

    /// A timeout, refusal or transport error.
    pub fn fail(&mut self, key: &str, reason: &str) {
        let mut row = self.row(key);
        row.score = FLOOR.max(row.score * FAIL_FACTOR);
        row.fails += 1;
        self.stat("fails");
        self.strike(key, &mut row, FAIL_STRIKE, reason);
        self.put(key, row);
        self.flush();
    }

    pub fn good(&mut self, key: &str) {
        let mut row = self.row(key);
        row.score = 1f64.min(row.score + GOOD_STEP * (1.0 - row.score));
        row.good += 1;
        self.stat("good_chunks");
        self.put(key, row);
    }

    /// A key from `keys`, weighted by weight(); None when every one has weight 0.
    pub fn pick<R: Rng + ?Sized>(&self, keys: &[String], rng: &mut R) -> Option<String> {
        let w: Vec<f64> = keys.iter().map(|k| self.weight(k)).collect();
        let total: f64 = w.iter().sum();
        if keys.is_empty() || total <= 0.0 {
            return None;
        }
        let mut r = rng.gen::<f64>() * total;
        for (k, x) in keys.iter().zip(&w) {
            if r < *x {
                return Some(k.clone());
            }
            r -= x;
        }
        keys.iter()
            .zip(&w)
            .rev()
            .find(|(_, x)| **x > 0.0)
            .map(|(k, _)| k.clone())
    }

    pub fn summary(&self) -> Value {
        let now = (self.clock)();
        let mut out = serde_json::Map::new();
        for (k, v) in &self.stats {
            out.insert(k.clone(), json!(v));
        }
        out.insert("peers".into(), json!(self.rows.len()));
        out.insert(
            "blocked".into(),
            json!(self.rows.values().filter(|r| now < r.blocked_until).count()),
        );
        let skip = self.events.len().saturating_sub(16);
        out.insert(
            "recent".into(),
            json!(self.events.iter().skip(skip).collect::<Vec<_>>()),
        );
        Value::Object(out)
    }
}

/// The first 16 hex characters of a peer key, as logs and telemetry show it.
pub fn short(key: &str) -> &str {
    &key[..key.len().min(16)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[test]
    fn scores_blocks_cools_off_and_persists() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("peers.json");
        let t = Arc::new(AtomicU64::new(1000));
        let clock = {
            let t = t.clone();
            Box::new(move || t.load(Ordering::SeqCst) as f64)
        };
        let mut b = PeerBook::with_clock(Some(path.clone()), clock);
        let (bad, good) = ("a".repeat(64), "b".repeat(64));
        assert_eq!(b.score(&bad), 1.0);
        b.bad(&bad, "chunk 1");
        assert_eq!(b.score(&bad), 0.25);
        assert!(!b.blocked(&bad));
        b.fail(&bad, "timeout");
        assert!((b.score(&bad) - 0.225).abs() < 1e-9);
        b.bad(&bad, "chunk 2");
        b.fail(&bad, "x");
        b.fail(&bad, "x");
        assert!(!b.blocked(&bad)); // 2.75 strikes
        b.fail(&bad, "x"); // 3.0
        assert!(b.blocked(&bad));
        assert_eq!(b.weight(&bad), 0.0);
        assert_eq!(b.stats["blocks"], 1);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        assert_eq!(b.pick(std::slice::from_ref(&bad), &mut rng), None);
        for _ in 0..20 {
            assert_eq!(
                b.pick(&[bad.clone(), good.clone()], &mut rng),
                Some(good.clone())
            );
        }
        // the block ends after COOL_S; the next one lasts twice as long
        t.store(1000 + COOL_S as u64, Ordering::SeqCst);
        assert!(!b.blocked(&bad));
        for _ in 0..3 {
            b.bad(&bad, "again");
        }
        assert!(b.blocked(&bad));
        t.store(1000 + 3 * COOL_S as u64 - 1, Ordering::SeqCst);
        assert!(b.blocked(&bad));
        // good chunks raise the score a step at a time
        b.good(&good);
        assert_eq!(b.score(&good), 1.0);
        let before = b.score(&bad);
        b.good(&bad);
        assert!((b.score(&bad) - (before + GOOD_STEP * (1.0 - before))).abs() < 1e-12);
        b.flush();
        let s = b.summary();
        assert_eq!(s["peers"], 2);
        assert_eq!(s["blocked"], 1);
        assert_eq!(
            s["recent"].as_array().unwrap().last().unwrap()["event"],
            "blocked"
        );
        // persisted
        let again = PeerBook::with_clock(Some(path), Box::new(move || 1000.0 + 3.0 * COOL_S - 1.0));
        assert!(again.blocked(&bad));
        assert_eq!(again.score(&bad), b.score(&bad));
        // weighted: a penalized peer is picked less often
        let mut b = PeerBook::open(None);
        b.bad(&bad, "x");
        let n = (0..2000)
            .filter(|_| b.pick(&[bad.clone(), good.clone()], &mut rng) == Some(bad.clone()))
            .count();
        assert!((200..600).contains(&n), "{n}");
    }
}
