// SPDX-License-Identifier: AGPL-3.0-only
//! Expert routing on a token node: which live copy of an expert each call goes to.
//!
//! The registry (expert -> hosts, compare-and-set versions, leases) runs in the coordinator's
//! front (registry.rs, leases.rs). [`Router`] runs on every token node: a cache of the routes it
//! fetched or was sent, invalidated by version, and the host choice: board and link penalties,
//! far-copy and zone rules, verification trust, kernel precision, and load splitting between
//! copies (power of two choices on reported queue depth and service time; greedy set cover for
//! a whole layer).
//!
//! What it knows about each host comes from the node ([`Facts`]: membership, the federation
//! handshake, verification, the path model) and from the calls it times itself ([`LiveRtt`]).

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// An inter-board trunk round trip (10 ms) costs 4.0.
pub const RTT_PENALTY_PER_MS: f64 = 0.4;

/// What the node knows about a host (membership, handshake, verification, the path model).
#[derive(Debug, Clone, PartialEq)]
pub struct Facts {
    pub board: i64,
    pub capacity: f64,
    /// The federation handshake round trip this node timed, ms. Some: a federated peer.
    pub rtt_ms: Option<f64>,
    /// A LAN member (no federation key): the path model's latency may apply to it.
    pub lan: bool,
    /// The --zone label.
    pub zone: Option<String>,
    /// How exact its expert kernels are (0 = FP32; lower is more exact).
    pub precision: i32,
    /// Verification's routing weight: 0 = refused, 1 = full.
    pub trust: f64,
    /// A member of another model: its routes are not this model's.
    pub foreign: bool,
}

impl Default for Facts {
    fn default() -> Self {
        Facts {
            board: 0,
            capacity: 1.0,
            rtt_ms: None,
            lan: true,
            zone: None,
            precision: 0,
            trust: 1.0,
            foreign: false,
        }
    }
}

/// A round trip in ms, or None when not a finite number in 0.01..=10000.
pub fn sane_ms(v: f64) -> Option<f64> {
    (v.is_finite() && (0.01..=10_000.0).contains(&v)).then_some(v)
}

pub const LIVE_MIN_SAMPLES: u64 = 5;
pub const LIVE_MAX_AGE: Duration = Duration::from_secs(30);
pub const LIVE_MAX_HOSTS: usize = 512;
pub const FLOOR_WINDOW: Duration = Duration::from_secs(10);

/// One host's live call latency: RFC 6298 smoothing, and the lowest latency over the last
/// FLOOR_WINDOW..2x (two half-window buckets).
#[derive(Debug, Clone)]
pub struct Link {
    pub ms: f64,
    pub jitter_ms: f64,
    pub samples: u64,
    pub last: Instant,
    bucket: Instant,
    min_now: f64,
    min_prev: Option<f64>,
}

/// Per-host EWMA of the expert-call latencies this node timed itself (network round trip plus the
/// peer's queueing and compute). A peer cannot make these smaller than its real path.
#[derive(Debug, Clone)]
pub struct LiveRtt {
    pub max_hosts: usize,
    pub links: HashMap<u64, Link>,
}

impl Default for LiveRtt {
    fn default() -> Self {
        LiveRtt {
            max_hosts: LIVE_MAX_HOSTS,
            links: HashMap::new(),
        }
    }
}

impl LiveRtt {
    pub fn observe(&mut self, host: u64, ms: f64, now: Instant) {
        let Some(ms) = sane_ms(ms) else { return };
        if !self.links.contains_key(&host) && self.links.len() >= self.max_hosts {
            if let Some(old) = self
                .links
                .iter()
                .min_by_key(|(_, l)| l.last)
                .map(|(h, _)| *h)
            {
                self.links.remove(&old);
            }
        }
        let l = self.links.entry(host).or_insert(Link {
            ms,
            jitter_ms: ms / 2.0,
            samples: 0,
            last: now,
            bucket: now,
            min_now: ms,
            min_prev: None,
        });
        if l.samples > 0 {
            const A: f64 = 0.2;
            l.jitter_ms += A * ((ms - l.ms).abs() - l.jitter_ms);
            l.ms += A * (ms - l.ms);
            let since = now.saturating_duration_since(l.bucket);
            if since >= FLOOR_WINDOW {
                l.min_prev = (since < 2 * FLOOR_WINDOW).then_some(l.min_now);
                l.bucket = now;
                l.min_now = ms;
            } else {
                l.min_now = l.min_now.min(ms);
            }
        }
        l.samples += 1;
        l.last = now;
    }

    fn fresh(&self, host: u64, now: Instant) -> Option<&Link> {
        self.links.get(&host).filter(|l| {
            l.samples >= LIVE_MIN_SAMPLES && now.saturating_duration_since(l.last) <= LIVE_MAX_AGE
        })
    }

    /// Smoothed ms, or None until it has enough fresh samples.
    pub fn estimate(&self, host: u64, now: Instant) -> Option<f64> {
        self.fresh(host, now).map(|l| l.ms)
    }

    /// The lowest call latency over the last FLOOR_WINDOW..2x: the network floor plus an unqueued
    /// call's compute. Queueing leaves it alone, a slower link raises it.
    pub fn floor(&self, host: u64, now: Instant) -> Option<f64> {
        self.fresh(host, now)
            .map(|l| l.min_prev.map_or(l.min_now, |p| p.min(l.min_now)))
    }

    /// Smoothed ms once it has enough samples, however old: far-copy avoidance keeps skipping a
    /// slow host it no longer calls instead of rediscovering it every LIVE_MAX_AGE.
    pub fn last_known(&self, host: u64) -> Option<f64> {
        self.links
            .get(&host)
            .filter(|l| l.samples >= LIVE_MIN_SAMPLES)
            .map(|l| l.ms)
    }
}

/// Every live copy of an expert is on a host verification refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused;

#[derive(Debug, Clone)]
pub struct Route {
    pub version: u64,
    pub hosts: Vec<u64>,
    pub fetched: Instant,
}

/// splitmix64: a small seeded stream for the weighted draws.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An index drawn by weight (the last positive one when rounding runs past the end; the
    /// first when no weight is positive).
    fn weighted(&mut self, w: &[f64]) -> usize {
        let total: f64 = w.iter().filter(|x| **x > 0.0).sum();
        if total <= 0.0 || !total.is_finite() {
            return 0;
        }
        let mut u = self.next() * total;
        let mut last = 0;
        for (i, &x) in w.iter().enumerate() {
            if x <= 0.0 {
                continue;
            }
            last = i;
            u -= x;
            if u < 0.0 {
                return i;
            }
        }
        last
    }
}

pub const LOAD_FRESH: Duration = Duration::from_secs(2);
pub const SVC_ALPHA: f64 = 0.2;
/// One more host in a layer (a LAN round trip), per unit of link penalty.
pub const BASE_RPC_MS: f64 = 2.0;
/// Costs within 10% count as equal: the static weights decide.
pub const LOAD_TIE: f64 = 0.10;
/// A fresh reported queue this deep turns load-aware choice on.
pub const BUSY_QUEUE: f64 = 8.0;
pub const FAR_RATIO: f64 = 4.0;
/// Versions count compare-and-set writes (+1 each): far below this.
pub const MAX_VERSION: u64 = 1 << 40;
/// A broadcast can't leap so far ahead that real updates look stale.
pub const MAX_JUMP: u64 = 1 << 16;

/// Routes by copy count, routes with no near copy, and some of those (expert, hosts).
pub type RouteShape = (Vec<(usize, u64)>, u64, Vec<(String, Vec<u64>)>);

/// Route cache and host choice for one token node.
pub struct Router {
    pub node_id: u64,
    /// Far-copy avoidance: a copy is far when its live latency is over this and over FAR_RATIO
    /// times the nearest measured candidate. 0: off.
    pub far_ms: f64,
    /// A cached route older than this is served while the node refreshes it.
    pub max_age: Duration,
    facts: HashMap<u64, Facts>,
    /// The path model is in use (nettwin.rs): LAN latencies come from it until measured.
    twin_active: bool,
    twin: HashMap<u64, (f64, f64)>,
    pub live: LiveRtt,
    cache: HashMap<String, Route>,
    inflight: HashMap<u64, u32>,
    qdepth: HashMap<u64, (f64, Instant)>,
    svc_ms: HashMap<u64, f64>,
    rng: Rng,
    pub misses: u64,
    pub invalidations: u64,
    /// Bumped whenever an expert's cached copies or version change or a route is dropped: what
    /// the engine's direct routes were learned under.
    pub generation: u64,
    pub stale_served: u64,
    pub far_skips: u64,
    pub zone_skips: u64,
}

impl Router {
    pub fn new(node_id: u64, far_ms: f64, max_age: Duration) -> Self {
        Router {
            node_id,
            far_ms: if far_ms.is_finite() && far_ms > 0.0 {
                far_ms
            } else {
                0.0
            },
            max_age,
            facts: HashMap::new(),
            twin_active: false,
            twin: HashMap::new(),
            live: LiveRtt::default(),
            cache: HashMap::new(),
            inflight: HashMap::new(),
            qdepth: HashMap::new(),
            svc_ms: HashMap::new(),
            rng: Rng(node_id),
            misses: 0,
            invalidations: 0,
            generation: 0,
            stale_served: 0,
            far_skips: 0,
            zone_skips: 0,
        }
    }

    // -- what the node tells it ----------------------------------------------------------

    /// The whole host table (a membership view): hosts not in it get the defaults.
    pub fn set_hosts(&mut self, hosts: impl IntoIterator<Item = (u64, Facts)>) {
        self.facts = hosts.into_iter().collect();
    }

    pub fn set_host(&mut self, host: u64, f: Facts) {
        self.facts.insert(host, f);
    }

    pub fn facts(&self, host: u64) -> Option<&Facts> {
        self.facts.get(&host)
    }

    /// Verification's routing weight for a host (0 = refused).
    pub fn set_trust(&mut self, host: u64, trust: f64) {
        self.facts.entry(host).or_default().trust = if trust.is_finite() {
            trust.max(0.0)
        } else {
            0.0
        };
    }

    /// The path model: whether it is in use, and its predicted (ms, jitter ms) to each member.
    pub fn set_twin(&mut self, active: bool, preds: impl IntoIterator<Item = (u64, f64, f64)>) {
        self.twin_active = active;
        self.twin = preds
            .into_iter()
            .filter_map(|(h, v, j)| {
                let j = if j.is_finite() { j.max(0.0) } else { 0.0 };
                sane_ms(v).map(|v| (h, (v, j)))
            })
            .collect();
    }

    /// The path model's (ms, jitter ms) for `host` while it is in use: the hedger's deadline
    /// before the host has a reply history.
    pub fn twin_prior(&self, host: u64) -> Option<(f64, f64)> {
        if !self.twin_active {
            return None;
        }
        self.twin.get(&host).copied()
    }

    fn fact(&self, host: u64) -> Facts {
        self.facts.get(&host).cloned().unwrap_or_default()
    }

    fn capacity(&self, host: u64) -> f64 {
        self.facts.get(&host).map_or(1.0, |f| {
            if f.capacity.is_finite() {
                f.capacity
            } else {
                1.0
            }
        })
    }

    fn trust(&self, host: u64) -> f64 {
        self.facts.get(&host).map_or(1.0, |f| f.trust)
    }

    pub fn precision(&self, host: u64) -> i32 {
        self.facts.get(&host).map_or(0, |f| f.precision)
    }

    fn usable_host(&self, host: u64) -> bool {
        !self.facts.get(&host).is_some_and(|f| f.foreign)
    }

    /// The federation handshake round trip to a federated peer (None for LAN members).
    fn rtt(&self, host: u64) -> Option<f64> {
        self.facts
            .get(&host)
            .and_then(|f| f.rtt_ms.and_then(sane_ms))
    }

    /// The fresh live estimate to a federated peer.
    fn live_fed(&self, host: u64, now: Instant) -> Option<f64> {
        self.rtt(host)?;
        self.live.estimate(host, now)
    }

    /// Expected call latency to a LAN member while the path model is in use: the live estimate,
    /// else the model's prediction.
    fn lan_ms(&self, host: u64, now: Instant) -> Option<f64> {
        if !self.twin_active || !self.facts.get(&host).is_some_and(|f| f.lan) {
            return None;
        }
        self.live
            .estimate(host, now)
            .or_else(|| self.twin.get(&host).map(|p| p.0))
    }

    /// A remote expert call's latency, timed on this node.
    pub fn observe_call(&mut self, host: u64, ms: f64, now: Instant) {
        if host != self.node_id {
            self.live.observe(host, ms, now);
        }
    }

    // -- choice ----------------------------------------------------------------------------

    pub fn link_penalty(&self, host: u64, live: bool, now: Instant) -> f64 {
        if host == self.node_id {
            return 0.8;
        }
        let mut rtt = self.rtt(host);
        if live && rtt.is_some() {
            // all federated candidates have a live estimate (all_live)
            rtt = self.live_fed(host, now);
        }
        if let Some(r) = rtt.filter(|r| *r > 0.0 && r.is_finite()) {
            return (RTT_PENALTY_PER_MS * r.min(10_000.0)).max(4.0);
        }
        if let Some(ms) = self.lan_ms(host, now).filter(|m| *m > 0.0 && m.is_finite()) {
            return (RTT_PENALTY_PER_MS * ms.min(10_000.0)).max(1.0);
        }
        let mine = self.fact(self.node_id).board;
        let theirs = self.fact(host).board;
        if mine == theirs {
            1.0
        } else if mine == 0 || theirs == 0 {
            1.5 // server uplink
        } else {
            4.0 // protect the inter-board trunk
        }
    }

    /// The copies a call may go to: refused hosts out, then the most exact kernels, then this
    /// node's zone and near copies first. Copies of one expert all give the same answer behind
    /// the same wire encodings, so which of these answers never changes the result.
    pub fn eligible(&mut self, hosts: &[u64], now: Instant) -> Result<Vec<u64>, Refused> {
        let mut hosts: Vec<u64> = hosts
            .iter()
            .copied()
            .filter(|&h| self.trust(h) > 0.0)
            .collect();
        if hosts.is_empty() {
            return Err(Refused);
        }
        if hosts.len() == 1 {
            return Ok(hosts);
        }
        let best = hosts.iter().map(|&h| self.precision(h)).min().unwrap_or(0);
        hosts.retain(|&h| self.precision(h) == best);
        if hosts.len() == 1 {
            return Ok(hosts);
        }
        if self.far_ms > 0.0 {
            if let Some(mine) = self.fact(self.node_id).zone.filter(|z| !z.is_empty()) {
                let same: Vec<u64> = hosts
                    .iter()
                    .copied()
                    .filter(|&h| self.facts.get(&h).and_then(|f| f.zone.as_ref()) == Some(&mine))
                    .collect();
                if !same.is_empty() && same.len() < hosts.len() {
                    self.zone_skips += 1;
                    hosts = same;
                    if hosts.len() == 1 {
                        return Ok(hosts);
                    }
                }
            }
            let near = self.near(&hosts);
            if near.len() < hosts.len() {
                self.far_skips += 1;
                hosts = near;
            }
        }
        let _ = now;
        Ok(hosts)
    }

    /// `hosts` without the far ones; unmeasured hosts and this node count as near.
    fn near(&self, hosts: &[u64]) -> Vec<u64> {
        let ms = |h: u64| {
            if h == self.node_id {
                Some(0.0)
            } else {
                self.live.last_known(h)
            }
        };
        let known = hosts
            .iter()
            .filter_map(|&h| ms(h))
            .fold(f64::INFINITY, f64::min);
        if known == f64::INFINITY {
            return hosts.to_vec();
        }
        let cut = self.far_ms.max(FAR_RATIO * known.max(0.1));
        let near: Vec<u64> = hosts
            .iter()
            .copied()
            .filter(|&h| !matches!(ms(h), Some(m) if m > cut))
            .collect();
        if near.is_empty() {
            hosts.to_vec()
        } else {
            near
        }
    }

    /// Score federated candidates by one measure: live latency only if every one has a fresh
    /// estimate, else all by the handshake round trip.
    fn all_live(&self, hosts: &[u64], now: Instant) -> bool {
        let mut fed = hosts
            .iter()
            .copied()
            .filter(|&h| h != self.node_id && self.rtt(h).is_some())
            .peekable();
        fed.peek().is_some() && fed.all(|h| self.live.estimate(h, now).is_some())
    }

    fn weights(&self, hosts: &[u64], live: bool, now: Instant) -> Vec<f64> {
        hosts
            .iter()
            .map(|&h| {
                self.capacity(h)
                    / (1.0 + *self.inflight.get(&h).unwrap_or(&0) as f64)
                    / self.link_penalty(h, live, now)
                    * self.trust(h)
            })
            .collect()
    }

    /// One draw by capacity / (1 + in flight) / link x trust.
    fn draw(&mut self, hosts: &[u64], live: bool, now: Instant) -> u64 {
        let w = self.weights(hosts, live, now);
        hosts[self.rng.weighted(&w)]
    }

    /// A host's reply: its queue depth and the compute time per expert of that batch.
    pub fn observe(&mut self, host: u64, queue_depth: f64, service_ms: f64, now: Instant) {
        if queue_depth.is_finite() && (0.0..1e6).contains(&queue_depth) {
            self.qdepth.insert(host, (queue_depth, now));
        }
        if service_ms.is_finite() && (0.0..6e5).contains(&service_ms) {
            let v = self.svc_ms.entry(host).or_insert(service_ms);
            *v += SVC_ALPHA * (service_ms - *v);
        }
    }

    fn queue(&self, host: u64, now: Instant) -> f64 {
        match self.qdepth.get(&host) {
            Some(&(q, at)) if now.saturating_duration_since(at) <= LOAD_FRESH => q,
            _ => 0.0,
        }
    }

    /// Expected wait for one more expert on `h`: its queue (reported, this node's in-flight calls,
    /// what this layer already put there) times its service time over its capacity, plus a round
    /// trip when this layer does not call it yet.
    fn cost(&self, h: u64, extra: u32, new: bool, live: bool, now: Instant) -> f64 {
        let svc = self.svc_ms.get(&h).copied().unwrap_or_else(|| {
            let mut known: Vec<f64> = self.svc_ms.values().copied().collect();
            if known.is_empty() {
                return 1.0;
            }
            known.sort_by(f64::total_cmp);
            known[known.len() / 2]
        });
        let q = self.queue(h, now);
        let inflight = *self.inflight.get(&h).unwrap_or(&0) as f64;
        let mut cost = (1.0 + q + inflight + extra as f64) * svc / self.capacity(h).max(1e-6);
        if new && h != self.node_id {
            let measured = self.live.last_known(h).unwrap_or(0.0);
            cost += (BASE_RPC_MS * self.link_penalty(h, live, now)).max(measured);
        }
        cost
    }

    /// Some candidate reports a real queue. Until then the choice is the plain weighted draw: an
    /// idle mesh must not pay for load balancing it does not need.
    fn busy(&self, hosts: impl IntoIterator<Item = u64>, now: Instant) -> bool {
        hosts.into_iter().any(|h| self.queue(h, now) >= BUSY_QUEUE)
    }

    /// The cheapest candidate; among those within LOAD_TIE of it, a draw by the static weights.
    fn pick(&mut self, cands: &[u64], costs: &[f64], live: bool, now: Instant) -> u64 {
        let low = costs.iter().copied().fold(f64::INFINITY, f64::min);
        let near: Vec<u64> = cands
            .iter()
            .zip(costs)
            .filter(|(_, &c)| c <= low * (1.0 + LOAD_TIE) + 1e-9)
            .map(|(&h, _)| h)
            .collect();
        if near.len() == 1 {
            return near[0];
        }
        self.draw(&near, live, now)
    }

    /// Two distinct candidates drawn by the static weights.
    fn two(&mut self, hosts: &[u64], live: bool, now: Instant) -> Vec<u64> {
        if hosts.len() <= 2 {
            return hosts.to_vec();
        }
        let w = self.weights(hosts, live, now);
        let a = self.rng.weighted(&w);
        let mut w2 = w.clone();
        w2[a] = 0.0;
        let b = if w2.iter().any(|x| *x > 0.0) {
            self.rng.weighted(&w2)
        } else {
            (a + 1) % hosts.len()
        };
        vec![hosts[a], hosts[b]]
    }

    /// The host for one call. While some copy reports a queue: power of two choices (two drawn by
    /// the static weights, the less loaded wins). Otherwise one weighted draw.
    pub fn choose(&mut self, hosts: &[u64], now: Instant) -> Result<u64, Refused> {
        let hosts = self.eligible(hosts, now)?;
        if hosts.len() == 1 {
            return Ok(hosts[0]);
        }
        let live = self.all_live(&hosts, now);
        if !self.busy(hosts.iter().copied(), now) {
            return Ok(self.draw(&hosts, live, now));
        }
        let pair = self.two(&hosts, live, now);
        let costs: Vec<f64> = pair
            .iter()
            .map(|&h| self.cost(h, 0, false, live, now))
            .collect();
        Ok(self.pick(&pair, &costs, live, now))
    }

    /// Hosts for one layer's experts at once (None where verification refuses every copy). On an
    /// idle layer each expert gets one weighted draw. Otherwise greedy set cover with load:
    /// single-copy experts first; then, repeatedly, the host holding the most remaining experts
    /// takes each one it is no costlier for than that expert's other copies. A host verification
    /// down-weights only takes experts it is the cheapest for.
    pub fn choose_many(&mut self, items: &[Vec<u64>], now: Instant) -> Vec<Option<u64>> {
        let mut plan: Vec<Option<u64>> = vec![None; items.len()];
        let mut cands: Vec<(usize, Vec<u64>)> = Vec::with_capacity(items.len());
        for (k, hs) in items.iter().enumerate() {
            if let Ok(h) = self.eligible(hs, now) {
                cands.push((k, h));
            }
        }
        let all: HashSet<u64> = cands.iter().flat_map(|(_, h)| h.iter().copied()).collect();
        if !self.busy(all.iter().copied(), now) {
            for (k, hs) in cands {
                plan[k] = Some(if hs.len() == 1 {
                    hs[0]
                } else {
                    let live = self.all_live(&hs, now);
                    self.draw(&hs, live, now)
                });
            }
            return plan;
        }
        let mut used: HashSet<u64> = HashSet::new();
        let mut extra: HashMap<u64, u32> = HashMap::new();
        let mut take = |plan: &mut Vec<Option<u64>>, k: usize, h: u64, used: &mut HashSet<u64>| {
            plan[k] = Some(h);
            used.insert(h);
            *extra.entry(h).or_insert(0) += 1;
        };
        let mut left: Vec<(usize, Vec<u64>)> = Vec::new();
        for (k, hs) in cands {
            if hs.len() == 1 {
                take(&mut plan, k, hs[0], &mut used);
            } else {
                left.push((k, hs));
            }
        }
        drop(take);
        while !left.is_empty() {
            // host -> the remaining experts it holds, in first-seen order
            let mut order: Vec<u64> = Vec::new();
            let mut cover: HashMap<u64, Vec<usize>> = HashMap::new();
            for (i, (_, hs)) in left.iter().enumerate() {
                for &h in hs {
                    cover
                        .entry(h)
                        .or_insert_with(|| {
                            order.push(h);
                            Vec::new()
                        })
                        .push(i);
                }
            }
            let live = self.all_live(&order, now);
            let ex = |h: u64, e: &HashMap<u64, u32>| *e.get(&h).unwrap_or(&0);
            let most = order.iter().map(|h| cover[h].len()).max().unwrap_or(0);
            let top: Vec<u64> = order
                .iter()
                .copied()
                .filter(|h| cover[h].len() == most)
                .collect();
            let costs: Vec<f64> = top
                .iter()
                .map(|&h| self.cost(h, ex(h, &extra), !used.contains(&h), live, now))
                .collect();
            let best = self.pick(&top, &costs, live, now);
            let mut done: Vec<usize> = Vec::new();
            for &i in &cover[&best] {
                let (k, hs) = &left[i];
                let mine = self.cost(best, ex(best, &extra), !used.contains(&best), live, now);
                let others = hs
                    .iter()
                    .filter(|&&x| x != best)
                    .map(|&x| self.cost(x, ex(x, &extra), !used.contains(&x), live, now))
                    .fold(f64::INFINITY, f64::min);
                let mut ok = others == f64::INFINITY || mine <= others * (1.0 + LOAD_TIE) + 1e-9;
                if ok && self.trust(best) < 1.0 {
                    ok = others == f64::INFINITY || mine < others;
                }
                if ok {
                    plan[*k] = Some(best);
                    used.insert(best);
                    *extra.entry(best).or_insert(0) += 1;
                    done.push(i);
                }
            }
            // what `best` did not take: somewhere cheaper for it
            let mut next: Vec<(usize, Vec<u64>)> = Vec::new();
            for (i, (k, mut hs)) in left.into_iter().enumerate() {
                if done.contains(&i) {
                    continue;
                }
                if cover[&best].contains(&i) {
                    hs.retain(|&x| x != best);
                    if hs.len() == 1 {
                        plan[k] = Some(hs[0]);
                        used.insert(hs[0]);
                        *extra.entry(hs[0]).or_insert(0) += 1;
                        continue;
                    }
                }
                next.push((k, hs));
            }
            left = next;
        }
        plan
    }

    /// The copies a hedge of `host`'s call may race: none less exact than `host`, so a late
    /// reply never swaps in other numbers.
    pub fn as_exact(&self, hosts: &[u64], host: u64) -> Vec<u64> {
        let rank = self.precision(host);
        hosts
            .iter()
            .copied()
            .filter(|&h| self.precision(h) <= rank)
            .collect()
    }

    /// Another cached live copy at least as exact, for a hedge.
    pub fn alternate(&mut self, expert: &str, exclude: u64, now: Instant) -> Option<u64> {
        let others: Vec<u64> = self
            .as_exact(&self.cached(expert), exclude)
            .into_iter()
            .filter(|&h| h != exclude)
            .collect();
        if others.is_empty() {
            return None;
        }
        self.choose(&others, now).ok()
    }

    pub fn begin(&mut self, host: u64) {
        *self.inflight.entry(host).or_insert(0) += 1;
    }

    /// Calls this node has in flight to `host`.
    pub fn inflight(&self, host: u64) -> u32 {
        *self.inflight.get(&host).unwrap_or(&0)
    }

    pub fn end(&mut self, host: u64) {
        if let Some(n) = self.inflight.get_mut(&host) {
            *n = n.saturating_sub(1);
        }
    }

    // -- the route cache -------------------------------------------------------------------

    pub fn usable(&self, hosts: &[u64]) -> Vec<u64> {
        hosts
            .iter()
            .copied()
            .filter(|&h| self.usable_host(h))
            .collect()
    }

    /// Every host some cached route names.
    pub fn route_hosts(&self) -> Vec<u64> {
        let mut hs: Vec<u64> = self
            .cache
            .values()
            .flat_map(|r| r.hosts.iter().copied())
            .collect();
        hs.sort_unstable();
        hs.dedup();
        hs
    }

    /// Hosts and routing versions for one layer's experts sent without asking the node (the
    /// engine's direct path), chosen as `choose_many` chooses among each expert's cached copies
    /// that `allowed` accepts. None when any expert has no fresh cached route, no allowed copy,
    /// or only refused ones: the layer then goes to the node's executor, which fetches routes.
    pub fn plan_layer(
        &mut self,
        experts: &[String],
        allowed: impl Fn(u64) -> bool,
        now: Instant,
    ) -> Option<Vec<(u64, u64)>> {
        let mut cands = Vec::with_capacity(experts.len());
        let mut versions = Vec::with_capacity(experts.len());
        for e in experts {
            let r = self.cache.get(e)?;
            if now.saturating_duration_since(r.fetched) > self.max_age {
                return None;
            }
            let hs: Vec<u64> = r
                .hosts
                .iter()
                .copied()
                .filter(|&h| self.usable_host(h) && allowed(h))
                .collect();
            if hs.is_empty() {
                return None;
            }
            versions.push(r.version);
            cands.push(hs);
        }
        self.choose_many(&cands, now)
            .into_iter()
            .zip(versions)
            .map(|(h, v)| h.map(|h| (h, v)))
            .collect()
    }

    pub fn route(&self, expert: &str) -> Option<&Route> {
        self.cache.get(expert)
    }

    /// The cached route and whether it is past max_age (the node then refreshes it in the
    /// background, serving this one meanwhile).
    pub fn entry(&mut self, expert: &str, now: Instant) -> Option<(u64, Vec<u64>, bool)> {
        let max_age = self.max_age;
        let r = self.cache.get(expert).filter(|r| !r.hosts.is_empty())?;
        let old = now.saturating_duration_since(r.fetched) > max_age;
        let out = (r.version, r.hosts.clone(), old);
        if old {
            self.stale_served += 1;
        }
        Some(out)
    }

    pub fn cached(&self, expert: &str) -> Vec<u64> {
        self.cache
            .get(expert)
            .map_or_else(Vec::new, |r| self.usable(&r.hosts))
    }

    /// A route the registry answered: kept unless the cache holds a newer version.
    pub fn put(&mut self, expert: &str, version: u64, hosts: Vec<u64>, now: Instant) {
        self.misses += 1;
        let cur = self.cache.get(expert);
        if cur.is_some_and(|c| version < c.version) {
            return;
        }
        if !matches!(cur, Some(c) if c.version == version && c.hosts == hosts) {
            self.generation += 1;
        }
        self.cache.insert(
            expert.to_string(),
            Route {
                version,
                hosts,
                fetched: now,
            },
        );
    }

    /// A refresh that could not reach the registry: keep the route, try again after max_age.
    pub fn touch(&mut self, expert: &str, now: Instant) {
        if let Some(r) = self.cache.get_mut(expert) {
            r.fetched = now;
        }
    }

    /// Apply a broadcast: lower or equal versions are discarded, and so are implausible jumps and
    /// another model's route for the same id.
    pub fn invalidate(
        &mut self,
        expert: &str,
        version: u64,
        hosts: Vec<u64>,
        now: Instant,
    ) -> bool {
        let cur = self.cache.get(expert).map(|c| c.version);
        if cur.is_some_and(|c| version <= c) {
            return false;
        }
        if !(1..=MAX_VERSION).contains(&version) || cur.is_some_and(|c| version - c > MAX_JUMP) {
            return false;
        }
        if hosts.iter().any(|&h| !self.usable_host(h)) {
            return false;
        }
        self.invalidations += 1;
        self.generation += 1;
        self.cache.insert(
            expert.to_string(),
            Route {
                version,
                hosts,
                fetched: now,
            },
        );
        true
    }

    pub fn forget(&mut self, expert: &str) {
        if self.cache.remove(expert).is_some() {
            self.generation += 1;
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// The cached routes by copy count, and the experts with no copy far-copy avoidance counts
    /// as near (up to `examples` of them, with their hosts).
    pub fn route_shape(&self, examples: usize) -> RouteShape {
        let mut by: HashMap<usize, u64> = HashMap::new();
        let (mut no_near, mut ex) = (0u64, Vec::new());
        for (e, r) in &self.cache {
            *by.entry(r.hosts.len()).or_insert(0) += 1;
            let far = |h: &u64| {
                *h != self.node_id && self.live.last_known(*h).unwrap_or(0.0) > self.far_ms
            };
            if self.far_ms > 0.0 && !r.hosts.is_empty() && r.hosts.iter().all(far) {
                no_near += 1;
                if ex.len() < examples {
                    ex.push((e.clone(), r.hosts.clone()));
                }
            }
        }
        let mut by: Vec<(usize, u64)> = by.into_iter().collect();
        by.sort_unstable();
        (by, no_near, ex)
    }

    /// Cached experts with a copy on `host`.
    pub fn experts_on(&self, host: u64) -> Vec<String> {
        self.cache
            .iter()
            .filter(|(_, r)| r.hosts.contains(&host))
            .map(|(e, _)| e.clone())
            .collect()
    }
}

/// One node's [`Router`] shared by everything that routes with it: the node's Python side
/// (`brahma._native.Router` wraps one) and the Rust paths that send expert calls (the engine's
/// direct route, the front's own token loop: meshremote.rs), so every call books into one place.
/// `advance` steps its clock forward (tests step time with it).
pub struct SharedRouter {
    inner: std::sync::Mutex<(Router, Duration)>,
}

impl SharedRouter {
    pub fn new(r: Router) -> SharedRouter {
        SharedRouter {
            inner: std::sync::Mutex::new((r, Duration::ZERO)),
        }
    }

    /// `f` with the router and its clock's now. Never call another shared router or hedger from
    /// inside `f`: they are locked one at a time.
    pub fn with<R>(&self, f: impl FnOnce(&mut Router, Instant) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now() + g.1;
        f(&mut g.0, now)
    }

    /// Steps this router's clock forward.
    pub fn advance(&self, by: Duration) {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        g.1 += by;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router() -> Router {
        Router::new(1, 0.0, Duration::from_secs(30))
    }

    fn lan(board: i64) -> Facts {
        Facts {
            board,
            ..Facts::default()
        }
    }

    fn counts(r: &mut Router, hosts: &[u64], n: usize, now: Instant) -> HashMap<u64, usize> {
        let mut c = HashMap::new();
        for _ in 0..n {
            *c.entry(r.choose(hosts, now).unwrap()).or_insert(0) += 1;
        }
        c
    }

    #[test]
    fn board_penalties_split_calls_by_link() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(1, lan(1)), (2, lan(1)), (3, lan(2))]);
        assert_eq!(r.link_penalty(1, false, now), 0.8);
        assert_eq!(r.link_penalty(2, false, now), 1.0);
        assert_eq!(r.link_penalty(3, false, now), 4.0);
        r.set_host(4, lan(0));
        assert_eq!(r.link_penalty(4, false, now), 1.5);
        let c = counts(&mut r, &[2, 3], 4000, now);
        // weights 1/1 vs 1/4: four in five to the same board
        let share = c[&2] as f64 / 4000.0;
        assert!((share - 0.8).abs() < 0.03, "{share}");
    }

    #[test]
    fn refused_and_inexact_copies_are_left_out() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(2, lan(1)), (3, lan(1)), (4, lan(1))]);
        r.set_trust(2, 0.0);
        r.set_host(
            4,
            Facts {
                precision: 2,
                ..lan(1)
            },
        );
        for _ in 0..200 {
            assert_eq!(r.choose(&[2, 3, 4], now), Ok(3));
        }
        assert_eq!(r.choose(&[2], now), Err(Refused));
        assert_eq!(r.as_exact(&[2, 3, 4], 3), vec![2, 3]);
        assert_eq!(r.as_exact(&[2, 3, 4], 4), vec![2, 3, 4]);
    }

    #[test]
    fn a_far_copy_is_skipped_when_a_near_one_exists() {
        let mut r = Router::new(1, 20.0, Duration::from_secs(30));
        let now = Instant::now();
        for _ in 0..5 {
            r.observe_call(2, 0.6, now);
            r.observe_call(3, 70.0, now);
        }
        for _ in 0..100 {
            assert_eq!(r.choose(&[2, 3], now), Ok(2));
        }
        assert!(r.far_skips > 0);
        let mut off = router();
        for _ in 0..5 {
            off.observe_call(2, 0.6, now);
            off.observe_call(3, 70.0, now);
        }
        let c = counts(&mut off, &[2, 3], 400, now);
        assert!(c.get(&3).copied().unwrap_or(0) > 50);
    }

    #[test]
    fn the_own_zone_is_preferred_before_any_measurement() {
        let mut r = Router::new(1, 5.0, Duration::from_secs(30));
        let now = Instant::now();
        let z = |s: &str| Facts {
            zone: Some(s.into()),
            ..Facts::default()
        };
        r.set_hosts([(1, z("a")), (2, z("a")), (3, z("b"))]);
        for _ in 0..100 {
            assert_eq!(r.choose(&[2, 3], now), Ok(2));
        }
        assert!(r.zone_skips > 0);
    }

    #[test]
    fn a_busy_host_loses_to_an_idle_copy() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(2, lan(1)), (3, lan(1))]);
        r.observe(2, 40.0, 5.0, now);
        r.observe(3, 0.0, 5.0, now);
        for _ in 0..100 {
            assert_eq!(r.choose(&[2, 3], now), Ok(3));
        }
        // stale reports are not used: back to the even split
        let later = now + LOAD_FRESH + Duration::from_millis(10);
        let c = counts(&mut r, &[2, 3], 2000, later);
        assert!(c[&2] > 800 && c[&3] > 800, "{c:?}");
    }

    #[test]
    fn a_busy_layer_groups_experts_onto_fewer_hosts() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(2, lan(1)), (3, lan(1)), (4, lan(1))]);
        r.observe(4, 20.0, 1.0, now); // busy: load-aware
        r.observe(2, 0.0, 1.0, now);
        r.observe(3, 0.0, 1.0, now);
        let items = vec![
            vec![2, 3],
            vec![2, 3],
            vec![2],
            vec![3, 4],
            vec![2, 4],
            vec![9],
        ];
        r.set_trust(9, 0.0);
        let plan = r.choose_many(&items, now);
        assert_eq!(plan[5], None);
        assert_eq!(plan[2], Some(2));
        // host 2 is already called for item 2: the others that 2 holds go there too
        assert_eq!(plan[0], Some(2));
        assert_eq!(plan[1], Some(2));
        assert_eq!(plan[4], Some(2));
        assert_eq!(plan[3], Some(3)); // 4 is busy
    }

    #[test]
    fn versions_order_the_cache_and_broadcasts() {
        let mut r = router();
        let now = Instant::now();
        r.put("e", 3, vec![2], now);
        let g = r.generation;
        r.put("e", 2, vec![4], now); // older: ignored
        assert_eq!(r.cached("e"), vec![2]);
        assert_eq!(r.generation, g);
        assert!(!r.invalidate("e", 3, vec![5], now));
        assert!(!r.invalidate("e", 3 + MAX_JUMP + 1, vec![5], now));
        assert!(r.invalidate("e", 4, vec![5], now));
        assert_eq!(r.cached("e"), vec![5]);
        r.set_host(
            6,
            Facts {
                foreign: true,
                ..Facts::default()
            },
        );
        assert!(!r.invalidate("e", 5, vec![6], now)); // another model's route
        assert_eq!(r.entry("e", now).map(|e| e.2), Some(false));
        let late = now + Duration::from_secs(31);
        assert_eq!(r.entry("e", late).map(|e| e.2), Some(true));
        r.touch("e", late);
        assert_eq!(r.entry("e", late).map(|e| e.2), Some(false));
        r.forget("e");
        assert!(r.entry("e", now).is_none());
        assert!(!r.invalidate("f", 0, vec![2], now));
    }

    #[test]
    fn live_latency_needs_enough_fresh_samples_and_keeps_a_floor() {
        let mut l = LiveRtt::default();
        let t0 = Instant::now();
        for i in 0..4 {
            l.observe(2, 10.0 + i as f64, t0);
        }
        assert_eq!(l.estimate(2, t0), None);
        l.observe(2, 5.0, t0);
        assert!(l.estimate(2, t0).is_some());
        assert_eq!(l.floor(2, t0), Some(5.0));
        l.observe(2, f64::NAN, t0);
        l.observe(2, -1.0, t0);
        assert_eq!(l.links[&2].samples, 5);
        let late = t0 + LIVE_MAX_AGE + Duration::from_secs(1);
        assert_eq!(l.estimate(2, late), None);
        assert!(l.last_known(2).is_some());
        // the floor spans this bucket and the last one
        let t1 = t0 + FLOOR_WINDOW;
        l.observe(2, 9.0, t1);
        assert_eq!(l.floor(2, t1), Some(5.0));
        let t2 = t1 + FLOOR_WINDOW;
        l.observe(2, 8.0, t2);
        assert_eq!(l.floor(2, t2), Some(8.0));
    }

    #[test]
    fn live_latency_forgets_the_oldest_host_past_its_bound() {
        let mut l = LiveRtt {
            max_hosts: 2,
            ..LiveRtt::default()
        };
        let t = Instant::now();
        l.observe(1, 1.0, t);
        l.observe(2, 1.0, t + Duration::from_millis(1));
        l.observe(3, 1.0, t + Duration::from_millis(2));
        assert!(!l.links.contains_key(&1));
        assert_eq!(l.links.len(), 2);
    }

    #[test]
    fn federated_peers_are_scored_by_one_measure() {
        let mut r = router();
        let now = Instant::now();
        let fed = |ms: f64| Facts {
            rtt_ms: Some(ms),
            lan: false,
            ..Facts::default()
        };
        r.set_hosts([(2, fed(10.0)), (3, fed(100.0))]);
        assert_eq!(r.link_penalty(2, false, now), 4.0);
        assert_eq!(r.link_penalty(3, false, now), 40.0);
        for _ in 0..5 {
            r.observe_call(2, 200.0, now);
        }
        // only one of the two has a live estimate: both by the handshake
        assert!(!r.all_live(&[2, 3], now));
        for _ in 0..5 {
            r.observe_call(3, 20.0, now);
        }
        assert!(r.all_live(&[2, 3], now));
        assert_eq!(r.link_penalty(2, true, now), 80.0);
        assert_eq!(r.link_penalty(3, true, now), 8.0);
    }

    #[test]
    fn a_direct_layer_needs_a_fresh_allowed_copy_of_every_expert() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(2, lan(1)), (3, lan(1)), (4, lan(1))]);
        r.put("L0.E0", 7, vec![2, 3], now);
        r.put("L0.E1", 9, vec![4], now);
        let ex = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let got = r
            .plan_layer(&ex(&["L0.E0", "L0.E1"]), |_| true, now)
            .unwrap();
        assert!([2, 3].contains(&got[0].0) && got[0].1 == 7);
        assert_eq!(got[1], (4, 9));
        // only copy 3 allowed: it takes E0
        let got = r.plan_layer(&ex(&["L0.E0"]), |h| h == 3, now).unwrap();
        assert_eq!(got, vec![(3, 7)]);
        // an expert with no cached route, or no allowed copy: the whole layer goes to the node
        assert!(r
            .plan_layer(&ex(&["L0.E0", "L0.E2"]), |_| true, now)
            .is_none());
        assert!(r.plan_layer(&ex(&["L0.E1"]), |h| h != 4, now).is_none());
        // a refused host is never chosen
        r.set_trust(4, 0.0);
        assert!(r.plan_layer(&ex(&["L0.E1"]), |_| true, now).is_none());
        // stale: the node refreshes it first
        let later = now + r.max_age + Duration::from_secs(1);
        assert!(r.plan_layer(&ex(&["L0.E0"]), |_| true, later).is_none());
        assert_eq!(r.route_hosts(), vec![2, 3, 4]);
    }

    #[test]
    fn the_path_model_prices_lan_members_while_in_use() {
        let mut r = router();
        let now = Instant::now();
        r.set_hosts([(1, lan(1)), (2, lan(1))]);
        assert_eq!(r.link_penalty(2, false, now), 1.0);
        r.set_twin(true, [(2, 25.0, 1.0), (3, f64::NAN, 0.0)]);
        assert_eq!(r.link_penalty(2, false, now), 10.0);
        assert_eq!(r.twin_prior(2), Some((25.0, 1.0)));
        assert_eq!(r.twin_prior(3), None);
        r.set_twin(false, [(2, 25.0, 1.0)]);
        assert_eq!(r.link_penalty(2, false, now), 1.0);
        assert_eq!(r.twin_prior(2), None);
    }
}
