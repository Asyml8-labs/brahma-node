// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's placement actions, with the policy (policy.rs) applied: the first
//! assignment, re-homing the experts that lost their last live copy, replica top-up, the
//! rebalance when the members change, reconcile, moving edge-layer experts off untrusted nodes,
//! and the answers the node's statistics-driven planners read (homes, groups, exclusions,
//! surplus copies).
//!
//! Every move goes through `place`: the destination must be able to hold the expert's model, and
//! a source that is not trusted (it would send both the bytes and their checksum, unless a signed
//! release checks them) or runs another model (its file under this id is another model's expert)
//! is not copied from: the destination builds the expert from its model files.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;

use super::{event, Coordinator, Move};
use crate::discovery::now_s;
use crate::placement::Members;
use crate::policy::Policy;

/// Re-homes and copies made at once.
pub const PLACE_CONCURRENCY: usize = 8;
/// A node is in the view (its beacon) before every call to it gets through: a restarted node's
/// port answers only once its server is up. The rebalance pings each joined node first (at most
/// this long) and retries the moves that still fail.
pub const JOIN_READY: Duration = Duration::from_secs(30);
/// further passes over the rebalance moves that failed; pass k waits k x JOIN_RETRY first
pub const JOIN_RETRIES: u32 = 3;
pub const JOIN_RETRY: Duration = Duration::from_secs(2);
/// the wait before a rebalance starts (the view settles)
pub const REBALANCE_SETTLE: Duration = Duration::from_secs(1);
/// orders to a host (host_experts at assignment)
pub const ORDER_TIMEOUT: Duration = Duration::from_secs(60);
/// how often edge-layer experts are checked against untrusted members
pub const EDGES_EVERY: Duration = Duration::from_secs(5);

/// A route as placement reads it: version, live hosts, home.
pub type Live = BTreeMap<String, (u64, Vec<i64>, Option<i64>)>;

/// (expert, source, destination, change)
type Planned = (String, Option<i64>, i64, &'static str);

fn hosted_counts(live: &Live) -> HashMap<i64, i64> {
    let mut c = HashMap::new();
    for (_, hs, _) in live.values() {
        for &h in hs {
            *c.entry(h).or_default() += 1;
        }
    }
    c
}

/// The expert ring's members: certified, of this model; with capacities (a change rebalances).
pub fn ring_key(p: &Policy) -> Vec<(i64, u64)> {
    Policy::placeable(&p.members)
        .iter()
        .filter(|(n, m)| !m.foreign || **n == p.me)
        .map(|(n, m)| (*n, m.capacity.to_bits()))
        .collect()
}

impl Coordinator {
    pub(super) fn live(&self) -> Live {
        let st = &mut *self.st.lock().unwrap();
        (*st.reg.live_routes(now_s())).clone()
    }

    /// Experts moving or with a suspect copy: placement leaves them alone.
    pub(super) fn busy(&self) -> HashSet<String> {
        let st = self.st.lock().unwrap();
        st.keeper
            .held()
            .into_iter()
            .chain(st.pending.iter().cloned())
            .collect()
    }

    /// An event of this node's own placement, for the node's log and pages.
    pub fn note(&self, kind: &str, kv: Value) {
        log::info!("{kind} {kv}");
        self.st.lock().unwrap().out.events.push(event(kind, kv));
        self.wake.notify_one();
    }

    /// A change's events and quiet counts, for the node's copy.
    pub(super) fn record(&self, r: &Value) {
        let mut st = self.st.lock().unwrap();
        for e in r["events"].as_array().into_iter().flatten() {
            st.out.events.push(e.clone());
        }
        for (k, v) in r["counts"].as_object().into_iter().flatten() {
            *st.out.counts.entry(k.clone()).or_default() += v.as_f64().unwrap_or(0.0);
        }
    }

    /// The node's push (control op `coord_policy`): the policy's inputs. When the members change,
    /// the routing view follows, and when the expert ring's members change the experts rebalance.
    pub fn set_policy(&self, p: &Value) -> Value {
        let (changed, view, old, new, assigned, flipped) = {
            let mut pol = self.policy.write().unwrap();
            let old = ring_key(&pol);
            let board = pol.board;
            let changed = pol.update(p);
            let flipped = board != pol.board;
            let same: Vec<i64> = pol.same_model(&pol.members).keys().copied().collect();
            let all: Vec<i64> = pol.members.keys().copied().collect();
            let addrs: HashMap<i64, String> = pol
                .same_model(&pol.members)
                .iter()
                .filter(|(_, m)| m.key.is_none())
                .filter_map(|(n, m)| Some((*n, m.addr.clone()?)))
                .collect();
            let new = ring_key(&pol);
            (
                changed,
                (same, pol.view, all, addrs),
                old,
                new,
                pol.assigned,
                flipped,
            )
        };
        if flipped {
            self.placement_changed(); // co-activation homes were for the old placement
        }
        if changed || p.get("view").is_some() {
            let (same, v, all, addrs) = view;
            self.set_view(same, v, all, addrs, &BTreeSet::new());
        }
        if changed && assigned {
            self.ring_changed(&old, &new); // before that, assign_all looks when it is done
        }
        let waiting: Vec<String> = std::mem::take(&mut self.st.lock().unwrap().homeless);
        if !waiting.is_empty() {
            self.rehome(waiting);
        }
        json!({"ok": true})
    }

    pub fn policy(&self) -> std::sync::RwLockReadGuard<'_, Policy> {
        self.policy.read().unwrap()
    }

    /// Experts that lost their last live copy and wait for members to place them on.
    pub fn homeless(&self) -> Vec<String> {
        self.st.lock().unwrap().homeless.clone()
    }

    // -- moves, with the policy applied ----------------------------------------------------

    /// The expert's anchor copy: its home while live, else its first live copy.
    pub fn anchor(&self, eid: &str) -> Option<i64> {
        anchor(&self.live(), eid)
    }

    /// The move protocol's request with the policy applied (module note). -> its answer
    /// ({moved, events, counts, route}).
    #[allow(clippy::too_many_arguments)]
    pub async fn place_json(
        &self,
        eid: &str,
        src: Option<i64>,
        dst: i64,
        keep_src: bool,
        change: &str,
        quiet: bool,
        home: Option<i64>,
    ) -> Value {
        let refuse =
            |why: &str| json!({"moved": false, "events": [], "counts": {}, "refused": why});
        if self.st.lock().unwrap().pending.contains(eid) {
            return refuse("pending");
        }
        let hosts = self
            .live()
            .get(eid)
            .map(|r| r.1.clone())
            .unwrap_or_default();
        let (src, src_member) = {
            let pol = self.policy();
            if hosts.contains(&dst) || pol.cannot_host(eid, &pol.members).contains(&dst) {
                return refuse("destination");
            }
            let src = src
                .filter(|&s| pol.trusted(s) || pol.release)
                .filter(|s| !pol.foreign().contains(s));
            (src, src.is_some_and(|s| pol.members.contains_key(&s)))
        };
        self.move_expert(Move {
            eid: eid.to_string(),
            src,
            src_member,
            dst,
            keep_src,
            change: change.to_string(),
            quiet,
            home,
        })
        .await
    }

    /// `place_json` for this node's own placement: its events go to the node's copy.
    pub async fn place(
        &self,
        eid: &str,
        src: Option<i64>,
        dst: i64,
        keep_src: bool,
        change: &str,
        quiet: bool,
    ) -> bool {
        let r = self
            .place_json(eid, src, dst, keep_src, change, quiet, None)
            .await;
        self.record(&r);
        r["moved"] == json!(true)
    }

    async fn run_moves(self: &Arc<Self>, moves: &[Planned], keep_src: bool) -> Vec<bool> {
        let sem = Arc::new(Semaphore::new(PLACE_CONCURRENCY));
        let jobs = moves.iter().map(|(eid, src, dst, change)| {
            let (me, sem) = (self.clone(), sem.clone());
            async move {
                let _permit = sem.acquire().await;
                me.place(eid, *src, *dst, keep_src, change, *change != "REHOME")
                    .await
            }
        });
        futures::future::join_all(jobs).await
    }

    // -- the first assignment ---------------------------------------------------------------

    /// Blank slate: every expert without a live copy gets its home and its replicas, in one
    /// registry write; then each host is told what to hold, peers first. Routes kept from before a
    /// restart still list this node, which starts out holding nothing: it is told to hold those
    /// again too. (Left out, they would lapse and come back as one re-home each, for minutes.)
    pub async fn assign_all(&self) -> Value {
        let live = self.live();
        let (ring, routes, by_host, n_all, n_models) = {
            let pol = self.policy();
            let ids = pol.expert_ids();
            let mut homes = Vec::new();
            let mut kept = Vec::new();
            for e in &ids {
                let rec = live.get(e);
                if let Some(r) = rec.filter(|r| !r.1.is_empty()) {
                    if r.1.contains(&self.node_id) {
                        kept.push(e.clone());
                    }
                    continue;
                }
                homes.push((e.clone(), pol.home(e, None), rec.map_or(0, |r| r.0)));
            }
            let mut counts = hosted_counts(&live);
            for (_, h, _) in &homes {
                *counts.entry(*h).or_default() += 1;
            }
            let mut routes = Vec::new();
            let mut by_host: Vec<(i64, Vec<String>)> = Vec::new();
            for (e, home, v) in homes {
                // replicas only after every primary is counted
                let mut hosts = vec![home];
                hosts.extend(pol.replica_targets(&e, &[home], &mut counts));
                for &h in &hosts {
                    match by_host.iter_mut().find(|(x, _)| *x == h) {
                        Some((_, es)) => es.push(e.clone()),
                        None => by_host.push((h, vec![e.clone()])),
                    }
                }
                routes.push(json!([e, v, hosts, home]));
            }
            if !kept.is_empty() {
                match by_host.iter_mut().find(|(x, _)| *x == self.node_id) {
                    Some((_, es)) => es.extend(kept),
                    None => by_host.push((self.node_id, kept)),
                }
            }
            (ring_key(&pol), routes, by_host, ids.len(), pol.n_models())
        };
        let r = self.assign(&routes);
        let (mut peers, mine): (Vec<_>, Vec<_>) =
            by_host.into_iter().partition(|(h, _)| *h != self.node_id);
        peers.extend(mine);
        let n_hosts = peers.len();
        for (h, eids) in peers {
            let n = eids.len();
            if let Err(e) = self
                .call(h, "host_experts", json!({"eids": eids}), ORDER_TIMEOUT)
                .await
            {
                // the host left the view (or failed) mid-assign: its leases are never renewed, so
                // they expire and the lease keeper re-homes those experts
                log::warn!(
                    "assign: node {h} did not take {n} experts ({e}); leases will re-home them"
                );
                self.note("ASSIGN_HOST_FAILED", json!({"host": h, "experts": n}));
            }
        }
        let now = {
            let mut pol = self.policy.write().unwrap();
            pol.assigned = true;
            ring_key(&pol)
        };
        let mut kv = json!({"experts": n_all, "hosts": n_hosts});
        if n_models > 1 {
            kv["models"] = json!(n_models);
        }
        self.note("ASSIGN", kv);
        // set_policy starts no rebalance before `assigned`: a node that joined while the hosts
        // loaded would get no experts until the next change
        self.ring_changed(&ring, &now);
        json!({"assigned": true, "failed": r["failed"]})
    }

    // -- re-homing and copies ----------------------------------------------------------------

    /// Place the experts that lost their last live copy on their homes, a few at a time. With no
    /// members known yet they wait for the node's first push.
    pub fn rehome(&self, eids: Vec<String>) {
        if eids.is_empty() {
            return;
        }
        if self.policy().members.is_empty() {
            self.st.lock().unwrap().homeless.extend(eids);
            return;
        }
        let Some(me) = self.me.upgrade() else { return };
        for eid in eids {
            let (me, sem) = (me.clone(), self.place_sem.clone());
            tokio::spawn(async move {
                let _permit = sem.acquire().await;
                if me.live().get(&eid).is_some_and(|r| !r.1.is_empty()) {
                    return; // it came back meanwhile
                }
                let home = me.policy().home(&eid, None);
                me.place(&eid, None, home, false, "REHOME", false).await;
            });
        }
    }

    /// Experts with fewer live copies than they want (replicas, hot copies) get more, pulled from
    /// a live one. -> the copies added.
    pub async fn top_up(self: &Arc<Self>) -> usize {
        let live = self.live();
        let (held, pending) = {
            let st = self.st.lock().unwrap();
            (st.keeper.held(), st.pending.clone())
        };
        let jobs: Vec<(String, i64, Vec<i64>)> = {
            let pol = self.policy();
            if pol.replicas <= 1 && pol.hot.is_empty() {
                return 0;
            }
            let mut counts = hosted_counts(&live);
            let mut jobs = Vec::new();
            for (eid, (_, hs, home)) in &live {
                let ms: Vec<i64> = hs
                    .iter()
                    .copied()
                    .filter(|h| pol.members.contains_key(h))
                    .collect();
                let hosts = Policy::anchor_first(*home, &ms);
                if hosts.is_empty() || pending.contains(eid) || held.contains(eid) {
                    continue; // a suspect copy may come back
                }
                let dsts = pol.replica_targets(eid, &hosts, &mut counts);
                if !dsts.is_empty() {
                    jobs.push((eid.clone(), hosts[0], dsts));
                }
            }
            jobs
        };
        let sem = Arc::new(Semaphore::new(PLACE_CONCURRENCY));
        let runs = jobs.into_iter().map(|(eid, src, dsts)| {
            let (me, sem) = (self.clone(), sem.clone());
            async move {
                let _permit = sem.acquire().await;
                let mut n = 0;
                for dst in dsts {
                    // one expert's copies one after another
                    n += me.place(&eid, Some(src), dst, true, "REPLICA", true).await as usize;
                }
                n
            }
        });
        let added: usize = futures::future::join_all(runs).await.into_iter().sum();
        if added > 0 {
            self.note("REPLICAS", json!({"added": added}));
        }
        added
    }

    // -- membership changes -------------------------------------------------------------------

    /// Rebalance when the expert ring's members or capacities differ (see `ring_key`).
    fn ring_changed(&self, old: &[(i64, u64)], new: &[(i64, u64)]) {
        if old != new && !old.is_empty() {
            let set = |k: &[(i64, u64)]| k.iter().map(|(n, _)| *n).collect::<BTreeSet<i64>>();
            self.on_ring(set(old), set(new));
        }
    }

    /// One rebalance at a time: rings that change while one runs fold into a single follow-up
    /// (from the ring the first of them left, to the latest).
    pub fn on_ring(&self, old: BTreeSet<i64>, new: BTreeSet<i64>) {
        let start = {
            let mut r = self.rebalancing.lock().unwrap();
            if r.0 {
                let from = r.1.take().map_or(old.clone(), |(o, _)| o);
                r.1 = Some((from, new.clone()));
                false
            } else {
                r.0 = true;
                true
            }
        };
        if !start {
            return;
        }
        let Some(me) = self.me.upgrade() else { return };
        tokio::spawn(async move {
            let (mut old, mut new) = (old, new);
            loop {
                me.rebalance(&old, &new).await;
                let next = {
                    let mut r = me.rebalancing.lock().unwrap();
                    match r.1.take() {
                        Some(n) => Some(n),
                        None => {
                            r.0 = false;
                            None
                        }
                    }
                };
                match next {
                    Some((o, n)) => (old, new) = (o, n),
                    None => return,
                }
            }
        });
    }

    /// After the expert ring changed from `old` to `new`: departed hosts become suspect (held,
    /// not re-homed, while their copies may come back); experts with no copy left on the ring
    /// are re-homed; with rebalance on join, single-copy experts whose home joined move there,
    /// and a joined home takes one non-anchor copy of a replicated expert. Then the top-up.
    pub async fn rebalance(self: &Arc<Self>, old: &BTreeSet<i64>, new: &BTreeSet<i64>) {
        tokio::time::sleep(REBALANCE_SETTLE).await;
        let departed: BTreeSet<i64> = old.difference(new).copied().collect();
        let joined: BTreeSet<i64> = new.difference(old).copied().collect();
        if !departed.is_empty() {
            self.lease_pass(&departed);
        }
        if !joined.is_empty() {
            self.await_joined(&joined).await;
        }
        let live = self.live();
        let pending = self.st.lock().unwrap().pending.clone();
        let moves: Vec<Planned> = {
            let pol = self.policy();
            let mut counts = hosted_counts(&live);
            let mut moves = Vec::new();
            for (eid, (_, hs, home)) in &live {
                if pending.contains(eid) {
                    continue;
                }
                let hosts: Vec<i64> = hs.iter().copied().filter(|h| new.contains(h)).collect();
                if hosts.is_empty() {
                    if !hs.iter().any(|h| departed.contains(h)) {
                        moves.push((eid.clone(), None, pol.home(eid, None), "REHOME"));
                    } // else held; re-homed after the hold if its host stays gone
                    continue;
                }
                if !pol.rebalance_on_join
                    || joined.is_empty()
                    || pol.pinned.contains(eid)
                    || pol.cloned.contains(eid)
                {
                    continue;
                }
                let h = pol.home(eid, None);
                if !hosts.contains(&h) && hosts.len() == 1 {
                    moves.push((eid.clone(), Some(hosts[0]), h, "REBALANCE"));
                } else if !hosts.contains(&h) && joined.contains(&h) {
                    if let Some(src) = pol.replica_rebalance_src(*home, &hosts, h, &mut counts) {
                        moves.push((eid.clone(), Some(src), h, "REBALANCE"));
                    }
                }
            }
            moves
        };
        let mut failed: Vec<Planned> = moves
            .iter()
            .zip(self.run_moves(&moves, false).await)
            .filter(|(_, ok)| !ok)
            .map(|(m, _)| m.clone())
            .collect();
        for k in 1..=JOIN_RETRIES {
            failed.retain(|m| self.still_wanted(m));
            if failed.is_empty() {
                break;
            }
            tokio::time::sleep(JOIN_RETRY * k).await;
            let oks = self.run_moves(&failed, false).await;
            failed = failed
                .into_iter()
                .zip(oks)
                .filter(|(_, ok)| !ok)
                .map(|(m, _)| m)
                .collect();
        }
        if !failed.is_empty() {
            let nodes: BTreeSet<i64> = failed.iter().map(|m| m.2).collect();
            self.note(
                "REBALANCE_INCOMPLETE",
                json!({"moves": failed.len(), "nodes": nodes}),
            );
        }
        if !moves.is_empty() {
            self.note(
                "REBALANCE_DONE",
                json!({"moves": moves.len(), "joined": joined, "departed": departed}),
            );
        }
        self.top_up().await;
    }

    /// Wait (at most JOIN_READY) until every joined node answers a ping. The channel is not
    /// reset: a node that only dropped out of the view still has calls in flight on it.
    async fn await_joined(&self, joined: &BTreeSet<i64>) {
        let mut left: BTreeSet<i64> = {
            let pol = self.policy();
            joined
                .iter()
                .copied()
                .filter(|n| *n != self.node_id && pol.members.contains_key(n))
                .collect()
        };
        let deadline = tokio::time::Instant::now() + JOIN_READY;
        while !left.is_empty() && tokio::time::Instant::now() < deadline {
            let pings = left.iter().map(|&n| async move {
                self.call(n, "ping", json!({}), Duration::from_secs(2))
                    .await
                    .ok()
                    .map(|_| n)
            });
            for n in futures::future::join_all(pings).await.into_iter().flatten() {
                left.remove(&n);
            }
            if !left.is_empty() {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
        if !left.is_empty() {
            self.note("JOIN_UNREACHABLE", json!({"nodes": left}));
        }
    }

    /// A failed rebalance move worth another try: its target is still a member, the expert is
    /// not being moved by something else, and it is not there yet.
    fn still_wanted(&self, m: &Planned) -> bool {
        let (eid, _, dst, _) = m;
        let there = self.live().get(eid).is_some_and(|r| r.1.contains(dst));
        self.policy().members.contains_key(dst)
            && !self.st.lock().unwrap().pending.contains(eid)
            && !there
    }

    /// Move every single-copy expert whose home changed. Overlapping ring changes can leave
    /// experts behind (they were mid-move when the next rebalance ran); repeat until stable.
    pub async fn reconcile(self: &Arc<Self>, passes: usize) -> usize {
        let mut total = 0;
        for _ in 0..passes {
            let live = self.live();
            let pending = self.st.lock().unwrap().pending.clone();
            let moves: Vec<Planned> = {
                let pol = self.policy();
                live.iter()
                    .filter(|(e, (_, hs, _))| {
                        hs.len() == 1
                            && !pending.contains(*e)
                            && !pol.pinned.contains(*e)
                            && !pol.cloned.contains(*e)
                    })
                    .filter_map(|(e, (_, hs, _))| {
                        let h = pol.home(e, None);
                        (!hs.contains(&h) && pol.members.contains_key(&h))
                            .then(|| (e.clone(), Some(hs[0]), h, "REBALANCE"))
                    })
                    .collect()
            };
            if moves.is_empty() {
                break;
            }
            total += self
                .run_moves(&moves, false)
                .await
                .into_iter()
                .filter(|ok| *ok)
                .count();
        }
        total
    }

    /// Move edge-layer experts off nodes that are not trusted (a peer was untrusted, or placed
    /// before this rule): drop the untrusted copy if a trusted one remains, else build a trusted
    /// copy first (from the model files, not from the untrusted host). -> the experts fixed.
    pub async fn enforce_edges(&self) -> usize {
        let bad = {
            let pol = self.policy();
            pol.untrusted(&pol.members)
        };
        if bad.is_empty() {
            return 0;
        }
        let mut fixed = 0;
        for (eid, (_, hs, _)) in self.live() {
            if self.st.lock().unwrap().pending.contains(&eid)
                || !self.policy().is_edge(&eid)
                || !hs.iter().any(|h| bad.contains(h))
            {
                continue;
            }
            if hs.iter().all(|h| bad.contains(h)) {
                let home = self.policy().home(&eid, None);
                if !self.place(&eid, None, home, true, "PRIVACY", true).await {
                    continue;
                }
            }
            let Some((v, hosts, _)) = self.live().get(&eid).cloned() else {
                continue;
            };
            let keep: Vec<i64> = hosts.iter().copied().filter(|h| !bad.contains(h)).collect();
            if self.cas(&eid, v, &keep, None, "PRIVACY").await["committed"] != json!(true) {
                continue;
            }
            for h in hosts.iter().filter(|h| bad.contains(h)) {
                let _ = self
                    .call(
                        *h,
                        "release_expert",
                        json!({"expert_id": eid, "grace": 1.0}),
                        ORDER_TIMEOUT,
                    )
                    .await;
            }
            fixed += 1;
        }
        if fixed > 0 {
            self.note("PRIVACY_REHOME", json!({"experts": fixed}));
        }
        fixed
    }
}

// -- what the node's planners read ---------------------------------------------------------------

/// The read-only policy ops (`coord_homes`, `coord_exclude`, `coord_plan`,
/// `coord_anchor`, `coord_surplus`) over `pol` and the live routes; `busy`: experts moving or
/// with a suspect copy. None for any other op.
pub fn query(
    pol: &Policy,
    live: &Live,
    busy: &HashSet<String>,
    op: &str,
    req: &Value,
) -> Option<Value> {
    let strs = |k: &str| -> Option<Vec<String>> {
        req.get(k).and_then(Value::as_array).map(|a| {
            a.iter()
                .filter_map(|e| e.as_str().map(str::to_string))
                .collect()
        })
    };
    Some(match op {
        "coord_homes" => {
            let without: BTreeSet<i64> = req
                .get("without")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default();
            let base = req.get("base") == Some(&json!(true));
            json!({"ok": true, "homes": homes(pol, strs("eids"), &without, base)})
        }
        "coord_exclude" => {
            let ex: Map<String, Value> = strs("eids")
                .unwrap_or_default()
                .into_iter()
                .map(|e| {
                    let x = json!(pol.exclude(&e));
                    (e, x)
                })
                .collect();
            json!({"ok": true, "exclude": ex})
        }
        "coord_plan" => {
            let plan = if pol.board {
                (*pol.plan(None).1).clone()
            } else {
                Value::Null
            };
            json!({"ok": true, "plan": plan})
        }
        "coord_surplus" => {
            let short = req.get("short_only") == Some(&json!(true));
            json!({"ok": true, "copy": surplus_copy(pol, live, busy, short)})
        }
        "coord_anchor" => {
            let eid = req.get("expert_id").and_then(Value::as_str).unwrap_or("");
            json!({"ok": true, "anchor": anchor(live, eid)})
        }
        _ => return None,
    })
}

/// One copy beyond what its expert now wants, to retire: never the anchor, never an expert
/// cloned or `busy` (moving, or with a suspect copy), and under --replica-zones spread never a
/// zone's last copy. With `short_only`, only copies on hosts holding more than their room. The
/// most over-full host gives way first, then the busiest.
pub fn surplus_copy(
    pol: &Policy,
    live: &Live,
    busy: &HashSet<String>,
    short_only: bool,
) -> Option<(String, i64)> {
    let counts = hosted_counts(live);
    let members = &pol.members;
    let over = |h: i64| -> i64 {
        let c = counts.get(&h).copied().unwrap_or(0);
        members[&h].max_experts.map_or(0, |r| c - r)
    };
    let mut best: Option<((i64, i64, i64), String, i64)> = None;
    for (eid, (_, hs, home)) in live {
        if busy.contains(eid) || pol.cloned.contains(eid) {
            continue;
        }
        let ms: Vec<i64> = hs
            .iter()
            .copied()
            .filter(|h| members.contains_key(h))
            .collect();
        let hosts = Policy::anchor_first(*home, &ms);
        if hosts.len() <= pol.copies_wanted(eid) {
            continue;
        }
        let zones = |hs: &mut dyn Iterator<Item = i64>| {
            hs.map(|h| members[&h].zone()).collect::<BTreeSet<_>>()
        };
        let all = zones(&mut hosts.iter().copied());
        for &h in &hosts[1..] {
            let o = over(h);
            if short_only && o <= 0 {
                continue;
            }
            if pol.spread && zones(&mut hosts.iter().copied().filter(|&x| x != h)) != all {
                continue;
            }
            let score = (o, counts.get(&h).copied().unwrap_or(0), h);
            if best.as_ref().map_or(true, |b| score > b.0) {
                best = Some((score, eid.clone(), h));
            }
        }
    }
    best.map(|(_, e, h)| (e, h))
}

/// The expert's anchor copy: its home while live, else its first live copy.
pub fn anchor(live: &Live, eid: &str) -> Option<i64> {
    let (_, hs, home) = live.get(eid)?;
    Policy::anchor_first(*home, hs).first().copied()
}

/// Homes of `eids` (all experts when None), over the members less `without` (a decommission
/// plans over the members that stay); `base`: the policy's hash, without co-activation homes.
pub fn homes(
    pol: &Policy,
    eids: Option<Vec<String>>,
    without: &BTreeSet<i64>,
    base: bool,
) -> Map<String, Value> {
    let ms: Option<Members> = (!without.is_empty()).then(|| {
        pol.members
            .iter()
            .filter(|(n, _)| !without.contains(n))
            .map(|(n, m)| (*n, m.clone()))
            .collect()
    });
    let ids = eids.unwrap_or_else(|| pol.expert_ids());
    ids.into_iter()
        .map(|e| {
            let h = if base {
                pol.base_home(&e, ms.as_ref())
            } else {
                pol.home(&e, ms.as_ref())
            };
            (e, json!(h))
        })
        .collect()
}
