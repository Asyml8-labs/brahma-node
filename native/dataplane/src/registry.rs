// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's routing registry: expert id -> the hosts that serve it, with a monotonic
//! routing version per route and compare-and-set writes (design review fix #8).
//!
//! Leases are soft state, one per host and kept in memory: host -> expiry. A route is live through
//! a host when the route lists the host and the host's lease (or a hold the lease keeper granted,
//! leases.rs) is live. A renewal is O(1): the host sends a digest of the experts it holds
//! (`hosted_digest`), and its full list only when that digest changes or the registry's own digest
//! for the host disagrees.
//!
//! Routes persist, and only routes: every placement change (a compare-and-set) queues its row for
//! a writer thread, which coalesces what queued meanwhile into one write of the whole map
//! (`registry.json` in the node's directory, written beside and renamed over), so no disk write
//! runs on a caller's task and a renewal writes nothing. A restart keeps the map; every host it
//! lists gets one lease of grace to renew.
//!
//! Nothing here locks: the coordinator (coordinator.rs) holds the registry behind its mutex.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use serde_json::{json, Value};

use crate::blake2b::blake2b;

/// Experts one renewal may list (a whole 12,032-expert model is far below).
pub const MAX_CLAIMS: usize = 1 << 17;

fn eid_hash(eid: &str) -> u64 {
    u64::from_be_bytes(blake2b(8, eid.as_bytes()).try_into().expect("8 bytes"))
}

fn hex16(x: u64) -> String {
    format!("{x:016x}")
}

/// Order-free digest of a set of expert ids: XOR of their 64-bit BLAKE2b hashes, 16 hex digits.
/// The host computes it over what it holds (brahma/routing.py hosted_digest, the same function);
/// the registry keeps the same digest of what it lists for each host, updated per change in O(1).
pub fn hosted_digest<'a>(ids: impl IntoIterator<Item = &'a str>) -> String {
    let set: HashSet<&str> = ids.into_iter().collect();
    hex16(set.into_iter().fold(0, |x, e| x ^ eid_hash(e)))
}

/// A route as stored: the hosts sorted, no lease state.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub version: u64,
    pub hosts: Vec<i64>,
    pub status: String,
    pub home: Option<i64>,
}

/// A route as read: each host with its lease expiry (unix seconds) when it was read.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteRecord {
    pub expert_id: String,
    pub version: u64,
    pub hosts: BTreeMap<i64, f64>,
    pub status: String,
    pub home: Option<i64>,
}

impl RouteRecord {
    /// The hosts whose lease (or hold) is live at `now`, in host order.
    pub fn live_hosts(&self, now: f64) -> Vec<i64> {
        self.hosts
            .iter()
            .filter(|(_, &exp)| exp > now)
            .map(|(&h, _)| h)
            .collect()
    }
}

/// expert -> (version, live hosts, home), every route in expert order.
pub type LiveRoutes = Arc<BTreeMap<String, (u64, Vec<i64>, Option<i64>)>>;

#[derive(Default)]
struct Tx {
    depth: usize,
    routes: HashMap<String, Option<Route>>,
    leases: HashMap<i64, Option<f64>>,
    rows: BTreeSet<String>,
}

type Row = (u64, Vec<i64>, String, Option<i64>);

/// The writer thread's side: what to write and how far it got.
/// Batches of changed rows waiting for the writer, and whether the registry closed.
type Queue = (Vec<Vec<(String, Row)>>, bool);

struct Disk {
    q: Mutex<Queue>,
    /// co-activation placement's homes, written beside the routes (`graph`)
    graph: Mutex<Value>,
    wake: Condvar,
    done: Condvar,
    queued: AtomicU64,
    written: AtomicU64,
    /// rows written and writes made (a write is one file, the whole map)
    pub rows: AtomicU64,
    pub commits: AtomicU64,
}

pub struct Registry {
    pub lease_ttl_s: f64,
    routes: BTreeMap<String, Route>,
    /// host -> expiry of its own renewals
    pub leases: HashMap<i64, f64>,
    /// host -> expiry the lease keeper granted
    pub holds: HashMap<i64, f64>,
    /// host -> experts whose route lists it
    index: HashMap<i64, HashSet<String>>,
    /// host -> XOR digest of index[host]
    digest: HashMap<i64, u64>,
    /// host -> (its latest full list, when it was read)
    claims: HashMap<i64, (HashSet<String>, f64)>,
    /// host -> listed for it but missing from its list
    unclaimed: HashMap<i64, BTreeSet<String>>,
    /// (expert, host) -> when a compare-and-set (or a restore) listed it
    added: HashMap<(String, i64), f64>,
    /// bumped by every route change
    gen: u64,
    live: Option<(u64, BTreeSet<i64>, LiveRoutes)>,
    tx: Tx,
    disk: Option<(Arc<Disk>, Option<std::thread::JoinHandle<()>>)>,
    /// the `graph` section as last saved (or loaded)
    graph: Value,
}

impl Registry {
    /// An empty registry kept in memory only.
    pub fn memory(lease_ttl_s: f64) -> Registry {
        Registry {
            lease_ttl_s,
            routes: BTreeMap::new(),
            leases: HashMap::new(),
            holds: HashMap::new(),
            index: HashMap::new(),
            digest: HashMap::new(),
            claims: HashMap::new(),
            unclaimed: HashMap::new(),
            added: HashMap::new(),
            gen: 0,
            live: None,
            tx: Tx::default(),
            disk: None,
            graph: Value::Null,
        }
    }

    /// The registry persisted at `path`: its routes loaded, every listed host given one lease of
    /// grace (`now` + ttl), later changes written by a writer thread.
    pub fn open(path: &Path, lease_ttl_s: f64, now: f64) -> Result<Registry, String> {
        let mut reg = Registry::memory(lease_ttl_s);
        let mut rows = BTreeMap::new();
        match std::fs::read(path) {
            Ok(raw) => {
                let v: Value =
                    serde_json::from_slice(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
                reg.graph = v.get("graph").cloned().unwrap_or(Value::Null);
                for (eid, r) in v
                    .get("routes")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                {
                    if let Some(row) = parse_row(r) {
                        reg.set(eid, Some(row_route(&row)));
                        rows.insert(eid.clone(), row);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
        let hosts: Vec<i64> = reg.index.keys().copied().collect();
        for h in hosts {
            reg.leases.insert(h, now + lease_ttl_s);
        }
        let disk = Arc::new(Disk {
            q: Mutex::new((Vec::new(), false)),
            graph: Mutex::new(reg.graph.clone()),
            wake: Condvar::new(),
            done: Condvar::new(),
            queued: AtomicU64::new(0),
            written: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            commits: AtomicU64::new(0),
        });
        let (d, p) = (disk.clone(), path.to_path_buf());
        let writer = std::thread::Builder::new()
            .name("registry-writer".into())
            .spawn(move || write_loop(d, p, rows))
            .map_err(|e| e.to_string())?;
        reg.disk = Some((disk, Some(writer)));
        Ok(reg)
    }

    /// (rows written, writes made) so far.
    pub fn writes(&self) -> (u64, u64) {
        self.disk.as_ref().map_or((0, 0), |(d, _)| {
            (
                d.rows.load(Ordering::SeqCst),
                d.commits.load(Ordering::SeqCst),
            )
        })
    }

    /// The `graph` section: co-activation placement's homes (coordinator/graph.rs).
    pub fn graph(&self) -> &Value {
        &self.graph
    }

    /// Keep `v` as the `graph` section, written with the next batch of routes.
    pub fn save_graph(&mut self, v: Value) {
        if self.graph == v {
            return;
        }
        self.graph = v.clone();
        let Some((d, _)) = &self.disk else { return };
        *d.graph.lock().unwrap() = v;
        d.queued.fetch_add(1, Ordering::SeqCst);
        d.q.lock().unwrap().0.push(Vec::new());
        d.wake.notify_all();
    }

    /// Wait until every queued row is on disk.
    pub fn flush(&self) {
        if let Some((d, _)) = &self.disk {
            let mut q = d.q.lock().unwrap();
            while d.written.load(Ordering::SeqCst) < d.queued.load(Ordering::SeqCst) {
                q = d.done.wait(q).unwrap();
            }
        }
    }

    /// Write what is queued and stop the writer.
    pub fn close(&mut self) {
        if let Some((d, writer)) = &mut self.disk {
            d.q.lock().unwrap().1 = true;
            d.wake.notify_all();
            if let Some(w) = writer.take() {
                let _ = w.join();
            }
        }
    }

    fn enqueue(&self, eids: impl IntoIterator<Item = String>) {
        let Some((d, _)) = &self.disk else { return };
        let rows: Vec<(String, Row)> = eids
            .into_iter()
            .filter_map(|e| {
                let r = self.routes.get(&e)?;
                Some((e, (r.version, r.hosts.clone(), r.status.clone(), r.home)))
            })
            .collect();
        if rows.is_empty() {
            return;
        }
        d.queued.fetch_add(1, Ordering::SeqCst);
        d.q.lock().unwrap().0.push(rows);
        d.wake.notify_all();
    }

    /// Run `f` as one transaction: its route rows go to disk as one batch, and when it fails the
    /// routes and leases it changed are restored. Nested transactions join the outer one.
    pub fn transaction<T, E>(
        &mut self,
        f: impl FnOnce(&mut Registry) -> Result<T, E>,
    ) -> Result<T, E> {
        self.tx.depth += 1;
        let r = f(self);
        self.tx.depth -= 1;
        if self.tx.depth == 0 {
            let tx = std::mem::take(&mut self.tx);
            if r.is_err() {
                for (eid, old) in tx.routes {
                    self.set(&eid, old);
                }
                for (h, old) in tx.leases {
                    match old {
                        Some(t) => self.leases.insert(h, t),
                        None => self.leases.remove(&h),
                    };
                }
            } else {
                self.enqueue(tx.rows);
            }
        }
        r
    }

    // -- the map -------------------------------------------------------------------------------

    fn expiry(&self, h: i64) -> f64 {
        let l = self.leases.get(&h).copied().unwrap_or(0.0);
        let k = self.holds.get(&h).copied().unwrap_or(0.0);
        l.max(k)
    }

    fn record(&self, eid: &str, r: &Route) -> RouteRecord {
        RouteRecord {
            expert_id: eid.to_string(),
            version: r.version,
            hosts: r.hosts.iter().map(|&h| (h, self.expiry(h))).collect(),
            status: r.status.clone(),
            home: r.home,
        }
    }

    /// Replace a route in memory, keeping the per-host index and digests in step.
    fn set(&mut self, eid: &str, new: Option<Route>) {
        let before: HashSet<i64> = self
            .routes
            .get(eid)
            .map(|r| r.hosts.iter().copied().collect())
            .unwrap_or_default();
        let after: HashSet<i64> = new
            .as_ref()
            .map(|r| r.hosts.iter().copied().collect())
            .unwrap_or_default();
        let hash = eid_hash(eid);
        for &h in before.difference(&after) {
            if let Some(ix) = self.index.get_mut(&h) {
                ix.remove(eid);
                if ix.is_empty() {
                    self.index.remove(&h);
                }
            }
            *self.digest.entry(h).or_default() ^= hash;
            self.added.remove(&(eid.to_string(), h));
        }
        for &h in after.difference(&before) {
            self.index.entry(h).or_default().insert(eid.to_string());
            *self.digest.entry(h).or_default() ^= hash;
        }
        self.gen += 1;
        match new {
            Some(r) => self.routes.insert(eid.to_string(), r),
            None => self.routes.remove(eid),
        };
    }

    fn write(&mut self, eid: &str, new: Route) {
        if self.tx.depth > 0 {
            let old = self.routes.get(eid).cloned();
            self.tx.routes.entry(eid.to_string()).or_insert(old);
            self.set(eid, Some(new));
            self.tx.rows.insert(eid.to_string());
        } else {
            self.set(eid, Some(new));
            self.enqueue([eid.to_string()]);
        }
    }

    fn grant(&mut self, h: i64, until: f64) {
        if self.tx.depth > 0 {
            let old = self.leases.get(&h).copied();
            self.tx.leases.entry(h).or_insert(old);
        }
        let cur = self.leases.get(&h).copied().unwrap_or(0.0);
        self.leases.insert(h, cur.max(until));
    }

    pub fn get(&self, eid: &str) -> Option<RouteRecord> {
        self.routes.get(eid).map(|r| self.record(eid, r))
    }

    /// Every route, in expert order.
    pub fn all(&self) -> Vec<RouteRecord> {
        self.routes.iter().map(|(e, r)| self.record(e, r)).collect()
    }

    /// Every route's (version, live hosts, home). The same map comes back until a route changes or a
    /// host's liveness does, so frequent reads of a 12k-route model cost a pass over the hosts.
    pub fn live_routes(&mut self, now: f64) -> LiveRoutes {
        let live: BTreeSet<i64> = self
            .index
            .keys()
            .copied()
            .filter(|&h| self.expiry(h) > now)
            .collect();
        if let Some((g, l, m)) = &self.live {
            if *g == self.gen && *l == live {
                return m.clone();
            }
        }
        let m: LiveRoutes = Arc::new(
            self.routes
                .iter()
                .map(|(e, r)| {
                    let hs = r
                        .hosts
                        .iter()
                        .copied()
                        .filter(|h| live.contains(h))
                        .collect();
                    (e.clone(), (r.version, hs, r.home))
                })
                .collect(),
        );
        self.live = Some((self.gen, live, m.clone()));
        m
    }

    /// Live host -> how many routes list it.
    pub fn hosted_counts(&self, now: f64) -> BTreeMap<i64, usize> {
        self.index
            .iter()
            .filter(|(&h, _)| self.expiry(h) > now)
            .map(|(&h, es)| (h, es.len()))
            .collect()
    }

    /// Commit a routing shift only if nobody changed the route first. A host the route did not
    /// list before gets a lease: it has just taken the expert. -> (committed, the route as it is).
    pub fn cas(
        &mut self,
        eid: &str,
        expected: u64,
        hosts: &[i64],
        status: &str,
        home: Option<i64>,
        now: f64,
    ) -> (bool, Option<RouteRecord>) {
        let cur = self.routes.get(eid).cloned();
        let cur_version = cur.as_ref().map_or(0, |r| r.version);
        if cur_version != expected {
            return (false, cur.map(|r| self.record(eid, &r)));
        }
        let new_hosts: Vec<i64> = hosts
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let had: HashSet<i64> = cur
            .as_ref()
            .map(|r| r.hosts.iter().copied().collect())
            .unwrap_or_default();
        for &h in &new_hosts {
            if !had.contains(&h) {
                self.grant(h, now + self.lease_ttl_s);
                self.added.insert((eid.to_string(), h), now);
            }
        }
        let new = Route {
            version: cur_version + 1,
            hosts: new_hosts,
            status: status.to_string(),
            home: home.or(cur.and_then(|r| r.home)),
        };
        self.write(eid, new.clone());
        (true, Some(self.record(eid, &new)))
    }

    // -- leases --------------------------------------------------------------------------------

    /// A host is alive: extend its lease (O(1)).
    ///
    /// With `expert_ids` (its full list) also record what it holds; returns the ids it claims
    /// that the registry does not list for it (it should drop them). With only a `digest`,
    /// returns `Some([])` when it matches the registry's digest for the host, None when the host
    /// should send its full list.
    pub fn renew(
        &mut self,
        host: i64,
        expert_ids: Option<&[Value]>,
        digest: Option<&str>,
        now: f64,
    ) -> Option<Vec<String>> {
        self.leases.insert(host, now + self.lease_ttl_s);
        let Some(ids) = expert_ids else {
            if digest.is_some_and(|d| d == self.digest_of(host)) {
                self.unclaimed.remove(&host); // in step: nothing is missing
                return Some(Vec::new());
            }
            return None;
        };
        let mut seen = HashSet::new();
        let claims: Vec<String> = ids
            .iter()
            .take(MAX_CLAIMS)
            .filter_map(Value::as_str)
            .filter(|e| seen.insert(*e))
            .map(str::to_string)
            .collect();
        let have: HashSet<String> = claims.iter().cloned().collect();
        let listed = self.index.get(&host).cloned().unwrap_or_default();
        for e in have.intersection(&listed) {
            self.added.remove(&(e.clone(), host));
        }
        let missing: BTreeSet<String> = listed.difference(&have).cloned().collect();
        if missing.is_empty() {
            self.unclaimed.remove(&host);
        } else {
            self.unclaimed.insert(host, missing);
        }
        self.claims.insert(host, (have, now));
        Some(claims.into_iter().filter(|e| !listed.contains(e)).collect())
    }

    pub fn digest_of(&self, host: i64) -> String {
        hex16(self.digest.get(&host).copied().unwrap_or(0))
    }

    /// The host's latest full list and when it was read.
    pub fn claims(&self, host: i64) -> Option<&(HashSet<String>, f64)> {
        self.claims.get(&host)
    }

    /// Hosts a route lists or that hold a lease.
    pub fn hosts(&self) -> BTreeSet<i64> {
        self.index
            .keys()
            .chain(self.leases.keys())
            .copied()
            .collect()
    }

    pub fn routes_of(&self, host: i64) -> BTreeSet<String> {
        self.index
            .get(&host)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// The host's own renewals keep it live (a hold does not count).
    pub fn lease_live(&self, host: i64, now: f64) -> bool {
        self.leases.get(&host).is_some_and(|&t| t > now)
    }

    /// Keep a host's routes live until `until` although its lease lapsed (leases.rs).
    pub fn hold(&mut self, host: i64, until: f64) {
        self.holds.insert(host, until);
    }

    pub fn release(&mut self, host: i64) {
        self.holds.remove(&host);
    }

    /// Drop a host's soft state (it is gone and no route lists it).
    pub fn forget(&mut self, host: i64) {
        self.leases.remove(&host);
        self.holds.remove(&host);
        self.claims.remove(&host);
        self.unclaimed.remove(&host);
    }

    /// Take a host off its routes, one version bump each. With `keep_sole`, only off routes that
    /// keep another live copy. -> the changed routes.
    pub fn remove_host(&mut self, host: i64, keep_sole: bool, now: f64) -> Vec<RouteRecord> {
        let r: Result<_, ()> = self.transaction(|reg| {
            let mut out = Vec::new();
            for eid in reg.routes_of(host) {
                let r = reg.routes[&eid].clone();
                let rest: Vec<i64> = r.hosts.iter().copied().filter(|&h| h != host).collect();
                if keep_sole && !rest.iter().any(|&h| reg.expiry(h) > now) {
                    continue;
                }
                let new = Route {
                    version: r.version + 1,
                    hosts: rest,
                    ..r
                };
                reg.write(&eid, new.clone());
                out.push(reg.record(&eid, &new));
            }
            Ok(out)
        });
        r.unwrap_or_default()
    }

    /// Put a host back on a route it left (a suspect host that came back). None if the route is
    /// gone or lists it already.
    pub fn add_host(&mut self, eid: &str, host: i64, now: f64) -> Option<RouteRecord> {
        let r = self.routes.get(eid)?.clone();
        if r.hosts.contains(&host) {
            return None;
        }
        let mut hosts = r.hosts.clone();
        hosts.push(host);
        hosts.sort_unstable();
        let new = Route {
            version: r.version + 1,
            hosts,
            ..r
        };
        self.added.insert((eid.to_string(), host), now); // the same grace as a new copy
        self.write(eid, new.clone());
        Some(self.record(eid, &new))
    }

    /// Take hosts off routes their latest full list left out, once the route has listed them for
    /// a whole lease (a renewal sent before a move committed does not count against it).
    pub fn prune_unclaimed(&mut self, now: f64) -> Vec<RouteRecord> {
        let r: Result<_, ()> = self.transaction(|reg| {
            let mut out = Vec::new();
            let hosts: Vec<i64> = reg.unclaimed.keys().copied().collect();
            for h in hosts {
                let missing = reg.unclaimed.get(&h).cloned().unwrap_or_default();
                let mut left = missing.clone();
                for eid in missing {
                    if !reg.index.get(&h).is_some_and(|ix| ix.contains(&eid)) {
                        left.remove(&eid);
                        continue;
                    }
                    let at = reg
                        .added
                        .get(&(eid.clone(), h))
                        .copied()
                        .unwrap_or(f64::NEG_INFINITY);
                    if now - at <= reg.lease_ttl_s {
                        continue;
                    }
                    let r = reg.routes[&eid].clone();
                    let new = Route {
                        version: r.version + 1,
                        hosts: r.hosts.iter().copied().filter(|&x| x != h).collect(),
                        ..r
                    };
                    reg.write(&eid, new.clone());
                    out.push(reg.record(&eid, &new));
                    left.remove(&eid);
                }
                if left.is_empty() {
                    reg.unclaimed.remove(&h);
                } else {
                    reg.unclaimed.insert(h, left);
                }
            }
            let stale = now - reg.lease_ttl_s;
            let unclaimed = &reg.unclaimed;
            reg.added
                .retain(|(_, h), t| *t >= stale || unclaimed.contains_key(h));
            Ok(out)
        });
        r.unwrap_or_default()
    }

    /// Take every host whose lease (and hold) expired off its routes, and hosts off routes they
    /// no longer claim; each change bumps the version. O(changed routes + hosts), no scan.
    pub fn prune_expired(&mut self, now: f64) -> Vec<RouteRecord> {
        let r: Result<_, ()> = self.transaction(|reg| {
            let mut changed = BTreeMap::new();
            let mut lapsed: Vec<i64> = reg
                .index
                .keys()
                .copied()
                .filter(|&h| reg.expiry(h) <= now)
                .collect();
            lapsed.sort_unstable();
            for h in lapsed {
                for rec in reg.remove_host(h, false, now) {
                    changed.insert(rec.expert_id.clone(), rec);
                }
            }
            for rec in reg.prune_unclaimed(now) {
                changed.insert(rec.expert_id.clone(), rec);
            }
            Ok(changed.into_values().collect())
        });
        r.unwrap_or_default()
    }
}

impl Drop for Registry {
    fn drop(&mut self) {
        self.close();
    }
}

fn parse_row(v: &Value) -> Option<Row> {
    let a = v.as_array()?;
    let version = a.first()?.as_u64()?;
    let hosts: BTreeSet<i64> = a
        .get(1)?
        .as_array()?
        .iter()
        .filter_map(Value::as_i64)
        .collect();
    let status = a
        .get(2)
        .and_then(Value::as_str)
        .unwrap_or("ACTIVE")
        .to_string();
    let home = a.get(3).and_then(Value::as_i64);
    Some((version, hosts.into_iter().collect(), status, home))
}

fn row_route(r: &Row) -> Route {
    Route {
        version: r.0,
        hosts: r.1.clone(),
        status: r.2.clone(),
        home: r.3,
    }
}

fn write_file(path: &Path, rows: &BTreeMap<String, Row>, graph: &Value) -> std::io::Result<()> {
    let routes: serde_json::Map<String, Value> = rows
        .iter()
        .map(|(e, (v, hs, st, home))| (e.clone(), json!([v, hs, st, home])))
        .collect();
    let mut doc = json!({"routes": routes});
    if !graph.is_null() {
        doc["graph"] = graph.clone();
    }
    let body = serde_json::to_vec(&doc)?;
    let tmp: PathBuf = path.with_extension("json.tmp");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&body)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

fn write_loop(d: Arc<Disk>, path: PathBuf, mut rows: BTreeMap<String, Row>) {
    loop {
        let (batches, stop) = {
            let mut q = d.q.lock().unwrap();
            while q.0.is_empty() && !q.1 {
                q = d.wake.wait(q).unwrap();
            }
            (std::mem::take(&mut q.0), q.1)
        };
        if !batches.is_empty() {
            // whatever queued meanwhile goes out as one write
            let n = batches.len() as u64;
            let mut touched = HashSet::new();
            for b in batches {
                for (e, r) in b {
                    touched.insert(e.clone());
                    rows.insert(e, r);
                }
            }
            let graph = d.graph.lock().unwrap().clone();
            match write_file(&path, &rows, &graph) {
                Ok(()) => {
                    d.rows.fetch_add(touched.len() as u64, Ordering::SeqCst);
                    d.commits.fetch_add(1, Ordering::SeqCst);
                }
                Err(e) => log::warn!("registry: writing {}: {e}", path.display()),
            }
            let _q = d.q.lock().unwrap();
            d.written.fetch_add(n, Ordering::SeqCst);
            d.done.notify_all();
        }
        if stop && d.q.lock().unwrap().0.is_empty() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_digest_is_blake2b_64_as_python_writes_it() {
        // brahma.routing.hosted_digest, which the hosts compute
        assert_eq!(hosted_digest(["L0.E1"]), "0be19139b8dd5326");
        assert_eq!(
            hosted_digest(["L1.E7", "L0.E2", "L0.E1", "L0.E2"]),
            "014efb7acb21521e"
        );
        assert_eq!(hosted_digest([]), "0000000000000000");
    }
}
