// SPDX-License-Identifier: AGPL-3.0-only
//! Stable hashing and a capacity-weighted consistent hash ring (ported from brahma/hashing.py;
//! every position, owner and fingerprint is the one the Python computed, so nodes of either
//! build agree on who owns what).
//!
//! * `stable_hash64`: BLAKE2b with an 8-byte digest, read big-endian. Python's `hash()` is salted
//!   per process, so every node would build another ring; BLAKE2b is the same everywhere.
//! * The ring uses the whole 64-bit space: a sorted position list and binary-search lookups, with
//!   about 128 virtual slots per unit of capacity (at least 8, capacity capped at 1000: a beacon
//!   or record cannot make the rebuild hang). On a 64-bit collision the lowest node id keeps the
//!   slot.
//!
//! The node's `ring` (every placeable member: hexastore rows, triplestore.rs) and `expert_ring`
//! (this model's members: experts), the prefix mesh's holders and the coordinator's placement
//! (placement.rs `Ring`) are all this ring. Python reaches it as `brahma._native.HashRing`.

use std::collections::BTreeMap;

use crate::blake2b;

/// The ring's key space, 2**64, as a float (ownership shares).
const RING_SIZE: f64 = 18446744073709551616.0;

/// BLAKE2b-64 of `key`, big-endian (`hashlib.blake2b(key, digest_size=8)`).
pub fn stable_hash64_bytes(key: &[u8]) -> u64 {
    let d = blake2b::blake2b(8, key);
    u64::from_be_bytes(d[..8].try_into().expect("an 8-byte digest"))
}

/// `stable_hash64_bytes` of the UTF-8 of a string.
pub use crate::blake2b::stable_hash64;

/// Consistent hash ring with capacity-weighted virtual slots.
#[derive(Clone, Debug, Default)]
pub struct HashRing {
    pub nodes: BTreeMap<i64, f64>,
    positions: Vec<u64>,
    owners: Vec<i64>,
}

impl HashRing {
    pub const VNODES_PER_UNIT: f64 = 128.0;
    pub const MIN_VNODES: usize = 8;
    /// the same bound as federation.rs check_claims
    pub const MAX_CAPACITY: f64 = 1000.0;

    pub fn new(nodes: impl IntoIterator<Item = (i64, f64)>) -> HashRing {
        let mut r = HashRing::default();
        r.set_nodes(nodes);
        r
    }

    /// Virtual slots for a capacity: 128 per unit, rounded half to even as Python's round().
    pub fn vnode_count(capacity: f64) -> usize {
        let c = if capacity.is_finite() && capacity > 0.0 {
            capacity.min(Self::MAX_CAPACITY)
        } else {
            0.0
        };
        ((Self::VNODES_PER_UNIT * c).round_ties_even() as usize).max(Self::MIN_VNODES)
    }

    pub fn set_nodes(&mut self, nodes: impl IntoIterator<Item = (i64, f64)>) {
        self.nodes = nodes.into_iter().collect();
        let mut points = Vec::new();
        for (&nid, &cap) in &self.nodes {
            for i in 0..Self::vnode_count(cap) {
                points.push((stable_hash64(&format!("node:{nid}:vnode:{i}")), nid));
            }
        }
        points.sort_unstable();
        let (mut positions, mut owners) = (Vec::new(), Vec::new());
        for (pos, nid) in points {
            if positions.last() == Some(&pos) {
                continue; // a 64-bit collision: the lowest node id keeps the slot
            }
            positions.push(pos);
            owners.push(nid);
        }
        self.positions = positions;
        self.owners = owners;
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn index(&self, h: u64) -> usize {
        let i = self.positions.partition_point(|&p| p <= h);
        if i == self.positions.len() {
            0
        } else {
            i
        }
    }

    /// The owner of `key` (None on an empty ring).
    pub fn lookup(&self, key: &str) -> Option<i64> {
        if self.positions.is_empty() {
            return None;
        }
        Some(self.owners[self.index(stable_hash64(key))])
    }

    /// The first `n` distinct owners walking clockwise from `key` (replicas); empty on an empty
    /// ring.
    pub fn lookup_n(&self, key: &str, n: usize) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        if self.positions.is_empty() {
            return out;
        }
        let n = n.min(self.nodes.len());
        if n == 0 {
            return out;
        }
        let len = self.positions.len();
        let i = self.index(stable_hash64(key));
        for step in 0..len {
            let owner = self.owners[(i + step) % len];
            if !out.contains(&owner) {
                out.push(owner);
                if out.len() == n {
                    break;
                }
            }
        }
        out
    }

    /// Fraction of the key space each node owns.
    pub fn ownership(&self) -> BTreeMap<i64, f64> {
        let mut share: BTreeMap<i64, f64> = self.nodes.keys().map(|&n| (n, 0.0)).collect();
        let Some(&last) = self.positions.last() else {
            return share;
        };
        let mut prev = last as i128 - (1i128 << 64);
        for (&pos, owner) in self.positions.iter().zip(&self.owners) {
            *share.entry(*owner).or_default() += (pos as i128 - prev) as f64 / RING_SIZE;
            prev = pos as i128;
        }
        share
    }

    /// Six bytes of BLAKE2b over `id:capacity` (capacity to 4 places), hex: changes exactly when
    /// the members or their capacities do.
    pub fn fingerprint(&self) -> String {
        let items: Vec<String> = self
            .nodes
            .iter()
            .map(|(k, v)| format!("{k}:{}", py_fixed4(*v)))
            .collect();
        hex::encode(blake2b::blake2b(6, items.join(",").as_bytes()))
    }
}

/// Python's `f"{v:.4f}"` (`nan`, `inf`, `-inf` spelled as Python does).
fn py_fixed4(v: f64) -> String {
    if v.is_nan() {
        "nan".into()
    } else {
        format!("{v:.4}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vectors computed with brahma/hashing.py before it was deleted.
    #[test]
    fn hashes_match_the_python() {
        for (k, h) in [
            ("", 16476032584258269876u64),
            ("a", 4681665781835383343),
            ("expert_layer14_moe3", 10312402389177885976),
            ("node:1:vnode:0", 10444790314699081098),
            ("rdf:type", 13434741440022501711),
            ("héllo", 1395503932212621259),
        ] {
            assert_eq!(stable_hash64(k), h, "{k:?}");
            assert_eq!(stable_hash64_bytes(k.as_bytes()), h);
        }
    }

    #[test]
    fn ring_matches_the_python() {
        let r = HashRing::new([(1, 1.0), (2, 2.5), (7, 0.3)]);
        let got: Vec<i64> = (0..20)
            .map(|i| r.lookup(&format!("k{i}")).unwrap())
            .collect();
        assert_eq!(
            got,
            vec![2, 7, 2, 1, 2, 2, 7, 2, 2, 7, 2, 2, 7, 1, 2, 2, 1, 2, 2, 2]
        );
        assert_eq!(r.lookup_n("x", 3), vec![2, 1, 7]);
        assert_eq!(r.lookup_n("k5", 2), vec![2, 1]);
        assert_eq!(r.lookup_n("y", 5), vec![1, 2, 7]);
        let o = r.ownership();
        assert_eq!(o[&1], 0.2906515651601995);
        assert_eq!(o[&2], 0.6375503819808565);
        assert_eq!(o[&7], 0.07179805285894408);
        assert_eq!(r.positions.len(), 486);
        assert_eq!(
            &r.positions[..3],
            &[44243086694741116, 144751650958762393, 202508779054872337]
        );
        assert_eq!(&r.owners[..3], &[1, 2, 2]);
        assert_eq!(*r.positions.last().unwrap(), 18424395057271301193);
        assert_eq!(r.fingerprint(), "0a49eb71a3b3");
        assert_eq!(HashRing::new([(1, 1.0)]).fingerprint(), "0dc764eba32e");
        assert_eq!(
            HashRing::new([(3, 0.12345), (10, 1000.5)]).fingerprint(),
            "6eaf12f435b3"
        );
        assert_eq!(HashRing::default().fingerprint(), "ddd9c40767f9");
    }

    #[test]
    fn capacity_claims_are_bounded() {
        assert_eq!(HashRing::vnode_count(f64::INFINITY), HashRing::MIN_VNODES);
        assert_eq!(HashRing::vnode_count(f64::NAN), HashRing::MIN_VNODES);
        assert_eq!(HashRing::vnode_count(-1.0), 8);
        assert_eq!(HashRing::vnode_count(1e9), 128_000);
        assert_eq!(HashRing::vnode_count(2.5), 320);
        assert_eq!(HashRing::vnode_count(0.3), 38);
        assert_eq!(HashRing::vnode_count(0.12890625), 16); // 16.5: half to even
        let r = HashRing::new([(1, 1.0), (2, f64::INFINITY)]);
        assert!((r.ownership().values().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(r.fingerprint(), "843bfd881ae7");
        assert!(HashRing::default().lookup("x").is_none());
        assert!(HashRing::default().lookup_n("x", 2).is_empty());
    }

    #[test]
    fn balance_capacity_and_minimal_movement() {
        let keys: Vec<String> = (0..20000).map(|i| format!("k{i}")).collect();
        let r12 = HashRing::new((1..=12).map(|i| (i, 1.0)));
        let shares = r12.ownership();
        let min = shares.values().cloned().fold(1.0, f64::min);
        let max = shares.values().cloned().fold(0.0, f64::max);
        assert!(0.04 < min && max < 0.13);
        let r13 = HashRing::new(r12.nodes.clone().into_iter().chain([(13, 1.0)]));
        let moved = keys
            .iter()
            .filter(|k| r12.lookup(k) != r13.lookup(k))
            .count();
        assert!((moved as f64) / (keys.len() as f64) < 0.12); // ~1/13, not ~all keys
        let big = HashRing::new(r12.nodes.clone().into_iter().chain([(13, 24.5)]));
        assert!((big.ownership()[&13] - 24.5 / 36.5).abs() < 0.05);
        let three = r12.lookup_n("x", 3);
        assert_eq!(three.len(), 3);
    }
}
