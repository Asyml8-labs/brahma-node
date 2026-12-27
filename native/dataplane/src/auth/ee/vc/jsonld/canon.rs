// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! RDF Dataset Canonicalization (RDFC-1.0, W3C Recommendation 2024), SHA-256, with a work
//! limit so a crafted graph of look-alike blank nodes is refused instead of spinning.

use super::{Error, Quad, Term};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

/// Hash-N-degree calls allowed for one dataset. Real credentials need a handful.
const MAX_WORK: usize = 4096;
/// Blank nodes that may share one first-degree hash before permutations are refused.
const MAX_GROUP: usize = 8;

#[derive(Clone, Default)]
struct Issuer {
    prefix: &'static str,
    order: Vec<String>,
    ids: HashMap<String, String>,
}

impl Issuer {
    fn new(prefix: &'static str) -> Self {
        Issuer {
            prefix,
            ..Default::default()
        }
    }
    fn get(&self, b: &str) -> Option<&String> {
        self.ids.get(b)
    }
    fn issue(&mut self, b: &str) -> String {
        if let Some(id) = self.ids.get(b) {
            return id.clone();
        }
        let id = format!("{}{}", self.prefix, self.order.len());
        self.order.push(b.to_string());
        self.ids.insert(b.to_string(), id.clone());
        id
    }
}

struct State<'a> {
    quads: &'a [Quad],
    by_blank: HashMap<String, Vec<usize>>,
    canon: Issuer,
    first: HashMap<String, String>,
    work: usize,
}

fn hex256(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

impl State<'_> {
    fn hash_first(&mut self, b: &str) -> String {
        if let Some(h) = self.first.get(b) {
            return h.clone();
        }
        let mut lines: Vec<String> = self.by_blank[b]
            .iter()
            .map(|&i| {
                let q = &self.quads[i];
                let m = |t: &Term| match t {
                    Term::Blank(x) => Term::Blank(if x == b { "a" } else { "z" }.into()),
                    t => t.clone(),
                };
                Quad {
                    s: m(&q.s),
                    p: q.p.clone(),
                    o: m(&q.o),
                    g: q.g.as_ref().map(m),
                }
                .nquad()
            })
            .collect();
        lines.sort();
        let h = hex256(&lines.concat());
        self.first.insert(b.to_string(), h.clone());
        h
    }

    fn hash_related(&mut self, related: &str, q: &Quad, issuer: &Issuer, pos: char) -> String {
        let id = match self.canon.get(related).or_else(|| issuer.get(related)) {
            Some(id) => format!("_:{id}"),
            None => self.hash_first(related),
        };
        let mut input = pos.to_string();
        if pos != 'g' {
            input.push('<');
            input.push_str(q.p.iri());
            input.push('>');
        }
        input.push_str(&id);
        hex256(&input)
    }

    fn hash_n(&mut self, b: &str, mut issuer: Issuer) -> Result<(String, Issuer), Error> {
        self.work += 1;
        if self.work > MAX_WORK {
            return Err(Error::Tangled);
        }
        let mut hn: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for &i in &self.by_blank[b].clone() {
            let q = self.quads[i].clone();
            for (t, pos) in [(Some(&q.s), 's'), (Some(&q.o), 'o'), (q.g.as_ref(), 'g')] {
                if let Some(Term::Blank(r)) = t {
                    if r != b {
                        let h = self.hash_related(r, &q, &issuer, pos);
                        hn.entry(h).or_default().push(r.clone());
                    }
                }
            }
        }
        let mut data = String::new();
        for (h, list) in hn {
            data.push_str(&h);
            if list.len() > MAX_GROUP {
                return Err(Error::Tangled);
            }
            let mut chosen_path = String::new();
            let mut chosen: Option<Issuer> = None;
            for perm in permutations(&list) {
                let mut copy = issuer.clone();
                let mut path = String::new();
                let mut recurse = Vec::new();
                let worse = |p: &str, c: &str| !c.is_empty() && p.len() >= c.len() && p > c;
                for r in &perm {
                    if let Some(id) = self.canon.get(r) {
                        path.push_str("_:");
                        path.push_str(id);
                    } else {
                        if copy.get(r).is_none() {
                            recurse.push(r.clone());
                        }
                        path.push_str("_:");
                        path.push_str(&copy.issue(r));
                    }
                }
                if worse(&path, &chosen_path) {
                    continue;
                }
                let mut skip = false;
                for r in recurse {
                    let (rh, ri) = self.hash_n(&r, copy.clone())?;
                    copy = ri;
                    path.push_str("_:");
                    path.push_str(&copy.issue(&r));
                    path.push('<');
                    path.push_str(&rh);
                    path.push('>');
                    if worse(&path, &chosen_path) {
                        skip = true;
                        break;
                    }
                }
                if skip {
                    continue;
                }
                if chosen_path.is_empty() || path < chosen_path {
                    chosen_path = path;
                    chosen = Some(copy);
                }
            }
            data.push_str(&chosen_path);
            if let Some(c) = chosen {
                issuer = c;
            }
        }
        Ok((hex256(&data), issuer))
    }
}

fn permutations(v: &[String]) -> Vec<Vec<String>> {
    if v.len() <= 1 {
        return vec![v.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..v.len() {
        let mut rest = v.to_vec();
        let x = rest.remove(i);
        for mut p in permutations(&rest) {
            p.insert(0, x.clone());
            out.push(p);
        }
    }
    out
}

/// The canonical N-Quads of a dataset: relabelled blank nodes, sorted, duplicate-free lines.
pub fn canonicalize(quads: &[Quad]) -> Result<String, Error> {
    // The input is a dataset: a quad that occurs twice must not count twice in a hash.
    let mut quads = quads.to_vec();
    quads.sort();
    quads.dedup();
    let quads = &quads[..];
    let mut by_blank: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, q) in quads.iter().enumerate() {
        for t in [Some(&q.s), Some(&q.o), q.g.as_ref()].into_iter().flatten() {
            if let Term::Blank(b) = t {
                let e = by_blank.entry(b.clone()).or_default();
                if e.last() != Some(&i) {
                    e.push(i);
                }
            }
        }
    }
    let mut st = State {
        quads,
        by_blank,
        canon: Issuer::new("c14n"),
        first: HashMap::new(),
        work: 0,
    };
    let mut blanks: Vec<String> = st.by_blank.keys().cloned().collect();
    blanks.sort();
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for b in &blanks {
        let h = st.hash_first(b);
        groups.entry(h).or_default().push(b.clone());
    }
    let mut shared = Vec::new();
    for list in groups.into_values() {
        if list.len() == 1 {
            st.canon.issue(&list[0]);
        } else {
            shared.push(list);
        }
    }
    for list in shared {
        let mut results = Vec::new();
        for b in &list {
            if st.canon.get(b).is_some() {
                continue;
            }
            let mut tmp = Issuer::new("b");
            tmp.issue(b);
            results.push(st.hash_n(b, tmp)?);
        }
        results.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, iss) in results {
            for b in &iss.order {
                st.canon.issue(b);
            }
        }
    }
    let relabel = |t: &Term| match t {
        Term::Blank(b) => Term::Blank(st.canon.ids[b].clone()),
        t => t.clone(),
    };
    let mut lines: Vec<String> = quads
        .iter()
        .map(|q| {
            Quad {
                s: relabel(&q.s),
                p: q.p.clone(),
                o: relabel(&q.o),
                g: q.g.as_ref().map(relabel),
            }
            .nquad()
        })
        .collect();
    lines.sort();
    lines.dedup();
    Ok(lines.concat())
}
