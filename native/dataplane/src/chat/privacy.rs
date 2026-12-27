// SPDX-License-Identifier: AGPL-3.0-only
//! One chat's privacy rule and its exposure record (privacy.py's RequestPrivacy, for the chats
//! this process runs).
//!
//! Hidden vectors are not plaintext, but they can leak what a prompt said, so each chat says who
//! may compute on them:
//!
//! * "private": no untrusted node computes anything for the chat; an expert with no trusted copy
//!   runs on the token node from the model's files.
//! * "mesh": untrusted peers may compute the middle layers of decode steps, but each untrusted
//!   operator (one key, or one /24 or /48: the node names it in its push) gets at most `max_share`
//!   of the chat's routed rows per token step, and among copies of an expert the least-exposed
//!   operator is chosen. Rows over the cap run on trusted nodes or on the token node.
//! * In every mode a prompt pass (prefill) and the first and last `edge` layers go to trusted
//!   nodes only: "mesh" never shows an untrusted peer the prompt's vectors.
//!
//! A row sent counts as exposure when it is sent, answered or not (the host may have seen it, and
//! a host that refuses on purpose must not earn a re-send outside the cap); a row counts as
//! computed only when answered. `report()` has privacy.py's keys.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{json, Value};

/// The operator label of every trusted node (and of this node).
pub const OWN: &str = "own";
/// privacy.MAX_OPERATOR_SHARE
pub const MAX_OPERATOR_SHARE: f64 = 0.5;
/// privacy.EDGE_LAYERS
pub const EDGE_LAYERS: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Private,
    Mesh,
}

impl Mode {
    /// privacy.mode_of: "private" or "mesh" (any case, spaces around), else an error, so a typo
    /// never means "mesh".
    pub fn parse(s: &str) -> Result<Mode, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "private" => Ok(Mode::Private),
            "mesh" => Ok(Mode::Mesh),
            _ => Err(format!(
                "privacy_mode must be one of private, mesh, not {s:?}"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Private => "private",
            Mode::Mesh => "mesh",
        }
    }
}

/// privacy.edge_layers: the first and last `n` of `layers`.
pub fn edge_layers(layers: usize, n: usize) -> HashSet<usize> {
    let n = n.min(layers);
    (0..n).chain(layers - n..layers).collect()
}

/// A host as privacy sees it: trusted, or run by `operator`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Who {
    pub trusted: bool,
    pub operator: String,
}

impl Who {
    pub fn op(&self) -> &str {
        if self.trusted {
            OWN
        } else {
            &self.operator
        }
    }
}

/// One chat's routing rule and exposure.
#[derive(Clone, Debug)]
pub struct ChatPrivacy {
    pub mode: Mode,
    pub max_share: f64,
    /// layers no untrusted node computes, in any mode
    pub edge: HashSet<usize>,
    /// this node, whose own rows are the token node's
    pub node: u32,
    /// operator -> rows computed (answered)
    rows: BTreeMap<String, u64>,
    /// host -> rows computed
    hosts: BTreeMap<u32, u64>,
    /// operator -> rows sent, answered or not (exposure)
    sent: BTreeMap<String, u64>,
    /// operator -> rows sent in the current token step
    step: HashMap<String, u64>,
    /// rows the current step routes in all
    step_rows: u64,
    /// rows the token node computed for want of a trusted host
    local_rows: u64,
    /// largest untrusted share of any one step
    step_max: f64,
    /// rows routed in prompt passes, and of those the ones the token node computed
    prompt_rows: u64,
    prompt_local_rows: u64,
}

impl ChatPrivacy {
    pub fn new(mode: Mode, node: u32, max_share: f64, edge: HashSet<usize>) -> ChatPrivacy {
        ChatPrivacy {
            mode,
            max_share,
            edge,
            node,
            rows: BTreeMap::new(),
            hosts: BTreeMap::new(),
            sent: BTreeMap::new(),
            step: HashMap::new(),
            step_rows: 0,
            local_rows: 0,
            step_max: 0.0,
            prompt_rows: 0,
            prompt_local_rows: 0,
        }
    }

    /// A new token step (or prompt chunk) that routes `expected` rows (tokens x top_k x routed
    /// layers).
    pub fn begin_step(&mut self, expected: u64) {
        self.close_step();
        self.step.clear();
        self.step_rows = expected;
    }

    fn close_step(&mut self) {
        if self.step_rows == 0 {
            return;
        }
        for (op, n) in &self.step {
            if op != OWN {
                self.step_max = self.step_max.max(*n as f64 / self.step_rows as f64);
            }
        }
    }

    /// Whether `rows` rows of `layer` may go to a host: a trusted one always; an untrusted one only
    /// for a mesh chat's decode rows off the edge layers, while its operator has room under the
    /// cap.
    pub fn allowed(&self, who: &Who, rows: u64, layer: usize, prompt: bool) -> bool {
        if who.trusted {
            return true;
        }
        if self.mode != Mode::Mesh || prompt || self.edge.contains(&layer) {
            return false;
        }
        let have = self.step.get(&who.operator).copied().unwrap_or(0);
        (have + rows) as f64 <= self.max_share * self.step_rows as f64 + 1e-9
    }

    /// The candidates `rows` rows of one expert may go to: the allowed ones, and of the untrusted
    /// among them only the least-exposed operator's (spread across operators). Empty: compute on
    /// the token node.
    pub fn candidates(
        &self,
        hosts: &[(u32, Who)],
        rows: u64,
        layer: usize,
        prompt: bool,
    ) -> Vec<u32> {
        let ok: Vec<&(u32, Who)> = hosts
            .iter()
            .filter(|(_, w)| self.allowed(w, rows, layer, prompt))
            .collect();
        let far: HashSet<&str> = ok
            .iter()
            .filter(|(_, w)| !w.trusted)
            .map(|(_, w)| w.operator.as_str())
            .collect();
        if far.len() <= 1 {
            return ok.iter().map(|(h, _)| *h).collect();
        }
        let sent = |op: &str| self.sent.get(op).copied().unwrap_or(0);
        let least = far.iter().map(|op| sent(op)).min().unwrap_or(0);
        ok.iter()
            .filter(|(_, w)| w.trusted || sent(&w.operator) == least)
            .map(|(h, _)| *h)
            .collect()
    }

    /// `rows` rows are being sent to a host (before the answer, so the cap sees them).
    pub fn record(&mut self, who: &Who, rows: u64, prompt: bool) {
        if prompt {
            self.prompt_rows += rows;
        }
        let op = who.op().to_string();
        *self.sent.entry(op.clone()).or_default() += rows;
        *self.step.entry(op).or_default() += rows;
    }

    /// `rows` rows computed on the token node (an expert hosted here, or read from the model's
    /// files): `fallback` when it ran here for want of an allowed host.
    pub fn here(&mut self, rows: u64, prompt: bool, fallback: bool) {
        if prompt {
            self.prompt_rows += rows;
        }
        if fallback {
            self.local_rows += rows;
            if prompt {
                self.prompt_local_rows += rows;
            }
        }
        *self.rows.entry(OWN.to_string()).or_default() += rows;
        *self.hosts.entry(self.node).or_default() += rows;
    }

    /// `host` answered `rows` rows.
    pub fn done(&mut self, host: u32, who: &Who, rows: u64) {
        *self.rows.entry(who.op().to_string()).or_default() += rows;
        *self.hosts.entry(host).or_default() += rows;
    }

    /// Rows sent to operator `op` in the current step.
    pub fn step_sent(&self, op: &str) -> u64 {
        self.step.get(op).copied().unwrap_or(0)
    }

    pub fn step_rows(&self) -> u64 {
        self.step_rows
    }

    /// privacy.RequestPrivacy.report's keys.
    pub fn report(&mut self) -> Value {
        self.close_step();
        let total: u64 = self.rows.values().sum();
        let share = |n: u64| {
            if total == 0 {
                0.0
            } else {
                ((n as f64 / total as f64) * 1e4).round() / 1e4
            }
        };
        let mut seen: BTreeMap<&str, u64> = self
            .sent
            .keys()
            .filter(|op| op.as_str() != OWN)
            .map(|op| (op.as_str(), 0))
            .collect();
        for (op, n) in &self.rows {
            seen.insert(op, *n);
        }
        let mut ops: Vec<(&str, u64)> = seen.into_iter().collect();
        ops.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let operators: Vec<Value> = ops
            .iter()
            .map(|(op, n)| {
                let mut o = json!({"operator": op, "trusted": *op == OWN, "rows": n,
                                   "share": share(*n)});
                if *op != OWN {
                    o["sent"] = json!(self.sent.get(*op).copied().unwrap_or(0));
                }
                o
            })
            .collect();
        let far: Vec<f64> = ops
            .iter()
            .filter(|(op, _)| *op != OWN)
            .map(|(_, n)| share(*n))
            .collect();
        let unanswered: u64 = self
            .sent
            .iter()
            .filter(|(op, _)| op.as_str() != OWN)
            .map(|(op, n)| n.saturating_sub(self.rows.get(op).copied().unwrap_or(0)))
            .sum();
        json!({
            "mode": self.mode.name(),
            "operators": operators,
            "nodes": self.hosts.keys().collect::<Vec<_>>(),
            "untrusted_operators": far.len(),
            "max_untrusted_share": far.iter().cloned().fold(0.0, f64::max),
            "max_untrusted_step_share": (self.step_max * 1e4).round() / 1e4,
            "max_share_cap": if self.mode == Mode::Mesh { self.max_share } else { 0.0 },
            "local_fallback_rows": self.local_rows,
            "prompt_rows": self.prompt_rows,
            "prompt_local_fallback_rows": self.prompt_local_rows,
            "unanswered_untrusted_rows": unanswered,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trusted() -> Who {
        Who {
            trusted: true,
            operator: OWN.into(),
        }
    }

    fn far(op: &str) -> Who {
        Who {
            trusted: false,
            operator: op.into(),
        }
    }

    /// A tiny deterministic generator for the simulations.
    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    #[test]
    fn modes_parse_strictly() {
        assert_eq!(Mode::parse(" Mesh ").unwrap(), Mode::Mesh);
        assert_eq!(Mode::parse("private").unwrap(), Mode::Private);
        assert!(Mode::parse("public").is_err());
        assert!(Mode::parse("").is_err());
        assert_eq!(edge_layers(4, 1), [0, 3].into_iter().collect());
        assert_eq!(edge_layers(2, 1), [0, 1].into_iter().collect());
        assert!(edge_layers(4, 0).is_empty());
        assert_eq!(edge_layers(2, 5), [0, 1].into_iter().collect());
    }

    #[test]
    fn private_never_allows_an_untrusted_host() {
        let p = ChatPrivacy::new(Mode::Private, 1, 1.0, HashSet::new());
        assert!(p.allowed(&trusted(), 100, 2, false));
        assert!(!p.allowed(&far("net:a"), 1, 2, false));
        let hosts = vec![(5, far("net:a")), (6, far("net:b"))];
        assert!(p.candidates(&hosts, 1, 2, false).is_empty());
    }

    /// privacy.py's "Prompt passes" and "First and last layers": trusted hosts only, any mode.
    #[test]
    fn prompt_rows_and_edge_layers_stay_trusted_in_mesh_mode() {
        let mut p = ChatPrivacy::new(Mode::Mesh, 1, 1.0, edge_layers(6, 1));
        p.begin_step(100);
        let hosts = vec![(2, trusted()), (5, far("net:a"))];
        assert_eq!(p.candidates(&hosts, 1, 3, false), vec![2, 5]);
        assert_eq!(p.candidates(&hosts, 1, 3, true), vec![2]);
        assert_eq!(p.candidates(&hosts, 1, 0, false), vec![2]);
        assert_eq!(p.candidates(&hosts, 1, 5, false), vec![2]);
    }

    /// test_privacy.test_mesh_mode_caps_each_operator_and_spreads_across_them, on the rule alone.
    #[test]
    fn mesh_mode_caps_each_operator_and_spreads_across_them() {
        let mut rng = Lcg(11);
        for trial in 0..30 {
            let n_far = 1 + rng.below(5);
            let (layers, experts, top_k) = (6, 8, 2);
            let cap = [0.2, 0.34, 0.5][rng.below(3)];
            // one operator per /24, two hosts share one
            let who = |h: usize| far(&format!("net:198.51.{}.0/24", 100 + h / 2));
            let mut hosting: HashMap<(usize, usize), Vec<(u32, Who)>> = HashMap::new();
            for l in 0..layers {
                for e in 0..experts {
                    let mut hs: Vec<(u32, Who)> = Vec::new();
                    for _ in 0..1 + rng.below(n_far) {
                        let h = 10 + rng.below(n_far);
                        if !hs.iter().any(|x| x.0 == h as u32) {
                            hs.push((h as u32, who(h)));
                        }
                    }
                    if rng.below(5) == 0 {
                        hs.push((2, trusted()));
                    }
                    hosting.insert((l, e), hs);
                }
            }
            let mut p = ChatPrivacy::new(Mode::Mesh, 1, cap, HashSet::new());
            for tokens in [5u64, 1, 1, 1] {
                p.begin_step(tokens * top_k * layers as u64);
                for l in 0..layers {
                    let mut rows: HashMap<usize, u64> = HashMap::new();
                    for _ in 0..tokens {
                        for _ in 0..top_k {
                            *rows.entry(rng.below(experts)).or_default() += 1;
                        }
                    }
                    let mut es: Vec<_> = rows.into_iter().collect();
                    es.sort_unstable();
                    for (e, n) in es {
                        let hs = &hosting[&(l, e)];
                        let c = p.candidates(hs, n, l, false);
                        match c.first() {
                            Some(&h) => {
                                let w = hs.iter().find(|x| x.0 == h).unwrap().1.clone();
                                p.record(&w, n, false);
                                p.done(h, &w, n);
                            }
                            None => p.here(n, false, true),
                        }
                    }
                }
                for (op, n) in &p.step {
                    assert!(
                        op == OWN || *n as f64 <= cap * p.step_rows as f64 + 1e-9,
                        "trial {trial}: {op} got {n} of {}",
                        p.step_rows
                    );
                }
            }
            let rep = p.report();
            let max = rep["max_untrusted_share"].as_f64().unwrap();
            let step_max = rep["max_untrusted_step_share"].as_f64().unwrap();
            assert!(max <= cap + 1e-9 && step_max <= cap + 1e-9, "{rep}");
            let total: f64 = rep["operators"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o["share"].as_f64().unwrap())
                .sum();
            assert!((total - 1.0).abs() < 1e-3, "{rep}");
            if n_far >= 3 {
                assert!(
                    rep["untrusted_operators"].as_u64().unwrap() >= 2,
                    "copies on several operators are spread: {rep}"
                );
            }
        }
    }

    /// test_privacy.test_failed_sends_count_as_exposure_not_as_computed_rows
    #[test]
    fn failed_sends_count_as_exposure_not_as_computed_rows() {
        let mut p = ChatPrivacy::new(Mode::Mesh, 1, 1.0, HashSet::new());
        p.begin_step(100);
        let w = far("net:a");
        // sent twice, answered once (the first host refused it)
        p.record(&w, 8, false);
        p.record(&w, 8, false);
        p.done(5, &w, 8);
        let rep = p.report();
        let f = &rep["operators"][0];
        assert_eq!(
            (f["rows"].as_u64(), f["sent"].as_u64()),
            (Some(8), Some(16))
        );
        assert_eq!(rep["unanswered_untrusted_rows"], 8);
        assert_eq!(rep["nodes"], json!([5]));
        assert_eq!(p.step_sent("net:a"), 16, "the cap still counts what it saw");
    }

    /// test_privacy.test_an_unanswered_host_is_reported_but_not_as_computing
    #[test]
    fn an_unanswered_host_is_reported_but_not_as_computing() {
        let mut p = ChatPrivacy::new(Mode::Mesh, 1, 1.0, HashSet::new());
        p.begin_step(10);
        p.record(&far("net:a"), 3, false); // sent; it never answered
        let rep = p.report();
        assert_eq!(rep["nodes"], json!([]));
        assert_eq!(rep["unanswered_untrusted_rows"], 3);
        assert_eq!(rep["operators"][0]["rows"], 0);
        assert_eq!(rep["operators"][0]["sent"], 3);
        assert_eq!(rep["max_untrusted_step_share"], 0.3);
    }

    #[test]
    fn the_report_has_privacy_pys_keys() {
        let mut p = ChatPrivacy::new(Mode::Private, 4, MAX_OPERATOR_SHARE, edge_layers(2, 1));
        p.begin_step(4);
        p.record(&trusted(), 2, true);
        p.done(9, &trusted(), 2);
        p.here(2, true, true);
        let rep = p.report();
        assert_eq!(
            rep,
            json!({"mode": "private",
                   "operators": [{"operator": "own", "trusted": true, "rows": 4, "share": 1.0}],
                   "nodes": [4, 9], "untrusted_operators": 0, "max_untrusted_share": 0.0,
                   "max_untrusted_step_share": 0.0, "max_share_cap": 0.0,
                   "local_fallback_rows": 2, "prompt_rows": 4, "prompt_local_fallback_rows": 2,
                   "unanswered_untrusted_rows": 0})
        );
    }
}
