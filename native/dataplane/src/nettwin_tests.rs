// SPDX-License-Identifier: AGPL-3.0-only
//! The learned path-latency model: topology, accuracy guard, gating, trust (from
//! tests/test_nettwin.py).

use std::time::Duration;

use rand::seq::SliceRandom;

use super::*;

/// The Router's read side with chosen values; the Router itself needs real calls over time.
#[derive(Default)]
struct FakeLive {
    links: HashMap<i64, (f64, f64, u64, f64)>,
    v: HashMap<i64, f64>,
}

impl FakeLive {
    fn put(&mut self, h: i64, ms: f64, jit: f64, age_s: f64) {
        self.links.insert(h, (ms, jit, 10, age_s));
        self.v.insert(h, ms);
    }
}

impl Live for FakeLive {
    fn last_known(&self, h: i64) -> Option<f64> {
        self.v.get(&h).copied()
    }
    fn link(&self, h: i64) -> Option<(f64, f64, u64, f64)> {
        self.links.get(&h).copied()
    }
}

struct Mesh {
    members: BTreeMap<i64, Value>,
    truth: BTreeMap<i64, f64>,
    live: FakeLive,
    measured: BTreeSet<i64>,
}

/// A LAN mesh whose true call latency is a sum over links: this node's switch, a trunk per other
/// board, and an access link that is slower on low-capacity hosts. `frac` of it measured.
fn mesh(groups: usize, per: usize, seed: u64, frac: f64) -> Mesh {
    let mut rng = StdRng::seed_from_u64(seed);
    let sw: Vec<f64> = (0..groups).map(|_| rng.gen_range(0.3..1.5)).collect();
    // a trunk to each other board (board 1 is this node's)
    let trunk: Vec<f64> = (0..groups)
        .map(|g| if g > 0 { rng.gen_range(2.0..25.0) } else { 0.0 })
        .collect();
    let mut members: BTreeMap<i64, Value> = [(0, json!({"board": 1, "capacity": 1.0}))].into();
    let mut truth = BTreeMap::new();
    let mut nid = 1;
    for g in 0..groups {
        for _ in 0..per {
            let cap = *[0.22, 1.0, 4.0].choose(&mut rng).unwrap();
            members.insert(nid, json!({"board": g + 1, "capacity": cap}));
            let far = if g > 0 { trunk[g] + sw[g] } else { 0.0 };
            let t = 0.2 + sw[0] + 0.3 + 1.2 / cap + far;
            truth.insert(nid, t * rng.gen_range(0.9..1.1));
            nid += 1;
        }
    }
    let mut ids: Vec<i64> = truth.keys().copied().collect();
    ids.shuffle(&mut rng);
    let measured: BTreeSet<i64> = ids[..(ids.len() as f64 * frac) as usize]
        .iter()
        .copied()
        .collect();
    let mut live = FakeLive::default();
    for h in &measured {
        live.put(*h, truth[h], truth[h] * 0.1, 0.0);
    }
    Mesh {
        members,
        truth,
        live,
        measured,
    }
}

fn std_mesh() -> Mesh {
    mesh(4, 10, 4, 0.6)
}

fn trained(members: &BTreeMap<i64, Value>, live: &FakeLive, rounds: usize, mode: Mode) -> NetTwin {
    let mut tw = NetTwin::new(mode, 1);
    for _ in 0..rounds {
        tw.fit(&snapshot(0, members, Some(live)));
    }
    tw
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn paths_follow_boards_zones_and_the_internet() {
    let me = json!({"board": 1});
    assert_eq!(
        path_of(0, &me, 5, &json!({"board": 1})),
        (strs(&["acc:0", "sw:b:1", "acc:5"]), SAME)
    );
    assert_eq!(
        path_of(0, &me, 6, &json!({"board": 2})),
        (
            strs(&["acc:0", "sw:b:1", "tr:b:1|b:2", "sw:b:2", "acc:6"]),
            CROSS
        )
    );
    // a --zone label groups LAN members whatever their board (AWS round 4: all board 1, six regions)
    let (_, kind) = path_of(
        0,
        &json!({"board": 1, "zone": "use1"}),
        7,
        &json!({"board": 1, "zone": "euw1"}),
    );
    assert_eq!(kind, CROSS);
    assert_eq!(
        path_of(0, &me, 8, &json!({"board": 99, "key": "k", "zone": "eu"})),
        (strs(&["acc:0", "wan:0", "inet:eu", "acc:8"]), FED)
    );
    // the trunk is named the same from either end
    let (a, _) = path_of(0, &json!({"board": 2}), 9, &json!({"board": 1}));
    assert_eq!(a[2], "tr:b:1|b:2");
}

#[test]
fn constants_are_the_board_constants() {
    let me = json!({"board": 1});
    assert_eq!(constant_ms(&me, &json!({"board": 1})), 2.0);
    assert_eq!(constant_ms(&me, &json!({"board": 2})), 10.0);
    assert_eq!(constant_ms(&me, &json!({"board": 0})), 4.0);
    assert_eq!(
        constant_ms(&me, &json!({"board": 9, "key": "k", "rtt_ms": 80.0})),
        80.0
    );
    assert_eq!(
        constant_ms(&me, &json!({"board": 9, "key": "k", "rtt_ms": 0.0})),
        INTERNET_RTT_MS
    );
}

#[test]
fn predicts_unmeasured_peers_far_better_than_the_board_constants() {
    for seed in [4, 6, 9] {
        let m = mesh(4, 10, seed, 0.6);
        let tw = trained(&m.members, &m.live, 10, Mode::On);
        assert!(tw.active(), "seed {seed}: {}", tw.stats(0));
        let un: Vec<i64> = m
            .truth
            .keys()
            .copied()
            .filter(|h| !m.measured.contains(h))
            .collect();
        let err = median(
            un.iter()
                .map(|h| (tw.predict(*h).unwrap().0 - m.truth[h]).abs() / m.truth[h])
                .collect(),
        );
        let cons = median(
            un.iter()
                .map(|h| {
                    (constant_ms(&m.members[&0], &m.members[h]) - m.truth[h]).abs() / m.truth[h]
                })
                .collect(),
        );
        assert!(
            err < 0.25 && err < 0.5 * cons,
            "seed {seed}: {err} vs {cons}"
        );
        let s = tw.stats(32);
        assert!(s["holdout_err"].as_f64() < s["const_err"].as_f64());
    }
}

#[test]
fn stays_off_unless_it_beats_the_constants_on_held_out_peers() {
    let mut members: BTreeMap<i64, Value> = [(0, json!({"board": 1, "capacity": 1.0}))].into();
    let mut live = FakeLive::default();
    for i in 1..41 {
        // the constants are exactly right here
        members.insert(i, json!({"board": 1 + i % 2, "capacity": 1.0}));
        live.put(i, if i % 2 == 0 { 2.0 } else { 10.0 }, 0.1, 0.0);
    }
    let tw = trained(&members, &live, 10, Mode::On);
    assert!(!tw.active() && tw.predict(3).is_none());
}

#[test]
fn too_few_measurements_and_modes_gate_it() {
    let m = std_mesh();
    let mut few = FakeLive::default();
    for h in m.truth.keys().take(MIN_MEASURED - 1) {
        few.put(*h, m.truth[h], 0.1, 0.0);
    }
    assert!(!trained(&m.members, &few, 1, Mode::On).active());
    let mut tw = trained(&m.members, &m.live, 10, Mode::Auto); // 41 members: over the threshold
    assert!(tw.wanted(41) && tw.active());
    tw.size = MIN_NODES; // a mesh of 24 or fewer: unchanged behaviour
    assert!(!tw.wanted(tw.size) && !tw.active() && tw.predict(1).is_none());
    assert_eq!(tw.twin_rows([1, 2]), (false, vec![]));
    tw.mode = Mode::Off;
    tw.size = 41;
    assert!(!tw.active());
}

#[test]
fn peer_claims_are_never_read() {
    let m = std_mesh();
    let a = trained(&m.members, &m.live, 2, Mode::On);
    // self-reported numbers, and a LAN rtt nobody timed
    let lying: BTreeMap<i64, Value> = m
        .members
        .iter()
        .map(|(n, v)| {
            let mut v = v.clone();
            if *n != 0 {
                v["net_claim"] = json!({"rtt_ms": 0.01, "jitter_ms": 0.0});
                v["rtt_ms"] = json!(0.01);
            }
            (*n, v)
        })
        .collect();
    let b = trained(&lying, &m.live, 2, Mode::On);
    assert_eq!(a.preds, b.preds);
}

#[test]
fn federated_peer_is_never_predicted_below_its_handshake_or_the_fastest_seen() {
    let mut m = std_mesh();
    // claims our zone name; and a garbage handshake
    m.members.insert(
        500,
        json!({"board": 99, "key": "k", "zone": "z:b:1", "rtt_ms": 80.0}),
    );
    m.members.insert(
        501,
        json!({"board": 99, "key": "k2", "zone": "far", "rtt_ms": 0.0}),
    );
    let tw = trained(&m.members, &m.live, 10, Mode::On);
    assert!(tw.active());
    assert!(tw.predict(500).unwrap().0 >= 80.0);
    let fastest = m
        .measured
        .iter()
        .map(|h| m.truth[h])
        .fold(f64::INFINITY, f64::min);
    assert!(tw.predict(501).unwrap().0 >= round3(fastest));
    assert!(tw
        .preds
        .values()
        .all(|p| 0.0 < p.0 && p.0 <= 10_000.0 && 0.0 <= p.1 && p.1 <= 4.0 * p.0));
    let (on, rows) = tw.twin_rows([500, 501, 9999]);
    assert!(on && rows.len() == 2);
}

#[test]
fn garbage_and_stale_measurements_are_not_trained_on() {
    let mut m = std_mesh();
    m.live.v.insert(1, f64::NAN);
    m.live.v.insert(2, -3.0);
    m.live.put(3, 5.0, f64::INFINITY, 0.0);
    m.live.put(4, 5.0, 0.1, STALE_S + 1.0);
    m.live.put(5, 5.0, 0.1, 60.0 + AGE_HALF_S);
    let snap = snapshot(0, &m.members, Some(&m.live));
    for h in [1, 2, 4] {
        assert!(!snap.targets.contains_key(&h));
    }
    assert_eq!(snap.targets[&3].1, 0.0);
    assert_eq!(snap.targets[&5].2, 0.5); // half the weight after AGE_HALF_S past a minute
    assert!(snap
        .targets
        .values()
        .all(|t| t.0.is_finite() && t.1.is_finite() && t.2.is_finite()));
}

#[test]
fn real_live_rtt_feeds_the_snapshot() {
    let mut r = Router::new(0, 0.0, Duration::from_secs(30));
    let now = Instant::now();
    for _ in 0..6 {
        r.observe_call(1, 4.0, now);
    }
    r.observe_call(2, 4.0, now); // under 5 samples: not a target yet
    let members: BTreeMap<i64, Value> = (0..3).map(|n| (n, json!({"board": 1}))).collect();
    let live = RouterLive { router: &r, now };
    let snap = snapshot(0, &members, Some(&live));
    assert_eq!(snap.targets.keys().copied().collect::<Vec<_>>(), vec![1]);
    assert!((snap.targets[&1].0 - 4.0).abs() < 1e-6);
}

#[test]
fn gradients_match_finite_differences() {
    let m = mesh(2, 4, 3, 1.0);
    let snap = snapshot(0, &m.members, Some(&m.live));
    let order: Vec<i64> = snap.paths.keys().copied().collect();
    let g = graph(&snap, &order);
    let lay = Layout::new();
    let p = lay.init(5);
    let mut pf = g.pf.clone();
    for r in 0..g.np {
        pf[r * PATH_F + 5] = (r % 2) as f32;
        pf[r * PATH_F + 6] = 0.3 * (r % 2) as f32;
    }
    // loss = sum(d * a) + sum(j * b) for fixed a, b
    let a: Vec<f32> = (0..g.np).map(|r| 0.1 + 0.05 * r as f32).collect();
    let b: Vec<f32> = (0..g.np).map(|r| 0.2 - 0.03 * r as f32).collect();
    let loss = |p: &[f32]| -> f64 {
        let o = forward(&lay, p, &g, &pf);
        (0..g.np)
            .map(|r| (o.d[r] * a[r] + o.j[r] * b[r]) as f64)
            .sum()
    };
    let pass = forward(&lay, &p, &g, &pf);
    let grads = backward(&lay, &p, &g, &pf, &pass, &a, &b);
    let mut rng = StdRng::seed_from_u64(9);
    let mut worst: f64 = 0.0;
    for _ in 0..60 {
        let i = rng.gen_range(0..lay.n);
        let eps = 1e-2f32;
        let (mut hi, mut lo) = (p.clone(), p.clone());
        hi[i] += eps;
        lo[i] -= eps;
        let num = (loss(&hi) - loss(&lo)) / (2.0 * eps as f64);
        let err = (num - grads[i] as f64).abs() / (num.abs() + grads[i].abs() as f64 + 1e-2);
        worst = worst.max(err);
    }
    assert!(worst < 0.05, "worst relative gradient error {worst}");
}

/// The same parameters and graph through PyTorch's nn.Linear / nn.GRUCell model (the deleted
/// brahma/nettwin.py `_Net`, torch 2.16): latency, jitter and a sample of parameter gradients for
/// loss = sum(d * a) + sum(j * b).
#[test]
fn forward_and_gradients_match_pytorch() {
    let m = mesh(4, 3, 3, 0.7);
    let snap = snapshot(0, &m.members, Some(&m.live));
    let order: Vec<i64> = snap.paths.keys().copied().collect();
    let g = graph(&snap, &order);
    let lay = Layout::new();
    let p = lay.init(5);
    let mut pf = g.pf.clone();
    for r in 0..g.np {
        pf[r * PATH_F + 5] = (r % 2) as f32;
        pf[r * PATH_F + 6] = 0.3 * (r % 2) as f32;
    }
    let a: Vec<f32> = (0..g.np).map(|r| 0.1 + 0.05 * r as f32).collect();
    let b: Vec<f32> = (0..g.np).map(|r| 0.2 - 0.03 * r as f32).collect();
    let pass = forward(&lay, &p, &g, &pf);
    let grads = backward(&lay, &p, &g, &pf, &pass, &a, &b);
    let torch_d = [
        3.72907, 3.73892, 3.73906, 6.21243, 6.21254, 6.22899, 6.2292, 6.22194, 6.21271, 6.21257,
        6.22916, 6.22911,
    ];
    let torch_j = [
        1.10283, 1.09662, 1.09662, 1.10437, 1.10433, 1.09355, 1.0935, 1.09891, 1.10432, 1.10435,
        1.09349, 1.09353,
    ];
    let torch_g = [
        (0, 0.00873608),
        (397, -0.00431275),
        (794, 0.148643),
        (1191, -0.00219949),
        (1588, -0.00115352),
        (1985, 0.000192863),
        (2382, 0.000255879),
        (2779, -0.00394227),
        (3176, -0.0100912),
        (3573, 0.0),
        (3970, 0.415337),
        (4367, 0.0),
    ];
    assert_eq!((lay.n, g.np), (4370, 12));
    for (r, (d, j)) in torch_d.iter().zip(torch_j).enumerate() {
        assert!(
            (pass.d[r] as f64 - d).abs() < 1e-4 * d,
            "d[{r}] {} vs {d}",
            pass.d[r]
        );
        assert!(
            (pass.j[r] as f64 - j).abs() < 1e-4 * j,
            "j[{r}] {} vs {j}",
            pass.j[r]
        );
    }
    for (i, v) in torch_g {
        let got = grads[i] as f64;
        assert!(
            (got - v).abs() < 1e-5 + 1e-3 * v.abs(),
            "grad[{i}] {got} vs {v}"
        );
    }
}
