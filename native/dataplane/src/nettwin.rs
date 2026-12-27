// SPDX-License-Identifier: AGPL-3.0-only
//! A learned model of this node's network paths: expected call latency and jitter to each peer.
//!
//! Routing on a LAN uses fixed board constants (routing.rs `Router::link_penalty`), and hedging
//! waits for a host's own reply history before it will hedge (hedging.rs). Both are guesses for a
//! host this node has not called yet. On a large mesh most hosts are in that state for most
//! experts, so this module predicts them from the hosts it has called.
//!
//! The model is a small graph network in the style of RouteNet: each path from this node to a
//! peer is the sequence of links it crosses (this node's access link, its board or zone switch,
//! the trunk to another board or zone, the internet, the peer's access link), and links are shared
//! by many paths. Path states run a GRU over their links; link states are updated from the paths
//! that cross them; after a few rounds each hop reads out a delay in ms, a path's latency is the
//! sum of its hops, and its jitter is read from the final path state. A peer this node has never
//! called still gets a sensible prediction when its path shares a switch or trunk with peers it
//! has called. Forward pass, backward pass and Adam are written out here (f32, deterministic from
//! the seed).
//!
//! Trust (netplace.rs): the model is trained only on round trips this node timed itself
//! (routing.rs `LiveRtt`, real expert calls). What a peer says about itself (`net_claim`, its own
//! measurements) is never read, not as a target and not as a feature. The inputs are the mesh
//! facts routing already uses (board, `--zone` label, LAN capacity) and, for a federated peer, the
//! handshake round trip this node timed. A federated peer is never predicted below that handshake
//! round trip, and no peer below the fastest round trip this node has measured, so a peer cannot
//! get a low prediction by declaring a zone. A host's own measurements always win over a
//! prediction (routing.rs `lan_ms`, hedging.rs).
//!
//! Accuracy: each training round leaves a rotating fifth of the measured peers out (never an
//! input, never trained on) and scores the model on them, next to the board constants on the same
//! peers. Predictions are used only while the model's held-out error (median relative error,
//! pooled over the last POOL_ROUNDS rounds, so every measured peer once) is at most MAX_ERR and at
//! most BEAT times the constants'. In `auto` mode the model runs only on meshes of more than
//! MIN_NODES members; below that, nothing is trained and nothing changes.
//!
//! The node trains it every TRAIN_EVERY_S off its event loop and pushes the predictions into its
//! Router (`set_twin`): brahma._native.NetTwin.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Map, Value};

use crate::netplace::sane_ms;
use crate::placement::{INTERNET_RTT_MS, SERVER_BOARD};
use crate::routing::Router;

/// auto: on for meshes of more than this many members.
pub const MIN_NODES: usize = 24;
/// Seconds between training rounds.
pub const TRAIN_EVERY_S: f64 = 30.0;
/// Peers with own measurements needed before predictions are used.
pub const MIN_MEASURED: usize = 5;
/// Held-out median relative error above this: predictions unused...
pub const MAX_ERR: f64 = 0.5;
/// ...and it must be at most this fraction of the board constants' error.
pub const BEAT: f64 = 0.8;
/// Held-out errors pooled over this many rounds (every measured peer once).
pub const POOL_ROUNDS: usize = 5;
pub const HIDDEN: usize = 16;
/// Message-passing rounds.
pub const ITERS: usize = 3;
pub const STEPS_FIRST: usize = 120;
pub const STEPS_WARM: usize = 30;
pub const LR: f32 = 0.02;
pub const WEIGHT_DECAY: f32 = 1e-4;
pub const CLIP_NORM: f32 = 5.0;
/// A measurement older than this is not trained on...
pub const STALE_S: f64 = 3600.0;
/// ...and its weight halves every this many seconds after the first minute.
pub const AGE_HALF_S: f64 = 300.0;
pub const MAX_PATH: usize = 5;
pub const MAX_MS_JITTER: f64 = 10_000.0;
/// Share of the visible measurements hidden (and predicted) per training step.
pub const HIDE: f32 = 0.3;

pub const LINK_TYPES: [&str; 5] = ["acc", "sw", "tr", "wan", "inet"];
pub const SAME: usize = 0;
pub const CROSS: usize = 1;
pub const FED: usize = 2;
/// Link features: type one-hot, is this node, log2 capacity (LAN access links).
pub const LINK_F: usize = LINK_TYPES.len() + 2;
/// Path features: kind one-hot; handshake RTT (has, log); own measurement (has, log ms, log
/// jitter).
pub const PATH_F: usize = 3 + 2 + 3;

// the board constants (placement.rs round_trip_ms)
const INTRA_BOARD_MS: f64 = 2e3 * 0.001;
const SERVER_UPLINK_MS: f64 = 2e3 * 0.002;
const INTER_BOARD_MS: f64 = 2e3 * 0.005;

/// auto (more than MIN_NODES members), on, off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    On,
    Off,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "auto" => Some(Mode::Auto),
            "on" => Some(Mode::On),
            "off" => Some(Mode::Off),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::On => "on",
            Mode::Off => "off",
        }
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The first 64 characters of a non-empty string field.
fn label(m: &Value, k: &str) -> Option<String> {
    m.get(k)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(64).collect())
}

/// A LAN member's group: its --zone label if it has one, else its board.
fn group(m: &Value) -> String {
    if let Some(z) = label(m, "zone") {
        return format!("z:{z}");
    }
    let board = match m.get("board") {
        None => Some(1),
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|x| x.is_finite()).map(|x| x as i64)),
        Some(Value::Bool(b)) => Some(*b as i64),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    };
    board.map_or_else(|| "b:?".to_string(), |b| format!("b:{b}"))
}

/// The links on the path from this node (`me`, its member record `mine`) to member `nid`, and
/// the path kind. Only facts routing already reads: whether nid is federated, its board, its zone.
pub fn path_of(me: i64, mine: &Value, nid: i64, m: &Value) -> (Vec<String>, usize) {
    if truthy(m.get("key")) {
        // federated: over the internet
        let z = label(m, "zone").unwrap_or_else(|| "?".into());
        return (
            vec![
                format!("acc:{me}"),
                format!("wan:{me}"),
                format!("inet:{z}"),
                format!("acc:{nid}"),
            ],
            FED,
        );
    }
    let (gm, gh) = (group(mine), group(m));
    if gm == gh {
        return (
            vec![
                format!("acc:{me}"),
                format!("sw:{gm}"),
                format!("acc:{nid}"),
            ],
            SAME,
        );
    }
    let (a, b) = if gm <= gh { (&gm, &gh) } else { (&gh, &gm) };
    (
        vec![
            format!("acc:{me}"),
            format!("sw:{gm}"),
            format!("tr:{a}|{b}"),
            format!("sw:{gh}"),
            format!("acc:{nid}"),
        ],
        CROSS,
    )
}

/// What Brahma assumes without measurements: the board constants for LAN members, the handshake
/// round trip or INTERNET_RTT_MS for federated peers.
pub fn constant_ms(mine: &Value, m: &Value) -> f64 {
    if truthy(m.get("key")) {
        return sane_ms(m.get("rtt_ms")).unwrap_or(INTERNET_RTT_MS);
    }
    let (gm, gh) = (group(mine), group(m));
    if gm == gh {
        INTRA_BOARD_MS
    } else if gm == format!("b:{SERVER_BOARD}") || gh == format!("b:{SERVER_BOARD}") {
        SERVER_UPLINK_MS
    } else {
        INTER_BOARD_MS
    }
}

/// The call latencies this node timed: routing.rs `LiveRtt` (a fake in tests).
pub trait Live {
    /// Smoothed ms once measured enough, however old.
    fn last_known(&self, host: i64) -> Option<f64>;
    /// (ms, jitter ms, samples, seconds since the last call).
    fn link(&self, host: i64) -> Option<(f64, f64, u64, f64)>;
}

/// A Router's live latencies as of `now`.
pub struct RouterLive<'a> {
    pub router: &'a Router,
    pub now: Instant,
}

impl Live for RouterLive<'_> {
    fn last_known(&self, host: i64) -> Option<f64> {
        u64::try_from(host)
            .ok()
            .and_then(|h| self.router.live.last_known(h))
    }

    fn link(&self, host: i64) -> Option<(f64, f64, u64, f64)> {
        let h = u64::try_from(host).ok()?;
        self.router.live.links.get(&h).map(|l| {
            (
                l.ms,
                l.jitter_ms,
                l.samples,
                self.now.saturating_duration_since(l.last).as_secs_f64(),
            )
        })
    }
}

/// One training round's inputs, copied from the member table and the live latencies so training
/// reads no live state.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub me: i64,
    /// nid -> (links, kind)
    pub paths: BTreeMap<i64, (Vec<String>, usize)>,
    /// LAN members' capacity
    pub caps: HashMap<i64, f64>,
    /// federated peers: the handshake round trip timed here
    pub handshake: HashMap<i64, f64>,
    /// nid -> board-constant ms
    pub consts: HashMap<i64, f64>,
    /// nid -> (ms, jitter ms, weight), timed here
    pub targets: BTreeMap<i64, (f64, f64, f64)>,
    pub size: usize,
}

/// Build a Snapshot from the member table and the call latencies this node timed. Peer claims are
/// not read.
pub fn snapshot(me: i64, members: &BTreeMap<i64, Value>, live: Option<&dyn Live>) -> Snapshot {
    let empty = Value::Null;
    let mine = members.get(&me).filter(|m| m.is_object()).unwrap_or(&empty);
    let mut s = Snapshot {
        me,
        size: members.len(),
        ..Default::default()
    };
    for (&nid, m) in members {
        if nid == me || !m.is_object() {
            continue;
        }
        s.paths.insert(nid, path_of(me, mine, nid, m));
        s.consts.insert(nid, constant_ms(mine, m));
        if truthy(m.get("key")) {
            // timed by this node's handshake
            if let Some(r) = sane_ms(m.get("rtt_ms")) {
                s.handshake.insert(nid, r);
            }
        } else if let Some(c) = m
            .get("capacity")
            .and_then(Value::as_f64)
            .filter(|c| c.is_finite() && *c > 0.0)
        {
            s.caps.insert(nid, c);
        }
        let Some(live) = live else { continue };
        let ms = live.last_known(nid).and_then(|v| sane_ms(Some(&json!(v))));
        let (Some(ms), Some((_, jit, _, age))) = (ms, live.link(nid)) else {
            continue;
        };
        if age > STALE_S {
            continue;
        }
        let jit = if jit.is_finite() { jit } else { 0.0 };
        let w = if age < 60.0 {
            1.0
        } else {
            0.5f64.powf((age - 60.0) / AGE_HALF_S).max(0.1)
        };
        s.targets
            .insert(nid, (ms, jit.clamp(0.0, MAX_MS_JITTER), w));
    }
    s
}

// -- the network ----------------------------------------------------------------------------------

/// A dense layer's place in the parameter vector: weight [out x inp], then bias [out].
#[derive(Clone, Copy, Debug)]
struct Lin {
    w: usize,
    b: usize,
    out: usize,
    inp: usize,
}

impl Lin {
    fn alloc(n: &mut usize, out: usize, inp: usize) -> Lin {
        let w = *n;
        *n += out * inp;
        let b = *n;
        *n += out;
        Lin { w, b, out, inp }
    }

    /// y = W x + b.
    fn fwd(&self, p: &[f32], x: &[f32], y: &mut [f32]) {
        for (o, yo) in y.iter_mut().enumerate().take(self.out) {
            let row = &p[self.w + o * self.inp..self.w + (o + 1) * self.inp];
            *yo = p[self.b + o] + row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        }
    }

    /// Gradients of W and b from dy at input x; dx += W^T dy when given.
    fn bwd(&self, p: &[f32], g: &mut [f32], x: &[f32], dy: &[f32], dx: Option<&mut [f32]>) {
        for (o, &d) in dy.iter().enumerate().take(self.out) {
            if d == 0.0 {
                continue;
            }
            g[self.b + o] += d;
            let gw = &mut g[self.w + o * self.inp..self.w + (o + 1) * self.inp];
            for (gi, xi) in gw.iter_mut().zip(x) {
                *gi += d * xi;
            }
        }
        if let Some(dx) = dx {
            for (o, &d) in dy.iter().enumerate().take(self.out) {
                if d == 0.0 {
                    continue;
                }
                let row = &p[self.w + o * self.inp..self.w + (o + 1) * self.inp];
                for (xi, wi) in dx.iter_mut().zip(row) {
                    *xi += d * wi;
                }
            }
        }
    }
}

/// A GRU cell (PyTorch's GRUCell: gates r, z, n).
#[derive(Clone, Copy, Debug)]
struct Gru {
    ih: Lin,
    hh: Lin,
}

/// What a GRU step keeps for its backward pass.
#[derive(Clone, Debug, Default)]
struct GruStep {
    r: Vec<f32>,
    z: Vec<f32>,
    n: Vec<f32>,
    /// W_hn h + b_hn
    ghn: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Gru {
    fn fwd(&self, p: &[f32], x: &[f32], h: &[f32], out: &mut [f32]) -> GruStep {
        let k = HIDDEN;
        let (mut gi, mut gh) = (vec![0.0; 3 * k], vec![0.0; 3 * k]);
        self.ih.fwd(p, x, &mut gi);
        self.hh.fwd(p, h, &mut gh);
        let mut s = GruStep {
            r: vec![0.0; k],
            z: vec![0.0; k],
            n: vec![0.0; k],
            ghn: gh[2 * k..].to_vec(),
        };
        for i in 0..k {
            s.r[i] = sigmoid(gi[i] + gh[i]);
            s.z[i] = sigmoid(gi[k + i] + gh[k + i]);
            s.n[i] = (gi[2 * k + i] + s.r[i] * gh[2 * k + i]).tanh();
            out[i] = (1.0 - s.z[i]) * s.n[i] + s.z[i] * h[i];
        }
        s
    }

    /// From d(h'): parameter gradients, dx += .., dh += ...
    #[allow(clippy::too_many_arguments)]
    fn bwd(
        &self,
        p: &[f32],
        g: &mut [f32],
        s: &GruStep,
        x: &[f32],
        h: &[f32],
        dout: &[f32],
        dx: &mut [f32],
        dh: &mut [f32],
    ) {
        let k = HIDDEN;
        let (mut di, mut dhh) = (vec![0.0; 3 * k], vec![0.0; 3 * k]);
        for i in 0..k {
            let (r, z, n) = (s.r[i], s.z[i], s.n[i]);
            let dn = dout[i] * (1.0 - z);
            let dz = dout[i] * (h[i] - n);
            dh[i] += dout[i] * z;
            let dan = dn * (1.0 - n * n);
            let dr = dan * s.ghn[i];
            let daz = dz * z * (1.0 - z);
            let dar = dr * r * (1.0 - r);
            di[i] = dar;
            di[k + i] = daz;
            di[2 * k + i] = dan;
            dhh[i] = dar;
            dhh[k + i] = daz;
            dhh[2 * k + i] = dan * r;
        }
        self.ih.bwd(p, g, x, &di, Some(dx));
        self.hh.bwd(p, g, h, &dhh, Some(dh));
    }
}

/// The network's layout over one parameter vector.
#[derive(Clone, Copy, Debug)]
struct Layout {
    link_in: Lin,
    path_in: Lin,
    path_rnn: Gru,
    link_upd: Gru,
    hop1: Lin,
    hop2: Lin,
    jit1: Lin,
    jit2: Lin,
    n: usize,
}

impl Layout {
    fn new() -> Layout {
        let h = HIDDEN;
        let mut n = 0;
        let link_in = Lin::alloc(&mut n, h, LINK_F);
        let path_in = Lin::alloc(&mut n, h, PATH_F);
        let path_rnn = Gru {
            ih: Lin::alloc(&mut n, 3 * h, h),
            hh: Lin::alloc(&mut n, 3 * h, h),
        };
        let link_upd = Gru {
            ih: Lin::alloc(&mut n, 3 * h, h),
            hh: Lin::alloc(&mut n, 3 * h, h),
        };
        let hop1 = Lin::alloc(&mut n, h, 2 * h);
        let hop2 = Lin::alloc(&mut n, 1, h);
        let jit1 = Lin::alloc(&mut n, h, h);
        let jit2 = Lin::alloc(&mut n, 1, h);
        Layout {
            link_in,
            path_in,
            path_rnn,
            link_upd,
            hop1,
            hop2,
            jit1,
            jit2,
            n,
        }
    }

    /// PyTorch's default initialisation: Linear and GRUCell weights and biases uniform in
    /// +-1/sqrt(fan_in) (GRUCell: +-1/sqrt(hidden)).
    fn init(&self, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut p = vec![0.0f32; self.n];
        let mut fill = |l: &Lin, fan_in: usize| {
            let b = 1.0 / (fan_in as f32).sqrt();
            for v in &mut p[l.w..l.b + l.out] {
                *v = rng.gen_range(-b..b);
            }
        };
        for l in [self.link_in, self.path_in] {
            fill(&l, l.inp);
        }
        for g in [self.path_rnn, self.link_upd] {
            fill(&g.ih, HIDDEN);
            fill(&g.hh, HIDDEN);
        }
        for l in [self.hop1, self.hop2, self.jit1, self.jit2] {
            fill(&l, l.inp);
        }
        p
    }
}

/// The graph as tensors: link features, path features, each path's link indices and mask.
#[derive(Clone, Debug)]
struct Graph {
    nl: usize,
    np: usize,
    lf: Vec<f32>,
    pf: Vec<f32>,
    /// [np x MAX_PATH] link index
    idx: Vec<usize>,
    /// [np] how many links each path has
    len: Vec<usize>,
    /// per link, 1 / how many path positions cross it (at least 1)
    inv_cnt: Vec<f32>,
}

fn graph(snap: &Snapshot, order: &[i64]) -> Graph {
    let names: BTreeSet<&String> = order.iter().flat_map(|n| snap.paths[n].0.iter()).collect();
    let vocab: HashMap<&String, usize> = names.iter().enumerate().map(|(i, s)| (*s, i)).collect();
    let nl = names.len();
    let mut lf = vec![0.0f32; nl * LINK_F];
    for (ln, &i) in &vocab {
        let (kind, rest) = ln.split_once(':').unwrap_or((ln.as_str(), ""));
        if let Some(t) = LINK_TYPES.iter().position(|k| *k == kind) {
            lf[i * LINK_F + t] = 1.0;
        }
        if kind == "acc" {
            let nid: i64 = rest.parse().unwrap_or(i64::MIN);
            if nid == snap.me {
                lf[i * LINK_F + LINK_TYPES.len()] = 1.0;
            } else if let Some(c) = snap.caps.get(&nid) {
                lf[i * LINK_F + LINK_TYPES.len() + 1] = (c.log2() / 4.0) as f32;
            }
        }
    }
    let np = order.len();
    let mut idx = vec![0usize; np * MAX_PATH];
    let mut len = vec![0usize; np];
    let mut pf = vec![0.0f32; np * PATH_F];
    let mut cnt = vec![0usize; nl];
    for (r, n) in order.iter().enumerate() {
        let (links, kind) = &snap.paths[n];
        for (k, ln) in links.iter().take(MAX_PATH).enumerate() {
            idx[r * MAX_PATH + k] = vocab[ln];
            cnt[vocab[ln]] += 1;
        }
        len[r] = links.len().min(MAX_PATH);
        pf[r * PATH_F + kind] = 1.0;
        if let Some(hs) = snap.handshake.get(n) {
            pf[r * PATH_F + 3] = 1.0;
            pf[r * PATH_F + 4] = (hs.ln() / 5.0) as f32;
        }
    }
    let inv_cnt = cnt.iter().map(|c| 1.0 / (*c).max(1) as f32).collect();
    Graph {
        nl,
        np,
        lf,
        pf,
        idx,
        len,
        inv_cnt,
    }
}

/// One forward pass, with what the backward pass needs.
struct Pass {
    /// tanh(link_in(lf)), then the link states after each round: [ITERS + 1][nl x H]
    ls: Vec<Vec<f32>>,
    /// tanh(path_in(pf)): [np x H]
    h0: Vec<f32>,
    /// path states after each step of each round: [ITERS][np x MAX_PATH x H]
    ms: Vec<Vec<f32>>,
    /// the path GRU's steps: [ITERS][np x MAX_PATH] (empty past a path's end)
    psteps: Vec<Vec<GruStep>>,
    /// the link GRU per round: [ITERS][nl]
    lsteps: Vec<Vec<GruStep>>,
    /// the mean of the path states over each link per round: [ITERS][nl x H]
    aggs: Vec<Vec<f32>>,
    /// per hop: the hidden layer after ReLU and the clamped log delay: [np x MAX_PATH]
    hop_a: Vec<Vec<f32>>,
    hop_o: Vec<f32>,
    /// the jitter head: hidden after ReLU and the log jitter: [np]
    jit_a: Vec<Vec<f32>>,
    jit_o: Vec<f32>,
    /// latency and jitter per path
    d: Vec<f32>,
    j: Vec<f32>,
}

fn forward(lay: &Layout, p: &[f32], g: &Graph, pf: &[f32]) -> Pass {
    let h = HIDDEN;
    let mut l = vec![0.0f32; g.nl * h];
    for i in 0..g.nl {
        let y = &mut l[i * h..(i + 1) * h];
        lay.link_in.fwd(p, &g.lf[i * LINK_F..(i + 1) * LINK_F], y);
        y.iter_mut().for_each(|v| *v = v.tanh());
    }
    let mut hs = vec![0.0f32; g.np * h];
    for r in 0..g.np {
        let y = &mut hs[r * h..(r + 1) * h];
        lay.path_in.fwd(p, &pf[r * PATH_F..(r + 1) * PATH_F], y);
        y.iter_mut().for_each(|v| *v = v.tanh());
    }
    let h0 = hs.clone();
    let mut pass = Pass {
        ls: vec![l],
        h0,
        ms: Vec::new(),
        psteps: Vec::new(),
        lsteps: Vec::new(),
        aggs: Vec::new(),
        hop_a: Vec::new(),
        hop_o: Vec::new(),
        jit_a: Vec::new(),
        jit_o: Vec::new(),
        d: vec![0.0; g.np],
        j: vec![0.0; g.np],
    };
    for _ in 0..ITERS {
        let l = pass.ls.last().unwrap().clone();
        let mut m = vec![0.0f32; g.np * MAX_PATH * h];
        let mut steps = vec![GruStep::default(); g.np * MAX_PATH];
        for r in 0..g.np {
            let mut cur = hs[r * h..(r + 1) * h].to_vec();
            for k in 0..MAX_PATH {
                if k < g.len[r] {
                    let li = g.idx[r * MAX_PATH + k];
                    let mut nh = vec![0.0f32; h];
                    steps[r * MAX_PATH + k] =
                        lay.path_rnn.fwd(p, &l[li * h..(li + 1) * h], &cur, &mut nh);
                    cur = nh;
                }
                m[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h].copy_from_slice(&cur);
            }
            hs[r * h..(r + 1) * h].copy_from_slice(&cur);
        }
        let mut agg = vec![0.0f32; g.nl * h];
        for r in 0..g.np {
            for k in 0..g.len[r] {
                let li = g.idx[r * MAX_PATH + k];
                let src = &m[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h];
                for (a, s) in agg[li * h..(li + 1) * h].iter_mut().zip(src) {
                    *a += s;
                }
            }
        }
        for i in 0..g.nl {
            agg[i * h..(i + 1) * h]
                .iter_mut()
                .for_each(|a| *a *= g.inv_cnt[i]);
        }
        let mut nl = vec![0.0f32; g.nl * h];
        let mut lsteps = Vec::with_capacity(g.nl);
        for i in 0..g.nl {
            lsteps.push(lay.link_upd.fwd(
                p,
                &agg[i * h..(i + 1) * h],
                &l[i * h..(i + 1) * h],
                &mut nl[i * h..(i + 1) * h],
            ));
        }
        pass.ms.push(m);
        pass.psteps.push(steps);
        pass.lsteps.push(lsteps);
        pass.aggs.push(agg);
        pass.ls.push(nl);
    }
    // each hop's delay from its link's state and the path's state on reaching it (RouteNet-Fermi
    // reads delays from link and queue states); the path's latency is the sum of its hops
    let (m, l) = (pass.ms.last().unwrap(), pass.ls.last().unwrap());
    pass.hop_a = vec![Vec::new(); g.np * MAX_PATH];
    pass.hop_o = vec![0.0; g.np * MAX_PATH];
    for r in 0..g.np {
        for k in 0..g.len[r] {
            let li = g.idx[r * MAX_PATH + k];
            let mut x = m[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h].to_vec();
            x.extend_from_slice(&l[li * h..(li + 1) * h]);
            let mut a = vec![0.0f32; h];
            lay.hop1.fwd(p, &x, &mut a);
            a.iter_mut().for_each(|v| *v = v.max(0.0));
            let mut o = [0.0f32];
            lay.hop2.fwd(p, &a, &mut o);
            pass.hop_o[r * MAX_PATH + k] = o[0];
            pass.d[r] += o[0].clamp(-6.0, 8.0).exp();
            pass.hop_a[r * MAX_PATH + k] = a;
        }
        let mut a = vec![0.0f32; h];
        lay.jit1.fwd(p, &hs[r * h..(r + 1) * h], &mut a);
        a.iter_mut().for_each(|v| *v = v.max(0.0));
        let mut o = [0.0f32];
        lay.jit2.fwd(p, &a, &mut o);
        pass.j[r] = o[0].clamp(-8.0, 8.0).exp();
        pass.jit_a.push(a);
        pass.jit_o.push(o[0]);
    }
    pass
}

/// d(clamp(x, lo, hi)) / dx.
fn inside(x: f32, lo: f32, hi: f32) -> f32 {
    if (lo..=hi).contains(&x) {
        1.0
    } else {
        0.0
    }
}

/// Parameter gradients from d(loss)/d(latency) and d(loss)/d(jitter) per path.
fn backward(
    lay: &Layout,
    p: &[f32],
    g: &Graph,
    pf: &[f32],
    pass: &Pass,
    dd: &[f32],
    dj: &[f32],
) -> Vec<f32> {
    let h = HIDDEN;
    let mut gr = vec![0.0f32; lay.n];
    let last = ITERS - 1;
    // the heads
    let mut dm = vec![0.0f32; g.np * MAX_PATH * h]; // d(path states of the last round)
    let mut dl = vec![0.0f32; g.nl * h]; // d(link states after the last round)
    let mut carry = vec![0.0f32; g.np * h]; // d(path state at the end of the round)
    let (m, l) = (&pass.ms[last], &pass.ls[ITERS]);
    let hf: Vec<f32> = (0..g.np)
        .flat_map(|r| m[(r * MAX_PATH + MAX_PATH - 1) * h..(r * MAX_PATH + MAX_PATH) * h].to_vec())
        .collect();
    for r in 0..g.np {
        if dj[r] != 0.0 {
            let o = pass.jit_o[r];
            let dov = dj[r] * pass.j[r] * inside(o, -8.0, 8.0);
            let mut da = vec![0.0f32; h];
            lay.jit2
                .bwd(p, &mut gr, &pass.jit_a[r], &[dov], Some(&mut da));
            for (dai, ai) in da.iter_mut().zip(&pass.jit_a[r]) {
                if *ai <= 0.0 {
                    *dai = 0.0;
                }
            }
            lay.jit1.bwd(
                p,
                &mut gr,
                &hf[r * h..(r + 1) * h],
                &da,
                Some(&mut carry[r * h..(r + 1) * h]),
            );
        }
        if dd[r] != 0.0 {
            for k in 0..g.len[r] {
                let o = pass.hop_o[r * MAX_PATH + k];
                let dov = dd[r] * o.clamp(-6.0, 8.0).exp() * inside(o, -6.0, 8.0);
                if dov == 0.0 {
                    continue;
                }
                let a = &pass.hop_a[r * MAX_PATH + k];
                let mut da = vec![0.0f32; h];
                lay.hop2.bwd(p, &mut gr, a, &[dov], Some(&mut da));
                for (dai, ai) in da.iter_mut().zip(a) {
                    if *ai <= 0.0 {
                        *dai = 0.0;
                    }
                }
                let li = g.idx[r * MAX_PATH + k];
                let mut x = m[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h].to_vec();
                x.extend_from_slice(&l[li * h..(li + 1) * h]);
                let mut dx = vec![0.0f32; 2 * h];
                lay.hop1.bwd(p, &mut gr, &x, &da, Some(&mut dx));
                for (t, v) in dm[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h]
                    .iter_mut()
                    .zip(&dx[..h])
                {
                    *t += v;
                }
                for (t, v) in dl[li * h..(li + 1) * h].iter_mut().zip(&dx[h..]) {
                    *t += v;
                }
            }
        }
    }
    // the rounds, last first
    for it in (0..ITERS).rev() {
        let (m, l_in, agg) = (&pass.ms[it], &pass.ls[it], &pass.aggs[it]);
        // the link update: L' = GRU(agg, L)
        let mut dl_in = vec![0.0f32; g.nl * h];
        let mut dagg = vec![0.0f32; g.nl * h];
        for i in 0..g.nl {
            lay.link_upd.bwd(
                p,
                &mut gr,
                &pass.lsteps[it][i],
                &agg[i * h..(i + 1) * h],
                &l_in[i * h..(i + 1) * h],
                &dl[i * h..(i + 1) * h],
                &mut dagg[i * h..(i + 1) * h],
                &mut dl_in[i * h..(i + 1) * h],
            );
        }
        // the mean over each link's path states
        for r in 0..g.np {
            for k in 0..g.len[r] {
                let li = g.idx[r * MAX_PATH + k];
                let w = g.inv_cnt[li];
                for (t, v) in dm[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h]
                    .iter_mut()
                    .zip(&dagg[li * h..(li + 1) * h])
                {
                    *t += v * w;
                }
            }
        }
        // the path steps, last first; a step past a path's end copies the state
        let hstart: &[f32] = if it == 0 { &pass.h0 } else { &pass.ms[it - 1] };
        for r in 0..g.np {
            let mut dcur = carry[r * h..(r + 1) * h].to_vec();
            for k in (0..MAX_PATH).rev() {
                for (c, v) in dcur
                    .iter_mut()
                    .zip(&dm[(r * MAX_PATH + k) * h..(r * MAX_PATH + k + 1) * h])
                {
                    *c += v;
                }
                if k >= g.len[r] {
                    continue;
                }
                let prev: &[f32] = if k > 0 {
                    &m[(r * MAX_PATH + k - 1) * h..(r * MAX_PATH + k) * h]
                } else if it == 0 {
                    &hstart[r * h..(r + 1) * h]
                } else {
                    &hstart[(r * MAX_PATH + MAX_PATH - 1) * h..(r * MAX_PATH + MAX_PATH) * h]
                };
                let li = g.idx[r * MAX_PATH + k];
                let mut dprev = vec![0.0f32; h];
                lay.path_rnn.bwd(
                    p,
                    &mut gr,
                    &pass.psteps[it][r * MAX_PATH + k],
                    &l_in[li * h..(li + 1) * h],
                    prev,
                    &dcur,
                    &mut dl_in[li * h..(li + 1) * h],
                    &mut dprev,
                );
                dcur = dprev;
            }
            carry[r * h..(r + 1) * h].copy_from_slice(&dcur);
        }
        dl = dl_in;
        dm = vec![0.0f32; g.np * MAX_PATH * h];
    }
    // the input layers
    let l0 = &pass.ls[0];
    for i in 0..g.nl {
        let dpre: Vec<f32> = (0..h)
            .map(|c| dl[i * h + c] * (1.0 - l0[i * h + c] * l0[i * h + c]))
            .collect();
        lay.link_in
            .bwd(p, &mut gr, &g.lf[i * LINK_F..(i + 1) * LINK_F], &dpre, None);
    }
    for r in 0..g.np {
        let dpre: Vec<f32> = (0..h)
            .map(|c| carry[r * h + c] * (1.0 - pass.h0[r * h + c] * pass.h0[r * h + c]))
            .collect();
        lay.path_in
            .bwd(p, &mut gr, &pf[r * PATH_F..(r + 1) * PATH_F], &dpre, None);
    }
    gr
}

/// The parameters and Adam's state (PyTorch's Adam with L2 weight decay).
#[derive(Clone, Debug)]
struct Model {
    p: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Model {
    fn step(&mut self, mut g: Vec<f32>) {
        // clip_grad_norm_(CLIP_NORM)
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let coef = CLIP_NORM / (norm + 1e-6);
        if coef < 1.0 {
            g.iter_mut().for_each(|x| *x *= coef);
        }
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        self.t += 1;
        let bc1 = 1.0 - B1.powi(self.t);
        let bc2 = 1.0 - B2.powi(self.t);
        for i in 0..self.p.len() {
            let gi = g[i] + WEIGHT_DECAY * self.p[i];
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * gi;
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * gi * gi;
            let denom = self.v[i].sqrt() / bc2.sqrt() + EPS;
            self.p[i] -= LR / bc1 * self.m[i] / denom;
        }
    }
}

fn median_upper(mut xs: Vec<f64>) -> Option<f64> {
    xs.sort_by(f64::total_cmp);
    xs.get(xs.len() / 2).copied()
}

fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().unwrap_or(x)
}

/// This node's path model.
#[derive(Clone, Debug)]
pub struct NetTwin {
    pub mode: Mode,
    pub seed: i64,
    pub min_nodes: usize,
    model: Option<Model>,
    /// nid -> (ms, jitter ms) from the last round
    pub preds: BTreeMap<i64, (f64, f64)>,
    pub size: usize,
    pub measured: usize,
    pub rounds: u64,
    /// median relative error on held-out peers, pooled: the model's...
    pub err: Option<f64>,
    /// ...and the board constants' on the same peers
    pub const_err: Option<f64>,
    /// per round [(model, constants)]
    pool: VecDeque<Vec<(f64, f64)>>,
    pub fit_ms: f64,
    fitted_at: Option<Instant>,
    pub links: usize,
}

impl NetTwin {
    pub fn new(mode: Mode, seed: i64) -> NetTwin {
        NetTwin {
            mode,
            seed,
            min_nodes: MIN_NODES,
            model: None,
            preds: BTreeMap::new(),
            size: 0,
            measured: 0,
            rounds: 0,
            err: None,
            const_err: None,
            pool: VecDeque::new(),
            fit_ms: 0.0,
            fitted_at: None,
            links: 0,
        }
    }

    /// Whether a mesh of `size` members should train the model at all.
    pub fn wanted(&self, size: usize) -> bool {
        self.mode == Mode::On || (self.mode == Mode::Auto && size > self.min_nodes)
    }

    pub fn valid(&self) -> bool {
        match (self.err, self.const_err) {
            (Some(e), Some(c)) => self.measured >= MIN_MEASURED && e <= MAX_ERR && e <= BEAT * c,
            _ => false,
        }
    }

    pub fn active(&self) -> bool {
        self.mode != Mode::Off && self.wanted(self.size) && self.valid()
    }

    /// (ms, jitter ms) expected for a call to nid, or None while the model is not in use.
    pub fn predict(&self, nid: i64) -> Option<(f64, f64)> {
        if !self.active() {
            return None;
        }
        self.preds.get(&nid).copied()
    }

    /// What the Router reads (Router::set_twin): whether the model is in use, and its predictions
    /// for `ids`.
    pub fn twin_rows(&self, ids: impl IntoIterator<Item = i64>) -> (bool, Vec<(u64, f64, f64)>) {
        if !self.active() {
            return (false, Vec::new());
        }
        let rows = ids
            .into_iter()
            .filter_map(|n| {
                let (ms, j) = self.predict(n)?;
                Some((u64::try_from(n).ok()?, ms, j))
            })
            .collect();
        (true, rows)
    }

    /// One training round.
    pub fn fit(&mut self, snap: &Snapshot) {
        let t0 = Instant::now();
        self.size = snap.size;
        let order: Vec<i64> = snap.paths.keys().copied().collect();
        let measured: Vec<i64> = snap
            .targets
            .keys()
            .copied()
            .filter(|n| snap.paths.contains_key(n))
            .collect();
        self.measured = measured.len();
        if measured.len() < MIN_MEASURED {
            self.preds.clear();
            return;
        }
        let lay = Layout::new();
        let seed = self.seed as u64;
        let model = self.model.get_or_insert_with(|| {
            let p = lay.init(seed);
            Model {
                m: vec![0.0; p.len()],
                v: vec![0.0; p.len()],
                p,
                t: 0,
            }
        });
        // A rotating fifth of the measured peers is held out: never an input, never trained on,
        // scored.
        let held: BTreeSet<i64> = measured
            .iter()
            .skip((self.rounds % 5) as usize)
            .step_by(5)
            .copied()
            .collect();
        let train: Vec<i64> = measured
            .iter()
            .copied()
            .filter(|n| !held.contains(n))
            .collect();
        let g = graph(snap, &order);
        self.links = g.nl;
        let row: HashMap<i64, usize> = order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        // this node's own measurements are inputs too: a path's measured latency reaches the links
        // it crosses, and from them the unmeasured paths that share those links
        let mut m_ms = vec![0.0f32; g.np];
        let mut m_j = vec![0.0f32; g.np];
        for n in &measured {
            let (ms, j, _) = snap.targets[n];
            m_ms[row[n]] = (ms.ln() / 5.0) as f32;
            m_j[row[n]] = ((j + 0.05).ln() / 5.0) as f32;
        }
        let inputs = |visible: &[bool]| -> Vec<f32> {
            let mut x = g.pf.clone();
            for r in 0..g.np {
                let v = if visible[r] { 1.0 } else { 0.0 };
                x[r * PATH_F + 5] = v;
                x[r * PATH_F + 6] = m_ms[r] * v;
                x[r * PATH_F + 7] = m_j[r] * v;
            }
            x
        };
        let tr: Vec<usize> = train.iter().map(|n| row[n]).collect();
        let mut rng = StdRng::seed_from_u64(
            (self.seed as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(self.rounds),
        );
        let steps = if self.rounds == 0 {
            STEPS_FIRST
        } else {
            STEPS_WARM
        };
        for _ in 0..steps {
            // hide some training measurements and learn to predict them from the rest
            let mut hide: Vec<bool> = (0..tr.len()).map(|_| rng.gen::<f32>() < HIDE).collect();
            if !hide.iter().any(|h| *h) {
                hide[rng.gen_range(0..tr.len())] = true;
            }
            let mut visible = vec![false; g.np];
            for (i, r) in tr.iter().enumerate() {
                if !hide[i] {
                    visible[*r] = true;
                }
            }
            let pf = inputs(&visible);
            let pass = forward(&lay, &model.p, &g, &pf);
            let wsum: f64 = tr
                .iter()
                .zip(&hide)
                .filter(|(_, h)| **h)
                .map(|(r, _)| snap.targets[&order[*r]].2)
                .sum();
            let (mut dd, mut dj) = (vec![0.0f32; g.np], vec![0.0f32; g.np]);
            for (r, _) in tr.iter().zip(&hide).filter(|(_, h)| **h) {
                let (y, yj, w) = snap.targets[&order[*r]];
                let (d, j) = (pass.d[*r] as f64, pass.j[*r] as f64);
                let w = w / wsum;
                dd[*r] = (w * 2.0 * (d.ln() - y.ln()) / d) as f32;
                dj[*r] = (w * ((j + 0.05).ln() - (yj + 0.05).ln()) / (j + 0.05)) as f32;
            }
            let grads = backward(&lay, &model.p, &g, &pf, &pass, &dd, &dj);
            model.step(grads);
        }
        let mut seen = vec![false; g.np];
        for r in &tr {
            seen[*r] = true;
        }
        let d_held = forward(&lay, &model.p, &g, &inputs(&seen)).d; // scoring: held-out hidden
        for n in &held {
            seen[row[n]] = true;
        }
        let out = forward(&lay, &model.p, &g, &inputs(&seen)); // published: every measurement in
                                                               // no peer predicted below the fastest seen
        let lo = measured
            .iter()
            .map(|n| snap.targets[n].0)
            .fold(f64::INFINITY, f64::min);
        let floor = |n: i64, d: f32| -> f64 {
            (d as f64)
                .max(lo)
                .max(snap.handshake.get(&n).copied().unwrap_or(0.0))
        };
        let mut preds = BTreeMap::new();
        for (r, &n) in order.iter().enumerate() {
            let ms = floor(n, out.d[r]).min(10_000.0);
            let j = (out.j[r] as f64).min(4.0 * ms);
            preds.insert(n, (round3(ms), round3(j)));
        }
        let pooled_round: Vec<(f64, f64)> = held
            .iter()
            .map(|n| {
                let y = snap.targets[n].0;
                (
                    (floor(*n, d_held[row[n]]) - y).abs() / y,
                    (snap.consts[n] - y).abs() / y,
                )
            })
            .collect();
        self.pool.push_back(pooled_round);
        while self.pool.len() > POOL_ROUNDS {
            self.pool.pop_front();
        }
        let pooled: Vec<(f64, f64)> = self.pool.iter().flatten().copied().collect();
        self.err = median_upper(pooled.iter().map(|x| x.0).collect());
        self.const_err = median_upper(pooled.iter().map(|x| x.1).collect());
        self.preds = preds;
        self.rounds += 1;
        self.fitted_at = Some(Instant::now());
        self.fit_ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
    }

    /// For the node's report.
    pub fn stats(&self, limit: usize) -> Value {
        let r = |v: Option<f64>| v.map(round3);
        let predicted: Map<String, Value> = self
            .preds
            .iter()
            .take(limit)
            .map(|(n, p)| (n.to_string(), json!(p.0)))
            .collect();
        json!({"mode": self.mode.name(), "active": self.active(), "members": self.size,
               "measured": self.measured, "paths": self.preds.len(), "links": self.links,
               "rounds": self.rounds, "holdout_err": r(self.err), "const_err": r(self.const_err),
               "fit_ms": self.fit_ms,
               "age_s": self.fitted_at.map(|t| (t.elapsed().as_secs_f64() * 10.0).round() / 10.0),
               "predicted_ms": predicted})
    }
}

#[cfg(test)]
#[path = "nettwin_tests.rs"]
mod tests;
