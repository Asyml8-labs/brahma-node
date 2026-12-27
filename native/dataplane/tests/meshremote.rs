// SPDX-License-Identifier: AGPL-3.0-only
//! MeshRemote (the engine's experts on other nodes) against in-process brahma-expertd fronts:
//! answers equal to computing the experts locally, hosts as the router chooses, dead hosts routed
//! around, hedging, the front's own experts computed in-process, per-item records, and the
//! one-try `dispatch` the Python node's executor finishes (its items per work key, failed hosts
//! passed over for the rest of the pass).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::client::{DataPlane, Host, Trust};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::hedging::{Hedger, SharedHedger};
use brahma_dataplane::meshremote::{Grouping, MeshHost, MeshRemote, Options};
use brahma_dataplane::pool::Pool;
use brahma_dataplane::quant;
use brahma_dataplane::routing::{Facts, Router, SharedRouter};
use brahma_dataplane::server::Engine;
use brahma_dataplane::store::{open_expert, write_expert, ExpertWeights, Precision};
use brahma_engine::Remote;
use half::f16;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const H: usize = 64;
const F: usize = 32;
const KEY: &str = "meshremote-mesh-key";
const SECRET: &[u8] = b"meshremote-control-secret-32byte";
/// A port nothing listens on.
const DEAD: &str = "127.0.0.1:1";

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4
}

/// Expert `id`'s file in `dir` (its weights drawn from its id, so every copy is the same).
fn make_expert(dir: &Path, id: &str) -> PathBuf {
    let mut s = id.bytes().fold(17u64, |a, b| a * 31 + b as u64);
    let gu: Vec<f16> = (0..2 * F * H).map(|_| f16::from_f32(rnd(&mut s))).collect();
    let down: Vec<f16> = (0..H * F).map(|_| f16::from_f32(rnd(&mut s))).collect();
    let p = dir.join(format!("{id}.safetensors"));
    if !p.exists() {
        write_expert(&p, H, F, &gu, &down).unwrap();
    }
    p
}

fn weights(dir: &Path, id: &str) -> ExpertWeights {
    open_expert(id, &make_expert(dir, id), Precision::Fp32, None).unwrap()
}

/// The expert computed here, as the reference.
fn reference(dir: &Path, id: &str, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    Native
        .swiglu(&weights(dir, id), x, x.len() / H, &mut y)
        .unwrap();
    y
}

struct Slow(Duration);
impl LayerCompute for Slow {
    fn name(&self) -> &'static str {
        "slow"
    }
    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        std::thread::sleep(self.0);
        Native.swiglu(w, x, rows, out)
    }
}

async fn ctl(r: &Running, req: Value) -> Value {
    let s = tokio::net::TcpStream::connect(r.control.unwrap())
        .await
        .unwrap();
    let (rd, mut w) = s.into_split();
    let mut lines = BufReader::new(rd).lines();
    let hello: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    let challenge = hex::decode(hello["challenge"].as_str().unwrap()).unwrap();
    let mac = hex::encode(brahma_dataplane::control::answer(SECRET, &challenge));
    w.write_all(format!("{}\n", json!({"auth": mac})).as_bytes())
        .await
        .unwrap();
    lines.next_line().await.unwrap();
    w.write_all(format!("{req}\n").as_bytes()).await.unwrap();
    serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
}

/// A front hosting `experts` (written to `dir`).
async fn front(dir: &Path, experts: &[&str], compute: Arc<dyn LayerCompute>) -> Running {
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: Some(expertd::Control {
            addr: "127.0.0.1:0".parse().unwrap(),
            secret: SECRET.to_vec(),
        }),
        threads: 2,
        queue_rows: 64,
        quic: None,
        federation: None,
        compute,
        chat: None,
        generate: None,
    })
    .await
    .unwrap();
    let entries: Vec<Value> = experts
        .iter()
        .map(|id| json!({"id": id, "path": make_expert(dir, id), "precision": "fp32"}))
        .collect();
    let v = ctl(&r, json!({"op": "set", "experts": entries})).await;
    assert_eq!(v["hosted"].as_array().unwrap().len(), experts.len(), "{v}");
    r
}

fn host(id: u32, addr: &str) -> MeshHost {
    MeshHost::new(Host {
        id,
        addr: addr.to_string(),
        trust: Trust::Lan,
        quic: None,
        encoding: quant::FP32,
        hedge_ms: None,
        max_bytes: 90 << 20,
        via: None,
    })
}

fn router(routes: &[(&str, Vec<u64>)]) -> Arc<SharedRouter> {
    let r = Arc::new(SharedRouter::new(Router::new(
        100,
        0.0,
        Duration::from_secs(30),
    )));
    r.with(|r, now| {
        for (e, hs) in routes {
            r.put(e, 1, hs.clone(), now);
        }
    });
    r
}

fn mesh(
    router: Arc<SharedRouter>,
    hedger: Option<Arc<SharedHedger>>,
    local: Option<Arc<Engine>>,
    opts: Options,
    hosts: Vec<MeshHost>,
) -> Arc<MeshRemote> {
    let m = MeshRemote::new(
        Arc::new(DataPlane::new(Some(KEY)).unwrap()),
        tokio::runtime::Handle::current(),
        router,
        hedger,
        local,
        opts,
    );
    m.set_hosts(hosts);
    Arc::new(m)
}

/// `rows` rows of input, drawn from `seed`.
fn input(rows: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..rows * H).map(|_| rnd(&mut s)).collect()
}

/// Remote::run off the runtime's threads (it blocks on the runtime): -> its result and `out`.
async fn run(
    m: &Arc<MeshRemote>,
    layer: usize,
    keys: Vec<(u32, u32)>,
    x: Vec<f32>,
) -> (Result<(), String>, Vec<f32>) {
    let m = m.clone();
    tokio::task::spawn_blocking(move || {
        let mut out = vec![0f32; x.len()];
        let r = m.run(layer, &keys, &x, &mut out);
        (r, out)
    })
    .await
    .unwrap()
}

/// What each key's row should come back as.
fn want(dir: &Path, layer: usize, keys: &[(u32, u32)], x: &[f32]) -> Vec<f32> {
    keys.iter()
        .enumerate()
        .flat_map(|(i, &(e, _))| reference(dir, &format!("L{layer}.E{e}"), &x[i * H..(i + 1) * H]))
        .collect()
}

/// The mesh's answers are the reference's, bit for bit. On macOS the experts go through Accelerate,
/// which rounds a row differently with other rows in the call (`want` computes each row alone), so
/// there the answers may differ in the last bits.
fn assert_same(out: &[f32], want: &[f32]) {
    if !cfg!(target_os = "macos") {
        return assert_eq!(out, want);
    }
    assert_eq!(out.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (a, b) in out.iter().zip(want) {
        assert!((a - b).abs() <= 2e-6 * scale, "{a} vs {b}");
    }
}

#[test]
fn mesh_remote_is_an_engine_remote_for_any_thread() {
    fn ok<T: Remote + Send + Sync>() {}
    ok::<MeshRemote>();
}

#[tokio::test(flavor = "multi_thread")]
async fn answers_equal_the_experts_computed_here_and_every_item_is_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let a = front(dir.path(), &["L0.E0", "L0.E1"], Arc::new(Native)).await;
    let b = front(dir.path(), &["L0.E2", "L0.E3"], Arc::new(Native)).await;
    let r = router(&[
        ("L0.E0", vec![1]),
        ("L0.E1", vec![1]),
        ("L0.E2", vec![2]),
        ("L0.E3", vec![2]),
    ]);
    r.with(|r, _| {
        r.set_host(
            2,
            Facts {
                board: 7,
                ..Facts::default()
            },
        )
    });
    let m = mesh(
        r.clone(),
        None,
        None,
        Options::default(),
        vec![
            host(1, &a.listen.to_string()),
            host(2, &b.listen.to_string()),
        ],
    );
    // a decode step of three chats (top 2 each) and a prompt's rows of one expert
    let keys = vec![
        (0, 0),
        (2, 0),
        (1, 1),
        (3, 1),
        (0, 2),
        (3, 2),
        (2, 3),
        (2, 4),
    ];
    let x = input(keys.len(), 5);
    let (res, out) = run(&m, 0, keys.clone(), x.clone()).await;
    res.unwrap();
    assert_same(&out, &want(dir.path(), 0, &keys, &x));
    let calls = m.take_calls();
    // one record per expert (the layer's rows of an expert go as one item), on its host
    assert_eq!(calls.len(), 4, "{calls:?}");
    for c in &calls {
        let e = c["expert"].as_str().unwrap();
        let on = if e == "L0.E0" || e == "L0.E1" { 1 } else { 2 };
        assert_eq!(c["host"], on, "{c}");
        assert_eq!(c["board"], if on == 2 { 7 } else { 0 });
        assert_eq!(
            (c["layer"].as_u64(), c["enc"].as_str()),
            (Some(0), Some("FP32"))
        );
        assert!(c["ms"].as_f64().unwrap() > 0.0 && c.get("here").is_none());
        let rows = keys.iter().filter(|k| format!("L0.E{}", k.0) == e).count();
        assert_eq!(c["rows"], rows);
    }
    assert!(m.take_calls().is_empty());
    // booked where made: the router timed both hosts and has no call in flight
    r.with(|r, _| {
        for h in [1, 2] {
            assert_eq!(r.live.links[&h].samples, 1);
            assert_eq!(r.inflight(h), 0);
        }
    });
}

#[tokio::test(flavor = "multi_thread")]
async fn hosts_follow_the_router_and_privacy() {
    let dir = tempfile::tempdir().unwrap();
    let a = front(dir.path(), &["L0.E0"], Arc::new(Native)).await;
    let b = front(dir.path(), &["L0.E0"], Arc::new(Native)).await;
    let r = router(&[("L0.E0", vec![1, 2])]);
    let hosts = || {
        vec![
            host(1, &a.listen.to_string()),
            host(2, &b.listen.to_string()),
        ]
    };
    let used = |m: &MeshRemote| -> HashSet<u64> {
        m.take_calls()
            .iter()
            .map(|c| c["host"].as_u64().unwrap())
            .collect()
    };
    let x = input(1, 9);
    // verification refuses host 1: every call goes to host 2
    r.with(|r, _| r.set_trust(1, 0.0));
    let m = mesh(r.clone(), None, None, Options::default(), hosts());
    for _ in 0..8 {
        run(&m, 0, vec![(0, 0)], x.clone()).await.0.unwrap();
    }
    assert_eq!(used(&m), HashSet::from([2]));
    // both trusted by verification, about equal: the router spreads the calls over both copies
    r.with(|r, _| r.set_trust(1, 1.0));
    for _ in 0..24 {
        run(&m, 0, vec![(0, 0)], x.clone()).await.0.unwrap();
    }
    assert_eq!(used(&m), HashSet::from([1, 2]));
    // under privacy accounting only trusted hosts see the rows: host 2 is another operator's
    let mut hs = hosts();
    hs[1].trusted = false;
    let opts = Options {
        trusted_only: true,
        ..Options::default()
    };
    let m = mesh(r.clone(), None, None, opts, hs);
    for _ in 0..8 {
        run(&m, 0, vec![(0, 0)], x.clone()).await.0.unwrap();
    }
    assert_eq!(used(&m), HashSet::from([1]));
    // a host the remote was not given is never called, even with the route's only copy
    let r2 = router(&[("L0.E0", vec![2])]);
    let m = mesh(
        r2,
        None,
        None,
        Options::default(),
        vec![host(1, &a.listen.to_string())],
    );
    let (res, _) = run(&m, 0, vec![(0, 0)], x.clone()).await;
    let e = res.unwrap_err();
    assert!(e.contains("no fresh route") && e.contains("L0.E0"), "{e}");
    assert!(m.take_calls().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dead_host_is_routed_around_once_then_the_pass_fails() {
    let dir = tempfile::tempdir().unwrap();
    let b = front(dir.path(), &["L0.E0", "L0.E1"], Arc::new(Native)).await;
    // host 3 is dead and the router's clear favourite for both experts
    let r = router(&[("L0.E0", vec![3, 2]), ("L0.E1", vec![3])]);
    r.with(|r, _| {
        r.set_host(
            2,
            Facts {
                capacity: 1e-9,
                ..Facts::default()
            },
        )
    });
    let m = mesh(
        r.clone(),
        None,
        None,
        Options::default(),
        vec![host(2, &b.listen.to_string()), host(3, DEAD)],
    );
    let x = input(2, 11);
    let keys = vec![(0, 0), (0, 1)];
    let (res, out) = run(&m, 0, keys.clone(), x.clone()).await;
    res.unwrap();
    assert_same(&out, &want(dir.path(), 0, &keys, &x));
    assert_eq!(m.benched(), vec![3]);
    let calls = m.take_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["host"], 2);
    // benched, host 3 is not tried again: the next layer goes straight to host 2
    let (res, _) = run(&m, 0, keys.clone(), x.clone()).await;
    res.unwrap();
    let calls = m.take_calls();
    assert_eq!((calls.len(), &calls[0]["host"]), (1, &json!(2)));
    // a failed call times nothing: the router has no latency for host 3
    r.with(|r, _| assert!(!r.live.links.contains_key(&3)));
    // an expert whose only copy is on the dead host: tried, then no other copy, then an error
    let m = mesh(
        r.clone(),
        None,
        None,
        Options::default(),
        vec![host(2, &b.listen.to_string()), host(3, DEAD)],
    );
    let (res, _) = run(&m, 0, vec![(1, 0)], input(1, 3)).await;
    let e = res.unwrap_err();
    assert!(
        e.contains("L0.E1 on host 3: transport error") && e.contains("no other allowed copy"),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_host_is_hedged_to_another_copy() {
    let dir = tempfile::tempdir().unwrap();
    let slow = front(
        dir.path(),
        &["L0.E0"],
        Arc::new(Slow(Duration::from_millis(600))),
    )
    .await;
    let fast = front(dir.path(), &["L0.E0"], Arc::new(Native)).await;
    let r = router(&[("L0.E0", vec![1, 2])]);
    r.with(|r, _| {
        r.set_host(
            2,
            Facts {
                capacity: 1e-9,
                ..Facts::default()
            },
        )
    });
    let hg = Arc::new(SharedHedger::new(
        Hedger::new(0.1, 4, 2.0, true),
        Some(r.clone()),
    ));
    // host 1 used to answer in about 5 ms: hedge it after 10
    hg.with(|h| h.observe(1, 5.0));
    let m = mesh(
        r.clone(),
        Some(hg.clone()),
        None,
        Options::default(),
        vec![
            host(1, &slow.listen.to_string()),
            host(2, &fast.listen.to_string()),
        ],
    );
    let x = input(1, 21);
    let t0 = std::time::Instant::now();
    let (res, out) = run(&m, 0, vec![(0, 0)], x.clone()).await;
    res.unwrap();
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "{:?}",
        t0.elapsed()
    );
    assert_eq!(out, reference(dir.path(), "L0.E0", &x));
    let calls = m.take_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        (&calls[0]["host"], &calls[0]["hedged"]),
        (&json!(2), &json!(true))
    );
    hg.with(|h| {
        assert_eq!((h.batches, h.hedges, h.wins), (1, 1, 1));
        assert!(h.reply(2).is_some());
    });
    // without hedging (the Python wrapper's passes), the late host is waited for
    let m = mesh(
        r.clone(),
        Some(hg.clone()),
        None,
        Options {
            hedge: false,
            ..Options::default()
        },
        vec![
            host(1, &slow.listen.to_string()),
            host(2, &fast.listen.to_string()),
        ],
    );
    let (res, _) = run(&m, 0, vec![(0, 0)], x.clone()).await;
    res.unwrap();
    assert_eq!(m.take_calls()[0]["host"], 1);
    hg.with(|h| assert_eq!(h.hedges, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_fronts_own_experts_are_computed_here_not_dialed() {
    let dir = tempfile::tempdir().unwrap();
    let b = front(dir.path(), &["L0.E1"], Arc::new(Native)).await;
    // this process's store: L0.E0 and L0.E2 (no paired device is connected, so a device's
    // expert is computed here too)
    let here = Engine::new(Pool::new(1, 16), Arc::new(Native), None);
    for id in ["L0.E0", "L0.E2"] {
        here.hosted
            .write()
            .unwrap()
            .insert(id.into(), Arc::new(weights(dir.path(), id)));
    }
    // the router knows no route to L0.E0: dialing it would fail the pass
    let r = router(&[("L0.E1", vec![2]), ("L0.E2", vec![2])]);
    let m = mesh(
        r.clone(),
        None,
        Some(here.clone()),
        Options {
            source_board: 4,
            ..Options::default()
        },
        vec![host(2, &b.listen.to_string())],
    );
    let keys = vec![(0, 0), (1, 0), (0, 1)];
    let x = input(3, 31);
    let (res, out) = run(&m, 0, keys.clone(), x.clone()).await;
    res.unwrap();
    assert_same(&out, &want(dir.path(), 0, &keys, &x));
    let calls = m.take_calls();
    let mine: Vec<&Value> = calls.iter().filter(|c| c["here"] == true).collect();
    assert_eq!(mine.len(), 1);
    assert_eq!(
        (
            &mine[0]["expert"],
            &mine[0]["host"],
            &mine[0]["board"],
            &mine[0]["rows"]
        ),
        (&json!("L0.E0"), &json!(100), &json!(4), &json!(2))
    );
    assert_eq!(
        b.engine
            .counters
            .items
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    // only local experts: nothing is dialed, nothing booked
    let (res, _) = run(&m, 0, vec![(0, 0)], input(1, 1)).await;
    res.unwrap();
    assert_eq!(
        b.engine
            .counters
            .items
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    // a hosted expert is never dialed, though a route names another copy: with no device
    // serving, it is computed here
    let m = mesh(
        r,
        None,
        Some(here),
        Options::default(),
        vec![host(2, &b.listen.to_string())],
    );
    let x = input(1, 1);
    let (res, out) = run(&m, 0, vec![(2, 0)], x.clone()).await;
    res.unwrap();
    assert_eq!(out, want(dir.path(), 0, &[(2, 0)], &x));
    let calls = m.take_calls();
    assert_eq!(
        (
            &calls[0]["expert"],
            &calls[0]["here"],
            calls[0].get("device")
        ),
        (&json!("L0.E2"), &json!(true), None)
    );
    assert_eq!(
        b.engine
            .counters
            .items
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn one_try_dispatch_groups_items_by_work_key_and_passes_over_failed_hosts() {
    let dir = tempfile::tempdir().unwrap();
    let b = front(
        dir.path(),
        &["L0.E0", "L0.E1", "L1.E0", "L1.E1"],
        Arc::new(Native),
    )
    .await;
    let r = router(&[
        ("L0.E0", vec![2]),
        ("L0.E1", vec![3]),
        ("L1.E0", vec![2]),
        ("L1.E1", vec![3]),
    ]);
    let opts = Options {
        hedge: false,
        log_layers: true,
        record_calls: false,
        ..Options::default()
    };
    let m = mesh(
        r.clone(),
        None,
        None,
        opts.clone(),
        vec![host(2, &b.listen.to_string()), host(3, DEAD)],
    );
    // three chats share the pass: an item per (expert, chat)
    m.set_grouping(Grouping {
        per_row: true,
        owner: Some(vec![0, 0, 1, 2]),
    });
    let keys = vec![(0, 0), (0, 1), (0, 2), (1, 3), (0, 3)];
    let x = input(keys.len(), 41);
    let m2 = m.clone();
    let (k2, x2) = (keys.clone(), x.clone());
    let (answered, out) = tokio::task::spawn_blocking(move || {
        let mut out = vec![0f32; x2.len()];
        let a = m2.dispatch(0, &k2, &x2, &mut out);
        (a, out)
    })
    .await
    .unwrap();
    // the dead host's key is left for the caller, the rest answered
    assert_eq!(answered, Some(vec![true, true, true, false, true]));
    let w = want(dir.path(), 0, &keys, &x);
    for i in [0, 1, 2, 4] {
        assert_same(&out[i * H..(i + 1) * H], &w[i * H..(i + 1) * H]);
    }
    let log = m.take_log();
    assert_eq!(log.len(), 1);
    let l = &log[0];
    assert_eq!(l.keys, vec![(0, 0), (0, 1), (0, 2), (1, 2)]);
    assert_eq!(l.items[0].rows, 2); // rows 0 and 1 are chat 0's
    assert_eq!(
        l.items
            .iter()
            .map(|it| (it.host, it.rows))
            .collect::<Vec<_>>(),
        vec![(2, 2), (2, 1), (2, 1), (3, 1)]
    );
    assert_eq!(l.hosts, 2);
    assert_eq!(
        l.outcome.items[3].status,
        brahma_dataplane::client::STATUS_RPC_ERROR
    );
    assert!(l
        .outcome
        .calls
        .iter()
        .any(|c| c.host == 3 && c.error.is_some()));
    assert!(m.take_log().is_empty() && m.take_calls().is_empty());
    // the next layer routes an expert to the failed host: the whole layer is the caller's
    let m2 = m.clone();
    let got = tokio::task::spawn_blocking(move || {
        let mut out = vec![0f32; 2 * H];
        m2.dispatch(1, &[(0, 0), (1, 1)], &input(2, 1), &mut out)
    })
    .await
    .unwrap();
    assert_eq!(got, None);
    assert!(m.take_log().is_empty());
    // spot checks: a host drawn at rate 1 has every item's reply and input row kept
    let mut hs = vec![host(2, &b.listen.to_string())];
    hs[0].rate = 1.0;
    let m = mesh(router(&[("L0.E0", vec![2])]), None, None, opts, hs);
    let x = input(2, 3);
    let m2 = m.clone();
    let x2 = x.clone();
    let a = tokio::task::spawn_blocking(move || {
        let mut out = vec![0f32; 2 * H];
        m2.dispatch(0, &[(0, 0), (0, 1)], &x2, &mut out)
    })
    .await
    .unwrap();
    assert_eq!(a, Some(vec![true, true]));
    let l = m.take_log().remove(0);
    assert!(l.items[0].keep && l.draws[0].is_some());
    assert_eq!(l.xs[0].as_deref(), Some(&x[..]));
    assert!(l.outcome.items[0].reply.is_some());
}

#[test]
fn records_name_the_wire_encoding() {
    let names: HashMap<i32, &str> = [
        (quant::FP32, "FP32"),
        (quant::FP16, "FP16"),
        (quant::INT8, "INT8"),
        (quant::INT4, "INT4"),
        (quant::INT4H, "INT4H"),
        (quant::FP8, "FP8"),
    ]
    .into();
    for (e, n) in names {
        assert_eq!(brahma_dataplane::meshremote::encoding_name(e), n);
    }
}
