// SPDX-License-Identifier: AGPL-3.0-only
//! The token loop (gen.rs) on tiny random models: what a chat generates in the loop, batched with
//! others, chunked, speculating or starting from a kept prefix, is what a plain one-session loop
//! generates; and how replies end (end tokens, stop sequences, the token limit, cancel, errors).

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_engine::draft::Mtp;
use brahma_engine::folder::Folder;
use brahma_engine::sample::{self, Params, Rng, Seen};
use brahma_engine::{
    Builder, Config, Event, Finished, GenOptions, Generator, Item, KvType, Model, Remote, Request,
    RowTag, Rows, Session,
};
use brahma_kernels::{Dtype, Matrix, Store};
use serde_json::{json, Map, Value};

const VOCAB: usize = 64;
const H: usize = 32;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// attention layers with dense MLPs
    Dense,
    /// a DeltaNet layer, then an attention layer
    Hybrid,
    /// routed experts, all of them computed by a Remote
    Moe,
}

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

/// A safetensors file of FP32 tensors, then `raw` ones: name, type, shape, bytes.
fn safetensors(
    path: &Path,
    meta: Value,
    tensors: &Tensors,
    raw: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut head = Map::from_iter([("__metadata__".to_string(), meta)]);
    let mut data = Vec::new();
    let mut add = |name: &str, dt: &str, shape: &[usize], bytes: &[u8]| {
        let at = data.len();
        data.extend_from_slice(bytes);
        head.insert(
            name.into(),
            json!({"dtype": dt, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    };
    for (name, shape, v) in tensors {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    }
    for (name, dt, shape, bytes) in raw {
        add(name, dt, shape, bytes);
    }
    let h = Value::Object(head).to_string().into_bytes();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

/// Random weights by name.
struct Weights(Rng, Tensors);

impl Weights {
    fn put(&mut self, name: String, shape: &[usize], scale: f32, base: f32) {
        let mut v = rand(&mut self.0, shape.iter().product(), scale);
        v.iter_mut().for_each(|x| *x += base);
        self.1.push((name, shape.to_vec(), v));
    }

    fn mixer(&mut self, pre: &str, inj: bool) {
        self.put(format!("{pre}norm"), &[HC * H], 0.1, 1.0);
        self.put(format!("{pre}down"), &[4, HC * H], 0.3, 0.0);
        self.put(format!("{pre}up"), &[HC * H, 4], 0.3, 0.0);
        if inj {
            self.put(format!("{pre}inj"), &[HC, HC * H], 0.1, 0.0);
        }
    }

    /// What a Qwen4 layer with sparse attention (`attn`) and one without it share, and the attention.
    fn layer(&mut self, l: usize, attn: bool) {
        self.mixer(&format!("L{l}.hca_"), true);
        self.mixer(&format!("L{l}.hcm_"), true);
        self.put(format!("L{l}.router"), &[4, H], 0.5, 0.0);
        if !attn {
            return;
        }
        for (k, n, m) in [
            ("wq", 64, H),
            ("wk", 16, H),
            ("wv", 16, H),
            ("wo", H, 32),
            ("iqk", 24, H),
        ] {
            self.put(format!("L{l}.{k}"), &[n, m], 0.3, 0.0);
        }
        for k in ["q_norm", "k_norm", "iq_norm", "ik_norm"] {
            self.put(format!("L{l}.{k}"), &[8], 0.1, 1.0);
        }
    }
}

/// Copies of the residual in the tiny Qwen4.
const HC: usize = 2;

/// The folder of a two-layer Qwen4 (DeltaNet, then sparse attention; experts by a Remote) with a
/// multi-token prediction head whose experts are stored as `expert_dtype`. Each token mostly leads
/// to the next id, for the model and for the head, so the head is often right; the layers' own
/// random output makes both stray at times.
fn qwen4_folder(dir: &Path, expert_dtype: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let arch = json!({
        "layers": 2, "hidden": H, "heads": 4, "kv_heads": 2, "head_dim": 8, "vocab": VOCAB,
        "experts": 4, "top_k": 2, "rms_eps": 1e-6, "qk_norm": "head", "attn_gate": true,
        "layer_types": ["linear_attention", "full_attention"], "moe_layers": [0, 1],
        "norm_topk": true, "lin_k_heads": 2, "lin_v_heads": 2, "lin_k_dim": 8, "lin_v_dim": 8,
        "conv_kernel": 4,
        "qwen4": {"hc": HC, "hc_rank": 4, "ple_layers": [], "ple_dim": 16, "ple_kernel": 3,
                  "ngram_size": 3, "heads_per_ngram": 2, "ngram_base": 17, "seed": 1, "eos": 0,
                  "gate_act": "sigmoid", "idx_heads": 2, "idx_dim": 8, "idx_budget": 32,
                  "idx_ratio": 4},
    });
    std::fs::write(dir.join("arch.json"), arch.to_string()).unwrap();
    let ch = Config::from_json(&arch.to_string()).unwrap().lin_conv();

    let mut w = Weights(Rng::new(4), Vec::new());
    w.layer(0, false);
    for (k, shape, scale, base) in [
        ("wqkv", vec![ch, H], 0.3, 0.0),
        ("wz", vec![16, H], 0.3, 0.0),
        ("wb", vec![2, H], 0.3, 0.0),
        ("wa", vec![2, H], 0.3, 0.0),
        ("wout", vec![H, 16], 0.3, 0.0),
        ("conv", vec![ch, 4], 0.5, 0.0),
        ("A_log", vec![2], 0.5, 0.0),
        ("dt_bias", vec![2], 0.5, 0.0),
        ("lin_norm", vec![8], 0.1, 1.0),
    ] {
        w.put(format!("L0.{k}"), &shape, scale, base);
    }
    w.layer(1, true);
    w.mixer("mixer.", false);
    w.put("embed".into(), &[VOCAB, H], 1.0, 0.0);
    // the row that reads a token's embedding is the next id's
    let mut lm = w.1.last().unwrap().2.clone();
    lm.rotate_right(H);
    w.1.push(("lm_head".into(), vec![VOCAB, H], lm));
    let inv = [1.0, 0.1, 0.01, 0.001].to_vec();
    w.1.push(("inv_freq".into(), vec![4], inv));
    // the tree of a dense file: {"layers": [{key: tensor}], "mixer": {..}, "embed": ..}
    let mut root = Map::new();
    let mut layers = [Map::new(), Map::new()];
    let mut mixer = Map::new();
    for (name, ..) in &w.1 {
        let t = json!({"t": name});
        match name.split_once('.') {
            Some(("L0", k)) => layers[0].insert(k.into(), t),
            Some(("L1", k)) => layers[1].insert(k.into(), t),
            Some((_, k)) => mixer.insert(k.into(), t),
            None => root.insert(name.clone(), t),
        };
    }
    let layers = layers.map(|d| json!({"d": d}));
    root.insert("layers".into(), json!({"l": layers}));
    root.insert("mixer".into(), json!({"d": mixer}));
    let meta = json!({"format": "brahma-dense-v1", "brahma.tree": json!({"d": root}).to_string()});
    safetensors(&dir.join("dense.safetensors"), meta, &w.1, &[]);

    let mut w = Weights(Rng::new(6), Vec::new());
    w.layer(0, true);
    w.mixer("mixer.", false);
    w.put("mtp.enorm".into(), &[H], 0.1, 1.0);
    w.put("mtp.hnorm".into(), &[HC * H], 0.1, 1.0);
    let mut eye = vec![0f32; H * H];
    (0..H).for_each(|i| eye[i * H + i] = 2.0);
    w.1.push(("mtp.fe".into(), vec![H, H], eye));
    w.put("mtp.fh".into(), &[H, H], 0.1, 0.0);
    // four experts of 32 hidden units
    let mut experts = |name, n: usize| {
        let v = rand(&mut w.0, 4 * n * 32, 0.2);
        let m = Matrix::from_f32(
            Store::from_vec(v),
            4 * n,
            32,
            Dtype::parse(expert_dtype).unwrap(),
        );
        let m = m.unwrap();
        match m.ggml_bytes() {
            Some(b) => (name, "U8", vec![4, n, b.len() / (4 * n)], b.to_vec()),
            None => {
                let v = m.to_f32_rows();
                let b = v
                    .iter()
                    .flat_map(|&x| brahma_kernels::conv::f32_to_f16(x).to_le_bytes());
                (name, "F16", vec![4, n, 32], b.collect())
            }
        }
    };
    let raw = [experts("experts.gate_up", 64), experts("experts.down", H)];
    let meta = json!({"format": "brahma-mtp-v1", "expert_dtype": expert_dtype});
    safetensors(&dir.join("mtp.safetensors"), meta, &w.1, &raw);
}

fn qwen4_as(expert_dtype: &str) -> Model {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("brahma-mtp-{}-{n}", std::process::id()));
    qwen4_folder(&dir, expert_dtype);
    let m = Folder::open(&dir).unwrap().model(Dtype::F32);
    std::fs::remove_dir_all(&dir).unwrap();
    m.unwrap()
}

fn rand(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| ((rng.uniform() * 2.0 - 1.0) as f32) * scale)
        .collect()
}

fn tiny(kind: Kind) -> Model {
    tiny_with(kind, false)
}

/// `shared`: MoE layers also get a shared expert (every row, beside the routed ones).
fn tiny_with(kind: Kind, shared: bool) -> Model {
    let layers = 2;
    let (heads, kv_heads, hd, ffn) = (4, 2, 8, 48);
    let hybrid = kind == Kind::Hybrid;
    let mut arch = serde_json::json!({
        "layers": layers, "hidden": H, "heads": heads, "kv_heads": kv_heads, "head_dim": hd,
        "vocab": VOCAB, "experts": 4, "top_k": 2, "rms_eps": 1e-6,
    });
    if hybrid {
        let a = arch.as_object_mut().unwrap();
        a.insert(
            "layer_types".into(),
            serde_json::json!(["linear_attention", "full_attention"]),
        );
        for (k, v) in [
            ("lin_k_heads", 2),
            ("lin_v_heads", 2),
            ("lin_k_dim", 8),
            ("lin_v_dim", 8),
            ("conv_kernel", 4),
        ] {
            a.insert(k.into(), v.into());
        }
    }
    let cfg = Config::from_json(&arch.to_string()).unwrap();
    let mut rng = Rng::new(match kind {
        Kind::Dense => 1,
        Kind::Hybrid => 2,
        Kind::Moe => 3,
    });
    let mut b = Builder::default();
    let mut put = |b: &mut Builder, name: &str, shape: Vec<usize>, scale: f32, base: f32| {
        let n = shape.iter().product();
        let v: Vec<f32> = rand(&mut rng, n, scale)
            .into_iter()
            .map(|x| x + base)
            .collect();
        b.put(name, v, shape).unwrap();
    };
    let (qd, kvd) = (heads * hd, kv_heads * hd);
    for l in 0..layers {
        let p = |k: &str| format!("L{l}.{k}");
        put(&mut b, &p("n1"), vec![H], 0.1, 1.0);
        put(&mut b, &p("n2"), vec![H], 0.1, 1.0);
        if hybrid && l == 0 {
            let ch = cfg.lin_conv();
            let (vh, vd) = (cfg.lin_v_heads, cfg.lin_v_dim);
            put(&mut b, &p("wqkv"), vec![ch, H], 0.3, 0.0);
            put(&mut b, &p("wz"), vec![vh * vd, H], 0.3, 0.0);
            put(&mut b, &p("wb"), vec![vh, H], 0.3, 0.0);
            put(&mut b, &p("wa"), vec![vh, H], 0.3, 0.0);
            put(&mut b, &p("wout"), vec![H, vh * vd], 0.3, 0.0);
            put(&mut b, &p("conv"), vec![ch, cfg.conv_kernel], 0.5, 0.0);
            put(&mut b, &p("A_log"), vec![vh], 0.5, 0.0);
            put(&mut b, &p("dt_bias"), vec![vh], 0.5, 0.0);
            put(&mut b, &p("lin_norm"), vec![vd], 0.1, 1.0);
        } else {
            put(&mut b, &p("wq"), vec![qd, H], 0.3, 0.0);
            put(&mut b, &p("wk"), vec![kvd, H], 0.3, 0.0);
            put(&mut b, &p("wv"), vec![kvd, H], 0.3, 0.0);
            put(&mut b, &p("wo"), vec![H, qd], 0.3, 0.0);
        }
        if kind == Kind::Moe {
            put(&mut b, &p("router"), vec![4, H], 0.5, 0.0);
            if shared {
                put(&mut b, &p("shared.up"), vec![ffn, H], 0.3, 0.0);
                put(&mut b, &p("shared.gate"), vec![ffn, H], 0.3, 0.0);
                put(&mut b, &p("shared.down"), vec![H, ffn], 0.3, 0.0);
            }
        } else {
            put(&mut b, &p("mlp.up"), vec![ffn, H], 0.3, 0.0);
            put(&mut b, &p("mlp.gate"), vec![ffn, H], 0.3, 0.0);
            put(&mut b, &p("mlp.down"), vec![H, ffn], 0.3, 0.0);
        }
    }
    put(&mut b, "embed", vec![VOCAB, H], 1.0, 0.0);
    put(&mut b, "norm", vec![H], 0.1, 1.0);
    let inv: Vec<f32> = (0..hd / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / hd as f32))
        .collect();
    b.put("inv_freq", inv, vec![hd / 2]).unwrap();
    b.build(cfg, Dtype::F32, 0.0).unwrap()
}

/// Routed experts computed here: each row on its own (tanh, scaled per expert), so a row's result
/// never depends on the rows beside it. `fail` makes every call fail; `panic` panics; `big`
/// fails calls with more rows than that (a batch), never one chat's.
#[derive(Default)]
struct Experts {
    fail: AtomicBool,
    panic: AtomicBool,
    big: AtomicUsize,
    calls: AtomicUsize,
    /// with `log`: every call's pass, each of its keys' row tags, and the layer
    log: AtomicBool,
    tagged: Mutex<Vec<(u64, usize, Vec<RowTag>)>>,
}

impl Remote for Experts {
    fn run(
        &self,
        _layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.panic.load(Ordering::SeqCst) {
            panic!("expert host exploded");
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err("expert host unreachable".into());
        }
        let big = self.big.load(Ordering::SeqCst);
        if big > 0 && keys.len() > big {
            return Err(format!("{} rows is too many", keys.len()));
        }
        for (i, &(e, _)) in keys.iter().enumerate() {
            let s = 0.5 + 0.25 * e as f32;
            for j in 0..H {
                out[i * H + j] = (x[i * H + j] * s).tanh();
            }
        }
        Ok(())
    }

    fn run_tagged(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        rows: &Rows<'_>,
    ) -> Result<(), String> {
        if self.log.load(Ordering::SeqCst) {
            let tags = keys.iter().map(|k| rows.tags[k.1 as usize]).collect();
            self.tagged.lock().unwrap().push((rows.pass, layer, tags));
        }
        self.run(layer, keys, x, out)
    }
}

fn greedy() -> Params {
    Params::greedy()
}

fn sampled(t: f32) -> Params {
    Params {
        temperature: t,
        top_p: 0.95,
        top_k: 0,
        repetition_penalty: 1.1,
    }
}

fn req(prompt: Vec<u32>, params: Params, seed: u64, max_new: usize) -> Request {
    Request {
        prompt,
        params,
        seed,
        max_new,
        eos: vec![],
        stop_ids: vec![],
        cache_scope: None,
        cancel: Arc::new(AtomicBool::new(false)),
        tag: 0,
        constraint: None,
        probe: false,
        lens: 0,
        edit: None,
        images: vec![],
    }
}

fn opts() -> GenOptions {
    GenOptions {
        threads: 1,
        kv: KvType::F32,
        max_sessions: 8,
        prompt_chunk_ms: 6000.0,
        prefix_cache_bytes: 0,
        speculate: 0,
        mtp: Mtp::Off,
    }
}

fn gen(model: &Arc<Model>, remote: Option<Arc<Experts>>, o: GenOptions) -> Generator {
    Generator::new(
        model.clone(),
        remote.map(|r| r as Arc<dyn Remote + Send + Sync>),
        o,
    )
}

/// Every event of a reply, and its Done.
fn collect(rx: Receiver<Event>) -> (Vec<Event>, Finished) {
    let mut evs = Vec::new();
    loop {
        match rx.recv_timeout(Duration::from_secs(120)).expect("an event") {
            Event::Done(f) => {
                // nothing after Done
                assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
                return (evs, f);
            }
            e => evs.push(e),
        }
    }
}

/// The events are one Prefill, then the reply's tokens in order.
fn check_events(evs: &[Event], f: &Finished) {
    let toks: Vec<u32> = evs
        .iter()
        .filter_map(|e| match e {
            Event::Token { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(toks, f.token_ids, "Token events are the reply's tokens");
    assert_eq!(f.new_tokens, f.token_ids.len());
    let steps: Vec<usize> = evs
        .iter()
        .filter_map(|e| match e {
            Event::Token { step, .. } => Some(*step),
            _ => None,
        })
        .collect();
    assert_eq!(steps, (0..toks.len()).collect::<Vec<_>>());
    if !toks.is_empty() {
        assert!(matches!(evs[0], Event::Prefill { .. }));
        assert_eq!(
            evs.iter()
                .filter(|e| matches!(e, Event::Prefill { .. }))
                .count(),
            1
        );
    }
}

fn run(g: &Generator, r: Request) -> Finished {
    let (evs, f) = collect(g.submit(r));
    check_events(&evs, &f);
    f
}

/// The plain loop: one session, the whole prompt in one pass, one token per pass.
fn reference(
    model: &Model,
    remote: Option<&Experts>,
    prompt: &[u32],
    p: Params,
    seed: u64,
    max_new: usize,
    eos: &[u32],
) -> Vec<u32> {
    let mut s = Session::for_model(&model.cfg, KvType::F32);
    let mut rng = Rng::new(seed);
    let mut seen = p.penalizes().then(|| Seen::new(VOCAB, prompt));
    let step = |s: &mut Session, ids: &[u32]| {
        let mut items = [Item {
            sess: s,
            ids,
            images: &[],
        }];
        model
            .forward(
                &mut items,
                false,
                remote.map(|r| r as &dyn Remote),
                1,
                true,
                false,
                None,
            )
            .unwrap()
            .logits
    };
    let mut logits = step(&mut s, prompt);
    let mut out = Vec::new();
    while out.len() < max_new {
        let t = sample::sample(&logits, &p, seen.as_ref(), &mut rng);
        if let Some(x) = seen.as_mut() {
            x.add(t);
        }
        if eos.contains(&t) {
            break;
        }
        out.push(t);
        if out.len() >= max_new {
            break;
        }
        logits = step(&mut s, &[t]);
    }
    out
}

/// A chat that decodes until cancelled, started and past its first token: other requests arrive
/// while it runs.
#[test]
fn prompts_waiting_together_share_a_pass_and_answer_as_alone() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let reqs: Vec<Request> = (0..6)
            .map(|i| {
                let p = if i % 2 == 0 { greedy() } else { sampled(1.0) };
                req(prompt(300 + i as u64, 150 + 11 * i), p, i as u64, 6)
            })
            .collect();
        let alone: Vec<Vec<u32>> = reqs
            .iter()
            .map(|r| {
                reference(
                    &m,
                    ex.as_deref(),
                    &r.prompt,
                    r.params,
                    r.seed,
                    r.max_new,
                    &[],
                )
            })
            .collect();
        let g = gen(&m, ex.clone(), opts());
        // the first prompt may start alone; the rest wait for its pass and then read together
        let rxs: Vec<_> = reqs.iter().map(|r| g.submit(r.clone())).collect();
        for (rx, want) in rxs.into_iter().zip(&alone) {
            let (evs, f) = collect(rx);
            check_events(&evs, &f);
            assert_eq!(&f.token_ids, want);
        }
        let st = g.stats();
        assert!(st["shared_prompts"].as_u64().unwrap() > 0, "{st}");
        assert!(st["max_prompts"].as_u64().unwrap() >= 2, "{st}");
    }
}

fn anchor(g: &Generator) -> (Receiver<Event>, Arc<AtomicBool>) {
    let r = req(prompt(999, 12), greedy(), 0, usize::MAX);
    let stop = r.cancel.clone();
    let rx = g.submit(r);
    while !matches!(
        rx.recv_timeout(Duration::from_secs(60)).unwrap(),
        Event::Token { .. }
    ) {}
    (rx, stop)
}

fn end_anchor(a: (Receiver<Event>, Arc<AtomicBool>)) {
    a.1.store(true, Ordering::SeqCst);
    assert_eq!(collect(a.0).1.reason, "cancel");
}

fn prompt(seed: u64, n: usize) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n)
        .map(|_| (r.next_u64() % VOCAB as u64) as u32)
        .collect()
}

/// A prompt that repeats itself, so prompt lookup has something to guess from.
fn repetitive(n: usize) -> Vec<u32> {
    let base = [5u32, 9, 13, 2, 40, 7, 33, 21];
    (0..n).map(|i| base[i % base.len()]).collect()
}

fn model(kind: Kind) -> (Arc<Model>, Option<Arc<Experts>>) {
    let m = Arc::new(tiny(kind));
    let r = (kind == Kind::Moe).then(|| Arc::new(Experts::default()));
    (m, r)
}

const KINDS: [Kind; 3] = [Kind::Dense, Kind::Hybrid, Kind::Moe];

#[test]
fn greedy_and_seeded_replies_are_the_plain_loops() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let g = gen(&m, ex.clone(), opts());
        for (p, seed) in [(greedy(), 0), (sampled(0.9), 7), (sampled(1.3), 8)] {
            let pr = prompt(seed + 11, 37);
            let want = reference(&m, ex.as_deref(), &pr, p, seed, 30, &[]);
            let f = run(&g, req(pr.clone(), p, seed, 30));
            assert_eq!(f.token_ids, want);
            assert_eq!(f.reason, "length");
            assert_eq!(f.prompt_tokens, 37);
            assert_eq!(f.prompt_ids, pr);
            assert_eq!(f.token_latency_s.len(), 29);
            assert!(f.ttft_s > 0.0 && f.elapsed_s >= f.ttft_s);
        }
    }
}

#[test]
fn seeds_reproduce_and_differ() {
    let (m, ex) = model(Kind::Dense);
    let g = gen(&m, ex, opts());
    let pr = prompt(3, 20);
    let a = run(&g, req(pr.clone(), sampled(1.5), 42, 40)).token_ids;
    let b = run(&g, req(pr.clone(), sampled(1.5), 42, 40)).token_ids;
    let c = run(&g, req(pr, sampled(1.5), 43, 40)).token_ids;
    assert_eq!(a, b);
    assert_ne!(a, c);
}

/// N chats at once, prompts chunked while others decode, each reply what it is alone.
#[test]
fn concurrent_chats_answer_as_they_do_alone() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let reqs: Vec<Request> = (0..5)
            .map(|i| {
                let p = if i % 2 == 0 { greedy() } else { sampled(1.0) };
                // one long prompt that takes several chunks
                let n = if i == 2 { 300 } else { 20 + 9 * i };
                req(prompt(100 + i as u64, n), p, i as u64, 18 + 3 * i)
            })
            .collect();
        let alone: Vec<Vec<u32>> = reqs
            .iter()
            .map(|r| {
                reference(
                    &m,
                    ex.as_deref(),
                    &r.prompt,
                    r.params,
                    r.seed,
                    r.max_new,
                    &[],
                )
            })
            .collect();
        // a short chunk time: once a pass is timed, prompts split while others decode
        let g = gen(
            &m,
            ex.clone(),
            GenOptions {
                prompt_chunk_ms: 0.5,
                ..opts()
            },
        );
        run(&g, req(prompt(1, 40), greedy(), 0, 2)); // times a pass
        let a = anchor(&g);
        let rxs: Vec<_> = reqs.iter().map(|r| g.submit(r.clone())).collect();
        for (rx, want) in rxs.into_iter().zip(&alone) {
            let (evs, f) = collect(rx);
            check_events(&evs, &f);
            assert_eq!(&f.token_ids, want);
        }
        end_anchor(a);
        let st = g.stats();
        assert!(st["batched_steps"].as_u64().unwrap() > 0, "{st}");
        assert!(st["split"].as_u64().unwrap() > 0, "{st}");
        assert!(st["rides"].as_u64().unwrap() > 0, "{st}");
        assert!(st["max_rows"].as_u64().unwrap() >= 5, "{st}");
        assert_eq!(st["requests"], 7);
        assert_eq!(g.load(), Default::default());
    }
}

#[test]
fn speculation_gives_the_plain_text() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let plain = gen(&m, ex.clone(), opts());
        let spec = gen(
            &m,
            ex.clone(),
            GenOptions {
                speculate: 6,
                ..opts()
            },
        );
        let mut drafted = 0;
        let mut accepted = 0;
        for (p, seed) in [(greedy(), 0), (sampled(0.7), 5), (sampled(1.2), 9)] {
            let pr = repetitive(48);
            let a = run(&plain, req(pr.clone(), p, seed, 40));
            let b = run(&spec, req(pr.clone(), p, seed, 40));
            assert_eq!(a.token_ids, b.token_ids);
            assert_eq!(a.reason, b.reason);
            assert_eq!(b.token_latency_s.len(), b.new_tokens - 1);
            assert_eq!(
                a.token_ids,
                reference(&m, ex.as_deref(), &pr, p, seed, 40, &[])
            );
            drafted += b.spec["drafted"].as_u64().unwrap();
            accepted += b.spec["accepted"].as_u64().unwrap();
            assert_eq!(a.spec["drafted"], 0);
        }
        let st = spec.stats();
        assert!(drafted > 0, "{st}");
        assert!(accepted > 0, "{st}");
        assert_eq!(st["spec"]["drafted"].as_u64().unwrap(), drafted);
        // fewer passes than tokens
        assert!(st["steps"].as_u64().unwrap() < plain.stats()["steps"].as_u64().unwrap());
    }
}

#[test]
fn speculation_waits_while_other_chats_run() {
    let (m, ex) = model(Kind::Dense);
    let g = gen(
        &m,
        ex,
        GenOptions {
            speculate: 4,
            ..opts()
        },
    );
    let a = anchor(&g);
    let rxs: Vec<_> = (0..3)
        .map(|i| g.submit(req(repetitive(40 + i), greedy(), 0, 20)))
        .collect();
    for rx in rxs {
        assert_eq!(collect(rx).1.spec["drafted"], 0);
    }
    end_anchor(a);
    let st = g.stats();
    assert!(st["spec"]["plain_steps"].as_u64().unwrap() > 0, "{st}");
}

#[test]
fn an_end_token_ends_the_reply_unsent() {
    let (m, ex) = model(Kind::Dense);
    let g = gen(&m, ex.clone(), opts());
    let pr = prompt(5, 30);
    let full = reference(&m, None, &pr, greedy(), 0, 30, &[]);
    let end = full[6];
    let cut = full.iter().position(|&t| t == end).unwrap();
    let mut r = req(pr.clone(), greedy(), 0, 30);
    r.eos = vec![63, end];
    let f = run(&g, r);
    assert_eq!(f.reason, "eos");
    assert_eq!(f.token_ids, full[..cut]);
    // with speculation too
    let s = gen(
        &m,
        ex,
        GenOptions {
            speculate: 6,
            ..opts()
        },
    );
    let mut r = req(pr, greedy(), 0, 30);
    r.eos = vec![end];
    assert_eq!(run(&s, r).token_ids, full[..cut]);
}

#[test]
fn stop_sequences_end_the_reply_without_their_tokens() {
    let (m, ex) = model(Kind::Dense);
    let pr = repetitive(33);
    let full = reference(&m, None, &pr, greedy(), 0, 40, &[]);
    for speculate in [0, 6] {
        let g = gen(
            &m,
            ex.clone(),
            GenOptions {
                speculate,
                ..opts()
            },
        );
        // the first place a 3-token sequence occurs
        let stop = full[8..11].to_vec();
        let at = full.windows(3).position(|w| w == stop.as_slice()).unwrap();
        let mut r = req(pr.clone(), greedy(), 0, 40);
        r.stop_ids = vec![vec![99, 98], stop.clone()];
        let (evs, f) = collect(g.submit(r));
        check_events(&evs, &f);
        assert_eq!(f.reason, "stop");
        assert_eq!(f.token_ids, full[..at]);

        // a sequence that starts like the reply but never finishes: its first tokens are held
        // back until that is decided, then sent; the reply is whole
        let fake = vec![full[3], full[4], 63];
        assert!(!full.windows(3).any(|w| w == fake.as_slice()));
        let mut r = req(pr.clone(), greedy(), 0, 40);
        r.stop_ids = vec![fake];
        let rx = g.submit(r);
        let (evs, f) = collect(rx);
        check_events(&evs, &f);
        assert_eq!(f.reason, "length");
        assert_eq!(f.token_ids, full);

        // a stop at the limit's edge: the last tokens wait, and go out at the end
        let tail = vec![full[38], full[39], 63];
        let mut r = req(pr.clone(), greedy(), 0, 40);
        r.stop_ids = vec![tail];
        assert_eq!(run(&g, r).token_ids, full);
    }
}

#[test]
fn held_tokens_wait_for_the_decision() {
    // events arrive as the loop decides them: a token that may begin a stop sequence comes only
    // after the next token shows it does not
    let (m, _) = model(Kind::Dense);
    let pr = prompt(9, 25);
    let full = reference(&m, None, &pr, greedy(), 0, 12, &[]);
    let g = gen(&m, None, opts());
    let mut r = req(pr, greedy(), 0, 12);
    let mut stop = full[..2].to_vec();
    stop.push(63);
    r.stop_ids = vec![stop];
    let rx = g.submit(r);
    let (evs, f) = collect(rx);
    check_events(&evs, &f);
    let ms: Vec<f64> = evs
        .iter()
        .filter_map(|e| match e {
            Event::Token { ms, .. } => Some(*ms),
            _ => None,
        })
        .collect();
    assert_eq!(f.token_ids, full);
    assert!(ms.iter().all(|&x| x > 0.0));
}

#[test]
fn the_token_limit_ends_the_reply() {
    let (m, ex) = model(Kind::Moe);
    let g = gen(&m, ex, opts());
    for n in [0, 1, 5] {
        let (evs, f) = collect(g.submit(req(prompt(2, 16), greedy(), 0, n)));
        assert_eq!(f.reason, "length");
        assert_eq!(f.new_tokens, n);
        assert!(matches!(
            evs[0],
            Event::Prefill {
                tokens: 16,
                cached: 0
            }
        ));
        assert_eq!(evs.len(), n + 1);
    }
}

#[test]
fn cancel_ends_a_reply_and_leaves_the_others() {
    let (m, ex) = model(Kind::Dense);
    let g = gen(&m, ex, opts());
    // cancelled before it starts
    let r = req(prompt(1, 10), greedy(), 0, 10);
    r.cancel.store(true, Ordering::SeqCst);
    let (_, f) = collect(g.submit(r));
    assert_eq!(f.reason, "cancel");
    // cancelled while decoding beside another chat
    let other = req(prompt(2, 12), sampled(1.0), 3, 60);
    let want = reference(&m, None, &other.prompt, other.params, 3, 60, &[]);
    let r = req(prompt(1, 10), greedy(), 0, 100_000);
    let flag = r.cancel.clone();
    let rx = g.submit(r);
    let orx = g.submit(other);
    let mut n = 0;
    let f = loop {
        match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
            Event::Token { .. } => {
                n += 1;
                if n == 3 {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            Event::Done(f) => break f,
            _ => {}
        }
    };
    assert_eq!(f.reason, "cancel");
    assert!(f.new_tokens < 100_000 && f.new_tokens >= 3);
    assert_eq!(collect(orx).1.token_ids, want);
    // a receiver dropped: the chat ends
    let rx = g.submit(req(prompt(4, 10), greedy(), 0, 100_000));
    drop(rx);
    let f = run(&g, req(prompt(5, 10), greedy(), 0, 3));
    assert_eq!(f.reason, "length");
    for _ in 0..100 {
        if g.load() == Default::default() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(g.load(), Default::default());
}

#[test]
fn requests_past_max_sessions_queue() {
    let (m, ex) = model(Kind::Dense);
    let g = gen(
        &m,
        ex,
        GenOptions {
            max_sessions: 2,
            ..opts()
        },
    );
    let a = anchor(&g);
    let b = anchor(&g);
    let reqs: Vec<Request> = (0..5)
        .map(|i| req(prompt(30 + i, 15), greedy(), 0, 25))
        .collect();
    let rxs: Vec<_> = reqs.iter().map(|r| g.submit(r.clone())).collect();
    let l = g.load();
    assert_eq!((l.active, l.queued), (2, 5), "{l:?}");
    // a queued request cancelled while it waits ends there
    let c = req(prompt(1, 5), greedy(), 0, 5);
    c.cancel.store(true, Ordering::SeqCst);
    let (evs, f) = collect(g.submit(c));
    assert!(evs.is_empty());
    assert_eq!(f.reason, "cancel");
    end_anchor(a);
    end_anchor(b);
    for (rx, r) in rxs.into_iter().zip(&reqs) {
        let l = g.load();
        assert!(l.active <= 2, "{l:?}");
        let (_, f) = collect(rx);
        assert_eq!(
            f.token_ids,
            reference(&m, None, &r.prompt, greedy(), 0, 25, &[])
        );
    }
    let st = g.stats();
    assert_eq!(st["requests"], 7);
    assert_eq!(st["finished"]["length"], 5);
}

#[test]
fn a_kept_prefix_gives_the_same_reply() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let cached = gen(
            &m,
            ex.clone(),
            GenOptions {
                prefix_cache_bytes: 64 << 20,
                ..opts()
            },
        );
        let fresh = gen(&m, ex.clone(), opts());
        let a = req(prompt(77, 50), greedy(), 0, 12);
        let mut a1 = a.clone();
        a1.cache_scope = Some("alice".into());
        let fa = run(&cached, a1);
        assert_eq!(fa.cached_tokens, 0);
        // the follow-up turn: the earlier conversation, then more
        let mut p2 = a.prompt.clone();
        p2.extend(&fa.token_ids);
        p2.extend(prompt(78, 9));
        for (scope, p) in [("alice", greedy()), ("alice", sampled(0.8))] {
            let mut b = req(p2.clone(), p, 4, 15);
            b.cache_scope = Some(scope.into());
            let (evs, fb) = collect(cached.submit(b.clone()));
            check_events(&evs, &fb);
            // the whole earlier conversation but its last token, which was never run
            let held = 50 + fa.token_ids.len() - 1;
            if kind == Kind::Hybrid {
                // a recurrent state serves its own length only: the first reply's session
                // covers the first prompt and reply exactly
                assert_eq!(fb.cached_tokens, held, "{kind:?}");
            } else {
                assert!(fb.cached_tokens >= held, "{}", fb.cached_tokens);
            }
            assert!(matches!(evs[0], Event::Prefill { cached, .. } if cached == fb.cached_tokens));
            let fr = run(&fresh, req(p2.clone(), p, 4, 15));
            assert_eq!(fb.token_ids, fr.token_ids);
            assert_eq!(fr.cached_tokens, 0);
        }
        // another account never starts from alice's
        let mut c = req(p2.clone(), greedy(), 0, 5);
        c.cache_scope = Some("bob".into());
        assert_eq!(run(&cached, c).cached_tokens, 0);
        // no scope: nothing reused
        assert_eq!(run(&cached, req(p2, greedy(), 0, 5)).cached_tokens, 0);
        let st = cached.stats();
        assert!(st["prefix"]["hits"].as_u64().unwrap() >= 2, "{st}");
        assert!(st["prefix"]["misses"].as_u64().unwrap() >= 2, "{st}");
        assert!(st["prefix"]["bytes"].as_u64().unwrap() > 0, "{st}");
    }
}

#[test]
fn a_shared_prefix_is_reused_at_any_length() {
    // instructions shared by two questions: the attention model reuses the common part
    let (m, _) = model(Kind::Dense);
    let g = gen(
        &m,
        None,
        GenOptions {
            prefix_cache_bytes: 64 << 20,
            ..opts()
        },
    );
    let sys = prompt(5, 40);
    let mut q1 = sys.clone();
    q1.extend(prompt(6, 8));
    let mut q2 = sys.clone();
    q2.extend(prompt(7, 8));
    let mut r = req(q1, greedy(), 0, 4);
    r.cache_scope = Some("s".into());
    run(&g, r);
    let mut r = req(q2.clone(), greedy(), 0, 10);
    r.cache_scope = Some("s".into());
    let f = run(&g, r);
    assert!(f.cached_tokens >= 40);
    assert_eq!(f.token_ids, reference(&m, None, &q2, greedy(), 0, 10, &[]));
}

#[test]
fn a_chat_larger_than_the_budget_is_read_once_and_an_empty_budget_keeps_nothing() {
    let (m, _) = model(Kind::Dense);
    for (bytes, cached, entries) in [(1000, 59, 1), (0, 0, 0)] {
        let g = gen(
            &m,
            None,
            GenOptions {
                prefix_cache_bytes: bytes,
                ..opts()
            },
        );
        let ask = || {
            let mut r = req(prompt(5, 60), greedy(), 0, 4);
            r.cache_scope = Some("s".into());
            run(&g, r)
        };
        assert_eq!(ask().cached_tokens, 0);
        let again = ask();
        assert_eq!(again.cached_tokens, cached);
        assert_eq!(
            again.token_ids,
            reference(&m, None, &prompt(5, 60), greedy(), 0, 4, &[])
        );
        assert_eq!(g.stats()["prefix"]["entries"], entries);
    }
}

#[test]
fn errors_end_their_chat_and_the_loop_goes_on() {
    let (m, ex) = model(Kind::Moe);
    let ex = ex.unwrap();
    let g = gen(&m, Some(ex.clone()), opts());
    ex.fail.store(true, Ordering::SeqCst);
    let (_, f) = collect(g.submit(req(prompt(1, 10), greedy(), 0, 5)));
    assert_eq!(f.reason, "error");
    assert!(f.error.unwrap().contains("expert host unreachable"));
    ex.fail.store(false, Ordering::SeqCst);
    let pr = prompt(1, 10);
    let want = reference(&m, Some(&ex), &pr, greedy(), 0, 5, &[]);
    assert_eq!(run(&g, req(pr.clone(), greedy(), 0, 5)).token_ids, want);

    // a batch that fails runs each chat alone: what each gets is what it gets in the batch
    let reqs: Vec<Request> = (0..4)
        .map(|i| req(prompt(50 + i, 12), sampled(1.0), i, 20))
        .collect();
    let alone: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| reference(&m, Some(&ex), &r.prompt, r.params, r.seed, 20, &[]))
        .collect();
    // a prompt alone (12 rows, 2 experts each) passes, a prompt riding with decode rows fails
    ex.big.store(25, Ordering::SeqCst);
    // a chat decoding while the others arrive, so their prompts ride with its rows
    let a = anchor(&g);
    let rxs: Vec<_> = reqs.iter().map(|r| g.submit(r.clone())).collect();
    for (rx, want) in rxs.into_iter().zip(&alone) {
        let (_, f) = collect(rx);
        assert_eq!(f.reason, "length", "{:?}", f.error);
        assert_eq!(&f.token_ids, want);
    }
    end_anchor(a);
    ex.big.store(0, Ordering::SeqCst);
    let st = g.stats();
    assert!(st["pass_errors"].as_u64().unwrap() > 0, "{st}");
    assert_eq!(st["errors"], 1);
    // an invalid prompt
    let (_, f) = collect(g.submit(req(vec![], greedy(), 0, 5)));
    assert_eq!(f.reason, "error");
    let (_, f) = collect(g.submit(req(vec![1, 9999], greedy(), 0, 5)));
    assert_eq!(f.reason, "error");
    assert!(f.error.unwrap().contains("vocabulary"));
}

#[test]
fn a_panic_ends_the_chats_in_flight_not_the_loop() {
    let (m, ex) = model(Kind::Moe);
    let ex = ex.unwrap();
    let g = gen(&m, Some(ex.clone()), opts());
    ex.panic.store(true, Ordering::SeqCst);
    let a = g.submit(req(prompt(1, 10), greedy(), 0, 5));
    let b = g.submit(req(prompt(2, 10), greedy(), 0, 5));
    for rx in [a, b] {
        let (_, f) = collect(rx);
        assert_eq!(f.reason, "error");
        assert!(f.error.unwrap().contains("expert host exploded"));
    }
    ex.panic.store(false, Ordering::SeqCst);
    assert_eq!(run(&g, req(prompt(1, 10), greedy(), 0, 5)).reason, "length");
    assert_eq!(g.stats()["panics"].as_u64().unwrap(), 1);
}

#[test]
fn shutdown_ends_every_chat() {
    let (m, _) = model(Kind::Dense);
    let g = gen(
        &m,
        None,
        GenOptions {
            max_sessions: 1,
            ..opts()
        },
    );
    let a = g.submit(req(prompt(1, 10), greedy(), 0, 1_000_000));
    let b = g.submit(req(prompt(2, 10), greedy(), 0, 5));
    // a is decoding
    loop {
        if let Event::Token { .. } = a.recv_timeout(Duration::from_secs(60)).unwrap() {
            break;
        }
    }
    drop(g);
    let fa = collect(a).1;
    assert_eq!(fa.reason, "cancel");
    assert_eq!(collect(b).1.reason, "cancel");
}

#[test]
fn a_shut_down_generator_refuses_new_work() {
    let (m, _) = model(Kind::Dense);
    let g = gen(&m, None, opts());
    g.shutdown();
    let (_, f) = collect(g.submit(req(prompt(1, 10), greedy(), 0, 5)));
    assert_eq!(f.reason, "error");
}

#[test]
fn the_generator_is_shared_across_threads() {
    let (m, _) = model(Kind::Dense);
    let g = Arc::new(gen(&m, None, opts()));
    let hs: Vec<_> = (0..4)
        .map(|i| {
            let g = g.clone();
            let m = m.clone();
            std::thread::spawn(move || {
                let pr = prompt(200 + i, 14);
                let f = run(&g, req(pr.clone(), sampled(0.9), i, 16));
                assert_eq!(
                    f.token_ids,
                    reference(&m, None, &pr, sampled(0.9), i, 16, &[])
                );
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
}

/// The remote sees whose rows each pass carries: every key's row tagged with its chat, prompt
/// chunks as prompt rows and steps as decode rows, each pass numbered (all its layers alike).
#[test]
fn the_remote_sees_each_rows_chat_and_kind() {
    let (m, ex) = model(Kind::Moe);
    let ex = ex.unwrap();
    let g = gen(
        &m,
        Some(ex.clone()),
        GenOptions {
            prompt_chunk_ms: 0.5,
            speculate: 0,
            ..opts()
        },
    );
    run(&g, req(prompt(1, 40), greedy(), 0, 2)); // times a pass: prompts split from now on
    ex.log.store(true, Ordering::SeqCst);
    let mut a = req(prompt(5, 30), greedy(), 0, 12);
    a.tag = 7;
    let mut b = req(prompt(6, 200), greedy(), 0, 6);
    b.tag = 9;
    let ra = g.submit(a.clone());
    let rb = g.submit(b.clone());
    let fa = collect(ra).1;
    let fb = collect(rb).1;
    assert_eq!(
        fa.token_ids,
        reference(&m, Some(&ex), &a.prompt, a.params, 0, 12, &[])
    );
    assert_eq!(
        fb.token_ids,
        reference(&m, Some(&ex), &b.prompt, b.params, 0, 6, &[])
    );
    let log = ex.tagged.lock().unwrap().clone();
    assert!(!log.is_empty());
    let mut prompt_rows = [0usize; 2];
    let mut decode_rows = [0usize; 2];
    let mut mixed = false;
    let mut last_pass = 0;
    for (pass, _, tags) in &log {
        assert!(*pass >= last_pass, "passes are numbered in order");
        last_pass = *pass;
        let chats: std::collections::HashSet<u64> = tags.iter().map(|t| t.chat).collect();
        assert!(chats.is_subset(&[7, 9].into_iter().collect()), "{chats:?}");
        mixed |= chats.len() == 2;
        for t in tags {
            let i = usize::from(t.chat == 9);
            if t.prompt {
                prompt_rows[i] += 1;
            } else {
                decode_rows[i] += 1;
            }
        }
    }
    // routed rows per token: top_k x the MoE layers
    let k = prompt_rows[0] / 30;
    assert!(k >= m.cfg.top_k && k % m.cfg.top_k == 0, "{prompt_rows:?}");
    assert_eq!(
        prompt_rows,
        [30 * k, 200 * k],
        "each prompt token is routed once, as a prompt row"
    );
    // a chat's first token comes from its prompt pass; every later one from a step
    assert_eq!(decode_rows, [11 * k, 5 * k]);
    assert!(mixed, "a pass carried both chats' rows");
}

// -- constraints (a tool call's grammar) ---------------------------------------------------------

/// Bans, at each step, the tokens whose id is the count of kept tokens mod 7, mod 7; every
/// `free`-th step is unconstrained; `none` refuses every token (a dead step). Counts its calls.
#[derive(Clone)]
struct Ban {
    kept: u32,
    free: u32,
    none: bool,
    on: bool,
    dead: Arc<AtomicUsize>,
}

impl Ban {
    fn new(free: u32, none: bool) -> Ban {
        Ban {
            kept: 0,
            free,
            none,
            on: false,
            dead: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn ok(kept: u32, t: u32) -> bool {
        t % 7 != kept % 7
    }
}

impl brahma_engine::gen::Constraint for Ban {
    fn active(&mut self) -> bool {
        self.on = self.free == 0 || self.kept % self.free != self.free - 1;
        self.on
    }
    fn allows(&mut self, t: u32) -> bool {
        assert!(self.on, "allows only on an active step");
        !self.none && Ban::ok(self.kept, t)
    }
    fn dead(&mut self) {
        self.dead.fetch_add(1, Ordering::SeqCst);
    }
    fn push(&mut self, _t: u32) {
        self.kept += 1;
    }
    fn fork(&self) -> Box<dyn brahma_engine::gen::Constraint> {
        Box::new(self.clone())
    }
}

fn banned(r: Request, b: &Ban) -> Request {
    Request {
        constraint: Some(Box::new(b.clone())),
        ..r
    }
}

/// The greedy plain loop under Ban: the most likely token it allows.
fn reference_banned(model: &Model, prompt: &[u32], max_new: usize, free: u32) -> Vec<u32> {
    let mut s = Session::for_model(&model.cfg, KvType::F32);
    let step = |s: &mut Session, ids: &[u32]| {
        let mut items = [Item {
            sess: s,
            ids,
            images: &[],
        }];
        model
            .forward(&mut items, false, None, 1, true, false, None)
            .unwrap()
            .logits
    };
    let mut logits = step(&mut s, prompt);
    let mut out: Vec<u32> = Vec::new();
    while out.len() < max_new {
        let k = out.len() as u32;
        let on = free == 0 || k % free != free - 1;
        let mut masked = logits.clone();
        for (t, l) in masked.iter_mut().enumerate() {
            if on && !Ban::ok(k, t as u32) {
                *l = f32::NEG_INFINITY;
            }
        }
        let t = sample::argmax(&masked);
        out.push(t);
        logits = step(&mut s, &[t]);
    }
    out
}

#[test]
fn a_constraint_holds_every_token_and_speculation_keeps_the_text() {
    let (m, _) = model(Kind::Dense);
    let plain = gen(&m, None, opts());
    let spec = gen(
        &m,
        None,
        GenOptions {
            speculate: 6,
            ..opts()
        },
    );
    let pr = repetitive(48);
    let want = reference_banned(&m, &pr, 40, 5);
    let mut drafted = 0;
    for (p, seed) in [(greedy(), 0), (sampled(0.7), 5), (sampled(1.2), 9)] {
        let b = Ban::new(5, false);
        let a = run(&plain, banned(req(pr.clone(), p, seed, 40), &b));
        let s = run(&spec, banned(req(pr.clone(), p, seed, 40), &b));
        assert_eq!(a.token_ids, s.token_ids, "speculation changed the text");
        for (k, &t) in a.token_ids.iter().enumerate() {
            let k = k as u32;
            assert!(k % 5 == 4 || Ban::ok(k, t), "token {t} at {k} is banned");
        }
        if seed == 0 {
            assert_eq!(a.token_ids, want);
        }
        assert_eq!(b.dead.load(Ordering::SeqCst), 0);
        drafted += s.spec["drafted"].as_u64().unwrap();
    }
    assert!(drafted > 0, "{}", spec.stats());
    // the ban changes the text: without it the model says something else
    let free = run(&plain, req(pr.clone(), greedy(), 0, 40));
    assert_ne!(free.token_ids, want);
}

#[test]
fn a_constraint_nothing_fits_is_dead_and_the_step_is_drawn_as_usual() {
    let (m, ex) = model(Kind::Moe);
    let g = gen(&m, ex.clone(), opts());
    let pr = prompt(5, 20);
    for (p, seed) in [(greedy(), 0), (sampled(0.9), 3)] {
        // each step draws REJECTS times, scans, finds nothing and draws as usual (the copies of a
        // Ban share its counter)
        let b = Ban::new(0, true);
        let f = run(&g, banned(req(pr.clone(), p, seed, 12), &b));
        assert_eq!(b.dead.load(Ordering::SeqCst), 12);
        assert_eq!(f.new_tokens, 12);
        if seed == 0 {
            assert_eq!(
                f.token_ids,
                reference(&m, ex.as_deref(), &pr, p, 0, 12, &[])
            );
        }
    }
}

// -- probes (the chat page's live view) ----------------------------------------------------------

fn probing(r: Request, lens: u32) -> Request {
    Request {
        probe: true,
        lens,
        ..r
    }
}

#[test]
fn a_probing_chat_carries_what_fired_for_each_token_and_says_the_same() {
    for kind in KINDS {
        let (m, ex) = model(kind);
        let g = gen(
            &m,
            ex.clone(),
            GenOptions {
                speculate: 6,
                ..opts()
            },
        );
        let pr = repetitive(30);
        let want = reference(&m, ex.as_deref(), &pr, greedy(), 0, 10, &[]);
        // with another chat decoding beside it: probed passes run alone
        let a = anchor(&g);
        let (evs, f) = collect(g.submit(probing(req(pr.clone(), greedy(), 0, 10), 1)));
        end_anchor(a);
        check_events(&evs, &f);
        assert_eq!(f.token_ids, want, "{kind:?}");
        assert_eq!(f.spec["drafted"], 0, "a probing chat does not speculate");
        let mut n = 0;
        for e in &evs {
            let Event::Token { id, probe, .. } = e else {
                continue;
            };
            let p = probe.as_ref().expect("each token has its probe");
            n += 1;
            assert_eq!(p.layers.len(), 2);
            assert_eq!(p.lens.len(), 2);
            assert_eq!(p.top.len(), 5);
            // greedy: the most likely token is the one chosen, and the last layer's lens reads
            // the model's own head
            assert_eq!(p.top[0].0, *id);
            assert!(p.top.windows(2).all(|w| w[0].1 >= w[1].1));
            let (lt, lp) = p.lens[1].expect("the last layer has a lens");
            assert_eq!(lt, *id);
            assert!((lp - p.top[0].1).abs() < 1e-4, "{lp} {:?}", p.top[0]);
            assert!(p.lens[0].is_some(), "stride 1: every layer");
            // the last layer is attention in every kind (the hybrid's first is DeltaNet)
            assert_eq!(p.layers[1].heads.len(), 4);
            for l in &p.layers {
                assert_eq!(l.resid.len(), H);
                if kind == Kind::Moe {
                    assert_eq!(l.experts.len(), 2);
                } else {
                    assert!(!l.mlp.is_empty());
                }
            }
        }
        assert_eq!(n, 10);
        // a stride past the layers: the lens at the last layer only; no probe: no data
        let (evs, _) = collect(g.submit(probing(req(pr.clone(), greedy(), 0, 3), 5)));
        for e in &evs {
            if let Event::Token { probe, .. } = e {
                let p = probe.as_ref().unwrap();
                assert!(p.lens[0].is_none() && p.lens[1].is_some());
            }
        }
        let (evs, _) = collect(g.submit(req(pr, greedy(), 0, 3)));
        assert!(evs
            .iter()
            .all(|e| !matches!(e, Event::Token { probe: Some(_), .. })));
    }
}

/// Routed experts computed by the same kernels as held ones, one row at a time.
struct Kern(Vec<Arc<brahma_kernels::Expert>>);

impl Remote for Kern {
    fn run(
        &self,
        _l: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        for (i, &(e, _)) in keys.iter().enumerate() {
            let mut jobs = [brahma_kernels::Job {
                expert: &self.0[e as usize],
                x: &x[i * H..(i + 1) * H],
                m: 1,
                out: &mut out[i * H..(i + 1) * H],
            }];
            brahma_kernels::run_layer(&mut jobs, &brahma_kernels::Opts::default())
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[test]
fn held_experts_give_what_the_same_experts_give_elsewhere() {
    use brahma_kernels::conv::f32_to_f16;
    let ffn = 32;
    let mut rng = Rng::new(77);
    let ex: Vec<Arc<brahma_kernels::Expert>> = (0..4)
        .map(|_| {
            let w = |n: usize, rng: &mut Rng| -> Vec<u16> {
                rand(rng, n, 0.3).into_iter().map(f32_to_f16).collect()
            };
            let gu = w(2 * ffn * H, &mut rng);
            let down = w(H * ffn, &mut rng);
            Arc::new(
                brahma_kernels::Expert::from_f16(
                    brahma_kernels::Store::from_vec(gu),
                    brahma_kernels::Store::from_vec(down),
                    H,
                    ffn,
                    Dtype::F32,
                )
                .unwrap(),
            )
        })
        .collect();
    let kern = Kern(ex.clone());
    let ids = prompt(5, 300);
    // with a shared expert too: while remote experts answer, it runs on a second thread
    for shared in [false, true] {
        let logits = |held: &[usize], threads: usize| -> Vec<f32> {
            let m = tiny_with(Kind::Moe, shared);
            for l in 0..2 {
                for &e in held {
                    m.set_expert(l, e, Some(ex[e].clone())).unwrap();
                }
            }
            let mut s = Session::for_model(&m.cfg, KvType::F32);
            let mut items = [Item {
                sess: &mut s,
                ids: &ids,
                images: &[],
            }];
            m.forward(
                &mut items,
                true,
                Some(&kern as &dyn Remote),
                threads,
                true,
                false,
                None,
            )
            .unwrap()
            .logits
        };
        let want = logits(&[], 1);
        for (held, threads) in [
            (vec![0, 1, 2, 3], 1),
            (vec![0, 1, 2, 3], 4),
            (vec![1, 3], 4),
            (vec![2], 3),
        ] {
            let got = logits(&held, threads);
            assert_eq!(got.len(), want.len());
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                worst < 1e-3,
                "shared {shared} held {held:?} threads {threads}: {worst}"
            );
        }
    }
}

// -- Qwen4's multi-token prediction head --------------------------------------------------------

fn with_head(mtp: Mtp, o: GenOptions) -> GenOptions {
    GenOptions {
        speculate: 6,
        mtp,
        ..o
    }
}

fn qwen4() -> (Arc<Model>, Option<Arc<Experts>>) {
    (Arc::new(qwen4_as("fp16")), Some(Arc::default()))
}

#[test]
fn the_prediction_head_never_changes_the_text() {
    let (m, ex) = qwen4();
    let ways = [Mtp::Off, Mtp::Auto, Mtp::On].map(|w| gen(&m, ex.clone(), with_head(w, opts())));
    let (mut drafted, mut accepted) = (0, 0);
    // 200 tokens are past the indexer's budget of 32, so the head's attention is sparse too
    for (n, p, seed) in [
        (1, greedy(), 0),
        (30, greedy(), 0),
        (200, greedy(), 0),
        (30, sampled(0.7), 5),
        (200, sampled(1.2), 9),
    ] {
        let pr = prompt(20 + n as u64, n);
        let want = reference(&m, ex.as_deref(), &pr, p, seed, 60, &[]);
        for g in &ways {
            let f = run(g, req(pr.clone(), p, seed, 60));
            assert_eq!(f.token_ids, want);
            assert_eq!(f.token_latency_s.len(), 59);
            drafted += f.spec["mtp"]["drafted"].as_u64().unwrap();
            accepted += f.spec["mtp"]["accepted"].as_u64().unwrap();
        }
    }
    let [off, _, on] = ways.map(|g| g.stats());
    assert_eq!(off["spec"]["mtp"]["drafted"], 0, "{off}");
    assert!(
        accepted > 0 && accepted < drafted,
        "{accepted} of {drafted}"
    );
    // guesses kept are passes saved
    assert!(
        on["steps"].as_u64().unwrap() < off["steps"].as_u64().unwrap(),
        "{on} {off}"
    );
}

#[test]
fn the_head_guesses_the_same_after_going_back() {
    let (m, ex) = qwen4();
    let ids = prompt(77, 90);
    let read = |s: &mut Session, ids: &[u32]| {
        let mut items = [Item {
            sess: s,
            ids,
            images: &[],
        }];
        let remote = ex.as_deref().map(|r| r as &dyn Remote);
        m.forward(&mut items, true, remote, 1, true, false, None)
            .unwrap();
    };
    let fresh = |n: usize, next: u32| {
        let mut s = Session::for_model(&m.cfg, KvType::F32);
        m.mtp_start(&mut s, KvType::F32);
        read(&mut s, &ids[..n]);
        let mut after = ids[1..n].to_vec();
        after.push(next);
        m.mtp_draft(&mut s, &after, 3, 1).unwrap()
    };
    let mut s = Session::for_model(&m.cfg, KvType::F32);
    m.mtp_start(&mut s, KvType::F32);
    read(&mut s, &ids[..60]);
    // guesses do not stay in the head: asked again further on, it answers as one that never guessed
    let a = m.mtp_draft(&mut s, &ids[1..61], 3, 1).unwrap();
    assert_eq!(a, fresh(60, ids[60]));
    read(&mut s, &ids[60..80]);
    m.truncate(&mut s, 70).unwrap();
    let b = m.mtp_draft(&mut s, &ids[61..71], 3, 1).unwrap();
    assert_eq!(b, fresh(70, ids[70]));
    // back past a row the head has computed: the session goes on without it
    m.truncate(&mut s, 65).unwrap();
    let c = m.mtp_draft(&mut s, &ids[65..66], 3, 1).unwrap();
    assert!(c.is_empty());
}

#[test]
fn chats_with_the_head_answer_as_they_do_alone() {
    let (m, ex) = qwen4();
    let g = gen(
        &m,
        ex.clone(),
        with_head(
            Mtp::On,
            GenOptions {
                prefix_cache_bytes: 64 << 20,
                prompt_chunk_ms: 0.5,
                ..opts()
            },
        ),
    );
    let ask = |i: u64, prompt: Vec<u32>| Request {
        cache_scope: Some("alice".into()),
        ..req(
            prompt,
            if i % 2 == 0 { greedy() } else { sampled(1.0) },
            i,
            40,
        )
    };
    let mut prompts: Vec<Vec<u32>> = (0..4)
        .map(|i| prompt(30 + i, 25 + 90 * i as usize))
        .collect();
    // a second turn starts from the first one's session, its head included
    for turn in 0..2 {
        let rxs: Vec<_> = (0..4)
            .map(|i| g.submit(ask(i, prompts[i as usize].clone())))
            .collect();
        for (i, rx) in rxs.into_iter().enumerate() {
            let (evs, f) = collect(rx);
            check_events(&evs, &f);
            let r = ask(i as u64, prompts[i].clone());
            let want = reference(&m, ex.as_deref(), &r.prompt, r.params, r.seed, 40, &[]);
            assert_eq!(f.token_ids, want, "turn {turn} chat {i}");
            assert_eq!(f.cached_tokens > 0, turn == 1);
            prompts[i].extend(&f.token_ids);
            prompts[i].extend(prompt(90 + i as u64, 7));
        }
    }
    // one alone, from its cache: the head took part
    let f = run(&g, ask(1, prompts[1].clone()));
    assert!(f.cached_tokens > 0);
    assert!(
        f.spec["mtp"]["accepted"].as_u64().unwrap() > 0,
        "{}",
        f.spec
    );
    let r = ask(1, prompts[1].clone());
    let want = reference(&m, ex.as_deref(), &r.prompt, r.params, r.seed, 40, &[]);
    assert_eq!(f.token_ids, want);
}

#[test]
fn a_constraint_holds_with_the_head() {
    let (m, ex) = qwen4();
    let [off, on] = [Mtp::Off, Mtp::On].map(|w| gen(&m, ex.clone(), with_head(w, opts())));
    for (p, seed) in [(greedy(), 0), (sampled(1.0), 5)] {
        let b = Ban::new(5, false);
        let r = || banned(req(prompt(3, 20), p, seed, 40), &b);
        assert_eq!(run(&off, r()).token_ids, run(&on, r()).token_ids);
    }
}

#[test]
fn the_heads_experts_run_in_blocks_too() {
    let ids = prompt(8, 50);
    let guess = |m: &Model| {
        let mut s = Session::for_model(&m.cfg, KvType::F32);
        m.mtp_start(&mut s, KvType::F32);
        let mut items = [Item {
            sess: &mut s,
            ids: &ids[..49],
            images: &[],
        }];
        let ex = Experts::default();
        m.forward(&mut items, false, Some(&ex), 1, true, false, None)
            .unwrap();
        m.mtp_draft(&mut s, &ids[1..], 3, 1).unwrap()
    };
    let (full, blocks) = (qwen4_as("fp16"), qwen4_as("q8_0"));
    assert_eq!(guess(&full), guess(&blocks));
    let size = |m: &Model| m.mtp.as_ref().unwrap().nbytes();
    assert!(size(&blocks) < size(&full));
}
