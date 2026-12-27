// SPDX-License-Identifier: AGPL-3.0-only
//! Records which experts the chat page's opening ideas use, for a model's blueprint
//! (docs/architecture.md, "Starter blueprints"):
//! `cargo run --release -p brahma-engine --example blueprint -- <model dir> <ideas.json> <out.json> [samples] [tokens]`
//!
//! Every idea is answered `samples` times by the model itself, sampled as the node samples, and
//! each routed (layer, expert) call is counted. Nothing is trained and no reply is kept: the file
//! holds expert numbers only. One more reply per idea is left out of the file and used to say how
//! much of a fresh answer the blueprint covers (stderr). `BLUEPRINT_REPLIES=1` prints the replies.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use brahma_engine::chattemplate::{Apply, ChatTemplate};
use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use brahma_engine::forward::{Remote, Rows};
use brahma_engine::gen::{Event, GenOptions, Generator, Request};
use brahma_engine::jinja::{Clock, Map as Vars, Value as Jinja};
use brahma_engine::kv::KvType;
use brahma_engine::sample::Params;
use brahma_engine::tokenizer::{DecodeStream, Tokenizer};
use brahma_kernels::Dtype;
use serde_json::{json, Map, Value};

/// The share of an idea's expert calls its mask covers.
const SHARE: f64 = 0.95;

/// The experts, with every call counted per chat (the request's `tag`).
struct Counted {
    experts: DiskExperts,
    per_layer: usize,
    slots: usize,
    counts: Mutex<HashMap<u64, Vec<u64>>>,
}

impl Remote for Counted {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.experts.run(layer, keys, x, out)
    }

    fn run_tagged(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        rows: &Rows<'_>,
    ) -> Result<(), String> {
        {
            let mut c = self.counts.lock().unwrap();
            for &(e, r) in keys {
                let chat = rows.tags.get(r as usize).map_or(0, |t| t.chat);
                c.entry(chat).or_insert_with(|| vec![0; self.slots])
                    [layer * self.per_layer + e as usize] += 1;
            }
        }
        self.experts.run_tagged(layer, keys, x, out, rows)
    }
}

/// The hottest experts of each layer that together take `SHARE` of its calls, as one hex number a
/// layer: bit e is expert e, so two blueprints combine with an OR.
fn masks(counts: &[u64], per_layer: usize) -> Vec<Vec<bool>> {
    counts
        .chunks(per_layer)
        .map(|layer| {
            let mut order: Vec<usize> = (0..per_layer).filter(|&e| layer[e] > 0).collect();
            order.sort_by_key(|&e| (std::cmp::Reverse(layer[e]), e));
            let want = layer.iter().sum::<u64>() as f64 * SHARE;
            let (mut on, mut got) = (vec![false; per_layer], 0u64);
            for e in order {
                if got as f64 >= want {
                    break;
                }
                on[e] = true;
                got += layer[e];
            }
            on
        })
        .collect()
}

fn hex(mask: &[bool]) -> String {
    let digits: Vec<u32> = mask
        .chunks(4)
        .map(|c| {
            c.iter()
                .enumerate()
                .map(|(i, &b)| u32::from(b) << i)
                .sum::<u32>()
        })
        .collect();
    digits
        .iter()
        .rev()
        .map(|&d| char::from_digit(d, 16).unwrap())
        .collect()
}

fn covered(mask: &[Vec<bool>], counts: &[u64], per_layer: usize) -> f64 {
    let hit: u64 = (counts.iter().enumerate())
        .filter(|(i, _)| mask[i / per_layer][i % per_layer])
        .map(|(_, c)| c)
        .sum();
    hit as f64 / counts.iter().sum::<u64>().max(1) as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: blueprint <model dir> <ideas.json> <out.json> [samples] [tokens]");
        std::process::exit(2);
    }
    let num = |i: usize, or: usize| a.get(i).map_or(or, |s| s.parse().expect("a number"));
    let (samples, tokens) = (num(4, 3), num(5, 256));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let folder = Folder::open(a[1].as_ref()).expect("model folder");
    let (layers, per_layer) = (folder.cfg.layers, folder.cfg.experts);
    let tdir = folder.dir.join("tokenizer");
    let tok = Tokenizer::from_dir(&tdir).expect("tokenizer");
    let template = ChatTemplate::from_dir(&tdir)
        .expect("chat template")
        .expect("a chat template");
    let model = Arc::new(folder.model(Dtype::Q8_0).expect("model"));
    let budget = num(6, 6000) << 20;
    let counted = Arc::new(Counted {
        experts: DiskExperts::new(&folder, Dtype::Q8_0, budget, threads),
        per_layer,
        slots: layers * per_layer,
        counts: Mutex::default(),
    });
    let gen = Generator::new(
        model,
        Some(counted.clone()),
        GenOptions {
            threads,
            kv: KvType::F16,
            max_sessions: 4,
            prompt_chunk_ms: 0.0,
            prefix_cache_bytes: 0,
            speculate: 0,
            mtp: brahma_engine::draft::Mtp::Off,
        },
    );
    let ideas: Value =
        serde_json::from_str(&std::fs::read_to_string(&a[2]).expect("ideas")).expect("ideas JSON");
    let ideas: Vec<(&str, &str)> = ["starters", "ball"]
        .iter()
        .flat_map(|k| ideas[k].as_array().expect("a list of ideas"))
        .map(|i| (i["title"].as_str().unwrap(), i["ask"].as_str().unwrap()))
        .collect();
    let end: Vec<u32> = (0..folder.cfg.vocab as u32)
        .filter(|&i| tok.is_special(i))
        .collect();

    // every idea `samples` times, and once more to check the result against
    let rounds = samples + 1;
    let mut replies = Vec::new();
    for (i, (_, ask)) in ideas.iter().enumerate() {
        let mut user = Vars::new();
        user.insert("role", "user");
        user.insert("content", *ask);
        let opts = Apply {
            tools: None,
            documents: None,
            add_generation_prompt: true,
            continue_final_message: false,
            vars: Vars::new(),
            now: Clock::now_local(),
        };
        let text = template
            .apply(&Jinja::from(vec![Jinja::from(user)]), &opts)
            .expect("the prompt");
        for s in 0..rounds {
            let tag = (i * rounds + s) as u64 + 1;
            let mut params = Params::greedy();
            (params.temperature, params.top_p) = (0.7, 0.95);
            replies.push((
                tag,
                gen.submit(Request {
                    prompt: tok.encode(&text, false),
                    params,
                    seed: tag,
                    max_new: tokens,
                    eos: end.clone(),
                    stop_ids: Vec::new(),
                    cache_scope: None,
                    cancel: Arc::new(AtomicBool::new(false)),
                    tag,
                    constraint: None,
                    probe: false,
                    lens: 0,
                    edit: None,
                    images: Vec::new(),
                }),
            ));
        }
    }
    let show = std::env::var_os("BLUEPRINT_REPLIES").is_some();
    for (tag, rx) in replies {
        let (mut text, mut out) = (DecodeStream::new(false), String::new());
        let done = loop {
            match rx.recv().expect("the token loop") {
                Event::Token { id, .. } => out.extend(text.step(&tok, id)),
                Event::Prefill { .. } => {}
                Event::Done(f) => break f,
            }
        };
        assert!(done.error.is_none(), "{:?}", done.error);
        let title = ideas[(tag as usize - 1) / rounds].0;
        eprintln!("{title}: {} tokens ({})", done.new_tokens, done.reason);
        if show {
            println!("### {title}\n{out}\n");
        }
    }

    let counts = std::mem::take(&mut *counted.counts.lock().unwrap());
    let total = |tags: &mut dyn Iterator<Item = usize>| {
        let mut sum = vec![0u64; layers * per_layer];
        for t in tags {
            for (s, c) in sum.iter_mut().zip(&counts[&(t as u64 + 1)]) {
                *s += c;
            }
        }
        sum
    };
    let mut concepts = Vec::new();
    for (i, (title, _)) in ideas.iter().enumerate() {
        let mask = masks(&total(&mut (i * rounds..i * rounds + samples)), per_layer);
        let fresh = total(&mut std::iter::once(i * rounds + samples));
        eprintln!(
            "{title}: {} of {} experts cover {:.0}% of a fresh answer's calls",
            mask.iter().flatten().filter(|&&b| b).count(),
            layers * per_layer,
            covered(&mask, &fresh, per_layer) * 100.0
        );
        concepts.push(json!({
            "concept": title,
            "experts": mask.iter().map(|m| hex(m)).collect::<Vec<_>>(),
        }));
    }
    let every = total(&mut (0..ideas.len() * rounds).filter(|t| t % rounds < samples));
    let freq: Map<String, Value> = (every.iter().enumerate())
        .filter(|(_, &c)| c > 0)
        .map(|(i, &c)| (format!("{}.{}", i / per_layer, i % per_layer), json!(c)))
        .collect();
    let model = folder.arch["name"].as_str().unwrap_or_default();
    let body = json!({"version": 1, "model": model, "layers": layers, "experts": per_layer,
                      "share": SHARE, "freq": freq, "concepts": concepts});
    std::fs::write(Path::new(&a[3]), format!("{body}\n")).expect("the blueprint");
}
