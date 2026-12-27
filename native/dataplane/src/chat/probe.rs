// SPDX-License-Identifier: AGPL-3.0-only
//! A probing chat's token events carry `act`: what fired while the model computed the logits the
//! token was drawn from, in the shape the chat page's live view and the explore page draw
//! (hfengine's `act` over rustforward._fill_probe):
//!
//! ```text
//! {"layers": [{"heads": [..], "experts": [[e, gate], ..], "groups": [..], "top_neurons": [[i, a], ..],
//!              "fired": n, "neurons": n, "resid": norm, "lens": [text, p]}, ..],
//!  "chosen": id, "chosen_text": text, "top": [[text, p, id] x 5]}
//! ```
//!
//! A layer record has only what its layer has: heads for attention layers, experts for routed
//! ones, neuron groups for a dense MLP or shared expert, the logit lens every `lens` layers.

use brahma_engine::gen::Probe;
use brahma_engine::tokenizer::Tokenizer;
use brahma_engine::LayerProbe;
use serde_json::{json, Map, Value};

/// Neurons per NeuronGroup vertex of the model graph.
const GROUP: usize = 128;
/// The most active neurons a layer record lists.
const TOP_NEURONS: usize = 12;

fn r4(x: f32) -> f64 {
    (x as f64 * 1e4).round() / 1e4
}

fn r2(x: f32) -> f64 {
    (x as f64 * 1e2).round() / 1e2
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Neuron-group activations (the norm of each GROUP neurons' |activation|), the top neurons, how
/// many fired (above a tenth of the largest) and how many there are.
fn neurons(rec: &mut Map<String, Value>, act: &[f32]) {
    rec.insert(
        "groups".into(),
        json!(act.chunks(GROUP).map(|g| r4(norm(g))).collect::<Vec<_>>()),
    );
    let mut idx: Vec<usize> = (0..act.len()).collect();
    idx.sort_by(|&a, &b| act[b].total_cmp(&act[a]).then(a.cmp(&b)));
    idx.truncate(TOP_NEURONS);
    rec.insert(
        "top_neurons".into(),
        json!(idx
            .iter()
            .map(|&i| json!([i, r4(act[i])]))
            .collect::<Vec<_>>()),
    );
    let max = act.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    rec.insert(
        "fired".into(),
        json!(act.iter().filter(|&&a| a > max * 0.1).count()),
    );
    rec.insert("neurons".into(), json!(act.len()));
}

fn layer(p: &LayerProbe, lens: Option<(u32, f32)>, tok: &Tokenizer) -> Value {
    let mut rec = Map::new();
    if !p.heads.is_empty() {
        rec.insert(
            "heads".into(),
            json!(p.heads.iter().map(|&v| r4(v)).collect::<Vec<_>>()),
        );
    }
    if !p.experts.is_empty() {
        rec.insert(
            "experts".into(),
            json!(p
                .experts
                .iter()
                .map(|&(e, g)| json!([e, r4(g)]))
                .collect::<Vec<_>>()),
        );
    }
    // the shared expert's activations (scaled by its gate) when the layer has one, else the
    // dense MLP's
    let (act, scale) = if !p.shared.is_empty() {
        (&p.shared, p.shared_gate.unwrap_or(1.0))
    } else {
        (&p.mlp, 1.0)
    };
    if !act.is_empty() {
        let a: Vec<f32> = act.iter().map(|v| v.abs() * scale).collect();
        neurons(&mut rec, &a);
    }
    rec.insert("resid".into(), json!(r2(norm(&p.resid))));
    if let Some((t, q)) = lens {
        rec.insert("lens".into(), json!([tok.decode(&[t], false), r4(q)]));
    }
    Value::Object(rec)
}

/// The `act` of a token event: `probe` of the pass that produced `chosen`.
pub fn act(probe: &Probe, chosen: u32, tok: &Tokenizer) -> Value {
    let layers: Vec<Value> = probe
        .layers
        .iter()
        .enumerate()
        .map(|(l, p)| layer(p, probe.lens.get(l).copied().flatten(), tok))
        .collect();
    json!({
        "layers": layers,
        "chosen": chosen,
        "chosen_text": tok.decode(&[chosen], false),
        "top": probe.top.iter().map(|&(t, q)| json!([tok.decode(&[t], false), r4(q), t]))
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        let vocab: Map<String, Value> = ["a", "b", "c", "d", "e", "f"]
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), json!(i)))
            .collect();
        let j = json!({"model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                "use_regex": true},
            "decoder": {"type": "ByteLevel"}});
        Tokenizer::from_json(&j.to_string()).unwrap()
    }

    #[test]
    fn act_has_the_shape_the_live_view_draws() {
        let mlp: Vec<f32> = (0..300).map(|i| if i == 7 { -5.0 } else { 0.01 }).collect();
        let probe = Probe {
            layers: vec![
                LayerProbe {
                    heads: vec![0.123456, 2.0],
                    mlp,
                    resid: vec![3.0, 4.0],
                    ..Default::default()
                },
                LayerProbe {
                    experts: vec![(3, 0.61234), (1, 0.2)],
                    shared: vec![1.0, -2.0],
                    shared_gate: Some(0.5),
                    resid: vec![1.0],
                    ..Default::default()
                },
            ],
            lens: vec![None, Some((2, 0.987654))],
            top: vec![(1, 0.5), (2, 0.25), (0, 0.1), (3, 0.1), (4, 0.05)],
        };
        let a = act(&probe, 1, &tok());
        assert_eq!(a["chosen"], 1);
        assert_eq!(a["chosen_text"], "b");
        assert_eq!(a["top"][0], json!(["b", 0.5, 1]));
        assert_eq!(a["top"].as_array().unwrap().len(), 5);
        let l0 = &a["layers"][0];
        assert_eq!(l0["heads"], json!([0.1235, 2.0]));
        assert_eq!(l0["resid"], json!(5.0));
        assert_eq!(l0["neurons"], 300);
        assert_eq!(l0["groups"].as_array().unwrap().len(), 3);
        assert_eq!(l0["top_neurons"][0], json!([7, 5.0]));
        assert_eq!(l0["fired"], 1);
        assert!(l0.get("lens").is_none() && l0.get("experts").is_none());
        let l1 = &a["layers"][1];
        assert_eq!(l1["experts"], json!([[3, 0.6123], [1, 0.2]]));
        assert_eq!(l1["top_neurons"][0], json!([1, 1.0])); // |-2| x the shared gate 0.5
        assert_eq!(l1["lens"], json!(["c", 0.9877]));
        assert!(l1.get("heads").is_none());
    }
}
