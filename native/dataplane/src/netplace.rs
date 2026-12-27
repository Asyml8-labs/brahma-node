// SPDX-License-Identifier: AGPL-3.0-only
//! Network measurements for placement and routing (roadmap item 7).
//!
//! Three sources, with different trust:
//!
//! * **This node's own boot calibration** (netprobe.summary): round trip, jitter, hops and
//!   bandwidth to the mothership. Measured here, so trusted. Placement reads its bandwidth.
//! * **Round trips this node measures to a peer**: the federation handshake (`rtt_ms` in the
//!   member entry) and a live EWMA of real expert-call latencies (routing.rs `Router`). Both are
//!   timed locally, so a peer cannot make them smaller than its real network path plus its compute.
//!   Routing and placement use only these for distance.
//! * **What a peer says about itself** (`net_claim`, from its signed peer record). Signed, but
//!   self-reported: a peer could lie. It is shown, and placement may use its bandwidth only to
//!   *lower that peer's own* capacity share, never to raise it or to touch other members of the
//!   zone it names. Routing ignores it.
//!
//! Every value is sanitized: non-numbers, NaN, infinities and out-of-range values are dropped, and
//! the rest are clamped, so a missing or garbage measurement falls back to the constants used
//! before (placement.rs INTERNET_RTT_MS, the board penalties in routing.rs).
//!
//! The still-Python node calls these through `brahma._native` (`net_sane_ms`, `net_compact`,
//! `net_carry_full_probe`, `net_bandwidth_mb_s`).

use serde_json::{Map, Value};

/// Bounds for numbers in a compact summary: (name, low, high, integer).
pub const FIELDS: [(&str, f64, f64, bool); 7] = [
    ("rtt_ms", 0.01, 10_000.0, false),
    ("jitter_ms", 0.0, 10_000.0, false),
    ("hops", 0.0, 64.0, true),
    ("down_mb_s", 0.0, 100_000.0, false),
    ("up_mb_s", 0.0, 100_000.0, false),
    ("gateway_ms", 0.01, 10_000.0, false),
    ("links", 0.0, 16.0, true),
];

/// Measured only by the boot (full) probe.
pub const FULL_ONLY: [&str; 3] = ["down_mb_s", "up_mb_s", "hops"];

/// A finite JSON number (booleans and strings are not numbers).
fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64).filter(|x| x.is_finite())
}

/// A round trip in ms, or None if it is missing, not a number, or out of 0.01..=10000.
pub fn sane_ms(v: Option<&Value>) -> Option<f64> {
    num(v).and_then(crate::routing::sane_ms)
}

/// `x` rounded to 2 decimals as Python's round(x, 2) does (correctly rounded from the exact
/// binary value, ties to even): the summary goes into the signed peer record.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// The bounded numeric part of a netprobe summary (or of a peer's claim). Unknown keys, garbage
/// and out-of-range values are dropped; at most FIELDS.len() small numbers remain.
pub fn compact(summary: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(s) = summary.as_object() else {
        return out;
    };
    for (k, lo, hi, integer) in FIELDS {
        let Some(v) = num(s.get(k)).filter(|v| (lo..=hi).contains(v)) else {
            continue;
        };
        let v = if integer {
            Value::from(v.trunc() as i64)
        } else {
            Value::from(round2(v))
        };
        out.insert(k.to_string(), v);
    }
    out
}

/// Python truthiness of a JSON value.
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

/// A light refresh (latency only) reports bandwidth 0 and no hops; keep the full probe's values
/// for those, so the uplink placement reads doesn't vanish 10 minutes after boot.
pub fn carry_full_probe(prev: &Value, new: &Value) -> Value {
    let Some(n) = new.as_object() else {
        return new.clone();
    };
    let mut out = n.clone();
    if let Some(p) = prev.as_object() {
        for k in FULL_ONLY {
            if !truthy(out.get(k)) && truthy(p.get(k)) {
                out.insert(k.to_string(), p[k].clone());
            }
        }
    }
    Value::Object(out)
}

/// The smaller of down and up, the direction that limits a round of expert calls.
pub fn bandwidth_mb_s(net: &Value) -> Option<f64> {
    let c = compact(net);
    ["down_mb_s", "up_mb_s"]
        .iter()
        .filter_map(|k| c.get(*k).and_then(Value::as_f64).filter(|v| *v != 0.0))
        .reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn compact_keeps_bounded_numbers_and_drops_garbage() {
        let raw = json!({"rtt_ms": 12.3456, "jitter_ms": null, "hops": 7.0, "down_mb_s": -5,
                         "up_mb_s": 1e12, "links": true, "gateway_ms": "3", "plan": "hedged",
                         "mothership": "x".repeat(10_000), "extra": vec![1; 999]});
        assert_eq!(
            Value::Object(compact(&raw)),
            json!({"rtt_ms": 12.35, "hops": 7})
        );
        assert!(compact(&Value::Null).is_empty());
        assert!(compact(&json!("junk")).is_empty());
        assert!(compact(&json!([1])).is_empty());
    }

    #[test]
    fn compact_rounds_as_python_does() {
        // vectors from brahma/netplace.py (Python's round(x, 2) and int(x))
        let cases = [
            (
                json!({"rtt_ms": 12.345, "jitter_ms": 0.125, "down_mb_s": 2.675, "up_mb_s": 1.005,
                       "gateway_ms": 0.015, "hops": 7.9, "links": 3}),
                json!({"rtt_ms": 12.35, "jitter_ms": 0.12, "hops": 7, "down_mb_s": 2.67,
                       "up_mb_s": 1.0, "gateway_ms": 0.01, "links": 3}),
            ),
            (
                json!({"rtt_ms": 1e4, "hops": 64, "links": 16.5, "down_mb_s": 100000.0}),
                json!({"rtt_ms": 10000.0, "hops": 64, "down_mb_s": 100000.0}),
            ),
            (
                json!({"rtt_ms": 0.01, "jitter_ms": 0.0, "gateway_ms": 9999.995}),
                json!({"rtt_ms": 0.01, "jitter_ms": 0.0, "gateway_ms": 10000.0}),
            ),
        ];
        for (raw, want) in cases {
            assert_eq!(Value::Object(compact(&raw)), want);
            assert_eq!(
                Value::Object(compact(&raw)).to_string(),
                want.to_string(),
                "{raw}"
            );
        }
    }

    #[test]
    fn sane_ms_bounds() {
        assert_eq!(sane_ms(Some(&json!(120.0))), Some(120.0));
        assert_eq!(sane_ms(Some(&json!(3))), Some(3.0));
        for junk in [
            json!(null),
            json!(0.0),
            json!(-1.0),
            json!(1e9),
            json!(true),
            json!("5"),
        ] {
            assert_eq!(sane_ms(Some(&junk)), None, "{junk}");
        }
        assert_eq!(sane_ms(None), None);
    }

    #[test]
    fn a_claimed_bandwidth_is_bounded_and_huge_values_dropped() {
        let claim = Value::Object(compact(
            &json!({"rtt_ms": 0.5, "down_mb_s": 9e9, "evil": "x".repeat(9999)}),
        ));
        assert_eq!(claim, json!({"rtt_ms": 0.5}));
        assert_eq!(bandwidth_mb_s(&claim), None);
    }

    #[test]
    fn light_refresh_keeps_the_boot_bandwidth() {
        let full = json!({"links": 1, "rtt_ms": 30.0, "hops": 9, "down_mb_s": 2.0, "up_mb_s": 2.0,
                          "plan": "single"});
        let light = json!({"links": 1, "rtt_ms": 31.0, "hops": null, "down_mb_s": 0.0,
                           "up_mb_s": 0.0, "plan": "single"});
        let kept = carry_full_probe(&full, &light);
        assert_eq!(kept["rtt_ms"], json!(31.0));
        assert_eq!(kept["down_mb_s"], json!(2.0));
        assert_eq!(kept["up_mb_s"], json!(2.0));
        assert_eq!(kept["hops"], json!(9));
        assert_eq!(kept["plan"], json!("single"));
        assert_eq!(carry_full_probe(&Value::Null, &full), full);
        assert_eq!(carry_full_probe(&full, &json!("x")), json!("x"));
        assert_eq!(bandwidth_mb_s(&kept), Some(2.0));
        assert_eq!(bandwidth_mb_s(&full), Some(2.0));
    }

    #[test]
    fn bandwidth_is_the_smaller_nonzero_direction() {
        assert_eq!(
            bandwidth_mb_s(&json!({"down_mb_s": 0, "up_mb_s": 3.333})),
            Some(3.33)
        );
        assert_eq!(
            bandwidth_mb_s(&json!({"down_mb_s": 5.5, "up_mb_s": 3.333})),
            Some(3.33)
        );
        assert_eq!(bandwidth_mb_s(&json!({})), None);
        assert_eq!(bandwidth_mb_s(&Value::Null), None);
    }
}
