// SPDX-License-Identifier: AGPL-3.0-only
//! Spot checks of the expert answers the node's chats get from other hosts (verify.py's
//! `Verifier.offer` and its spot-check job, for the token loop that now runs here).
//!
//! The remote draws an answered item with the rate the node gives its host (verify.py `rate`:
//! 0 on the owner's own mesh, the public and probation rates for federated peers) and keeps its
//! reply. Here, off the token path, the expert is recomputed from the model's files on the same
//! input the host saw (the rows through the host's wire encoding) and compared: relative L2
//! against our FP32 output sent through that encoding, within the tolerance for the kernel the
//! host reports (verify.TOLERANCES). The verdict moves the host's routing trust at once (a public
//! host: up a little on a match, to a quarter on a mismatch, nothing below the ban line) and goes
//! back to the node with its next `chat_mesh` push, which records it in its reputation (verify.py
//! `Reputation`, the node's one) and counts a match's rows as verified work (receipts).
//!
//! Not here: canaries, redundant copies and capacity challenges stay with the node's verifier,
//! which sends its own probes. An answer from a ggml kernel (Q8_0, Q6_K, ...) is skipped: the
//! reference would have to run at that block format, which the model's files are not.

use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::meshremote::Check;
use crate::quant;

/// verify.Policy.queue: sampled checks waiting; more are dropped (and counted).
pub const QUEUE: usize = 64;
/// verify.START / BAN_BELOW: a fresh key's score, and the score under which a key gets no traffic.
pub const START: f64 = 0.2;
pub const BAN_BELOW: f64 = 0.02;

/// ExpertResult.kernel (KernelPrecision).
pub const K_UNKNOWN: i32 = 0;
pub const K_FP32: i32 = 1;
pub const K_FP16: i32 = 2;
pub const K_BF16: i32 = 3;
pub const K_INT8: i32 = 4;

/// verify.tolerance: the relative L2 error allowed for an answer from `kernel` sent through
/// `encoding` (measured bounds between honest noise and a 2% tamper; see verify.py). None for a
/// ggml kernel, which is checked against a run at its own format only.
pub fn tolerance(encoding: i32, kernel: i32) -> Option<f64> {
    // FP32, FP16, INT8, INT4 (and INT4H), FP8 wire
    let row: [f64; 5] = match kernel {
        K_FP32 => [2e-3, 2e-3, 8e-3, 0.06, 8e-3],
        K_FP16 => [5e-3, 5e-3, 8e-3, 0.06, 8e-3],
        K_BF16 => [1.0e-2, 1.0e-2, 1.4e-2, 0.09, 1.4e-2],
        // an answer without a kernel (a paired device's) is held to the widest row: a peer could
        // claim INT8 anyway
        K_INT8 | K_UNKNOWN => [1.7e-2, 1.7e-2, 1.9e-2, 0.11, 3.2e-2],
        _ => return None,
    };
    Some(match encoding {
        quant::FP32 => row[0],
        quant::FP16 => row[1],
        quant::INT8 => row[2],
        quant::FP8 => row[4],
        _ => row[3],
    })
}

/// Rows as they come out of `encoding` (what a host computed on, or what our answer would have
/// been on the wire).
pub fn through(x: &[f32], encoding: i32) -> Result<Vec<f32>, String> {
    if encoding == quant::FP32 {
        return Ok(x.to_vec());
    }
    let b = quant::encode(x, encoding).map_err(|e| format!("{e:?}"))?;
    quant::decode(&b, encoding, x.len()).map_err(|e| format!("{e:?}"))
}

/// verify.answer_error: relative L2 of a host's `reply` against our `expected` FP32 output sent
/// through `encoding`; infinite when the reply is unusable or came back in another encoding (a
/// host may not pick a coarser one to widen its own tolerance).
pub fn answer_error(expected: &[f32], reply_data: &[u8], reply_enc: i32, encoding: i32) -> f64 {
    if reply_enc != encoding {
        return f64::INFINITY;
    }
    let Ok(got) = quant::decode(reply_data, encoding, expected.len()) else {
        return f64::INFINITY;
    };
    if got.len() != expected.len() || !got.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let Ok(r) = through(expected, encoding) else {
        return f64::INFINITY;
    };
    let (mut d, mut n) = (0f64, 0f64);
    for (a, b) in got.iter().zip(&r) {
        d += ((a - b) as f64).powi(2);
        n += (*b as f64).powi(2);
    }
    d.sqrt() / (n.sqrt() + 1e-6)
}

/// verify.Reputation.record's score moves: a verified call raises it a little, a mismatch cuts it
/// to a quarter. A score under the ban line routes nothing (verify.Verifier.trust: 0).
pub fn rescore(score: f64, ok: bool) -> f64 {
    let s = if ok {
        score + 0.02 * (1.0 - score)
    } else {
        score * 0.25
    };
    if s < BAN_BELOW {
        0.0
    } else {
        s
    }
}

/// One finished check.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub host: u32,
    pub expert: String,
    pub ok: bool,
    pub rows: usize,
    /// the relative error found (infinite for an unusable reply)
    pub error: f64,
}

impl Verdict {
    /// The shape the node reads back from `chat_mesh`.
    pub fn json(&self) -> Value {
        json!({"host": self.host, "expert": self.expert,
               "event": if self.ok { "ok" } else { "mismatch" }, "rows": self.rows,
               "error": if self.error.is_finite() { json!(self.error) } else { Value::Null }})
    }
}

/// verify.Verifier.stats, for what is checked here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub sampled: u64,
    pub checked: u64,
    pub ok: u64,
    pub mismatch: u64,
    pub skipped: u64,
    pub dropped: u64,
}

impl Stats {
    pub fn json(&self) -> Value {
        json!({"sampled": self.sampled, "checked": self.checked, "ok": self.ok,
               "mismatch": self.mismatch, "skipped": self.skipped, "dropped": self.dropped})
    }
}

/// Our own output of `layer`'s expert `e` on `rows` rows of `x`, in FP32.
pub type Reference =
    Arc<dyn Fn(usize, u32, &[f32], usize) -> Result<Vec<f32>, String> + Send + Sync>;

/// The checking thread of one model: sampled replies queue here (at most QUEUE waiting), each
/// verdict goes to `on_verdict`.
pub struct SpotChecks {
    tx: SyncSender<Check>,
    stats: Arc<Mutex<Stats>>,
}

impl SpotChecks {
    pub fn start(
        reference: Reference,
        stats: Arc<Mutex<Stats>>,
        on_verdict: Box<dyn Fn(Verdict) + Send>,
    ) -> Result<SpotChecks, String> {
        let (tx, rx) = sync_channel(QUEUE);
        let st = stats.clone();
        std::thread::Builder::new()
            .name("spot-checks".into())
            .spawn(move || work(rx, reference, st, on_verdict))
            .map_err(|e| format!("no thread for spot checks: {e}"))?;
        Ok(SpotChecks { tx, stats })
    }

    /// One sampled reply; dropped (and counted) when QUEUE are waiting already.
    pub fn offer(&self, c: Check) {
        let mut st = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        match self.tx.try_send(c) {
            Ok(()) => st.sampled += 1,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => st.dropped += 1,
        }
    }
}

/// The check of one reply: None when it can't be checked here (a ggml kernel, or no reference).
pub fn check(c: &Check, reference: &Reference) -> Option<Verdict> {
    let tol = tolerance(c.encoding, c.kernel)?;
    // the input the host computed on: our rows through its wire encoding
    let x = through(&c.x, c.encoding).ok()?;
    let want = reference(c.layer, c.e, &x, c.rows).ok()?;
    let error = answer_error(&want, &c.reply.data, c.reply.encoding, c.encoding);
    Some(Verdict {
        host: c.host,
        expert: c.expert.clone(),
        ok: error <= tol,
        rows: c.rows,
        error,
    })
}

fn work(
    rx: Receiver<Check>,
    reference: Reference,
    stats: Arc<Mutex<Stats>>,
    on_verdict: Box<dyn Fn(Verdict) + Send>,
) {
    while let Ok(c) = rx.recv() {
        let v = check(&c, &reference);
        {
            let mut st = stats.lock().unwrap_or_else(|p| p.into_inner());
            match &v {
                None => st.skipped += 1,
                Some(v) => {
                    st.checked += 1;
                    if v.ok {
                        st.ok += 1;
                    } else {
                        st.mismatch += 1;
                    }
                }
            }
        }
        if let Some(v) = v {
            on_verdict(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb;

    fn scale(x: &[f32], s: f32) -> Vec<f32> {
        x.iter().map(|v| v * s).collect()
    }

    fn reply(y: &[f32], enc: i32) -> pb::Tensor {
        pb::Tensor {
            data: quant::encode(y, enc).unwrap(),
            encoding: enc,
            shape: vec![1, y.len() as u32],
        }
    }

    fn checked(lie: f32, enc: i32, kernel: i32) -> Option<Verdict> {
        let x: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 17) as f32 - 8.0) / 8.0)
            .collect();
        // the expert: y = 2x (computed on what the wire made of x)
        let reference: Reference = Arc::new(|_, _, x: &[f32], _| Ok(scale(x, 2.0)));
        let seen = through(&x, enc).unwrap();
        let mut y = scale(&seen, 2.0);
        y[3] += lie;
        let c = Check {
            host: 9,
            expert: "L1.E2".into(),
            layer: 1,
            e: 2,
            x,
            rows: 1,
            encoding: enc,
            kernel,
            reply: reply(&y, enc),
        };
        check(&c, &reference)
    }

    #[test]
    fn honest_answers_pass_and_a_tampered_one_does_not() {
        for enc in [quant::FP32, quant::FP16] {
            let v = checked(0.0, enc, K_FP32).unwrap();
            assert!(v.ok && v.error < 1e-3, "{v:?}");
            let v = checked(1.5, enc, K_FP32).unwrap();
            assert!(!v.ok, "{v:?}");
        }
        // a reply in another encoding than was sent is a mismatch
        let x = vec![1f32; 8];
        let r = reply(&x, quant::FP16);
        assert!(answer_error(&x, &r.data, quant::FP16, quant::FP32).is_infinite());
        // a ggml kernel's answer is not checked against FP32
        assert!(checked(0.0, quant::FP32, 5).is_none());
        assert_eq!(tolerance(quant::FP16, K_UNKNOWN), Some(1.7e-2));
    }

    #[test]
    fn scores_rise_slowly_and_fall_hard() {
        let up = rescore(START, true);
        assert!(up > START && up < START + 0.02);
        assert_eq!(rescore(0.8, false), 0.2);
        assert_eq!(rescore(0.05, false), 0.0, "under the ban line: no traffic");
    }

    #[test]
    fn the_worker_checks_queued_replies() {
        let reference: Reference = Arc::new(|_, _, x: &[f32], _| Ok(scale(x, 2.0)));
        let stats = Arc::new(Mutex::new(Stats::default()));
        let (vtx, vrx) = std::sync::mpsc::channel();
        let sc = SpotChecks::start(
            reference,
            stats.clone(),
            Box::new(move |v| {
                let _ = vtx.send(v);
            }),
        )
        .unwrap();
        let x = vec![0.5f32; 16];
        for lie in [0.0f32, 3.0] {
            let mut y = scale(&x, 2.0);
            y[0] += lie;
            sc.offer(Check {
                host: 4,
                expert: "L0.E0".into(),
                layer: 0,
                e: 0,
                x: x.clone(),
                rows: 1,
                encoding: quant::FP32,
                kernel: K_FP32,
                reply: reply(&y, quant::FP32),
            });
        }
        let a = vrx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        let b = vrx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        assert!(a.ok && !b.ok);
        assert_eq!(b.json()["event"], "mismatch");
        let st = stats.lock().unwrap().clone();
        assert_eq!((st.sampled, st.checked, st.ok, st.mismatch), (2, 2, 1, 1));
    }
}
