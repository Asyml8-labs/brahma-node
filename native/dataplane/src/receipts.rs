// SPDX-License-Identifier: AGPL-3.0-only
//! Signed work receipts, a Merkle-batched hash-chained work log, mirrors and reward accounting
//! (ported from brahma/receipts.py; the receipts, batch lines and log files are byte for byte the
//! ones it wrote). federation.md, "The work record".
//!
//! * **Meter.** The token node counts work other nodes did for it: expert rows from
//!   `DispatchExpertBatch`, attention and neuron-group rows from `VertexBlock`. The token loop
//!   counts in the Python node (a few dict updates per call, no I/O) and hands its counts here
//!   every second (control op `receipts_work`), with the rows spot checks verified. Nothing is
//!   signed, hashed or written per token.
//! * **Receipts (once a period, a minute).** For each (worker, model) seen in the period this node
//!   signs one receipt with its Ed25519 node key: worker node id and key (when known), model, time
//!   window, calls, rows per kind, verified rows per kind, the vertices touched (a capped list plus
//!   a digest of the full set) and the compute weight of one row of each kind (`row_weights`).
//! * **Merkle batch.** The period's receipts are leaves of an RFC 6962 Merkle tree. The batch
//!   header {seq, prev, issuer, window, count, root} is signed too, and `prev` is the root of the
//!   batch before it, so the log is a hash chain. Verifiers can add co-signatures over the same
//!   header (`cosign`); nothing in the mesh asks them to yet. Inclusion proofs (`proof_for`,
//!   `verify_proof`) let a worker prove one receipt without the rest of the batch.
//! * **Log.** One canonical JSON line per batch, appended to `<node dir>/receipts/log.jsonl`
//!   (0600). `verify_chain` checks every signature, every Merkle root and the chain, so an edited,
//!   reordered, inserted or deleted batch is caught. Cutting batches off the end is caught only
//!   against a copy (a mirror holds one): a log alone cannot prove it is complete.
//! * **Publishing.** Off by default. With `receipts_publish` the ports serve the log, page by
//!   page, to members (Control `receipts_log`: any LAN caller, a federated caller with a session).
//!   `receipts_mirror` pulls the logs of the node ids the node lists, over client.rs channels,
//!   verifying each page before it is stored under `receipts/mirrors/<issuer key>.jsonl`.
//! * **Accounting only.** credits = sum over receipts and kinds of verified_rows x kflop_per_row /
//!   1e6, i.e. verified GFLOP. No payouts, no token, no money movement; payouts need legal review.
//!
//! Control ops (control.rs): `receipts` (start, from the node's settings), `receipts_work`,
//! `receipts_mirror` `{peers}` and `receipts_operator` (the /operator page's data). `brahma
//! receipts list|verify|export` reads logs offline through `brahma-expertd receipts` (`cli`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::canon::{canon, truthy};
use crate::client::{DataPlane, Trust, SESSION_HEADER, VIA_HEADER};
use crate::discovery::now_s;
use crate::federation::pystr;
use crate::lanmesh::{valid_key, verify, Identity};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::{Engine, Listener};

pub const VERSION: i64 = 1;
pub const RECEIPT_CONTEXT: &[u8] = b"brahma-receipt-v1|";
pub const BATCH_CONTEXT: &[u8] = b"brahma-receipt-batch-v1|";
pub const COSIGN_CONTEXT: &[u8] = b"brahma-receipt-cosign-v1|";
pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
/// receipts are batched per period, never per token
pub const PERIOD_S: f64 = 60.0;
/// ids written into a receipt; the digest covers the rest
pub const MAX_LISTED_VERTICES: usize = 64;
/// ids remembered per (worker, model, period)
pub const MAX_TRACKED_VERTICES: usize = 4096;
pub const MAX_RECEIPTS_PER_BATCH: usize = 4096;
/// one batch line
pub const MAX_LINE_BYTES: usize = 1 << 20;
/// batches per receipts_log reply
pub const PAGE_BATCHES: usize = 32;
/// bytes per receipts_log reply
pub const PAGE_BYTES: usize = 1 << 20;
/// per mirrored issuer
pub const MIRROR_MAX_BYTES: u64 = 64 << 20;
/// a receipts_log reply is refused unparsed above this
pub const MAX_PAGE_WIRE_BYTES: usize = 4 * MAX_LINE_BYTES;
/// receipts per line, leaving room for the header
pub const BATCH_RECEIPT_BYTES: usize = MAX_LINE_BYTES - (16 << 10);
/// how long one receipts_log page may take to arrive
pub const PAGE_TIMEOUT: Duration = Duration::from_secs(20);
/// a log view re-reads the bytes it already checked at most this often (LogView)
pub const RECHECK: Duration = Duration::from_secs(600);
pub const NOTICE: &str =
    "Accounting only: no payouts, no token, no money movement. Payouts need legal review.";
pub const FORMULA: &str = "credits = sum over receipts and kinds of verified_rows[kind] x kflop_per_row[kind] / 1e6 (verified GFLOP); unverified rows earn 0";

fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn ctx(context: &[u8], v: &Value) -> Vec<u8> {
    let mut m = context.to_vec();
    m.extend(canon(v));
    m
}

/// Python's round(x, n).
fn round_to(x: f64, n: i32) -> f64 {
    let p = 10f64.powi(n);
    (x * p).round() / p
}

/// A non-negative JSON integer.
fn count(v: Option<&Value>) -> Option<u64> {
    v.and_then(Value::as_u64)
}

// -- weights: the compute one row of each kind of work costs ---------------------------------

/// kFLOP per row, from the architecture (multiply-adds count 2): `{hidden, head_dim, heads,
/// kv_heads, ffn, neuron_group}`. An estimate of the matmuls only: attention scores over the
/// cache and norms are left out. Empty without an architecture.
pub fn row_weights(arch: &Value) -> BTreeMap<String, u64> {
    let f = |k: &str| arch.get(k).and_then(Value::as_u64);
    let mut w = BTreeMap::new();
    if let (Some(h), Some(hd), Some(heads), Some(kv), Some(ffn), Some(group)) = (
        f("hidden"),
        f("head_dim"),
        f("heads"),
        f("kv_heads"),
        f("ffn"),
        f("neuron_group"),
    ) {
        let rep = (heads / kv.max(1)).max(1);
        w.insert("expert".into(), 6 * h * ffn / 1000); // gate, up, down
        w.insert("neurons".into(), 6 * h * group / 1000); // one neuron group
        w.insert("attn".into(), 2 * h * hd * (2 * rep + 2) / 1000); // one KV group: q, k, v, o
    }
    w
}

// -- the meter --------------------------------------------------------------------------------

/// One (worker, model)'s work in the current period.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub t0: i64,
    pub t1: i64,
    pub calls: u64,
    pub rows: BTreeMap<String, u64>,
    pub verified: BTreeMap<String, u64>,
    pub vertices: BTreeSet<String>,
    pub more: bool,
}

/// Work per (worker, model) for the current period. No I/O.
#[derive(Default)]
pub struct Meter {
    cur: BTreeMap<(i64, String), Tally>,
}

impl Meter {
    fn tally(&mut self, worker: i64, model: &str, now: i64) -> &mut Tally {
        let t = self
            .cur
            .entry((worker, model.to_string()))
            .or_insert_with(|| Tally {
                t0: now,
                t1: now,
                ..Tally::default()
            });
        t.t1 = now;
        t
    }

    /// `calls` calls that returned `rows` rows of `kind`, touching `vertices`.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'a>(
        &mut self,
        worker: i64,
        model: &str,
        kind: &str,
        vertices: impl IntoIterator<Item = &'a str>,
        rows: u64,
        calls: u64,
        now: i64,
    ) {
        let t = self.tally(worker, model, now);
        t.calls += calls;
        *t.rows.entry(kind.to_string()).or_insert(0) += rows;
        for v in vertices {
            if t.vertices.len() < MAX_TRACKED_VERTICES {
                t.vertices.insert(v.to_string());
            } else {
                t.more = true;
                break;
            }
        }
    }

    /// Rows of this period's work that a spot check recomputed and matched.
    pub fn verified(&mut self, worker: i64, model: &str, kind: &str, rows: u64, now: i64) {
        let t = self.tally(worker, model, now);
        *t.verified.entry(kind.to_string()).or_insert(0) += rows;
    }

    pub fn take(&mut self) -> BTreeMap<(i64, String), Tally> {
        std::mem::take(&mut self.cur)
    }

    pub fn snapshot(&self) -> Vec<Value> {
        self.cur
            .iter()
            .map(|((w, m), t)| {
                json!({"worker": w, "model": m, "calls": t.calls, "rows": t.rows,
                       "verified": t.verified, "vertices": t.vertices.len(),
                       "window": [t.t0, t.t1]})
            })
            .collect()
    }
}

// -- receipts ---------------------------------------------------------------------------------

/// One signed receipt for `tally`, in batch `batch`.
#[allow(clippy::too_many_arguments)]
pub fn make_receipt(
    ident: &Identity,
    issuer_node: i64,
    worker: i64,
    worker_key: Option<&str>,
    model: &str,
    tally: &Tally,
    weights: &BTreeMap<String, u64>,
    batch: i64,
) -> Value {
    let ids: Vec<&str> = tally.vertices.iter().map(String::as_str).collect();
    let verified: Map<String, Value> = tally
        .verified
        .iter()
        .map(|(k, v)| {
            let rows = tally.rows.get(k).copied().unwrap_or(0);
            (k.clone(), json!((*v).min(rows)))
        })
        .collect();
    let kflop: Map<String, Value> = tally
        .rows
        .keys()
        .map(|k| (k.clone(), json!(weights.get(k).copied().unwrap_or(0))))
        .collect();
    let body = json!({
        "v": VERSION, "issuer": ident.key, "issuer_node": issuer_node, "batch": batch,
        "worker": {"node": worker, "key": worker_key}, "model": model,
        "window": [tally.t0, tally.t1], "calls": tally.calls, "rows": tally.rows,
        "verified": verified,
        "vertices": {"count": ids.len(), "more": tally.more,
                     "ids": &ids[..ids.len().min(MAX_LISTED_VERTICES)],
                     "digest": hex::encode(sha(ids.join("\n").as_bytes()))},
        "kflop_per_row": kflop,
    });
    let sig = ident.sign(&ctx(RECEIPT_CONTEXT, &body));
    json!({"body": body, "sig": sig})
}

/// The receipt's body if its signature and fields check.
pub fn verify_receipt(r: &Value) -> Result<&Map<String, Value>, String> {
    let (Some(body), Some(sig)) = (
        r.get("body").and_then(Value::as_object),
        r.get("sig").and_then(Value::as_str),
    ) else {
        return Err("malformed receipt".into());
    };
    let issuer = body.get("issuer").and_then(Value::as_str).unwrap_or("");
    if body.get("v") != Some(&json!(VERSION)) || !valid_key(issuer) {
        return Err("unknown receipt version or issuer".into());
    }
    if !verify(issuer, sig, &ctx(RECEIPT_CONTEXT, &r["body"])) {
        return Err("receipt signature does not verify".into());
    }
    let malformed = || "malformed receipt body".to_string();
    let w = body.get("worker").and_then(Value::as_object);
    let rows = body.get("rows").and_then(Value::as_object);
    let ver = body.get("verified").and_then(Value::as_object);
    let win = body.get("window").and_then(Value::as_array);
    let kflop = body.get("kflop_per_row").and_then(Value::as_object);
    let (Some(w), Some(rows), Some(ver), Some(win), Some(kflop)) = (w, rows, ver, win, kflop)
    else {
        return Err(malformed());
    };
    if w.get("node").and_then(Value::as_i64).is_none() {
        return Err(malformed());
    }
    match w.get("key") {
        None | Some(Value::Null) => {}
        Some(k) if k.as_str().is_some_and(valid_key) => {}
        Some(_) => return Err("worker key is not a public key".into()),
    }
    let model_ok = body
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(|m| m.chars().count() <= 200);
    let window_ok = win.len() == 2
        && match (win[0].as_i64(), win[1].as_i64()) {
            (Some(a), Some(b)) => a <= b,
            _ => false,
        };
    let ids_ok = body
        .get("vertices")
        .and_then(|v| v.get("ids"))
        .and_then(Value::as_array)
        .is_some_and(|ids| ids.len() <= MAX_LISTED_VERTICES);
    if !(model_ok && window_ok && ids_ok) {
        return Err(malformed());
    }
    for d in [rows, ver, kflop] {
        if !d.values().all(|v| v.as_u64().is_some()) {
            return Err("receipt counts must be non-negative integers".into());
        }
    }
    if ver
        .iter()
        .any(|(k, v)| v.as_u64() > Some(count(rows.get(k)).unwrap_or(0)))
    {
        return Err("receipt claims more verified rows than rows".into());
    }
    Ok(body)
}

// -- Merkle tree (RFC 6962 / 9162) --------------------------------------------------------------

pub fn leaf_hash(receipt: &Value) -> [u8; 32] {
    let mut m = vec![0u8];
    m.extend(canon(receipt));
    sha(&m)
}

fn node(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut m = Vec::with_capacity(65);
    m.push(1u8);
    m.extend_from_slice(l);
    m.extend_from_slice(r);
    sha(&m)
}

fn split(n: usize) -> usize {
    let mut k = 1;
    while k * 2 < n {
        k *= 2;
    }
    k
}

pub fn merkle_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    match leaves.len() {
        0 => sha(b""),
        1 => leaves[0],
        n => {
            let k = split(n);
            node(&merkle_root(&leaves[..k]), &merkle_root(&leaves[k..]))
        }
    }
}

/// The audit path of leaf `m`; None when `m` is out of range.
pub fn inclusion_proof(leaves: &[[u8; 32]], m: usize) -> Option<Vec<[u8; 32]>> {
    let n = leaves.len();
    if m >= n {
        return None;
    }
    if n == 1 {
        return Some(Vec::new());
    }
    let k = split(n);
    Some(if m < k {
        let mut p = inclusion_proof(&leaves[..k], m)?;
        p.push(merkle_root(&leaves[k..]));
        p
    } else {
        let mut p = inclusion_proof(&leaves[k..], m - k)?;
        p.push(merkle_root(&leaves[..k]));
        p
    })
}

/// RFC 9162 section 2.1.3.2.
pub fn verify_inclusion(
    leaf: &[u8; 32],
    index: u64,
    size: u64,
    proof: &[[u8; 32]],
    root: &[u8; 32],
) -> bool {
    if index >= size {
        return false;
    }
    let (mut fn_, mut sn, mut r) = (index, size - 1, *leaf);
    for p in proof {
        if sn == 0 {
            return false;
        }
        if fn_ & 1 == 1 || fn_ == sn {
            r = node(p, &r);
            if fn_ & 1 == 0 {
                while fn_ & 1 == 0 && fn_ != 0 {
                    fn_ >>= 1;
                    sn >>= 1;
                }
            }
        } else {
            r = node(&r, p);
        }
        fn_ >>= 1;
        sn >>= 1;
    }
    sn == 0 && r == *root
}

fn leaves(batch: &Value) -> Vec<[u8; 32]> {
    batch["receipts"]
        .as_array()
        .map(|rs| rs.iter().map(leaf_hash).collect())
        .unwrap_or_default()
}

/// An inclusion proof a worker can keep: its receipt, the signed header and the path.
pub fn proof_for(batch: &Value, index: usize) -> Option<Value> {
    let path = inclusion_proof(&leaves(batch), index)?;
    Some(
        json!({"receipt": batch["receipts"][index], "index": index, "header": batch["header"],
                "sig": batch["sig"], "path": path.iter().map(hex::encode).collect::<Vec<_>>()}),
    )
}

fn hash32(s: &str) -> Option<[u8; 32]> {
    hex::decode(s).ok()?.try_into().ok()
}

pub fn verify_proof(p: &Value) -> bool {
    let h = &p["header"];
    let issuer = h["issuer"].as_str().unwrap_or("");
    if !verify(
        issuer,
        p["sig"].as_str().unwrap_or(""),
        &ctx(BATCH_CONTEXT, h),
    ) {
        return false;
    }
    match verify_receipt(&p["receipt"]) {
        Ok(body) if body.get("issuer") == Some(&h["issuer"]) => {}
        _ => return false,
    }
    let path: Option<Vec<[u8; 32]>> = p["path"]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_str().and_then(hash32)).collect())
        .unwrap_or(None);
    match (
        path,
        p["index"].as_u64(),
        h["count"].as_u64(),
        h["root"].as_str().and_then(hash32),
    ) {
        (Some(path), Some(i), Some(n), Some(root)) => {
            verify_inclusion(&leaf_hash(&p["receipt"]), i, n, &path, &root)
        }
        _ => false,
    }
}

// -- batches and the chain --------------------------------------------------------------------

pub fn make_batch(
    ident: &Identity,
    issuer_node: i64,
    seq: i64,
    prev: &str,
    receipts: Vec<Value>,
) -> Value {
    let windows = receipts.iter().map(|r| {
        let w = &r["body"]["window"];
        (w[0].as_i64().unwrap_or(0), w[1].as_i64().unwrap_or(0))
    });
    let lo = windows.clone().map(|w| w.0).min().unwrap_or(0);
    let hi = windows.map(|w| w.1).max().unwrap_or(0);
    let root = hex::encode(merkle_root(
        &receipts.iter().map(leaf_hash).collect::<Vec<_>>(),
    ));
    let header = json!({"v": VERSION, "seq": seq, "prev": prev, "issuer": ident.key,
                        "issuer_node": issuer_node, "window": [lo, hi], "count": receipts.len(),
                        "root": root});
    let sig = ident.sign(&ctx(BATCH_CONTEXT, &header));
    json!({"header": header, "sig": sig, "cosigs": [], "receipts": receipts})
}

/// A verifier's signature over a batch header it has checked.
pub fn cosign(batch: &mut Value, verifier: &Identity) {
    let sig = verifier.sign(&ctx(COSIGN_CONTEXT, &batch["header"]));
    let c = json!({"key": verifier.key, "sig": sig});
    match batch.get_mut("cosigs").and_then(Value::as_array_mut) {
        Some(a) => a.push(c),
        None => batch["cosigs"] = json!([c]),
    }
}

/// Errors in one batch on its own (signatures, Merkle root, receipt issuers); empty if none.
pub fn check_batch(b: &Value) -> Vec<String> {
    let (Some(h), Some(receipts)) = (
        b.get("header").and_then(Value::as_object),
        b.get("receipts").and_then(Value::as_array),
    ) else {
        return vec!["malformed batch".into()];
    };
    let issuer = h.get("issuer").and_then(Value::as_str).unwrap_or("");
    if h.get("v") != Some(&json!(VERSION)) || !valid_key(issuer) {
        return vec!["unknown batch version or issuer".into()];
    }
    let seq = pystr(h.get("seq"));
    let sig = pystr(b.get("sig"));
    if !verify(issuer, &sig, &ctx(BATCH_CONTEXT, &b["header"])) {
        return vec![format!("batch {seq}: header signature does not verify")];
    }
    let mut errs = Vec::new();
    if receipts.is_empty()
        || receipts.len() > MAX_RECEIPTS_PER_BATCH
        || count(h.get("count")) != Some(receipts.len() as u64)
    {
        errs.push(format!(
            "batch {seq}: receipt count does not match the header"
        ));
    }
    for (i, r) in receipts.iter().enumerate() {
        match verify_receipt(r) {
            Err(e) => errs.push(format!("batch {seq} receipt {i}: {e}")),
            Ok(body) => {
                if body.get("issuer") != h.get("issuer") || body.get("batch") != h.get("seq") {
                    errs.push(format!(
                        "batch {seq} receipt {i}: signed by another issuer or for another batch"
                    ));
                }
            }
        }
    }
    let root = hex::encode(merkle_root(
        &receipts.iter().map(leaf_hash).collect::<Vec<_>>(),
    ));
    if h.get("root").and_then(Value::as_str) != Some(root.as_str()) {
        errs.push(format!(
            "batch {seq}: Merkle root does not match its receipts"
        ));
    }
    let cosign_ok = |c: &Value| {
        let key = c.get("key").and_then(Value::as_str).unwrap_or("");
        valid_key(key)
            && verify(
                key,
                &pystr(c.get("sig")),
                &ctx(COSIGN_CONTEXT, &b["header"]),
            )
    };
    match b.get("cosigs") {
        Some(Value::Array(cs)) => {
            for _ in cs.iter().filter(|c| !cosign_ok(c)) {
                errs.push(format!("batch {seq}: a co-signature does not verify"));
            }
        }
        c if truthy(c) => errs.push(format!("batch {seq}: a co-signature does not verify")),
        _ => {}
    }
    errs
}

/// Checks a log one batch at a time: each batch, and that seq counts up by one and `prev` names
/// the root of the batch before it. `verify_chain` and the incremental `LogView` share it.
pub struct ChainChecker {
    pub issuer: Option<String>,
    seq: i64,
    prev: String,
    max_errors: usize,
    pub errors: Vec<String>,
    n: usize,
    receipts: usize,
    /// malformed batch or too many errors: stop checking
    pub stopped: bool,
}

impl ChainChecker {
    pub fn new(issuer: Option<&str>, start: (i64, &str), max_errors: usize) -> ChainChecker {
        ChainChecker {
            issuer: issuer.map(str::to_string),
            seq: start.0,
            prev: start.1.to_string(),
            max_errors,
            errors: Vec::new(),
            n: 0,
            receipts: 0,
            stopped: false,
        }
    }

    /// Check one more batch; false once the log has stopped verifying.
    pub fn feed(&mut self, b: &Value) -> bool {
        if self.stopped {
            return false;
        }
        self.n += 1;
        let mut errs = check_batch(b);
        let Some(h) = b.get("header").filter(|h| h.is_object()) else {
            self.errors
                .push(format!("line {}: malformed batch", self.n));
            self.stopped = true;
            return false;
        };
        let seq = pystr(h.get("seq"));
        let issuer = h.get("issuer").and_then(Value::as_str);
        if self.issuer.is_none() {
            self.issuer = issuer.map(str::to_string);
        }
        if issuer != self.issuer.as_deref() {
            errs.push(format!("batch {seq}: issuer changed within the log"));
        }
        if h.get("seq") != Some(&json!(self.seq + 1)) {
            errs.push(format!(
                "batch {seq}: expected seq {} (a batch is missing or out of order)",
                self.seq + 1
            ));
        }
        if h.get("prev").and_then(Value::as_str) != Some(self.prev.as_str()) {
            errs.push(format!(
                "batch {seq}: prev does not match the root of the batch before it"
            ));
        }
        self.errors.extend(errs);
        self.seq = h.get("seq").and_then(Value::as_i64).unwrap_or(self.seq + 1);
        self.prev = pystr(h.get("root"));
        self.receipts += b["receipts"].as_array().map_or(0, Vec::len);
        if self.errors.len() >= self.max_errors {
            self.stopped = true;
        }
        self.errors.is_empty()
    }

    pub fn head(&self) -> (i64, &str) {
        (self.seq, &self.prev)
    }

    pub fn result(&self) -> Value {
        json!({"ok": self.errors.is_empty(), "batches": self.n, "receipts": self.receipts,
               "issuer": self.issuer, "head": {"seq": self.seq, "root": self.prev},
               "errors": &self.errors[..self.errors.len().min(self.max_errors)]})
    }
}

/// Check a whole log. Catches edits, reordering, insertions and deletions inside the log.
pub fn verify_chain<'a>(
    batches: impl IntoIterator<Item = &'a Value>,
    issuer: Option<&str>,
    start: (i64, &str),
) -> Value {
    let mut c = ChainChecker::new(issuer, start, 20);
    for b in batches {
        c.feed(b);
        if c.stopped {
            break;
        }
    }
    c.result()
}

/// Read one line of at most `max` bytes (the newline included), as Python's readline(max).
fn read_line(f: &mut impl BufRead, max: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    f.by_ref().take(max as u64).read_until(b'\n', &mut buf)?;
    Ok(buf)
}

fn parse_line(line: &[u8]) -> Value {
    serde_json::from_slice(line).unwrap_or_else(|_| json!({}))
}

/// Every batch in a log file; a line that is not JSON is returned as {} so verification fails.
pub fn read_log(path: &Path) -> Vec<Value> {
    let Ok(f) = File::open(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut r = BufReader::new(f);
    let mut line = Vec::new();
    loop {
        line.clear();
        match r.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        out.push(if line.len() <= MAX_LINE_BYTES {
            parse_line(&line)
        } else {
            json!({})
        });
    }
    out
}

pub fn verify_file(path: &Path, issuer: Option<&str>) -> Value {
    let mut r = verify_chain(&read_log(path), issuer, (-1, GENESIS));
    r["path"] = json!(path.display().to_string());
    r
}

// -- accounting -------------------------------------------------------------------------------

pub fn operator_id(body: &Value) -> String {
    let w = &body["worker"];
    match w["key"].as_str().filter(|k| !k.is_empty()) {
        Some(k) => k.to_string(),
        None => format!("node:{}", w["node"]),
    }
}

#[derive(Default)]
struct OpTotals {
    node: Value,
    receipts: u64,
    rows: u64,
    verified_rows: u64,
    gflop: f64,
    verified_gflop: f64,
    issuers: BTreeSet<String>,
    models: BTreeSet<String>,
}

/// Which receipts a ledger counts (the work-for-others view keeps the ones naming this node).
type Keep = Box<dyn Fn(&Value) -> bool + Send>;

/// Credits per operator, added to one (already verified) batch at a time. Accounting only.
#[derive(Default)]
pub struct Ledger {
    ops: BTreeMap<String, OpTotals>,
    seen: HashSet<String>,
}

impl Ledger {
    pub fn add(&mut self, b: &Value, keep: Option<&Keep>) {
        for r in b["receipts"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let sig = pystr(r.get("sig"));
            let body = &r["body"];
            if self.seen.contains(&sig) || keep.is_some_and(|k| !k(body)) {
                continue;
            }
            self.seen.insert(sig);
            let o = self
                .ops
                .entry(operator_id(body))
                .or_insert_with(|| OpTotals {
                    node: body["worker"]["node"].clone(),
                    ..OpTotals::default()
                });
            o.receipts += 1;
            o.issuers.insert(pystr(body.get("issuer")));
            o.models.insert(pystr(body.get("model")));
            let empty = Map::new();
            let kflop = body["kflop_per_row"].as_object().unwrap_or(&empty);
            let verified = body["verified"].as_object().unwrap_or(&empty);
            for (kind, rows) in body["rows"].as_object().unwrap_or(&empty) {
                let rows = rows.as_u64().unwrap_or(0);
                let w = count(kflop.get(kind)).unwrap_or(0);
                let v = count(verified.get(kind)).unwrap_or(0);
                o.rows += rows;
                o.verified_rows += v;
                o.gflop += (rows as u128 * w as u128) as f64 / 1e6;
                o.verified_gflop += (v as u128 * w as u128) as f64 / 1e6;
            }
        }
    }

    pub fn result(&self) -> Value {
        let mut ops = Map::new();
        let mut total = 0.0;
        for (k, o) in &self.ops {
            let credits = round_to(o.verified_gflop, 6);
            total += credits;
            let share = if o.rows > 0 {
                round_to(o.verified_rows as f64 / o.rows as f64, 4)
            } else {
                0.0
            };
            ops.insert(
                k.clone(),
                json!({"node": o.node, "receipts": o.receipts, "rows": o.rows,
                       "verified_rows": o.verified_rows, "gflop": round_to(o.gflop, 6),
                       "verified_gflop": credits, "issuers": o.issuers, "models": o.models,
                       "verified_share": share, "credits": credits}),
            );
        }
        json!({"notice": NOTICE, "formula": FORMULA, "operators": ops,
               "total_credits": round_to(total, 6)})
    }
}

/// Credits per operator from (already verified) batches. Accounting only.
pub fn account<'a>(batches: impl IntoIterator<Item = &'a Value>) -> Value {
    let mut led = Ledger::default();
    for b in batches {
        led.add(b, None);
    }
    led.result()
}

#[cfg(unix)]
fn inode(m: &std::fs::Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::ino(m)
}

#[cfg(not(unix))]
fn inode(_: &std::fs::Metadata) -> u64 {
    0
}

/// A log file verified and accounted incrementally: each refresh reads only the bytes appended
/// since the last one, so the operator page costs O(new batches), not O(log). The file is
/// re-verified from the start when it shrinks, is replaced, or the bytes already checked no longer
/// hash the same (checked at most every `recheck`; `brahma receipts verify` reads the whole file).
pub struct LogView {
    path: PathBuf,
    issuer: Option<String>,
    keep: Option<Keep>,
    pos: u64,
    ino: Option<u64>,
    prefix: Sha256,
    chain: ChainChecker,
    ledger: Ledger,
    checked_at: Instant,
    pub recheck: Duration,
}

impl LogView {
    pub fn new(path: PathBuf, issuer: Option<&str>, keep: Option<Keep>) -> LogView {
        LogView {
            path,
            issuer: issuer.map(str::to_string),
            keep,
            pos: 0,
            ino: None,
            prefix: Sha256::new(),
            chain: ChainChecker::new(issuer, (-1, GENESIS), 20),
            ledger: Ledger::default(),
            checked_at: Instant::now(),
            recheck: RECHECK,
        }
    }

    fn reset(&mut self, ino: Option<u64>) {
        self.pos = 0;
        self.ino = ino;
        self.prefix = Sha256::new();
        self.chain = ChainChecker::new(self.issuer.as_deref(), (-1, GENESIS), 20);
        self.ledger = Ledger::default();
        self.checked_at = Instant::now();
    }

    fn prefix_changed(&self) -> std::io::Result<bool> {
        let mut h = Sha256::new();
        let mut f = File::open(&self.path)?.take(self.pos);
        let n = std::io::copy(&mut f, &mut h)?;
        Ok(n != self.pos || h.finalize() != self.prefix.clone().finalize())
    }

    pub fn refresh(&mut self) -> &mut LogView {
        let Ok(st) = std::fs::metadata(&self.path) else {
            self.reset(None);
            return self;
        };
        let ino = Some(inode(&st));
        if ino != self.ino || st.len() < self.pos {
            self.reset(ino);
        } else if self.pos > 0 && self.checked_at.elapsed() >= self.recheck {
            if self.prefix_changed().unwrap_or(true) {
                log::warn!(
                    "receipts: {} changed in place; verifying it again from the start",
                    self.path.display()
                );
                self.reset(ino);
            }
            self.checked_at = Instant::now();
        }
        if st.len() == self.pos {
            return self;
        }
        let Ok(mut f) = File::open(&self.path) else {
            return self;
        };
        if f.seek(SeekFrom::Start(self.pos)).is_err() {
            return self;
        }
        let mut r = BufReader::new(f);
        while let Ok(line) = read_line(&mut r, MAX_LINE_BYTES + 1) {
            if line.last() != Some(&b'\n') {
                // end of file, a partial write, or an over-long line
                if line.len() > MAX_LINE_BYTES {
                    self.chain.feed(&json!({}));
                }
                break;
            }
            self.pos += line.len() as u64;
            self.prefix.update(&line);
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let b = parse_line(&line);
            if self.chain.feed(&b) {
                self.ledger.add(&b, self.keep.as_ref());
            } else if self.chain.stopped {
                break; // nothing after a broken line is checked
            }
        }
        self
    }

    pub fn verify(&self) -> Value {
        self.chain.result()
    }

    /// Credits from this log, or none at all when it does not verify.
    pub fn accounting(&self) -> Value {
        if self.chain.errors.is_empty() {
            self.ledger.result()
        } else {
            Ledger::default().result()
        }
    }
}

// -- the log file -----------------------------------------------------------------------------

/// The append-only log file, with a byte offset per line so pages are served by seek.
pub struct WorkLog {
    pub path: PathBuf,
    pub offsets: Vec<u64>,
    pub head: (i64, String),
    pub size: u64,
}

impl WorkLog {
    pub fn open(path: PathBuf) -> std::io::Result<WorkLog> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut wl = WorkLog {
            path,
            offsets: Vec::new(),
            head: (-1, GENESIS.to_string()),
            size: 0,
        };
        wl.load()?;
        Ok(wl)
    }

    /// Index every complete line. Only a last line without its newline (a write cut short by a
    /// crash) is removed. A complete line that does not parse keeps its place in the index, so
    /// seq i stays line i and verification reports it instead of it vanishing.
    fn load(&mut self) -> std::io::Result<()> {
        let f = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let end = f.metadata()?.len();
        let mut r = BufReader::new(f);
        let mut pos = 0u64;
        let mut line = Vec::new();
        loop {
            line.clear();
            if r.read_until(b'\n', &mut line)? == 0 || line.last() != Some(&b'\n') {
                break; // the end, or the partial tail truncated below
            }
            self.offsets.push(pos);
            let h = &parse_line(&line)["header"];
            match (h["seq"].as_i64(), h.get("root")) {
                (Some(seq), Some(root)) => self.head = (seq, pystr(Some(root))),
                _ => log::warn!(
                    "receipts: unreadable line at byte {pos} of {} (kept; verify reports it)",
                    self.path.display()
                ),
            }
            pos += line.len() as u64;
        }
        if pos < end {
            log::warn!(
                "receipts: dropping {} bytes of partial write at the end of {}",
                end - pos,
                self.path.display()
            );
            OpenOptions::new()
                .write(true)
                .open(&self.path)?
                .set_len(pos)?;
        }
        self.size = pos;
        Ok(())
    }

    /// Append already-encoded batch lines with one write and one fsync.
    pub fn append_lines(&mut self, lines: &[Vec<u8>], batches: &[Value]) -> std::io::Result<()> {
        let mut o = OpenOptions::new();
        o.append(true).create(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let mut f = o.open(&self.path)?;
        let mut pos = f.seek(SeekFrom::End(0))?;
        f.write_all(&lines.concat())?;
        f.sync_all()?;
        for l in lines {
            self.offsets.push(pos);
            pos += l.len() as u64;
        }
        self.size = pos;
        if let Some(h) = batches.last().map(|b| &b["header"]) {
            self.head = (h["seq"].as_i64().unwrap_or(-1), pystr(h.get("root")));
        }
        Ok(())
    }

    /// Batches with seq > after (seq i is line i), at most `limit` and about `max_bytes`. A line
    /// that does not parse is served as {} so the reader's verification reports it.
    pub fn page(&self, after: i64, limit: usize, max_bytes: usize) -> std::io::Result<Vec<Value>> {
        let start = (after + 1).max(0) as usize;
        let mut out = Vec::new();
        if start >= self.offsets.len() {
            return Ok(out);
        }
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.offsets[start]))?;
        let mut r = BufReader::new(f);
        let mut size = 0;
        for _ in 0..limit.min(PAGE_BATCHES) {
            let line = read_line(&mut r, MAX_LINE_BYTES + 1)?;
            if line.is_empty() {
                break;
            }
            size += line.len();
            if !out.is_empty() && size > max_bytes {
                break;
            }
            out.push(if line.last() == Some(&b'\n') {
                parse_line(&line)
            } else {
                json!({})
            });
        }
        Ok(out)
    }
}

/// A receipts_log reply off the wire, refused before parsing when it is larger than any page an
/// honest node serves (PAGE_BYTES, or one line of up to MAX_LINE_BYTES, plus JSON spacing).
pub fn parse_page(raw: &str) -> Result<Value, String> {
    if raw.len() > MAX_PAGE_WIRE_BYTES {
        return Err(format!(
            "receipts page of {} bytes is over {MAX_PAGE_WIRE_BYTES} bytes",
            raw.len()
        ));
    }
    if raw.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

fn lock_err<T>(_: T) -> String {
    "a receipts lock is poisoned".into()
}

// -- the node's receipt book ------------------------------------------------------------------

/// How the book reaches a member whose log it mirrors (the node's route to it, as for any call).
#[derive(Clone, Debug, Default)]
pub struct Peer {
    pub node: i64,
    /// the member's node key, when the node knows it (federated): its log must be signed by it
    pub key: Option<String>,
    pub addr: String,
    /// a federated peer's pinned certificate (DER) and our session with it
    pub cert: Option<Vec<u8>>,
    pub session: Option<String>,
    /// a far peer reached through its leader's LAN port (gateway.py)
    pub via: Option<i64>,
    /// why the node has no route to it
    pub error: Option<String>,
}

impl Peer {
    pub fn from_json(v: &Value) -> Peer {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        Peer {
            node: v["node"].as_i64().unwrap_or(-1),
            key: s("key"),
            addr: s("addr").unwrap_or_default(),
            cert: s("cert").and_then(|c| hex::decode(c).ok()),
            session: s("session"),
            via: v["via"].as_i64(),
            error: s("error"),
        }
    }
}

/// What a node holds: the meter, its own log, the period task, serving and mirrors.
pub struct Book {
    pub ident: Identity,
    pub node_id: i64,
    pub weights: BTreeMap<String, u64>,
    pub publish: bool,
    pub dir: PathBuf,
    mirror_dir: PathBuf,
    meter: Mutex<Meter>,
    /// the latest node key the node told for each worker (receipts name it)
    keys: Mutex<HashMap<i64, Option<String>>>,
    log: Mutex<WorkLog>,
    started: f64,
    pub batches_written: Mutex<u64>,
    mirror_status: Mutex<BTreeMap<i64, Value>>,
    mirror_logs: Mutex<HashMap<PathBuf, Arc<Mutex<WorkLog>>>>,
    /// one mirror pass at a time
    mirroring: tokio::sync::Mutex<()>,
    views: Mutex<HashMap<PathBuf, LogView>>,
    own_view: Mutex<LogView>,
    mesh_key: Option<String>,
    client: OnceLock<Result<DataPlane, String>>,
    /// receipts per batch line (BATCH_RECEIPT_BYTES; smaller in tests)
    line_budget: usize,
}

impl Book {
    /// The book of the node `node_id` whose directory is `data_dir` (`receipts/` under it).
    pub fn open(
        ident: Identity,
        node_id: i64,
        data_dir: &Path,
        weights: BTreeMap<String, u64>,
        publish: bool,
        mesh_key: Option<String>,
    ) -> std::io::Result<Book> {
        let dir = data_dir.join("receipts");
        let log = WorkLog::open(dir.join("log.jsonl"))?;
        let own_view = LogView::new(log.path.clone(), Some(&ident.key), None);
        Ok(Book {
            ident,
            node_id,
            weights,
            publish,
            mirror_dir: dir.join("mirrors"),
            dir,
            meter: Mutex::new(Meter::default()),
            keys: Mutex::new(HashMap::new()),
            log: Mutex::new(log),
            started: now_s(),
            batches_written: Mutex::new(0),
            mirror_status: Mutex::new(BTreeMap::new()),
            mirror_logs: Mutex::new(HashMap::new()),
            mirroring: tokio::sync::Mutex::new(()),
            views: Mutex::new(HashMap::new()),
            own_view: Mutex::new(own_view),
            mesh_key,
            client: OnceLock::new(),
            line_budget: BATCH_RECEIPT_BYTES,
        })
    }

    pub fn log_path(&self) -> PathBuf {
        self.log.lock().unwrap().path.clone()
    }

    pub fn head(&self) -> (i64, String) {
        self.log.lock().unwrap().head.clone()
    }

    pub fn meter(&self) -> std::sync::MutexGuard<'_, Meter> {
        self.meter.lock().unwrap()
    }

    /// What the node's token loop counted since its last push (`receipts_work`): `work` entries
    /// `{worker, key, model, kind, calls, rows, vertices, more}` and `verified` entries `{worker,
    /// model, kind, rows}`.
    pub fn take_work(&self, req: &Value, now: i64) {
        let empty = Vec::new();
        let mut keys = self.keys.lock().unwrap();
        let mut m = self.meter.lock().unwrap();
        for w in req["work"].as_array().unwrap_or(&empty) {
            let (Some(worker), Some(model), Some(kind)) = (
                w["worker"].as_i64(),
                w["model"].as_str(),
                w["kind"].as_str(),
            ) else {
                continue;
            };
            keys.insert(
                worker,
                w["key"]
                    .as_str()
                    .filter(|k| valid_key(k))
                    .map(str::to_string),
            );
            let ids = w["vertices"].as_array().unwrap_or(&empty);
            m.record(
                worker,
                model,
                kind,
                ids.iter().filter_map(Value::as_str),
                w["rows"].as_u64().unwrap_or(0),
                w["calls"].as_u64().unwrap_or(1),
                now,
            );
            if w["more"] == json!(true) {
                if let Some(t) = m.cur.get_mut(&(worker, model.to_string())) {
                    t.more = true;
                }
            }
        }
        for v in req["verified"].as_array().unwrap_or(&empty) {
            if let (Some(worker), Some(model), Some(kind), Some(rows)) = (
                v["worker"].as_i64(),
                v["model"].as_str(),
                v["kind"].as_str(),
                v["rows"].as_u64(),
            ) {
                m.verified(worker, model, kind, rows, now);
            }
        }
    }

    /// Sign the period's receipts into one or more batches (each line under the line budget) and
    /// append them. The log lock covers reading the head, so two flushes never write one seq.
    pub fn build(&self, taken: BTreeMap<(i64, String), Tally>) -> std::io::Result<Option<Value>> {
        let mut items: Vec<((i64, String), Tally)> = taken
            .into_iter()
            .filter(|(_, t)| !t.rows.is_empty())
            .collect();
        if items.is_empty() {
            return Ok(None);
        }
        let keys = self.keys.lock().unwrap().clone();
        let mut log = self.log.lock().unwrap();
        let (mut seq, mut prev) = log.head.clone();
        let mut lines = Vec::new();
        let mut batches = Vec::new();
        while !items.is_empty() {
            seq += 1;
            let mut chunk = Vec::new();
            let mut size = 0;
            for ((w, m), t) in items.iter().take(MAX_RECEIPTS_PER_BATCH) {
                let key = keys.get(w).cloned().flatten();
                let r = make_receipt(
                    &self.ident,
                    self.node_id,
                    *w,
                    key.as_deref(),
                    m,
                    t,
                    &self.weights,
                    seq,
                );
                let n = canon(&r).len() + 1;
                if !chunk.is_empty() && size + n > self.line_budget {
                    break;
                }
                chunk.push(r);
                size += n;
            }
            items.drain(..chunk.len());
            let batch = make_batch(&self.ident, self.node_id, seq, &prev, chunk);
            let mut line = canon(&batch);
            line.push(b'\n');
            lines.push(line);
            prev = batch["header"]["root"].as_str().unwrap_or("").to_string();
            batches.push(batch);
        }
        log.append_lines(&lines, &batches)?;
        *self.batches_written.lock().unwrap() += batches.len() as u64;
        Ok(batches.pop())
    }

    /// Sign this period's receipts, batch them and append the batch (the last one written).
    pub fn flush(&self) -> std::io::Result<Option<Value>> {
        let taken = self.meter.lock().unwrap().take();
        self.build(taken)
    }

    // publishing --------------------------------------------------------------------------------

    pub fn serve(&self, p: &Value) -> Result<Value, String> {
        if !self.publish {
            return Err("this node does not publish its work log (receipts_publish is off)".into());
        }
        let after = p.get("after").and_then(Value::as_i64).unwrap_or(-1);
        let limit = p
            .get("limit")
            .and_then(Value::as_i64)
            .unwrap_or(PAGE_BATCHES as i64)
            .clamp(1, PAGE_BATCHES as i64) as usize;
        let log = self.log.lock().unwrap();
        let batches = log
            .page(after, limit, PAGE_BYTES)
            .map_err(|e| e.to_string())?;
        Ok(json!({"issuer": self.ident.key, "head": log.head.0, "batches": batches}))
    }

    fn mirror_path(&self, key: &str) -> Result<PathBuf, String> {
        if !valid_key(key) {
            return Err("bad issuer key".into());
        }
        Ok(self.mirror_dir.join(format!("{key}.jsonl")))
    }

    fn pins(&self) -> Map<String, Value> {
        std::fs::read(self.mirror_dir.join("pins.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default()
    }

    fn save_pins(&self, pins: &Map<String, Value>) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.mirror_dir)?;
        let path = self.mirror_dir.join("pins.json");
        let tmp = self.mirror_dir.join("pins.json.tmp");
        std::fs::write(&tmp, Value::Object(pins.clone()).to_string())?;
        std::fs::rename(tmp, path)
    }

    /// The mirror's WorkLog, loaded once and kept across passes.
    fn mirror_log(&self, path: &Path) -> Result<Arc<Mutex<WorkLog>>, String> {
        let mut logs = self.mirror_logs.lock().unwrap();
        if let Some(l) = logs.get(path) {
            return Ok(l.clone());
        }
        let l = Arc::new(Mutex::new(
            WorkLog::open(path.to_path_buf()).map_err(|e| e.to_string())?,
        ));
        logs.insert(path.to_path_buf(), l.clone());
        Ok(l)
    }

    /// Pull new batches of node `nid`'s log, verify each page against the local copy and append
    /// it. The issuer key is the one the node knows for that member (federated peers), else the
    /// one first seen for that node id (trust on first use). Verifying and writing run on the
    /// blocking pool.
    pub async fn mirror<F, Fut>(
        self: &Arc<Self>,
        nid: i64,
        mut fetch: F,
        expected_key: Option<&str>,
    ) -> Result<Value, String>
    where
        F: FnMut(Value) -> Fut,
        Fut: std::future::Future<Output = Result<Value, String>>,
    {
        let mut pins = self.pins();
        let mut key = expected_key.map(str::to_string).or_else(|| {
            pins.get(&nid.to_string())
                .and_then(Value::as_str)
                .map(str::to_string)
        });
        let mut local = match &key {
            Some(k) => {
                let path = self.mirror_path(k)?;
                if path.exists() {
                    let me = self.clone();
                    Some(
                        tokio::task::spawn_blocking(move || me.mirror_log(&path))
                            .await
                            .map_err(|e| e.to_string())??,
                    )
                } else {
                    None
                }
            }
            None => None,
        };
        let mut head = match &local {
            Some(l) => l.lock().map_err(lock_err)?.head.clone(),
            None => (-1, GENESIS.to_string()),
        };
        let mut r = fetch(json!({"after": (head.0 - 1).max(-1), "limit": PAGE_BATCHES})).await?;
        let mut added = 0;
        loop {
            let issuer = r["issuer"].as_str().unwrap_or("").to_string();
            if !valid_key(&issuer) || key.as_ref().is_some_and(|k| *k != issuer) {
                return Err(format!("node {nid} served a log signed by another key"));
            }
            let mut batches = match r["batches"].as_array() {
                Some(b) if b.len() <= PAGE_BATCHES => b.clone(),
                None if !truthy(r.get("batches")) => Vec::new(),
                _ => return Err(format!("node {nid} served a malformed page")),
            };
            if head.0 >= 0 {
                // the first batch is our head again: no fork
                if batches.first().and_then(|b| b["header"]["root"].as_str())
                    != Some(head.1.as_str())
                {
                    return Err(format!(
                        "node {nid}'s log no longer contains batch {} as mirrored (fork)",
                        head.0
                    ));
                }
                batches.remove(0);
            }
            if batches.is_empty() {
                break;
            }
            let size = match &local {
                Some(l) => l.lock().map_err(lock_err)?.size,
                None => 0,
            };
            let (chk_issuer, chk_head) = (issuer.clone(), head.clone());
            let (batches, lines) = tokio::task::spawn_blocking(move || {
                check_page(nid, batches, &chk_issuer, &chk_head, size)
            })
            .await
            .map_err(|e| e.to_string())??;
            if key.is_none() {
                key = Some(issuer.clone());
                pins.insert(nid.to_string(), json!(issuer));
                self.save_pins(&pins).map_err(|e| e.to_string())?;
            }
            let path = self.mirror_path(key.as_deref().unwrap_or(""))?;
            let l = match &local {
                Some(l) => l.clone(),
                None => {
                    let me = self.clone();
                    let l = tokio::task::spawn_blocking(move || me.mirror_log(&path))
                        .await
                        .map_err(|e| e.to_string())??;
                    local = Some(l.clone());
                    l
                }
            };
            let n = batches.len();
            head = tokio::task::spawn_blocking(move || {
                let mut wl = l.lock().map_err(lock_err)?;
                wl.append_lines(&lines, &batches)
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>(wl.head.clone())
            })
            .await
            .map_err(|e| e.to_string())??;
            added += n;
            if head.0 >= r["head"].as_i64().unwrap_or(head.0) {
                break;
            }
            r = fetch(json!({"after": head.0 - 1, "limit": PAGE_BATCHES})).await?;
        }
        let st = json!({"key": key, "head": head.0, "added": added, "t": now_s() as i64});
        self.mirror_status.lock().unwrap().insert(nid, st.clone());
        Ok(st)
    }

    fn client(&self) -> Result<&DataPlane, String> {
        self.client
            .get_or_init(|| DataPlane::new(self.mesh_key.as_deref()).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// One mirror pass over `peers` (the node's routes to the members it mirrors): each one's
    /// status, `{key, head, added, t}` or `{error}`. A peer's bad log never touches serving.
    pub async fn mirror_all(self: &Arc<Self>, peers: Vec<Peer>) -> BTreeMap<i64, Value> {
        let _one = self.mirroring.lock().await;
        let mut out = BTreeMap::new();
        for p in peers {
            let r = match &p.error {
                Some(e) => Err(e.clone()),
                None => match self.client() {
                    Ok(dp) => {
                        let fetch = |q: Value| fetch_page(dp, &p, q);
                        self.mirror(p.node, fetch, p.key.as_deref()).await
                    }
                    Err(e) => Err(e),
                },
            };
            let st = r.unwrap_or_else(|e| {
                log::warn!("receipts: mirror of node {}: {e}", p.node);
                let st = json!({"error": e});
                self.mirror_status
                    .lock()
                    .unwrap()
                    .insert(p.node, st.clone());
                st
            });
            out.insert(p.node, st);
        }
        out
    }

    fn mirror_views(&self, views: &mut HashMap<PathBuf, LogView>) -> Vec<(String, PathBuf)> {
        let mut names: Vec<String> = std::fs::read_dir(&self.mirror_dir)
            .map(|d| {
                d.filter_map(|e| e.ok()?.file_name().into_string().ok())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        let mut out = Vec::new();
        for name in names {
            let Some(key) = name.strip_suffix(".jsonl").filter(|k| valid_key(k)) else {
                continue;
            };
            let path = self.mirror_dir.join(&name);
            let v = views.entry(path.clone()).or_insert_with(|| {
                let (me, id) = (self.ident.key.clone(), self.node_id);
                let keep: Keep = Box::new(move |b: &Value| mine(b, &me, id));
                LogView::new(path.clone(), Some(key), Some(keep))
            });
            v.refresh();
            out.push((key.to_string(), path));
        }
        out
    }

    /// Every mirrored log, verified (incrementally; see LogView).
    pub fn mirrored(&self) -> Vec<Value> {
        let mut views = self.views.lock().unwrap();
        self.mirror_views(&mut views)
            .into_iter()
            .map(|(k, p)| json!({"issuer": k, "verify": views[&p].verify()}))
            .collect()
    }

    /// The /operator data. Costs O(batches appended since the last call), not O(log).
    /// `reputation`: the scores this node holds per key (absent: none shown).
    pub fn operator(&self, reputation: Option<&Map<String, Value>>) -> Value {
        let (own_check, own_acc) = {
            let mut own = self.own_view.lock().unwrap();
            own.refresh();
            (own.verify(), own.accounting())
        };
        let mirrors: Vec<Value> = {
            let mut views = self.views.lock().unwrap();
            self.mirror_views(&mut views)
                .into_iter()
                .map(|(k, p)| {
                    let v = &views[&p];
                    json!({"issuer": k, "verify": v.verify(), "accounting": v.accounting()})
                })
                .collect()
        };
        let pending = self.meter.lock().unwrap().snapshot();
        let status = self.mirror_status.lock().unwrap().clone();
        operator_view(
            &self.ident.key,
            self.node_id,
            &own_check,
            &own_acc,
            &mirrors,
            pending,
            self.started,
            self.publish,
            &status,
            reputation,
        )
    }
}

/// In a blocking thread: verify a page against the local head and encode it for appending,
/// refusing it when it would take the mirror past MIRROR_MAX_BYTES.
fn check_page(
    nid: i64,
    batches: Vec<Value>,
    issuer: &str,
    head: &(i64, String),
    size: u64,
) -> Result<(Vec<Value>, Vec<Vec<u8>>), String> {
    let res = verify_chain(&batches, Some(issuer), (head.0, &head.1));
    if res["ok"] != json!(true) {
        return Err(format!(
            "node {nid}'s log does not verify: {}",
            pystr(res["errors"].get(0))
        ));
    }
    let lines: Vec<Vec<u8>> = batches
        .iter()
        .map(|b| {
            let mut l = canon(b);
            l.push(b'\n');
            l
        })
        .collect();
    let total: u64 = lines.iter().map(|l| l.len() as u64).sum();
    if size + total > MIRROR_MAX_BYTES {
        return Err(format!(
            "mirror of node {nid} would pass {} MiB; not growing it",
            MIRROR_MAX_BYTES >> 20
        ));
    }
    Ok((batches, lines))
}

/// One receipts_log page from a member, over the node's route to it.
async fn fetch_page(dp: &DataPlane, p: &Peer, q: Value) -> Result<Value, String> {
    let trust = match &p.cert {
        Some(der) => Trust::Pinned {
            cert: der.clone().into(),
            session: p.session.clone(),
        },
        None => Trust::Lan,
    };
    let ch = dp.channel(&p.addr, &trust).map_err(|e| e.to_string())?;
    let mut req = tonic::Request::new(pb::ControlRequest {
        op: "receipts_log".into(),
        json: q.to_string(),
    });
    let md = req.metadata_mut();
    if let Some(v) = p.via.and_then(|v| v.to_string().parse().ok()) {
        md.insert(VIA_HEADER, v);
    }
    if let Some(s) = p.session.as_deref().and_then(|s| s.parse().ok()) {
        md.insert(SESSION_HEADER, s);
    }
    let r = tokio::time::timeout(
        PAGE_TIMEOUT,
        ClusterMeshServiceClient::new(ch)
            .max_decoding_message_size(MAX_PAGE_WIRE_BYTES + (64 << 10))
            .control(req),
    )
    .await
    .map_err(|_| "receipts_log timed out".to_string())?
    .map_err(|e| format!("receipts_log failed: {}", e.message()))?
    .into_inner();
    if !r.ok {
        return Err(format!("receipts_log failed: {}", r.error));
    }
    tokio::task::spawn_blocking(move || parse_page(&r.json))
        .await
        .map_err(|e| e.to_string())?
}

fn mine(body: &Value, key: &str, node_id: i64) -> bool {
    let w = &body["worker"];
    match w["key"].as_str().filter(|k| !k.is_empty()) {
        Some(k) => k == key,
        None => w["node"].as_i64() == Some(node_id),
    }
}

/// Work others did for this node (its own log), work it did for others (receipts naming it in the
/// logs it mirrors), verified share, credits (accounting only), reputation, uptime. Logs that do
/// not verify contribute nothing.
#[allow(clippy::too_many_arguments)]
pub fn operator_view(
    key: &str,
    node_id: i64,
    own_check: &Value,
    own_accounting: &Value,
    mirrors: &[Value],
    pending: Vec<Value>,
    started: f64,
    publish: bool,
    mirrors_status: &BTreeMap<i64, Value>,
    reputation: Option<&Map<String, Value>>,
) -> Value {
    let mut done = Vec::new();
    for m in mirrors {
        if m["verify"]["ok"] != json!(true) {
            continue;
        }
        for o in m["accounting"]["operators"]
            .as_object()
            .into_iter()
            .flat_map(|o| o.values())
        {
            let mut d = o.clone();
            d["issuer"] = m["issuer"].clone();
            done.push(d);
        }
    }
    let rows: u64 = done.iter().map(|d| d["rows"].as_u64().unwrap_or(0)).sum();
    let vrows: u64 = done
        .iter()
        .map(|d| d["verified_rows"].as_u64().unwrap_or(0))
        .sum();
    let credits: f64 = done
        .iter()
        .map(|d| d["credits"].as_f64().unwrap_or(0.0))
        .sum();
    let rep_of = |k: &str| {
        reputation
            .and_then(|r| r.get(k))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let rep = rep_of(key);
    let mut for_me = if own_check["ok"] == json!(true) {
        own_accounting["operators"].clone()
    } else {
        json!({})
    };
    if reputation.is_some() {
        if let Some(ops) = for_me.as_object_mut() {
            for (k, o) in ops.iter_mut() {
                o["reputation"] = rep_of(k);
            }
        }
    }
    let log: Map<String, Value> = ["ok", "batches", "receipts", "head", "errors"]
        .iter()
        .map(|k| (k.to_string(), own_check[*k].clone()))
        .collect();
    let mirror_logs: Vec<Value> = mirrors
        .iter()
        .map(|m| {
            json!({"issuer": m["issuer"], "ok": m["verify"]["ok"], "batches": m["verify"]["batches"],
                   "errors": m["verify"]["errors"]})
        })
        .collect();
    let status: Map<String, Value> = mirrors_status
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    json!({
        "notice": NOTICE, "formula": FORMULA, "node": {"key": key, "node_id": node_id},
        "uptime_s": (now_s() - started) as i64, "publish": publish, "log": log,
        "work_others_did_for_me": for_me,
        "pending_this_period": pending,
        "work_i_did_for_others": done,
        "verified_share": if rows > 0 { json!(round_to(vrows as f64 / rows as f64, 4)) } else { Value::Null },
        "credits": round_to(credits, 6),
        "reputation": rep,
        "reputation_note": if rep.is_null() {
            json!("kept by the nodes that check this node's work; scores this node holds are per operator above")
        } else {
            Value::Null
        },
        "mirrors": status,
        "mirror_logs": mirror_logs,
    })
}

// -- in brahma-expertd ------------------------------------------------------------------------

/// The node's receipt book in this process, once the node turned receipts on (op `receipts`).
#[derive(Default)]
pub struct Receipts {
    book: RwLock<Option<Arc<Book>>>,
}

impl Receipts {
    pub fn book(&self) -> Option<Arc<Book>> {
        self.book.read().unwrap().clone()
    }

    /// Start the book from the node's settings: `identity` (node key PEM path), `node_id`,
    /// `dir` (the node directory), `arch` (row_weights), `period_s`, `publish`, `mesh_key`.
    fn start(&self, req: &Value) -> Result<Arc<Book>, String> {
        let mut slot = self.book.write().unwrap();
        if let Some(b) = slot.as_ref() {
            return Ok(b.clone());
        }
        let path = req["identity"]
            .as_str()
            .ok_or("receipts: identity missing")?;
        let ident = Identity::from_pem_file(Path::new(path))?;
        let dir = req["dir"].as_str().ok_or("receipts: dir missing")?;
        let book = Arc::new(
            Book::open(
                ident,
                req["node_id"].as_i64().ok_or("receipts: node_id missing")?,
                Path::new(dir),
                row_weights(&req["arch"]),
                req["publish"] == json!(true),
                req["mesh_key"]
                    .as_str()
                    .filter(|k| !k.is_empty())
                    .map(str::to_string),
            )
            .map_err(|e| format!("receipts: {e}"))?,
        );
        let period = req["period_s"]
            .as_f64()
            .filter(|p| *p > 0.0)
            .unwrap_or(PERIOD_S);
        tokio::spawn(period_loop(
            Arc::downgrade(&book),
            Duration::from_secs_f64(period),
        ));
        *slot = Some(book.clone());
        Ok(book)
    }
}

/// Once a period: sign what the meter holds.
async fn period_loop(book: Weak<Book>, period: Duration) {
    loop {
        tokio::time::sleep(period).await;
        let Some(b) = book.upgrade() else { return };
        match tokio::task::spawn_blocking(move || b.flush()).await {
            Ok(Err(e)) => log::warn!("receipts: flush failed: {e}"),
            Err(e) => log::warn!("receipts: flush failed: {e}"),
            Ok(Ok(_)) => {}
        }
    }
}

fn off() -> Value {
    json!({"ok": false, "error": "receipts are off on this node"})
}

fn ok_with(mut v: Value) -> Value {
    if let Some(m) = v.as_object_mut() {
        m.insert("ok".into(), json!(true));
    }
    v
}

/// The receipts control ops (control.rs); None for any other op.
pub async fn handle(engine: &Arc<Engine>, op: &str, req: &Value) -> Option<Value> {
    let r = &engine.receipts;
    Some(match op {
        "receipts" => match r.start(req) {
            Ok(b) => json!({"ok": true, "key": b.ident.key, "head": b.head().0}),
            Err(e) => json!({"ok": false, "error": e}),
        },
        "receipts_work" => {
            let Some(b) = r.book() else {
                return Some(off());
            };
            b.take_work(req, now_s() as i64);
            if req["flush"] != json!(true) {
                return Some(json!({"ok": true}));
            }
            match tokio::task::spawn_blocking(move || b.flush()).await {
                Ok(Ok(last)) => json!({"ok": true, "batch": last}),
                Ok(Err(e)) => json!({"ok": false, "error": e.to_string()}),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        "receipts_mirror" => {
            let Some(b) = r.book() else {
                return Some(off());
            };
            let peers = req["peers"]
                .as_array()
                .map(|a| a.iter().map(Peer::from_json).collect())
                .unwrap_or_default();
            let st = b.mirror_all(peers).await;
            let st: Map<String, Value> = st.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            json!({"ok": true, "mirrors": st})
        }
        "receipts_operator" => {
            let Some(b) = r.book() else {
                return Some(off());
            };
            let rep = req["reputation"].as_object().cloned();
            match tokio::task::spawn_blocking(move || b.operator(rep.as_ref())).await {
                Ok(v) => ok_with(v),
                Err(e) => json!({"ok": false, "error": e.to_string()}),
            }
        }
        _ => return None,
    })
}

/// Control `receipts_log` on the node's ports: a page of this node's log, for members only (any
/// LAN caller, a federated caller with a session) and only while it publishes. None for any other op.
pub async fn serve_op(
    engine: &Engine,
    listener: Listener,
    session: bool,
    msg: &pb::ControlRequest,
) -> Option<pb::ControlResponse> {
    if msg.op != "receipts_log" {
        return None;
    }
    let r = if listener == Listener::Federation && !session {
        Err("receipts_log: members only".to_string())
    } else {
        match engine.receipts.book() {
            None => Err("receipts are off on this node".to_string()),
            Some(b) => {
                let p: Value = serde_json::from_str(&msg.json).unwrap_or(json!({}));
                tokio::task::spawn_blocking(move || b.serve(&p))
                    .await
                    .unwrap_or_else(|e| Err(e.to_string()))
            }
        }
    };
    Some(match r {
        Ok(v) => pb::ControlResponse {
            ok: true,
            json: v.to_string(),
            error: String::new(),
        },
        Err(e) => pb::ControlResponse {
            ok: false,
            json: String::new(),
            error: e,
        },
    })
}

// -- brahma receipts list|verify|export (offline) ---------------------------------------------

/// A JSON object as Python printed a dict: `{'expert': 10, 'attn': 4}`.
fn py_dict(v: &Value) -> String {
    let parts: Vec<String> = v
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, v)| format!("'{k}': {}", pystr(Some(v))))
        .collect();
    format!("{{{}}}", parts.join(", "))
}

fn utc_minute(t: i64) -> String {
    let fmt = time::macros::format_description!("[year]-[month]-[day] [hour]:[minute]");
    time::OffsetDateTime::from_unix_timestamp(t)
        .ok()
        .and_then(|d| d.format(&fmt).ok())
        .map(|s| format!("{s} UTC"))
        .unwrap_or_else(|| "?".into())
}

fn prefix(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

/// `brahma-expertd receipts list|verify|export [--limit N] [--batches] LOG...`: what `brahma
/// receipts` shows. Reads the files only. -> the exit code.
pub fn cli(args: &[String]) -> i32 {
    let usage = || {
        eprintln!(
            "usage: brahma-expertd receipts list|verify|export [--limit N] [--batches] LOG..."
        );
        2
    };
    let Some(action) = args.first() else {
        return usage();
    };
    let (mut limit, mut with_batches, mut paths) = (20usize, false, Vec::<PathBuf>::new());
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--limit" => match it.next().and_then(|n| n.parse().ok()) {
                Some(n) => limit = n,
                None => return usage(),
            },
            "--batches" => with_batches = true,
            p => paths.push(PathBuf::from(p)),
        }
    }
    if paths.is_empty() {
        return usage();
    }
    match action.as_str() {
        "verify" => {
            let mut bad = 0;
            for p in &paths {
                let r = verify_file(p, None);
                let ok = r["ok"] == json!(true);
                bad += usize::from(!ok);
                println!(
                    "{} {}: {} batches, {} receipts, head seq {} root {}",
                    if ok { "OK  " } else { "FAIL" },
                    p.display(),
                    r["batches"],
                    r["receipts"],
                    r["head"]["seq"],
                    prefix(r["head"]["root"].as_str().unwrap_or(""), 16)
                );
                for e in r["errors"].as_array().into_iter().flatten() {
                    println!("     {}", pystr(Some(e)));
                }
            }
            i32::from(bad > 0)
        }
        "list" => {
            let batches: Vec<Value> = paths.iter().flat_map(|p| read_log(p)).collect();
            for b in &batches[batches.len().saturating_sub(limit)..] {
                let h = &b["header"];
                println!(
                    "#{}  {}  {} receipts  root {}",
                    pystr(h.get("seq")),
                    utc_minute(h["window"][0].as_i64().unwrap_or(0)),
                    pystr(h.get("count")),
                    prefix(&pystr(h.get("root")), 16)
                );
                for r in b["receipts"].as_array().into_iter().flatten() {
                    let body = &r["body"];
                    let w = match body["worker"]["key"].as_str().filter(|k| !k.is_empty()) {
                        Some(k) => k.to_string(),
                        None => format!("node {}", pystr(body["worker"].get("node"))),
                    };
                    println!(
                        "     worker {w}  {}  rows {}  verified {}",
                        pystr(body.get("model")),
                        py_dict(&body["rows"]),
                        py_dict(&body["verified"])
                    );
                }
            }
            if batches.is_empty() {
                eprintln!("No receipts in {}.", paths[0].display());
            }
            0
        }
        "export" => {
            let checks: Vec<Value> = paths.iter().map(|p| verify_file(p, None)).collect();
            let good: Vec<Value> = paths
                .iter()
                .zip(&checks)
                .filter(|(_, c)| c["ok"] == json!(true))
                .flat_map(|(p, _)| read_log(p))
                .collect();
            let mut out = json!({"verify": checks, "accounting": account(&good)});
            if with_batches {
                out["batches"] = json!(paths.iter().flat_map(|p| read_log(p)).collect::<Vec<_>>());
            }
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            0
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests;
