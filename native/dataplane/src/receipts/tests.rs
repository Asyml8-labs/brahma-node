// SPDX-License-Identifier: AGPL-3.0-only
//! Work receipts: byte compatibility with the logs brahma/receipts.py wrote (fixtures/receipts:
//! a log, its signing key and what the Python module computed from it), signatures and tamper,
//! Merkle inclusion proofs, the hash-chained log (edits, reordering, insertion, deletion),
//! accounting, mirrors and the incremental operator view.

use std::path::PathBuf;

use super::*;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/receipts")
        .join(name)
}

fn expect() -> Value {
    serde_json::from_slice(&std::fs::read(fixture("expect.json")).unwrap()).unwrap()
}

fn weights() -> BTreeMap<String, u64> {
    [("expert", 3000), ("attn", 500), ("neurons", 800)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

fn book(dir: &Path, node_id: i64, publish: bool) -> Arc<Book> {
    Arc::new(Book::open(Identity::generate(), node_id, dir, weights(), publish, None).unwrap())
}

fn tally(rows: &[(&str, u64)], verified: &[(&str, u64)]) -> Tally {
    let mut m = Meter::default();
    for (k, n) in rows {
        m.record(2, "granite", k, ["L0.E1"], *n, 1, 1000);
    }
    for (k, n) in verified {
        m.verified(2, "granite", k, *n, 1000);
    }
    m.take().remove(&(2, "granite".to_string())).unwrap()
}

/// `periods` flushes, each with work from `workers` (8 + p rows, 2 verified).
fn fill(b: &Book, periods: i64, workers: &[i64]) {
    for p in 0..periods {
        for &w in workers {
            let id = format!("L{p}.E{w}");
            b.meter().record(
                w,
                "granite",
                "expert",
                [id.as_str()],
                8 + p as u64,
                1,
                1000 + p,
            );
            b.meter().verified(w, "granite", "expert", 2, 1000 + p);
        }
        b.flush().unwrap();
    }
}

fn lines(path: &Path) -> Vec<Vec<u8>> {
    std::fs::read(path)
        .unwrap()
        .split_inclusive(|c| *c == b'\n')
        .map(<[u8]>::to_vec)
        .collect()
}

fn check(dir: &Path, ls: &[Vec<u8>], issuer: &str) -> Value {
    let p = dir.join("check.jsonl");
    std::fs::write(&p, ls.concat()).unwrap();
    verify_file(&p, Some(issuer))
}

// -- what brahma/receipts.py wrote --------------------------------------------------------------

#[test]
fn the_same_work_signs_the_same_bytes_python_wrote() {
    let e = expect();
    let ident = Identity::from_pem_file(&fixture("issuer.key")).unwrap();
    assert_eq!(ident.key, e["issuer"]);
    let dir = tempfile::tempdir().unwrap();
    let b = Book::open(ident, 7, dir.path(), weights(), false, None).unwrap();
    b.keys
        .lock()
        .unwrap()
        .insert(2, Some(e["w2"].as_str().unwrap().to_string()));
    let (m1, m2) = ("gra\u{f1}ite-\u{6a21}\u{578b}", "m\"q\\\n");
    let mut t = 1_700_000_000;
    for p in 0..3u64 {
        let ids: Vec<String> = (0..70).map(|i| format!("L{p}.E{i}")).collect();
        let kv = format!("L{p}/kv0");
        let mut m = b.meter();
        m.record(
            2,
            m1,
            "expert",
            ids.iter().map(String::as_str),
            10 + p,
            1,
            t,
        );
        m.record(2, m1, "attn", [kv.as_str()], 4, 1, t);
        m.verified(2, m1, "expert", 3, t);
        m.record(3, m2, "neurons", ["L1/n0"], 5, 1, t);
        m.verified(3, m2, "attn", 1, t);
        drop(m);
        t += 60;
        b.flush().unwrap();
    }
    assert_eq!(
        std::fs::read(b.log_path()).unwrap(),
        std::fs::read(fixture("log.jsonl")).unwrap()
    );
}

#[test]
fn a_python_log_verifies_and_accounts_the_same() {
    let e = expect();
    let log = read_log(&fixture("log.jsonl"));
    let mut v = verify_file(&fixture("log.jsonl"), None);
    v["path"] = e["verify"]["path"].clone();
    assert_eq!(v, e["verify"]);
    assert_eq!(account(&log), e["accounting"]);
    assert_eq!(
        String::from_utf8(canon(&log[0]["receipts"][0]["body"])).unwrap(),
        e["receipt_canon"]
    );
    assert!(check_batch(&e["cosigned"]).is_empty());
    assert!(verify_proof(&e["proof"]));
    assert_eq!(proof_for(&log[1], 1).unwrap(), e["proof"]);
    let arch = json!({"hidden": 1024, "head_dim": 64, "heads": 16, "kv_heads": 8, "ffn": 512,
                      "neuron_group": 128});
    assert_eq!(json!(row_weights(&arch)), e["weights"]);
    assert!(row_weights(&Value::Null).is_empty());
}

// -- receipts -----------------------------------------------------------------------------------

#[test]
fn receipt_signature_and_tamper() {
    let (a, b) = (Identity::generate(), Identity::generate());
    let r = make_receipt(
        &a,
        1,
        2,
        Some(&b.key),
        "granite",
        &tally(&[("expert", 10)], &[("expert", 4)]),
        &weights(),
        0,
    );
    let body = verify_receipt(&r).unwrap();
    assert_eq!(body["worker"], json!({"node": 2, "key": b.key}));
    assert_eq!(body["rows"], json!({"expert": 10}));
    assert_eq!(body["verified"], json!({"expert": 4}));
    assert_eq!(body["kflop_per_row"], json!({"expert": 3000}));
    assert_eq!(body["vertices"]["ids"], json!(["L0.E1"]));
    assert_eq!(body["window"], json!([1000, 1000]));
    for (path, value) in [
        ("/body/rows/expert", json!(1000)),
        ("/body/verified/expert", json!(10)),
        ("/body/worker/node", json!(9)),
        ("/body/model", json!("other")),
        ("/body/issuer", json!(b.key)),
    ] {
        let mut t = r.clone();
        *t.pointer_mut(path).unwrap() = value;
        assert!(verify_receipt(&t).is_err(), "{path}");
    }
    let forged = json!({"body": r["body"], "sig": b.sign(&ctx(RECEIPT_CONTEXT, &r["body"]))});
    assert!(verify_receipt(&forged).is_err()); // signed by someone else
    let over = make_receipt(
        &a,
        1,
        2,
        None,
        "m",
        &tally(&[("expert", 3)], &[("expert", 9)]),
        &BTreeMap::new(),
        0,
    );
    assert_eq!(
        verify_receipt(&over).unwrap()["verified"],
        json!({"expert": 3})
    );
}

#[test]
fn receipt_rejects_bad_worker_key_negative_counts_and_backwards_windows() {
    let a = Identity::generate();
    let r = make_receipt(
        &a,
        1,
        2,
        None,
        "m",
        &tally(&[("expert", 10)], &[]),
        &weights(),
        0,
    );
    for (path, value) in [
        ("/worker/key", json!("<script>")),
        ("/rows/expert", json!(-5)),
        ("/window", json!([5, 1])),
    ] {
        let mut body = r["body"].clone();
        *body.pointer_mut(path).unwrap() = value;
        let resigned = json!({"body": body, "sig": a.sign(&ctx(RECEIPT_CONTEXT, &body))});
        assert!(verify_receipt(&resigned).is_err(), "{path}");
    }
}

#[test]
fn the_meter_caps_vertices_and_counts_calls() {
    let mut m = Meter::default();
    let ids: Vec<String> = (0..MAX_TRACKED_VERTICES + 5)
        .map(|i| format!("v{i}"))
        .collect();
    m.record(2, "m", "expert", ids.iter().map(String::as_str), 7, 3, 10);
    m.verified(2, "m", "expert", 2, 12);
    let snap = m.snapshot();
    assert_eq!(snap[0]["calls"], 3);
    assert_eq!(snap[0]["vertices"], MAX_TRACKED_VERTICES);
    assert_eq!(snap[0]["window"], json!([10, 12]));
    let t = m.take().remove(&(2, "m".to_string())).unwrap();
    assert!(t.more);
    assert!(m.snapshot().is_empty());
}

#[test]
fn pushed_work_lands_in_the_meter_with_the_worker_key() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    let w = Identity::generate();
    b.take_work(
        &json!({"work": [{"worker": 2, "key": w.key, "model": "m", "kind": "expert", "calls": 4,
                          "rows": 12, "vertices": ["L0.E1", "L0.E2"], "more": false},
                         {"worker": 3, "key": null, "model": "m", "kind": "attn", "calls": 1,
                          "rows": 2, "vertices": ["L0/kv0"], "more": true}],
                "verified": [{"worker": 2, "model": "m", "kind": "expert", "rows": 5}]}),
        100,
    );
    let last = b.flush().unwrap().unwrap();
    let r = &last["receipts"];
    assert_eq!(r[0]["body"]["worker"], json!({"node": 2, "key": w.key}));
    assert_eq!(r[0]["body"]["calls"], 4);
    assert_eq!(r[0]["body"]["verified"], json!({"expert": 5}));
    assert_eq!(r[1]["body"]["worker"], json!({"node": 3, "key": null}));
    assert_eq!(r[1]["body"]["vertices"]["more"], true);
    assert!(b.flush().unwrap().is_none()); // an idle period writes nothing
}

// -- Merkle -------------------------------------------------------------------------------------

#[test]
fn merkle_inclusion_proofs_for_every_leaf_and_size() {
    for n in 1..18u8 {
        let leaves: Vec<[u8; 32]> = (0..n).map(|i| sha(&[i])).collect();
        let root = merkle_root(&leaves);
        let n = n as usize;
        for m in 0..n {
            let proof = inclusion_proof(&leaves, m).unwrap();
            let (m64, n64) = (m as u64, n as u64);
            assert!(verify_inclusion(&leaves[m], m64, n64, &proof, &root));
            assert!(!verify_inclusion(&sha(b"x"), m64, n64, &proof, &root));
            if n > 1 {
                let other = ((m + 1) % n) as u64;
                assert!(!verify_inclusion(&leaves[m], other, n64, &proof, &root));
                let short = &proof[..proof.len() - 1];
                assert!(!verify_inclusion(&leaves[m], m64, n64, short, &root));
            }
        }
        assert!(inclusion_proof(&leaves, n).is_none());
    }
    let two = [sha(b"a"), sha(b"b")]; // a leaf can't pose as an inner node
    assert_ne!(merkle_root(&two), sha(&[two[0], two[1]].concat()));
}

#[test]
fn batch_proof_lets_a_worker_prove_its_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 1, &[2, 3, 4]);
    let batch = &read_log(&b.log_path())[0];
    for i in 0..3 {
        assert!(verify_proof(&proof_for(batch, i).unwrap()));
    }
    let mut p = proof_for(batch, 1).unwrap();
    p["receipt"]["body"]["rows"]["expert"] = json!(10);
    assert!(!verify_proof(&p));
}

// -- the chain ----------------------------------------------------------------------------------

#[test]
fn chain_verifies_and_catches_edits_reordering_insertion_and_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 5, &[2, 3]);
    let key = b.ident.key.clone();
    let ok = verify_file(&b.log_path(), Some(&key));
    assert_eq!(ok["ok"], true);
    assert_eq!(
        (ok["batches"].clone(), ok["receipts"].clone()),
        (json!(5), json!(10))
    );
    assert_eq!(ok["head"]["seq"], 4);
    let ls = lines(&b.log_path());
    let line = |v: &Value| {
        let mut l = canon(v);
        l.push(b'\n');
        l
    };
    let bad = |ls: Vec<Vec<u8>>| check(dir.path(), &ls, &key)["ok"] == json!(false);

    let mut edited = parse_line(&ls[2]);
    edited["receipts"][0]["body"]["rows"]["expert"] = json!(1_000_000);
    assert!(bad([&ls[..2], &[line(&edited)], &ls[3..]].concat()));
    let mut resigned = parse_line(&ls[2]); // an attacker re-signs with its own key
    resigned["receipts"][0]["body"]["rows"]["expert"] = json!(1_000_000);
    let evil = Identity::generate();
    resigned["receipts"][0]["sig"] =
        json!(evil.sign(&ctx(RECEIPT_CONTEXT, &resigned["receipts"][0]["body"])));
    assert!(bad([&ls[..2], &[line(&resigned)], &ls[3..]].concat()));
    assert!(bad([&ls[..1], &ls[2..3], &ls[1..2], &ls[3..]].concat())); // reordered
    assert!(bad([&ls[..2], &ls[3..]].concat())); // deleted
    assert!(bad([&ls[..3], &ls[2..3], &ls[3..]].concat())); // duplicated
    assert!(bad([&ls[..4], &[b"not json\n".to_vec()], &ls[4..]].concat())); // garbage
    let other_dir = tempfile::tempdir().unwrap();
    let other = book(other_dir.path(), 1, false);
    fill(&other, 1, &[2]);
    assert!(bad([ls.clone(), lines(&other.log_path())].concat())); // another issuer's batch
                                                                   // cut at the tail: a log alone can't tell (a mirror can)
    assert_eq!(check(dir.path(), &ls[..4], &key)["ok"], true);
}

#[test]
fn log_survives_restart_and_drops_a_partial_write() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 2, &[2, 3]);
    let head = b.head();
    let mut f = OpenOptions::new().append(true).open(b.log_path()).unwrap();
    f.write_all(b"{\"header\": {\"seq\": 2").unwrap(); // crash in the middle of a write
    let path = b.log_path();
    let again = WorkLog::open(path.clone()).unwrap();
    assert_eq!(again.head, head);
    assert_eq!(again.offsets.len(), 2);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), again.size);
    drop(again);
    fill(&b, 1, &[2]);
    assert_eq!(verify_file(&path, Some(&b.ident.key))["ok"], true);
    let wl = WorkLog::open(path).unwrap();
    let seqs =
        |p: Vec<Value>| -> Vec<Value> { p.iter().map(|b| b["header"]["seq"].clone()).collect() };
    assert_eq!(
        seqs(wl.page(-1, 32, PAGE_BYTES).unwrap()),
        vec![json!(0), json!(1), json!(2)]
    );
    assert_eq!(seqs(wl.page(1, 32, PAGE_BYTES).unwrap()), vec![json!(2)]);
    assert!(wl.page(2, 32, PAGE_BYTES).unwrap().is_empty());
}

#[test]
fn corrupt_complete_lines_are_kept_and_reported() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, true);
    fill(&b, 4, &[2, 3]);
    let mut ls = lines(&b.log_path());
    ls[1] = b"{not json}\n".to_vec(); // a corrupt middle line
    ls[3] = b"garbage\n".to_vec(); // and a corrupt, complete last line
    std::fs::write(b.log_path(), ls.concat()).unwrap();
    let size = std::fs::metadata(b.log_path()).unwrap().len();
    let again = WorkLog::open(b.log_path()).unwrap();
    assert_eq!(std::fs::metadata(b.log_path()).unwrap().len(), size); // nothing deleted
    assert_eq!(again.offsets.len(), 4);
    let page = again.page(-1, 32, PAGE_BYTES).unwrap();
    assert_eq!(page[1], json!({}));
    assert_eq!(page[2]["header"]["seq"], 2); // seq i is still line i
    assert_eq!(verify_file(&b.log_path(), Some(&b.ident.key))["ok"], false);
}

#[test]
fn cosignatures_are_checked() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 1, &[2]);
    let mut batch = read_log(&b.log_path()).remove(0);
    cosign(&mut batch, &Identity::generate());
    assert!(check_batch(&batch).is_empty());
    batch["cosigs"][0]["sig"] = batch["sig"].clone();
    assert!(!check_batch(&batch).is_empty());
}

#[test]
fn concurrent_flushes_cannot_fork_the_log() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    let threads: Vec<_> = (0..8)
        .map(|i| {
            let b = b.clone();
            std::thread::spawn(move || {
                let mut t = Meter::default();
                t.record(2 + i, "granite", "expert", ["L0.E1"], 4, 1, 1000);
                b.build(t.take()).unwrap();
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let r = verify_file(&b.log_path(), Some(&b.ident.key));
    assert_eq!(
        (r["ok"].clone(), r["batches"].clone()),
        (json!(true), json!(8)),
        "{r}"
    );
}

#[test]
fn big_periods_split_into_lines_under_the_line_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut b = Book::open(Identity::generate(), 1, dir.path(), weights(), false, None).unwrap();
    b.line_budget = 4000;
    let workers: Vec<i64> = (2..40).collect();
    fill(&b, 1, &workers);
    assert!(*b.batches_written.lock().unwrap() > 1);
    let r = verify_file(&b.log_path(), Some(&b.ident.key));
    assert_eq!(
        (r["ok"].clone(), r["receipts"].clone()),
        (json!(true), json!(38))
    );
    assert!(lines(&b.log_path())
        .iter()
        .all(|l| l.len() <= 4000 + (16 << 10)));
}

// -- accounting ---------------------------------------------------------------------------------

#[test]
fn accounting_formula() {
    let (a, w2) = (Identity::generate(), Identity::generate());
    let r1 = make_receipt(
        &a,
        1,
        2,
        Some(&w2.key),
        "m",
        &tally(
            &[("expert", 100), ("attn", 40)],
            &[("expert", 10), ("attn", 4)],
        ),
        &weights(),
        0,
    );
    let r2 = make_receipt(
        &a,
        1,
        3,
        None,
        "m",
        &tally(&[("expert", 50)], &[]),
        &weights(),
        0,
    );
    let b = make_batch(&a, 1, 0, GENESIS, vec![r1, r2]);
    assert!(check_batch(&b).is_empty());
    let acc = account([&b, &b]); // a receipt counts once
    let (o2, o3) = (&acc["operators"][&w2.key], &acc["operators"]["node:3"]);
    assert_eq!(
        (o2["rows"].clone(), o2["verified_rows"].clone()),
        (json!(140), json!(14))
    );
    assert_eq!(o2["verified_share"], 0.1);
    assert_eq!(o2["gflop"], (100.0 * 3000.0 + 40.0 * 500.0) / 1e6);
    assert_eq!(o2["credits"], (10.0 * 3000.0 + 4.0 * 500.0) / 1e6); // verified work x weight
    assert_eq!(
        (o3["credits"].clone(), o3["gflop"].clone()),
        (json!(0.0), json!(0.15))
    ); // unverified earns 0
    assert_eq!(acc["total_credits"], o2["credits"]);
    assert!(acc["notice"].as_str().unwrap().contains("legal review"));
}

// -- publishing and mirrors ---------------------------------------------------------------------

fn serving(issuer: &Arc<Book>) -> impl FnMut(Value) -> std::future::Ready<Result<Value, String>> {
    let issuer = issuer.clone();
    move |q| std::future::ready(issuer.serve(&q))
}

#[tokio::test]
async fn mirror_pulls_verifies_and_detects_forks_and_key_swaps() {
    let (d1, d2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let issuer = book(d1.path(), 1, true);
    let worker = book(d2.path(), 2, false);
    let key = issuer.ident.key.clone();
    fill(&issuer, 3, &[2, 3]);
    let st = worker
        .mirror(1, serving(&issuer), Some(&key))
        .await
        .unwrap();
    assert_eq!(
        (st["head"].clone(), st["added"].clone()),
        (json!(2), json!(3))
    );
    let st = worker
        .mirror(1, serving(&issuer), Some(&key))
        .await
        .unwrap();
    assert_eq!(st["added"], 0); // nothing new
    fill(&issuer, 40, &[2]); // more than one page
    let st = worker
        .mirror(1, serving(&issuer), Some(&key))
        .await
        .unwrap();
    assert_eq!(st["head"], 42);
    let m = worker.mirrored();
    assert_eq!(
        (
            m[0]["verify"]["ok"].clone(),
            m[0]["verify"]["batches"].clone()
        ),
        (json!(true), json!(43))
    );

    let view = worker.operator(None); // work the worker did for the issuer
    let mine = &view["work_i_did_for_others"][0];
    assert_eq!(
        (mine["issuer"].clone(), mine["receipts"].clone()),
        (json!(key), json!(43))
    );
    let share = 43.0 * 2.0 / mine["rows"].as_f64().unwrap();
    assert!((view["verified_share"].as_f64().unwrap() - share).abs() < 1e-4);
    assert!(view["credits"].as_f64().unwrap() > 0.0);

    let other = Identity::generate().key; // served under another key
    let e = worker
        .mirror(1, serving(&issuer), Some(&other))
        .await
        .unwrap_err();
    assert!(e.contains("another key"), "{e}");

    fill(&issuer, 1, &[2]);
    let forked = {
        let issuer = issuer.clone();
        move |q: Value| {
            let mut r = issuer.serve(&q).unwrap();
            r["batches"][0]["header"]["root"] = json!("f".repeat(64)); // the issuer rewrote history
            std::future::ready(Ok(r))
        }
    };
    let e = worker.mirror(1, forked, Some(&key)).await.unwrap_err();
    assert!(e.contains("fork"), "{e}");
    let tampered = {
        let issuer = issuer.clone();
        move |q: Value| {
            let mut r = issuer.serve(&q).unwrap();
            let last = r["batches"].as_array().unwrap().len() - 1;
            r["batches"][last]["receipts"][0]["body"]["rows"]["expert"] = json!(1_000_000_000);
            std::future::ready(Ok(r))
        }
    };
    let e = worker.mirror(1, tampered, Some(&key)).await.unwrap_err();
    assert!(e.contains("does not verify"), "{e}");
    assert_eq!(worker.mirrored()[0]["verify"]["batches"], 43); // nothing bad was stored
}

#[test]
fn the_log_is_not_served_unless_publishing() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    assert!(b.serve(&json!({"after": -1})).is_err());
    let b = book(dir.path(), 1, true);
    fill(&b, 40, &[2]);
    let r = b.serve(&json!({"after": -1, "limit": 1_000_000})).unwrap();
    assert_eq!(r["batches"].as_array().unwrap().len(), PAGE_BATCHES);
    assert_eq!(r["head"], 39);
}

#[tokio::test]
async fn mirror_trusts_the_first_key_for_lan_nodes() {
    let (d1, d2, d3) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    let issuer = book(d1.path(), 1, true);
    let worker = book(d2.path(), 2, false);
    fill(&issuer, 1, &[2]);
    worker.mirror(1, serving(&issuer), None).await.unwrap();
    assert_eq!(
        worker.pins(),
        *json!({"1": issuer.ident.key}).as_object().unwrap()
    );
    let impostor = book(d3.path(), 1, true);
    fill(&impostor, 1, &[2]);
    let e = worker
        .mirror(1, serving(&impostor), None)
        .await
        .unwrap_err();
    assert!(e.contains("another key"), "{e}");
}

#[test]
fn mirrors_refuse_oversized_pages_and_growth_past_the_cap() {
    let big = "x".repeat(MAX_PAGE_WIRE_BYTES + 1);
    assert!(parse_page(&big).unwrap_err().contains("over"));
    assert_eq!(
        parse_page(r#"{"batches": []}"#).unwrap(),
        json!({"batches": []})
    );
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 2, &[2]);
    let batches = read_log(&b.log_path());
    let issuer = b.ident.key.clone();
    let start = (-1, GENESIS.to_string());
    let (_, ls) = check_page(1, batches.clone(), &issuer, &start, 0).unwrap();
    let e = check_page(1, batches, &issuer, &start, MIRROR_MAX_BYTES - 10).unwrap_err();
    assert!(e.contains("would pass"), "{e}");
    assert!(ls.iter().all(|l| l.ends_with(b"\n")));
}

// -- the operator page --------------------------------------------------------------------------

#[test]
fn the_operator_view_is_incremental_and_still_catches_tampering() {
    let dir = tempfile::tempdir().unwrap();
    let b = book(dir.path(), 1, false);
    fill(&b, 30, &[2, 3]);
    let rep = json!({"node:2": 0.5}).as_object().cloned();
    let v = b.operator(rep.as_ref());
    assert_eq!(
        (v["log"]["ok"].clone(), v["log"]["batches"].clone()),
        (json!(true), json!(30))
    );
    assert_eq!(v["work_others_did_for_me"]["node:2"]["reputation"], 0.5);
    assert_eq!(
        v["work_others_did_for_me"]["node:3"]["reputation"],
        Value::Null
    );
    let pos = b.own_view.lock().unwrap().pos;
    assert_eq!(b.operator(None)["log"]["batches"], 30); // nothing new: nothing read
    assert_eq!(b.own_view.lock().unwrap().pos, pos);
    fill(&b, 2, &[2, 3]);
    let v = b.operator(None);
    assert_eq!(v["log"]["batches"], 32);
    let mut want = account(&read_log(&b.log_path()))["operators"].clone();
    assert_eq!(v["work_others_did_for_me"], want.take());

    let mut ls = lines(&b.log_path()); // edit an old batch in place: same inode, same size
    let l3 = String::from_utf8(ls[3].clone())
        .unwrap()
        .replace("\"seq\":3", "\"seq\":9");
    ls[3] = l3.into_bytes();
    let mut f = OpenOptions::new().write(true).open(b.log_path()).unwrap();
    f.write_all(&ls.concat()).unwrap();
    drop(f);
    b.own_view.lock().unwrap().recheck = Duration::ZERO;
    let v = b.operator(None);
    assert_eq!(v["log"]["ok"], false);
    assert_eq!(v["work_others_did_for_me"], json!({}));
    assert_eq!(v["pending_this_period"], json!([]));
}
