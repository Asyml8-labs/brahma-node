// SPDX-License-Identifier: AGPL-3.0-only
//! Seeding receipts: the receiver's signed statement that a peer served it a verified chunk.
//!
//! The envelope is the work receipt's (brahma/receipts.py): {"body": {...}, "sig": hex}, an Ed25519
//! signature by the issuing node's identity key over a context string and the canonical JSON of
//! the body (canon.rs). The context differs (SEED_CONTEXT), so a seeding receipt can never pass as
//! a work receipt or the other way round. Body:
//!
//! ```text
//! {"v": 1, "kind": "seed", "issuer": <receiver key>, "server": <serving peer key>,
//!  "manifest": "blake3:<hex>", "package": <name>, "chunk": <index>, "bytes": <length>,
//!  "chunk_hash": <blake3 hex>, "t": <unix ms>}
//! ```
//!
//! A receipt is made only after the chunk's hash matched the signed manifest, and only for chunks
//! a peer served (never for the origin). Receipts are appended to
//! `<node dir>/receipts/seeding.jsonl` (0600), one line per receipt, {"seq", "prev", "receipt"},
//! where prev is the SHA-256 of the previous line (GENESIS before the first), so an edited,
//! reordered or removed line inside the log is caught by `verify`.
//!
//! The credits package (EP4) reads them through the `seed_receipts` op (`page`, `totals`,
//! `verify`). Nothing here counts credits or moves money.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::canon::canon;
use crate::lanmesh::{self, Identity};

pub const VERSION: i64 = 1;
pub const SEED_CONTEXT: &[u8] = b"brahma-seed-receipt-v1|";
/// The `prev` of the first line (brahma/receipts.py GENESIS).
pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
pub const PAGE: usize = 1000;

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// What one receipt says.
pub struct Served<'a> {
    pub server: &'a str,
    pub manifest: &'a str,
    pub package: &'a str,
    pub chunk: usize,
    pub bytes: usize,
    pub chunk_hash: &'a str,
}

pub fn make(ident: &Identity, s: &Served, t_ms: Option<i64>) -> Value {
    let body = json!({"v": VERSION, "kind": "seed", "issuer": ident.key, "server": s.server,
        "manifest": s.manifest, "package": s.package, "chunk": s.chunk, "bytes": s.bytes,
        "chunk_hash": s.chunk_hash, "t": t_ms.unwrap_or_else(now_ms)});
    let mut msg = SEED_CONTEXT.to_vec();
    msg.extend(canon(&body));
    json!({"body": body, "sig": ident.sign(&msg)})
}

/// The body of a seeding receipt whose signature and fields check, or why not.
pub fn verify(r: &Value) -> Result<&serde_json::Map<String, Value>, String> {
    let (Some(b), Some(sig)) = (
        r.get("body").and_then(Value::as_object),
        r.get("sig").and_then(Value::as_str),
    ) else {
        return Err("malformed seeding receipt".into());
    };
    if b.get("v").and_then(Value::as_i64) != Some(VERSION) || b.get("kind") != Some(&json!("seed"))
    {
        return Err("not a seeding receipt".into());
    }
    let key = |k: &str| {
        b.get(k)
            .and_then(Value::as_str)
            .filter(|s| lanmesh::valid_key(s))
    };
    let (Some(issuer), Some(server)) = (key("issuer"), key("server")) else {
        return Err("issuer and server must be public keys".into());
    };
    let mut msg = SEED_CONTEXT.to_vec();
    msg.extend(canon(&Value::Object(b.clone())));
    if !lanmesh::verify(issuer, sig, &msg) {
        return Err("seeding receipt signature does not verify".into());
    }
    for k in ["chunk", "bytes", "t"] {
        if !b.get(k).and_then(Value::as_i64).is_some_and(|n| n >= 0) {
            return Err(format!("bad {k}"));
        }
    }
    let s = |k: &str| b.get(k).and_then(Value::as_str);
    let ok = s("manifest").is_some_and(|m| m.starts_with("blake3:"))
        && s("chunk_hash").is_some_and(|h| h.chars().count() == 64)
        && s("package").is_some_and(|p| p.chars().count() <= 200);
    if !ok {
        return Err("bad manifest, chunk hash or package".into());
    }
    if server == issuer {
        return Err("a node does not receipt itself".into());
    }
    Ok(b)
}

fn sha(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}

struct Tail {
    count: usize,
    prev: String,
}

/// Append-only local log of seeding receipts this node issued (as receiver).
pub struct ReceiptLog {
    path: PathBuf,
    tail: Mutex<Tail>,
}

impl ReceiptLog {
    pub fn open(path: &Path) -> std::io::Result<ReceiptLog> {
        if let Some(d) = path.parent() {
            super::store::private_dir(d)?;
        }
        let mut tail = Tail {
            count: 0,
            prev: GENESIS.to_string(),
        };
        if let Ok(raw) = std::fs::read(path) {
            let mut good = 0;
            for line in raw.split_inclusive(|b| *b == b'\n') {
                if !line.ends_with(b"\n") {
                    break;
                }
                good += line.len();
                tail.count += 1;
                tail.prev = sha(&line[..line.len() - 1]);
            }
            if good < raw.len() {
                // a write cut short by a crash
                log::warn!(
                    "seeding receipts: dropping {} bytes of partial write in {}",
                    raw.len() - good,
                    path.display()
                );
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(path)?
                    .set_len(good as u64)?;
            }
        }
        Ok(ReceiptLog {
            path: path.to_path_buf(),
            tail: Mutex::new(tail),
        })
    }

    pub fn count(&self) -> usize {
        self.tail.lock().unwrap().count
    }

    /// Append receipts with one write and one fsync.
    pub fn append(&self, receipts: &[Value]) -> std::io::Result<()> {
        if receipts.is_empty() {
            return Ok(());
        }
        let mut t = self.tail.lock().unwrap();
        let (mut out, mut prev, mut seq) = (Vec::new(), t.prev.clone(), t.count);
        for r in receipts {
            let line = canon(&json!({"seq": seq, "prev": prev, "receipt": r}));
            prev = sha(&line);
            seq += 1;
            out.extend(line);
            out.push(b'\n');
        }
        let mut f = super::store::private_append(&self.path)?;
        f.write_all(&out)?;
        f.sync_all()?;
        t.count = seq;
        t.prev = prev;
        Ok(())
    }

    fn lines(&self) -> Vec<Vec<u8>> {
        let Ok(f) = std::fs::File::open(&self.path) else {
            return Vec::new();
        };
        std::io::BufReader::new(f)
            .split(b'\n')
            .map_while(Result::ok)
            .collect()
    }

    /// Entries {"seq", "prev", "receipt"} with seq > after, at most `limit`.
    pub fn page(&self, after: i64, limit: usize) -> Vec<Value> {
        let mut out = Vec::new();
        for (i, line) in self.lines().into_iter().enumerate() {
            if (i as i64) <= after {
                continue;
            }
            out.push(
                serde_json::from_slice(&line)
                    .unwrap_or_else(|_| json!({"seq": i, "unreadable": true})),
            );
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    /// {server key: {"chunks", "bytes"}} over verified receipts.
    pub fn totals(&self) -> Value {
        let mut out: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for line in self.lines() {
            let Ok(e) = serde_json::from_slice::<Value>(&line) else {
                continue;
            };
            let Ok(b) = verify(&e["receipt"]) else {
                continue;
            };
            let t = out
                .entry(b["server"].as_str().unwrap_or("").to_string())
                .or_default();
            t.0 += 1;
            t.1 += b["bytes"].as_u64().unwrap_or(0);
        }
        Value::Object(
            out.into_iter()
                .map(|(k, (c, n))| (k, json!({"chunks": c, "bytes": n})))
                .collect(),
        )
    }

    /// Every signature, every seq and the hash chain.
    pub fn verify(&self) -> Value {
        let (mut errors, mut prev, mut n) = (Vec::new(), GENESIS.to_string(), 0);
        for (i, line) in self.lines().into_iter().enumerate() {
            n += 1;
            let check = || -> Result<(), String> {
                let e: Value = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
                if e.get("seq").and_then(Value::as_u64) != Some(i as u64)
                    || e.get("prev").and_then(Value::as_str) != Some(prev.as_str())
                {
                    return Err("chain broken".into());
                }
                verify(&e["receipt"]).map(|_| ())
            };
            if let Err(e) = check() {
                if errors.len() < 20 {
                    errors.push(format!("line {i}: {e}"));
                }
            }
            prev = sha(&line);
        }
        json!({"ok": errors.is_empty(), "count": n, "errors": errors})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served<'a>(server: &'a str, chunk: usize) -> Served<'a> {
        Served {
            server,
            manifest: "blake3:00",
            package: "m/base",
            chunk,
            bytes: 100,
            chunk_hash: GENESIS,
        }
    }

    #[test]
    fn receipts_are_signed_chained_and_distinct_from_work_receipts() {
        let me = Identity::generate();
        let peer = Identity::generate();
        let r = make(&me, &served(&peer.key, 0), Some(5));
        assert_eq!(verify(&r).unwrap()["server"], json!(peer.key));
        let mut bad = r.clone();
        bad["body"]["bytes"] = json!(101);
        assert!(verify(&bad).unwrap_err().contains("signature"));
        // a work receipt's context does not verify as a seeding receipt
        let mut msg = b"brahma-receipt-v1|".to_vec();
        msg.extend(canon(&r["body"]));
        let work = json!({"body": r["body"], "sig": me.sign(&msg)});
        assert!(verify(&work).is_err());
        assert!(verify(&make(&me, &served(&me.key, 0), None))
            .unwrap_err()
            .contains("itself"));

        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("receipts").join("seeding.jsonl");
        let log = ReceiptLog::open(&path).unwrap();
        log.append(&[r.clone(), make(&me, &served(&peer.key, 1), None)])
            .unwrap();
        log.append(&[make(&me, &served(&peer.key, 2), None)])
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(log.count(), 3);
        assert_eq!(log.verify()["ok"], true);
        assert_eq!(log.totals()[&peer.key], json!({"chunks": 3, "bytes": 300}));
        let p = log.page(0, 10);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0]["seq"], 1);
        assert_eq!(p[0]["prev"], json!(sha(&log.lines()[0])));
        assert_eq!(log.page(-1, 1).len(), 1);
        // reopened: the chain goes on; a partial last line is dropped
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(b"{\"seq\":3,").unwrap();
        let log = ReceiptLog::open(&path).unwrap();
        assert_eq!(log.count(), 3);
        log.append(&[make(&me, &served(&peer.key, 3), None)])
            .unwrap();
        assert_eq!(log.verify()["ok"], true);
        assert_eq!(log.verify()["count"], 4);
        // an edited line breaks its signature and the next line's link
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replacen("\"bytes\":100", "\"bytes\":999", 1)).unwrap();
        let v = log.verify();
        assert_eq!(v["ok"], false);
        assert_eq!(v["errors"].as_array().unwrap().len(), 2, "{v}");
        // a removed line breaks the chain
        let lines: Vec<&str> = text.lines().collect();
        std::fs::write(&path, format!("{}\n{}\n", lines[0], lines[2])).unwrap();
        assert_eq!(log.verify()["ok"], false);
    }
}
