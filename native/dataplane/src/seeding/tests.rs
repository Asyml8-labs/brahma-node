// SPDX-License-Identifier: AGPL-3.0-only
//! Fetching and serving together, with peers played in process by a store's own Server (honest,
//! corrupting, offline, busy or cut short) and an origin played by a small HTTP server that
//! answers Range requests.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use futures::future::BoxFuture;
use futures::FutureExt;
use rand::SeedableRng;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::fetch::{classify, Fetcher, Peer, SourceError, PART};
use super::manifest::tests::{model, release};
use super::manifest::{self, Trusted};
use super::origin::Origin;
use super::peers::PeerBook;
use super::policy::DeviceState;
use super::receipts::{self, ReceiptLog};
use super::store::{SeedStore, Server};
use crate::lanmesh::Identity;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Honest,
    /// one bit flipped in every chunk
    Corrupt,
    Offline,
    /// every third chunk call: at its limit
    Busy,
}

struct Local {
    key: String,
    server: Arc<Server>,
    mode: Mode,
    /// chunks asked for (Busy answers too)
    asked: Mutex<Vec<usize>>,
    /// serves this many chunks, then goes offline
    cut_after: Option<usize>,
}

fn answer(r: Result<Value, String>) -> Result<Value, SourceError> {
    r.map_err(|e| classify(&e))
}

impl Peer for Local {
    fn key(&self) -> &str {
        &self.key
    }

    fn have<'a>(&'a self, mhash: &'a str, _: Duration) -> BoxFuture<'a, Result<bool, SourceError>> {
        async move {
            if self.mode == Mode::Offline {
                return Err(SourceError::Transport("peer offline".into()));
            }
            let r = answer(
                self.server
                    .handle("seed_have", &json!({"manifests": [mhash]}), None)
                    .await,
            )?;
            Ok(r["have"].as_array().unwrap().iter().any(|h| h == mhash))
        }
        .boxed()
    }

    fn chunk<'a>(
        &'a self,
        mhash: &'a str,
        index: usize,
        _: usize,
        _: Duration,
    ) -> BoxFuture<'a, Result<Vec<u8>, SourceError>> {
        async move {
            let n = {
                let mut a = self.asked.lock().unwrap();
                a.push(index);
                a.len()
            };
            if self.mode == Mode::Offline || self.cut_after.is_some_and(|c| n > c) {
                return Err(SourceError::Transport("peer offline".into()));
            }
            if self.mode == Mode::Busy && n % 3 == 1 {
                return Err(classify("rate limited"));
            }
            let r = answer(
                self.server
                    .handle(
                        "seed_chunk",
                        &json!({"manifest": mhash, "chunk": index}),
                        None,
                    )
                    .await,
            )?;
            let mut data = STANDARD.decode(r["data"].as_str().unwrap()).unwrap();
            if self.mode == Mode::Corrupt && !data.is_empty() {
                let mid = data.len() / 2;
                data[mid] ^= 1;
            }
            Ok(data)
        }
        .boxed()
    }
}

fn allow_all() -> super::store::Probe {
    Box::new(DeviceState::default)
}

fn server_with(dir: &Path, trusted: &Trusted, tokens: &[String], root: &Path) -> Arc<Server> {
    let store = Arc::new(SeedStore::open(dir, trusted).unwrap());
    for t in tokens {
        store
            .add(&manifest::verify(t, trusted).unwrap(), root, false)
            .unwrap();
    }
    Arc::new(Server::new(store, allow_all(), None))
}

fn local(server: &Arc<Server>, mode: Mode, cut_after: Option<usize>) -> Arc<Local> {
    Arc::new(Local {
        key: Identity::generate().key,
        server: server.clone(),
        mode,
        asked: Mutex::new(Vec::new()),
        cut_after,
    })
}

fn peers(ps: &[&Arc<Local>]) -> Vec<Arc<dyn Peer>> {
    ps.iter().map(|p| (*p).clone() as Arc<dyn Peer>).collect()
}

struct Rx {
    fetcher: Fetcher,
    log: Arc<ReceiptLog>,
    bad: Arc<Mutex<Vec<String>>>,
}

fn receiver(dir: &Path, trusted: &Trusted) -> Rx {
    let book = Arc::new(Mutex::new(PeerBook::open(None)));
    let mut f = Fetcher::new(Arc::new(Identity::generate()), trusted.clone(), book);
    let log = Arc::new(ReceiptLog::open(&dir.join("receipts.jsonl")).unwrap());
    f.receipts = Some(log.clone());
    f.rng = Mutex::new(rand::rngs::StdRng::seed_from_u64(3));
    f.chunk_timeout = Duration::from_secs(5);
    let bad = Arc::new(Mutex::new(Vec::new()));
    let b = bad.clone();
    f.on_bad = Some(Box::new(move |k, _| b.lock().unwrap().push(k.to_string())));
    Rx {
        fetcher: f,
        log,
        bad,
    }
}

fn same_files(a: &Path, b: &Path, token: &str, trusted: &Trusted) {
    for f in manifest::verify(token, trusted).unwrap().files {
        assert_eq!(
            std::fs::read(a.join(&f.path)).unwrap(),
            std::fs::read(b.join(&f.path)).unwrap(),
            "{}",
            f.path
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_manifests_are_refused_before_anything_is_written() {
    let d = tempfile::tempdir().unwrap();
    model(&d.path().join("m"), 7);
    let (_, trusted, tokens) = release(&d.path().join("m"));
    let srv = server_with(
        &d.path().join("seeds"),
        &trusted,
        &tokens,
        &d.path().join("m"),
    );
    let honest = local(&srv, Mode::Honest, None);
    let rx = receiver(d.path(), &trusted);
    let parts: Vec<&str> = tokens[1].split('.').collect();
    let mut sig = crate::auth::jose::b64d(parts[2]).unwrap();
    sig[3] ^= 1;
    let forged = format!(
        "{}.{}.{}",
        parts[0],
        parts[1],
        crate::auth::jose::b64e(&sig)
    );
    let dest = d.path().join("dest");
    for bad in [forged.as_str(), "not a jws", ""] {
        assert!(rx
            .fetcher
            .fetch(bad, &dest, &peers(&[&honest]), &[])
            .await
            .is_err());
    }
    let other = receiver(d.path(), &BTreeMap::new());
    assert!(other
        .fetcher
        .fetch(&tokens[1], &dest, &peers(&[&honest]), &[])
        .await
        .is_err());
    assert!(!dest.exists());
    assert!(honest.asked.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn honest_and_corrupting_peers_give_a_byte_identical_package() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    let (h1, h2) = (
        local(&srv, Mode::Honest, None),
        local(&srv, Mode::Honest, None),
    );
    let evil = local(&srv, Mode::Corrupt, None);
    let rx = receiver(d.path(), &trusted);
    let dest = d.path().join("dest");
    let mut total = 0;
    for t in &tokens {
        let r = rx
            .fetcher
            .fetch(t, &dest, &peers(&[&h1, &evil, &h2]), &[])
            .await
            .unwrap();
        same_files(&md, &dest, t, &trusted);
        assert!(!r.from_peers.contains_key(&evil.key));
        total += r.receipts;
        if r.bad_chunks.contains_key(&evil.key) {
            assert!(r.bad_chunks[&evil.key] <= 2); // dropped after its first bad chunk (2 were in flight)
            assert!(r.dropped.contains(&evil.key));
        }
    }
    assert!(!evil.asked.lock().unwrap().is_empty());
    assert!(rx.fetcher.book.lock().unwrap().score(&evil.key) < 1.0);
    assert!(
        !rx.bad.lock().unwrap().is_empty() && rx.bad.lock().unwrap().iter().all(|k| *k == evil.key)
    );
    // one receipt per chunk, each naming an honest peer, signed by the receiver
    let chunks: usize = tokens
        .iter()
        .map(|t| manifest::verify(t, &trusted).unwrap().chunks.len())
        .sum();
    assert_eq!(total, chunks);
    assert_eq!(rx.log.count(), chunks);
    for e in rx.log.page(-1, 1000) {
        let b = receipts::verify(&e["receipt"]).unwrap().clone();
        assert!(b["server"] == json!(h1.key) || b["server"] == json!(h2.key));
        assert_eq!(b["issuer"], json!(rx.fetcher.ident.key));
    }
    assert_eq!(rx.log.verify()["ok"], true);
    // fetched again: everything reused, nothing asked
    let asked = h1.asked.lock().unwrap().len() + h2.asked.lock().unwrap().len();
    let r = rx
        .fetcher
        .fetch(&tokens[0], &dest, &peers(&[&h1, &h2]), &[])
        .await
        .unwrap();
    assert_eq!(
        r.reused_chunks,
        manifest::verify(&tokens[0], &trusted).unwrap().chunks.len()
    );
    assert_eq!(
        h1.asked.lock().unwrap().len() + h2.asked.lock().unwrap().len(),
        asked
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fetch_cut_short_resumes_without_fetching_verified_chunks_again() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let base = &tokens[0];
    let n = manifest::verify(base, &trusted).unwrap().chunks.len();
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    let flaky = local(&srv, Mode::Honest, Some(4));
    let mut rx = receiver(d.path(), &trusted);
    rx.fetcher.concurrency = 1;
    let dest = d.path().join("dest");
    let e = rx
        .fetcher
        .fetch(base, &dest, &peers(&[&flaky]), &[])
        .await
        .unwrap_err();
    assert_eq!(e.missing.len(), n - 4, "{e}");
    assert!(std::fs::read_dir(dest.join("tokenizer")).is_ok());
    let honest = local(&srv, Mode::Honest, None);
    let r = rx
        .fetcher
        .fetch(base, &dest, &peers(&[&honest]), &[])
        .await
        .unwrap();
    // the 4 chunks served (and the empty file's chunk, its .seed-part already right) are kept
    let asked = honest.asked.lock().unwrap().clone();
    assert!(r.reused_chunks >= 4 && r.reused_chunks + asked.len() == n);
    assert!(asked.iter().all(|i| e.missing.contains(i)));
    same_files(&md, &dest, base, &trusted);
    let leftover = walk(&dest)
        .into_iter()
        .filter(|p| p.ends_with(PART))
        .count();
    assert_eq!(leftover, 0);
}

fn walk(d: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(d).unwrap().flatten() {
        if e.path().is_dir() {
            out.extend(walk(&e.path()));
        } else {
            out.push(e.path().to_string_lossy().into_owned());
        }
    }
    out
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_stale_file_is_repaired_into_a_new_inode() {
    use std::os::unix::fs::MetadataExt;
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    let honest = local(&srv, Mode::Honest, None);
    let rx = receiver(d.path(), &trusted);
    let dest = d.path().join("dest");
    std::fs::create_dir_all(&dest).unwrap();
    // a hard link to a copy of the source, one byte changed: fetched in place it must not be written through
    let src = d.path().join("elsewhere.safetensors");
    let mut data = std::fs::read(md.join("dense.safetensors")).unwrap();
    data[10] ^= 1;
    std::fs::write(&src, &data).unwrap();
    std::fs::hard_link(&src, dest.join("dense.safetensors")).unwrap();
    let before = std::fs::metadata(&src).unwrap().ino();
    let r = rx
        .fetcher
        .fetch(&tokens[0], &dest, &peers(&[&honest]), &[])
        .await
        .unwrap();
    assert!(r.reused_chunks >= 5); // the dense file's good chunks were kept
    same_files(&md, &dest, &tokens[0], &trusted);
    assert_eq!(std::fs::read(&src).unwrap(), data);
    assert_ne!(
        std::fs::metadata(dest.join("dense.safetensors"))
            .unwrap()
            .ino(),
        before
    );
    let asked = honest.asked.lock().unwrap().clone();
    assert!(
        asked.contains(&1) && !(2..=6).any(|i| asked.contains(&i)),
        "{asked:?}"
    ); // only the changed one
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_symlink_out_of_the_destination_is_refused() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let rx = receiver(d.path(), &trusted);
    let dest = d.path().join("dest");
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::create_dir_all(d.path().join("outside")).unwrap();
    std::os::unix::fs::symlink(d.path().join("outside"), dest.join("tokenizer")).unwrap();
    let e = rx
        .fetcher
        .fetch(&tokens[0], &dest, &[], &[])
        .await
        .unwrap_err();
    assert!(e.message.contains("outside the destination"), "{e}");
    assert_eq!(
        std::fs::read_dir(d.path().join("outside")).unwrap().count(),
        0
    );
}

/// A tiny HTTP/1.1 server for `root` that answers Range requests (and 404s), counting requests.
async fn origin_server(root: std::path::PathBuf) -> (SocketAddr, Arc<AtomicUsize>) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    tokio::spawn(async move {
        loop {
            let (mut s, _) = l.accept().await.unwrap();
            let (root, h) = (root.clone(), h.clone());
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 1024];
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = s.read(&mut tmp).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                h.fetch_add(1, Ordering::SeqCst);
                let text = String::from_utf8_lossy(&buf).to_string();
                let path = text
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .trim_start_matches('/')
                    .replace("%2B", "+");
                let range = text.lines().find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("range: bytes=")
                        .map(String::from)
                });
                let resp = match std::fs::read(root.join(&path)) {
                    Err(_) => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
                    Ok(data) => {
                        let (a, b) = range
                            .unwrap()
                            .split_once('-')
                            .map(|(a, b)| {
                                (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
                            })
                            .unwrap();
                        if a >= data.len() {
                            b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\n\r\n"
                                .to_vec()
                        } else {
                            let body = &data[a..=b.min(data.len() - 1)];
                            let mut r = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\r\n",
                                body.len()
                            )
                            .into_bytes();
                            r.extend_from_slice(body);
                            r
                        }
                    }
                };
                let _ = s.write_all(&resp).await;
            });
        }
    });
    (addr, hits)
}

#[tokio::test(flavor = "multi_thread")]
async fn with_every_peer_offline_the_origin_serves_the_package() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    let offline = local(&srv, Mode::Offline, None);
    let (addr, hits) = origin_server(md.clone()).await;
    let (bad_addr, _) = origin_server(d.path().join("nothing")).await;
    let origins = [
        Origin::new(&format!("http://{bad_addr}/"), true).unwrap(), // 404s: the next origin
        Origin::new(&format!("http://{addr}"), true).unwrap(),
    ];
    let rx = receiver(d.path(), &trusted);
    let dest = d.path().join("dest");
    for t in &tokens {
        let man = manifest::verify(t, &trusted).unwrap();
        let r = rx
            .fetcher
            .fetch(t, &dest, &peers(&[&offline]), &origins)
            .await
            .unwrap();
        assert_eq!(r.from_origin, man.total_size);
        assert!(r.from_peers.is_empty() && r.receipts == 0); // origins earn no receipts
        same_files(&md, &dest, t, &trusted);
    }
    assert!(hits.load(Ordering::SeqCst) > 0);
    assert_eq!(rx.log.count(), 0);
    assert!(rx.fetcher.book.lock().unwrap().score(&offline.key) < 1.0); // unreachable: a light penalty
                                                                        // no peer and no origin: the missing chunks are named
    let rx = receiver(d.path(), &trusted);
    let e = rx
        .fetcher
        .fetch(&tokens[1], &d.path().join("dest2"), &[], &[])
        .await
        .unwrap_err();
    assert_eq!(
        e.missing.len(),
        manifest::verify(&tokens[1], &trusted).unwrap().chunks.len()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_peer_is_retried_without_penalty() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    let busy = local(&srv, Mode::Busy, None);
    let rx = receiver(d.path(), &trusted);
    let dest = d.path().join("dest");
    let r = rx
        .fetcher
        .fetch(&tokens[0], &dest, &peers(&[&busy]), &[])
        .await
        .unwrap();
    assert_eq!(r.from_peers.len(), 1);
    assert_eq!(rx.fetcher.book.lock().unwrap().score(&busy.key), 1.0);
    assert!(rx.fetcher.stats.lock().unwrap()["busy"] > 0);
    same_files(&md, &dest, &tokens[0], &trusted);
}

#[tokio::test(flavor = "multi_thread")]
async fn serving_follows_the_policy_rate_limits_and_the_disk() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let man = manifest::verify(&tokens[0], &trusted).unwrap();
    let store = Arc::new(SeedStore::open(&d.path().join("seeds"), &trusted).unwrap());
    store.add(&man, &md, false).unwrap();
    // the device is in use: refused with the reason, nothing read
    let in_use: super::store::Probe = Box::new(|| DeviceState {
        idle_s: Some(1.0),
        ..DeviceState::default()
    });
    let srv = Server::new(store.clone(), in_use, None);
    let e = srv
        .handle("seed_have", &json!({"manifests": [man.hash]}), None)
        .await
        .unwrap_err();
    assert_eq!(e, "not serving: the device is in use");
    assert_eq!(classify(&e), SourceError::Refused(e.clone()));
    assert_eq!(srv.summary()["serving"], false);
    // served: have, chunk, bad input
    let srv = Server::new(store.clone(), allow_all(), None);
    let have = srv
        .handle(
            "seed_have",
            &json!({"manifests": [man.hash, "blake3:00", 3]}),
            None,
        )
        .await
        .unwrap();
    assert_eq!(have, json!({"have": [man.hash]}));
    let c = srv
        .handle(
            "seed_chunk",
            &json!({"manifest": man.hash, "chunk": 1}),
            None,
        )
        .await
        .unwrap();
    assert!(man.chunk_ok(1, &STANDARD.decode(c["data"].as_str().unwrap()).unwrap()));
    for bad in [
        json!({"manifest": man.hash, "chunk": 999}),
        json!({"manifest": "x", "chunk": 0}),
        json!([]),
    ] {
        assert!(srv.handle("seed_chunk", &bad, None).await.is_err(), "{bad}");
    }
    let many: Vec<String> = (0..257).map(|_| man.hash.clone()).collect();
    assert!(srv
        .handle("seed_have", &json!({"manifests": many}), None)
        .await
        .is_err());
    // a file changed underneath: that chunk is never sent, and the package is dropped
    let mut data = std::fs::read(md.join("arch.json")).unwrap();
    data[0] ^= 1;
    std::fs::write(md.join("arch.json"), data).unwrap();
    let e = srv
        .handle(
            "seed_chunk",
            &json!({"manifest": man.hash, "chunk": 0}),
            None,
        )
        .await
        .unwrap_err();
    assert_eq!(e, "not held");
    assert!(store.get(&man.hash).is_none());
    assert_eq!(srv.summary()["dropped_corrupt"], 1);
    assert!(SeedStore::open(&d.path().join("seeds"), &trusted)
        .unwrap()
        .hashes()
        .is_empty());
    // and seed_add refuses it now
    assert!(store
        .add(&man, &md, false)
        .unwrap_err()
        .contains("do not match"));
    // per source: 32 at once, then rate limited
    let ip = Some("198.51.100.7".parse().unwrap());
    let mut limited = 0;
    for _ in 0..40 {
        if srv.handle("seed_have", &json!({"manifests": []}), ip).await
            == Err("rate limited".into())
        {
            limited += 1;
        }
    }
    assert!((7..=9).contains(&limited), "{limited}");
    assert!(srv
        .handle(
            "seed_have",
            &json!({"manifests": []}),
            Some("198.51.100.8".parse().unwrap())
        )
        .await
        .is_ok());
}

#[tokio::test(flavor = "multi_thread")]
async fn held_packages_survive_a_restart_and_the_byte_cap_holds() {
    let d = tempfile::tempdir().unwrap();
    let md = d.path().join("m");
    model(&md, 7);
    let (_, trusted, tokens) = release(&md);
    let srv = server_with(&d.path().join("seeds"), &trusted, &tokens, &md);
    assert_eq!(srv.store.packages().len(), tokens.len());
    let again = SeedStore::open(&d.path().join("seeds"), &trusted).unwrap();
    assert_eq!(again.hashes(), srv.store.hashes());
    // another release key: the held manifests no longer verify and are not served
    assert!(SeedStore::open(&d.path().join("seeds"), &BTreeMap::new())
        .unwrap()
        .hashes()
        .is_empty());
    // 64 KiB a second over all peers: four 64 KiB chunks take about three seconds
    let man = manifest::verify(&tokens[0], &trusted).unwrap();
    let capped = Server::new(srv.store.clone(), allow_all(), Some(65536.0));
    let t = std::time::Instant::now();
    for i in 1..5 {
        capped
            .handle(
                "seed_chunk",
                &json!({"manifest": man.hash, "chunk": i}),
                None,
            )
            .await
            .unwrap();
    }
    assert!(
        t.elapsed() >= Duration::from_millis(2500),
        "{:?}",
        t.elapsed()
    );
}
