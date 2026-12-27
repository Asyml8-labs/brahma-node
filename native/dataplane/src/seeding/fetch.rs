// SPDX-License-Identifier: AGPL-3.0-only
//! Fetching a package: signed manifest first, then chunks from many peers, each checked before
//! it is written (docs/seeding.md, "Fetch rules").
//!
//! 1. The manifest is verified (manifest.rs): trusted release key, signature, well-formed and
//!    self-consistent contents. Until it passes, nothing is created or written under `dest`.
//! 2. Resume: every file of the package already under `dest` (complete, or a `.seed-part` left by
//!    an interrupted fetch) is read and each chunk hashed; chunks that match are kept and not
//!    fetched again. No separate state file is needed, so a fetch killed at any moment resumes the
//!    same way.
//! 3. Each peer is asked once whether it holds the manifest (seed_have). Peers that do are the
//!    candidates; a peer that cannot be reached counts one failure.
//! 4. `concurrency` workers fetch the missing chunks. Each picks a candidate by penalty-book weight
//!    (peers.rs), at most `per_peer` requests in flight per peer, never one this fetch dropped,
//!    never a blocked one, never one that already failed this chunk. A chunk is hashed before it is
//!    written:
//!    - right hash: written at its offset in the file's `.seed-part`, the peer's score rises, and
//!      the receiver signs a seeding receipt for it (receipts.rs);
//!    - wrong hash: the peer is dropped for the rest of this fetch and penalized (and the node's
//!      compute reputation hears of it); the chunk goes back to another source;
//!    - not held or refused (policy, rate limit): another source, no penalty;
//!    - busy (its rate limit, or the federation port's budget for calls without a session): asked
//!      again after a short random back-off, up to BUSY_RETRIES times, then another source;
//!    - timeout or error: a light penalty; after `max_peer_fails` the peer is dropped for this fetch.
//! 5. A chunk no peer can serve is read from the origins in order (origin.rs), checked the same way.
//! 6. When every chunk is in, each `.seed-part` is flushed and renamed over its file (a new inode, so
//!    a hard link elsewhere is never written through), and the package is offered for serving.
//!
//! If chunks are still missing, FetchError names them; what was verified stays on disk for the
//! next try.
//!
//! Peers are reached over Control on their federation port, TLS pinned to their Ed25519 key
//! (fedcert.rs), so the key a receipt names is the key that answered. The seed ops are open there
//! without a session.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use futures::future::BoxFuture;
use futures::FutureExt;
use rand::rngs::StdRng;
use rand::Rng;
use serde_json::{json, Value};
use tonic::transport::Channel;

use super::blake3;
use super::manifest::{self, Manifest, Trusted};
use super::origin::Origin;
use super::peers::{short, PeerBook};
use super::receipts::{self, ReceiptLog, Served};
use super::store::{file_of, SeedStore, NOT_HELD, NOT_SERVING, RATE_LIMITED};
use crate::lanmesh::Identity;
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;

pub const PART: &str = ".seed-part";
pub const RECEIPT_FLUSH: usize = 64;
/// "busy" answers from one peer for one chunk before trying elsewhere
pub const BUSY_RETRIES: u32 = 8;
const BUSY_BACKOFF_S: f64 = 0.05;
/// A dropped connection or a busy origin, before the chunk counts as failed.
pub const ORIGIN_TRIES: u32 = 5;
/// Doubles each time.
const ORIGIN_BACKOFF_S: f64 = 0.5;

/// Why a source did not give a chunk.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceError {
    /// it does not hold this package or chunk (no penalty)
    NotHeld(String),
    /// it declined for now: its contribution policy (no penalty)
    Refused(String),
    /// at its limit for this caller right now: try again shortly, no penalty
    Busy(String),
    /// timeout, connection failure or a malformed reply (a light penalty for a peer)
    Transport(String),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::NotHeld(m)
            | SourceError::Refused(m)
            | SourceError::Busy(m)
            | SourceError::Transport(m) => f.write_str(m),
        }
    }
}

/// A peer that may serve chunks, known by its key.
pub trait Peer: Send + Sync {
    fn key(&self) -> &str;
    fn have<'a>(
        &'a self,
        mhash: &'a str,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<bool, SourceError>>;
    fn chunk<'a>(
        &'a self,
        mhash: &'a str,
        index: usize,
        length: usize,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<Vec<u8>, SourceError>>;
}

/// A peer's seed ops over Control on a channel pinned to its key.
pub struct GrpcPeer {
    pub key: String,
    pub address: String,
    pub channel: Channel,
}

/// A Control error answer as a SourceError.
pub fn classify(msg: &str) -> SourceError {
    let m: String = msg.chars().take(300).collect();
    if msg.contains(NOT_HELD) {
        SourceError::NotHeld(m)
    } else if msg.contains(RATE_LIMITED) {
        SourceError::Busy(m)
    } else if msg.contains(NOT_SERVING) {
        SourceError::Refused(m)
    } else {
        SourceError::Transport(m)
    }
}

impl GrpcPeer {
    async fn call(
        &self,
        op: &str,
        payload: Value,
        timeout: Duration,
    ) -> Result<Value, SourceError> {
        let req = pb::ControlRequest {
            op: op.into(),
            json: payload.to_string(),
        };
        let mut c = ClusterMeshServiceClient::new(self.channel.clone());
        let r = tokio::time::timeout(timeout, c.control(req))
            .await
            .map_err(|_| SourceError::Transport(format!("{op}: timed out")))?;
        let r = match r {
            Ok(r) => r.into_inner(),
            Err(s) if s.code() == tonic::Code::ResourceExhausted => {
                return Err(SourceError::Busy(s.message().chars().take(300).collect()))
            }
            Err(s) => {
                let m: String = s.message().chars().take(300).collect();
                return Err(SourceError::Transport(format!("{:?}: {m}", s.code())));
            }
        };
        if !r.ok {
            return Err(classify(&r.error));
        }
        serde_json::from_str(&r.json).map_err(|e| SourceError::Transport(format!("{op}: {e}")))
    }
}

impl Peer for GrpcPeer {
    fn key(&self) -> &str {
        &self.key
    }

    fn have<'a>(
        &'a self,
        mhash: &'a str,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<bool, SourceError>> {
        async move {
            let r = self
                .call("seed_have", json!({"manifests": [mhash]}), timeout)
                .await?;
            Ok(r.get("have")
                .and_then(Value::as_array)
                .is_some_and(|h| h.iter().any(|x| x == mhash)))
        }
        .boxed()
    }

    fn chunk<'a>(
        &'a self,
        mhash: &'a str,
        index: usize,
        length: usize,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<Vec<u8>, SourceError>> {
        async move {
            let r = self
                .call(
                    "seed_chunk",
                    json!({"manifest": mhash, "chunk": index}),
                    timeout,
                )
                .await?;
            let data = r.get("data").and_then(Value::as_str);
            let Some(data) = data.filter(|d| d.len() <= 4 * (length / 3 + 2)) else {
                return Err(SourceError::Transport(
                    "malformed or oversized chunk reply".into(),
                ));
            };
            STANDARD
                .decode(data)
                .map_err(|_| SourceError::Transport("chunk reply is not base64".into()))
        }
        .boxed()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FetchError {
    pub message: String,
    pub missing: Vec<usize>,
}

impl FetchError {
    fn new(message: impl Into<String>) -> Self {
        FetchError {
            message: message.into(),
            missing: Vec::new(),
        }
    }
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Default, Clone)]
pub struct FetchResult {
    pub manifest: String,
    pub package: String,
    pub bytes: u64,
    pub reused_chunks: usize,
    /// key -> bytes
    pub from_peers: BTreeMap<String, u64>,
    pub from_origin: u64,
    /// keys dropped during this fetch
    pub dropped: Vec<String>,
    /// key -> bad chunks served
    pub bad_chunks: BTreeMap<String, u64>,
    pub receipts: usize,
    pub seconds: f64,
}

impl FetchResult {
    pub fn to_json(&self) -> Value {
        json!({"manifest": self.manifest, "package": self.package, "bytes": self.bytes,
               "reused_chunks": self.reused_chunks, "from_peers": self.from_peers,
               "from_origin": self.from_origin, "dropped": self.dropped,
               "receipts": self.receipts, "seconds": self.seconds})
    }
}

/// The file for package path `path` under `dest`; refuses one whose directory resolves outside it
/// (a symlink on the way).
fn target(dest: &Path, path: &str) -> Result<PathBuf, String> {
    let fp = file_of(dest, path);
    let root = dest
        .canonicalize()
        .map_err(|e| format!("{}: {e}", dest.display()))?;
    let mut existing = fp.parent().unwrap_or(dest).to_path_buf();
    let mut rest = Vec::new();
    while std::fs::symlink_metadata(&existing).is_err() {
        rest.push(
            existing
                .file_name()
                .map(|n| n.to_os_string())
                .unwrap_or_default(),
        );
        if !existing.pop() {
            break;
        }
    }
    let mut real = existing
        .canonicalize()
        .map_err(|_| format!("{path} resolves outside the destination"))?;
    real.extend(rest.iter().rev());
    if !real.starts_with(&root) {
        return Err(format!("{path} resolves outside the destination"));
    }
    Ok(fp)
}

fn part_of(fp: &Path) -> PathBuf {
    let mut s = fp.as_os_str().to_os_string();
    s.push(PART);
    PathBuf::from(s)
}

/// What resume found for one unfinished file: chunks to copy from a stale final file.
type ReadFrom = HashMap<String, HashSet<usize>>;

/// Chunks already present and correct; the files already complete; per unfinished file, the
/// chunks to copy from a stale final file into its .seed-part.
fn scan(
    man: &Manifest,
    dest: &Path,
) -> Result<(HashSet<usize>, HashSet<String>, ReadFrom), String> {
    let (mut have, mut done, mut read_from) = (HashSet::new(), HashSet::new(), ReadFrom::new());
    for f in &man.files {
        let fp = target(dest, &f.path)?;
        let part = part_of(&fp);
        let mut got: [Option<HashSet<usize>>; 2] = [None, None];
        for (slot, cand) in got.iter_mut().zip([&fp, &part]) {
            if std::fs::symlink_metadata(cand).is_ok_and(|m| m.file_type().is_symlink()) {
                continue;
            }
            let Ok(mut fh) = File::open(cand) else {
                continue;
            };
            let mut ok = HashSet::new();
            for i in f.first..f.first + f.count {
                let (_, off, n) = man.locate(i).expect("a chunk of the manifest");
                use std::io::{Read, Seek, SeekFrom};
                let mut buf = Vec::with_capacity(n);
                if fh.seek(SeekFrom::Start(off)).is_ok()
                    && (&mut fh).take(n as u64).read_to_end(&mut buf).is_ok()
                    && blake3::hex(&buf) == man.chunks[i]
                {
                    ok.insert(i);
                }
            }
            *slot = Some(ok);
        }
        let [final_ok, part_ok] = got;
        let (final_ok, part_ok) = (final_ok.unwrap_or_default(), part_ok.unwrap_or_default());
        let size = std::fs::metadata(&fp).map(|m| m.len()).ok();
        if final_ok.len() == f.count && size == Some(f.size) {
            have.extend(final_ok);
            done.insert(f.path.clone());
            continue;
        }
        // the .seed-part keeps its own verified chunks in place; those only in a stale final file
        // are copied into it (open_parts)
        let copy: HashSet<usize> = final_ok.difference(&part_ok).copied().collect();
        have.extend(final_ok.iter().chain(&part_ok));
        if !copy.is_empty() {
            read_from.insert(f.path.clone(), copy);
        }
    }
    Ok((have, done, read_from))
}

#[cfg(unix)]
fn pwrite(f: &File, data: &[u8], off: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.write_all_at(data, off)
}

#[cfg(windows)]
fn pwrite(f: &File, mut data: &[u8], mut off: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let n = f.seek_write(data, off)?;
        data = &data[n..];
        off += n as u64;
    }
    Ok(())
}

type Parts = HashMap<String, Arc<File>>;

/// An open .seed-part per unfinished file, sized, holding every verified chunk already found.
fn open_parts(
    man: &Manifest,
    dest: &Path,
    read_from: &ReadFrom,
    done: &HashSet<String>,
) -> Result<Parts, String> {
    let mut parts = Parts::new();
    for f in man.files.iter().filter(|f| !done.contains(&f.path)) {
        let fp = target(dest, &f.path)?;
        let io = |e: std::io::Error| format!("{}: {e}", fp.display());
        if let Some(d) = fp.parent() {
            std::fs::create_dir_all(d).map_err(io)?;
        }
        let mut o = std::fs::OpenOptions::new();
        o.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o644).custom_flags(libc::O_NOFOLLOW);
        }
        let part = o.open(part_of(&fp)).map_err(io)?;
        // it grows as chunks arrive, so its size on disk is the download's progress (the app
        // reads it); one left by a longer version of the file is cut down
        if part.metadata().map_err(io)?.len() > f.size {
            part.set_len(f.size).map_err(io)?;
        }
        if let Some(copy) = read_from.get(&f.path) {
            let mut idx: Vec<usize> = copy.iter().copied().collect();
            idx.sort();
            for i in idx {
                let (_, off, n) = man.locate(i).expect("a chunk of the manifest");
                let data = super::store::read_range(dest, &f.path, off, n).map_err(io)?;
                pwrite(&part, &data, off).map_err(io)?;
            }
        }
        parts.insert(f.path.clone(), Arc::new(part));
    }
    Ok(parts)
}

/// Flush each .seed-part and rename it over its file.
fn finish(man: &Manifest, dest: &Path, parts: Parts) -> Result<(), String> {
    for f in &man.files {
        let Some(part) = parts.get(&f.path) else {
            continue;
        };
        let fp = target(dest, &f.path)?;
        let io = |e: std::io::Error| format!("{}: {e}", fp.display());
        part.sync_all().map_err(io)?;
        std::fs::rename(part_of(&fp), &fp).map_err(io)?;
    }
    drop(parts);
    #[cfg(unix)]
    if let Ok(d) = File::open(dest) {
        let _ = d.sync_all();
    }
    Ok(())
}

/// Called with (peer key, reason) for every bad chunk (the node's compute reputation).
pub type OnBad = Box<dyn Fn(&str, &str) + Send + Sync>;

pub struct Fetcher {
    pub ident: Arc<Identity>,
    pub trusted: Trusted,
    pub book: Arc<Mutex<PeerBook>>,
    pub receipts: Option<Arc<ReceiptLog>>,
    pub store: Option<Arc<SeedStore>>,
    pub on_bad: Option<OnBad>,
    pub concurrency: usize,
    pub per_peer: usize,
    pub chunk_timeout: Duration,
    pub max_peer_fails: u32,
    /// the first wait before asking an origin again (ORIGIN_BACKOFF_S; tests set it lower)
    pub origin_backoff_s: f64,
    pub rng: Mutex<StdRng>,
    pub stats: Mutex<BTreeMap<String, u64>>,
}

/// One fetch's shared state.
#[derive(Default)]
struct St {
    queue: VecDeque<usize>,
    /// chunk -> peer keys that failed it this fetch
    tried: HashMap<usize, HashSet<String>>,
    /// (chunk, peer) -> busy answers
    busy_n: HashMap<(usize, String), u32>,
    dropped: HashSet<String>,
    fails: HashMap<String, u32>,
    inflight: HashMap<String, usize>,
    failed: Vec<usize>,
    receipts: Vec<Value>,
    res: FetchResult,
}

enum Outcome {
    Ok(Vec<u8>),
    Bad,
    Busy,
    Skip,
    Error,
}

impl Fetcher {
    pub fn new(ident: Arc<Identity>, trusted: Trusted, book: Arc<Mutex<PeerBook>>) -> Fetcher {
        Fetcher {
            ident,
            trusted,
            book,
            receipts: None,
            store: None,
            on_bad: None,
            concurrency: 8,
            per_peer: 2,
            chunk_timeout: Duration::from_secs(30),
            max_peer_fails: 3,
            origin_backoff_s: ORIGIN_BACKOFF_S,
            rng: Mutex::new(rand::SeedableRng::from_entropy()),
            stats: Mutex::new(BTreeMap::new()),
        }
    }

    fn stat(&self, k: &str) {
        *self.stats.lock().unwrap().entry(k.into()).or_default() += 1;
    }

    fn rand(&self) -> f64 {
        self.rng.lock().unwrap().gen()
    }

    pub async fn fetch(
        &self,
        token: &str,
        dest: &Path,
        peers: &[Arc<dyn Peer>],
        origins: &[Origin],
    ) -> Result<FetchResult, FetchError> {
        // 1. nothing is written before this passes
        let man = Arc::new(manifest::verify(token, &self.trusted).map_err(FetchError::new)?);
        let t0 = Instant::now();
        std::fs::create_dir_all(dest)
            .map_err(|e| FetchError::new(format!("{}: {e}", dest.display())))?;
        for f in &man.files {
            target(dest, &f.path).map_err(FetchError::new)?;
        }
        // 2. resume
        let (m, d) = (man.clone(), dest.to_path_buf());
        let (have, done, read_from) = blocking(move || scan(&m, &d)).await?;
        let mut res = FetchResult {
            manifest: man.hash.clone(),
            package: man.package.clone(),
            bytes: man.total_size,
            reused_chunks: have.len(),
            ..FetchResult::default()
        };
        let missing: Vec<usize> = (0..man.chunks.len())
            .filter(|i| !have.contains(i))
            .collect();
        if !missing.is_empty() || done.len() < man.files.len() {
            let (m, d) = (man.clone(), dest.to_path_buf());
            let parts = blocking(move || open_parts(&m, &d, &read_from, &done)).await?;
            if !missing.is_empty() {
                res = self.run(&man, missing, &parts, peers, origins, res).await?;
            }
            let (m, d) = (man.clone(), dest.to_path_buf());
            blocking(move || finish(&m, &d, parts)).await?;
        }
        if let Some(store) = &self.store {
            store.add(&man, dest, true).map_err(FetchError::new)?;
        }
        res.seconds = (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        self.stat("fetches");
        log::info!(
            "seeding: {} fetched ({} bytes; {} chunks reused, {} peers served, {} bytes from origin, \
             {} peers dropped)",
            man.package,
            man.total_size,
            res.reused_chunks,
            res.from_peers.len(),
            res.from_origin,
            res.dropped.len()
        );
        Ok(res)
    }

    async fn probe(&self, man: &Manifest, peers: &[Arc<dyn Peer>]) -> Vec<Arc<dyn Peer>> {
        let mut seen = HashSet::new();
        let uniq: Vec<&Arc<dyn Peer>> = peers
            .iter()
            .filter(|p| p.key() != self.ident.key && seen.insert(p.key().to_string()))
            .collect();
        let timeout = self.chunk_timeout.min(Duration::from_secs(10));
        let one = |p: &Arc<dyn Peer>| {
            let p = p.clone();
            async move {
                if self.book.lock().unwrap().blocked(p.key()) {
                    return None;
                }
                for attempt in 0..BUSY_RETRIES {
                    match p.have(&man.hash, timeout).await {
                        Ok(true) => return Some(p),
                        Ok(false) | Err(SourceError::NotHeld(_) | SourceError::Refused(_)) => {
                            return None
                        }
                        Err(SourceError::Busy(_)) => {
                            tokio::time::sleep(Duration::from_secs_f64(
                                BUSY_BACKOFF_S * 2f64.powi(attempt as i32),
                            ))
                            .await
                        }
                        Err(SourceError::Transport(e)) => {
                            let why: String = e.chars().take(80).collect();
                            self.book
                                .lock()
                                .unwrap()
                                .fail(p.key(), &format!("unreachable: {why}"));
                            return None;
                        }
                    }
                }
                None
            }
        };
        futures::future::join_all(uniq.into_iter().map(one))
            .await
            .into_iter()
            .flatten()
            .collect()
    }

    async fn flush_receipts(&self, st: &Mutex<St>) {
        let batch = std::mem::take(&mut st.lock().unwrap().receipts);
        let (Some(log), false) = (&self.receipts, batch.is_empty()) else {
            return;
        };
        let (log, n) = (log.clone(), batch.len());
        match tokio::task::spawn_blocking(move || log.append(&batch)).await {
            Ok(Ok(())) => st.lock().unwrap().res.receipts += n,
            Ok(Err(e)) => log::warn!("seeding: cannot write receipts: {e}"),
            Err(e) => log::warn!("seeding: cannot write receipts: {e}"),
        }
    }

    async fn origin_chunk(
        &self,
        man: &Arc<Manifest>,
        i: usize,
        parts: &Parts,
        origins: &[Origin],
    ) -> Option<u64> {
        let (f, off, n) = man.locate(i)?;
        for o in origins {
            let mut got = None;
            for attempt in 0..ORIGIN_TRIES {
                match o
                    .chunk(
                        &f.path,
                        off,
                        n,
                        self.chunk_timeout.max(Duration::from_secs(60)),
                    )
                    .await
                {
                    Ok(d) => {
                        got = Some(d);
                        break;
                    }
                    Err(e) => {
                        self.stat("origin_errors");
                        log::info!(
                            "seeding: origin {} chunk {i} of {}: {e}",
                            o.base,
                            man.package
                        );
                        if !matches!(e, SourceError::Transport(_)) || attempt + 1 == ORIGIN_TRIES {
                            break;
                        }
                        let wait =
                            self.origin_backoff_s * 2f64.powi(attempt as i32) * (0.5 + self.rand());
                        tokio::time::sleep(Duration::from_secs_f64(wait)).await;
                    }
                }
            }
            let Some(data) = got else {
                continue;
            };
            let (data, ok) = check(man, i, data).await;
            if !ok {
                self.stat("origin_bad");
                log::warn!(
                    "seeding: origin {} served a bad chunk {i} of {}",
                    o.base,
                    man.package
                );
                continue;
            }
            if write(parts, &f.path, data, off).await.is_ok() {
                return Some(n as u64);
            }
        }
        None
    }

    async fn run(
        &self,
        man: &Arc<Manifest>,
        missing: Vec<usize>,
        parts: &Parts,
        peers: &[Arc<dyn Peer>],
        origins: &[Origin],
        res: FetchResult,
    ) -> Result<FetchResult, FetchError> {
        let cands = if peers.is_empty() {
            Vec::new()
        } else {
            self.probe(man, peers).await
        };
        let keys: Vec<String> = cands.iter().map(|p| p.key().to_string()).collect();
        let by_key: HashMap<String, Arc<dyn Peer>> = cands
            .into_iter()
            .map(|p| (p.key().to_string(), p))
            .collect();
        let workers = self.concurrency.min(missing.len());
        let st = Mutex::new(St {
            queue: missing.into(),
            res,
            ..St::default()
        });
        let notify = tokio::sync::Notify::new();
        // (peers free to ask for chunk i, whether a busy peer could take it later)
        let eligible = |s: &St, i: usize| {
            let book = self.book.lock().unwrap();
            let (mut free, mut busy) = (Vec::new(), false);
            for k in &keys {
                if s.dropped.contains(k)
                    || s.tried.get(&i).is_some_and(|t| t.contains(k))
                    || book.blocked(k)
                {
                    continue;
                }
                if s.inflight.get(k).copied().unwrap_or(0) >= self.per_peer {
                    busy = true;
                } else {
                    free.push(k.clone());
                }
            }
            (free, busy)
        };
        let worker = || async {
            loop {
                let Some(i) = st.lock().unwrap().queue.pop_front() else {
                    return;
                };
                let (f, off, length) = man.locate(i).expect("a chunk of the manifest");
                loop {
                    let key = loop {
                        let wake = notify.notified();
                        {
                            let mut s = st.lock().unwrap();
                            let (free, busy) = eligible(&s, i);
                            if !free.is_empty() || !busy {
                                let key = {
                                    let mut rng = self.rng.lock().unwrap();
                                    self.book.lock().unwrap().pick(&free, &mut *rng)
                                };
                                if let Some(k) = &key {
                                    *s.inflight.entry(k.clone()).or_default() += 1;
                                }
                                break key;
                            }
                        }
                        wake.await;
                    };
                    let Some(key) = key else {
                        // no peer left for this chunk: the origins
                        match self.origin_chunk(man, i, parts, origins).await {
                            Some(n) => st.lock().unwrap().res.from_origin += n,
                            None => st.lock().unwrap().failed.push(i),
                        }
                        break;
                    };
                    let peer = &by_key[&key];
                    let got = tokio::time::timeout(
                        self.chunk_timeout + Duration::from_secs(1),
                        peer.chunk(&man.hash, i, length, self.chunk_timeout),
                    )
                    .await;
                    let outcome = match got {
                        Ok(Ok(data)) => match check(man, i, data).await {
                            (data, true) => Outcome::Ok(data),
                            (_, false) => Outcome::Bad,
                        },
                        Ok(Err(SourceError::Busy(_))) => Outcome::Busy,
                        Ok(Err(SourceError::NotHeld(_) | SourceError::Refused(_))) => Outcome::Skip,
                        Ok(Err(SourceError::Transport(e))) => {
                            log::info!(
                                "seeding: peer {} chunk {i} of {}: {e}",
                                short(&key),
                                man.package
                            );
                            Outcome::Error
                        }
                        Err(_) => Outcome::Error,
                    };
                    {
                        let mut s = st.lock().unwrap();
                        *s.inflight.entry(key.clone()).or_default() -= 1;
                        notify.notify_waiters();
                    }
                    let outcome = match outcome {
                        Outcome::Ok(data) => {
                            let n = data.len();
                            if write(parts, &f.path, data, off).await.is_err() {
                                st.lock().unwrap().failed.push(i);
                                break;
                            }
                            self.book.lock().unwrap().good(&key);
                            let r = receipts::make(
                                &self.ident,
                                &Served {
                                    server: &key,
                                    manifest: &man.hash,
                                    package: &man.package,
                                    chunk: i,
                                    bytes: n,
                                    chunk_hash: &man.chunks[i],
                                },
                                None,
                            );
                            let flush = {
                                let mut s = st.lock().unwrap();
                                *s.res.from_peers.entry(key.clone()).or_default() += n as u64;
                                s.receipts.push(r);
                                s.receipts.len() >= RECEIPT_FLUSH
                            };
                            if flush {
                                self.flush_receipts(&st).await;
                            }
                            break;
                        }
                        Outcome::Busy => {
                            self.stat("busy");
                            let n = {
                                let mut s = st.lock().unwrap();
                                let n = s.busy_n.entry((i, key.clone())).or_default();
                                *n += 1;
                                *n
                            };
                            if n < BUSY_RETRIES {
                                let backoff = BUSY_BACKOFF_S
                                    * 2f64.powi(n.min(5) as i32)
                                    * (0.5 + self.rand());
                                tokio::time::sleep(Duration::from_secs_f64(backoff)).await;
                                continue;
                            }
                            Outcome::Skip
                        }
                        o => o,
                    };
                    {
                        let mut s = st.lock().unwrap();
                        s.tried.entry(i).or_default().insert(key.clone());
                        match outcome {
                            Outcome::Bad => {
                                s.dropped.insert(key.clone());
                                *s.res.bad_chunks.entry(key.clone()).or_default() += 1;
                            }
                            Outcome::Error => {
                                let n = s.fails.entry(key.clone()).or_default();
                                *n += 1;
                                if *n >= self.max_peer_fails {
                                    s.dropped.insert(key.clone());
                                }
                            }
                            _ => {}
                        }
                        notify.notify_waiters();
                    }
                    let why = format!("chunk {i} of {}", man.package);
                    match outcome {
                        Outcome::Bad => {
                            self.stat("bad_chunks");
                            self.book.lock().unwrap().bad(&key, &why);
                            if let Some(f) = &self.on_bad {
                                f(&key, &why);
                            }
                        }
                        Outcome::Error => self.book.lock().unwrap().fail(&key, &why),
                        _ => {}
                    }
                }
            }
        };
        futures::future::join_all((0..workers).map(|_| worker())).await;
        self.flush_receipts(&st).await;
        self.book.lock().unwrap().flush();
        let mut s = st.into_inner().unwrap();
        let mut dropped: Vec<String> = s.dropped.into_iter().collect();
        dropped.sort();
        s.res.dropped = dropped;
        if !s.failed.is_empty() {
            s.failed.sort();
            return Err(FetchError {
                message: format!(
                    "{} chunks of {} could not be fetched from any peer or origin",
                    s.failed.len(),
                    man.package
                ),
                missing: s.failed,
            });
        }
        Ok(s.res)
    }
}

/// The chunk and whether it matches the manifest (hashed off the async threads).
async fn check(man: &Arc<Manifest>, i: usize, data: Vec<u8>) -> (Vec<u8>, bool) {
    let m = man.clone();
    tokio::task::spawn_blocking(move || {
        let ok = m.chunk_ok(i, &data);
        (data, ok)
    })
    .await
    .unwrap_or_else(|_| (Vec::new(), false))
}

async fn write(parts: &Parts, path: &str, data: Vec<u8>, off: u64) -> Result<(), String> {
    let f = parts.get(path).ok_or("no part file")?.clone();
    let r = tokio::task::spawn_blocking(move || pwrite(&f, &data, off))
        .await
        .map_err(|e| e.to_string())?;
    r.map_err(|e| {
        log::warn!("seeding: cannot write {path}: {e}");
        e.to_string()
    })
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, FetchError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| FetchError::new(e.to_string()))?
        .map_err(FetchError::new)
}
