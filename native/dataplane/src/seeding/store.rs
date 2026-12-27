// SPDX-License-Identifier: AGPL-3.0-only
//! Serving seeding chunks: any node may serve the chunks of packages it holds and has verified.
//!
//! The store keeps, per held package, its signed manifest and the directory its files are in
//! (`<node dir>/seeding/seeds/<manifest hex>.jws` and `.root`). A package is added only after every
//! chunk on disk matched the manifest (fetch.rs adds what it completes; `seed_add` checks a package
//! already on disk).
//!
//! Each chunk is hashed again as it is read for a peer. A chunk that no longer matches (disk
//! error, a file changed underneath) is never sent: the package is dropped from the store, and
//! the peer is told the node does not hold it.
//!
//! Every request first asks the contribution policy (policy.rs), at most every POLICY_TTL. When it
//! says no, the request is refused with the policy's reason and nothing is read. Caps: bytes per
//! second over all peers (`--seed-max-mbps`), and requests per second per source address.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Value};

use super::blake3;
use super::manifest::{self, Manifest, Trusted};
use super::policy::{DeviceState, Policy};

pub const MAX_HAVE: usize = 256;
pub const NOT_HELD: &str = "not held";
pub const NOT_SERVING: &str = "not serving";
pub const RATE_LIMITED: &str = "rate limited";
/// Requests per second per source address (twice that as a burst).
pub const PER_SOURCE_RPS: f64 = 16.0;
pub const POLICY_TTL: Duration = Duration::from_secs(1);

// -- private files -------------------------------------------------------------------------------

/// A directory only this user can read (0700 on Unix).
pub fn private_dir(d: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(d)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn private_open(path: &Path, append: bool) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    if append {
        o.append(true).create(true);
    } else {
        o.write(true).create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    o.open(path)
}

/// `path` for appending, created 0600; a symlink is refused.
pub fn private_append(path: &Path) -> std::io::Result<std::fs::File> {
    private_open(path, true)
}

/// Write `data` to `path` (0600) through a temporary file and a rename.
pub fn write_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let mut f = private_open(&tmp, false)?;
    f.write_all(data)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)
}

/// The file of package path `path` under `root`.
pub fn file_of(root: &Path, path: &str) -> PathBuf {
    path.split('/')
        .fold(root.to_path_buf(), |acc, c| acc.join(c))
}

/// `length` bytes of `root`/`path` at `off` (fewer at the end of the file).
pub fn read_range(root: &Path, path: &str, off: u64, length: usize) -> std::io::Result<Vec<u8>> {
    let mut f = std::fs::File::open(file_of(root, path))?;
    f.seek(SeekFrom::Start(off))?;
    let mut buf = Vec::with_capacity(length);
    f.take(length as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Indices of the chunks under `root` that do not match `man` (missing files count).
pub fn verify_on_disk(man: &Manifest, root: &Path) -> Vec<usize> {
    let mut bad = Vec::new();
    for f in &man.files {
        let range = f.first..f.first + f.count;
        let fh = std::fs::File::open(file_of(root, &f.path));
        let Ok(mut fh) = fh else {
            bad.extend(range);
            continue;
        };
        if fh.metadata().map(|m| m.len()).ok() != Some(f.size) {
            bad.extend(range);
            continue;
        }
        for i in range {
            let (_, _, n) = man.locate(i).expect("a chunk of the manifest");
            let mut buf = vec![0u8; n];
            if fh.read_exact(&mut buf).is_err() || blake3::hex(&buf) != man.chunks[i] {
                bad.push(i);
            }
        }
    }
    bad
}

// -- rate limits ---------------------------------------------------------------------------------

/// `rate` tokens per second, up to `burst`.
pub struct TokenBucket {
    rate: f64,
    burst: f64,
    tokens: f64,
    t: Instant,
}

impl TokenBucket {
    pub fn new(rate: f64, burst: f64) -> Self {
        TokenBucket {
            rate,
            burst,
            tokens: burst,
            t: Instant::now(),
        }
    }

    fn fill(&mut self) {
        let now = Instant::now();
        self.tokens = self
            .burst
            .min(self.tokens + now.duration_since(self.t).as_secs_f64() * self.rate);
        self.t = now;
    }

    pub fn try_take(&mut self, n: f64) -> bool {
        self.fill();
        if self.tokens >= n {
            self.tokens -= n;
            return true;
        }
        false
    }

    /// How long until `n` tokens (at most a burst: a chunk larger than the burst still passes,
    /// slowly) are there; zero after taking them.
    fn wait_for(&mut self, n: f64) -> Duration {
        let n = n.min(self.burst);
        self.fill();
        if self.tokens >= n {
            self.tokens -= n;
            return Duration::ZERO;
        }
        Duration::from_secs_f64((n - self.tokens) / self.rate)
    }
}

// -- the store -----------------------------------------------------------------------------------

/// The packages a node holds: manifest hash -> (manifest, root directory).
pub struct SeedStore {
    dir: PathBuf,
    held: Mutex<BTreeMap<String, (Arc<Manifest>, PathBuf)>>,
}

impl SeedStore {
    /// The store in `dir`; packages whose manifest no longer verifies are not served.
    pub fn open(dir: &Path, trusted: &Trusted) -> std::io::Result<SeedStore> {
        private_dir(dir)?;
        let mut held = BTreeMap::new();
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "jws"))
            .collect();
        names.sort();
        for p in names {
            let load = || -> Result<(Manifest, PathBuf), String> {
                let token = std::fs::read_to_string(&p).map_err(|e| e.to_string())?;
                let man = manifest::verify(&token, trusted)?;
                let root =
                    std::fs::read_to_string(p.with_extension("root")).map_err(|e| e.to_string())?;
                Ok((man, PathBuf::from(root.trim())))
            };
            match load() {
                Ok((man, root)) => {
                    held.insert(man.hash.clone(), (Arc::new(man), root));
                }
                Err(e) => log::info!("seeding: not serving {}: {e}", p.display()),
            }
        }
        Ok(SeedStore {
            dir: dir.to_path_buf(),
            held: Mutex::new(held),
        })
    }

    /// Hold a package whose files are under `root`. Unless `checked` (the fetcher verified every
    /// chunk as it wrote it), every chunk is hashed first.
    pub fn add(&self, man: &Manifest, root: &Path, checked: bool) -> Result<(), String> {
        let root = std::path::absolute(root).map_err(|e| e.to_string())?;
        if !checked {
            let bad = verify_on_disk(man, &root);
            if !bad.is_empty() {
                return Err(format!(
                    "{} chunks of {} do not match the manifest",
                    bad.len(),
                    man.package
                ));
            }
        }
        let h = &man.hash["blake3:".len()..];
        let io = |e: std::io::Error| e.to_string();
        write_private(&self.dir.join(format!("{h}.jws")), man.token.as_bytes()).map_err(io)?;
        let r = root.to_string_lossy();
        write_private(&self.dir.join(format!("{h}.root")), r.as_bytes()).map_err(io)?;
        self.held
            .lock()
            .unwrap()
            .insert(man.hash.clone(), (Arc::new(man.clone()), root));
        Ok(())
    }

    pub fn drop_package(&self, mhash: &str) {
        self.held.lock().unwrap().remove(mhash);
        if let Some(h) = mhash.strip_prefix("blake3:") {
            for ext in ["jws", "root"] {
                let _ = std::fs::remove_file(self.dir.join(format!("{h}.{ext}")));
            }
        }
    }

    pub fn get(&self, mhash: &str) -> Option<(Arc<Manifest>, PathBuf)> {
        self.held.lock().unwrap().get(mhash).cloned()
    }

    pub fn hashes(&self) -> Vec<String> {
        self.held.lock().unwrap().keys().cloned().collect()
    }

    pub fn packages(&self) -> Vec<Value> {
        self.held
            .lock()
            .unwrap()
            .iter()
            .map(|(h, (m, _))| {
                json!({"manifest": h, "package": m.package, "bytes": m.total_size,
                       "chunks": m.chunks.len()})
            })
            .collect()
    }
}

// -- serving -------------------------------------------------------------------------------------

pub type Probe = Box<dyn Fn() -> DeviceState + Send + Sync>;

struct PolicyState {
    policy: Policy,
    checked: Option<Instant>,
}

/// The open seed ops, seed_have and seed_chunk.
pub struct Server {
    pub store: Arc<SeedStore>,
    probe: Arc<Probe>,
    policy: tokio::sync::Mutex<PolicyState>,
    started: Instant,
    bandwidth: Option<tokio::sync::Mutex<TokenBucket>>,
    sources: Mutex<HashMap<IpAddr, TokenBucket>>,
    stats: Mutex<BTreeMap<String, u64>>,
}

fn is_hash(h: &str) -> bool {
    h.strip_prefix("blake3:").is_some_and(|x| {
        x.len() == 64
            && x.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

impl Server {
    pub fn new(store: Arc<SeedStore>, probe: Probe, max_bytes_per_s: Option<f64>) -> Server {
        Server {
            store,
            probe: Arc::new(probe),
            policy: tokio::sync::Mutex::new(PolicyState {
                policy: Policy::default(),
                checked: None,
            }),
            started: Instant::now(),
            bandwidth: max_bytes_per_s.map(|b| tokio::sync::Mutex::new(TokenBucket::new(b, b))),
            sources: Mutex::new(HashMap::new()),
            stats: Mutex::new(BTreeMap::new()),
        }
    }

    fn stat(&self, k: &str, n: u64) {
        *self.stats.lock().unwrap().entry(k.into()).or_default() += n;
    }

    fn rate(&self, peer: Option<IpAddr>) -> Result<(), String> {
        let Some(ip) = peer else {
            return Ok(());
        };
        let mut s = self.sources.lock().unwrap();
        if s.len() > 4096 && !s.contains_key(&ip) {
            s.clear();
        }
        let b = s
            .entry(ip)
            .or_insert_with(|| TokenBucket::new(PER_SOURCE_RPS, PER_SOURCE_RPS * 2.0));
        if !b.try_take(1.0) {
            drop(s);
            self.stat("rate_limited", 1);
            return Err(RATE_LIMITED.into());
        }
        Ok(())
    }

    /// The policy's answer, asked at most every POLICY_TTL (`force`: now), off the async threads
    /// (a probe may read files or run pmset).
    pub async fn serving(&self, force: bool) -> (bool, String) {
        let mut st = self.policy.lock().await;
        let due = st.checked.map_or(true, |t| t.elapsed() >= POLICY_TTL);
        if force || due {
            st.checked = Some(Instant::now());
            let probe = self.probe.clone();
            let state = tokio::task::spawn_blocking(move || probe())
                .await
                .unwrap_or_default();
            let now = self.started.elapsed().as_secs_f64();
            st.policy.check(&state, now);
        }
        st.policy.last.clone()
    }

    /// The policy's last answer, without asking it again.
    pub fn last(&self) -> Option<(bool, String)> {
        self.policy.try_lock().ok().map(|s| s.policy.last.clone())
    }

    /// seed_have / seed_chunk from any peer.
    pub async fn handle(&self, op: &str, p: &Value, peer: Option<IpAddr>) -> Result<Value, String> {
        if !p.is_object() {
            return Err("bad request".into());
        }
        self.rate(peer)?;
        let (ok, why) = self.serving(false).await;
        if !ok {
            self.stat("refused_policy", 1);
            return Err(format!("{NOT_SERVING}: {why}"));
        }
        match op {
            "seed_have" => {
                let want = p
                    .get("manifests")
                    .and_then(Value::as_array)
                    .filter(|w| w.len() <= MAX_HAVE)
                    .ok_or_else(|| format!("manifests: a list of at most {MAX_HAVE} hashes"))?;
                let held = self.store.hashes();
                let have: Vec<&Value> = want
                    .iter()
                    .filter(|h| h.as_str().is_some_and(|h| held.iter().any(|x| x == h)))
                    .collect();
                Ok(json!({ "have": have }))
            }
            "seed_chunk" => {
                let data = self.chunk(p.get("manifest"), p.get("chunk")).await?;
                Ok(json!({"data": STANDARD.encode(data)}))
            }
            _ => Err(format!("unknown seed op {op:?}")),
        }
    }

    async fn chunk(&self, mhash: Option<&Value>, index: Option<&Value>) -> Result<Vec<u8>, String> {
        let mhash = mhash
            .and_then(Value::as_str)
            .filter(|h| is_hash(h))
            .ok_or("bad manifest hash")?;
        let (man, root) = self.store.get(mhash).ok_or(NOT_HELD)?;
        let index = index
            .and_then(Value::as_u64)
            .map(|i| i as usize)
            .filter(|i| *i < man.chunks.len())
            .ok_or("bad chunk index")?;
        let (f, off, length) = man.locate(index).ok_or("bad chunk index")?;
        if let Some(bw) = &self.bandwidth {
            loop {
                let wait = bw.lock().await.wait_for(length as f64);
                if wait.is_zero() {
                    break;
                }
                tokio::time::sleep(wait).await;
            }
        }
        let path = f.path.clone();
        let data = tokio::task::spawn_blocking(move || read_range(&root, &path, off, length))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        if data.len() != length || blake3::hex(&data) != man.chunks[index] {
            log::warn!(
                "seeding: chunk {index} of {} no longer matches its manifest; no longer serving it",
                man.package
            );
            self.store.drop_package(mhash);
            self.stat("dropped_corrupt", 1);
            return Err(NOT_HELD.into());
        }
        self.stat("chunks_served", 1);
        self.stat("bytes_served", length as u64);
        Ok(data)
    }

    pub fn summary(&self) -> Value {
        let (serving, reason) = self.last().unwrap_or((false, "checking".into()));
        let mut out = serde_json::Map::new();
        out.insert("packages".into(), json!(self.store.hashes().len()));
        out.insert("serving".into(), json!(serving));
        out.insert("reason".into(), json!(reason));
        for (k, v) in self.stats.lock().unwrap().iter() {
            out.insert(k.clone(), json!(v));
        }
        Value::Object(out)
    }
}
