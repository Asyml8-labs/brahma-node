// SPDX-License-Identifier: AGPL-3.0-only
//! Seeding manifests: what a package is, chunk by chunk, signed by the Asyml8 release key.
//!
//! A package is an ordered list of files (paths relative to the model directory). Each file is cut
//! into chunks of `chunk_size` bytes (its last chunk may be shorter); chunk indices run across the
//! package, file after file, and every file starts a new chunk. The manifest lists the BLAKE3 hash
//! of every chunk, each file's size and whole-file BLAKE3, the package's total size, the model hash
//! and the format version, and is signed as a compact JWS (EdDSA, Ed25519; auth/jose.rs checks it).
//!
//! A receiver accepts a manifest only if its `kid` is the RFC 7638 thumbprint of one of the release
//! public keys the binary ships with (release_keys.json, compiled in) or the owner configured
//! (`--seed-release-key`), and the signature verifies with that key. Nothing is written to disk
//! before that check passes (fetch.rs).
//!
//! The manifest hash is BLAKE3 over the signed payload bytes exactly as they appear in the JWS, so
//! it names one signed manifest and nothing else; receipts and the serving side refer to it.
//!
//! The model hash is BLAKE3 over the canonical JSON of {"files": {path: file BLAKE3}} for every
//! file of the model (base files and every expert file). Every manifest of one model carries the
//! same model hash, so a receiver can tell the base package and the expert packages belong together.
//!
//! Building and signing (`build_model`, `sign`) is the release tooling's (`brahma-expertd
//! seed-manifest`, scripts/seed_release.py).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{json, Map, Value};

use super::blake3;
use crate::auth::jose;
use crate::canon::canon;

pub const FORMAT: &str = "brahma-seed-manifest";
pub const VERSION: i64 = 1;
pub const TYP: &str = "brahma-seed-manifest+jws";
pub const ALG: &str = "EdDSA";
pub const DEFAULT_CHUNK: u64 = 1 << 20;
pub const MIN_CHUNK: u64 = 64 << 10;
/// One chunk fits a Control reply on the federation port.
pub const MAX_CHUNK: u64 = 4 << 20;
pub const MAX_CHUNKS: usize = 1 << 20;
pub const MAX_FILES: usize = 4096;
/// A JWS larger than this is refused unread.
pub const MAX_TOKEN_BYTES: usize = 128 << 20;
pub const MAX_PATH: usize = 512;
pub const MAX_ORIGINS: usize = 8;
pub const EXPERT_EXT: &str = ".safetensors";
/// Files of a model directory that are never put in a package: node-local caches and scratch.
pub const SKIP_SUFFIXES: [&str; 5] = [".kernel", ".tmp", ".part", ".pt", ".pyc"];
const MAX_INT: i64 = 1 << 62;

/// The release keys the node ships with ({"keys": [JWK, ...]}).
const SHIPPED: &str = include_str!("release_keys.json");

/// The trusted release keys: kid (RFC 7638 thumbprint) -> public JWK.
pub type Trusted = BTreeMap<String, Value>;

pub fn model_hash(file_hashes: &BTreeMap<String, String>) -> String {
    let files: Map<String, Value> = file_hashes
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    format!("blake3:{}", blake3::hex(&canon(&json!({ "files": files }))))
}

/// A package path: relative, POSIX separators, no empty, '.', '..' or hidden components.
pub fn check_path(p: &Value) -> Result<&str, String> {
    let bad = || {
        let shown: String = match p {
            Value::String(s) => s.chars().take(80).collect(),
            v => v.to_string().chars().take(80).collect(),
        };
        format!("bad package path {shown:?}")
    };
    let s = p.as_str().ok_or_else(bad)?;
    if s.is_empty() || s.chars().count() > MAX_PATH || s.contains(['\\', '\0', ':']) {
        return Err(bad());
    }
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() > 16 || parts.iter().any(|c| c.is_empty() || c.starts_with('.')) {
        return Err(bad());
    }
    Ok(s)
}

fn hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn package_name_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 200
        && b[0].is_ascii_alphanumeric()
        && b[1..]
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || b"._:/+-".contains(c))
}

/// An int (never a bool or a float) in lo..=hi.
fn int(v: Option<&Value>, lo: i64, hi: i64) -> Option<i64> {
    v.and_then(Value::as_i64).filter(|n| (lo..=hi).contains(n))
}

fn check_chunk_size(cs: u64) -> Result<u64, String> {
    if !(MIN_CHUNK..=MAX_CHUNK).contains(&cs) || !cs.is_power_of_two() {
        return Err(format!(
            "chunk_size must be a power of two from {MIN_CHUNK} to {MAX_CHUNK}"
        ));
    }
    Ok(cs)
}

/// One file of a package.
#[derive(Clone, Debug, PartialEq)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub blake3: String,
    pub first: usize,
    pub count: usize,
}

/// The parts of a well-formed, self-consistent payload, or why it is not one.
fn parse_payload(p: &Value) -> Result<(u64, Vec<FileEntry>, Vec<String>), String> {
    let Some(o) = p
        .as_object()
        .filter(|o| o.get("format") == Some(&json!(FORMAT)))
    else {
        return Err("not a seeding manifest".into());
    };
    if o.get("v").and_then(Value::as_i64) != Some(VERSION) {
        return Err(format!(
            "unsupported manifest version {}",
            o.get("v").map_or("None".into(), Value::to_string)
        ));
    }
    let kind = o.get("kind").and_then(Value::as_str);
    if !matches!(kind, Some("model" | "expert")) {
        return Err("unknown package kind".into());
    }
    if !o
        .get("package")
        .and_then(Value::as_str)
        .is_some_and(package_name_ok)
    {
        return Err("bad package name".into());
    }
    let m = o.get("model").and_then(Value::as_object);
    let name_ok = m
        .and_then(|m| m.get("name"))
        .and_then(Value::as_str)
        .is_some_and(|n| (1..=200).contains(&n.chars().count()));
    let hash_ok = m
        .and_then(|m| m.get("hash"))
        .and_then(Value::as_str)
        .and_then(|h| h.strip_prefix("blake3:"))
        .is_some_and(hex64);
    if !(name_ok && hash_ok) {
        return Err("bad model name or hash".into());
    }
    if kind == Some("expert")
        && !o
            .get("expert")
            .and_then(Value::as_str)
            .is_some_and(|e| (1..=200).contains(&e.chars().count()))
    {
        return Err("an expert package names its expert".into());
    }
    let cs = int(o.get("chunk_size"), 0, MAX_INT).ok_or("bad chunk_size")? as u64;
    check_chunk_size(cs)?;
    let files = o
        .get("files")
        .and_then(Value::as_array)
        .filter(|f| (1..=MAX_FILES).contains(&f.len()))
        .ok_or("bad file list")?;
    let chunks = o
        .get("chunks")
        .and_then(Value::as_array)
        .filter(|c| (1..=MAX_CHUNKS).contains(&c.len()))
        .ok_or("bad chunk list")?;
    let mut hashes = Vec::with_capacity(chunks.len());
    for h in chunks {
        match h.as_str().filter(|h| hex64(h)) {
            Some(h) => hashes.push(h.to_string()),
            None => return Err("a chunk hash is not 64 hex characters".into()),
        }
    }
    let mut seen = std::collections::HashSet::new();
    let (mut next, mut total) = (0usize, 0u64);
    let mut entries = Vec::with_capacity(files.len());
    for f in files {
        let Some(f) = f.as_object() else {
            return Err("bad file entry".into());
        };
        let path = check_path(f.get("path").unwrap_or(&Value::Null))?;
        if !seen.insert(path.to_string()) {
            return Err(format!("{path} is listed twice"));
        }
        let size = int(f.get("size"), 0, MAX_INT);
        let first = int(f.get("first"), 0, MAX_INT);
        let count = int(f.get("count"), 1, MAX_INT);
        let whole = f.get("blake3").and_then(Value::as_str).filter(|h| hex64(h));
        let (Some(size), Some(first), Some(count), Some(whole)) = (size, first, count, whole)
        else {
            return Err(format!("bad entry for {path}"));
        };
        let (size, first, count) = (size as u64, first as usize, count as usize);
        if first != next || count as u64 != size.div_ceil(cs).max(1) {
            return Err(format!("chunk range of {path} does not match its size"));
        }
        next += count;
        total += size;
        entries.push(FileEntry {
            path: path.to_string(),
            size,
            blake3: whole.to_string(),
            first,
            count,
        });
    }
    if next != hashes.len() {
        return Err("chunk count does not match the files".into());
    }
    if o.get("total_size").and_then(Value::as_u64) != Some(total)
        || o.get("total_size").and_then(Value::as_i64).is_none()
    {
        return Err("total_size does not match the files".into());
    }
    let empty = json!([]);
    let origins_ok = o
        .get("origins")
        .unwrap_or(&empty)
        .as_array()
        .is_some_and(|a| {
            a.len() <= MAX_ORIGINS
                && a.iter().all(|u| {
                    u.as_str()
                        .is_some_and(|u| u.starts_with("https://") && u.chars().count() <= 512)
                })
        });
    if !origins_ok {
        return Err("origins must be at most 8 https URLs".into());
    }
    if int(o.get("created"), 0, MAX_INT).is_none() {
        return Err("bad created time".into());
    }
    Ok((cs, entries, hashes))
}

/// Ok unless `p` is not a well-formed, self-consistent manifest payload.
pub fn check_payload(p: &Value) -> Result<(), String> {
    parse_payload(p).map(|_| ())
}

/// A manifest whose signature and contents passed every check.
#[derive(Clone, Debug)]
pub struct Manifest {
    pub payload: Value,
    /// "blake3:<hex>" of the signed payload bytes
    pub hash: String,
    pub kid: String,
    pub token: String,
    pub package: String,
    pub chunk_size: u64,
    pub total_size: u64,
    pub files: Vec<FileEntry>,
    pub chunks: Vec<String>,
}

impl Manifest {
    /// (file entry, byte offset in the file, length) of chunk `index`.
    pub fn locate(&self, index: usize) -> Option<(&FileEntry, u64, usize)> {
        if index >= self.chunks.len() {
            return None;
        }
        let i = self.files.partition_point(|f| f.first + f.count <= index);
        let f = self.files.get(i)?;
        let off = (index - f.first) as u64 * self.chunk_size;
        Some((f, off, self.chunk_size.min(f.size - off) as usize))
    }

    pub fn chunk_ok(&self, index: usize, data: &[u8]) -> bool {
        self.locate(index)
            .is_some_and(|(_, _, n)| data.len() == n && blake3::hex(data) == self.chunks[index])
    }

    /// The manifest's own origins (https base URLs).
    pub fn origins(&self) -> Vec<String> {
        self.payload
            .get("origins")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    }
}

fn okp(raw: &[u8]) -> Value {
    json!({"kty": "OKP", "crv": "Ed25519", "x": jose::b64e(raw)})
}

/// The release keys this node trusts: the ones it ships with plus `extra` (JWK JSON text, or 64
/// hex characters of a raw Ed25519 public key).
pub fn trusted_keys(extra: &[String]) -> Result<Trusted, String> {
    let shipped: Value = serde_json::from_str(SHIPPED).map_err(|e| e.to_string())?;
    let mut all: Vec<Value> = shipped
        .get("keys")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    all.extend(extra.iter().map(|s| json!(s)));
    let bad = || "a release key is a JWK or 64 hex characters".to_string();
    let mut out = Trusted::new();
    for k in all {
        let k = match k {
            Value::String(s) if s.trim().starts_with('{') => {
                serde_json::from_str(s.trim()).map_err(|_| bad())?
            }
            Value::String(s) => match hex::decode(s.trim()) {
                Ok(raw) if raw.len() == 32 => okp(&raw),
                _ => return Err(bad()),
            },
            v => v,
        };
        if k.get("kty") != Some(&json!("OKP")) || k.get("crv") != Some(&json!("Ed25519")) {
            return Err("release keys must be Ed25519 (OKP) JWKs".into());
        }
        let jose::PublicKey::Ed25519(x) = jose::PublicKey::from_jwk(&k).map_err(|e| e.0)? else {
            return Err("release keys must be Ed25519 (OKP) JWKs".into());
        };
        let jwk = okp(&x);
        out.insert(jose::thumbprint(&jwk).map_err(|e| e.0)?, jwk);
    }
    Ok(out)
}

/// The manifest in `token` if it is signed by a trusted release key and well formed. Pure:
/// reads and writes nothing.
pub fn verify(token: &str, trusted: &Trusted) -> Result<Manifest, String> {
    if token.len() > MAX_TOKEN_BYTES {
        return Err("not a manifest, or too large".into());
    }
    if !token.is_ascii() {
        return Err("a manifest is an ASCII compact JWS".into());
    }
    let token = token.trim();
    let jws = jose::split(token).map_err(|e| e.0)?;
    if jws.header.get("typ") != Some(&json!(TYP)) || jws.header.get("alg") != Some(&json!(ALG)) {
        return Err("not a seeding manifest JWS (typ or alg)".into());
    }
    let kid = jws.header.get("kid").and_then(Value::as_str).unwrap_or("");
    let Some(key) = trusted.get(kid) else {
        return Err("manifest signed by an unknown release key".into());
    };
    let (_, payload) = jose::verify(token, jose::KeySource::Jwk(key), &[ALG])
        .map_err(|e| format!("manifest signature: {e}"))?;
    let payload = Value::Object(payload);
    let (chunk_size, files, chunks) = parse_payload(&payload)?;
    let raw = jose::b64d(token.split('.').nth(1).unwrap_or("")).map_err(|e| e.0)?;
    Ok(Manifest {
        package: payload["package"].as_str().unwrap_or("").to_string(),
        total_size: payload["total_size"].as_u64().unwrap_or(0),
        hash: format!("blake3:{}", blake3::hex(&raw)),
        kid: kid.to_string(),
        token: token.to_string(),
        payload,
        chunk_size,
        files,
        chunks,
    })
}

// -- building (release tooling) ----------------------------------------------------------------

/// (size, whole-file BLAKE3, chunk BLAKE3 list) of one file.
pub fn hash_file(path: &Path, chunk_size: u64) -> std::io::Result<(u64, String, Vec<String>)> {
    let mut f = std::fs::File::open(path)?;
    let (mut whole, mut chunks, mut size) = (blake3::Hasher::new(), Vec::new(), 0u64);
    let mut buf = vec![0u8; chunk_size as usize];
    loop {
        let mut n = 0;
        while n < buf.len() {
            match f.read(&mut buf[n..])? {
                0 => break,
                k => n += k,
            }
        }
        if n == 0 {
            break;
        }
        whole.update(&buf[..n]);
        chunks.push(blake3::hex(&buf[..n]));
        size += n as u64;
        if n < buf.len() {
            break;
        }
    }
    if size == 0 {
        chunks.push(blake3::hex(b"")); // an empty file is one empty chunk
    }
    Ok((size, whole.hex(), chunks))
}

/// (base files, expert files) of a model directory, as package paths, in walk order: a
/// directory's files sorted, then its subdirectories sorted, depth first. Hidden entries, the
/// SKIP_SUFFIXES files and directories reached through a symlink are left out; anything under
/// `experts/` that is not an expert file is node-local.
pub fn model_files(model_dir: &Path) -> std::io::Result<(Vec<String>, Vec<String>)> {
    fn walk(
        dir: &Path,
        rel: &str,
        base: &mut Vec<String>,
        experts: &mut Vec<String>,
    ) -> std::io::Result<()> {
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        for e in std::fs::read_dir(dir)? {
            let e = e?;
            let name = e.file_name().to_string_lossy().into_owned();
            let p = e.path();
            if std::fs::metadata(&p).is_ok_and(|m| m.is_dir()) {
                if !name.starts_with('.') && !e.file_type()?.is_symlink() {
                    dirs.push(name);
                }
            } else {
                files.push(name);
            }
        }
        files.sort();
        dirs.sort();
        for n in files {
            if n.starts_with('.') || SKIP_SUFFIXES.iter().any(|s| n.ends_with(s)) {
                continue;
            }
            let r = format!("{rel}{n}");
            if r.starts_with("experts/") && r.matches('/').count() == 1 {
                if n.ends_with(EXPERT_EXT) {
                    experts.push(r);
                }
                continue;
            }
            base.push(r);
        }
        for d in dirs {
            walk(&dir.join(&d), &format!("{rel}{d}/"), base, experts)?;
        }
        Ok(())
    }
    let (mut base, mut experts) = (Vec::new(), Vec::new());
    walk(model_dir, "", &mut base, &mut experts)?;
    Ok((base, experts))
}

/// Package build settings.
pub struct Build<'a> {
    pub name: &'a str,
    pub chunk_size: u64,
    pub origins: &'a [String],
    /// unix seconds
    pub created: i64,
}

type Hashed = BTreeMap<String, (u64, String, Vec<String>)>;

fn package(
    paths: &[String],
    kind: &str,
    package: &str,
    mhash: &str,
    b: &Build,
    expert: Option<&str>,
    hashed: &Hashed,
) -> Result<Value, String> {
    let (mut files, mut chunks, mut total) = (Vec::new(), Vec::new(), 0u64);
    for p in paths {
        check_path(&json!(p))?;
        let (size, whole, ch) = &hashed[p];
        files.push(
            json!({"path": p, "size": size, "blake3": whole, "first": chunks.len(),
                          "count": ch.len()}),
        );
        chunks.extend(ch.iter().cloned());
        total += size;
    }
    let mut payload = json!({"format": FORMAT, "v": VERSION, "kind": kind, "package": package,
        "model": {"name": b.name, "hash": mhash}, "chunk_size": b.chunk_size,
        "total_size": total, "files": files, "chunks": chunks, "created": b.created});
    if let Some(e) = expert {
        payload["expert"] = json!(e);
    }
    if !b.origins.is_empty() {
        payload["origins"] = json!(b.origins);
    }
    check_payload(&payload)?;
    Ok(payload)
}

/// Manifest payloads for a converted model: the base package (everything but the expert files)
/// first, then one package per expert file. Every file is read once.
pub fn build_model(model_dir: &Path, b: &Build) -> Result<Vec<Value>, String> {
    check_chunk_size(b.chunk_size)?;
    let io = |e: std::io::Error| format!("{}: {e}", model_dir.display());
    let (base, experts) = model_files(model_dir).map_err(io)?;
    if base.is_empty() && experts.is_empty() {
        return Err(format!("{} holds no files to package", model_dir.display()));
    }
    let mut hashed = Hashed::new();
    for p in base.iter().chain(&experts) {
        let fp = p
            .split('/')
            .fold(model_dir.to_path_buf(), |acc, c| acc.join(c));
        hashed.insert(p.clone(), hash_file(&fp, b.chunk_size).map_err(io)?);
    }
    let whole: BTreeMap<String, String> = hashed
        .iter()
        .map(|(p, h)| (p.clone(), h.1.clone()))
        .collect();
    let mh = model_hash(&whole);
    let mut out = Vec::new();
    if !base.is_empty() {
        let name = format!("{}/base", b.name);
        out.push(package(&base, "model", &name, &mh, b, None, &hashed)?);
    }
    for p in &experts {
        let eid = &p["experts/".len()..p.len() - EXPERT_EXT.len()];
        let name = format!("{}/experts/{eid}", b.name);
        out.push(package(
            std::slice::from_ref(p),
            "expert",
            &name,
            &mh,
            b,
            Some(eid),
            &hashed,
        )?);
    }
    Ok(out)
}

/// The public JWK of a release key.
pub fn public_jwk(key: &Ed25519KeyPair) -> Value {
    okp(key.public_key().as_ref())
}

/// A compact JWS of `payload` with the release key.
pub fn sign(payload: &Value, key: &Ed25519KeyPair) -> Result<String, String> {
    check_payload(payload)?;
    let kid = jose::thumbprint(&public_jwk(key)).map_err(|e| e.0)?;
    let header = json!({"alg": ALG, "typ": TYP, "kid": kid});
    let input = format!(
        "{}.{}",
        jose::b64e(&canon(&header)),
        jose::b64e(&canon(payload))
    );
    let sig = key.sign(input.as_bytes());
    Ok(format!("{input}.{}", jose::b64e(sig.as_ref())))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ring::rand::SystemRandom;

    pub const CHUNK: u64 = MIN_CHUNK;

    pub fn key() -> Ed25519KeyPair {
        let doc = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        Ed25519KeyPair::from_pkcs8(doc.as_ref()).unwrap()
    }

    pub fn trusting(k: &Ed25519KeyPair) -> Trusted {
        trusted_keys(&[public_jwk(k).to_string()]).unwrap()
    }

    /// A small converted-model layout with files of a few chunks each (and one empty file).
    pub fn model(dir: &Path, seed: u64) {
        use rand::{RngCore, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let c = CHUNK as usize;
        let files: [(&str, usize); 9] = [
            ("arch.json", 300),
            ("dense.safetensors", 5 * c + 1234),
            ("tokenizer/tokenizer.json", 9000),
            ("tokenizer/empty.txt", 0),
            ("experts/L0.E0.safetensors", 3 * c),
            ("experts/L0.E1.safetensors", 2 * c + 7),
            ("experts/L0.E0.fp32.kernel", 500), // node-local: never packaged
            ("dense.pt", 400),                  // stale torch.save files: never packaged
            ("experts/L0.E0.pt", 300),
        ];
        for (p, n) in files {
            let fp = dir.join(p);
            std::fs::create_dir_all(fp.parent().unwrap()).unwrap();
            let mut data = vec![0u8; n];
            rng.fill_bytes(&mut data);
            std::fs::write(fp, data).unwrap();
        }
    }

    pub fn build(dir: &Path) -> Vec<Value> {
        build_model(
            dir,
            &Build {
                name: "testmodel",
                chunk_size: CHUNK,
                origins: &[],
                created: 1_795_392_000,
            },
        )
        .unwrap()
    }

    /// (release key, trusted keys, signed manifests) for the model under `dir`.
    pub fn release(dir: &Path) -> (Ed25519KeyPair, Trusted, Vec<String>) {
        let k = key();
        let t = trusting(&k);
        let tokens = build(dir).iter().map(|p| sign(p, &k).unwrap()).collect();
        (k, t, tokens)
    }

    #[test]
    fn layout_hashes_and_shipped_keys() {
        let d = tempfile::tempdir().unwrap();
        model(d.path(), 7);
        let payloads = build(d.path());
        let (base, experts) = (&payloads[0], &payloads[1..]);
        assert_eq!(base["kind"], "model");
        let eids: Vec<&str> = experts
            .iter()
            .map(|e| e["expert"].as_str().unwrap())
            .collect();
        assert_eq!(eids, ["L0.E0", "L0.E1"]);
        for p in &payloads {
            for f in p["files"].as_array().unwrap() {
                let path = f["path"].as_str().unwrap();
                assert!(
                    !path.ends_with(".kernel") && !path.ends_with(".pt"),
                    "{path}"
                );
            }
            assert_eq!(p["model"]["hash"], base["model"]["hash"]); // one model hash
        }
        let paths: Vec<&str> = base["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["path"].as_str().unwrap())
            .collect();
        assert_eq!(
            paths,
            [
                "arch.json",
                "dense.safetensors",
                "tokenizer/empty.txt",
                "tokenizer/tokenizer.json"
            ]
        );
        let k = key();
        let man = verify(&sign(base, &k).unwrap(), &trusting(&k)).unwrap();
        let dense = man
            .files
            .iter()
            .find(|f| f.path == "dense.safetensors")
            .unwrap();
        assert_eq!(dense.count, 6);
        assert_eq!(
            man.total_size,
            man.files.iter().map(|f| f.size).sum::<u64>()
        );
        let empty = man
            .files
            .iter()
            .find(|f| f.path == "tokenizer/empty.txt")
            .unwrap();
        assert_eq!(empty.count, 1);
        assert_eq!(man.chunks[empty.first], blake3::hex(b""));
        let i = dense.first + 5;
        let (f, off, n) = man.locate(i).unwrap();
        assert_eq!(
            (f.path.as_str(), off, n),
            ("dense.safetensors", 5 * CHUNK, 1234)
        );
        let data = std::fs::read(d.path().join("dense.safetensors")).unwrap();
        assert!(man.chunk_ok(i, &data[off as usize..off as usize + n]));
        assert!(!man.chunk_ok(i, &data[off as usize..off as usize + n - 1]));
        assert!(man.locate(man.chunks.len()).is_none());
        // shipped empty until the release key exists
        // the binary ships the Asyml8 release key
        let shipped: Vec<String> = trusted_keys(&[]).unwrap().into_keys().collect();
        assert_eq!(shipped, ["vOrrp3psGIoSOqY0hWlNXxUmNY3Mc6uyeN9E_qY3SoM"]);
        // raw hex and the JWK name the same key
        let hexkey = hex::encode(k.public_key().as_ref());
        assert_eq!(trusted_keys(&[hexkey]).unwrap(), trusting(&k));
        assert!(trusted_keys(&["abcd".into()]).is_err());
        let p256 = json!({"kty": "EC", "crv": "P-256", "x": "AA", "y": "AA"}).to_string();
        assert!(trusted_keys(&[p256]).unwrap_err().contains("Ed25519"));
    }

    #[test]
    fn paths_must_stay_inside_the_package() {
        for bad in [
            "../x",
            "/etc/passwd",
            "a/../b",
            ".hidden/x",
            "a\\b",
            "c:/x",
            "a//b",
            "",
        ] {
            assert!(check_path(&json!(bad)).is_err(), "{bad}");
        }
        assert!(check_path(&json!(3)).is_err());
        assert_eq!(
            check_path(&json!("tokenizer/t.json")).unwrap(),
            "tokenizer/t.json"
        );
    }

    #[test]
    fn bad_manifests_are_refused() {
        let d = tempfile::tempdir().unwrap();
        model(d.path(), 7);
        let (k, trusted, tokens) = release(d.path());
        let good = &tokens[1];
        assert!(verify(good, &trusted).is_ok());
        let parts: Vec<&str> = good.split('.').collect();
        // a flipped signature, another key, no key, alg none, another typ
        let mut sig = jose::b64d(parts[2]).unwrap();
        sig[0] ^= 1;
        let flipped = format!("{}.{}.{}", parts[0], parts[1], jose::b64e(&sig));
        assert!(verify(&flipped, &trusted)
            .unwrap_err()
            .contains("signature"));
        assert!(verify(good, &trusting(&key()))
            .unwrap_err()
            .contains("unknown release key"));
        assert!(verify(good, &Trusted::new()).is_err());
        let none = format!(
            "{}.{}.",
            jose::b64e(br#"{"alg":"none","typ":"brahma-seed-manifest+jws"}"#),
            parts[1]
        );
        assert!(verify(&none, &trusted).is_err());
        // a payload that lies about its sizes, signed with the trusted key: still refused
        let mut p: Value = serde_json::from_slice(&jose::b64d(parts[1]).unwrap()).unwrap();
        p["total_size"] = json!(1);
        assert!(sign(&p, &k).is_err());
        for (field, v, msg) in [
            ("total_size", json!(1), "total_size"),
            ("chunk_size", json!(3000), "chunk_size"),
            ("origins", json!(["http://x"]), "origins"),
            ("v", json!(2), "version"),
            ("kind", json!("other"), "kind"),
            ("package", json!("../x"), "package"),
            ("created", json!(true), "created"),
        ] {
            let mut p: Value = serde_json::from_slice(&jose::b64d(parts[1]).unwrap()).unwrap();
            p[field] = v;
            let header =
                json!({"alg": ALG, "typ": TYP, "kid": jose::thumbprint(&public_jwk(&k)).unwrap()});
            let input = format!("{}.{}", jose::b64e(&canon(&header)), jose::b64e(&canon(&p)));
            let tok = format!("{input}.{}", jose::b64e(k.sign(input.as_bytes()).as_ref()));
            let e = verify(&tok, &trusted).unwrap_err();
            assert!(e.contains(msg), "{field}: {e}");
        }
        assert!(verify("é", &trusted).unwrap_err().contains("ASCII"));
    }
}
