// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma-expertd models list | add NAME [--keep-source]`: the generation models of this machine.
//!
//! Every file comes from its repository at a pinned commit and is kept only if its size and SHA-256
//! are the pinned ones; a download that broke off goes on where it stopped. FLUX is then quantized
//! once to 4 bits and the video model's text encoder to 8, and the originals of those are deleted.
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use brahma_generate::{flux, wan};
use http_body_util::BodyExt as _;
use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;

use super::models::{self, Model, Net, Source, KIND, MODELS};
use super::service;
use crate::auth::net::Https;
use crate::chats::default_home;
use crate::filelock::file_lock;

const GIB: f64 = (1u64 << 30) as f64;
/// How often one source is tried again after the connection broke off.
const TRIES: usize = 5;
/// The longest it waits for a busy server, in seconds.
const MAX_WAIT: u64 = 300;

type Result<T> = std::result::Result<T, String>;

fn hex(d: impl AsRef<[u8]>) -> String {
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// The hash of a file's first bytes, all of them.
fn hash(path: &Path) -> std::io::Result<Sha256> {
    let (mut f, mut h) = (std::fs::File::open(path)?, Sha256::new());
    let mut buf = vec![0; 4 << 20];
    loop {
        match f.read(&mut buf)? {
            0 => return Ok(h),
            n => h.update(&buf[..n]),
        }
    }
}

fn sha256(path: &Path) -> Result<String> {
    let h = hash(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(hex(h.finalize()))
}

fn size_of(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// The Hugging Face token the person signed in with, from where its own tools keep it.
fn token() -> Option<String> {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let kept = || {
        let user = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        let dir = var("HF_HOME").map(PathBuf::from).or_else(|| {
            let cache = var("XDG_CACHE_HOME").map(PathBuf::from);
            let cache = cache.or_else(|| Some(PathBuf::from(var(user)?).join(".cache")));
            Some(cache?.join("huggingface"))
        });
        std::fs::read_to_string(dir?.join("token")).ok()
    };
    let t = var("HF_TOKEN").or_else(|| var("HUGGING_FACE_HUB_TOKEN"));
    let t = t.or_else(kept)?.trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// A file at a commit, never at a branch, which can move.
fn url(repo: &str, revision: &str, path: &str) -> Result<String> {
    if revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{repo}: revision must be a 40-hex commit"));
    }
    if path.starts_with('/') || path.split('/').any(|p| p == "..") {
        return Err(format!("{path}: not a relative path inside the repository"));
    }
    Ok(format!(
        "https://huggingface.co/{repo}/resolve/{revision}/{path}"
    ))
}

/// A pinned file: where it goes, its size and its SHA-256.
struct Pinned<'a> {
    to: &'a Path,
    size: u64,
    digest: &'a str,
}

/// Why a transfer ended early.
struct Broke {
    why: String,
    /// the server is only busy or out of reach: seconds until it takes requests again, where it says
    /// so
    busy: Option<Option<u64>>,
}

impl From<String> for Broke {
    fn from(why: String) -> Broke {
        Broke { why, busy: None }
    }
}

/// How long a busy server asks to be left alone: Retry-After, or the time left in Hugging Face's
/// RateLimit window ("resolvers";r=0;t=202).
fn wait_for(headers: &http::HeaderMap) -> Option<u64> {
    let of = |k: &str| headers.get(k)?.to_str().ok();
    let left = |v: &str| {
        v.split(';')
            .find_map(|p| p.trim().strip_prefix("t=")?.parse().ok())
    };
    let after = of("retry-after").and_then(|v| v.trim().parse().ok());
    after.or_else(|| left(of("ratelimit")?))
}

/// Reads `url` into the file's .part, on from where that ends, and checks what is there.
async fn fetch(
    net: &Https,
    url: &str,
    token: Option<&str>,
    file: &Pinned<'_>,
) -> std::result::Result<(), Broke> {
    let part = PathBuf::from(format!("{}.part", file.to.display()));
    let e = |e: std::io::Error| format!("{}: {e}", part.display());
    let name = file.to.file_name().unwrap_or_default().to_string_lossy();
    let mut have = size_of(&part).unwrap_or(0);
    let mut sum = Sha256::new();
    if have > file.size {
        have = 0;
    } else if have > 0 {
        sum = hash(&part).map_err(e)?;
    }
    if have < file.size {
        let range = (have > 0).then(|| ("Range", format!("bytes={have}-")));
        let own: Vec<_> = token
            .map(|t| ("Authorization", format!("Bearer {t}")))
            .into_iter()
            .collect();
        let r = net
            .open(url, range.as_slice(), &own)
            .await
            .map_err(|e| Broke {
                why: e.0,
                busy: Some(None), // no answer at all: the network may be back in a moment
            })?;
        let status = r.status().as_u16();
        if have > 0 && status == 200 {
            (have, sum) = (0, Sha256::new()); // the server sends the whole file again
        } else if status != 200 && status != 206 {
            let busy = status == 429 || (500..600).contains(&status);
            return Err(Broke {
                why: format!("{name}: HTTP {status}"),
                busy: busy.then(|| wait_for(r.headers())),
            });
        }
        let mut f = tokio::fs::OpenOptions::new();
        let f = f
            .create(true)
            .write(true)
            .truncate(have == 0)
            .append(have > 0);
        let mut f = f.open(&part).await.map_err(e)?;
        let (t0, start) = (Instant::now(), have);
        let mut body = r.into_body();
        let wait = std::time::Duration::from_secs(60);
        while let Some(frame) = tokio::time::timeout(wait, body.frame())
            .await
            .map_err(|_| format!("{name}: nothing came for a minute"))?
        {
            let frame = frame.map_err(|e| format!("{name}: {e}"))?;
            let Ok(data) = frame.into_data() else {
                continue;
            };
            let before = have;
            have += data.len() as u64;
            if have > file.size {
                return Err(format!("{name}: more bytes than the pinned size").into());
            }
            sum.update(&data);
            f.write_all(&data).await.map_err(e)?;
            if file.size > 1 << 28 && before >> 30 != have >> 30 {
                let rate = (have - start) as f64 / t0.elapsed().as_secs_f64() / 1048576.0;
                let (a, b) = (have as f64 / GIB, file.size as f64 / GIB);
                println!("  {name}: {a:.1} of {b:.1} GB ({rate:.0} MB/s)");
            }
        }
        f.flush().await.map_err(e)?;
        f.sync_all().await.map_err(e)?;
    }
    if have != file.size {
        return Err(format!("{name}: got {have} bytes, pinned size is {}", file.size).into());
    }
    let got = hex(sum.finalize());
    if got != file.digest {
        std::fs::remove_file(&part).map_err(e)?;
        return Err(format!(
            "{name}: SHA-256 {got} does not match the pinned {}; deleted",
            file.digest
        )
        .into());
    }
    Ok(std::fs::rename(&part, file.to).map_err(e)?)
}

/// One pinned file from its repository, else from a mirror with the same bytes.
async fn get(net: &Https, src: &Source, path: &str, file: &Pinned<'_>) -> Result<()> {
    if size_of(file.to) == Some(file.size) && sha256(file.to)? == file.digest {
        return Ok(());
    }
    if let Some(dir) = file.to.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let token = src.needs_token.then(token).flatten();
    let mut errors = Vec::new();
    let mut from: Vec<(&str, &str, Option<&str>)> = Vec::new();
    if src.needs_token && token.is_none() {
        errors.push(format!(
            "{}: needs `hf auth login` and its terms accepted",
            src.repo
        ));
    } else {
        from.push((&src.repo, &src.revision, token.as_deref()));
    }
    from.extend(src.mirrors.iter().map(|m| (&*m.0, &*m.1, None)));
    for (repo, revision, token) in from {
        let mb = file.size as f64 / 1048576.0;
        println!("Fetching {path} ({mb:.0} MB) from {repo}@{revision:.10} ...");
        let url = url(repo, revision, path)?;
        for i in 0..TRIES {
            let part = PathBuf::from(format!("{}.part", file.to.display()));
            let before = size_of(&part);
            let Err(e) = fetch(net, &url, token, file).await else {
                return Ok(());
            };
            // worth another try: a transfer that got somewhere, and a server that is only busy
            let moved = size_of(&part).unwrap_or(0) > before.unwrap_or(0);
            if i + 1 == TRIES || !(moved || e.busy.is_some()) {
                errors.push(format!("{repo}: {}", e.why));
                break;
            }
            let wait = e.busy.flatten().unwrap_or(1 << i).min(MAX_WAIT);
            println!("  {}; trying again in {wait} s", e.why);
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
        }
    }
    Err(format!(
        "{path}: no source gave the pinned bytes ({})",
        errors.join("; ")
    ))
}

/// Whether the files made from an earlier download are still what that install wrote.
fn made_stands(m: &Model, dir: &Path) -> bool {
    let man: Value = std::fs::read(dir.join("manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_slice(&s).ok())
        .unwrap_or_default();
    !m.made().is_empty()
        && m.made().iter().all(|f| {
            let want = man["outputs"][*f].as_str();
            want.is_some() && sha256(&dir.join(f)).ok().as_deref() == want
        })
}

/// Downloads and checks a model and makes its own files, in BRAHMA_HOME/models.
pub async fn install(net: &Https, m: &Model, home: &Path, keep_source: bool) -> Result<PathBuf> {
    if m.net == Net::Kokoro {
        return Err(format!("{} is installed by `{}`", m.name, m.command()));
    }
    let dir = m.path(home);
    let e = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(&dir).map_err(e)?;
    // a second install of the model waits for the first, then finds its files in place
    let _lock = file_lock(&dir.join("install.lock")).map_err(e)?;
    let have_made = !keep_source && made_stands(m, &dir);
    // an install that breaks off must not look complete
    match std::fs::remove_file(dir.join("manifest.json")) {
        Err(x) if x.kind() != std::io::ErrorKind::NotFound => return Err(e(x)),
        _ => {}
    }
    // the whole download of FLUX goes once it is quantized, so its pins put it here, apart
    let source = dir.join("source");
    let sources = models::sources(m.id);
    let mut outputs = BTreeMap::new();
    let mut spent = Vec::new();
    for src in &sources {
        let sub = dir.join(&src.subdir);
        for (path, size, digest) in &src.files {
            let to = sub.join(path);
            if m.spent(path) {
                if have_made {
                    continue;
                }
                spent.push(to.clone());
            } else {
                let name = Path::new(&src.subdir).join(path);
                let name = name.to_string_lossy().replace('\\', "/");
                outputs.insert(name, digest.clone());
            }
            let file = Pinned {
                to: &to,
                size: *size,
                digest,
            };
            get(net, src, path, &file).await?;
        }
    }
    let t0 = Instant::now();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if !have_made && !m.made().is_empty() {
        println!("Quantizing (one time, a few minutes) ...");
        let (src, out) = (source.clone(), dir.clone());
        let net = m.net;
        let made = move || match net {
            Net::Flux => flux::convert(&src, &out, threads, &|s| println!("  {s}")),
            _ => wan::convert(&out, threads),
        };
        tokio::task::spawn_blocking(made)
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
    }
    for f in m.made() {
        outputs.insert(f.to_string(), sha256(&dir.join(f))?);
    }
    let from: Vec<Value> = sources
        .iter()
        .map(|s| json!({"repo": s.repo, "revision": s.revision}))
        .collect();
    let mut man = json!({
        "model": m.id, "kind": KIND, "modality": m.modality(), "task": m.task,
        "upstream": m.upstream, "license": m.license, "sources": from, "outputs": outputs,
        "installed_at": crate::auth::now(), "complete": true,
    });
    if !have_made && !m.made().is_empty() {
        man["convert_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    }
    let tmp = dir.join("manifest.json.tmp");
    std::fs::write(&tmp, format!("{man:#}")).map_err(e)?;
    std::fs::rename(&tmp, dir.join("manifest.json")).map_err(e)?;
    if !keep_source {
        for f in spent {
            let _ = std::fs::remove_file(f);
        }
        if m.net == Net::Flux {
            let _ = std::fs::remove_dir_all(&source);
        }
    }
    Ok(dir)
}

/// The model `name` means: its id, or the best model of a task.
/// A model by its id, or by its task: then the one this machine should run.
fn named(name: &str) -> Option<&'static Model> {
    models::find(name).or_else(|| service::best(name))
}

fn list(home: &Path, json: bool) {
    let mut rows = Vec::new();
    for m in &MODELS {
        let dir = m.path(home).display().to_string();
        let installed = m.installed(home);
        if json {
            let mut r = Map::new();
            r.insert("id".into(), json!(m.id));
            r.insert("task".into(), json!(m.task));
            r.insert("name".into(), json!(m.name));
            r.insert("license".into(), json!(m.license));
            r.insert("installed".into(), json!(installed));
            r.insert("dir".into(), json!(dir));
            rows.push(Value::Object(r));
            continue;
        }
        let how = if installed {
            format!("installed: {dir}")
        } else {
            format!("not installed: {}", m.command())
        };
        println!(
            "  {:6} {:22} {}, {}: {how}",
            m.task, m.id, m.name, m.license
        );
    }
    if json {
        println!("{}", Value::Array(rows));
    }
}

async fn add(name: &str, keep_source: bool) -> Result<()> {
    let m = named(name).ok_or_else(|| {
        let ids: Vec<_> = MODELS.iter().map(|m| m.id).collect();
        format!("no generation model {name:?} ({})", ids.join(", "))
    })?;
    let home = default_home();
    println!(
        "Installing {} ({}; {}) into {}.\nDownloads about {:.0} GB, every file at a pinned commit \
         and SHA-256 checked{}.",
        m.name,
        m.license,
        m.upstream,
        m.path(&home).display(),
        m.download_gb,
        if m.made().is_empty() {
            String::new()
        } else {
            format!(
                ", then quantizes once to about {:.0} GB and deletes what that replaces",
                m.installed_gb
            )
        }
    );
    let net = Https::new();
    let dir = install(&net, m, &home, keep_source).await?;
    println!(
        "Ready: {}. In the chat: /{} PROMPT; or brahma generate {} \"PROMPT\".\nRuns on this \
         machine only (generate_service = local in config.json; docs/generation.md).",
        dir.display(),
        m.task,
        m.task
    );
    let old = home.join("models/image-flux1-schnell-q4");
    if m.net == Net::Flux && old.is_dir() {
        println!(
            "The older copy in {} is no longer used and can be deleted.",
            old.display()
        );
    }
    Ok(())
}

pub fn cli(args: &[String]) -> i32 {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = match args[..] {
        ["list"] => return (list(&default_home(), false), 0).1,
        ["list", "--json"] => return (list(&default_home(), true), 0).1,
        ["add", name] => (name, false),
        ["add", name, "--keep-source"] => (name, true),
        _ => {
            eprintln!("usage: brahma-expertd models list [--json] | add NAME [--keep-source]");
            return 2;
        }
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build();
    let done = rt
        .map_err(|e| e.to_string())
        .and_then(|rt| rt.block_on(add(r.0, r.1)));
    match done {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_come_from_a_commit_inside_the_repository() {
        let rev = "a".repeat(40);
        let u = url("o/r", &rev, "vae/x.json").unwrap();
        assert_eq!(
            u,
            format!("https://huggingface.co/o/r/resolve/{rev}/vae/x.json")
        );
        assert!(url("o/r", "main", "x").is_err());
        assert!(url("o/r", &rev, "../x").is_err());
        assert!(url("o/r", &rev, "/etc/x").is_err());
    }

    #[test]
    fn every_model_is_pinned() {
        for m in MODELS.iter().filter(|m| m.net != Net::Kokoro) {
            let s = models::sources(m.id);
            let bytes: u64 = s.iter().flat_map(|s| &s.files).map(|f| f.1).sum();
            assert!(
                (bytes as f64 / 1e9 - m.download_gb).abs() < 0.2,
                "{}: {bytes}",
                m.id
            );
            for s in &s {
                assert_eq!(s.license, m.license); // what scripts/build_enterprise.py lists
                for (path, size, digest) in &s.files {
                    assert!(*size > 0 && digest.len() == 64, "{path}");
                    url(&s.repo, &s.revision, path).unwrap();
                    for m in &s.mirrors {
                        url(&m.0, &m.1, path).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn a_busy_server_says_when_to_come_back() {
        let of = |k: &'static str, v: &str| {
            let mut h = http::HeaderMap::new();
            h.insert(k, v.parse().unwrap());
            wait_for(&h)
        };
        assert_eq!(of("retry-after", "7"), Some(7));
        assert_eq!(of("ratelimit", "\"resolvers\";r=0;t=202"), Some(202));
        assert_eq!(of("retry-after", "Fri, 25 Dec 2026 19:00:00 GMT"), None);
        assert_eq!(wait_for(&http::HeaderMap::new()), None);
    }

    #[test]
    fn a_task_names_a_model_for_this_machine() {
        assert_eq!(named("image").unwrap().task, "image");
        assert_eq!(named("music").unwrap().id, "acestep-v15-xl-turbo");
        assert_eq!(named("segmind-vega-rt").unwrap().id, "segmind-vega-rt");
        assert!(named("nothing").is_none());
    }

    /// An install in progress, one of older files and a finished one.
    #[test]
    fn installed_means_the_manifest_and_every_file() {
        let home = tempfile::tempdir().unwrap();
        let m = models::find("wan2.1-t2v-1.3b").unwrap();
        let dir = m.path(home.path());
        std::fs::create_dir_all(dir.join("vae")).unwrap();
        assert!(!m.installed(home.path()));
        std::fs::write(dir.join("vae/config.json"), "{}").unwrap();
        let man = json!({"complete": true, "outputs": {"vae/config.json": "x"}});
        std::fs::write(dir.join("manifest.json"), man.to_string()).unwrap();
        assert!(!m.installed(home.path()), "its text encoder is not made");
        std::fs::write(dir.join(wan::T5), "x").unwrap();
        assert!(m.installed(home.path()));
        assert!(!made_stands(m, &dir), "no hash of it was kept");
        std::fs::remove_file(dir.join("vae/config.json")).unwrap();
        assert!(!m.installed(home.path()));
    }
}
