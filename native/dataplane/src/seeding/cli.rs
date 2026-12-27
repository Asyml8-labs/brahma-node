// SPDX-License-Identifier: AGPL-3.0-only
//! The release tooling's commands (scripts/seed_release.py, scripts/build_enterprise.py), run as
//! `brahma-expertd <command> ...` without a node:
//!
//! * `seed-manifest build MODEL_DIR OUT_DIR [--name NAME] [--chunk-size N] [--origin URL]...
//!   (--key-stdin | --unsigned)`: manifests for a converted model, OUT_DIR/base.jws and
//!   OUT_DIR/experts/<eid>.jws signed with the Ed25519 release key read from stdin (PKCS#8 PEM;
//!   never argv), plus OUT_DIR/index.json, which is also printed. `--unsigned` writes the payloads
//!   as JSON (`.json`) for review.
//! * `seed-manifest verify MANIFEST... [--key JWK_OR_HEX]... [--model-dir DIR]`: each manifest
//!   checked against the shipped release keys and `--key`, and with `--model-dir` every chunk of the
//!   files on disk; one JSON line per manifest. Exit 1 when a chunk does not match.
//! * `seed-manifest payloads UNSIGNED_DIR`: the checked payloads of an `--unsigned` build,
//!   `{"model", "model_hash", "packages": {package: payload}}` (the key holder's signing script).
//! * `seed-manifest import-signed SIGNED_JSON UNSIGNED_DIR`: the key holder's tokens checked
//!   against that build (same payloads, signed by the JWK in SIGNED_JSON), written as `.jws` files
//!   with the signed index.json, which is also printed.
//! * `seed-manifest model-hash`: the model hash of `{path: blake3}` on stdin.
//! * `seed-keys [--key JWK_OR_HEX]...`: the trusted keys, `{kid: JWK}`.
//! * `seed-fetch DEST --origin URL [--allow-http] [--key JWK_OR_HEX]...`: the model library's
//!   download (brahma/library.py). Each stdin line is `{"token", "package", "model",
//!   "model_hash"}`; the manifest is checked against the trusted keys and those names before
//!   anything is written, then fetched from the origin into DEST. One JSON line per request, in the
//!   order they finish: `{"line": n, "ok": true, "files": {path: blake3}, "bytes", "from_origin",
//!   "origin_bad"}` or `{"line": n, "ok": false, "kind": "manifest"|"fetch", "error", "origin_bad"}`
//!   (n counts stdin lines from 0; origin_bad counts chunks the origin got wrong so far).
//!
//! Errors go to stderr with exit status 2.

use std::path::{Path, PathBuf};

use ring::signature::Ed25519KeyPair;
use serde_json::{json, Map, Value};

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use super::fetch::Fetcher;
use super::manifest::{self, Build};
use super::origin::Origin;
use super::peers::PeerBook;
use super::store::verify_on_disk;
use crate::lanmesh::Identity;

struct Args {
    pos: Vec<String>,
    opts: Vec<(String, String)>,
    flags: Vec<String>,
}

fn parse(args: &[String], with_value: &[&str], flags: &[&str]) -> Result<Args, String> {
    let mut a = Args {
        pos: Vec::new(),
        opts: Vec::new(),
        flags: Vec::new(),
    };
    let mut it = args.iter();
    while let Some(x) = it.next() {
        if with_value.contains(&x.as_str()) {
            let v = it.next().ok_or_else(|| format!("{x} needs a value"))?;
            a.opts.push((x.clone(), v.clone()));
        } else if flags.contains(&x.as_str()) {
            a.flags.push(x.clone());
        } else if x.starts_with("--") {
            return Err(format!("unknown option {x}"));
        } else {
            a.pos.push(x.clone());
        }
    }
    Ok(a)
}

impl Args {
    fn all(&self, k: &str) -> Vec<String> {
        self.opts
            .iter()
            .filter(|(o, _)| o == k)
            .map(|(_, v)| v.clone())
            .collect()
    }

    fn one(&self, k: &str) -> Option<String> {
        self.all(k).pop()
    }

    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

fn read_key() -> Result<Ed25519KeyPair, String> {
    let mut raw = Vec::new();
    std::io::Read::read_to_end(&mut std::io::stdin(), &mut raw).map_err(|e| e.to_string())?;
    let p = pem::parse(raw).map_err(|e| format!("the release key on stdin: {e}"))?;
    Ed25519KeyPair::from_pkcs8_maybe_unchecked(p.contents())
        .map_err(|_| "the release key must be an Ed25519 private key (PKCS#8)".to_string())
}

fn write(path: &Path, data: &str) -> Result<(), String> {
    std::fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))
}

fn build(a: &Args) -> Result<Value, String> {
    let [model_dir, out] = &a.pos[..] else {
        return Err("usage: seed-manifest build MODEL_DIR OUT_DIR [options]".into());
    };
    let (model_dir, out) = (PathBuf::from(model_dir), PathBuf::from(out));
    let key = match (a.flag("--key-stdin"), a.flag("--unsigned")) {
        (true, false) => Some(read_key()?),
        (false, true) => None,
        _ => return Err("give one of --key-stdin and --unsigned".into()),
    };
    let name = match a.one("--name") {
        Some(n) => n,
        None => std::path::absolute(&model_dir)
            .map_err(|e| e.to_string())?
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or("name the model with --name")?,
    };
    let chunk_size = match a.one("--chunk-size") {
        Some(c) => c.parse().map_err(|_| format!("bad --chunk-size {c}"))?,
        None => manifest::DEFAULT_CHUNK,
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let origins = a.all("--origin");
    let b = Build {
        name: &name,
        chunk_size,
        origins: &origins,
        created,
    };
    let payloads = manifest::build_model(&model_dir, &b)?;
    std::fs::create_dir_all(out.join("experts")).map_err(|e| format!("{}: {e}", out.display()))?;
    let trusted = match &key {
        Some(k) => manifest::trusted_keys(&[manifest::public_jwk(k).to_string()])?,
        None => manifest::Trusted::new(),
    };
    let mut packages = Map::new();
    for p in &payloads {
        let rel = match p["expert"].as_str() {
            Some(e) => format!("experts/{e}"),
            None => "base".into(),
        };
        let pkg = p["package"].as_str().unwrap_or("").to_string();
        let Some(k) = &key else {
            let text = serde_json::to_string_pretty(p).map_err(|e| e.to_string())?;
            write(&out.join(format!("{rel}.json")), &text)?;
            packages.insert(pkg, json!({"file": format!("{rel}.json"), "signed": false}));
            continue;
        };
        let token = manifest::sign(p, k)?;
        write(&out.join(format!("{rel}.jws")), &token)?;
        let man = manifest::verify(&token, &trusted)?;
        packages.insert(
            pkg,
            json!({"file": format!("{rel}.jws"), "manifest": man.hash,
                   "bytes": man.total_size, "chunks": man.chunks.len()}),
        );
    }
    let index = json!({"model": name, "model_hash": payloads[0]["model"]["hash"],
                       "packages": packages});
    let text = serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?;
    write(&out.join("index.json"), &text)?;
    Ok(index)
}

/// The rows of `verify`, and whether every chunk on disk matched.
fn verify(a: &Args) -> Result<(Vec<Value>, bool), String> {
    if a.pos.is_empty() {
        return Err(
            "usage: seed-manifest verify MANIFEST... [--key K]... [--model-dir DIR]".into(),
        );
    }
    let trusted = manifest::trusted_keys(&a.all("--key"))?;
    if trusted.is_empty() {
        return Err("no trusted release key; give --key".into());
    }
    let (mut rows, mut ok) = (Vec::new(), true);
    for p in &a.pos {
        let token = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        let man = manifest::verify(&token, &trusted).map_err(|e| format!("{p}: {e}"))?;
        let mut row = json!({"file": p, "package": man.package, "manifest": man.hash,
                             "kid": man.kid, "bytes": man.total_size});
        if let Some(d) = a.one("--model-dir") {
            let bad = verify_on_disk(&man, Path::new(&d)).len();
            ok &= bad == 0;
            row["bad_chunks"] = json!(bad);
        }
        rows.push(row);
    }
    Ok((rows, ok))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// (index, {package: payload}) of an `--unsigned` build, every payload checked.
fn unsigned(dir: &Path) -> Result<(Value, Map<String, Value>), String> {
    let index = read_json(&dir.join("index.json"))?;
    let rows = index["packages"]
        .as_object()
        .ok_or("index.json has no packages")?;
    let mut payloads = Map::new();
    for (pkg, row) in rows {
        if row.get("signed") != Some(&json!(false)) {
            return Err(format!("{} is not an --unsigned build", dir.display()));
        }
        let file = manifest::check_path(&row["file"])?;
        let p = read_json(&dir.join(file))?;
        manifest::check_payload(&p).map_err(|e| format!("{pkg}: {e}"))?;
        payloads.insert(pkg.clone(), p);
    }
    Ok((index, payloads))
}

fn payloads(a: &Args) -> Result<Value, String> {
    let [dir] = &a.pos[..] else {
        return Err("usage: seed-manifest payloads UNSIGNED_DIR".into());
    };
    let (index, payloads) = unsigned(Path::new(dir))?;
    Ok(json!({"model": index["model"], "model_hash": index["model_hash"], "packages": payloads}))
}

fn import_signed(a: &Args) -> Result<Value, String> {
    let [signed, dir] = &a.pos[..] else {
        return Err("usage: seed-manifest import-signed SIGNED_JSON UNSIGNED_DIR".into());
    };
    let (dir, (index, payloads)) = (Path::new(dir), unsigned(Path::new(dir))?);
    let got = read_json(Path::new(signed))?;
    let model = index["model"].as_str().unwrap_or("");
    let tokens = got["models"][model]
        .as_object()
        .ok_or_else(|| format!("{signed} does not sign {model:?}"))?;
    let jwk = &got["jwk"];
    let trusted = manifest::trusted_keys(&[jwk.to_string()])?;
    let kid = jwk["kid"].as_str().unwrap_or("");
    let names = |m: &Map<String, Value>| m.keys().cloned().collect::<Vec<_>>();
    if names(tokens) != names(&payloads) {
        return Err("the signed packages differ from the unsigned build".into());
    }
    let mut packages = Map::new();
    for (pkg, token) in tokens {
        let token = token
            .as_str()
            .ok_or_else(|| format!("{pkg}: not a token"))?;
        let man = manifest::verify(token, &trusted).map_err(|e| format!("{pkg}: {e}"))?;
        if man.kid != kid || man.payload != payloads[pkg] {
            return Err(format!(
                "{pkg}: the signed manifest is not the one built here"
            ));
        }
        let file = index["packages"][pkg]["file"].as_str().unwrap_or("");
        let rel = file
            .strip_suffix(".json")
            .ok_or_else(|| format!("{pkg}: {file}"))?;
        write(&dir.join(format!("{rel}.jws")), token)?;
        packages.insert(
            pkg.clone(),
            json!({"file": format!("{rel}.jws"), "manifest": man.hash,
                   "bytes": man.total_size, "chunks": man.chunks.len()}),
        );
    }
    let signed = json!({"model": model, "model_hash": index["model_hash"], "packages": packages});
    let text = serde_json::to_string_pretty(&signed).map_err(|e| e.to_string())?;
    write(&dir.join("index.json"), &text)?;
    Ok(signed)
}

fn model_hash() -> Result<Value, String> {
    let files: BTreeMap<String, String> =
        serde_json::from_reader(std::io::stdin()).map_err(|e| format!("stdin: {e}"))?;
    Ok(json!(manifest::model_hash(&files)))
}

/// One library request: the manifest checked against the trusted keys and the names the index
/// gave before anything is written, then fetched from the origin.
async fn fetch_one(fetcher: &Fetcher, origin: &Origin, dest: &Path, line: &str) -> Value {
    let bad = || {
        fetcher
            .stats
            .lock()
            .unwrap()
            .get("origin_bad")
            .copied()
            .unwrap_or(0)
    };
    let refuse =
        |kind: &str, e: String| json!({"ok": false, "kind": kind, "error": e, "origin_bad": bad()});
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return refuse("manifest", format!("bad request: {e}")),
    };
    let token = req["token"].as_str().unwrap_or("");
    let man = match manifest::verify(token, &fetcher.trusted) {
        Ok(m) => m,
        Err(e) => return refuse("manifest", e),
    };
    if man.package != req["package"].as_str().unwrap_or("")
        || man.payload["model"]["name"] != req["model"]
        || man.payload["model"]["hash"] != req["model_hash"]
    {
        return refuse("manifest", "a manifest for another package or model".into());
    }
    match fetcher
        .fetch(token, dest, &[], std::slice::from_ref(origin))
        .await
    {
        Ok(r) => {
            let files: Map<String, Value> = man.payload["files"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|f| {
                    (
                        f["path"].as_str().unwrap_or("").to_string(),
                        f["blake3"].clone(),
                    )
                })
                .collect();
            json!({"ok": true, "files": files, "bytes": man.total_size,
                   "from_origin": r.from_origin, "origin_bad": bad()})
        }
        Err(e) => refuse("fetch", e.message),
    }
}

fn seed_fetch(a: &Args) -> Result<(), String> {
    let [dest] = &a.pos[..] else {
        return Err("usage: seed-fetch DEST --origin URL [--allow-http] [--key K]...".into());
    };
    let trusted = manifest::trusted_keys(&a.all("--key"))?;
    if trusted.is_empty() {
        return Err("no trusted release key".into());
    }
    let base = a.one("--origin").ok_or("give --origin")?;
    let origin = Arc::new(Origin::new(&base, a.flag("--allow-http"))?);
    let mut fetcher = Fetcher::new(
        Arc::new(Identity::generate()), // signs nothing: no peers
        trusted,
        Arc::new(Mutex::new(PeerBook::open(None))),
    );
    if let Some(s) = a.one("--origin-backoff") {
        fetcher.origin_backoff_s = s.parse().map_err(|_| format!("bad --origin-backoff {s}"))?;
    }
    let (fetcher, dest) = (Arc::new(fetcher), Arc::new(PathBuf::from(dest)));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    rt.block_on(async move {
        let mut tasks = tokio::task::JoinSet::new();
        let mut n = 0u64;
        while let Some(line) = rx.recv().await {
            let (f, o, d) = (fetcher.clone(), origin.clone(), dest.clone());
            tasks.spawn(async move {
                let mut out = fetch_one(&f, &o, &d, &line).await;
                out["line"] = json!(n);
                println!("{out}");
            });
            n += 1;
        }
        while tasks.join_next().await.is_some() {}
    });
    Ok(())
}

/// Run a command; its exit status.
pub fn main(cmd: &str, args: &[String]) -> i32 {
    let r = match (cmd, args.first().map(String::as_str)) {
        ("seed-manifest", Some("build")) => parse(
            &args[1..],
            &["--name", "--chunk-size", "--origin"],
            &["--key-stdin", "--unsigned"],
        )
        .and_then(|a| build(&a))
        .map(|index| {
            println!(
                "{}",
                serde_json::to_string_pretty(&index).unwrap_or_default()
            );
            0
        }),
        ("seed-manifest", Some("verify")) => parse(&args[1..], &["--key", "--model-dir"], &[])
            .and_then(|a| verify(&a))
            .map(|(rows, ok)| {
                for r in rows {
                    println!("{r}");
                }
                if ok {
                    0
                } else {
                    1
                }
            }),
        ("seed-manifest", Some("payloads")) => parse(&args[1..], &[], &[])
            .and_then(|a| payloads(&a))
            .map(|v| {
                println!("{v}");
                0
            }),
        ("seed-manifest", Some("import-signed")) => parse(&args[1..], &[], &[])
            .and_then(|a| import_signed(&a))
            .map(|v| {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                0
            }),
        ("seed-manifest", Some("model-hash")) => model_hash().map(|v| {
            println!("{v}");
            0
        }),
        ("seed-fetch", _) => parse(
            args,
            &["--origin", "--key", "--origin-backoff"],
            &["--allow-http"],
        )
        .and_then(|a| seed_fetch(&a))
        .map(|()| 0),
        ("seed-keys", _) => parse(args, &["--key"], &[])
            .and_then(|a| manifest::trusted_keys(&a.all("--key")))
            .map(|t| {
                println!("{}", json!(t));
                0
            }),
        _ => Err(format!(
            "usage: {cmd} (seed-manifest build|verify|payloads|import-signed|model-hash ..., \
             seed-keys [--key K]..., seed-fetch DEST --origin URL ...)"
        )),
    };
    r.unwrap_or_else(|e| {
        eprintln!("{cmd}: {e}");
        2
    })
}
