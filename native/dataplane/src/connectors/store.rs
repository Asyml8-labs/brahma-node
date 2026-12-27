// SPDX-License-Identifier: AGPL-3.0-only
//! Installed connectors and their secrets.
//!
//! `<home>/connectors.json` (0600) holds `[{id, catalog_id, config, secret_fields, enabled,
//! installed_at}]`: no secret is in it. Secrets live in the macOS login Keychain as generic
//! passwords (service `brahma-connector`, account `<id>/<field>`): `security` reads the password
//! from its standard input (`-w` given last with no value), so it is never in an argument list
//! `ps` shows. Elsewhere they are in `<home>/connector-secrets.json` (0600).
//!
//! `security` reads at most 128 characters that way (getpass(3)), and drops the rest. What is longer,
//! a pasted token or what a sign-in gave (oauth.rs), is a sealed file in `<home>/connectors/<id>/`,
//! and the secret is its key.

use super::catalog::{Catalog, Values};
use super::{Refusal, Res};
use crate::auth;
use crate::filelock::{file_lock, FileLock};
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305, NONCE_LEN};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SECURITY: &str = "/usr/bin/security";
const SERVICE: &str = "brahma-connector";
/// What `security` reads of a secret.
const KEYCHAIN_MAX: usize = 128;
/// The secret that opens a connector's sealed files.
const SEALING_KEY: &str = "sealing-key";
const SIGN_IN: &str = "sign-in";
const SECURITY_TIMEOUT: Duration = Duration::from_secs(10);

fn yes() -> bool {
    true
}

/// One installed connector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub catalog_id: String,
    #[serde(default)]
    pub config: Values,
    #[serde(default)]
    pub secret_fields: Vec<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub installed_at: Option<u64>,
    /// a system connector: always on, never removed
    #[serde(skip)]
    pub system: bool,
}

#[derive(Debug, Clone)]
pub struct Store {
    home: PathBuf,
    keychain: bool,
}

type Secrets = BTreeMap<String, Values>;

impl Store {
    pub fn new(home: &Path, keychain: bool) -> Store {
        Store {
            home: home.to_path_buf(),
            keychain,
        }
    }

    /// Whether secrets go to the Keychain here (`BRAHMA_CONNECTOR_SECRETS=file`: a Mac without a
    /// login session).
    pub fn has_keychain() -> bool {
        cfg!(target_os = "macos")
            && std::env::var("BRAHMA_CONNECTOR_SECRETS").as_deref() != Ok("file")
            && Path::new(SECURITY).exists()
    }

    pub fn path(&self) -> PathBuf {
        self.home.join("connectors.json")
    }

    pub fn secrets_path(&self) -> PathBuf {
        self.home.join("connector-secrets.json")
    }

    /// The folder a connector's server runs in, made on first use (0700).
    pub fn work_dir(&self, id: &str) -> Res<PathBuf> {
        let d = self.home.join("connectors").join(id);
        auth::make_private_dir(&d).map_err(|e| failed(&d, &e))?;
        Ok(d)
    }

    // -- the list ---------------------------------------------------------------------------------

    fn load(&self) -> Res<Vec<Item>> {
        read_json(&self.path())
    }

    fn save(&self, items: &[Item]) -> Res<()> {
        write_json(&self.path(), &items)
    }

    /// One writer at a time: the node and `brahma connectors` change the same file.
    fn lock(&self) -> Res<FileLock> {
        let p = self.home.join("connectors.lock");
        auth::make_private_dir(&self.home)
            .and_then(|()| file_lock(&p))
            .map_err(|e| failed(&p, &e))
    }

    /// What is installed: the user's connectors, plus every system connector that needs no setup.
    /// One that needs a value (Files: a folder) is installed and removed by the user like any
    /// other, so a folder given by mistake can be taken back.
    pub fn installed(&self, catalog: &Catalog) -> Vec<Item> {
        // a list that can't be read shows as empty; `add` and `remove` refuse to write over it
        let mut items = self.load().unwrap_or_default();
        for e in catalog.iter().filter(|e| e.always_on()) {
            let mut have = false;
            for i in items.iter_mut().filter(|i| i.catalog_id == e.id) {
                (i.enabled, i.system, have) = (true, true, true);
            }
            if !have {
                items.push(Item {
                    id: new_id(&e.id, &items),
                    catalog_id: e.id.clone(),
                    config: Values::new(),
                    secret_fields: Vec::new(),
                    enabled: true,
                    installed_at: None,
                    system: true,
                });
            }
        }
        items
    }

    pub fn get(&self, catalog: &Catalog, id: &str) -> Option<Item> {
        self.installed(catalog).into_iter().find(|i| i.id == id)
    }

    pub fn add(&self, catalog_id: &str, config: Values, secrets: &Values) -> Res<Item> {
        let _lock = self.lock()?;
        let mut items = self.load()?;
        let id = new_id(catalog_id, &items);
        if !good_id(&id) {
            return Err(Refusal::Bad("bad connector id".into()));
        }
        for (k, v) in secrets {
            self.set_secret(&id, k, v)?;
        }
        let item = Item {
            id,
            catalog_id: catalog_id.into(),
            config,
            secret_fields: secrets.keys().cloned().collect(),
            enabled: true,
            installed_at: Some(auth::now() as u64),
            system: false,
        };
        items.push(item.clone());
        self.save(&items)?;
        Ok(item)
    }

    /// Whether there was one to remove.
    pub fn remove(&self, id: &str) -> Res<bool> {
        let _lock = self.lock()?;
        let mut items = self.load()?;
        let Some(at) = items.iter().position(|i| i.id == id) else {
            return Ok(false);
        };
        for k in items.remove(at).secret_fields {
            self.delete_secret(id, &k)?;
        }
        self.sign_out(id)?;
        self.delete_secret(id, SEALING_KEY)?;
        self.save(&items)?;
        Ok(true)
    }

    // -- what a sign-in gave ----------------------------------------------------------------------

    pub fn signed_in(&self, id: &str) -> bool {
        self.sealed_path(id, SIGN_IN).is_file()
    }

    /// None: not signed in, or it can't be opened (the key is gone).
    pub fn sign_in(&self, id: &str) -> Option<Vec<u8>> {
        self.unseal(id, SIGN_IN)
    }

    /// Kept only while the connector is installed: one removed during the sign-in keeps nothing.
    pub fn set_sign_in(&self, id: &str, plain: &[u8]) -> Res<()> {
        let _lock = self.lock()?;
        if !self.load()?.iter().any(|i| i.id == id) {
            return Err(Refusal::Bad(format!("connector '{id}' is not installed")));
        }
        self.seal(id, SIGN_IN, plain)
    }

    /// Forget the sign-in (nothing to do when there is none).
    pub fn sign_out(&self, id: &str) -> Res<()> {
        self.unlink(id, SIGN_IN)
    }

    // -- sealed files -----------------------------------------------------------------------------

    fn sealed_path(&self, id: &str, name: &str) -> PathBuf {
        self.home.join("connectors").join(id).join(name)
    }

    pub(super) fn seal(&self, id: &str, name: &str, plain: &[u8]) -> Res<()> {
        let known = self.secret(id, SEALING_KEY);
        let key = match known.as_deref().and_then(sealing_key) {
            Some(k) => k,
            None => {
                let k = hex::encode(rand::random::<[u8; 32]>());
                self.set_secret(id, SEALING_KEY, &k)?;
                sealing_key(&k).ok_or_else(|| Refusal::Failed("bad sealing key".into()))?
            }
        };
        let nonce: [u8; NONCE_LEN] = rand::random();
        let mut sealed = plain.to_vec();
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(format!("{id}/{name}")),
            &mut sealed,
        )
        .map_err(|_| Refusal::Failed("could not seal the secret".into()))?;
        self.work_dir(id)?;
        let p = self.sealed_path(id, name);
        auth::write_private(&p, &[&nonce, sealed.as_slice()].concat()).map_err(|e| failed(&p, &e))
    }

    pub(super) fn unseal(&self, id: &str, name: &str) -> Option<Vec<u8>> {
        let mut nonce = std::fs::read(self.sealed_path(id, name)).ok()?;
        let key = sealing_key(&self.secret(id, SEALING_KEY)?)?;
        let mut sealed = nonce.split_off(nonce.len().min(NONCE_LEN));
        let nonce = Nonce::try_assume_unique_for_key(&nonce).ok()?;
        let aad = Aad::from(format!("{id}/{name}"));
        Some(key.open_in_place(nonce, aad, &mut sealed).ok()?.to_vec())
    }

    fn unlink(&self, id: &str, name: &str) -> Res<()> {
        let p = self.sealed_path(id, name);
        match std::fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(failed(&p, &e)),
            _ => Ok(()),
        }
    }

    // -- secrets ----------------------------------------------------------------------------------

    pub fn secrets_for(&self, item: &Item) -> Values {
        item.secret_fields
            .iter()
            .filter_map(|k| Some((k.clone(), self.secret(&item.id, k)?)))
            .collect()
    }

    fn set_secret(&self, id: &str, field: &str, value: &str) -> Res<()> {
        if self.keychain && value.len() > KEYCHAIN_MAX {
            return self.seal(id, field, value.as_bytes());
        }
        if self.keychain {
            // security asks twice
            let args = [
                "add-generic-password",
                "-U",
                "-s",
                SERVICE,
                "-a",
                &format!("{id}/{field}"),
                "-l",
                &format!("Brahma connector {id}"),
                "-w",
            ];
            return match security(&args, &format!("{value}\n{value}\n")) {
                Some(_) => Ok(()),
                None => Err(Refusal::Failed(
                    "could not store the secret in the Keychain".into(),
                )),
            };
        }
        let mut all: Secrets = read_json(&self.secrets_path())?;
        all.entry(id.into())
            .or_default()
            .insert(field.into(), value.into());
        write_json(&self.secrets_path(), &all)
    }

    fn secret(&self, id: &str, field: &str) -> Option<String> {
        if self.keychain {
            let account = format!("{id}/{field}");
            let args = ["find-generic-password", "-s", SERVICE, "-a", &account, "-w"];
            return match security(&args, "") {
                Some(s) => Some(s.trim_end_matches('\n').to_string()),
                None if field == SEALING_KEY => None,
                None => String::from_utf8(self.unseal(id, field)?).ok(),
            };
        }
        let mut all: Secrets = read_json(&self.secrets_path()).ok()?;
        all.get_mut(id)?.remove(field)
    }

    fn delete_secret(&self, id: &str, field: &str) -> Res<()> {
        if self.keychain {
            let account = format!("{id}/{field}");
            security(
                &["delete-generic-password", "-s", SERVICE, "-a", &account],
                "",
            );
            return self.unlink(id, field);
        }
        let mut all: Secrets = read_json(&self.secrets_path())?;
        if let Some(mine) = all.get_mut(id) {
            mine.remove(field);
            if mine.is_empty() {
                all.remove(id);
            }
            write_json(&self.secrets_path(), &all)?;
        }
        Ok(())
    }
}

fn sealing_key(hex: &str) -> Option<LessSafeKey> {
    let raw = hex::decode(hex).ok()?;
    let key = UnboundKey::new(&CHACHA20_POLY1305, &raw).ok()?;
    Some(LessSafeKey::new(key))
}

fn failed(p: &Path, e: &dyn std::fmt::Display) -> Refusal {
    Refusal::Failed(format!("{}: {e}", p.display()))
}

/// A file's JSON, or an empty value when there is no file.
fn read_json<T: serde::de::DeserializeOwned + Default>(p: &Path) -> Res<T> {
    match std::fs::read(p) {
        Ok(raw) => serde_json::from_slice(&raw).map_err(|e| failed(p, &e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(failed(p, &e)),
    }
}

fn write_json(p: &Path, v: &impl Serialize) -> Res<()> {
    let raw = serde_json::to_vec_pretty(v).map_err(|e| failed(p, &e))?;
    auth::write_private(p, &raw).map_err(|e| failed(p, &e))
}

/// `a-z 0-9 -`, at most 64: the id names a folder and a Keychain account.
fn good_id(id: &str) -> bool {
    id.len() <= 64
        && id.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn new_id(catalog_id: &str, items: &[Item]) -> String {
    let taken = |id: &str| items.iter().any(|i| i.id == id);
    if !taken(catalog_id) {
        return catalog_id.into();
    }
    (2..)
        .map(|n| format!("{catalog_id}-{n}"))
        .find(|id| !taken(id))
        .unwrap_or_default()
}

/// Run `security` with `input`: what it printed, or None when it failed.
fn security(args: &[&str], input: &str) -> Option<String> {
    let mut child = Command::new(SECURITY)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    // dropped after the write, so `security` sees the end of its input
    let sent = child.stdin.take()?.write_all(input.as_bytes());
    let end = Instant::now() + SECURITY_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let mut out = String::new();
    child.stdout.take()?.read_to_string(&mut out).ok()?;
    (status.success() && (sent.is_ok() || input.is_empty())).then_some(out)
}
