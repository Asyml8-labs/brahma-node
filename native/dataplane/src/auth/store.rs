// SPDX-License-Identifier: AGPL-3.0-only
//! Accounts: who may use a node served to a team, how they sign in, and their sessions
//! (brahma/auth/store.py; the same file, so the Python CLI and this Router share it).
//!
//! One JSON file, BRAHMA_HOME/auth/accounts.json (mode 0600, in a 0700 directory):
//!
//! ```text
//! users       {uid: {id, name, email, role: "owner"|"member", created, last_seen}}
//! identities  {"google:<sub>": uid, "passkey:<credential id>": uid, ...}
//! passkeys    {credential id: {uid, public_key, sign_count, transports, aaguid, name, created, last_used}}
//! invites     {sha256(token): {role, created, expires, by, note, ref}}       (single use)
//! sessions    {sha256(token): {uid, created, seen, expires, method, ip, ua, ref}}
//! service_tokens {sha256(token): {id, name, scope: "chat", created, expires, by, last_used}}
//! ```
//!
//! Only hashes of invite, session and service tokens are kept, so the file alone does not let
//! anyone in. Rules every caller gets: an identity belongs to one account; a node always keeps an
//! owner; removing an account ends its sessions and forgets its sign-in methods.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const ROLES: &[&str] = &["owner", "member"];
pub const MAX_USERS: usize = 1000;
pub const MAX_SESSIONS_PER_USER: usize = 50;
pub const MAX_SERVICE_TOKENS: usize = 20;
pub const MAX_INVITES: usize = 200;
/// What a service token starts with, so it is easy to spot in a leak scan.
pub const SERVICE_PREFIX: &str = "bst_";
/// A session's last-seen time is written at most every 5 minutes.
pub const SEEN_WRITE_S: f64 = 300.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreError {
    pub msg: String,
    pub status: u16,
}

impl StoreError {
    fn new(msg: impl Into<String>, status: u16) -> Self {
        StoreError {
            msg: msg.into(),
            status,
        }
    }
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for StoreError {}

type R<T> = Result<T, StoreError>;

pub fn token_hash(token: &str) -> String {
    super::sha256_hex(token)
}

fn roles_msg() -> StoreError {
    StoreError::new(format!("role must be one of {}", ROLES.join(", ")), 400)
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct User {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub email: String,
    pub role: String,
    #[serde(default)]
    pub created: f64,
    #[serde(default)]
    pub last_seen: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Passkey {
    pub uid: String,
    pub public_key: String,
    #[serde(default)]
    pub sign_count: u64,
    #[serde(default)]
    pub transports: Vec<String>,
    #[serde(default)]
    pub aaguid: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub created: f64,
    #[serde(default)]
    pub last_used: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Invite {
    pub role: String,
    pub created: f64,
    pub expires: f64,
    #[serde(default)]
    pub by: String,
    #[serde(default)]
    pub note: String,
    #[serde(default, rename = "ref")]
    pub ref_: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub uid: String,
    pub created: f64,
    pub seen: f64,
    pub expires: f64,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub ip: String,
    #[serde(default)]
    pub ua: String,
    #[serde(default, rename = "ref")]
    pub ref_: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServiceToken {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub scope: String,
    pub created: f64,
    pub expires: f64,
    #[serde(default)]
    pub by: String,
    #[serde(default)]
    pub last_used: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A passkey to register: what the passkey method verified.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NewPasskey {
    pub id: String,
    pub public_key: String,
    pub sign_count: u64,
    pub transports: Vec<String>,
    pub aaguid: String,
    pub name: String,
}

/// A passkey as the account page lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct PasskeyInfo {
    pub id: String,
    pub name: String,
    pub created: f64,
    pub last_used: Option<f64>,
    pub aaguid: String,
}

/// A user as the team page lists it: the user and the methods it signs in with.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    pub user: User,
    pub methods: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Data {
    #[serde(default = "one")]
    version: u32,
    users: BTreeMap<String, User>,
    identities: BTreeMap<String, String>,
    passkeys: BTreeMap<String, Passkey>,
    invites: BTreeMap<String, Invite>,
    sessions: BTreeMap<String, Session>,
    service_tokens: BTreeMap<String, ServiceToken>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn one() -> u32 {
    1
}

struct State {
    d: Option<Data>,
    /// The file's bytes as last read or written.
    raw: Option<Vec<u8>>,
}

/// The node's account store, over accounts.json.
pub struct FileStore {
    pub path: PathBuf,
    st: Mutex<State>,
}

impl FileStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        FileStore {
            path: path.into(),
            st: Mutex::new(State { d: None, raw: None }),
        }
    }

    /// BRAHMA_HOME/auth/accounts.json.
    pub fn default_path() -> PathBuf {
        super::auth_dir().join("accounts.json")
    }

    /// Run `f` on the current data (read again when the file's bytes changed, so a change the
    /// CLI made while the node runs is seen); `f` returns whether it changed anything to save.
    fn with<T>(&self, f: impl FnOnce(&mut Data) -> R<(T, bool)>) -> R<T> {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        self.load(&mut st)?;
        let d = st.d.as_mut().expect("loaded");
        let (out, changed) = f(d)?;
        if changed {
            let raw = serde_json::to_vec_pretty(st.d.as_ref().expect("loaded")).map_err(|e| {
                StoreError::new(format!("the account store cannot be written: {e}"), 500)
            })?;
            super::write_private(&self.path, &raw).map_err(|e| {
                StoreError::new(
                    format!(
                        "the account store {} cannot be written: {e}",
                        self.path.display()
                    ),
                    500,
                )
            })?;
            st.raw = Some(raw);
        }
        Ok(out)
    }

    fn load(&self, st: &mut State) -> R<()> {
        let unreadable = || {
            StoreError::new(
                format!(
                    "the account store {} cannot be read; it was left as it is",
                    self.path.display()
                ),
                500,
            )
        };
        let raw = match std::fs::read(&self.path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if st.d.is_none() {
                    st.d = Some(Data {
                        version: 1,
                        ..Default::default()
                    });
                }
                return Ok(());
            }
            Err(_) => return Err(unreadable()),
        };
        if st.d.is_some() && st.raw.as_deref() == Some(&raw[..]) {
            return Ok(());
        }
        let v: Value = serde_json::from_slice(&raw).map_err(|_| unreadable())?;
        for k in [
            "users",
            "identities",
            "passkeys",
            "invites",
            "sessions",
            "service_tokens",
        ] {
            if !v.get(k).is_some_and(Value::is_object) {
                return Err(StoreError::new(
                    format!(
                        "the account store {} is damaged ({k}); it was left as it is",
                        self.path.display()
                    ),
                    500,
                ));
            }
        }
        let d: Data = serde_json::from_value(v).map_err(|e| {
            StoreError::new(
                format!(
                    "the account store {} is damaged ({e}); it was left as it is",
                    self.path.display()
                ),
                500,
            )
        })?;
        st.d = Some(d);
        st.raw = Some(raw);
        Ok(())
    }

    fn sweep(d: &mut Data, now: f64) {
        d.invites.retain(|_, v| v.expires >= now);
        d.sessions.retain(|_, v| v.expires >= now);
    }

    fn owners(d: &Data) -> Vec<String> {
        d.users
            .values()
            .filter(|u| u.role == "owner")
            .map(|u| u.id.clone())
            .collect()
    }

    // -- users ---------------------------------------------------------------------------------
    pub fn users(&self) -> R<Vec<Member>> {
        self.with(|d| {
            let mut out: Vec<Member> = d
                .users
                .values()
                .map(|u| {
                    let mut methods: Vec<String> = d
                        .identities
                        .iter()
                        .filter(|(_, v)| **v == u.id)
                        .map(|(k, _)| k.split(':').next().unwrap_or("").to_string())
                        .collect();
                    methods.sort();
                    methods.dedup();
                    Member {
                        user: u.clone(),
                        methods,
                    }
                })
                .collect();
            out.sort_by(|a, b| {
                (a.user.role != "owner")
                    .cmp(&(b.user.role != "owner"))
                    .then(a.user.created.total_cmp(&b.user.created))
            });
            Ok((out, false))
        })
    }

    pub fn user(&self, uid: &str) -> R<Option<User>> {
        self.with(|d| Ok((d.users.get(uid).cloned(), false)))
    }

    /// A new account. `uid` is used when it is 16 characters and free (an invite's passkey was
    /// made for it), else a new id.
    pub fn create_user(&self, role: &str, name: &str, email: &str, uid: Option<&str>) -> R<User> {
        if !ROLES.contains(&role) {
            return Err(roles_msg());
        }
        self.with(|d| {
            if d.users.len() >= MAX_USERS {
                return Err(StoreError::new(
                    "this node has as many accounts as it allows",
                    409,
                ));
            }
            let id = match uid {
                Some(u) if u.len() == 16 && !d.users.contains_key(u) => u.to_string(),
                _ => super::token_hex(8),
            };
            let u = User {
                id: id.clone(),
                name: cut(name.trim(), 120),
                email: cut(email.trim(), 254),
                role: role.into(),
                created: super::now(),
                last_seen: None,
                extra: Map::new(),
            };
            d.users.insert(id, u.clone());
            Ok((u, true))
        })
    }

    pub fn set_role(&self, uid: &str, role: &str) -> R<User> {
        if !ROLES.contains(&role) {
            return Err(roles_msg());
        }
        self.with(|d| {
            let lone = Self::owners(d) == [uid];
            let u = d
                .users
                .get_mut(uid)
                .ok_or_else(|| StoreError::new("no such account", 404))?;
            if u.role == "owner" && role != "owner" && lone {
                return Err(StoreError::new(
                    "a node needs an owner: make someone else an owner first",
                    409,
                ));
            }
            u.role = role.into();
            Ok((u.clone(), true))
        })
    }

    pub fn rename(&self, uid: &str, name: &str) -> R<User> {
        self.with(|d| {
            let u = d
                .users
                .get_mut(uid)
                .ok_or_else(|| StoreError::new("no such account", 404))?;
            u.name = cut(name.trim(), 120);
            Ok((u.clone(), true))
        })
    }

    pub fn remove_user(&self, uid: &str) -> R<()> {
        self.with(|d| {
            let u = d
                .users
                .get(uid)
                .ok_or_else(|| StoreError::new("no such account", 404))?;
            if u.role == "owner" && Self::owners(d) == [uid] {
                return Err(StoreError::new(
                    "a node needs an owner: make someone else an owner first",
                    409,
                ));
            }
            d.users.remove(uid);
            d.identities.retain(|_, v| v != uid);
            d.passkeys.retain(|_, v| v.uid != uid);
            d.sessions.retain(|_, v| v.uid != uid);
            Ok(((), true))
        })
    }

    // -- identities ----------------------------------------------------------------------------
    pub fn user_for_identity(&self, key: &str) -> R<Option<User>> {
        self.with(|d| {
            Ok((
                d.identities
                    .get(key)
                    .and_then(|uid| d.users.get(uid))
                    .cloned(),
                false,
            ))
        })
    }

    fn link_in(d: &mut Data, key: &str, uid: &str) -> R<()> {
        if !key.contains(':') || key.len() > 600 {
            return Err(StoreError::new("bad identity", 400));
        }
        if !d.users.contains_key(uid) {
            return Err(StoreError::new("no such account", 404));
        }
        if d.identities.get(key).is_some_and(|o| o != uid) {
            return Err(StoreError::new(
                "that sign-in already belongs to another account on this node",
                409,
            ));
        }
        d.identities.insert(key.into(), uid.into());
        Ok(())
    }

    pub fn link(&self, key: &str, uid: &str) -> R<()> {
        self.with(|d| Self::link_in(d, key, uid).map(|_| ((), true)))
    }

    pub fn unlink(&self, uid: &str, key: &str) -> R<()> {
        self.with(|d| {
            if d.identities.get(key).map(String::as_str) != Some(uid) {
                return Err(StoreError::new(
                    "no such sign-in method on this account",
                    404,
                ));
            }
            if d.identities.values().filter(|v| *v == uid).count() <= 1 {
                return Err(StoreError::new(
                    "this is the account's only way to sign in; add another one first",
                    409,
                ));
            }
            d.identities.remove(key);
            if let Some(cid) = key.strip_prefix("passkey:") {
                d.passkeys.remove(cid);
            }
            Ok(((), true))
        })
    }

    pub fn identities_of(&self, uid: &str) -> R<Vec<String>> {
        self.with(|d| {
            Ok((
                d.identities
                    .iter()
                    .filter(|(_, v)| *v == uid)
                    .map(|(k, _)| k.clone())
                    .collect(),
                false,
            ))
        })
    }

    // -- passkeys ------------------------------------------------------------------------------
    pub fn add_passkey(&self, uid: &str, cred: &NewPasskey) -> R<()> {
        self.with(|d| {
            if d.passkeys.contains_key(&cred.id) {
                return Err(StoreError::new("that passkey is already registered", 409));
            }
            Self::link_in(d, &format!("passkey:{}", cred.id), uid)?;
            let name = if cred.name.is_empty() {
                "Passkey".to_string()
            } else {
                cut(&cred.name, 60)
            };
            d.passkeys.insert(
                cred.id.clone(),
                Passkey {
                    uid: uid.into(),
                    public_key: cred.public_key.clone(),
                    sign_count: cred.sign_count,
                    transports: cred.transports.iter().take(8).cloned().collect(),
                    aaguid: cred.aaguid.clone(),
                    name,
                    created: super::now(),
                    last_used: None,
                    extra: Map::new(),
                },
            );
            Ok(((), true))
        })
    }

    pub fn passkey(&self, cred_id: &str) -> R<Option<Passkey>> {
        self.with(|d| Ok((d.passkeys.get(cred_id).cloned(), false)))
    }

    pub fn touch_passkey(&self, cred_id: &str, sign_count: u64) -> R<()> {
        self.with(|d| match d.passkeys.get_mut(cred_id) {
            Some(p) => {
                p.sign_count = sign_count;
                p.last_used = Some(super::now());
                Ok(((), true))
            }
            None => Ok(((), false)),
        })
    }

    pub fn passkeys_of(&self, uid: &str) -> R<Vec<PasskeyInfo>> {
        self.with(|d| {
            let out = d
                .passkeys
                .iter()
                .filter(|(_, v)| v.uid == uid)
                .map(|(k, v)| PasskeyInfo {
                    id: k.clone(),
                    name: v.name.clone(),
                    created: v.created,
                    last_used: v.last_used,
                    aaguid: v.aaguid.clone(),
                })
                .collect();
            Ok((out, false))
        })
    }

    // -- invites -------------------------------------------------------------------------------
    pub fn create_invite(&self, role: &str, by: &str, days: f64, note: &str) -> R<String> {
        if !ROLES.contains(&role) {
            return Err(roles_msg());
        }
        if !(days > 0.0 && days <= 30.0) {
            return Err(StoreError::new(
                "an invite lasts between a few minutes and 30 days",
                400,
            ));
        }
        let token = super::token_urlsafe(24);
        let now = super::now();
        self.with(|d| {
            Self::sweep(d, now);
            if d.invites.len() >= MAX_INVITES {
                return Err(StoreError::new(
                    "too many open invites; revoke some first",
                    409,
                ));
            }
            d.invites.insert(
                token_hash(&token),
                Invite {
                    role: role.into(),
                    created: now,
                    expires: now + days * 86400.0,
                    by: by.into(),
                    note: cut(note, 120),
                    ref_: super::token_hex(4),
                    extra: Map::new(),
                },
            );
            Ok(((), true))
        })?;
        Ok(token)
    }

    pub fn invite(&self, token: &str) -> R<Option<Invite>> {
        if !(16..=64).contains(&token.len()) {
            return Ok(None);
        }
        self.with(|d| {
            Ok((
                d.invites
                    .get(&token_hash(token))
                    .filter(|i| i.expires > super::now())
                    .cloned(),
                false,
            ))
        })
    }

    /// Take the invite (single use) and return it, or None if it is gone or expired.
    pub fn use_invite(&self, token: &str) -> R<Option<Invite>> {
        self.with(|d| match d.invites.remove(&token_hash(token)) {
            None => Ok((None, false)),
            Some(inv) => Ok(((inv.expires > super::now()).then_some(inv), true)),
        })
    }

    pub fn invites(&self) -> R<Vec<Invite>> {
        self.with(|d| {
            let now = super::now();
            let mut out: Vec<Invite> = d
                .invites
                .values()
                .filter(|v| v.expires > now)
                .cloned()
                .collect();
            out.sort_by(|a, b| a.created.total_cmp(&b.created));
            Ok((out, false))
        })
    }

    pub fn revoke_invite(&self, r: &str) -> R<()> {
        self.with(|d| {
            let k = d
                .invites
                .iter()
                .find(|(_, v)| v.ref_ == r)
                .map(|(k, _)| k.clone());
            match k {
                Some(k) => {
                    d.invites.remove(&k);
                    Ok(((), true))
                }
                None => Err(StoreError::new("no such invite", 404)),
            }
        })
    }

    // -- sessions ------------------------------------------------------------------------------
    pub fn create_session(
        &self,
        uid: &str,
        method: &str,
        ip: &str,
        ua: &str,
        days: f64,
    ) -> R<String> {
        let token = super::token_urlsafe(32);
        let now = super::now();
        self.with(|d| {
            if !d.users.contains_key(uid) {
                return Err(StoreError::new("no such account", 404));
            }
            Self::sweep(d, now);
            let mut mine: Vec<(f64, String)> = d
                .sessions
                .iter()
                .filter(|(_, v)| v.uid == uid)
                .map(|(k, v)| (v.created, k.clone()))
                .collect();
            mine.sort_by(|a, b| a.0.total_cmp(&b.0));
            let drop = (mine.len() + 1).saturating_sub(MAX_SESSIONS_PER_USER);
            for (_, k) in mine.into_iter().take(drop) {
                d.sessions.remove(&k);
            }
            d.sessions.insert(
                token_hash(&token),
                Session {
                    uid: uid.into(),
                    created: now,
                    seen: now,
                    expires: now + days * 86400.0,
                    method: method.into(),
                    ip: cut(ip, 64),
                    ua: cut(ua, 160),
                    ref_: super::token_hex(4),
                    extra: Map::new(),
                },
            );
            if let Some(u) = d.users.get_mut(uid) {
                u.last_seen = Some(now);
            }
            Ok(((), true))
        })?;
        Ok(token)
    }

    /// (session, user) for a live session token, or None. Ends sessions idle too long.
    pub fn session(&self, token: &str, idle_days: f64) -> R<Option<(Session, User)>> {
        self.session_at(token, idle_days, super::now())
    }

    pub fn session_at(&self, token: &str, idle_days: f64, now: f64) -> R<Option<(Session, User)>> {
        if !(20..=100).contains(&token.len()) {
            return Ok(None);
        }
        let h = token_hash(token);
        self.with(|d| {
            let Some(s) = d.sessions.get(&h).cloned() else {
                return Ok((None, false));
            };
            let Some(u) = d
                .users
                .get(&s.uid)
                .cloned()
                .filter(|_| s.expires >= now && now - s.seen <= idle_days * 86400.0)
            else {
                d.sessions.remove(&h);
                return Ok((None, true));
            };
            if now - s.seen > SEEN_WRITE_S {
                let s = d.sessions.get_mut(&h).expect("present");
                s.seen = now;
                let s = s.clone();
                let u = d.users.get_mut(&s.uid).expect("present");
                u.last_seen = Some(now);
                return Ok((Some((s, u.clone())), true));
            }
            Ok((Some((s, u)), false))
        })
    }

    pub fn end_session(&self, token: &str) -> R<()> {
        self.with(|d| Ok(((), d.sessions.remove(&token_hash(token)).is_some())))
    }

    pub fn end_sessions(&self, uid: &str, keep: Option<&str>) -> R<usize> {
        let keep_h = keep.map(token_hash);
        self.with(|d| {
            let before = d.sessions.len();
            d.sessions
                .retain(|k, v| v.uid != uid || Some(k) == keep_h.as_ref());
            let gone = before - d.sessions.len();
            Ok((gone, gone > 0))
        })
    }

    pub fn end_session_ref(&self, uid: &str, r: &str) -> R<()> {
        self.with(|d| {
            let k = d
                .sessions
                .iter()
                .find(|(_, v)| v.uid == uid && v.ref_ == r)
                .map(|(k, _)| k.clone());
            match k {
                Some(k) => {
                    d.sessions.remove(&k);
                    Ok(((), true))
                }
                None => Err(StoreError::new("no such session", 404)),
            }
        })
    }

    /// An account's live sessions, most recently seen first.
    pub fn sessions_of(&self, uid: &str) -> R<Vec<Session>> {
        self.with(|d| {
            let now = super::now();
            let mut out: Vec<Session> = d
                .sessions
                .values()
                .filter(|v| v.uid == uid && v.expires > now)
                .cloned()
                .collect();
            out.sort_by(|a, b| b.seen.total_cmp(&a.seen));
            Ok((out, false))
        })
    }

    // -- service tokens ------------------------------------------------------------------------
    /// A new token for a server that calls POST /api/chat. Returns (token, its record); the token
    /// is shown once and only its hash is kept.
    pub fn create_service_token(
        &self,
        name: &str,
        by: &str,
        days: f64,
    ) -> R<(String, ServiceToken)> {
        let name = cut(&name.split_whitespace().collect::<Vec<_>>().join(" "), 60);
        if name.is_empty() {
            return Err(StoreError::new(
                "a service token needs a name (what uses it)",
                400,
            ));
        }
        if !(days > 0.0 && days <= 3650.0) {
            return Err(StoreError::new(
                "a service token lasts up to ten years (--days 1 to 3650)",
                400,
            ));
        }
        let token = format!("{SERVICE_PREFIX}{}", super::token_urlsafe(32));
        let now = super::now();
        let rec = ServiceToken {
            id: super::token_hex(8),
            name: name.clone(),
            scope: "chat".into(),
            created: now,
            expires: now + days * 86400.0,
            by: by.into(),
            last_used: None,
            extra: Map::new(),
        };
        self.with(|d| {
            d.service_tokens.retain(|_, v| v.expires >= now);
            if d.service_tokens.len() >= MAX_SERVICE_TOKENS {
                return Err(StoreError::new("too many service tokens; revoke some first", 409));
            }
            if d.service_tokens.values().any(|v| v.name == name) {
                return Err(StoreError::new(
                    format!("a service token named '{name}' exists; revoke it first or pick another name"),
                    409,
                ));
            }
            d.service_tokens.insert(token_hash(&token), rec.clone());
            Ok(((), true))
        })?;
        Ok((token, rec))
    }

    /// The record of a live service token, or None.
    pub fn service_token(&self, token: &str) -> R<Option<ServiceToken>> {
        if !token.starts_with(SERVICE_PREFIX) || !(40..=80).contains(&token.len()) {
            return Ok(None);
        }
        let now = super::now();
        self.with(|d| {
            let Some(rec) = d
                .service_tokens
                .get_mut(&token_hash(token))
                .filter(|r| r.expires >= now)
            else {
                return Ok((None, false));
            };
            let stale = rec.last_used.map_or(true, |t| now - t > SEEN_WRITE_S);
            if stale {
                rec.last_used = Some(now);
            }
            Ok((Some(rec.clone()), stale))
        })
    }

    pub fn service_tokens(&self) -> R<Vec<ServiceToken>> {
        self.with(|d| {
            let mut out: Vec<ServiceToken> = d.service_tokens.values().cloned().collect();
            out.sort_by(|a, b| a.created.total_cmp(&b.created));
            Ok((out, false))
        })
    }

    /// Revoke by id or by name; the next request with it is refused.
    pub fn revoke_service_token(&self, r: &str) -> R<()> {
        self.with(|d| {
            let k = d
                .service_tokens
                .iter()
                .find(|(_, v)| !r.is_empty() && (v.id == r || v.name == r))
                .map(|(k, _)| k.clone());
            match k {
                Some(k) => {
                    d.service_tokens.remove(&k);
                    Ok(((), true))
                }
                None => Err(StoreError::new("no such service token", 404)),
            }
        })
    }

    pub fn file(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, FileStore) {
        let dir = tempfile::tempdir().unwrap();
        let s = FileStore::new(dir.path().join("auth").join("accounts.json"));
        (dir, s)
    }

    // tests/test_auth.py::test_store_rules
    #[test]
    fn store_rules() {
        let (_d, s) = store();
        let owner = s.create_user("owner", "Ada", "", None).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&s.path).unwrap().permissions().mode() & 0o777,
                0o600
            );
            let dir = s.path.parent().unwrap();
            assert_eq!(
                std::fs::metadata(dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        assert_eq!(s.set_role(&owner.id, "member").unwrap_err().status, 409); // a node keeps an owner
        assert_eq!(s.remove_user(&owner.id).unwrap_err().status, 409);
        let m = s.create_user("member", "Bo", "", None).unwrap();
        s.link("google:1", &m.id).unwrap();
        assert_eq!(s.link("google:1", &owner.id).unwrap_err().status, 409); // one account per identity
        assert_eq!(s.user_for_identity("google:1").unwrap().unwrap().id, m.id);
        assert_eq!(s.unlink(&m.id, "google:1").unwrap_err().status, 409); // its only way in
        s.link("microsoft:t:o", &m.id).unwrap();
        s.unlink(&m.id, "google:1").unwrap();
        assert!(s.create_user("admin", "", "", None).is_err());

        let tok = s
            .create_session(&m.id, "google", "1.2.3.4", "ua", 14.0)
            .unwrap();
        let (sess, u) = s.session(&tok, 7.0).unwrap().unwrap();
        assert_eq!(
            (u.id.as_str(), sess.method.as_str()),
            (m.id.as_str(), "google")
        );
        let raw = std::fs::read_to_string(&s.path).unwrap();
        assert!(!raw.contains(&tok)); // only the hash is kept
        s.remove_user(&m.id).unwrap();
        assert!(s.session(&tok, 7.0).unwrap().is_none()); // removing an account ends its sessions
        assert!(s.user_for_identity("microsoft:t:o").unwrap().is_none());

        let inv = s.create_invite("member", &owner.id, 7.0, "for Cy").unwrap();
        assert!(!std::fs::read_to_string(&s.path).unwrap().contains(&inv));
        assert_eq!(s.invite(&inv).unwrap().unwrap().note, "for Cy");
        assert!(s.use_invite(&inv).unwrap().is_some());
        assert!(s.use_invite(&inv).unwrap().is_none()); // single use
        assert!(s.create_invite("member", &owner.id, 31.0, "").is_err());
        assert!(s.create_invite("member", &owner.id, 0.0, "").is_err());
    }

    // tests/test_auth.py::test_idle_sessions_end
    #[test]
    fn idle_sessions_end() {
        let (_d, s) = store();
        let u = s.create_user("owner", "", "", None).unwrap();
        let tok = s.create_session(&u.id, "passkey", "", "", 14.0).unwrap();
        let now = crate::auth::now();
        assert!(s
            .session_at(&tok, 7.0, now + 6.0 * 86400.0)
            .unwrap()
            .is_some());
        // seen was moved to now+6d, so another 6 days is still fine, 8 more is not
        assert!(s
            .session_at(&tok, 7.0, now + 12.0 * 86400.0)
            .unwrap()
            .is_some());
        assert!(s
            .session_at(&tok, 7.0, now + 20.0 * 86400.0)
            .unwrap()
            .is_none());
        assert!(s.session_at(&tok, 7.0, now).unwrap().is_none()); // it was ended
    }

    // tests/test_auth.py::test_the_store_sees_a_change_that_left_the_mtime_as_it_was
    #[test]
    fn a_change_made_by_another_process_is_seen() {
        let (_d, s) = store();
        let u = s.create_user("owner", "Ada", "", None).unwrap();
        assert_eq!(s.user(&u.id).unwrap().unwrap().name, "Ada");
        let other = FileStore::new(s.path.clone());
        other.rename(&u.id, "Ada L").unwrap();
        assert_eq!(s.user(&u.id).unwrap().unwrap().name, "Ada L");
    }

    #[test]
    fn a_damaged_store_is_left_as_it_is() {
        let (_d, s) = store();
        crate::auth::write_private(&s.path, b"{\"users\": []}").unwrap();
        assert_eq!(s.users().unwrap_err().status, 500);
        assert_eq!(std::fs::read(&s.path).unwrap(), b"{\"users\": []}");
    }

    #[test]
    fn the_python_store_file_reads_and_round_trips() {
        let (_d, s) = store();
        let py = r#"{"version": 1, "users": {"aaaaaaaaaaaaaaaa": {"id": "aaaaaaaaaaaaaaaa", "name": "Ada", "email": "",
            "role": "owner", "created": 1765000000.5, "last_seen": null}}, "identities": {"google:1": "aaaaaaaaaaaaaaaa"},
            "passkeys": {}, "invites": {}, "sessions": {}, "service_tokens": {}, "later_field": {"kept": true}}"#;
        crate::auth::write_private(&s.path, py.as_bytes()).unwrap();
        assert_eq!(s.users().unwrap()[0].methods, vec!["google"]);
        s.rename("aaaaaaaaaaaaaaaa", "Ada L").unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(&s.path).unwrap()).unwrap();
        assert_eq!(v["later_field"]["kept"], true);
        assert_eq!(v["users"]["aaaaaaaaaaaaaaaa"]["last_seen"], Value::Null);
    }

    // tests/test_auth.py::test_service_token_store_rules
    #[test]
    fn service_token_store_rules() {
        let (_d, s) = store();
        let (tok, rec) = s
            .create_service_token("  help   bot ", "local", 365.0)
            .unwrap();
        assert!(tok.starts_with(SERVICE_PREFIX) && rec.name == "help bot" && rec.scope == "chat");
        assert!(!std::fs::read_to_string(&s.path).unwrap().contains(&tok));
        assert_eq!(s.service_token(&tok).unwrap().unwrap().id, rec.id);
        assert!(s
            .service_token(&tok.replace("bst_", "xxx_"))
            .unwrap()
            .is_none());
        assert!(s.service_token("bst_short").unwrap().is_none());
        assert_eq!(
            s.create_service_token("help bot", "local", 1.0)
                .unwrap_err()
                .status,
            409
        );
        assert!(s.create_service_token("", "local", 1.0).is_err());
        assert!(s.create_service_token("x", "local", 3651.0).is_err());
        s.revoke_service_token("help bot").unwrap();
        assert!(s.service_token(&tok).unwrap().is_none());
        assert_eq!(s.revoke_service_token(&rec.id).unwrap_err().status, 404);
    }
}
