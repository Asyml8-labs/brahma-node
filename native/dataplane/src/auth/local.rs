// SPDX-License-Identifier: AGPL-3.0-only
//! The 127.0.0.1 dashboard's launch key: proof that a request comes from the machine's owner
//! and not from any other process or user that can reach the port (brahma/auth/local.py).
//!
//! Each launch makes a random secret and writes it to BRAHMA_HOME/run/dashboard-<port>.json
//! (0600, in a 0700 directory), and every request needs one of:
//!
//!   - the header X-Brahma-Local: <secret>  (the owner's CLI: brahma status, brahma open), or
//!   - the cookie brahma_local_<port>        (a browser), whose value is derived from the secret.
//!
//! A browser gets the cookie from a one-time URL, /auth/local?code=..., that `brahma open`
//! opens. The code is an HMAC of the secret over an expiry and a nonce: it is good once, for two
//! minutes (fifteen for the one `brahma run` prints).

use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const HEADER: &str = "X-Brahma-Local";
pub const CODE_TTL_S: f64 = 120.0;
pub const RUN_CODE_TTL_S: f64 = 900.0;
pub const MAX_CODE_TTL_S: f64 = 900.0;
pub const ENV_SECRET: &str = "BRAHMA_LOCAL_SECRET";

pub fn run_dir(home: &Path) -> PathBuf {
    home.join("run")
}

pub fn path(port: u16, home: &Path) -> PathBuf {
    run_dir(home).join(format!("dashboard-{port}.json"))
}

pub fn cookie_name(port: u16) -> String {
    format!("brahma_local_{port}")
}

fn derive(secret: &str, purpose: &str) -> String {
    let mut m = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("any key length");
    m.update(purpose.as_bytes());
    hex::encode(m.finalize().into_bytes())
}

/// The running dashboard's launch record {port, pid, secret}, or None (not running here, or a
/// file another user could have written).
pub fn read(port: u16, home: &Path) -> Option<Value> {
    let p = path(port, home);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let st = std::fs::metadata(&p).ok()?;
        // SAFETY: getuid has no preconditions and cannot fail.
        let uid = unsafe { libc::getuid() };
        if st.uid() != uid || st.mode() & 0o077 != 0 {
            return None;
        }
    }
    let d: Value = serde_json::from_slice(&std::fs::read(&p).ok()?).ok()?;
    d.get("secret")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    Some(d)
}

/// The desktop app's check that it reached this launch's dashboard: HMAC-SHA256 of
/// 'challenge|<nonce>' with the launch secret, for a nonce of 32 to 128 lowercase hex characters.
pub fn answer(secret: &str, nonce: &str) -> Option<String> {
    let ok = (32..=128).contains(&nonce.len())
        && nonce
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
    ok.then(|| derive(secret, &format!("challenge|{nonce}")))
}

/// What a browser without the launch cookie gets instead of a page.
pub const LOCKED_PAGE: &str = r#"<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Brahma: open it from this machine</title>
<style>body{margin:0;font:15px/1.5 -apple-system,system-ui,sans-serif;background:#f7f7f5;color:#1d1d1b;display:flex;
justify-content:center}main{max-width:560px;padding:48px 16px}code{font:13px ui-monospace,Menlo,monospace;
background:#ecebe6;border-radius:6px;padding:2px 6px}h1{font-size:22px;margin:0 0 8px}p{margin:0 0 12px}
@media (prefers-color-scheme:dark){body{background:#141413;color:#ecebe6}code{background:#2a2a27}}</style></head>
<body><main><h1>Open Brahma with its launch link</h1>
<p>This dashboard answers only browsers that opened it with the link its node made when it started,
so other programs and other people on this computer cannot use it.</p>
<p>In a terminal on this machine, run <code>brahma open</code>. It opens this page with a one-time link.
(<code>brahma open --print</code> prints the link instead, for another browser.)</p>
<p>A link that was already used, or has expired, does not work: run <code>brahma open</code> again.</p>
</main></body></html>"#;

/// A one-time code for /auth/local: '<expiry, unix ms>.<nonce>.<mac>'.
pub fn mint_code(secret: &str, ttl_s: f64, now: f64) -> String {
    let exp = ((now + ttl_s.min(MAX_CODE_TTL_S)) * 1000.0) as i64;
    let nonce = super::token_hex(8);
    let mac = derive(secret, &format!("open|{exp}|{nonce}"));
    format!("{exp}.{nonce}.{}", &mac[..32])
}

/// One dashboard launch's key.
pub struct LocalKey {
    pub port: u16,
    pub home: PathBuf,
    pub secret: String,
    pub cookie: String,
    pub cookie_value: String,
    /// nonce -> code expiry, for codes already redeemed.
    used: Mutex<HashMap<String, f64>>,
}

impl LocalKey {
    pub fn new(port: u16, home: &Path, secret: Option<String>) -> Self {
        let secret = secret.unwrap_or_else(|| super::token_urlsafe(32));
        LocalKey {
            port,
            home: home.to_path_buf(),
            cookie: cookie_name(port),
            cookie_value: derive(&secret, "browser"),
            secret,
            used: Mutex::new(HashMap::new()),
        }
    }

    /// A new key, or the one the previous process handed over across a self-restart.
    pub fn for_launch(port: u16, home: &Path) -> Self {
        let inherited = std::env::var(ENV_SECRET).ok().filter(|s| s.len() >= 32);
        std::env::remove_var(ENV_SECRET);
        Self::new(port, home, inherited)
    }

    pub fn publish(&self) -> std::io::Result<PathBuf> {
        let p = path(self.port, &self.home);
        let doc = json!({"port": self.port, "pid": std::process::id(), "secret": self.secret});
        super::write_private(&p, doc.to_string().as_bytes())?;
        Ok(p)
    }

    pub fn withdraw(&self) {
        if let Some(d) = read(self.port, &self.home) {
            if super::same(d["secret"].as_str().unwrap_or(""), &self.secret) {
                let _ = std::fs::remove_file(path(self.port, &self.home));
            }
        }
    }

    /// The header, or the browser cookie.
    pub fn allows(&self, headers: &http::HeaderMap) -> bool {
        if let Some(given) = headers
            .get(HEADER)
            .and_then(|v| v.to_str().ok())
            .filter(|g| !g.is_empty())
        {
            return super::same(given, &self.secret);
        }
        headers
            .get_all(http::header::COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(';'))
            .filter_map(|p| p.trim().split_once('='))
            .any(|(k, v)| k == self.cookie && super::same(v, &self.cookie_value))
    }

    /// True once for an unexpired code minted from this secret.
    pub fn redeem(&self, code: &str, now: f64) -> bool {
        let parts: Vec<&str> = code.split('.').collect();
        let [ts, nonce, mac] = parts[..] else {
            return false;
        };
        let Ok(exp_ms) = ts.parse::<i64>() else {
            return false;
        };
        let exp = exp_ms as f64 / 1000.0;
        if nonce.len() != 16 || !(0.0..=MAX_CODE_TTL_S + 5.0).contains(&(exp - now)) {
            return false;
        }
        if !super::same(
            mac,
            &derive(&self.secret, &format!("open|{ts}|{nonce}"))[..32],
        ) {
            return false;
        }
        let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        used.retain(|_, e| *e >= now);
        if used.contains_key(nonce) {
            return false;
        }
        used.insert(nonce.into(), exp);
        true
    }

    /// No Max-Age: a session cookie (useless after a restart anyway).
    pub fn set_cookie(&self) -> String {
        format!(
            "{}={}; Path=/; HttpOnly; SameSite=Strict",
            self.cookie, self.cookie_value
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_code_works_once_and_expires() {
        let dir = tempfile::tempdir().unwrap();
        let k = LocalKey::new(8080, dir.path(), None);
        let now = crate::auth::now();
        let code = mint_code(&k.secret, CODE_TTL_S, now);
        assert!(k.redeem(&code, now));
        assert!(!k.redeem(&code, now)); // replayed
        let late = mint_code(&k.secret, CODE_TTL_S, now);
        assert!(!k.redeem(&late, now + 200.0)); // expired
        let other = LocalKey::new(8080, dir.path(), None);
        assert!(!other.redeem(&mint_code(&k.secret, CODE_TTL_S, now), now)); // another secret
        let tampered = mint_code(&k.secret, CODE_TTL_S, now).replace('.', ".0");
        assert!(!k.redeem(&tampered, now));
        // a code minted for longer than the cap is not good past the cap
        let long = mint_code(&k.secret, 99_999.0, now);
        assert!(k.redeem(&long, now));
    }

    #[test]
    fn the_header_or_the_derived_cookie_lets_a_request_in() {
        let dir = tempfile::tempdir().unwrap();
        let k = LocalKey::new(9000, dir.path(), None);
        let mut h = http::HeaderMap::new();
        assert!(!k.allows(&h));
        h.insert(HEADER, k.secret.parse().unwrap());
        assert!(k.allows(&h));
        let mut h = http::HeaderMap::new();
        h.insert(
            http::header::COOKIE,
            format!("a=1; {}={}", k.cookie, k.cookie_value)
                .parse()
                .unwrap(),
        );
        assert!(k.allows(&h));
        let mut h = http::HeaderMap::new();
        h.insert(
            http::header::COOKIE,
            format!("{}={}", k.cookie, k.secret).parse().unwrap(),
        );
        assert!(!k.allows(&h)); // the secret itself is not the cookie
        assert!(k.set_cookie().contains("SameSite=Strict") && !k.set_cookie().contains(&k.secret));
    }

    #[test]
    fn challenges_are_answered_with_the_secret_only_for_hex_nonces() {
        let n = "ab".repeat(32);
        let a = answer("s3cret", &n).unwrap();
        // brahma/auth/local.py's answer for the same secret and nonce
        assert_eq!(
            a,
            "7e3c34357fce0577e9226a1781a480b39a48e0cd15a9e423f13ea6dda11dd8b1"
        );
        assert_ne!(a, answer("other", &n).unwrap());
        for bad in [
            "ab".repeat(15),
            "AB".repeat(32),
            "zz".repeat(32),
            "a".repeat(129),
        ] {
            assert!(answer("s3cret", &bad).is_none(), "{bad}");
        }
        assert!(answer("s3cret", &"0".repeat(32)).is_some());
    }

    #[test]
    fn the_launch_record_is_private_and_withdrawn() {
        let dir = tempfile::tempdir().unwrap();
        let k = LocalKey::new(9001, dir.path(), None);
        let p = k.publish().unwrap();
        assert_eq!(read(9001, dir.path()).unwrap()["secret"], k.secret.as_str());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert!(read(9001, dir.path()).is_none()); // another user could have written it
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        LocalKey::new(9001, dir.path(), None).withdraw(); // not its key: left alone
        assert!(p.exists());
        k.withdraw();
        assert!(!p.exists());
    }
}
