// SPDX-License-Identifier: AGPL-3.0-only
//! Settings for serving a node to a team: BRAHMA_HOME/auth/config.json (mode 0600; it holds
//! OAuth client secrets). `brahma remote ...` writes it; the node reads it when it starts.
//!
//! ```text
//! {
//!   "public_url": "https://brahma.example.com",   what people type; passkeys are bound to its host
//!   "listen": "0.0.0.0:8443",                     the HTTPS listener
//!   "tls_cert": "...", "tls_key": "...", "behind_proxy": false,
//!   "session_days": 14, "idle_days": 7,
//!   "google": {"client_id", "client_secret", "domains": [...]},
//!   "microsoft": {"client_id", "client_secret", "tenant", "tenants": [...]},
//!   "saml": {...}, "vc": {...}                    enterprise methods
//! }
//! ```

use serde_json::{Map, Value};
use std::path::PathBuf;

/// http is accepted only for these host suffixes (a browser's secure context).
pub const DEV_HOST_SUFFIXES: &[&str] = &[".localhost"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

pub fn path() -> PathBuf {
    super::auth_dir().join("config.json")
}

/// The settings, or an empty object when there are none.
pub fn load() -> Result<Config, ConfigError> {
    load_from(&path())
}

/// The settings in `p` (a node's BRAHMA_HOME/auth/config.json), or an empty object when there
/// are none.
pub fn load_from(p: &std::path::Path) -> Result<Config, ConfigError> {
    match std::fs::read(p) {
        Ok(raw) => match serde_json::from_slice::<Value>(&raw) {
            Ok(Value::Object(m)) => Ok(Config(m)),
            Ok(_) => Ok(Config::default()),
            Err(e) => Err(ConfigError(format!("{} cannot be read: {e}", p.display()))),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
        Err(e) => Err(ConfigError(format!("{} cannot be read: {e}", p.display()))),
    }
}

/// The settings object, read with the same defaults the Python uses.
#[derive(Debug, Clone, Default)]
pub struct Config(pub Map<String, Value>);

impl Config {
    pub fn from_value(v: Value) -> Self {
        match v {
            Value::Object(m) => Config(m),
            _ => Config::default(),
        }
    }

    pub fn str(&self, key: &str) -> &str {
        self.0.get(key).and_then(Value::as_str).unwrap_or("")
    }

    pub fn num(&self, key: &str, default: f64) -> f64 {
        self.0.get(key).and_then(Value::as_f64).unwrap_or(default)
    }

    /// A method's section ("google", "saml", ...), or an empty object.
    pub fn section(&self, key: &str) -> Map<String, Value> {
        match self.0.get(key) {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        }
    }

    pub fn public_url(&self) -> &str {
        self.str("public_url")
    }

    /// https: cookies carry Secure and the __Host- prefix.
    pub fn secure(&self) -> bool {
        self.public_url().starts_with("https://")
    }

    pub fn enabled(&self) -> bool {
        !self.public_url().is_empty() && !self.str("listen").is_empty()
    }
}

/// https://host[:port], or http on a *.localhost name for trying it out on one machine.
pub fn check_public_url(url: &str) -> Result<String, ConfigError> {
    let bad = || ConfigError("the public URL must look like https://brahma.example.com".into());
    let (scheme, rest) = url.split_once("://").ok_or_else(bad)?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "https" && scheme != "http" {
        return Err(bad());
    }
    let (netloc, tail) = match rest.find(['/', '?', '#']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if !(tail.is_empty() || tail == "/") || netloc.contains('@') {
        return Err(ConfigError(
            "the public URL is a site's address only, with no path".into(),
        ));
    }
    let host = host_of(netloc).ok_or_else(bad)?;
    if host.is_empty() {
        return Err(bad());
    }
    if scheme == "http" && !DEV_HOST_SUFFIXES.iter().any(|s| host.ends_with(s)) {
        return Err(ConfigError(
            "sign-in needs HTTPS (passkeys and secure cookies require it); plain http is accepted only for a *.localhost name"
                .into(),
        ));
    }
    Ok(format!("{scheme}://{netloc}").to_ascii_lowercase())
}

/// The host of a netloc (`host`, `host:port`, `[v6]:port`), lowercased.
pub fn host_of(netloc: &str) -> Option<String> {
    let h = if let Some(r) = netloc.strip_prefix('[') {
        &r[..r.find(']')?]
    } else {
        match netloc.rsplit_once(':') {
            Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => h,
            Some(_) => return None,
            None => netloc,
        }
    };
    Some(h.to_ascii_lowercase())
}

/// "https://host:port" -> "host:port" (what a Host header must say).
pub fn netloc(public_url: &str) -> &str {
    public_url
        .split_once("://")
        .map(|(_, r)| r.trim_end_matches('/'))
        .unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    // tests/test_auth.py::test_public_url_rules
    #[test]
    fn public_url_rules() {
        assert_eq!(
            check_public_url("https://Brahma.Example.com/").unwrap(),
            "https://brahma.example.com"
        );
        assert_eq!(
            check_public_url("http://team.localhost:8080").unwrap(),
            "http://team.localhost:8080"
        );
        for bad in [
            "http://brahma.example.com",
            "https://brahma.example.com/chat",
            "ftp://x",
            "brahma.example.com",
            "https://u:p@brahma.example.com",
            "https://brahma.example.com?q=1",
            "",
        ] {
            assert!(check_public_url(bad).is_err(), "{bad}");
        }
    }
}
