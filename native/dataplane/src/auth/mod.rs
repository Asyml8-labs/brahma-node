// SPDX-License-Identifier: AGPL-3.0-only
//! Sign-in for a node served to a team (docs/sign-in.md), as an axum Router.
//!
//! Same files under BRAHMA_HOME/auth as the Python CLI (`brahma remote ...`), which reads and
//! writes the account store through this store (brahma._native.AuthStore), so there is one.
//!
//! ```text
//! config.rs   the remote listener and the sign-in methods' settings (auth/config.json)
//! store.rs    accounts, identities, passkeys, invites, sessions, service tokens (accounts.json)
//! flows.rs    short-lived sign-in state bound to the browser that started it, single use
//! limits.rs   sign-in attempts per address
//! jose.rs     compact JWS and JWK checks (ring and RustCrypto primitives)
//! acl.rs      a private file's access rules on Windows
//! net.rs      outbound HTTPS for discovery documents, key sets and token endpoints
//! oidc.rs     Google and Microsoft (OpenID Connect, authorization code with PKCE)
//! passkeys.rs WebAuthn registration and sign-in (cbor.rs reads what authenticators send)
//! xml.rs      a strict XML reader and canonical XML (C14N 1.0) for SAML
//! der.rs      the parts of X.509 certificates the sign-in checks read
//! license.rs  the commercial license (BRAHMA_HOME/license.jws) that turns on ee/
//! ee/         the enterprise methods (SAML, wallet sign-in), under the commercial license like brahma/ee
//! local.rs    the 127.0.0.1 dashboard's launch key
//! methods.rs  what every sign-in method shares: Identity, Request, Response, Done
//! ui.rs       the page shell (per-page CSP nonce)
//! web.rs      the gate, the /auth routes, and the sign-in, account and team pages
//! ```
//!
//! Mounted by teamfront.rs: the team listener serves `web::router` in front of the dashboard,
//! and the 127.0.0.1 dashboard port (dashfront.rs) answers the team page with
//! `Auth::local_route`.

#[cfg(windows)]
mod acl;
pub mod cbor;
pub mod config;
pub mod der;
pub mod ee;
pub mod flows;
pub mod jose;
pub mod license;
pub mod limits;
pub mod local;
pub mod methods;
pub mod net;
pub mod oidc;
mod p521;
pub mod passkeys;
pub mod store;
pub mod ui;
pub mod web;
pub mod xml;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ring::rand::{SecureRandom, SystemRandom};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Seconds since the epoch, as Python's time.time().
pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub(crate) fn random_bytes(n: usize) -> Vec<u8> {
    let mut b = vec![0u8; n];
    SystemRandom::new()
        .fill(&mut b)
        .expect("the system random source failed");
    b
}

/// secrets.token_urlsafe(n): n random bytes, base64url without padding.
pub fn token_urlsafe(n: usize) -> String {
    URL_SAFE_NO_PAD.encode(random_bytes(n))
}

/// secrets.token_hex(n).
pub fn token_hex(n: usize) -> String {
    hex::encode(random_bytes(n))
}

/// sha256 hex of a string (how tokens are kept: only their hashes).
pub fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

/// Constant-time string comparison.
pub fn same(a: &str, b: &str) -> bool {
    use subtle::ConstantTimeEq as _;
    a.len() == b.len() && bool::from(a.as_bytes().ct_eq(b.as_bytes()))
}

/// BRAHMA_HOME, else ~/.brahma (%LOCALAPPDATA%\Brahma on Windows).
pub fn brahma_home() -> PathBuf {
    crate::chats::default_home()
}

/// BRAHMA_HOME/auth.
pub fn auth_dir() -> PathBuf {
    brahma_home().join("auth")
}

/// Write a file only its owner can read (0600 in a 0700 directory), atomically: a temporary file
/// beside it (on Windows in a private folder there), renamed over (privatefile.write_private).
pub fn write_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    make_private_dir(dir)?;
    let at = dir.to_path_buf();
    #[cfg(windows)]
    let at = match acl::needed(dir) {
        true => acl::staging(dir)?,
        false => at,
    };
    let tmp = at.join(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        token_hex(6)
    ));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let res = (|| {
        let mut f = opts.open(&tmp)?;
        // its own rules, not the folder's, which may change
        #[cfg(windows)]
        acl::make_private(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        crate::chats::replace(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// A directory only its owner can enter (0700). One that is there is left as it is.
pub fn make_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.as_os_str().is_empty() || dir.is_dir() {
        return Ok(());
    }
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        b.mode(0o700);
    }
    b.create(dir)?;
    #[cfg(windows)]
    acl::make_private(dir)?;
    Ok(())
}
