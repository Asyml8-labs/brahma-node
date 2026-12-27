// SPDX-License-Identifier: AGPL-3.0-only
//! The sign-in pieces the `brahma remote ...` CLI uses (brahma/auth/cli.py), from brahma-dataplane
//! `auth`: one implementation, the one the node's team listener serves with.
//!
//! - `AuthStore`: the account store, BRAHMA_HOME/auth/accounts.json (auth/store.rs), which
//!   brahma/auth/store.py wraps. Values cross as JSON text; a refused change raises
//!   `AuthStoreError(message, status)`.
//! - `auth_check_public_url`, `auth_tls_check`: the checks `brahma remote enable` makes before it
//!   saves (auth/config.rs, teamfront.rs), so a bad setup fails at once, not when the node starts.
//! - `ee_*`: what `brahma remote saml|vc ...` (brahma/ee) reads: IdP metadata (from a file, or
//!   over HTTPS with the sign-in's own client, auth/net.rs), certificates, a trusted issuer's
//!   entry (auth/ee). They raise ValueError with the reason.
//!
//! Every call releases the GIL while it reads and writes files.

use brahma_dataplane::auth::ee::{saml, vc};
use brahma_dataplane::auth::net::{Fetch as _, Https};
use brahma_dataplane::auth::store::{FileStore, StoreError};
use brahma_dataplane::auth::{config, der};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

create_exception!(
    _native,
    AuthStoreError,
    PyValueError,
    "A refused change or an unreadable account store: args are (message, HTTP status)."
);

fn err(e: StoreError) -> PyErr {
    AuthStoreError::new_err((e.msg, e.status))
}

fn out<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".into())
}

/// The account store in one file (accounts.json).
#[pyclass(name = "AuthStore", module = "brahma._native", frozen)]
pub struct AuthStore {
    store: Arc<FileStore>,
}

impl AuthStore {
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&FileStore) -> Result<T, StoreError> + Send,
    ) -> PyResult<T> {
        let s = self.store.clone();
        py.detach(|| f(&s)).map_err(err)
    }
}

#[pymethods]
impl AuthStore {
    #[new]
    fn new(path: PathBuf) -> Self {
        AuthStore {
            store: Arc::new(FileStore::new(path)),
        }
    }

    #[getter]
    fn path(&self) -> PathBuf {
        self.store.path.clone()
    }

    /// Every account with the sign-in methods it uses (JSON list of {id, name, email, role,
    /// created, last_seen, methods}), owners first.
    fn users(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| {
            let v: Vec<Value> = s
                .users()?
                .into_iter()
                .map(|m| {
                    let mut u = serde_json::to_value(&m.user).unwrap_or(Value::Null);
                    u["methods"] = json!(m.methods);
                    u
                })
                .collect();
            Ok(out(&v))
        })
    }

    fn user(&self, py: Python<'_>, uid: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.user(&uid)?)))
    }

    #[pyo3(signature = (role, name="", email="", uid=None))]
    fn create_user(
        &self,
        py: Python<'_>,
        role: &str,
        name: &str,
        email: &str,
        uid: Option<String>,
    ) -> PyResult<String> {
        let (role, name, email) = (role.to_string(), name.to_string(), email.to_string());
        self.run(py, move |s| {
            Ok(out(&s.create_user(&role, &name, &email, uid.as_deref())?))
        })
    }

    fn set_role(&self, py: Python<'_>, uid: String, role: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.set_role(&uid, &role)?)))
    }

    fn rename(&self, py: Python<'_>, uid: String, name: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.rename(&uid, &name)?)))
    }

    fn remove_user(&self, py: Python<'_>, uid: String) -> PyResult<()> {
        self.run(py, move |s| s.remove_user(&uid))
    }

    fn link(&self, py: Python<'_>, key: String, uid: String) -> PyResult<()> {
        self.run(py, move |s| s.link(&key, &uid))
    }

    fn unlink(&self, py: Python<'_>, uid: String, key: String) -> PyResult<()> {
        self.run(py, move |s| s.unlink(&uid, &key))
    }

    fn user_for_identity(&self, py: Python<'_>, key: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.user_for_identity(&key)?)))
    }

    /// A one-time invite: the token (only its hash is kept).
    #[pyo3(signature = (role, by, days, note=""))]
    fn create_invite(
        &self,
        py: Python<'_>,
        role: String,
        by: String,
        days: f64,
        note: &str,
    ) -> PyResult<String> {
        let note = note.to_string();
        self.run(py, move |s| s.create_invite(&role, &by, days, &note))
    }

    fn invite(&self, py: Python<'_>, token: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.invite(&token)?)))
    }

    fn use_invite(&self, py: Python<'_>, token: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.use_invite(&token)?)))
    }

    fn invites(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| Ok(out(&s.invites()?)))
    }

    fn revoke_invite(&self, py: Python<'_>, r: String) -> PyResult<()> {
        self.run(py, move |s| s.revoke_invite(&r))
    }

    fn create_session(
        &self,
        py: Python<'_>,
        uid: String,
        method: String,
        ip: String,
        ua: String,
        days: f64,
    ) -> PyResult<String> {
        self.run(py, move |s| s.create_session(&uid, &method, &ip, &ua, days))
    }

    /// [session, user] for a live session token, or null.
    fn session(&self, py: Python<'_>, token: String, idle_days: f64) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.session(&token, idle_days)?)))
    }

    fn end_session(&self, py: Python<'_>, token: String) -> PyResult<()> {
        self.run(py, move |s| s.end_session(&token))
    }

    /// [token, record]; the token is shown once.
    fn create_service_token(
        &self,
        py: Python<'_>,
        name: String,
        by: String,
        days: f64,
    ) -> PyResult<String> {
        self.run(py, move |s| {
            Ok(out(&s.create_service_token(&name, &by, days)?))
        })
    }

    fn service_token(&self, py: Python<'_>, token: String) -> PyResult<String> {
        self.run(py, move |s| Ok(out(&s.service_token(&token)?)))
    }

    fn service_tokens(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| Ok(out(&s.service_tokens()?)))
    }

    fn revoke_service_token(&self, py: Python<'_>, r: String) -> PyResult<()> {
        self.run(py, move |s| s.revoke_service_token(&r))
    }
}

/// https://host[:port] (lowercased), or http on a *.localhost name; ValueError otherwise.
#[pyfunction]
fn auth_check_public_url(url: &str) -> PyResult<String> {
    config::check_public_url(url).map_err(|e| PyValueError::new_err(e.0))
}

/// Can the team listener serve TLS with this certificate chain and key (PEM files)?
#[pyfunction]
fn auth_tls_check(py: Python<'_>, cert: PathBuf, key: PathBuf) -> PyResult<()> {
    py.detach(|| brahma_dataplane::teamfront::tls_config(&cert, &key).map(|_| ()))
        .map_err(PyValueError::new_err)
}

/// An IdP's metadata from its https URL (`brahma remote saml add --metadata-url`), with the
/// sign-in's own HTTPS client. ValueError when it cannot be fetched or the IdP refuses.
#[pyfunction]
fn ee_saml_fetch_metadata(py: Python<'_>, url: String) -> PyResult<Vec<u8>> {
    const ACCEPT: &str = "application/samlmetadata+xml, application/xml, text/xml";
    py.detach(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        let https = Arc::new(Https::new());
        let (status, body, _) = rt
            .block_on(https.get_accept(url.clone(), ACCEPT))
            .map_err(|e| e.0)?;
        if status >= 400 {
            return Err(format!("{url} answered {status}"));
        }
        Ok(body)
    })
    .map_err(PyValueError::new_err)
}

/// Brahma's SP metadata for the IdP admin.
#[pyfunction]
fn ee_saml_sp_metadata(base: &str) -> String {
    saml::sp_metadata(base)
}

/// {entity_id, sso_url, certs, wants_signed_requests} of an IdP's metadata (JSON).
#[pyfunction]
#[pyo3(signature = (raw, entity_id=None))]
fn ee_saml_idp_metadata(raw: &[u8], entity_id: Option<&str>) -> PyResult<String> {
    saml::idp_from_metadata(raw, entity_id)
        .map(|v| v.to_string())
        .map_err(|e| PyValueError::new_err(e.0))
}

/// Each certificate of PEM text as its own PEM (checked readable).
#[pyfunction]
fn ee_certs_from_pem(text: &str) -> PyResult<Vec<String>> {
    saml::certs_from_pem(text).map_err(|e| PyValueError::new_err(e.0))
}

/// When each certificate expires, YYYY-MM-DD.
#[pyfunction]
fn ee_cert_expiry(pems: Vec<String>) -> PyResult<Vec<String>> {
    saml::cert_expiry(&pems).map_err(|e| PyValueError::new_err(e.0))
}

/// A trusted issuer's config entry (JSON) as wallet sign-in reads it; ValueError says what is
/// wrong with it.
#[pyfunction]
fn ee_vc_check_issuer(entry: &str) -> PyResult<()> {
    let v: Value = serde_json::from_str(entry).map_err(|e| PyValueError::new_err(e.to_string()))?;
    vc::issuers::parse(&v)
        .map(|_| ())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The number of certificates in PEM text whose keys sign-in can use; ValueError otherwise.
#[pyfunction]
fn auth_pem_certs(text: &str) -> PyResult<usize> {
    der::pem_certs(text)
        .map(|c| c.len())
        .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AuthStore>()?;
    m.add("AuthStoreError", m.py().get_type::<AuthStoreError>())?;
    m.add_function(wrap_pyfunction!(auth_check_public_url, m)?)?;
    m.add_function(wrap_pyfunction!(auth_tls_check, m)?)?;
    m.add_function(wrap_pyfunction!(ee_saml_fetch_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(auth_pem_certs, m)?)?;
    m.add_function(wrap_pyfunction!(ee_saml_sp_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(ee_saml_idp_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(ee_certs_from_pem, m)?)?;
    m.add_function(wrap_pyfunction!(ee_cert_expiry, m)?)?;
    m.add_function(wrap_pyfunction!(ee_vc_check_issuer, m)?)?;
    Ok(())
}
