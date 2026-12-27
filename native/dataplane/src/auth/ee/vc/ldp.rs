// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! ldp_vc: W3C credentials secured with a Data Integrity proof (vc-data-integrity 1.0),
//! cryptosuites eddsa-rdfc-2022 (Ed25519) and ecdsa-rdfc-2019 (P-256 only).
//!
//! The document and the proof options are canonicalized with RDFC-1.0 (jsonld/), hashed with
//! SHA-256, and the signature checked over hash(proof options) || hash(document). The
//! presentation's proof must be by the holder, purpose authentication, `challenge` = nonce and
//! `domain` = client_id.
//!
//! JSON-LD contexts are never fetched: jsonld/ carries credentials v1 and v2, data-integrity v2,
//! multikey v1 and the VCDM 2.0 examples context, and the operator can pin more in
//! cfg["vc"]["contexts"] (`brahma remote vc context`). Any other URL is refused by name, so a
//! credential cannot make the node reach a server of its choosing, and what a term means cannot
//! change under a signature. Expansion runs in safe mode: a property or type no context defines
//! is refused instead of falling out of the signed data.
//!
//! The holder must be the subject: the presentation's signer is a DID listed as the
//! credential's credentialSubject.id.

use super::issuers::{find, Issuer};
use super::jsonld;
use super::w3c::{self, id_of, items_of, subjects, Obj};
use super::{dids, fail, Shared, VcResult, LEEWAY_S};
use crate::auth::jose::PublicKey;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

pub const CRYPTOSUITES: [&str; 2] = ["eddsa-rdfc-2022", "ecdsa-rdfc-2019"];

tokio::task_local! {
    static PINNED: Arc<HashMap<String, Value>>;
}

/// Run `fut` with the operator's pinned contexts (cfg["vc"]["contexts"], {url: document}).
pub async fn with_contexts<F: Future>(cfg: &crate::auth::config::Config, fut: F) -> F::Output {
    let pinned: HashMap<String, Value> = cfg
        .section("vc")
        .get("contexts")
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter(|(_, v)| v.is_object())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();
    PINNED.scope(Arc::new(pinned), fut).await
}

/// RDFC-1.0 N-Quads of a JSON-LD document, refusing undefined terms.
pub fn canonize(doc: &Obj, what: &str) -> VcResult<String> {
    let pinned = PINNED.try_with(Arc::clone).unwrap_or_default();
    let load = jsonld::pinned_loader(&pinned);
    jsonld::canonize(&Value::Object(doc.clone()), &load).map_err(|e| {
        super::err(match e {
            jsonld::Error::UnknownContext(url) => format!(
                "the {what} uses the JSON-LD context {url}, which this node does not carry \
                 (pin a copy with: brahma remote vc context --url {url} --file <file>)"
            ),
            jsonld::Error::Undefined(m) => format!("the {what} has {m}"),
            jsonld::Error::Invalid(m) => format!("the {what} is not valid JSON-LD: {m}"),
            jsonld::Error::Tangled => {
                format!("the {what}'s blank nodes are too tangled to canonicalize")
            }
        })
    })
}

fn one_proof(doc: &Obj, what: &str) -> VcResult<Obj> {
    let p = match doc.get("proof") {
        Some(Value::Array(a)) if a.len() == 1 => a.first(),
        p => p,
    };
    match p {
        Some(Value::Object(o)) => Ok(o.clone()),
        _ => fail(format!("the {what} has no single Data Integrity proof")),
    }
}

fn as_list(v: Option<&Value>) -> Vec<Value> {
    match v {
        Some(Value::Array(a)) => a.clone(),
        Some(v) => vec![v.clone()],
        None => vec![Value::Null],
    }
}

/// hash(canonical proof options) || hash(canonical document), as the rdfc suites sign.
pub fn hash_data(doc: &Obj, proof: &Obj, what: &str) -> VcResult<Vec<u8>> {
    let mut unsecured = doc.clone();
    unsecured.remove("proof");
    let mut options = proof.clone();
    options.remove("proofValue");
    if let Some(pctx) = options.get("@context") {
        let ctx = as_list(Some(pctx));
        let dctx = as_list(doc.get("@context"));
        if !dctx.starts_with(&ctx) {
            return fail(format!(
                "the {what}'s proof names contexts the {what} does not start with"
            ));
        }
        unsecured.insert("@context".into(), pctx.clone());
    }
    options.insert(
        "@context".into(),
        unsecured.get("@context").cloned().unwrap_or(Value::Null),
    );
    let mut out = Sha256::digest(canonize(&options, &format!("{what} proof"))?.as_bytes()).to_vec();
    out.extend_from_slice(&Sha256::digest(canonize(&unsecured, what)?.as_bytes()));
    Ok(out)
}

/// (signer DID or "", signer JWK, proof) of a document's verified Data Integrity proof. With
/// an issuer, only its configured keys or keys of its own DID are accepted; without one, the
/// signer is a holder's did:key or did:jwk.
pub async fn verify_proof(
    sh: &Shared,
    doc: &Obj,
    purpose: &str,
    what: &str,
    issuer: Option<&Issuer>,
    now: f64,
) -> VcResult<(String, Value, Obj)> {
    let proof = one_proof(doc, what)?;
    let ptype = proof.get("type").and_then(Value::as_str);
    let suite = proof
        .get("cryptosuite")
        .and_then(Value::as_str)
        .unwrap_or("");
    if ptype != Some("DataIntegrityProof") || !CRYPTOSUITES.contains(&suite) {
        return fail(format!(
            "the {what}'s proof is {}/{}; DataIntegrityProof with {} is supported",
            super::repr(proof.get("type")).trim_matches('\''),
            super::repr(proof.get("cryptosuite")).trim_matches('\''),
            CRYPTOSUITES.join(" or ")
        ));
    }
    if proof.get("proofPurpose").and_then(Value::as_str) != Some(purpose) {
        return fail(format!(
            "the {what}'s proof is for {}, not {purpose}",
            super::repr(proof.get("proofPurpose"))
        ));
    }
    if proof.contains_key("created")
        && w3c::when(proof.get("created"), "the proof's created")? > now + LEEWAY_S
    {
        return fail(format!("the {what}'s proof was made in the future"));
    }
    if proof.contains_key("expires")
        && w3c::when(proof.get("expires"), "the proof's expires")? < now - LEEWAY_S
    {
        return fail(format!("the {what}'s proof has expired"));
    }
    let vm = proof.get("verificationMethod");
    let (signer, keys) = match issuer {
        Some(iss) if !iss.keys.is_empty() => (iss.id.clone(), iss.keys.clone()),
        Some(iss) => {
            let url = vm.and_then(Value::as_str).unwrap_or("");
            // before resolving: a did:web is fetched
            let did = dids::split_url(url)?.0;
            if did != iss.id {
                return fail(format!(
                    "the {what} is signed by a key of {did}, not of the issuer {}",
                    iss.id
                ));
            }
            let (signer, jwk) = dids::resolve(sh, url, Some(purpose)).await?;
            (signer, vec![jwk])
        }
        None => {
            let (signer, jwk) = w3c::holder_key(vm)?;
            (signer, vec![jwk])
        }
    };
    let sig = proof
        .get("proofValue")
        .and_then(Value::as_str)
        .ok_or(())
        .and_then(|s| dids::multibase_decode(s).map_err(|_| ()))
        .or_else(|_| fail(format!("the {what}'s proofValue is not multibase")))?;
    let data = hash_data(doc, &proof, what)?;
    for jwk in keys {
        let Ok(key) = PublicKey::from_jwk(&jwk) else {
            continue;
        };
        let ok = match (&key, suite) {
            (PublicKey::Ed25519(_), "eddsa-rdfc-2022") => key.verify("EdDSA", &data, &sig),
            (PublicKey::Ec { crv: "P-256", .. }, "ecdsa-rdfc-2019") => {
                if sig.len() != 64 {
                    return fail(format!(
                        "the {what}'s ecdsa-rdfc-2019 signature is not 64 bytes"
                    ));
                }
                key.verify("ES256", &data, &sig)
            }
            _ => continue,
        };
        if ok.is_ok() {
            return Ok((signer, jwk, proof));
        }
    }
    fail(format!("the {what}'s Data Integrity proof does not verify"))
}

/// (issuer, type) of a verified ldp_vc credential.
async fn verify_ldp_vc(
    sh: &Shared,
    cred: &Obj,
    issuers: &[Issuer],
    now: f64,
) -> VcResult<(Issuer, String)> {
    let issuer = find(issuers, id_of(cred.get("issuer")).as_deref(), "ldp_vc")?;
    if issuer.keys.is_empty() && !issuer.id.starts_with("did:") {
        return fail(format!(
            "{} has no DID, so its keys must be in the config to check ldp_vc proofs",
            issuer.label
        ));
    }
    verify_proof(sh, cred, "assertionMethod", "credential", Some(issuer), now).await?;
    let t = w3c::accept(sh, cred, issuer, now).await?;
    Ok((issuer.clone(), t))
}

/// (issuer, credential, type) of a verified ldp_vc presentation.
pub async fn verify_ldp_vp(
    sh: &Shared,
    vp: &Value,
    issuers: &[Issuer],
    nonce: &str,
    client_id: &str,
    now: f64,
) -> VcResult<(Issuer, Obj, String)> {
    let parsed;
    let vp = match vp {
        Value::String(s) => {
            parsed = serde_json::from_str::<Value>(s)
                .or_else(|_| fail("the ldp_vc presentation is not JSON"))?;
            &parsed
        }
        v => v,
    };
    let Some(vp) = vp.as_object() else {
        return fail("the ldp_vc presentation is not a JSON-LD object");
    };
    let types = as_list(vp.get("type"));
    if !types.iter().any(|t| t == "VerifiablePresentation") {
        return fail("the presentation is not a VerifiablePresentation");
    }
    let proof = one_proof(vp, "presentation")?;
    if proof.get("challenge").and_then(Value::as_str) != Some(nonce) {
        return fail("the presentation is for another sign-in (its challenge does not match)");
    }
    if proof.get("domain").and_then(Value::as_str) != Some(client_id) {
        return fail("the presentation is addressed to another verifier (domain does not match)");
    }
    let (holder, _, _) = verify_proof(sh, vp, "authentication", "presentation", None, now).await?;
    if let Some(named) = id_of(vp.get("holder")) {
        if named != holder {
            return fail("the presentation names another holder than the key that signed it");
        }
    }
    let items = items_of(vp.get("verifiableCredential"));
    if items.is_empty() {
        return fail("the presentation carries no credential");
    }
    let mut first = None;
    for item in &items {
        let Some(cred) = item.as_object() else {
            return fail("a credential in the presentation is not a JSON-LD object");
        };
        let (issuer, t) = verify_ldp_vc(sh, cred, issuers, now).await?;
        if !subjects(cred).contains(&holder) {
            return fail(
                "the credential belongs to someone else: the presentation's signer is not its subject",
            );
        }
        if first.is_none() {
            first = Some((issuer, cred.clone(), t));
        }
    }
    Ok(first.expect("at least one credential"))
}
