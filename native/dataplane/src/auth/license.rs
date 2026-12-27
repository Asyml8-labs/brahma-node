// SPDX-License-Identifier: AGPL-3.0-only
//! Commercial licenses: the file that turns on the enterprise sign-in methods (auth/ee), the
//! Rust side of brahma/licensing.py.
//!
//! A license is a compact JWS signed with Ed25519 by the Brahma license authority, kept at
//! BRAHMA_HOME/license.jws (`brahma license install <file>` writes it):
//!
//! ```text
//! {"iss": "brahma-license", "lic": "<license id>", "sub": "<customer>",
//!  "features": ["saml", "vc"], "seats": 50, "nbf": <unix time>, "exp": <unix time>}
//! ```
//!
//! An evaluation key is the same kind of file for a time-limited trial of the enterprise build:
//! its header has typ "brahma-eval-key" and the signing key's RFC 7638 thumbprint as kid, and
//! its claims add "kind": "evaluation", "org" and "product": "brahma-enterprise".
//!
//! Which build this is and which authority keys it trusts come from the build (`Edition`, from
//! brahma/edition.py), never from a setting, so a community install cannot claim to be the
//! enterprise build. A build with no authority key cannot accept a license, and says so.

use super::jose::{self, KeySource, Object};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Mutex;

pub const ISSUER: &str = "brahma-license";
pub const FEATURES: &[&str] = &["saml", "vc"];
const EVAL_KIND: &str = "evaluation";
const EVAL_TYP: &str = "brahma-eval-key";
const EVAL_PRODUCT: &str = "brahma-enterprise";
/// Where to buy a license (brahma/legal.py COMMERCIAL_CONTACT).
pub const COMMERCIAL_CONTACT: &str = "hello@asyml8.com";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseError(pub String);

impl std::fmt::Display for LicenseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn fail<T>(msg: impl Into<String>) -> Result<T, LicenseError> {
    Err(LicenseError(msg.into()))
}

/// The build's license facts (brahma/edition.py): whether it is the enterprise build, and the
/// authority keys (Ed25519 JWKs) it was given.
#[derive(Debug, Clone, Default)]
pub struct Edition {
    pub enterprise: bool,
    pub authority_keys: Vec<Value>,
}

/// How to get enterprise features back: buy a license, or use the community build.
pub fn what_now() -> String {
    format!(
        "Enterprise features stay off; the rest of Brahma runs as usual. To buy a license, write to \
         {COMMERCIAL_CONTACT}. Or install the community build, which needs no key."
    )
}

/// A seat count, where there is one, is a whole number of at least 1 (no count: no limit).
fn check_seats(claims: &Object) -> Result<(), LicenseError> {
    match claims.get("seats") {
        None => Ok(()),
        Some(Value::Number(n)) if n.as_u64().is_some_and(|s| s >= 1) => Ok(()),
        Some(v) => fail(format!(
            "the license's seat count must be a whole number of at least 1, not {}",
            py_repr(v)
        )),
    }
}

/// How Python's repr shows a JSON value, for messages that match brahma/licensing.py.
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => format!("'{s}'"),
        v => v.to_string(),
    }
}

fn features_of(claims: &Object) -> Option<Vec<&str>> {
    claims
        .get("features")?
        .as_array()?
        .iter()
        .map(Value::as_str)
        .collect()
}

fn verify_eval(
    token: &str,
    header: &Object,
    ed: &Edition,
    now: Option<f64>,
) -> Result<Object, LicenseError> {
    if !ed.enterprise {
        return fail(
            "evaluation keys are for the Brahma enterprise build; this is the community build",
        );
    }
    let kid = header.get("kid").and_then(Value::as_str);
    let key = ed.authority_keys.iter().find(|k| {
        k.get("kty").and_then(Value::as_str) == Some("OKP")
            && k.get("crv").and_then(Value::as_str) == Some("Ed25519")
            && k.get("x").and_then(Value::as_str).is_some_and(|x| {
                jose::thumbprint(&serde_json::json!({"kty": "OKP", "crv": "Ed25519", "x": x}))
                    .ok()
                    .as_deref()
                    == kid
            })
    });
    let Some(key) = key.filter(|_| kid.is_some()) else {
        return fail("the evaluation key is signed by a key this build does not know");
    };
    let (_, mut claims) =
        jose::verify(token, KeySource::Jwk(key), &["EdDSA", "Ed25519"]).map_err(|e| {
            LicenseError(format!(
                "the evaluation key's signature does not verify ({})",
                e.0
            ))
        })?;
    if claims.get("iss").and_then(Value::as_str) != Some(ISSUER)
        || claims.get("kind").and_then(Value::as_str) != Some(EVAL_KIND)
    {
        return fail("not an evaluation key");
    }
    if claims.get("product").and_then(Value::as_str) != Some(EVAL_PRODUCT) {
        let got = claims.get("product").map(py_repr).unwrap_or("None".into());
        return fail(format!(
            "the evaluation key is for {got}, not '{EVAL_PRODUCT}'"
        ));
    }
    jose::check_times(&claims, now, 0.0, false).map_err(|e| {
        LicenseError(format!(
            "the evaluation key has expired or is not valid yet ({})",
            e.0
        ))
    })?;
    let org = claims
        .get("org")
        .and_then(Value::as_str)
        .map(str::to_string);
    let (Some(features), Some(org)) = (features_of(&claims), org) else {
        return fail("the evaluation key names no organization or features");
    };
    if features.is_empty() || features.iter().any(|f| !FEATURES.contains(f)) {
        return fail(format!(
            "an evaluation key's features must be some of {}",
            FEATURES.join(", ")
        ));
    }
    check_seats(&claims)?;
    claims.entry("sub").or_insert(Value::String(org));
    Ok(claims)
}

/// The license's claims if an authority this build trusts signed it and it is in date.
pub fn verify(token: &str, ed: &Edition, now: Option<f64>) -> Result<Object, LicenseError> {
    if ed.authority_keys.is_empty() {
        return fail(
            "This build of Brahma has no license authority key, so it cannot accept a commercial \
             license. Enterprise builds carry one.",
        );
    }
    let token = token.trim();
    let header = jose::split(token)
        .map_err(|e| LicenseError(format!("not a license file ({})", e.0)))?
        .header;
    if header.get("typ").and_then(Value::as_str) == Some(EVAL_TYP) {
        return verify_eval(token, &header, ed, now);
    }
    let mut last = String::new();
    let mut claims = None;
    for k in &ed.authority_keys {
        match jose::verify(token, KeySource::Jwk(k), &["EdDSA", "Ed25519"]) {
            Ok((_, c)) => {
                claims = Some(c);
                break;
            }
            Err(e) => last = e.0,
        }
    }
    let Some(claims) = claims else {
        return fail(format!(
            "the license is not signed by the Brahma license authority ({last})"
        ));
    };
    if claims.get("iss").and_then(Value::as_str) != Some(ISSUER)
        || claims.get("kind").and_then(Value::as_str) == Some(EVAL_KIND)
    {
        return fail("the license has the wrong issuer");
    }
    jose::check_times(&claims, now, 0.0, false)
        .map_err(|e| LicenseError(format!("the license is not in date: {}", e.0)))?;
    if features_of(&claims).is_none() {
        return fail("the license lists no features");
    }
    check_seats(&claims)?;
    Ok(claims)
}

#[derive(Default)]
struct Cache {
    stamp: Option<(u64, std::time::SystemTime)>,
    lic: Option<Object>,
    err: Option<String>,
}

/// The installed license (BRAHMA_HOME/license.jws), checked again whenever the file changes or
/// the license runs out.
pub struct Installed {
    path: PathBuf,
    edition: Edition,
    cache: Mutex<Cache>,
}

impl Installed {
    pub fn new(edition: Edition) -> Self {
        Self::at(super::brahma_home().join("license.jws"), edition)
    }

    pub fn at(path: PathBuf, edition: Edition) -> Self {
        Installed {
            path,
            edition,
            cache: Mutex::new(Cache::default()),
        }
    }

    /// The license's claims, or None (no file, or one that is not in force).
    pub fn current(&self) -> Option<Object> {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(meta) = std::fs::metadata(&self.path) else {
            *c = Cache::default();
            return None;
        };
        let stamp = Some((meta.len(), meta.modified().unwrap_or(std::time::UNIX_EPOCH)));
        let lapsed = c.lic.as_ref().is_some_and(|l| {
            l.get("exp")
                .and_then(Value::as_f64)
                .is_some_and(|exp| super::now() > exp)
        });
        if c.stamp != stamp || lapsed {
            let read = std::fs::read_to_string(&self.path)
                .map_err(|e| LicenseError(e.to_string()))
                .and_then(|t| verify(&t, &self.edition, None));
            match read {
                Ok(lic) => (c.lic, c.err) = (Some(lic), None),
                Err(e) => {
                    let msg = if self.edition.enterprise {
                        format!("{}. {}", e.0.trim_end_matches('.'), what_now())
                    } else {
                        e.0
                    };
                    (c.lic, c.err) = (None, Some(msg));
                }
            }
            c.stamp = stamp;
        }
        c.lic.clone()
    }

    /// Why the installed license is not in force (None when there is no file or it is fine).
    pub fn problem(&self) -> Option<String> {
        self.current();
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .err
            .clone()
    }

    pub fn has(&self, feature: &str) -> bool {
        self.current()
            .and_then(|l| features_of(&l).map(|f| f.contains(&feature)))
            .unwrap_or(false)
    }

    /// The team page's license line (not escaped).
    pub fn line(&self) -> String {
        match self.current() {
            Some(l) => format!(
                "Commercial license for {}: {}, until {}.",
                l.get("sub").and_then(Value::as_str).unwrap_or(""),
                {
                    let mut f = features_of(&l).unwrap_or_default();
                    f.sort_unstable();
                    f.join(", ")
                },
                l.get("exp")
                    .and_then(Value::as_f64)
                    .map(day)
                    .unwrap_or_default()
            ),
            None => format!(
                "No commercial license: SAML single sign-on and wallet sign-in are not available. {}",
                self.problem().unwrap_or_default()
            ),
        }
    }
}

/// "17 Dec 2026" for a unix time (UTC).
fn day(t: f64) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    // Howard Hinnant's civil_from_days.
    let z = (t / 86400.0).floor() as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{d:02} {} {y}", MONTHS[(m - 1) as usize])
}

#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use serde_json::json;

    /// A license authority: its key pair and public JWK.
    pub fn authority() -> (ring::signature::Ed25519KeyPair, Value) {
        use ring::signature::KeyPair as _;
        let pkcs8 =
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap();
        let kp = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let jwk =
            json!({"kty": "OKP", "crv": "Ed25519", "x": jose::b64e(kp.public_key().as_ref())});
        (kp, jwk)
    }

    pub fn sign(kp: &ring::signature::Ed25519KeyPair, header: Value, claims: Value) -> String {
        let input = format!(
            "{}.{}",
            jose::b64e(header.to_string().as_bytes()),
            jose::b64e(claims.to_string().as_bytes())
        );
        format!("{input}.{}", jose::b64e(kp.sign(input.as_bytes()).as_ref()))
    }

    /// A license file at `path` for `features`, and the Installed that reads it.
    pub fn installed(path: PathBuf, features: &[&str]) -> Installed {
        let (kp, jwk) = authority();
        if !features.is_empty() {
            let claims = json!({"iss": ISSUER, "sub": "Acme", "features": features,
                                "exp": super::super::now() + 86400.0});
            std::fs::write(&path, sign(&kp, json!({"alg": "EdDSA"}), claims)).unwrap();
        }
        Installed::at(
            path,
            Edition {
                enterprise: true,
                authority_keys: vec![jwk],
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::{authority, sign};
    use super::*;
    use serde_json::json;

    fn ent(keys: &[&Value]) -> Edition {
        Edition {
            enterprise: true,
            authority_keys: keys.iter().map(|k| (*k).clone()).collect(),
        }
    }

    const NOW: f64 = 1_800_000_000.0;

    fn claims(features: Value) -> Value {
        json!({"iss": ISSUER, "lic": "L1", "sub": "Acme", "features": features, "seats": 50,
               "nbf": NOW - 10.0, "exp": NOW + 86400.0 * 30.0})
    }

    #[test]
    fn a_signed_license_in_date_verifies() {
        let (kp, jwk) = authority();
        let t = sign(&kp, json!({"alg": "EdDSA"}), claims(json!(["saml"])));
        let c = verify(&t, &ent(&[&jwk]), Some(NOW)).unwrap();
        assert_eq!(c["sub"], "Acme");
        // Also in the community build: only evaluation keys need the enterprise build.
        let community = Edition {
            enterprise: false,
            authority_keys: vec![jwk],
        };
        assert!(verify(&t, &community, Some(NOW)).is_ok());
    }

    #[test]
    fn bad_licenses_are_refused_with_the_reason() {
        let (kp, jwk) = authority();
        let (other, _) = authority();
        let ed = ent(&[&jwk]);
        let h = json!({"alg": "EdDSA"});
        let no_key = verify("a.b.c", &Edition::default(), Some(NOW)).unwrap_err();
        assert!(no_key.0.contains("no license authority key"), "{no_key}");
        let cases = [
            (
                sign(&other, h.clone(), claims(json!(["saml"]))),
                "not signed by the Brahma license authority",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": "x", "features": [], "exp": NOW + 9.0}),
                ),
                "wrong issuer",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "kind": "evaluation", "features": []}),
                ),
                "wrong issuer",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "features": ["saml"], "exp": NOW - 1.0}),
                ),
                "not in date",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "features": ["saml"], "nbf": NOW + 60.0}),
                ),
                "not in date",
            ),
            (
                sign(&kp, h.clone(), json!({"iss": ISSUER, "exp": NOW + 9.0})),
                "lists no features",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "features": ["saml"], "seats": 0}),
                ),
                "at least 1, not 0",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "features": ["saml"], "seats": true}),
                ),
                "at least 1, not True",
            ),
            (
                sign(
                    &kp,
                    h.clone(),
                    json!({"iss": ISSUER, "features": ["saml"], "seats": 2.5}),
                ),
                "at least 1, not 2.5",
            ),
            (
                sign(&kp, json!({"alg": "HS256"}), claims(json!(["saml"]))),
                "not signed by",
            ),
            ("junk".into(), "not a license file"),
        ];
        for (t, want) in cases {
            let e = verify(&t, &ed, Some(NOW)).unwrap_err();
            assert!(e.0.contains(want), "{want}: {e}");
        }
    }

    #[test]
    fn evaluation_keys_work_only_in_the_enterprise_build() {
        let (kp, jwk) = authority();
        let kid = jose::thumbprint(&jwk).unwrap();
        let h = json!({"alg": "EdDSA", "typ": EVAL_TYP, "kid": kid});
        let ev = |extra: Value| {
            let mut c = json!({"iss": ISSUER, "kind": "evaluation", "lic": "E1", "org": "Beta Co",
                               "product": EVAL_PRODUCT, "features": ["saml", "vc"], "seats": 5,
                               "iat": NOW - 5.0, "nbf": NOW - 5.0, "exp": NOW + 86400.0});
            for (k, v) in extra.as_object().unwrap() {
                c[k] = v.clone();
            }
            sign(&kp, h.clone(), c)
        };
        let c = verify(&ev(json!({})), &ent(&[&jwk]), Some(NOW)).unwrap();
        assert_eq!(c["sub"], "Beta Co");
        let community = Edition {
            enterprise: false,
            authority_keys: vec![jwk.clone()],
        };
        let e = verify(&ev(json!({})), &community, Some(NOW)).unwrap_err();
        assert!(e.0.contains("community build"), "{e}");
        for (extra, want) in [
            (
                json!({"product": "other"}),
                "is for 'other', not 'brahma-enterprise'",
            ),
            (json!({"kind": "full"}), "not an evaluation key"),
            (json!({"exp": NOW - 1.0}), "has expired or is not valid yet"),
            (json!({"features": ["gpu"]}), "must be some of saml, vc"),
            (json!({"features": []}), "must be some of saml, vc"),
            (json!({"org": 7}), "names no organization or features"),
        ] {
            let e = verify(&ev(extra), &ent(&[&jwk]), Some(NOW)).unwrap_err();
            assert!(e.0.contains(want), "{want}: {e}");
        }
        let (other, other_jwk) = authority();
        let stranger = sign(&other, h.clone(), json!({}));
        let e = verify(&stranger, &ent(&[&other_jwk]), Some(NOW)).unwrap_err();
        assert!(e.0.contains("a key this build does not know"), "{e}");
    }

    #[test]
    fn the_installed_license_is_read_again_when_the_file_changes() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("license.jws");
        let (kp, jwk) = authority();
        let lic = Installed::at(p.clone(), ent(&[&jwk]));
        assert!(lic.current().is_none() && lic.problem().is_none() && !lic.has("saml"));
        assert!(lic.line().starts_with("No commercial license"));

        let far = super::super::now() + 86400.0 * 400.0;
        let good = json!({"iss": ISSUER, "sub": "Acme", "features": ["vc", "saml"], "exp": far});
        std::fs::write(&p, sign(&kp, json!({"alg": "EdDSA"}), good) + "\n").unwrap();
        assert!(lic.has("saml") && lic.has("vc") && lic.problem().is_none());
        assert!(
            lic.line()
                .starts_with("Commercial license for Acme: saml, vc, until "),
            "{}",
            lic.line()
        );

        std::fs::write(&p, "not a license, and longer than before").unwrap();
        assert!(!lic.has("saml"));
        let why = lic.problem().unwrap();
        assert!(
            why.contains("not a license file") && why.contains(COMMERCIAL_CONTACT),
            "{why}"
        );
        assert!(lic.line().ends_with(&why));

        std::fs::remove_file(&p).unwrap();
        assert!(lic.current().is_none() && lic.problem().is_none());
    }

    #[test]
    fn days_read_like_the_team_page() {
        assert_eq!(day(0.0), "01 Jan 1970");
        assert_eq!(day(1_797_465_600.0), "17 Dec 2026");
        assert_eq!(day(951_782_400.0), "29 Feb 2000");
    }
}
