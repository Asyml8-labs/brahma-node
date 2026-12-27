// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Wallet sign-in (port of tests/test_ee_vc.py): OpenID4VP 1.0 end to end for dc+sd-jwt and
//! jwt_vc_json, the refusals that matter, issuer keys from metadata and X.509 chains, DIDs and
//! the request object, and ldp_vc with the two published W3C Data Integrity vectors.
//!
//! No network: the fetcher is net::tests::Fake, a map of canned answers, and anything not in it
//! fails as unreachable.

use super::issuers::{load, parse, verify_issued};
use super::openid4vp::{self, client_identity};
use super::*;
use crate::auth::config::Config;
use crate::auth::flows::FlowStore;
use crate::auth::jose::sign::{jws, PrivateKey};
use crate::auth::jose::{self, KeySource};
use crate::auth::methods::{quote, Done, Outcome, Response};
use crate::auth::net::tests::Fake;
use serde_json::{json, Map, Value};
use std::sync::OnceLock;

const PUBLIC: &str = "https://brahma.example.com";
const RESPONSE_URI: &str = "https://brahma.example.com/auth/vc/response";
const CLIENT_ID: &str = "redirect_uri:https://brahma.example.com/auth/vc/response";
const V1: &str = "https://www.w3.org/2018/credentials/v1";
const V2: &str = "https://www.w3.org/ns/credentials/v2";
const WEB_DID: &str = "did:web:issuer.example";
const SD_ISS: &str = "https://issuer.example";
const VCT: &str = "https://issuer.example/employee";
const BITS: usize = 131_072;

// -- keys -----------------------------------------------------------------------------------------

struct Keys {
    sd_issuer: PrivateKey,
    sd_holder: PrivateKey,
    /// did:web, signs jwt_vc_json.
    web_issuer: PrivateKey,
    /// did:key holder for jwt_vc_json.
    ed_holder: PrivateKey,
    ed_holder_did: String,
    ed_holder_vm: String,
    /// A did:key P-256 key, for the DID tests.
    p256: PrivateKey,
    p256_did: String,
    /// did:key Ed25519, signs ldp_vc credentials (eddsa-rdfc-2022).
    ld_issuer: PrivateKey,
    ld_issuer_did: String,
    ld_issuer_vm: String,
    /// did:key P-256, signs ldp_vc presentations (ecdsa-rdfc-2019).
    ld_holder: PrivateKey,
    ld_holder_did: String,
    ld_holder_vm: String,
}

fn did_key(k: &PrivateKey) -> (String, String) {
    let mb = dids::jwk_to_multikey(&k.jwk()).unwrap();
    (format!("did:key:{mb}"), format!("did:key:{mb}#{mb}"))
}

fn keys() -> &'static Keys {
    static K: OnceLock<Keys> = OnceLock::new();
    K.get_or_init(|| {
        let ed_holder = PrivateKey::ed25519();
        let (ed_holder_did, ed_holder_vm) = did_key(&ed_holder);
        let p256 = PrivateKey::es256();
        let (p256_did, _) = did_key(&p256);
        let ld_issuer = PrivateKey::ed25519();
        let (ld_issuer_did, ld_issuer_vm) = did_key(&ld_issuer);
        let ld_holder = PrivateKey::es256();
        let (ld_holder_did, ld_holder_vm) = did_key(&ld_holder);
        Keys {
            sd_issuer: PrivateKey::es256(),
            sd_holder: PrivateKey::es256(),
            web_issuer: PrivateKey::es256(),
            ed_holder,
            ed_holder_did,
            ed_holder_vm,
            p256,
            p256_did,
            ld_issuer,
            ld_issuer_did,
            ld_issuer_vm,
            ld_holder,
            ld_holder_did,
            ld_holder_vm,
        }
    })
}

fn now() -> f64 {
    crate::auth::now()
}

fn inow() -> i64 {
    now() as i64
}

fn cfg_value(extra: Value) -> Value {
    let mut vc = json!({"issuers": [
        {"id": SD_ISS, "label": "Example Corp badge", "formats": ["dc+sd-jwt"], "types": [VCT], "subject": "sub",
         "name_claim": "name", "email_claim": "email", "keys": [keys().sd_issuer.jwk()], "auto_join": true},
        {"id": WEB_DID, "label": "Example web issuer", "formats": ["jwt_vc_json"], "types": ["EmployeeCredential"]},
        {"id": keys().ld_issuer_did, "label": "Example LD issuer", "formats": ["ldp_vc"], "types": ["EmployeeCredential"]},
    ]});
    if let Some(o) = extra.as_object() {
        vc.as_object_mut().unwrap().extend(o.clone());
    }
    json!({"public_url": PUBLIC, "vc": vc})
}

fn cfg() -> Config {
    Config::from_value(cfg_value(json!({})))
}

// -- the node -------------------------------------------------------------------------------------

type Log = Arc<Mutex<Vec<(String, Value)>>>;

struct Env {
    ctx: Context,
    log: Log,
    web: Arc<Fake>,
    sh: Arc<Shared>,
}

impl Env {
    fn with(c: Value) -> Env {
        let log: Log = Arc::default();
        let l = log.clone();
        let web = Arc::new(Fake::default());
        let sh = Shared::new(Arc::new(web.clone()));
        let did_doc = json!({"id": WEB_DID, "verificationMethod": [{"id": format!("{WEB_DID}#k1"),
            "type": "JsonWebKey", "controller": WEB_DID, "publicKeyJwk": keys().web_issuer.jwk()}],
            "assertionMethod": ["#k1"]});
        web.json("https://issuer.example/.well-known/did.json", 200, did_doc);
        let ctx = Context {
            cfg: Arc::new(Config::from_value(c)),
            intent: None,
            flows: Arc::new(FlowStore::new(false)),
            audit: Arc::new(move |ev: &str, d: Value| l.lock().unwrap().push((ev.to_string(), d))),
            node_name: "Test node".into(),
        };
        Env { ctx, log, web, sh }
    }

    fn new() -> Env {
        Env::with(cfg_value(json!({})))
    }

    fn put(&self, url: &str, body: &str, ctype: &str) {
        self.web
            .answers
            .lock()
            .unwrap()
            .insert(url.into(), (200, body.as_bytes().to_vec(), ctype.into()));
    }

    fn calls(&self) -> Vec<String> {
        self.web
            .asked
            .lock()
            .unwrap()
            .iter()
            .map(|a| a.0.clone())
            .collect()
    }
}

fn req(
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    body: Vec<u8>,
    cookie: Option<&str>,
) -> Request {
    Request {
        method: method.into(),
        path: path.into(),
        query: query
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        body,
        client_ip: "203.0.113.5".into(),
        public_url: PUBLIC.into(),
        flow_cookie: cookie.map(String::from),
        ..Default::default()
    }
}

fn b64_json(s: &str) -> Value {
    serde_json::from_slice(&jose::b64d(s).unwrap()).unwrap()
}

fn cookie_of(r: &Response) -> String {
    let c = r.header("Set-Cookie").unwrap().split(';').next().unwrap();
    c.split_once('=').unwrap().1.to_string()
}

fn unquote(s: &str) -> String {
    crate::auth::methods::unquote_plus(s)
}

struct Begun {
    key: String,
    cookie: String,
    obj: Value,
    page: String,
    head: Value,
    sig: String,
}

fn begin(env: &Env, next: &str) -> Begun {
    let resp = openid4vp::start(
        &mut req("GET", openid4vp::START, &[("next", next)], vec![], None),
        &env.ctx,
    );
    assert_eq!(resp.status, 200);
    let page = String::from_utf8(resp.body.clone()).unwrap();
    let cookie = cookie_of(&resp);
    let href = page
        .split("href=\"openid4vp://")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .replace("&amp;", "&");
    let ru = href
        .split("request_uri=")
        .nth(1)
        .unwrap()
        .split('&')
        .next()
        .unwrap();
    let key = unquote(ru).rsplit('/').next().unwrap().to_string();
    let got = openid4vp::request(
        &mut req(
            "GET",
            &format!("{}{key}", openid4vp::REQUEST),
            &[],
            vec![],
            None,
        ),
        &env.ctx,
    );
    assert_eq!(
        (got.status, got.ctype.as_str()),
        (200, "application/oauth-authz-req+jwt")
    );
    let body = String::from_utf8(got.body).unwrap();
    let parts: Vec<&str> = body.split('.').collect();
    Begun {
        key,
        cookie,
        obj: b64_json(parts[1]),
        page,
        head: b64_json(parts[0]),
        sig: parts[2].to_string(),
    }
}

impl Begun {
    fn qid(&self, fmt: &str) -> String {
        qid(&self.obj, fmt)
    }

    fn nonce(&self) -> String {
        self.obj["nonce"].as_str().unwrap().to_string()
    }
}

fn qid(obj: &Value, fmt: &str) -> String {
    obj["dcql_query"]["credentials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|q| q["format"] == fmt)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string()
}

fn form(pairs: &[(&str, &str)]) -> Vec<u8> {
    pairs
        .iter()
        .map(|(k, v)| format!("{k}={}", quote(v, "")))
        .collect::<Vec<_>>()
        .join("&")
        .into_bytes()
}

async fn post(env: &Env, state: &str, vp_token: Value) -> Response {
    let body = form(&[("vp_token", &vp_token.to_string()), ("state", state)]);
    openid4vp::response(
        &env.sh,
        &mut req("POST", openid4vp::RESPONSE, &[], body, None),
        &env.ctx,
    )
    .await
}

fn status_of(env: &Env, key: &str, cookie: Option<&str>) -> (u16, Value) {
    let r = openid4vp::status(
        &mut req("GET", openid4vp::STATUS, &[("f", key)], vec![], cookie),
        &env.ctx,
    );
    (r.status, serde_json::from_slice(&r.body).unwrap())
}

fn state_of(env: &Env, key: &str, cookie: &str) -> Value {
    status_of(env, key, Some(cookie)).1
}

fn done(env: &Env, key: &str, cookie: Option<&str>) -> Outcome {
    openid4vp::done(
        &mut req("GET", openid4vp::DONE, &[("f", key)], vec![], cookie),
        &env.ctx,
    )
}

fn is_done(o: &Outcome) -> bool {
    matches!(o, Outcome::Done(_))
}

fn status_code(o: &Outcome) -> u16 {
    match o {
        Outcome::Response(r) => r.status,
        Outcome::Done(_) => 303,
    }
}

// -- builders -------------------------------------------------------------------------------------

fn sha_b64(s: &str) -> String {
    jose::b64e(ring::digest::digest(&ring::digest::SHA256, s.as_bytes()).as_ref())
}

/// (disclosure, its digest)
fn disclosure(arr: Value) -> (String, String) {
    let d = jose::b64e(arr.to_string().as_bytes());
    let h = sha_b64(&d);
    (d, h)
}

struct Sd {
    iss: String,
    exp: Option<i64>,
    extra: Value,
    typ: &'static str,
}

impl Default for Sd {
    fn default() -> Self {
        Sd {
            iss: SD_ISS.into(),
            exp: None,
            extra: json!({}),
            typ: "dc+sd-jwt",
        }
    }
}

/// An SD-JWT VC with `name` and `email` selectively disclosable, a nested address, and an array
/// with one disclosable element.
fn sd_credential_by(o: Sd, key: &PrivateKey) -> (String, Vec<String>) {
    let (name, dn) = disclosure(json!(["s1", "name", "Ada Lovelace"]));
    let (email, de) = disclosure(json!(["s2", "email", "ada@example.com"]));
    let (loc, dl) = disclosure(json!(["s3", "locality", "London"]));
    let (addr, da) = disclosure(json!(["s4", "address", {"_sd": [dl], "country": "UK"}]));
    let (nat, dnat) = disclosure(json!(["s5", "DE"]));
    let mut payload = json!({"iss": o.iss, "vct": VCT, "sub": "user-123", "iat": inow() - 10,
        "exp": o.exp.unwrap_or(inow() + 3600), "_sd_alg": "sha-256",
        "_sd": [dn, de, da, format!("decoy-{}", "a".repeat(37))],
        "nationalities": [{"...": dnat}, "FR"], "cnf": {"jwk": keys().sd_holder.jwk()}});
    payload
        .as_object_mut()
        .unwrap()
        .extend(o.extra.as_object().cloned().unwrap_or_default());
    let jwt = jws(&payload, key, "ES256", &json!({"typ": o.typ}));
    (jwt, vec![name, email, addr, loc, nat])
}

fn sd_credential(o: Sd) -> (String, Vec<String>) {
    sd_credential_by(o, &keys().sd_issuer)
}

struct Kb<'a> {
    aud: &'a str,
    iat: Option<i64>,
    holder: Option<&'a PrivateKey>,
    kb: bool,
}

impl Default for Kb<'_> {
    fn default() -> Self {
        Kb {
            aud: CLIENT_ID,
            iat: None,
            holder: None,
            kb: true,
        }
    }
}

fn sd_present_by(jwt: &str, discs: &[String], nonce: &str, o: Kb) -> String {
    let shown = format!(
        "{jwt}~{}",
        discs.iter().map(|d| format!("{d}~")).collect::<String>()
    );
    if !o.kb {
        return shown;
    }
    let kbp = json!({"iat": o.iat.unwrap_or(inow()), "nonce": nonce, "aud": o.aud, "sd_hash": sha_b64(&shown)});
    let holder = o.holder.unwrap_or(&keys().sd_holder);
    format!(
        "{shown}{}",
        jws(&kbp, holder, "ES256", &json!({"typ": "kb+jwt"}))
    )
}

fn sd_present(jwt: &str, discs: &[String], nonce: &str) -> String {
    sd_present_by(jwt, discs, nonce, Kb::default())
}

fn vc_jwt_by(subject: &str, exp: Option<i64>, status_entry: Option<Value>, kid: &str) -> String {
    let mut vcd = json!({"@context": [V1], "type": ["VerifiableCredential", "EmployeeCredential"],
        "credentialSubject": {"name": "Grace Hopper", "email": "grace@example.com"}});
    if let Some(e) = status_entry {
        vcd["credentialStatus"] = e;
    }
    let p = json!({"iss": WEB_DID, "sub": subject, "nbf": inow() - 10, "exp": exp.unwrap_or(inow() + 3600), "vc": vcd});
    jws(
        &p,
        &keys().web_issuer,
        "ES256",
        &json!({"kid": kid, "typ": "JWT"}),
    )
}

fn vc_jwt(subject: &str, exp: Option<i64>, status_entry: Option<Value>) -> String {
    vc_jwt_by(subject, exp, status_entry, &format!("{WEB_DID}#k1"))
}

fn vp_jwt(creds: Value, nonce: &str, aud: &str, v2: bool) -> String {
    let k = keys();
    let body = if v2 {
        json!({"@context": [V2], "type": ["VerifiablePresentation"], "holder": k.ed_holder_did,
               "verifiableCredential": creds, "nonce": nonce, "aud": aud, "iat": inow()})
    } else {
        json!({"iss": k.ed_holder_did, "aud": aud, "nonce": nonce, "iat": inow(),
               "vp": {"@context": [V1], "type": ["VerifiablePresentation"], "verifiableCredential": creds}})
    };
    jws(
        &body,
        &k.ed_holder,
        "EdDSA",
        &json!({"kid": k.ed_holder_vm}),
    )
}

fn token(q: &str, pres: Value) -> Value {
    let mut m = Map::new();
    m.insert(q.into(), json!([pres]));
    Value::Object(m)
}

async fn refused(env: &Env, b: &Begun, vp_token: Value, want: &str) -> String {
    let r = post(env, &b.key, vp_token).await;
    assert_eq!(r.status, 400, "{}", String::from_utf8_lossy(&r.body));
    let st = state_of(env, &b.key, &b.cookie);
    let e = st["error"].as_str().unwrap_or("").to_string();
    assert!(st["state"] == "failed" && e.contains(want), "{st}");
    assert!(!is_done(&done(env, &b.key, Some(&b.cookie))));
    e
}

async fn sd_verify(
    pres: &str,
    issuers: &[issuers::Issuer],
    sh: &Shared,
) -> VcResult<(issuers::Issuer, Map<String, Value>, String)> {
    sdjwt::verify(sh, &json!(pres), issuers, "n", CLIENT_ID, now()).await
}

fn bare() -> Arc<Shared> {
    Shared::new(Arc::new(Arc::new(Fake::default())))
}

// -- the formats, start to finish -----------------------------------------------------------------

#[tokio::test]
async fn sd_jwt_full_flow() {
    let env = Env::new();
    let b = begin(&env, "/chat/42");
    assert!(
        b.page.contains("<svg")
            && b.page.contains("Open wallet on this device")
            && b.page.contains("role=\"status\"")
    );
    assert_eq!(b.head, json!({"alg": "none", "typ": "oauth-authz-req+jwt"}));
    assert_eq!(b.sig, "");
    let o = &b.obj;
    assert_eq!(
        (o["client_id"].as_str(), o["response_uri"].as_str()),
        (Some(CLIENT_ID), Some(RESPONSE_URI))
    );
    assert_eq!(o["aud"], "https://self-issued.me/v2");
    assert_eq!(o["response_type"], "vp_token");
    assert_eq!(o["response_mode"], "direct_post");
    assert_eq!(o["state"], json!(b.key));
    assert!(b.nonce().len() >= 32);
    let dcql = &o["dcql_query"];
    let creds = dcql["credentials"].as_array().unwrap();
    let sdq = creds.iter().find(|q| q["format"] == "dc+sd-jwt").unwrap();
    assert_eq!(sdq["meta"], json!({"vct_values": [VCT]}));
    assert!(sdq["claims"]
        .as_array()
        .unwrap()
        .contains(&json!({"path": ["sub"], "id": "subject"})));
    let options: Vec<Value> = creds.iter().map(|q| json!([q["id"]])).collect();
    assert_eq!(dcql["credential_sets"][0]["options"], json!(options));
    assert_eq!(
        state_of(&env, &b.key, &b.cookie),
        json!({"state": "waiting"})
    );

    let (jwt, discs) = sd_credential(Sd::default());
    let r = post(
        &env,
        &b.key,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
    )
    .await;
    assert_eq!(
        (r.status, serde_json::from_slice::<Value>(&r.body).unwrap()),
        (200, json!({}))
    );
    assert_eq!(
        state_of(&env, &b.key, &b.cookie),
        json!({"state": "verified"})
    );
    let Outcome::Done(Done {
        identity: id, next, ..
    }) = done(&env, &b.key, Some(&b.cookie))
    else {
        panic!("not done")
    };
    assert_eq!(next, "/chat/42");
    assert_eq!(
        (id.provider.as_str(), id.key.as_str()),
        ("vc", "vc:https://issuer.example:user-123")
    );
    assert_eq!(
        (
            id.name.as_str(),
            id.email.as_str(),
            id.email_verified,
            id.auto_join
        ),
        ("Ada Lovelace", "ada@example.com", false, true)
    );
    assert_eq!(
        Value::Object(id.detail.clone()),
        json!({"issuer": SD_ISS, "type": VCT, "format": "dc+sd-jwt"})
    );
    let want = (
        "vc.verified".to_string(),
        json!({"key": id.key, "issuer": SD_ISS, "format": "dc+sd-jwt"}),
    );
    assert!(env.log.lock().unwrap().contains(&want));
    // done is single use
    let again = done(&env, &b.key, Some(&b.cookie));
    assert!(!is_done(&again) && status_code(&again) == 400);
}

#[tokio::test]
async fn sd_jwt_disclosures_are_put_back_recursively() {
    let sh = bare();
    let iss = load(&cfg()).unwrap();
    let (jwt, discs) = sd_credential(Sd::default());
    let (_, claims, _) = sd_verify(&sd_present_by(&jwt, &discs, "n", Kb::default()), &iss, &sh)
        .await
        .unwrap();
    assert_eq!(
        claims["address"],
        json!({"country": "UK", "locality": "London"})
    );
    assert_eq!(claims["nationalities"], json!(["DE", "FR"]));
    assert!(!claims.contains_key("_sd") && !claims.contains_key("_sd_alg"));
    // withholding a disclosure leaves the claim out instead of failing
    let (_, claims, _) = sd_verify(&sd_present(&jwt, &discs[..1], "n"), &iss, &sh)
        .await
        .unwrap();
    assert!(!claims.contains_key("email"));
    assert_eq!(claims["nationalities"], json!(["FR"]));
}

#[tokio::test]
async fn legacy_vc_sd_jwt_typ_accepted() {
    let (jwt, discs) = sd_credential(Sd {
        typ: "vc+sd-jwt",
        ..Sd::default()
    });
    let (issuer, _, _) = sd_verify(
        &sd_present(&jwt, &discs, "n"),
        &load(&cfg()).unwrap(),
        &bare(),
    )
    .await
    .unwrap();
    assert_eq!(issuer.id, SD_ISS);
}

fn status_list_jwt(env: &Env, url: &str, set: &[usize]) {
    let slc = json!({"@context": [V2], "id": url, "type": ["VerifiableCredential", "BitstringStatusListCredential"],
        "issuer": WEB_DID, "credentialSubject": {"id": format!("{url}#list"), "type": "BitstringStatusList",
        "statusPurpose": "revocation", "encodedList": status::encode_bitstring(set, BITS)}});
    let t = jws(
        &slc,
        &keys().web_issuer,
        "ES256",
        &json!({"kid": format!("{WEB_DID}#k1"), "typ": "vc+jwt"}),
    );
    env.put(url, &t, "application/vc+jwt");
}

#[tokio::test]
async fn jwt_vc_json_full_flow_with_did_web_and_bitstring_status() {
    let env = Env::new();
    let k = keys();
    let url = "https://issuer.example/status/1";
    status_list_jwt(&env, url, &[7]);
    let entry = json!({"id": format!("{url}#5"), "type": "BitstringStatusListEntry", "statusPurpose": "revocation",
                       "statusListIndex": "5", "statusListCredential": url});
    let b = begin(&env, "/chat/42");
    let vp = vp_jwt(
        json!([vc_jwt(&k.ed_holder_did, None, Some(entry.clone()))]),
        &b.nonce(),
        CLIENT_ID,
        false,
    );
    let r = post(&env, &b.key, token(&b.qid("jwt_vc_json"), json!(vp))).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let calls = env.calls();
    assert!(
        calls.contains(&url.to_string())
            && calls.contains(&"https://issuer.example/.well-known/did.json".into())
    );
    let Outcome::Done(d) = done(&env, &b.key, Some(&b.cookie)) else {
        panic!("not done")
    };
    assert_eq!(d.identity.key, format!("vc:{WEB_DID}:{}", k.ed_holder_did));
    assert_eq!(d.identity.name, "Grace Hopper");
    assert!(!d.identity.auto_join);
    assert_eq!(
        Value::Object(d.identity.detail),
        json!({"issuer": WEB_DID, "type": "EmployeeCredential", "format": "jwt_vc_json"})
    );

    // the same list with bit 5 set refuses
    status_list_jwt(&env, url, &[5]);
    let b = begin(&env, "/chat/42");
    let vp = vp_jwt(
        json!([vc_jwt(&k.ed_holder_did, None, Some(entry))]),
        &b.nonce(),
        CLIENT_ID,
        false,
    );
    refused(&env, &b, token(&b.qid("jwt_vc_json"), json!(vp)), "revoked").await;
}

#[tokio::test]
async fn jwt_vc_json_vcdm2_enveloped() {
    let env = Env::new();
    let k = keys();
    let cred = json!({"@context": [V2], "type": ["VerifiableCredential", "EmployeeCredential"], "issuer": WEB_DID,
        "validFrom": "2024-01-01T00:00:00Z", "credentialSubject": {"id": k.ed_holder_did, "name": "Grace Hopper"}});
    let inner = jws(
        &cred,
        &k.web_issuer,
        "ES256",
        &json!({"kid": format!("{WEB_DID}#k1"), "typ": "vc+jwt"}),
    );
    let env_cred = json!({"@context": [V2], "type": "EnvelopedVerifiableCredential",
                          "id": format!("data:application/vc+jwt,{inner}")});
    let b = begin(&env, "/chat");
    let vp = vp_jwt(json!([env_cred]), &b.nonce(), CLIENT_ID, true);
    assert_eq!(
        post(&env, &b.key, token(&b.qid("jwt_vc_json"), json!(vp)))
            .await
            .status,
        200
    );
    assert_eq!(state_of(&env, &b.key, &b.cookie)["state"], "verified");
}

// -- ldp_vc -------------------------------------------------------------------------------------

const EXAMPLES: &str = "https://www.w3.org/ns/credentials/examples/v2";

/// `doc` with a Data Integrity proof by `key` (Ed25519: eddsa-rdfc-2022, P-256: ecdsa-rdfc-2019).
fn di_sign(doc: Value, key: &PrivateKey, vm: &str, purpose: &str, extra: Value) -> Value {
    let suite = match key {
        PrivateKey::Ed25519(_) => "eddsa-rdfc-2022",
        _ => "ecdsa-rdfc-2019",
    };
    let mut proof = json!({"type": "DataIntegrityProof", "cryptosuite": suite,
        "created": "2025-01-01T00:00:00Z", "verificationMethod": vm, "proofPurpose": purpose});
    proof
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    let data =
        ldp::hash_data(doc.as_object().unwrap(), proof.as_object().unwrap(), "test").unwrap();
    proof["proofValue"] = json!(format!("z{}", dids::b58encode(&key.sign_bytes(&data))));
    let mut out = doc;
    out["proof"] = proof;
    out
}

#[derive(Default)]
struct Ld {
    context: Option<Value>,
    valid_until: Option<&'static str>,
    status: Option<Value>,
    subject: Option<String>,
    credential_subject: Option<Value>,
}

fn ld_credential(o: Ld) -> Value {
    let k = keys();
    let subject = o.subject.unwrap_or_else(|| k.ld_holder_did.clone());
    let mut doc = json!({"@context": o.context.unwrap_or(json!([V2, EXAMPLES])),
        "type": ["VerifiableCredential", "EmployeeCredential"], "issuer": k.ld_issuer_did,
        "validFrom": "2024-01-01T00:00:00Z",
        "credentialSubject": o.credential_subject.unwrap_or(
            json!({"id": subject, "name": "Katherine Johnson", "email": "kj@example.com"}))});
    if let Some(v) = o.valid_until {
        doc["validUntil"] = json!(v);
    }
    if let Some(s) = o.status {
        doc["credentialStatus"] = s;
    }
    di_sign(
        doc,
        &k.ld_issuer,
        &k.ld_issuer_vm,
        "assertionMethod",
        json!({}),
    )
}

fn ld_present(creds: Value, nonce: &str, domain: &str) -> Value {
    let k = keys();
    let vp = json!({"@context": [V2], "type": ["VerifiablePresentation"], "holder": k.ld_holder_did,
                    "verifiableCredential": creds});
    di_sign(
        vp,
        &k.ld_holder,
        &k.ld_holder_vm,
        "authentication",
        json!({"challenge": nonce, "domain": domain}),
    )
}

async fn ld_refused(env: &Env, cred: Value, want: &str) {
    let b = begin(env, "/chat");
    let vp = ld_present(json!([cred]), &b.nonce(), CLIENT_ID);
    refused(env, &b, token(&b.qid("ldp_vc"), vp), want).await;
}

#[tokio::test]
async fn ldp_vc_full_flow_eddsa_credential_ecdsa_presentation() {
    let env = Env::new();
    let k = keys();
    let b = begin(&env, "/chat");
    let q = b.obj["dcql_query"]["credentials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|q| q["format"] == "ldp_vc")
        .unwrap()
        .clone();
    assert_eq!(q["meta"], json!({"type_values": [["EmployeeCredential"]]}));
    assert_eq!(
        b.obj["client_metadata"]["vp_formats_supported"]["ldp_vc"]["cryptosuite_values"],
        json!(["eddsa-rdfc-2022", "ecdsa-rdfc-2019"])
    );
    let vp = ld_present(json!([ld_credential(Ld::default())]), &b.nonce(), CLIENT_ID);
    let r = post(&env, &b.key, token(q["id"].as_str().unwrap(), vp)).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let Outcome::Done(d) = done(&env, &b.key, Some(&b.cookie)) else {
        panic!("not done")
    };
    assert_eq!(
        d.identity.key,
        format!("vc:{}:{}", k.ld_issuer_did, k.ld_holder_did)
    );
    assert_eq!(
        (d.identity.name.as_str(), d.identity.email.as_str()),
        ("Katherine Johnson", "kj@example.com")
    );
    assert_eq!(d.identity.detail["format"], "ldp_vc");
}

// W3C vc-di-eddsa 1.0, Appendix B.1 (TestVectors/eddsa-rdfc-2022/signedDataInt.json), and the
// matching vc-di-ecdsa P-256 vector (TestVectors/ecdsa-rdfc-2019-p256/signedECDSAP256.json).
fn alumni(proof: Value) -> w3c::Obj {
    let doc = json!({
        "@context": [V2, EXAMPLES],
        "id": "urn:uuid:58172aac-d8ba-11ed-83dd-0b3aef56cc33",
        "type": ["VerifiableCredential", "AlumniCredential"],
        "name": "Alumni Credential",
        "description": "A minimum viable example of an Alumni Credential.",
        "issuer": "https://vc.example/issuers/5678",
        "validFrom": "2023-01-01T00:00:00Z",
        "credentialSubject": {"id": "did:example:abcdefgh", "alumniOf": "The School of Examples"},
        "proof": proof,
    });
    doc.as_object().unwrap().clone()
}

fn eddsa_proof() -> Value {
    json!({"type": "DataIntegrityProof", "cryptosuite": "eddsa-rdfc-2022", "created": "2023-02-24T23:36:38Z",
        "verificationMethod": "did:key:z6MkrJVnaZkeFzdQyMZu1cgjg7k1pZZ6pvBQ7XJPt4swbTQ2#z6MkrJVnaZkeFzdQyMZu1cgjg7k1pZZ6pvBQ7XJPt4swbTQ2",
        "proofPurpose": "assertionMethod",
        "proofValue": "z2YwC8z3ap7yx1nZYCg4L3j3ApHsF8kgPdSb5xoS1VR7vPG3F561B52hYnQF9iseabecm3ijx4K1FBTQsCZahKZme"})
}

#[tokio::test]
async fn w3c_eddsa_rdfc_2022_published_vector() {
    let sh = bare();
    let proof = eddsa_proof();
    let doc = alumni(proof.clone());
    // the spec's intermediate values: hash of the canonical proof options, then of the document
    assert_eq!(
        hex::encode(ldp::hash_data(&doc, proof.as_object().unwrap(), "vector").unwrap()),
        "bea7b7acfbad0126b135104024a5f1733e705108f42d59668b05c0c50004c6b0\
         517744132ae165a5349155bef0bb0cf2258fff99dfe1dbd914b938d775a36017"
    );
    // a holder-style check (did:key signer, no issuer) resolves nothing remote
    let (signer, _, _) = ldp::verify_proof(&sh, &doc, "assertionMethod", "vector", None, now())
        .await
        .unwrap();
    assert_eq!(
        signer,
        "did:key:z6MkrJVnaZkeFzdQyMZu1cgjg7k1pZZ6pvBQ7XJPt4swbTQ2"
    );
    let mut bad = doc.clone();
    bad["credentialSubject"]["alumniOf"] = json!("Another School");
    let e = ldp::verify_proof(&sh, &bad, "assertionMethod", "vector", None, now())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("does not verify"), "{e}");
}

#[tokio::test]
async fn w3c_ecdsa_rdfc_2019_p256_published_vector() {
    let proof = json!({"type": "DataIntegrityProof", "cryptosuite": "ecdsa-rdfc-2019", "created": "2023-02-24T23:36:38Z",
        "verificationMethod": "did:key:zDnaepBuvsQ8cpsWrVKw8fbpGpvPeNSjVPTWoq6cRqaYzBKVP#zDnaepBuvsQ8cpsWrVKw8fbpGpvPeNSjVPTWoq6cRqaYzBKVP",
        "proofPurpose": "assertionMethod",
        "proofValue": "zaHXrr7AQdydBk3ahpCDpWbxfLokDqmCToYm2dyWvpcFVyWooC2he63w1f7UNQoAMKdhaRtcnaE2KTo5o5vTCcfw"});
    let (signer, jwk, _) = ldp::verify_proof(
        &bare(),
        &alumni(proof),
        "assertionMethod",
        "vector",
        None,
        now(),
    )
    .await
    .unwrap();
    assert!(signer.starts_with("did:key:zDna") && jwk["crv"] == "P-256");
}

#[tokio::test]
async fn ldp_expired_and_bound_to_this_request() {
    let env = Env::new();
    ld_refused(
        &env,
        ld_credential(Ld {
            valid_until: Some("2024-06-01T00:00:00Z"),
            ..Ld::default()
        }),
        "expired",
    )
    .await;
    let b = begin(&env, "/chat");
    let vp = ld_present(json!([ld_credential(Ld::default())]), &b.nonce(), "evil");
    refused(&env, &b, token(&b.qid("ldp_vc"), vp), "domain").await;
    let b = begin(&env, "/chat");
    let vp = ld_present(json!([ld_credential(Ld::default())]), "stale", CLIENT_ID);
    refused(&env, &b, token(&b.qid("ldp_vc"), vp), "challenge").await;
    ld_refused(
        &env,
        ld_credential(Ld {
            subject: Some("did:example:bob".into()),
            ..Ld::default()
        }),
        "belongs to someone else",
    )
    .await;
    // a signed field changed after signing
    let mut cred = ld_credential(Ld::default());
    cred["credentialSubject"]["name"] = json!("Mallory");
    ld_refused(
        &env,
        cred,
        "credential's Data Integrity proof does not verify",
    )
    .await;
}

#[tokio::test]
async fn ldp_bitstring_status_revoked_and_unreachable() {
    let env = Env::new();
    let k = keys();
    let url = "https://issuer.example/ld-status";
    let slc = json!({"@context": [V2], "id": url, "type": ["VerifiableCredential", "BitstringStatusListCredential"],
        "issuer": k.ld_issuer_did, "validFrom": "2024-01-01T00:00:00Z",
        "credentialSubject": {"id": format!("{url}#list"), "type": "BitstringStatusList", "statusPurpose": "revocation",
                              "encodedList": status::encode_bitstring(&[9], BITS)}});
    let signed = di_sign(
        slc,
        &k.ld_issuer,
        &k.ld_issuer_vm,
        "assertionMethod",
        json!({}),
    );
    env.put(url, &signed.to_string(), "application/vc+ld+json");
    let entry = |i: &str, u: &str| {
        json!({"type": "BitstringStatusListEntry", "statusPurpose": "revocation", "statusListIndex": i,
               "statusListCredential": u})
    };
    let b = begin(&env, "/chat");
    let vp = ld_present(
        json!([ld_credential(Ld {
            status: Some(entry("8", url)),
            ..Ld::default()
        })]),
        &b.nonce(),
        CLIENT_ID,
    );
    let r = post(&env, &b.key, token(&b.qid("ldp_vc"), vp)).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    ld_refused(
        &env,
        ld_credential(Ld {
            status: Some(entry("9", url)),
            ..Ld::default()
        }),
        "revoked",
    )
    .await;
    ld_refused(
        &env,
        ld_credential(Ld {
            status: Some(entry("1", "https://issuer.example/gone")),
            ..Ld::default()
        }),
        "cannot be fetched",
    )
    .await;
}

#[tokio::test]
async fn unknown_and_pinned_jsonld_contexts() {
    let url = "https://contexts.example/employee/v1";
    let pinned =
        json!({url: {"@context": {"employeeId": "https://contexts.example/vocab#employeeId"}}});
    let subject =
        json!({"id": keys().ld_holder_did, "name": "Katherine Johnson", "employeeId": "E-7"});
    let signing = Config::from_value(cfg_value(json!({"contexts": pinned})));
    // the presentation embeds the credential, so signing it needs the context too
    let present = |nonce: String| {
        let subject = subject.clone();
        ldp::with_contexts(&signing, async move {
            let cred = ld_credential(Ld {
                context: Some(json!([V2, EXAMPLES, url])),
                credential_subject: Some(subject),
                ..Ld::default()
            });
            ld_present(json!([cred]), &nonce, CLIENT_ID)
        })
    };

    // the issuer had the context; this node does not
    let env = Env::new();
    let b = begin(&env, "/chat");
    let vp = present(b.nonce()).await;
    refused(
        &env,
        &b,
        token(&b.qid("ldp_vc"), vp),
        &format!("{url}, which this node does not carry"),
    )
    .await;
    assert!(!env.calls().contains(&url.to_string()));

    // pinned in the config: used, and still never fetched
    let env = Env::with(cfg_value(json!({"contexts": pinned})));
    let b = begin(&env, "/chat");
    let vp = present(b.nonce()).await;
    let r = post(&env, &b.key, token(&b.qid("ldp_vc"), vp)).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert!(!env.calls().contains(&url.to_string()));
}

#[test]
fn undefined_term_refused_in_safe_mode() {
    let doc = json!({"@context": [V1], "type": ["VerifiableCredential"], "issuer": keys().ld_issuer_did,
        "issuanceDate": "2024-01-01T00:00:00Z",
        "credentialSubject": {"id": keys().ld_holder_did, "role": "admin"}});
    let e = ldp::canonize(doc.as_object().unwrap(), "credential").unwrap_err();
    assert_eq!(
        e.to_string(),
        "the credential has a property 'role' that no context defines"
    );
}

#[tokio::test]
async fn ldp_keys_outside_did_key_or_the_issuer_are_refused_before_any_fetch() {
    let env = Env::new();
    let k = keys();
    // a did:web holder key would have the verifier fetch any host
    let holder = "did:web:127.0.0.1%3A8443:x";
    let vp = json!({"@context": [V2], "type": ["VerifiablePresentation"],
        "proof": {"type": "DataIntegrityProof", "cryptosuite": "eddsa-rdfc-2022",
                  "proofPurpose": "authentication", "verificationMethod": format!("{holder}#k"),
                  "challenge": "n", "domain": CLIENT_ID, "proofValue": "z1"}});
    let e = ldp::verify_ldp_vp(&env.sh, &vp, &[], "n", CLIENT_ID, now())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("did:key or did:jwk"), "{e}");
    // a credential's verificationMethod from another DID than the trusted issuer's
    let foreign = "did:web:10.0.0.5%3A6379:x";
    let issuer =
        parse(&json!({"id": WEB_DID, "formats": ["ldp_vc"], "types": ["EmployeeCredential"]}))
            .unwrap();
    let doc = json!({"@context": [V2, EXAMPLES], "type": ["VerifiableCredential", "EmployeeCredential"],
        "issuer": WEB_DID, "validFrom": "2024-01-01T00:00:00Z",
        "credentialSubject": {"id": k.ld_holder_did}});
    let cred = di_sign(
        doc,
        &k.ld_issuer,
        &format!("{foreign}#k"),
        "assertionMethod",
        json!({}),
    );
    let e = ldp::verify_proof(
        &env.sh,
        cred.as_object().unwrap(),
        "assertionMethod",
        "credential",
        Some(&issuer),
        now(),
    )
    .await
    .unwrap_err();
    assert!(e.to_string().contains("not of the issuer"), "{e}");
    assert!(!env.calls().iter().any(|u| u.contains("10.0.0.5")));
}

// -- refusals -------------------------------------------------------------------------------------

#[tokio::test]
async fn untrusted_issuer() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let other = PrivateKey::es256();
    let (jwt, discs) = sd_credential_by(
        Sd {
            iss: "https://evil.example".into(),
            ..Sd::default()
        },
        &other,
    );
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
        "issued by https://evil.example, which this node does not trust",
    )
    .await;
}

#[tokio::test]
async fn trusted_issuer_with_wrong_key() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential_by(Sd::default(), &PrivateKey::es256());
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
        "signature",
    )
    .await;
}

#[tokio::test]
async fn tampered_disclosure() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd::default());
    let (forged, _) = disclosure(json!(["s2", "email", "mallory@example.com"]));
    let pres = sd_present(&jwt, &[discs[0].clone(), forged], &b.nonce());
    refused(
        &env,
        &b,
        token(&b.qid("dc+sd-jwt"), json!(pres)),
        "not signed by the issuer",
    )
    .await;
}

#[tokio::test]
async fn missing_kb_jwt() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd::default());
    let pres = sd_present_by(
        &jwt,
        &discs,
        &b.nonce(),
        Kb {
            kb: false,
            ..Kb::default()
        },
    );
    refused(
        &env,
        &b,
        token(&b.qid("dc+sd-jwt"), json!(pres)),
        "no Key Binding JWT",
    )
    .await;
}

#[tokio::test]
async fn kb_jwt_wrong_nonce_or_aud() {
    let env = Env::new();
    let (jwt, discs) = sd_credential(Sd::default());
    let b = begin(&env, "/chat");
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, "another-nonce")),
        ),
        "nonce",
    )
    .await;
    let b = begin(&env, "/chat");
    let pres = sd_present_by(
        &jwt,
        &discs,
        &b.nonce(),
        Kb {
            aud: "x509_san_dns:evil",
            ..Kb::default()
        },
    );
    refused(&env, &b, token(&b.qid("dc+sd-jwt"), json!(pres)), "aud").await;
}

#[tokio::test]
async fn kb_jwt_stale_or_wrong_key() {
    let sh = bare();
    let iss = load(&cfg()).unwrap();
    let (jwt, discs) = sd_credential(Sd::default());
    let stale = sd_present_by(
        &jwt,
        &discs,
        "n",
        Kb {
            iat: Some(inow() - 3600),
            ..Kb::default()
        },
    );
    assert!(sd_verify(&stale, &iss, &sh)
        .await
        .unwrap_err()
        .to_string()
        .contains("not recent"));
    let other = PrivateKey::es256();
    let wrong = sd_present_by(
        &jwt,
        &discs,
        "n",
        Kb {
            holder: Some(&other),
            ..Kb::default()
        },
    );
    assert!(sd_verify(&wrong, &iss, &sh)
        .await
        .unwrap_err()
        .to_string()
        .contains("Key Binding JWT's signature"));
}

#[tokio::test]
async fn kb_jwt_iat_that_is_not_a_number_is_not_recent() {
    let sh = bare();
    let iss = load(&cfg()).unwrap();
    let (jwt, discs) = sd_credential(Sd::default());
    let shown = sd_present_by(
        &jwt,
        &discs,
        "n",
        Kb {
            kb: false,
            ..Kb::default()
        },
    );
    for iat in [json!("now"), json!(null), json!(1e300)] {
        let kbp = json!({"iat": iat, "nonce": "n", "aud": CLIENT_ID, "sd_hash": sha_b64(&shown)});
        let pres = format!(
            "{shown}{}",
            jws(&kbp, &keys().sd_holder, "ES256", &json!({"typ": "kb+jwt"}))
        );
        let e = sd_verify(&pres, &iss, &sh).await.unwrap_err().to_string();
        assert!(e.contains("not recent"), "{iat}: {e}");
    }
}

#[tokio::test]
async fn a_long_base58_value_is_refused_before_decoding() {
    // Base58 decoding is quadratic, and did:key ids and proofValues are read before anyone is
    // trusted, so a long one is refused at once, not decoded.
    let sh = bare();
    let long = format!("did:key:z{}", "2".repeat(100_000));
    assert!(dids::resolve(&sh, &long, None)
        .await
        .unwrap_err()
        .to_string()
        .contains("at most"));
    let mb = format!("z{}", "2".repeat(100_000));
    assert!(dids::multibase_decode(&mb)
        .unwrap_err()
        .to_string()
        .contains("at most"));
    let k = keys();
    assert_eq!(
        dids::resolve(&sh, &k.ed_holder_did, None).await.unwrap().0,
        k.ed_holder_did
    );
    assert_eq!(
        dids::resolve(&sh, &k.p256_did, None).await.unwrap().0,
        k.p256_did
    );
    // base64url is linear: no cap
    assert_eq!(
        dids::multibase_decode(&format!("u{}", "A".repeat(100_000)))
            .unwrap()
            .len(),
        75_000
    );
}

#[tokio::test]
async fn replayed_response() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd::default());
    let pres = sd_present(&jwt, &discs, &b.nonce());
    let t = token(&b.qid("dc+sd-jwt"), json!(pres));
    assert_eq!(post(&env, &b.key, t.clone()).await.status, 200);
    let second = post(&env, &b.key, t).await;
    assert_eq!(second.status, 400);
    assert!(String::from_utf8_lossy(&second.body).contains("already answered"));
    assert_eq!(
        state_of(&env, &b.key, &b.cookie),
        json!({"state": "verified"})
    );
    // nor does a presentation made for one sign-in work for another
    let b2 = begin(&env, "/chat");
    refused(&env, &b2, token(&b2.qid("dc+sd-jwt"), json!(pres)), "nonce").await;
}

#[tokio::test]
async fn expired_credentials() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd {
        exp: Some(inow() - 3600),
        ..Sd::default()
    });
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
        "expired",
    )
    .await;
    let b = begin(&env, "/chat");
    let cred = vc_jwt(&keys().ed_holder_did, Some(inow() - 3600), None);
    let vp = vp_jwt(json!([cred]), &b.nonce(), CLIENT_ID, false);
    refused(&env, &b, token(&b.qid("jwt_vc_json"), json!(vp)), "expired").await;
}

fn token_status_list(env: &Env, values: &[u8], key: &PrivateKey) -> Value {
    let uri = "https://issuer.example/statuslists/1";
    let t = jws(
        &json!({"sub": uri, "iss": SD_ISS, "iat": inow(), "exp": inow() + 600,
                "status_list": {"bits": 2, "lst": status::encode_token_list(values, 2)}}),
        key,
        "ES256",
        &json!({"typ": "statuslist+jwt"}),
    );
    env.put(uri, &t, "application/statuslist+jwt");
    json!({"status_list": {"idx": 3, "uri": uri}})
}

#[tokio::test]
async fn token_status_list_valid_revoked_and_suspended() {
    let env = Env::new();
    let st = token_status_list(&env, &[0, 1, 2, 0], &keys().sd_issuer);
    let (jwt, discs) = sd_credential(Sd {
        extra: json!({"status": st}),
        ..Sd::default()
    });
    let b = begin(&env, "/chat");
    let ok = post(
        &env,
        &b.key,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
    )
    .await;
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));
    for (v, want) in [(1, "revoked"), (2, "suspended")] {
        token_status_list(&env, &[0, 0, 0, v], &keys().sd_issuer);
        let b = begin(&env, "/chat");
        refused(
            &env,
            &b,
            token(
                &b.qid("dc+sd-jwt"),
                json!(sd_present(&jwt, &discs, &b.nonce())),
            ),
            want,
        )
        .await;
    }
}

#[tokio::test]
async fn status_list_signed_by_someone_else() {
    let env = Env::new();
    let st = token_status_list(&env, &[0, 0, 0, 0], &PrivateKey::es256());
    let (jwt, discs) = sd_credential(Sd {
        extra: json!({"status": st}),
        ..Sd::default()
    });
    let b = begin(&env, "/chat");
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
        "status list",
    )
    .await;
}

#[tokio::test]
async fn unreachable_status_list_fails_closed() {
    let env = Env::new();
    let st = json!({"status_list": {"idx": 0, "uri": "https://issuer.example/gone"}});
    let (jwt, discs) = sd_credential(Sd {
        extra: json!({"status": st}),
        ..Sd::default()
    });
    let b = begin(&env, "/chat");
    refused(
        &env,
        &b,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
        "cannot be fetched",
    )
    .await;
    let entry = json!({"type": "BitstringStatusListEntry", "statusPurpose": "revocation", "statusListIndex": "1",
                       "statusListCredential": "https://issuer.example/gone"});
    let b = begin(&env, "/chat");
    let vp = vp_jwt(
        json!([vc_jwt(&keys().ed_holder_did, None, Some(entry))]),
        &b.nonce(),
        CLIENT_ID,
        false,
    );
    refused(
        &env,
        &b,
        token(&b.qid("jwt_vc_json"), json!(vp)),
        "cannot be fetched",
    )
    .await;
}

#[tokio::test]
async fn jwt_vc_holder_must_be_subject_and_aud_must_match() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let vp = vp_jwt(
        json!([vc_jwt("did:example:bob", None, None)]),
        &b.nonce(),
        CLIENT_ID,
        false,
    );
    refused(
        &env,
        &b,
        token(&b.qid("jwt_vc_json"), json!(vp)),
        "belongs to someone else",
    )
    .await;
    let b = begin(&env, "/chat");
    let vp = vp_jwt(
        json!([vc_jwt(&keys().ed_holder_did, None, None)]),
        &b.nonce(),
        "someone-else",
        false,
    );
    refused(&env, &b, token(&b.qid("jwt_vc_json"), json!(vp)), "aud").await;
}

#[tokio::test]
async fn unasked_query_id_and_wallet_error() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    refused(&env, &b, json!({"made_up": ["x~y~"]}), "did not ask for").await;
    let b = begin(&env, "/chat");
    let body = form(&[
        ("error", "access_denied"),
        ("error_description", "user declined"),
        ("state", &b.key),
    ]);
    let r = openid4vp::response(
        &env.sh,
        &mut req("POST", openid4vp::RESPONSE, &[], body, None),
        &env.ctx,
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(state_of(&env, &b.key, &b.cookie)["error"]
        .as_str()
        .unwrap()
        .contains("user declined"));
}

#[tokio::test]
async fn status_and_done_from_another_browser() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd::default());
    let r = post(
        &env,
        &b.key,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
    )
    .await;
    assert_eq!(r.status, 200);
    let other = "x".repeat(43);
    let (code, st) = status_of(&env, &b.key, Some(&other));
    assert_eq!((code, st["state"].as_str()), (404, Some("failed")));
    assert!(!is_done(&done(&env, &b.key, Some(&other))));
    assert!(!is_done(&done(&env, &b.key, None)));
    // the browser that started it is not affected
    assert!(is_done(&done(&env, &b.key, Some(&b.cookie))));
}

#[test]
fn done_before_the_wallet_answers_keeps_the_flow() {
    let env = Env::new();
    let b = begin(&env, "/chat");
    assert_eq!(status_code(&done(&env, &b.key, Some(&b.cookie))), 409);
    assert_eq!(
        state_of(&env, &b.key, &b.cookie),
        json!({"state": "waiting"})
    );
}

// -- the request object ---------------------------------------------------------------------------

/// A self-signed P-256 certificate for `host`, written as cert.pem and key.pem; and its key.
fn tls_cert(dir: &std::path::Path, host: &str) -> (String, String, PrivateKey) {
    let kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let cert = rcgen::CertificateParams::new(vec![host.into()])
        .unwrap()
        .self_signed(&kp)
        .unwrap();
    let (cp, kpath) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&cp, cert.pem()).unwrap();
    std::fs::write(&kpath, kp.serialize_pem()).unwrap();
    (
        cp.display().to_string(),
        kpath.display().to_string(),
        es256_of(&kp),
    )
}

fn es256_of(kp: &rcgen::KeyPair) -> PrivateKey {
    let alg = &ring::signature::ECDSA_P256_SHA256_FIXED_SIGNING;
    let rng = ring::rand::SystemRandom::new();
    PrivateKey::Es256(
        ring::signature::EcdsaKeyPair::from_pkcs8(alg, &kp.serialize_der(), &rng).unwrap(),
    )
}

#[tokio::test]
async fn x509_san_dns_signed_request_object() {
    let dir = tempfile::tempdir().unwrap();
    let (cp, kp, key) = tls_cert(dir.path(), "brahma.example.com");
    let mut c = cfg_value(json!({}));
    c["tls_cert"] = json!(cp);
    c["tls_key"] = json!(kp);
    let env = Env::with(c);
    let resp = openid4vp::start(
        &mut req("GET", openid4vp::START, &[], vec![], None),
        &env.ctx,
    );
    let page = String::from_utf8(resp.body.clone()).unwrap();
    assert!(
        page.contains("client_id=x509_san_dns%3Abrahma.example.com"),
        "{page}"
    );
    let k = page.split("request%2F").nth(1).unwrap();
    let k: String = k
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let body = form(&[("wallet_nonce", "wn-1"), ("wallet_metadata", "{}")]);
    let got = openid4vp::request(
        &mut req(
            "POST",
            &format!("{}{k}", openid4vp::REQUEST),
            &[],
            body,
            None,
        ),
        &env.ctx,
    );
    let tok = String::from_utf8(got.body).unwrap();
    let (header, payload) = jose::verify(&tok, KeySource::Jwk(&key.jwk()), &["ES256"]).unwrap();
    assert_eq!(header["typ"], "oauth-authz-req+jwt");
    assert_eq!(header["x5c"].as_array().unwrap().len(), 1);
    assert_eq!(payload["client_id"], "x509_san_dns:brahma.example.com");
    assert_eq!(payload["wallet_nonce"], "wn-1");
    // a wallet then binds its proof to that client_id
    let payload = Value::Object(payload);
    let (jwt, discs) = sd_credential(Sd::default());
    let nonce = payload["nonce"].as_str().unwrap();
    let pres = sd_present_by(
        &jwt,
        &discs,
        nonce,
        Kb {
            aud: "x509_san_dns:brahma.example.com",
            ..Kb::default()
        },
    );
    let r = post(&env, &k, token(&qid(&payload, "dc+sd-jwt"), json!(pres))).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(state_of(&env, &k, &cookie_of(&resp))["state"], "verified");
}

#[test]
fn certificate_for_another_host_falls_back_to_redirect_uri() {
    let dir = tempfile::tempdir().unwrap();
    let (cp, kp, _) = tls_cert(dir.path(), "other.example.com");
    let mut c = cfg_value(json!({}));
    c["tls_cert"] = json!(cp);
    c["tls_key"] = json!(kp);
    assert_eq!(
        client_identity(&Config::from_value(c.clone()), PUBLIC).unwrap(),
        (CLIENT_ID.to_string(), "redirect_uri")
    );
    c["vc"]["client_id_prefix"] = json!("x509_san_dns");
    let e = client_identity(&Config::from_value(c), PUBLIC).unwrap_err();
    assert!(e.to_string().contains("does not name"), "{e}");
}

#[tokio::test]
async fn request_uri_unknown_or_used() {
    let env = Env::new();
    let nope = openid4vp::request(
        &mut req("GET", "/auth/vc/request/nope", &[], vec![], None),
        &env.ctx,
    );
    assert_eq!(nope.status, 404);
    let b = begin(&env, "/chat");
    let (jwt, discs) = sd_credential(Sd::default());
    post(
        &env,
        &b.key,
        token(
            &b.qid("dc+sd-jwt"),
            json!(sd_present(&jwt, &discs, &b.nonce())),
        ),
    )
    .await;
    let used = openid4vp::request(
        &mut req(
            "GET",
            &format!("/auth/vc/request/{}", b.key),
            &[],
            vec![],
            None,
        ),
        &env.ctx,
    );
    assert_eq!(used.status, 404);
}

// -- issuer keys ----------------------------------------------------------------------------------

#[tokio::test]
async fn issuer_keys_from_jwt_vc_issuer_metadata() {
    let env = Env::new();
    let iss = "https://meta.example/tenant/7";
    let k = PrivateKey::es256();
    let mut jwk = k.jwk();
    jwk["kid"] = json!("k1");
    env.web.json(
        "https://meta.example/.well-known/jwt-vc-issuer/tenant/7",
        200,
        json!({"issuer": iss, "jwks": {"keys": [jwk]}}),
    );
    let c = Config::from_value(
        json!({"vc": {"issuers": [{"id": iss, "formats": ["dc+sd-jwt"], "types": [VCT]}]}}),
    );
    let (jwt, discs) = sd_credential_by(
        Sd {
            iss: iss.into(),
            ..Sd::default()
        },
        &k,
    );
    let (issuer, claims, _) =
        sd_verify(&sd_present(&jwt, &discs, "n"), &load(&c).unwrap(), &env.sh)
            .await
            .unwrap();
    assert_eq!(issuer.id, iss);
    assert_eq!(claims["sub"], "user-123");
}

#[tokio::test]
async fn issuer_x5c_chain_to_configured_root() {
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, IsCa, KeyPair, PKCS_ECDSA_P256_SHA256,
    };
    let root_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
    let mut rp = CertificateParams::new(vec![]).unwrap();
    rp.distinguished_name.push(DnType::CommonName, "Test Root");
    rp.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let root = rp.self_signed(&root_kp).unwrap();
    let leaf_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
    let mut lp = CertificateParams::new(vec!["x5c.example".into()]).unwrap();
    lp.distinguished_name.push(DnType::CommonName, "issuer");
    let leaf = lp.signed_by(&leaf_kp, &root, &root_kp).unwrap();
    use base64::Engine as _;
    let x5c = vec![base64::engine::general_purpose::STANDARD.encode(leaf.der())];
    let c = Config::from_value(
        json!({"vc": {"issuers": [{"id": "https://x5c.example", "formats": ["dc+sd-jwt"],
        "types": [VCT], "x5c_roots": [root.pem()]}]}}),
    );
    let iss = load(&c).unwrap();
    let sh = bare();
    let payload = json!({"iss": "https://x5c.example", "vct": VCT, "sub": "u1", "cnf": {"jwk": keys().sd_holder.jwk()}});
    let leaf_key = es256_of(&leaf_kp);
    let good = jws(
        &payload,
        &leaf_key,
        "ES256",
        &json!({"typ": "dc+sd-jwt", "x5c": x5c}),
    );
    assert_eq!(
        sd_verify(&sd_present(&good, &[], "n"), &iss, &sh)
            .await
            .unwrap()
            .0
            .id,
        "https://x5c.example"
    );
    let bad = jws(
        &payload,
        &PrivateKey::es256(),
        "ES256",
        &json!({"typ": "dc+sd-jwt", "x5c": x5c}),
    );
    let e = sd_verify(&sd_present(&bad, &[], "n"), &iss, &sh)
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("signature"), "{e}");
    let none = jws(&payload, &leaf_key, "ES256", &json!({"typ": "dc+sd-jwt"}));
    let e = sd_verify(&sd_present(&none, &[], "n"), &iss, &sh)
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("carries none"), "{e}");
    // a leaf the root did not sign is refused too
    let other_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
    let selfsigned = CertificateParams::new(vec!["x5c.example".into()])
        .unwrap()
        .self_signed(&other_kp)
        .unwrap();
    let x5c = vec![base64::engine::general_purpose::STANDARD.encode(selfsigned.der())];
    let rogue = jws(
        &payload,
        &es256_of(&other_kp),
        "ES256",
        &json!({"typ": "dc+sd-jwt", "x5c": x5c}),
    );
    assert!(sd_verify(&sd_present(&rogue, &[], "n"), &iss, &sh)
        .await
        .is_err());
}

#[tokio::test]
async fn did_methods() {
    let env = Env::new();
    let k = keys();
    assert_eq!(
        dids::resolve(&env.sh, &k.ed_holder_vm, None)
            .await
            .unwrap()
            .1,
        k.ed_holder.jwk()
    );
    assert_eq!(
        dids::resolve(&env.sh, &k.p256_did, None).await.unwrap().1,
        k.p256.jwk()
    );
    let jwk = k.ed_holder.jwk();
    let did = format!("did:jwk:{}", jose::b64e(jwk.to_string().as_bytes()));
    assert_eq!(
        dids::resolve(&env.sh, &format!("{did}#0"), None)
            .await
            .unwrap(),
        (did, jwk)
    );
    let e = dids::resolve(&env.sh, "did:ion:abc#k", None)
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("not supported"), "{e}");
    let vm = format!("{WEB_DID}#k1");
    assert_eq!(
        dids::resolve(&env.sh, &vm, Some("assertionMethod"))
            .await
            .unwrap()
            .1,
        k.web_issuer.jwk()
    );
    let e = dids::resolve(&env.sh, &vm, Some("authentication"))
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("not listed under authentication"), "{e}");
    // multikeys go both ways
    for key in [&k.ed_holder, &k.p256] {
        let mb = dids::jwk_to_multikey(&key.jwk()).unwrap();
        assert_eq!(dids::multikey_to_jwk(&mb).unwrap(), key.jwk());
    }
}

// -- config, method, page -------------------------------------------------------------------------

#[test]
fn method_and_config_validation() {
    let sh = bare();
    let m = methods(&cfg(), &sh);
    assert_eq!(m.len(), 1);
    let m = &m[0];
    assert_eq!(
        (m.id(), m.kind(), m.edition(), m.start().as_str()),
        ("vc", "wallet", "enterprise", "/auth/vc/start")
    );
    let routes = m.routes();
    for r in [
        ("POST", "/auth/vc/response"),
        ("GET", "/auth/vc/request/"),
        ("POST", "/auth/vc/request/"),
    ] {
        assert!(routes.contains(&(r.0, r.1.to_string())), "{r:?}");
    }
    assert!(methods(&Config::from_value(json!({"vc": {"issuers": []}})), &sh).is_empty());
    assert!(methods(&Config::from_value(json!({})), &sh).is_empty());
    // set up but wrong: the button shows, and the start page says why
    assert_eq!(
        methods(
            &Config::from_value(json!({"vc": {"issuers": [{"id": SD_ISS}]}})),
            &sh
        )
        .len(),
        1
    );
    let e = parse(&json!({"id": SD_ISS, "formats": ["dc+sd-jwt"]})).unwrap_err();
    assert!(e.to_string().contains("needs at least one vct"), "{e}");
}

#[test]
fn page_is_accessible_and_csp_clean() {
    let env = Env::new();
    let resp = openid4vp::start(
        &mut req(
            "GET",
            openid4vp::START,
            &[("next", "//evil.example")],
            vec![],
            None,
        ),
        &env.ctx,
    );
    let page = String::from_utf8(resp.body.clone()).unwrap();
    let csp = resp.header("Content-Security-Policy").unwrap();
    let nonce = csp
        .split("'nonce-")
        .nth(1)
        .unwrap()
        .split('\'')
        .next()
        .unwrap();
    assert!(page.contains(&format!("<script nonce=\"{nonce}\">")));
    assert!(!page.contains("style=") && !page.contains("onclick"));
    assert!(
        page.contains("viewBox") && page.contains("#000") && page.contains("#fff"),
        "{page}"
    );
    assert!(page.contains("<title>QR code for your wallet</title>") && page.contains("1500"));
    let key = page.split("request%2F").nth(1).unwrap();
    let key: String = key
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    assert_eq!(
        env.ctx.flow_unbound("vc", &key, false).unwrap()["next"],
        "/chat"
    ); // an off-site next is dropped
}

#[tokio::test]
async fn a_holder_key_never_makes_the_verifier_fetch() {
    // The holder's proof is checked before any issuer is trusted, so a did:web holder key (any
    // host, any port) would have the verifier fetch it for a caller nobody has checked.
    let env = Env::new();
    let holder = "did:web:127.0.0.1%3A8443:x";
    let vp = jws(
        &json!({"nonce": "n", "aud": CLIENT_ID}),
        &keys().sd_holder,
        "ES256",
        &json!({"kid": format!("{holder}#k")}),
    );
    let e = w3c::verify_jwt_vp(&env.sh, &json!(vp), &[], "n", CLIENT_ID, now())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("did:key or did:jwk"), "{e}");
    assert!(env.calls().is_empty());
}

#[tokio::test]
async fn a_key_outside_the_trusted_issuers_did_is_refused_before_any_fetch() {
    // A credential's kid is the presenter's choice; a key of another DID than the trusted
    // issuer's must be refused before it is resolved, or a did:web there (any host, any port)
    // has the verifier fetch it.
    let env = Env::new();
    let issuers = load(&cfg()).unwrap();
    let web_issuer = issuers.iter().find(|i| i.id == WEB_DID).unwrap();
    let foreign = vc_jwt_by(
        &keys().ed_holder_did,
        None,
        None,
        "did:web:10.0.0.5%3A6379:x#k1",
    );
    let e = verify_issued(&env.sh, &foreign, web_issuer, "credential", now())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("not of the issuer"), "{e}");
    assert!(!env.calls().iter().any(|u| u.contains("10.0.0.5")));
    // its own key still works
    assert!(verify_issued(
        &env.sh,
        &vc_jwt(&keys().ed_holder_did, None, None),
        web_issuer,
        "credential",
        now()
    )
    .await
    .is_ok());
}

#[test]
fn status_lists_decode_what_they_encode() {
    let z = status::encode_token_list(&[0, 1, 2, 3, 0], 2);
    let raw = status::inflate(&jose::b64d(&z).unwrap(), false).unwrap();
    assert_eq!(raw, vec![0b1110_0100, 0]);
    let g = status::encode_bitstring(&[0, 9], BITS);
    let g = g.strip_prefix('u').unwrap(); // multibase base64url
    let raw = status::inflate(&jose::b64d(g).unwrap(), true).unwrap();
    assert_eq!((raw.len(), raw[0], raw[1]), (BITS / 8, 0x80, 0x40));
    let mut bad = jose::b64d(g).unwrap();
    let n = bad.len();
    bad[n - 5] ^= 1; // the CRC no longer matches
    assert!(status::inflate(&bad, true).is_err());
}

#[test]
fn repr_matches_python() {
    assert_eq!(repr(None), "None");
    assert_eq!(repr(Some(&json!("a'b"))), "'a\\'b'");
    assert_eq!(repr(Some(&json!(true))), "True");
    assert_eq!(repr(Some(&json!([1]))), "[1]");
}

#[test]
fn dates_with_bad_offsets_are_refused_not_panics() {
    use super::w3c::when;
    let base = when(Some(&json!("2026-01-02T03:04:05Z")), "d").unwrap();
    assert_eq!(
        when(Some(&json!("2026-01-02T03:04:05+01:30")), "d").unwrap(),
        base - 5400.0
    );
    assert_eq!(
        when(Some(&json!("2026-01-02T03:04:05-23:59")), "d").unwrap(),
        base + 86340.0
    );
    for bad in [
        "2026-01-02T03:04:05+1é:3",
        "2026-01-02T03:04:05+0é:0",
        "2026-01-02T03:04:05-99:99",
        "2026-01-02T03:04:05+24:00",
        "2026-01-02T03:04:05+05:60",
        "2026-01-02T03:04:05++1:00",
        "2026-01-02T03:04:05+01-00",
    ] {
        assert!(when(Some(&json!(bad)), "d").is_err(), "{bad}");
    }
}

#[test]
fn wallet_sign_in_loads_only_with_a_license_that_covers_it() {
    use crate::auth::ee::{held_back, load_methods};
    use crate::auth::license::testkit::installed;
    let dir = tempfile::tempdir().unwrap();
    let sh: Arc<dyn crate::auth::net::Fetch> = Arc::new(Arc::new(Fake::default()));
    let path = |n: &str| dir.path().join(n);

    let none = installed(path("none.jws"), &[]);
    assert!(load_methods(&cfg(), &sh, &none).is_empty());
    assert_eq!(
        held_back(&cfg(), &none),
        [(
            "vc".to_string(),
            "no commercial license is installed (brahma license install <file>)".to_string()
        )]
    );

    let saml_only = installed(path("saml.jws"), &["saml"]);
    assert!(load_methods(&cfg(), &sh, &saml_only).is_empty());
    assert_eq!(
        held_back(&cfg(), &saml_only)[0].1,
        "the installed license does not include vc"
    );

    std::fs::write(path("bad.jws"), "junk").unwrap();
    let bad = installed(path("bad.jws"), &[]);
    let why = &held_back(&cfg(), &bad)[0].1;
    assert!(why.starts_with("not a license file"), "{why}");

    let vc = installed(path("vc.jws"), &["vc"]);
    let ms = load_methods(&cfg(), &sh, &vc);
    assert_eq!(ms.iter().map(|m| m.id()).collect::<Vec<_>>(), ["vc"]);
    assert!(held_back(&cfg(), &vc).is_empty());
    // a license with nothing set up loads nothing and holds nothing back
    let empty = Config::from_value(json!({"public_url": "https://n.example"}));
    assert!(load_methods(&empty, &sh, &vc).is_empty() && held_back(&empty, &none).is_empty());
}

#[test]
fn wallet_sign_in_follows_the_license_without_a_restart() {
    use crate::auth::license::testkit::{authority, sign};
    use crate::auth::license::{Edition, Installed, ISSUER};
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("license.jws");
    let (kp, jwk) = authority();
    let license = Arc::new(Installed::at(
        file.clone(),
        Edition {
            enterprise: true,
            authority_keys: vec![jwk],
        },
    ));
    let auth = crate::auth::web::Auth::new(
        cfg(),
        crate::auth::store::FileStore::new(dir.path().join("accounts.json")),
        Arc::new(Arc::new(Fake::default())),
        license,
    );
    let ids = || {
        auth.methods()
            .iter()
            .map(|m| m.id().to_string())
            .collect::<Vec<String>>()
    };
    let writes = std::cell::Cell::new(0);
    let write = |features: &[&str], exp: f64| {
        let claims =
            json!({"iss": ISSUER, "sub": "Acme", "features": features, "exp": exp.floor()});
        // longer each time, so the change is seen even within one mtime tick
        writes.set(writes.get() + 1);
        let pad = "x".repeat(8 * writes.get());
        let token = sign(&kp, json!({"alg": "EdDSA", "kid": pad}), claims);
        std::fs::write(&file, token).unwrap();
    };
    let wallet = |ids: &[String]| ids.iter().any(|i| i == "vc");

    assert!(!wallet(&ids()), "no license, no wallet sign-in");
    write(&["vc"], crate::auth::now() + 3600.0);
    assert!(wallet(&ids()), "installed while running: offered at once");
    write(&["saml"], crate::auth::now() + 3600.0);
    assert!(
        !wallet(&ids()),
        "replaced by one without vc: withdrawn at once"
    );
    write(&["vc"], crate::auth::now() - 1.0);
    assert!(!wallet(&ids()), "expired: withdrawn");
    std::fs::remove_file(&file).unwrap();
    assert!(!wallet(&ids()));
}

#[tokio::test]
async fn a_p521_tls_key_is_refused_by_name() {
    // rustls (ring) cannot sign with P-521, so the node says which key to use instead of
    // quietly falling back to redirect_uri. openssl made these (a throwaway test key).
    let dir = tempfile::tempdir().unwrap();
    let (cp, kp) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
    std::fs::write(&cp, include_str!("testdata/p521-cert.pem")).unwrap();
    std::fs::write(&kp, include_str!("testdata/p521-key.pem")).unwrap();
    for prefix in ["auto", "x509_san_dns"] {
        let mut c = cfg_value(json!({"client_id_prefix": prefix}));
        c["tls_cert"] = json!(cp.display().to_string());
        c["tls_key"] = json!(kp.display().to_string());
        let e = client_identity(&Config::from_value(c.clone()), PUBLIC).unwrap_err();
        assert!(
            e.to_string()
                .contains("is a P-521 key, which rustls cannot use")
                && e.to_string().contains("P-256, P-384, RSA or Ed25519"),
            "{e}"
        );
        let env = Env::with(c);
        let resp = openid4vp::start(
            &mut req("GET", openid4vp::START, &[], vec![], None),
            &env.ctx,
        );
        let page = String::from_utf8(resp.body).unwrap();
        assert!(page.contains("P-521"), "{page}");
    }
    // redirect_uri never uses the TLS key, so it still starts
    let mut c = cfg_value(json!({"client_id_prefix": "redirect_uri"}));
    c["tls_cert"] = json!(cp.display().to_string());
    c["tls_key"] = json!(kp.display().to_string());
    assert_eq!(
        client_identity(&Config::from_value(c.clone()), PUBLIC).unwrap(),
        (CLIENT_ID.to_string(), "redirect_uri")
    );
    let b = begin(&Env::with(c), "/chat");
    assert_eq!(b.obj["client_id"], CLIENT_ID);
}
