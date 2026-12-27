// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! SAML sign-in, ported from tests/test_ee_saml.py: the start, ACS, done round trip with a real
//! FlowStore, and the refusals that matter (bad and foreign signatures, signature wrapping, wrong
//! audience, expiry, foreign or missing InResponseTo, replay, SHA-1, encryption, a done step in
//! another browser). The IdP is played by an ECDSA key and a self-signed certificate made here.
//! The files in testdata/saml were signed by signxml (make.py), so the verifier is also checked
//! against the library the Python port used.

use super::*;
use crate::auth::config::Config;
use crate::auth::flows::FlowStore;
use crate::auth::methods::parse_qs;
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, ECDSA_P256_SHA256_FIXED_SIGNING};
use std::sync::Arc;

const BASE: &str = "https://brahma.example.com";
const SP: &str = "https://brahma.example.com/auth/saml/metadata";
const ACS_AT: &str = "https://brahma.example.com/auth/saml/acs";
const IDP_ENTITY: &str = "https://idp.example.org/saml";
const PH: &str =
    "<ds:Signature xmlns:ds=\"http://www.w3.org/2000/09/xmldsig#\" Id=\"placeholder\"/>";
const ENV: &str = "http://www.w3.org/2000/09/xmldsig#enveloped-signature";
const ES256: &str = "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha256";
const SHA256: &str = "http://www.w3.org/2001/04/xmlenc#sha256";

// -- the IdP --------------------------------------------------------------------------------------

struct Keys {
    pair: EcdsaKeyPair,
    pem: String,
}

fn keypair(cn: &str, not_after: Option<(i32, u8, u8)>) -> Keys {
    let kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let mut params = rcgen::CertificateParams::new(vec![cn.into()]).unwrap();
    params.not_before = rcgen::date_time_ymd(2020, 1, 1);
    params.not_after = match not_after {
        Some((y, m, d)) => rcgen::date_time_ymd(y, m, d),
        None => rcgen::date_time_ymd(2090, 1, 1),
    };
    let cert = params.self_signed(&kp).unwrap();
    let pair = EcdsaKeyPair::from_pkcs8(
        &ECDSA_P256_SHA256_FIXED_SIGNING,
        &kp.serialize_der(),
        &SystemRandom::new(),
    )
    .unwrap();
    Keys {
        pair,
        pem: cert.pem(),
    }
}

fn idp_keys() -> &'static Keys {
    static K: OnceLock<Keys> = OnceLock::new();
    K.get_or_init(|| keypair("idp.example.org", None))
}

fn other_keys() -> &'static Keys {
    static K: OnceLock<Keys> = OnceLock::new();
    K.get_or_init(|| keypair("attacker.example", None))
}

/// Sign the root element of `xml` (enveloped, exclusive C14N, reference "#ID"), putting the
/// signature where the placeholder is. `sm` and `dm` name the algorithms written into SignedInfo.
fn sign_as(xml: &str, k: &Keys, sm: &str, dm: &str) -> String {
    assert!(xml.contains(PH), "no placeholder to sign at");
    let exc = C14n::Exclusive(vec![]);
    let unsigned = xml.replacen(PH, "", 1);
    let doc = xml::parse(unsigned.as_bytes()).unwrap();
    let id = doc.root().attr("ID").unwrap().to_string();
    let dv = STANDARD.encode(Sha256::digest(xml::canonicalize(
        &doc, doc.root, None, &exc,
    )));
    let si = format!(
        "<ds:SignedInfo><ds:CanonicalizationMethod Algorithm=\"{EXC_NS}\"/>\
         <ds:SignatureMethod Algorithm=\"{sm}\"/><ds:Reference URI=\"#{id}\"><ds:Transforms>\
         <ds:Transform Algorithm=\"{ENV}\"/><ds:Transform Algorithm=\"{EXC_NS}\"/></ds:Transforms>\
         <ds:DigestMethod Algorithm=\"{dm}\"/><ds:DigestValue>{dv}</ds:DigestValue></ds:Reference>\
         </ds:SignedInfo>"
    );
    let place = |sv: &str| {
        xml.replacen(
            PH,
            &format!(
                "<ds:Signature xmlns:ds=\"{DS}\">{si}<ds:SignatureValue>{sv}</ds:SignatureValue>\
                 </ds:Signature>"
            ),
            1,
        )
    };
    let draft = place("");
    let d = xml::parse(draft.as_bytes()).unwrap();
    let si_el = d
        .root()
        .descendants()
        .into_iter()
        .find(|e| e.is(DS, "SignedInfo"))
        .unwrap();
    let octets = xml::canonicalize(&d, si_el.id, None, &exc);
    let sv = k.pair.sign(&SystemRandom::new(), &octets).unwrap();
    place(&STANDARD.encode(sv.as_ref()))
}

fn sign(xml: &str, k: &Keys) -> String {
    sign_as(xml, k, ES256, SHA256)
}

fn t(offset: f64) -> String {
    iso(crate::auth::now() + offset)
}

fn uid(prefix: &str) -> String {
    format!("{prefix}{}", crate::auth::token_hex(16))
}

struct Asrt {
    aid: Option<String>,
    subject: String,
    audience: String,
    recipient: String,
    issuer: String,
    noa: f64,
    nb: f64,
    irt: bool,
    ph: bool,
    email: String,
    format: String,
}

impl Default for Asrt {
    fn default() -> Self {
        Asrt {
            aid: None,
            subject: "00u1abc".into(),
            audience: SP.into(),
            recipient: ACS_AT.into(),
            issuer: IDP_ENTITY.into(),
            noa: 300.0,
            nb: -60.0,
            irt: true,
            ph: true,
            email: "ada@example.com".into(),
            format: "urn:oasis:names:tc:SAML:2.0:nameid-format:persistent".into(),
        }
    }
}

impl Asrt {
    fn xml(&self, req_id: Option<&str>) -> String {
        let aid = self.aid.clone().unwrap_or_else(|| uid("_a"));
        let irt = match req_id {
            Some(r) if self.irt => format!(" InResponseTo=\"{r}\""),
            _ => String::new(),
        };
        let ph = if self.ph { PH } else { "" };
        format!(
            "<saml:Assertion xmlns:saml=\"{A}\" ID=\"{aid}\" Version=\"2.0\" IssueInstant=\"{now}\">\
             <saml:Issuer>{issuer}</saml:Issuer>{ph}\
             <saml:Subject><saml:NameID Format=\"{fmt}\">{subject}</saml:NameID>\
             <saml:SubjectConfirmation Method=\"urn:oasis:names:tc:SAML:2.0:cm:bearer\">\
             <saml:SubjectConfirmationData NotOnOrAfter=\"{noa}\" Recipient=\"{recipient}\"{irt}/>\
             </saml:SubjectConfirmation></saml:Subject>\
             <saml:Conditions NotBefore=\"{nb}\" NotOnOrAfter=\"{noa}\">\
             <saml:AudienceRestriction><saml:Audience>{audience}</saml:Audience></saml:AudienceRestriction>\
             </saml:Conditions>\
             <saml:AuthnStatement AuthnInstant=\"{now}\"><saml:AuthnContext><saml:AuthnContextClassRef>\
             urn:oasis:names:tc:SAML:2.0:ac:classes:PasswordProtectedTransport</saml:AuthnContextClassRef>\
             </saml:AuthnContext></saml:AuthnStatement>\
             <saml:AttributeStatement>\
             <saml:Attribute Name=\"email\"><saml:AttributeValue>{email}</saml:AttributeValue></saml:Attribute>\
             <saml:Attribute Name=\"displayName\"><saml:AttributeValue>Ada Lovelace</saml:AttributeValue></saml:Attribute>\
             </saml:AttributeStatement></saml:Assertion>",
            now = t(0.0),
            issuer = self.issuer,
            fmt = self.format,
            subject = self.subject,
            noa = t(self.noa),
            nb = t(self.nb),
            recipient = self.recipient,
            audience = self.audience,
            email = self.email,
        )
    }
}

struct Resp {
    rid: Option<String>,
    irt: bool,
    destination: Option<String>,
    issuer: String,
    placeholder: bool,
    status: String,
}

impl Default for Resp {
    fn default() -> Self {
        Resp {
            rid: None,
            irt: true,
            destination: Some(ACS_AT.into()),
            issuer: IDP_ENTITY.into(),
            placeholder: false,
            status: SUCCESS.into(),
        }
    }
}

fn response_with(req_id: Option<&str>, inner: &str, o: Resp) -> String {
    let rid = o.rid.unwrap_or_else(|| uid("_r"));
    let irt = match req_id {
        Some(r) if o.irt => format!(" InResponseTo=\"{r}\""),
        _ => String::new(),
    };
    let dest = o
        .destination
        .map(|d| format!(" Destination=\"{d}\""))
        .unwrap_or_default();
    let ph = if o.placeholder { PH } else { "" };
    format!(
        "<samlp:Response xmlns:samlp=\"{P}\" xmlns:saml=\"{A}\" ID=\"{rid}\" Version=\"2.0\" \
         IssueInstant=\"{}\"{dest}{irt}><saml:Issuer>{}</saml:Issuer>{ph}<samlp:Status>\
         <samlp:StatusCode Value=\"{}\"/></samlp:Status>{inner}</samlp:Response>",
        t(0.0),
        o.issuer,
        o.status
    )
}

fn response(req_id: Option<&str>, inner: &str) -> String {
    response_with(req_id, inner, Resp::default())
}

fn signed_assertion_response(req_id: &str, k: &Keys, a: Asrt) -> String {
    response(Some(req_id), &sign(&a.xml(Some(req_id)), k))
}

/// Cut the first ds:Signature out of `xml`: (the signature, what is left).
fn cut_signature(xml: &str) -> (String, String) {
    let s = xml.find("<ds:Signature").unwrap();
    let e = xml.find("</ds:Signature>").unwrap() + "</ds:Signature>".len();
    (xml[s..e].to_string(), format!("{}{}", &xml[..s], &xml[e..]))
}

// -- the node -------------------------------------------------------------------------------------

type Log = Arc<Mutex<Vec<(String, Value)>>>;

fn okta(certs: &[&str]) -> Value {
    json!({"id": "okta", "label": "Okta", "entity_id": IDP_ENTITY, "sso_url": "https://idp.example.org/sso",
           "certs": certs, "auto_join": true})
}

fn env_with(idp: Value) -> (Context, Log) {
    let log: Log = Arc::default();
    let l = log.clone();
    let ctx = Context {
        cfg: Arc::new(Config::from_value(
            json!({"public_url": BASE, "saml": {"idps": [idp]}}),
        )),
        intent: None,
        flows: Arc::new(FlowStore::new(true)),
        audit: Arc::new(move |ev: &str, d: Value| l.lock().unwrap().push((ev.to_string(), d))),
        node_name: "the node".into(),
    };
    (ctx, log)
}

fn env() -> (Context, Log) {
    env_with(okta(&[&idp_keys().pem]))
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
        client_ip: "203.0.113.9".into(),
        public_url: BASE.into(),
        flow_cookie: cookie.map(String::from),
        ..Default::default()
    }
}

fn inflate_stored(mut d: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        assert_eq!((d[0] >> 1) & 3, 0, "not a stored block");
        let n = u16::from_le_bytes([d[1], d[2]]) as usize;
        assert_eq!(!(n as u16), u16::from_le_bytes([d[3], d[4]]));
        out.extend_from_slice(&d[5..5 + n]);
        let last = d[0] & 1 == 1;
        d = &d[5 + n..];
        if last {
            assert!(d.is_empty());
            return out;
        }
    }
}

struct Started {
    loc: String,
    authn: Vec<u8>,
    relay: String,
    cookie: String,
}

impl Started {
    fn req_id(&self) -> String {
        let doc = xml::parse(&self.authn).unwrap();
        doc.root().attr("ID").unwrap().to_string()
    }
}

fn t_start(ctx: &Context, query: &[(&str, &str)]) -> Started {
    let r = start(&mut req("GET", START, query, vec![], None), ctx);
    assert_eq!(r.status, 303);
    let loc = r.header("Location").unwrap().to_string();
    let q = parse_qs(loc.split_once('?').unwrap().1, false);
    let authn = inflate_stored(&STANDARD.decode(&q["SAMLRequest"]).unwrap());
    let cookie = r.header("Set-Cookie").unwrap().split(';').next().unwrap();
    Started {
        loc: loc.clone(),
        authn,
        relay: q["RelayState"].clone(),
        cookie: cookie.split_once('=').unwrap().1.to_string(),
    }
}

fn start_okta(ctx: &Context) -> Started {
    t_start(ctx, &[("idp", "okta"), ("next", "/chat/abc")])
}

fn post_acs(ctx: &Context, relay: &str, xml: &[u8]) -> Response {
    let b64 = STANDARD.encode(xml);
    let body = urlencode(&[("SAMLResponse", &b64), ("RelayState", relay)]).into_bytes();
    acs(&mut req("POST", ACS, &[], body, None), ctx) // cross-site: no flow cookie
}

fn t_done(ctx: &Context, key: &str, cookie: Option<&str>) -> Outcome {
    done(&mut req("GET", DONE, &[("f", key)], vec![], cookie), ctx)
}

fn acs_ok(r: Response) -> String {
    let body = String::from_utf8(r.body).unwrap();
    assert_eq!(r.status, 200, "{body}");
    assert!(
        body.contains("nonce=") && body.contains("location.replace"),
        "{body}"
    );
    let at = body.find("href=\"/auth/saml/done?f=").unwrap() + "href=\"/auth/saml/done?f=".len();
    body[at..at + body[at..].find('"').unwrap()].to_string()
}

fn is_done(o: &Outcome) -> bool {
    matches!(o, Outcome::Done(_))
}

fn refused(ctx: &Context, log: &Log, relay: &str, xml: &[u8], words: &[&str]) -> String {
    let r = post_acs(ctx, relay, xml);
    let text = String::from_utf8_lossy(&r.body).to_lowercase();
    assert!(r.status >= 400, "{text}");
    for w in words {
        assert!(text.contains(&w.to_lowercase()), "{w:?} not in {text}");
    }
    let log = log.lock().unwrap();
    let (ev, d) = log.last().expect("nothing logged");
    assert_eq!(ev, "saml_failed");
    let reason = d["reason"].as_str().unwrap().to_string();
    assert!(!reason.is_empty());
    reason
}

// -- the round trip -------------------------------------------------------------------------------

#[test]
fn happy_path_start_acs_done() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    assert!(s.loc.starts_with("https://idp.example.org/sso?"));
    let authn = xml::parse(&s.authn).unwrap();
    let root = authn.root();
    assert!(root.is(P, "AuthnRequest"));
    assert_eq!(root.attr("AssertionConsumerServiceURL"), Some(ACS_AT));
    assert_eq!(root.find(A, "Issuer").unwrap().text(), SP);
    let rid = s.req_id();
    assert!(rid.starts_with('_'));

    let key = acs_ok(post_acs(
        &ctx,
        &s.relay,
        signed_assertion_response(&rid, idp_keys(), Asrt::default()).as_bytes(),
    ));
    assert_eq!(key, s.relay);
    let Outcome::Done(got) = t_done(&ctx, &key, Some(&s.cookie)) else {
        panic!("not done")
    };
    let i = &got.identity;
    assert_eq!(
        (
            i.provider.as_str(),
            i.key.as_str(),
            i.email.as_str(),
            i.name.as_str()
        ),
        (
            "saml",
            &*format!("saml:{IDP_ENTITY}:00u1abc"),
            "ada@example.com",
            "Ada Lovelace"
        )
    );
    assert!(!i.email_verified && i.auto_join);
    assert_eq!(Value::Object(i.detail.clone()), json!({"idp": "okta"}));
    assert_eq!(got.next, "/chat/abc");
    assert!(log.lock().unwrap().is_empty());
    assert!(!is_done(&t_done(&ctx, &key, Some(&s.cookie)))); // single use
}

#[test]
fn the_redirect_request_inflates_with_zlib_framing_rules() {
    // stored blocks over the 64 KiB block limit still round-trip
    let data: Vec<u8> = (0..150_000u32).map(|i| (i % 251) as u8).collect();
    assert_eq!(inflate_stored(&deflate_stored(&data)), data);
    assert_eq!(inflate_stored(&deflate_stored(b"")), b"");
}

#[test]
fn signed_response_without_signed_assertion() {
    let (ctx, _) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let inner = Asrt {
        ph: false,
        ..Default::default()
    }
    .xml(Some(&rid));
    let xml = sign(
        &response_with(
            Some(&rid),
            &inner,
            Resp {
                placeholder: true,
                ..Default::default()
            },
        ),
        idp_keys(),
    );
    let key = acs_ok(post_acs(&ctx, &s.relay, xml.as_bytes()));
    assert!(is_done(&t_done(&ctx, &key, Some(&s.cookie))));
}

#[test]
fn next_is_kept_on_this_site() {
    let (ctx, _) = env();
    let s = t_start(&ctx, &[("idp", "okta"), ("next", "//evil.example/x")]);
    let xml = signed_assertion_response(&s.req_id(), idp_keys(), Asrt::default());
    let key = acs_ok(post_acs(&ctx, &s.relay, xml.as_bytes()));
    let Outcome::Done(d) = t_done(&ctx, &key, Some(&s.cookie)) else {
        panic!()
    };
    assert_eq!(d.next, "/chat");
}

#[test]
fn metadata_route_and_method() {
    let (ctx, _) = env_with(okta(&["x"]));
    let r = metadata(&req("GET", METADATA, &[], vec![], None), &ctx);
    let md = xml::parse(&r.body).unwrap();
    assert_eq!(md.root().attr("entityID"), Some(SP));
    assert!(String::from_utf8_lossy(&r.body).contains(ACS_AT));
    let ms = methods(&ctx.cfg);
    assert_eq!(
        ms.iter().map(|m| m.id().to_string()).collect::<Vec<_>>(),
        ["saml-okta"]
    );
    assert_eq!(ms[0].label(), "Continue with Okta");
    assert!(ms[0].routes().contains(&("POST", ACS.to_string())));
    assert_eq!(ms[0].start(), "/auth/saml/start?idp=okta");
    assert_eq!(ms[0].edition(), "enterprise");
    assert!(methods(&Config::from_value(json!({"saml": {"idps": []}}))).is_empty());
    // an IdP that is missing a setting gets no button
    let mut half = okta(&["x"]);
    half["sso_url"] = json!("http://idp.example.org/sso");
    assert!(methods(&Config::from_value(json!({"saml": {"idps": [half]}}))).is_empty());
}

// -- refusals -------------------------------------------------------------------------------------

#[test]
fn tampered_assertion_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), idp_keys(), Asrt::default())
        .replace("00u1abc", "00uADMIN");
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["does not verify"]);
}

#[test]
fn signature_from_another_key_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), other_keys(), Asrt::default());
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["does not verify"]);
}

#[test]
fn unsigned_response_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let xml = response(
        Some(&rid),
        &Asrt {
            ph: false,
            ..Default::default()
        }
        .xml(Some(&rid)),
    );
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["neither"]);
}

#[test]
fn wrapping_extra_unsigned_assertion_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let evil = Asrt {
        subject: "00uADMIN".into(),
        email: "admin@example.com".into(),
        ph: false,
        ..Default::default()
    }
    .xml(Some(&rid));
    let good = sign(&Asrt::default().xml(Some(&rid)), idp_keys());
    let xml = response(Some(&rid), &format!("{evil}{good}"));
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["exactly one assertion"],
    );
}

/// The IdP's signed Response hidden in Extensions under an attacker's Response, which takes the
/// real signature (moved, so the enveloped digest still matches) and carries `evil_inner`.
fn moved_aside(rid: &str, k: &Keys, evil_inner: &str) -> String {
    let inner = Asrt {
        ph: false,
        ..Default::default()
    }
    .xml(Some(rid));
    let good = sign(
        &response_with(
            Some(rid),
            &inner,
            Resp {
                placeholder: true,
                ..Default::default()
            },
        ),
        k,
    );
    let (sig, good) = cut_signature(&good);
    let evil = response_with(
        Some(rid),
        evil_inner,
        Resp {
            rid: Some("_evil".into()),
            ..Default::default()
        },
    );
    let evil = evil.replacen("</saml:Issuer>", &format!("</saml:Issuer>{sig}"), 1);
    let end = evil.rfind("</samlp:Response>").unwrap();
    format!(
        "{}<samlp:Extensions>{good}</samlp:Extensions>{}",
        &evil[..end],
        &evil[end..]
    )
}

#[test]
fn wrapping_signed_response_moved_aside_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let evil = Asrt {
        subject: "00uADMIN".into(),
        ph: false,
        ..Default::default()
    }
    .xml(Some(&rid));
    let xml = moved_aside(&rid, idp_keys(), &evil);
    let reason = refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["exactly one assertion"],
    );
    assert!(!reason.contains("00uADMIN"));
    // no assertion of the attacker's own: still refused
    let s = start_okta(&ctx);
    let xml = moved_aside(&s.req_id(), idp_keys(), "");
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["not where"]);
}

#[test]
fn wrapping_without_the_shape_checks() {
    // Under the shape checks: the signature verifies, but what it covers is the hidden original,
    // never the attacker's root, so nothing the attacker wrote is read.
    let evil = Asrt {
        subject: "00uADMIN".into(),
        ph: false,
        ..Default::default()
    }
    .xml(Some("_req"));
    let raw = moved_aside("_req", idp_keys(), &evil);
    let doc = parse_xml(raw.as_bytes(), "the SAML response", MAX_BYTES).unwrap();
    let idp = Idp::from_value(&okta(&[&idp_keys().pem])).unwrap();
    let keys = pinned(&idp).unwrap();
    let sig = doc.root().find(DS, "Signature").unwrap();
    let signed = verify_with(&doc, sig, &keys, "Okta", crate::auth::now()).unwrap();
    assert_eq!(doc.root().attr("ID"), Some("_evil"));
    assert_ne!(signed.element, doc.root);
    assert_ne!(signed.doc.root().attr("ID"), Some("_evil"));
    let text = String::from_utf8(xml::canonicalize(
        &signed.doc,
        signed.doc.root,
        None,
        &C14n::Inclusive,
    ))
    .unwrap();
    assert!(!text.contains("00uADMIN") && text.contains("00u1abc"));
}

#[test]
fn wrapping_assertion_signature_moved_onto_evil_assertion() {
    // Only the signature that sits in the assertion counts; a signature lifted from a signed
    // assertion and pasted into another one does not cover it.
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let aid = uid("_a");
    let good = sign(
        &Asrt {
            aid: Some(aid.clone()),
            ..Default::default()
        }
        .xml(Some(&rid)),
        idp_keys(),
    );
    let (sig, good) = cut_signature(&good);
    let evil = Asrt {
        aid: Some(format!("{aid}x")),
        subject: "00uADMIN".into(),
        ph: false,
        ..Default::default()
    }
    .xml(Some(&rid));
    let evil = evil.replacen("</saml:Issuer>", &format!("</saml:Issuer>{sig}"), 1);
    let end = evil.rfind("</saml:Assertion>").unwrap();
    let evil = format!("{}{good}{}", &evil[..end], &evil[end..]); // the signed original, tucked inside
    let reason = refused(
        &ctx,
        &log,
        &s.relay,
        response(Some(&rid), &evil).as_bytes(),
        &[],
    );
    assert!(reason.to_lowercase().contains("assertion"), "{reason}");
}

#[test]
fn assertion_conditions() {
    let cases: Vec<(Asrt, &str)> = vec![
        (
            Asrt {
                audience: "https://other.example/sp".into(),
                ..Default::default()
            },
            "meant for",
        ),
        (
            Asrt {
                noa: -600.0,
                nb: -900.0,
                ..Default::default()
            },
            "expired",
        ),
        (
            Asrt {
                nb: 900.0,
                noa: 1200.0,
                ..Default::default()
            },
            "not valid until",
        ),
        (
            Asrt {
                recipient: "https://other.example/acs".into(),
                ..Default::default()
            },
            "addressed to",
        ),
        (
            Asrt {
                issuer: "https://evil.example/idp".into(),
                ..Default::default()
            },
            "not",
        ),
    ];
    for (a, word) in cases {
        let (ctx, log) = env();
        let s = start_okta(&ctx);
        let xml = signed_assertion_response(&s.req_id(), idp_keys(), a);
        refused(&ctx, &log, &s.relay, xml.as_bytes(), &[word]);
    }
}

#[test]
fn wrong_in_response_to() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let xml = signed_assertion_response("_someone_elses_request", idp_keys(), Asrt::default());
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["different sign-in"]);
}

#[test]
fn wrong_destination() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let xml = response_with(
        Some(&rid),
        &sign(&Asrt::default().xml(Some(&rid)), idp_keys()),
        Resp {
            destination: Some("https://other.example/acs".into()),
            ..Default::default()
        },
    );
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["was sent to"]);
}

#[test]
fn idp_initiated_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let inner = sign(
        &Asrt {
            irt: false,
            ..Default::default()
        }
        .xml(None),
        idp_keys(),
    );
    let xml = response_with(
        None,
        &inner,
        Resp {
            irt: false,
            ..Default::default()
        },
    );
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["idp-initiated"]);
}

#[test]
fn signed_assertion_without_its_own_in_response_to() {
    // Only the unsigned Response names our request: an attacker could have written that.
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let xml = response(
        Some(&rid),
        &sign(
            &Asrt {
                irt: false,
                ..Default::default()
            }
            .xml(Some(&rid)),
            idp_keys(),
        ),
    );
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["does not say which sign-in request"],
    );
}

#[test]
fn replayed_assertion_id() {
    let (ctx, log) = env();
    let aid = uid("_a");
    let s1 = start_okta(&ctx);
    let a = || Asrt {
        aid: Some(aid.clone()),
        ..Default::default()
    };
    acs_ok(post_acs(
        &ctx,
        &s1.relay,
        signed_assertion_response(&s1.req_id(), idp_keys(), a()).as_bytes(),
    ));
    let s2 = start_okta(&ctx);
    let xml = signed_assertion_response(&s2.req_id(), idp_keys(), a());
    refused(&ctx, &log, &s2.relay, xml.as_bytes(), &["already used"]);
}

#[test]
fn second_answer_for_the_same_flow() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    acs_ok(post_acs(
        &ctx,
        &s.relay,
        signed_assertion_response(&rid, idp_keys(), Asrt::default()).as_bytes(),
    ));
    let xml = signed_assertion_response(&rid, idp_keys(), Asrt::default());
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["already answered"]);
}

#[test]
fn sha1_is_refused() {
    for (sm, dm) in [
        (
            "http://www.w3.org/2000/09/xmldsig#rsa-sha1",
            "http://www.w3.org/2000/09/xmldsig#sha1",
        ),
        (ES256, "http://www.w3.org/2000/09/xmldsig#sha1"), // the digest alone
        ("http://www.w3.org/2000/09/xmldsig#rsa-sha1", SHA256), // the signature alone
    ] {
        let (ctx, log) = env();
        let s = start_okta(&ctx);
        let rid = s.req_id();
        let xml = response(
            Some(&rid),
            &sign_as(&Asrt::default().xml(Some(&rid)), idp_keys(), sm, dm),
        );
        refused(&ctx, &log, &s.relay, xml.as_bytes(), &["sha-1"]);
    }
}

#[test]
fn encrypted_assertion_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let enc = "<saml:EncryptedAssertion><xenc:EncryptedData xmlns:xenc=\"http://www.w3.org/2001/04/xmlenc#\">\
               <xenc:CipherData><xenc:CipherValue>AAAA</xenc:CipherValue></xenc:CipherData></xenc:EncryptedData>\
               </saml:EncryptedAssertion>";
    let xml = response(Some(&s.req_id()), enc);
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["encrypted", "not support"],
    );
}

#[test]
fn failed_status() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let xml = response_with(
        Some(&s.req_id()),
        "",
        Resp {
            status: "urn:oasis:names:tc:SAML:2.0:status:Responder".into(),
            ..Default::default()
        },
    );
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["did not sign you in", "responder"],
    );
}

#[test]
fn doctype_and_oversize_are_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let bomb = format!(
        "<?xml version=\"1.0\"?><!DOCTYPE r [<!ENTITY a \"aaaa\">]><samlp:Response xmlns:samlp=\"{P}\">&a;</samlp:Response>"
    );
    refused(&ctx, &log, &s.relay, bomb.as_bytes(), &["doctype"]);
    let mut big = b"<x>".to_vec();
    big.extend(std::iter::repeat(b'a').take(300 * 1024));
    big.extend_from_slice(b"</x>");
    refused(&ctx, &log, &s.relay, &big, &["256 kb"]);
}

#[test]
fn unknown_relay_state() {
    let (ctx, log) = env();
    let xml = signed_assertion_response("_x", idp_keys(), Asrt::default());
    refused(&ctx, &log, "nope", xml.as_bytes(), &["expired"]);
}

#[test]
fn done_in_another_browser_finds_nothing() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), idp_keys(), Asrt::default());
    let key = acs_ok(post_acs(&ctx, &s.relay, xml.as_bytes()));
    let other = "x".repeat(43);
    let Outcome::Response(r) = t_done(&ctx, &key, Some(&other)) else {
        panic!("signed in from another browser")
    };
    assert_eq!(r.status, 400);
    assert_eq!(log.lock().unwrap().last().unwrap().0, "saml_failed");
    assert!(!is_done(&t_done(&ctx, &key, None)));
    assert!(is_done(&t_done(&ctx, &key, Some(&s.cookie)))); // the right browser still can
}

#[test]
fn done_before_acs_finds_nothing() {
    let (ctx, _) = env();
    let s = start_okta(&ctx);
    assert!(!is_done(&t_done(&ctx, &s.relay, Some(&s.cookie))));
}

#[test]
fn transient_name_id_is_refused() {
    let (ctx, log) = env();
    let s = start_okta(&ctx);
    let rid = s.req_id();
    let a = Asrt {
        format: TRANSIENT.into(),
        ..Default::default()
    }
    .xml(Some(&rid));
    let xml = response(Some(&rid), &sign(&a, idp_keys()));
    refused(&ctx, &log, &s.relay, xml.as_bytes(), &["transient"]);
}

#[test]
fn name_id_attr_and_cert_rotation() {
    let mut idp = okta(&[&other_keys().pem, &idp_keys().pem]); // old and new during a rotation
    idp["name_id_attr"] = json!("email");
    let (ctx, _) = env_with(idp);
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), idp_keys(), Asrt::default());
    let key = acs_ok(post_acs(&ctx, &s.relay, xml.as_bytes()));
    let Outcome::Done(d) = t_done(&ctx, &key, Some(&s.cookie)) else {
        panic!()
    };
    assert_eq!(d.identity.key, format!("saml:{IDP_ENTITY}:ada@example.com"));
}

#[test]
fn an_expired_certificate_is_not_used() {
    let old = keypair("idp.example.org", Some((2021, 1, 1)));
    let (ctx, log) = env_with(okta(&[&old.pem]));
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), &old, Asrt::default());
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["does not verify", "expired"],
    );
}

#[test]
fn an_unreadable_certificate_is_named() {
    let (ctx, log) = env_with(okta(&["not a certificate"]));
    let s = start_okta(&ctx);
    let xml = signed_assertion_response(&s.req_id(), idp_keys(), Asrt::default());
    refused(
        &ctx,
        &log,
        &s.relay,
        xml.as_bytes(),
        &["certificate configured for okta"],
    );
}

#[test]
fn unknown_idp_at_start() {
    let (ctx, log) = env();
    let r = start(
        &mut req("GET", START, &[("idp", "nope")], vec![], None),
        &ctx,
    );
    assert_eq!(r.status, 404);
    assert_eq!(log.lock().unwrap().last().unwrap().0, "saml_failed");
}

#[test]
fn replay_cache_is_bounded() {
    let c = ReplayCache::new(3);
    let now = crate::auth::now();
    for i in 0..5 {
        assert!(c.add(&format!("k{i}"), now + 100.0 + i as f64, now));
    }
    assert_eq!(c.len(), 3);
    assert!(!c.add("k4", now + 100.0, now));
}

#[test]
fn times() {
    assert_eq!(
        parse_time(Some("2030-01-01T00:01:00Z")).unwrap(),
        Some(1_893_456_060.0)
    );
    assert_eq!(
        parse_time(Some("2030-01-01T00:01:00.250Z")).unwrap(),
        Some(1_893_456_060.25)
    );
    assert_eq!(
        parse_time(Some("2030-01-01T02:01:00+02:00")).unwrap(),
        Some(1_893_456_060.0)
    );
    assert_eq!(parse_time(None).unwrap(), None);
    assert!(parse_time(Some("yesterday")).is_err());
    assert_eq!(iso(1_893_456_060.0), "2030-01-01T00:01:00Z");
}

// -- what signxml signed --------------------------------------------------------------------------

const FIXTURE_NOW: f64 = 1_893_456_060.0; // 2030-01-01T00:01:00Z, inside every fixture's window

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/src/auth/testdata/saml/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn fixture_idp(pem: &str) -> Idp {
    let pem = String::from_utf8(fixture(pem)).unwrap();
    Idp::from_value(&okta(&[&pem])).unwrap()
}

fn check_fixture(pem: &str, raw: &[u8], now: f64) -> Result<Verified, SamlError> {
    verify_response(raw, &fixture_idp(pem), SP, ACS_AT, "_fixturereq", now, None)
}

#[test]
fn signxml_fixtures_verify() {
    let want = Verified {
        subject: "00u1abc".into(),
        name: "Ada & é Lovelace".into(),
        email: "ada@example.com".into(),
        assertion_id: "_fixtureassertion".into(),
        name_id_format: "urn:oasis:names:tc:SAML:2.0:nameid-format:persistent".into(),
    };
    for (name, pem) in [
        ("rsa_exc_assertion.xml", "idp_rsa.pem"),
        ("rsa_exc_response_pretty.xml", "idp_rsa.pem"),
        ("rsa_inclusive_in_place.xml", "idp_rsa.pem"),
        ("ec_exc_assertion.xml", "idp_ec.pem"),
        ("rsa512_comment_in_nameid.xml", "idp_rsa.pem"),
    ] {
        let raw = fixture(name);
        let got = check_fixture(pem, &raw, FIXTURE_NOW).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got, want, "{name}");
        // the other IdP's certificate does not verify it
        let other = if pem == "idp_rsa.pem" {
            "idp_ec.pem"
        } else {
            "idp_rsa.pem"
        };
        let e = check_fixture(other, &raw, FIXTURE_NOW).unwrap_err();
        assert!(e.0.contains("does not verify"), "{name}: {e}");
        // nor does a changed email
        let text = String::from_utf8(raw)
            .unwrap()
            .replace("ada@example.com", "eve@example.com");
        let e = check_fixture(pem, text.as_bytes(), FIXTURE_NOW).unwrap_err();
        assert!(e.0.contains("does not verify"), "{name}: {e}");
    }
}

#[test]
fn signxml_fixture_outside_the_certificate_window() {
    let raw = fixture("rsa_exc_assertion.xml");
    // the certificate is valid 2025-01-01 to 2034-12-30
    let e = check_fixture("idp_rsa.pem", &raw, 2_051_222_400.0).unwrap_err(); // 2035
    assert!(e.0.contains("expired"), "{e}");
    let e = check_fixture("idp_rsa.pem", &raw, 1_704_067_200.0).unwrap_err(); // 2024
    assert!(e.0.contains("not valid before"), "{e}");
}

// -- IdP metadata (tests/test_ee_saml.py::test_parse_idp_metadata*, the CLI's parsing) -----------

fn idp_metadata(cert_pem: &str, other_pem: Option<&str>) -> String {
    let b64 = |p: &str| -> String { p.lines().filter(|l| !l.contains("-----")).collect() };
    let enc = other_pem.map_or(String::new(), |o| {
        format!(
            r#"<md:KeyDescriptor use="encryption"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>{}</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>"#,
            b64(o)
        )
    });
    format!(
        r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" xmlns:ds="http://www.w3.org/2000/09/xmldsig#" entityID="{IDP_ENTITY}"><md:IDPSSODescriptor WantAuthnRequestsSigned="false" protocolSupportEnumeration="{P}"><md:KeyDescriptor use="signing"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>
{}
</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>{enc}<md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST" Location="https://idp.example.org/post"/><md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect" Location="https://idp.example.org/sso"/></md:IDPSSODescriptor></md:EntityDescriptor>"#,
        b64(cert_pem)
    )
}

#[test]
fn idp_metadata_gives_the_redirect_sso_and_the_signing_certificates() {
    let md = idp_from_metadata(
        idp_metadata(&idp_keys().pem, Some(&other_keys().pem)).as_bytes(),
        None,
    )
    .unwrap();
    assert_eq!(md["entity_id"], IDP_ENTITY);
    assert_eq!(md["sso_url"], "https://idp.example.org/sso");
    assert_eq!(md["wants_signed_requests"], false);
    for yes in ["true", "1"] {
        let signed = idp_metadata(&idp_keys().pem, None).replace(
            r#"WantAuthnRequestsSigned="false""#,
            &format!(r#"WantAuthnRequestsSigned="{yes}""#),
        );
        let md = idp_from_metadata(signed.as_bytes(), None).unwrap();
        assert_eq!(
            md["wants_signed_requests"], true,
            "WantAuthnRequestsSigned={yes}"
        );
    }
    let certs = md["certs"].as_array().unwrap();
    assert_eq!(certs.len(), 1, "the encryption key is not a signing key");
    assert_eq!(
        certs[0].as_str().unwrap().replace("\r\n", "\n"),
        idp_keys().pem.replace("\r\n", "\n")
    );
    // federation metadata: one IdP, or the one --entity-id names
    let one = idp_metadata(&idp_keys().pem, None);
    let inner = one
        .split_once('>')
        .unwrap()
        .1
        .rsplit_once("</md:EntityDescriptor>")
        .unwrap()
        .0;
    let fed = |ids: &[&str]| {
        let mut s = String::from(
            r#"<md:EntitiesDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" xmlns:ds="http://www.w3.org/2000/09/xmldsig#">"#,
        );
        for id in ids {
            s += &format!(r#"<md:EntityDescriptor entityID="{id}">{inner}</md:EntityDescriptor>"#);
        }
        s + "</md:EntitiesDescriptor>"
    };
    let e = idp_from_metadata(fed(&["urn:a", "urn:b"]).as_bytes(), None).unwrap_err();
    assert!(e.0.contains("2 matching IdPs"), "{}", e.0);
    let md = idp_from_metadata(fed(&["urn:a", "urn:b"]).as_bytes(), Some("urn:b")).unwrap();
    assert_eq!(md["entity_id"], "urn:b");
    assert_eq!(
        cert_expiry(&[idp_keys().pem.clone()]).unwrap(),
        vec!["2090-01-01".to_string()]
    );
    let two = format!("{}{}", idp_keys().pem, other_keys().pem);
    assert_eq!(certs_from_pem(&two).unwrap().len(), 2);
    assert!(certs_from_pem("no certificate").is_err());
}

#[test]
fn idp_metadata_refusals() {
    let e = idp_from_metadata(
        br#"<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><x>&e;</x>"#,
        None,
    )
    .unwrap_err();
    assert!(e.0.contains("DOCTYPE"), "{}", e.0);
    let e = idp_from_metadata(
        br#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="x"/>"#,
        None,
    )
    .unwrap_err();
    assert!(e.0.contains("IDPSSODescriptor"), "{}", e.0);
    let bad = idp_metadata(&idp_keys().pem, None).replace("MII", "!!!");
    assert!(idp_from_metadata(bad.as_bytes(), None).is_err());
}
