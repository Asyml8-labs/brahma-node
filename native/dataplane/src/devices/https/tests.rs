// SPDX-License-Identifier: AGPL-3.0-only
//! Node HTTPS names: the name, the address rules, renewal timing, the status the CLI and page
//! show, and the whole loop against a fake mothership (node-dns, node-cert issuing from a test
//! CA, ARI), down to the hub's secure port serving the page with the issued certificate.

use std::sync::{Arc, Mutex};

use axum::extract::{Path as UrlPath, State as AxState};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};

use super::*;
use crate::devices::hub::{self, Hub, Source};

/// supabase/functions/tests/node_https_vectors.json: what the mothership's Edge Functions are
/// checked against too.
fn vectors() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../supabase/functions/tests/node_https_vectors.json"
    );
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

#[test]
fn labels_addresses_and_signatures_match_the_shared_vectors() {
    let v = vectors();
    for l in v["labels"].as_array().unwrap() {
        let k = hex::decode(l["pubkey"].as_str().unwrap()).unwrap();
        assert_eq!(label(&k).unwrap(), l["label"].as_str().unwrap());
        assert!(label(&k[..31]).is_err());
    }
    let a = &v["addresses"];
    let list = |k: &str| {
        a[k].as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    for s in list("allowed_v4").iter().chain(&list("allowed_v6")) {
        assert!(allowed_address(s, true), "{s}");
    }
    for s in list("refused_v4").iter().chain(&list("refused_v6")) {
        assert!(!allowed_address(s, true), "{s}");
    }
    for s in list("cgnat_v4") {
        assert!(
            allowed_address(&s, true) && !allowed_address(&s, false),
            "{s}"
        );
    }
    // the signed request: Ed25519 is deterministic, so the headers are the vector's own
    let r = &v["request"];
    let mut doc = hex::decode("302e020100300506032b657004220420").unwrap();
    doc.extend(hex::decode(r["secret"].as_str().unwrap()).unwrap());
    let ident = Identity::from_pkcs8(&doc).unwrap();
    let h = &r["headers"];
    let ts: u64 = h["x-brahma-ts"].as_str().unwrap().parse().unwrap();
    assert_eq!(ident.key, h["x-brahma-node"].as_str().unwrap());
    let msg = request_message(
        r["fn"].as_str().unwrap(),
        "post",
        ts,
        r["body"].as_str().unwrap().as_bytes(),
    );
    assert_eq!(ident.sign(&msg), h["x-brahma-sig"].as_str().unwrap());
    assert_eq!(
        request_message("node-dns", "post", 1700000000, b""),
        b"mybrahma-request-v1\nnode-dns\nPOST\n1700000000\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    // a CSR as the mothership expects it: empty subject, the one name, ECDSA P-256
    let k = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let der = make_csr(&k, "abc.node.example").unwrap();
    let csr = rcgen::CertificateSigningRequestParams::from_der(&der.into()).unwrap();
    assert_eq!(
        csr.params.subject_alt_names,
        vec![rcgen::SanType::DnsName(
            "abc.node.example".try_into().unwrap()
        )]
    );
    assert!(csr.params.distinguished_name.iter().next().is_none());
}

#[test]
fn domains_and_addresses() {
    assert_eq!(
        node_domain(Some("Nodes.Example.")).unwrap(),
        "nodes.example"
    );
    for bad in ["localhost", "a..b", "-a.b", "a-.b", "a b.c", "ä.com"] {
        assert!(node_domain(Some(bad)).is_err(), "{bad}");
    }
    for ok in [
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.10",
        "169.254.1.1",
        "100.64.0.1",
        "fd00::1",
        "fe80::1",
    ] {
        assert!(allowed_address(ok, true), "{ok}");
    }
    for no in [
        "8.8.8.8",
        "100.64.0.1x",
        "010.1.2.3",
        "FD00::1",
        "fd00:0::1",
        "fe80::1%eth0",
        "2001:db8::1",
        "::1",
    ] {
        assert!(!allowed_address(no, true), "{no}");
    }
    assert!(!allowed_address("100.64.0.1", false));
    let found = [
        "127.0.0.1",
        "192.168.1.9",
        "10.0.0.2",
        "fe80::1",
        "fd00::2",
        "8.8.8.8",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(
        lan_addresses(None, Some(found), true),
        (
            vec!["10.0.0.2".into(), "192.168.1.9".into()],
            vec!["fd00::2".into()]
        )
    );
    assert_eq!(
        lan_addresses(Some("192.168.7.7"), None, true),
        (vec!["192.168.7.7".into()], vec![])
    );
}

#[test]
fn renewal_timing() {
    assert_eq!(renew_at(0.0, 90.0, None, 0.5), 60.0);
    let w = json!({"start": "1970-01-01T00:00:10Z", "end": "1970-01-01T00:00:20Z"});
    assert_eq!(renew_at(0.0, 90.0, Some(&w), 0.5), 15.0);
    assert_eq!(renew_at(0.0, 12.0, Some(&w), 0.5), 12.0); // never after expiry
    let backwards = json!({"start": "1970-01-01T00:00:20Z", "end": "1970-01-01T00:00:10Z"});
    assert_eq!(renew_at(0.0, 90.0, Some(&backwards), 0.5), 60.0);
    assert_eq!(retry_delay(1, 0.5), RETRY_FIRST_S);
    assert_eq!(retry_delay(3, 0.5), 4.0 * RETRY_FIRST_S);
    assert_eq!(retry_delay(40, 0.0), 0.8 * RETRY_MAX_S);
    assert_eq!(ari_interval(None), ARI_DEFAULT_S);
    assert_eq!(ari_interval(Some("10")), ARI_MIN_S);
    assert_eq!(ari_interval(Some("7200")), 7200.0);
    assert_eq!(ari_interval(Some("soon")), ARI_DEFAULT_S);
}

#[test]
fn status_states() {
    let st = State {
        name: "x.nodes.test".into(),
        tls_port: 47181,
        not_before: 100.0,
        not_after: 200.0,
        ..State::default()
    };
    assert_eq!(status_of(&st, true, 150.0, false)["state"], "off");
    let s = status_of(&st, true, 150.0, true);
    assert_eq!(
        (s["state"].clone(), s["url"].clone()),
        (json!("ok"), json!("https://x.nodes.test:47181"))
    );
    let s = status_of(&st, true, 250.0, true);
    assert_eq!(s["state"], "expired");
    assert!(s["message"]
        .as_str()
        .unwrap()
        .contains("1970-01-01 00:03 UTC"));
    let failed = State {
        last_error: "nope".into(),
        ..st.clone()
    };
    assert_eq!(status_of(&failed, false, 150.0, true)["state"], "error");
    assert_eq!(status_of(&st, false, 150.0, true)["state"], "pending");
    let listen = State {
        listen_error: "port 47181: in use".into(),
        ..st.clone()
    };
    assert_eq!(status_of(&listen, true, 150.0, true)["state"], "error");
    // state.json: sorted keys, one-space indent, and it reads back
    let text = st.text();
    assert!(
        text.starts_with("{\n \"a\": [],\n \"aaaa\": [],\n \"ari_next\""),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<State>(&text).unwrap(), st);
}

/// The fake mothership: node-dns, node-cert (issuing from its CA) and ARI. `mode` makes node-cert
/// refuse ("rate") or answer with a certificate for another key ("other").
#[derive(Clone)]
struct Fake {
    ca: Arc<(rcgen::Certificate, rcgen::KeyPair)>,
    calls: Arc<Mutex<Vec<(String, Value)>>>,
    mode: Arc<Mutex<&'static str>>,
    base: Arc<Mutex<String>>,
}

fn verified(h: &HeaderMap, func: &str, body: &[u8]) -> bool {
    let g = |k: &str| {
        h.get(k)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    let ts: u64 = g("x-brahma-ts").parse().unwrap_or(0);
    crate::lanmesh::verify(
        &g("x-brahma-node"),
        &g("x-brahma-sig"),
        &request_message(func, "POST", ts, body),
    )
}

/// A JSON body with its content type (axum's `json` feature is off in this crate).
fn js(v: Value) -> ([(&'static str, &'static str); 1], String) {
    ([("content-type", "application/json")], v.to_string())
}

async fn node_dns(
    AxState(f): AxState<Fake>,
    h: HeaderMap,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    if !verified(&h, "node-dns", &body) {
        return (
            StatusCode::UNAUTHORIZED,
            js(json!({"error": "bad_signature"})),
        );
    }
    let v: Value = serde_json::from_slice(&body).unwrap();
    f.calls.lock().unwrap().push(("node-dns".into(), v.clone()));
    (StatusCode::OK, js(json!({"a": v["a"], "aaaa": v["aaaa"]})))
}

async fn node_cert(
    AxState(f): AxState<Fake>,
    h: HeaderMap,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    if !verified(&h, "node-cert", &body) {
        return (
            StatusCode::UNAUTHORIZED,
            js(json!({"error": "bad_signature"})),
        );
    }
    let v: Value = serde_json::from_slice(&body).unwrap();
    f.calls
        .lock()
        .unwrap()
        .push(("node-cert".into(), v.clone()));
    let mode = *f.mode.lock().unwrap();
    if mode == "rate" {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            js(json!({"error": "rate_limited", "retry_after": 5000})),
        );
    }
    let der = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(v["csr"].as_str().unwrap())
        .unwrap();
    let mut csr = rcgen::CertificateSigningRequestParams::from_der(&der.into()).unwrap();
    if mode == "other" {
        let k = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let p = rcgen::CertificateParams::new(vec!["other.test".to_string()]).unwrap();
        let c = p.signed_by(&k, &f.ca.0, &f.ca.1).unwrap();
        return (StatusCode::OK, js(json!({"certificate": c.pem()})));
    }
    csr.params.use_authority_key_identifier_extension = true;
    let leaf = csr.signed_by(&f.ca.0, &f.ca.1).unwrap();
    let base = f.base.lock().unwrap().clone();
    (
        StatusCode::OK,
        js(json!({
            "certificate": format!("{}{}", leaf.pem(), f.ca.0.pem()),
            "renewal_info": format!("{base}/ari"),
        })),
    )
}

async fn ari(UrlPath(id): UrlPath<String>, AxState(f): AxState<Fake>) -> impl IntoResponse {
    f.calls.lock().unwrap().push(("ari".into(), json!(id)));
    let now = time::OffsetDateTime::now_utc();
    let fmt = &time::format_description::well_known::Rfc3339;
    let w = json!({"suggestedWindow": {
        "start": (now + time::Duration::days(1)).format(fmt).unwrap(),
        "end": (now + time::Duration::days(2)).format(fmt).unwrap()}});
    ([("Retry-After", "7200")], js(w))
}

async fn fake() -> Fake {
    let mut p = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    p.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let k = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let ca = p.self_signed(&k).unwrap();
    let f = Fake {
        ca: Arc::new((ca, k)),
        calls: Arc::default(),
        mode: Arc::new(Mutex::new("issue")),
        base: Arc::default(),
    };
    let app = Router::new()
        .route("/node-dns", post(node_dns))
        .route("/node-cert", post(node_cert))
        .route("/ari/{id}", get(ari))
        .with_state(f.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    *f.base.lock().unwrap() = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    f
}

fn manager(home: &Path, f: &Fake, tls_port: u16) -> Manager {
    let mut m = Manager::new(&Config {
        home: home.to_path_buf(),
        identity_home: home.to_path_buf(),
        api: Some(f.base.lock().unwrap().clone()),
        domain: Some("nodes.test".into()),
        tls_port,
        bind: None,
        cgnat: true,
    })
    .unwrap();
    m.addresses = Box::new(|| (vec!["192.168.1.5".into()], vec!["fd00::5".into()]));
    m
}

#[tokio::test(flavor = "multi_thread")]
async fn names_addresses_and_certificates_through_the_mothership() {
    let dir = tempfile::tempdir().unwrap();
    let f = fake().await;
    let m = manager(dir.path(), &f, 47181);
    let ident = load_or_create_identity(dir.path()).unwrap();
    assert_eq!(
        m.name,
        format!(
            "{}.nodes.test",
            label(&hex::decode(&ident.key).unwrap()).unwrap()
        )
    );
    assert_eq!(m.status()["state"], "pending");
    assert!(m.due());

    assert!(m.publish(false).await);
    assert!(!m.publish(false).await, "unchanged addresses wait a day");
    let st = m.state();
    assert_eq!(
        (st.a.clone(), st.aaaa.clone()),
        (vec!["192.168.1.5".to_string()], vec!["fd00::5".to_string()])
    );

    // the running node's manager, and a renewal by another process (`brahma-expertd https --renew`)
    // written within the same timestamp tick: the text is compared, so it is still seen
    let node = manager(dir.path(), &f, 47181);
    assert_eq!(node.status()["state"], "pending");
    let state_json = dir.path().join(DIR).join("state.json");
    let was = std::fs::metadata(&state_json).unwrap().modified().unwrap();
    assert!(m.renew().await);
    std::fs::File::options()
        .write(true)
        .open(&state_json)
        .unwrap()
        .set_modified(was)
        .unwrap();
    assert_eq!(node.status()["state"], "ok");
    assert_eq!(node.state().not_after, m.state().not_after);
    let st = m.state();
    let s = m.status();
    assert_eq!(s["state"], "ok", "{s}");
    assert!(st.not_after > now() && st.renew_at < st.not_after);
    assert!(
        st.cert_id.as_deref().is_some_and(|c| c.contains('.')),
        "the ARI id from the leaf's AKI"
    );
    assert!(m.cert_path.exists() && m.key_path.exists());
    assert!(!dir.path().join(DIR).join("key.next.pem").exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&m.key_path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    assert!(!m.due());

    // ARI moves the renewal into its window, and Retry-After sets the next check
    let before = now();
    {
        let mut i = m.inner.lock().unwrap();
        i.state.ari_next = 0.0;
        m.save(&mut i);
    }
    m.check_ari().await;
    let st = m.state();
    assert!(st.renew_at > before + 86000.0 && st.renew_at < before + 2.0 * 86400.0 + 10.0);
    assert!((st.ari_next - before - 7200.0).abs() < 60.0);
    let calls = f.calls.lock().unwrap().clone();
    assert_eq!(
        calls.last().unwrap(),
        &("ari".to_string(), json!(st.cert_id.clone().unwrap()))
    );

    // a renewal names the certificate it replaces
    assert!(m.renew().await);
    let calls = f.calls.lock().unwrap().clone();
    let (_, body) = calls.iter().rev().find(|(k, _)| k == "node-cert").unwrap();
    assert!(body["replaces"].is_string());

    // refusals: a rate limit backs off at least as long as asked; a certificate for another key
    // is refused; the certificate on disk stays
    *f.mode.lock().unwrap() = "rate";
    let t = now();
    assert!(!m.renew().await);
    let st = m.state();
    assert_eq!(st.failures, 1);
    assert!(st.next_attempt >= t + 5000.0);
    assert!(st.last_error.contains("limit"), "{}", st.last_error);
    assert!(!dir.path().join(DIR).join("key.next.pem").exists());
    assert_eq!(m.status()["state"], "ok");
    *f.mode.lock().unwrap() = "other";
    assert!(!m.renew().await);
    assert!(m.state().last_error.contains("another key"));

    // another process (the CLI) sees the same state; a new domain starts over
    let again = manager(dir.path(), &f, 47181);
    assert_eq!(again.state().failures, 2);
    let mut other = Manager::new(&Config {
        home: dir.path().to_path_buf(),
        identity_home: dir.path().to_path_buf(),
        api: None,
        domain: Some("other.test".into()),
        tls_port: 1,
        bind: None,
        cgnat: true,
    })
    .unwrap();
    other.addresses = Box::new(|| (vec![], vec![]));
    assert_eq!(other.status()["state"], "off");
    assert_eq!(other.state().failures, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unreachable_mothership_is_an_error_with_a_retry() {
    let dir = tempfile::tempdir().unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    drop(l);
    let mut m = Manager::new(&Config {
        home: dir.path().to_path_buf(),
        identity_home: dir.path().to_path_buf(),
        api: Some(base),
        domain: Some("nodes.test".into()),
        tls_port: 47181,
        bind: None,
        cgnat: true,
    })
    .unwrap();
    m.addresses = Box::new(|| (vec![], vec![]));
    assert!(!m.publish(true).await);
    assert_eq!(m.state().dns_error, NO_ADDRESS);
    let t = now();
    assert!(!m.renew().await);
    let st = m.state();
    assert!(
        st.last_error.starts_with("could not reach the mothership"),
        "{}",
        st.last_error
    );
    assert!(st.next_attempt > t + 0.7 * RETRY_FIRST_S);
    assert_eq!(m.status()["state"], "error");
}

struct NoExperts;

impl Source for NoExperts {
    fn hosted(&self) -> Vec<String> {
        Vec::new()
    }
    fn is_hosted(&self, _: &str) -> bool {
        false
    }
    fn payload(&self, _: &str) -> Result<(Vec<u8>, usize, usize), &'static str> {
        Err("none")
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hub_serves_its_page_over_tls_with_the_issued_certificate() {
    let dir = tempfile::tempdir().unwrap();
    let f = fake().await;
    let tls_port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    // the node's certificate, as its loop would get it
    let m = manager(dir.path(), &f, tls_port);
    assert!(m.publish(true).await);
    assert!(m.renew().await);
    let browser = concat!(env!("CARGO_MANIFEST_DIR"), "/../../brahma/devices/browser");
    let api = f.base.lock().unwrap().clone();
    let hub = Hub::start(
        hub::Config {
            bind: "127.0.0.1".into(),
            port: 0,
            home: dir.path().to_path_buf(),
            mesh_key: None,
            node_id: 1,
            browser_dir: browser.into(),
            version: "1".into(),
            initial_timeout: hub::INITIAL_TIMEOUT,
            watch: hub::WATCH,
            https: Some(Config {
                home: dir.path().to_path_buf(),
                identity_home: dir.path().to_path_buf(),
                api: Some(api),
                domain: Some("nodes.test".into()),
                tls_port,
                bind: Some("127.0.0.1".into()),
                cgnat: true,
            }),
        },
        Arc::new(NoExperts),
    )
    .await
    .unwrap();
    assert_eq!(hub.stats()["tls_port"], tls_port);
    let info = hub.secure_info().unwrap();
    assert_eq!(info["state"], "ok", "{info}");
    assert_eq!(
        info["url"],
        format!("https://{}:{tls_port}/brahma/host", m.name)
    );

    let mut roots = rustls::RootCertStore::empty();
    roots.add(f.ca.0.der().clone()).unwrap();
    let cfg = rustls::ClientConfig::builder_with_provider(crate::tls::provider())
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let get = |path: &'static str| {
        let (cfg, name) = (cfg.clone(), m.name.clone());
        async move {
            let tcp = tokio::net::TcpStream::connect(("127.0.0.1", tls_port))
                .await
                .unwrap();
            let sn = rustls_pki_types::ServerName::try_from(name.clone()).unwrap();
            let mut s = tokio_rustls::TlsConnector::from(Arc::new(cfg))
                .connect(sn, tcp)
                .await
                .unwrap();
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            s.write_all(
                format!("GET {path} HTTP/1.1\r\nHost: {name}:{tls_port}\r\n\r\n").as_bytes(),
            )
            .await
            .unwrap();
            let mut out = Vec::new();
            let _ = s.read_to_end(&mut out).await;
            String::from_utf8_lossy(&out).into_owned()
        }
    };
    let page = get("/brahma/host/ping").await;
    assert!(
        page.starts_with("HTTP/1.1 200") && page.ends_with("ok\n"),
        "{page}"
    );
    let page = get("/brahma/host").await;
    assert!(
        page.contains(&format!("connect-src 'self' wss://{}:{tls_port};", m.name)),
        "{page}"
    );

    // a renewed certificate is loaded into the running listener
    let old = std::fs::read(&m.cert_path).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(m.renew().await);
    assert_ne!(std::fs::read(&m.cert_path).unwrap(), old);
    assert!(hub.reload_tls().await);
    assert!(get("/brahma/host/ping").await.ends_with("ok\n"));
    hub.stop().await;
}
