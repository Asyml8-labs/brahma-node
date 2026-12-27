// SPDX-License-Identifier: AGPL-3.0-only
//! Hub tests.

use super::*;

#[test]
fn experts_order_by_layer_then_index() {
    let mut v = vec!["L10.E2", "L2.E11", "x", "L2.E3", "L2.Ex"];
    v.sort_by_key(|e| order(e));
    assert_eq!(v, ["L2.E3", "L2.E11", "L10.E2", "L2.Ex", "x"]);
}

#[test]
fn page_hosts_and_secure_origins() {
    for h in ["a.b:8080", "localhost", "[fd00::1]:9", "10.0.0.1:80"] {
        assert!(plain_host(h), "{h}");
    }
    for h in ["", "a b", "[]:1", "[zz]:1", "a:\"x"] {
        assert!(!plain_host(h), "{h}");
    }
    assert!(secure_origin("https://abc.nodes.test:8443"));
    for o in [
        "http://a:1",
        "https://a",
        "https://A.b:1",
        "https://a:123456",
        "https://a:1x",
    ] {
        assert!(!secure_origin(o), "{o}");
    }
}

#[test]
fn a_device_must_take_every_encoding() {
    use apb::Encoding as E;
    let mut c = apb::Capabilities {
        encodings: vec![E::Fp32 as i32, E::Fp16 as i32, E::Int8 as i32],
        ..Default::default()
    };
    assert!(check_caps(&c).is_err());
    c.encodings.push(E::Int4 as i32);
    assert!(check_caps(&c).is_ok());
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

fn session(expert: &str) -> Arc<Session> {
    let now = mono();
    Arc::new(Session {
        device_id: "d-1".into(),
        name: String::new(),
        platform: String::new(),
        app_version: String::new(),
        connected_at: 0.0,
        out: tokio::sync::Mutex::new(Out {
            w: Box::new(tokio::io::sink()),
            sealer: wire::Sealer::new(&[0; 32], [0; 4]),
        }),
        s: Mutex::new(SessState {
            caps: apb::Capabilities::default(),
            budget: 0,
            max_inflight: 1,
            assigned: HashMap::from([(expert.to_string(), 1)]),
            loaded: HashSet::new(),
            refused: HashSet::new(),
            pending: HashMap::new(),
            next_call: 1,
            ewma_ms: None,
            timeout: Duration::from_secs(1),
            lat: VecDeque::new(),
            n: Counts::default(),
            last_rx: now,
            last_tx: now,
            closed: false,
        }),
        replan: AtomicBool::new(false),
        wake: tokio::sync::Notify::new(),
        ending: AtomicBool::new(false),
        stop: tokio::sync::watch::channel(false).0,
        tasks: Mutex::new(Vec::new()),
    })
}

#[tokio::test]
async fn an_expert_loaded_after_its_session_ended_gets_no_route() {
    let home = std::env::temp_dir().join(format!("brahma-hub-ended-{}", std::process::id()));
    let cfg = Config {
        bind: "127.0.0.1".into(),
        port: 0,
        home: home.clone(),
        mesh_key: None,
        node_id: 1,
        browser_dir: home.clone(),
        version: String::new(),
        initial_timeout: Duration::from_secs(1),
        watch: Duration::from_secs(60),
        https: None,
    };
    let hub = Hub::start(cfg, Arc::new(NoExperts)).await.unwrap();
    let loaded = || apb::Loaded {
        expert_id: "L0.E1".into(),
        ok: true,
        ..Default::default()
    };
    let s = session("L0.E1");
    hub.on_loaded(&s, loaded());
    assert!(hub.st.lock().unwrap().routes.contains_key("L0.E1"));
    hub.end(&s, Some("revoked"), None).await;
    assert!(hub.st.lock().unwrap().routes.is_empty());
    hub.on_loaded(&s, loaded()); // it crossed with the revocation
    assert!(hub.st.lock().unwrap().routes.is_empty());
    let _ = std::fs::remove_dir_all(&home);
}
