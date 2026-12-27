// SPDX-License-Identifier: AGPL-3.0-only
//! Chats placed on a less busy LAN member (chatplace.rs, roadmap 5b): a busy node hands a new chat
//! to the owner's other machine, and the caller sees the same events and the same reply. Two
//! in-process fronts on loopback, in one LAN view (discovery over multicast on 127.0.0.1), each
//! with a stand-in chat service whose replies follow from the prompt alone.

mod chatplace {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use brahma_dataplane::chat::{
        ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo,
    };
    use brahma_dataplane::chatplace::{candidates, place, LOAD_TIMEOUT, MAX_RUNNING};
    use brahma_dataplane::client::{DataPlane, Trust};
    use brahma_dataplane::compute::{LayerCompute, Native};
    use brahma_dataplane::expertd::{self, Running};
    use brahma_dataplane::meshca;
    use brahma_dataplane::pb;
    use brahma_dataplane::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
    use brahma_dataplane::server::{token_hash, Session};
    use serde_json::{json, Value};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::sync::mpsc;

    const KEY: &str = "chatplace-mesh-key";
    const SECRET: &[u8] = b"chatplace-control-secret-32-byte";
    const MODEL_ID: &str = "0011223344556677";
    const XSS: &str = "<img src=x onerror=alert(1)>\"'`&";
    const Q: &str = "Where does attention run, and which nodes host the experts for this chat?";

    /// A chat service whose reply is the prompt's last message, word by word, backwards.
    struct Fake {
        node: u32,
        active: Arc<AtomicUsize>,
        /// chats the test says run here besides
        extra: AtomicUsize,
        /// load() calls (a member answers chat_load with two)
        loads: AtomicUsize,
        step: Mutex<Duration>,
        /// prompts this node's prefix cache holds
        cached: Mutex<HashSet<String>>,
        refuse: AtomicBool,
        /// what a hostile member would send: markup in every field the page shows
        markup: AtomicBool,
    }

    fn fake(node: u32) -> Arc<Fake> {
        Arc::new(Fake {
            node,
            active: Arc::default(),
            extra: AtomicUsize::new(0),
            loads: AtomicUsize::new(0),
            step: Mutex::new(Duration::from_millis(5)),
            cached: Mutex::default(),
            refuse: AtomicBool::new(false),
            markup: AtomicBool::new(false),
        })
    }

    fn last_message(req: &ChatRequest) -> String {
        req.messages
            .as_ref()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .map_or_else(|| req.prompt.clone(), str::to_string)
    }

    impl ChatService for Fake {
        fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
            if self.refuse.load(Ordering::Relaxed) {
                return Err(ChatError::Busy("every slot is busy".into()));
            }
            if let Some(m) = req
                .model
                .as_deref()
                .filter(|m| !["tiny", "coder"].contains(m))
            {
                return Err(ChatError::NoModel(format!("no model {m}")));
            }
            let q = last_message(&req);
            let mut words: Vec<String> = q.split_whitespace().rev().map(String::from).collect();
            let n = words.len();
            words = words
                .into_iter()
                .cycle()
                .take(req.max_new.unwrap_or(usize::MAX).min(n * 100))
                .collect();
            let (tx, events) = mpsc::unbounded_channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let (c, active, node) = (cancel.clone(), self.active.clone(), self.node);
            let step = *self.step.lock().unwrap();
            let markup = self.markup.load(Ordering::Relaxed);
            active.fetch_add(1, Ordering::Relaxed);
            tokio::spawn(async move {
                let shown = |v: Value| if markup { json!(XSS) } else { v };
                let _ = tx.send(json!({"type": "prefill", "tokens": shown(json!(n)), "ms": 1.0}));
                let (mut text, mut stop, mut k) = (String::new(), "length", 0);
                for (i, w) in words.iter().enumerate() {
                    if c.load(Ordering::Relaxed) {
                        stop = "cancel";
                        break;
                    }
                    tokio::time::sleep(step).await;
                    let t = if markup {
                        format!("{w} <b> ")
                    } else {
                        format!("{w} ")
                    };
                    text.push_str(&t);
                    k += 1;
                    let _ = tx.send(json!({"type": "token", "text": t, "id": i, "step": i,
                        "ms": shown(json!(1.0)), "calls": [{"layer": 0, "expert": "L0.E1", "host": node,
                        "board": 1, "enc": "fp16", "ms": 1.0, "act": [0.1, 0.2], "row": [1, 2]}]}));
                }
                active.fetch_sub(1, Ordering::Relaxed);
                let _ = tx.send(json!({"type": "result", "text": text, "prompt_tokens": n,
                    "cached_tokens": 0, "new_tokens": shown(json!(k)), "ttft_s": 0.001,
                    "token_latency_s": [], "elapsed_s": 0.01, "stop": stop, "node": node,
                    "model": "tiny", "privacy": {"mode": "private"}}));
            });
            Ok(ChatHandle { events, cancel })
        }

        fn models(&self) -> Vec<ModelInfo> {
            let m = |id: &str, primary| ModelInfo {
                id: id.into(),
                path: String::new(),
                primary,
                bytes: 0,
                family: "qwen3_moe".into(),
            };
            vec![m("tiny", true), m("coder", false)]
        }

        fn load(&self, _model: Option<&str>) -> Load {
            self.loads.fetch_add(1, Ordering::Relaxed);
            Load {
                active: self.active.load(Ordering::Relaxed) + self.extra.load(Ordering::Relaxed),
                in_pass: 0,
                queued: 0,
            }
        }

        fn node_id(&self) -> u32 {
            self.node
        }

        fn cached_share(&self, req: &ChatRequest) -> f64 {
            if self.cached.lock().unwrap().contains(&last_message(req)) {
                0.9
            } else {
                0.0
            }
        }
    }

    fn free_udp() -> u16 {
        std::net::UdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    fn self_signed() -> (Vec<u8>, Vec<u8>, rustls_pki_types::CertificateDer<'static>) {
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let params = rcgen::CertificateParams::new(vec![meshca::TLS_NAME.to_string()]).unwrap();
        let cert = params.self_signed(&key).unwrap();
        (
            cert.pem().into_bytes(),
            key.serialize_pem().into_bytes(),
            cert.der().clone(),
        )
    }

    async fn ctl(r: &Running, req: Value) -> Value {
        let s = tokio::net::TcpStream::connect(r.control.unwrap())
            .await
            .unwrap();
        let (rd, mut w) = s.into_split();
        let mut lines = BufReader::new(rd).lines();
        let hello: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        let challenge = hex::decode(hello["challenge"].as_str().unwrap()).unwrap();
        let mac = hex::encode(brahma_dataplane::control::answer(SECRET, &challenge));
        w.write_all(format!("{}\n", json!({"auth": mac})).as_bytes())
            .await
            .unwrap();
        lines.next_line().await.unwrap();
        w.write_all(format!("{req}\n").as_bytes()).await.unwrap();
        serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
    }

    async fn start(federation: Option<(Vec<u8>, Vec<u8>)>, svc: Arc<Fake>) -> Running {
        let r = expertd::start(expertd::Config {
            files: None,
            listen: "127.0.0.1:0".parse().unwrap(),
            mesh_key: Some(KEY.into()),
            insecure_lan: false,
            control: Some(expertd::Control {
                addr: "127.0.0.1:0".parse().unwrap(),
                secret: SECRET.to_vec(),
            }),
            threads: 1,
            queue_rows: 16,
            quic: None,
            federation: federation.map(|(c, k)| ("127.0.0.1:0".parse().unwrap(), c, k)),
            compute: Arc::new(Native) as Arc<dyn LayerCompute>,
            chat: None,
            generate: None,
        })
        .await
        .unwrap();
        r.engine.chats.set_service(svc);
        r
    }

    /// The front joins the LAN view on discovery port `udp` (beacons signed with the mesh key).
    async fn join(r: &Running, nid: i64, udp: u16) {
        let info = json!({"node_id": nid, "host": "127.0.0.1", "port": r.listen.port(), "board": 1,
            "tier": "mid", "capacity": 1.0, "software": "0.5.0", "protocol": "6.0",
            "model_id": MODEL_ID, "coordinator": nid == 1});
        let cfg = json!({"group": "239.255.10.7", "port": udp, "interface": "127.0.0.1",
                         "interval_s": 0.1, "miss_limit": 3});
        let v = ctl(
            r,
            json!({"op": "membership", "info": info, "unicast": [], "config": cfg}),
        )
        .await;
        assert_eq!(v["ok"], true, "{v}");
    }

    async fn until(mut cond: impl FnMut() -> bool, secs: f64) -> bool {
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < secs {
            if cond() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        cond()
    }

    struct Mesh {
        n1: Running,
        n2: Running,
        f1: Arc<Fake>,
        f2: Arc<Fake>,
    }

    impl Mesh {
        async fn stop(self) {
            for r in [&self.n1, &self.n2] {
                r.engine.membership.stop().await;
            }
        }
    }

    /// Node 1 and node 2, each hearing the other's beacons.
    async fn mesh() -> Mesh {
        let (f1, f2) = (fake(1), fake(2));
        let n1 = start(None, f1.clone()).await;
        let n2 = start(None, f2.clone()).await;
        let udp = free_udp();
        join(&n1, 1, udp).await;
        join(&n2, 2, udp).await;
        let ids =
            |r: &Running| -> Vec<i64> { candidates(&r.engine).iter().map(|m| m.id).collect() };
        assert!(
            until(|| ids(&n1) == [2] && ids(&n2) == [1], 10.0).await,
            "{:?} {:?}",
            ids(&n1),
            ids(&n2)
        );
        Mesh { n1, n2, f1, f2 }
    }

    fn ask(q: &str, extra: Value) -> ChatRequest {
        let mut v = json!({"messages": [{"role": "user", "content": q}], "max_new": 6,
                           "temperature": 0, "privacy_mode": "private", "cache_scope": "alice"});
        if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
            o.extend(e);
        }
        ChatRequest::from_json(&v).unwrap()
    }

    /// Every event of a reply, the last being its result (or error).
    async fn drain(mut h: ChatHandle) -> Vec<Value> {
        let mut out = Vec::new();
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(30), h.events.recv())
            .await
            .expect("the reply stalled")
        {
            out.push(ev);
        }
        out
    }

    fn result(evs: &[Value]) -> &Value {
        let r = evs.last().expect("no events");
        assert_eq!(r["type"], "result", "{r}");
        assert_eq!(evs.iter().filter(|e| e["type"] == "result").count(), 1);
        r
    }

    fn taken(r: &Running) -> Value {
        r.engine.chats.stats()["taken"].clone()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_idle_node_keeps_its_chat_and_a_busy_one_hands_it_on() {
        let m = mesh().await;
        let here = drain(
            place(&m.n1.engine, ask(Q, json!({"cache_scope": "ref"})))
                .await
                .unwrap(),
        )
        .await;
        m.f1.extra.store(3, Ordering::Relaxed); // three chats already run on node 1
        let moved = drain(place(&m.n1.engine, ask(Q, json!({}))).await.unwrap()).await;
        m.f1.extra.store(0, Ordering::Relaxed);
        let (h, r) = (result(&here), result(&moved));
        assert!(h["node"] == 1 && h.get("placed_on").is_none(), "{h}");
        assert!(r["placed_on"] == 2 && r["node"] == 2, "{r}");
        assert_eq!(r["text"], h["text"]); // the same reply
        assert_eq!(moved[0]["type"], "prefill");
        let tok = moved.iter().find(|e| e["type"] == "token").expect("tokens");
        // a member's per-token calls carry what the page shows only
        assert_eq!(
            tok["calls"],
            json!([{"layer": 0, "expert": "L0.E1", "host": 2, "board": 1, "enc": "fp16", "ms": 1.0}])
        );
        let st = m.n1.engine.chats.stats();
        assert!(st["moved"] == 1 && st["local"] == 1, "{st}");
        assert!(
            until(|| taken(&m.n2)["finished"] == 1, 5.0).await,
            "{}",
            taken(&m.n2)
        );
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn small_differences_and_cached_prompts_stay_here() {
        let m = mesh().await;
        let other = "Something not cached at all, a new question.";
        m.f1.cached
            .lock()
            .unwrap()
            .extend([Q.to_string(), other.to_string()]);
        m.f1.extra.store(1, Ordering::Relaxed); // one chat here, none there: under the margin
        let a = drain(
            place(&m.n1.engine, ask("A fresh question here.", json!({})))
                .await
                .unwrap(),
        )
        .await;
        m.f1.extra.store(3, Ordering::Relaxed); // now well over it, but these prompts are cached here
        let b = drain(place(&m.n1.engine, ask(Q, json!({}))).await.unwrap()).await;
        let c = drain(place(&m.n1.engine, ask(other, json!({}))).await.unwrap()).await;
        for evs in [&a, &b, &c] {
            assert_eq!(result(evs)["node"], 1);
        }
        let st = m.n1.engine.chats.stats();
        assert!(st["moved"] == 0 && st["kept_cached"] == 2, "{st}");
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cancelling_the_chat_cancels_it_on_the_member() {
        let m = mesh().await;
        m.f1.extra.store(3, Ordering::Relaxed);
        *m.f2.step.lock().unwrap() = Duration::from_millis(20);
        let mut h = place(&m.n1.engine, ask(Q, json!({"max_new": 400})))
            .await
            .unwrap();
        loop {
            let ev = h.events.recv().await.expect("a token");
            if ev["type"] == "token" {
                break;
            }
        }
        h.cancel.store(true, Ordering::Relaxed);
        let rest = drain(h).await;
        let r = result(&rest);
        assert!(r["stop"] == "cancel" && r["placed_on"] == 2, "{r}");
        assert!(r["text"].as_str().unwrap().split_whitespace().count() < 400);
        assert!(until(|| taken(&m.n2)["running"] == 0, 5.0).await);
        let t = taken(&m.n2);
        assert!(t["cancelled"] == 1 && t["finished"] == 0, "{t}");
        assert_eq!(m.f2.active.load(Ordering::Relaxed), 0);
        assert!(until(|| m.n1.engine.chats.stats()["sent"] == json!({}), 5.0).await);
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_placed_chat_whose_caller_went_away_is_cancelled_on_the_member() {
        let m = mesh().await;
        m.f1.extra.store(3, Ordering::Relaxed);
        *m.f2.step.lock().unwrap() = Duration::from_millis(20);
        let mut h = place(&m.n1.engine, ask(Q, json!({"max_new": 400})))
            .await
            .unwrap();
        loop {
            let ev = h.events.recv().await.expect("a token");
            if ev["type"] == "token" {
                break;
            }
        }
        drop(h); // the page went away
        assert!(
            until(|| taken(&m.n2)["running"] == 0, 10.0).await,
            "{}",
            taken(&m.n2)
        );
        assert_eq!(taken(&m.n2)["cancelled"], 1);
        assert_eq!(m.f2.active.load(Ordering::Relaxed), 0);
        assert!(until(|| m.n1.engine.chats.stats()["sent"] == json!({}), 5.0).await);
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn placement_off_or_refused_runs_here() {
        let m = mesh().await;
        m.f1.extra.store(3, Ordering::Relaxed);
        m.n2.engine.chats.set_placement(false); // the member does not take chats
        let a = drain(place(&m.n1.engine, ask(Q, json!({}))).await.unwrap()).await;
        m.n2.engine.chats.set_placement(true);
        m.n1.engine.chats.set_placement(false); // this node does not hand them on
        let b = drain(
            place(
                &m.n1.engine,
                ask("A second, different question.", json!({})),
            )
            .await
            .unwrap(),
        )
        .await;
        m.n1.engine.chats.set_placement(true);
        m.f2.refuse.store(true, Ordering::Relaxed); // the member refuses at chat_start
        tokio::time::sleep(LOAD_TIMEOUT * 2).await; // members are asked again, not the "off" answer reused
        let c = drain(
            place(&m.n1.engine, ask("A third one.", json!({})))
                .await
                .unwrap(),
        )
        .await;
        for evs in [&a, &b, &c] {
            let r = result(evs);
            assert!(r["node"] == 1 && r.get("placed_on").is_none(), "{r}");
        }
        let st = m.n1.engine.chats.stats();
        assert!(
            st["moved"] == 0 && st["local"] == 3 && st["fallbacks"] == 1,
            "{st}"
        );
        // a chat for a model this node does not have is refused here, wherever it would run
        let e = place(&m.n1.engine, ask(Q, json!({"model": "nope"})))
            .await
            .err();
        assert!(matches!(e, Some(ChatError::NoModel(_))), "{e:?}");
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn chats_arriving_together_are_shared_out() {
        // Six chats at once on an idle node: each decision counts the chats decided before it,
        // though none has ended yet, so some go to the member and not all of them.
        let m = mesh().await;
        *m.f1.step.lock().unwrap() = Duration::from_millis(30);
        *m.f2.step.lock().unwrap() = Duration::from_millis(30);
        let qs: Vec<String> = (0..6)
            .map(|i| format!("Question number {i}: which layer runs on which machine, and why?"))
            .collect();
        let mut refs = Vec::new();
        for (i, q) in qs.iter().enumerate() {
            let scope = json!({"cache_scope": format!("ref{i}")});
            refs.push(drain(place(&m.n1.engine, ask(q, scope)).await.unwrap()).await);
        }
        let st0 = m.n1.engine.chats.stats();
        let asks0 = m.n1.engine.chats.placer.asks.load(Ordering::Relaxed);
        let handles = futures::future::join_all(qs.iter().enumerate().map(|(i, q)| {
            place(
                &m.n1.engine,
                ask(q, json!({"cache_scope": format!("b{i}")})),
            )
        }))
        .await;
        let got = futures::future::join_all(handles.into_iter().map(|h| drain(h.unwrap()))).await;
        let asks = m.n1.engine.chats.placer.asks.load(Ordering::Relaxed) - asks0;
        assert!(
            asks <= 2,
            "the burst asks members once, not per chat: {asks}"
        );
        assert!(
            refs.iter().all(|r| result(r)["node"] == 1) && st0["moved"] == 0,
            "{st0}"
        );
        let on2 = got.iter().filter(|g| result(g)["placed_on"] == 2).count();
        assert!((1..got.len()).contains(&on2), "{on2} of {}", got.len());
        let texts = |v: &[Vec<Value>]| -> Vec<Value> {
            v.iter().map(|g| result(g)["text"].clone()).collect()
        };
        assert_eq!(texts(&got), texts(&refs)); // the same replies wherever they ran
        assert!(
            until(
                || {
                    let st = m.n1.engine.chats.stats();
                    st["inflight"] == 0 && st["sent"] == json!({})
                },
                5.0
            )
            .await,
            "{}",
            m.n1.engine.chats.stats()
        );
        m.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_placed_chats_events_and_result_reach_the_caller_as_plain_data() {
        let m = mesh().await;
        m.f1.extra.store(3, Ordering::Relaxed);
        m.f2.markup.store(true, Ordering::Relaxed);
        let evs = drain(place(&m.n1.engine, ask(Q, json!({}))).await.unwrap()).await;
        let r = result(&evs);
        assert_eq!(r["placed_on"], 2);
        let clean = |v: &Value| !v.as_str().unwrap().chars().any(|c| "<>&\"'`".contains(c));
        assert!(
            clean(&evs[0]["tokens"]) && clean(&r["new_tokens"]),
            "{} {r}",
            evs[0]
        );
        for e in evs.iter().filter(|e| e["type"] == "token") {
            assert!(clean(&e["ms"]), "{e}");
            assert!(e["text"].as_str().unwrap().contains("<b>")); // model text: the page escapes it
        }
        assert!(r["text"].as_str().unwrap().contains("<b>"));
        m.stop().await;
    }

    /// `--chat-placement off` is about LAN members' chats: a member's `chat_start` is refused, the
    /// node's own Python (hfengine.generate streaming over the control channel) still runs its
    /// chats here and reads their events.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn placement_off_still_runs_the_nodes_own_chats() {
        let svc = fake(2);
        let r = start(None, svc.clone()).await;
        r.engine.chats.set_placement(false);
        let dp = DataPlane::new(Some(KEY)).unwrap();
        let mut lan =
            ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap());
        let ask = json!({"prompt": "one two three", "max_new": 5});
        let member = lan
            .control(pb::ControlRequest {
                op: "chat_start".into(),
                json: ask.to_string(),
            })
            .await
            .unwrap()
            .into_inner();
        assert!(
            !member.ok && member.error.starts_with("PermissionError"),
            "{member:?}"
        );
        let v = ctl(
            &r,
            json!({"op": "chat_start", "prompt": "one two three", "max_new": 5}),
        )
        .await;
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(v["node"], 2);
        let id = v["id"].as_str().unwrap().to_string();
        let mut after = 0;
        let last = loop {
            let e = ctl(
                &r,
                json!({"op": "chat_events", "id": id, "after": after, "wait_s": 1.0}),
            )
            .await;
            assert_eq!(e["ok"], true, "{e}");
            after = e["next"].as_u64().unwrap();
            if e["done"] == true {
                break e;
            }
        };
        assert!(
            last["error"].is_null() && last["result"]["new_tokens"] == 5,
            "{last}"
        );
        let load = ctl(&r, json!({"op": "chat_load"})).await;
        assert_eq!(load["accepts"], false, "{load}");
        assert_eq!(taken(&r)["started"], 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn remote_chats_are_capped_and_lan_only() {
        let svc = fake(2);
        *svc.step.lock().unwrap() = Duration::from_millis(50);
        let (c, k, der) = self_signed();
        let r = start(Some((c, k)), svc.clone()).await;
        let dp = DataPlane::new(Some(KEY)).unwrap();
        let mut lan =
            ClusterMeshServiceClient::new(dp.channel(&r.listen.to_string(), &Trust::Lan).unwrap());
        let control = |op: &str, p: Value| pb::ControlRequest {
            op: op.into(),
            json: p.to_string(),
        };
        let start_one = json!({"prompt": "one two three four five six seven eight", "max_new": 40});
        let typo = lan
            .control(control(
                "chat_start",
                json!({"prompt": "x", "privacy_mode": "mesj"}),
            ))
            .await
            .unwrap()
            .into_inner();
        assert!(!typo.ok && typo.error.starts_with("ValueError"), "{typo:?}");
        let mut ids = Vec::new();
        for _ in 0..MAX_RUNNING {
            let a = lan
                .control(control("chat_start", start_one.clone()))
                .await
                .unwrap()
                .into_inner();
            assert!(a.ok, "{a:?}");
            let v: Value = serde_json::from_str(&a.json).unwrap();
            assert_eq!(v["node"], 2);
            ids.push(v["id"].as_str().unwrap().to_string());
        }
        let refused = lan
            .control(control("chat_start", start_one.clone()))
            .await
            .unwrap()
            .into_inner();
        assert!(
            !refused.ok && refused.error.starts_with("PermissionError"),
            "{refused:?}"
        );
        // the local node's callers: the same ops on the control channel
        let v = ctl(&r, json!({"op": "chat_cancel", "id": ids[1]})).await;
        assert!(v["ok"] == true && v["held"] == true, "{v}");
        // the events of one, after a cursor, then all of them once it is done
        let mut after = 0;
        let mut seen = Vec::new();
        let last = loop {
            let a = lan
                .control(control(
                    "chat_events",
                    json!({"id": ids[0], "after": after, "wait_s": 1.0}),
                ))
                .await
                .unwrap()
                .into_inner();
            let v: Value = serde_json::from_str(&a.json).unwrap();
            seen.extend(v["events"].as_array().unwrap().iter().cloned());
            after = v["next"].as_u64().unwrap();
            if v["done"] == true {
                break v;
            }
        };
        assert_eq!(seen.len() as u64, after);
        assert!(
            last["error"].is_null() && last["result"]["new_tokens"] == 40,
            "{last}"
        );
        let unknown = lan
            .control(control("chat_events", json!({"id": "nope"})))
            .await
            .unwrap()
            .into_inner();
        assert!(!unknown.ok && unknown.error.starts_with("KeyError"));
        let v = ctl(&r, json!({"op": "chat_load"})).await;
        assert!(
            v["ok"] == true && v["model"] == "tiny" && v["accepts"] == true,
            "{v}"
        );
        assert_eq!(v["models"], json!(["tiny", "coder"]));
        assert!(until(|| taken(&r)["running"] == 0, 10.0).await);
        let t = taken(&r);
        assert!(
            t["finished"] == 7 && t["cancelled"] == 1 && t["started"] == 8,
            "{t}"
        );
        // room again
        let a = lan
            .control(control("chat_start", start_one))
            .await
            .unwrap()
            .into_inner();
        assert!(a.ok, "{a:?}");
        // a federated peer, with a session or without, gets none of the ops
        r.engine.sessions.lock().unwrap().insert(
            token_hash("trusted"),
            Session {
                expires: 4e9,
                node_id: 8,
                trusted: true,
                key: "k8".into(),
            },
        );
        let t = Trust::Pinned {
            cert: der,
            session: None,
        };
        let mut fed = ClusterMeshServiceClient::new(
            dp.channel(&r.federation.unwrap().to_string(), &t).unwrap(),
        );
        for op in ["chat_start", "chat_events", "chat_cancel", "chat_load"] {
            for token in [Some("trusted"), None] {
                let mut req = tonic::Request::new(control(op, json!({"prompt": "x"})));
                if let Some(tk) = token {
                    req.metadata_mut()
                        .insert("brahma-session", tk.parse().unwrap());
                }
                let e = fed.control(req).await.unwrap_err();
                assert_eq!(e.code(), tonic::Code::PermissionDenied, "{op}: {e:?}");
            }
        }
        assert_eq!(taken(&r)["started"], 9);
    }
}
