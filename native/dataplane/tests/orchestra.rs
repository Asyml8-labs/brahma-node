// SPDX-License-Identifier: AGPL-3.0-only
//! The generation-side orchestration in the front: the knowledge layer (chat/knowledge.rs, from
//! tests/test_knowledge.py), the layer cake (chat/layers.rs, from tests/test_layercake.py) and
//! the multiplexer (chat/mux.rs), with stand-in models, and both modes
//! through the chat page's /api/chat.

mod orchestra {
    use std::collections::{HashMap, HashSet};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, Weak};
    use std::time::{Duration, Instant};

    use axum::body::Body;
    use brahma_dataplane::chat::knowledge::{
        self as kn, compact_messages, doc_digest, documents_of, facts_from, normalize,
        parse_triples, question_start, Extractor, Fact, Host, Knowledge, Schema, Settings, Store,
    };
    use brahma_dataplane::chat::layers::{
        self as lc, facts_near, with_system, Config, Context, LFact, Layer, Plan,
    };
    use brahma_dataplane::chat::mux::{self, TierFn};
    use brahma_dataplane::chat::orchestra::Orchestra;
    use brahma_dataplane::chat::reason::{triple, Triple, RDF_TYPE, SUBCLASS};
    use brahma_dataplane::chat::sqlite::{Arg, Db};
    use brahma_dataplane::chat::{
        ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo,
    };
    use brahma_dataplane::chatapi::{chat_routes, ChatPage, DefaultPrep};
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use tokio::sync::mpsc;
    use tower::ServiceExt as _;

    fn s3(s: &str, p: &str, o: &str) -> (String, String, String) {
        (s.into(), p.into(), o.into())
    }

    /// Waits up to 5 s for `f`.
    fn until(what: &str, f: impl Fn() -> bool) {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(5), "timed out: {what}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    // -- knowledge: reading facts -------------------------------------------------------------

    #[test]
    fn terms_are_normalized_and_bounded() {
        assert_eq!(
            normalize("  \"The  TCP   protocol\". ", kn::MAX_TERM).as_deref(),
            Some("the tcp protocol")
        );
        assert_eq!(normalize(&"x".repeat(kn::MAX_TERM + 1), kn::MAX_TERM), None);
        assert_eq!(normalize("<script>", kn::MAX_TERM), None);
        assert_eq!(normalize("  .. ", kn::MAX_TERM), None);
    }

    #[test]
    fn triples_parse_from_json_lists_and_pipes_and_junk_is_skipped() {
        let text = [
            r#"{"s": "Python", "p": "is a", "o": "language"}"#,
            r#"["Rust", "uses", "LLVM"],"#,
            "Brahma | runs on | Macs",
            "not a fact",
            r#"{"s": "broken""#,
            r#"{"subject": "a", "predicate": "b"}"#,
        ]
        .join("\n");
        assert_eq!(
            parse_triples(&text),
            vec![
                s3("Python", "is a", "language"),
                s3("Rust", "uses", "LLVM"),
                s3("Brahma", "runs on", "Macs")
            ]
        );
    }

    #[test]
    fn only_facts_grounded_in_the_text_are_kept() {
        let text = "Brahma is a mesh. It runs on Macs and Linux machines.";
        let facts = facts_from(
            &[
                s3("Brahma", "is a", "mesh"),
                s3("Brahma", "runs on", "Windows"), // Windows: never said
                s3("Brahma", "is a", "mesh"),
                s3("mesh", "is a", "mesh"),
            ],
            text,
            "document",
        );
        let got: Vec<_> = facts.iter().map(|f| s3(&f.s, &f.p, &f.o)).collect();
        assert_eq!(got, vec![s3("brahma", RDF_TYPE, "mesh")]);
        assert_eq!(
            (facts[0].source.as_str(), facts[0].confidence),
            ("document", 0.7)
        );
        let many: Vec<_> = (0..100)
            .map(|i| s3(&format!("w{i}"), "is a", "thing"))
            .collect();
        let words = (0..100)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
            + " thing";
        assert_eq!(
            facts_from(&many, &words, "reply").len(),
            kn::MAX_FACTS_PER_PASS
        );
    }

    #[test]
    fn documents_are_the_fixed_part_not_the_question() {
        let msgs = vec![
            json!({"role": "system", "content": "You help with networking."}),
            json!({"role": "user", "content": "<attachment name=\"a.txt\">TCP is a protocol.</attachment>\nWhat is TCP?"}),
            json!({"role": "assistant", "content": "TCP is a transport protocol."}),
            json!({"role": "user", "content": "And UDP?"}),
        ];
        assert_eq!(
            documents_of(&msgs),
            vec![
                "You help with networking.".to_string(),
                "<attachment name=\"a.txt\">TCP is a protocol.</attachment>".to_string()
            ]
        );
    }

    /// (seen, confidence, model, source, inferred, rule, support) of one stored fact.
    fn stored(
        path: &Path,
        scope: &str,
        t: (&str, &str, &str),
    ) -> Option<(i64, f64, String, String, i64, String, String)> {
        let db = Db::open(&path.to_string_lossy()).unwrap();
        let rows = db
            .query(
                "SELECT seen, confidence, model, source, inferred, rule, support FROM facts \
                 WHERE scope=? AND s=? AND p=? AND o=?",
                &[
                    Arg::Text(scope),
                    Arg::Text(t.0),
                    Arg::Text(t.1),
                    Arg::Text(t.2),
                ],
            )
            .unwrap();
        rows.first().map(|r| {
            (
                r[0].int(),
                r[1].real(),
                r[2].text(),
                r[3].text(),
                r[4].int(),
                r[5].text(),
                r[6].text(),
            )
        })
    }

    #[test]
    fn the_store_keeps_scopes_apart_and_files_private() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join(kn::DB_NAME);
        let st = Store::open(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let f = Fact::new("tcp", RDF_TYPE, "protocol", "document", 0.7);
        assert_eq!(
            st.add("alice", std::slice::from_ref(&f), "private", "granite")
                .unwrap(),
            1
        );
        // the same fact again: seen twice
        assert_eq!(st.add("alice", &[f], "", "").unwrap(), 0);
        let (seen, conf, model, ..) =
            stored(&path, "alice", ("tcp", RDF_TYPE, "protocol")).unwrap();
        assert_eq!((seen, model.as_str()), (2, "granite"));
        assert!((conf - 0.8).abs() < 1e-9);
        assert!(st.rows("bob").unwrap().is_empty());
        assert_eq!(st.rows("alice").unwrap().len(), 1);
        assert!(!st.read_before("alice", "doc").unwrap());
        assert!(st.read_before("alice", "doc").unwrap());
        // read once per scope
        assert!(!st.read_before("bob", "doc").unwrap());
    }

    #[test]
    fn the_store_reads_a_file_the_python_node_wrote() {
        // the schema is the Python store's: a knowledge.db from before the port still reads
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join(kn::DB_NAME);
        {
            let db = Db::open(&path.to_string_lossy()).unwrap();
            db.execute_batch(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY, \
                 scope TEXT NOT NULL, s TEXT NOT NULL, p TEXT NOT NULL, o TEXT NOT NULL, \
                 mode TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', source TEXT NOT NULL, \
                 confidence REAL NOT NULL, seen INTEGER NOT NULL DEFAULT 1, \
                 inferred INTEGER NOT NULL DEFAULT 0, rule TEXT NOT NULL DEFAULT '', \
                 support TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL, \
                 UNIQUE (scope, s, p, o, source, inferred));
                 INSERT INTO facts (scope,s,p,o,source,confidence,created,updated) \
                 VALUES ('', 'tcp', 'rdf:type', 'protocol', 'document', 0.7, 1, 1);",
            )
            .unwrap();
        }
        let st = Store::open(&path).unwrap();
        assert_eq!(
            st.rows("").unwrap(),
            vec![(
                "tcp".to_string(),
                RDF_TYPE.to_string(),
                "protocol".to_string(),
                0.7,
                "document".to_string()
            )]
        );
    }

    #[test]
    fn inference_adds_types_chains_and_symmetric_facts_and_reports_clashes() {
        let facts = vec![
            triple("socrates", RDF_TYPE, "human"),
            triple("human", SUBCLASS, "mortal"),
            triple("wheel", "part of", "car"),
            triple("car", "part of", "fleet"),
            triple("tcp", "related to", "ip"),
        ];
        let (derived, clashes, _) = kn::infer(&facts, &Schema::default());
        assert!(derived.contains(&triple("socrates", RDF_TYPE, "mortal")));
        assert!(derived.contains(&triple("wheel", "part of", "fleet")));
        assert!(derived.contains(&triple("ip", "related to", "tcp")));
        assert!(clashes.is_empty());
        let (_, clashes, _) = kn::infer(
            &[
                triple("x", RDF_TYPE, "cat"),
                triple("x", RDF_TYPE, "dog"),
                triple("cat", "owl:disjointWith", "dog"),
            ],
            &Schema::default(),
        );
        // reported, never stored
        assert!(!clashes.is_empty());
    }

    // -- knowledge: the node's side --------------------------------------------------------------

    struct FakeHost {
        reply: String,
        busy: AtomicBool,
        calls: Mutex<Vec<ChatRequest>>,
    }

    impl FakeHost {
        fn new(reply: &str) -> Arc<FakeHost> {
            Arc::new(FakeHost {
                reply: reply.into(),
                busy: AtomicBool::new(false),
                calls: Mutex::new(Vec::new()),
            })
        }
        fn calls(&self) -> Vec<ChatRequest> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Host for FakeHost {
        fn busy(&self) -> bool {
            self.busy.load(Ordering::Relaxed)
        }
        fn generate(&self, req: ChatRequest) -> Result<Value, String> {
            self.calls.lock().unwrap().push(req);
            Ok(json!({"text": self.reply}))
        }
    }

    fn open(
        dir: &Path,
        extractor: Extractor,
        schema: Option<PathBuf>,
        inject: bool,
    ) -> Arc<Knowledge> {
        Knowledge::open(&Settings {
            db: dir.join(kn::DB_NAME),
            extractor,
            schema,
            inject,
        })
        .unwrap()
    }

    fn attach(k: &Knowledge, host: &Arc<FakeHost>) {
        let h: Arc<dyn Host> = host.clone();
        let w: Weak<dyn Host> = Arc::downgrade(&h);
        k.set_host(w);
    }

    fn has(k: &Knowledge, scope: &str, t: (&str, &str, &str)) -> bool {
        k.with_store(|st| st.triples(scope, 100_000))
            .unwrap()
            .contains(&triple(t.0, t.1, t.2))
    }

    fn idle(k: &Knowledge) -> bool {
        let t = k.telemetry();
        t["queued"] == 0 && t["passes"].as_u64().unwrap_or(0) > 0
    }

    #[test]
    fn a_finished_chat_is_read_with_its_privacy_mode_and_inference_runs() {
        let d = tempfile::tempdir().unwrap();
        let host = FakeHost::new(
            "{\"s\": \"Socrates\", \"p\": \"is a\", \"o\": \"human\"}\n{\"s\": \"Socrates\", \"p\": \"is a\", \"o\": \"god\"}",
        );
        let k = open(d.path(), Extractor::Model, None, false);
        attach(&k, &host);
        k.with_store(|st| {
            st.add(
                "",
                &[Fact::new("human", SUBCLASS, "mortal", "document", 0.7)],
                "",
                "",
            )
        })
        .unwrap();
        let msgs = vec![
            json!({"role": "system", "content": "Humans are mortal. A human is a kind of mortal."}),
            json!({"role": "user", "content": "Tell me about Socrates."}),
        ];
        k.observe(
            &msgs,
            "Socrates is a human who lived in Athens.",
            "",
            "private",
            "granite",
        );
        until("the inference", || {
            has(&k, "", ("socrates", RDF_TYPE, "mortal"))
        });
        let calls = host.calls();
        assert!(!calls.is_empty());
        assert!(calls
            .iter()
            .all(|c| !c.knowledge && c.privacy_mode == "private"));
        // grounded in the reply; "god" is in neither text
        assert!(has(&k, "", ("socrates", RDF_TYPE, "human")));
        assert!(!has(&k, "", ("socrates", RDF_TYPE, "god")));
        let path = d.path().join(kn::DB_NAME);
        let (_, _, _, source, inferred, ..) =
            stored(&path, "", ("socrates", RDF_TYPE, "mortal")).unwrap();
        assert_eq!((source.as_str(), inferred), ("inferred", 1));
        let t = k.telemetry();
        assert!(t["facts"].as_u64().unwrap() >= 1 && t["inferred"].as_u64().unwrap() >= 1);
        assert_eq!(
            (t["on"].clone(), t["extractor"].clone()),
            (json!(true), json!("model"))
        );
    }

    #[test]
    fn passes_wait_for_chats_to_finish_and_the_queue_is_bounded() {
        let d = tempfile::tempdir().unwrap();
        let host = FakeHost::new("Brahma | is a | mesh");
        host.busy.store(true, Ordering::Relaxed);
        let k = open(d.path(), Extractor::Model, None, false);
        attach(&k, &host);
        k.observe(&[], "Brahma is a mesh.", "", "private", "granite");
        std::thread::sleep(Duration::from_millis(200));
        // a chat is running: wait
        assert!(host.calls().is_empty());
        host.busy.store(false, Ordering::Relaxed);
        until("the pass", || has(&k, "", ("brahma", RDF_TYPE, "mesh")));
        assert_eq!(host.calls().len(), 1);
        host.busy.store(true, Ordering::Relaxed);
        for _ in 0..kn::MAX_QUEUE + 5 {
            k.observe(&[], "r", "", "", "");
        }
        let t = k.telemetry();
        assert_eq!(t["queued"], json!(kn::MAX_QUEUE));
        assert!(t["dropped"].as_u64().unwrap() >= 4, "{t}");
    }

    #[test]
    fn patterns_extractor_needs_no_model() {
        let d = tempfile::tempdir().unwrap();
        let k = open(d.path(), Extractor::Patterns, None, false);
        k.observe(&[], "Brahma is a mesh. Granite is a model.", "", "", "");
        until("the pass", || {
            idle(&k) && has(&k, "", ("granite", RDF_TYPE, "model"))
        });
        let subjects: HashSet<String> = k
            .with_store(|st| st.rows(""))
            .unwrap()
            .into_iter()
            .map(|r| r.0)
            .collect();
        assert_eq!(
            subjects,
            HashSet::from(["brahma".to_string(), "granite".to_string()])
        );
        assert_eq!(Extractor::parse("patterns"), Ok(Extractor::Patterns));
        assert!(Extractor::parse("oracle").is_err());
    }

    #[test]
    fn a_mesh_schema_folder_adds_axioms_and_rules_and_rule_facts_keep_their_premises() {
        let d = tempfile::tempdir().unwrap();
        let folder = d.path().join("knowledge");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(
            folder.join("ontology.tsv"),
            "# genes and drugs\nkinase inhibitor\trdfs:subClassOf\tdrug\n",
        )
        .unwrap();
        std::fs::write(
            folder.join("oncology.rules"),
            "[candidate] candidate_for(?d, ?t) :- inhibits(?d, ?g), overexpressed_in(?g, ?t).\n\
             chain treats_family := candidate_for o subtype_of\n",
        )
        .unwrap();
        let k = open(d.path(), Extractor::Patterns, Some(folder), false);
        let doc = |s, p, o| Fact::new(s, p, o, "document", 0.7);
        k.with_store(|st| {
            st.add(
                "",
                &[
                    doc("lapatinib", "inhibits", "erbb2"),
                    doc("erbb2", "overexpressed_in", "her2+ breast cancer"),
                    doc("her2+ breast cancer", "subtype_of", "breast cancer"),
                ],
                "",
                "",
            )
        })
        .unwrap();
        // a new fact read from a reply runs the inference over the scope
        k.observe(&[], "Lapatinib is a kinase inhibitor.", "", "", "");
        until("the inference", || {
            has(&k, "", ("lapatinib", RDF_TYPE, "drug"))
        });
        let path = d.path().join(kn::DB_NAME);
        let (.., rule, support) = stored(
            &path,
            "",
            ("lapatinib", "candidate_for", "her2+ breast cancer"),
        )
        .unwrap();
        assert_eq!(rule, "candidate");
        assert!(support.contains("erbb2"), "{support}");
        // the chain, on the rule's output
        assert!(has(&k, "", ("lapatinib", "treats_family", "breast cancer")));
    }

    #[test]
    fn a_bad_schema_file_is_refused_at_start() {
        let d = tempfile::tempdir().unwrap();
        let folder = d.path().join("k");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("bad.rules"), "p(?x, ?y) :- q(?x, ?z).\n").unwrap();
        let e = Schema::load(Some(&folder)).unwrap_err();
        assert!(e.contains("bad.rules"), "{e}");
        let e = Knowledge::open(&Settings {
            db: d.path().join(kn::DB_NAME),
            extractor: Extractor::Patterns,
            schema: Some(folder.clone()),
            inject: false,
        })
        .err()
        .unwrap();
        assert!(e.contains("bad.rules"), "{e}");
        std::fs::remove_file(folder.join("bad.rules")).unwrap();
        std::fs::write(folder.join("ontology.tsv"), "only two\tcolumns\n").unwrap();
        let e = Schema::load(Some(&folder)).unwrap_err();
        assert!(e.contains("ontology.tsv:1"), "{e}");
        // no folder: nothing added
        assert!(Schema::load(Some(&d.path().join("none")))
            .unwrap()
            .axioms
            .is_empty());
    }

    // -- knowledge: it ends ----------------------------------------------------------------------

    fn epoch() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    }

    fn kept(st: &Store) -> HashSet<String> {
        st.rows("").unwrap().into_iter().map(|r| r.0).collect()
    }

    fn names_of(v: &[&str]) -> HashSet<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn old_facts_go_by_where_they_came_from_and_take_their_conclusions_along() {
        let d = tempfile::tempdir().unwrap();
        let st = Store::open(&d.path().join(kn::DB_NAME)).unwrap();
        let mut derived = Fact::new("reply", RDF_TYPE, "thing", "inferred", 0.4);
        derived.inferred = 1;
        st.add(
            "",
            &[
                Fact::new("reply", RDF_TYPE, "x", "reply", 0.5),
                Fact::new("document", RDF_TYPE, "x", "document", 0.7),
                Fact::new("mine", RDF_TYPE, "x", "curated", 0.9),
                derived,
            ],
            "",
            "",
        )
        .unwrap();
        assert!(!st.read_before("", "a document").unwrap());
        let day = 86400.0;
        let max = kn::MAX_STORE_BYTES;
        assert!(!st.expire(epoch() + 89.0 * day, max).unwrap());
        assert_eq!(st.triples("", 10).unwrap().len(), 4);
        // the conclusion goes with the reply it may rest on; the caller infers again
        assert!(st.expire(epoch() + 91.0 * day, max).unwrap());
        assert_eq!(kept(&st), names_of(&["document", "mine"]));
        assert_eq!(st.triples("", 10).unwrap().len(), 2);
        assert!(st.read_before("", "a document").unwrap());
        assert!(st.expire(epoch() + 366.0 * day, max).unwrap());
        assert_eq!(kept(&st), names_of(&["mine"]));
        // its facts are gone, so the document is read again
        assert!(!st.read_before("", "a document").unwrap());
        assert!(!st.expire(epoch() + 36500.0 * day, max).unwrap());
        assert_eq!(kept(&st), names_of(&["mine"]));
    }

    #[test]
    fn a_full_store_lets_go_of_what_was_not_seen_for_longest() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join(kn::DB_NAME);
        let st = Store::open(&path).unwrap();
        st.add(
            "",
            &[Fact::new("mine", RDF_TYPE, "x", "curated", 0.9)],
            "",
            "",
        )
        .unwrap();
        let facts: Vec<Fact> = (0..4000)
            .map(|i| Fact::new(&format!("term {i}"), RDF_TYPE, "x", "reply", 0.5))
            .collect();
        st.add("", &facts, "", "").unwrap();
        // the first one is seen again
        std::thread::sleep(Duration::from_millis(5));
        st.add("", &facts[..1], "", "").unwrap();
        let max = 256 << 10;
        assert!(st.used().unwrap() > max);
        assert!(st.expire(epoch(), max).unwrap());
        assert!(st.used().unwrap() <= max);
        // the file itself is that small
        assert!(std::fs::metadata(&path).unwrap().len() as i64 <= max);
        let left = kept(&st);
        assert!(left.len() > 500, "{}", left.len());
        for (name, there) in [
            ("mine", true),
            ("term 0", true),
            ("term 3999", true),
            ("term 1", false),
        ] {
            assert_eq!(left.contains(name), there, "{name}");
        }
        // imported facts are never dropped, even when they alone are too much
        assert!(st.expire(epoch(), 1).unwrap());
        assert_eq!(kept(&st), names_of(&["mine"]));
    }

    #[test]
    fn a_node_that_starts_lets_old_facts_go_and_infers_again_from_the_rest() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join(kn::DB_NAME);
        let st = Store::open(&path).unwrap();
        let mut stale = Fact::new("plato", RDF_TYPE, "mortal", "inferred", 0.4);
        stale.inferred = 1;
        st.add(
            "owner",
            &[
                Fact::new("plato", RDF_TYPE, "human", "reply", 0.5),
                Fact::new("socrates", RDF_TYPE, "human", "reply", 0.5),
                Fact::new("human", SUBCLASS, "mortal", "curated", 0.9),
                stale,
            ],
            "",
            "",
        )
        .unwrap();
        drop(st);
        Db::open(&path.to_string_lossy())
            .unwrap()
            .execute("UPDATE facts SET updated = 1 WHERE s = 'plato'", &[])
            .unwrap();
        let k = open(d.path(), Extractor::Patterns, None, false);
        until("the old facts to go", || {
            has(&k, "owner", ("socrates", RDF_TYPE, "mortal"))
        });
        assert!(!has(&k, "owner", ("plato", RDF_TYPE, "human")));
        assert!(!has(&k, "owner", ("plato", RDF_TYPE, "mortal")));
    }

    #[test]
    fn a_closed_layer_reads_and_writes_nothing_more() {
        let d = tempfile::tempdir().unwrap();
        let host = FakeHost::new("");
        host.busy.store(true, Ordering::Relaxed);
        let k = open(d.path(), Extractor::Patterns, None, false);
        attach(&k, &host);
        k.observe(&[], "Brahma is a mesh.", "", "", "");
        std::thread::sleep(Duration::from_millis(100));
        k.observe(&[], "Granite is a model.", "", "", "");
        k.close();
        host.busy.store(false, Ordering::Relaxed);
        k.observe(&[], "Mercury is a planet.", "", "", "");
        // one pass was already waiting for the chat to end
        std::thread::sleep(Duration::from_millis(800));
        assert!(k.with_store(|st| st.rows("")).unwrap().is_empty());
        assert_eq!(k.telemetry()["queued"], 0);
    }

    #[test]
    fn forgetting_leaves_nothing_in_the_file_even_a_broken_one() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join(kn::DB_NAME);
        Store::wipe(&path).unwrap(); // none yet
        assert!(!path.exists());
        let st = Store::open(&path).unwrap();
        for scope in ["", "owner"] {
            st.add(
                scope,
                &[Fact::new("zanzibar", RDF_TYPE, "x", "curated", 0.9)],
                "",
                "",
            )
            .unwrap();
        }
        drop(st);
        let holds = |what: &[u8]| {
            std::fs::read(&path)
                .unwrap()
                .windows(what.len())
                .any(|w| w == what)
        };
        assert!(holds(b"zanzibar"));
        Store::wipe(&path).unwrap();
        assert!(!holds(b"zanzibar"));
        assert!(Store::open(&path).unwrap().scopes().unwrap().is_empty());
        std::fs::write(
            &path,
            "not a database, and longer than its header".repeat(9),
        )
        .unwrap();
        assert!(Store::open(&path).is_err());
        Store::wipe(&path).unwrap();
        assert!(Store::open(&path).unwrap().scopes().unwrap().is_empty());
    }

    // -- knowledge: compact context ----------------------------------------------------------------

    fn doc() -> String {
        format!(
            "<attachment name=\"n.txt\" kind=\"text\">\n{}Brahma is a mesh. Granite is a model. Rust is a language.\n</attachment>",
            "Filler text about nothing in particular here. ".repeat(16)
        )
    }

    fn doc_chat(q: &str) -> Vec<Value> {
        vec![
            json!({"role": "user", "content": format!("The user attached 1 file.\n\n{}\n\n{q}", doc())}),
        ]
    }

    fn words_count(t: &str) -> usize {
        t.split_whitespace().count()
    }

    fn compact_store(dir: &Path, inject: bool) -> Arc<Knowledge> {
        let k = open(dir, Extractor::Patterns, None, inject);
        k.observe(&doc_chat("Anything?"), "", "alice", "private", "m");
        // a pass is counted before its facts are stored and linked to the document
        let linked = || {
            k.with_store(|st| st.doc_facts("alice", "private", &doc_digest(&doc())))
                .is_ok_and(|f| !f.is_empty())
        };
        until("the pass", || idle(&k) && (!inject || linked()));
        k
    }

    #[test]
    fn facts_replace_a_document_only_when_they_cover_the_question() {
        let d = tempfile::tempdir().unwrap();
        let k = compact_store(d.path(), true);
        let facts = |b: &str| {
            k.with_store(|st| st.doc_facts("alice", "private", &doc_digest(b)))
                .unwrap()
        };
        let (out, r) =
            compact_messages(&doc_chat("What is Brahma?"), &facts, &words_count, true, 8);
        assert_eq!(r["docs"], 1);
        assert!(r["tokens_after"].as_u64() < r["tokens_before"].as_u64());
        let body = out[0]["content"].as_str().unwrap();
        assert!(
            body.contains("brahma | is a | mesh") && !body.contains("Filler"),
            "{body}"
        );
        assert!(body.ends_with("What is Brahma?"));
        assert_eq!(body.matches("</attachment>").count(), 1);
        assert_eq!(question_start(body), body.find("What is Brahma?").unwrap());
        // not covered: the document stays
        let m = doc_chat("Who created Brahma in 2005?");
        let (same, r) = compact_messages(&m, &facts, &words_count, true, 8);
        assert_eq!((same, r["docs"].clone()), (m, json!(0)));
    }

    #[test]
    fn compact_context_never_crosses_an_account_or_a_privacy_mode() {
        let d = tempfile::tempdir().unwrap();
        let k = compact_store(d.path(), true);
        // the document counts past the minimum, the facts well under the budget
        let count = |t: &str| {
            if t.contains("Filler") {
                10 * kn::INJECT_MIN_DOC_TOKENS
            } else {
                words_count(t)
            }
        };
        let (out, r) = k.compact(&doc_chat("What is Brahma?"), "alice", "private", &count);
        assert_eq!(r["docs"], 1);
        assert_ne!(out, doc_chat("What is Brahma?"));
        assert_eq!(k.telemetry()["injected"], 1);
        for (scope, mode) in [("bob", "private"), ("alice", "mesh")] {
            let m = doc_chat("What is Brahma?");
            assert_eq!(k.compact(&m, scope, mode, &count).0, m);
        }
        // over budget
        let (_, r) = k.compact(&doc_chat("What is Brahma?"), "alice", "private", &|_| {
            10_000
        });
        assert_eq!(r["docs"], 0);
    }

    #[test]
    fn only_a_document_read_whole_with_the_flag_on_can_be_replaced() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("off")).unwrap();
        let k = compact_store(&d.path().join("off"), false);
        assert!(k
            .with_store(|st| st.doc_facts("alice", "private", &doc_digest(&doc())))
            .unwrap()
            .is_empty());
        std::fs::create_dir(d.path().join("long")).unwrap();
        let k = compact_store(&d.path().join("long"), true);
        assert!(!k
            .with_store(|st| st.doc_facts("alice", "private", &doc_digest(&doc())))
            .unwrap()
            .is_empty());
        let long_doc = "Brahma is a mesh. ".repeat(kn::INJECT_WINDOWS * kn::MAX_SOURCE_CHARS / 10);
        let passes = k.telemetry()["passes"].as_u64().unwrap();
        k.observe(
            &[json!({"role": "system", "content": long_doc})],
            "",
            "alice",
            "private",
            "m",
        );
        until("the pass", || {
            k.telemetry()["passes"].as_u64().unwrap() > passes && idle(&k)
        });
        assert!(k
            .with_store(|st| st.doc_facts("alice", "private", &doc_digest(&long_doc)))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_question_gets_the_facts_it_names_from_files_and_imports_only() {
        let d = tempfile::tempdir().unwrap();
        let k = open(d.path(), Extractor::Patterns, None, false);
        let add = |scope: &str, mode: &str, source: &str, s: &str, o: &str| {
            let f = Fact::new(s, "rdf:type", o, source, 0.5);
            k.with_store(|st| st.add(scope, &[f], mode, "m")).unwrap();
        };
        add("alice", "private", "document", "kestrel", "billing service");
        add("alice", "private", "document", "kestrel two", "test rig");
        add("alice", "mesh", "document", "osprey", "payroll tool");
        add("alice", "private", "document", "this", "draft");
        add("alice", "private", "document", "the report", "summary");
        add("alice", "private", "reply", "lisbon", "fish");
        add("bob", "private", "document", "heron", "secret plan");
        add("", "", "curated", "curlew", "night train");
        let ask = |q: &str| vec![json!({"role": "user", "content": q})];
        let got = |q: &str, mode: &str| -> Vec<String> {
            let found = k.recall(&ask(q), "alice", mode);
            found.into_iter().map(|t| t.2).collect()
        };
        assert_eq!(got("What is Kestrel?", "private"), ["billing service"]);
        assert_eq!(got("what's kestrel's job", "private"), ["billing service"]);
        assert_eq!(
            got("Who runs (Kestrel Two)?", "private"),
            ["test rig", "billing service"]
        );
        assert_eq!(got("Is Curlew late?", "private"), ["night train"]);
        // naming what a thing is, not the thing; a word inside another
        assert!(got("Name a billing service", "private").is_empty());
        assert!(got("Kestrels fly", "private").is_empty());
        // what a model said, another account's, and what means nothing outside its text
        for q in [
            "Where is Lisbon?",
            "What is Heron?",
            "Is this good?",
            "Read the report",
        ] {
            assert!(got(q, "private").is_empty(), "{q}");
        }
        // a chat that may use strangers' machines gets only what was read in one
        assert!(got("Kestrel or Curlew?", "mesh").is_empty());
        assert_eq!(got("What is Osprey?", "mesh"), ["payroll tool"]);
        assert_eq!(got("What is Osprey?", "private"), ["payroll tool"]);
        // a pasted text is not a question
        assert!(got(&"kestrel ".repeat(300), "private").is_empty());
        // the conversation holds it already, in an attached file or an earlier turn
        let file = "<attachment name=\"a\">\nKestrel is a billing service.\n</attachment>\n\nWhat is Kestrel?";
        assert!(k.recall(&ask(file), "alice", "private").is_empty());
        let mut talk = ask("Kestrel is a billing service.");
        talk.extend(ask("Is Kestrel a billing service?"));
        assert!(k.recall(&talk, "alice", "private").is_empty());
        assert_eq!(k.recall(&talk[1..], "alice", "private").len(), 1);

        let q = ask("What is Kestrel?");
        let out = kn::with_recalled(&q, &k.recall(&q, "alice", "private"));
        let text = out[0]["content"].as_str().unwrap();
        assert!(text.starts_with(kn::RECALL_NOTE), "{text}");
        assert!(text.ends_with("\n- kestrel: is a billing service\n\nWhat is Kestrel?"));
        assert_eq!(kn::with_recalled(&q, &[]), q);
        // a busy store does not hold the chat up, and a closed one gives nothing
        let t0 = std::time::Instant::now();
        k.with_store(|_| {
            std::thread::scope(|s| {
                let r = s.spawn(|| k.recall(&q, "alice", "private")).join().unwrap();
                assert!(r.is_empty());
            })
        });
        assert!(t0.elapsed() < Duration::from_secs(2));
        k.close();
        assert!(k.recall(&q, "alice", "private").is_empty());
    }

    // -- the layer cake: the observer ----------------------------------------------------------------

    fn layer(name: &str, kind: &str, model: &str, peer: &str, domains: &[&str]) -> Layer {
        let mut l = Layer::new(name, if kind == "mesh" { "model" } else { kind }).unwrap();
        l.kind = kind.into();
        l.model = model.into();
        l.peer = peer.into();
        l.domains = domains.iter().map(|d| d.to_string()).collect();
        l.checked().unwrap()
    }

    fn general() -> Layer {
        layer("general", "model", "", "", &[])
    }
    fn coder() -> Layer {
        layer(
            "coder",
            "model",
            "qwen-coder",
            "",
            &["python", "stack trace"],
        )
    }
    fn pharma() -> Layer {
        layer("pharma", "mesh", "", "pharma-mesh", &["drug", "therapy"])
    }
    fn know() -> Layer {
        layer("knowledge", "reasoner", "", "", &[])
    }

    fn cfg(layers: Vec<Layer>, max: usize) -> Config {
        Config {
            layers,
            combiner: String::new(),
            max_model_layers: max,
        }
    }

    fn names(l: &[Layer]) -> Vec<&str> {
        l.iter().map(|x| x.name.as_str()).collect()
    }

    #[test]
    fn a_plain_prompt_gets_the_general_model_and_the_reasoner_only() {
        let p = lc::plan(
            &cfg(vec![know(), general(), coder(), pharma()], 2),
            "What is the capital of France?",
        );
        assert_eq!(
            (names(&p.facts), names(&p.drafts)),
            (vec!["knowledge"], vec!["general"])
        );
        assert!(!p.combine);
        assert_eq!(p.reason, "no specialist domain named");
    }

    #[test]
    fn named_domains_add_specialists_and_mesh_layers_and_turn_on_combining() {
        let p = lc::plan(
            &cfg(vec![know(), general(), coder(), pharma()], 2),
            "Which drug fixes this Python stack trace?",
        );
        assert_eq!(names(&p.facts), vec!["knowledge", "pharma"]);
        assert_eq!(names(&p.drafts), vec!["general", "coder"]);
        assert!(p.combine);
        assert!(
            p.reason.contains("coder: python, stack trace") && p.reason.contains("pharma: drug")
        );
    }

    #[test]
    fn the_model_layer_budget_caps_a_plan() {
        let extra = layer("math", "model", "", "", &["python"]);
        let p = lc::plan(&cfg(vec![general(), coder(), extra], 2), "python");
        assert_eq!(names(&p.drafts), vec!["general", "coder"]);
    }

    #[test]
    fn a_mesh_layer_without_domains_is_always_asked() {
        let p = lc::plan(
            &cfg(vec![general(), layer("m", "mesh", "", "x", &[])], 2),
            "anything",
        );
        assert_eq!(names(&p.facts), vec!["m"]);
    }

    #[test]
    fn mentions_matches_whole_terms_only() {
        assert!(lc::mentions("Is KIT mutated?", "kit") && !lc::mentions("starter kits", "kit"));
        assert!(lc::mentions(
            "HER2-positive gastric cancer?",
            "her2-positive gastric cancer"
        ));
        assert!(!lc::mentions(
            "non-her2-positive gastric cancer",
            "her2-positive gastric cancer"
        ));
    }

    #[test]
    fn bad_layer_configs_are_refused() {
        assert!(Layer::new("x", "oracle").is_err());
        assert!(Layer::new("x", "mesh").is_err());
        assert!(Config::from_json(
            &json!({"layers": [{"name": "a", "kind": "model"}, {"name": "a", "kind": "reasoner"}]})
        )
        .is_err());
        let c = Config::from_json(
            &json!({"layers": [{"name": "a", "kind": "model", "domains": ["x"],
                                                      "timeout_s": 5}], "max_model_layers": 3}),
        )
        .unwrap();
        assert_eq!((c.layers[0].timeout_s, c.max_model_layers), (5.0, 3));
    }

    #[test]
    fn layer_mode_is_useful_only_with_more_than_the_primary_model() {
        let d = tempfile::tempdir().unwrap();
        // the primary model alone: a plain chat
        assert!(!lc::useful(Some(d.path()), false));
        // the reasoner adds facts
        assert!(lc::useful(Some(d.path()), true));
        let path = d.path().join(lc::CONFIG_FILE);
        std::fs::write(
            &path,
            r#"{"layers": [{"name": "a", "kind": "model"}, {"name": "b", "kind": "model"}]}"#,
        )
        .unwrap();
        assert!(lc::useful(Some(d.path()), false));
        for broken in ["{not json", "[]", r#"{"layers": [{"kind": "model"}]}"#] {
            std::fs::write(&path, broken).unwrap();
            assert!(!lc::useful(Some(d.path()), true), "{broken}");
        }
    }

    #[test]
    fn without_layers_json_the_default_is_reasoner_plus_primary() {
        let d = tempfile::tempdir().unwrap();
        let c = lc::load_config(Some(d.path()), true).unwrap();
        let kinds: Vec<_> = c
            .layers
            .iter()
            .map(|x| (x.name.as_str(), x.kind.as_str()))
            .collect();
        assert_eq!(kinds, vec![("knowledge", "reasoner"), ("general", "model")]);
        let c = lc::load_config(Some(d.path()), false).unwrap();
        assert_eq!(
            c.layers.iter().map(|x| x.kind.as_str()).collect::<Vec<_>>(),
            vec!["model"]
        );
    }

    // -- the layer cake: running a plan ----------------------------------------------------------

    #[derive(Default)]
    struct Fake {
        answers: HashMap<String, String>,
        facts: Vec<LFact>,
        slow: HashSet<String>,
        fail: HashSet<String>,
        calls: Mutex<Vec<(String, String, bool)>>,
        shown: Mutex<Vec<String>>,
    }

    fn sleep_unless(cancel: Option<&Arc<AtomicBool>>, d: Duration) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < d {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        true
    }

    impl Context for Fake {
        fn generate(
            &self,
            model: &str,
            messages: Vec<Value>,
            _max_new: Option<usize>,
            stream: bool,
            cancel: &Arc<AtomicBool>,
        ) -> Result<Value, String> {
            let system = messages[0]["content"].as_str().unwrap_or("").to_string();
            self.calls
                .lock()
                .unwrap()
                .push((model.into(), system, stream));
            if self.fail.contains(model) {
                return Err("RuntimeError: model down".into());
            }
            if self.slow.contains(model) && !sleep_unless(Some(cancel), Duration::from_secs(5)) {
                return Err("cancelled".into());
            }
            let text = self.answers.get(model).cloned().unwrap_or_else(|| {
                format!(
                    "answer from {}",
                    if model.is_empty() { "primary" } else { model }
                )
            });
            Ok(json!({"text": text}))
        }
        fn emit_text(&self, text: &str) {
            self.shown.lock().unwrap().push(text.into());
        }
        fn reason(&self, _layer: &Layer, _text: &str) -> Result<Vec<LFact>, String> {
            Ok(self.facts.clone())
        }
        fn ask_mesh(&self, layer: &Layer, _text: &str) -> Result<(Vec<LFact>, Value), String> {
            if self.slow.contains(&layer.name) {
                sleep_unless(None, Duration::from_secs(2));
            }
            let mut f = LFact::new("d", "candidate_for", "t", &layer.name);
            f.mesh = layer.peer.clone();
            f.status = "hypothesis".into();
            f.confidence = 0.7;
            f.premises = vec![json!({"mesh": layer.peer, "triple": null, "id": "abc"})];
            Ok((vec![f], json!({"terms": ["t"], "facts": 1})))
        }
    }

    fn msgs() -> Vec<Value> {
        vec![json!({"role": "user", "content": "q"})]
    }

    fn the_plan(facts: Vec<Layer>, drafts: Vec<Layer>, combine: bool) -> Plan {
        Plan {
            facts,
            drafts,
            combine,
            combiner: String::new(),
            reason: "r".into(),
        }
    }

    fn run(plan: &Plan, ctx: &Arc<Fake>) -> Result<lc::Answer, String> {
        let c: Arc<dyn Context> = ctx.clone();
        lc::run(plan, &msgs(), c, Some(512), &AtomicBool::new(false))
    }

    #[test]
    fn one_draft_streams_and_gets_the_facts() {
        let ctx = Arc::new(Fake {
            facts: vec![LFact::new("a", "is a", "b", "knowledge")],
            ..Default::default()
        });
        let a = run(
            &the_plan(vec![know(), pharma()], vec![general()], false),
            &ctx,
        )
        .unwrap();
        assert_eq!(a.text, "answer from primary");
        let calls = ctx.calls.lock().unwrap().clone();
        // streamed
        assert!(calls[0].2);
        let system = &calls[0].1;
        assert!(
            system.contains("[1] d | candidate_for | t (hypothesis"),
            "{system}"
        );
        assert!(
            system.contains("not shared") && system.contains("a | is a | b"),
            "{system}"
        );
        assert_eq!(
            a.report["sent"]["pharma"],
            json!({"terms": ["t"], "facts": 1})
        );
        // hypotheses first
        let status: Vec<_> = a.report["facts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["status"].clone())
            .collect();
        assert_eq!(status, vec![json!("hypothesis"), json!("fact")]);
        assert_eq!(a.report["plan"]["drafts"], json!(["general"]));
    }

    #[test]
    fn different_drafts_are_combined_with_both_in_view() {
        let ctx = Arc::new(Fake {
            answers: HashMap::from([
                (String::new(), "general says X".to_string()),
                (
                    "qwen-coder".to_string(),
                    "coder says something else entirely".to_string(),
                ),
            ]),
            ..Default::default()
        });
        let a = run(&the_plan(vec![], vec![general(), coder()], true), &ctx).unwrap();
        assert_eq!(a.report["combined"], true);
        let calls = ctx.calls.lock().unwrap().clone();
        assert_eq!(
            calls.iter().map(|c| c.2).collect::<Vec<_>>(),
            vec![false, false, true]
        );
        let combine_system = &calls[2].1;
        assert!(combine_system.contains("Answer from layer general:\ngeneral says X"));
        assert!(combine_system.contains("coder says something"));
    }

    #[test]
    fn drafts_that_agree_skip_the_combiner() {
        let ctx = Arc::new(Fake {
            answers: HashMap::from([
                (String::new(), "Imatinib is a candidate.".to_string()),
                (
                    "qwen-coder".to_string(),
                    "imatinib is a candidate".to_string(),
                ),
            ]),
            ..Default::default()
        });
        let a = run(&the_plan(vec![], vec![general(), coder()], true), &ctx).unwrap();
        assert_eq!(a.report["early_exit"], true);
        assert_eq!(ctx.calls.lock().unwrap().len(), 2);
        assert_eq!(ctx.shown.lock().unwrap().clone(), vec![a.text]);
    }

    #[test]
    fn a_slow_or_failing_layer_drops_out_and_the_rest_answer() {
        let mut slow_mesh = pharma();
        slow_mesh.domains.clear();
        slow_mesh.timeout_s = 0.2;
        let mut coder = coder();
        coder.timeout_s = 0.2;
        let ctx = Arc::new(Fake {
            slow: HashSet::from(["pharma".to_string(), "qwen-coder".to_string()]),
            ..Default::default()
        });
        let a = run(
            &the_plan(vec![slow_mesh], vec![general(), coder], true),
            &ctx,
        )
        .unwrap();
        let status: HashMap<String, String> = a.report["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e["name"].as_str().unwrap().to_string(),
                    e["status"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(status["pharma"], "timeout");
        assert_eq!(status["coder"], "timeout");
        assert_eq!(status["general"], "ok");
        assert_eq!(a.text, "answer from primary");
        assert_eq!(ctx.shown.lock().unwrap().clone(), vec![a.text.clone()]);
        assert_eq!(a.report["combined"], false);
        let ctx = Arc::new(Fake {
            fail: HashSet::from(["m".to_string()]),
            ..Default::default()
        });
        let e = run(
            &the_plan(vec![], vec![layer("g", "model", "m", "", &[])], false),
            &ctx,
        )
        .err()
        .unwrap();
        assert!(
            e.contains("no layer produced an answer") && e.contains("g error: "),
            "{e}"
        );
    }

    #[test]
    fn a_stopped_chat_ends_the_plan() {
        let ctx = Arc::new(Fake {
            slow: HashSet::from([String::new()]),
            ..Default::default()
        });
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            s.store(true, Ordering::Relaxed);
        });
        let c: Arc<dyn Context> = ctx.clone();
        let t0 = Instant::now();
        let e = lc::run(
            &the_plan(vec![], vec![general()], false),
            &msgs(),
            c,
            Some(512),
            &stop,
        )
        .err()
        .unwrap();
        assert_eq!(e, "the chat was stopped");
        assert!(t0.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn a_system_message_in_the_chat_is_kept_after_the_layer_instruction() {
        let out = with_system(
            &[
                json!({"role": "system", "content": "be brief"}),
                json!({"role": "user", "content": "q"}),
            ],
            "LAYER",
        );
        assert_eq!(out[0]["content"], "LAYER\n\nbe brief");
        assert_eq!(out.len(), 2);
        let out = with_system(&msgs(), "LAYER");
        assert_eq!(out[0], json!({"role": "system", "content": "LAYER"}));
        assert_eq!(out.len(), 2);
    }

    // -- the layer cake: the reasoner layer ------------------------------------------------------

    fn demo_data() -> Value {
        let p =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../brahma/demos/layercake_data.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    #[test]
    fn local_facts_derive_with_lineage_and_mark_known_conclusions() {
        let data = demo_data();
        // one node holding both: what the meshes keep apart
        let rows: Vec<kn::Row> = data["pharma"]
            .as_array()
            .unwrap()
            .iter()
            .chain(data["oncology"].as_array().unwrap())
            .map(|r| {
                let t = |k: &str| r[k].as_str().unwrap().to_string();
                (t("s"), t("p"), t("o"), 0.9, "curated".to_string())
            })
            .collect();
        let schema = Schema {
            axioms: Vec::new(),
            rules_text: data["pharma_rules"].as_str().unwrap().to_string(),
        };
        let (facts, ents) = facts_near(
            &rows,
            Some(&schema),
            "Which existing drugs could treat gastrointestinal stromal tumor?",
            "k",
            2,
        );
        assert_eq!(ents, vec!["gastrointestinal stromal tumor".to_string()]);
        let hyp: Vec<&LFact> = facts.iter().filter(|f| f.p == "candidate_for").collect();
        assert_eq!(
            hyp.iter()
                .map(|f| (f.s.as_str(), f.status.as_str()))
                .collect::<Vec<_>>(),
            vec![("imatinib", "hypothesis")]
        );
        let premises: HashSet<Triple> = hyp[0]
            .premises
            .iter()
            .map(|p| {
                let t = p["triple"].as_array().unwrap();
                triple(
                    t[0].as_str().unwrap(),
                    t[1].as_str().unwrap(),
                    t[2].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            premises,
            HashSet::from([
                triple("imatinib", "inhibits", "kit"),
                triple("kit", "mutated_in", "gastrointestinal stromal tumor")
            ])
        );
        let (known, _) = facts_near(
            &rows,
            Some(&schema),
            "What is used for chronic myeloid leukemia?",
            "k",
            2,
        );
        assert_eq!(
            known
                .iter()
                .filter(|f| f.p == "candidate_for")
                .map(|f| (f.s.as_str(), f.status.as_str()))
                .collect::<Vec<_>>(),
            vec![("imatinib", "known")]
        );
    }

    #[test]
    fn mesh_facts_round_trip_as_the_mesh_link_sends_them() {
        let mut f = LFact::new("d", "candidate_for", "t", "pharma");
        f.status = "hypothesis".into();
        f.premises = vec![json!({"mesh": "x", "triple": null, "id": "abc"})];
        assert_eq!(LFact::from_json(&f.to_json()).unwrap(), f);
        assert!(LFact::from_json(&json!({"s": "a"})).is_err());
    }

    // -- the multiplexer ------------------------------------------------------------------------------

    struct MuxRun {
        result: Result<(Value, Value), String>,
        events: Vec<Value>,
        started: Vec<(String, bool)>,
    }

    /// Runs `stack` with fake models: each answers after its delay, or by default once the model
    /// before it in the stack has finished (in stack order, whatever the timers' resolution).
    fn mux_run(
        stack: &[&str],
        answers: &[(&str, &str)],
        delay: Option<&[(&str, f64)]>,
        fail: &[&str],
        timeout_s: f64,
    ) -> MuxRun {
        let stack: Vec<String> = stack.iter().map(|s| s.to_string()).collect();
        let answers: HashMap<String, String> = answers
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let delay: Option<HashMap<String, f64>> =
            delay.map(|d| d.iter().map(|(a, b)| (a.to_string(), *b)).collect());
        let fail: HashSet<String> = fail.iter().map(|s| s.to_string()).collect();
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let started = Arc::new(Mutex::new(Vec::new()));
        let finished = Arc::new(Mutex::new(HashSet::<String>::new()));
        let generate: TierFn = {
            let (stack, events, started, finished) = (
                stack.clone(),
                events.clone(),
                started.clone(),
                finished.clone(),
            );
            Arc::new(move |k: usize, cancel: &Arc<AtomicBool>| {
                let model = stack[k].clone();
                let drafted = events.lock().unwrap().iter().any(|e| e["type"] == "token");
                started.lock().unwrap().push((model.clone(), drafted));
                let out = (|| {
                    match &delay {
                        None => {
                            while k > 0 && !finished.lock().unwrap().contains(&stack[k - 1]) {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err("cancelled".to_string());
                                }
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }
                        Some(d) => {
                            let s = d.get(&model).copied().unwrap_or(0.02 * k as f64);
                            if !sleep_unless(Some(cancel), Duration::from_secs_f64(s)) {
                                return Err("cancelled".to_string());
                            }
                        }
                    }
                    if fail.contains(&model) {
                        return Err("RuntimeError: model down".to_string());
                    }
                    let text = answers.get(&model).cloned().unwrap_or_default();
                    if k == 0 {
                        events
                            .lock()
                            .unwrap()
                            .push(json!({"type": "token", "text": text, "ms": 1}));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                    Ok(json!({"text": text, "ttft_s": 0.5 + k as f64, "model": model}))
                })();
                finished.lock().unwrap().insert(model);
                out
            })
        };
        let emit = {
            let events = events.clone();
            move |ev: Value| events.lock().unwrap().push(ev)
        };
        let result = mux::run(
            &stack,
            generate,
            &emit,
            Duration::from_secs_f64(timeout_s),
            Arc::new(AtomicBool::new(false)),
        );
        let events = events.lock().unwrap().clone();
        let started = started.lock().unwrap().clone();
        MuxRun {
            result,
            events,
            started,
        }
    }

    fn kinds(ev: &[Value]) -> Vec<&str> {
        ev.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    const SML: [(&str, &str); 3] = [("s", "small"), ("m", "medium"), ("l", "large")];

    #[test]
    fn the_draft_streams_and_each_larger_model_revises_it_in_turn() {
        let r = mux_run(&["s", "m", "l"], &SML, None, &[], 1.0);
        let seen: Vec<_> = r
            .events
            .iter()
            .map(|e| (e["type"].clone(), e["text"].clone(), e["pending"].clone()))
            .collect();
        assert_eq!(
            seen,
            vec![
                (json!("token"), json!("small"), Value::Null),
                (json!("mux"), Value::Null, json!(["m", "l"])),
                (json!("revise"), json!("medium"), json!(["l"])),
                (json!("revise"), json!("large"), json!([]))
            ]
        );
        // larger models start once the draft is written
        let mut started = r.started.clone();
        started.sort();
        assert_eq!(
            started,
            vec![
                ("l".to_string(), true),
                ("m".to_string(), true),
                ("s".to_string(), false)
            ]
        );
        assert_eq!(r.started[0].0, "s");
        let (res, report) = r.result.unwrap();
        // the first token the reader saw was the draft's
        assert_eq!(
            (res["text"].clone(), res["ttft_s"].clone()),
            (json!("large"), json!(0.5))
        );
        let shown: Vec<_> = report["tiers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t["model"].clone(), t["shown"].clone()))
            .collect();
        assert_eq!(
            shown,
            vec![
                (json!("s"), json!(true)),
                (json!("m"), json!(true)),
                (json!("l"), json!(true))
            ]
        );
        assert!(report["total_ms"].is_i64());
    }

    #[test]
    fn a_smaller_model_that_is_late_is_stopped_not_shown() {
        let r = mux_run(&["s", "m", "l"], &SML, Some(&[("m", 0.5)]), &[], 1.0);
        let revised: Vec<_> = r
            .events
            .iter()
            .filter(|e| e["type"] == "revise")
            .map(|e| e["text"].clone())
            .collect();
        assert_eq!(revised, vec![json!("large")]);
        let (_, report) = r.result.unwrap();
        assert_eq!(report["tiers"][1]["status"], "not needed");
        assert_eq!(report["tiers"][1]["shown"], false);
    }

    #[test]
    fn a_larger_model_starts_only_after_the_draft_ends() {
        let r = mux_run(&["s", "l"], &SML, Some(&[("s", 0.1), ("l", 0.0)]), &[], 1.0);
        assert_eq!(kinds(&r.events), vec!["token", "mux", "revise"]);
    }

    #[test]
    fn a_larger_models_time_limit_starts_when_it_starts_not_with_the_draft() {
        let r = mux_run(
            &["s", "l"],
            &SML,
            Some(&[("s", 0.15), ("l", 0.1)]),
            &[],
            0.2,
        );
        let (res, report) = r.result.unwrap();
        assert_eq!(res["text"], "large");
        assert_eq!(report["tiers"][1]["status"], "ok");
    }

    #[test]
    fn stopping_the_chat_during_the_draft_starts_no_larger_model() {
        let started = Arc::new(Mutex::new(Vec::new()));
        let generate: TierFn = {
            let started = started.clone();
            Arc::new(move |k: usize, cancel: &Arc<AtomicBool>| {
                started.lock().unwrap().push(k);
                sleep_unless(Some(cancel), Duration::from_millis(200));
                Ok(json!({"text": format!("tier {k}")}))
            })
        };
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            s.store(true, Ordering::Relaxed);
        });
        let r = mux::run(
            &["s".to_string(), "l".to_string()],
            generate,
            &|_| {},
            Duration::from_secs(1),
            stop,
        );
        assert!(r.is_err());
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(started.lock().unwrap().clone(), vec![0]);
    }

    #[test]
    fn a_failing_or_slow_model_drops_out() {
        let r = mux_run(&["s", "m", "l"], &SML, Some(&[("l", 5.0)]), &["m"], 0.2);
        assert!(!r.events.iter().any(|e| e["type"] == "revise"));
        let (res, report) = r.result.unwrap();
        assert_eq!(res["text"], "small");
        assert!(report["tiers"][1]["status"]
            .as_str()
            .unwrap()
            .starts_with("error: RuntimeError"));
        assert_eq!(report["tiers"][2]["status"], "timeout");
        let r = mux_run(&["s", "l"], &SML, None, &["s"], 1.0);
        // without a draft the larger reply is still shown
        assert_eq!(r.result.unwrap().0["text"], "large");
        assert_eq!(r.events.last().unwrap()["type"], "revise");
        let r = mux_run(&["s", "l"], &[], None, &["s", "l"], 1.0);
        assert!(r
            .result
            .err()
            .unwrap()
            .contains("no model produced an answer"));
    }

    #[test]
    fn the_same_text_is_not_wiped_in_again_and_one_model_answers_as_usual() {
        let r = mux_run(
            &["s", "l"],
            &[("s", "same"), ("l", "same ")],
            None,
            &[],
            1.0,
        );
        assert_eq!(kinds(&r.events), vec!["token", "mux"]);
        assert_eq!(r.result.unwrap().1["tiers"][1]["status"], "ok, same text");
        let r = mux_run(&[""], &[("", "only")], None, &[], 1.0);
        assert_eq!(kinds(&r.events), vec!["token"]);
        let (res, report) = r.result.unwrap();
        assert_eq!(res["text"], "only");
        assert_eq!(report["tiers"][0]["model"], "primary");
    }

    fn model(id: &str, bytes: u64) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            path: format!("/nonexistent/{id}"),
            primary: false,
            bytes,
            family: String::new(),
        }
    }

    #[test]
    fn models_are_stacked_smallest_first() {
        assert_eq!(
            mux::tiers(&[model("big", 9 << 30), model("tiny", 1 << 30)]),
            vec!["tiny".to_string(), "big".to_string()]
        );
        assert_eq!(mux::tiers(&[]), vec![String::new()]);
    }

    // -- both modes through /api/chat ------------------------------------------------------------

    /// A node whose models each answer with their own text.
    struct Node {
        models: Vec<ModelInfo>,
        calls: Mutex<Vec<ChatRequest>>,
    }

    impl Node {
        fn new(models: Vec<ModelInfo>) -> Arc<Node> {
            Arc::new(Node {
                models,
                calls: Mutex::new(Vec::new()),
            })
        }
    }

    impl ChatService for Node {
        fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
            let m = req.model.clone().unwrap_or_else(|| "primary".into());
            self.calls.lock().unwrap().push(req);
            let (tx, rx) = mpsc::unbounded_channel();
            let text = format!("{m} says hi");
            tx.send(json!({"type": "token", "text": text, "id": 1, "step": 0, "ms": 1.0}))
                .unwrap();
            tx.send(
                json!({"type": "result", "text": text, "new_tokens": 3, "prompt_tokens": 2,
                           "cached_tokens": 0, "stop": "eos", "node": 7, "model": m}),
            )
            .unwrap();
            Ok(ChatHandle {
                events: rx,
                cancel: Arc::new(AtomicBool::new(false)),
            })
        }
        fn models(&self) -> Vec<ModelInfo> {
            self.models.clone()
        }
        fn load(&self, _model: Option<&str>) -> Load {
            Load::default()
        }
        fn node_id(&self) -> u32 {
            7
        }
    }

    /// The Python node's side of the chat page: nothing is asked of it here.
    struct Plain;

    impl brahma_dataplane::chatapi::senses::NodeAsk for Plain {
        fn ask(
            &self,
            op: &str,
            _req: Value,
            _timeout: Duration,
        ) -> futures::future::BoxFuture<'static, Result<Value, String>> {
            let r = Err(format!("ValueError: unknown op {op}"));
            Box::pin(async move { r })
        }
    }

    fn page(node: Arc<Node>, home: &Path) -> axum::Router {
        let prep = Arc::new(DefaultPrep {
            service: node.clone(),
            members_mesh: false,
            files: None,
            orchestra: Orchestra {
                home: Some(home.to_path_buf()),
                ..Default::default()
            },
            node: Arc::new(Plain),
            plugins: Arc::new(brahma_dataplane::plugins::Plugins::new(home)),
            connectors: Arc::new(brahma_dataplane::connectors::Connectors::from_env(home)),
        });
        chat_routes(Arc::new(
            ChatPage::new(node, prep, None).with_ping(Duration::from_millis(30)),
        ))
    }

    async fn chat(app: &axum::Router, body: Value) -> (u16, Vec<Value>, String) {
        let req = http::Request::builder()
            .method("POST")
            .uri("/api/chat")
            .header("host", "127.0.0.1:8080")
            .body(Body::from(body.to_string()))
            .unwrap();
        let r = app.clone().oneshot(req).await.unwrap();
        let status = r.status().as_u16();
        let text = String::from_utf8_lossy(&r.into_body().collect().await.unwrap().to_bytes())
            .into_owned();
        let evs = text
            .split("\n\n")
            .filter_map(|e| e.strip_prefix("data: "))
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        (status, evs, text)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_multiplexed_mode_streams_the_draft_then_the_revision_and_its_report() {
        let d = tempfile::tempdir().unwrap();
        let mut big = model("big", 9 << 30);
        big.primary = true;
        let node = Node::new(vec![big, model("tiny", 1 << 30)]);
        let app = page(node.clone(), d.path());
        let (status, evs, text) = chat(
            &app,
            json!({"model": mux::MODEL_ID.to_lowercase(),
                   "messages": [{"role": "user", "content": "Hello"}]}),
        )
        .await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            kinds(&evs),
            vec!["token", "mux", "revise", "mux_report", "done"],
            "{text}"
        );
        assert_eq!(evs[0]["text"], "tiny says hi");
        assert_eq!(evs[1]["pending"], json!(["big"]));
        assert_eq!(
            (evs[2]["text"].clone(), evs[2]["model"].clone()),
            (json!("big says hi"), json!("big"))
        );
        let tiers: Vec<_> = evs[3]["report"]["tiers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t["model"].clone(), t["status"].clone(), t["shown"].clone()))
            .collect();
        assert_eq!(
            tiers,
            vec![
                (json!("tiny"), json!("ok"), json!(true)),
                (json!("big"), json!("ok"), json!(true))
            ]
        );
        // the done event names the multiplexer, not the model that wrote the last revision
        assert_eq!(evs[4]["model"], mux::MODEL_ID);
        assert_eq!(
            evs[4]["model_reason"],
            "multiplexed: see the report under the reply"
        );
        let calls = node.calls.lock().unwrap().clone();
        let mut models: Vec<_> = calls.iter().map(|c| c.model.clone().unwrap()).collect();
        models.sort();
        assert_eq!(models, vec!["big".to_string(), "tiny".to_string()]);
        // replies the multiplexer runs are not read for facts again
        assert!(calls.iter().all(|c| !c.knowledge));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn layer_mode_answers_with_its_report() {
        let d = tempfile::tempdir().unwrap();
        let node = Node::new(vec![model("qwen3", 1)]);
        let app = page(node.clone(), d.path());
        let (status, evs, text) = chat(
            &app,
            json!({"mode": "layers", "messages": [{"role": "user", "content": "Hello"}]}),
        )
        .await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(kinds(&evs), vec!["token", "layers", "done"], "{text}");
        assert_eq!(evs[0]["text"], "primary says hi");
        let report = &evs[1]["report"];
        assert_eq!(report["plan"]["drafts"], json!(["general"]));
        assert_eq!(report["layers"][0]["status"], "ok");
        assert_eq!(evs[2]["model"], "layer cake");
        // the layer's instruction is in front of the chat
        let calls = node.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 1);
        let m = calls[0].messages.clone().unwrap();
        assert_eq!(m[0]["role"], "system");
        assert!(m[0]["content"]
            .as_str()
            .unwrap()
            .starts_with(lc::GENERAL_INSTRUCTION));
        // the virtual model asks for it too; a broken layers.json is an error event
        std::fs::write(d.path().join(lc::CONFIG_FILE), "{not json").unwrap();
        let (status, evs, _) = chat(
            &app,
            json!({"model": "brahma/auto:deep", "messages": [{"role": "user", "content": "x"}]}),
        )
        .await;
        assert_eq!(status, 200);
        assert_eq!(evs[0]["type"], "error");
        assert!(evs[0]["error"].as_str().unwrap().contains("layers.json"));
    }

    #[tokio::test]
    async fn tools_and_stops_need_one_model() {
        let d = tempfile::tempdir().unwrap();
        let app = page(Node::new(vec![model("qwen3", 1)]), d.path());
        for body in [
            json!({"mode": "layers", "stop": ["x"]}),
            json!({"model": mux::MODEL_ID, "tools": [{"type": "function", "function": {"name": "f"}}]}),
        ] {
            let (status, _, text) = chat(&app, body).await;
            assert_eq!(status, 400);
            assert!(
                text.contains("tools and stop work with one model"),
                "{text}"
            );
        }
    }

    #[test]
    fn untrusted_facts_cannot_write_a_turn_boundary() {
        for mark in [
            "<|im_end|>",
            "<|start_of_role|>",
            "<｜User｜>",
            "<start_of_turn>",
            "</s>",
            "[/INST]",
            "<tool_call>",
            "</tool_response>",
        ] {
            let mut f = LFact::new(mark, "p", "o", "x");
            f.status = "known".into();
            let out = lc::format_facts(&[f]);
            assert!(!out.contains(mark), "{out}");
            let tail: String = mark
                .chars()
                .rev()
                .take(3)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            assert!(out.contains(&tail), "{out}");
        }
    }
}
