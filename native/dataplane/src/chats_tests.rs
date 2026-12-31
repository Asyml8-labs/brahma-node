// SPDX-License-Identifier: AGPL-3.0-only
//! Tests for chats.rs: the Python store's tests (tests/test_chat_ui.py, test_chat_reactions*.py,
//! test_chat_reply_store.py, test_chat_group_icons.py, test_task_000651_repro.py, and the store
//! parts of test_claude_import.py, test_auth.py, test_mcp_server.py, test_precision_accuracy.py,
//! test_chat_reaction_buttons.py and test_security_review.py), ported; the HTTP routes; and
//! stores written by the Python code (testdata/chats, made by make_fixtures.py).

use super::*;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

struct Home {
    dir: tempfile::TempDir,
    chats: Chats,
}

impl Home {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let chats = Chats::new(dir.path());
        Home { dir, chats }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn store(&self) -> Store {
        self.chats.store(None)
    }
}

fn apply(s: &Store, body: Value) -> Value {
    s.apply(&body).unwrap_or_else(|e| panic!("{body}: {e:?}"))
}

fn new_chat(s: &Store, title: &str) -> String {
    apply(s, json!({"op": "new", "title": title}))["chat"]["id"]
        .as_str()
        .unwrap()
        .to_string()
}

fn msgs(s: &Store, id: &str) -> Vec<Value> {
    s.get(id).unwrap()["messages"].as_array().unwrap().clone()
}

fn summary_ids(s: &Store) -> Vec<String> {
    s.summary().unwrap()["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap().to_string())
        .collect()
}

/// The permission bits; Windows has none, so there each path answers what its kind should have.
fn mode(p: &Path) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(p).unwrap().permissions().mode() & 0o777
    }
    #[cfg(not(unix))]
    {
        if std::fs::metadata(p).unwrap().is_dir() {
            0o700
        } else {
            0o600
        }
    }
}

fn gz_json(p: &Path) -> Value {
    let raw = crate::gzip::gunzip(&std::fs::read(p).unwrap(), usize::MAX).unwrap();
    parse_json(&raw).unwrap()
}

fn cleaned(v: Value) -> Vec<Value> {
    messages(Some(&v)).unwrap()
}

fn glob_gz(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|r| {
            r.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".json.gz"))
                .count()
        })
        .unwrap_or(0)
}

// -- test_chat_reactions_store.py, test_chat_reaction_buttons.py, test_chat_reactions.py ----------

#[test]
fn reactions_tuple_has_new_values() {
    assert_eq!(
        REACTIONS,
        ["like", "love", "dislike", "done", "laugh", "thanks", "ship"]
    );
}

#[test]
fn save_keeps_new_reactions_and_drops_unknown() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "first", "reaction": "ship"},
            {"role": "assistant", "content": "second", "reaction": "laugh"},
            {"role": "user", "content": "third", "reaction": "love"},
            {"role": "assistant", "content": "fourth", "reaction": "bogus"}]}),
    );
    let got: Vec<Value> = msgs(&s, &id)
        .iter()
        .map(|m| m.get("reaction").cloned().unwrap_or(Value::Null))
        .collect();
    assert_eq!(
        got,
        [json!("ship"), json!("laugh"), json!("love"), Value::Null]
    );
}

#[test]
fn a_save_from_an_out_of_date_copy_is_refused() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    let said = |t: &str| json!([{"role": "user", "content": t}]);
    let seen = s.get(&id).unwrap()["updated"].clone();
    std::thread::sleep(std::time::Duration::from_millis(5));
    let first = json!({"op": "save", "id": id, "messages": said("phone"), "seen": seen});
    let now = apply(&s, first)["chat"]["updated"].clone();
    let late = json!({"op": "save", "id": id, "messages": said("old window"), "seen": seen});
    assert_eq!(s.apply(&late).unwrap_err().status, 409);
    assert_eq!(msgs(&s, &id)[0]["content"], "phone");
    // the current time is taken, and so is a save that names none (an importer, a script)
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": said("next"), "seen": now}),
    );
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": said("plain")}),
    );
    assert_eq!(msgs(&s, &id)[0]["content"], "plain");
}

#[test]
fn keep_reactions_preserves_done_reaction() {
    let old = [json!({"role": "user", "content": "hi", "reaction": "done"})];
    let out = keep_reactions(Some(&old), vec![json!({"role": "user", "content": "hi"})]);
    assert_eq!(out[0]["reaction"], "done");
}

#[test]
fn done_laugh_thanks_ship_are_kept_in_store() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "hi", "reaction": "done"},
            {"role": "assistant", "content": "hello", "reaction": "laugh"},
            {"role": "user", "content": "again", "reaction": "thanks"},
            {"role": "assistant", "content": "ok", "reaction": "ship"}]}),
    );
    let got = msgs(&s, &id);
    let r: Vec<&str> = got
        .iter()
        .map(|m| m["reaction"].as_str().unwrap())
        .collect();
    assert_eq!(r, ["done", "laugh", "thanks", "ship"]);
    for m in &got {
        assert!(m
            .as_object()
            .unwrap()
            .keys()
            .all(|k| ["role", "content", "reaction"].contains(&k.as_str())));
    }
}

#[test]
fn the_store_keeps_known_reactions_and_drops_others() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "hi", "reaction": "love"},
            {"role": "assistant", "content": "hello", "reaction": "dislike"},
            {"role": "user", "content": "again", "reaction": "<img src=x>"},
            {"role": "assistant", "content": "ok", "reaction": ["like"]}]}),
    );
    let got = msgs(&s, &id);
    let r: Vec<Value> = got
        .iter()
        .map(|m| m.get("reaction").cloned().unwrap_or(Value::Null))
        .collect();
    assert_eq!(
        r,
        [json!("love"), json!("dislike"), Value::Null, Value::Null]
    );
}

fn source_id(s: &Store, source: &str) -> String {
    rows(&s.load().unwrap()["chats"])
        .find(|c| c.get("source").and_then(Value::as_str) == Some(source))
        .map(|c| c["id"].as_str().unwrap().to_string())
        .unwrap()
}

#[test]
fn a_reaction_does_not_block_a_newer_import() {
    let h = Home::new();
    let s = h.store();
    let m = json!([{"role": "user", "content": "Do cats purr?"}, {"role": "assistant", "content": "Yes."}]);
    s.import_chats(
        &json!([{"source": "claude:x", "title": "Cats", "updated": 1000.0, "messages": m}]),
        "From Claude",
    )
    .unwrap();
    let id = source_id(&s, "claude:x");
    let mut liked = m.as_array().unwrap().clone();
    liked[1]["reaction"] = json!("like");
    apply(&s, json!({"op": "save", "id": id, "messages": liked}));
    assert_eq!(
        s.get(&id).unwrap()["updated"],
        json!(1000.0),
        "a reaction alone does not move the chat up the list or count as chatting here"
    );
    let mut more = m.as_array().unwrap().clone();
    more.push(json!({"role": "user", "content": "And dogs?"}));
    let r = s
        .import_chats(
            &json!([{"source": "claude:x", "title": "Cats", "updated": 2000.0, "messages": more}]),
            "From Claude",
        )
        .unwrap();
    let mut got = msgs(&s, &id);
    assert_eq!(r.updated, 1);
    assert_eq!(got.len(), 3);
    assert_eq!(got[1]["reaction"], "like");
    got.push(json!({"role": "assistant", "content": "Also no."}));
    apply(&s, json!({"op": "save", "id": id, "messages": got}));
    assert!(
        s.get(&id).unwrap()["updated"].as_f64().unwrap() > 2000.0,
        "a new message still counts"
    );
}

#[test]
fn saving_again_from_an_import_keeps_reactions() {
    // the store side of test_saving_again_from_claude_or_an_import_keeps_reactions (mcp_server
    // saves through import_chats with a newer `updated` each time)
    let h = Home::new();
    let s = h.store();
    let m = vec![
        json!({"role": "user", "content": "Do cats purr?"}),
        json!({"role": "assistant", "content": "Yes."}),
    ];
    let save = |t: f64, m: Vec<Value>| {
        s.import_chats(
            &json!([{"source": "claude-mcp:conv-1", "title": "Cats", "updated": t, "messages": m}]),
            "Saved from Claude",
        )
        .unwrap()
    };
    save(1000.0, m.clone());
    let id = source_id(&s, "claude-mcp:conv-1");
    let mut loved = m.clone();
    loved[1]["reaction"] = json!("love");
    apply(&s, json!({"op": "save", "id": id, "messages": loved}));
    let mut more = m.clone();
    more.push(json!({"role": "user", "content": "And dogs?"}));
    save(2000.0, more);
    let got = msgs(&s, &id);
    assert_eq!(got.len(), 3);
    assert_eq!(
        got[1]["reaction"], "love",
        "a new message keeps the reactions on the old ones"
    );
    save(
        3000.0,
        vec![m[0].clone(), json!({"role": "assistant", "content": "No."})],
    );
    assert!(
        msgs(&s, &id)[1].get("reaction").is_none(),
        "a reply that changed loses its reaction"
    );
}

// -- test_chat_reply_store.py -------------------------------------------------------------------

fn long() -> String {
    "abcdef".repeat(50)
}

#[test]
fn a_valid_reply_to_points_at_an_earlier_message() {
    let out = cleaned(json!([
        {"role": "user", "content": "What is Brahma?"},
        {"role": "assistant", "content": "A node."},
        {"role": "user", "content": "Tell me more", "reply_to": {"index": 1, "excerpt": "A node."}}]));
    assert_eq!(
        out[2]["reply_to"],
        json!({"index": 1, "excerpt": "A node."})
    );
    assert!(out[0].get("reply_to").is_none() && out[1].get("reply_to").is_none());
}

#[test]
fn the_excerpt_is_truncated_to_200_characters() {
    let out = cleaned(json!([
        {"role": "user", "content": "What is Brahma?"},
        {"role": "assistant", "content": "A node.", "reply_to": {"index": 0, "excerpt": long()}}]));
    let rt = &out[1]["reply_to"];
    assert_eq!(rt["excerpt"].as_str().unwrap(), &long()[..200]);
    assert_eq!(rt["index"], 0);
    assert_eq!(
        rt.as_object().unwrap().len(),
        2,
        "only the index and the excerpt are kept"
    );
}

#[test]
fn an_earlier_boundary_is_kept_but_self_and_future_are_dropped() {
    let out = cleaned(json!([
        {"role": "user", "content": "m0", "reply_to": {"index": 0, "excerpt": "self at 0"}},
        {"role": "assistant", "content": "m1", "reply_to": {"index": 1, "excerpt": "self at 1"}},
        {"role": "user", "content": "m2", "reply_to": {"index": 2, "excerpt": "future"}},
        {"role": "assistant", "content": "m3", "reply_to": {"index": 2, "excerpt": "earlier"}}]));
    assert!(out[..3].iter().all(|m| m.get("reply_to").is_none()));
    assert_eq!(
        out[3]["reply_to"],
        json!({"index": 2, "excerpt": "earlier"})
    );
}

#[test]
fn malformed_reply_to_is_dropped_silently() {
    let input = json!([
        {"role": "user", "content": "q", "reply_to": {"index": 0, "excerpt": "a"}},
        {"role": "assistant", "content": "a", "reply_to": {"index": 5, "excerpt": "b"}},
        {"role": "user", "content": "q2", "reply_to": {"index": -1, "excerpt": "c"}},
        {"role": "assistant", "content": "a2", "reply_to": {"index": "3", "excerpt": "d"}},
        {"role": "user", "content": "q3", "reply_to": {"index": 1.5, "excerpt": "e"}},
        {"role": "assistant", "content": "a3", "reply_to": {"index": 0, "excerpt": 7}},
        {"role": "user", "content": "q4", "reply_to": "nope"},
        {"role": "assistant", "content": "a4", "reply_to": {"index": 0}},
        {"role": "user", "content": "q5", "reply_to": {"index": true, "excerpt": "f"}}]);
    let out = cleaned(input.clone());
    assert_eq!(out.len(), input.as_array().unwrap().len());
    for m in &out {
        let keys: Vec<&String> = m.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["content", "role"]);
    }
    // 1.0 is a float to Python's json, not an int
    let f = parse_json(br#"[{"role":"user","content":"a"},{"role":"user","content":"b","reply_to":{"index":0.0,"excerpt":"x"}}]"#).unwrap();
    assert!(cleaned(f)[1].get("reply_to").is_none());
}

#[test]
fn a_malformed_reply_to_does_not_reject_the_message() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "q", "reply_to": {"index": 9, "excerpt": "x"}},
            {"role": "assistant", "content": "a", "reply_to": {"index": 0, "excerpt": "q"}}]}),
    );
    let got = msgs(&s, &id);
    assert!(got[0].get("reply_to").is_none());
    assert_eq!(got[1]["reply_to"], json!({"index": 0, "excerpt": "q"}));
}

#[test]
fn keep_reactions_carries_over_a_reply_to() {
    let old = [
        json!({"role": "user", "content": "What is Brahma?"}),
        json!({"role": "assistant", "content": "A node.", "reply_to": {"index": 0, "excerpt": "What is Brahma?"}}),
    ];
    let out = keep_reactions(
        Some(&old),
        vec![
            json!({"role": "user", "content": "What is Brahma?"}),
            json!({"role": "assistant", "content": "A node."}),
        ],
    );
    assert_eq!(
        out[1]["reply_to"],
        json!({"index": 0, "excerpt": "What is Brahma?"})
    );
}

#[test]
fn a_reimport_keeps_the_reply_to() {
    let h = Home::new();
    let s = h.store();
    s.import_chats(
        &json!([{"source": "claude:x", "title": "Cats", "updated": 1000.0, "messages": [
            {"role": "user", "content": "What is Brahma?"},
            {"role": "assistant", "content": "A node.", "reply_to": {"index": 0, "excerpt": "What is Brahma?"}}]}]),
        "From Claude",
    )
    .unwrap();
    let id = source_id(&s, "claude:x");
    s.import_chats(
        &json!([{"source": "claude:x", "title": "Cats", "updated": 2000.0, "messages": [
            {"role": "user", "content": "What is Brahma?"},
            {"role": "assistant", "content": "A node."}]}]),
        "From Claude",
    )
    .unwrap();
    assert_eq!(
        msgs(&s, &id)[1]["reply_to"],
        json!({"index": 0, "excerpt": "What is Brahma?"})
    );
}

#[test]
fn a_new_reply_to_is_not_overwritten_by_carry_over() {
    let old = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "a", "reply_to": {"index": 0, "excerpt": "old"}}),
    ];
    let out = keep_reactions(
        Some(&old),
        vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a", "reply_to": {"index": 0, "excerpt": "new"}}),
        ],
    );
    assert_eq!(out[1]["reply_to"]["excerpt"], "new");
}

#[test]
fn a_reply_to_is_not_carried_when_the_message_changed() {
    let old = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "a", "reply_to": {"index": 0, "excerpt": "q"}}),
    ];
    let out = keep_reactions(
        Some(&old),
        vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "changed"}),
        ],
    );
    assert!(out[1].get("reply_to").is_none());
}

// -- test_chat_group_icons.py -------------------------------------------------------------------

fn group_of<'a>(s: &'a Value, gid: &str) -> &'a Value {
    s["groups"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["id"] == gid)
        .unwrap()
}

#[test]
fn group_icons_are_set_cleared_and_checked() {
    let h = Home::new();
    let s = h.store();
    let r = apply(
        &s,
        json!({"op": "group_new", "name": "Science", "icon": "flask"}),
    );
    let gid = r["groups"][0]["id"].as_str().unwrap().to_string();
    assert_eq!(
        r["groups"],
        json!([{"id": gid, "name": "Science", "collapsed": false, "icon": "flask"}])
    );
    let r = apply(&s, json!({"op": "group_new", "name": "General"}));
    let last = r["groups"].as_array().unwrap().last().unwrap();
    assert_eq!(
        *last,
        json!({"id": last["id"], "name": "General", "collapsed": false})
    );
    for icon in ["\u{1f9ea}", "\u{1f44d}\u{1f3fd}"] {
        let r = apply(&s, json!({"op": "group_icon", "id": gid, "icon": icon}));
        assert_eq!(group_of(&r, &gid)["icon"], icon);
    }
    let r = apply(&s, json!({"op": "group_icon", "id": gid, "icon": null}));
    assert!(group_of(&r, &gid).get("icon").is_none());
    let before = s.summary().unwrap();
    let mut bad: Vec<Value> = [
        "<img src=x>",
        &"a".repeat(40),
        "abc",
        "\u{1f600}\u{1f600}",
        "1",
        "1\u{fe0f}",
    ]
    .iter()
    .map(|s| json!(s))
    .collect();
    bad.push(json!(5));
    bad.push(parse_json(br#""\ud800""#).unwrap()); // a lone surrogate, as a JSON escape
    for icon in bad {
        let e = s
            .apply(&json!({"op": "group_icon", "id": gid, "icon": icon}))
            .unwrap_err();
        assert_eq!(e.status, 400, "{icon}");
        assert!(e.message.contains("icon: a built-in name or one emoji"));
    }
    assert_eq!(s.summary().unwrap(), before);
}

#[test]
fn keycap_emoji_are_one_icon() {
    let h = Home::new();
    let s = h.store();
    let r = apply(&s, json!({"op": "group_new", "name": "Numbers"}));
    let gid = r["groups"][0]["id"].as_str().unwrap().to_string();
    for keycap in ["1\u{fe0f}\u{20e3}", "#\u{20e3}", "*\u{fe0f}\u{20e3}"] {
        let r = apply(&s, json!({"op": "group_icon", "id": gid, "icon": keycap}));
        assert_eq!(group_of(&r, &gid)["icon"], keycap);
    }
    // a flag (two regional indicators) and a ZWJ sequence are one emoji each
    for one in ["\u{1f1ef}\u{1f1f5}", "\u{1f468}\u{200d}\u{1f4bb}"] {
        let r = apply(&s, json!({"op": "group_icon", "id": gid, "icon": one}));
        assert_eq!(group_of(&r, &gid)["icon"], one);
    }
}

// -- test_task_000651_repro.py ------------------------------------------------------------------

#[test]
fn save_with_notes_only_keeps_updated_unchanged() {
    let mut h = Home::new();
    let clock = Arc::new(Mutex::new(1000.0f64));
    let c2 = clock.clone();
    h.chats.hooks.clock = Some(Arc::new(move || *c2.lock().unwrap()));
    let s = h.store();
    let id = new_chat(&s, "Test chat");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!", "notes": [
                {"kind": "model", "title": "Model info", "text": "gpt-4o"},
                {"kind": "privacy", "title": "Privacy mode", "text": "mesh"}]}]}),
    );
    let c = s.get(&id).unwrap();
    assert_eq!(
        c["messages"][1]["notes"],
        json!([{"kind": "model", "title": "Model info", "text": "gpt-4o"},
               {"kind": "privacy", "title": "Privacy mode", "text": "mesh"}])
    );
    *clock.lock().unwrap() = 1000.5;
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!", "notes": [
                {"kind": "model", "title": "Updated model", "text": "gpt-4o-2025-05"},
                {"kind": "speed", "title": "Speed", "text": "fast"},
                {"kind": "steps", "title": "1 step", "text": "done Read a.md"}]}]}),
    );
    let c2 = s.get(&id).unwrap();
    assert_eq!(c2["messages"][1]["notes"][1]["kind"], "speed");
    assert_eq!(c2["messages"][1]["notes"][2]["text"], "done Read a.md");
    assert_eq!(c2["updated"], c["updated"]);
    assert_eq!(c2["updated"], json!(1000.0));
}

#[test]
fn keep_reactions_carries_notes_over_to_a_save_without_them() {
    let notes = json!([{"kind": "model", "title": "Model info", "text": "gpt-4o"}]);
    let old = [
        json!({"role": "user", "content": "Hello"}),
        json!({"role": "assistant", "content": "Hi there!", "notes": notes, "reaction": "like"}),
    ];
    let same = keep_reactions(
        Some(&old),
        vec![
            json!({"role": "user", "content": "Hello"}),
            json!({"role": "assistant", "content": "Hi there!"}),
        ],
    );
    assert_eq!(same[1]["notes"], notes);
    assert_eq!(same[1]["reaction"], "like");
    let changed = keep_reactions(
        Some(&old),
        vec![
            json!({"role": "user", "content": "Hello"}),
            json!({"role": "assistant", "content": "Something else"}),
        ],
    );
    assert!(changed[1].get("notes").is_none());
}

#[test]
fn notes_are_checked_and_capped_when_a_chat_is_saved() {
    let good = json!({"kind": "model", "title": "Model", "text": "granite"});
    let mut notes = vec![
        json!("not a dict"),
        json!({"kind": "unknown", "title": "t", "text": "x"}),
        json!({"kind": "model", "title": "t".repeat(61), "text": "x"}),
        json!({"kind": "model", "title": "t", "text": "x".repeat(401)}),
        json!({"kind": "model", "title": 5, "text": "x"}),
    ];
    let titled = |i: usize| {
        let mut g = good.clone();
        g["title"] = json!(format!("Model {i}"));
        g
    };
    notes.extend((0..8).map(titled));
    let out = cleaned(json!([
        {"role": "user", "content": "Hi", "notes": [good]},
        {"role": "assistant", "content": "Hello", "notes": notes}]));
    assert!(
        out[0].get("notes").is_none(),
        "only assistant messages carry notes"
    );
    assert_eq!(out[1]["notes"], Value::Array((0..6).map(titled).collect()));
    let junk = cleaned(json!([{"role": "assistant", "content": "x", "notes": ["junk"]}]));
    assert!(junk[0].get("notes").is_none());
}

// -- test_precision_accuracy.py, test_auth.py, test_security_review.py ----------------------------

#[test]
fn chats_keep_the_mesh_mark() {
    let out = cleaned(json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo", "privacy": "mesh"},
        {"role": "assistant", "content": "x", "privacy": "evil"}]));
    assert_eq!(out[1]["privacy"], "mesh");
    assert!(out[2].get("privacy").is_none());
}

#[test]
fn chats_are_kept_per_account() {
    let h = Home::new();
    let a = "a".repeat(16);
    apply(
        &h.chats.store(Some(&a)),
        json!({"op": "new", "title": "mine"}),
    );
    assert_eq!(
        h.chats.store(Some(&"b".repeat(16))).summary().unwrap()["chats"],
        json!([])
    );
    assert_eq!(h.store().summary().unwrap()["chats"], json!([]));
    assert!(h
        .path()
        .join("users")
        .join(&a)
        .join("chats/index.json")
        .exists());
    // the path is shown to the machine's owner only; an id that is not an account id is the
    // machine's own store, as chats.set_scope
    assert!(h.chats.store(Some(&a)).summary().unwrap()["file"].is_null());
    assert!(h.store().summary().unwrap()["file"].is_string());
    assert_eq!(h.chats.store(Some("local")).dir(), h.path().join("chats"));
    assert_eq!(
        h.chats.store(Some("../../etc/xx")).dir(),
        h.path().join("chats")
    );
}

#[test]
fn secret_writers_use_write_private() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    assert_eq!(mode(&s.index_path()), 0o600);
    assert_eq!(mode(&h.path().join(format!("chats/{id}.json.gz"))), 0o600);
    assert_eq!(mode(&h.path().join("chats")), 0o700);
    let left: Vec<String> = std::fs::read_dir(s.dir())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

// -- test_chat_ui.py ----------------------------------------------------------------------------

#[test]
fn chats_new_save_rename_move_and_groups() {
    let h = Home::new();
    let s = h.store();
    let c = apply(&s, json!({"op": "new"}))["chat"].clone();
    assert_eq!(c["title"], "New chat");
    assert_eq!(c["messages"], json!([]));
    let id = c["id"].as_str().unwrap().to_string();
    assert_eq!(id.len(), 16);
    apply(
        &s,
        json!({"op": "save", "id": id, "title": "  Capital   of Australia ", "messages": [
            {"role": "user", "content": "Capital of Australia?"},
            {"role": "assistant", "content": "Canberra."}]}),
    );
    assert_eq!(s.get(&id).unwrap()["title"], "Capital of Australia");
    assert_eq!(msgs(&s, &id)[1]["content"], "Canberra.");
    let g = apply(&s, json!({"op": "group_new", "name": "Geography"}))["group"].clone();
    apply(&s, json!({"op": "move", "id": id, "group": g["id"]}));
    apply(&s, json!({"op": "rename", "id": id, "title": "Australia"}));
    let r = apply(
        &s,
        json!({"op": "group_collapse", "id": g["id"], "collapsed": true}),
    );
    assert_eq!(
        r["groups"],
        json!([{"id": g["id"], "name": "Geography", "collapsed": true}])
    );
    assert_eq!(
        r["chats"][0],
        json!({"id": id, "title": "Australia", "group": g["id"], "updated": r["chats"][0]["updated"], "n": 2})
    );
    let r = apply(&s, json!({"op": "group_delete", "id": g["id"]}));
    assert_eq!(r["groups"], json!([]));
    assert!(
        r["chats"][0]["group"].is_null(),
        "deleting a group keeps its chats"
    );
    assert!(gz_json(&h.path().join(format!("chats/{id}.json.gz")))["group"].is_null());
    let r = apply(&s, json!({"op": "delete", "id": id}));
    assert_eq!(r["chats"], json!([]));
}

#[test]
fn chats_file_is_private_and_input_is_checked() {
    let h = Home::new();
    let s = h.store();
    let c = apply(&s, json!({"op": "new", "title": "x".repeat(500)}))["chat"].clone();
    assert_eq!(c["title"].as_str().unwrap().len(), MAX_TITLE);
    assert_eq!(mode(&s.index_path()), 0o600);
    let id = c["id"].clone();
    for b in [
        json!({"op": "rename", "id": "../../etc", "title": "t"}),
        json!({"op": "move", "id": id, "group": "nope"}),
        json!({"op": "save", "id": id, "messages": [{"role": "system", "content": "x"}]}),
        json!({"op": "save", "id": id, "messages": "x"}),
        json!({"op": "explode"}),
        json!({}),
        json!([]),
        json!({"op": "rename", "id": id, "title": 5}),
    ] {
        assert_eq!(s.apply(&b).unwrap_err().status, 400, "{b}");
    }
    assert_eq!(
        s.apply(&json!({"op": "move", "id": id, "group": "0".repeat(16)}))
            .unwrap_err()
            .status,
        404
    );
    let e = s
        .apply(&json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "x".repeat(MAX_CHAT_BYTES + 10)}]}))
        .unwrap_err();
    assert_eq!(e.status, 413);
    assert_eq!(
        e.message,
        "this chat is over 2 MB and is not saved; start a new one"
    );
    let e = s
        .apply(&json!({"op": "save", "id": id, "messages": vec![json!({"role": "user", "content": "x"}); 401]}))
        .unwrap_err();
    assert_eq!(e.message, "messages: a list of at most 400");
    assert_eq!(
        s.apply(&json!({"op": "x".repeat(60)})).unwrap_err().message,
        format!("unknown op {}", "x".repeat(40))
    );
}

#[test]
fn the_size_cap_counts_what_python_json_dumps_writes() {
    // json.dumps escapes non-ASCII (6 characters for one CJK character), so a message that is
    // 1 MB of UTF-8 is over the 2 MB cap; Python and Rust measure it alike
    let big = "\u{6f22}".repeat(350_000);
    let e = messages(Some(&json!([{"role": "user", "content": big}]))).unwrap_err();
    assert_eq!(e.status, 413);
    let fits = "\u{6f22}".repeat(340_000);
    assert!(messages(Some(&json!([{"role": "user", "content": fits}]))).is_ok());
    assert_eq!(
        to_json(
            &json!([{"role": "user", "content": "caf\u{e9} \u{1f600}", "n": 1.5}]),
            true
        ),
        r#"[{"content": "caf\u00e9 \ud83d\ude00", "n": 1.5, "role": "user"}]"#
    );
}

#[test]
fn a_broken_store_is_refused_not_overwritten() {
    let h = Home::new();
    let s = h.store();
    std::fs::create_dir_all(s.dir()).unwrap();
    for broken in [s.index_path(), h.path().join("chats.json")] {
        std::fs::write(&broken, "{not json").unwrap();
        let e = s.apply(&json!({"op": "new"})).unwrap_err();
        assert_eq!(e.status, 500);
        assert_eq!(std::fs::read_to_string(&broken).unwrap(), "{not json");
        std::fs::remove_file(&broken).unwrap();
    }
}

#[test]
fn each_chat_is_its_own_brahma_format_file() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "Trip");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": "Lisbon?"}, {"role": "assistant", "content": "Yes."}]}),
    );
    let f = h.path().join(format!("chats/{id}.json.gz"));
    let rec = gz_json(&f);
    assert_eq!(
        (
            rec["version"].clone(),
            rec["id"].clone(),
            rec["title"].clone()
        ),
        (json!(2), json!(id), json!("Trip"))
    );
    assert_eq!(
        rec["messages"][1],
        json!({"role": "assistant", "content": "Yes."})
    );
    assert_eq!(mode(&f), 0o600);
    let raw = crate::gzip::gunzip(&std::fs::read(&f).unwrap(), usize::MAX).unwrap();
    assert!(!String::from_utf8(raw).unwrap().contains(": "));
    let index: Value = parse_json(&std::fs::read(s.index_path()).unwrap()).unwrap();
    assert!(index["chats"][0].get("messages").is_none());
    assert_eq!(s.summary().unwrap()["chats"][0]["n"], 2);
    let g = apply(&s, json!({"op": "group_new", "name": "Travel"}))["group"].clone();
    apply(&s, json!({"op": "move", "id": id, "group": g["id"]}));
    assert_eq!(gz_json(&f)["group"], g["id"], "the file stands on its own");
    apply(&s, json!({"op": "delete", "id": id}));
    assert!(!f.exists());
    assert_eq!(s.summary().unwrap()["chats"], json!([]));
}

#[test]
fn a_one_file_store_is_moved_to_chat_files_once() {
    let h = Home::new();
    let s = h.store();
    let (a, b, c) = ("a".repeat(16), "b".repeat(16), "c".repeat(16));
    let old = json!({"version": 1, "groups": [{"id": a, "name": "G", "collapsed": false}],
        "chats": [{"id": b, "title": "Old", "group": a, "created": 1.0, "updated": 2.0,
                   "messages": [{"role": "user", "content": "hi"}], "source": "claude.ai:x"},
                  {"id": "../bad", "title": "skipped"}]});
    std::fs::write(h.path().join("chats.json"), old.to_string()).unwrap();
    let r = s.summary().unwrap();
    let listed: Vec<(Value, Value, Value)> = r["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["title"].clone(), c["n"].clone(), c["group"].clone()))
        .collect();
    assert_eq!(listed, [(json!("Old"), json!(1), json!(a))]);
    assert_eq!(
        s.get(&b).unwrap()["messages"],
        json!([{"role": "user", "content": "hi"}])
    );
    assert_eq!(s.get(&b).unwrap()["source"], "claude.ai:x");
    assert!(!h.path().join("chats.json").exists() && h.path().join("chats.json.v1").exists());
    apply(&s, json!({"op": "new"})); // the store works on from here
    assert_eq!(summary_ids(&s).len(), 2);
    // a process still on the old code writes a fresh chats.json: it is merged in, not lost
    let late = json!({"version": 1, "groups": [], "chats": [
        {"id": c, "title": "Late", "group": null, "created": 3.0, "updated": 3.0, "messages": []},
        {"id": b, "title": "Old, edited later", "group": a, "created": 1.0, "updated": 9e9,
         "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}]});
    std::fs::write(h.path().join("chats.json"), late.to_string()).unwrap();
    let r = s.summary().unwrap();
    let by: HashMap<String, Value> = r["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["title"].as_str().unwrap().to_string(), c["n"].clone()))
        .collect();
    assert_eq!(by.get("Late"), Some(&json!(0)));
    assert_eq!(by.get("Old, edited later"), Some(&json!(2)));
    assert_eq!(by.len(), 3);
    assert!(!h.path().join("chats.json").exists());
    let kept = std::fs::read_dir(h.path())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("chats.json.v1"))
        .count();
    assert_eq!(kept, 2);
}

#[test]
fn an_import_by_a_signed_in_account_writes_its_own_chat_files() {
    let h = Home::new();
    let a = "a".repeat(16);
    let s = h.chats.store(Some(&a));
    let items: Vec<Value> = (0..6)
        .map(|i| {
            json!({"source": format!("claude.ai:{i}"), "title": format!("t{i}"),
                        "messages": [{"role": "user", "content": "hi"}]})
        })
        .collect();
    let r = s.import_chats(&Value::Array(items), "Claude").unwrap();
    assert_eq!(r.added, 6);
    for id in summary_ids(&s) {
        assert_eq!(
            s.get(&id).unwrap()["messages"],
            json!([{"role": "user", "content": "hi"}])
        );
    }
    assert_eq!(glob_gz(&h.path().join("users").join(&a).join("chats")), 6);
    assert_eq!(glob_gz(&h.path().join("chats")), 0);
    assert_eq!(h.store().heal().unwrap().orphans, 0);
}

#[test]
fn a_missing_chat_file_is_made_again_and_a_damaged_one_is_repaired_only_by_its_import() {
    let h = Home::new();
    let s = h.store();
    let item = json!({"source": "claude.ai:x", "title": "t", "updated": 10.0,
                      "messages": [{"role": "user", "content": "hi"}]});
    s.import_chats(&json!([item]), "Claude").unwrap();
    let id = summary_ids(&s)[0].clone();
    let f = h.path().join(format!("chats/{id}.json.gz"));
    std::fs::remove_file(&f).unwrap();
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [{"role": "user", "content": "again"}]}),
    );
    assert_eq!(msgs(&s, &id)[0]["content"], "again");
    let mut good = std::fs::read(&f).unwrap();
    good[12..20].fill(0xff); // damaged inside the compressed data
    std::fs::write(&f, &good).unwrap();
    assert_eq!(
        s.all_chats().unwrap()[0]["messages"],
        json!([]),
        "one bad chat does not stop a search"
    );
    std::fs::write(&f, b"not gzip").unwrap();
    assert!(s
        .apply(
            &json!({"op": "save", "id": id, "messages": [{"role": "user", "content": "over it"}]})
        )
        .is_err());
    assert_eq!(
        std::fs::read(&f).unwrap(),
        b"not gzip",
        "refused, not overwritten"
    );
    let mut later = item.clone();
    later["updated"] = json!(9e9);
    s.import_chats(&json!([later]), "Claude").unwrap();
    assert_eq!(s.get(&id).unwrap()["messages"], item["messages"]);
}

#[test]
fn a_chat_deleted_while_a_reader_holds_the_old_index_reads_as_gone() {
    let h = Home::new();
    let s = h.store();
    let keep = new_chat(&s, "keep");
    let gone = new_chat(&s, "gone");
    let stale = s.load().unwrap(); // a lock-free reader's snapshot
    apply(&s, json!({"op": "delete", "id": gone}));
    assert_eq!(s.get_from(&stale, &gone).unwrap_err().status, 404);
    let ids: Vec<Value> = s
        .all_chats_from(&stale)
        .unwrap()
        .iter()
        .map(|c| c["id"].clone())
        .collect();
    assert_eq!(ids, [json!(keep)]);
    // still listed, file lost: an error, not "gone"
    std::fs::remove_file(h.path().join(format!("chats/{keep}.json.gz"))).unwrap();
    assert_eq!(s.get_from(&stale, &keep).unwrap_err().status, 500);
    assert_eq!(s.all_chats_from(&stale).unwrap()[0]["messages"], json!([]));
}

#[test]
fn a_deleted_chat_stays_gone_while_a_reimport_writes_its_file_again() {
    let mut h = Home::new();
    let s0 = h.store();
    let keep = new_chat(&s0, "keep");
    let gone = new_chat(&s0, "gone");
    let stale = s0.load().unwrap();
    apply(&s0, json!({"op": "delete", "id": gone}));
    let g = gone.clone();
    // the read misses the file, then an import writes it again
    h.chats.hooks.read_messages = Some(Arc::new(move |s: &Store, id: &str| {
        if id == g && !s.chat_path(id).unwrap().exists() {
            let mut m = Map::new();
            m.insert("id".into(), json!(g));
            m.insert("title".into(), json!("gone"));
            m.insert("created".into(), json!(1));
            m.insert("updated".into(), json!(1));
            s.write_chat(&m, &[]).unwrap();
            return Some(Err(ChatError::new("missing", 500)));
        }
        None
    }));
    let s = h.store();
    let ids: Vec<Value> = s
        .all_chats_from(&stale)
        .unwrap()
        .iter()
        .map(|c| c["id"].clone())
        .collect();
    assert_eq!(ids, [json!(keep)]);
}

#[test]
fn moving_a_version_1_store_waits_for_a_process_on_the_old_code() {
    let h = Home::new();
    let row = |i: &str, t: &str| {
        json!({"id": i.repeat(16), "title": t, "created": 1, "updated": 1,
               "messages": [{"role": "user", "content": t}]})
    };
    let old = h.path().join("chats.json");
    std::fs::write(
        &old,
        json!({"groups": [], "chats": [row("a", "first")]}).to_string(),
    )
    .unwrap();
    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (o1, second) = (old.clone(), row("b", "second"));
    // the old code: chats.json.lock, then a read-modify-write of chats.json
    let writer = std::thread::spawn(move || {
        let mut lp = o1.clone().into_os_string();
        lp.push(".lock");
        let _l = file_lock(Path::new(&lp)).unwrap();
        held_tx.send(()).unwrap();
        release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let mut d: Value = serde_json::from_slice(&std::fs::read(&o1).unwrap()).unwrap();
        d["chats"].as_array_mut().unwrap().push(second);
        std::fs::write(&o1, d.to_string()).unwrap();
    });
    held_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let (done_tx, done_rx) = mpsc::channel();
    let home = h.path().to_path_buf();
    let mover = std::thread::spawn(move || {
        let r = Chats::new(home).store(None).summary();
        done_tx.send(()).unwrap();
        r
    });
    assert!(
        done_rx.recv_timeout(Duration::from_millis(500)).is_err(),
        "the move waits for the old writer"
    );
    release_tx.send(()).unwrap();
    writer.join().unwrap();
    mover.join().unwrap().unwrap();
    let mut titles: Vec<String> = h.store().summary().unwrap()["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["title"].as_str().unwrap().to_string())
        .collect();
    titles.sort();
    assert_eq!(titles, ["first", "second"]);
    assert!(!old.exists());
}

#[test]
fn a_dry_run_lists_sources_of_a_version_1_store_without_moving_it() {
    let h = Home::new();
    let s = h.store();
    std::fs::write(
        h.path().join("chats.json"),
        json!({"groups": [], "chats": [{"id": "a".repeat(16), "title": "t", "created": 1,
               "updated": 1, "source": "claude.ai:u1", "messages": []}]})
        .to_string(),
    )
    .unwrap();
    let want: BTreeSet<String> = ["claude.ai:u1".to_string()].into();
    assert_eq!(s.imported_sources(true).unwrap(), want);
    let names: Vec<String> = std::fs::read_dir(h.path())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["chats.json"]);
    assert_eq!(s.imported_sources(false).unwrap(), want);
    assert!(h.path().join("chats.json.v1").exists());
}

#[test]
fn a_chat_file_that_cannot_be_removed_does_not_undo_or_fail_a_delete() {
    let mut h = Home::new();
    let stuck = Arc::new(AtomicBool::new(false));
    h.chats.hooks.unlink_fails = Some(stuck.clone());
    let s = h.store();
    let a = new_chat(&s, "a");
    let b = new_chat(&s, "b");
    stuck.store(true, Ordering::SeqCst);
    let r = apply(&s, json!({"op": "delete", "id": a}));
    assert_eq!(r["chats"].as_array().unwrap().len(), 1);
    assert_eq!(r["chats"][0]["id"], json!(b));
    let parts: Vec<Value> = (0..3)
        .map(|i| json!({"source": format!("s#{i}"), "title": "t", "messages": [{"role": "user", "content": "x"}]}))
        .collect();
    s.import_chats(&Value::Array(parts), "Imported").unwrap();
    s.import_chats(
        &json!([{"source": "s#0", "title": "t", "messages": [{"role": "user", "content": "x"}]}]),
        "Imported",
    )
    .unwrap();
    assert_eq!(
        summary_ids(&s).len(),
        2,
        "the two stale parts left the index"
    );
    stuck.store(false, Ordering::SeqCst);
    assert_eq!(s.heal().unwrap().orphans, 3);
    assert_eq!(glob_gz(&s.dir()), 2);
}

#[test]
fn a_chat_with_a_lone_surrogate_saves_and_reads_back() {
    let h = Home::new();
    let s = h.store();
    let text = parse_json(br#""cut emoji \ud83d and caf\u00e9""#).unwrap();
    for n in [1, 4] {
        // a single write, then the threaded one
        let items: Vec<Value> = (0..n)
            .map(|i| {
                json!({"source": format!("{n}#{i}"), "title": "t",
                            "messages": [{"role": "user", "content": text}]})
            })
            .collect();
        s.import_chats(&Value::Array(items), "Imported").unwrap();
    }
    let ids = summary_ids(&s);
    assert_eq!(ids.len(), 5);
    for id in &ids {
        assert_eq!(msgs(&s, id)[0]["content"], text);
        let raw = crate::gzip::gunzip(
            &std::fs::read(s.dir().join(format!("{id}.json.gz"))).unwrap(),
            usize::MAX,
        )
        .unwrap();
        let raw = String::from_utf8(raw).unwrap();
        assert!(raw.contains(r#""cut emoji \ud83d and caf\u00e9""#), "{raw}");
    }
}

#[test]
fn heal_waits_for_a_writer_between_its_chat_files_and_the_index() {
    let mut h = Home::new();
    apply(&h.store(), json!({"op": "new", "title": "first"})); // the store exists
    let (written_tx, written_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let written_tx = Arc::new(Mutex::new(written_tx));
    h.chats.hooks.before_index_save = Some(Arc::new(move || {
        // the chat files are on disk, the index is not
        let _ = written_tx.lock().unwrap().send(());
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10));
    }));
    let chats = Arc::new(h.chats);
    let items: Vec<Value> = (0..5)
        .map(|i| json!({"source": format!("claude.ai:{i}"), "title": format!("c{i}"),
                        "updated": 1000.0 + f64::from(i), "messages": [{"role": "user", "content": "hi"}]}))
        .collect();
    let c1 = chats.clone();
    let writer = std::thread::spawn(move || {
        c1.store(None)
            .import_chats(&Value::Array(items), "Imported")
            .unwrap()
    });
    written_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let (healed_tx, healed_rx) = mpsc::channel();
    let c2 = chats.clone();
    let healer = std::thread::spawn(move || {
        let r = c2.store(None).heal().unwrap();
        healed_tx.send(r).unwrap();
    });
    assert!(
        healed_rx.recv_timeout(Duration::from_millis(500)).is_err(),
        "held off by the writer's lock"
    );
    release_tx.send(()).unwrap();
    writer.join().unwrap();
    healer.join().unwrap();
    assert_eq!(healed_rx.recv().unwrap(), Healed { tmp: 0, orphans: 0 });
    let s = chats.store(None);
    let ids = ids(&s.load().unwrap()["chats"]);
    assert_eq!(ids.len(), 6);
    assert!(ids
        .iter()
        .all(|i| s.dir().join(format!("{i}.json.gz")).exists()));
}

#[test]
fn heal_removes_temporary_files_and_orphans() {
    let h = Home::new();
    let s = h.store();
    new_chat(&s, "named");
    std::fs::write(s.dir().join(".index.json.123.abcd.tmp"), b"x").unwrap();
    std::fs::write(s.dir().join(format!("{}.json.gz", "f".repeat(16))), b"x").unwrap();
    std::fs::write(s.dir().join("notes.json.gz"), b"x").unwrap();
    assert_eq!(s.heal().unwrap(), Healed { tmp: 1, orphans: 1 });
    assert!(s.dir().join("notes.json.gz").exists());
    assert_eq!(
        Home::new().store().heal().unwrap(),
        Healed { tmp: 0, orphans: 0 }
    );
}

// -- test_claude_import.py, test_mcp_server.py (the store's part) ---------------------------------

#[test]
fn reimport_updates_instead_of_duplicating_and_keeps_user_moves() {
    let h = Home::new();
    let s = h.store();
    s.import_chats(
        &json!([{"source": "claude.ai:u1", "title": "One", "updated": 100.0, "messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}]),
        "Claude",
    )
    .unwrap();
    let id = summary_ids(&s)[0].clone();
    let g = apply(&s, json!({"op": "group_new", "name": "Mine"}))["group"].clone();
    apply(&s, json!({"op": "move", "id": id, "group": g["id"]}));
    let r = s
        .import_chats(
            &json!([{"source": "claude.ai:u1", "title": "One, renamed", "updated": 200.0, "messages": [
                {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "more"}]}]),
            "Claude",
        )
        .unwrap();
    assert_eq!((r.added, r.updated), (0, 1));
    let c = s.get(&id).unwrap();
    assert_eq!(c["title"], "One, renamed");
    assert_eq!(c["messages"].as_array().unwrap().len(), 3);
    assert_eq!(c["group"], g["id"]);
    assert_eq!(summary_ids(&s).len(), 1);
}

#[test]
fn reimport_keeps_a_chat_continued_here() {
    let h = Home::new();
    let s = h.store();
    let item = json!([{"source": "claude.ai:u1", "title": "One", "updated": 100.0, "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}]);
    s.import_chats(&item, "Claude").unwrap();
    let id = summary_ids(&s)[0].clone();
    let mut mine = msgs(&s, &id);
    mine.push(json!({"role": "user", "content": "more"}));
    mine.push(json!({"role": "assistant", "content": "a local reply"}));
    apply(&s, json!({"op": "save", "id": id, "messages": mine}));
    let r = s.import_chats(&item, "Claude").unwrap();
    assert_eq!((r.added, r.updated), (0, 0));
    assert_eq!(msgs(&s, &id), mine);
}

#[test]
fn long_conversations_split_into_parts_and_stale_parts_go() {
    let h = Home::new();
    let s = h.store();
    let parts: Vec<Value> = (1..=3)
        .map(|n| json!({"source": format!("claude.ai:big#{n}"), "title": format!("Big (part {n} of 3)"),
                        "updated": 100.0 + f64::from(n), "messages": [{"role": "user", "content": "q"}]}))
        .collect();
    let r = s.import_chats(&Value::Array(parts), "Claude").unwrap();
    assert_eq!(r.added, 3);
    let titles: Vec<Value> = s.summary().unwrap()["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["title"].clone())
        .collect();
    assert_eq!(
        titles,
        [
            json!("Big (part 3 of 3)"),
            json!("Big (part 2 of 3)"),
            json!("Big (part 1 of 3)")
        ]
    );
    let r = s
        .import_chats(
            &json!([{"source": "claude.ai:big", "title": "Big", "updated": 200.0,
                     "messages": [{"role": "user", "content": "q"}]}]),
            "Claude",
        )
        .unwrap();
    assert_eq!(r.removed, 3);
    assert_eq!(s.summary().unwrap()["chats"][0]["title"], "Big");
    assert_eq!(summary_ids(&s).len(), 1);
    assert_eq!(glob_gz(&s.dir()), 1);
}

#[test]
fn store_cap_imports_newest_and_counts_the_rest() {
    let mut h = Home::new();
    h.chats.max_chats = 3;
    let s = h.store();
    new_chat(&s, "my own");
    let items: Vec<Value> = (1..=4)
        .map(|i| json!({"source": format!("claude.ai:u{i}"), "title": format!("c{i}"),
                        "updated": 1000.0 + f64::from(i), "messages": [{"role": "user", "content": "x"}]}))
        .collect();
    let r = s.import_chats(&Value::Array(items), "Claude").unwrap();
    assert_eq!((r.added, r.full), (2, 2));
    assert_eq!(r.group.as_deref(), Some("Claude"));
    let titles: HashSet<String> = s.summary().unwrap()["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["title"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(titles, ["my own", "c4", "c3"].map(String::from).into());
    let e = s.apply(&json!({"op": "new"})).unwrap_err();
    assert_eq!(
        (e.status, e.message.as_str()),
        (409, "there are 3 saved chats; delete some first")
    );
}

#[test]
fn save_chat_store_full() {
    let mut h = Home::new();
    h.chats.max_chats = 1;
    let s = h.store();
    let one = |src: &str| json!([{"source": src, "title": src, "messages": [{"role": "user", "content": src}]}]);
    assert_eq!(
        s.import_chats(&one("claude-mcp:a"), "Saved from Claude")
            .unwrap()
            .added,
        1
    );
    assert_eq!(
        s.import_chats(&one("claude-mcp:b"), "Saved from Claude")
            .unwrap()
            .full,
        1
    );
    assert_eq!(summary_ids(&s).len(), 1);
}

#[test]
fn import_chats_validates() {
    let h = Home::new();
    let s = h.store();
    assert!(s
        .import_chats(&json!([{"title": "no source", "messages": []}]), "Claude")
        .is_err());
    assert!(s
        .import_chats(
            &json!([{"source": "a", "messages": [{"role": "system", "content": "x"}]}]),
            "Claude"
        )
        .is_err());
    assert!(s.import_chats(&json!({"a": 1}), "Claude").is_err());
    assert!(s
        .import_chats(
            &json!([{"source": "x".repeat(201), "messages": []}]),
            "Claude"
        )
        .is_err());
    assert!(!h.path().join("chats.json").exists());
    assert!(!s.index_path().exists(), "nothing was written");
}

#[test]
fn imported_chats_take_ids_from_their_source_and_keep_their_times() {
    let h = Home::new();
    let s = h.store();
    s.import_chats(
        &json!([{"source": "claude.ai:one", "title": "t", "created": 5.0, "updated": 7.25, "messages": []},
                {"source": "claude.ai:two", "title": "t", "created": 9.0, "updated": 8.0, "messages": []}]),
        "Claude",
    )
    .unwrap();
    // sha256("brahma-import:claude.ai:one")[:16], as Python's _import_id
    let want = hex::encode(Sha256::digest(b"brahma-import:claude.ai:one"))[..16].to_string();
    let c = s.get(&want).unwrap();
    assert_eq!(
        (c["created"].clone(), c["updated"].clone()),
        (json!(5.0), json!(7.25))
    );
    assert_eq!(c["source"], "claude.ai:one");
    let other = source_id(&s, "claude.ai:two");
    assert_eq!(
        s.get(&other).unwrap()["created"],
        json!(8.0),
        "created after updated is updated"
    );
}

// -- the HTTP routes (dashboard.py _chat_ui_route) ------------------------------------------------

async fn call(
    app: &axum::Router,
    req: http::Request<axum::body::Body>,
) -> (u16, http::HeaderMap, Value) {
    use tower::ServiceExt as _;
    let r = app.clone().oneshot(req).await.unwrap();
    let status = r.status().as_u16();
    let headers = r.headers().clone();
    let b = axum::body::to_bytes(r.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, headers, parse_json(&b).unwrap_or(Value::Null))
}

fn get_req(path: &str) -> http::Request<axum::body::Body> {
    http::Request::get(path)
        .body(axum::body::Body::empty())
        .unwrap()
}

fn post_req(path: &str, ctype: &str, body: &str) -> http::Request<axum::body::Body> {
    http::Request::post(path)
        .header("content-type", ctype)
        .header("content-length", body.len().to_string())
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn dashboard_routes_for_chats() {
    let h = Home::new();
    let home = h.path().to_path_buf();
    let app = router(Arc::new(Chats::new(&home)));
    let (st, headers, v) = call(
        &app,
        post_req(
            "/api/chats",
            "application/json",
            r#"{"op": "new", "title": "Hello"}"#,
        ),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(headers["content-type"], "application/json");
    assert_eq!(headers["cache-control"], "no-store");
    let id = v["chat"]["id"].as_str().unwrap().to_string();
    assert_eq!(v["file"], json!(home.join("chats").to_string_lossy()));
    let (st, _, v) = call(&app, get_req(&format!("/api/chats/{id}"))).await;
    assert_eq!(
        (st, v["title"].clone(), v["messages"].clone()),
        (200, json!("Hello"), json!([]))
    );
    let (st, _, v) = call(&app, get_req("/api/chats")).await;
    assert_eq!((st, v["chats"][0]["id"].clone()), (200, json!(id)));
    let (st, _, v) = call(&app, get_req("/api/chats/0000000000000000")).await;
    assert_eq!((st, v), (404, json!({"error": "unknown id"})));
    let (st, _, v) = call(&app, get_req("/api/chats/../etc")).await;
    assert_eq!((st, v), (400, json!({"error": "unknown id"})));
    let (st, _, _) = call(&app, get_req("/api/chats/")).await;
    assert_eq!(st, 400);
    // a form post from another page
    let (st, _, v) = call(
        &app,
        post_req("/api/chats", "text/plain", r#"{"op": "new"}"#),
    )
    .await;
    assert_eq!((st, v), (415, json!({"error": "send application/json"})));
    let (st, _, v) = call(
        &app,
        post_req("/api/chats", "application/json", "{not json"),
    )
    .await;
    assert_eq!((st, v), (400, json!({"error": "the body is not JSON"})));
    let (st, _, v) = call(&app, post_req("/api/chats", "application/json", "")).await;
    assert_eq!((st, v), (400, json!({"error": r#"send {"op": ...}"#})));
    let (st, _, v) = call(
        &app,
        post_req(&format!("/api/chats/{id}"), "application/json", "{}"),
    )
    .await;
    assert_eq!((st, v), (404, json!({"error": "not found"})));
    let big = http::Request::post("/api/chats")
        .header("content-type", "application/json")
        .header("content-length", (MAX_BODY + 1).to_string())
        .body(axum::body::Body::empty())
        .unwrap();
    let (st, headers, v) = call(&app, big).await;
    assert_eq!((st, v), (413, json!({"error": "request too large"})));
    assert_eq!(headers["connection"], "close");
    let huge = format!(
        r#"{{"op": "save", "id": "{id}", "messages": [{{"role": "user", "content": "{}"}}]}}"#,
        "x".repeat(MAX_CHAT_BYTES)
    );
    let (st, _, v) = call(&app, post_req("/api/chats", "application/json", &huge)).await;
    assert_eq!(st, 413);
    assert_eq!(
        v["error"],
        "this chat is over 2 MB and is not saved; start a new one"
    );
    // a lone surrogate in the body is kept, and written back as Python writes it
    let body = format!(
        r#"{{"op": "save", "id": "{id}", "messages": [{{"role": "user", "content": "x\ud83d"}}]}}"#
    );
    let (st, _, _) = call(&app, post_req("/api/chats", "application/json", &body)).await;
    assert_eq!(st, 200);
    let r = get_text(&app, &format!("/api/chats/{id}")).await;
    assert!(r.contains(r#""content": "x\ud83d""#), "{r}");
}

async fn get_text(app: &axum::Router, path: &str) -> String {
    use tower::ServiceExt as _;
    let r = app.clone().oneshot(get_req(path)).await.unwrap();
    let b = axum::body::to_bytes(r.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(b.to_vec()).unwrap()
}

#[tokio::test]
async fn each_signed_in_account_gets_its_own_chats_over_http() {
    let h = Home::new();
    let app = router(Arc::new(Chats::new(h.path())));
    let signed_in = |id: &str, mut req: http::Request<axum::body::Body>| {
        req.extensions_mut()
            .insert(SignedIn(crate::auth::store::User {
                id: id.into(),
                ..Default::default()
            }));
        req
    };
    let a = "a".repeat(16);
    let (st, _, v) = call(
        &app,
        signed_in(
            &a,
            post_req(
                "/api/chats",
                "application/json",
                r#"{"op":"new","title":"mine"}"#,
            ),
        ),
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        v["file"].is_null(),
        "an account signed in from elsewhere is not shown the path"
    );
    let id = v["chat"]["id"].as_str().unwrap().to_string();
    let (_, _, v) = call(&app, signed_in(&"b".repeat(16), get_req("/api/chats"))).await;
    assert_eq!(v["chats"], json!([]));
    let (st, _, _) = call(
        &app,
        signed_in(&"b".repeat(16), get_req(&format!("/api/chats/{id}"))),
    )
    .await;
    assert_eq!(st, 404);
    // the machine owner (the `local` user) has the machine's own store
    let (_, _, v) = call(&app, signed_in("local", get_req("/api/chats"))).await;
    assert_eq!(v["chats"], json!([]));
    let (st, _, v) = call(&app, signed_in(&a, get_req(&format!("/api/chats/{id}")))).await;
    assert_eq!((st, v["title"].clone()), (200, json!("mine")));
    assert!(h
        .path()
        .join("users")
        .join(&a)
        .join("chats")
        .join(format!("{id}.json.gz"))
        .exists());
    // a hook in place of the extension
    let hooked = router(Arc::new(Chats::new(h.path()).with_account(Arc::new(
        |p: &http::request::Parts| {
            p.headers
                .get("x-test-account")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        },
    ))));
    let mut req = get_req("/api/chats");
    req.headers_mut()
        .insert("x-test-account", a.parse().unwrap());
    let (_, _, v) = call(&hooked, req).await;
    assert_eq!(v["chats"][0]["id"], json!(id));
}

// -- JSON as Python writes it --------------------------------------------------------------------

#[test]
fn floats_are_written_as_python_repr_writes_them() {
    for (f, want) in [
        (1000.0, "1000.0"),
        (1700000100.5, "1700000100.5"),
        (1734567890.123, "1734567890.123"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (1e16, "1e+16"),
        (123456789012345678.0, "1.2345678901234568e+17"),
        (9e9, "9000000000.0"),
        (-2.5, "-2.5"),
        (0.0, "0.0"),
    ] {
        assert_eq!(py_float(f), want, "{f}");
    }
    assert_eq!(
        to_json(&json!({"a": [1, true, null], "b": "\u{7f}\u{1}\""}), false),
        r#"{"a":[1,true,null],"b":"\u007f\u0001\""}"#.replace("\\u007f", "\u{7f}")
    );
}

#[test]
fn lone_surrogates_round_trip_and_pairs_stay_pairs() {
    for text in [
        r#""\ud83d""#,
        r#""\udc00x""#,
        r#""a\ud83d\ude00b""#,
        r#""\ud83d\ud83d""#,
        r#""\\ud83d""#,
        r#""\u00e9\udbff""#,
    ] {
        let v = parse_json(text.as_bytes()).unwrap();
        assert_eq!(to_json(&v, false), text, "{text}");
    }
    assert_eq!(
        parse_json(br#""\ud83d\ude00""#).unwrap(),
        json!("\u{1f600}")
    );
}

// -- stores written by the Python code (testdata/chats/make_fixtures.py) ---------------------------

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if src.is_dir() {
            copy_tree(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

fn fixture(name: &str) -> Home {
    let h = Home::new();
    let src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/testdata/chats")
        .join(name);
    copy_tree(&src, h.path());
    h
}

#[test]
fn a_store_written_by_python_reads_and_writes_here() {
    let h = fixture("v2");
    let s = h.store();
    let r = s.summary().unwrap();
    let titles: Vec<Value> = r["chats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["title"].clone())
        .collect();
    assert_eq!(titles, [json!("First chat"), json!("Second (part 1)")]);
    assert_eq!(r["chats"][0]["n"], 4);
    assert_eq!(r["chats"][0]["updated"], json!(1700000100.5));
    let science = r["groups"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["name"] == "Science")
        .unwrap();
    assert_eq!(science["icon"], "\u{1f9ea}");
    assert_eq!(r["chats"][1]["group"], science["id"]);
    let id = r["chats"][0]["id"].as_str().unwrap().to_string();
    let c = s.get(&id).unwrap();
    assert_eq!(c["source"], "claude.ai:one");
    assert_eq!(c["created"], json!(1700000000.25));
    let m = c["messages"].as_array().unwrap();
    let lone =
        parse_json(br#""Caf\u00e9 \u6f22\u5b57 \ud83d\ude00 and a cut emoji \ud83d""#).unwrap();
    assert_eq!(m[0]["content"], lone);
    assert_eq!(m[0]["display"], "Caf\u{e9}?");
    assert_eq!(m[1]["content"], "Yes.\n\t\"quoted\" \\ back");
    assert_eq!(
        (m[1]["privacy"].clone(), m[1]["reaction"].clone()),
        (json!("mesh"), json!("love"))
    );
    assert_eq!(
        m[1]["notes"],
        json!([{"kind": "model", "title": "Model", "text": "granite"}])
    );
    assert_eq!(m[2]["reply_to"], json!({"index": 1, "excerpt": "Yes."}));
    assert_eq!(m[3]["content"], "lorem ipsum ".repeat(400));
    // the account's own store
    let mine = h.chats.store(Some(&"a".repeat(16))).summary().unwrap();
    assert_eq!(mine["chats"][0]["title"], "Mine");
    // a change here: the same chat saved again, a reaction alone keeps its time
    let mut again = m.clone();
    again[3]["reaction"] = json!("thanks");
    apply(&s, json!({"op": "save", "id": id, "messages": again}));
    let c = s.get(&id).unwrap();
    assert_eq!(c["updated"], json!(1700000100.5));
    assert_eq!(c["messages"][3]["reaction"], "thanks");
    assert_eq!(c["messages"][0]["content"], lone);
    // a re-import of the Python chat updates the same chat
    let r = s
        .import_chats(
            &json!([{"source": "claude.ai:one", "title": "First chat", "updated": 1800000000.0,
                     "messages": [{"role": "user", "content": "new"}]}]),
            "From Claude",
        )
        .unwrap();
    assert_eq!(
        (r.added, r.updated, r.group.as_deref()),
        (0, 1, Some("From Claude"))
    );
    assert_eq!(s.heal().unwrap(), Healed { tmp: 0, orphans: 0 });
}

#[test]
fn a_version_1_store_written_by_python_is_moved() {
    let h = fixture("v1");
    let s = h.store();
    let r = s.summary().unwrap();
    assert_eq!(
        r["groups"],
        json!([{"id": "1".repeat(16), "name": "Old group", "collapsed": true}])
    );
    assert_eq!(r["chats"].as_array().unwrap().len(), 1);
    let c = s.get(&"2".repeat(16)).unwrap();
    assert_eq!(
        c["messages"][0]["content"],
        parse_json(br#""na\u00efve \ud800""#).unwrap()
    );
    assert_eq!(c["messages"][1]["reaction"], "like");
    assert_eq!(
        (c["source"].clone(), c["updated"].clone()),
        (json!("claude.ai:old"), json!(1600000001.5))
    );
    assert!(h.path().join("chats.json.v1").exists() && !h.path().join("chats.json").exists());
}

/// Writes a store for brahma/chats.py to read (the cross-check in the port's notes):
/// `CHATS_PY_CHECK_DIR=/some/empty/dir cargo test -p brahma-dataplane write_a_store_for_python -- --ignored`
#[test]
#[ignore]
fn write_a_store_for_python() {
    let dir = std::env::var("CHATS_PY_CHECK_DIR").expect("CHATS_PY_CHECK_DIR");
    let chats = Chats::new(&dir);
    let s = chats.store(None);
    let lone = parse_json(br#""caf\u00e9 \u6f22 \ud83d\ude00 cut \ud83d""#).unwrap();
    let g = apply(
        &s,
        json!({"op": "group_new", "name": "Rust", "icon": "\u{1f980}"}),
    )["group"]["id"]
        .clone();
    let r = apply(&s, json!({"op": "new", "title": "From Rust", "group": g}));
    let id = r["chat"]["id"].clone();
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [
            {"role": "user", "content": lone, "reaction": "ship"},
            {"role": "assistant", "content": "lorem ipsum dolor ".repeat(3000), "privacy": "mesh",
             "notes": [{"kind": "speed", "title": "Speed", "text": "fast"}]},
            {"role": "user", "content": "and?", "reply_to": {"index": 1, "excerpt": "lorem"}}]}),
    );
    let items: Vec<Value> = (0..5)
        .map(|i| {
            json!({"source": format!("rust:{i}"), "title": format!("Imported {i}"),
                        "created": 1700000000.0, "updated": 1700000000.5 + f64::from(i),
                        "messages": [{"role": "user", "content": format!("message {i}")}]})
        })
        .collect();
    s.import_chats(&Value::Array(items), "From Rust").unwrap();
    let a = chats.store(Some("cccccccccccccccc"));
    apply(&a, json!({"op": "new", "title": "Account chat"}));
}

// -- versions: an edited message, or a reply asked for again ------------------------------------

fn said(role: &str, content: &str) -> Value {
    json!({"role": role, "content": content})
}

#[test]
fn an_edited_message_keeps_the_version_before_it() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    let mut edited = said("user", "Do big cats purr?");
    edited["versions"] = json!({"at": 1, "tails": [[
        {"role": "user", "content": "Do cats purr?", "junk": 1},
        {"role": "assistant", "content": "Yes.", "reaction": "love",
         "reply_to": {"index": 0, "excerpt": "Do cats purr?"}}]]});
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": [edited, said("assistant", "Some do.")]}),
    );
    let got = msgs(&s, &id);
    assert_eq!(got.len(), 2, "the messages are the version on show");
    let v = &got[0]["versions"];
    assert_eq!(v["at"], 1);
    assert_eq!(
        v["tails"],
        json!([[
            {"role": "user", "content": "Do cats purr?"},
            {"role": "assistant", "content": "Yes.", "reaction": "love",
             "reply_to": {"index": 0, "excerpt": "Do cats purr?"}}]]),
        "the other one has its reply and its reaction, and no field the store doesn't know"
    );
}

#[test]
fn a_reply_to_in_a_version_counts_from_the_start_of_the_chat() {
    let mut again = said("assistant", "Another answer.");
    again["versions"] = json!({"at": 1, "tails": [[
        {"role": "assistant", "content": "An answer.", "reply_to": {"index": 0, "excerpt": "q"}}]]});
    let out = cleaned(json!([said("user", "q"), again]));
    assert_eq!(out[1]["versions"]["tails"][0][0]["reply_to"]["index"], 0);
}

#[test]
fn malformed_versions_refuse_the_save() {
    let with = |v: Value| {
        let mut m = said("user", "q");
        m["versions"] = v;
        messages(Some(&json!([m])))
    };
    let old = json!([[said("user", "old")]]);
    assert!(with(json!({"at": 0, "tails": old})).is_ok());
    assert!(with(json!({"at": 1, "tails": old})).is_ok());
    assert!(with(Value::Null).is_ok(), "none");
    let mut twice = said("user", "old");
    twice["versions"] = json!({"at": 0, "tails": old});
    for v in [
        json!(3),
        json!({"at": 0}),
        json!({"tails": old}),
        json!({"at": 0, "tails": []}),
        json!({"at": 2, "tails": old}),
        json!({"at": -1, "tails": old}),
        json!({"at": 0, "tails": [[]]}),
        json!({"at": 0, "tails": [[{"role": "system", "content": "x"}]]}),
        json!({"at": 0, "tails": [[twice]]}),
    ] {
        assert!(with(v.clone()).is_err(), "{v}");
    }
}

/// `depth` versions inside each other: each one's reply was asked for again.
fn nested(depth: usize) -> Value {
    let mut tail = json!([said("user", "q"), said("assistant", "a")]);
    for _ in 0..depth {
        let mut head = said("user", "q");
        head["versions"] = json!({"at": 1, "tails": [tail]});
        tail = json!([said("user", "before"), head]);
    }
    tail
}

#[test]
fn versions_nest_only_as_deep_as_a_chat_file_can_be_read() {
    let h = Home::new();
    let s = h.store();
    let id = new_chat(&s, "x");
    apply(
        &s,
        json!({"op": "save", "id": id, "messages": nested(MAX_VERSION_DEPTH)}),
    );
    assert_eq!(
        Value::Array(msgs(&s, &id)),
        nested(MAX_VERSION_DEPTH),
        "the deepest one that is saved can be read again"
    );
    assert!(messages(Some(&nested(MAX_VERSION_DEPTH + 1))).is_err());
}

#[test]
fn versions_count_toward_the_size_of_a_chat() {
    let mut m = said("user", "q");
    m["versions"] = json!({"at": 1, "tails": [[said("user", &"x".repeat(MAX_CHAT_BYTES))]]});
    assert_eq!(messages(Some(&json!([m]))).unwrap_err().status, 413);
}

#[test]
fn an_import_keeps_versions_pictures_and_runs() {
    let mut old = said("user", "q");
    old["pictures"] = json!(["cat.png"]);
    old["versions"] = json!({"at": 1, "tails": [[said("user", "before")]]});
    let mut reply = said("assistant", "a");
    reply["run"] = json!("r1");
    let out = keep_reactions(
        Some(&[old.clone(), reply.clone()]),
        vec![said("user", "q"), said("assistant", "a")],
    );
    assert_eq!(out, [old, reply]);
}

#[test]
fn a_message_says_which_pictures_and_which_run_it_had() {
    let out = cleaned(json!([
        {"role": "user", "content": "q", "pictures": ["cat.png", 3], "run": "r1"},
        {"role": "assistant", "content": "a", "pictures": ["cat.png"], "run": "r1"},
        {"role": "user", "content": "q", "pictures": "cat.png"},
        {"role": "assistant", "content": "a", "run": "x".repeat(65)}]));
    assert_eq!(
        out[0],
        json!({"role": "user", "content": "q", "pictures": ["cat.png"]})
    );
    assert_eq!(
        out[1],
        json!({"role": "assistant", "content": "a", "run": "r1"})
    );
    assert_eq!(out[2], said("user", "q"));
    assert_eq!(out[3], said("assistant", "a"));
}
