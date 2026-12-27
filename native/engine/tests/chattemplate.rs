// SPDX-License-Identifier: AGPL-3.0-only
//! Chat templates rendered by brahma_engine, byte for byte against the Python reference
//! (tests/chattemplate/gen.py: transformers' jinja2 environment and apply_chat_template) over a
//! battery of conversations.
//!
//! The committed fixture (templates/ + expected/, from llama.cpp's models/templates) always
//! runs. BRAHMA_TEMPLATE_DIRS (paths joined like PATH) adds model folders, .jinja files or
//! folders of either: gen.py renders them with the Python in BRAHMA_PYTHON (default python3,
//! which needs jinja2 >= 3.1.6) and each must match.

use std::path::{Path, PathBuf};

use brahma_engine::chattemplate::{Apply, ChatTemplate};
use brahma_engine::jinja::{Clock, Map, Value};

const NOW: Clock = Clock {
    year: 2026,
    month: 3,
    day: 5,
    hour: 14,
    minute: 7,
    second: 9,
};

fn here() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("chattemplate")
}

struct Case {
    name: String,
    messages: Value,
    apply: Apply,
}

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.as_map().and_then(|m| m.get(key)).unwrap_or(&Value::None)
}

fn opt(v: &Value) -> Option<Value> {
    match v {
        Value::None => None,
        v => Some(v.clone()),
    }
}

fn cases(doc: &Value) -> Vec<Case> {
    get(doc, "cases")
        .as_list()
        .expect("cases")
        .iter()
        .map(|c| Case {
            name: get(c, "name").as_str().unwrap_or("").to_string(),
            messages: get(c, "messages").clone(),
            apply: Apply {
                tools: opt(get(c, "tools")),
                documents: opt(get(c, "documents")),
                add_generation_prompt: get(c, "add_generation_prompt").truthy(),
                continue_final_message: get(c, "continue_final_message").truthy(),
                vars: get(c, "vars").as_map().cloned().unwrap_or_default(),
                now: NOW,
            },
        })
        .collect()
}

fn excerpt(s: &str, at: usize) -> String {
    let start = s[..at.min(s.len())]
        .char_indices()
        .rev()
        .nth(60)
        .map_or(0, |(i, _)| i);
    let end = s[at.min(s.len())..]
        .char_indices()
        .nth(60)
        .map_or(s.len(), |(i, _)| at + i);
    format!("{:?}", &s[start..end])
}

/// Mismatches of one template over the cases, as messages.
fn check(
    name: &str,
    template: Result<ChatTemplate, brahma_engine::Error>,
    cases: &[Case],
    outs: &[Value],
) -> Vec<String> {
    let mut fails = Vec::new();
    for (case, want) in cases.iter().zip(outs) {
        let got = match &template {
            Ok(t) => t.apply(&case.messages, &case.apply),
            Err(e) => Err(e.clone()),
        };
        let label = format!("{} / {}", name, case.name);
        match (want.as_map().and_then(|m| m.get("ok")), got) {
            (Some(Value::Str(w)), Ok(g)) => {
                if **w != g {
                    let at = w
                        .bytes()
                        .zip(g.bytes())
                        .position(|(a, b)| a != b)
                        .unwrap_or(w.len().min(g.len()));
                    fails.push(format!(
                        "{}: output differs at byte {}\n  python: {}\n  rust:   {}",
                        label,
                        at,
                        excerpt(w, at),
                        excerpt(&g, at)
                    ));
                }
            }
            (Some(_), Err(e)) => {
                fails.push(format!("{}: python rendered, rust failed: {}", label, e))
            }
            (Some(w), Ok(_)) => fails.push(format!("{}: bad expected output {:?}", label, w)),
            (None, Ok(g)) => fails.push(format!(
                "{}: python failed ({}: {}), rust rendered {}",
                label,
                get(want, "kind").as_str().unwrap_or(""),
                get(want, "err").as_str().unwrap_or(""),
                excerpt(&g, 0)
            )),
            (None, Err(e)) => {
                // raise_exception's message and apply_chat_template's own errors must match
                let kind = get(want, "kind").as_str().unwrap_or("");
                let msg = get(want, "err").as_str().unwrap_or("");
                let ours = kind == "TemplateError"
                    || (kind == "ValueError"
                        && (msg.starts_with("the final message")
                            || msg.starts_with("the chat template")));
                if ours && e.0 != msg {
                    fails.push(format!(
                        "{}: error differs\n  python: {:?}\n  rust:   {:?}",
                        label, msg, e.0
                    ));
                }
            }
        }
    }
    fails
}

fn tokens(v: &Value) -> Map {
    v.as_map().cloned().unwrap_or_default()
}

fn report(what: &str, total: usize, fails: &[(String, Vec<String>)]) {
    let bad: usize = fails.iter().filter(|f| !f.1.is_empty()).count();
    eprintln!(
        "{}: {} of {} templates identical to Python",
        what,
        total - bad,
        total
    );
    let mut shown = 0;
    for (name, f) in fails {
        if f.is_empty() {
            continue;
        }
        eprintln!("FAIL {} ({} of the cases)", name, f.len());
        for line in f.iter().take(3) {
            eprintln!("  {}", line);
            shown += 1;
        }
        if shown > 60 {
            break;
        }
    }
    assert_eq!(bad, 0, "{}: {} templates differ from Python", what, bad);
}

#[test]
fn fixture_templates_match_python() {
    let dir = here();
    let read = |p: std::path::PathBuf| {
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        Value::parse_json(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    };
    let cases = cases(&read(dir.join("expected").join("cases.json")));
    let mut names: Vec<String> = std::fs::read_dir(dir.join("templates"))
        .expect("templates")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert!(names.len() >= 40);
    let mut fails = Vec::new();
    for name in &names {
        let source = std::fs::read_to_string(dir.join("templates").join(name)).expect("template");
        let want = read(dir.join("expected").join(format!("{name}.json")));
        let t = ChatTemplate::new(&source, tokens(get(&want, "tokens")));
        let outs = get(&want, "out").as_list().expect("out");
        assert_eq!(outs.len(), cases.len());
        fails.push((name.clone(), check(name, t, &cases, outs)));
    }
    report("fixture", names.len(), &fails);
}

#[test]
fn extra_templates_match_python() {
    let Some(dirs) = std::env::var_os("BRAHMA_TEMPLATE_DIRS") else {
        return;
    };
    let python = std::env::var("BRAHMA_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = std::process::Command::new(&python)
        .arg(here().join("gen.py"))
        .args(std::env::split_paths(&dirs))
        .output()
        .expect("run gen.py");
    assert!(
        out.status.success(),
        "gen.py failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc =
        Value::parse_json(&String::from_utf8_lossy(&out.stdout)).expect("gen.py output parses");
    let cases = cases(&doc);
    let results = get(&doc, "results").as_list().expect("results");
    let mut fails = Vec::new();
    for r in results {
        let name = get(r, "name").as_str().expect("name");
        let path = PathBuf::from(get(r, "path").as_str().expect("path"));
        let t = if path.is_dir() {
            match ChatTemplate::from_dir(&path) {
                Ok(Some(t)) => Ok(t),
                Ok(None) => {
                    fails.push((
                        name.to_string(),
                        vec![format!("{}: from_dir found no template", name)],
                    ));
                    continue;
                }
                Err(e) => Err(e),
            }
        } else {
            let source = std::fs::read_to_string(&path).expect("template");
            ChatTemplate::new(&source, tokens(get(r, "tokens")))
        };
        let outs = get(r, "out").as_list().expect("out");
        fails.push((name.to_string(), check(name, t, &cases, outs)));
    }
    report("BRAHMA_TEMPLATE_DIRS", results.len(), &fails);
}

#[test]
fn snippets_match_python() {
    use brahma_engine::jinja::Template;
    let text = std::fs::read_to_string(here().join("snippets.json")).expect("snippets.json");
    let doc = Value::parse_json(&text).expect("snippets.json parses");
    let vars = get(&doc, "vars").as_map().cloned().expect("vars");
    let snippets = get(&doc, "snippets").as_list().expect("snippets");
    let mut fails = Vec::new();
    for (i, sn) in snippets.iter().enumerate() {
        let src = get(sn, "source").as_str().expect("source");
        let got = Template::new(src).and_then(|t| t.render(&vars, NOW));
        let label = format!(
            "snippet {} {:?}",
            i,
            src.chars().take(70).collect::<String>()
        );
        match (get(sn, "ok"), got) {
            (Value::Str(w), Ok(g)) if **w == g => {}
            (Value::Str(w), Ok(g)) => {
                fails.push(format!("{}\n  python: {:?}\n  rust:   {:?}", label, w, g))
            }
            (Value::Str(w), Err(e)) => fails.push(format!(
                "{}\n  python: {:?}\n  rust failed: {}",
                label, w, e
            )),
            (_, Ok(g)) => fails.push(format!(
                "{}\n  python failed: {}: {}\n  rust: {:?}",
                label,
                get(sn, "kind").as_str().unwrap_or(""),
                get(sn, "err").as_str().unwrap_or(""),
                g
            )),
            (_, Err(e)) => {
                let msg = get(sn, "err").as_str().unwrap_or("");
                if get(sn, "kind").as_str() == Some("TemplateError") && e.0 != msg {
                    fails.push(format!(
                        "{}\n  python error: {:?}\n  rust error:   {:?}",
                        label, msg, e.0
                    ));
                }
            }
        }
    }
    for f in &fails {
        eprintln!("{}", f);
    }
    eprintln!(
        "snippets: {} of {} identical to Python",
        snippets.len() - fails.len(),
        snippets.len()
    );
    assert!(fails.is_empty());
}
