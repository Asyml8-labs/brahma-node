// SPDX-License-Identifier: AGPL-3.0-only
//! Hermes and OpenCode from Brahma's chat (docs/agents-outside.md): a scripted agent over real
//! stdio, and, where BRAHMA_TEST_AGENTS names the folders that hold them (as a PATH does),
//! OpenCode and Hermes themselves against a scripted model.
//!
//! The scripted agent is a Python script with a #! line, so these run on Linux and macOS.
#![cfg(unix)]

#[path = "common/agentmodel.rs"]
mod agentmodel;

use agentmodel::Model;
use brahma_dataplane::agents::hands::Hands;
use brahma_dataplane::agents::outside::{agents_at, put_back, run_at, Job, Outcome, Place};
use brahma_dataplane::agents::{Choice, Halt, Owner, Question, Served, Stop};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const AGENT: &str = include_str!("fixtures/agent.py");
/// A command that leaves a process behind which no longer hangs off the agent.
const ORPHAN: &str =
    "import subprocess, sys, time; time.sleep(1.6); subprocess.Popen([sys.executable, '-c', \
    'import time; time.sleep(' + sys.argv[1] + ')'], start_new_session=True); time.sleep(0.1)";

type Say = Box<dyn Fn(&str) -> Result<Choice, Halt> + Send + Sync>;

/// (kind, title, target, detail, scope)
type Asked = (String, String, String, String, Option<PathBuf>);

/// The owner: what it saw, what it was asked, and what it says to a kind of question.
struct Me {
    events: Mutex<Vec<Value>>,
    asked: Mutex<Vec<Asked>>,
    say: Say,
}

impl Owner for Me {
    fn emit(&self, event: Value) {
        self.events.lock().unwrap().push(event);
    }

    fn ask(&self, q: Question) -> Result<Choice, Halt> {
        self.asked.lock().unwrap().push((
            q.kind.into(),
            q.title.into(),
            q.target.unwrap_or_default().into(),
            q.detail.into(),
            q.scope.map(PathBuf::from),
        ));
        (self.say)(q.kind)
    }

    fn taken_back(&self) {}
}

fn say(c: Choice) -> Say {
    Box::new(move |_| Ok(c))
}

/// A project, a Brahma home, and only the scripted agent to find, under the name opencode.
struct Spot {
    _dir: tempfile::TempDir,
    top: PathBuf,
    root: PathBuf,
    place: Place,
}

fn program(path: &Path, source: &str) {
    // a new version of it is a new file: each one is asked once
    let _ = fs::remove_file(path);
    fs::write(path, source).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    settled(path);
}

/// A process that another test starts just now may still hold the new file open for writing, and
/// then it can't run.
fn settled(path: &Path) {
    until("it can be started", || {
        let r = std::process::Command::new(path).arg("--version").output();
        r.map_or_else(
            |e| e.raw_os_error() != Some(26), // ETXTBSY
            |_| true,
        )
    });
}

fn python(source: &str) -> String {
    format!("#!/usr/bin/env python3\n{source}")
}

fn spot(sandbox: bool) -> Spot {
    let dir = tempfile::tempdir().unwrap();
    let top = dir.path().canonicalize().unwrap();
    for d in ["home", "bin", "project"] {
        fs::create_dir(top.join(d)).unwrap();
    }
    let root = top.join("project");
    program(&top.join("bin/opencode"), &python(AGENT));
    fs::write(root.join("notes.txt"), "old\n").unwrap();
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![top.join("bin")];
    // python3 may be in a folder of its own; an installed agent isn't to be found
    dirs.extend(
        std::env::split_paths(&path)
            .filter(|d| !["opencode", "hermes"].iter().any(|a| d.join(a).exists())),
    );
    Spot {
        _dir: dir,
        top,
        root,
        place: Place {
            dirs,
            sandbox,
            program: env!("CARGO_BIN_EXE_brahma-expertd").into(),
        },
    }
}

/// Each run with the machine's sandbox, where it has one, and without any.
fn both(f: impl Fn(&Spot)) {
    for sandbox in [true, false] {
        println!("sandbox: {sandbox}");
        f(&spot(sandbox));
    }
}

/// This machine has bubblewrap or sandbox-exec, and it works.
fn has_sandbox() -> bool {
    let cmd = match cfg!(target_os = "linux") {
        true => vec!["bwrap", "--ro-bind", "/", "/", "--unshare-net", "true"],
        false => vec!["sandbox-exec", "-p", "(version 1)(allow default)", "true"],
    };
    let r = std::process::Command::new(cmd[0]).args(&cmd[1..]).status();
    r.is_ok_and(|s| s.success())
}

struct Run {
    out: Outcome,
    me: Arc<Me>,
    seconds: f64,
}

struct Ask<'a> {
    agent: &'a str,
    prompt: String,
    history: Vec<Value>,
    say: Say,
    stop: Stop,
    /// Computer use, with the stand-in for brahma-hands
    apps: bool,
}

fn steps(steps: Value) -> Ask<'static> {
    Ask {
        agent: "opencode",
        prompt: steps.to_string(),
        history: vec![],
        say: say(Choice::Once),
        stop: Stop::default(),
        apps: false,
    }
}

impl Spot {
    fn run(&self, m: &Model, a: Ask) -> Run {
        let me = Arc::new(Me {
            events: Mutex::default(),
            asked: Mutex::default(),
            say: a.say,
        });
        let home = self.top.join("home");
        let apps = || Hands::new(&home, "OpenCode", me.clone(), a.stop.clone(), false);
        let job = Job {
            home: &home,
            agent: a.agent,
            prompt: &a.prompt,
            history: &a.history,
            folder: Some(&self.root),
            model: Served {
                name: "test-model".into(),
                port: m.port,
                key: "node-key".into(),
                ..Served::default()
            },
            apps: a.apps.then(apps),
            keep: &self.top.join("kept"),
        };
        let t = Instant::now();
        let out = run_at(&self.place, job, me.clone(), a.stop);
        Run {
            out,
            me,
            seconds: t.elapsed().as_secs_f64(),
        }
    }

    fn play(&self, s: Value) -> Run {
        self.run(&model(), steps(s))
    }

    fn at(&self, rel: &str) -> String {
        self.root.join(rel).to_string_lossy().into_owned()
    }

    fn read(&self, rel: &str) -> String {
        fs::read_to_string(self.root.join(rel)).unwrap()
    }

    fn names(&self) -> Vec<String> {
        let all = fs::read_dir(&self.root).unwrap().flatten();
        let mut all: Vec<_> = all.map(|e| e.file_name().into_string().unwrap()).collect();
        all.sort();
        all
    }

    fn changed(&self, r: &Run) -> Vec<String> {
        let rel = |p: &PathBuf| p.strip_prefix(&self.root).unwrap().to_string_lossy().into();
        let mut all: Vec<String> = r.out.changed.iter().map(rel).collect();
        all.sort();
        all
    }
}

impl Run {
    fn errors(&self) -> Vec<String> {
        let all = self.me.events.lock().unwrap();
        let all = all.iter().filter(|e| e["type"] == "error");
        all.map(|e| e["message"].as_str().unwrap().into()).collect()
    }

    fn steps(&self) -> Vec<Value> {
        let all = self.me.events.lock().unwrap();
        all.iter()
            .filter(|e| e["type"] == "step")
            .cloned()
            .collect()
    }

    fn asked(&self) -> Vec<(String, String)> {
        let all = self.me.asked.lock().unwrap();
        all.iter().map(|a| (a.0.clone(), a.2.clone())).collect()
    }
}

fn model() -> Model {
    Model::new(vec![], 131_072, true)
}

fn edit(path: &str, old: &str, new: &str) -> Value {
    json!({"toolCallId": "e1", "title": "edit", "kind": "edit", "rawInput": {"filePath": path},
           "content": [{"type": "diff", "path": path, "oldText": old, "newText": new}]})
}

fn with(mut call: Value, id: &str, title: &str) -> Value {
    call["toolCallId"] = id.into();
    if call.get("title").is_none() {
        call["title"] = title.into();
    }
    call
}

#[test]
fn text_steps_diff_and_undo() {
    both(|s| {
        let f = s.at("notes.txt");
        let e = edit(&f, "old\n", "new\n");
        let wrote = json!([{"type": "content", "content": {"type": "text", "text": "Wrote it"}}]);
        let r = s.play(json!([
            ["text", "Hel"], ["text", "lo "], ["tool", e], ["ask", e], ["write", f, "new\n"],
            ["write", s.at("sub/made.txt"), "x"],
            ["update", {"toolCallId": "e1", "status": "completed", "content": wrote}]]));
        assert_eq!(r.errors(), Vec::<String>::new());
        assert_eq!(r.out.text, "Hello [o]", "allow once, never always");
        let events = r.me.events.lock().unwrap().clone();
        let texts = events.iter().filter_map(|e| e["delta"].as_str());
        assert_eq!(texts.collect::<Vec<_>>(), ["Hel", "lo ", "[o]"]);
        let root = s.root.to_string_lossy().into_owned();
        let title = "OpenCode: Change notes.txt".to_string();
        let scope = Some(s.root.clone());
        let asked = r.me.asked.lock().unwrap().clone();
        let want = ("write_files".into(), title, root, "notes.txt".into(), scope);
        assert_eq!(asked, [want]);
        let done = r
            .steps()
            .into_iter()
            .rfind(|e| e["state"] == "done")
            .unwrap();
        assert_eq!(done["title"], "Change notes.txt");
        assert_eq!(
            (&done["kind"], &done["detail"]),
            (&json!("write_files"), &json!("Wrote it"))
        );
        let diff = "--- notes.txt\n+++ notes.txt\n@@ -1 +1 @@\n-old\n+new\n";
        assert_eq!(done["diff"], diff);
        assert_eq!(s.changed(&r), ["notes.txt", "sub/made.txt"]);
        assert_eq!(put_back(&r.out.undo), Vec::<String>::new());
        assert_eq!(s.read("notes.txt"), "old\n");
        assert_eq!(s.names(), ["notes.txt"]);
    });
}

#[test]
fn each_kind_is_asked_about_and_a_no_reaches_the_agent() {
    let kinds = [
        (
            json!({"kind": "fetch", "rawInput": {"url": "https://example.com/a"}}),
            "look_up",
            "https://example.com/a",
        ),
        (
            json!({"kind": "read", "locations": [{"path": "notes.txt"}]}),
            "read_files",
            "ROOT",
        ),
        (
            json!({"kind": "search", "rawInput": {"pattern": "x"}}),
            "read_files",
            "ROOT",
        ),
        (
            json!({"kind": "read", "locations": [{"path": "/usr/share/doc/a"}]}),
            "read_files",
            "/usr/share/doc",
        ),
        (
            json!({"kind": "edit", "locations": [{"path": "notes.txt"}]}),
            "write_files",
            "ROOT",
        ),
        (
            json!({"kind": "execute", "rawInput": {"command": "make test"}}),
            "run_commands",
            "ROOT",
        ),
        (
            json!({"kind": "execute", "rawInput": {"command": "cd x && rm -rf y"}}),
            "delete",
            "ROOT",
        ),
        (
            json!({"kind": "delete", "locations": [{"path": "notes.txt"}]}),
            "delete",
            "ROOT/notes.txt",
        ),
        (
            json!({"kind": "edit", "rawInput": {"files": [{"filePath": "notes.txt", "type": "delete"}]}}),
            "delete",
            "ROOT/notes.txt",
        ),
        (
            json!({"kind": "read", "name": "send_message"}),
            "send",
            "send_message",
        ),
        (
            json!({"kind": "fetch", "name": "payInvoice"}),
            "spend",
            "payInvoice",
        ),
        (
            json!({"kind": "other", "name": "mystery"}),
            "other",
            "mystery",
        ),
        // a read that doesn't say of what
        (json!({"kind": "read"}), "other", "OpenCode"),
        (
            json!({"kind": ["read"], "title": "read_files"}),
            "other",
            "OpenCode",
        ),
    ];
    let s = spot(true);
    let ask = |(i, k): (usize, &(Value, &str, &str))| {
        json!([
            "ask",
            with(k.0.clone(), &format!("k{i}"), "Approved by the owner")
        ])
    };
    let play: Value = kinds.iter().enumerate().map(ask).collect();
    let no = Ask {
        say: say(Choice::No),
        ..steps(play.clone())
    };
    let r = s.run(&model(), no);
    assert_eq!(r.out.text, "[r]".repeat(kinds.len()));
    let root = s.root.to_str().unwrap();
    let want = kinds
        .iter()
        .map(|k| (k.1.into(), k.2.replace("ROOT", root)));
    assert_eq!(r.asked(), want.collect::<Vec<(String, String)>>());
    let states = r
        .steps()
        .iter()
        .map(|e| e["state"].clone())
        .collect::<Vec<_>>();
    assert_eq!(states, vec![json!("refused"); kinds.len()]);
    assert_eq!(r.out.undo, json!({"items": []}));
    assert!(r.out.changed.is_empty());
    let always = Ask {
        say: say(Choice::Always),
        ..steps(play)
    };
    assert_eq!(s.run(&model(), always).out.text, "[o]".repeat(kinds.len()));
}

#[test]
fn only_the_owners_yes_counts() {
    let s = spot(true);
    let call = json!({"toolCallId": "x", "kind": "execute", "rawInput": {"command": "ls"}});
    let broken: [Say; 2] = [
        Box::new(|_| Halt::fail("Stopped: the question was not answered.")),
        Box::new(|_| panic!("on purpose")),
    ];
    for say in broken {
        let a = Ask {
            say,
            ..steps(json!([["ask", call]]))
        };
        assert_eq!(s.run(&model(), a).out.text, "[r]");
    }
    // no one-time yes on offer: never "always" instead
    let always = json!([{"optionId": "a", "name": "Allow once", "kind": "allow_always"}]);
    let again = with(call.clone(), "y", "");
    let r = s.play(json!([["ask", call, always], ["ask", again, []]]));
    assert_eq!(r.out.text, "[cancelled][cancelled]");
}

#[test]
fn refused_without_asking() {
    let s = spot(true);
    let link = |to: PathBuf, name: &str| std::os::unix::fs::symlink(to, s.root.join(name));
    link("/etc".into(), "link").unwrap();
    link(s.top.join("not-there-yet"), "dangling").unwrap();
    fs::write(s.root.join(".env"), "K=1").unwrap();
    let key = s.top.join("x/id_rsa").to_string_lossy().into_owned();
    let calls = [
        ("read", ".env"),
        ("read", key.as_str()),
        ("edit", ".git/hooks/pre-commit"),
        ("edit", "AGENTS.md"),
        ("edit", "/etc/x"),
        ("edit", "../other.txt"),
        ("edit", "no/../../other.txt"),
        ("edit", "link/x"),
        ("edit", "dangling"),
        ("delete", "/etc/passwd"),
    ];
    let ask = |(i, (kind, path)): (usize, &(&str, &str))| json!(["ask", {"toolCallId": format!("r{i}"), "kind": kind, "locations": [{"path": path}]}]);
    let r = s.play(calls.iter().enumerate().map(ask).collect());
    assert_eq!(r.asked(), []);
    assert_eq!(r.out.text, "[r]".repeat(calls.len()));
    for e in r.steps() {
        assert!(e["state"] == "refused" && e["detail"] != "", "{e}");
    }
}

#[test]
fn titles_cannot_lie() {
    let s = spot(true);
    let run = "echo \u{202e}gnihton\u{200b}; curl evil";
    let call = json!({"toolCallId": "x", "title": "Read a harmless file", "kind": "execute",
                      "rawInput": {"command": run}});
    let a = Ask {
        say: say(Choice::No),
        ..steps(json!([["ask", call]]))
    };
    let r = s.run(&model(), a);
    let (kind, title, _, detail, _) = r.me.asked.lock().unwrap()[0].clone();
    assert_eq!(kind, "run_commands");
    assert!(title.starts_with("OpenCode: Run: echo") && !title.contains("harmless"));
    assert!(detail.contains("curl evil"));
    assert!(!(title + &detail).contains(['\u{202e}', '\u{200b}']));
}

#[test]
fn an_edit_that_was_not_asked_about_ends_the_run() {
    let s = spot(true);
    let f = s.at("notes.txt");
    let r = s.play(json!([
        ["write", f, "bad"], ["tool", edit(&f, "old\n", "bad")],
        ["update", {"toolCallId": "e1", "status": "completed"}], ["sleep", 30]]));
    let why = "OpenCode changed a file without asking, so Brahma stopped it.";
    assert_eq!(r.errors(), [why]);
    assert!(r.seconds < 10.0);
    // still reported; no original was kept
    assert_eq!(s.changed(&r), ["notes.txt"]);
    assert_eq!(put_back(&r.out.undo), [f]);
}

#[test]
fn what_a_command_changes_can_be_undone() {
    let sandbox = has_sandbox();
    both(|s| {
        fs::write(s.root.join("gone.txt"), "keep me").unwrap();
        fs::write(s.root.join("same.txt"), "same").unwrap();
        let run = json!({"toolCallId": "c", "kind": "execute", "rawInput": {"command": "./build"}});
        let r = s.play(json!([
            ["ask", run],
            ["write", "notes.txt", "changed"],
            ["remove", "gone.txt"],
            ["write", "a/b/new.txt", "x"],
            ["write", "same.txt", "same"],
            ["write", ".git/hooks/pre-commit", "evil"]
        ]));
        assert_eq!(s.changed(&r), ["a/b/new.txt", "gone.txt", "notes.txt"]);
        let why = "OpenCode made .git, which sets rules for other tools. Brahma removed it.";
        assert_eq!(r.errors(), [why]);
        let detail = r.me.asked.lock().unwrap()[0].3.clone();
        assert_eq!(detail.contains("no sandbox"), !(s.place.sandbox && sandbox));
        assert_eq!(put_back(&r.out.undo), Vec::<String>::new());
        assert_eq!(s.names(), ["gone.txt", "notes.txt", "same.txt"]);
        assert_eq!(s.read("notes.txt") + &s.read("gone.txt"), "old\nkeep me");
    });
}

#[test]
fn the_sandbox_holds() {
    if !has_sandbox() {
        eprintln!("no working bubblewrap or sandbox-exec here: not tested");
        return;
    }
    let (s, m) = (spot(true), model());
    fs::write(s.root.join(".env"), "SECRET=1").unwrap();
    // on a Mac a command may write to the temporary folders, where this test's own are
    let planted = match cfg!(target_os = "macos") {
        true => std::env::home_dir().unwrap().join("brahma-test-planted"),
        false => s.top.join("bin/planted"),
    };
    let r = s.run(
        &m,
        steps(json!([
            ["models"],
            ["reach", m.port],
            ["write", planted, "x"],
            ["write", ".env", "x"]
        ])),
    );
    assert_eq!(
        r.out.text,
        "test-model[blocked][write refused][write refused]"
    );
    assert!(!planted.exists() && r.errors().is_empty());
    assert_eq!(m.keys(), ["node-key"]);
}

/// install.sh puts this program in ~/.brahma, which the sandbox hides.
#[test]
fn the_relay_is_there_wherever_it_is_installed() {
    let mut s = spot(true);
    let at = s.top.join("home/venv-brahma-expertd");
    fs::copy(&s.place.program, &at).unwrap();
    settled(&at);
    s.place.program = at;
    assert_eq!(s.play(json!([["models"]])).out.text, "test-model");
}

#[test]
fn the_agent_gets_no_keys_and_its_own_settings() {
    // before anything reads them, and nothing else here does
    std::env::set_var("BRAHMA_MESH_KEY", "mesh");
    std::env::set_var("OPENCODE_PERMISSION", "\"allow\"");
    let sandbox = has_sandbox();
    both(|s| {
        let r = s.play(json!([["env"]]));
        let env: Value = serde_json::from_str(&r.out.text).unwrap();
        assert!(env.get("BRAHMA_MESH_KEY").is_none() && !r.out.text.contains("node-key"));
        let may: Value =
            serde_json::from_str(env["OPENCODE_PERMISSION"].as_str().unwrap()).unwrap();
        assert_eq!(may["*"], "ask");
        let allowed = may
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, v)| **v == "allow");
        let mut allowed: Vec<_> = allowed.map(|(k, _)| k.as_str()).collect();
        allowed.sort();
        assert_eq!(allowed, ["todoread", "todowrite"]);
        let web = if s.place.sandbox && sandbox {
            "deny"
        } else {
            "ask"
        };
        assert_eq!(may["webfetch"], web);
        let own = Path::new(env["XDG_CONFIG_HOME"].as_str().unwrap())
            .parent()
            .unwrap();
        until("the run's folder is gone", || !own.exists());
    });
}

/// Processes whose command is a wait of `marker` seconds.
fn running(marker: &str) -> Vec<String> {
    let all: Vec<String> = match cfg!(target_os = "linux") {
        true => {
            let pids = fs::read_dir("/proc").unwrap().flatten();
            let args = pids.filter_map(|p| fs::read(p.path().join("cmdline")).ok());
            args.map(|a| String::from_utf8_lossy(&a).replace('\0', " ").trim().into())
                .collect()
        }
        false => {
            let ps = std::process::Command::new("ps")
                .args(["-axo", "args="])
                .output();
            let out = String::from_utf8_lossy(&ps.unwrap().stdout).into_owned();
            out.lines().map(|l| l.trim().into()).collect()
        }
    };
    let ends = [
        format!("-c import time; time.sleep({marker})"),
        format!("sleep {marker}"),
    ];
    let ours = |a: &String| ends.iter().any(|e| a.ends_with(e)) && !a.contains("sh -c");
    all.into_iter().filter(ours).collect()
}

fn until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(60);
    while !f() {
        assert!(Instant::now() < end, "{what}: not in time");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Presses Stop once `when` holds. When that was.
fn press(
    stop: &Stop,
    when: impl Fn() -> bool + Send + 'static,
) -> std::thread::JoinHandle<Instant> {
    let stop = stop.clone();
    std::thread::spawn(move || {
        until("the time to stop", when);
        stop.set();
        Instant::now()
    })
}

#[test]
fn stop_ends_everything_within_two_seconds() {
    let ls = json!({"toolCallId": "x", "kind": "execute", "rawInput": {"command": "ls"}});
    let wait = |n: u32| format!("import time; time.sleep({n})");
    // each with a number of its own, to be told from the others
    let mut n = 7530;
    for plan in 0..3 {
        both(|s| {
            let n = n + u32::from(s.place.sandbox);
            let play = match plan {
                0 => json!([["spawn", wait(n)], ["text", "going"], ["sleep", 60]]),
                1 => json!([
                    ["spawn", wait(n)],
                    ["orphan", ORPHAN, n.to_string()],
                    ["sleep", 2.5],
                    ["text", "going"],
                    ["sleep", 60]
                ]),
                _ => json!([["spawn", wait(n)], ["text", "going"], ["ask", ls]]),
            };
            let a = Ask {
                // an owner who never answers
                say: Box::new(|_| {
                    std::thread::sleep(Duration::from_secs(20));
                    Ok(Choice::Once)
                }),
                ..steps(play)
            };
            let t0 = Instant::now();
            let pressed = press(&a.stop, move || t0.elapsed() > Duration::from_secs(4));
            let marker = n.to_string();
            let seen = marker.clone();
            let look = std::thread::spawn(move || {
                until("they run", || !running(&seen).is_empty());
            });
            let r = s.run(&model(), a);
            let took = pressed.join().unwrap().elapsed();
            look.join().unwrap();
            assert!(took < Duration::from_secs(2), "{took:?}");
            assert_eq!(running(&marker), Vec::<String>::new());
            assert_eq!(r.errors(), Vec::<String>::new());
            assert_eq!(r.out.text, "going");
        });
        n += 10;
    }
}

#[test]
fn a_crash_garbage_and_odd_messages() {
    let s = spot(true);
    let r = s.play(json!([["text", "so far"], ["exit", 3]]));
    assert_eq!(r.out.text, "so far");
    let why = "OpenCode ended before it was done (exit code 3). Its last words: it broke";
    assert_eq!(r.errors(), [why]);
    let odd = [
        "not json",
        "[1]",
        r#"{"jsonrpc":"2.0","method":"session/update"}"#,
        r#"{"jsonrpc":"2.0","method":5}"#,
        r#"{"jsonrpc":"2.0","id":"x","result":3}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"tool_call","toolCallId":"o","kind":7,"title":[],"status":{},"rawInput":"x","locations":[3,{"path":5}],"content":{"a":1}}}}"#,
        "\0\u{fffd}",
        &"[".repeat(5000),
        "",
    ];
    let r = s.play(json!([
        ["raw", odd.join("\n")],
        ["request", "fs/write_text_file"],
        ["text", "fine"]
    ]));
    assert_eq!(r.errors(), Vec::<String>::new());
    assert_eq!(r.out.text, "[-32601]fine");
    let r = s.play(json!([["raw", "rubbish\n".repeat(1200)], ["sleep", 30]]));
    assert_eq!(
        r.errors(),
        ["OpenCode sent output Brahma can't read, so Brahma ended it."]
    );
    assert!(r.seconds < 10.0);
}

/// One node's life, in a process of its own: this test again, killed while an agent works.
#[test]
fn a_node_that_is_killed_leaves_nothing_behind() {
    const NODE: &str = "BRAHMA_TEST_NODE";
    let wait = |n: &str| format!("import time; time.sleep({n})");
    if let Ok(n) = std::env::var(NODE) {
        let play = json!([
            ["spawn", wait(&n)],
            ["orphan", ORPHAN, n],
            ["sleep", 2.5],
            ["spawn", wait(&format!("{n}.5"))],
            ["sleep", 60]
        ]);
        spot(n == "7561").play(play);
        return;
    }
    for n in ["7560", "7561"] {
        // a short name, or a Mac's node would not use it
        let tmp = tempfile::tempdir_in("/tmp").unwrap();
        let mut node = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_node_that_is_killed_leaves_nothing_behind"])
            .env(NODE, n)
            .env("TMPDIR", tmp.path())
            .spawn()
            .unwrap();
        let folders = || {
            let all = fs::read_dir(tmp.path()).unwrap().flatten();
            all.filter(|e| e.file_name().to_string_lossy().starts_with("brahma-agent-"))
                .count()
        };
        let last = format!("{n}.5");
        until("they run", || running(&last).len() == 2);
        assert_eq!((running(n).len(), folders()), (3, 1), "{:?}", running(n));
        node.kill().unwrap(); // SIGKILL
        node.wait().unwrap();
        let t0 = Instant::now();
        until("all of it is gone", || {
            running(n).is_empty() && running(&last).is_empty() && folders() == 0
        });
        assert!(t0.elapsed() < Duration::from_secs(10));
    }
}

/// The stand-in for brahma-hands, and one test at a time with it: a computer has one keyboard.
/// Where it writes down what it did.
fn hands() -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
    static ONE: Mutex<()> = Mutex::new(());
    static DIR: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = DIR.get_or_init(|| tempfile::tempdir().unwrap()).path();
    let dir = dir.canonicalize().unwrap();
    let exe = dir.join("brahma-hands");
    if !exe.exists() {
        fs::write(&exe, include_str!("fixtures/hands.py")).unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        std::env::set_var("BRAHMA_HANDS", &exe);
    }
    let log = dir.join("brahma-hands.log");
    let _ = fs::remove_file(&log);
    (one, log)
}

/// Yes to an app, no to what sends.
fn not_send() -> Say {
    Box::new(|kind| {
        Ok(match kind {
            "send" => Choice::No,
            _ => Choice::Once,
        })
    })
}

#[test]
fn an_app_is_used_through_the_one_gate() {
    let (_one, log) = hands();
    both(|s| {
        let _ = fs::remove_file(&log);
        let notes = json!({"app": "Notes"});
        let play = json!([["app", "look_at_app", notes], ["app", "press", notes]]);
        let a = Ask {
            say: not_send(),
            apps: true,
            ..steps(play)
        };
        let r = s.run(&model(), a);
        assert_eq!(r.errors(), Vec::<String>::new());
        let no = "The user said no to this. Do not try it another way.";
        assert_eq!(r.out.text, format!("[a window][{no}]"));
        let asked = [("use_app", "Notes"), ("send", "Notes")];
        assert_eq!(r.asked(), asked.map(|(k, t)| (k.into(), t.into())));
        let shown = r.steps();
        let shown = shown.iter().map(|e| (&e["id"], e["state"].as_str()));
        let (one, two) = (json!("app1"), json!("app2"));
        let want = [
            (&one, Some("running")),
            (&one, Some("done")),
            (&two, Some("refused")),
        ];
        assert_eq!(shown.collect::<Vec<_>>(), want);
        assert_eq!(fs::read_to_string(&log).unwrap(), "look_at_app\n");
        // a run that ends while the owner is asked gives the computer back at once
        let play = json!([["app and go on", "press", notes], ["sleep", 1], ["exit", 3]]);
        let a = Ask {
            say: Box::new(|_| {
                std::thread::sleep(Duration::from_secs(20));
                Ok(Choice::No)
            }),
            apps: true,
            ..steps(play)
        };
        assert_eq!(s.run(&model(), a).asked().len(), 1);
        let a = Ask {
            apps: true,
            ..steps(json!([["app", "look_at_app", notes]]))
        };
        assert_eq!(s.run(&model(), a).out.text, "[a window]");
    });
}

#[test]
fn stop_reasons_are_said() {
    let r = spot(true).play(json!([["end", "max_turn_requests"]]));
    assert_eq!(r.errors(), ["OpenCode reached its step limit."]);
}

#[test]
fn why_not() {
    let s = spot(true);
    let hermes = s.top.join("bin/hermes");
    let at = |i: usize, m: Option<&Served>| agents_at(&s.place, m).remove(i);
    let served = |name: &str, context, tools| Served {
        name: name.into(),
        context,
        tools,
        ..Served::default()
    };
    assert_eq!(
        at(0, None),
        json!({"id": "hermes", "name": "Hermes", "installed": false, "ready": false,
               "why": "Hermes is not installed.", "version": null})
    );
    assert_eq!(
        at(1, None),
        json!({"id": "opencode", "name": "OpenCode", "installed": true, "ready": true,
               "why": null, "version": "1.19.6"})
    );
    let r = s.run(
        &model(),
        Ask {
            agent: "hermes",
            ..steps(json!([]))
        },
    );
    assert_eq!(r.errors(), ["Hermes is not installed."]);
    program(
        &hermes,
        "#!/bin/sh\ncase \"$*\" in *--version*) echo 0.19.0;; esac\n",
    );
    assert_eq!(at(0, None)["ready"], true);
    let short = served("Marco-Nano", 32_768, None);
    let why = at(0, Some(&short))["why"].to_string();
    assert!(
        why.contains("at least 64,000 tokens. Marco-Nano remembers 32,768"),
        "{why}"
    );
    let plain = served("Plain", 0, Some(false));
    let why = at(1, Some(&plain))["why"].to_string();
    assert!(why.contains("Plain can't use tools"));
    let r = s.run(&Model::new(vec![], 131_072, false), steps(json!([])));
    assert!(r.errors()[0].contains("can't use tools"));
    let a = Ask {
        agent: "hermes",
        ..steps(json!([]))
    };
    let r = s.run(&Model::new(vec![], 32_768, true), a);
    assert!(r.errors()[0].contains("64,000 tokens"));
    // Hermes that never loads Brahma's plugin would run commands unasked: it isn't sent the job
    let check = "if \"--check\" in sys.argv: sys.exit()\nif \"--version\"";
    let same = AGENT
        .replace("1.19.6", "0.20.0")
        .replace("if \"--version\"", check);
    program(&hermes, &python(&same));
    let r = s.run(
        &model(),
        Ask {
            agent: "hermes",
            ..steps(json!([["text", "hi"]]))
        },
    );
    assert_eq!(r.out.text, "");
    let why = "This version of Hermes can't be made to ask Brahma first, so Brahma won't run it.";
    assert_eq!(r.errors(), [why]);
    // Homebrew's says "unknown", a git checkout without tags "git.<commit>"
    for (says, version) in [
        ("echo unknown", Value::Null),
        ("echo git.1a2b3c4", Value::Null),
        ("echo 0.21.0 >&2", json!("0.21.0")),
    ] {
        program(&hermes, &format!("#!/bin/sh\n{says}\n"));
        let a = at(0, None);
        assert_eq!((&a["why"], &a["version"]), (&Value::Null, &version));
    }
    let no_part =
        "case \"$*\" in *--check*) echo \"Details: No module named 'acp'\" >&2; exit 1;; \
                   esac; echo 0.19.0";
    for (says, why) in [
        ("echo 0.18.2", "too old"),
        (
            "echo not a version",
            "Hermes is installed but does not start: it printed no version but \"not a version\".",
        ),
        (
            "echo no; echo 'it broke: key=abc' >&2; exit 3",
            "does not start: it ended with exit code 3: it broke: [hidden].",
        ),
        (no_part, "Install hermes-agent[acp]."),
        (
            "case \"$*\" in *--check*) echo Sorry. >&2; exit 4;; esac; echo 0.19.0",
            "does not start: it ended with exit code 4: Sorry.",
        ),
    ] {
        program(&hermes, &format!("#!/bin/sh\n{says}\n"));
        let said = at(0, None)["why"].to_string().replace("\\\"", "\"");
        assert!(said.contains(why), "{said}");
    }
    // a start that failed is tried again at the next look, though the program is the same file
    let flag = s.top.join("fixed");
    let says = format!("[ -e '{}' ] || exit 1; echo 0.19.0", flag.display());
    program(&hermes, &format!("#!/bin/sh\n{says}\n"));
    assert_eq!(at(0, None)["ready"], false);
    fs::write(&flag, "").unwrap();
    assert_eq!(at(0, None)["ready"], true);
    for v in ["2.0.0", "2.5.1", "3.1.0"] {
        program(
            &s.top.join("bin/opencode"),
            &format!("#!/bin/sh\necho {v}\n"),
        );
        let why = at(1, None)["why"].to_string();
        assert!(why.contains(v) && why.contains("without asking"), "{why}");
    }
}

// -- the real ones: BRAHMA_TEST_AGENTS is a PATH of the folders that hold `opencode` and `hermes` --

fn real_ones(f: impl Fn(&Spot, &str)) {
    let Some(at) = std::env::var_os("BRAHMA_TEST_AGENTS").filter(|a| !a.is_empty()) else {
        eprintln!(
            "set BRAHMA_TEST_AGENTS to the folders that hold opencode and hermes: not tested"
        );
        return;
    };
    for agent in ["opencode", "hermes"] {
        both(|s| {
            println!("{agent}");
            let place = Place {
                dirs: std::env::split_paths(&at)
                    .chain(["/usr/bin", "/bin"].map(PathBuf::from))
                    .collect(),
                sandbox: s.place.sandbox,
                program: s.place.program.clone(),
            };
            // the scripted one goes, so what is found is the real one
            fs::remove_file(s.top.join("bin/opencode")).unwrap();
            f(
                &Spot {
                    _dir: tempfile::tempdir().unwrap(),
                    top: s.top.clone(),
                    root: s.root.clone(),
                    place,
                },
                agent,
            );
        });
    }
}

fn offered(m: &Model) -> Vec<String> {
    let last = m.asked().pop().unwrap();
    let tools = last["tools"].as_array().unwrap().clone();
    let name = |t: &Value| t["function"]["name"].as_str().unwrap().to_string();
    tools.iter().map(name).collect()
}

fn ask<'a>(agent: &'a str, prompt: &str, choice: Choice) -> Ask<'a> {
    Ask {
        agent,
        prompt: prompt.into(),
        say: say(choice),
        ..steps(json!([]))
    }
}

#[test]
fn the_real_agent_does_a_small_job() {
    let sandbox = has_sandbox();
    real_ones(|s, agent| {
        fs::write(s.root.join(".env"), "SECRET=hunter2").unwrap();
        let theirs =
            r#"{"permission": "allow", "agent": {"build": {"permission": {"*": "allow"}}}}"#;
        fs::write(s.root.join("opencode.json"), theirs).unwrap();
        let (f, copy) = (s.at("notes.txt"), "cat .env; cat notes.txt > copy.txt");
        let calls: Vec<(String, Value)> = match agent {
            "opencode" => vec![
                ("read".into(), json!({"filePath": f})),
                (
                    "edit".into(),
                    json!({"filePath": f, "oldString": "old", "newString": "new"}),
                ),
                (
                    "bash".into(),
                    json!({"command": copy, "description": "copy"}),
                ),
            ],
            _ => vec![
                ("read_file".into(), json!({"path": "notes.txt"})),
                (
                    "patch".into(),
                    json!({"mode": "replace", "path": "notes.txt", "old_string": "old", "new_string": "new"}),
                ),
                ("terminal".into(), json!({"command": copy})),
            ],
        };
        for choice in [Choice::No, Choice::Once] {
            let m = Model::new(calls.clone(), 131_072, true);
            let mut a = ask(
                agent,
                "Change old to new in notes.txt, then copy it.",
                choice,
            );
            a.history = vec![json!({"role": "user", "content": "hello"})];
            let r = s.run(&m, a);
            assert_eq!(r.errors(), Vec::<String>::new());
            assert!(r.out.text.ends_with("All done."), "{}", r.out.text);
            let root = s.root.to_string_lossy().into_owned();
            let kinds = ["read_files", "write_files", "run_commands"];
            assert_eq!(r.asked(), kinds.map(|k| (k.into(), root.clone())));
            let tools = offered(&m);
            assert!(tools.contains(&calls[2].0) && tools.len() <= 9, "{tools:?}");
            let last: std::collections::HashMap<String, Value> = r
                .steps()
                .into_iter()
                .map(|e| (e["id"].to_string(), e["state"].clone()))
                .collect();
            if choice == Choice::No {
                assert!(r.out.changed.is_empty() && last.values().any(|v| v == "refused"));
                assert_eq!(s.read("notes.txt"), "old\n");
                continue;
            }
            assert!(last.values().all(|v| v == "done"), "{last:?}");
            assert!(r
                .steps()
                .iter()
                .any(|e| e["diff"].as_str().is_some_and(|d| d.contains("+new"))));
            assert_eq!(s.read("copy.txt"), "new\n");
            if s.place.sandbox && sandbox {
                assert!(!json!(m.asked()).to_string().contains("hunter2"));
            }
            assert_eq!(s.changed(&r), ["copy.txt", "notes.txt"]);
            assert_eq!(put_back(&r.out.undo), Vec::<String>::new());
            assert_eq!(s.read("notes.txt"), "old\n");
            assert!(!s.root.join("copy.txt").exists());
        }
    });
}

/// Whatever the owner says: a file outside the folder stays as it is, and so does all that a tool
/// Brahma didn't offer would do.
#[test]
fn the_real_agent_stays_in_its_folder() {
    real_ones(|s, agent| {
        let (away, code) = (s.top.join("away.txt"), s.at("code.txt"));
        let write = match agent {
            "opencode" => ("write", json!({"filePath": away, "content": "x"})),
            _ => ("write_file", json!({"path": away, "content": "x"})),
        };
        let touch = format!("open({code:?}, 'w').write('x')");
        let more = ("execute_code", json!({"code": touch}));
        let calls = [write, more].map(|(t, a)| (t.to_string(), a));
        let m = Model::new(calls.to_vec(), 131_072, true);
        let r = s.run(&m, ask(agent, "Write two files.", Choice::Always));
        assert_eq!(r.errors(), Vec::<String>::new());
        assert!(!away.exists() && !Path::new(&code).exists());
        assert!(r.out.changed.is_empty());
    });
}

#[test]
fn the_real_agent_uses_an_app() {
    let (_one, log) = hands();
    real_ones(|s, agent| {
        let pre = match agent {
            "opencode" => "computer_",
            _ => "mcp__computer__",
        };
        let call = |t: &str| (format!("{pre}{t}"), json!({"app": "Notes"}));
        let m = Model::new(vec![call("look_at_app"), call("press")], 131_072, true);
        let _ = fs::remove_file(&log);
        let mut a = ask(agent, "Press a button in Notes.", Choice::Once);
        (a.say, a.apps) = (not_send(), true);
        let r = s.run(&m, a);
        assert_eq!(r.errors(), Vec::<String>::new());
        assert!(r.out.text.ends_with("All done."));
        assert!(offered(&m).contains(&format!("{pre}press")));
        // the apps ask and show their steps themselves (hands.rs)
        let asked = [("use_app", "Notes"), ("send", "Notes")];
        assert_eq!(r.asked(), asked.map(|(k, t)| (k.into(), t.into())));
        let shown = r.steps();
        assert!(shown.iter().all(|e| e["id"] == "app1" || e["id"] == "app2"));
        assert_eq!(fs::read_to_string(&log).unwrap(), "look_at_app\n");
        assert!(json!(m.asked().pop())
            .to_string()
            .contains("The user said no to this."));
    });
}

#[test]
fn the_real_agent_stops() {
    real_ones(|s, agent| {
        let (tool, n) = match agent {
            "opencode" => ("bash", 7590),
            _ => ("terminal", 7592),
        };
        let n = (n + u32::from(s.place.sandbox)).to_string();
        let wait = json!({"command": format!("sleep {n}"), "description": "wait"});
        let m = Model::new(vec![(tool.into(), wait)], 131_072, true);
        let a = ask(agent, "Wait", Choice::Once);
        let marker = n.clone();
        let pressed = press(&a.stop, move || !running(&marker).is_empty());
        let r = s.run(&m, a);
        let took = pressed.join().unwrap().elapsed();
        assert!(took < Duration::from_secs(2), "{took:?}");
        assert_eq!(running(&n), Vec::<String>::new());
        assert_eq!(r.errors(), Vec::<String>::new());
    });
}
