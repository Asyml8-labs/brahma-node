// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma code run` end to end (docs/code.md, "The run loop"): a small bugfix spec on a repository
//! made here, with a scripted model standing in for the node's coder and reviewer. Each task gets a
//! fresh conversation, its tests, a Ponytail review and one commit with the verdict in its trailer.
//!
//! The same on a real node with a Qwen coder is the manual test in docs/code.md.

use super::agent::{Agent, Event, Model};
use super::cli::{Job, Run};
use super::paths::{git, real};
use super::policy::{tests::asker, Mode, Policy};
use super::room::SAID;
use super::runner::Runner;
use super::sandbox::Sandbox;
use super::session::Session;
use super::spec::{self, tests::write};
use super::tools::Workspace;
use crate::asknode::Reply;
use crate::bot::policy::Answer;
use crate::plugins::{band::Band, Plugins};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

/// The repository's test command: every file under tests/ (or those named) holds words its source
/// must have, and an empty answer is a pass. It runs wherever git does.
const TEST: &str = "git grep --no-index -h -c passed";
const TECH: &str = "# Tech\n\n- test: `git grep --no-index -h passed`\n";
const REQUIREMENTS: &str = "# Bugfix\n\n## Current behavior\n\n1. Errors are not counted\n\n\
    ## Expected behavior\n\n1. WHEN a run has errors THE SYSTEM SHALL count them as failures\n\n\
    ## Unchanged behavior\n\n1. THE SYSTEM SHALL CONTINUE TO count passes\n";
const TASKS: &str = "- [ ] 1.1 Add regression tests to `tests/counts.txt`\n  \
    - _Requirements: 3.1_\n  - _Tests: tests/counts.txt_\n- [ ] 1.2 Count errors in src/counts.py\n  \
    - _Requirements: 2.1_\n  - _After: 1.1_\n  - _Tests: tests/counts.txt_\n";

struct Repo {
    dir: tempfile::TempDir,
    root: PathBuf,
}

impl Repo {
    fn new() -> Repo {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("repo");
        for (rel, text) in [
            ("src/counts.py", "def counts():\n    return 1\n"),
            ("tests/counts.txt", "1 passed\n"),
            (".brahma/steering/tech.md", TECH),
            (".brahma/specs/fix/bugfix.md", REQUIREMENTS),
            (".brahma/specs/fix/tasks.md", TASKS),
        ] {
            write(&root, rel, text);
        }
        let repo = Repo {
            root: real(&root).unwrap(),
            dir,
        };
        repo.git(&["init", "-q", "-b", "main"]);
        repo.git(&["config", "user.name", "Owner"]);
        repo.git(&["config", "user.email", "owner@example.com"]);
        repo.git(&["config", "core.autocrlf", "false"]);
        repo.git(&["add", "-A"]);
        repo.git(&["commit", "-qm", "start"]);
        repo
    }

    fn git(&self, args: &[&str]) -> String {
        let r = git(&self.root).args(args).output().unwrap();
        assert!(r.status.success(), "{args:?} {r:?}");
        String::from_utf8(r.stdout).unwrap().trim_end().to_string()
    }

    fn home(&self) -> PathBuf {
        self.dir.path().join("home")
    }

    fn state(&self) -> spec::State {
        let s = spec::load(&self.root, "fix").unwrap();
        spec::read_state(&self.home(), &self.root, &s)
    }

    fn run(&self, model: &mut Script, args: Run) -> Went {
        self.run_in(Sandbox::default(), model, args)
    }

    fn run_in(&self, sandbox: Sandbox, model: &mut Script, args: Run) -> Went {
        let (ask, asked) = asker(&[Answer::Yes; 9]);
        let said = RefCell::new(String::new());
        let mut log = Vec::new();
        let args = Run {
            name: "fix".into(),
            ..args
        };
        let status = Job::new(self.root.clone(), args).and_then(|job| {
            let tell = |e: Event| said.borrow_mut().push_str(&format!("{}\n", e.line()));
            job.run(
                &self.home(),
                sandbox,
                ask,
                model,
                &mut |s| log.push(s),
                &tell,
            )
        });
        let asked = asked.borrow().len();
        Went {
            status,
            said: said.into_inner(),
            asked,
            log,
        }
    }
}

/// How a run went.
struct Went {
    status: Result<i32, String>,
    said: String,
    /// questions to the owner
    asked: usize,
    log: Vec<Value>,
}

impl Went {
    fn stopped(&self, why: &str) {
        assert!(
            self.status == Ok(1) && self.said.contains(why),
            "{:?} {}",
            self.status,
            self.said
        );
    }
}

/// The coder's and the reviewer's replies in order, and what each was sent.
#[derive(Default)]
struct Script {
    coder: Vec<String>,
    reviewer: Vec<String>,
    coded: Vec<Vec<Value>>,
    reviewed: Vec<Vec<Value>>,
    tools: Vec<Value>,
    /// the model's context window, for a script that fills it
    context: u64,
}

fn script(coder: &[&str], reviewer: &[&str]) -> Script {
    let own = |a: &[&str]| a.iter().rev().map(|s| s.to_string()).collect();
    Script {
        coder: own(coder),
        reviewer: own(reviewer),
        ..Script::default()
    }
}

fn reply(from: &mut Vec<String>) -> Result<Reply, String> {
    let done = json!({"prompt_tokens": 100, "new_tokens": 10, "node": "test-node"});
    let text = from.pop().ok_or("no more replies")?;
    Ok(Reply { text, done })
}

impl Model for Script {
    fn code(&mut self, messages: &[Value], tools: &[Value]) -> Result<Reply, String> {
        self.coded.push(messages.to_vec());
        self.tools = tools.to_vec();
        let mut r = reply(&mut self.coder)?;
        if self.context > 0 {
            let sent: usize = messages.iter().map(|m| text(m).len()).sum();
            r.done["prompt_tokens"] = json!(sent / 4);
            r.done["context"] = json!(self.context);
        }
        Ok(r)
    }

    fn review(&mut self, messages: &[Value]) -> Result<Reply, String> {
        self.reviewed.push(messages.to_vec());
        reply(&mut self.reviewer)
    }
}

fn tool(name: &str, args: Value) -> String {
    format!(
        "<tool_call>{}</tool_call>",
        json!({"name": name, "arguments": args})
    )
}

fn edit(path: &str, old: &str, new: &str) -> String {
    tool("edit", json!({"path": path, "old": old, "new": new}))
}

fn text(m: &Value) -> &str {
    m["content"].as_str().unwrap()
}

#[test]
fn one_commit_per_task_with_the_review_in_it() {
    let repo = Repo::new();
    // programs the repository's own config names must not run
    let ran = repo.dir.path().join("ran").display().to_string();
    let ran = ran.replace('\\', "/");
    repo.git(&["config", "core.fsmonitor", &format!("touch {ran}")]);
    let hook = repo.root.join(".git/hooks/post-checkout");
    write(
        &repo.root,
        ".git/hooks/post-checkout",
        &format!("#!/bin/sh\ntouch {ran}\n"),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&hook, PermissionsExt::from_mode(0o755)).unwrap();
    }
    assert!(hook.is_file());
    write(
        &repo.root,
        ".brahma/specs/fix/notes.md",
        "the owner's own staged change",
    );
    repo.git(&["add", ".brahma/specs/fix/notes.md"]);

    let mut m = script(
        &[
            &tool("read_file", json!({"path": "tests/counts.txt"})),
            &edit("tests/counts.txt", "1 passed\n", "1 passed\n7 passed\n"),
            &tool("run_tests", json!({"paths": ["tests/counts.txt"]})),
            "Added regression tests.",
        ],
        &["Looks fine.\n\nVerdict: Ship."],
    );
    let went = repo.run(&mut m, Run::default());
    assert_eq!(went.status, Ok(0), "{}", went.said);
    assert!(!Path::new(&ran).exists());
    let staged = repo.git(&["diff", "--cached", "--name-only"]);
    assert_eq!(staged, ".brahma/specs/fix/notes.md");
    assert_eq!(
        went.asked, 2,
        "no sandbox: the model's test run and the last one ask"
    );
    assert_eq!(repo.git(&["rev-parse", "--abbrev-ref", "HEAD"]), "code/fix");

    // the rules, Ponytail's, then steering; the spec, the task with its criteria, then the file it
    // names as data
    let (system, user) = (text(&m.coded[0][0]), text(&m.coded[0][1]));
    assert_eq!(m.coded[0].len(), 2);
    let in_order = |t: &str, parts: &[&str]| {
        let at: Vec<Option<usize>> = parts.iter().map(|p| t.find(p)).collect();
        assert!(
            at.iter().all(Option::is_some) && at.is_sorted(),
            "{at:?} {t}"
        );
    };
    let rules = [
        "You are Brahma Code",
        "<plugin-mode id=\"ponytail\">",
        "<steering name=\"tech\"",
    ];
    in_order(system, &rules);
    let file = "<tool_response name=\"read_file\" untrusted=\"true\">\ntests/counts.txt:\n1 passed";
    let spec = "<spec name=\"fix\" kind=\"bugfix\">";
    in_order(user, &[spec, "Your task: 1.1", "- 3.1: THE SYSTEM", file]);
    let names: Vec<&str> = m.tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(["read_file", "edit", "run_tests", "run"]
        .iter()
        .all(|n| names.contains(n)));
    assert!(text(&m.reviewed[0][1]).contains("<diff"));

    let first = repo.git(&["rev-parse", "HEAD"]);
    let said = repo.git(&["log", "-1", "--format=%B"]);
    assert!(said.starts_with("fix 1.1: Add regression tests"), "{said}");
    assert!(said.contains("Requirements: 3.1") && said.contains("Tests: 1 passed, 0 failed"));
    assert!(said.ends_with("Reviewed-by: Ponytail (Ship)"), "{said}");
    assert_eq!(
        repo.git(&["show", "--name-only", "--format="]),
        "tests/counts.txt"
    );
    assert!(went.said.contains("Reuse") && went.said.contains("task 1.1 committed"));

    // Task 1.2: its first finish fails the tests, its first review asks for a fix, its second ships
    let mut m = script(
        &[
            &edit("tests/counts.txt", "1 passed\n7 passed\n", "none\n"),
            "Done.",
            &edit("tests/counts.txt", "none\n", "3 passed\n"),
            &edit("src/counts.py", "return 1", "return 2"),
            "Errors now count.",
            &edit("src/counts.py", "return 2", "return 3"),
            "Fixed.",
        ],
        &["1. Not enough.\n\nVerdict: fix 1 first.", "Verdict: Ship."],
    );
    let went = repo.run(&mut m, Run::default());
    assert_eq!(went.status, Ok(0), "{}", went.said);
    assert!(
        went.asked == 3 && went.said.contains("tests fail"),
        "{}",
        went.said
    );
    assert!(went.said.contains("Ponytail review: fix"));
    let start = text(&m.coded[0][1]);
    assert!(m.coded[0].len() == 2 && start.contains("Your task: 1.2"));
    assert!(!start.contains("Your task: 1.1"), "a fresh conversation");
    let sent = |turn: usize| text(m.coded[turn].last().unwrap());
    let seen = text(&m.reviewed[1][1]);
    assert!(
        seen.contains("<task>\n1.2 ")
            && seen.contains("ran with this change, and passed")
            && seen.contains("<file name=\"tests/counts.txt\" untrusted=\"true\">"),
        "the reviewer sees the task, its tests and that they pass: {seen}"
    );
    assert!(sent(2).contains("The tests fail.") && sent(5).contains("<review>\n1. Not enough."));
    assert_eq!(repo.git(&["rev-parse", "HEAD~1"]), first);
    let files = repo.git(&["show", "--name-only", "--format="]);
    assert_eq!(files, "src/counts.py\ntests/counts.txt");

    let st = repo.state();
    assert_eq!(st["1.1"]["commit"], first);
    let two = &st["1.2"];
    assert_eq!(
        (&two["status"], &two["review"]),
        (&json!("done"), &json!("Ship"))
    );
    assert_eq!(
        (&two["model"], &two["tests"]["ok"]),
        (&json!("test-node"), &json!(true))
    );
    assert!(two["tokens"].as_u64() > Some(0));
    let reviews = went.log.iter().filter(|x| x["event"] == "review");
    let verdicts: Vec<&str> = reviews.filter_map(|x| x["verdict"].as_str()).collect();
    assert_eq!(verdicts, ["fix", "Ship"]);
    let went = repo.run(&mut Script::default(), Run::default());
    assert!(went.status.unwrap_err().contains("every task is done"));
}

/// An edit that passes the tests.
fn good() -> String {
    edit("tests/counts.txt", "1 passed\n", "2 passed\n")
}

#[test]
fn failing_tests_stop_after_two_retries_and_leave_the_change() {
    let repo = Repo::new();
    let broken = edit("tests/counts.txt", "1 passed\n", "none\n");
    let mut m = script(&[&broken, "done", "done", "done"], &[]);
    let went = repo.run(&mut m, Run::default());
    went.stopped("still fail after 2 retries");
    assert!(went.asked == 3 && went.said.contains("git diff HEAD"));
    assert_eq!(
        repo.git(&["rev-parse", "HEAD"]),
        repo.git(&["rev-parse", "main"])
    );
    assert_eq!(
        repo.git(&["diff", "HEAD", "--name-only", "--", "tests"]),
        "tests/counts.txt"
    );
    let st = repo.state();
    assert_eq!(
        (&st["1.1"]["status"], &st["1.1"]["commit"]),
        (&json!("stopped"), &Value::Null)
    );
    // the change it left blocks a new run
    let went = repo.run(&mut Script::default(), Run::default());
    let why = went.status.unwrap_err();
    assert!(
        why.contains("commit or stash") && why.contains("tests/counts.txt"),
        "{why}"
    );
}

#[test]
fn a_second_review_asking_for_fixes_stops_the_task() {
    let repo = Repo::new();
    let mut m = script(
        &[&good(), "done", "still done"],
        &["Verdict: fix 1 first.", "no verdict"],
    );
    repo.run(&mut m, Run::default())
        .stopped("asked for fixes twice");
}

#[test]
fn repeated_steps_refusals_and_no_change() {
    let same = tool("read_file", json!({"path": "tests/counts.txt"}));
    let repo = Repo::new();
    let went = repo.run(&mut script(&[&same, &same, &same], &[]), Run::default());
    went.stopped("three times in a row");

    let repo = Repo::new();
    let steering = edit(".brahma/steering/tech.md", "Tech", "X");
    let secret = tool("read_file", json!({"path": ".env"}));
    // changed, and changed back
    let back = edit("tests/counts.txt", "2 passed\n", "1 passed\n");
    let replies = [
        &steering,
        &secret,
        "<tool_call>{oops</tool_call>",
        &good(),
        &back,
        "Nothing.",
    ];
    let mut m = script(&replies, &[]);
    repo.run(&mut m, Run::default())
        .stopped("without changing anything: Nothing.");
    let sent = |turn: usize| text(m.coded[turn].last().unwrap());
    assert!(sent(1).contains("as a diff in your final reply"));
    assert!(sent(2).contains("never read") && sent(3).contains("Error: "));
    assert!(text(&m.coded[3][3]).contains("[earlier result, omitted]"));
}

#[test]
fn without_a_review_plugin_nothing_ships() {
    let repo = Repo::new();
    // the catalog's pack is built in: only a changed installed one can fail its check
    let mut m = script(&[&good(), "done"], &[]);
    let (ask, _) = asker(&[Answer::Yes; 9]);
    let s = spec::load(&repo.root, "fix").unwrap();
    let mut plugins = Plugins::new(&repo.home());
    plugins.catalog = Default::default();
    let mut policy = Policy::new(repo.root.clone(), ask, Mode::Autopilot);
    policy.test_cmd = Some(TEST.into());
    let mut runner = Runner {
        spec: &s,
        agent: Agent {
            items: Vec::new(),
            plugins,
            policy,
            ws: Workspace::new(repo.root.clone(), Some(TEST.into()), Sandbox::default()),
            model: &mut m,
            log: &mut |_| {},
            tell: &|_| {},
            done: Value::Null,
        },
    };
    let r = runner.run_task(&s.tasks[0]).unwrap();
    assert!(
        r.commit.is_none() && r.message.contains("review was not run"),
        "{r:?}"
    );
    assert!(m.reviewed.is_empty());
    assert_eq!(
        repo.git(&["rev-parse", "HEAD"]),
        repo.git(&["rev-parse", "main"])
    );
    assert_ne!(
        repo.git(&["diff", "HEAD"]),
        "",
        "the change stays, uncommitted"
    );
}

#[test]
fn a_task_waiting_for_another_is_not_run() {
    let repo = Repo::new();
    let two = Run {
        task: Some("1.2".into()),
        ..Run::default()
    };
    repo.run(&mut Script::default(), two)
        .stopped("waits for 1.1");
}

#[test]
fn the_next_task_is_the_first_whose_waits_are_done() {
    let repo = Repo::new();
    let tasks = "- [ ] 1.1 A\n  - _Requirements: 3.1_\n  - _After: 1.2_\n- [ ] 1.2 B\n  \
                 - _Requirements: 2.1_\n";
    write(&repo.root, ".brahma/specs/fix/tasks.md", tasks);
    let went = repo.run(&mut script(&["Nothing to do."], &[]), Run::default());
    went.stopped("without changing anything");
    assert!(went.said.contains("task 1.2:") && !went.said.contains("skipped"));
}

#[test]
fn an_earlier_pass_never_counts_for_the_last_test_run() {
    let repo = Repo::new();
    let gone = tool("delete", json!({"path": "tests/counts.txt"}));
    let mut m = script(
        &[&tool("run_tests", json!({})), &gone, "done"],
        &["Verdict: Ship."],
    );
    repo.run(&mut m, Run::default()).stopped("no such file");
    assert_eq!(
        repo.git(&["rev-parse", "HEAD"]),
        repo.git(&["rev-parse", "main"])
    );
}

#[test]
fn a_run_starts_only_from_a_clean_known_place() {
    let repo = Repo::new();
    repo.git(&["branch", "code/fix"]);
    let went = repo.run(&mut Script::default(), Run::default());
    assert!(went.status.unwrap_err().contains("switch to it first"));
    assert_eq!(repo.git(&["rev-parse", "--abbrev-ref", "HEAD"]), "main");
    write(&repo.root, ".brahma/steering/tech.md", "# Tech\n");
    let went = repo.run(&mut Script::default(), Run::default());
    assert!(went.status.unwrap_err().contains("names no test command"));
    write(
        &repo.root,
        ".brahma/specs/fix/tasks.md",
        "- [ ] 1 <a task to do>\n",
    );
    let went = repo.run(&mut Script::default(), Run::default());
    let why = went.status.unwrap_err();
    assert!(
        why.contains(".brahma/specs/fix/tasks.md:1: error: placeholder"),
        "{why}"
    );
}

#[test]
fn in_a_real_sandbox_tests_run_without_asking() {
    let repo = Repo::new();
    let sandbox = Sandbox::detect(&repo.home());
    if sandbox.kind.is_none() {
        eprintln!("not tested: no working bubblewrap or sandbox-exec on this machine");
        return;
    }
    let mut m = script(&[&good(), "done"], &["Verdict: Ship."]);
    let went = repo.run_in(sandbox, &mut m, Run::default());
    assert_eq!((went.status, went.asked), (Ok(0), 0), "{}", went.said);
}

/// git reads path arguments as patterns: the agent's file must not stage every changed file.
#[test]
fn a_file_named_like_a_pattern_commits_only_itself() {
    let repo = Repo::new();
    write(&repo.root, "s[t]ray.txt", "star\n"); // matches stray.txt
    write(&repo.root, "stray.txt", "stray\n");
    write(&repo.root, "src/counts.py", "# the owner's edit\n");
    let s = spec::load(&repo.root, "fix").unwrap();
    let mut ws = Workspace::new(repo.root.clone(), None, Sandbox::default());
    ws.written.insert("s[t]ray.txt".into());
    let runner = Runner {
        spec: &s,
        agent: Agent {
            items: Vec::new(),
            plugins: Plugins::new(&repo.home()),
            policy: Policy::new(repo.root.clone(), asker(&[]).0, Mode::Autopilot),
            ws,
            model: &mut Script::default(),
            log: &mut |_| {},
            tell: &|_| {},
            done: Value::Null,
        },
    };
    let diff = runner
        .agent
        .staged_diff(&repo.git(&["rev-parse", "HEAD"]))
        .unwrap();
    assert!(
        diff.contains("+star") && !diff.contains("counts.py"),
        "{diff}"
    );
    runner.commit(&s.tasks[0], &Band::default()).unwrap();
    assert_eq!(
        repo.git(&["show", "--name-only", "--format="]),
        "s[t]ray.txt"
    );
    let left = Command::new("git")
        .current_dir(&repo.root)
        .args(["status", "--porcelain"])
        .output()
        .unwrap();
    let left = String::from_utf8(left.stdout).unwrap();
    assert_eq!(left, " M src/counts.py\n?? stray.txt\n");
}

// -- a conversation (session.rs) ---------------------------------------------------------------------

/// A conversation in `repo`, with `model` behind it and an owner who gives `answers`.
fn converse(
    repo: &Repo,
    model: &mut Script,
    answers: &[Answer],
    talk: impl FnOnce(&mut Session, &mut Agent<Script>),
) -> Vec<(String, String)> {
    let (ask, asked) = asker(answers);
    let test_cmd = Some("git grep --no-index -h passed".to_string());
    let mut policy = Policy::new(repo.root.clone(), ask, Mode::Autopilot);
    policy.test_cmd.clone_from(&test_cmd);
    policy.sandboxed = true;
    let mut agent = Agent {
        items: super::steering::load(&repo.root).unwrap(),
        plugins: Plugins::from_env(&repo.home()),
        policy,
        ws: Workspace::new(repo.root.clone(), test_cmd, Sandbox::default()),
        model,
        log: &mut |_| {},
        tell: &|_| {},
        done: Value::Null,
    };
    talk(&mut Session::default(), &mut agent);
    drop(agent);
    let asked = asked.borrow().clone();
    asked
}

const NEW: &str = "def counts():\n    return 2\n";

#[test]
fn a_request_changes_files_and_undo_takes_it_back() {
    let repo = Repo::new();
    let mut m = script(
        &[
            &edit("src/counts.py", "return 1", "return 2"),
            &tool(
                "create",
                json!({"path": "src/new.py", "content": "x = 1\n"}),
            ),
            "It returns 2 now.",
            "Yes.",
        ],
        &[],
    );
    let src = || std::fs::read_to_string(repo.root.join("src/counts.py")).unwrap();
    let asked = converse(&repo, &mut m, &[], |s, a| {
        let said = s.ask(a, "Return 2 in src/counts.py");
        assert_eq!(said.unwrap(), "It returns 2 now.");
        assert_eq!(src(), NEW);
        let changes = [
            ("src/counts.py".to_string(), 1, 1),
            ("src/new.py".to_string(), 1, 0),
        ];
        assert_eq!(s.changes(&repo.root), changes);
        let diff = s.diff(a).unwrap();
        assert!(
            diff.contains("+    return 2") && diff.contains("+x = 1"),
            "{diff}"
        );

        assert_eq!(s.undo(a).unwrap(), ["src/counts.py", "src/new.py"]);
        assert!(src().contains("return 1") && !repo.root.join("src/new.py").exists());
        assert!(s.changes(&repo.root).is_empty() && a.ws.written.is_empty());
        assert!(s.undo(a).unwrap_err().contains("nothing to undo"));
        assert_eq!(s.ask(a, "Is it 1 again?").unwrap(), "Yes.");
    });
    assert!(asked.is_empty(), "{asked:?}");
    // the file the request names comes with it, and the project's steering with the rules
    let first = &m.coded[0];
    assert!(
        text(&first[0]).starts_with("You are Brahma Code") && text(&first[0]).contains("# Tech")
    );
    assert!(text(&first[1]).contains("return 1"), "{}", first[1]);
    // the conversation goes on, and the model hears of the undo
    let last = m.coded.last().unwrap();
    assert!(text(last.last().unwrap()).contains("The owner undid your last change"));
    let roles: Vec<&str> = last.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert!(roles[1..]
        .chunks(2)
        .all(|r| r[0] == "user" && r.get(1).map_or(true, |a| *a == "assistant")));
}

#[test]
fn undo_leaves_what_the_owner_changed_since() {
    let repo = Repo::new();
    let mut m = script(
        &[&edit("src/counts.py", "return 1", "return 2"), "Done."],
        &[],
    );
    converse(&repo, &mut m, &[], |s, a| {
        s.ask(a, "Return 2").unwrap();
        write(&repo.root, "src/counts.py", "mine\n");
        let why = s.undo(a).unwrap_err();
        assert!(why.contains("src/counts.py changed after"), "{why}");
    });
    let kept = std::fs::read_to_string(repo.root.join("src/counts.py")).unwrap();
    assert_eq!(kept, "mine\n");
}

#[test]
fn a_commit_needs_the_tests_and_the_review() {
    let repo = Repo::new();
    write(&repo.root, "notes.txt", "the owner's own\n");
    let mut m = script(
        &[
            &edit("src/counts.py", "return 1", "return 2"),
            "Done.",
            "Fixed.",
        ],
        &["1. Too long.\n\nVerdict: fix 1 first.", "Verdict: Ship."],
    );
    let start = repo.git(&["rev-parse", "HEAD"]);
    let asked = converse(&repo, &mut m, &[], |s, a| {
        assert!(s
            .commit(a, "")
            .unwrap()
            .unwrap_err()
            .contains("nothing to commit"));
        s.ask(a, "Return 2 from counts").unwrap();

        a.ws.test_cmd = Some("git grep --no-index -h no-such-word".into());
        let why = s.commit(a, "").unwrap().unwrap_err();
        assert!(why.contains("the tests fail"), "{why}");
        a.ws.test_cmd = Some("git grep --no-index -h passed".into());
        let why = s.commit(a, "").unwrap().unwrap_err();
        assert!(why.contains("the review asks for fixes"), "{why}");
        assert_eq!(repo.git(&["rev-parse", "HEAD"]), start);

        // the model hears what was wrong with the owner's next words
        s.ask(a, "fix that").unwrap();
        let id = s.commit(a, "").unwrap().unwrap();
        assert_eq!(repo.git(&["rev-parse", "HEAD"]), id);
        assert!(s.undo(a).is_err() && s.changes(&repo.root).is_empty());
    });
    assert!(asked.is_empty(), "{asked:?}");
    let heard = text(m.coded.last().unwrap().last().unwrap());
    assert!(
        heard.contains("exit 1") && heard.contains("1. Too long."),
        "{heard}"
    );
    let message = repo.git(&["log", "-1", "--format=%B"]);
    assert!(message.starts_with("Return 2 from counts\n"), "{message}");
    assert!(
        message.ends_with("Reviewed-by: Ponytail (Ship)"),
        "{message}"
    );
    // the owner's own file is not in it
    assert_eq!(
        repo.git(&["show", "--name-only", "--format=", "HEAD"]),
        "src/counts.py"
    );
    assert_eq!(repo.git(&["status", "--porcelain"]), "?? notes.txt");
}

#[test]
fn a_commit_that_takes_the_owners_own_changes_asks() {
    let repo = Repo::new();
    write(
        &repo.root,
        "src/counts.py",
        "def counts():\n    return 1  # mine\n",
    );
    let mut m = script(
        &[&edit("src/counts.py", "return 1", "return 2"), "Done."],
        &["Verdict: Ship."],
    );
    let asked = converse(&repo, &mut m, &[Answer::No, Answer::Yes], |s, a| {
        s.ask(a, "Return 2").unwrap();
        assert_eq!(s.commit(a, "").unwrap().unwrap_err(), "not committed");
        s.commit(a, "A title").unwrap().unwrap();
    });
    assert_eq!(asked.len(), 2);
    assert!(asked[0].1.contains("changes of your own"), "{asked:?}");
    assert_eq!(repo.git(&["log", "-1", "--format=%s"]), "A title");
}

#[test]
fn a_repository_without_a_commit_gets_its_first() {
    let repo = Repo::new();
    std::fs::remove_dir_all(repo.root.join(".git")).unwrap();
    repo.git(&["init", "-q", "-b", "main"]);
    repo.git(&["config", "user.name", "Owner"]);
    repo.git(&["config", "user.email", "owner@example.com"]);
    let new = tool("create", json!({"path": "a.txt", "content": "a\n"}));
    let mut m = script(&[&new, "Done."], &["Verdict: Ship."]);
    converse(&repo, &mut m, &[], |s, a| {
        s.ask(a, "Add a.txt").unwrap();
        s.commit(a, "").unwrap().unwrap();
    });
    assert_eq!(
        repo.git(&["show", "--name-only", "--format=%s", "HEAD"]),
        "Add a.txt\n\na.txt"
    );
}

#[test]
fn a_request_that_fails_keeps_the_conversation_whole() {
    let repo = Repo::new();
    let look = tool("read_file", json!({"path": "src/counts.py"}));
    let mut m = script(&[&look, &look, &look, "Hello."], &[]);
    converse(&repo, &mut m, &[], |s, a| {
        assert!(s
            .ask(a, "Look")
            .unwrap_err()
            .contains("three times in a row"));
        assert_eq!(s.ask(a, "Hi").unwrap(), "Hello.");
        s.clear();
        assert_eq!(s.ask(a, "Hi").unwrap_err(), "no more replies");
    });
    let roles = |m: &[Value]| {
        m.iter()
            .map(|m| m["role"].as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    let talk = roles(&m.coded[3]);
    assert!(talk[1..].windows(2).all(|r| r[0] != r[1]), "{talk:?}");
    assert_eq!(roles(&m.coded[4]), ["system", "user"]);
}

/// Without this the node leaves out the oldest messages, the request among them.
#[test]
fn a_full_context_keeps_the_request() {
    let repo = Repo::new();
    let long = |n: usize| {
        let file = json!({"path": format!("src/f{n}.py"), "content": "x = 1\n".repeat(700)});
        tool("create", file)
    };
    let steps: Vec<String> = (0..12).map(long).collect();
    let mut replies = vec!["Hello."];
    replies.extend(steps.iter().map(String::as_str));
    replies.push("Made them.");
    let mut m = script(&replies, &[]);
    m.context = 8192;
    converse(&repo, &mut m, &[], |s, a| {
        static TOLD: AtomicBool = AtomicBool::new(false);
        a.tell = &|e| {
            TOLD.fetch_or(e == Event::Say(SAID.into()), Ordering::Relaxed);
        };
        s.ask(a, "Hi there").unwrap();
        assert_eq!(s.ask(a, "Make twelve files").unwrap(), "Made them.");
        assert!(TOLD.load(Ordering::Relaxed), "the owner is told");
    });
    let sent = m.coded.last().unwrap();
    let asked = text(&sent[1]);
    assert!(
        asked.contains("Make twelve files") && asked.contains("- Hi there"),
        "{asked}"
    );
    assert!(asked.contains("- src/f0.py\n"), "{asked}");
    let most = m
        .coded
        .iter()
        .map(|c| c.iter().map(|m| text(m).len()).sum::<usize>());
    assert!(
        most.max().unwrap() / 4 < 6144,
        "no prompt outgrew the room the node gives it"
    );
}

#[test]
fn auto_reads_without_asking_and_cannot_write() {
    let repo = Repo::new();
    let sandbox = Sandbox::detect(&repo.home());
    if sandbox.kind.is_none() {
        eprintln!("not tested: no working bubblewrap or sandbox-exec on this machine");
        return;
    }
    let run = |c: &str| tool("run", json!({"command": c}));
    let mut m = script(
        &[
            &run("ls src && git log --oneline | head -1"),
            &run("rm -rf src"),
            "done",
        ],
        &[],
    );
    let asked = converse(&repo, &mut m, &[], |s, agent| {
        agent.ws.sandbox = sandbox;
        agent.policy.mode.set(Mode::Auto);
        assert_eq!(s.ask(agent, "look around").unwrap(), "done");
    });
    let asked: Vec<&str> = asked.iter().map(|a| a.0.as_str()).collect();
    assert_eq!(asked, ["rm -rf src"]);
    let shown = json!(m.coded).to_string();
    assert!(
        shown.contains("exit 0") && shown.contains("counts.py"),
        "{shown}"
    );
    assert!(repo.root.join("src/counts.py").exists());
}
