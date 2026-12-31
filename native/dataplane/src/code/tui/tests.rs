// SPDX-License-Identifier: AGPL-3.0-only
//! The screen as text, and what keys and messages do to it.

use super::super::agent::Event;
use super::super::cli::Stop;
use super::super::policy::Mode;
use super::super::sandbox::Kind;
use super::app::{visible, Act, App, Item};
use super::keys::Key;
use super::power::{Machine, Power, Use};
use super::usage::Gpu;
use super::work::{path_of, Do, Ended, Info, Msg, Question, SpecInfo, TaskInfo};
use super::{egg, view};
use crate::bot::policy::Answer;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

struct Tui {
    app: App,
    work: Receiver<Do>,
    now: Instant,
}

fn info() -> Info {
    let task = |id: &str, text: &str, done| TaskInfo {
        id: id.into(),
        text: text.into(),
        done,
    };
    Info {
        root: "/work/band".into(),
        branch: "main".into(),
        specs: vec![SpecInfo {
            name: "band-errors".into(),
            tasks: vec![
                task("1.1", "Tests", true),
                task("1.2", "Count errors", false),
            ],
        }],
        sandbox: Some(Kind::Bwrap),
        test_cmd: Some("pytest -q".into()),
        files: vec![
            "src/band.py".into(),
            "band/x.txt".into(),
            "README.md".into(),
        ],
        ..Info::default()
    }
}

impl Tui {
    fn new() -> Tui {
        let (todo, work) = channel();
        let app = App::new(todo, Stop::new(|| {}).into(), Mode::Autopilot.into());
        let now = Instant::now();
        let mut t = Tui { app, work, now };
        t.hear(Msg::Node(Ok("MiniCPM5 15B".into())));
        t.hear(Msg::Info(Box::new(info())));
        t
    }

    fn hear(&mut self, m: Msg) {
        self.app.hear(m, self.now);
    }

    /// A key, a second after the last.
    fn key(&mut self, k: Key) -> Act {
        self.now += Duration::from_secs(1);
        self.app.key(k, self.now)
    }

    fn typed(&mut self, text: &str) {
        self.key(Key::Paste(text.into()));
    }

    /// Type and send: what the worker is told.
    fn send(&mut self, text: &str) -> Option<Do> {
        self.typed(text);
        self.key(Key::Enter);
        self.work.try_recv().ok()
    }

    fn screen(&mut self, w: usize, h: usize) -> String {
        let s = view::draw(&mut self.app, w, h, 0, self.now).plain();
        assert_eq!(s.lines().count(), h);
        s
    }

    fn ask(&mut self, always: bool) -> Receiver<Answer> {
        let (reply, answer) = channel();
        self.hear(Msg::Ask(Question {
            why: "supervised: each change asks".into(),
            what: "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n".into(),
            diff: true,
            always,
            reply,
        }));
        answer
    }
}

fn step(tool: &str, args: serde_json::Value, out: &str, diff: &str) -> Msg {
    Msg::Event(Event::Step {
        step: 1,
        tool: tool.into(),
        args: args.as_object().unwrap().clone(),
        refused: None,
        error: false,
        out: out.into(),
        diff: diff.into(),
    })
}

fn has(screen: &str, all: &[&str]) {
    for a in all {
        assert!(screen.contains(a), "{a:?} is not in\n{screen}");
    }
}

#[test]
fn it_opens_on_the_egg() {
    let mut t = Tui::new();
    let s = t.screen(120, 36);
    has(
        &s,
        &[
            "Brahma Code  /work/band  on main",
            "● MiniCPM5 15B · private",
        ],
    );
    has(
        &s,
        &["q@@p", egg::CAPTION, "/specs", "› What should we build?"],
    );
    has(&s, &["Enter send  / commands", "edits run"]);
    let low = t.screen(60, 14); // no room for the egg
    has(&low, &["/help", "What should we build?"]);
    assert!(!low.contains("q@@p"));
    has(&t.screen(30, 14), &["Make the window larger."]);
    t.hear(Msg::Node(Err("start it with brahma run".into())));
    has(
        &t.screen(120, 36),
        &["Brahma is not running", "start it with brahma run"],
    );
}

#[test]
fn a_request_runs_and_the_panel_follows() {
    let mut t = Tui::new();
    let asked = t.send("Count the errors");
    assert_eq!(asked, Some(Do::Say("Count the errors".into())));
    has(
        &t.screen(120, 36),
        &[
            "› Count the errors",
            "Reading",
            "│ Spec",
            "▸ 1.2 Count errors",
        ],
    );

    t.hear(Msg::Live(
        false,
        json!({"type": "prefill", "tokens": 1200, "cached": 1000}),
    ));
    t.hear(Msg::Live(
        false,
        json!({"type": "token", "text": "Looking.\n<tool_c"}),
    ));
    let s = t.screen(120, 36);
    has(
        &s,
        &["Looking.", "Writing", "read 1,200 tokens, 1,000 kept"],
    );
    assert!(!s.contains("<tool"), "{s}");
    let change = "--- a/src/band.py\n+++ b/src/band.py\n@@ -9,2 +9,3 @@\n a\n-b\n+c\n+++ d\n";
    t.hear(step("edit", json!({"path": "src/band.py"}), "ok", change));
    t.hear(step("run_tests", json!({}), "exit 0\n31 passed in 1s", ""));
    let s = t.screen(120, 36);
    has(
        &s,
        &[
            "Looking.",
            "✓ Edit src/band.py",
            "+2 -1",
            "   10 - b",
            "   10 + c",
            "   11 + ++ d",
        ],
    );
    has(
        &s,
        &["✓ Tests", "31 passed", "src/band.py                  +2 -1"],
    );
    // a narrow window has no panel
    let narrow = t.screen(80, 36);
    assert!(
        !narrow.contains("Safety") && narrow.contains("✓ Edit"),
        "{narrow}"
    );

    let done = json!({"type": "done", "prompt_tokens": 1500, "new_tokens": 138, "tok_s": 41.7,
                      "context": 16384, "elapsed_s": 75.0});
    t.hear(Msg::Live(false, done));
    t.hear(Msg::Done(Ended::Said(
        "<think>x</think>Errors **count** in `band.py`.".into(),
    )));
    let s = t.screen(120, 36);
    has(
        &s,
        &[
            "Errors count in band.py.",
            "context 10%  42 tok/s",
            "1,638",
            "1 min 15 s",
        ],
    );
    assert!(!s.contains("Writing"));
}

#[test]
fn the_panel_shows_how_fast_the_model_is() {
    let mut t = Tui::new();
    t.send("x");
    has(&t.screen(120, 60), &["Speed", "after the first reply"]);
    t.hear(Msg::Live(
        false,
        json!({"type": "done", "prompt_tokens": 2000, "cached_tokens": 1500, "new_tokens": 138,
               "tok_s": 38.24, "prefill_tok_s": 1249.6, "ttft_ms": 400, "context": 16384}),
    ));
    let rows = |s: &str| -> Vec<String> {
        let words = |l: &str| l.split_whitespace().collect::<Vec<_>>().join(" ");
        s.lines()
            .filter_map(|l| Some(words(l.rsplit_once('│')?.1)))
            .collect()
    };
    let s = rows(&t.screen(120, 60));
    for row in [
        "Prefill 1,250 tok/s",
        "Decode 38.2 tok/s",
        "First token 0.40 s",
        "Prompt 2,000 tokens",
        "From cache 75%",
    ] {
        assert!(s.iter().any(|l| l == row), "{row} is not in {s:#?}");
    }
    // the same model is seen again, then another
    t.hear(Msg::Node(Ok("MiniCPM5 15B".into())));
    assert!(t.app.speed.is_some());
    t.hear(Msg::Node(Ok("Qwen3 Coder 30B".into())));
    assert!(t.app.speed.is_none());
}

#[test]
fn the_power_board_shows_the_machine_and_its_use() {
    let mut t = Tui::new();
    has(&t.screen(120, 36), &["Its power shows here"]);
    let machine = Machine::new(&json!({"cpu_bench_s": 0.015, "disk_read_mb_s": 5100,
        "ram_gb": 48, "gpu": "Apple M4 Max GPU", "accel_mem_gb": 36, "threads": 16,
        "up_mbps": 100, "down_mbps": 944}));
    let now = Use {
        cpu: Some(5.4),
        ram_gb: Some(28.0),
        gpu: Some(Gpu {
            busy: 0.91,
            used_gb: Some(31.0),
            total_gb: None,
            all: true,
        }),
        disk: Some(1.2e9),
        net: Some(3.1e6),
    };
    t.hear(Msg::Power(Some(Power { machine, now })));
    let s = t.screen(130, 36);
    has(
        &s,
        &[
            "⚡ 6.5 of 10",
            "Gold tier",
            "34%",
            "5 of 16 threads",
            "28.0 GB",
            "of 48 GB",
            "91%",
            "31/36 GB, all apps",
            "1.2 GB/s",
            "reads up to 5.1 GB/s",
            "3.1 MB/s",
            "all apps, of 118",
        ],
    );
    // the footer stays over it, and the box over the footer
    let row = |text: &str| s.lines().position(|l| l.contains(text)).unwrap();
    assert_eq!((row("Enter send"), row("This computer")), (31, 33));
    // the narrowest window that has the board still says whose figures they are
    has(
        &t.screen(100, 30),
        &[
            "This computer",
            "Disk  1.2 GB/s",
            "all apps",
            "5/16 threads",
        ],
    );
    // smaller windows have one line, and the smallest none
    let s = t.screen(80, 24);
    let last = "⚡ 6.5  CPU 34%  RAM 28.0 GB  GPU 91%  Disk 1.2 GB/s  Net 3.1 MB/s";
    assert_eq!(s.lines().last().unwrap().trim(), last);
    assert!(!t.screen(80, 16).contains("CPU"));
    // what the system does not say is not made up
    t.hear(Msg::Power(Some(Power::default())));
    has(
        &t.screen(120, 36),
        &["⚡ 0.0 of 10", "No tier", "none here", "–"],
    );
    t.hear(Msg::Power(None));
    has(&t.screen(120, 36), &["Its power shows here"]);
}

#[test]
fn an_answer_is_a_key_pressed_after_the_question() {
    let mut t = Tui::new();
    t.send("x");
    // typing went on when the question came: "y" is not a yes
    t.key(Key::Char('m'));
    let answer = t.ask(false);
    t.now += Duration::from_millis(100);
    t.app.key(Key::Char('y'), t.now);
    assert!(answer.try_recv().is_err());
    has(
        &t.screen(120, 36),
        &[
            "supervised: each change asks",
            "y yes   n no",
            "- old",
            "+ new",
        ],
    );
    t.key(Key::Char('a')); // not offered
    t.key(Key::Enter);
    assert!(answer.try_recv().is_err());
    t.key(Key::Char('y'));
    assert_eq!(answer.try_recv(), Ok(Answer::Yes));
    has(&t.screen(120, 36), &["› my"]);

    let answer = t.ask(true);
    has(&t.screen(120, 36), &["a always for this file"]);
    t.key(Key::Char('a'));
    assert_eq!(answer.try_recv(), Ok(Answer::Always));
    let answer = t.ask(true);
    t.key(Key::Esc);
    assert_eq!(answer.try_recv(), Ok(Answer::No));
    assert!(t.app.doing.as_ref().unwrap().stopping);
    let late = t.ask(true); // it was on its way
    assert_eq!(late.try_recv(), Ok(Answer::No));
    t.hear(Msg::Done(Ended::Stopped));
    has(&t.screen(120, 36), &["Stopped."]);
}

#[test]
fn commands_reach_the_worker() {
    let mut t = Tui::new();
    for (typed, want) in [
        ("/commit Count errors ", Do::Commit("Count errors".into())),
        ("/undo", Do::Undo),
        ("/lint", Do::Lint("band-errors".into())),
        (
            "/open ../other",
            Do::Open(PathBuf::from("/work/band").join("../other"), false),
        ),
        ("/model Qwen3 Coder", Do::Model(Some("Qwen3 Coder".into()))),
        ("/model", Do::Model(None)),
        (
            "/src/band.py is broken",
            Do::Say("/src/band.py is broken".into()),
        ),
    ] {
        assert_eq!(t.send(typed), Some(want), "{typed}");
        t.hear(Msg::Done(Ended::Quiet));
    }
    let Some(Do::Run(run)) = t.send("/run band-errors 1.2") else {
        panic!("no run")
    };
    assert_eq!(
        (run.name.as_str(), run.task.as_deref()),
        ("band-errors", Some("1.2"))
    );
    // what is sent meanwhile waits
    assert_eq!(t.send("next one"), None);
    assert_eq!(t.send("/diff"), None);
    has(&t.screen(120, 36), &["next: next one", "next: /diff"]);
    t.hear(Msg::Done(Ended::Quiet));
    assert_eq!(t.work.try_recv(), Ok(Do::Say("next one".into())));
    t.hear(Msg::Done(Ended::Quiet));
    assert_eq!(t.work.try_recv(), Ok(Do::Diff));
    t.hear(Msg::Done(Ended::Quiet));

    assert_eq!(t.send("/fly"), None);
    has(&t.screen(120, 40), &["There is no command /fly"]);
    assert_eq!(t.send("/new"), None);
    has(&t.screen(120, 40), &["/new needs a name"]);
    assert_eq!(t.send("/clear"), Some(Do::Clear));
    assert!(t.app.items.is_empty());
    t.typed("/quit");
    assert_eq!(t.key(Key::Enter), Act::Quit);
}

#[test]
fn words_are_completed() {
    let mut t = Tui::new();
    t.typed("/co");
    has(&t.screen(120, 36), &["/commit", "test, review and commit"]);
    t.key(Key::Tab);
    assert_eq!(t.app.edit.text(), "/commit ");
    t.app.edit.set("/und");
    t.key(Key::Enter); // it needs nothing more, so it runs
    assert_eq!(t.work.try_recv(), Ok(Do::Undo));
    t.hear(Msg::Done(Ended::Quiet));
    t.typed("/run b");
    has(&t.screen(120, 36), &["band-errors", "1/2 tasks done"]);
    t.app.edit.set("");
    t.typed("look at @band");
    let words: Vec<String> = t.app.offers().into_iter().map(|o| o.word).collect();
    assert_eq!(words, ["src/band.py", "band/x.txt"]); // the file's own name first
    t.key(Key::Down);
    t.key(Key::Enter);
    assert_eq!(t.app.edit.text(), "look at band/x.txt ");
    t.typed("@read");
    t.key(Key::Esc);
    assert!(t.app.offers().is_empty());
    assert_eq!(t.send(""), Some(Do::Say("look at band/x.txt @read".into())));
}

#[test]
fn keys_that_change_the_view() {
    let mut t = Tui::new();
    t.key(Key::BackTab);
    assert_eq!(t.app.mode.get(), Mode::Auto);
    has(&t.screen(120, 36), &["auto"]);
    t.key(Key::BackTab);
    assert_eq!(t.app.mode.get(), Mode::Supervised);
    has(&t.screen(120, 36), &["edits ask"]);
    t.send("/mode");
    t.send("/mode");
    assert_eq!(t.app.mode.get(), Mode::Auto);
    has(
        &t.screen(120, 36),
        &[
            "Edits run. Every command asks.",
            "Auto: edits run, and so do",
        ],
    );
    let long: Vec<String> = (1..=100).map(|n| format!("row {n}")).collect();
    t.app.add(Item::Said(long.join("\n")));
    let s = t.screen(80, 24);
    assert!(s.contains("row 100") && !s.contains("row 1\n"));
    t.key(Key::PageUp);
    let up = t.screen(80, 24);
    assert!(up.contains("more rows") && !up.contains("row 100"), "{up}");
    let first = up.lines().nth(2).unwrap().to_string();
    t.app.add(Item::Note("news".into())); // what is read stays in place
    assert_eq!(t.screen(80, 24).lines().nth(2), Some(first.as_str()));
    for _ in 0..50 {
        t.key(Key::Wheel(3));
    }
    has(&t.screen(80, 24), &["row 1\n"]);
    t.key(Key::Esc);
    has(&t.screen(80, 24), &["news"]);

    assert_eq!(t.key(Key::Ctrl('c')), Act::None);
    has(&t.screen(80, 24), &["Ctrl+C again to leave"]);
    assert_eq!(t.app.key(Key::Ctrl('c'), t.now), Act::Quit);
    assert_eq!(t.key(Key::Ctrl('z')), Act::Suspend);
    t.typed("/mouse");
    assert_eq!(t.key(Key::Enter), Act::Wheel(false));
}

#[test]
fn outside_a_repository_it_offers_projects() {
    let dir = tempfile::tempdir().unwrap();
    let mut t = Tui::new();
    let recent = vec![PathBuf::from("/work/band")];
    t.hear(Msg::Pick(dir.path().into(), recent));
    has(
        &t.screen(120, 36),
        &[
            "not in a git repository",
            "/work/band",
            "Start a repository in",
        ],
    );
    t.key(Key::Enter);
    assert_eq!(t.work.try_recv(), Ok(Do::Open("/work/band".into(), false)));
    t.hear(Msg::Done(Ended::Quiet));
    t.key(Key::Down);
    t.key(Key::Enter);
    assert_eq!(t.work.try_recv(), Ok(Do::Open(dir.path().into(), true)));
    t.hear(Msg::Done(Ended::Failed("no such folder".into())));
    has(&t.screen(120, 36), &["no such folder"]);
    assert_eq!(t.send("sub"), Some(Do::Open(dir.path().join("sub"), false)));
}

#[test]
fn what_a_model_says_cannot_draw() {
    let mut t = Tui::new();
    t.app.add(Item::Said("\u{1b}[2J\u{202e}`\u{1b}[1m`".into()));
    t.hear(step(
        "read_file",
        json!({"path": "a\u{1b}[H\nb"}),
        "x\n",
        "",
    ));
    t.app
        .add(Item::Diff("@@ -1 +1 @@\n-\u{1b}[2J\n+é\n".into()));
    let s = t.screen(120, 36);
    has(&s, &["\\u{1b}[2J", "\\u{202e}", "a\\u{1b}[H b", "1 + é"]);
    let sent = view::draw(&mut t.app, 120, 36, 0, t.now).since(None, true);
    assert_eq!(sent.matches("\u{1b}[2J").count(), 1, "the screen's own");
}

#[test]
fn thoughts_and_calls_are_not_shown() {
    for (text, want) in [
        ("<think>a", ""),
        ("<think>a</think>b", "b"),
        ("a <tool_call>{", "a "),
        ("a <function name=", "a "),
        ("a <tool", "a "),
        ("a <", "a "),
        ("a < b", "a < b"),
        ("<b>x</b>", "<b>x</b>"),
    ] {
        assert_eq!(visible(text), want, "{text}");
    }
}

#[test]
fn a_typed_path() {
    let at = Path::new("/work");
    assert_eq!(path_of(at, " \"x y\" "), PathBuf::from("/work/x y"));
    assert_eq!(path_of(at, "~x"), PathBuf::from("/work/~x"));
    if let Some(home) = crate::chats::user_home() {
        assert_eq!(path_of(at, "~/x"), home.join("x"));
    }
}

#[test]
fn the_check_needs_no_terminal_and_no_node() {
    let home = tempfile::tempdir().unwrap();
    assert_eq!(super::check(home.path()), 0);
}

/// A test run the owner stopped is no result.
#[test]
fn a_stopped_test_run_did_not_fail() {
    let mut t = Tui::new();
    t.send("Run the tests");
    t.hear(Msg::Event(Event::Tests {
        step: 1,
        ok: false,
        passed: None,
        failed: None,
        out: "exit -9\n".into(),
    }));
    let s = t.screen(120, 36);
    has(&s, &["✗ Tests", "stopped", "not run yet"]);
}
