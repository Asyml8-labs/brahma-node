// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma code ...` (docs/code.md). The `brahma` command checks the arguments and runs this program
//! with them (brahma/cli.py).
//!
//!   (none), open                        the full-screen interface (tui/)
//!   check                               whether it can open here, without opening it
//!   init                                foundation steering read from the repository
//!   new NAME [--bugfix|--quick|--design-first]
//!   lint NAME                           EARS, numbering, vague words, untested criteria
//!   status                              specs, tasks, steering, commands, sandbox
//!   run NAME [TASK] [--all] [--supervised] [--allow-path GLOB]...

use super::agent::{Agent, Event, Model};
use super::paths::{git_text, real};
use super::policy::{self, Ask, Mode, Policy};
use super::runner::Runner;
use super::sandbox::{self, Sandbox};
use super::scaffold::Start;
use super::spec::{self, Spec, Task};
use super::steering::{self as steer, Steering};
use super::tools::{preview, Workspace};
use super::{ears, scaffold, tui};
use crate::asknode::{self, Ask as Question, Reply};
use crate::chatapi::pyjson::{cut, dumps};
use crate::plugins::Plugins;
use crate::terminal::{self, plain, Log};
use crate::toolcalls;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub(super) const REPLY_TOKENS: u64 = 2048;
const REVIEW_TOKENS: u64 = 4096;
/// One model call: a CPU node reading a long prompt for the first time is slow.
const STEP: Duration = Duration::from_secs(1800);
/// Lines of a change shown with the question about it.
const PREVIEW: usize = 80;

fn say(text: &str) {
    println!("{}", plain(text));
}

/// Where a command's lines go: the terminal, or the full-screen interface.
pub(super) type Say<'a> = &'a dyn Fn(&str);

/// What `run` was asked to do.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Run {
    pub name: String,
    pub task: Option<String>,
    pub all: bool,
    pub supervised: bool,
    pub allow: Vec<String>,
}

#[derive(Debug, PartialEq)]
enum Cmd {
    Open,
    Check,
    Init,
    New(String, Start),
    Lint(String),
    Status,
    Run(Run),
}

/// The command, and --repo.
fn parse(args: &[String]) -> Result<(Cmd, PathBuf), String> {
    let (mut repo, mut start, mut run) = (PathBuf::from("."), Start::Feature, Run::default());
    let mut words = Vec::new();
    let mut it = args.iter().peekable();
    // no command: the full-screen interface
    let command = it.next_if(|a| !a.starts_with('-'));
    let command = command.map_or("open", String::as_str);
    while let Some(k) = it.next() {
        let mut value = || it.next().ok_or(format!("{k} needs a value"));
        match (command, k.as_str()) {
            (_, "--repo") => repo = value()?.into(),
            ("new", "--bugfix") => start = Start::Bugfix,
            ("new", "--quick") => start = Start::Quick,
            ("new", "--design-first") => start = Start::DesignFirst,
            ("run", "--all") => run.all = true,
            ("run", "--autopilot") => run.supervised = false,
            ("run", "--supervised") => run.supervised = true,
            ("run", "--allow-path") => run.allow.push(value()?.clone()),
            (_, o) if o.starts_with('-') => return Err(format!("no option {o}")),
            _ => words.push(k.clone()),
        }
    }
    let mut words = words.into_iter();
    let mut name = || words.next().ok_or("a spec name is needed".to_string());
    let cmd = match command {
        "open" => Cmd::Open,
        "check" => Cmd::Check,
        "init" => Cmd::Init,
        "status" => Cmd::Status,
        "new" => Cmd::New(name()?, start),
        "lint" => Cmd::Lint(name()?),
        "run" => {
            run.name = name()?;
            run.task = words.next();
            Cmd::Run(run)
        }
        _ => return Err("brahma code: open, init, new, lint, status, run or check".into()),
    };
    match words.next() {
        Some(w) => Err(format!("{w}: not expected here")),
        None => Ok((cmd, repo)),
    }
}

/// `code COMMAND ...`: the exit status.
pub fn main(home: &Path, args: &[String]) -> i32 {
    let (cmd, repo) = match parse(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    match cmd {
        Cmd::Open => return tui::open(home, &repo),
        Cmd::Check => return tui::check(home),
        _ => {}
    }
    let done = root_of(&repo).and_then(|root| match cmd {
        Cmd::Init => init(&root, &say),
        Cmd::New(name, start) => new(&root, &name, start, &say),
        Cmd::Lint(name) => lint(&root, &name, &say),
        Cmd::Status => status(home, &root, &say),
        Cmd::Run(a) => run(home, root, a),
        Cmd::Open | Cmd::Check => Ok(0), // above
    });
    done.unwrap_or_else(|e| {
        eprintln!("{}", plain(&e));
        1
    })
}

/// The project: the top of the git repository `path` is in, or `path` itself.
pub(super) fn root_of(path: &Path) -> Result<PathBuf, String> {
    let top = git_text(path, &["rev-parse", "--show-toplevel"]);
    let top = top.map_or(path.to_path_buf(), |t| {
        PathBuf::from(t.trim_end_matches(['\r', '\n']))
    });
    real(&top).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn steering(root: &Path) -> Result<Vec<Steering>, String> {
    steer::load(root).map_err(|e| format!("steering: {e}"))
}

pub(super) fn init(root: &Path, say: Say) -> Result<i32, String> {
    let written = scaffold::init(root)?;
    for p in &written {
        say(&format!("wrote {p}"));
    }
    say(if written.is_empty() {
        "the foundation steering files exist already; nothing written"
    } else {
        "Read them and fix what the repository couldn't tell (each says what to add)."
    });
    Ok(0)
}

pub(super) fn new(root: &Path, name: &str, start: Start, say: Say) -> Result<i32, String> {
    let files = scaffold::new(root, name, start)?;
    for p in &files {
        say(&format!("wrote {p}"));
    }
    let first = files.first().and_then(|f| f.rsplit('/').next());
    say(&format!(
        "Fill in the templates (start with {}), then: brahma code lint {name}",
        first.unwrap_or("")
    ));
    Ok(0)
}

/// The spec's folder as its findings show it.
fn folder(root: &Path, spec: &Spec) -> String {
    let rel = spec.dir.strip_prefix(root).unwrap_or(&spec.dir);
    rel.to_string_lossy().replace('\\', "/")
}

pub(super) fn lint(root: &Path, name: &str, say: Say) -> Result<i32, String> {
    let s = spec::load(root, name)?;
    let found = ears::lint(&s);
    let dir = folder(root, &s);
    for f in &found {
        say(&f.line(&dir));
    }
    let errors = ears::errors(&found).len();
    if found.is_empty() {
        say(&format!("{name}: no findings"));
    } else {
        let warnings = found.len() - errors;
        say(&format!("{name}: {errors} errors, {warnings} warnings"));
    }
    Ok(i32::from(errors > 0))
}

pub(super) fn status(home: &Path, root: &Path, say: Say) -> Result<i32, String> {
    let items = steering(root)?;
    say(&format!(
        "steering: {}",
        match steer::folder(root) {
            Some((dir, true)) => format!("{dir} (read-only)"),
            Some((dir, false)) => dir.into(),
            None => "none (brahma code init)".into(),
        }
    ));
    for mode in steer::Mode::ALL {
        let paths = items.iter().filter(|s| s.inclusion == mode);
        let paths: Vec<&str> = paths.map(|s| s.path.as_str()).collect();
        if !paths.is_empty() {
            say(&format!("  {}: {}", mode.name(), paths.join(", ")));
        }
    }
    for p in steer::check_all(&items) {
        say(&format!("  over budget: {p}"));
    }
    let test = steer::command(&items, "test");
    let lint = steer::command(&items, "lint").map(|c| format!(", lint {c}"));
    say(&format!(
        "commands: test {}{}",
        test.unwrap_or("(none: add `- test: `cmd`` to tech.md)".into()),
        lint.unwrap_or_default()
    ));
    let kind = Sandbox::detect(home).kind.map(sandbox::Kind::name);
    say(&format!(
        "sandbox: {}",
        kind.unwrap_or("none on this machine (Run-tier tools ask every time)")
    ));
    for name in spec::names(root) {
        let s = spec::load(root, &name)?;
        let state = spec::read_state(home, root, &s);
        let next = spec::next_tasks(&s, &state);
        let next = next.first().map(|t| format!(", next {} {}", t.id, t.text));
        let found = ears::lint(&s);
        let errors = ears::errors(&found).len();
        say(&format!(
            "spec {name} ({}{}): {}/{} tasks done{}; lint {errors} errors, {} warnings",
            s.kind().name(),
            if s.kiro { ", .kiro, read-only" } else { "" },
            spec::done(&s, &state).len(),
            s.leaves().len(),
            next.unwrap_or_default(),
            found.len() - errors
        ));
        for (id, info) in &state {
            let get = |k: &str| info[k].as_str().unwrap_or("");
            let mut line = format!("  {id}: {}", get("status"));
            if !get("commit").is_empty() {
                line += &format!(" {}", cut(get("commit"), 10));
            }
            if !get("review").is_empty() {
                line += &format!(", review {}", get("review"));
            }
            say(&line);
        }
    }
    Ok(0)
}

// -- run ---------------------------------------------------------------------------------------------

type Live = dyn Fn(&str, &Value) + Send + Sync;

/// This machine's node, in private mode.
#[derive(Clone)]
pub(super) struct Node {
    pub home: PathBuf,
    pub rt: tokio::runtime::Handle,
    /// gets who asked ("code" or "review") and each event of the reply as it comes
    pub live: Arc<Live>,
    pub stop: Arc<Stop>,
}

/// The owner's Stop. It holds until `again`: no model call starts, and the one that runs is hung up
/// on, which ends its work on the node.
pub(super) struct Stop {
    /// ends the command that runs, which this whole process has one of
    kill: fn(),
    asked: AtomicBool,
    wake: tokio::sync::Notify,
}

pub(super) const STOPPED: &str = "stopped";

impl Default for Stop {
    fn default() -> Stop {
        Stop::new(sandbox::stop)
    }
}

impl Stop {
    pub fn new(kill: fn()) -> Stop {
        Stop {
            kill,
            asked: AtomicBool::default(),
            wake: tokio::sync::Notify::default(),
        }
    }

    pub fn now(&self) {
        self.asked.store(true, Ordering::SeqCst);
        self.wake.notify_waiters();
        (self.kill)();
    }

    pub fn again(&self) {
        self.asked.store(false, Ordering::SeqCst);
    }

    pub fn asked(&self) -> bool {
        self.asked.load(Ordering::SeqCst)
    }

    async fn wait(&self) {
        let woken = self.wake.notified();
        tokio::pin!(woken);
        woken.as_mut().enable(); // a stop between the look and the wait is seen too
        if !self.asked() {
            woken.await;
        }
    }
}

impl Node {
    fn ask(&self, ask: &Question) -> Result<Reply, String> {
        let live = |ev: &Value| (self.live)(ask.source, ev);
        self.rt.block_on(async {
            tokio::select! {
                biased;
                () = self.stop.wait() => Err(STOPPED.into()),
                r = asknode::chat_live(&self.home, ask, &live) => r,
            }
        })
    }
}

impl Model for Node {
    fn code(&mut self, messages: &[Value], tools: &[Value]) -> Result<Reply, String> {
        self.ask(&Question {
            messages: messages.to_vec(),
            effort: None,
            max_new: Some(REPLY_TOKENS),
            tools: tools.to_vec(),
            stop: &[toolcalls::CLOSE],
            source: "code",
            timeout: STEP,
        })
    }

    fn review(&mut self, messages: &[Value]) -> Result<Reply, String> {
        self.ask(&Question {
            messages: messages.to_vec(),
            effort: Some("high"),
            max_new: Some(REVIEW_TOKENS),
            tools: Vec::new(),
            stop: &[],
            source: "review",
            timeout: STEP,
        })
    }
}

/// What a question is about: the change as a diff (true), or the command.
pub(super) fn asked(
    root: &Path,
    test_cmd: &str,
    name: &str,
    args: &serde_json::Map<String, Value>,
) -> (String, bool) {
    let diff = plain(&preview(root, name, args));
    if !diff.is_empty() {
        return (diff, true);
    }
    let what = match (name, args.get("command").and_then(Value::as_str)) {
        ("run", Some(cmd)) => plain(cmd),
        ("run_tests", _) => {
            let paths = args.get("paths").and_then(Value::as_array);
            let paths = paths.into_iter().flatten().filter_map(Value::as_str);
            let words: Vec<&str> = [test_cmd].into_iter().chain(paths).collect();
            plain(&words.join(" "))
        }
        _ => match args.get("path").and_then(Value::as_str) {
            Some(path) => format!("{name} {} (no difference to show)", plain(path)),
            None => format!("{name} {}", dumps(&Value::Object(args.clone()))),
        },
    };
    (what, false)
}

/// What a question shows: why it asks, and the change or the command.
fn shown(
    root: &Path,
    test_cmd: &str,
    name: &str,
    args: &serde_json::Map<String, Value>,
    why: &str,
) -> String {
    let mut out = format!("\n  {}\n", plain(why));
    let (what, diff) = asked(root, test_cmd, name, args);
    if !diff {
        return out + &format!("    {}\n", what.replace('\n', "\n    "));
    }
    for line in what.lines().take(PREVIEW) {
        out += &format!("    {line}\n");
    }
    let more = what.lines().count().saturating_sub(PREVIEW);
    if more > 0 {
        out += &format!("    [{more} more lines]\n");
    }
    out
}

fn ask_terminal(root: PathBuf, test_cmd: String) -> Ask {
    Box::new(move |name, args, why| {
        let shown = shown(&root, &test_cmd, name, args, why);
        terminal::ask(&format!(
            "{shown}  Allow? [y]es / [a]lways for this path / [n]o: "
        ))
    })
}

/// What a run needs, read and checked before the model is asked anything.
pub(super) struct Job {
    pub root: PathBuf,
    pub spec: Spec,
    pub items: Vec<Steering>,
    pub test_cmd: String,
    pub args: Run,
    pub mode: policy::Live,
}

impl Job {
    pub fn new(root: PathBuf, args: Run) -> Result<Job, String> {
        let spec = spec::load(&root, &args.name)?;
        let found = ears::lint(&spec);
        let dir = folder(&root, &spec);
        let errors = ears::errors(&found).into_iter().take(20);
        let errors: Vec<String> = errors.map(|f| f.line(&dir)).collect();
        if !errors.is_empty() {
            return Err(format!(
                "fix the spec first (brahma code lint {}):\n{}",
                args.name,
                errors.join("\n")
            ));
        }
        let items = steering(&root)?;
        let test_cmd = steer::command(&items, "test").ok_or(
            "tech.md names no test command: add a line `- test: `<command>`` (brahma code init \
             writes one)",
        )?;
        let mode = if args.supervised {
            Mode::Supervised
        } else {
            Mode::Autopilot
        };
        Ok(Job {
            root,
            spec,
            items,
            test_cmd,
            mode: mode.into(),
            args,
        })
    }

    /// The tasks this run does.
    fn tasks(&self, home: &Path) -> Result<Vec<&Task>, String> {
        if let Some(id) = &self.args.task {
            let t = self.spec.task(id)?;
            if !self.spec.leaves().iter().any(|l| l.id == t.id) {
                return Err(format!("task {id} has sub-tasks: run those"));
            }
            return Ok(vec![t]);
        }
        let state = spec::read_state(home, &self.root, &self.spec);
        let mut todo = spec::next_tasks(&self.spec, &state);
        if todo.is_empty() {
            return Err(format!("{}: every task is done", self.spec.name));
        }
        if !self.args.all {
            todo.truncate(1);
        }
        Ok(todo)
    }

    /// Do them: the exit status.
    pub fn run(
        &self,
        home: &Path,
        sandbox: Sandbox,
        ask: Ask,
        model: &mut impl Model,
        log: &mut dyn FnMut(Value),
        tell: &dyn Fn(Event),
    ) -> Result<i32, String> {
        let say = |text: &str| tell(Event::Say(text.into()));
        let todo = self.tasks(home)?;
        let mut policy = Policy::new(self.root.clone(), ask, self.mode.clone());
        policy.protected = steer::protected(&self.items);
        policy.test_cmd = Some(self.test_cmd.clone());
        policy.sandboxed = sandbox.kind.is_some();
        policy.allowed = self.args.allow.clone();
        let plugins = Plugins::from_env(home);
        let price = plugins.state().hosted_price();
        let test_cmd = Some(self.test_cmd.clone());
        let name = &self.spec.name;
        let mut runner = Runner {
            spec: &self.spec,
            agent: Agent {
                items: self.items.clone(),
                plugins,
                policy,
                ws: Workspace::new(self.root.clone(), test_cmd, sandbox),
                model,
                log,
                tell,
                done: Value::Null,
            },
        };
        let branch = runner.prepare()?;
        let mode = self.mode.get().name();
        say(&format!(
            "Brahma Code: spec {name}, {mode}, on branch {branch}"
        ));
        let mut status = 0;
        for t in todo {
            let state = spec::read_state(home, &self.root, &self.spec);
            let waits = spec::waiting(&self.spec, &state, t);
            if !waits.is_empty() {
                let waits = waits.join(", ");
                say(&format!("task {} waits for {waits}: skipped", t.id));
                status = 1; // a task that can't start is not a successful run
                continue;
            }
            say(&format!("\ntask {}: {}", t.id, t.text));
            let r = runner.run_task(t)?;
            let done = r.commit.is_some();
            let info = json!({
                "status": if done { "done" } else { "stopped" },
                "commit": r.commit,
                "review": done.then_some("Ship"),
                "tests": {"passed": r.band.passed, "failed": r.band.failed, "ok": r.band.tests_ok},
                "model": runner.agent.done["node"],
                "tokens": r.band.tokens(),
                "protected": r.protected,
            });
            let kept = spec::record(home, &self.root, &self.spec, &t.id, info);
            say(&r.band.line(price));
            let Some(commit) = r.commit else {
                say(&format!(
                    "task {} stopped: {}\nIts changes are left uncommitted for you to look at (git \
                     diff HEAD).",
                    t.id, r.message
                ));
                return Ok(1);
            };
            let short = cut(&commit, 10);
            say(&format!(
                "task {} committed {short} (review Ship): git show {short}",
                t.id
            ));
            if !r.protected.is_empty() {
                let paths = r.protected.join(", ");
                say(&format!("  protected paths changed: {paths}"));
            }
            kept?;
        }
        Ok(status)
    }
}

fn run(home: &Path, root: PathBuf, args: Run) -> Result<i32, String> {
    let job = Job::new(root, args)?;
    let sandbox = Sandbox::detect(home);
    if sandbox.kind.is_none() {
        say(
            "No sandbox on this machine (bubblewrap on Linux, sandbox-exec on macOS): every test run \
             asks first.",
        );
    }
    let rt = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
    let log = Arc::new(Log::new(home, "code"));
    let work = {
        let (home, log) = (home.to_path_buf(), log.clone());
        let mut node = Node {
            home: home.clone(),
            rt: rt.handle().clone(),
            live: Arc::new(|_, _| {}),
            stop: Arc::default(),
        };
        rt.spawn_blocking(move || {
            let mut lost = false;
            let mut keep = |step| {
                if let (Err(e), false) = (log.add(step), lost) {
                    eprintln!("this step was not logged: {e}");
                    lost = true;
                }
            };
            let ask = ask_terminal(job.root.clone(), job.test_cmd.clone());
            job.run(&home, sandbox, ask, &mut node, &mut keep, &|e: Event| {
                say(&e.line())
            })
        })
    };
    let done = rt.block_on(async {
        tokio::select! {
            r = work => r.unwrap_or_else(|e| Err(e.to_string())),
            _ = tokio::signal::ctrl_c() => {
                sandbox::stop();
                Err("\nstopped".into())
            }
        }
    });
    rt.shutdown_background(); // a question left open by Ctrl-C is not waited for
    log.say_where();
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arguments() {
        let parse = |a: &[&str]| parse(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let want = Run {
            name: "s".into(),
            task: Some("1.2".into()),
            supervised: true,
            allow: vec!["src/".into(), "-x".into()],
            ..Run::default()
        };
        let run = [
            "run",
            "s",
            "1.2",
            "--supervised",
            "--allow-path",
            "src/",
            "--allow-path",
            "-x",
            "--repo",
            "r",
        ];
        assert_eq!(parse(&run), Ok((Cmd::Run(want), "r".into())));
        let run = Run {
            name: "s".into(),
            ..Run::default()
        };
        assert_eq!(
            parse(&["run", "s", "--autopilot"]),
            Ok((Cmd::Run(run), ".".into()))
        );
        let new = Cmd::New("s".into(), Start::Bugfix);
        assert_eq!(parse(&["new", "s", "--bugfix"]), Ok((new, ".".into())));
        assert_eq!(parse(&["status"]), Ok((Cmd::Status, ".".into())));
        assert_eq!(parse(&[]), Ok((Cmd::Open, ".".into())));
        assert_eq!(parse(&["--repo", "r"]), Ok((Cmd::Open, "r".into())));
        assert_eq!(parse(&["check"]), Ok((Cmd::Check, ".".into())));
        for bad in [
            &["fly"][..],
            &["open", "x"],
            &["run"],
            &["init", "x"],
            &["lint", "s", "--all"],
            &["run", "s", "--allow-path"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_question_shows_the_change_or_the_command() {
        let dir = tempfile::tempdir().unwrap();
        let ask = |name: &str, args: Value| {
            shown(
                dir.path(),
                "pytest -q",
                name,
                args.as_object().unwrap(),
                "why\u{1b}",
            )
        };
        let text: String = (0..100).map(|n| format!("line {n}\n")).collect();
        let q = ask("create", json!({"path": "a.txt", "content": text}));
        assert!(
            q.starts_with("\n  why\\u{1b}\n    --- a/a.txt\n    +++ b/a.txt\n"),
            "{q}"
        );
        assert!(
            q.contains("    +line 0\n") && q.ends_with("    [23 more lines]\n"),
            "{q}"
        );
        let q = ask(
            "create",
            json!({"path": "a.txt", "content": "\u{1b}[2J\u{202e}"}),
        );
        assert!(q.contains("+\\u{1b}[2J\\u{202e}"), "{q}");
        let q = ask("run_tests", json!({"paths": ["a.py", "b"]}));
        assert!(q.ends_with("    pytest -q a.py b\n"));
        assert!(ask("run", json!({"command": "make\nrm x"})).ends_with("    make\n    rm x\n"));
        let q = ask("delete", json!({"path": "gone"}));
        assert!(
            q.ends_with("    delete gone (no difference to show)\n"),
            "{q}"
        );
    }
}
