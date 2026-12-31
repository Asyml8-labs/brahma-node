// SPDX-License-Identifier: AGPL-3.0-only
//! The work behind the screen: one thread holds the project, the conversation and the model, does
//! what it is told in turn, and tells the screen as it goes.

use super::super::agent::{Agent, Event};
use super::super::cli::{self, Job, Node, Run, Stop, STOPPED};
use super::super::paths::{git, git_text, is_secret};
use super::super::policy::{Ask, Live, Policy, EACH_CHANGE};
use super::super::sandbox::{Kind, Sandbox};
use super::super::scaffold::Start;
use super::super::session::Session;
use super::super::tools::Workspace;
use super::super::{spec, steering as steer};
use super::power::Power;
use crate::asknode;
use crate::bot::policy::Answer;
use crate::plugins::Plugins;
use crate::terminal::{plain, Log};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// Files offered after an @.
const FILES: usize = 20_000;
/// Projects remembered.
const RECENT: usize = 12;

/// What the owner asked for.
#[derive(Debug, PartialEq)]
pub enum Do {
    /// work in the project at a path, made a git repository first (true) when it is none
    Open(PathBuf, bool),
    Say(String),
    Commit(String),
    Undo,
    Diff,
    Test,
    Clear,
    Init,
    New(String, Start),
    Lint(String),
    Status,
    Run(Run),
    /// the node's models, or a switch to one
    Model(Option<String>),
}

/// What the screen hears.
pub enum Msg {
    /// bytes from the keyboard; none: the terminal is gone
    Keys(Vec<u8>),
    Event(Event),
    /// an event of the reply that is being written; true: by the reviewer
    Live(bool, Value),
    Ask(Question),
    Info(Box<Info>),
    /// the specs alone, while a run goes on
    Specs(Vec<SpecInfo>),
    /// not in a git repository: the folder, and projects opened before
    Pick(PathBuf, Vec<PathBuf>),
    Done(Ended),
    /// the model that is loaded, or why there is none
    Node(Result<String, String>),
    /// the machine and what Brahma uses of it; none while no node runs
    Power(Option<Power>),
    Quit,
}

/// How a piece of work ended.
#[derive(Debug, PartialEq)]
pub enum Ended {
    Quiet,
    /// the model's last words
    Said(String),
    Note(String),
    Diff(String),
    Stopped,
    Failed(String),
}

/// A question for the owner. The work waits for the answer; with no one left to answer it is a no.
pub struct Question {
    pub why: String,
    /// the change as a diff, or the command
    pub what: String,
    pub diff: bool,
    /// "always" is an answer too
    pub always: bool,
    pub reply: Sender<Answer>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskInfo {
    pub id: String,
    pub text: String,
    pub done: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecInfo {
    pub name: String,
    pub tasks: Vec<TaskInfo>,
}

/// The project as the screen shows it.
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub root: PathBuf,
    pub branch: String,
    pub specs: Vec<SpecInfo>,
    /// changed and not committed: path, lines added and removed
    pub changed: Vec<(String, usize, usize)>,
    pub sandbox: Option<Kind>,
    pub test_cmd: Option<String>,
    pub files: Vec<String>,
}

fn recent_path(home: &Path) -> PathBuf {
    home.join("code").join("projects.json")
}

/// Projects opened before that are still there, the last one first.
pub fn recent(home: &Path) -> Vec<PathBuf> {
    let doc = std::fs::read(recent_path(home)).unwrap_or_default();
    let all: Vec<PathBuf> = serde_json::from_slice(&doc).unwrap_or_default();
    all.into_iter().filter(|p| p.is_dir()).collect()
}

fn remember(home: &Path, root: &Path) -> std::io::Result<()> {
    let mut all = recent(home);
    all.retain(|p| p != root);
    all.insert(0, root.into());
    all.truncate(RECENT);
    crate::auth::write_private(&recent_path(home), json!(all).to_string().as_bytes())
}

pub fn is_repo(root: &Path) -> bool {
    git_text(root, &["rev-parse", "--git-dir"]).is_some()
}

/// The specs and how far each is.
fn specs(home: &Path, root: &Path) -> Vec<SpecInfo> {
    let all = spec::names(root).into_iter().filter_map(|name| {
        let s = spec::load(root, &name).ok()?;
        let done = spec::done(&s, &spec::read_state(home, root, &s));
        let tasks = s.leaves().into_iter().map(|t| TaskInfo {
            id: t.id.clone(),
            text: t.text.clone(),
            done: done.contains(&t.id),
        });
        let tasks = tasks.collect();
        Some(SpecInfo { name, tasks })
    });
    all.collect()
}

fn branch(root: &Path) -> String {
    let name = git_text(root, &["symbolic-ref", "--short", "-q", "HEAD"]);
    let name = name.or_else(|| git_text(root, &["rev-parse", "--short", "HEAD"]));
    name.unwrap_or_default().trim().into()
}

/// The project's files, tracked and new.
fn files(root: &Path) -> Vec<String> {
    let all = git_text(root, &["ls-files", "-z", "-co", "--exclude-standard"]);
    let all = all.unwrap_or_default();
    let all: BTreeSet<&str> = all
        .split('\0')
        .filter(|p| !p.is_empty() && !is_secret(p))
        .collect();
    all.into_iter().take(FILES).map(String::from).collect()
}

/// `~/x`, `~` or a path, from `at`.
pub fn path_of(at: &Path, typed: &str) -> PathBuf {
    let typed = typed.trim().trim_matches(['"', '\'']);
    let rest = typed.strip_prefix('~');
    match rest.filter(|r| r.is_empty() || r.starts_with(['/', '\\'])) {
        Some(rest) => crate::chats::user_home().map_or(PathBuf::from(typed), |h| {
            h.join(rest.trim_start_matches(['/', '\\']))
        }),
        None => at.join(typed),
    }
}

pub struct Worker {
    pub home: PathBuf,
    pub rt: tokio::runtime::Handle,
    pub tx: Sender<Msg>,
    pub stop: Arc<Stop>,
    pub mode: Live,
}

impl Worker {
    fn tell(&self, m: Msg) {
        let _ = self.tx.send(m); // the screen is gone: this thread ends with the program
    }

    fn say(&self, text: &str) {
        // the command line's hints, as commands here
        let text = text.replace("brahma code ", "/");
        self.tell(Msg::Event(Event::Say(text)));
    }

    fn done(&self, r: Result<Ended, String>) {
        self.tell(Msg::Done(r.unwrap_or_else(|why| {
            if why == STOPPED {
                Ended::Stopped
            } else {
                Ended::Failed(why.replace("brahma code ", "/"))
            }
        })));
    }

    /// Do what comes from `rx`, until the screen is gone.
    pub fn run(self, rx: &Receiver<Do>) {
        let mut next = rx.recv().ok();
        while let Some(todo) = next.take() {
            next = match todo {
                Do::Open(path, make) => match self.root(&path, make) {
                    Ok(root) if is_repo(&root) => self.project(root, rx),
                    Ok(root) => {
                        self.tell(Msg::Pick(root, recent(&self.home)));
                        self.done(Ok(Ended::Quiet));
                        rx.recv().ok()
                    }
                    Err(e) => {
                        self.done(Err(e));
                        rx.recv().ok()
                    }
                },
                Do::Model(id) => {
                    self.done(self.model(id));
                    rx.recv().ok()
                }
                _ => {
                    self.done(Err("open a project first".into()));
                    rx.recv().ok()
                }
            };
        }
    }

    fn root(&self, path: &Path, make: bool) -> Result<PathBuf, String> {
        if !path.is_dir() {
            return Err(format!("{}: no such folder", path.display()));
        }
        if make {
            let r = git(path).args(["init", "-q"]).output();
            let r = r.map_err(|e| format!("git: {e}"))?;
            if !r.status.success() {
                return Err(format!("git init: {}", String::from_utf8_lossy(&r.stderr)));
            }
        }
        cli::root_of(path)
    }

    fn model(&self, id: Option<String>) -> Result<Ended, String> {
        let get = asknode::get(&self.home, "/api/models");
        let doc = self.rt.block_on(get)?;
        let all = doc["models"].as_array().cloned().unwrap_or_default();
        let text = |m: &Value, k: &str| m[k].as_str().unwrap_or("").to_string();
        let Some(want) = id else {
            let rows = all.iter().map(|m| {
                let mark = if m["active"] == true { "●" } else { "○" };
                format!("{mark} {}  ({})", text(m, "name"), text(m, "id"))
            });
            let mut out = vec!["The models on this computer:".to_string()];
            out.extend(rows);
            out.push(if doc["can_switch"] == true {
                "Switch with /model and a name. The node restarts for it.".into()
            } else {
                text(&doc, "why_not")
            });
            return Ok(Ended::Note(out.join("\n")));
        };
        let low = want.to_lowercase();
        let is = |m: &&Value| {
            let (id, name) = (text(m, "id").to_lowercase(), text(m, "name").to_lowercase());
            id == low || name == low
        };
        let m = all.iter().find(is);
        let m = m.ok_or(format!(
            "no model {want} on this computer (/model lists them)"
        ))?;
        let body = json!({"id": m["id"]});
        let post = asknode::post(&self.home, "/api/models/switch", &body);
        let said = text(&self.rt.block_on(post)?, "message");
        if !said.is_empty() {
            return Ok(Ended::Note(said)); // it names the linked computers that switch too
        }
        let name = text(m, "name");
        Ok(Ended::Note(format!(
            "Switching to {name}. The node restarts, which takes a moment."
        )))
    }

    /// Asks the owner on the screen.
    fn asker(&self, root: &Path, test_cmd: Option<&str>) -> Ask {
        let (root, tx) = (root.to_path_buf(), self.tx.clone());
        let test_cmd = test_cmd.unwrap_or("").to_string();
        Box::new(move |name, args, why| {
            let (what, diff) = match name {
                "commit" => (plain(args["path"].as_str().unwrap_or("")), false),
                _ => cli::asked(&root, &test_cmd, name, args),
            };
            let (reply, answer) = channel();
            let question = Question {
                why: plain(why),
                what,
                diff,
                always: why == EACH_CHANGE,
                reply,
            };
            let _ = tx.send(Msg::Ask(question));
            answer.recv().unwrap_or(Answer::No)
        })
    }

    /// Work in the project at `root` until another is opened: that request.
    fn project(&self, root: PathBuf, rx: &Receiver<Do>) -> Option<Do> {
        let _ = remember(&self.home, &root); // only the list of recent projects misses it
        let sandbox = Sandbox::detect(&self.home);
        let kind = sandbox.kind;
        let log = Log::new(&self.home, "code");
        let mut lost = false;
        let mut keep = |step| {
            if let (Err(e), false) = (log.add(step), lost) {
                self.say(&format!("this conversation is not logged: {e}"));
                lost = true;
            }
        };
        let live = self.tx.clone();
        let mut node = Node {
            home: self.home.clone(),
            rt: self.rt.clone(),
            live: Arc::new(move |source, ev| {
                let _ = live.send(Msg::Live(source == "review", ev.clone()));
            }),
            stop: self.stop.clone(),
        };
        let mut runs = node.clone(); // a spec's tasks have an agent of their own
        let tell = |e| self.tell(Msg::Event(e));
        let mut policy = Policy::new(root.clone(), self.asker(&root, None), self.mode.clone());
        policy.sandboxed = kind.is_some();
        let mut agent = Agent {
            items: Vec::new(),
            plugins: Plugins::from_env(&self.home),
            policy,
            ws: Workspace::new(root.clone(), None, sandbox.clone()),
            model: &mut node,
            log: &mut keep,
            tell: &tell,
            done: Value::Null,
        };
        let mut session = Session::default();
        let mut first = true;
        loop {
            let todo = if first { None } else { Some(rx.recv().ok()?) };
            if matches!(todo, Some(Do::Open(..))) {
                return todo;
            }
            // the owner may have edited the steering meanwhile
            let read = cli::steering(&root).map(|items| {
                let test_cmd = steer::command(&items, "test");
                agent.policy.protected = steer::protected(&items);
                agent.policy.ask = self.asker(&root, test_cmd.as_deref());
                agent.policy.test_cmd.clone_from(&test_cmd);
                agent.ws.test_cmd = test_cmd;
                agent.items = items;
            });
            let ended = match (read, todo) {
                (Err(e), _) => Err(e),
                (_, None) => Ok(Ended::Quiet),
                (_, Some(todo)) => {
                    let sandbox = sandbox.clone();
                    self.one(&root, todo, &mut agent, &mut session, &mut runs, sandbox)
                }
            };
            self.tell(Msg::Info(Box::new(Info {
                branch: branch(&root),
                specs: specs(&self.home, &root),
                changed: session.changes(&root),
                sandbox: kind,
                test_cmd: agent.ws.test_cmd.clone(),
                files: files(&root),
                root: root.clone(),
            })));
            self.done(ended);
            first = false;
        }
    }

    fn one(
        &self,
        root: &Path,
        todo: Do,
        agent: &mut Agent<Node>,
        session: &mut Session,
        runs: &mut Node,
        sandbox: Sandbox,
    ) -> Result<Ended, String> {
        let say = |s: &str| self.say(s);
        match todo {
            Do::Say(text) => session.ask(agent, &text).map(Ended::Said),
            Do::Commit(title) => Ok(match session.commit(agent, &title)? {
                Ok(id) => {
                    let id: String = id.chars().take(10).collect();
                    Ended::Note(format!("Committed {id} on {}.", branch(root)))
                }
                Err(why) => Ended::Failed(why),
            }),
            Do::Undo => {
                let paths = session.undo(agent)?;
                Ok(Ended::Note(format!("Undone: {}", paths.join(", "))))
            }
            Do::Diff => {
                let diff = session.diff(agent)?;
                Ok(match diff.is_empty() {
                    true => Ended::Note("Nothing has changed since the last commit.".into()),
                    false => Ended::Diff(diff),
                })
            }
            Do::Test => {
                let ran = agent.tests(0, &[], &mut session.band)?;
                ran.map(|_| Ended::Quiet)
            }
            Do::Clear => {
                session.clear();
                Ok(Ended::Quiet)
            }
            Do::Init => cli::init(root, &say).map(|_| Ended::Quiet),
            Do::New(name, start) => cli::new(root, &name, start, &say).map(|_| Ended::Quiet),
            Do::Lint(name) => cli::lint(root, &name, &say).map(|_| Ended::Quiet),
            Do::Status => cli::status(&self.home, root, &say).map(|_| Ended::Quiet),
            Do::Run(args) => {
                let mut job = Job::new(root.to_path_buf(), args)?;
                job.mode = self.mode.clone();
                let ask = self.asker(root, Some(&job.test_cmd));
                let tell = |e: Event| {
                    let Event::Say(text) = &e else {
                        return self.tell(Msg::Event(e));
                    };
                    self.say(text);
                    self.tell(Msg::Specs(specs(&self.home, root)));
                };
                let log = &mut *agent.log;
                job.run(&self.home, sandbox, ask, runs, log, &tell)?;
                Ok(Ended::Quiet)
            }
            Do::Model(id) => self.model(id),
            Do::Open(..) => Ok(Ended::Quiet), // `project` handles it
        }
    }
}
