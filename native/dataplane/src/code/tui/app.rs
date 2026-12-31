// SPDX-License-Identifier: AGPL-3.0-only
//! What the screen holds and what each key and message does to it. Nothing here draws (view.rs) or
//! works (work.rs).

use super::super::agent::Event;
use super::super::cli::{Run, Stop};
use super::super::policy::{Live, Mode};
use super::super::scaffold::Start;
use super::edit::Editor;
use super::keys::Key;
use super::power::Power;
use super::view::{self, Shown};
use super::work::{is_repo, path_of, Do, Ended, Info, Msg, Question, SpecInfo};
use crate::bot::policy::Answer;
use crate::plugins::band::test_counts;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A question takes an answer once no key came for this long: what was being typed when it
/// appeared is no answer.
const QUIET: Duration = Duration::from_millis(400);
/// The second Ctrl+C has to come within this.
const TWICE: Duration = Duration::from_secs(3);
/// Offers shown at once.
pub const OFFERS: usize = 8;

/// name, arguments, what it does
pub const COMMANDS: [(&str, &str, &str); 19] = [
    ("help", "", "every command and key"),
    ("specs", "", "the specs and their tasks"),
    (
        "new",
        "NAME [bugfix|quick|design-first]",
        "start a spec from templates",
    ),
    ("lint", "NAME", "check a spec before it runs"),
    (
        "run",
        "NAME [TASK] [all]",
        "do a spec's next task, one commit per task",
    ),
    ("diff", "", "what changed since the last commit"),
    ("test", "", "run the project's tests"),
    ("commit", "[TITLE]", "test, review and commit the changes"),
    ("undo", "", "take back the last request's changes"),
    ("clear", "", "start a new conversation; changes stay"),
    ("mode", "", "edits run, Auto, or edits ask (Shift+Tab)"),
    ("model", "[NAME]", "list the models, or switch"),
    ("init", "", "write the project's steering files"),
    ("status", "", "steering, commands, sandbox and specs"),
    ("open", "PATH", "work in another project"),
    ("mouse", "", "the wheel scrolls, or the mouse selects text"),
    ("stop", "", "stop the work (Esc)"),
    ("exit", "", "leave Brahma Code (Ctrl+C twice)"),
    ("quit", "", "leave Brahma Code"),
];

/// One piece of the conversation.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    You(String),
    Said(String),
    Note(String),
    Bad(String),
    Diff(String),
    /// Say, Step, Tests or Review
    Event(Event),
    Help,
    Specs(Vec<SpecInfo>),
}

/// What the model is at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Phase {
    /// before its first word: it reads the prompt
    Reading,
    Thinking,
    Writing,
    Reviewing,
    /// a tool, the tests or git
    Working,
}

pub struct Doing {
    pub since: Instant,
    pub phase: Phase,
    /// the last prompt's tokens, and how many of them were kept from before
    pub prompt: Option<(u64, u64)>,
    pub stopping: bool,
}

/// Where to work, when it isn't in a repository.
pub struct Pick {
    pub at: PathBuf,
    pub recent: Vec<PathBuf>,
    /// offers to make `at` a repository
    pub make: bool,
    pub on: usize,
}

impl Pick {
    pub fn len(&self) -> usize {
        self.recent.len() + usize::from(self.make)
    }
}

/// What the terminal must do for a key.
#[derive(Debug, PartialEq)]
pub enum Act {
    None,
    Quit,
    Suspend,
    Wheel(bool),
}

/// An offer to complete what is typed: what it puts there, and what it says beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Offer {
    pub word: String,
    pub about: String,
}

/// The speed of one reply, as the node measured it (docs/code.md, "The model's speed").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Speed {
    /// tokens per second: reading the prompt, and writing
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
    /// seconds to the first token
    pub first: Option<f64>,
    /// tokens of the prompt, and those of them the node still held
    pub prompt: u64,
    pub cached: u64,
}

pub struct App {
    pub info: Option<Info>,
    pub pick: Option<Pick>,
    pub items: Vec<Shown>,
    /// the reply that is being written
    pub live: String,
    pub doing: Option<Doing>,
    /// sent while something else was going on
    pub queue: Vec<String>,
    pub question: Option<(Question, Instant)>,
    pub edit: Editor,
    /// the offer picked, and the text it is for when Esc closed the offers
    pub offer: usize,
    closed: Option<String>,
    /// rows scrolled up from the end
    pub scroll: usize,
    /// rows of the conversation shown at once, and rows in all: view.rs sets both
    pub page: usize,
    pub rows: usize,
    pub node: Option<Result<String, String>>,
    pub power: Option<Power>,
    pub mode: Live,
    pub wheel: bool,
    /// the spec worked on
    pub spec: Option<String>,
    /// the last test run: passed, failed
    pub tests: Option<(bool, Option<u64>, Option<u64>)>,
    pub review: Option<&'static str>,
    /// the model's work since the program started
    pub tokens: u64,
    pub seconds: f64,
    /// how fast the last reply was, and the share of the context that is used
    pub speed: Option<Speed>,
    pub context: Option<f64>,
    leaving: Option<Instant>,
    typed: Option<Instant>,
    todo: Sender<Do>,
    stop: Arc<Stop>,
}

impl App {
    pub fn new(todo: Sender<Do>, stop: Arc<Stop>, mode: Live) -> App {
        App {
            info: None,
            pick: None,
            items: Vec::new(),
            live: String::new(),
            doing: None,
            queue: Vec::new(),
            question: None,
            edit: Editor::default(),
            offer: 0,
            closed: None,
            scroll: 0,
            page: 0,
            rows: 0,
            node: None,
            power: None,
            mode,
            wheel: true,
            spec: None,
            tests: None,
            review: None,
            tokens: 0,
            seconds: 0.0,
            speed: None,
            context: None,
            leaving: None,
            typed: None,
            todo,
            stop,
        }
    }

    pub fn add(&mut self, item: Item) {
        self.items.push(Shown::new(item));
    }

    /// Ctrl+C was pressed once.
    pub fn leaving(&self, now: Instant) -> bool {
        self.leaving.is_some_and(|t| now - t < TWICE)
    }

    /// The spec the panel shows: the one worked on, else the first that isn't finished.
    pub fn current(&self) -> Option<&SpecInfo> {
        let specs = &self.info.as_ref()?.specs;
        let named = specs.iter().find(|s| Some(&s.name) == self.spec.as_ref());
        named.or_else(|| specs.iter().find(|s| s.tasks.iter().any(|t| !t.done)))
    }

    /// Hand `todo` to the worker.
    pub fn start(&mut self, todo: Do, now: Instant) {
        self.stop.again();
        self.live.clear();
        let asks = matches!(todo, Do::Say(_));
        self.doing = Some(Doing {
            since: now,
            phase: if asks { Phase::Reading } else { Phase::Working },
            prompt: None,
            stopping: false,
        });
        if self.todo.send(todo).is_err() {
            self.doing = None;
            self.add(Item::Bad(
                "Brahma Code's worker ended: start it again".into(),
            ));
        }
    }

    // -- messages -----------------------------------------------------------------------------------

    pub fn hear(&mut self, m: Msg, now: Instant) {
        match m {
            Msg::Event(e) => self.event(e),
            Msg::Live(review, ev) => self.live(review, &ev),
            Msg::Ask(q) => {
                if self.doing.as_ref().is_some_and(|d| d.stopping) {
                    let _ = q.reply.send(Answer::No);
                    return;
                }
                self.keep_said();
                self.scroll = 0;
                self.question = Some((q, now));
            }
            Msg::Info(info) => {
                if self.info.as_ref().is_some_and(|i| i.root != info.root) {
                    self.items.clear();
                    (self.tests, self.review, self.spec) = (None, None, None);
                }
                self.pick = None;
                self.info = Some(*info);
            }
            Msg::Specs(specs) => {
                if let Some(info) = &mut self.info {
                    info.specs = specs;
                }
            }
            Msg::Pick(at, recent) => {
                let top = at.parent().is_none();
                let home = crate::chats::user_home().is_some_and(|h| h == at);
                self.info = None;
                self.pick = Some(Pick {
                    make: !top && !home && !is_repo(&at),
                    at,
                    recent,
                    on: 0,
                });
            }
            Msg::Node(n) => {
                if self.node.as_ref() != Some(&n) {
                    self.speed = None; // another model's
                }
                self.node = Some(n);
            }
            Msg::Power(p) => self.power = p,
            Msg::Done(e) => self.done(e, now),
            Msg::Keys(_) | Msg::Quit => {} // the loop's
        }
    }

    /// The reply so far, kept in the conversation. A call for a tool follows it.
    fn keep_said(&mut self) {
        let said = visible(&self.live).trim().to_string();
        self.live.clear();
        if !said.is_empty() {
            self.add(Item::Said(said));
        }
    }

    fn event(&mut self, e: Event) {
        self.keep_said();
        if matches!(e, Event::Step { .. }) {
            self.phase(Phase::Reading); // the model reads what came of it
        }
        match &e {
            Event::Step {
                tool,
                out,
                refused: None,
                error: false,
                diff,
                args,
                ..
            } => {
                if tool == "run_tests" && !view::killed(out) {
                    let (passed, failed) = test_counts(out);
                    self.tests = Some((out.starts_with("exit 0\n"), passed, failed));
                }
                if !diff.is_empty() {
                    self.changed(args["path"].as_str().unwrap_or(""), diff);
                }
            }
            Event::Tests {
                ok,
                passed,
                failed,
                out,
                ..
            } if !view::killed(out) => self.tests = Some((*ok, *passed, *failed)),
            Event::Review { verdict, .. } => self.review = Some(verdict),
            _ => {}
        }
        if !matches!(&e, Event::Say(s) if s.trim().is_empty()) {
            self.add(Item::Event(e));
        }
    }

    /// Count a change at once; the worker's own count comes when the request ends.
    fn changed(&mut self, path: &str, diff: &str) {
        self.review = None;
        let (plus, minus) = super::super::tools::counts(diff);
        let Some(info) = &mut self.info else {
            return;
        };
        match info.changed.iter_mut().find(|c| c.0 == path) {
            Some(c) => (c.1, c.2) = (c.1 + plus, c.2 + minus),
            None => info.changed.push((path.into(), plus, minus)),
        }
    }

    fn phase(&mut self, phase: Phase) {
        if let Some(d) = &mut self.doing {
            d.phase = phase;
        }
    }

    fn live(&mut self, review: bool, ev: &Value) {
        let n = |k: &str| ev[k].as_u64().unwrap_or(0);
        match ev["type"].as_str() {
            Some("prefill") => {
                self.live.clear();
                self.phase(if review {
                    Phase::Reviewing
                } else {
                    Phase::Writing
                });
                if let Some(d) = &mut self.doing {
                    d.prompt = Some((n("tokens"), n("cached")));
                }
            }
            Some("token") if review => self.phase(Phase::Reviewing),
            Some("token") => {
                self.live += ev["text"].as_str().unwrap_or("");
                self.phase(if thinks(&self.live) {
                    Phase::Thinking
                } else {
                    Phase::Writing
                });
            }
            Some("done") => {
                let rate = |k: &str| ev[k].as_f64().filter(|r| *r > 0.0);
                self.speed = Some(Speed {
                    prefill: rate("prefill_tok_s"),
                    decode: rate("tok_s"),
                    first: rate("ttft_ms").map(|ms| ms / 1e3),
                    prompt: n("prompt_tokens"),
                    cached: n("cached_tokens"),
                });
                self.tokens += n("prompt_tokens") + n("new_tokens");
                self.seconds += ev["elapsed_s"].as_f64().unwrap_or(0.0);
                if !review {
                    let used = (n("prompt_tokens") + n("new_tokens")) as f64;
                    let all = ev["context"].as_f64().filter(|c| *c > 0.0);
                    self.context = all.map(|c| (used / c).min(1.0));
                }
                self.phase(Phase::Working);
            }
            _ => {}
        }
    }

    fn done(&mut self, e: Ended, now: Instant) {
        match e {
            Ended::Said(text) => {
                self.live.clear();
                let text = visible(&text).trim().to_string();
                self.add(match text.is_empty() {
                    true => Item::Note("The model ended without a word.".into()),
                    false => Item::Said(text),
                });
            }
            Ended::Quiet => {}
            Ended::Note(text) => self.add(Item::Note(text)),
            Ended::Diff(text) => self.add(Item::Diff(text)),
            Ended::Stopped => {
                self.keep_said();
                self.add(Item::Note("Stopped.".into()));
            }
            Ended::Failed(why) => {
                self.keep_said();
                self.add(Item::Bad(why));
            }
        }
        self.doing = None;
        self.live.clear();
        self.question = None;
        while self.doing.is_none() && !self.queue.is_empty() {
            let next = self.queue.remove(0);
            self.send(&next, now);
        }
    }

    // -- keys ---------------------------------------------------------------------------------------

    /// Stop the work, and drop what waits for it.
    pub fn halt(&mut self) {
        self.queue.clear();
        if let Some(d) = &mut self.doing {
            d.stopping = true;
            self.stop.now();
        }
        if let Some((q, _)) = self.question.take() {
            let _ = q.reply.send(Answer::No);
        }
    }

    pub fn key(&mut self, key: Key, now: Instant) -> Act {
        let quiet = self.typed.map_or(true, |t| now - t >= QUIET);
        self.typed = Some(now);
        let left = self.leaving(now);
        self.leaving = None;
        match key {
            Key::Ctrl('c') => {
                if left {
                    return Act::Quit;
                }
                if self.doing.is_some() {
                    self.halt();
                } else {
                    self.edit.set("");
                }
                self.leaving = Some(now);
                return Act::None;
            }
            Key::Ctrl('d') if self.edit.text().is_empty() && self.doing.is_none() => {
                return Act::Quit
            }
            Key::Ctrl('z') => return Act::Suspend,
            Key::Wheel(n) => return self.by(n as isize),
            Key::PageUp => return self.by(self.page.saturating_sub(2).max(1) as isize),
            Key::PageDown => return self.by(-(self.page.saturating_sub(2).max(1) as isize)),
            Key::BackTab => {
                self.switch();
                return Act::None;
            }
            _ => {}
        }
        if let Some((q, since)) = &self.question {
            let ready = quiet && now - *since >= QUIET;
            let answer = match key {
                Key::Esc => {
                    self.halt();
                    return Act::None;
                }
                Key::Char('y' | 'Y') if ready => Some(Answer::Yes),
                Key::Char('a' | 'A') if ready && q.always => Some(Answer::Always),
                Key::Char('n' | 'N') if ready => Some(Answer::No),
                _ => None,
            };
            if let Some(a) = answer {
                let _ = q.reply.send(a);
                self.question = None;
            } else if !ready && key != Key::Enter {
                self.edit.key(&key); // the end of what was being typed
            }
            return Act::None;
        }
        if self.pick.is_some() && self.picks(&key, now) {
            return Act::None;
        }
        let offers = self.offers();
        if let Some(o) = offers.get(self.offer.min(offers.len().saturating_sub(1))) {
            match key {
                Key::Up => {
                    self.offer = self.offer.checked_sub(1).unwrap_or(offers.len() - 1);
                    return Act::None;
                }
                Key::Down => {
                    self.offer = (self.offer + 1) % offers.len();
                    return Act::None;
                }
                Key::Tab => {
                    self.edit.complete(&format!("{} ", o.word));
                    self.offer = 0;
                    return Act::None;
                }
                Key::Enter if self.edit.word().1 != o.word => {
                    self.edit.complete(&format!("{} ", o.word));
                    self.offer = 0;
                    // a command that needs nothing more runs
                    let bare = |c: &&(&str, &str, &str)| self.edit.text().trim()[1..] == *c.0;
                    let command = self.edit.text().starts_with('/')
                        && COMMANDS.iter().find(bare).is_some_and(|c| c.1.is_empty());
                    if !command {
                        return Act::None;
                    }
                }
                Key::Esc => {
                    self.closed = Some(self.edit.text().into());
                    return Act::None;
                }
                _ => {}
            }
        }
        match key {
            Key::Enter => {
                let text = self.edit.take();
                self.scroll = 0;
                return self.send(text.trim(), now);
            }
            Key::Esc if self.doing.is_some() => self.halt(),
            Key::Esc => self.scroll = 0,
            _ => {
                if self.edit.key(&key) {
                    self.offer = 0;
                }
            }
        }
        Act::None
    }

    fn by(&mut self, rows: isize) -> Act {
        let most = self.rows.saturating_sub(self.page);
        self.scroll = self.scroll.saturating_add_signed(rows).min(most);
        Act::None
    }

    fn switch(&mut self) {
        self.mode.set(match self.mode.get() {
            Mode::Autopilot => Mode::Auto,
            Mode::Auto => Mode::Supervised,
            Mode::Supervised => Mode::Autopilot,
        });
    }

    /// A key on the list of projects.
    fn picks(&mut self, key: &Key, now: Instant) -> bool {
        let Some(p) = &mut self.pick else {
            return false;
        };
        let n = p.len();
        let typed = !self.edit.text().trim().is_empty();
        match key {
            Key::Up if n > 0 && !typed => p.on = p.on.checked_sub(1).unwrap_or(n - 1),
            Key::Down if n > 0 && !typed => p.on = (p.on + 1) % n,
            Key::Enter if typed && !self.edit.text().trim_start().starts_with('/') => {
                let to = path_of(&p.at, self.edit.text());
                self.edit.take();
                self.start(Do::Open(to, false), now);
            }
            Key::Enter if !typed => {
                let to = match p.recent.get(p.on) {
                    Some(r) => Do::Open(r.clone(), false),
                    None if p.make => Do::Open(p.at.clone(), true),
                    None => return true,
                };
                self.start(to, now);
            }
            _ => return false,
        }
        true
    }

    /// What can complete the word at the cursor.
    pub fn offers(&self) -> Vec<Offer> {
        let text = self.edit.text();
        if self.closed.as_deref() == Some(text) || self.question.is_some() {
            return Vec::new();
        }
        let (start, word) = self.edit.word();
        let offer = |word: String, about: &str| Offer {
            word,
            about: about.into(),
        };
        if let Some(typed) = word.strip_prefix('/').filter(|_| start == 0) {
            let some = COMMANDS.iter().filter(|c| c.0.starts_with(typed));
            let some = some.map(|(name, args, about)| {
                let sep = if args.is_empty() { "" } else { "  " };
                offer(format!("/{name}"), &format!("{args}{sep}{about}"))
            });
            return some.collect();
        }
        let Some(info) = &self.info else {
            return Vec::new();
        };
        let mut before = text[..start].split_whitespace();
        if matches!(before.next(), Some("/run" | "/lint")) && before.next().is_none() {
            let some = info.specs.iter().filter(|s| s.name.starts_with(word));
            let some = some.map(|s| {
                let done = s.tasks.iter().filter(|t| t.done).count();
                offer(
                    s.name.clone(),
                    &format!("{done}/{} tasks done", s.tasks.len()),
                )
            });
            return some.collect();
        }
        let Some(typed) = word.strip_prefix('@').map(str::to_lowercase) else {
            return Vec::new();
        };
        let mut some: Vec<(bool, usize, &String)> = info
            .files
            .iter()
            .filter_map(|f| {
                let low = f.to_lowercase();
                let at = low.find(&typed)?;
                // a match in the file's own name comes first, then the shorter path
                Some((at < low.rfind('/').map_or(0, |n| n + 1), f.len(), f))
            })
            .collect();
        some.sort_unstable();
        let some = some.into_iter().take(OFFERS * 4);
        some.map(|(_, _, f)| offer(f.clone(), "")).collect()
    }

    // -- commands -----------------------------------------------------------------------------------

    /// What was typed: a command, or a request.
    fn send(&mut self, text: &str, now: Instant) -> Act {
        if text.is_empty() {
            return Act::None;
        }
        let mut words = text.split_whitespace();
        let command = words.next().and_then(|w| w.strip_prefix('/'));
        // a path at the start of a request is no command
        let command = command.filter(|c| !c.contains(['/', '.']));
        let args: Vec<&str> = words.collect();
        // these work while something else goes on
        match (command, &args[..]) {
            (Some("help"), _) => {
                self.add(Item::Help);
                return Act::None;
            }
            (Some("quit" | "exit"), _) => return Act::Quit,
            (Some("mode"), _) => {
                self.switch();
                let says = match self.mode.get() {
                    Mode::Autopilot => "Edits run. Every command asks.",
                    Mode::Auto => {
                        "Auto: edits run, and so do commands that only read or test the project. \
                         Everything else asks. /undo takes back edits."
                    }
                    Mode::Supervised => "Edits ask, and so does every command.",
                };
                self.add(Item::Note(says.into()));
                return Act::None;
            }
            (Some("mouse"), _) => {
                self.wheel = !self.wheel;
                let says = if self.wheel {
                    "The wheel scrolls the conversation. /mouse to select text with the mouse."
                } else {
                    "The mouse selects text. PgUp and PgDn scroll. /mouse for the wheel."
                };
                self.add(Item::Note(says.into()));
                return Act::Wheel(self.wheel);
            }
            (Some("stop"), _) => {
                self.halt();
                return Act::None;
            }
            (Some("specs"), _) => {
                let specs = self.info.as_ref().map(|i| i.specs.clone());
                self.add(Item::Specs(specs.unwrap_or_default()));
                return Act::None;
            }
            _ => {}
        }
        if self.doing.is_some() {
            self.queue.push(text.into());
            return Act::None;
        }
        let at = self.info.as_ref().map(|i| i.root.clone());
        let at = at.or(self.pick.as_ref().map(|p| p.at.clone()));
        let rest = text
            .split_once(char::is_whitespace)
            .map_or("", |t| t.1.trim());
        match command {
            None if self.info.is_none() => {
                self.add(Item::Bad("Open a project first.".into()));
            }
            None => {
                self.add(Item::You(text.into()));
                self.start(Do::Say(text.into()), now);
            }
            Some(c) => {
                match self.command(c, &args, rest, at.as_deref().unwrap_or(Path::new("."))) {
                    Ok(todo) => {
                        self.add(Item::You(text.into()));
                        if todo == Do::Clear {
                            self.items.clear();
                            self.context = None;
                        }
                        self.start(todo, now);
                    }
                    Err(why) => self.add(Item::Bad(why)),
                }
            }
        }
        Act::None
    }

    fn command(&mut self, name: &str, args: &[&str], rest: &str, at: &Path) -> Result<Do, String> {
        let needs = |what: &str| format!("/{name} needs {what}");
        let first = args.first().map(|s| s.to_string());
        let mut spec = || {
            let s = first
                .clone()
                .or_else(|| self.current().map(|s| s.name.clone()));
            self.spec.clone_from(&s);
            s.ok_or(needs("a spec's name (/new starts one)"))
        };
        Ok(match name {
            "new" => {
                let start = match args.get(1).copied() {
                    None => Start::Feature,
                    Some("bugfix") => Start::Bugfix,
                    Some("quick") => Start::Quick,
                    Some("design-first") => Start::DesignFirst,
                    Some(o) => return Err(format!("{o}: bugfix, quick or design-first")),
                };
                let name = first.ok_or(needs("a name"))?;
                self.spec = Some(name.clone());
                Do::New(name, start)
            }
            "lint" => Do::Lint(spec()?),
            "run" => {
                let mut run = Run {
                    name: spec()?,
                    ..Run::default()
                };
                for a in args.iter().skip(1) {
                    match *a {
                        "all" | "--all" => run.all = true,
                        id => run.task = Some(id.into()),
                    }
                }
                Do::Run(run)
            }
            "diff" => Do::Diff,
            "test" => Do::Test,
            "commit" => Do::Commit(rest.into()),
            "undo" => Do::Undo,
            "clear" => Do::Clear,
            "init" => Do::Init,
            "status" => Do::Status,
            "model" => Do::Model(Some(rest.to_string()).filter(|r| !r.is_empty())),
            "open" if rest.is_empty() => return Err(needs("a folder")),
            "open" => Do::Open(path_of(at, rest), false),
            _ => return Err(format!("There is no command /{name}. /help lists them.")),
        })
    }
}

const HIDDEN: [&str; 2] = ["<tool_call>", "<function "];

/// Whether the reply so far is still a thought.
fn thinks(text: &str) -> bool {
    text.rfind("<think>")
        .is_some_and(|n| !text[n..].contains("</think>"))
}

/// The reply as the owner reads it: without its thoughts and its tool calls, or the start of a tag
/// that may become one.
pub fn visible(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(n) = rest.find("<think>") {
        out += &rest[..n];
        rest = match rest[n..].find("</think>") {
            Some(end) => &rest[n + end + "</think>".len()..],
            None => "",
        };
    }
    out += rest;
    for tag in HIDDEN {
        if let Some(n) = out.find(tag) {
            out.truncate(n);
        }
    }
    if let Some(n) = out.rfind('<') {
        let end = &out[n..];
        if HIDDEN
            .iter()
            .chain(&["<think>"])
            .any(|t| t.starts_with(end))
        {
            out.truncate(n);
        }
    }
    out
}
