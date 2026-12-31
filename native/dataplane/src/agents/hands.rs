// SPDX-License-Identifier: AGPL-3.0-only
//! The computer's other apps as tools for an agent (docs/computer-use.md).
//!
//! brahma-hands (native/hands) reads the screen and presses, types and scrolls. This starts it for
//! a run, and asks the owner before each thing it does: `Hands::may` is the one gate, for Brahma's
//! own agent (tools.rs) and for Hermes and OpenCode (outside.rs), so no agent can go round it.
//!
//! While a run uses the computer there is a file run/computer.json. The desktop app shows its
//! notice for as long as the file is fresh, and asks for a stop by making run/computer.stop.

use super::COMPUTER;
use super::{held, permit, switched_on, Args, Choice, Halt, Miss, Owner, Question, Stop, Tool};
use crate::auth::local::run_dir;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime};

const EXE: &str = if cfg!(windows) {
    "brahma-hands.exe"
} else {
    "brahma-hands"
};
/// One request: an app that hangs can hold a reply back.
const ANSWER: Duration = Duration::from_secs(60);
/// How often the stop file and the switch are looked at.
const LOOK: Duration = Duration::from_millis(100);
/// How often the notice's file is touched.
const FRESH: Duration = Duration::from_secs(1);
const IN_USE: &str = "Another chat is using this computer's apps now. Try again when it is done.";
const OFF: &str = "Computer use is off. The owner turns it on in Settings, Tools and agents.";
const ENDED: &str = "The part of Brahma that uses other apps ended.";

/// How a program finds the owner's desktop on Linux. Only brahma-hands is given these: a command
/// an agent runs is not (`base_env`).
const DESKTOP_ENV: [&str; 10] = [
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "AT_SPI_BUS_ADDRESS",
    "XDG_SESSION_TYPE",
    "XDG_CURRENT_DESKTOP",
    "XDG_DATA_DIRS",
    "XDG_DATA_HOME",
];

/// One run at a time has the keyboard and the pointer.
static USING: AtomicBool = AtomicBool::new(false);

/// What the system lets Brahma do, as `ready` answers. macOS has a question of its own for each.
const CONTROL: &str = "control";
const PICTURES: &str = "pictures";
/// The system's questions that were shown since Brahma started. Settings can show them again.
static ASKED: Mutex<Vec<&str>> = Mutex::new(Vec::new());

const PICTURE: &str = "picture_of_app";

/// What brahma-hands' `plan` takes. They are here so that a run that uses no app starts nothing.
static APP_TOOLS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    let s = json!({"type": "string"});
    let tool = |name: &str, about: &str, props: Value, required: &[&str]| Tool {
        name: name.into(),
        description: about.into(),
        input_schema: json!({"type": "object", "properties": props, "required": required}),
    };
    vec![
        tool(
            "list_apps",
            "List the apps that are open on this computer.",
            json!({}),
            &[],
        ),
        tool(
            "open_app",
            "Open an app by its name.",
            json!({"name": s}),
            &["name"],
        ),
        tool(
            "look_at_app",
            "Read what an open app shows, as lines with a ref such as e12. Use find to see only \
             lines with those words.",
            json!({"app": s, "find": s}),
            &["app"],
        ),
        tool(
            "press",
            "Press a button, link or item of an app by its ref.",
            json!({"app": s, "ref": s, "how": {"type": "string", "enum": ["once", "twice", "right"]}}),
            &["app", "ref"],
        ),
        tool(
            "type_text",
            "Type text into a field of an app by its ref. replace clears the field first.",
            json!({"app": s, "ref": s, "text": s, "replace": {"type": "boolean"}}),
            &["app", "ref", "text"],
        ),
        tool(
            "press_keys",
            "Press a key or a shortcut in an app, such as enter, tab or ctrl+s.",
            json!({"app": s, "keys": s}),
            &["app", "keys"],
        ),
        tool(
            "scroll",
            "Scroll the part of an app that a ref is in.",
            json!({"app": s, "ref": s,
                   "direction": {"type": "string", "enum": ["up", "down", "left", "right"]}}),
            &["app", "ref", "direction"],
        ),
        tool(
            PICTURE,
            "Take a picture of an app's window.",
            json!({"app": s}),
            &["app"],
        ),
    ]
});

fn is_program(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    p.is_file()
}

/// The program that reads the screen and presses, types and scrolls: BRAHMA_HANDS, then beside
/// this program, then this checkout's own build.
pub fn find_binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BRAHMA_HANDS").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p)).filter(|p| is_program(p));
    }
    let exe = std::env::current_exe().ok()?;
    let beside = exe.parent()?;
    // from native/target/release
    let built = beside.join("../../hands/target/release");
    let all = [beside.join(EXE), built.join(EXE)];
    all.into_iter().find(|p| is_program(p))
}

/// The program is there, and the owner did not switch it off in Settings.
pub fn is_on(home: &Path) -> bool {
    switched_on(home, COMPUTER) && find_binary().is_some()
}

/// {control, pictures}: what the owner still has to turn on in the system's settings, or null.
/// `ask` shows macOS's own questions about what is missing.
pub fn ready(_home: &Path, ask: bool) -> Value {
    let program = Program::default();
    let ask: &[&str] = match ask {
        true => &[CONTROL, PICTURES],
        false => &[],
    };
    if !ask.is_empty() {
        // a run need not have them shown once more
        *held(&ASKED) = vec![CONTROL, PICTURES];
    }
    let said = program.request("ready", json!({ "ask": ask }), &Stop::default());
    program.end();
    said.unwrap_or_else(|e| json!({"control": words(e), "pictures": null}))
}

fn words(m: Miss) -> String {
    match m {
        Miss::Say(why) | Miss::Halt(Halt::Fail(why)) => why,
        Miss::Halt(Halt::Stopped) => "stopped".into(),
    }
}

fn notice_path(home: &Path) -> PathBuf {
    run_dir(home).join("computer.json")
}

fn stop_path(home: &Path) -> PathBuf {
    run_dir(home).join("computer.stop")
}

/// Remove a notice that a killed process left behind.
pub fn forget(home: &Path) {
    let _ = std::fs::remove_file(notice_path(home));
    let _ = std::fs::remove_file(stop_path(home));
}

// -- the program ----------------------------------------------------------------------------------

struct Talk {
    stdin: ChildStdin,
    lines: mpsc::Receiver<String>,
}

/// brahma-hands, started at the first request. It takes one JSON request a line and answers each.
#[derive(Default)]
struct Program {
    talk: Mutex<(u64, Option<Talk>)>,
    child: Mutex<Option<Child>>,
    /// the run is over: it is not started again
    over: Stop,
}

impl Program {
    fn start(&self) -> Result<Talk, Miss> {
        let exe = find_binary().ok_or("This Brahma was built without computer use.")?;
        let mut cmd = Command::new(exe);
        cmd.env_clear().envs(crate::connectors::client::base_env());
        cmd.envs(
            DESKTOP_ENV
                .iter()
                .filter_map(|k| Some((k, std::env::var_os(k)?))),
        );
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut now = held(&self.child);
        if self.over.is_set() {
            return Err(Halt::Stopped.into());
        }
        let failed = |e: String| {
            Miss::Say(format!(
                "The part of Brahma that uses other apps did not start: {e}"
            ))
        };
        let mut child = cmd.spawn().map_err(|e| failed(e.to_string()))?;
        let pipes = child.stdin.take().zip(child.stdout.take());
        *now = Some(child);
        let (stdin, stdout) = pipes.ok_or_else(|| failed("it has no pipes".into()))?;
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Ok(Talk { stdin, lines })
    }

    fn kill(&self) {
        if let Some(mut c) = held(&self.child).take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    /// Nothing more is asked of it.
    fn end(&self) {
        self.over.set();
        self.kill();
    }

    /// Its answer to one request. The owner's Stop ends the wait.
    fn request(&self, op: &str, mut q: Value, stop: &Stop) -> Result<Value, Miss> {
        let mut talk = held(&self.talk);
        let (id, open) = &mut *talk;
        *id += 1;
        q["id"] = (*id).into();
        q["op"] = op.into();
        let said = self.exchange(open, &q, stop);
        if !matches!(said, Ok(Some(_))) {
            // it ended, or its answer may still come: the next request starts it again
            *open = None;
            self.kill();
        }
        let Some(line) = said? else {
            return Err(match self.over.is_set() {
                true => Halt::Stopped.into(),
                false => ENDED.into(),
            });
        };
        let mut r: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        match r["error"].as_str() {
            Some(why) => Err(why.into()),
            None => Ok(r["ok"].take()),
        }
    }

    /// The line it answers with, or None when it ended.
    fn exchange(
        &self,
        open: &mut Option<Talk>,
        q: &Value,
        stop: &Stop,
    ) -> Result<Option<String>, Miss> {
        if self.over.is_set() {
            return Err(Halt::Stopped.into());
        }
        let ended = |c: &mut Child| !matches!(c.try_wait(), Ok(None));
        if held(&self.child).as_mut().map_or(true, ended) {
            *open = None;
        }
        let t = match open {
            Some(t) => t,
            None => open.insert(self.start()?),
        };
        if t.stdin.write_all(format!("{q}\n").as_bytes()).is_err() {
            return Ok(None);
        }
        let end = Instant::now() + ANSWER;
        loop {
            stop.check()?;
            match t.lines.recv_timeout(Duration::from_millis(50)) {
                Ok(line) => return Ok(Some(line)),
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() < end => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err("The app did not answer.".into())
                }
            }
        }
    }
}

// -- a run's apps ---------------------------------------------------------------------------------

/// What a call would do, as the program planned it.
#[derive(Debug, Clone, Default)]
pub struct Planned {
    /// given back to the program to do it
    pub plan: Value,
    pub kind: String,
    pub title: String,
    pub detail: String,
    /// {name, path, remember}
    pub app: Option<App>,
}

#[derive(Debug, Clone, Default)]
pub struct App {
    pub name: String,
    pub path: String,
    pub remember: bool,
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or("").into()
}

impl Planned {
    fn read(v: &Value) -> Planned {
        let app = v.get("app").filter(|a| a.is_object());
        Planned {
            plan: v["plan"].clone(),
            // one that says nothing is asked about
            kind: v["kind"].as_str().unwrap_or(permit::OTHER).into(),
            title: text(&v["title"]),
            detail: text(&v["detail"]),
            app: app.map(|a| App {
                name: text(&a["name"]),
                path: text(&a["path"]),
                remember: a["remember"] == true,
            }),
        }
    }
}

/// The notice's file.
#[derive(Default)]
struct Notice {
    /// this run has the computer (USING)
    mine: bool,
    app: String,
}

/// What the thread that watches for a stop shares with `Hands`.
struct Shared {
    home: PathBuf,
    who: String,
    owner: Arc<dyn Owner>,
    stop: Stop,
    program: Program,
    notice: Mutex<Notice>,
}

impl Shared {
    fn show(&self, app: &str, asking: bool) {
        let mut n = held(&self.notice);
        n.app = app.into();
        if n.mine && !self.program.over.is_set() {
            let doc = json!({"who": self.who, "app": app, "asking": asking});
            let path = notice_path(&self.home);
            if let Err(e) = crate::auth::write_private(&path, doc.to_string().as_bytes()) {
                log::warn!("agents: {}: {e}", path.display());
            }
        }
    }

    fn app(&self) -> String {
        held(&self.notice).app.clone()
    }

    fn watch(&self) {
        let mut touched = Instant::now();
        while !self.program.over.pause(LOOK) {
            let taken = stop_path(&self.home).exists() || !is_on(&self.home);
            if taken || self.stop.is_set() {
                // first, so that the run knows why its request came to nothing
                if taken {
                    self.owner.taken_back();
                }
                self.program.end();
                return;
            }
            if touched.elapsed() >= FRESH {
                touched = Instant::now();
                let file = std::fs::File::options()
                    .append(true)
                    .open(notice_path(&self.home));
                if file
                    .and_then(|f| f.set_modified(SystemTime::now()))
                    .is_err()
                {
                    self.show(&self.app(), false);
                }
            }
        }
    }
}

/// The apps of this computer for one run. Dropping it is `close`.
pub struct Hands {
    pictures: bool,
    /// the apps the owner allowed for this run only: (name, path)
    yes: Mutex<HashSet<(String, String)>>,
    taking: Mutex<()>,
    shared: Arc<Shared>,
}

impl Hands {
    /// `who` uses them ("Brahma", "Hermes"); `pictures` for a model that can see.
    pub fn new(
        home: &Path,
        who: &str,
        owner: Arc<dyn Owner>,
        stop: Stop,
        pictures: bool,
    ) -> Arc<Hands> {
        Arc::new(Hands {
            pictures,
            yes: Mutex::default(),
            taking: Mutex::default(),
            shared: Arc::new(Shared {
                home: home.into(),
                who: who.into(),
                owner,
                stop,
                program: Program::default(),
                notice: Mutex::default(),
            }),
        })
    }

    fn request(&self, op: &str, q: Value) -> Result<Value, Miss> {
        self.shared.program.request(op, q, &self.shared.stop)
    }

    pub fn tools(&self) -> Vec<Tool> {
        let all = APP_TOOLS.iter();
        all.filter(|t| self.pictures || t.name != PICTURE)
            .cloned()
            .collect()
    }

    /// `Err` with what the owner has to turn on, when the system does not allow `what` yet. The
    /// first time, the system asks about it too. That question stays on the screen by itself:
    /// nothing here waits for its answer.
    fn let_in(&self, what: &'static str) -> Result<(), Miss> {
        let missing = |ask: &[&str]| -> Result<Option<String>, Miss> {
            let r = self.request("ready", json!({ "ask": ask }))?;
            Ok(r[what].as_str().filter(|w| !w.is_empty()).map(String::from))
        };
        if missing(&[])?.is_none() {
            return Ok(());
        }
        let question = [what];
        let first = {
            let mut asked = held(&ASKED);
            let first = !asked.contains(&what);
            if first {
                asked.push(what);
            }
            first
        };
        let Some(why) = missing(if first { &question } else { &[] })? else {
            return Ok(());
        };
        let cannot = match what {
            PICTURES => "take pictures of apps",
            _ => "use the apps on this computer",
        };
        Err(format!("Brahma can't {cannot} yet. {why} Then ask again in the chat.").into())
    }

    /// `Miss::Say` when it can't be done, or may never be.
    pub fn plan(&self, tool: &str, args: &Args) -> Result<Planned, Miss> {
        self.take()?;
        if tool == PICTURE {
            self.let_in(PICTURES)?;
        }
        let got = self.request("plan", json!({"tool": tool, "args": args}))?;
        let p = Planned::read(&got);
        let app = p.app.as_ref().map(|a| a.name.clone());
        let app = app.filter(|a| !a.is_empty());
        self.shared
            .show(&app.unwrap_or_else(|| self.shared.app()), false);
        Ok(p)
    }

    /// The owner's yes: once for each app, and every time for what sends, deletes, pays or can't
    /// be told.
    pub fn may(&self, p: &Planned) -> Result<bool, Halt> {
        let name = p.app.as_ref().map(|a| a.name.as_str());
        if let Some(a) = &p.app {
            let path = a.remember.then(|| Path::new(&a.path));
            let key = (a.name.clone(), a.path.clone());
            let known = held(&self.yes).contains(&key);
            if !known && !permit::allowed(&self.shared.home, permit::USE_APP, path) {
                let said = self.ask(Question {
                    kind: permit::USE_APP,
                    title: &p.title,
                    target: name,
                    detail: &a.path,
                    scope: path,
                    site: None,
                })?;
                match said {
                    Choice::No => return Ok(false),
                    Choice::Once => {
                        held(&self.yes).insert(key);
                    }
                    Choice::Always => {}
                }
            }
        }
        if [permit::LOOK_UP, permit::USE_APP].contains(&p.kind.as_str()) {
            return Ok(true);
        }
        let said = self.ask(Question {
            kind: &p.kind,
            title: &p.title,
            target: name,
            detail: &p.detail,
            scope: None,
            site: None,
        })?;
        Ok(said != Choice::No)
    }

    fn ask(&self, q: Question) -> Result<Choice, Halt> {
        let app = self.shared.app();
        self.shared.show(&app, true);
        let said = self.shared.owner.ask(q);
        self.shared.show(&app, false);
        said
    }

    /// (what came of it, a picture as base64 PNG)
    pub fn carry_out(&self, p: &Planned) -> Result<(String, Option<String>), Miss> {
        let r = self.request("do", json!({"plan": p.plan}))?;
        Ok((text(&r["text"]), r["png"].as_str().map(String::from)))
    }

    /// One call of an agent that runs its own loop, from its plan to its result, with the step it
    /// makes in the chat. `sid` is that step's id.
    pub fn step(&self, tool: &str, args: &Args, sid: &str) -> Result<String, Miss> {
        let owner = &self.shared.owner;
        let mut step = json!({"type": "step", "id": sid, "title": tool.replace('_', " "),
                              "tool": tool, "kind": permit::OTHER});
        let end = |mut step: Value, state: &str, detail: &str| {
            step["state"] = state.into();
            step["detail"] = super::cut(detail, 4000).into();
            owner.emit(step);
        };
        let failed = |step: Value, state: &str, m: Miss| {
            match &m {
                Miss::Say(why) | Miss::Halt(Halt::Fail(why)) => end(step, state, why),
                Miss::Halt(Halt::Stopped) => end(step, "failed", "Stopped."),
            }
            m
        };
        let p = match self.plan(tool, args) {
            Ok(p) => p,
            Err(m) => return Err(failed(step, "refused", m)),
        };
        step["title"] = p.title.as_str().into();
        step["kind"] = p.kind.as_str().into();
        if let Some(a) = &p.app {
            step["target"] = a.name.as_str().into();
        }
        if !self.may(&p)? {
            end(step, "refused", "You said no.");
            return Err("The user said no to this. Do not try it another way.".into());
        }
        let mut now = step.clone();
        now["state"] = "running".into();
        owner.emit(now);
        match self.carry_out(&p) {
            Ok((out, _)) => {
                end(step, "done", &out);
                Ok(out)
            }
            Err(m) => Err(failed(step, "failed", m)),
        }
    }

    /// Take the computer for this run, unless it has it.
    fn take(&self) -> Result<(), Miss> {
        let _one = held(&self.taking);
        let s = &self.shared;
        if s.program.over.is_set() {
            return Err(Halt::Stopped.into());
        }
        if !is_on(&s.home) {
            return Err(OFF.into());
        }
        if held(&s.notice).mine {
            return Ok(());
        }
        self.let_in(CONTROL)?;
        {
            let mut n = held(&s.notice);
            // `close` sets `over` before it looks at `mine`
            if s.program.over.is_set() {
                return Err(Halt::Stopped.into());
            }
            if USING.swap(true, Ordering::SeqCst) {
                return Err(IN_USE.into());
            }
            n.mine = true;
            let _ = std::fs::remove_file(stop_path(&s.home));
        }
        s.show("", false);
        let shared = s.clone();
        std::thread::spawn(move || shared.watch());
        Ok(())
    }

    /// The run is over: nothing more is pressed or typed, and the notice goes.
    pub fn close(&self) {
        self.shared.program.end();
        let mut n = held(&self.shared.notice);
        if n.mine {
            n.mine = false;
            forget(&self.shared.home);
            USING.store(false, Ordering::SeqCst);
        }
    }
}

impl Drop for Hands {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(all(test, unix))]
#[path = "hands_tests.rs"]
pub(super) mod tests;
