// SPDX-License-Identifier: AGPL-3.0-only
//! Reads the screen and works other apps for the chat's agents (docs/computer-use.md).
//!
//! The agent host starts this program, sends one JSON request a line and reads one reply a line:
//!
//!   {"id": 1, "op": "ready", "ask": ["control"]}      {"id": 1, "ok": {"control": null, "pictures": "..."}}
//!   {"id": 2, "op": "plan", "tool": T, "args": {}}    {"id": 2, "ok": {"plan": 7, "kind", "app", "title", "detail"}}
//!   {"id": 3, "op": "do", "plan": 7}                  {"id": 3, "ok": {"text": "...", "png": base64 or absent}}
//!   anything that fails                               {"id": N, "error": "a sentence for the model"}
//!
//! `ready` has the system show its own question about each of "control" and "pictures" that `ask` names and
//! that is missing. The tools `plan` takes, and their arguments, are listed in the host (agents/hands.rs).
//! `plan` changes nothing. The host asks the owner about it and only then sends `do`, which first checks
//! that the button is still the one the owner was asked about. Whatever the owner says, this program does
//! not read or work the apps in rules.rs, Brahma's own windows, or a password field.
//!
//! The screen is a list of lines, one for each thing on it, with a ref to press or type into:
//!
//!   e12 button "Save"
//!
//! so a model that can't see pictures can use it.

pub mod desktop;
pub mod rules;
pub mod screen;

use base64::Engine as _;
use desktop::{App, Click, Desktop, Installed, Node, Tree};
use rules::Kind;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Characters of one look at an app.
const LOOK_CHARS: usize = 10_000;
const VALUE_CHARS: usize = 300;
const AREA_CHARS: usize = 4_000;
const TYPE_CHARS: usize = 10_000;
const PLANS: usize = 32;
const REFS: u64 = 5000;
const OPEN_S: u64 = 10;
const FRONT_S: u64 = 2;

type Res<T> = Result<T, String>;
type Args = Map<String, Value>;

enum Act<H> {
    Apps,
    Open {
        name: String,
        what: String,
    },
    Look {
        find: String,
    },
    Press {
        node: Node,
        held: H,
        how: Click,
    },
    Type {
        node: Node,
        held: H,
        text: String,
        replace: bool,
    },
    Keys {
        held: Vec<&'static str>,
        key: String,
    },
    Scroll {
        held: H,
        name: String,
        dx: i32,
        dy: i32,
    },
    Picture,
}

struct Plan<H> {
    act: Act<H>,
    app: Option<App>,
    kind: Kind,
}

pub struct Hands<D: Desktop> {
    desktop: D,
    /// The things of the latest looks, by ref.
    refs: HashMap<u64, (u32, Node, D::Held)>,
    next_ref: u64,
    plans: Vec<(u64, Plan<D::Held>)>,
    next_plan: u64,
}

fn short(text: &str, n: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= n {
        return text;
    }
    text.chars().take(n - 1).chain(['…']).collect()
}

fn text<'a>(args: &'a Args, name: &str) -> Res<&'a str> {
    args.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name}: text is needed"))
}

fn number(reference: &str) -> Option<u64> {
    reference
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .strip_prefix('e')?
        .parse()
        .ok()
}

fn is_window(n: &Node) -> bool {
    matches!(n.role.as_str(), "window" | "dialog")
}

/// The end of the part of `nodes` that is under `start`.
fn end_of<H>(nodes: &[(Node, H)], start: usize) -> usize {
    let depth = nodes[start].0.depth;
    nodes[start + 1..]
        .iter()
        .position(|(n, _)| n.depth <= depth)
        .map_or(nodes.len(), |i| start + 1 + i)
}

/// The tree without Brahma's own windows, and whether the owner is in one of them.
fn without_ours<H>(tree: Tree<H>) -> (Tree<H>, bool) {
    let Tree { nodes, more } = tree;
    let mut drop = vec![false; nodes.len()];
    let (mut i, mut in_ours) = (0, false);
    while i < nodes.len() {
        if !is_window(&nodes[i].0) {
            // something of ours outside any window
            if rules::is_ours(&nodes[i].0) {
                let end = end_of(&nodes, i);
                drop[i..end].fill(true);
                in_ours = true;
                i = end;
            } else {
                i += 1;
            }
            continue;
        }
        let end = end_of(&nodes, i);
        if nodes[i..end].iter().any(|(n, _)| rules::is_ours(n)) {
            drop[i..end].fill(true);
            in_ours |= nodes[i].0.active || !nodes.iter().any(|(n, _)| is_window(n) && n.active);
        }
        i = end;
    }
    let kept = nodes
        .into_iter()
        .zip(drop)
        .filter(|(_, d)| !d)
        .map(|(n, _)| n)
        .collect();
    (Tree { nodes: kept, more }, in_ours)
}

fn line(number: u64, n: &Node) -> String {
    let mut out = format!("e{number} {}", n.role);
    let name = if n.name.trim().is_empty() {
        &n.about
    } else {
        &n.name
    };
    if !name.trim().is_empty() {
        out += &format!(" \"{}\"", short(name, VALUE_CHARS));
    }
    if n.password {
        out += " (a password: only the owner types it)";
    } else if n.value.trim() != n.name.trim() && !n.value.trim().is_empty() && n.role != "web_area"
    {
        let room = if n.role == "text_area" {
            AREA_CHARS
        } else {
            VALUE_CHARS
        };
        out += &format!(" = \"{}\"", short(&n.value, room));
    }
    for (on, word) in [
        (n.focused, "focused"),
        (n.selected, "selected"),
        (!n.enabled, "disabled"),
        (n.checked == Some(true), "checked"),
        (n.checked == Some(false), "not checked"),
        (n.expanded == Some(true), "open"),
        (n.expanded == Some(false), "closed"),
    ] {
        if on {
            out += &format!(", {word}");
        }
    }
    out
}

/// Whether a line says something: containers without a name only cost the model its context.
fn worth(n: &Node) -> bool {
    let named =
        !(n.name.trim().is_empty() && n.about.trim().is_empty() && n.value.trim().is_empty());
    n.visible
        && match n.role.as_str() {
            "group" | "unknown" | "split_group" | "landmark" | "image" | "list" | "table"
            | "toolbar" => named,
            "separator" | "scroll_bar" | "scroll_thumb" => false,
            "static_text" | "heading" | "status" => named,
            _ => true,
        }
}

impl<D: Desktop> Hands<D> {
    pub fn new(desktop: D) -> Self {
        Self {
            desktop,
            refs: HashMap::new(),
            next_ref: 1,
            plans: Vec::new(),
            next_plan: 1,
        }
    }

    /// One request, one reply.
    pub fn answer(&mut self, line: &str) -> Value {
        let asked: Value = serde_json::from_str(line).unwrap_or(Value::Null);
        let id = asked.get("id").cloned().unwrap_or(Value::Null);
        match self.request(&asked) {
            Ok(v) => json!({"id": id, "ok": v}),
            Err(e) => json!({"id": id, "error": e}),
        }
    }

    fn request(&mut self, asked: &Value) -> Res<Value> {
        match asked.get("op").and_then(Value::as_str) {
            Some("ready") => {
                let ask = asked.get("ask").and_then(Value::as_array);
                let ask = |what: &str| ask.is_some_and(|a| a.iter().any(|x| x == what));
                let r = self.desktop.ready(ask("control"), ask("pictures"));
                Ok(json!({"control": r.control, "pictures": r.pictures}))
            }
            Some("plan") => {
                let empty = Args::new();
                let args = asked
                    .get("args")
                    .and_then(Value::as_object)
                    .unwrap_or(&empty);
                self.plan(
                    asked.get("tool").and_then(Value::as_str).unwrap_or(""),
                    args,
                )
            }
            Some("do") => {
                let n = asked.get("plan").and_then(Value::as_u64);
                let at = self.plans.iter().position(|(p, _)| Some(*p) == n);
                let (_, plan) = self
                    .plans
                    .remove(at.ok_or("that plan is not there any more")?);
                self.run(plan)
            }
            _ => Err("not a request".into()),
        }
    }

    // -- plan ----------------------------------------------------------------------------------------

    fn plan(&mut self, tool: &str, args: &Args) -> Res<Value> {
        let mut detail = String::new();
        let (act, app, kind, title) = match tool {
            "list_apps" => (
                Act::Apps,
                None,
                Kind::LookUp,
                "See which apps are open".to_string(),
            ),
            "open_app" => {
                let Installed {
                    name,
                    program: path,
                    what,
                } = self.to_open(text(args, "name")?)?;
                let title = format!("Open {name}");
                let app = App {
                    name: name.clone(),
                    path,
                    ..App::default()
                };
                (Act::Open { name, what }, Some(app), Kind::UseApp, title)
            }
            "look_at_app" => {
                let app = self.app(text(args, "app")?)?;
                let find = args
                    .get("find")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_lowercase();
                let title = format!("Look at {}", app.name);
                (Act::Look { find }, Some(app), Kind::UseApp, title)
            }
            "press" => {
                let (app, node, held) = self.thing(args)?;
                let how = match args.get("how").and_then(Value::as_str).unwrap_or("once") {
                    "once" => Click::Once,
                    "twice" => Click::Twice,
                    "right" => Click::Right,
                    _ => return Err("how: once, twice or right".into()),
                };
                // a double click opens things, a program among them
                let kind = match (rules::pressing(&node), how) {
                    (Kind::UseApp, Click::Twice) => Kind::Other,
                    (kind, _) => kind,
                };
                let name = label(&node);
                let title = match how {
                    Click::Once => format!("Press {name} in {}", app.name),
                    Click::Twice => format!("Double-click {name} in {}", app.name),
                    Click::Right => format!("Right-click {name} in {}", app.name),
                };
                (Act::Press { node, held, how }, Some(app), kind, title)
            }
            "type_text" => {
                let (app, node, held) = self.thing(args)?;
                let text = text(args, "text")?.to_string();
                if node.password {
                    return Err("only the owner types a password: ask them to, then go on".into());
                }
                if rules::is_terminal(&node) {
                    return Err(rules::TERMINALS.into());
                }
                if !node.editable {
                    return Err(format!("{} is not a field to type in", label(&node)));
                }
                if text.chars().count() > TYPE_CHARS {
                    return Err(format!("text: at most {TYPE_CHARS} characters at a time"));
                }
                if node.role != "text_area" && text.contains(['\n', '\r']) {
                    return Err("this field takes one line".into());
                }
                if node.role != "text_area" && rules::is_local(&text) {
                    return Err(
                        "pages on this computer are not opened: Brahma's own are among them".into(),
                    );
                }
                let replace = args
                    .get("replace")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let title = format!("Type into {} in {}", label(&node), app.name);
                detail.clone_from(&text);
                (
                    Act::Type {
                        node,
                        held,
                        text,
                        replace,
                    },
                    Some(app),
                    Kind::UseApp,
                    title,
                )
            }
            "press_keys" => {
                let app = self.app(text(args, "app")?)?;
                let (held, key) = chord(text(args, "keys")?)?;
                let kind = self.keys_kind(&app, &held, &key)?;
                let title = format!("Press {} in {}", spoken(&held, &key), app.name);
                if kind == Kind::Send {
                    detail = "Enter may send a message or a form.".into();
                }
                (Act::Keys { held, key }, Some(app), kind, title)
            }
            "scroll" => {
                let (app, node, held) = self.thing(args)?;
                let (dx, dy) = match text(args, "direction")? {
                    "down" => (0, 8),
                    "up" => (0, -8),
                    "right" => (8, 0),
                    "left" => (-8, 0),
                    _ => return Err("direction: up, down, left or right".into()),
                };
                let title = format!("Scroll in {}", app.name);
                (
                    Act::Scroll {
                        held,
                        name: label(&node),
                        dx,
                        dy,
                    },
                    Some(app),
                    Kind::UseApp,
                    title,
                )
            }
            "picture_of_app" => {
                let app = self.app(text(args, "app")?)?;
                let title = format!("Take a picture of {}", app.name);
                (Act::Picture, Some(app), Kind::UseApp, title)
            }
            _ => return Err(format!("no tool named {tool}")),
        };
        let about = app
            .as_ref()
            .map(|a| json!({"name": a.name, "path": a.path, "remember": rules::remembered(a)}));
        let n = self.next_plan;
        self.next_plan += 1;
        if self.plans.len() == PLANS {
            self.plans.remove(0);
        }
        self.plans.push((n, Plan { act, app, kind }));
        Ok(json!({"plan": n, "kind": kind.name(), "app": about, "title": title, "detail": detail}))
    }

    /// An open app by its name.
    fn app(&self, name: &str) -> Res<App> {
        let apps = self.desktop.apps()?;
        let want = name.trim().to_lowercase();
        let of = |f: &dyn Fn(&str) -> bool| -> Vec<&App> {
            apps.iter().filter(|a| f(&a.name.to_lowercase())).collect()
        };
        let mut near = of(&|n| n == want);
        if near.is_empty() && !want.is_empty() {
            near = of(&|n| n.contains(&want));
        }
        let app = match near.as_slice() {
            [] => {
                return Err(format!(
                    "{name} is not open. list_apps shows what is; open_app opens one."
                ))
            }
            [one] => *one,
            // several copies of one program: the one in front, else the first
            [first, ..] if near.iter().all(|a| a.name == first.name) => {
                near.iter().find(|a| a.front).unwrap_or(first)
            }
            _ => {
                let names: Vec<_> = near.iter().map(|a| a.name.as_str()).collect();
                return Err(format!("which one: {}?", names.join(", ")));
            }
        };
        allowed(app)?;
        Ok(app.clone())
    }

    fn to_open(&self, name: &str) -> Res<Installed> {
        let all = self.desktop.installed();
        let want = name.trim().to_lowercase();
        if want.is_empty() {
            return Err("name: which app?".into());
        }
        let near: Vec<_> = all
            .iter()
            .filter(|a| a.name.to_lowercase().contains(&want))
            .collect();
        let exact = near.iter().find(|a| a.name.to_lowercase() == want);
        let one = match (exact, near.as_slice()) {
            (Some(one), _) | (None, [one]) => *one,
            (None, []) => return Err(format!("no app named {name} is installed")),
            (None, many) => {
                let names: Vec<_> = many.iter().take(8).map(|a| a.name.as_str()).collect();
                return Err(format!("which one: {}?", names.join(", ")));
            }
        };
        allowed(&App {
            name: one.name.clone(),
            path: one.program.clone(),
            ..App::default()
        })?;
        Ok(one.clone())
    }

    /// The thing a ref names, as it is now.
    fn thing(&self, args: &Args) -> Res<(App, Node, D::Held)> {
        let app = self.app(text(args, "app")?)?;
        let r = text(args, "ref")?;
        let known = number(r)
            .and_then(|n| self.refs.get(&n))
            .filter(|(pid, ..)| *pid == app.pid);
        let (_, old, held) = known.ok_or_else(|| {
            format!(
                "no {r} in {}: use look_at_app and take a ref from it",
                app.name
            )
        })?;
        Ok((app, self.same(old, held)?, held.clone()))
    }

    /// The thing now, or an error when it is not what it was.
    fn same(&self, old: &Node, held: &D::Held) -> Res<Node> {
        let changed = || "the app has changed since: use look_at_app again".to_string();
        let now = self.desktop.again(held).map_err(|_| changed())?;
        if (&now.role, &now.name, now.password) != (&old.role, &old.name, old.password) {
            return Err(changed());
        }
        if !now.enabled {
            return Err(format!("{} is disabled", label(&now)));
        }
        Ok(now)
    }

    /// The app's tree without Brahma's windows. Refused when the owner is in one of those.
    fn tree(&self, app: &App) -> Res<Tree<D::Held>> {
        let (tree, in_ours) = without_ours(self.desktop.read(app.pid)?);
        if in_ours || tree.nodes.is_empty() {
            return Err(format!("{} shows nothing an agent may use now", app.name));
        }
        Ok(tree)
    }

    fn keys_kind(&self, app: &App, held: &[&'static str], key: &str) -> Res<Kind> {
        let tree = self.tree(app)?;
        // a browser can report two: one in the page and one in its own bar
        let mut kind = Kind::UseApp;
        let mut any = false;
        for (n, _) in &tree.nodes {
            if n.focused && !is_window(n) && !matches!(n.role.as_str(), "application" | "web_area")
            {
                let one = rules::keys(held, key, Some(n))?;
                any = true;
                if kind == Kind::UseApp {
                    kind = one;
                }
            }
        }
        if any {
            return Ok(kind);
        }
        rules::keys(held, key, None)
    }

    // -- do ------------------------------------------------------------------------------------------

    fn run(&mut self, plan: Plan<D::Held>) -> Res<Value> {
        if let (Some(app), false) = (&plan.app, matches!(plan.act, Act::Open { .. })) {
            if !self
                .desktop
                .apps()?
                .iter()
                .any(|a| (a.pid, &a.name, &a.path) == (app.pid, &app.name, &app.path))
            {
                return Err(format!("{} is not open any more", app.name));
            }
        }
        let app = plan.app.unwrap_or_default();
        let said = |s: String| Ok(json!({"text": s}));
        const LOOK: &str = "look_at_app shows what changed.";
        match plan.act {
            Act::Apps => said(self.list()?),
            Act::Open { name, what } => {
                self.desktop.open(&what)?;
                let end = Instant::now() + Duration::from_secs(OPEN_S);
                loop {
                    if let Ok(app) = self.app(&name) {
                        return said(format!("{} is open.", app.name));
                    }
                    if Instant::now() > end {
                        return said(format!(
                            "{name} was started but is not listed yet. list_apps shows its name once it is."
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
            Act::Look { find } => said(self.look(&app, &find)?),
            Act::Press { node, held, how } => {
                let now = self.same(&node, &held)?;
                if rules::pressing(&now) != rules::pressing(&node) {
                    return Err("the app has changed since: use look_at_app again".into());
                }
                let pressed =
                    how == Click::Once && now.presses && self.desktop.press(&held).is_ok();
                if !pressed {
                    self.to_front(&app)?;
                    self.desktop.click(&held, how)?;
                }
                said(format!("Pressed {}. {LOOK}", label(&node)))
            }
            Act::Type {
                node,
                held,
                text,
                replace,
            } => {
                let now = self.same(&node, &held)?;
                let direct = if replace || now.value.is_empty() {
                    self.desktop.set_text(&held, &text)
                } else {
                    self.desktop.insert_text(&held, &text)
                };
                let took = direct.is_ok()
                    && self
                        .desktop
                        .again(&held)
                        .is_ok_and(|n| n.value.contains(text.trim()));
                if !took {
                    self.type_with_keys(&app, &node, &held, &text, replace)?;
                }
                said(format!("Typed into {}. {LOOK}", label(&node)))
            }
            Act::Keys { held, key } => {
                self.to_front(&app)?;
                // the keyboard may be somewhere else than when the owner was asked
                if self.keys_kind(&app, &held, &key)? != plan.kind {
                    return Err("the app has changed since: use look_at_app again".into());
                }
                self.desktop.chord(&held, &key)?;
                said(format!("Pressed {}. {LOOK}", spoken(&held, &key)))
            }
            Act::Scroll { held, name, dx, dy } => {
                self.desktop
                    .again(&held)
                    .map_err(|_| "the app has changed since: use look_at_app again")?;
                self.to_front(&app)?;
                self.desktop.scroll(&held, dx, dy)?;
                said(format!("Scrolled {name}. {LOOK}"))
            }
            Act::Picture => {
                let window = self.to_front(&app)?;
                let png = self.desktop.picture(&window)?;
                let png = base64::engine::general_purpose::STANDARD.encode(png);
                Ok(json!({"text": format!("A picture of {}.", app.name), "png": png}))
            }
        }
    }

    fn list(&self) -> Res<String> {
        let apps = self.desktop.apps()?;
        let mut names: Vec<String> = apps
            .iter()
            .filter(|a| rules::refused(a).is_none() && !a.name.trim().is_empty())
            .map(|a| format!("{}{}", a.name, if a.front { " (in front)" } else { "" }))
            .collect();
        names.sort();
        names.dedup();
        Ok(if names.is_empty() {
            "No app that can be used is open.".into()
        } else {
            names.join("\n")
        })
    }

    fn look(&mut self, app: &App, find: &str) -> Res<String> {
        let (tree, _) = without_ours(self.desktop.read(app.pid)?);
        if tree.nodes.is_empty() {
            return Err(format!("{} shows nothing an agent may use now", app.name));
        }
        // refs of earlier looks stay good: `same` checks each before it is used
        let oldest = self.next_ref.saturating_sub(REFS);
        self.refs.retain(|n, _| *n >= oldest);
        let (mut out, mut left_out) = (String::new(), 0);
        let mut above: Vec<(usize, String)> = Vec::new();
        for (n, held) in tree.nodes {
            above.retain(|(d, _)| *d < n.depth);
            // a button's own words often come again as a text inside it
            let again = n.role == "static_text"
                && above
                    .last()
                    .is_some_and(|(_, name)| name.contains(n.name.trim()));
            if !worth(&n) || n.role == "application" || again {
                continue;
            }
            let number = self.next_ref;
            let line = line(number, &n);
            if !find.is_empty()
                && !find
                    .split_whitespace()
                    .all(|w| line.to_lowercase().contains(w))
            {
                continue;
            }
            let line = format!("{}{line}\n", " ".repeat(above.len()));
            above.push((n.depth, n.name.clone()));
            if out.len() + line.len() > LOOK_CHARS {
                left_out += 1;
                continue;
            }
            out += &line;
            self.next_ref += 1;
            self.refs.insert(number, (app.pid, n, held));
        }
        if out.is_empty() {
            return Ok(if find.is_empty() {
                format!("{} has no buttons or text that can be read.", app.name)
            } else {
                format!("Nothing in {} has: {find}", app.name)
            });
        }
        if left_out > 0 || tree.more {
            out += "[there is more: look again with find to see only what has those words]\n";
        }
        Ok(out)
    }

    /// Brings the app to the front and makes sure it is there: keys and clicks go to whatever is.
    fn to_front(&self, app: &App) -> Res<D::Held> {
        let tree = self.tree(app)?;
        let windows = || tree.nodes.iter().filter(|(n, _)| is_window(n) && n.visible);
        let (_, window) = windows()
            .find(|(n, _)| n.active)
            .or_else(|| windows().next())
            .ok_or_else(|| format!("{} has no window", app.name))?;
        let end = Instant::now() + Duration::from_secs(FRONT_S);
        while self.desktop.front() != Some(app.pid) {
            self.desktop.raise(window)?;
            if Instant::now() > end {
                return Err(format!("{} did not come to the front", app.name));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        Ok(window.clone())
    }

    fn type_with_keys(
        &self,
        app: &App,
        node: &Node,
        held: &D::Held,
        text: &str,
        replace: bool,
    ) -> Res<()> {
        self.to_front(app)?;
        if self.desktop.focus(held).is_err() || !self.desktop.again(held).is_ok_and(|n| n.focused) {
            self.desktop.click(held, Click::Once)?;
        }
        let now = self.same(node, held)?;
        if !now.focused || self.desktop.front() != Some(app.pid) {
            return Err(format!("{} did not take the keyboard", label(node)));
        }
        if replace && !now.value.is_empty() {
            let all = if cfg!(target_os = "macos") {
                "meta"
            } else {
                "ctrl"
            };
            self.desktop.chord(&[all], "a")?;
        }
        for (i, line) in text.lines().enumerate() {
            if i > 0 {
                // Enter alone would send the message in most chat apps
                self.desktop.chord(&["shift"], "enter")?;
            }
            self.desktop.type_keys(line)?;
        }
        Ok(())
    }
}

fn allowed(app: &App) -> Res<()> {
    match rules::refused(app) {
        Some(why) => Err(format!("{} is never used by an agent: {why}", app.name)),
        None => Ok(()),
    }
}

fn label(n: &Node) -> String {
    let name = if n.name.trim().is_empty() {
        &n.about
    } else {
        &n.name
    };
    if name.trim().is_empty() {
        format!("a {} without a name", n.role.replace('_', " "))
    } else {
        format!("“{}”", short(name, 60))
    }
}

const HELD: &[(&str, &str)] = &[
    ("ctrl", "ctrl"),
    ("control", "ctrl"),
    ("shift", "shift"),
    ("alt", "alt"),
    ("option", "alt"),
    ("opt", "alt"),
    ("cmd", "meta"),
    ("command", "meta"),
    ("meta", "meta"),
    ("super", "meta"),
    ("win", "meta"),
];

/// "ctrl+shift+t": what is held, and the key.
fn chord(keys: &str) -> Res<(Vec<&'static str>, String)> {
    let low = keys.trim().to_lowercase();
    let (before, key) = match low.strip_suffix("++") {
        Some(before) => (before, "+"),
        None if low == "+" => ("", "+"),
        None => low.rsplit_once('+').unwrap_or(("", &low)),
    };
    let mut held = Vec::new();
    for h in before.split('+').map(str::trim).filter(|h| !h.is_empty()) {
        let (_, h) = HELD
            .iter()
            .find(|(n, _)| *n == h)
            .ok_or_else(|| format!("keys: {h} can't be held"))?;
        if !held.contains(h) {
            held.push(*h);
        }
    }
    let key = match key.trim() {
        "return" => "enter",
        "esc" => "escape",
        "del" => "delete",
        "arrowup" => "up",
        "arrowdown" => "down",
        "arrowleft" => "left",
        "arrowright" => "right",
        "page_up" => "pageup",
        "page_down" => "pagedown",
        k => k,
    };
    let known = matches!(
        key,
        "enter"
            | "escape"
            | "backspace"
            | "tab"
            | "space"
            | "delete"
            | "up"
            | "down"
            | "left"
            | "right"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
    ) || key
        .strip_prefix('f')
        .and_then(|n| n.parse::<u8>().ok())
        .is_some_and(|n| (1..=12).contains(&n))
        || (key.chars().count() == 1 && !key.chars().any(|c| c.is_control() || c.is_whitespace()));
    if !known {
        return Err(format!(
            "keys: {keys} is not a key, such as enter, tab, ctrl+s or f5"
        ));
    }
    Ok((held, key.to_string()))
}

fn spoken(held: &[&str], key: &str) -> String {
    let meta = if cfg!(target_os = "macos") {
        "Cmd"
    } else {
        "Super"
    };
    let one = |k: &str| match k {
        "meta" => meta.to_string(),
        k => {
            k[..k.chars().next().map_or(0, char::len_utf8)].to_uppercase()
                + &k[k.chars().next().map_or(0, char::len_utf8)..]
        }
    };
    held.iter()
        .copied()
        .chain([key])
        .map(one)
        .collect::<Vec<_>>()
        .join("+")
}

#[cfg(test)]
mod tests;
