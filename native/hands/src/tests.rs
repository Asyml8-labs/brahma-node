// SPDX-License-Identifier: AGPL-3.0-only
//! The tools on a desktop that is only data.

use super::*;
use desktop::Ready;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(Default)]
struct Fake {
    apps: RefCell<Vec<App>>,
    trees: RefCell<HashMap<u32, Vec<Node>>>,
    front: Cell<u32>,
    /// raise() works
    raises: Cell<bool>,
    /// fields take text from the keyboard only
    typed_only: Cell<bool>,
    did: RefCell<Vec<String>>,
}

type Held = (u32, usize);

impl Fake {
    fn did(&self, what: impl Into<String>) -> Res<()> {
        self.did.borrow_mut().push(what.into());
        Ok(())
    }
    fn set(&self, held: Held, f: impl FnOnce(&mut Node)) {
        f(&mut self.trees.borrow_mut().get_mut(&held.0).unwrap()[held.1]);
    }
}

impl Desktop for Rc<Fake> {
    type Held = Held;
    fn ready(&self, ask_control: bool, ask_pictures: bool) -> Ready {
        for (ask, what) in [(ask_control, "control"), (ask_pictures, "pictures")] {
            if ask {
                self.did.borrow_mut().push(format!("ask {what}"));
            }
        }
        Ready {
            control: None,
            pictures: Some("turn it on".into()),
        }
    }
    fn apps(&self) -> Res<Vec<App>> {
        Ok(self.apps.borrow().clone())
    }
    fn installed(&self) -> Vec<Installed> {
        ["Notes", "Terminal"]
            .map(|n| Installed {
                name: n.into(),
                program: format!("/bin/{n}"),
                what: n.into(),
            })
            .into()
    }
    fn open(&self, what: &str) -> Res<()> {
        self.did(format!("open {what}"))
    }
    fn read(&self, pid: u32) -> Res<Tree<Held>> {
        let trees = self.trees.borrow();
        let nodes = trees
            .get(&pid)
            .ok_or("gone")?
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, n)| (n, (pid, i)))
            .collect();
        Ok(Tree { nodes, more: false })
    }
    fn again(&self, h: &Held) -> Res<Node> {
        self.trees
            .borrow()
            .get(&h.0)
            .and_then(|t| t.get(h.1))
            .cloned()
            .ok_or("gone".into())
    }
    fn front(&self) -> Option<u32> {
        Some(self.front.get())
    }
    fn raise(&self, window: &Held) -> Res<()> {
        if self.raises.get() {
            self.front.set(window.0);
        }
        Ok(())
    }
    fn press(&self, h: &Held) -> Res<()> {
        self.did(format!("press {}", h.1))
    }
    fn click(&self, h: &Held, how: Click) -> Res<()> {
        self.did(format!("click {} {how:?}", h.1))
    }
    fn focus(&self, h: &Held) -> Res<()> {
        self.set(*h, |n| n.focused = true);
        Ok(())
    }
    fn set_text(&self, h: &Held, text: &str) -> Res<()> {
        if self.typed_only.get() || self.again(h)?.role == "combo_box" {
            return Err("no".into());
        }
        self.set(*h, |n| n.value = text.into());
        self.did(format!("set {text}"))
    }
    fn insert_text(&self, h: &Held, text: &str) -> Res<()> {
        self.set(*h, |n| n.value += text);
        self.did(format!("insert {text}"))
    }
    fn type_keys(&self, text: &str) -> Res<()> {
        self.did(format!("keys {text}"))
    }
    fn chord(&self, held: &[&str], key: &str) -> Res<()> {
        self.did(format!("chord {}", spoken(held, key)))
    }
    fn scroll(&self, h: &Held, dx: i32, dy: i32) -> Res<()> {
        self.did(format!("scroll {} {dx} {dy}", h.1))
    }
    fn picture(&self, h: &Held) -> Res<Vec<u8>> {
        self.did(format!("picture {}", h.1))?;
        Ok(b"png".to_vec())
    }
}

fn n(depth: usize, role: &str, name: &str) -> Node {
    let editable = matches!(role, "text_field" | "text_area" | "combo_box");
    Node {
        depth,
        role: role.into(),
        name: name.into(),
        visible: true,
        enabled: true,
        editable,
        presses: matches!(role, "button" | "link"),
        active: role == "window",
        ..Node::default()
    }
}

fn app(pid: u32, name: &str) -> App {
    App {
        pid,
        name: name.into(),
        path: format!("/usr/bin/{}", name.to_lowercase()),
        front: false,
    }
}

/// Mail (pid 5) with a message being written, a terminal (6), and Brahma's page in a browser (7).
fn desk() -> (Rc<Fake>, Hands<Rc<Fake>>) {
    let f = Fake::default();
    *f.apps.borrow_mut() = vec![app(5, "Mail"), app(6, "Terminal"), app(7, "Browser")];
    let mut secret = n(2, "text_field", "Password");
    (secret.password, secret.value) = (true, "hunter2".into());
    f.trees.borrow_mut().insert(
        5,
        vec![
            n(0, "application", "Mail"),
            n(1, "window", "New message"),
            n(2, "group", ""),
            n(3, "text_field", "To"),
            n(3, "text_area", "Body"),
            n(3, "button", "Send"),
            n(3, "button", "Bold"),
            secret,
            n(2, "combo_box", "Font"),
            n(2, "list_item", "report.pdf"),
        ],
    );
    let mut other = n(1, "window", "News - Browser");
    other.active = false;
    f.trees.borrow_mut().insert(
        7,
        vec![
            n(0, "application", "Browser"),
            n(1, "window", "Brahma Chat - Browser"),
            n(2, "button", "Always allow"),
            other,
            n(2, "link", "Weather"),
        ],
    );
    f.raises.set(true);
    f.front.set(5);
    let f = Rc::new(f);
    (f.clone(), Hands::new(f))
}

fn plan(h: &mut Hands<Rc<Fake>>, tool: &str, args: Value) -> Value {
    h.answer(&json!({"id": 1, "op": "plan", "tool": tool, "args": args}).to_string())
}

fn carry_out(h: &mut Hands<Rc<Fake>>, plan: &Value) -> Value {
    h.answer(&json!({"id": 2, "op": "do", "plan": plan["ok"]["plan"]}).to_string())
}

fn go(h: &mut Hands<Rc<Fake>>, tool: &str, args: Value) -> Value {
    let p = plan(h, tool, args);
    assert!(p["error"].is_null(), "{p}");
    carry_out(h, &p)
}

/// The ref of the line that holds `what`.
fn find(h: &mut Hands<Rc<Fake>>, app: &str, what: &str) -> String {
    let seen = go(h, "look_at_app", json!({"app": app}));
    let seen = seen["ok"]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{seen}"));
    let line = seen
        .lines()
        .find(|l| l.contains(what))
        .unwrap_or_else(|| panic!("no {what} in {seen}"));
    line.split_whitespace().next().unwrap().into()
}

fn error(v: &Value) -> &str {
    v["error"]
        .as_str()
        .unwrap_or_else(|| panic!("not refused: {v}"))
}

#[test]
fn a_look_is_lines_with_refs_and_never_a_password() {
    let (_, mut h) = desk();
    let got = go(&mut h, "look_at_app", json!({"app": "mail"}));
    assert_eq!(
        got["ok"]["text"],
        "e1 window \"New message\"\n e2 text_field \"To\"\n e3 text_area \"Body\"\n e4 button \"Send\"\n e5 button \"Bold\"\n \
         e6 text_field \"Password\" (a password: only the owner types it)\n e7 combo_box \"Font\"\n e8 list_item \"report.pdf\"\n"
    );
    let some = go(
        &mut h,
        "look_at_app",
        json!({"app": "Mail", "find": "BUTTON send"}),
    );
    assert_eq!(some["ok"]["text"], "e9 button \"Send\"\n");
    // a ref of an earlier look is still good, in its own app only
    assert!(plan(&mut h, "press", json!({"app": "Mail", "ref": "e4"}))["error"].is_null());
    assert!(error(&plan(
        &mut h,
        "press",
        json!({"app": "Browser", "ref": "e4"})
    ))
    .contains("look_at_app"));
}

#[test]
fn a_long_look_ends_and_says_so() {
    let (f, mut h) = desk();
    f.trees
        .borrow_mut()
        .get_mut(&5)
        .unwrap()
        .extend((0..2000).map(|i| n(2, "button", &format!("Row number {i}"))));
    let got = go(&mut h, "look_at_app", json!({"app": "Mail"}));
    let got = got["ok"]["text"].as_str().unwrap();
    assert!(got.len() < LOOK_CHARS + 200 && got.contains("look again with find"));
}

#[test]
fn the_owner_is_told_what_a_press_does() {
    let (f, mut h) = desk();
    for (what, how, kind) in [
        ("Send", "once", "send"),
        ("Bold", "once", "use_app"),
        ("report", "twice", "other"),
        ("report", "once", "use_app"),
    ] {
        let r = find(&mut h, "Mail", what);
        let p = plan(
            &mut h,
            "press",
            json!({"app": "Mail", "ref": r, "how": how}),
        );
        assert_eq!(p["ok"]["kind"], kind, "{p}");
        assert_eq!(
            p["ok"]["app"],
            json!({"name": "Mail", "path": "/usr/bin/mail", "remember": true})
        );
    }
    assert!(f.did.borrow().is_empty(), "a plan changes nothing");
}

#[test]
fn a_press_is_of_the_button_the_owner_saw() {
    let (f, mut h) = desk();
    let r = find(&mut h, "Mail", "Bold");
    let p = plan(&mut h, "press", json!({"app": "Mail", "ref": r}));
    f.set((5, 6), |n| n.name = "Delete all".into());
    assert!(error(&carry_out(&mut h, &p)).contains("changed"));
    f.set((5, 6), |n| n.name = "Bold".into());
    let p = plan(&mut h, "press", json!({"app": "Mail", "ref": r}));
    assert!(carry_out(&mut h, &p)["ok"]["text"]
        .as_str()
        .unwrap()
        .starts_with("Pressed “Bold”"));
    assert_eq!(*f.did.borrow(), ["press 6"]);
    assert!(
        error(&carry_out(&mut h, &p)).contains("not there"),
        "a yes is for one press"
    );
}

#[test]
fn a_click_needs_the_app_in_front() {
    let (f, mut h) = desk();
    let r = find(&mut h, "Mail", "report");
    f.front.set(7);
    go(&mut h, "press", json!({"app": "Mail", "ref": r}));
    assert_eq!(
        (f.front.get(), f.did.borrow().last().unwrap().as_str()),
        (5, "click 9 Once")
    );
    f.front.set(7);
    f.raises.set(false);
    assert!(error(&go(&mut h, "press", json!({"app": "Mail", "ref": r}))).contains("front"));
    assert_eq!(f.did.borrow().len(), 1);
}

#[test]
fn text_goes_into_the_field_and_never_into_a_password() {
    let (f, mut h) = desk();
    let r = find(&mut h, "Mail", "Body");
    go(
        &mut h,
        "type_text",
        json!({"app": "Mail", "ref": r, "text": "Hello\nthere"}),
    );
    go(
        &mut h,
        "type_text",
        json!({"app": "Mail", "ref": r, "text": "!"}),
    );
    assert_eq!(f.trees.borrow()[&5][4].value, "Hello\nthere!");
    // a field that takes no text any other way gets the keys
    let r = find(&mut h, "Mail", "Font");
    go(
        &mut h,
        "type_text",
        json!({"app": "Mail", "ref": r, "text": "Arial"}),
    );
    assert_eq!(f.did.borrow().last().unwrap(), "keys Arial");
    // a text area that does too: a new line, not Enter, which would send it
    f.typed_only.set(true);
    let r = find(&mut h, "Mail", "Body");
    go(
        &mut h,
        "type_text",
        json!({"app": "Mail", "ref": r, "text": "a\nb", "replace": true}),
    );
    f.typed_only.set(false);
    let did = f.did.borrow().clone();
    assert_eq!(
        did[did.len() - 4..],
        [
            if cfg!(target_os = "macos") {
                "chord Cmd+A"
            } else {
                "chord Ctrl+A"
            },
            "keys a",
            "chord Shift+Enter",
            "keys b"
        ]
    );
    for (what, text, why) in [
        ("Password", "x", "password"),
        ("Send", "x", "not a field"),
        ("To", "a\nb", "one line"),
        ("To", "http://127.1:80/chat", "Brahma"),
    ] {
        let r = find(&mut h, "Mail", what);
        assert!(
            error(&plan(
                &mut h,
                "type_text",
                json!({"app": "Mail", "ref": r, "text": text})
            ))
            .contains(why),
            "{what}"
        );
    }
}

#[test]
fn enter_is_asked_about_and_keys_stay_in_the_app() {
    let (f, mut h) = desk();
    f.set((5, 4), |n| n.focused = true);
    let p = plan(
        &mut h,
        "press_keys",
        json!({"app": "Mail", "keys": "Ctrl+Return"}),
    );
    assert_eq!(
        (&p["ok"]["kind"], &p["ok"]["title"]),
        (&json!("send"), &json!("Press Ctrl+Enter in Mail"))
    );
    assert!(carry_out(&mut h, &p)["error"].is_null());
    // the keyboard moved to the password after the plan
    let p = plan(&mut h, "press_keys", json!({"app": "Mail", "keys": "a"}));
    f.set((5, 4), |n| n.focused = false);
    f.set((5, 7), |n| n.focused = true);
    assert!(error(&carry_out(&mut h, &p)).contains("password"));
    assert_eq!(*f.did.borrow(), ["chord Ctrl+Enter"]);
    // with two things that say they have the keyboard, the careful answer counts
    f.set((5, 4), |n| n.focused = true);
    assert!(error(&plan(
        &mut h,
        "press_keys",
        json!({"app": "Mail", "keys": "a"})
    ))
    .contains("password"));
    let leaves = match cfg!(target_os = "macos") {
        true => "cmd+tab",
        false => "ctrl+alt+t",
    };
    for keys in ["", "ctrl+", "hyper+a", "ab", "f13", leaves] {
        error(&plan(
            &mut h,
            "press_keys",
            json!({"app": "Mail", "keys": keys}),
        ));
    }
}

#[test]
fn terminals_and_brahma_itself_are_out_of_reach() {
    let (f, mut h) = desk();
    assert!(error(&plan(&mut h, "look_at_app", json!({"app": "Terminal"}))).contains("sandbox"));
    assert!(error(&plan(&mut h, "open_app", json!({"name": "Terminal"}))).contains("sandbox"));
    assert_eq!(
        go(&mut h, "list_apps", json!({}))["ok"]["text"],
        "Browser\nMail"
    );
    // Brahma's window is not shown; another window of the same browser is
    let got = go(&mut h, "look_at_app", json!({"app": "Browser"}));
    assert_eq!(
        got["ok"]["text"],
        "e1 window \"News - Browser\"\n e2 link \"Weather\"\n"
    );
    // and keys would go to Brahma's window, which is the one in front
    error(&plan(
        &mut h,
        "press_keys",
        json!({"app": "Browser", "keys": "tab"}),
    ));
    error(&go(&mut h, "picture_of_app", json!({"app": "Browser"})));
    f.set((7, 1), |n| n.active = false);
    f.set((7, 3), |n| n.active = true);
    assert!(go(
        &mut h,
        "press_keys",
        json!({"app": "Browser", "keys": "tab"})
    )["error"]
        .is_null());
}

#[test]
fn an_app_that_closed_is_not_worked() {
    let (f, mut h) = desk();
    let r = find(&mut h, "Mail", "Bold");
    let p = plan(&mut h, "press", json!({"app": "Mail", "ref": r}));
    f.apps.borrow_mut()[0].path = "/tmp/other".into();
    assert!(error(&carry_out(&mut h, &p)).contains("not open"));
}

#[test]
fn the_rest_of_the_requests() {
    let (f, mut h) = desk();
    let ready = h.answer(r#"{"id": 9, "op": "ready"}"#);
    assert_eq!(
        ready,
        json!({"id": 9, "ok": {"control": null, "pictures": "turn it on"}})
    );
    // the system asks only about what it is told to
    assert!(f.did.borrow().is_empty());
    h.answer(r#"{"op": "ready", "ask": ["pictures"]}"#);
    assert_eq!(*f.did.borrow(), ["ask pictures"]);
    assert_eq!(
        go(&mut h, "picture_of_app", json!({"app": "Mail"}))["ok"]["png"],
        "cG5n"
    );
    assert!(error(&h.answer("nonsense")).contains("not a request"));
    assert!(error(&plan(&mut h, "fly", json!({}))).contains("no tool"));
}
