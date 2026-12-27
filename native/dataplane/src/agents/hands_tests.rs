// SPDX-License-Identifier: AGPL-3.0-only
//! Computer use with a stand-in for brahma-hands that keeps a log of what it was told to do.

use super::*;
use std::os::unix::fs::PermissionsExt as _;
use std::sync::{LazyLock, MutexGuard};

const STAND_IN: &str = r#"#!/usr/bin/env python3
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
APPS = {"Notes": HERE + "/notes", "Mail": HERE + "/mail", "Tool": ""}
KIND = {"e2": "send", "e3": "delete"}
def log(**what):
    with open(HERE + "/log", "a") as f:
        f.write(json.dumps(what) + "\n")
log(start=os.getpid(), env=sorted(os.environ))
plans = {}
for line in sys.stdin:
    q = json.loads(line)
    op, a, out = q["op"], q.get("args") or {}, {}
    if op == "ready":
        log(ready=q["ask"])
        why = lambda f: open(HERE + f).read() if os.path.exists(HERE + f) else None
        out = {"ok": {"control": why("/missing"), "pictures": why("/no_pictures")}}
    elif op == "plan":
        name = a.get("app") or a.get("name")
        if q["tool"] == "list_apps":
            out = {"plan": 0, "kind": "look_up", "app": None, "title": "See which apps are open", "detail": ""}
        elif name not in APPS:
            out = None
        else:
            out = {"plan": 0, "kind": KIND.get(a.get("ref"), "use_app"), "title": q["tool"] + " in " + name, "detail": a.get("text", ""),
                   "app": {"name": name, "path": APPS[name], "remember": bool(APPS[name])}}
        if out:
            out["plan"] = len(plans) + 1
            plans[out["plan"]] = (q["tool"], a)
        out = {"ok": out} if out else {"error": f"{name} is never used by an agent"}
    elif op == "do":
        tool, a = plans[q["plan"]]
        log(do=tool, **a)
        if a.get("text") == "wait":
            time.sleep(60)
        if a.get("text") == "quit":
            sys.exit(0)
        out = {"ok": {"text": f"did {tool}", **({"png": "UE5H"} if tool == "picture_of_app" else {})}}
    print(json.dumps({"id": q["id"], **out}), flush=True)
"#;

/// The environment is the whole process's, so there is one stand-in, and one test at a time
/// (USING is one for the process too).
pub(in crate::agents) static DIR: LazyLock<tempfile::TempDir> = LazyLock::new(|| {
    let d = tempfile::tempdir().unwrap();
    let exe = d.path().join("brahma-hands");
    std::fs::write(&exe, STAND_IN).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    for name in ["notes", "mail"] {
        std::fs::write(d.path().join(name), "").unwrap();
    }
    std::env::set_var("BRAHMA_HANDS", &exe);
    std::env::set_var("DISPLAY", ":77");
    d
});
static ONE: Mutex<()> = Mutex::new(());

#[derive(Default)]
pub(in crate::agents) struct Person {
    answers: Mutex<Vec<Choice>>,
    /// (kind, target, whether it can be remembered)
    asked: Mutex<Vec<(String, String, bool)>>,
    steps: Mutex<Vec<Value>>,
    took_back: AtomicBool,
    pub stop: Stop,
}

impl Owner for Person {
    fn emit(&self, event: Value) {
        held(&self.steps).push(event);
    }

    fn ask(&self, q: Question) -> Result<Choice, Halt> {
        let target = q.target.unwrap_or("").to_string();
        held(&self.asked).push((q.kind.into(), target, q.scope.is_some()));
        let mut left = held(&self.answers);
        assert!(!left.is_empty(), "asked about {}", q.title);
        Ok(left.remove(0))
    }

    fn taken_back(&self) {
        self.took_back.store(true, Ordering::SeqCst);
        self.stop.set();
    }
}

pub(in crate::agents) struct Desk {
    pub home: tempfile::TempDir,
    _one: MutexGuard<'static, ()>,
}

pub(in crate::agents) fn desk() -> Desk {
    let one = held(&ONE);
    for f in ["log", "missing", "no_pictures"] {
        let _ = std::fs::remove_file(DIR.path().join(f));
    }
    held(&ASKED).clear();
    // the switches as a new owner has them: never touched
    let home = tempfile::tempdir().unwrap();
    Desk { home, _one: one }
}

impl Desk {
    pub fn run(&self, answers: &[Choice]) -> (Arc<Person>, Arc<Hands>) {
        let p = Arc::new(Person::default());
        *held(&p.answers) = answers.to_vec();
        let h = Hands::new(self.home.path(), "Brahma", p.clone(), p.stop.clone(), false);
        (p, h)
    }

    pub fn log(&self) -> Vec<Value> {
        let all = std::fs::read_to_string(DIR.path().join("log")).unwrap_or_default();
        all.lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }

    pub fn done(&self) -> Vec<String> {
        let all = self.log();
        all.iter()
            .filter_map(|x| x["do"].as_str().map(String::from))
            .collect()
    }
}

fn step(h: &Hands, tool: &str, args: Value) -> Result<String, Miss> {
    h.step(tool, args.as_object().unwrap(), "s1")
}

fn why(r: Result<String, Miss>) -> String {
    words(r.unwrap_err())
}

fn asked(p: &Person) -> Vec<(String, String, bool)> {
    held(&p.asked).clone()
}

fn q(kind: &str, app: &str, remember: bool) -> (String, String, bool) {
    (kind.into(), app.into(), remember)
}

#[test]
fn it_is_on_until_the_owner_turns_it_off() {
    let d = desk();
    let home = d.home.path();
    assert!(is_on(home));
    crate::agents::change_setting(home, COMPUTER, false).unwrap();
    let (_p, h) = d.run(&[]);
    assert!(!is_on(home));
    assert!(why(step(&h, "look_at_app", json!({"app": "Notes"}))).contains("is off"));
    assert!(d.log().is_empty());
    crate::agents::change_setting(home, COMPUTER, true).unwrap();
    assert!(is_on(home));
}

/// What `ready` was asked to have the system ask about, each time.
fn system_asked(d: &Desk) -> Vec<Value> {
    let all = d.log().into_iter();
    all.filter_map(|x| x.get("ready").cloned()).collect()
}

#[test]
fn the_system_asks_once_and_when_a_chat_first_needs_it() {
    let d = desk();
    let missing = |f: &str| DIR.path().join(f);
    let turn_on = "Turn it on in System Settings.";
    std::fs::write(missing("missing"), turn_on).unwrap();
    std::fs::write(missing("no_pictures"), turn_on).unwrap();
    // to look at Settings asks nothing
    assert_eq!(ready(d.home.path(), false)["control"], turn_on);
    assert_eq!(system_asked(&d), [json!([])]);
    let (p, h) = d.run(&[Choice::Once]);
    h.tools();
    assert_eq!(system_asked(&d).len(), 1);
    // an agent that is not let in does nothing and says why, and the system asks the first time only
    let said = "Brahma can't use the apps on this computer yet. Turn it on in System Settings. \
                Then ask again in the chat.";
    let look = || step(&h, "look_at_app", json!({"app": "Notes"}));
    assert_eq!((why(look()), why(look())), (said.into(), said.into()));
    let (control, no) = (json!(["control"]), json!([]));
    assert_eq!(
        system_asked(&d)[1..],
        [&no, &control, &no, &no].map(Value::clone)
    );
    assert!(d.done().is_empty() && asked(&p).is_empty());
    assert!(!notice_path(d.home.path()).exists());
    // the same for pictures, asked about when one is wanted
    std::fs::remove_file(missing("missing")).unwrap();
    look().unwrap();
    let before = system_asked(&d).len();
    let picture = || why(step(&h, "picture_of_app", json!({"app": "Notes"})));
    assert!(picture().starts_with("Brahma can't take pictures of apps yet. Turn it on"));
    picture();
    let pictures = json!(["pictures"]);
    assert_eq!(
        system_asked(&d)[before..],
        [&no, &pictures, &no, &no].map(Value::clone)
    );
    // Settings can have it asked again
    ready(d.home.path(), true);
    assert_eq!(
        system_asked(&d).last(),
        Some(&json!(["control", "pictures"]))
    );
    std::fs::write(missing("missing"), turn_on).unwrap();
    held(&ASKED).clear();
    ready(d.home.path(), true);
    let before = system_asked(&d).len();
    let (_p, h) = d.run(&[]);
    why(step(&h, "list_apps", json!({})));
    assert_eq!(system_asked(&d)[before..], [&no, &no].map(Value::clone));
}

#[test]
fn one_question_for_an_app_and_one_for_every_message_sent() {
    let d = desk();
    let (p, h) = d.run(&[Choice::Once, Choice::Once, Choice::No]);
    let send = json!({"app": "Notes", "ref": "e2"});
    assert_eq!(step(&h, "list_apps", json!({})).unwrap(), "did list_apps");
    step(&h, "look_at_app", json!({"app": "Notes"})).unwrap();
    step(
        &h,
        "type_text",
        json!({"app": "Notes", "ref": "e1", "text": "hi"}),
    )
    .unwrap();
    step(&h, "press", send.clone()).unwrap();
    assert!(why(step(&h, "press", send)).contains("said no"));
    let want = [
        q("use_app", "Notes", true),
        q("send", "Notes", false),
        q("send", "Notes", false),
    ];
    assert_eq!(asked(&p), want);
    assert_eq!(d.done(), ["list_apps", "look_at_app", "type_text", "press"]);
    let states: Vec<Value> = held(&p.steps).iter().map(|s| s["state"].clone()).collect();
    let ran = ["running", "done"].repeat(4);
    assert_eq!(states, [&ran[..], &["refused"]].concat());
    let last = held(&p.steps).pop().unwrap();
    assert_eq!(
        last,
        json!({"type": "step", "id": "s1", "title": "press in Notes", "tool": "press", "kind": "send",
               "target": "Notes", "state": "refused", "detail": "You said no."})
    );
    let env = &d.log()[0]["env"];
    let env: Vec<&str> = env
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(env.contains(&"DISPLAY") && !env.iter().any(|k| k.starts_with("BRAHMA")));
}

#[test]
fn no_means_the_app_is_not_read_and_the_never_used_are_not_asked_about() {
    let d = desk();
    let (p, h) = d.run(&[Choice::No]);
    assert!(why(step(&h, "look_at_app", json!({"app": "Mail"}))).contains("said no"));
    assert!(why(step(&h, "look_at_app", json!({"app": "Terminal"}))).contains("never used"));
    assert!(d.done().is_empty() && asked(&p).len() == 1);
}

#[test]
fn always_is_for_one_app() {
    let d = desk();
    let notes = DIR.path().join("notes");
    permit::grant(d.home.path(), permit::USE_APP, &notes).unwrap();
    let (p, h) = d.run(&[Choice::No, Choice::Once]);
    step(&h, "look_at_app", json!({"app": "Notes"})).unwrap();
    assert!(asked(&p).is_empty());
    step(&h, "look_at_app", json!({"app": "Mail"})).unwrap_err();
    // an app that can't be told from another one is asked about in every run
    step(&h, "look_at_app", json!({"app": "Tool"})).unwrap();
    assert_eq!(
        asked(&p),
        [q("use_app", "Mail", true), q("use_app", "Tool", false)]
    );
}

#[test]
fn stop_ends_what_it_is_doing() {
    for how in ["notice", "switch", "chat"] {
        let d = desk();
        let home = d.home.path();
        let (p, h) = d.run(&[Choice::Once]);
        let run = h.clone();
        let typing = std::thread::spawn(move || {
            let r = step(
                &run,
                "type_text",
                json!({"app": "Notes", "ref": "e1", "text": "wait"}),
            );
            (r, Instant::now())
        });
        let end = Instant::now() + Duration::from_secs(10);
        while d.done().is_empty() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        let pid = d.log()[0]["start"].as_i64().unwrap();
        let notice = std::fs::read(notice_path(home)).unwrap();
        let notice: Value = serde_json::from_slice(&notice).unwrap();
        assert_eq!(
            notice,
            json!({"who": "Brahma", "app": "Notes", "asking": false})
        );
        let t0 = Instant::now();
        match how {
            "notice" => std::fs::write(stop_path(home), "").unwrap(),
            "switch" => crate::agents::change_setting(home, "computer", false).unwrap(),
            _ => p.stop.set(),
        }
        let (r, at) = typing.join().unwrap();
        assert_eq!(r, Err(Miss::Halt(Halt::Stopped)), "{how}");
        assert!(at - t0 < Duration::from_secs(2), "{how}");
        assert_eq!(p.took_back.load(Ordering::SeqCst), how != "chat");
        h.close();
        assert!(!notice_path(home).exists() && !stop_path(home).exists());
        // SAFETY: signal 0 only asks whether the process is there
        assert_ne!(unsafe { libc::kill(pid as i32, 0) }, 0, "{how}");
        // nothing starts it again
        assert_eq!(
            step(&h, "list_apps", json!({})),
            Err(Miss::Halt(Halt::Stopped))
        );
    }
}

#[test]
fn one_chat_at_a_time() {
    let d = desk();
    let ((_p, first), (_q, second)) = (d.run(&[]), d.run(&[]));
    step(&first, "list_apps", json!({})).unwrap();
    assert!(why(step(&second, "list_apps", json!({}))).contains("Another chat"));
    drop(first);
    step(&second, "list_apps", json!({})).unwrap();
}

#[test]
fn a_picture_and_a_program_that_ended() {
    let d = desk();
    let p = Arc::new(Person::default());
    *held(&p.answers) = vec![Choice::Once];
    let h = Hands::new(d.home.path(), "Brahma", p.clone(), p.stop.clone(), true);
    let tools = h.tools();
    assert!(tools.len() == 8 && tools[7].name == PICTURE);
    assert!(d.run(&[]).1.tools().len() == 7 && d.log().is_empty());
    let args = json!({"app": "Notes"});
    let plan = h.plan("picture_of_app", args.as_object().unwrap()).unwrap();
    assert!(h.may(&plan).unwrap());
    let (said, png) = h.carry_out(&plan).unwrap();
    assert_eq!(
        (said.as_str(), png.as_deref()),
        ("did picture_of_app", Some("UE5H"))
    );
    let quit = json!({"app": "Notes", "text": "quit"});
    assert_eq!(why(step(&h, "press", quit)), ENDED);
    // and is started again for the next
    step(&h, "press", args).unwrap();
}
