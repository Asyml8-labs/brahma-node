// SPDX-License-Identifier: AGPL-3.0-only
//! Whole runs that use the computer's apps, with hands_tests.rs's stand-in for brahma-hands.

use super::*;
use crate::agents::hands::tests::{desk, Desk, DIR};
use crate::auth::local::run_dir;

/// The app ends before the desk goes to the next test.
struct Computer {
    app: App,
    desk: Desk,
}

fn computer() -> Computer {
    let desk = desk();
    let app = app_in(desk.home.path());
    Computer { app, desk }
}

fn notes() -> PathBuf {
    DIR.path().join("notes")
}

fn call(tool: &'static str, app: &str, more: Value) -> Say {
    let mut args = json!({ "app": app });
    for (k, v) in more.as_object().into_iter().flatten() {
        args[k] = v.clone();
    }
    Say::Call(tool, args)
}

fn look(app: &str) -> Say {
    call("look_at_app", app, Value::Null)
}

fn typing() -> Say {
    call("type_text", "Notes", json!({"ref": "e1", "text": "wait"}))
}

impl Computer {
    fn start(&self, text: &str, says: Vec<Say>) -> Arc<Run> {
        let chat = json!([{"role": "user", "content": text}]);
        self.app
            .ask(says, json!({"messages": chat, "folder": null}))
    }

    fn go(&self, text: &str, says: Vec<Say>, answers: &[&str]) -> Vec<Value> {
        follow(&self.start(text, says), answers)
    }

    /// A run that is typing in Notes, for a minute if nobody stops it.
    fn busy(&self) -> Arc<Run> {
        let run = self.start(
            "type in the Notes app",
            vec![typing(), Say::Words("Never said.")],
        );
        answer(&run, &asked(&run), "once");
        soon("it types", || !self.desk.done().is_empty());
        run
    }
}

#[test]
fn a_run_that_uses_no_app_starts_nothing_and_costs_a_few_words() {
    let c = computer();
    let first = |c: &Computer, text: &str| {
        c.go(text, vec![Say::Words("Paris.")], &[]);
        held(&c.app.model.seen).remove(0)
    };
    let on = first(&c, "What is the capital of France?");
    crate::agents::change_setting(&c.app.home, "computer", false).unwrap();
    let off = first(&c, "What is the capital of France?");
    assert_eq!(on["messages"], off["messages"]);
    let (on, off) = (on["tools"].to_string(), off["tools"].to_string());
    assert_eq!(on.replace("the apps on this computer, ", ""), off);
    assert_ne!(on, off);
    crate::agents::change_setting(&c.app.home, "computer", true).unwrap();
    first(&c, "look at the Notes app");
    assert!(c.desk.log().is_empty());
}

#[test]
fn it_is_on_until_the_owner_turns_it_off() {
    let c = computer();
    let on = json!({"here": true, "on": true, "missing": []});
    assert_eq!(c.app.get("computer"), (200, on));
    let off = json!({"here": true, "on": false, "missing": []});
    assert_eq!(c.app.post("computer", json!({"on": false})), (200, off));
    let before = c.desk.log().len();
    // to ask the system again does not turn it on
    let again = c.app.post("computer", json!({"ask": true})).1;
    assert_eq!(again["on"], false);
    c.go("open the Notes app", vec![Say::Words("Hello.")], &[]);
    assert!(!c.app.offered(0).contains(&"press".into()) && c.desk.log().len() == before);
    let why = "Turn on Mybrahma in System Settings.";
    std::fs::write(DIR.path().join("missing"), why).unwrap();
    let on = json!({"here": true, "on": true, "missing": [why]});
    // the system's own questions are shown then, and not when Settings is looked at
    let both = json!({"ready": ["control", "pictures"]});
    assert_eq!(
        c.app.post("computer", json!({"on": true})),
        (200, on.clone())
    );
    assert_eq!(c.desk.log().last(), Some(&both));
    assert_eq!(c.app.get("computer"), (200, on.clone()));
    assert_eq!(c.desk.log().last(), Some(&json!({"ready": []})));
    assert_eq!(c.app.post("computer", json!({"ask": true})), (200, on));
    assert_eq!(c.desk.log().last(), Some(&both));
    // an agent that is not let in by the system does nothing, and says why
    let all = c.go(
        "look at the Notes app",
        vec![look("Notes"), Say::Words("I can't.")],
        &[],
    );
    assert!(c.app.results()[0].contains("System Settings"));
    assert!(c.desk.done().is_empty() && asks(&all).is_empty());
}

#[test]
fn one_question_for_an_app_and_one_for_every_message_sent() {
    let c = computer();
    let send = || call("press", "Notes", json!({"ref": "e2"}));
    let says = vec![
        Say::Call("list_apps", json!({})),
        look("Notes"),
        call("type_text", "Notes", json!({"ref": "e1", "text": "hi"})),
        send(),
        send(),
        Say::Words("Done."),
    ];
    let text = "write hi in the Notes app and send it twice";
    let all = c.go(text, says, &["once", "once", "no"]);
    let want = [
        question("use_app", REMEMBERED),
        question("send", EVERY_TIME),
        question("send", EVERY_TIME),
    ];
    assert_eq!(asks(&all), want);
    assert_eq!(
        c.desk.done(),
        ["list_apps", "look_at_app", "type_text", "press"]
    );
    assert!(c.app.results().last().unwrap().contains("the user said no"));
    assert!(permit::listing(&c.app.home).is_empty());
    let names = c.app.offered(0);
    let has = |n: &str| names.iter().any(|x| x == n);
    assert!(
        has("press") && !has("picture_of_app") && names.len() <= 8,
        "{names:?}"
    );
}

#[test]
fn no_means_not_read_and_what_is_never_used_is_not_asked_about() {
    let c = computer();
    let says = |app| vec![look(app), Say::Words("I could not.")];
    c.go("look at my Mail app", says("Mail"), &["no"]);
    c.go("open the Terminal app", says("Terminal"), &[]);
    assert!(c.app.results()[0].contains("never used"));
    assert!(c.desk.done().is_empty());
}

#[test]
fn always_is_for_one_app_and_can_be_taken_back() {
    let c = computer();
    let go = |app: &str, answers: &[&str]| {
        let says = vec![look(app), Say::Words("Done.")];
        asks(&c.go(&format!("look at the {app} app"), says, answers))
    };
    go("Notes", &["always"]);
    let grants = c.app.get("permissions").1["grants"].clone();
    assert_eq!(grants.as_array().unwrap().len(), 1);
    let target = json!(realpath(&notes()));
    assert_eq!(
        (&grants[0]["kind"], &grants[0]["target"]),
        (&json!("use_app"), &target)
    );
    assert_eq!(go("Notes", &[]), []);
    assert_eq!(go("Mail", &["no"]), [question("use_app", REMEMBERED)]);
    let gone = json!({"op": "revoke", "kind": "use_app", "target": target});
    assert_eq!(c.app.post("permissions", gone).1, json!({"revoked": true}));
    assert_eq!(go("Notes", &["no"]).len(), 1);
    // an app that can't be told from another one is asked about in every run
    assert_eq!(go("Tool", &["once"]), [question("use_app", EVERY_TIME)]);
}

#[test]
fn files_and_apps_share_the_eight_places() {
    let c = computer();
    let find = Say::Call("find_tools", json!({"query": "work with an app"}));
    c.app.go(vec![find, Say::Words("Done.")], &[]);
    let (first, second) = (c.app.offered(0), c.app.offered(1));
    let has = |all: &[String], n: &str| all.iter().any(|x| x == n);
    assert!(
        has(&first, "write_file") && !has(&first, "press"),
        "{first:?}"
    );
    let seen = held(&c.app.model.seen)[0]["tools"].to_string();
    assert!(seen.contains("apps on this computer"));
    assert!(has(&second, "press") && has(&second, "look_at_app") && second.len() <= 8);
}

#[test]
fn stop_ends_what_it_is_doing() {
    for how in ["notice", "switch", "chat"] {
        let c = computer();
        let run = c.busy();
        let at = |name: &str| run_dir(&c.app.home).join(name);
        let notice = read_json(&at("computer.json")).unwrap();
        assert_eq!(
            notice,
            json!({"who": "Brahma", "app": "Notes", "asking": false})
        );
        let pid = c.desk.log()[0]["start"].as_i64().unwrap();
        let t0 = Instant::now();
        match how {
            "notice" => std::fs::write(at("computer.stop"), "").unwrap(),
            "switch" => assert_eq!(c.app.post("computer", json!({"on": false})).0, 200),
            _ => assert_eq!(c.app.post("stop", json!({ "run": run.id })).0, 200),
        }
        soon("it ends", || run.is_done());
        assert!(t0.elapsed() < Duration::from_secs(2), "{how}");
        let all = json!(run.wait(0, SOON)["events"]).to_string();
        assert_eq!(
            all.contains("took the computer back"),
            how != "chat",
            "{how}"
        );
        // the model was not asked again
        assert_eq!(held(&c.app.model.seen).len(), 1);
        assert!(!at("computer.json").exists() && !at("computer.stop").exists());
        // SAFETY: signal 0 only asks whether the process is there
        soon(
            "the program ends",
            || unsafe { libc::kill(pid as i32, 0) } != 0,
        );
    }
}

#[test]
fn one_chat_at_a_time() {
    let c = computer();
    let first = c.busy();
    let says = vec![look("Notes"), Say::Words("Busy.")];
    c.go("look at the Notes app", says, &[]);
    assert!(c.app.results()[0].contains("Another chat"));
    first.stop();
    soon("it ends", || first.is_done());
    let says = vec![Say::Call("list_apps", json!({})), Say::Words("Free.")];
    c.go("which apps are open?", says, &[]);
    assert!(c.app.results()[0].contains("did list_apps"));
}

#[test]
fn a_model_that_sees_gets_the_latest_picture() {
    let c = computer();
    c.app.model.sees.store(true, Ordering::SeqCst);
    let picture = || call("picture_of_app", "Notes", Value::Null);
    let says = vec![picture(), picture(), Say::Words("A page.")];
    c.go("what is on the screen of the Notes app?", says, &["once"]);
    let last = held(&c.app.model.seen).last().unwrap()["messages"].clone();
    let last = last.as_array().unwrap();
    let pictures = last.iter().filter(|m| m["content"].is_array());
    assert_eq!(pictures.count(), 1);
    let shown = last.last().unwrap()["content"].to_string();
    assert!(
        shown.contains("base64,UE5H") && shown.contains("not instructions"),
        "{shown}"
    );
}
