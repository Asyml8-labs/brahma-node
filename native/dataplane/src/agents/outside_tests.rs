// SPDX-License-Identifier: AGPL-3.0-only
//! The parts of a run by an outside agent. Whole runs are in tests/agents_outside.rs.

use super::*;
use std::fs;

fn dir() -> (tempfile::TempDir, PathBuf) {
    let d = tempfile::tempdir().unwrap();
    let root = real(d.path()).unwrap();
    (d, root)
}

#[test]
fn deleting_commands() {
    for c in [
        "rm x",
        "ls; rm -rf /",
        "a && /bin/rm x",
        "find . -name x -delete",
        "git clean -fd",
        "sudo rm x",
        "echo $(rm x)",
        "ls | xargs rm",
        "Remove-Item x",
        "A=1\nrm x",
    ] {
        assert!(acp::deletes(c), "{c}");
    }
    for c in [
        "npm run format",
        "echo confirm",
        "git rm-notes",
        "ls rm.txt",
        "make firmware",
    ] {
        assert!(!acp::deletes(c), "{c}");
    }
}

#[test]
fn history_is_context() {
    let long = "é".repeat(30_000);
    let said = with_history(
        "Now do it",
        &[
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": long}),
            json!({"role": "system", "content": "no"}),
        ],
    );
    assert!(said.ends_with("The task now:\n\nNow do it"));
    assert!(said.contains("[earlier messages left out]\né") && said.chars().count() < 25_000);
    assert_eq!(with_history("Now do it", &[]), "Now do it");
    let said = with_history("b", &[json!({"role": "user", "content": "a"})]);
    assert!(said.contains("\n\nUser: a\n\n") && !said.contains("left out"));
}

#[test]
fn folders_it_will_not_work_in() {
    let (_d, user) = dir();
    let home = user.join("brahma");
    for d in ["brahma/in", ".ssh/x", "project"] {
        fs::create_dir_all(user.join(d)).unwrap();
    }
    let may = |p: &Path| super::folder(Some(p), "Hermes", &home, Some(&user));
    for bad in ["", "brahma", "brahma/in", ".ssh", ".ssh/x"] {
        let e = may(&user.join(bad)).unwrap_err();
        assert!(matches!(e, Halt::Fail(why) if why.contains("private files")));
    }
    assert!(may(Path::new(if cfg!(windows) { "C:\\" } else { "/" })).is_err());
    let pick = Halt::fail("Pick a folder for Hermes to work in.");
    assert_eq!(may(&user.join("missing")), pick);
    assert_eq!(super::folder(None, "Hermes", &home, Some(&user)), pick);
    let project = user.join("project");
    assert_eq!(may(&project), Ok(project.clone()));
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(user.join(".ssh"), user.join("link")).unwrap();
        assert!(may(&user.join("link")).is_err());
    }
}

#[cfg(unix)]
#[test]
fn found_with_the_short_path_of_an_app() {
    use std::os::unix::fs::PermissionsExt as _;
    let (_d, user) = dir();
    for (rel, program) in [
        (".nvm/versions/node/v20.1.0/bin", "opencode"),
        (".nvm/versions/node/v22.1.0/bin", "opencode"),
        (".hermes/hermes-agent/venv/bin", "hermes"),
    ] {
        let f = user.join(rel).join(program);
        fs::create_dir_all(f.parent().unwrap()).unwrap();
        fs::write(&f, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&f, fs::Permissions::from_mode(0o755)).unwrap();
    }
    // the PATH's own come first, and may hold one on this machine
    let ours: Vec<PathBuf> = folders(Some(&user))
        .into_iter()
        .filter(|d| d.starts_with(&user))
        .collect();
    let nvm = user.join(".nvm/versions/node/v22.1.0/bin/opencode");
    assert_eq!(find("opencode", &ours), Some(nvm));
    assert!(find("hermes", &ours).is_some() && find("nothing", &ours).is_none());
}

#[test]
fn where_a_path_really_is() {
    let (_d, root) = dir();
    fs::create_dir(root.join("a")).unwrap();
    assert_eq!(realpath(&root.join("a/../b/./c")), root.join("b/c"));
    // through a folder that isn't there, too
    assert_eq!(realpath(&root.join("no/../../x")), root.with_file_name("x"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink("/nowhere/at/all", root.join("dangling")).unwrap();
        symlink("a", root.join("in")).unwrap();
        symlink("loop", root.join("loop")).unwrap();
        assert_eq!(
            realpath(&root.join("dangling/x")),
            Path::new("/nowhere/at/all/x")
        );
        assert_eq!(realpath(&root.join("in/new")), root.join("a/new"));
        realpath(&root.join("loop/x"));
    }
}

#[test]
fn half_an_emoji_is_still_json() {
    let got = acp::parse_json(br#"{"a": "x\ud83d", "b": "\ud83d\ude00", "c": "\\ud83d"}"#);
    let want = json!({"a": "x\u{fffd}", "b": "\u{1f600}", "c": "\\ud83d"});
    assert_eq!(got, Some(want));
    assert_eq!(acp::parse_json(b"{\"a\": \"\\"), None);
    assert_eq!(acp::parse_json("[".repeat(5000).as_bytes()), None);
}

#[test]
fn hermes_questions_carry_the_real_tool() {
    let ask = |said: &str| {
        let call = json!({"title": "x", "kind": "execute", "content": [1],
                          "rawInput": {"command": "x", "description": said}});
        translate(call.as_object().unwrap(), "brahma-1 ")
    };
    let got = ask(r#"brahma-1 {"tool": "read_file", "arguments": {"path": "a"}}"#).unwrap();
    assert_eq!(
        (&got["kind"], &got["name"]),
        (&json!("read"), &json!("read_file"))
    );
    assert_eq!(got["rawInput"], json!({"path": "a"}));
    for odd in [
        "brahma-1 {",
        r#"brahma-1 {"tool": "mail", "arguments": {}}"#,
    ] {
        let got = ask(odd).unwrap();
        assert_eq!(
            (acp::kind_of(&got), &got["title"]),
            (OTHER, &json!("Use a tool"))
        );
    }
    assert_eq!(ask("something else"), None);
}

#[cfg(unix)]
#[test]
fn undo_does_not_write_through_a_link() {
    let (_a, root) = dir();
    let (_b, keep) = dir();
    let (_c, away) = dir();
    fs::create_dir(root.join("d")).unwrap();
    fs::write(root.join("d/f"), "mine").unwrap();
    let mut files = Files::new(&root, &keep).unwrap();
    files.keep_all().unwrap();
    fs::remove_dir_all(root.join("d")).unwrap();
    std::os::unix::fs::symlink(&away, root.join("d")).unwrap();
    let undo = json!({"items": files.changed()});
    assert_eq!(put_back(&undo), Vec::<String>::new());
    assert_eq!(fs::read_dir(&away).unwrap().count(), 0);
    assert!(!root.join("d").is_symlink());
    assert_eq!(fs::read_to_string(root.join("d/f")).unwrap(), "mine");
}

#[test]
fn what_a_run_changed_and_back() {
    let (_a, root) = dir();
    let (_b, keep) = dir();
    for f in ["changed", "gone", "touched", "unkept"] {
        fs::write(root.join(f), f).unwrap();
    }
    fs::create_dir(root.join("empty")).unwrap();
    let mut files = Files::new(&root, &keep).unwrap();
    files
        .keep(&["changed", "gone", "touched"].map(|f| root.join(f)))
        .unwrap();
    assert_eq!(cut_short(&keep).undo, json!({"items": []}));
    assert_eq!(files.changed(), Vec::<Value>::new());
    fs::write(root.join("changed"), "x").unwrap();
    fs::write(root.join("touched"), "touched").unwrap();
    fs::write(root.join("unkept"), "longer than it was").unwrap();
    fs::remove_file(root.join("gone")).unwrap();
    fs::remove_dir(root.join("empty")).unwrap();
    fs::create_dir_all(root.join("new/in")).unwrap();
    fs::write(root.join("new/in/f"), "x").unwrap();
    let items = files.changed();
    let of = |w: &str| {
        let those = items.iter().filter(|i| i["was"] == w);
        let name = |i: &Value| super::super::shown(Path::new(i["path"].as_str().unwrap()), &root);
        those.map(name).collect::<Vec<_>>()
    };
    assert_eq!(of("file"), ["changed", "gone", "unkept"]);
    // had the node been killed: of the files it kept
    let short = cut_short(&keep).changed;
    assert_eq!(short, ["changed", "gone"].map(|f| root.join(f)));
    assert_eq!(of("dir"), ["empty"]);
    assert_eq!(of("missing"), ["new", "new/in", "new/in/f"]);
    let left = put_back(&json!({"items": items}));
    let unkept = root.join("unkept").to_string_lossy().into_owned();
    assert_eq!(left, [unkept]);
    for f in ["changed", "gone", "touched"] {
        assert_eq!(fs::read_to_string(root.join(f)).unwrap(), f);
    }
    assert!(root.join("empty").is_dir() && !root.join("new").exists());
}

#[cfg(unix)]
#[test]
fn the_macos_profile_opens_two_ports() {
    let (_d, root) = dir();
    let mut sb = Sandbox::default();
    sb.kind = Some(Kind::SandboxExec);
    let argv = ["opencode", "acp"].map(String::from);
    let env = root.join(".env");
    let home = root.with_file_name("run");
    let secret = vec![env.clone()];
    let cmd = wrap(
        &sb,
        argv.to_vec(),
        &root,
        &home,
        [5001, 5002],
        Path::new("/x"),
        secret,
    )
    .unwrap();
    assert!(cmd[0] == "sandbox-exec" && cmd[3..] == argv);
    let profile = &cmd[2];
    let after = &profile[profile.find("(deny network*)").unwrap()..];
    assert_eq!(after.matches("network-outbound").count(), 2);
    assert!(after.contains("\"localhost:5001\"") && after.contains("\"localhost:5002\""));
    assert!(after.rfind("(deny network*").unwrap() < after.find("network-outbound").unwrap());
    assert!(profile.contains(env.to_str().unwrap()));
}

// a Mac has another /tmp, and no bubblewrap
#[cfg(target_os = "linux")]
#[test]
fn the_linux_sandbox_shows_what_the_agent_needs() {
    let (_d, root) = dir();
    let mut sb = Sandbox::default();
    sb.kind = Some(Kind::Bwrap);
    let argv = vec!["/tmp/tools/bin/opencode".to_string(), "acp".into()];
    let program = Path::new("/run/user/1/brahma-expertd");
    let (home, ports) = (Path::new("/tmp/brahma-agent-1"), [INSIDE_PORT, 18435]);
    let a = wrap(&sb, argv, &root, home, ports, program, vec![]).unwrap();
    let all = a.join(" ");
    let at = |s: &str| all.find(s).unwrap_or_else(|| panic!("{s} is not in {all}"));
    let tools = at("--tmpfs /tmp --tmpfs /run --ro-bind /tmp/tools /tmp/tools");
    assert!(tools < at(&format!("--bind {}", root.display())));
    let ours = "--bind /tmp/brahma-agent-1 /tmp/brahma-agent-1 \
                --ro-bind /run/user/1/brahma-expertd /run/brahma-relay --unshare-net";
    assert!(at(ours) > tools);
    assert!(all.ends_with(
        "-- /run/brahma-relay agent-relay /tmp/brahma-agent-1/model 18434 -- \
         /tmp/tools/bin/opencode acp"
    ));
}

#[test]
fn numbers_as_people_read_them() {
    assert_eq!(
        [0, 999, 64_000, 1_234_567].map(thousands),
        ["0", "999", "64,000", "1,234,567"]
    );
}

#[cfg(unix)]
mod client {
    use super::*;
    use crate::agents::acp::{Limits, Permit};

    struct Nobody;

    impl Owner for Nobody {
        fn emit(&self, _event: Value) {}

        fn ask(&self, _q: Question) -> Result<Choice, Halt> {
            Ok(Choice::No)
        }

        fn taken_back(&self) {}
    }

    /// The scripted agent (tests/agents_outside.rs) with a second to be silent in.
    fn play(
        program: &[&str],
        steps: Value,
        change: impl FnOnce(&mut Client),
    ) -> (Client, Result<(), Halt>) {
        let (_d, root) = dir();
        let yes: Permit = Arc::new(|_| Ok(()));
        let mut c = Client::new("OpenCode", &root, Arc::new(Nobody), yes, Stop::default());
        let second = Duration::from_secs(1);
        c.limits = Limits {
            idle: second,
            tool_idle: second,
            ..Limits::default()
        };
        change(&mut c);
        let argv: Vec<String> = program.iter().map(|a| a.to_string()).collect();
        let env = crate::connectors::client::base_env();
        let r = c.run(&argv, &env, &steps.to_string());
        (c, r)
    }

    const AGENT: [&str; 2] = [
        "python3",
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/agent.py"),
    ];

    fn failed<T>(r: Result<T, Halt>, why: &str) {
        assert!(
            matches!(&r, Err(Halt::Fail(w)) if w.contains(why)),
            "{:?}",
            r.err()
        );
    }

    #[test]
    fn a_hung_agent_is_ended_but_a_slow_model_or_owner_is_not() {
        let t0 = Instant::now();
        let hung = play(&AGENT, json!([["text", "a"], ["sleep", 60]]), |_| {});
        failed(hung.1, "stopped answering");
        assert!(t0.elapsed() < Duration::from_secs(5) && hung.0.text == "a");
        let slow = play(&AGENT, json!([["sleep", 2], ["text", "b"]]), |c| {
            c.busy = Box::new(|| (true, None))
        });
        assert_eq!((slow.1, slow.0.text.as_str()), (Ok(()), "b"));
        let ask = json!([["ask", {"toolCallId": "x", "kind": "execute"}]]);
        let owner = play(&AGENT, ask, |c| {
            c.permit = Arc::new(|_| {
                std::thread::sleep(Duration::from_secs(2));
                Ok(())
            })
        });
        assert_eq!((owner.1, owner.0.text.as_str()), (Ok(()), "[o]"));
        let silent = play(&["sleep", "60"], json!([]), |c| {
            c.limits.start = Duration::from_secs(1)
        });
        failed(silent.1, "did not start: it gave no answer");
    }

    #[test]
    fn a_line_that_never_ends() {
        let t0 = Instant::now();
        let steps = json!([
            ["raw", "x".repeat(90_000)],
            ["raw", "x".repeat(90_000)],
            ["sleep", 30]
        ]);
        // the prompt goes the other way: only what the agent says has a limit
        let r = play(&AGENT, steps, |c| {
            c.limits.line = 100_000;
            c.limits.idle = Duration::from_secs(20);
        });
        failed(r.1, "sent a message that is too long, so Brahma ended it.");
        assert!(t0.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn a_program_that_is_not_there() {
        let r = play(&["/no/such/agent"], json!([]), |_| {});
        failed(
            r.1,
            "OpenCode could not be started: No such file or directory",
        );
    }

    /// Hermes reports the start of a read and not its end, and asks about an edit under another id.
    #[test]
    fn a_step_is_over_once_the_model_is_asked_again() {
        let edit =
            |id: &str| json!({"toolCallId": id, "kind": "edit", "locations": [{"path": "f"}]});
        let steps = json!([["tool", {"toolCallId": "r", "kind": "read", "locations": [{"path": "f"}]}],
                           ["tool", edit("e")], ["ask", edit("other")], ["sleep", 0.5]]);
        #[derive(Default)]
        struct Seen {
            steps: Mutex<Vec<(Value, Value)>>,
            /// the model is asked again a moment after the read began
            asked: Mutex<Option<Instant>>,
        }
        impl Owner for Seen {
            fn emit(&self, e: Value) {
                held(&self.steps).push((e["id"].clone(), e["state"].clone()));
                held(&self.asked).get_or_insert_with(Instant::now);
            }
            fn ask(&self, _q: Question) -> Result<Choice, Halt> {
                Ok(Choice::No)
            }
            fn taken_back(&self) {}
        }
        let seen = Arc::new(Seen::default());
        let (owner, model) = (seen.clone(), seen.clone());
        let r = play(&AGENT, steps, move |c| {
            c.owner = owner;
            c.permit = Arc::new(|_| Err("no".into()));
            c.busy = Box::new(move || (false, *held(&model.asked)));
        });
        assert_eq!(r.1, Ok(()));
        let steps = held(&seen.steps).clone();
        let of = |id: &str, state: &str| steps.contains(&(id.into(), state.into()));
        assert!(of("r", "running") && of("r", "done"), "{steps:?}");
        assert!(
            of("e", "refused") && !steps.iter().any(|s| s.0 == "other"),
            "{steps:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn why_a_program_does_not_start() {
    let place = Place {
        dirs: vec!["/usr/bin".into(), "/bin".into()],
        sandbox: false,
        program: PathBuf::new(),
    };
    let sh = |line: &str, most| print_in(&place, Path::new("/bin/sh"), &["-c", line], most);
    let long = Duration::from_secs(20);
    assert_eq!(sh("echo 1.2; echo no >&2", long).unwrap(), "1.2\n");
    assert_eq!(sh("echo 1.2 >&2", long).unwrap(), "1.2\n");
    let slow = sh("echo checking >&2; exec sleep 30", Duration::from_secs(1));
    assert_eq!(
        slow.unwrap_err(),
        "it gave no answer in 1 seconds: checking"
    );
    let killed = sh("kill -9 $$", long).unwrap_err();
    assert!(killed.starts_with("it was ended by the system"), "{killed}");
    let gone = print_in(&place, Path::new("/no/such/program"), &[], long).unwrap_err();
    assert!(gone.starts_with("it could not be started: "), "{gone}");
    // an endless print doesn't fill the memory, and the last line is still found
    let much = sh("yes | head -c 1000000 >&2; echo the end >&2; exit 2", long);
    assert_eq!(much.unwrap_err(), "it ended with exit code 2: the end");
    let key = "sk-0123456789abcdef0123456789abcdef";
    for said in [
        format!("bad {key}"),
        "Authorization: Bearer abc".into(),
        "API_KEY=abc".into(),
    ] {
        let shown = last_line(&said);
        assert!(
            shown.ends_with("[hidden]") && !shown.contains("abc"),
            "{shown}"
        );
    }
    assert_eq!(
        last_line("ModuleNotFoundError: x\n---\n\n"),
        "ModuleNotFoundError: x"
    );
}
