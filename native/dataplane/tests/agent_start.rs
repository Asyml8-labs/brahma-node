// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma-expertd agent-start` (src/agents/launch.rs): what starts the agents' commands for an
//! engine that is too large to fork.
#![cfg(unix)]

use std::process::Command;

fn start(args: &[&str]) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_brahma-expertd"));
    cmd.arg("agent-start").args(args).output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).trim().to_string()
}

#[test]
fn the_command_leads_its_own_session_and_keeps_its_exit_code() {
    let script = "ps -o pgid= -p $$ | tr -d ' '; echo $$; ulimit -t; echo b >&2; exit 3";
    let r = start(&["40", "1", "sh", "-c", script]);
    let out = text(&r.stdout);
    let [group, pid, cpu, b] = out.lines().collect::<Vec<_>>()[..] else {
        panic!("{out}");
    };
    assert_eq!((group, cpu, b), (pid, "40", "b"), "one stream, in order");
    assert_eq!(r.status.code(), Some(3));
    let r = start(&["0", "2", "sh", "-c", "ulimit -t; echo b >&2"]);
    assert_eq!(
        (text(&r.stdout), text(&r.stderr)),
        ("unlimited".into(), "b".into())
    );
}

#[test]
fn a_command_that_is_not_there_is_named() {
    let r = start(&["40", "1", "no-such-program", "x"]);
    assert_eq!(r.status.code(), Some(127));
    assert!(text(&r.stdout).starts_with("could not start no-such-program: "));
}
