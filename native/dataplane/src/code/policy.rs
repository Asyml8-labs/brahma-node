// SPDX-License-Identifier: AGPL-3.0-only
//! Which tool calls run (docs/code.md, "Tools and the policy").
//!
//!   Read   list, read_file, search, git_status, git_diff, git_log: run, inside the project only
//!   Write  edit, write_file, create, delete: inside the project. Autopilot and Auto run them (the
//!          owner reviews each task's commit, and a conversation has undo); supervised asks for each
//!          diff, or always for a path
//!   Run    run_tests runs tech.md's test command in the sandbox; run asks every time, but in Auto
//!          not for a command that only reads or checks the project (shell.rs). Without a sandbox,
//!          both ask every time
//!   Never  git push or config, network commands, writes to .git/, .brahma/, .kiro/ or AGENTS.md
//!          (the agent can't change its own rules: steering changes are proposed as a diff),
//!          anything outside the project, reading .env and key files
//!
//! Protected paths (.github/, lockfiles, installers, LICENSE files, agent setup files, and what
//! tech.md adds) ask every time in every mode, Auto included, and are named in the commit.

use super::paths::{globmatch, is_secret, resolve};
use super::shell;
use crate::bot::policy::Answer;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

/// Compared in lower case: on a case-insensitive disk `.GIT/config` is `.git/config`.
pub(crate) const NEVER_WRITE: [&str; 4] = [".git/", ".brahma/", ".kiro/", "agents.md"];
const STEERING: [&str; 3] = [".brahma/steering/", ".kiro/steering/", "agents.md"];
const PROTECTED: [&str; 22] = [
    ".github/",
    "LICENSE*",
    "COPYING*",
    "NOTICE",
    "NOTICE.*",
    "CODEOWNERS",
    // lockfiles
    "*.lock",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "pnpm-lock.yaml",
    "go.sum",
    // installers
    "install.sh",
    "install.ps1",
    "installer/",
    "installers/",
    "*.pkg",
    "*.msi",
    // agent setup files
    "CLAUDE.md",
    ".claude/",
    ".mcp.json",
    ".cursor/",
    ".cursorrules",
];
/// Commands no answer can allow: pushing, git settings, and network tools (the sandbox has no
/// network anyway).
pub(crate) static NEVER_RUN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\bgit\b[^|;&\n]*?\s(push|config|remote|credential)\b|\b(curl|wget|ssh|scp|sftp|rsync|nc|ncat|netcat|telnet|ftp)\b|\b(pip|npm|pnpm|yarn|cargo|gem|go)\s+(install|add|publish)\b",
    )
    .expect("a regex")
});

/// Why supervised mode asks: the one question that "always" answers for a path.
pub(super) const EACH_CHANGE: &str = "supervised: each change asks";

/// Asks the owner: the tool, its arguments, and why it asks.
pub type Ask = Box<dyn FnMut(&str, &Map<String, Value>, &str) -> Answer>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// edits run, commands ask
    Autopilot,
    /// edits run, and commands that only read or check the project
    Auto,
    /// edits ask as well
    Supervised,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Autopilot => "autopilot",
            Mode::Auto => "auto",
            Mode::Supervised => "supervised",
        }
    }
}

/// The mode of a run, which the owner can change while it goes on.
#[derive(Debug, Clone)]
pub struct Live(Arc<Mutex<Mode>>);

impl From<Mode> for Live {
    fn from(mode: Mode) -> Live {
        Live(Arc::new(Mutex::new(mode)))
    }
}

impl Live {
    pub fn get(&self) -> Mode {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set(&self, mode: Mode) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = mode;
    }
}

pub struct Policy {
    pub root: PathBuf,
    pub ask: Ask,
    pub mode: Live,
    /// globs, besides PROTECTED
    pub protected: Vec<String>,
    /// tech.md's test command (None: run_tests is refused)
    pub test_cmd: Option<String>,
    /// the sandbox works on this machine
    pub sandboxed: bool,
    /// --allow-path globs
    pub allowed: Vec<String>,
    /// supervised: "always" answers, exact paths
    always: BTreeSet<String>,
    /// protected paths the owner let this task change
    pub protected_changed: BTreeSet<String>,
}

fn under(low: &str, list: &[&str]) -> bool {
    list.iter()
        .any(|n| low == n.trim_end_matches('/') || low.starts_with(n))
}

impl Policy {
    pub fn new(root: PathBuf, ask: Ask, mode: impl Into<Live>) -> Policy {
        Policy {
            root,
            ask,
            mode: mode.into(),
            protected: Vec::new(),
            test_cmd: None,
            sandboxed: false,
            allowed: Vec::new(),
            always: BTreeSet::new(),
            protected_changed: BTreeSet::new(),
        }
    }

    pub fn is_protected(&self, rel: &str) -> bool {
        let added = self.protected.iter().map(String::as_str);
        // `<path or glob>` is the template's blank
        let mut all = PROTECTED
            .into_iter()
            .chain(added.filter(|p| !p.is_empty() && !p.starts_with('<')));
        all.any(|p| globmatch(p, rel))
    }

    fn yes(&mut self, name: &str, args: &Map<String, Value>, why: &str) -> bool {
        (self.ask)(name, args, why) != Answer::No
    }

    /// Whether the call may run; the reason it doesn't goes to the model.
    pub fn decide(&mut self, name: &str, args: &Map<String, Value>) -> Result<(), String> {
        let path = args.get("path").and_then(Value::as_str).unwrap_or("");
        match name {
            "list" | "read_file" | "search" | "git_status" | "git_diff" | "git_log" => {
                let p = if path.is_empty() { "." } else { path };
                if is_secret(&resolve(&self.root, p)?.rel) {
                    return Err(format!(
                        "{p}: secret files and git internals are never read"
                    ));
                }
                Ok(())
            }
            "edit" | "write_file" | "create" | "delete" => self.write(name, args, path),
            "run_tests" => {
                if self.test_cmd.is_none() {
                    return Err("tech.md names no test command (a line `- test: `cmd``)".into());
                }
                for p in args
                    .get("paths")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let p = p.as_str().filter(|p| !p.starts_with('-'));
                    let p = p.ok_or("paths are files or folders in the project, not options")?;
                    resolve(&self.root, p)?;
                }
                let why = "no sandbox on this machine: the tests would run unconfined";
                if self.sandboxed || self.yes(name, args, why) {
                    return Ok(());
                }
                Err("the owner said no to running the tests without a sandbox".into())
            }
            "run" => {
                let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
                if cmd.trim().is_empty() {
                    return Err("a command is needed".into());
                }
                if NEVER_RUN.is_match(cmd) {
                    return Err(
                        "that command is never run: no pushing, git settings, network \
                                tools or package installs"
                            .into(),
                    );
                }
                let auto = self.mode.get() == Mode::Auto;
                if auto && self.sandboxed && shell::does(&self.root, cmd).is_some() {
                    return Ok(());
                }
                let mut why = match auto {
                    true => "it may do more than read or test the project, so Auto asks",
                    false => "a command other than tech.md's tests: it asks every time",
                }
                .to_string();
                if !self.sandboxed {
                    why += " (no sandbox on this machine: it would run unconfined)";
                }
                if self.yes(name, args, &why) {
                    return Ok(());
                }
                Err("the owner said no to this command; try another way or stop. The tests run with \
                     run_tests, not with a command"
                    .into())
            }
            _ => Err(format!("no tool named {name}")),
        }
    }

    fn write(&mut self, name: &str, args: &Map<String, Value>, path: &str) -> Result<(), String> {
        let rel = resolve(&self.root, path)?.rel;
        if rel.is_empty() {
            return Err("a file path is needed".into());
        }
        let low = rel.to_lowercase();
        if under(&low, &STEERING) {
            return Err(format!(
                "{rel}: steering is the owner's; you can't change it. Put the change you suggest \
                 as a diff in your final reply"
            ));
        }
        if under(&low, &NEVER_WRITE) || is_secret(&rel) {
            return Err(format!("{rel}: Brahma Code never writes here"));
        }
        if self.is_protected(&rel) {
            let why = format!("{rel} is a protected path: it asks every time");
            if !self.yes(name, args, &why) {
                return Err(
                    "the owner said no to changing this protected path; try another way \
                            or stop"
                        .into(),
                );
            }
            self.protected_changed.insert(rel);
            return Ok(());
        }
        if self.mode.get() != Mode::Supervised
            || self.always.contains(&rel)
            || self.allowed.iter().any(|p| globmatch(p, &rel))
        {
            return Ok(());
        }
        match (self.ask)(name, args, EACH_CHANGE) {
            Answer::Yes => {}
            Answer::Always => {
                self.always.insert(rel);
            }
            Answer::No => {
                return Err("the owner said no to this change; try another way or stop".into())
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::RefCell;
    use std::path::Path;
    use std::rc::Rc;
    use Answer::{Always, No, Yes};

    /// (path or command, why) of each question
    pub type Asked = Rc<RefCell<Vec<(String, String)>>>;

    /// Gives `answers` in order, then no.
    pub fn asker(answers: &[Answer]) -> (Ask, Asked) {
        let asked = Asked::default();
        let (seen, mut left) = (asked.clone(), answers.to_vec());
        left.reverse();
        let ask = move |_: &str, args: &Map<String, Value>, why: &str| {
            let what = args.get("path").or(args.get("command"));
            let what = what.and_then(Value::as_str).unwrap_or("").to_string();
            seen.borrow_mut().push((what, why.to_string()));
            left.pop().unwrap_or(No)
        };
        (Box::new(ask), asked)
    }

    fn policy(root: &Path, answers: &[Answer], mode: Mode) -> (Policy, Asked) {
        let (ask, asked) = asker(answers);
        (Policy::new(root.to_path_buf(), ask, mode), asked)
    }

    fn decide(p: &mut Policy, name: &str, args: Value) -> String {
        let args = args.as_object().unwrap();
        p.decide(name, args).err().unwrap_or("runs".into())
    }

    fn paths(asked: &Asked) -> Vec<String> {
        asked.borrow().iter().map(|a| a.0.clone()).collect()
    }

    #[test]
    fn reading_never_asks_and_stays_in_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let (mut p, asked) = policy(dir.path(), &[], Mode::Supervised);
        for (tool, args) in [
            ("read_file", json!({"path": "src/a.py"})),
            ("list", json!({"path": "."})),
            ("git_status", json!({})),
        ] {
            assert_eq!(decide(&mut p, tool, args), "runs");
        }
        assert!(decide(&mut p, "read_file", json!({"path": "../x"})).contains("outside"));
        assert!(decide(&mut p, "read_file", json!({"path": ".env"})).contains("never read"));
        let git = json!({"pattern": "x", "path": ".git"});
        assert!(decide(&mut p, "search", git).contains("never read"));
        assert!(decide(&mut p, "format_disk", json!({})).contains("no tool named"));
        assert!(asked.borrow().is_empty());
    }

    #[test]
    fn writes_run_on_autopilot_and_ask_when_supervised() {
        let dir = tempfile::tempdir().unwrap();
        let (mut auto, asked) = policy(dir.path(), &[], Mode::Autopilot);
        assert_eq!(
            decide(&mut auto, "edit", json!({"path": "src/a.py"})),
            "runs"
        );
        assert!(asked.borrow().is_empty());

        let (mut sup, asked) = policy(dir.path(), &[No, Always, Yes], Mode::Supervised);
        assert!(decide(&mut sup, "edit", json!({"path": "src/a.py"})).contains("said no"));
        assert_eq!(
            decide(&mut sup, "edit", json!({"path": "src/a.py"})),
            "runs"
        );
        // always: this path for the run; another path asks again
        assert_eq!(
            decide(&mut sup, "write_file", json!({"path": "src/a.py"})),
            "runs"
        );
        assert_eq!(
            decide(&mut sup, "create", json!({"path": "src/b.py"})),
            "runs"
        );
        assert_eq!(paths(&asked), ["src/a.py", "src/a.py", "src/b.py"]);

        let (mut sup, asked) = policy(dir.path(), &[Always, No], Mode::Supervised);
        assert_eq!(
            decide(&mut sup, "edit", json!({"path": "conftest.py"})),
            "runs"
        );
        let deep = json!({"path": "tests/deep/conftest.py"});
        assert!(
            decide(&mut sup, "edit", deep).contains("said no"),
            "the same name elsewhere"
        );
        assert_eq!(
            decide(&mut sup, "edit", json!({"path": "conftest.py"})),
            "runs"
        );
        assert_eq!(asked.borrow().len(), 2);

        let (mut sup, _) = policy(dir.path(), &[], Mode::Supervised);
        sup.allowed = vec!["src/".into()];
        assert_eq!(
            decide(&mut sup, "delete", json!({"path": "src/a.py"})),
            "runs"
        );
    }

    #[test]
    fn some_things_are_never_done_and_not_even_asked() {
        let dir = tempfile::tempdir().unwrap();
        let (mut p, asked) = policy(dir.path(), &[Yes, Yes, Yes], Mode::Autopilot);
        for path in [
            ".git/config",
            ".git/hooks/pre-commit",
            ".brahma/hooks/h.json",
            ".brahma/specs/s/tasks.md",
            ".kiro/specs/s/tasks.md",
            "sub/.git/x",
            ".env",
            "keys/id_ed25519",
            // one folder on a case-insensitive disk
            ".GIT/config",
            ".Git/hooks/pre-commit",
            ".BRAHMA/hooks/h.json",
            ".KIRO/specs/s/x.md",
            "SUB/.GIT/x",
        ] {
            let why = decide(&mut p, "create", json!({"path": path}));
            assert!(why.contains("never writes"), "{path}: {why}");
        }
        for path in [
            ".brahma/steering/tech.md",
            "AGENTS.md",
            ".kiro/steering/x.md",
            ".Brahma/Steering/x.md",
            "agents.MD",
        ] {
            let why = decide(&mut p, "edit", json!({"path": path}));
            assert!(
                why.contains("as a diff in your final reply"),
                "{path}: {why}"
            );
        }
        for path in ["../out.py", "/tmp/x", "~/.bashrc", "."] {
            let why = decide(&mut p, "write_file", json!({"path": path}));
            assert_ne!(why, "runs", "{path}");
        }
        for cmd in [
            "git push origin main",
            "git -c x=y config user.email a",
            "curl https://x",
            "pip install evil",
            "npm publish",
            "ssh host",
            "wget x",
        ] {
            let why = decide(&mut p, "run", json!({"command": cmd}));
            assert!(why.contains("never run"), "{cmd}: {why}");
        }
        assert!(asked.borrow().is_empty());
    }

    #[test]
    fn protected_paths_ask_every_time_in_every_mode() {
        let dir = tempfile::tempdir().unwrap();
        for mode in [Mode::Autopilot, Mode::Auto, Mode::Supervised] {
            let (mut p, asked) = policy(dir.path(), &[Always, Always, No], mode);
            p.protected = vec!["src/crypto/".into(), "<path or glob>".into()];
            p.allowed = vec!["**".into()];
            let ci = || json!({"path": ".github/workflows/ci.yml"});
            assert_eq!(decide(&mut p, "edit", ci()), "runs");
            assert_eq!(decide(&mut p, "edit", ci()), "runs");
            let sign = json!({"path": "src/crypto/sign.py"});
            assert!(decide(&mut p, "create", sign).contains("said no"));
            let ci = ".github/workflows/ci.yml";
            assert_eq!(paths(&asked), [ci, ci, "src/crypto/sign.py"]);
            assert!(asked.borrow().iter().all(|a| a.1.contains("protected")));
            assert!(p.protected_changed.iter().eq([ci]));
        }
        let (p, _) = policy(dir.path(), &[], Mode::Autopilot);
        for path in [
            "LICENSE",
            "brahma/ee/LICENSE.md",
            "requirements.lock",
            "Cargo.lock",
            "install.sh",
            "CLAUDE.md",
            ".claude/settings.json",
            ".mcp.json",
            "package-lock.json",
            "go.sum",
            ".GITHUB/workflows/ci.yml",
            "license",
            "Install.sh",
        ] {
            assert!(p.is_protected(path), "{path}");
        }
        assert!(!p.is_protected("src/a.py"));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_protected_file_is_that_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(".github")).unwrap();
        std::fs::write(dir.path().join(".github/ci.yml"), "").unwrap();
        std::os::unix::fs::symlink(".github/ci.yml", dir.path().join("ci.yml")).unwrap();
        let (mut p, asked) = policy(dir.path(), &[], Mode::Autopilot);
        decide(&mut p, "edit", json!({"path": "ci.yml"}));
        let why = asked.borrow()[0].1.clone();
        assert!(
            why.starts_with(".github/ci.yml is a protected path"),
            "{why}"
        );
    }

    #[test]
    fn running() {
        let dir = tempfile::tempdir().unwrap();
        let (mut p, _) = policy(dir.path(), &[], Mode::Autopilot);
        assert!(decide(&mut p, "run_tests", json!({})).contains("no test command"));

        let (mut p, asked) = policy(dir.path(), &[], Mode::Autopilot);
        (p.test_cmd, p.sandboxed) = (Some("pytest -q".into()), true);
        assert_eq!(
            decide(&mut p, "run_tests", json!({"paths": ["src"]})),
            "runs"
        );
        assert!(asked.borrow().is_empty());
        let option = json!({"paths": ["--rootdir=/"]});
        assert!(decide(&mut p, "run_tests", option).contains("not options"));
        assert!(decide(&mut p, "run_tests", json!({"paths": ["../x"]})).contains("outside"));

        let (mut p, asked) = policy(dir.path(), &[Always, No], Mode::Autopilot);
        p.test_cmd = Some("pytest -q".into());
        assert_eq!(decide(&mut p, "run_tests", json!({})), "runs");
        assert!(decide(&mut p, "run_tests", json!({})).contains("without a sandbox"));
        assert!(asked.borrow().iter().all(|a| a.1.contains("no sandbox")));

        // every time, on autopilot too
        let (mut p, asked) = policy(dir.path(), &[Always, Always], Mode::Autopilot);
        p.sandboxed = true;
        for _ in 0..2 {
            assert_eq!(
                decide(&mut p, "run", json!({"command": "make docs"})),
                "runs"
            );
        }
        assert_eq!(asked.borrow().len(), 2);
        assert!(asked.borrow()[0].1.contains("asks every time"));
    }

    #[cfg(windows)]
    #[test]
    fn auto_asks_for_every_command_on_windows() {
        let dir = tempfile::tempdir().unwrap();
        let (mut p, asked) = policy(dir.path(), &[], Mode::Auto);
        for sandboxed in [false, true] {
            p.sandboxed = sandboxed;
            assert!(decide(&mut p, "run", json!({"command": "ls"})).contains("said no"));
        }
        assert_eq!(asked.borrow().len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn auto_runs_what_reads_and_asks_for_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let root = super::super::paths::real(dir.path()).unwrap();
        let (mut p, asked) = policy(&root, &[], Mode::Auto);
        p.sandboxed = true;
        for (tool, args) in [
            (
                "run",
                json!({"command": "ls -la && grep -rn todo . | head -20"}),
            ),
            ("run", json!({"command": "cargo test 2>&1 | tail -5"})),
            ("edit", json!({"path": "src/a.py"})),
            ("delete", json!({"path": "src/a.py"})),
        ] {
            assert_eq!(decide(&mut p, tool, args), "runs");
        }
        assert!(asked.borrow().is_empty());
        for cmd in ["rm -rf build", "make install", "git commit -m x"] {
            let why = decide(&mut p, "run", json!({"command": cmd}));
            assert!(why.contains("said no"), "{cmd}: {why}");
        }
        let why = decide(&mut p, "run", json!({"command": "git push"}));
        assert!(why.contains("never run"));
        assert_eq!(asked.borrow().len(), 3);
        assert!(asked.borrow().iter().all(|a| a.1.contains("Auto asks")));
        // the mode changes while it works, and nothing runs on its own without a sandbox
        let ls = || json!({"command": "ls"});
        p.mode.set(Mode::Autopilot);
        assert!(decide(&mut p, "run", ls()).contains("said no"));
        p.mode.set(Mode::Auto);
        p.sandboxed = false;
        assert!(decide(&mut p, "run", ls()).contains("said no"));
        assert!(asked.borrow()[4].1.contains("no sandbox"));
    }
}
