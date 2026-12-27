// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma plugins ...` and `brahma review` (docs/plugins.md). The `brahma` command checks the
//! arguments and runs this program with them (brahma/cli.py).

use super::band::{self, Band};
use super::{PackError, Plugins, SURFACES};
use crate::asknode;
use regex::Regex;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// Characters of diff sent to the model; the rest is cut and said so.
pub const MAX_DIFF: usize = 120_000;
/// A review with several findings and its verdict; the chat's default (512) cuts it off.
pub const REVIEW_TOKENS: u64 = 4096;
/// `brahma review` could not review: not a verdict.
pub const NO_REVIEW: i32 = 3;

fn runtime() -> std::io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
}

// -- brahma plugins -------------------------------------------------------------------------------

/// `plugins [ACTION [ID [VALUE]]]`: the exit status.
pub fn plugins(home: &Path, args: &[String]) -> i32 {
    let mut out = String::new();
    let r = run(&Plugins::from_env(home), args, &mut out);
    print!("{out}");
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

pub(super) fn run(p: &Plugins, args: &[String], out: &mut String) -> Result<(), PackError> {
    let arg = |i: usize| args.get(i).map(String::as_str).filter(|a| !a.is_empty());
    let action = arg(0).unwrap_or("list");
    let s = p.state();
    if s.broken {
        *out += &format!(
            "warning: {} cannot be read, so every plugin is off until it is fixed or removed, \
             except system plugins on their locked surfaces\n",
            p.state_path().display()
        );
    }
    if matches!(action, "list" | "catalog") {
        for e in p.catalog.iter() {
            let on: Vec<&str> = SURFACES.into_iter().filter(|x| s.is_on(e, x)).collect();
            let place = match (e.bundled, s.installed(e)) {
                (true, _) => "bundled",
                (_, true) => "installed",
                _ => "not installed",
            };
            let on = if on.is_empty() {
                "nothing".into()
            } else {
                on.join(", ")
            };
            *out += &format!(
                "{:<14} {} {} · {} · {} · {place} · on in: {on}\n",
                e.id, e.name, e.version, e.trust, e.license
            );
            if action == "catalog" {
                let commit = e.source.commit.get(..12).unwrap_or(&e.source.commit);
                *out += &format!(
                    "{:<14} {}\n{:<14} {} @ {commit}\n",
                    "", e.summary, "", e.homepage
                );
            }
        }
        return Ok(());
    }
    let id =
        arg(1).ok_or_else(|| PackError(format!("brahma plugins {action} needs a plugin id")))?;
    match action {
        "show" => {
            let pack = p.get(id)?;
            let mode = pack.mode_text(s.level(id));
            *out += &format!("{}\n", mode.as_deref().unwrap_or("(no mode)"));
            for c in &pack.entry.commands {
                *out += &format!("\n/{}: {} command\n", c.name, pack.entry.name);
            }
        }
        "install" => {
            runtime()
                .map_err(|e| PackError(e.to_string()))?
                .block_on(p.install(id))?;
            *out += &format!("{id}: installed\n");
        }
        "remove" => {
            p.remove(id)?;
            *out += &format!("{id}: removed\n");
        }
        "level" => {
            let level = arg(2).unwrap_or("");
            p.set_level(id, level)?;
            *out += &format!("{id}: level {level}\n");
        }
        "enable" | "disable" => {
            let on = action == "enable";
            let e = p.entry(id)?;
            // locked ones are always on
            let surfaces: Vec<&str> = match arg(2) {
                Some(x) => vec![x],
                None => SURFACES.into_iter().filter(|x| !e.is_locked(x)).collect(),
            };
            for x in &surfaces {
                p.set_surface(id, x, on)?;
            }
            if on {
                p.get(id)?; // an enabled pack must load: say so now if it doesn't
            }
            let list = if surfaces.is_empty() {
                "nothing".into()
            } else {
                surfaces.join(", ")
            };
            *out += &format!("{id}: {} in {list}", if on { "on" } else { "off" });
            if !e.locked.is_empty() {
                *out += &format!("; always on for {} (system plugin)", e.locked.join(", "));
            }
            out.push('\n');
        }
        _ => return Err(PackError(format!("brahma plugins has no action {action}"))),
    }
    Ok(())
}

// -- brahma review --------------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct Review {
    pub repo: PathBuf,
    /// review BASE...HEAD
    pub base: Option<String>,
    pub staged: bool,
    /// review this diff file instead ("-": stdin)
    pub diff: Option<String>,
    /// run this test command first and show its result in the band
    pub tests: Option<String>,
    pub effort: Option<String>,
    pub timeout: Duration,
}

impl Review {
    fn parse(args: &[String]) -> Result<Review, String> {
        let mut r = Review {
            repo: ".".into(),
            timeout: Duration::from_secs(1800),
            ..Review::default()
        };
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            if flag == "--staged" {
                r.staged = true;
                continue;
            }
            let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--repo" => r.repo = v.into(),
                "--base" => r.base = Some(v.clone()),
                "--diff" => r.diff = Some(v.clone()),
                "--tests" => r.tests = Some(v.clone()),
                "--effort" => r.effort = Some(v.clone()),
                "--timeout" => {
                    r.timeout = v
                        .parse()
                        .ok()
                        .and_then(|s| Duration::try_from_secs_f64(s).ok())
                        .ok_or_else(|| format!("--timeout {v}: a number of seconds"))?
                }
                _ => return Err(format!("brahma review has no option {flag}")),
            }
        }
        Ok(r)
    }
}

/// Ponytail-review a change on this machine's node (private mode). The exit status: 0 ship, 1 fix
/// first, 2 no verdict, 3 no review (the node, git, nothing to review, no review plugin on).
pub fn review(home: &Path, args: &[String]) -> i32 {
    match Review::parse(args).and_then(|r| r.run(home)) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{e}");
            NO_REVIEW
        }
    }
}

/// A command's output as text, and whether it succeeded.
fn output(c: &mut Command) -> Result<(String, String, bool), String> {
    let r = c
        .output()
        .map_err(|e| format!("{}: {e}", c.get_program().to_string_lossy()))?;
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    Ok((text(&r.stdout), text(&r.stderr), r.status.success()))
}

fn git_cmd(root: &Path, args: &[&str]) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(root).args(args);
    c.stdin(std::process::Stdio::null());
    c
}

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let (out, err, ok) = output(&mut git_cmd(root, args))?;
    if ok {
        Ok(out)
    } else {
        Err(format!("git {}: {}", args.join(" "), err.trim()))
    }
}

/// The commit `rev` names, or None (no such commit, e.g. HEAD before the first commit).
fn commit_of(root: &Path, rev: &str) -> Option<String> {
    git(root, &["rev-parse", "--verify", "-q", rev])
        .ok()
        .map(|s| s.trim().to_string())
}

/// What a review looks at.
#[derive(Debug, PartialEq)]
pub struct Change {
    pub what: String,
    pub diff: String,
    /// the revision it is based on
    pub rev: Option<String>,
}

/// `base`...HEAD, the staged changes, or with neither named the uncommitted changes, else the
/// last commit. New files are added until the diff is over `limit` characters.
pub fn change(
    root: &Path,
    base: Option<&str>,
    staged: bool,
    limit: usize,
) -> Result<Change, String> {
    let made = |what: &str, diff, rev| Change {
        what: what.into(),
        diff,
        rev,
    };
    if let Some(base) = base {
        let range = format!("{base}...HEAD");
        let diff = git(root, &["diff", "-U20", &range])?;
        let from = git(root, &["merge-base", base, "HEAD"])?.trim().to_string();
        return Ok(made(&range, diff, Some(from)));
    }
    let head = commit_of(root, "HEAD").map(|_| "HEAD".to_string());
    if staged {
        let diff = git(root, &["diff", "-U20", "--cached"])?;
        return Ok(made("staged changes", diff, head));
    }
    let from = match &head {
        Some(h) => h.clone(),
        // before the first commit: git's empty tree (its id depends on the repository's hash)
        None => git(root, &["hash-object", "-t", "tree", "--stdin"])?
            .trim()
            .to_string(),
    };
    let mut diff = git(root, &["diff", "-U20", &from])?;
    let new = git(root, &["ls-files", "-z", "--others", "--exclude-standard"])?;
    for f in new.split('\0').filter(|f| !f.is_empty()) {
        if diff.len() > limit {
            break; // the rest would be cut anyway
        }
        // the link itself, not its target: git diffs its target path
        let size = std::fs::symlink_metadata(root.join(f)).map_or(0, |m| m.len());
        if size > limit as u64 {
            diff += &format!("[untracked {f}: too large, not sent]\n");
            continue;
        }
        // it exits 1 on a difference, and reads /dev/null as empty on Windows too
        diff += &output(&mut git_cmd(
            root,
            &["diff", "--no-index", "--", "/dev/null", f],
        ))?
        .0;
    }
    if !diff.trim().is_empty() {
        return Ok(made("uncommitted changes", diff, head));
    }
    if head.is_none() {
        return Err("nothing to review: no commits and no changes".into());
    }
    let show = [
        "show",
        "-U20",
        "--diff-merges=first-parent",
        "--format=%s%n%n%b",
        "HEAD",
    ];
    Ok(made(
        "the last commit",
        git(root, &show)?,
        commit_of(root, "HEAD~1"),
    ))
}

/// The owner's own test command, through the shell.
pub(crate) fn shell(cmd: &str) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        let mut c = Command::new("cmd");
        c.raw_arg(format!("/S /C \"{cmd}\""));
        c
    }
    #[cfg(not(windows))]
    {
        let mut c = Command::new("/bin/sh");
        c.args(["-c", cmd]);
        c
    }
}

/// 0 ship, 1 fix first, 2 no verdict. The last verdict line counts. A bullet, bold and backticks
/// may come first; a diff's +Verdict or -Verdict line doesn't count.
pub fn verdict(text: &str) -> i32 {
    static VERDICT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?im)^(?:[-*]\s+)?[*_`\s]*Verdict\W*(Ship\b|fix\b)").expect("a regex")
    });
    static CLEAN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?im)^(?:[-*]\s+)?[*_`\s]*Looks good\. Ship\.").expect("a regex")
    });
    match VERDICT.captures_iter(text).last() {
        Some(m) => i32::from(!m[1].eq_ignore_ascii_case("ship")),
        // Ponytail's clean review: no findings, no verdict line
        None if CLEAN.is_match(text) => 0,
        None => 2,
    }
}

impl Review {
    fn change(&self) -> Result<Change, String> {
        use std::io::Read as _;
        let Some(file) = &self.diff else {
            return change(&self.repo, self.base.as_deref(), self.staged, MAX_DIFF);
        };
        let mut diff = String::new();
        match file.as_str() {
            "-" => std::io::stdin().read_to_string(&mut diff),
            f => std::fs::File::open(f).and_then(|mut f| f.read_to_string(&mut diff)),
        }
        .map_err(|e| format!("{file}: {e}"))?;
        Ok(Change {
            what: file.clone(),
            diff,
            rev: None,
        })
    }

    pub fn run(&self, home: &Path) -> Result<i32, String> {
        let plugins = Plugins::from_env(home);
        let c = self.change()?;
        if c.diff.trim().is_empty() {
            return Err("nothing to review".into());
        }
        let mut diff = c.diff;
        let size = diff.chars().count();
        if size > MAX_DIFF {
            diff = diff.chars().take(MAX_DIFF).collect();
        }
        let mut band = Band {
            reuse: c
                .rev
                .map(|rev| band::reuse(&diff, &band::known_defs(&self.repo, &rev))),
            ..Band::default()
        };
        if size > MAX_DIFF {
            diff += &format!(
                "\n[diff cut: {} more characters were not sent]",
                size - MAX_DIFF
            );
        }
        let full = self.repo.canonicalize().unwrap_or(self.repo.clone());
        let name = full.file_name().unwrap_or_default().to_string_lossy();
        let note = format!(
            "Reviewing {} in {name}. You see only this diff with 20 lines of context around each \
             change, not the rest of the repository: say under `Not checked:` what that hides. \
             Always end with a line Verdict: Ship. or Verdict: fix <numbers> first.",
            c.what
        );
        let (system, user) = plugins
            .review(&diff, &note)
            .ok_or("no review plugin is on for code (brahma plugins enable ponytail code)")?;
        if let Some(cmd) = &self.tests {
            let (out, err, ok) = output(shell(cmd).current_dir(&self.repo))?;
            (band.passed, band.failed) = band::test_counts(&(out + &err));
            band.tests_ok = Some(ok); // counts only when the output says them
        }
        let ask = asknode::Ask {
            messages: vec![
                json!({"role": "system", "content": system}),
                json!({"role": "user", "content": user}),
            ],
            effort: self.effort.as_deref(),
            max_new: Some(REVIEW_TOKENS),
            tools: Vec::new(),
            stop: &[],
            source: "review",
            timeout: self.timeout,
        };
        let t0 = Instant::now();
        let r = runtime()
            .map_err(|e| e.to_string())?
            .block_on(asknode::chat(home, &ask))?;
        band.add_turn(
            r.count("prompt_tokens"),
            r.count("new_tokens"),
            t0.elapsed().as_millis() as u64,
        );
        println!("{}", r.text.trim());
        println!("\n{}", band.line(plugins.state().hosted_price()));
        let code = verdict(&r.text);
        if code == 2 {
            println!("(no verdict line in the review)");
        }
        Ok(code)
    }
}
