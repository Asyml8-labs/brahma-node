// SPDX-License-Identifier: AGPL-3.0-only
//! The coding tools Brahma Code's model calls, one at a time (policy.rs decides which run).
//!
//! Every path is relative to the project root and checked again here (paths.rs `resolve`), so a
//! tool never reaches outside the project even if the policy is changed. Writes record the paths
//! they touch: the task's commit stages only those.

use super::paths::{git, is_secret, resolve, Inside, DIFF};
use super::sandbox::{self, Done, Sandbox, Unremovable};
use super::shell::{self, Does};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

/// Of a file, per read_file call.
const READ_LINES: usize = 400;
const READ_CHARS: usize = 24_000;
pub(crate) const LIST_MAX: usize = 400;
pub(crate) const SEARCH_MAX: usize = 200;
pub(crate) const WRITE_MAX: usize = 512 * 1024;
pub(crate) const DIFF_TIME: Duration = Duration::from_secs(2);

/// name, description and the schema of its arguments, as MCP tools are listed.
pub static TOOLS: LazyLock<Vec<Value>> = LazyLock::new(|| {
    let tool = |name: &str, about: &str, args: Value, required: &[&str]| {
        json!({"name": name, "description": about,
               "input_schema": {"type": "object", "properties": args, "required": required}})
    };
    let s = || json!({"type": "string"});
    let i = || json!({"type": "integer"});
    vec![
        tool(
            "list",
            "List the project's files under a folder (git-tracked and new, not ignored).",
            json!({"path": s()}),
            &[],
        ),
        tool(
            "read_file",
            "Read a file with line numbers; start and end pick a line range (1-based).",
            json!({"path": s(), "start": i(), "end": i()}),
            &["path"],
        ),
        tool(
            "search",
            "Search the project's files for a regular expression; path limits it to a folder.",
            json!({"pattern": s(), "path": s()}),
            &["pattern"],
        ),
        tool("git_status", "git status of the project.", json!({}), &[]),
        tool(
            "git_diff",
            "The uncommitted changes, optionally for one path.",
            json!({"path": s()}),
            &[],
        ),
        tool(
            "git_log",
            "Recent commits, optionally for one path.",
            json!({"path": s(), "n": i()}),
            &[],
        ),
        tool(
            "edit",
            "Replace old with new in a file. old must match the file exactly, once.",
            json!({"path": s(), "old": s(), "new": s()}),
            &["path", "old", "new"],
        ),
        tool(
            "write_file",
            "Replace a whole existing file's text.",
            json!({"path": s(), "content": s()}),
            &["path", "content"],
        ),
        tool(
            "create",
            "Create a new file (its folders too).",
            json!({"path": s(), "content": s()}),
            &["path", "content"],
        ),
        tool("delete", "Delete a file.", json!({"path": s()}), &["path"]),
        tool(
            "run_tests",
            "Run the project's test command, optionally on some test files or folders.",
            json!({"paths": {"type": "array", "items": s()}}),
            &[],
        ),
        tool(
            "run",
            "Run another shell command in the project. The owner may be asked first.",
            json!({"command": s()}),
            &["command"],
        ),
    ]
});

/// The tools as function specs for the node's chat template.
pub fn specs() -> Vec<Value> {
    let spec = |t: &Value| json!({"name": t["name"], "description": t["description"], "parameters": t["input_schema"]});
    TOOLS.iter().map(spec).collect()
}

/// Why a call failed: said to the model to correct, or the end of the run.
#[derive(Debug)]
pub enum Fail {
    Say(String),
    Stop(String),
}

impl From<String> for Fail {
    fn from(e: String) -> Fail {
        Fail::Say(e)
    }
}

impl From<&str> for Fail {
    fn from(e: &str) -> Fail {
        Fail::Say(e.into())
    }
}

impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Fail {
        Fail::Say(e.to_string())
    }
}

impl From<Unremovable> for Fail {
    fn from(e: Unremovable) -> Fail {
        Fail::Stop(e.0)
    }
}

type Out = Result<String, Fail>;

/// One call's arguments, by name.
struct Args<'a>(&'a Map<String, Value>);

impl<'a> Args<'a> {
    fn get(&self, k: &str) -> Option<&'a Value> {
        self.0.get(k).filter(|v| !v.is_null())
    }

    /// A text argument, or None when it is left out.
    fn text(&self, k: &str) -> Result<Option<&'a str>, Fail> {
        let Some(v) = self.get(k) else {
            return Ok(None);
        };
        let s = v.as_str();
        s.map(Some)
            .ok_or_else(|| format!("{k} must be text").into())
    }

    fn need(&self, k: &str) -> Result<&'a str, Fail> {
        self.text(k)?.ok_or_else(|| format!("{k} is needed").into())
    }

    fn folder(&self) -> Result<&'a str, Fail> {
        Ok(self.text("path")?.filter(|p| !p.is_empty()).unwrap_or("."))
    }

    fn number(&self, k: &str) -> Result<Option<usize>, Fail> {
        let Some(v) = self.get(k) else {
            return Ok(None);
        };
        let n = v.as_f64().ok_or_else(|| format!("{k} must be a number"))?;
        Ok(Some(n.max(0.0) as usize))
    }
}

/// The lines of `text` that a read_file call asks for, as read_file shows them.
pub fn lines_of(text: &str, args: &Map<String, Value>) -> Out {
    let a = Args(args);
    Ok(rows(text, a.number("start")?, a.number("end")?))
}

fn rows(text: &str, start: Option<usize>, end: Option<usize>) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = start.unwrap_or(1).max(1);
    let most = start.saturating_add(READ_LINES - 1);
    let asked = end.filter(|&e| e > 0).unwrap_or(most);
    let mut end = lines.len().min(asked).min(most);
    let (mut body, mut size) = (Vec::new(), 0);
    for n in start..=end {
        let row = format!("{n:>5}  {}", lines[n - 1]);
        size += row.chars().count() + 1;
        if size > READ_CHARS {
            end = n - 1;
            break;
        }
        body.push(row);
    }
    let mut out = if body.is_empty() {
        "(nothing here)".into()
    } else {
        body.join("\n")
    };
    if start > 1 || end < lines.len() {
        out += &format!("\n[lines {start}-{end} of {}]", lines.len());
    }
    out
}

pub struct Workspace {
    /// real (paths.rs)
    pub root: PathBuf,
    pub test_cmd: Option<String>,
    pub sandbox: Sandbox,
    /// repo-relative paths the agent wrote
    pub written: BTreeSet<String>,
    /// what each path held before the agent first wrote it (None: no file), when a
    /// session keeps it for undo
    pub before: Option<BTreeMap<String, Option<Vec<u8>>>>,
    pub last_tests: Option<Done>,
}

impl Workspace {
    pub fn new(root: PathBuf, test_cmd: Option<String>, sandbox: Sandbox) -> Workspace {
        Workspace {
            root,
            test_cmd,
            sandbox,
            written: BTreeSet::new(),
            before: None,
            last_tests: None,
        }
    }

    fn git(&self, args: &[&str]) -> Out {
        let r = git(&self.root).args(args).output()?;
        if !r.status.success() {
            let err = String::from_utf8_lossy(&r.stderr);
            let what = args.iter().find(|a| !a.starts_with('-')).unwrap_or(&"");
            let err: String = err.trim().chars().take(500).collect();
            return Err(format!("git {what}: {err}").into());
        }
        Ok(String::from_utf8_lossy(&r.stdout).into_owned())
    }

    fn path(&self, p: &str) -> Result<Inside, Fail> {
        let at = resolve(&self.root, p)?;
        if is_secret(&at.rel) {
            return Err(format!("{p}: secret files and git internals are never read").into());
        }
        Ok(at)
    }

    fn existing(&self, p: &str) -> Result<Inside, Fail> {
        let at = self.path(p)?;
        if !at.full.exists() {
            return Err(format!("{p}: no such file or folder").into());
        }
        Ok(at)
    }

    /// One tool call that the policy allowed: its output.
    pub fn call(&mut self, name: &str, args: &Map<String, Value>) -> Out {
        let Some(tool) = TOOLS.iter().find(|t| t["name"] == *name) else {
            return Err(format!("no tool named {name}").into());
        };
        let known = &tool["input_schema"]["properties"];
        if let Some(k) = args.keys().find(|k| known.get(k.as_str()).is_none()) {
            return Err(format!("{name} has no argument {k}").into());
        }
        let a = Args(args);
        match name {
            "list" => self.list(a.folder()?),
            "read_file" => self.read_file(a.need("path")?, a.number("start")?, a.number("end")?),
            "search" => self.search(a.need("pattern")?, a.folder()?),
            "git_status" => self.git(&["status", "--short", "--branch"]),
            "git_diff" => self.git_diff(a.folder()?),
            "git_log" => self.git_log(a.text("path")?, a.number("n")?),
            "edit" => self.edit(a.need("path")?, a.need("old")?, a.need("new")?),
            "write_file" => self.write_file(a.need("path")?, a.need("content")?),
            "create" => self.create(a.need("path")?, a.need("content")?),
            "delete" => self.delete(a.need("path")?),
            "run_tests" => {
                let list = a
                    .get("paths")
                    .map(|v| v.as_array().ok_or("paths must be a list"));
                let list = list.transpose()?.into_iter().flatten();
                let paths: Option<Vec<&str>> = list.map(Value::as_str).collect();
                self.run_tests(&paths.ok_or("paths must be a list of texts")?)
            }
            _ => self.run(a.need("command")?),
        }
    }

    // -- read -------------------------------------------------------------------------------------

    fn list(&self, path: &str) -> Out {
        let at = self.existing(path)?;
        let rel = if at.rel.is_empty() { "." } else { &at.rel };
        let names = [
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            rel,
        ];
        let names = self.git(&names)?;
        let all: Vec<&str> = names
            .split('\0')
            .filter(|n| !n.is_empty() && !is_secret(n))
            .collect();
        if all.is_empty() {
            return Ok("(no files)".into());
        }
        let mut out = all[..all.len().min(LIST_MAX)].join("\n");
        if all.len() > LIST_MAX {
            out += &format!("\n[{} more]", all.len() - LIST_MAX);
        }
        Ok(out)
    }

    fn read_file(&self, path: &str, start: Option<usize>, end: Option<usize>) -> Out {
        let Inside { full, rel } = self.existing(path)?;
        if full.is_dir() {
            return Err(format!("{rel} is a folder: use list").into());
        }
        let mut data = Vec::new();
        std::fs::File::open(&full)?
            .take(8 << 20)
            .read_to_end(&mut data)?;
        if data[..data.len().min(8192)].contains(&0) {
            return Err(format!("{rel} is a binary file").into());
        }
        Ok(rows(&String::from_utf8_lossy(&data), start, end))
    }

    fn search(&self, pattern: &str, path: &str) -> Out {
        let at = self.existing(path)?;
        let rel = if at.rel.is_empty() { "." } else { &at.rel };
        let mut rg = std::process::Command::new("rg");
        rg.args([
            "-n",
            "--no-heading",
            "--null",
            "--color",
            "never",
            "--hidden",
        ]);
        rg.args([
            "--glob",
            "!.git",
            "--max-columns",
            "300",
            "--max-count",
            "50",
        ]);
        rg.args(["-e", pattern, "--", rel]).current_dir(&self.root);
        rg.stdin(std::process::Stdio::null());
        let found = rg.output().or_else(|_| {
            // no ripgrep
            let grep = [
                "grep",
                "-n",
                "-z",
                "-I",
                "-E",
                "--untracked",
                "-e",
                pattern,
                "--",
                rel,
            ];
            git(&self.root).args(grep).output()
        })?;
        search_rows(&found)
    }

    /// The diff of each changed path that isn't a secret file (read_file's rule).
    fn git_diff(&self, path: &str) -> Out {
        let at = self.path(path)?;
        let rel = if at.rel.is_empty() { "." } else { &at.rel };
        let literal = "--literal-pathspecs"; // names, not patterns
        let names = [
            literal,
            "diff",
            "--no-renames",
            "--name-only",
            "-z",
            "HEAD",
            "--",
            rel,
        ];
        let names = self.git(&names)?;
        let keep = names.split('\0').filter(|n| !n.is_empty() && !is_secret(n));
        let keep: Vec<&str> = keep.collect();
        let mut out = String::from("(no changes to tracked files)");
        if !keep.is_empty() {
            let mut args = vec![
                literal,
                "diff",
                DIFF[0],
                DIFF[1],
                "--no-renames",
                "HEAD",
                "--",
            ];
            args.extend(keep);
            out = self.git(&args)?;
        }
        let new = self.git(&["ls-files", "-z", "--others", "--exclude-standard"])?;
        let new = new.split('\0').filter(|n| !n.is_empty() && !is_secret(n));
        let new: Vec<&str> = new.collect();
        if !new.is_empty() {
            out += &format!("\nNew files: {}", new.join(", "));
        }
        Ok(out)
    }

    fn git_log(&self, path: Option<&str>, n: Option<usize>) -> Out {
        let count = format!("-{}", n.unwrap_or(10).clamp(1, 50));
        let mut args = vec!["log", &count, "--format=%h %ad %s", "--date=short", "--"];
        let at = path.map(|p| self.path(p)).transpose()?;
        args.extend(at.iter().map(|a| a.rel.as_str()).filter(|r| !r.is_empty()));
        let out = self.git(&args)?;
        Ok(if out.is_empty() {
            "(no commits)".into()
        } else {
            out
        })
    }

    // -- write ------------------------------------------------------------------------------------

    /// Remember what `at` holds, the first time it is written.
    fn keep(&mut self, at: &Inside) -> Result<(), Fail> {
        let Some(before) = &mut self.before else {
            return Ok(());
        };
        if !before.contains_key(&at.rel) {
            let there = at.full.symlink_metadata().is_ok();
            let held = there.then(|| std::fs::read(&at.full)).transpose()?;
            before.insert(at.rel.clone(), held);
        }
        Ok(())
    }

    fn write(&mut self, at: Inside, content: &str) -> Result<(), Fail> {
        if content.len() > WRITE_MAX {
            return Err(format!("over {} KB", WRITE_MAX / 1024).into());
        }
        if sandbox::ignored(&self.root, &at.rel) {
            // git couldn't stage it for the task's commit
            let rel = at.rel;
            return Err(
                format!("{rel} is ignored by git (.gitignore): pick a path git tracks").into(),
            );
        }
        if let Some(dir) = at.full.parent() {
            std::fs::create_dir_all(dir)?;
        }
        self.keep(&at)?;
        std::fs::write(&at.full, content)?;
        self.written.insert(at.rel);
        Ok(())
    }

    fn edit(&mut self, path: &str, old: &str, new: &str) -> Out {
        let at = self.existing(path)?;
        let text = text_of(&at)?;
        let n = if old.is_empty() {
            0
        } else {
            text.matches(old).count()
        };
        let rel = at.rel.clone();
        if n != 1 {
            return Err(format!(
                "old text found {n} times in {rel}; it must match exactly once (read the file again)"
            )
            .into());
        }
        self.write(at, &text.replacen(old, new, 1))?;
        Ok(format!("edited {rel}"))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Out {
        if self.path(path)?.full.symlink_metadata().is_err() {
            return Err(format!("{path}: no such file; create makes a new one").into());
        }
        let at = self.existing(path)?;
        text_of(&at)?;
        let rel = at.rel.clone();
        self.write(at, content)?;
        Ok(format!("wrote {rel}"))
    }

    fn create(&mut self, path: &str, content: &str) -> Out {
        let at = self.path(path)?;
        let rel = at.rel.clone();
        if at.full.symlink_metadata().is_ok() {
            return Err(format!("{rel} exists: use edit or write_file").into());
        }
        self.write(at, content)?;
        Ok(format!("created {rel}"))
    }

    fn delete(&mut self, path: &str) -> Out {
        let at = self.existing(path)?;
        if !at.full.is_file() {
            return Err(format!("{}: only files are deleted", at.rel).into());
        }
        self.keep(&at)?;
        std::fs::remove_file(&at.full)?;
        self.written.insert(at.rel.clone());
        Ok(format!("deleted {}", at.rel))
    }

    // -- run --------------------------------------------------------------------------------------

    fn run_tests(&mut self, paths: &[&str]) -> Out {
        let mut argv = split_command(self.test_cmd.as_deref().unwrap_or(""), cfg!(windows));
        if argv.is_empty() {
            return Err("tech.md names no test command that can be read".into());
        }
        for p in paths {
            let rel = self.existing(p)?.rel;
            argv.push(if rel.is_empty() { ".".into() } else { rel });
        }
        let done = self.sandbox.run(argv, &self.root)?;
        let out = format!("exit {}\n{}", done.code, done.out);
        self.last_tests = Some(done);
        Ok(out)
    }

    fn run(&self, command: &str) -> Out {
        let done = if cfg!(windows) {
            // no sandbox there, and cmd reads its line its own way
            let cmd = crate::plugins::cli::shell(command);
            sandbox::run(cmd, &self.root, sandbox::TIMEOUT)?
        } else {
            let argv = ["sh", "-c", command].map(String::from).to_vec();
            match shell::does(&self.root, command) {
                Some(Does::Read { git }) => self.sandbox.read(argv, &self.root, git)?,
                _ => self.sandbox.run(argv, &self.root)?,
            }
        };
        Ok(format!("exit {}\n{}", done.code, done.out))
    }
}

fn text_of(at: &Inside) -> Out {
    if at.full.is_dir() {
        return Err(format!("{} is a folder", at.rel).into());
    }
    Ok(std::fs::read_to_string(&at.full)?)
}

/// `path\0line:text` (rg) or `path\0line\0text` (git grep): the path ends at the NUL, whatever
/// colons it holds.
fn search_rows(found: &std::process::Output) -> Out {
    if !matches!(found.status.code(), Some(0 | 1)) {
        let err = String::from_utf8_lossy(&found.stderr);
        let err: String = err.trim().chars().take(300).collect();
        return Err(format!("search: {err}").into());
    }
    let text = String::from_utf8_lossy(&found.stdout);
    let rows = text.lines().filter_map(|l| l.split_once('\0'));
    let rows = rows.filter(|(name, _)| !is_secret(&name.replace('\\', "/")));
    let rows: Vec<String> = rows
        .map(|(name, rest)| format!("{name}:{}", rest.replacen('\0', ":", 1)))
        .collect();
    if rows.is_empty() {
        return Ok("(no matches)".into());
    }
    let mut out = rows[..rows.len().min(SEARCH_MAX)].join("\n");
    if rows.len() > SEARCH_MAX {
        out += &format!("\n[{} more matches]", rows.len() - SEARCH_MAX);
    }
    Ok(out)
}

/// The diff a write would make, for the owner's yes ("" for any other call).
pub fn preview(root: &Path, name: &str, args: &Map<String, Value>) -> String {
    let arg = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("");
    let Ok(at) = resolve(root, arg("path")) else {
        return String::new();
    };
    let before = if at.full.is_file() {
        match std::fs::read_to_string(&at.full) {
            Ok(t) => t,
            Err(_) => return String::new(),
        }
    } else {
        String::new()
    };
    let after = match name {
        "edit" if !arg("old").is_empty() => before.replacen(arg("old"), arg("new"), 1),
        "write_file" | "create" => arg("content").into(),
        "delete" => String::new(),
        _ => return String::new(),
    };
    diff(&at.rel, &before, &after)
}

/// The change to `rel` as a unified diff. Two texts with little in common can take minutes to
/// compare to the end; after DIFF_TIME the diff is right, but longer than it could be.
pub(crate) fn diff(rel: &str, before: &str, after: &str) -> String {
    similar::TextDiff::configure()
        .timeout(DIFF_TIME)
        .diff_lines(before, after)
        .unified_diff()
        .header(&format!("a/{rel}"), &format!("b/{rel}"))
        .to_string()
}

/// The lines a file's diff adds and removes.
pub(crate) fn counts(diff: &str) -> (usize, usize) {
    let of = |k| diff.lines().skip(2).filter(|l| l.starts_with(k)).count();
    (of('+'), of('-'))
}

/// tech.md's command as separate words, no shell. Windows keeps backslashes and drops the quotes
/// around a word. Empty when a quote is left open.
fn split_command(cmd: &str, windows: bool) -> Vec<String> {
    if !windows {
        return shlex::split(cmd).unwrap_or_default();
    }
    let (mut words, mut word, mut quote) = (Vec::new(), String::new(), None);
    let mut some = false;
    for c in cmd.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (None, '"' | '\'') => (quote, some) = (Some(c), true),
            (None, c) if c.is_whitespace() => {
                if some {
                    words.push(std::mem::take(&mut word));
                }
                some = false;
            }
            (_, c) => {
                word.push(c);
                some = true;
            }
        }
    }
    if quote.is_some() {
        return Vec::new();
    }
    if some {
        words.push(word);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    fn run_git(root: &Path, args: &[&str]) {
        let who = ["-c", "user.name=t", "-c", "user.email=t@t"];
        assert!(git(root).args(who).args(args).status().unwrap().success());
    }

    fn make() -> (tempfile::TempDir, Workspace) {
        let dir = tempfile::tempdir().unwrap();
        let root = super::super::paths::real(dir.path()).unwrap();
        run_git(&root, &["init", "-q"]);
        write(&root, "src/a.py", "x = 1\nx = 1\ny = 2\n");
        write(&root, ".env", "TOKEN=s3cret\n");
        write(&root, "README.md", "hi\n");
        (dir, Workspace::new(root, None, Sandbox::default()))
    }

    /// The output, or "Error: ...".
    fn call(ws: &mut Workspace, name: &str, args: Value) -> String {
        match ws.call(name, args.as_object().unwrap()) {
            Ok(out) => out,
            Err(Fail::Say(e)) => format!("Error: {e}"),
            Err(Fail::Stop(e)) => panic!("{e}"),
        }
    }

    #[test]
    fn reading() {
        let (_dir, mut ws) = make();
        let out = call(
            &mut ws,
            "read_file",
            json!({"path": "src/a.py", "start": 2, "end": 3}),
        );
        assert_eq!(out, "    2  x = 1\n    3  y = 2\n[lines 2-3 of 3]");
        let past = call(
            &mut ws,
            "read_file",
            json!({"path": "src/a.py", "start": 9}),
        );
        assert!(past.contains("of 3]"), "{past}");
        for (tool, args, want) in [
            ("read_file", json!({"path": ".env"}), "never read"),
            ("read_file", json!({"path": "src"}), "is a folder"),
            ("read_file", json!({"path": "nope"}), "no such file"),
            ("read_file", json!({"path": 3}), "must be text"),
            ("read_file", json!({}), "path is needed"),
            (
                "edit",
                json!({"path": "src/a.py", "bogus": 1}),
                "no argument bogus",
            ),
            ("fly", json!({}), "no tool named"),
        ] {
            let out = call(&mut ws, tool, args);
            assert!(out.starts_with("Error: ") && out.contains(want), "{out}");
        }
        // a secret file's lines and name never come back
        let out = call(&mut ws, "search", json!({"pattern": "s3cret|y = 2"}));
        assert!(out.contains("src/a.py") && !out.contains("s3cret"), "{out}");
        assert_eq!(
            call(&mut ws, "search", json!({"pattern": "zzz"})),
            "(no matches)"
        );
        assert!(call(&mut ws, "search", json!({"pattern": "("})).starts_with("Error: search: "));
        assert_eq!(call(&mut ws, "list", json!({})), "README.md\nsrc/a.py");
        assert!(call(&mut ws, "git_status", json!({})).contains("README.md"));
    }

    #[test]
    fn search_rows_of_both_programs() {
        let out = |text: &str| std::process::Output {
            status: Default::default(),
            stdout: text.into(),
            stderr: Vec::new(),
        };
        // a:b/.env is a secret file, not "a"; a plain name with a colon still shows
        let rg = search_rows(&out(
            "a:b/.env\u{0}1:TOKEN=s\ndir:note\u{0}1:s is: a word\n",
        ));
        assert_eq!(rg.unwrap(), "dir:note:1:s is: a word");
        let grep = search_rows(&out("a\\.git\\x\u{0}1\u{0}s\ndir:note\u{0}1\u{0}s\n"));
        assert_eq!(grep.unwrap(), "dir:note:1:s");
    }

    #[test]
    fn writing() {
        let (_dir, mut ws) = make();
        let edit = |old: &str, new: &str| json!({"path": "src/a.py", "old": old, "new": new});
        assert!(call(&mut ws, "edit", edit("x = 1", "x = 3")).contains("found 2 times"));
        assert!(call(&mut ws, "edit", edit("nope", "x")).contains("found 0 times"));
        assert!(call(&mut ws, "edit", edit("", "x")).contains("found 0 times"));
        let shown = preview(
            &ws.root,
            "edit",
            edit("y = 2", "y = 4").as_object().unwrap(),
        );
        assert!(
            shown.starts_with("--- a/src/a.py\n+++ b/src/a.py\n"),
            "{shown}"
        );
        assert!(shown.contains("-y = 2\n+y = 4\n"), "{shown}");
        assert_eq!(
            call(&mut ws, "edit", edit("y = 2", "y = 4")),
            "edited src/a.py"
        );
        let file = |p: &str| json!({"path": p, "content": "b\n"});
        assert!(call(&mut ws, "create", file("src/a.py")).contains("exists"));
        assert_eq!(
            call(&mut ws, "create", file("src/new/b.py")),
            "created src/new/b.py"
        );
        assert!(call(&mut ws, "create", file("../evil.py")).contains("outside"));
        assert!(call(&mut ws, "write_file", file("not-there")).contains("create makes a new one"));
        assert_eq!(
            call(&mut ws, "write_file", file("src/new/b.py")),
            "wrote src/new/b.py"
        );
        assert_eq!(
            call(&mut ws, "delete", json!({"path": "README.md"})),
            "deleted README.md"
        );
        assert!(call(&mut ws, "delete", json!({"path": "src"})).contains("only files"));
        assert!(ws
            .written
            .iter()
            .eq(["README.md", "src/a.py", "src/new/b.py"]));
        write(&ws.root, ".gitignore", "*.log\nbuild/\n");
        for p in ["run.log", "build/x.py"] {
            assert!(
                call(&mut ws, "create", file(p)).contains("ignored by git"),
                "{p}"
            );
        }
        assert!(!ws.root.join("run.log").exists());
    }

    #[test]
    fn a_diff_leaves_out_secret_files() {
        let (_dir, mut ws) = make();
        write(&ws.root, "config/private.pem", "KEY-v1\n");
        run_git(&ws.root, &["add", "-A"]);
        run_git(&ws.root, &["commit", "-qm", "base"]);
        for (rel, text) in [
            ("src/a.py", "z = 9\n"),
            (".env", "TOKEN=n3wsecret\n"),
            ("config/private.pem", "KEY-v2\n"),
            (".env.local", "NEW=untracked\n"),
        ] {
            write(&ws.root, rel, text);
        }
        for args in [json!({}), json!({"path": "."}), json!({"path": "config"})] {
            let out = call(&mut ws, "git_diff", args);
            for leak in ["s3cret", "n3wsecret", "KEY-v", ".env", "private.pem"] {
                assert!(!out.contains(leak), "{leak}: {out}");
            }
        }
        assert!(call(&mut ws, "git_diff", json!({})).contains("+z = 9"));
        let none = call(&mut ws, "git_diff", json!({"path": "config"}));
        assert!(none.contains("(no changes to tracked files)"));
        assert!(call(&mut ws, "git_log", json!({"n": 3.0})).ends_with(" base\n"));
    }

    #[test]
    fn a_command_line_is_split_without_a_shell() {
        let split = |c, w| split_command(c, w).join("|");
        assert_eq!(
            split(r#"'/my py' -c "print(3)" a\ b"#, false),
            "/my py|-c|print(3)|a b"
        );
        assert_eq!(
            split(r#""C:\my py\python.exe" -m pytest  ''"#, true),
            r"C:\my py\python.exe|-m|pytest|"
        );
        assert_eq!(split(r#"a "b"#, true), "");
        assert_eq!(split(r#"a "b"#, false), "");
    }

    #[cfg(unix)]
    #[test]
    fn commands_and_tests() {
        let (_dir, mut ws) = make();
        assert!(call(&mut ws, "run_tests", json!({})).contains("no test command"));
        ws.test_cmd = Some("echo tests:".into());
        let out = call(&mut ws, "run_tests", json!({"paths": ["src/a.py", "."]}));
        assert_eq!(out, "exit 0\ntests: src/a.py .\n");
        assert_eq!(ws.last_tests.as_ref().unwrap().code, 0);
        assert!(call(&mut ws, "run_tests", json!({"paths": ["gone"]})).contains("no such file"));
        assert_eq!(
            call(&mut ws, "run", json!({"command": "echo $((1+1)); exit 4"})),
            "exit 4\n2\n"
        );
    }
}
