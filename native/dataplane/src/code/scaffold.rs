// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma code init` and `brahma code new`: foundation steering read from the repository, and spec
//! templates. No model is called: init writes what it can tell from the files, for the owner to
//! edit. Nothing that exists is overwritten, and nothing is written to .kiro/.

use super::paths::git_text;
use super::spec::check_name;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::Path;

const FRONT: &str = "---\ninclusion: always\n---\n\n";
const MAX_READ: u64 = 64 * 1024;

/// The start of a file of the project, or "" (a link is not followed).
fn read(root: &Path, rel: &str) -> String {
    let p = root.join(rel);
    let mut raw = Vec::new();
    if p.symlink_metadata().is_ok_and(|m| m.is_file()) {
        if let Ok(f) = std::fs::File::open(p) {
            let _ = f.take(MAX_READ).read_to_end(&mut raw);
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}

/// The README's title and first paragraph.
fn readme(root: &Path) -> (String, String) {
    let folder = root.file_name().unwrap_or_default().to_string_lossy();
    let names = ["README.md", "README.rst", "README.txt", "README"];
    let text = names.iter().map(|n| read(root, n)).find(|t| !t.is_empty());
    let Some(text) = text else {
        return (folder.into(), String::new());
    };
    let title = text.lines().find(|l| l.starts_with('#'));
    let title = title.map_or("", |l| l.trim_start_matches(['#', ' ']).trim());
    let (mut paras, mut open) = (Vec::<Vec<&str>>::new(), false);
    for line in text.lines().map(str::trim) {
        match (line.is_empty(), open, paras.last_mut()) {
            (true, ..) => {}
            (false, true, Some(p)) => p.push(line),
            _ => paras.push(vec![line]),
        }
        open = !line.is_empty();
    }
    let prose = |p: &&Vec<&str>| {
        let other = ["#", "<", "[!", "![", "```", "|", "=", "-"];
        !other.iter().any(|o| p[0].starts_with(o))
    };
    let body = paras.iter().find(prose).map_or(String::new(), |p| {
        let words: Vec<&str> = p.iter().flat_map(|l| l.split_whitespace()).collect();
        words.join(" ").chars().take(600).collect()
    });
    let title = if title.is_empty() { &folder } else { title };
    (title.into(), body)
}

/// What this repository's files point to.
#[derive(Debug, Default)]
struct Detected {
    languages: Vec<&'static str>,
    test: Option<String>,
    lint: Option<String>,
}

fn detect(root: &Path) -> Detected {
    let is_file = |rel: &str| root.join(rel).is_file();
    let mut d = Detected::default();
    let py = read(root, "pyproject.toml");
    if !py.is_empty() || is_file("setup.py") {
        d.languages.push("Python");
        let venv = ".venv/bin/python";
        let python = if is_file(venv) { venv } else { "python" };
        if py.contains("pytest") || root.join("tests").is_dir() {
            d.test = Some(format!("{python} -m pytest -q"));
        }
        if py.contains("[tool.ruff") {
            d.lint = Some("ruff check .".into());
        }
    }
    let package = read(root, "package.json");
    if !package.is_empty() {
        d.languages.push(if is_file("tsconfig.json") {
            "TypeScript"
        } else {
            "JavaScript"
        });
        let doc: Value = serde_json::from_str(&package).unwrap_or_default();
        let has = |k: &str| doc["scripts"].get(k).is_some();
        if d.test.is_none() && has("test") {
            d.test = Some("npm test".into());
        }
        if d.lint.is_none() && has("lint") {
            d.lint = Some("npm run lint".into());
        }
    }
    for (file, language, test) in [
        ("Cargo.toml", "Rust", Some("cargo test")),
        ("go.mod", "Go", Some("go test ./...")),
        ("Package.swift", "Swift", Some("swift test")),
        ("Gemfile", "Ruby", None),
        ("pom.xml", "Java", Some("mvn -q test")),
        ("build.gradle", "Java or Kotlin", Some("./gradlew test")),
    ] {
        if is_file(file) {
            d.languages.push(language);
            d.test = d.test.or(test.map(String::from));
        }
    }
    d
}

/// Top-level folders (with a `/`) and files git knows, with a file count each.
fn top(root: &Path) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let tracked = git_text(root, &["ls-files", "-z"]).unwrap_or_default();
    for f in tracked.split('\0').filter(|f| !f.is_empty()) {
        let head = match f.split_once('/') {
            Some((dir, _)) => format!("{dir}/"),
            None => f.to_string(),
        };
        *counts.entry(head).or_insert(0) += 1;
    }
    if counts.is_empty() {
        let all = std::fs::read_dir(root).into_iter().flatten().flatten();
        let names = all.map(|e| e.file_name().to_string_lossy().into_owned());
        counts.extend(names.filter(|n| !n.starts_with('.')).map(|n| (n, 1)));
    }
    counts
}

fn foundation(root: &Path) -> [(&'static str, String); 3] {
    let (title, about) = readme(root);
    let d = detect(root);
    let or = |s: String, blank: &str| if s.is_empty() { blank.into() } else { s };
    let about = or(about, "<what it is, for whom, in two or three sentences>");
    let product = format!(
        "{FRONT}# Product\n\n{title}: {about}\n\n(From the README. Say who uses it and what must \
         never break.)\n"
    );
    let row = |kind: &str, cmd: &Option<String>| {
        let cmd = cmd.as_ref()?;
        Some(format!("- {kind}: `{cmd}`"))
    };
    let commands = [row("test", &d.test), row("lint", &d.lint)];
    let commands: Vec<String> = commands.into_iter().flatten().collect();
    let tech = format!(
        "{FRONT}# Tech\n\nLanguages: {}.\n\n## Commands\n\nBrahma Code runs these without asking (in \
         its sandbox). Any other command asks every time.\n\n{}\n\n## Protected paths\n\nChanges here \
         ask every time, in every mode, on top of the built-in list (.github/, lockfiles, installers, \
         LICENSE files, agent setup files). Add the trust and crypto code:\n\n- `<path or glob>`\n",
        or(d.languages.join(", "), "<languages>"),
        or(
            commands.join("\n"),
            "- test: `<the command that runs the tests>`"
        ),
    );
    let rows = top(root).into_iter().take(60).map(|(name, n)| {
        let files = if name.ends_with('/') {
            format!(" ({n} files)")
        } else {
            String::new()
        };
        format!("- `{name}`{files}")
    });
    let rows: Vec<String> = rows.collect();
    let structure = format!(
        "{FRONT}# Structure\n\nTop level, from git:\n\n{}\n\n(Say what each folder holds.)\n",
        rows.join("\n")
    );
    [
        ("product.md", product),
        ("tech.md", tech),
        ("structure.md", structure),
    ]
}

/// A new file: one that exists is left alone (false).
fn create(root: &Path, rel: &str, text: &str) -> Result<bool, String> {
    let made = std::fs::File::create_new(root.join(rel));
    match made.and_then(|mut f| f.write_all(text.as_bytes())) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(format!("{rel}: {e}")),
    }
}

/// Write the foundation steering files that don't exist yet: the paths written.
pub fn init(root: &Path) -> Result<Vec<String>, String> {
    const DIR: &str = ".brahma/steering";
    std::fs::create_dir_all(root.join(DIR)).map_err(|e| format!("{DIR}: {e}"))?;
    let mut written = Vec::new();
    for (name, text) in foundation(root) {
        let rel = format!("{DIR}/{name}");
        if create(root, &rel, &text)? {
            written.push(rel);
        }
    }
    Ok(written)
}

const REQUIREMENTS: &str = "# Requirements: {name}

## Introduction

<What this feature is for, in two or three sentences.>

## Requirements

### Requirement 1: <short title>

**User Story:** As a <role>, I want <capability>, so that <benefit>.

#### Acceptance Criteria

1. WHEN <trigger> THE SYSTEM SHALL <response>
2. IF <unwanted condition> THEN THE SYSTEM SHALL <response>
";

const BUGFIX: &str = "# Bugfix: {name}

<What goes wrong, where, and how to reproduce it.>

## Current behavior

1. WHEN <trigger> THE SYSTEM <does what it does now>

## Expected behavior

1. WHEN <trigger> THE SYSTEM SHALL <response>

## Unchanged behavior

These become regression tests, written and passing before the fix.

1. WHEN <trigger> THE SYSTEM SHALL CONTINUE TO <response>
";

const DESIGN: &str = "# Design: {name}

## Overview

<The approach in a paragraph.>

## Architecture

## Components

## Data flow

## Error handling

## Testing strategy

## Correctness properties

### Property 1: <name>

<A statement that holds for every input, checked by a property-based test.>

Validates: {first}
";

const TASKS: &str = "# Tasks: {name}

- [ ] 1.1 <a task small enough for one commit>
  - _Requirements: 1.1_
";

const BUGFIX_TASKS: &str = "# Tasks: {name}

- [ ] 1.1 <write tests for the unchanged behavior; they pass before the fix>
  - _Requirements: 3.1_
  - _Tests: <test file>_
- [ ] 1.2 <fix the bug, with a test that failed before the fix>
  - _Requirements: 2.1_
  - _After: 1.1_
  - _Tests: <test file>_
";

/// The kinds of spec `new` starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    Feature,
    DesignFirst,
    Bugfix,
    Quick,
}

/// Create .brahma/specs/<name>/ from templates: the paths written, the one to start with first.
pub fn new(root: &Path, name: &str, kind: Start) -> Result<Vec<String>, String> {
    check_name(name)?;
    let rel = format!(".brahma/specs/{name}");
    let dir = root.join(&rel);
    if dir.symlink_metadata().is_ok() {
        return Err(format!("{rel} exists"));
    }
    let (requirements, design) = (("requirements.md", REQUIREMENTS), ("design.md", DESIGN));
    let tasks = ("tasks.md", TASKS);
    let files = match kind {
        Start::Feature => vec![requirements, design, tasks],
        Start::DesignFirst => vec![design, requirements, tasks],
        Start::Bugfix => vec![("bugfix.md", BUGFIX), design, ("tasks.md", BUGFIX_TASKS)],
        Start::Quick => vec![tasks],
    };
    let first = if kind == Start::Bugfix { "2.1" } else { "1.1" };
    std::fs::create_dir_all(&dir).map_err(|e| format!("{rel}: {e}"))?;
    let mut out = Vec::new();
    for (file, text) in files {
        let text = text.replace("{name}", name).replace("{first}", first);
        let path = format!("{rel}/{file}");
        create(root, &path, &text)?;
        out.push(path);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{ears, paths::git, spec, steering};
    use super::*;
    use spec::tests::write;

    #[test]
    fn foundation_steering_from_the_repository() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let git = |args: &[&str]| assert!(git(root).args(args).status().unwrap().success());
        git(&["init", "-q"]);
        write(
            root,
            "README.md",
            "# Demo\n\n[![badge](x)](y)\n\nA small tool\nthat sorts lists.\n\nMore.\n",
        );
        write(root, "pyproject.toml", "[project]\nname='d'\n[tool.ruff]\n");
        write(root, "tests/test_x.py", "");
        write(
            root,
            "package.json",
            r#"{"scripts": {"test": "x", "lint": "y"}}"#,
        );
        git(&["add", "-A"]);
        assert_eq!(init(root).unwrap().len(), 3);
        let of = |f: &str| read(root, &format!(".brahma/steering/{f}"));
        let tech = of("tech.md");
        assert!(tech.contains("Languages: Python, JavaScript."), "{tech}");
        assert!(tech.contains("- test: `python -m pytest -q`\n- lint: `ruff check .`\n"));
        assert!(of("product.md").contains("Demo: A small tool that sorts lists.\n"));
        assert!(of("structure.md").contains("- `README.md`\n"));
        assert!(of("structure.md").contains("- `tests/` (1 files)"));
        let items = steering::load(root).unwrap();
        assert_eq!(steering::command(&items, "lint").unwrap(), "ruff check .");
        write(root, ".brahma/steering/product.md", "mine");
        assert!(init(root).unwrap().is_empty() && of("product.md") == "mine");
    }

    #[test]
    fn spec_templates_have_blanks_to_fill_in() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (name, kind, first, files) in [
            ("f", Start::Feature, "requirements.md", 3),
            ("d", Start::DesignFirst, "design.md", 3),
            ("b", Start::Bugfix, "bugfix.md", 3),
            ("q", Start::Quick, "tasks.md", 1),
        ] {
            let made = new(root, name, kind).unwrap();
            assert_eq!(made[0], format!(".brahma/specs/{name}/{first}"));
            assert_eq!(made.len(), files);
            let found = ears::lint(&spec::load(root, name).unwrap());
            let errors = ears::errors(&found);
            assert!(!errors.is_empty(), "{name}");
            assert!(errors.iter().all(|f| f.code == "placeholder"), "{errors:?}");
        }
        assert!(new(root, "q", Start::Quick).unwrap_err().contains("exists"));
        assert!(new(root, "../q", Start::Quick).is_err());
    }
}
