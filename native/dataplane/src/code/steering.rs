// SPDX-License-Identifier: AGPL-3.0-only
//! Steering: a project's standing instructions for Brahma Code (docs/code.md).
//!
//! Files are `.brahma/steering/*.md`; a project with no `.brahma/steering/` but a `.kiro/steering/`
//! is read from there, read-only. Each file may start with front matter:
//!
//!   ---
//!   inclusion: always | fileMatch | manual | auto      (no front matter: always)
//!   fileMatchPattern: "src/**/*.py"                    (fileMatch; a list is allowed)
//!   name: api-style                                    (manual and auto; default: the file name)
//!   description: How we write HTTP handlers            (auto)
//!   ---
//!
//!   always     in every task's prompt, first, so the prefix cache keeps it across tasks
//!   fileMatch  when a file the task names matches the pattern
//!   manual     when the task text says #name
//!   auto       listed by name and description; the model reads it with read_file when it applies
//!
//! AGENTS.md at the root is always loaded. `#[[file:path]]` puts that file's text in place (inside
//! the project, never a secret file). Each mode has a token budget: over budget is an error, never a
//! silent cut.

use super::paths::{globmatch, is_secret, resolve};
use crate::chatapi::pyjson::repr_str;
use regex::Regex;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::LazyLock;

const FOUNDATION: [&str; 3] = ["product.md", "tech.md", "structure.md"];
const MAX_FILE: u64 = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Always,
    FileMatch,
    Manual,
    Auto,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Always, Mode::FileMatch, Mode::Manual, Mode::Auto];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Always => "always",
            Mode::FileMatch => "fileMatch",
            Mode::Manual => "manual",
            Mode::Auto => "auto",
        }
    }

    /// Estimated tokens in one prompt. auto counts each file on its own.
    fn budget(self) -> usize {
        match self {
            Mode::Always => 8000,
            Mode::FileMatch | Mode::Manual => 6000,
            Mode::Auto => 4000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Steering {
    pub name: String,
    /// repo-relative
    pub path: String,
    pub inclusion: Mode,
    /// the body, with file references filled in
    pub text: String,
    pub patterns: Vec<String>,
    pub description: String,
}

impl Steering {
    /// An estimate the budgets use: 4 characters a token, rounded up. No tokenizer, so it is the
    /// same on every node.
    fn tokens(&self) -> usize {
        self.text.chars().count().div_ceil(4)
    }

    fn file(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or("")
    }
}

/// This project's steering folder (repo-relative), and whether it is .kiro's.
pub fn folder(root: &Path) -> Option<(&'static str, bool)> {
    let both = [(".brahma/steering", false), (".kiro/steering", true)];
    both.into_iter().find(|(d, _)| root.join(d).is_dir())
}

/// Front matter: each key's values (one for `key: value`).
type Meta = HashMap<String, Vec<String>>;

fn unquoted(v: &str) -> String {
    let v = v.trim();
    let inner = ['"', '\''].iter().find_map(|&q| {
        let v = v.strip_prefix(q)?;
        v.strip_suffix(q)
    });
    inner.unwrap_or(v).to_string()
}

/// The front matter and the body. A small YAML subset: `key: value`, quoted values, `[a, b]` and
/// `- item` lists.
fn front_matter(text: &str) -> (Meta, &str) {
    static KEY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$").expect("a regex"));
    static ITEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s+-\s+(.*)$").expect("a regex"));
    let mut meta = Meta::new();
    let mut lines = text.split_inclusive('\n');
    let first = lines.next().unwrap_or("");
    let mut at = first.len();
    if !text.starts_with("---") {
        return (meta, text);
    }
    let mut key = String::new();
    for line in lines {
        at += line.len();
        let line = line.trim_end();
        if line.trim() == "---" {
            return (meta, text[at..].trim_start_matches(['\r', '\n']));
        }
        if line.trim_start().starts_with('#') {
            continue;
        }
        if let Some(m) = KEY.captures(line) {
            key = m[1].to_string();
            let value = m[2].trim();
            let list = value.strip_prefix('[').and_then(|v| v.strip_suffix(']'));
            let values: Vec<String> = match list {
                Some(l) => l.split(',').map(unquoted).collect(),
                None => vec![unquoted(value)],
            };
            let values = values.into_iter().filter(|v| !v.is_empty());
            meta.insert(key.clone(), values.collect());
        } else if let (Some(m), Some(list)) = (ITEM.captures(line), meta.get_mut(&key)) {
            list.push(unquoted(&m[1]));
        }
    }
    (Meta::new(), text) // it never ends: not front matter
}

fn read(root: &Path, rel: &str) -> Result<String, String> {
    let at = resolve(root, rel)?;
    if is_secret(&at.rel) {
        return Err(format!("{rel}: a secret file is never read"));
    }
    let raw = || -> std::io::Result<Option<Vec<u8>>> {
        if at.full.metadata()?.len() > MAX_FILE {
            return Ok(None);
        }
        std::fs::read(&at.full).map(Some)
    };
    match raw() {
        Ok(Some(raw)) => Ok(String::from_utf8_lossy(&raw).into_owned()),
        Ok(None) => Err(format!("{rel}: over {} KB", MAX_FILE / 1024)),
        Err(e) => Err(format!("{rel}: {e}")),
    }
}

/// `text` of the file `rel`, each `#[[file:path]]` in it replaced by that file.
fn fill_refs(root: &Path, text: &str, rel: &str) -> Result<String, String> {
    static REF: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"#\[\[file:([^\]\n]+)\]\]").expect("a regex"));
    let (mut out, mut at) = (String::new(), 0);
    for m in REF.captures_iter(text) {
        let (Some(whole), name) = (m.get(0), &m[1]) else {
            continue;
        };
        out += &text[at..whole.start()];
        let file = read(root, name.trim());
        out += &file.map_err(|e| format!("{rel}: #[[file:{name}]]: {e}"))?;
        at = whole.end();
    }
    out += &text[at..];
    Ok(out.trim().to_string())
}

fn one(root: &Path, rel: &str) -> Result<Steering, String> {
    let text = read(root, rel)?; // a link to a file outside the project is refused
    let (meta, body) = front_matter(&text);
    let get = |k: &str| meta.get(k).filter(|v| !v.is_empty());
    let first = |k: &str| get(k).map(|v| v.join(", "));
    let said = first("inclusion").unwrap_or("always".into());
    let mode = Mode::ALL
        .into_iter()
        .find(|m| m.name().eq_ignore_ascii_case(&said));
    let inclusion = mode.ok_or_else(|| {
        let names = Mode::ALL.map(Mode::name).join(", ");
        format!(
            "{rel}: inclusion must be one of {names}, not {}",
            repr_str(&said)
        )
    })?;
    let patterns = get("fileMatchPattern").or(get("fileMatchPatterns"));
    if inclusion == Mode::FileMatch && patterns.is_none() {
        return Err(format!(
            "{rel}: inclusion fileMatch needs a fileMatchPattern"
        ));
    }
    let file = rel.rsplit('/').next().unwrap_or(rel);
    let stem = file.strip_suffix(".md").unwrap_or(file);
    Ok(Steering {
        name: first("name").unwrap_or(stem.into()),
        path: rel.into(),
        inclusion,
        text: fill_refs(root, body, rel)?,
        patterns: patterns.cloned().unwrap_or_default(),
        description: first("description").unwrap_or_default(),
    })
}

/// Every steering file of the project, in a fixed order (AGENTS.md, product, tech, structure, then
/// by name), so the same files make the same prompt prefix.
pub fn load(root: &Path) -> Result<Vec<Steering>, String> {
    let mut out = Vec::new();
    if root.join("AGENTS.md").is_file() {
        out.push(Steering {
            name: "AGENTS".into(),
            path: "AGENTS.md".into(),
            inclusion: Mode::Always,
            text: fill_refs(root, &read(root, "AGENTS.md")?, "AGENTS.md")?,
            patterns: Vec::new(),
            description: String::new(),
        });
    }
    if let Some((dir, _)) = folder(root) {
        let all = std::fs::read_dir(root.join(dir)).map_err(|e| format!("{dir}: {e}"))?;
        let all = all.flatten().filter(|e| e.path().is_file());
        let names: BTreeSet<String> = all
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.ends_with(".md"))
            .collect();
        for n in names {
            out.push(one(root, &format!("{dir}/{n}"))?);
        }
    }
    let (mut seen, mut twice) = (BTreeSet::new(), BTreeSet::new());
    for s in &out {
        let named = matches!(s.inclusion, Mode::Manual | Mode::Auto);
        if named && !seen.insert(s.name.as_str()) {
            twice.insert(s.name.as_str());
        }
    }
    if !twice.is_empty() {
        let twice: Vec<&str> = twice.into_iter().collect();
        return Err(format!("two steering files are named {}", twice.join(", ")));
    }
    out.sort_by_key(|s| {
        let known = FOUNDATION.iter().position(|f| *f == s.file());
        let place = if s.path == "AGENTS.md" {
            0
        } else {
            1 + known.unwrap_or(FOUNDATION.len())
        };
        (place, s.path.clone())
    });
    Ok(out)
}

/// `items` (all of one mode, as they go in one prompt), when they are within its budget.
fn within(mode: Mode, items: Vec<&Steering>) -> Result<Vec<&Steering>, String> {
    let budget = mode.budget();
    if mode == Mode::Auto {
        return match items.iter().find(|s| s.tokens() > budget) {
            Some(s) => Err(format!(
                "{}: about {} tokens, over the auto budget of {budget}",
                s.path,
                s.tokens()
            )),
            None => Ok(items),
        };
    }
    let total: usize = items.iter().map(|s| s.tokens()).sum();
    if total <= budget {
        return Ok(items);
    }
    let sizes = items.iter().map(|s| format!("{} {}", s.path, s.tokens()));
    let sizes: Vec<String> = sizes.collect();
    Err(format!(
        "{} steering is about {total} tokens ({}), over its budget of {budget}: shorten it or \
         change a file's inclusion",
        mode.name(),
        sizes.join(", ")
    ))
}

fn of(items: &[Steering], mode: Mode) -> impl Iterator<Item = &Steering> {
    items.iter().filter(move |s| s.inclusion == mode)
}

pub fn always(items: &[Steering]) -> Result<Vec<&Steering>, String> {
    within(Mode::Always, of(items, Mode::Always).collect())
}

pub fn auto(items: &[Steering]) -> Result<Vec<&Steering>, String> {
    within(Mode::Auto, of(items, Mode::Auto).collect())
}

pub fn for_files<'a>(items: &'a [Steering], paths: &[String]) -> Result<Vec<&'a Steering>, String> {
    let meant = |s: &&Steering| {
        let mut patterns = s.patterns.iter();
        patterns.any(|p| paths.iter().any(|f| globmatch(p, f)))
    };
    let found = of(items, Mode::FileMatch).filter(meant).collect();
    within(Mode::FileMatch, found)
}

/// Manual steering the text asks for with #name.
pub fn manual<'a>(items: &'a [Steering], text: &str) -> Result<Vec<&'a Steering>, String> {
    static TAG: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"#([A-Za-z0-9][\w.-]*)").expect("a regex"));
    let mut asked = BTreeSet::new();
    for m in TAG.captures_iter(text) {
        let start = m.get(0).map_or(0, |m| m.start());
        let before = text[..start].chars().next_back();
        if !before.is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '#')) {
            asked.insert(m[1].to_string());
            asked.insert(m[1].trim_end_matches('.').to_string()); // the end of a sentence
        }
    }
    let found = of(items, Mode::Manual).filter(|s| asked.contains(&s.name));
    within(Mode::Manual, found.collect())
}

/// Budget problems in any mode, for `brahma code status`. Each fileMatch and manual file is checked
/// on its own (which ones meet depends on the task).
pub fn check_all(items: &[Steering]) -> Vec<String> {
    let mut problems = Vec::new();
    for mode in Mode::ALL {
        let group: Vec<&Steering> = of(items, mode).collect();
        if matches!(mode, Mode::Always | Mode::Auto) {
            problems.extend(within(mode, group).err());
        } else {
            problems.extend(
                group
                    .into_iter()
                    .filter_map(|s| within(mode, vec![s]).err()),
            );
        }
    }
    problems
}

fn tech(items: &[Steering]) -> impl Iterator<Item = &Steering> {
    items.iter().filter(|s| s.file() == "tech.md")
}

/// The command tech.md names for `kind` ("test" or "lint"), as a line ``- test: `cmd` ``.
pub fn command(items: &[Steering], kind: &str) -> Option<String> {
    static CMD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?im)^\s*[-*]\s*(test|lint)\s*:\s*`([^`\n]+)`").expect("a regex")
    });
    let mut all = tech(items).flat_map(|s| CMD.captures_iter(&s.text));
    let found = all.find(|m| m[1].eq_ignore_ascii_case(kind))?;
    Some(found[2].trim().to_string())
}

/// Extra protected path globs from tech.md's `## Protected paths` section (backticked bullets).
/// Steering can add protected paths, never remove the built-in ones.
pub fn protected(items: &[Steering]) -> Vec<String> {
    static HEAD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^#+\s*Protected paths\s*$").expect("a regex"));
    static ANY_HEAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#+\s").expect("a regex"));
    static ROW: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\s*[-*]\s*`([^`]+)`").expect("a regex"));
    let mut out = Vec::new();
    for s in tech(items) {
        let section = s.text.lines().skip_while(|l| !HEAD.is_match(l)).skip(1);
        let section = section.take_while(|l| !ANY_HEAD.is_match(l));
        out.extend(section.filter_map(|l| Some(ROW.captures(l)?[1].to_string())));
    }
    out
}

/// A steering file as the prompt shows it.
pub fn shown(s: &Steering) -> String {
    format!(
        "<steering name=\"{}\" file=\"{}\">\n{}\n</steering>",
        s.name, s.path, s.text
    )
}

#[cfg(test)]
mod tests {
    use super::super::spec::tests::write;
    use super::*;

    fn names(items: Result<Vec<&Steering>, String>) -> Vec<String> {
        items.unwrap().iter().map(|s| s.name.clone()).collect()
    }

    #[test]
    fn modes_order_references_and_budgets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (rel, text) in [
            ("AGENTS.md", "Agents first."),
            ("docs/api.md", "Handlers return JSON."),
            (".brahma/steering/zz.md", "Extra always."),
            (
                ".brahma/steering/tech.md",
                "---\r\ninclusion: always\r\n---\r\n# Tech\n\n- test: `pytest -q`\n- lint: `ruff check .`\n\
                 \n## Protected paths\n\n- `src/crypto/`\n- `<path or glob>`\n\n## Other\n- `nope`\n",
            ),
            (".brahma/steering/product.md", "Product."),
            (
                ".brahma/steering/ts.md",
                "---\ninclusion: fileMatch\nfileMatchPattern:\n  - \"src/**/*.ts\"\n  - '*.tsx'\n---\nTS rules.",
            ),
            (
                ".brahma/steering/api.md",
                "---\ninclusion: manual\n---\nSee #[[file:docs/api.md]]",
            ),
            (
                ".brahma/steering/db.md",
                "---\ninclusion: auto\nname: database\ndescription: How we migrate\n---\nMigrations.",
            ),
        ] {
            write(root, rel, text);
        }
        let items = load(root).unwrap();
        assert_eq!(names(always(&items)), ["AGENTS", "product", "tech", "zz"]);
        assert!(items[2].text.starts_with("# Tech"));
        let files = |f: &str| names(for_files(&items, &[f.into()]));
        assert_eq!(
            (files("src/a/b.ts"), files("web/x.tsx")),
            (vec!["ts".into()], vec!["ts".into()])
        );
        assert!(files("a.py").is_empty());
        let api = manual(&items, "do it with #api please").unwrap();
        assert_eq!(api[0].text, "See Handlers return JSON.");
        assert_eq!(names(manual(&items, "(#api). It uses #api.")), ["api"]);
        assert!(names(manual(&items, "no tag here, issue#api ##api")).is_empty());
        assert_eq!(auto(&items).unwrap()[0].description, "How we migrate");
        assert_eq!(names(auto(&items)), ["database"]);
        assert_eq!(command(&items, "test").as_deref(), Some("pytest -q"));
        assert_eq!(command(&items, "lint").as_deref(), Some("ruff check ."));
        assert_eq!(protected(&items), ["src/crypto/", "<path or glob>"]);
        assert!(check_all(&items).is_empty());

        write(root, ".brahma/steering/big.md", &"x".repeat(8000 * 4));
        let items = load(root).unwrap();
        assert!(always(&items).unwrap_err().contains("over its budget"));
        assert!(check_all(&items)[0].starts_with("always steering"));
    }

    #[test]
    fn what_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, ".env", "TOKEN=1");
        for (text, want) in [
            ("#[[file:../outside.md]]", "outside"),
            ("#[[file:.env]]", "secret"),
            ("#[[file:gone.md]]", "gone.md"),
            ("---\ninclusion: sometimes\n---\nx", "not 'sometimes'"),
            (
                "---\ninclusion: fileMatch\n---\nx",
                "needs a fileMatchPattern",
            ),
        ] {
            write(root, ".brahma/steering/a.md", text);
            let e = load(root).unwrap_err();
            assert!(
                e.starts_with(".brahma/steering/a.md: ") && e.contains(want),
                "{e}"
            );
        }
        for f in ["a", "b"] {
            let text = "---\ninclusion: manual\nname: same\n---\nx";
            write(root, &format!(".brahma/steering/{f}.md"), text);
        }
        assert!(load(root)
            .unwrap_err()
            .contains("two steering files are named same"));
    }

    #[test]
    fn kiros_steering_is_read_when_there_is_no_other() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), ".kiro/steering/product.md", "From Kiro.");
        write(dir.path(), ".kiro/hooks/h.json", "{}");
        let items = load(dir.path()).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].path, ".kiro/steering/product.md");
        assert_eq!(folder(dir.path()), Some((".kiro/steering", true)));
    }

    #[test]
    fn text_that_only_looks_like_front_matter() {
        assert_eq!(front_matter("--- a rule\ntext").1, "--- a rule\ntext");
        let (meta, body) = front_matter("---\n# note\na: [x, 'y']\nb:\n---\n\nbody");
        assert_eq!(
            (meta["a"].join("|"), meta["b"].len(), body),
            ("x|y".into(), 0, "body")
        );
    }
}
