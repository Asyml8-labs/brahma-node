// SPDX-License-Identifier: AGPL-3.0-only
//! Specs: requirements (or a bug report), design and tasks for one piece of work (docs/code.md).
//!
//!   .brahma/specs/<name>/  requirements.md | bugfix.md   design.md   tasks.md   tasks.state.json
//!
//! A spec with requirements.md is a feature spec, with bugfix.md a bugfix spec, with neither a
//! quick spec. A project with a spec in `.kiro/specs/<name>/` and none in `.brahma/specs/` is read
//! from there and never written: its task state is kept in ~/.brahma/code/state/ instead.
//!
//! requirements.md: `### Requirement N: title`, a `**User Story:**` line, and numbered acceptance
//! criteria (N.1, N.2, ...) in EARS form. bugfix.md: `## Current behavior` (1.x), `## Expected
//! behavior` (2.x) and `## Unchanged behavior` (3.x), each a numbered list. design.md: sections, and
//! correctness properties (`### Property 1: ...`) that each name the criteria they check
//! (`Validates: 2.3`). tasks.md: `- [ ] 2.1 text`, `- [ ]* 2.2 text` for an optional task, and
//! detail lines under a task: `_Requirements: 1.2, 3.1_`, `_After: 1.3_`, `_Tests: tests/test_x.py_`.

use super::paths::real;
use crate::chatapi::pyjson::repr_str;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// In the order a prompt shows them.
pub const FILES: [&str; 4] = ["requirements.md", "bugfix.md", "design.md", "tasks.md"];
const MAX_FILE: u64 = 512 * 1024;
/// A bugfix spec's sections: what the heading starts with, its number, its name.
pub const BUG_SECTIONS: [(&str, u64, &str); 3] = [
    ("current", 1, "Current behavior"),
    ("expected", 2, "Expected behavior"),
    ("unchanged", 3, "Unchanged behavior"),
];

fn re(s: &str) -> Regex {
    Regex::new(s).expect("a regex")
}

static NAME: LazyLock<Regex> = LazyLock::new(|| re(r"^[a-z0-9][a-z0-9-]{0,63}$"));
static IDS: LazyLock<Regex> = LazyLock::new(|| re(r"[0-9]+(?:\.[0-9]+)*"));
static REQ: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)^#{2,4}\s+Requirement\s+([0-9]+)\s*[:.\-–—]?\s*(.*)$"));
static ITEM: LazyLock<Regex> = LazyLock::new(|| re(r"^(\s*)([0-9]+)[.)]\s+(.*)$"));
static STORY: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)^\s*\**\s*User Story\s*:?\s*\**\s*:?\s*(.*)$"));
static HEAD: LazyLock<Regex> = LazyLock::new(|| re(r"^(#{1,6})\s+(.*?)\s*#*\s*$"));
static TASK: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\s*[-*]\s+\[([ xX~-])\](\*)?\s+([0-9]+(?:\.[0-9]+)*)\.?\s+(.*)$"));
static DETAIL: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)^\s*(?:[-*]\s+)?_?(Requirements|After|Tests)\s*:\s*(.*?)_?\s*$"));
static BULLET: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*[-*]\s+"));
static PROP: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)Property\s+([0-9]+)\s*[:.\-–—]\s*\**\s*(.*?)\**\s*$"));
static VALIDATES: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)Validates\s*:\s*(?:Requirements?\s*)?([0-9.,\s]+)"));

#[derive(Debug, Clone, PartialEq)]
pub struct Criterion {
    pub id: String,
    pub text: String,
    pub line: usize,
}

/// A requirement, or a bugfix spec's section.
#[derive(Debug, Clone, PartialEq)]
pub struct Requirement {
    /// as written
    pub num: u64,
    pub title: String,
    pub line: usize,
    pub story: String,
    pub criteria: Vec<Criterion>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Task {
    pub id: String,
    pub text: String,
    pub line: usize,
    pub checked: bool,
    pub optional: bool,
    pub requirements: Vec<String>,
    pub after: Vec<String>,
    pub tests: Vec<String>,
    pub details: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    pub num: u64,
    pub line: usize,
    pub validates: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Feature,
    Bugfix,
    Quick,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Feature => "feature",
            Kind::Bugfix => "bugfix",
            Kind::Quick => "quick",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Spec {
    pub name: String,
    pub dir: PathBuf,
    /// read from .kiro/specs, so never written
    pub kiro: bool,
    pub texts: BTreeMap<&'static str, String>,
    pub requirements: Vec<Requirement>,
    pub tasks: Vec<Task>,
    pub properties: Vec<Property>,
    /// design.md's
    pub headings: Vec<String>,
}

/// `id` is `parent` or one of its sub-tasks.
pub fn under(id: &str, parent: &str) -> bool {
    id.strip_prefix(parent)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

impl Spec {
    pub fn kind(&self) -> Kind {
        if self.texts.contains_key("bugfix.md") {
            Kind::Bugfix
        } else if self.texts.contains_key("requirements.md") {
            Kind::Feature
        } else {
            Kind::Quick
        }
    }

    pub fn criterion(&self, id: &str) -> Option<&Criterion> {
        let mut all = self.requirements.iter().flat_map(|r| &r.criteria);
        all.find(|c| c.id == id)
    }

    pub fn task(&self, id: &str) -> Result<&Task, String> {
        let t = self.tasks.iter().find(|t| t.id == id);
        t.ok_or_else(|| format!("{} has no task {id}", self.name))
    }

    /// Tasks that are run: a task with sub-tasks (1 with 1.1, 1.2) is done when they are.
    pub fn leaves(&self) -> Vec<&Task> {
        let parents: BTreeSet<&str> = self
            .tasks
            .iter()
            .flat_map(|t| t.id.match_indices('.').map(|(i, _)| &t.id[..i]))
            .collect();
        let leaf = |t: &&Task| !parents.contains(t.id.as_str());
        self.tasks.iter().filter(leaf).collect()
    }
}

fn number(s: &str) -> u64 {
    s.parse().unwrap_or(u64::MAX)
}

fn ids(text: &str) -> impl Iterator<Item = String> + '_ {
    IDS.find_iter(text).map(|m| m.as_str().to_string())
}

fn indented(line: &str) -> bool {
    line.starts_with([' ', '\t'])
}

/// The numbered list items of `lines[from..to]`, their continuation lines joined, as criteria of
/// `section`.
fn criteria(lines: &[&str], from: usize, to: usize, section: u64) -> Vec<Criterion> {
    let mut out: Vec<Criterion> = Vec::new();
    for (i, line) in lines.iter().enumerate().take(to).skip(from) {
        let item = ITEM.captures(line).filter(|m| m[1].chars().count() <= 3);
        if let Some(m) = item {
            out.push(Criterion {
                id: format!("{section}.{}", number(&m[2])),
                text: m[3].trim().to_string(),
                line: i + 1,
            });
        } else if let (Some(last), true) = (out.last_mut(), indented(line)) {
            if !line.trim().is_empty() {
                last.text.push(' ');
                last.text.push_str(line.trim());
            }
        }
    }
    out
}

pub fn parse_requirements(text: &str) -> Vec<Requirement> {
    let lines: Vec<&str> = text.lines().collect();
    let heads: Vec<_> = (0..lines.len())
        .filter_map(|i| Some((i, REQ.captures(lines[i])?)))
        .collect();
    let ends = heads.iter().skip(1).map(|h| h.0).chain([lines.len()]);
    let each = heads.iter().zip(ends).map(|((i, m), end)| {
        let story = lines[i + 1..end].iter().find_map(|l| STORY.captures(l));
        let num = number(&m[1]);
        Requirement {
            num,
            title: m[2].trim().to_string(),
            line: i + 1,
            story: story.map_or(String::new(), |s| s[1].trim().to_string()),
            criteria: criteria(&lines, i + 1, end, num),
        }
    });
    each.collect()
}

/// The three sections as requirements 1 (current), 2 (expected) and 3 (unchanged).
pub fn parse_bugfix(text: &str) -> Vec<Requirement> {
    let lines: Vec<&str> = text.lines().collect();
    let heads: Vec<(usize, usize, String)> = (0..lines.len())
        .filter_map(|i| {
            let m = HEAD.captures(lines[i])?;
            Some((i, m[1].len(), m[2].to_lowercase()))
        })
        .collect();
    let section = |(key, num, title): (&str, u64, &str)| {
        let k = heads
            .iter()
            .position(|(_, level, head)| *level >= 2 && head.starts_with(key))?;
        let (i, level, _) = heads[k];
        let end = heads[k + 1..].iter().find(|h| h.1 <= level);
        let end = end.map_or(lines.len(), |h| h.0);
        Some(Requirement {
            num,
            title: title.into(),
            line: i + 1,
            story: String::new(),
            criteria: criteria(&lines, i + 1, end, num),
        })
    };
    BUG_SECTIONS.into_iter().filter_map(section).collect()
}

/// design.md's headings and correctness properties.
fn parse_design(text: &str) -> (Vec<String>, Vec<Property>) {
    let (mut heads, mut props) = (Vec::new(), Vec::<Property>::new());
    for (i, line) in text.lines().enumerate() {
        let head = HEAD.captures(line);
        if let Some(h) = &head {
            heads.push(h[2].trim().to_string());
        }
        if head.is_some() || line.trim_start().starts_with(['-', '*']) {
            if let Some(p) = PROP.captures(line) {
                props.push(Property {
                    num: number(&p[1]),
                    line: i + 1,
                    validates: Vec::new(),
                });
            }
        }
        if let (Some(v), Some(p)) = (VALIDATES.captures(line), props.last_mut()) {
            p.validates.extend(ids(&v[1]));
        }
    }
    (heads, props)
}

pub fn parse_tasks(text: &str) -> Vec<Task> {
    let mut tasks: Vec<Task> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if let Some(m) = TASK.captures(line) {
            tasks.push(Task {
                id: m[3].to_string(),
                text: m[4].trim().to_string(),
                line: i + 1,
                checked: m[1].eq_ignore_ascii_case("x"),
                optional: m.get(2).is_some(),
                ..Task::default()
            });
            continue;
        }
        let Some(t) = tasks.last_mut() else { continue };
        if line.trim().is_empty() || !indented(line) {
            continue;
        }
        let Some(d) = DETAIL.captures(line) else {
            t.details
                .push(BULLET.replace(line, "").trim_end().to_string());
            continue;
        };
        match d[1].to_lowercase().as_str() {
            "requirements" => t.requirements.extend(ids(&d[2])),
            "after" => t.after.extend(ids(&d[2])),
            _ => {
                let names = d[2].split(|c: char| c == ',' || c.is_whitespace());
                let names = names.map(|n| n.trim_matches('`')).filter(|n| !n.is_empty());
                t.tests.extend(names.map(String::from));
            }
        }
    }
    tasks
}

fn read(path: &Path) -> Result<String, String> {
    let shown = path.display();
    let meta = path
        .symlink_metadata()
        .map_err(|e| format!("{shown}: {e}"))?;
    if meta.is_symlink() {
        return Err(format!(
            "{shown}: a link; spec files must be files in the spec folder"
        ));
    }
    if meta.len() > MAX_FILE {
        return Err(format!("{shown}: over {} KB", MAX_FILE / 1024));
    }
    let raw = std::fs::read(path).map_err(|e| format!("{shown}: {e}"))?;
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

/// The folders specs are in: .brahma's, then .kiro's.
fn folders(root: &Path) -> [(PathBuf, bool); 2] {
    [(".brahma", false), (".kiro", true)].map(|(d, kiro)| (root.join(d).join("specs"), kiro))
}

/// `name`, when a spec can be called that.
pub fn check_name(name: &str) -> Result<(), String> {
    if NAME.is_match(name) {
        return Ok(());
    }
    let name = repr_str(name);
    Err(format!(
        "{name}: a spec name is lower-case letters, digits and dashes"
    ))
}

/// The folder of the spec called `name`, and whether it is .kiro's.
fn find(root: &Path, name: &str) -> Result<(PathBuf, bool), String> {
    check_name(name)?;
    let found = folders(root).into_iter().find_map(|(base, kiro)| {
        let d = base.join(name);
        let own = d.symlink_metadata().is_ok_and(|m| m.is_dir());
        (own && FILES.iter().any(|f| d.join(f).is_file())).then_some((d, kiro))
    });
    found.ok_or_else(|| format!("no spec named {name} in .brahma/specs or .kiro/specs"))
}

/// The name of every spec, in order.
pub fn names(root: &Path) -> Vec<String> {
    let mut out = BTreeSet::new();
    for (base, _) in folders(root) {
        for e in std::fs::read_dir(base).into_iter().flatten().flatten() {
            let name = e.file_name().into_string().unwrap_or_default();
            if find(root, &name).is_ok() {
                out.insert(name);
            }
        }
    }
    out.into_iter().collect()
}

pub fn load(root: &Path, name: &str) -> Result<Spec, String> {
    let (dir, kiro) = find(root, name)?;
    let mut texts = BTreeMap::new();
    for f in FILES {
        if dir.join(f).is_file() {
            texts.insert(f, read(&dir.join(f))?);
        }
    }
    let of = |f: &str| texts.get(f).map_or("", String::as_str);
    let requirements = if texts.contains_key("bugfix.md") {
        parse_bugfix(of("bugfix.md"))
    } else {
        parse_requirements(of("requirements.md"))
    };
    let (headings, properties) = parse_design(of("design.md"));
    Ok(Spec {
        name: name.into(),
        kiro,
        requirements,
        tasks: parse_tasks(of("tasks.md")),
        properties,
        headings,
        dir,
        texts,
    })
}

// -- task state --------------------------------------------------------------------------------------

/// What the runs did, by task id.
pub type State = Map<String, Value>;

fn state_path(home: &Path, root: &Path, spec: &Spec) -> PathBuf {
    if !spec.kiro {
        return spec.dir.join("tasks.state.json");
    }
    let root = real(root).unwrap_or_else(|_| root.to_path_buf());
    let key = hex::encode(Sha256::digest(root.to_string_lossy().as_bytes()));
    let dir = home.join("code").join("state").join(&key[..16]);
    dir.join(format!("{}.json", spec.name))
}

pub fn read_state(home: &Path, root: &Path, spec: &Spec) -> State {
    let doc = std::fs::read(state_path(home, root, spec)).ok();
    let doc: Option<Value> = doc.and_then(|d| serde_json::from_slice(&d).ok());
    let tasks = doc.and_then(|mut d| d.get_mut("tasks").map(Value::take));
    match tasks {
        Some(Value::Object(tasks)) => tasks,
        _ => State::new(),
    }
}

/// Keep what a run did with task `id`.
pub fn record(
    home: &Path,
    root: &Path,
    spec: &Spec,
    id: &str,
    mut info: Value,
) -> Result<(), String> {
    let mut tasks = read_state(home, root, spec);
    info["time"] = (crate::auth::now().round() as u64).into();
    tasks.insert(id.into(), info);
    let doc = json!({"version": 1, "tasks": tasks});
    let text = format!("{doc:#}\n");
    let path = state_path(home, root, spec);
    let kept = if spec.kiro {
        // outside the project: .kiro/ is never written
        crate::auth::write_private(&path, text.as_bytes())
    } else {
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, &path))
    };
    kept.map_err(|e| format!("{}: {e}", path.display()))
}

/// Leaf tasks that are done: committed by a run, or ticked by hand in tasks.md.
pub fn done(spec: &Spec, state: &State) -> BTreeSet<String> {
    let ran = |t: &Task| state.get(&t.id).is_some_and(|s| s["status"] == "done");
    let leaves = spec.leaves().into_iter();
    leaves
        .filter(|t| t.checked || ran(t))
        .map(|t| t.id.clone())
        .collect()
}

/// The leaf tasks that `task` waits for and that aren't in `finished`.
fn waits(leaves: &[&Task], finished: &BTreeSet<String>, task: &Task) -> BTreeSet<String> {
    let deps = leaves
        .iter()
        .filter(|l| task.after.iter().any(|a| under(&l.id, a)));
    deps.map(|l| l.id.clone())
        .filter(|id| !finished.contains(id))
        .collect()
}

/// The tasks `task` waits for that are not done yet.
pub fn waiting(spec: &Spec, state: &State, task: &Task) -> Vec<String> {
    let left = waits(&spec.leaves(), &done(spec, state), task);
    left.into_iter().collect()
}

/// Leaf tasks not done, optional ones left out, each after the tasks its `_After_` names, otherwise
/// in file order. A task whose wait can't end here (for an optional task) comes last; the run skips
/// it.
pub fn next_tasks<'a>(spec: &'a Spec, state: &State) -> Vec<&'a Task> {
    let leaves = spec.leaves();
    let mut placed = done(spec, state);
    let mut todo: Vec<&Task> = leaves
        .iter()
        .copied()
        .filter(|t| !placed.contains(&t.id) && !t.optional)
        .collect();
    let mut out = Vec::new();
    // none left can start: lint refuses cycles
    while let Some(i) = todo
        .iter()
        .position(|t| waits(&leaves, &placed, t).is_empty())
    {
        let t = todo.remove(i);
        placed.insert(t.id.clone());
        out.push(t);
    }
    out.extend(todo);
    out
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    const REQS: &str = "# Requirements: demo\n\n## Requirements\n\n### Requirement 1: Save\n\n\
        **User Story:** As an owner, I want saves, so that work is kept.\n\n\
        #### Acceptance Criteria\n\n1. WHEN the owner saves THE SYSTEM SHALL write the file\n\
        2. IF the disk is full THEN THE SYSTEM SHALL say so\n   and keep the old file\n\n\
        ### Requirement 2: Load\n\n**User Story:** As an owner, I want loads.\n\n\
        #### Acceptance Criteria\n\n1. THE SYSTEM SHALL read the file\n";
    const DESIGN: &str = "# Design\n\n## Architecture\n## Components\n\
        ### Property 1: round trip\nValidates: 1.1, 2.1\n";
    const TASKS: &str = "# Tasks\n\n- [ ] 1. Storage\n  - [x] 1.1 Write `src/save.py`\n    \
        - _Requirements: 1.1_\n  - [ ] 1.2 Handle a full disk\n    - _Requirements: 1.2_\n    \
        - _After: 1.1_\n    - _Tests: `tests/test_save.py`, tests/b.py_\n\
        - [ ]* 2.1 Optional polish\n  - Keep it small.\n";

    fn ids(tasks: &[&Task]) -> Vec<String> {
        tasks.iter().map(|t| t.id.clone()).collect()
    }

    #[test]
    fn a_feature_spec_and_its_state() {
        let dir = tempfile::tempdir().unwrap();
        let (root, home) = (dir.path().join("repo"), dir.path().join("home"));
        for (f, t) in [
            ("requirements.md", REQS),
            ("design.md", DESIGN),
            ("tasks.md", TASKS),
        ] {
            write(&root, &format!(".brahma/specs/demo/{f}"), t);
        }
        let s = load(&root, "demo").unwrap();
        assert_eq!((s.kind(), s.kiro), (Kind::Feature, false));
        let all = s.requirements.iter().flat_map(|r| &r.criteria);
        assert!(all.map(|c| c.id.as_str()).eq(["1.1", "1.2", "2.1"]));
        let c = s.criterion("1.2").unwrap();
        assert!(c.text.ends_with("say so and keep the old file"));
        assert!(s.requirements[0].story.starts_with("As an owner"));
        assert_eq!(s.properties[0].validates, ["1.1", "2.1"]);
        assert_eq!(s.headings[1], "Architecture");
        let t = s.task("1.2").unwrap();
        assert_eq!(
            (&t.requirements[..], &t.after[..]),
            (&["1.2".into()][..], &["1.1".into()][..])
        );
        assert_eq!(t.tests, ["tests/test_save.py", "tests/b.py"]);
        assert_eq!(ids(&s.leaves()), ["1.1", "1.2", "2.1"]);
        let polish = s.task("2.1").unwrap();
        assert!(polish.optional && polish.details == ["Keep it small."]);
        assert!(s.task("9").unwrap_err().contains("no task 9"));

        let st = read_state(&home, &root, &s);
        assert!(done(&s, &st).iter().eq(["1.1"]), "ticked by hand");
        assert_eq!(ids(&next_tasks(&s, &st)), ["1.2"]);
        assert!(waiting(&s, &st, t).is_empty());
        let info = json!({"status": "done", "commit": "abc"});
        record(&home, &root, &s, "1.2", info).unwrap();
        let kept = std::fs::read_to_string(s.dir.join("tasks.state.json")).unwrap();
        let kept: Value = serde_json::from_str(&kept).unwrap();
        assert_eq!(kept["tasks"]["1.2"]["commit"], "abc");
        assert!(kept["tasks"]["1.2"]["time"].as_u64() > Some(1_700_000_000));
        assert!(next_tasks(&s, &read_state(&home, &root, &s)).is_empty());
        assert!(!home.exists());
        assert!(load(&root, "../demo").unwrap_err().contains("lower-case"));
        assert!(load(&root, "gone").unwrap_err().contains("no spec named"));
        assert_eq!(names(&root), ["demo"]);
    }

    #[test]
    fn a_task_comes_after_the_ones_it_waits_for() {
        let dir = tempfile::tempdir().unwrap();
        let tasks = "- [ ] 1.1 A\n  - _After: 1.3_\n- [ ] 1.2 B\n  - _After: 2_\n- [ ] 1.3 C\n- [ ]* 2.1 D\n";
        write(dir.path(), ".brahma/specs/o/tasks.md", tasks);
        let s = load(dir.path(), "o").unwrap();
        // 1.2 waits for a task left out
        assert_eq!(ids(&next_tasks(&s, &State::new())), ["1.3", "1.1", "1.2"]);
        let t = s.task("1.2").unwrap();
        assert_eq!(waiting(&s, &State::new(), t), ["2.1"]);
    }

    #[test]
    fn a_kiro_spec_is_read_and_its_state_kept_outside() {
        let dir = tempfile::tempdir().unwrap();
        let (root, home) = (dir.path().join("repo"), dir.path().join("home"));
        write(&root, ".kiro/specs/k/tasks.md", "- [ ] 1 Do it\n");
        let s = load(&root, "k").unwrap();
        assert_eq!((s.kind(), s.kiro), (Kind::Quick, true));
        record(&home, &root, &s, "1", json!({"status": "done"})).unwrap();
        assert_eq!(std::fs::read_dir(&s.dir).unwrap().count(), 1);
        assert!(state_path(&home, &root, &s).starts_with(&home));
        assert!(done(&s, &read_state(&home, &root, &s)).iter().eq(["1"]));
        // .brahma's wins
        write(&root, ".brahma/specs/k/tasks.md", "- [ ] 1 Mine\n");
        assert!(!load(&root, "k").unwrap().kiro && names(&root) == ["k"]);
    }

    #[test]
    fn bugfix_sections() {
        let reqs = parse_bugfix(
            "# B\n\n## Current behaviour\n\n1. It crashes\n\n## Expected behavior\n\n\
             1. WHEN x THE SYSTEM SHALL y\n2. THE SYSTEM SHALL z\n\n## Unchanged behavior\n\n\
             1. THE SYSTEM SHALL CONTINUE TO w\n",
        );
        let ids = |r: &Requirement| r.criteria.iter().map(|c| c.id.clone()).collect::<Vec<_>>();
        let got: Vec<_> = reqs.iter().map(ids).collect();
        assert_eq!(got, [vec!["1.1"], vec!["2.1", "2.2"], vec!["3.1"]]);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_not_a_spec_file() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "secret", "x");
        write(dir.path(), ".brahma/specs/s/tasks.md", "- [ ] 1 A\n");
        let link = dir.path().join(".brahma/specs/s/design.md");
        std::os::unix::fs::symlink(dir.path().join("secret"), link).unwrap();
        assert!(load(dir.path(), "s").unwrap_err().contains("a link"));
    }
}
