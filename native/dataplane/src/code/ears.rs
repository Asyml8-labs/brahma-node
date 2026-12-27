// SPDX-License-Identifier: AGPL-3.0-only
//! The spec linter: EARS acceptance criteria, numbering, vague words, and criteria no task or
//! property covers. Deterministic: no model is called (docs/code.md).
//!
//! EARS forms (keywords in any case; a comma or THEN may sit before THE):
//!   ubiquitous  THE SYSTEM SHALL <response>
//!   event       WHEN <trigger> THE SYSTEM SHALL <response>
//!   unwanted    IF <condition> THEN THE SYSTEM SHALL <response>
//!   state       WHILE <state> THE SYSTEM SHALL <response>
//!   optional    WHERE <feature> THE SYSTEM SHALL <response>
//! and combinations in the order WHERE, WHILE, then WHEN or IF. "THE SYSTEM" may be any name of up
//! to four words ("THE node", "THE review command").

use super::spec::{under, Kind, Requirement, Spec, Task, BUG_SECTIONS};
use crate::chatapi::pyjson::repr_str;
use regex::Regex;
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// Words that make a criterion untestable as written: replace them with a number or an observable
/// result.
const VAGUE: [&str; 56] = [
    "fast",
    "faster",
    "quick",
    "quickly",
    "slow",
    "slowly",
    "user-friendly",
    "user friendly",
    "easy",
    "easily",
    "simple",
    "simply",
    "intuitive",
    "intuitively",
    "efficient",
    "efficiently",
    "robust",
    "flexible",
    "seamless",
    "seamlessly",
    "appropriate",
    "appropriately",
    "adequate",
    "adequately",
    "sufficient",
    "sufficiently",
    "reasonable",
    "reasonably",
    "properly",
    "as needed",
    "as necessary",
    "if possible",
    "where possible",
    "when possible",
    "as appropriate",
    "etc",
    "and so on",
    "and/or",
    "tbd",
    "todo",
    "various",
    "several",
    "normally",
    "usually",
    "generally",
    "typically",
    "approximately",
    "roughly",
    "nice",
    "optimal",
    "optimally",
    "state-of-the-art",
    "lightweight",
    "scalable",
    "graceful",
    "gracefully",
];
const VAGUE_MORE: [&str; 4] = ["smoothly", "user-centric", "best-effort", "best effort"];
/// Never part of a system's name.
const STOP: [&str; 9] = [
    "the", "when", "while", "if", "then", "where", "and", "or", "shall",
];

fn re(s: &str) -> Regex {
    Regex::new(s).expect("a regex")
}

static VAGUE_WORDS: LazyLock<Regex> = LazyLock::new(|| {
    let mut words: Vec<&str> = VAGUE.into_iter().chain(VAGUE_MORE).collect();
    words.sort_by_key(|w| std::cmp::Reverse(w.len()));
    let words: Vec<String> = words.into_iter().map(regex::escape).collect();
    re(&format!(r"(?i){}|\.\.\.|…", words.join("|")))
});
static SHALL: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bshall\b"));
static WEAK: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)\b(should|must|will|may|might|could|can|would)\b"));
static THEN_THE: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bthen\s+the\b"));
/// Where a later clause starts: at an upper-case keyword, or at a lower-case one after a comma.
static CLAUSE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?:,\s*|\s)(WHERE|WHILE|WHEN|IF)\s|,\s*(where|while|when|if)\s"));
/// The templates' blanks: several words in angle brackets, or one of the one-word blanks (not <div>
/// or <tool_call>).
static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"(?i)<(?:[a-z][^<>\n]{0,40}\s[^<>\n]{0,40}|trigger|response|role|capability|benefit|name|condition|state|feature|task|title)>",
    )
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Error,
    Warn,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub level: Level,
    pub code: &'static str,
    pub message: String,
    /// in the spec's folder
    pub file: &'static str,
    /// 0: the whole file
    pub line: usize,
    /// of the criterion or task
    pub id: String,
}

impl Finding {
    fn at(mut self, file: &'static str, line: usize, id: &str) -> Finding {
        (self.file, self.line, self.id) = (file, line, id.into());
        self
    }

    /// The line `brahma code lint` prints; `dir` is the spec's folder.
    pub fn line(&self, dir: &str) -> String {
        let level = match self.level {
            Level::Error => "error",
            Level::Warn => "warn",
        };
        let id = match self.id.as_str() {
            "" => String::new(),
            id => format!("{id}: "),
        };
        let (file, line, code) = (self.file, self.line, self.code);
        format!("{dir}/{file}:{line}: {level}: {code}: {id}{}", self.message)
    }
}

fn finding(level: Level, code: &'static str, message: impl Into<String>) -> Finding {
    Finding {
        level,
        code,
        message: message.into(),
        file: "",
        line: 0,
        id: String::new(),
    }
}

fn error(code: &'static str, message: impl Into<String>) -> Finding {
    finding(Level::Error, code, message)
}

fn warn(code: &'static str, message: impl Into<String>) -> Finding {
    finding(Level::Warn, code, message)
}

fn vague(t: &str) -> Vec<Finding> {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-'));
    let (mut found, mut at) = (BTreeSet::new(), 0);
    while let Some(m) = VAGUE_WORDS.find_at(t, at) {
        let dots = m.as_str().starts_with(['.', '…']);
        let part = word(t[..m.start()].chars().next_back()) || word(t[m.end()..].chars().next());
        if dots || !part {
            found.insert(m.as_str().to_lowercase());
            at = m.end();
        } else {
            at = m.start() + t[m.start()..].chars().next().map_or(1, char::len_utf8);
        }
    }
    let say = |w: &String| {
        let w = repr_str(w);
        warn(
            "vague",
            format!("{w} can't be tested: say what is measured or seen"),
        )
    };
    found.iter().map(say).collect()
}

/// The text before `THE <system>`, when `head` (all before SHALL, single spaces) ends in one.
fn before_system(head: &str) -> Option<String> {
    let words: Vec<&str> = head.split(' ').collect();
    let the = words.iter().rposition(|w| w.eq_ignore_ascii_case("the"))?;
    let name = &words[the + 1..];
    let ok = |w: &&str| {
        let part = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-');
        let start = w.split('-').next().unwrap_or("");
        w.chars().all(part) && !STOP.iter().any(|s| start.eq_ignore_ascii_case(s))
    };
    if !(1..=4).contains(&name.len()) || !name.iter().all(ok) {
        return None;
    }
    let mut pre = &words[..the];
    if let Some((last, rest)) = pre.split_last() {
        if last.eq_ignore_ascii_case("then") {
            pre = rest;
        }
    }
    Some(pre.join(" "))
}

fn bare(s: &str) -> &str {
    s.trim().trim_end_matches(',').trim()
}

/// The WHERE, WHILE, WHEN and IF clauses of the text before THE ... SHALL: (keyword, its text).
/// None when it starts with none of them.
fn clauses(pre: &str) -> Option<Vec<(String, &str)>> {
    let pre = bare(pre);
    if pre.is_empty() {
        return Some(Vec::new());
    }
    let first = pre.split(' ').next().unwrap_or("").to_lowercase();
    if !["where", "while", "when", "if"].contains(&first.trim_end_matches(',')) {
        return None;
    }
    let (mut marks, mut at) = (vec![0], 0);
    while let Some(m) = CLAUSE.captures_at(pre, at) {
        let Some(word) = m.get(1).or(m.get(2)) else {
            break;
        };
        marks.push(word.start());
        at = word.end();
    }
    let ends = marks.iter().skip(1).copied().chain([pre.len()]);
    let each = marks.iter().zip(ends).map(|(&a, b)| {
        let part = bare(&pre[a..b]);
        let (word, body) = part.split_once(' ').unwrap_or((part, ""));
        (word.to_lowercase(), bare(body))
    });
    Some(each.collect())
}

/// Findings for one acceptance criterion (its text only: no file, line or id).
pub fn check_criterion(text: &str) -> Vec<Finding> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let t = words.join(" ");
    let t = t.trim_end_matches(['.', ';']).trim();
    if t.is_empty() {
        return vec![error("empty", "the criterion is empty")];
    }
    let mut out = shape(t);
    out.extend(vague(t));
    out
}

fn shape(t: &str) -> Vec<Finding> {
    let mut out = Vec::new();
    if let Some(m) = PLACEHOLDER.find(t) {
        out.push(error("placeholder", format!("fill in {}", m.as_str())));
    }
    let Some(shall) = SHALL.find(t) else {
        out.push(match WEAK.find(t) {
            Some(w) => error(
                "weak-modal",
                format!("use SHALL, not {}", repr_str(w.as_str())),
            ),
            None => error(
                "no-shall",
                "an EARS criterion says THE SYSTEM SHALL <response>",
            ),
        });
        return out;
    };
    if SHALL.find_iter(t).count() > 1 {
        out.push(error(
            "compound",
            "one SHALL per criterion: split it into two criteria",
        ));
    }
    let (head, response) = (t[..shall.start()].trim(), t[shall.end()..].trim());
    if ["", "not", "be"].contains(&response.to_lowercase().as_str()) {
        out.push(error("no-response", "say what the system does after SHALL"));
    }
    let Some(pre) = before_system(head) else {
        out.push(error(
            "no-system",
            "name the system before SHALL: THE SYSTEM SHALL ...",
        ));
        return out;
    };
    let Some(clauses) = clauses(&pre) else {
        out.push(error(
            "not-ears",
            "start with WHEN, IF, WHILE or WHERE, or with THE SYSTEM SHALL",
        ));
        return out;
    };
    for (word, body) in &clauses {
        if body.is_empty() {
            out.push(error(
                "empty-clause",
                format!("{} needs a condition", word.to_uppercase()),
            ));
        }
    }
    let place = |(word, _): &(String, &str)| match word.as_str() {
        "where" => 0,
        "while" => 1,
        _ => 2,
    };
    // WHEN and IF share a place, so both together are out of order too
    let places: Vec<i32> = clauses.iter().map(place).collect();
    if places.windows(2).any(|w| w[0] >= w[1]) {
        out.push(error(
            "clause-order",
            "use each of WHERE, WHILE, then WHEN or IF at most once, in that order",
        ));
    }
    if clauses.iter().any(|(w, _)| w == "if") && !THEN_THE.is_match(head) {
        out.push(error(
            "if-then",
            "IF <condition> needs THEN before THE SYSTEM SHALL",
        ));
    }
    out
}

fn numbering(spec: &Spec, file: &'static str) -> Vec<Finding> {
    let mut out = Vec::new();
    let feature = spec.kind() == Kind::Feature;
    for (r, want) in spec.requirements.iter().zip(1u64..) {
        let num = r.num;
        if feature && num != want {
            let say = format!("requirement {num} should be {want}");
            out.push(error("numbering", say).at(file, r.line, ""));
        }
        if r.criteria.is_empty() {
            let title = match r.title.as_str() {
                "" => format!("requirement {num}"),
                t => t.into(),
            };
            let say = format!("{title} has no numbered criteria");
            out.push(error("no-criteria", say).at(file, r.line, ""));
        }
        for (c, k) in r.criteria.iter().zip(1..) {
            if c.id != format!("{num}.{k}") {
                let say = format!("criterion {} should be {num}.{k}", c.id);
                out.push(error("numbering", say).at(file, c.line, &c.id));
            }
        }
        if feature && r.story.is_empty() {
            let say = "add a **User Story:** line (As a ..., I want ..., so that ...)";
            out.push(warn("no-story", say).at(file, r.line, ""));
        }
    }
    out
}

fn tasks(spec: &Spec) -> Vec<Finding> {
    const FILE: &str = "tasks.md";
    let mut out = Vec::new();
    let quick = spec.kind() == Kind::Quick;
    let leaves = spec.leaves();
    let leaf_ids: BTreeSet<&str> = leaves.iter().map(|t| t.id.as_str()).collect();
    let count = |id: &str| spec.tasks.iter().filter(|t| t.id == id).count();
    for t in &spec.tasks {
        let mut add = |f: Finding| out.push(f.at(FILE, t.line, &t.id));
        if count(&t.id) > 1 {
            add(error("task-dup", format!("task {} appears twice", t.id)));
        }
        for dep in t.after.iter().filter(|d| count(d) == 0) {
            add(error("unknown-ref", format!("after {dep}: no such task")));
        }
        for r in t.requirements.iter().filter(|_| !quick) {
            if spec.criterion(r).is_none() {
                let say = format!("requirement {r}: no such criterion");
                add(error("unknown-ref", say));
            }
        }
        if !quick && leaf_ids.contains(t.id.as_str()) && t.requirements.is_empty() {
            let say = "name the criteria it meets: _Requirements: 1.2_";
            add(warn("task-no-req", say));
        }
        let tests = t.tests.join(" ");
        let mut texts = [&t.text, &tests].into_iter().chain(&t.details);
        if t.text.is_empty() || texts.any(|x| PLACEHOLDER.is_match(x)) {
            add(error("placeholder", "describe the task"));
        }
    }
    if let Some(t) = in_a_cycle(&leaves) {
        let say = format!("task {} waits for itself through _After_", t.id);
        out.push(error("task-cycle", say).at(FILE, 0, &t.id));
    }
    out
}

/// The first leaf task whose waits never end (a parent stands for its sub-tasks).
fn in_a_cycle<'a>(leaves: &[&'a Task]) -> Option<&'a Task> {
    let mut left = leaves.to_vec();
    loop {
        let ids: Vec<&str> = left.iter().map(|t| t.id.as_str()).collect();
        let waits = |t: &&Task| {
            let mut deps = t.after.iter();
            deps.any(|d| ids.iter().any(|id| under(id, d)))
        };
        let next: Vec<&Task> = left.iter().copied().filter(waits).collect();
        if next.len() == left.len() {
            return left.first().copied();
        }
        left = next;
    }
}

fn design(spec: &Spec) -> Vec<Finding> {
    const FILE: &str = "design.md";
    let mut out = Vec::new();
    for want in [
        "Architecture",
        "Components",
        "Error Handling",
        "Testing Strategy",
    ] {
        let low = want.to_lowercase();
        let mut heads = spec.headings.iter();
        if !heads.any(|h| h.to_lowercase().contains(&low)) {
            out.push(warn("design-section", format!("no {want} section")).at(FILE, 0, ""));
        }
    }
    let any = spec.requirements.iter().any(|r| !r.criteria.is_empty());
    for p in &spec.properties {
        let num = p.num;
        if p.validates.is_empty() {
            let say = format!("property {num} names no criteria: add Validates: 1.2");
            out.push(error("property-validates", say).at(FILE, p.line, ""));
        }
        for c in p.validates.iter().filter(|_| any) {
            if spec.criterion(c).is_none() {
                let say = format!("property {num} validates {c}: no such criterion");
                out.push(error("unknown-ref", say).at(FILE, p.line, ""));
            }
        }
    }
    out
}

/// Every finding for `spec`, in file order.
pub fn lint(spec: &Spec) -> Vec<Finding> {
    let mut out = Vec::new();
    let kind = spec.kind();
    let bugfix = kind == Kind::Bugfix;
    let file = if bugfix {
        "bugfix.md"
    } else {
        "requirements.md"
    };
    // a bug's current behavior says what happens now, not what shall happen
    let shall = |r: &&Requirement| !(bugfix && r.num == 1);
    let asked = || spec.requirements.iter().filter(shall);
    if kind != Kind::Quick {
        if kind == Kind::Feature && spec.requirements.is_empty() {
            out.push(error("no-criteria", "no requirements found").at(file, 0, ""));
        }
        if bugfix {
            for (_, num, title) in BUG_SECTIONS {
                if !spec.requirements.iter().any(|r| r.num == num) {
                    let say = format!("no {title} section");
                    out.push(error("no-criteria", say).at(file, 0, ""));
                }
            }
        }
        out.extend(numbering(spec, file));
        for c in asked().flat_map(|r| &r.criteria) {
            let found = check_criterion(&c.text).into_iter();
            out.extend(found.map(|f| f.at(file, c.line, &c.id)));
        }
    }
    if spec.texts.contains_key("design.md") {
        out.extend(design(spec));
    }
    if spec.texts.contains_key("tasks.md") {
        out.extend(tasks(spec));
        let by_task = spec.tasks.iter().flat_map(|t| &t.requirements);
        let by_property = spec.properties.iter().flat_map(|p| &p.validates);
        let covered: BTreeSet<&String> = by_task.chain(by_property).collect();
        for c in asked().flat_map(|r| &r.criteria) {
            if !covered.contains(&c.id) {
                let say = "no task or design property covers it";
                out.push(warn("untested", say).at(file, c.line, &c.id));
            }
        }
    } else if kind == Kind::Quick {
        out.push(error("no-tasks", "a quick spec needs tasks.md").at("tasks.md", 0, ""));
    }
    out
}

pub fn errors(findings: &[Finding]) -> Vec<&Finding> {
    let all = findings.iter();
    all.filter(|f| f.level == Level::Error).collect()
}

#[cfg(test)]
mod tests {
    use super::super::spec::{load, tests::write};
    use super::super::steering;
    use super::*;
    use std::path::Path;

    const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

    #[test]
    fn every_case_of_the_fixture() {
        let path = Path::new(REPO).join("tests/fixtures/code/ears_criteria.json");
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let cases = doc["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 40);
        let mut bad = 0;
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: BTreeSet<&str> = c["flags"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|f| f.as_str())
                .collect();
            let got: BTreeSet<&str> = check_criterion(text).iter().map(|f| f.code).collect();
            assert_eq!(got, want, "{text}");
            bad += usize::from(!want.is_empty());
        }
        assert_eq!(bad, 20);
    }

    #[test]
    fn clauses_and_words() {
        let codes = |t: &str| -> Vec<&str> { check_criterion(t).iter().map(|f| f.code).collect() };
        for ok in [
            "THE breakfast SYSTEM SHALL answer",
            "WHILE a, when b, THE node SHALL answer",
            "WHEN the disk is full THE SYSTEM SHALL say so",
            "THE SYSTEM SHALL keep fast-path calls",
        ] {
            assert!(codes(ok).is_empty(), "{ok}: {:?}", codes(ok));
        }
        assert_eq!(codes("THE node's SYSTEM SHALL answer"), ["no-system"]);
        assert_eq!(
            codes("WHEN a, IF b THEN THE SYSTEM SHALL c"),
            ["clause-order"]
        );
        assert_eq!(
            codes("WHEN a, WHILE b, THE SYSTEM SHALL c"),
            ["clause-order"]
        );
        assert_eq!(
            codes("THE SYSTEM SHALL be nice, etc... "),
            ["vague", "vague"]
        );
        assert_eq!(codes(" . "), ["empty"]);
    }

    #[test]
    fn numbering_references_cycles_and_coverage() {
        let dir = tempfile::tempdir().unwrap();
        for (f, text) in [
            (
                "requirements.md",
                "### Requirement 1: A\n\n1. THE SYSTEM SHALL a\n3. THE SYSTEM SHALL c\n\n\
                 ### Requirement 3: B\n\n**User Story:** x\n\n1. THE SYSTEM SHALL be fast\n",
            ),
            (
                "design.md",
                "## Architecture\n\n### Property 1: p\nValidates: 9.9\n### Property 2: q\n",
            ),
            (
                "tasks.md",
                "- [ ] 1.1 A\n  - _Requirements: 1.1, 7.1_\n  - _After: 1.2_\n- [ ] 1.2 B\n  \
                 - _After: 1.1_\n- [ ] 1.2 Dup\n- [ ] 1.3 C\n  - _After: 4_\n",
            ),
        ] {
            write(dir.path(), &format!(".brahma/specs/bad/{f}"), text);
        }
        let found = lint(&load(dir.path(), "bad").unwrap());
        let has = |code: &str, id: &str| found.iter().any(|f| f.code == code && f.id == id);
        for (code, id) in [
            ("numbering", "1.3"),
            ("numbering", ""),
            ("no-story", ""),
            ("vague", "3.1"),
            ("unknown-ref", "1.1"),
            ("unknown-ref", "1.3"),
            ("task-dup", "1.2"),
            ("task-cycle", "1.1"),
            ("task-no-req", "1.2"),
            ("property-validates", ""),
            ("design-section", ""),
            ("untested", "3.1"),
        ] {
            assert!(has(code, id), "{code} {id}");
        }
        assert!(!has("untested", "1.1"));
        let line = found[0].line(".brahma/specs/bad");
        assert_eq!(
            line,
            ".brahma/specs/bad/requirements.md:4: error: numbering: 1.3: criterion 1.3 should be 1.2"
        );
    }

    #[test]
    fn brahmas_own_spec_is_clean() {
        let root = Path::new(REPO);
        let s = load(root, "band-test-errors").unwrap();
        assert_eq!((s.kind(), lint(&s)), (Kind::Bugfix, Vec::new()));
        let items = steering::load(root).unwrap();
        assert!(steering::check_all(&items).is_empty());
        assert!(steering::command(&items, "test").is_some());
        let own = "native/dataplane/src/code/policy.rs".to_string();
        assert!(steering::protected(&items).contains(&own));
    }
}
