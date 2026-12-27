// SPDX-License-Identifier: AGPL-3.0-only
//! The band: what a task cost, after Ponytail's band (github.com/DietrichGebert/ponytail, MIT).
//!
//! Columns: cost, tokens, turns, agent time, reuse (existing functions the change calls vs new
//! ones it defines) and tests (the last test run's counts). On your own mesh a task costs $0; a
//! hosted-API equivalent is shown only when `band.hosted_usd_per_mtok` is set in plugins.json.
//!
//! The chat page draws the same columns from its own stream events (pages/chat.html).

use regex::Regex;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::LazyLock;

/// Tests, vendored and generated code are not "reuse" (Ponytail's own skip rules).
static SKIP_DIR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(^|/)(node_modules|\.git|dist|build|out|vendor|venv|\.venv|__pycache__|coverage|\.next|target|migrations|fixtures|tests?|__tests__|spec|generated)(/|$)",
    )
    .expect("a regex")
});
static SKIP_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(^|/)(test_[^/]*|[^/]*(_test|\.test|\.spec|\.gen|\.min|\.d|_pb2|_pb2_grpc)\.[a-z]+)$",
    )
    .expect("a regex")
});
/// (file name, what defines a function or class in it).
// shortcut: regex, not a parser; nested and dynamic definitions are missed. Use tree-sitter if it
// matters.
static DEFS: LazyLock<Vec<(Regex, Vec<Regex>)>> = LazyLock::new(|| {
    let re = |s: &str| Regex::new(s).expect("a regex");
    vec![
        (
            re(r"\.py$"),
            vec![
                re(r"(?m)^(?:async\s+)?def\s+([A-Za-z]\w*)"),
                re(r"(?m)^class\s+([A-Za-z]\w*)"),
            ],
        ),
        (
            re(r"\.[cm]?[jt]sx?$"),
            vec![
                re(
                    r"(?m)^export\s+(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][\w$]*)",
                ),
                re(r"(?m)^(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)"),
            ],
        ),
        (
            re(r"\.go$"),
            vec![re(r"(?m)^func\s+(?:\([^)]*\)\s*)?([A-Za-z]\w*)")],
        ),
        (
            re(r"\.rs$"),
            vec![re(r"(?m)^(?:pub\s+)?(?:async\s+)?fn\s+(\w+)")],
        ),
        (
            re(r"\.swift$"),
            vec![re(r"(?m)^\s*(?:public\s+|private\s+)?func\s+(\w+)")],
        ),
    ]
});
const GREP_DEFS: &str = "^[[:space:]]*(export|async|def|class|function|func|pub|fn)[[:space:]]";
/// Names too common to tell a call to this repository's function from any other.
const GENERIC: [&str; 32] = [
    "main",
    "init",
    "run",
    "get",
    "set",
    "test",
    "setup",
    "open",
    "close",
    "read",
    "write",
    "start",
    "stop",
    "load",
    "save",
    "update",
    "create",
    "delete",
    "handle",
    "render",
    "index",
    "new",
    "call",
    "apply",
    "print",
    "len",
    "str",
    "int",
    "dict",
    "list",
    "range",
    "isinstance",
];

pub fn is_source(path: &str) -> bool {
    DEFS.iter().any(|(ext, _)| ext.is_match(path))
        && !SKIP_DIR.is_match(path)
        && !SKIP_FILE.is_match(path)
}

pub fn defs_in(path: &str, text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let rules = DEFS.iter().find(|(ext, _)| ext.is_match(path));
    for m in rules
        .iter()
        .flat_map(|(_, r)| r)
        .flat_map(|r| r.captures_iter(text))
    {
        if !out.iter().any(|n| n == &m[1]) {
            out.push(m[1].to_string());
        }
    }
    out
}

/// Definitions (name -> "file:line") in the repository at `root` as of `rev`, the revision the
/// change is based on (not the working tree: what the change itself adds is new, not reuse).
pub fn known_defs(root: &Path, rev: &str) -> HashMap<String, String> {
    static ROW: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(.+?):(\d+):(.*)$").expect("a regex"));
    let mut known = HashMap::new();
    let Ok(r) = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["grep", "-n", "-E", GREP_DEFS, rev, "--"])
        .output()
    else {
        return known;
    };
    // one Latin-1 file must not stop the review
    for row in String::from_utf8_lossy(&r.stdout).lines() {
        let row = row
            .strip_prefix(rev)
            .and_then(|r| r.strip_prefix(':'))
            .unwrap_or(row);
        let Some(m) = ROW.captures(row).filter(|m| is_source(&m[1])) else {
            continue;
        };
        for name in defs_in(&m[1], m[3].trim_start()) {
            known
                .entry(name)
                .or_insert_with(|| format!("{}:{}", &m[1], &m[2]));
        }
    }
    known
}

/// The lines a unified diff adds, per file.
fn added_by_file(diff: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut open = false;
    for line in diff.lines() {
        if let Some(p) = line.strip_prefix("+++ ") {
            let p = p.trim();
            open = p != "/dev/null";
            if open {
                out.push((p.strip_prefix("b/").unwrap_or(p).into(), String::new()));
            }
        } else if let (true, Some(l)) = (open && !line.starts_with("+++"), line.strip_prefix('+')) {
            if let Some((_, text)) = out.last_mut() {
                text.push_str(l);
                text.push('\n');
            }
        }
    }
    out
}

/// (existing functions the added code calls, functions it newly defines), source files only.
pub fn reuse(diff: &str, known: &HashMap<String, String>) -> (usize, usize) {
    static CALL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"([A-Za-z_$][\w$]*)\s*\(").expect("a regex"));
    let (mut used, mut new) = (BTreeSet::new(), BTreeSet::new());
    for (path, text) in added_by_file(diff) {
        if !is_source(&path) {
            continue;
        }
        let own = defs_in(&path, &text);
        new.extend(own.iter().filter(|n| !known.contains_key(*n)).cloned());
        for m in CALL.captures_iter(&text) {
            let Some(n) = m.get(1) else { continue };
            let before = text[..n.start()].chars().next_back();
            // a method call, or the tail of a longer word
            if before.is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '$' | '.')) {
                continue;
            }
            let n = n.as_str();
            if known.contains_key(n)
                && !own.iter().any(|o| o == n)
                && !GENERIC.contains(&n.to_lowercase().as_str())
            {
                used.insert(n.to_string());
            }
        }
    }
    (used.len(), new.len())
}

/// (passed, failed) from pytest, jest/vitest, cargo, node --test or TAP output.
pub fn test_counts(output: &str) -> (Option<u64>, Option<u64>) {
    static RULES: LazyLock<[Regex; 4]> = LazyLock::new(|| {
        [
            r"(\d+) (?:passed|passing)\b",
            r"(?:ℹ |# )pass (\d+)",
            r"(\d+) (?:failed|failing)\b",
            r"(?:ℹ |# )fail (\d+)",
        ]
        .map(|s| Regex::new(s).expect("a regex"))
    });
    let num = |a: usize| {
        let m = RULES[a]
            .captures(output)
            .or_else(|| RULES[a + 1].captures(output))?;
        m[1].parse().ok()
    };
    (num(0), num(2))
}

#[derive(Debug, Clone, Default)]
pub struct Band {
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub agent_ms: u64,
    pub turns: u64,
    /// (existing functions called, new ones defined)
    pub reuse: Option<(usize, usize)>,
    pub passed: Option<u64>,
    pub failed: Option<u64>,
    /// the test command's exit status, when one ran
    pub tests_ok: Option<bool>,
}

/// One column: its key, label, value and the smaller text beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    pub key: &'static str,
    pub label: &'static str,
    pub value: String,
    pub sub: String,
}

impl Band {
    pub fn add_turn(&mut self, prompt_tokens: u64, new_tokens: u64, ms: u64) {
        self.prompt_tokens += prompt_tokens;
        self.output_tokens += new_tokens;
        self.agent_ms += ms;
        self.turns += 1;
    }

    pub fn tokens(&self) -> u64 {
        self.prompt_tokens + self.output_tokens
    }

    pub fn columns(&self, usd_per_mtok: Option<f64>) -> Vec<Column> {
        let col = |key, label, value: String, sub: String| Column {
            key,
            label,
            value,
            sub,
        };
        let hosted = usd_per_mtok.map(|p| self.tokens() as f64 * p / 1e6);
        let mut cols = vec![
            col(
                "cost",
                "Cost",
                "$0.00".into(),
                match hosted {
                    Some(h) => format!("≈ ${} on a hosted API", money(h)),
                    None => "on your own devices".into(),
                },
            ),
            col(
                "tokens",
                "Tokens",
                fmt_tokens(self.tokens()),
                format!("{} output", fmt_tokens(self.output_tokens)),
            ),
            col("turns", "Turns", self.turns.to_string(), String::new()),
            col("time", "Agent time", duration(self.agent_ms), String::new()),
        ];
        if let Some((used, new)) = self.reuse {
            let share = match used + new {
                0 => "–".into(),
                total => format!(
                    "{}%",
                    (100.0 * used as f64 / total as f64).round_ties_even()
                ),
            };
            cols.push(col(
                "reuse",
                "Reuse",
                share,
                format!("{used} used, {new} new"),
            ));
        }
        let counted = self.passed.is_some() || self.failed.is_some();
        if counted || self.tests_ok.is_some() {
            let (passed, failed) = (self.passed.unwrap_or(0), self.failed.unwrap_or(0));
            let ok = self.tests_ok.unwrap_or(failed == 0);
            cols.push(col(
                "tests",
                "Tests",
                if ok { "passed" } else { "failed" }.into(),
                if counted {
                    format!("{passed} passed, {failed} failed")
                } else {
                    String::new()
                },
            ));
        }
        cols
    }

    pub fn line(&self, usd_per_mtok: Option<f64>) -> String {
        self.columns(usd_per_mtok)
            .iter()
            .map(|c| match c.sub.as_str() {
                "" => format!("{} {}", c.label, c.value),
                sub => format!("{} {} ({sub})", c.label, c.value),
            })
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

/// Dollars and cents, thousands separated.
fn money(x: f64) -> String {
    let s = format!("{x:.2}");
    let (whole, cents) = s.split_once('.').unwrap_or((&s, "00"));
    let mut out = String::new();
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    format!("{out}.{cents}")
}

fn fmt_tokens(n: u64) -> String {
    match n {
        1_000_000.. => format!("{:.1}M", n as f64 / 1e6),
        1_000.. => format!("{:.1}k", n as f64 / 1e3),
        _ => n.to_string(),
    }
}

fn duration(ms: u64) -> String {
    let s = (ms as f64 / 1000.0).round_ties_even() as u64;
    match s {
        3600.. => format!("{}h {}m", s / 3600, s / 60 % 60),
        60.. => format!("{}m {}s", s / 60, s % 60),
        _ => format!("{s}s"),
    }
}
