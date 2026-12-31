// SPDX-License-Identifier: AGPL-3.0-only
//! Draws the app (app.rs) on a screen (screen.rs): the header, the conversation, the panel beside
//! it, the box to type in and the footer.
//!
//! What a model or a repository says goes through `terminal::plain`: it can't move the cursor, and
//! so can't draw a question or an answer of its own.

use super::super::agent::Event;
use super::super::policy::Mode;
use super::app::{visible, App, Item, Phase, COMMANDS, OFFERS};
use super::egg;
use super::power::{Power, Use};
use super::screen::{
    fit, width, Line, Screen, Style, BLUE, BOLD, DIM, GOLD, GREEN, PICKED, PLAIN, RED, TITLE,
};
use super::work::{Info, SpecInfo};
use crate::plugins::band::test_counts;
use crate::terminal::plain;
use serde_json::{Map, Value};
use std::path::Path;
use std::time::Instant;

/// The panel's columns, and the least a screen needs for it.
const PANEL: usize = 37;
const WIDE: usize = 100;
/// The least that can be drawn.
pub const LEAST: (usize, usize) = (40, 12);
/// The least a screen needs for the power board, and for the line that stands in for it.
const BOARD: (usize, usize) = (100, 30);
const BOARD_LINE: (usize, usize) = (60, 20);
/// Lines of one change, and of a failed command's output, in the conversation.
const DIFF_ROWS: usize = 40;
const OUT_ROWS: usize = 12;
/// Rows of the box to type in.
const BOX_ROWS: usize = 8;
const TICKS: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// A piece of the conversation with its rows, kept until the width changes.
pub struct Shown {
    pub item: Item,
    rows: Vec<Line>,
    /// the width of `rows`: 0 before the first
    at: usize,
}

impl Shown {
    pub fn new(item: Item) -> Shown {
        Shown {
            item,
            rows: Vec::new(),
            at: 0,
        }
    }

    fn rows(&mut self, w: usize) -> &[Line] {
        if self.at != w {
            self.rows = item(&self.item, w);
            self.at = w;
        }
        &self.rows
    }

    /// Whether a blank row comes before it.
    fn apart(&self, before: Option<&Shown>) -> bool {
        let step = |s: &Shown| matches!(s.item, Item::Event(_));
        before.is_some_and(|b| !(step(self) && step(b)))
    }
}

fn line(text: impl Into<String>, style: Style) -> Line {
    Line::new().add(text, style)
}

/// Text in its own lines, wrapped.
fn text(text: &str, style: Style, w: usize) -> Vec<Line> {
    let text = plain(text).replace('\t', "    ");
    text.lines()
        .flat_map(|l| {
            let lead = l.len() - l.trim_start().len();
            line(l, style).wrap(w, lead.min(12))
        })
        .collect()
}

// -- the conversation --------------------------------------------------------------------------------

fn item(item: &Item, w: usize) -> Vec<Line> {
    match item {
        Item::You(t) => {
            let rows = text(t, BOLD, w.saturating_sub(2)).into_iter().enumerate();
            let rows = rows.map(|(n, l)| {
                let mut row = line(if n == 0 { "› " } else { "  " }, GOLD);
                row.0.extend(l.0);
                row
            });
            rows.collect()
        }
        Item::Said(t) => markdown(t, w),
        Item::Note(t) => text(t, DIM, w),
        Item::Bad(t) => text(&format!("✗ {t}"), RED, w),
        Item::Diff(t) => diff(t, w, usize::MAX),
        Item::Event(e) => event(e, w),
        Item::Help => help(w),
        Item::Specs(s) => specs(s, w),
    }
}

/// The little Markdown models write: headings, lists, bold, code.
fn markdown(text: &str, w: usize) -> Vec<Line> {
    let (mut rows, mut code) = (Vec::new(), false);
    for l in plain(text).replace('\t', "    ").lines() {
        let trimmed = l.trim_start();
        if trimmed.starts_with("```") {
            code = !code;
            continue;
        }
        if code {
            rows.extend(line(format!("  {l}"), BLUE).wrap(w, 4));
            continue;
        }
        let lead = l.len() - trimmed.len();
        let heading = trimmed.trim_start_matches('#');
        if heading.len() < trimmed.len() && heading.starts_with(' ') {
            rows.extend(line(heading.trim(), TITLE).wrap(w, 0));
            continue;
        }
        let bullet = trimmed.strip_prefix("- ").or(trimmed.strip_prefix("* "));
        let number = trimmed
            .find(". ")
            .filter(|n| *n < 4 && *n > 0 && trimmed[..*n].bytes().all(|b| b.is_ascii_digit()));
        let (start, rest, indent) = match (bullet, number) {
            (Some(rest), _) => (format!("{}• ", " ".repeat(lead)), rest, lead + 2),
            (_, Some(n)) => {
                let start = format!("{}{}", " ".repeat(lead), &trimmed[..n + 2]);
                (start, &trimmed[n + 2..], lead + n + 2)
            }
            _ => (" ".repeat(lead), trimmed, lead),
        };
        rows.extend(inline(line(start, PLAIN), rest).wrap(w, indent));
    }
    rows
}

/// `text` after `row`, with its **bold** and `code`.
fn inline(mut row: Line, text: &str) -> Line {
    let mut rest = text;
    while let Some(n) = rest.find(['`', '*']) {
        let mark = if rest[n..].starts_with("**") {
            "**"
        } else {
            "`"
        };
        let inside = rest[n..].strip_prefix(mark);
        let end = inside.and_then(|i| i.find(mark)).filter(|e| *e > 0);
        let (Some(inside), Some(end)) = (inside, end) else {
            // a mark alone is text
            let after = n + if rest[n..].starts_with("**") { 2 } else { 1 };
            row = row.add(&rest[..after], PLAIN);
            rest = &rest[after..];
            continue;
        };
        row = row.add(&rest[..n], PLAIN);
        row = row.add(&inside[..end], if mark == "`" { GOLD } else { BOLD });
        rest = &inside[end + mark.len()..];
    }
    row.add(rest, PLAIN)
}

/// A change: line numbers, + in green, - in red; at most `most` lines.
fn diff(text: &str, w: usize, most: usize) -> Vec<Line> {
    let text = plain(text).replace('\t', "    ");
    let (mut rows, mut old, mut new) = (Vec::new(), 0usize, 0usize);
    // lines left in the hunk: what looks like a header inside one is a changed line
    let (mut left_old, mut left_new) = (0usize, 0usize);
    let mut lines = text.lines();
    for l in lines.by_ref() {
        if rows.len() >= most {
            rows.push(line("      … the rest: /diff", DIM));
            break;
        }
        if left_old == 0 && left_new == 0 {
            if let Some(h) = l.strip_prefix("@@ -") {
                let mut parts = h.split([' ', '+']).filter(|p| !p.is_empty()).map(|p| {
                    let (at, n) = p.split_once(',').unwrap_or((p, "1"));
                    (at.parse().unwrap_or(0), n.parse().unwrap_or(0))
                });
                (old, left_old) = parts.next().unwrap_or((0, 0));
                (new, left_new) = parts.next().unwrap_or((0, 0));
                if rows.last().is_some_and(|r: &Line| r.0[0].1 != TITLE) {
                    rows.push(line("      ⋮", DIM));
                }
            } else if let Some(p) = l.strip_prefix("diff --git ") {
                let path = p.rsplit(" b/").next().unwrap_or(p);
                rows.push(line(path, TITLE));
            }
            continue;
        }
        let (kind, rest) = l.split_at(l.chars().next().map_or(0, char::len_utf8));
        let (n, style) = match kind {
            "+" => (new, GREEN),
            "-" => (old, RED),
            "\\" => continue,
            _ => (new, DIM),
        };
        if kind != "+" {
            old += 1;
            left_old = left_old.saturating_sub(1);
        }
        if kind != "-" {
            new += 1;
            left_new = left_new.saturating_sub(1);
        }
        let row = line(format!("{n:>5} "), DIM).add(format!("{kind:1} "), style);
        rows.extend(row.add(rest, style).wrap(w, 8));
    }
    rows
}

/// A tool call: its name, and what it was about.
fn call(tool: &str, args: &Map<String, Value>) -> (String, String) {
    let arg = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("");
    let name = match tool {
        "list" => "List",
        "read_file" => "Read",
        "search" => "Search",
        "git_status" => "Git status",
        "git_diff" => "Git diff",
        "git_log" => "Git log",
        "edit" => "Edit",
        "write_file" => "Write",
        "create" => "Create",
        "delete" => "Delete",
        "run_tests" => "Tests",
        "run" => "Run",
        _ => tool,
    };
    let about = match tool {
        "search" if arg("path").is_empty() => format!("\"{}\"", arg("pattern")),
        "search" => format!("\"{}\" in {}", arg("pattern"), arg("path")),
        "run" => arg("command").into(),
        "run_tests" => {
            let paths = args.get("paths").and_then(Value::as_array);
            let paths = paths.into_iter().flatten().filter_map(Value::as_str);
            paths.collect::<Vec<_>>().join(" ")
        }
        _ => arg("path").into(),
    };
    let one = |s: String| plain(&s).replace(['\n', '\t'], " ");
    (one(name.into()), one(about))
}

/// Whether a command was ended before its end, by the owner or its time limit.
pub(super) fn killed(out: &str) -> bool {
    out.starts_with("exit -9")
}

/// "31 passed, 2 failed".
fn counted(ok: bool, passed: Option<u64>, failed: Option<u64>) -> (String, Style) {
    let some = |n: Option<u64>, what: &str| Some(format!("{} {what}", n.filter(|n| *n > 0)?));
    let parts = [some(passed, "passed"), some(failed, "failed")];
    let said: Vec<String> = parts.into_iter().flatten().collect();
    let style = if ok { GREEN } else { RED };
    match (said.is_empty(), ok) {
        (false, _) => (said.join(", "), style),
        (true, true) => ("pass".into(), style),
        (true, false) => ("fail".into(), style),
    }
}

/// `left` with `right` at the end of the row.
fn ends(left: Line, right: Line, w: usize) -> Line {
    let room = w.saturating_sub(right.width() + 2);
    let mut row = Line::new();
    let mut used = 0;
    for (t, s) in left.0 {
        let t = fit(&t, room.saturating_sub(used));
        used += width(&t);
        row = row.add(t, s);
    }
    row = row.add(" ".repeat(w.saturating_sub(used + right.width())), PLAIN);
    row.0.extend(right.0);
    row
}

fn event(e: &Event, w: usize) -> Vec<Line> {
    let done = |ok: bool, name: &str, about: &str, right: Line| {
        let left = if ok {
            line("✓ ", GREEN)
        } else {
            line("✗ ", RED)
        };
        let left = left.add(format!("{name} "), BOLD).add(about, DIM);
        ends(left, right, w)
    };
    let end = |out: &str| {
        let all: Vec<&str> = out.trim_end().lines().collect();
        text(
            &all[all.len().saturating_sub(OUT_ROWS)..].join("\n"),
            DIM,
            w.saturating_sub(4),
        )
        .into_iter()
        .map(|l| Line([vec![("    ".into(), PLAIN)], l.0].concat()))
        .collect::<Vec<_>>()
    };
    match e {
        Event::Say(t) => text(t.trim_matches('\n'), PLAIN, w),
        Event::Tests {
            ok,
            passed,
            failed,
            out,
            ..
        } => {
            let (said, style) = if killed(out) {
                ("stopped".into(), RED)
            } else {
                counted(*ok, *passed, *failed)
            };
            let mut rows = vec![done(*ok, "Tests", "", line(said, style))];
            if !ok {
                rows.extend(end(out));
            }
            rows
        }
        Event::Review { verdict, text, .. } => {
            let (mark, style) = match *verdict {
                "Ship" => ("Ship", GREEN),
                "fix" => ("asks for fixes", RED),
                _ => ("no verdict", RED),
            };
            let row = line("● ", style).add("Ponytail review: ", BOLD);
            let mut rows = vec![row.add(mark, style)];
            if *verdict != "Ship" {
                rows.extend(markdown(visible(text).trim(), w));
            }
            rows
        }
        Event::Step {
            tool,
            args,
            refused,
            error,
            out,
            diff: change,
            ..
        } => {
            let (name, about) = call(tool, args);
            let first = |s: &str| s.lines().next().unwrap_or("").to_string();
            if let Some(why) = refused {
                let mut rows = vec![done(false, &name, &about, line("not run", RED))];
                rows.extend(end(why));
                return rows;
            }
            if *error {
                let mut rows = vec![done(false, &name, &about, line("error", RED))];
                rows.extend(end(out.strip_prefix("Error: ").unwrap_or(out)));
                return rows;
            }
            if !change.is_empty() {
                let (plus, minus) = super::super::tools::counts(change);
                let right = line(format!("+{plus}"), GREEN).add(format!(" -{minus}"), RED);
                let mut rows = vec![done(true, &name, &about, right)];
                rows.extend(diff(change, w, DIFF_ROWS));
                return rows;
            }
            let lines = out.lines().count();
            let many = |n: usize, one: &str, more: &str| {
                format!("{n} {}", if n == 1 { one } else { more })
            };
            match tool.as_str() {
                "run_tests" | "run" => {
                    let ok = first(out) == "exit 0";
                    let (said, style) = if killed(out) {
                        ("stopped".into(), RED)
                    } else if tool == "run" {
                        (first(out), if ok { GREEN } else { RED })
                    } else {
                        let (passed, failed) = test_counts(out);
                        counted(ok, passed, failed)
                    };
                    let mut rows = vec![done(ok, &name, &about, line(said, style))];
                    if !ok || tool == "run" {
                        rows.extend(end(out.split_once('\n').map_or("", |o| o.1)));
                    }
                    rows
                }
                _ => {
                    let said = match tool.as_str() {
                        "search" if out.starts_with("(no matches)") => "no matches".into(),
                        "search" => many(lines, "match", "matches"),
                        "list" => many(lines, "file", "files"),
                        "read_file" => many(lines, "line", "lines"),
                        _ => String::new(),
                    };
                    vec![done(true, &name, &about, line(said, DIM))]
                }
            }
        }
    }
}

fn specs(all: &[SpecInfo], w: usize) -> Vec<Line> {
    if all.is_empty() {
        let none = "No specs yet. /new NAME starts one: requirements, a design and tasks, which \
                    /run does one by one.";
        return text(none, DIM, w);
    }
    let mut rows = Vec::new();
    for s in all {
        if !rows.is_empty() {
            rows.push(Line::new());
        }
        rows.push(spec_head(s, w));
        rows.extend(tasks(s).into_iter().flat_map(|l| l.wrap(w, 6)));
    }
    rows
}

fn spec_head(s: &SpecInfo, w: usize) -> Line {
    let done = s.tasks.iter().filter(|t| t.done).count();
    let right = line(format!("{done}/{}", s.tasks.len()), DIM);
    ends(line(plain(&s.name), TITLE), right, w)
}

fn tasks(s: &SpecInfo) -> Vec<Line> {
    let next = s.tasks.iter().position(|t| !t.done);
    let rows = s.tasks.iter().enumerate().map(|(n, t)| {
        let (mark, style) = match (t.done, Some(n) == next) {
            (true, _) => (line("✓ ", GREEN), PLAIN),
            (_, true) => (line("▸ ", GOLD), BOLD),
            _ => (line("○ ", DIM), DIM),
        };
        mark.add(plain(&format!("{} {}", t.id, t.text)), style)
    });
    rows.collect()
}

fn help(w: usize) -> Vec<Line> {
    let mut rows = vec![
        line("Ask in plain words, or type a command.", PLAIN),
        Line::new(),
    ];
    let row = |left: &str, about: &str| {
        let pad = " ".repeat(26usize.saturating_sub(width(left)).max(1));
        line(left, GOLD)
            .add(pad, PLAIN)
            .add(about, PLAIN)
            .wrap(w, 26)
    };
    for (name, args, about) in COMMANDS {
        let args = if width(args) > 18 {
            "NAME [KIND]"
        } else {
            args
        };
        rows.extend(row(&format!("/{name} {args}"), about));
    }
    rows.push(Line::new());
    for (keys, about) in [
        ("@", "name a file: its text goes with the request"),
        ("Alt+Enter, Ctrl+J", "a new line"),
        ("Up, Down", "what you sent before"),
        ("PgUp, PgDn, the wheel", "scroll"),
        ("Shift+Tab", "edits run, Auto, or edits ask"),
        ("Esc", "stop the work"),
        ("Ctrl+C twice", "leave"),
    ] {
        rows.extend(row(keys, about));
    }
    rows
}

// -- the screen --------------------------------------------------------------------------------------

/// Thousands, as 14,208.
fn number(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn time(s: u64) -> String {
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min {} s", s / 60, s % 60),
        _ => format!("{} h {} min", s / 3600, s / 60 % 60),
    }
}

fn short(path: &Path) -> String {
    let full = path.display().to_string();
    let home = crate::chats::user_home().map(|h| h.display().to_string());
    let rest = home
        .filter(|h| h.len() > 1)
        .and_then(|h| full.strip_prefix(&h));
    match rest.filter(|r| r.is_empty() || r.starts_with(['/', '\\'])) {
        Some(rest) => plain(&format!("~{rest}")),
        None => plain(&full),
    }
}

/// The whole screen. `tick` counts tenths of a second, for what moves; it stands still when the
/// owner asks for no animation.
pub fn draw(app: &mut App, w: usize, h: usize, tick: usize, now: Instant) -> Screen {
    let mut s = Screen::new(w, h);
    if w < LEAST.0 || h < LEAST.1 {
        s.text(0, 0, w, "Brahma Code", TITLE);
        s.text(0, 1, w, "Make the window larger.", PLAIN);
        return s;
    }
    header(app, &mut s);
    let wide = w >= WIDE && app.info.is_some() && !app.items.is_empty();
    let end = if wide { w - PANEL } else { w };
    // the footer's row: the power board is under it
    let foot = if w >= BOARD.0 && h >= BOARD.1 {
        board(app.power.as_ref(), &mut s, h - 4);
        h - 5
    } else if w >= BOARD_LINE.0 && h >= BOARD_LINE.1 {
        s.line(1, h - 1, w, &board_line(app.power.as_ref(), w - 2));
        h - 2
    } else {
        h - 1
    };
    if wide {
        for y in 2..foot {
            s.text(end, y, w, "│", DIM);
        }
        if let Some(info) = &app.info {
            panel(app, info, &mut s, end + 2, foot);
        }
    }
    let top = bottom(app, &mut s, end, foot);
    if app.items.is_empty() && app.doing.is_none() || app.pick.is_some() {
        opening(app, &mut s, top, tick);
    } else {
        conversation(app, &mut s, end, top, tick, now);
    }
    offers(app, &mut s, end, top);
    footer(app, &mut s, foot, now);
    s
}

fn header(app: &App, s: &mut Screen) {
    let (mark, style, says) = match &app.node {
        None => ("○ ", DIM, "looking for the node".to_string()),
        Some(Ok(model)) => ("● ", GREEN, format!("{} · private", plain(model))),
        Some(Err(_)) => ("○ ", RED, "Brahma is not running".to_string()),
    };
    let w = s.w;
    let says = fit(&says, w / 2);
    let at = w - width(&says) - 3;
    s.text(at, 0, w, mark, style);
    s.text(at + 2, 0, w, &says, PLAIN);
    let x = s.text(1, 0, at - 1, "Brahma Code", TITLE) + 2;
    let place = app.info.as_ref().map(|i| i.root.as_path());
    if let Some(p) = place.or(app.pick.as_ref().map(|p| p.at.as_path())) {
        let x = s.text(x, 0, at - 1, &short(p), PLAIN);
        if let Some(i) = app.info.as_ref().filter(|i| !i.branch.is_empty()) {
            let x = s.text(x, 0, at - 1, "  on ", DIM);
            s.text(x, 0, at - 1, &plain(&i.branch), BLUE);
        }
    }
    s.text(0, 1, w, &"─".repeat(w), DIM);
}

fn footer(app: &App, s: &mut Screen, y: usize, now: Instant) {
    let w = s.w;
    let mut right = Line::new();
    right = match app.mode.get() {
        Mode::Autopilot => right.add("edits run", GOLD),
        Mode::Auto => right.add("auto", GOLD),
        Mode::Supervised => right.add("edits ask", GREEN),
    };
    if let Some(c) = app.context {
        let style = if c > 0.85 { RED } else { DIM };
        right = right.add(format!("  context {:.0}%", c * 100.0), style);
    }
    if let Some(r) = app.speed.as_ref().and_then(|s| s.decode) {
        right = right.add(format!("  {r:.0} tok/s"), GREEN);
    }
    let at = w.saturating_sub(right.width() + 1);
    s.line(at, y, w, &right);
    let mut left = Line::new();
    if app.leaving(now) {
        left = left.add("Ctrl+C again to leave", BOLD);
    } else {
        for (key, does) in [
            ("Enter", "send"),
            ("/", "commands"),
            ("@", "file"),
            ("Shift+Tab", "mode"),
            ("Esc", "stop"),
        ] {
            let next = Line::new().add(key, PLAIN).add(format!(" {does}  "), DIM);
            if 1 + left.width() + next.width() > at {
                break;
            }
            left.0.extend(next.0);
        }
    }
    s.line(1, y, at, &left);
}

/// A rate with the digits that tell something: 1,240, 412, 38.2.
fn figure(r: f64) -> String {
    if r < 99.95 {
        format!("{r:.1}")
    } else {
        number(r.round() as u64)
    }
}

/// Bytes per second.
fn moved(b: f64) -> String {
    match b / 1e6 {
        m if m >= 999.5 => format!("{:.1} GB/s", m / 1e3),
        m if m >= 9.95 => format!("{m:.0} MB/s"),
        m => format!("{m:.1} MB/s"),
    }
}

/// One figure of the power board: its name, the figure, its share of what there is, and what to say
/// under it, the longest first.
struct Gauge {
    name: &'static str,
    value: String,
    part: Option<f64>,
    under: Vec<String>,
}

fn gauges(p: &Power) -> [Gauge; 5] {
    let (m, Use { gpu, .. }) = (&p.machine, &p.now);
    let part = |v: f64, of: f64| (of > 0.0).then(|| (v / of).clamp(0.0, 1.0));
    let of = |v: Option<f64>, all: f64| v.and_then(|v| part(v, all));
    let percent = |p: Option<f64>| p.map_or("–".into(), |p| format!("{:.0}%", p * 100.0));
    let bytes = |b: Option<f64>| b.map_or("–".into(), moved);
    let cpu = of(p.now.cpu, m.threads);
    let threads = p.now.cpu.map_or(Vec::new(), |c| {
        let (c, all) = (c.min(m.threads), m.threads);
        vec![
            format!("{c:.0} of {all:.0} threads"),
            format!("{c:.0}/{all:.0} threads"),
        ]
    });
    let ram = of(p.now.ram_gb, m.ram_gb);
    // only its own size is known where the system names none
    let size = |all: Option<f64>| all.unwrap_or(m.accel_gb);
    let mut under = Vec::new();
    if let Some(g) = gpu {
        let all = if g.all { ", all apps" } else { "" };
        if let (Some(used), total) = (g.used_gb, size(g.total_gb)) {
            if total > 0.0 {
                under.push(format!("{used:.0} of {total:.0} GB{all}"));
                under.push(format!("{used:.0}/{total:.0} GB{all}"));
            }
        }
        if g.all {
            under.push("all apps".into());
        }
    } else {
        under.push(if m.gpu { "no reading" } else { "none here" }.into());
    }
    let mut net = vec!["all apps".into()];
    if m.net > 0.0 {
        net.insert(0, format!("all apps, of {:.0}", m.net / 1e6));
    }
    let mut disk = Vec::new();
    if m.disk > 0.0 {
        let most = moved(m.disk);
        disk = vec![format!("reads up to {most}"), format!("of {most}")];
    }
    let busy = gpu.as_ref().map(|g| g.busy.clamp(0.0, 1.0));
    let gauge = |name, value, part, under| Gauge {
        name,
        value,
        part,
        under,
    };
    [
        gauge("CPU", percent(cpu), cpu, threads),
        gauge(
            "RAM",
            p.now.ram_gb.map_or("–".into(), |g| format!("{g:.1} GB")),
            ram,
            vec![format!("of {:.0} GB", m.ram_gb)],
        ),
        gauge("GPU", percent(busy), busy, under),
        gauge("Disk", bytes(p.now.disk), of(p.now.disk, m.disk), disk),
        gauge("Net", bytes(p.now.net), of(p.now.net, m.net), net),
    ]
}

fn heat(part: Option<f64>) -> Style {
    if part.is_some_and(|p| p >= 0.9) {
        RED
    } else {
        GOLD
    }
}

/// The power board, in three rows from `y` and a rule over them.
fn board(power: Option<&Power>, s: &mut Screen, y: usize) {
    const FIRST: usize = 15;
    let w = s.w;
    s.text(0, y, w, &"─".repeat(w), DIM);
    s.text(1, y + 1, w, "This computer", DIM);
    let Some(p) = power else {
        s.text(1, y + 2, w, "Its power shows here while Brahma runs.", DIM);
        return;
    };
    let score = line("⚡ ", GOLD).add(format!("{:.1}", p.machine.score), TITLE);
    s.line(1, y + 2, w, &score.add(" of 10", DIM));
    let tier = match p.machine.tier() {
        t @ "No tier" => t.into(),
        t => format!("{t} tier"),
    };
    s.text(1, y + 3, w, &tier, DIM);
    let each = (w - FIRST) / 5;
    for (n, g) in gauges(p).iter().enumerate() {
        let x = FIRST + n * each;
        for row in 1..4 {
            s.text(x, y + row, w, "│", DIM);
        }
        let (x, room) = (x + 2, each - 3);
        let head = ends(line(g.name, BOLD), line(&g.value, PLAIN), room);
        s.line(x, y + 1, w, &head);
        let full = g.part.map_or(0, |p| (p * room as f64).round() as usize);
        let bar = line("━".repeat(full), heat(g.part));
        s.line(x, y + 2, w, &bar.add("━".repeat(room - full), DIM));
        if let Some(t) = g.under.iter().find(|t| width(t) <= room) {
            s.text(x, y + 3, w, t, DIM);
        }
    }
}

/// The board in one line, for a small window.
fn board_line(power: Option<&Power>, w: usize) -> Line {
    let Some(p) = power else {
        return Line::new();
    };
    let mut row = line("⚡ ", GOLD).add(format!("{:.1}", p.machine.score), TITLE);
    for g in gauges(p) {
        let style = if heat(g.part) == RED { RED } else { PLAIN };
        let next = line(format!("  {} ", g.name), DIM).add(&g.value, style);
        if row.width() + next.width() <= w {
            row.0.extend(next.0);
        }
    }
    row
}

/// The question, or the box to type in, and what waits above it: the first row they take.
fn bottom(app: &App, s: &mut Screen, end: usize, foot: usize) -> usize {
    let mut rows: Vec<Line> = Vec::new();
    let inner = end - 4;
    let mut cursor = None;
    let mut style = DIM;
    if let Some((q, _)) = &app.question {
        style = GOLD;
        rows.extend(text(&q.why, BOLD, inner));
        let mut keys = Line::new().add("y", TITLE).add(" yes   ", PLAIN);
        if q.always {
            keys = keys.add("a", TITLE).add(" always for this file   ", PLAIN);
        }
        keys = keys.add("n", TITLE).add(" no   ", PLAIN);
        rows.push(keys.add("Esc", TITLE).add(" stop", PLAIN));
    } else {
        let (text, (x, y)) = app.edit.rows(inner - 2);
        let from = (y + 1).saturating_sub(BOX_ROWS);
        for (n, t) in text.iter().enumerate().skip(from).take(BOX_ROWS) {
            let mark = line(if n == 0 { "› " } else { "  " }, GOLD);
            rows.push(mark.add(plain(t), PLAIN));
        }
        if app.edit.text().is_empty() {
            let hint = match (&app.pick, app.items.is_empty(), &app.doing) {
                (Some(_), _, _) => "Type a folder's path, or pick one with Up and Down",
                (_, _, Some(_)) => "Type the next request; it waits its turn",
                (_, true, _) => "What should we build?",
                _ => "",
            };
            rows[0] = line("› ", GOLD).add(hint, DIM);
        }
        cursor = Some((4 + x, y - from));
    }
    let queue = app.queue.iter().map(|q| {
        let q = plain(q).replace('\n', " ");
        line(format!("  next: {}", fit(&q, end.saturating_sub(10))), DIM)
    });
    let queue: Vec<Line> = queue.collect();
    let y = foot.saturating_sub(rows.len() + 2);
    let top = y.saturating_sub(queue.len().min(3));
    for (n, q) in queue.iter().take(3).enumerate() {
        s.line(0, top + n, end, q);
    }
    s.text(0, y, end, &format!("╭{}╮", "─".repeat(end - 2)), style);
    for (n, row) in rows.iter().enumerate() {
        s.text(0, y + 1 + n, end, "│", style);
        s.line(2, y + 1 + n, end - 2, row);
        s.text(end - 1, y + 1 + n, end, "│", style);
    }
    let last = y + 1 + rows.len();
    s.text(0, last, end, &format!("╰{}╯", "─".repeat(end - 2)), style);
    s.cursor = cursor.map(|(x, n)| (x, y + 1 + n));
    top
}

/// The offers to complete a word, over the conversation.
fn offers(app: &App, s: &mut Screen, end: usize, top: usize) {
    let all = app.offers();
    if all.is_empty() || top < 4 {
        return;
    }
    let on = app.offer.min(all.len() - 1);
    let n = all.len().min(OFFERS).min(top - 3);
    let from = (on + 1).saturating_sub(n);
    let names = all
        .iter()
        .map(|o| width(&o.word))
        .max()
        .unwrap_or(0)
        .min(end / 2);
    for (row, (i, o)) in all.iter().enumerate().skip(from).take(n).enumerate() {
        let y = top - n + row;
        let style = if i == on { PICKED } else { PLAIN };
        s.text(0, y, end, &" ".repeat(end), PLAIN);
        let word = fit(&plain(&o.word), names);
        let pad = " ".repeat(names - width(&word));
        let x = s.text(2, y, end, &format!(" {word}{pad} "), style);
        s.text(
            x + 1,
            y,
            end - 1,
            &fit(&plain(&o.about), end.saturating_sub(x + 2)),
            DIM,
        );
    }
}

fn opening(app: &App, s: &mut Screen, top: usize, tick: usize) {
    let mut rows: Vec<Line> = Vec::new();
    if let Some(p) = &app.pick {
        rows.push(line("This folder is not in a git repository.", BOLD));
        rows.push(line(
            "Brahma Code works in one, so every change can be taken back.",
            DIM,
        ));
        rows.push(Line::new());
        let recent = p.recent.iter().map(|r| short(r));
        let make = p
            .make
            .then(|| format!("Start a repository in {}", short(&p.at)));
        for (n, t) in recent.chain(make).enumerate() {
            let on = n == p.on && app.edit.text().trim().is_empty();
            rows.push(line(format!(" {t} "), if on { PICKED } else { PLAIN }));
        }
    } else if app.info.is_some() {
        for (c, does) in [
            ("/specs", "plan bigger work as a spec, task by task"),
            ("/run", "do the next task of a spec"),
            ("/help", "every command and key"),
        ] {
            let pad = " ".repeat(10 - c.len());
            rows.push(line(c, GOLD).add(pad, PLAIN).add(does, DIM));
        }
    }
    if let Some(Err(why)) = &app.node {
        rows.push(Line::new());
        rows.extend(text(why, RED, s.w.saturating_sub(8).min(70)));
    }
    if let (true, Some(Item::Bad(why))) = (app.pick.is_some(), app.items.last().map(|i| &i.item)) {
        rows.push(Line::new());
        rows.extend(text(why, RED, s.w.saturating_sub(8).min(70)));
    }
    let room = top.saturating_sub(2);
    let head = 4; // the name, the caption and the blank rows around them
    let art = room >= egg::HEIGHT + head + rows.len();
    let tall = if art { egg::HEIGHT } else { 0 } + head + rows.len();
    let mut y = 2 + room.saturating_sub(tall) / 2;
    if art {
        egg::draw(s, (s.w - egg::WIDTH) / 2, y, tick / 2);
        y += egg::HEIGHT + 1;
    }
    let center = |s: &Screen, n: usize| s.w.saturating_sub(n) / 2;
    if y + 2 < top {
        s.text(center(s, 11), y, s.w, "Brahma Code", TITLE);
        s.text(
            center(s, width(egg::CAPTION)),
            y + 1,
            s.w,
            egg::CAPTION,
            DIM,
        );
        y += 3;
    }
    let x = center(s, rows.iter().map(Line::width).max().unwrap_or(0));
    for row in rows.iter().take(top.saturating_sub(y)) {
        s.line(x, y, s.w, row);
        y += 1;
    }
}

fn conversation(app: &mut App, s: &mut Screen, end: usize, top: usize, tick: usize, now: Instant) {
    let w = end.saturating_sub(4);
    // what is said and asked now comes after what is kept
    let mut tail: Vec<Line> = Vec::new();
    let said = visible(&app.live);
    if !said.trim().is_empty() {
        tail.push(Line::new());
        tail.extend(markdown(said.trim(), w));
    }
    if let Some((q, _)) = &app.question {
        tail.push(Line::new());
        tail.extend(if q.diff {
            diff(&q.what, w, usize::MAX)
        } else {
            text(&q.what, BLUE, w)
        });
    } else if let Some(d) = &app.doing {
        let says = match d.phase {
            _ if d.stopping => "Stopping",
            Phase::Reading => "Reading",
            Phase::Thinking => "Thinking",
            Phase::Writing => "Writing",
            Phase::Reviewing => "Ponytail reviews the change",
            Phase::Working => "Working",
        };
        let mut row = line(format!("{} ", TICKS[tick % TICKS.len()]), GOLD).add(says, PLAIN);
        row = row.add(format!("  {}", time((now - d.since).as_secs())), DIM);
        if let Some((all, kept)) = d.prompt {
            let kept = if kept > 0 {
                format!(", {} kept from before", number(kept))
            } else {
                String::new()
            };
            row = row.add(format!("  read {} tokens{kept}", number(all)), DIM);
        }
        tail.push(Line::new());
        tail.push(row);
    }
    // where each piece starts, without copying the rows out of sight
    let mut total = 0;
    let mut starts = Vec::with_capacity(app.items.len());
    for n in 0..app.items.len() {
        let (before, rest) = app.items.split_at_mut(n);
        let gap = usize::from(rest[0].apart(before.last()));
        starts.push(total + gap);
        total += gap + rest[0].rows(w).len();
    }
    let kept = total;
    total += tail.len();
    let page = top - 2;
    if app.scroll > 0 {
        app.scroll += total.saturating_sub(app.rows); // what is read stays in place
    }
    app.scroll = app.scroll.min(total.saturating_sub(page));
    (app.page, app.rows) = (page, total);
    let from = total.saturating_sub(page + app.scroll);
    let mut put = |n: usize, row: &Line| {
        if (from..from + page).contains(&n) {
            s.line(2, 2 + n - from, end - 1, row);
        }
    };
    for (item, start) in app.items.iter().zip(&starts) {
        if start + item.rows.len() < from || *start > from + page {
            continue;
        }
        for (n, row) in item.rows.iter().enumerate() {
            put(start + n, row);
        }
    }
    for (n, row) in tail.iter().enumerate() {
        put(kept + n, row);
    }
    if app.scroll > 0 {
        let more = format!(
            " ↓ {} more rows, Esc for the end ",
            number(app.scroll as u64)
        );
        let x = (end / 2).saturating_sub(width(&more) / 2);
        s.text(x, top - 1, end, &more, PICKED);
    }
}

fn panel(app: &App, info: &Info, s: &mut Screen, x: usize, foot: usize) {
    let w = s.w - x - 1;
    let mut groups: Vec<(&str, Vec<Line>, usize)> = Vec::new(); // the last: the least rows to show
    if let Some(spec) = app.current() {
        let mut rows = vec![spec_head(spec, w)];
        let all = tasks(spec);
        // around the next task
        let next = spec.tasks.iter().position(|t| !t.done).unwrap_or(0);
        let from = next.saturating_sub(2).min(all.len().saturating_sub(7));
        rows.extend(all.into_iter().skip(from).take(7));
        groups.push(("Spec", rows, 3));
    }
    let mut rows: Vec<Line> = Vec::new();
    for (path, plus, minus) in &info.changed {
        let right = line(format!("+{plus}"), GREEN).add(format!(" -{minus}"), RED);
        // the end of a long path tells more than its start
        let (path, room) = (plain(path), w.saturating_sub(right.width() + 2));
        let over = path.chars().count().saturating_sub(room.saturating_sub(1));
        let path = if width(&path) > room {
            format!("…{}", path.chars().skip(over).collect::<String>())
        } else {
            path
        };
        rows.push(ends(line(path, PLAIN), right, w));
    }
    if rows.is_empty() {
        rows.push(line("nothing yet", DIM));
    }
    groups.push(("Changed", rows, 1));
    let pair = |k: &str, v: String, style: Style| {
        ends(
            line(k, DIM),
            line(fit(&v, w.saturating_sub(k.len() + 2)), style),
            w,
        )
    };
    let (tests, style) = match (&app.tests, &info.test_cmd) {
        (Some((ok, p, f)), _) => counted(*ok, *p, *f),
        (None, Some(_)) => ("not run yet".into(), DIM),
        (None, None) => ("no command (/init)".into(), DIM),
    };
    let (review, how) = match app.review {
        Some("Ship") => ("Ship", GREEN),
        Some("fix") => ("asks for fixes", RED),
        Some(_) => ("no verdict", RED),
        None => ("not run yet", DIM),
    };
    let checks = vec![
        pair("Tests", tests, style),
        pair("Ponytail", review.into(), how),
    ];
    groups.push(("Checks", checks, 2));
    let safety = match info.sandbox {
        Some(kind) => vec![
            pair("Sandbox", kind.name().into(), GREEN),
            pair("Network", "off".into(), GREEN),
        ],
        None => vec![pair("Sandbox", "none: commands ask".into(), RED)],
    };
    groups.push(("Safety", safety, 1));
    let rate = |r: Option<f64>| r.map_or("–".into(), |r| format!("{} tok/s", figure(r)));
    let speed = match &app.speed {
        None => vec![line("after the first reply", DIM)],
        Some(v) => {
            let first = v.first.map_or("–".into(), |s| format!("{s:.2} s"));
            let held = 100.0 * v.cached as f64 / v.prompt.max(1) as f64;
            vec![
                pair("Prefill", rate(v.prefill), GREEN),
                pair("Decode", rate(v.decode), GREEN),
                pair("First token", first, PLAIN),
                pair("Prompt", format!("{} tokens", number(v.prompt)), PLAIN),
                pair("From cache", format!("{held:.0}%"), PLAIN),
            ]
        }
    };
    groups.push(("Speed", speed, 3));
    let session = vec![
        pair("Tokens", number(app.tokens), PLAIN),
        pair("Model time", time(app.seconds as u64), PLAIN),
    ];
    groups.push(("This session", session, 2));
    // a low window shortens the lists, the longest first
    let room = foot - 3;
    loop {
        let tall: usize = groups.iter().map(|g| g.1.len() + 2).sum();
        let long = groups.iter_mut().filter(|g| g.1.len() > g.2);
        let Some(g) = long.max_by_key(|g| g.1.len()).filter(|_| tall > room + 1) else {
            break;
        };
        g.1.pop();
    }
    let mut y = 3;
    for (title, rows, _) in &groups {
        if y + rows.len() >= foot {
            break;
        }
        s.text(x, y, s.w, title, TITLE);
        for row in rows {
            y += 1;
            let row = if row.width() > w {
                row.wrap(w, 6).swap_remove(0)
            } else {
                row.clone()
            };
            s.line(x, y, s.w - 1, &row);
        }
        y += 2;
    }
}
