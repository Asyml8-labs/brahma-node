// SPDX-License-Identifier: AGPL-3.0-only
//! What is on the screen: styled text, how wide it is, how it wraps, and the least a terminal must
//! be sent to change one screen into the next.

use std::fmt::Write as _;

/// Colors by their number in the 256-color palette, picked to read on dark and on light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Style {
    pub color: Option<u8>,
    pub bold: bool,
    pub dim: bool,
    pub reverse: bool,
}

const fn color(c: u8) -> Style {
    Style {
        color: Some(c),
        bold: false,
        dim: false,
        reverse: false,
    }
}

pub const PLAIN: Style = Style {
    color: None,
    bold: false,
    dim: false,
    reverse: false,
};
pub const GOLD: Style = color(136);
pub const GREEN: Style = color(71);
pub const RED: Style = color(167);
pub const BLUE: Style = color(67);
pub const BOLD: Style = Style {
    bold: true,
    ..PLAIN
};
pub const TITLE: Style = Style { bold: true, ..GOLD };
pub const DIM: Style = Style { dim: true, ..PLAIN };
pub const PICKED: Style = Style {
    reverse: true,
    ..PLAIN
};

impl Style {
    fn code(self, colors: bool) -> String {
        let mut s = String::from("\x1b[0");
        for (on, k) in [(self.bold, ";1"), (self.dim, ";2"), (self.reverse, ";7")] {
            if on {
                s += k;
            }
        }
        if let Some(c) = self.color.filter(|_| colors) {
            let _ = write!(s, ";38;5;{c}");
        }
        s + "m"
    }
}

/// Columns a character takes.
pub fn width_of(c: char) -> usize {
    match u32::from(c) {
        0..0x300 => usize::from(!c.is_control()),
        // marks on the character before, joiners and variation selectors
        0x300..=0x36f
        | 0x483..=0x489
        | 0x591..=0x5bd
        | 0x610..=0x61a
        | 0x64b..=0x65f
        | 0x93c
        | 0x941..=0x948
        | 0x94d
        | 0xe31
        | 0xe34..=0xe3a
        | 0xe47..=0xe4e
        | 0x200b..=0x200f
        | 0x202a..=0x202e
        | 0x2060..=0x206f
        | 0x20d0..=0x20ff
        | 0xfe00..=0xfe0f
        | 0xfeff
        | 0x1f3fb..=0x1f3ff
        | 0xe0100..=0xe01ef => 0,
        // East Asian wide characters and emoji
        0x1100..=0x115f
        | 0x231a..=0x231b
        | 0x23e9..=0x23ec
        | 0x2614..=0x2615
        | 0x26a1
        | 0x2705
        | 0x274c
        | 0x2753..=0x2755
        | 0x2757
        | 0x2b50
        | 0x2e80..=0x303e
        | 0x3041..=0xa4cf
        | 0xa960..=0xa97f
        | 0xac00..=0xd7a3
        | 0xf900..=0xfaff
        | 0xfe30..=0xfe6f
        | 0xff00..=0xff60
        | 0xffe0..=0xffe6
        | 0x1f300..=0x1f64f
        | 0x1f680..=0x1f6ff
        | 0x1f900..=0x1f9ff
        | 0x1fa70..=0x1faff
        | 0x20000..=0x3fffd => 2,
        _ => 1,
    }
}

pub fn width(s: &str) -> usize {
    s.chars().map(width_of).sum()
}

/// The start of `s` that fits in `w` columns, with … when something is left out.
pub fn fit(s: &str, w: usize) -> String {
    if width(s) <= w {
        return s.into();
    }
    let (mut out, mut used) = (String::new(), 0);
    for c in s.chars() {
        used += width_of(c);
        if used + 1 > w {
            break;
        }
        out.push(c);
    }
    if w > 0 {
        out.push('…');
    }
    out
}

/// One row of styled text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Line(pub Vec<(String, Style)>);

impl Line {
    pub fn new() -> Line {
        Line::default()
    }

    pub fn add(mut self, text: impl Into<String>, style: Style) -> Line {
        self.0.push((text.into(), style));
        self
    }

    pub fn width(&self) -> usize {
        self.0.iter().map(|(t, _)| width(t)).sum()
    }

    /// The line in rows of `w` columns, broken between words, later rows starting with `indent`
    /// blanks.
    pub fn wrap(&self, w: usize, indent: usize) -> Vec<Line> {
        let w = w.max(8);
        let indent = indent.min(w / 2);
        let chars: Vec<(char, Style)> = self
            .0
            .iter()
            .flat_map(|(t, s)| t.chars().map(move |c| (c, *s)))
            .collect();
        let (mut rows, mut at) = (Vec::new(), 0);
        loop {
            let lead = if rows.is_empty() { 0 } else { indent };
            let (mut end, mut used, mut space) = (at, lead, None);
            while end < chars.len() {
                used += width_of(chars[end].0);
                if used > w {
                    break;
                }
                if chars[end].0 == ' ' {
                    space = Some(end);
                }
                end += 1;
            }
            let mut next = end;
            if end < chars.len() {
                if chars[end].0 == ' ' {
                    next = end + 1;
                } else if let Some(s) = space.filter(|&s| chars[at..s].iter().any(|c| c.0 != ' ')) {
                    (end, next) = (s, s + 1);
                }
                next = next.max(at + 1);
                end = end.max(at + 1).min(next);
            }
            let mut row = Line::new();
            if lead > 0 {
                row = row.add(" ".repeat(lead), PLAIN);
            }
            for &(c, s) in &chars[at..end] {
                match row.0.last_mut() {
                    Some((t, last)) if *last == s => t.push(c),
                    _ => row.0.push((c.into(), s)),
                }
            }
            rows.push(row);
            if next >= chars.len() {
                return rows;
            }
            at = next;
        }
    }
}

/// A character with its marks, and its style. Empty: the second column of a wide one.
#[derive(Debug, Clone, PartialEq)]
struct Cell(String, Style);

#[derive(Debug, Clone, PartialEq)]
pub struct Screen {
    pub w: usize,
    pub h: usize,
    cells: Vec<Cell>,
    /// where the cursor shows, if it does
    pub cursor: Option<(usize, usize)>,
}

impl Screen {
    pub fn new(w: usize, h: usize) -> Screen {
        Screen {
            w,
            h,
            cells: vec![Cell(" ".into(), PLAIN); w * h],
            cursor: None,
        }
    }

    /// `text` from column `x`, cut at column `end`. The column after it.
    pub fn text(&mut self, mut x: usize, y: usize, end: usize, text: &str, style: Style) -> usize {
        let end = end.min(self.w);
        if y >= self.h {
            return x;
        }
        for c in text.chars() {
            let wide = width_of(c);
            let at = y * self.w + x;
            if wide == 0 {
                // the cell before it, past the second half of a wide one. Nothing that steers a
                // terminal gets here (terminal.rs `plain`), and a control is dropped if one does
                if x > 0 && !c.is_control() {
                    let back = if self.cells[at - 1].0.is_empty() {
                        2
                    } else {
                        1
                    };
                    self.cells[at - back.min(x)].0.push(c);
                }
                continue;
            }
            if x + wide > end {
                break;
            }
            // half of a wide character can't stay: the other half becomes a blank
            if self.cells[at].0.is_empty() {
                self.cells[at - 1].0 = " ".into();
            }
            let after = at + wide;
            if after < (y + 1) * self.w && self.cells[after].0.is_empty() {
                self.cells[after].0 = " ".into();
            }
            self.cells[at] = Cell(c.into(), style);
            if wide == 2 {
                self.cells[at + 1] = Cell(String::new(), style);
            }
            x += wide;
        }
        x
    }

    pub fn line(&mut self, x: usize, y: usize, end: usize, line: &Line) -> usize {
        let spans = line.0.iter();
        spans.fold(x, |x, (text, style)| self.text(x, y, end, text, *style))
    }

    /// What turns `before` on a terminal into this.
    pub fn since(&self, before: Option<&Screen>, colors: bool) -> String {
        let before = before.filter(|b| (b.w, b.h) == (self.w, self.h));
        let mut out = String::from("\x1b[?2026h\x1b[?25l"); // shown at once, where a terminal can
        if before.is_none() {
            out += "\x1b[0m\x1b[2J";
        }
        for y in 0..self.h {
            let row = y * self.w..(y + 1) * self.w;
            let new = &self.cells[row.clone()];
            let same = |b: &Screen| b.cells[row.clone()] == *new;
            if before.is_some_and(same) {
                continue;
            }
            let _ = write!(out, "\x1b[{};1H", y + 1);
            let mut style = None;
            // blanks at the end are erased, not written: a full last row must not scroll
            let blank = Cell(" ".into(), PLAIN);
            let used = new.iter().rposition(|c| *c != blank).map_or(0, |n| n + 1);
            for Cell(c, s) in &new[..used] {
                if style != Some(*s) {
                    out += &s.code(colors);
                    style = Some(*s);
                }
                out += c;
            }
            if used < self.w {
                out += "\x1b[0m\x1b[K";
            }
        }
        out += "\x1b[0m";
        if let Some((x, y)) = self.cursor {
            let _ = write!(out, "\x1b[{};{}H\x1b[?25h", y + 1, x + 1);
        }
        out + "\x1b[?2026l"
    }

    /// The characters alone.
    pub fn plain(&self) -> String {
        let rows = self.cells.chunks(self.w.max(1)).map(|r| {
            let row: String = r.iter().map(|c| c.0.as_str()).collect();
            row.trim_end().to_string() + "\n"
        });
        rows.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrapped(text: &str, w: usize, indent: usize) -> Vec<String> {
        let rows = Line::new().add(text, PLAIN).wrap(w, indent);
        assert!(rows.iter().all(|r| r.width() <= w), "{rows:?}");
        let text = |r: &Line| r.0.iter().map(|s| s.0.as_str()).collect();
        rows.iter().map(text).collect()
    }

    #[test]
    fn lines_break_between_words() {
        assert_eq!(wrapped("", 10, 2), [""]);
        assert_eq!(wrapped("one two three", 9, 2), ["one two", "  three"]);
        assert_eq!(wrapped("abcdefghijklm", 8, 0), ["abcdefgh", "ijklm"]);
        assert_eq!(wrapped("界界界界界", 9, 0), ["界界界界", "界"]);
        assert_eq!(wrapped("exactly8 b", 8, 0), ["exactly8", "b"]);
    }

    #[test]
    fn text_is_cut_to_its_columns() {
        assert_eq!(fit("abcdef", 6), "abcdef");
        assert_eq!(fit("abcdef", 4), "abc…");
        assert_eq!(fit("界界界", 4), "界…");
        let mut s = Screen::new(6, 1);
        assert_eq!(s.text(0, 0, 5, "e\u{301}界界x", PLAIN), 5);
        assert_eq!(s.plain(), "e\u{301}界界\n");
        s.text(4, 0, 6, "toolong", PLAIN);
        s.text(0, 9, 6, "below", PLAIN);
        assert_eq!(s.plain(), "e\u{301}界 to\n"); // no half of a character stays
    }

    #[test]
    fn only_changed_rows_are_sent() {
        let mut a = Screen::new(10, 3);
        a.text(0, 0, 10, "first", GOLD);
        let mut b = a.clone();
        b.text(2, 2, 10, "third", BOLD);
        b.cursor = Some((4, 1));
        let sent = b.since(Some(&a), true);
        assert!(!sent.contains("first") && !sent.contains("[2J"), "{sent:?}");
        assert!(sent.contains("\x1b[3;1H") && sent.contains("\x1b[0;1mthird"));
        assert!(sent.contains("\x1b[2;5H\x1b[?25h"));
        let all = b.since(None, true);
        assert!(all.contains("[2J") && all.contains("38;5;136mfirst"));
        assert!(!b.since(None, false).contains("38;5"));
    }
}
