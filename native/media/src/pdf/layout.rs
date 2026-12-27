// SPDX-License-Identifier: AGPL-3.0-only
//! Puts the strings a page draws back together as lines of text.
//!
//! A PDF says where each string goes, not where a word or a line ends. The order the file draws
//! in is kept: it is almost always the reading order, columns included. The position of each
//! string against the end of the one before it tells a new line, a space, or neither.

/// A string drawn in one go, in page coordinates.
#[derive(Debug, Default)]
pub struct Run {
    pub text: String,
    /// End of each character in `text`, and where it starts and ends along the line.
    pub glyphs: Vec<(usize, f64, f64)>,
    pub start: (f64, f64),
    pub end: (f64, f64),
    /// Unit vector the text runs along.
    pub direction: (f64, f64),
    /// Font size on the page.
    pub size: f64,
    /// Width of a space on the page.
    pub space: f64,
}

/// A character of the line being put together: its bytes in `line`, and where it stands.
#[derive(Debug, Clone, Copy)]
struct Placed {
    from: usize,
    to: usize,
    left: f64,
    right: f64,
}

#[derive(Debug)]
struct Last {
    start: (f64, f64),
    end: (f64, f64),
    direction: (f64, f64),
    size: f64,
    text: String,
}

#[derive(Debug, Default)]
pub struct Layout {
    out: String,
    line: String,
    placed: Vec<Placed>,
    /// The line has right-to-left letters.
    rtl: bool,
    /// Widest gap that is not a space, for the line being put together.
    gap: f64,
    last: Option<Last>,
    chars: usize,
}

fn is_rtl(c: char) -> bool {
    matches!(c, '\u{590}'..='\u{8ff}' | '\u{fb1d}'..='\u{fdff}' | '\u{fe70}'..='\u{feff}')
        && !c.is_numeric()
}

/// Chinese and Japanese are written without spaces, so only a wide gap is one.
fn is_ideograph(c: char) -> bool {
    matches!(c, '\u{2e80}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff00}'..='\u{ffef}' | '\u{20000}'..='\u{3ffff}')
}

/// One character as it should read: ligatures spelled out, special spaces and hyphens plain,
/// control codes dropped, and Symbol's bullet, which Word writes as a private code.
fn push_clean(c: char, out: &mut String) {
    match c {
        '\u{fb00}' => out.push_str("ff"),
        '\u{fb01}' => out.push_str("fi"),
        '\u{fb02}' => out.push_str("fl"),
        '\u{fb03}' => out.push_str("ffi"),
        '\u{fb04}' => out.push_str("ffl"),
        '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
        '\t' | '\n' | '\r' | '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' => out.push(' '),
        '\u{ad}' => out.push('-'),
        '\u{f0b7}' => out.push('•'),
        '\u{200b}' | '\u{feff}' | '\u{fffe}' | '\u{ffff}' => {}
        c if c.is_control() => {}
        c => out.push(c),
    }
}

impl Layout {
    /// Characters put on the page so far.
    pub fn chars(&self) -> usize {
        self.chars
    }

    pub fn add(&mut self, run: &Run) {
        let place = [run.start.0, run.start.1, run.end.0, run.end.1, run.size];
        if !place.iter().all(|v| v.is_finite()) {
            return;
        }
        let rtl = run.text.chars().any(is_rtl);
        let limit = (0.5 * run.space).clamp(0.1 * run.size, 0.3 * run.size);
        let mut space = false;
        if let Some(last) = &self.last {
            let near = 0.1 * run.size;
            let (dx, dy) = (run.start.0 - last.start.0, run.start.1 - last.start.1);
            if dx.abs() < near && dy.abs() < near && last.text == run.text && !run.text.is_empty() {
                return; // bold made by printing twice
            }
            let (dx, dy) = (run.start.0 - last.end.0, run.start.1 - last.end.1);
            let (ux, uy) = last.direction;
            let along = dx * ux + dy * uy;
            let across = (dy * ux - dx * uy).abs();
            let turned = ux * run.direction.0 + uy * run.direction.1 < 0.9;
            let (small, large) = (last.size.min(run.size), last.size.max(run.size));
            // Words of right-to-left text may be drawn in reading order, each left of the last.
            let back = along < -small && !((rtl || self.rtl) && across < 0.2 * small);
            if turned || across > 0.5 * large || back {
                self.end_line();
            } else if along >= -small {
                let both = [self.line.chars().next_back(), run.text.chars().next()];
                let wide = both.iter().flatten().all(|&c| is_ideograph(c));
                space = along > if wide { 0.8 * run.size } else { limit };
                // The note number in "750\u{b9}" is not another digit.
                let raised = across > 0.15 * large;
                space |= raised && both.iter().all(|c| c.is_some_and(|c| c.is_ascii_digit()));
            }
        }
        if space && !self.line.is_empty() && !self.line.ends_with(' ') && !run.text.starts_with(' ')
        {
            let at = self.placed.last().map_or(0.0, |p| p.right);
            self.push(at, at, " ");
        }
        let mut from = 0;
        for &(to, left, right) in &run.glyphs {
            self.push(left.min(right), left.max(right), &run.text[from..to]);
            from = to;
        }
        self.rtl |= rtl;
        self.gap = self.gap.max(limit);
        self.last = Some(Last {
            start: run.start,
            end: run.end,
            direction: run.direction,
            size: run.size,
            text: run.text.clone(),
        });
    }

    fn push(&mut self, left: f64, right: f64, text: &str) {
        let from = self.line.len();
        for c in text.chars() {
            push_clean(c, &mut self.line);
        }
        let to = self.line.len();
        if to > from {
            self.chars += self.line[from..].chars().count();
            self.placed.push(Placed {
                from,
                to,
                left,
                right,
            });
        }
    }

    fn end_line(&mut self) {
        let line = if self.rtl {
            self.reordered()
        } else {
            std::mem::take(&mut self.line)
        };
        let line = line.trim_end();
        if !line.is_empty() {
            self.out.push_str(line);
            self.out.push('\n');
        }
        self.line.clear();
        self.placed.clear();
        self.rtl = false;
        self.gap = 0.0;
    }

    /// The line in reading order. A page shows Hebrew and Arabic from right to left, so whatever
    /// order the letters were drawn in, they are first sorted by where they stand.
    fn reordered(&mut self) -> String {
        #[derive(PartialEq, Clone, Copy)]
        enum Kind {
            Right,
            Left,
            Digit,
            Other,
        }
        let mut placed = std::mem::take(&mut self.placed);
        placed.sort_by(|a, b| a.left.total_cmp(&b.left));
        let kind = |text: &str| {
            let found = text.chars().find_map(|c| match c {
                c if is_rtl(c) => Some(Kind::Right),
                c if c.is_numeric() => Some(Kind::Digit),
                c if c.is_alphabetic() => Some(Kind::Left),
                _ => None,
            });
            found.unwrap_or(Kind::Other)
        };
        let mut shown: Vec<(&str, Kind)> = Vec::with_capacity(placed.len());
        let mut end: Option<f64> = None;
        for p in &placed {
            let text = &self.line[p.from..p.to];
            let blank = text == " " || shown.last().map_or(true, |s| s.0 == " ");
            if !blank && end.is_some_and(|end| p.left - end > self.gap) {
                shown.push((" ", Kind::Other));
            }
            shown.push((text, kind(text)));
            end = Some(p.right.max(end.unwrap_or(p.right)));
        }
        let count = |k| shown.iter().filter(|s| s.1 == k).count();
        let right_to_left = count(Kind::Right) >= count(Kind::Left);
        // Turns round the stretches between the first and last `inner` letter that no `outer`
        // letter interrupts.
        let turn = |shown: &mut [(&str, Kind)], inner: Kind, outer: Kind| {
            let mut at = 0;
            while at < shown.len() {
                if shown[at].1 != inner {
                    at += 1;
                    continue;
                }
                let stop = shown[at..].iter().position(|s| s.1 == outer);
                let stop = stop.map_or(shown.len(), |n| at + n);
                let last = shown[at..stop].iter().rposition(|s| s.1 == inner);
                let last = at + last.unwrap_or(0);
                shown[at..=last].reverse();
                at = stop.max(last + 1);
            }
        };
        if right_to_left {
            shown.reverse();
            turn(&mut shown, Kind::Left, Kind::Right);
        } else {
            turn(&mut shown, Kind::Right, Kind::Left);
        }
        // Numbers read from left to right inside right-to-left text too.
        let mut left_text = !right_to_left;
        let mut at = 0;
        while at < shown.len() {
            match shown[at].1 {
                Kind::Left => left_text = true,
                Kind::Right => left_text = false,
                Kind::Digit if !left_text => {
                    let mut end = at;
                    while end < shown.len()
                        && (shown[end].1 == Kind::Digit
                            || matches!(shown[end].0, "." | "," | ":" | "/"))
                    {
                        end += 1;
                    }
                    while shown[end - 1].1 != Kind::Digit {
                        end -= 1;
                    }
                    shown[at..end].reverse();
                    at = end;
                    continue;
                }
                _ => {}
            }
            at += 1;
        }
        shown.iter().map(|s| s.0).collect()
    }

    pub fn finish(mut self) -> String {
        self.end_line();
        self.out.truncate(self.out.trim_end().len());
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A string at (x, y) in a 10-point font whose letters are 5 points wide.
    fn run(x: f64, y: f64, text: &str) -> Run {
        let mut end = x;
        let glyphs = text
            .char_indices()
            .map(|(i, c)| {
                end += 5.0;
                (i + c.len_utf8(), end - 5.0, end)
            })
            .collect();
        Run {
            text: text.into(),
            glyphs,
            start: (x, y),
            end: (end, y),
            direction: (1.0, 0.0),
            size: 10.0,
            space: 2.5,
        }
    }

    fn page(runs: &[Run]) -> String {
        let mut layout = Layout::default();
        for r in runs {
            layout.add(r);
        }
        layout.finish()
    }

    #[test]
    fn spaces_and_lines_from_positions() {
        let text = page(&[
            run(0.0, 100.0, "Wo"),
            run(10.3, 100.0, "rld"),  // kerning
            run(29.0, 100.0, "map"),  // a gap of 3.7 points
            run(44.0, 103.0, "2"),    // raised, no gap
            run(0.0, 88.0, "next"),   // a line down
            run(20.0, 91.0, "7"),     // raised, after a letter
            run(25.0, 88.0, "1"),     // and a digit after a digit
            run(200.0, 88.0, "cell"), // far right on the same line
            run(100.0, 88.0, "left"), // drawn backwards
        ]);
        assert_eq!(text, "World map2\nnext7 1 cell\nleft");
    }

    #[test]
    fn printing_twice_reads_once() {
        let bold = [
            run(0.0, 0.0, "Bold"),
            run(0.3, 0.0, "Bold"),
            run(25.0, 0.0, "x"),
        ];
        assert_eq!(page(&bold), "Bold x");
    }

    #[test]
    fn ideographs_stay_together() {
        let text = page(&[
            run(0.0, 0.0, "中"),
            run(7.0, 0.0, "文"),
            run(30.0, 0.0, "字"),
        ]);
        assert_eq!(text, "中文 字");
    }

    #[test]
    fn right_to_left_in_either_drawing_order() {
        // "שלום 123 abc עולם" as it stands on the page, left to right.
        let shown = "םלוע abc 123 םולש";
        assert_eq!(page(&[run(0.0, 0.0, shown)]), "שלום 123 abc עולם");
        // The same two words drawn one after the other, the right one first.
        let words = [run(50.0, 0.0, "םולש"), run(27.0, 0.0, "םלוע")];
        assert_eq!(page(&words), "שלום עולם");
        // One Hebrew word in an English line.
        assert_eq!(
            page(&[run(0.0, 0.0, "the word םולש here")]),
            "the word שלום here"
        );
    }

    #[test]
    fn characters_as_they_read() {
        let mut out = String::new();
        for c in "\u{fb03}\u{a0}\u{ad}\u{0}\u{f0b7}é".chars() {
            push_clean(c, &mut out);
        }
        assert_eq!(out, "ffi -•é");
    }
}
