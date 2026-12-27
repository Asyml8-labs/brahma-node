// SPDX-License-Identifier: AGPL-3.0-only
//! The box the owner types in.

use super::keys::Key;
use super::screen::width_of;

#[derive(Default)]
pub struct Editor {
    text: String,
    /// a byte of `text`, at the start of a character
    at: usize,
    /// what was sent before
    sent: Vec<String>,
    /// the sent text that is shown, and what was typed before it
    back: Option<(usize, String)>,
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn set(&mut self, text: &str) {
        self.text = text.into();
        self.at = text.len();
    }

    /// The text, to be sent. The box is empty after it.
    pub fn take(&mut self) -> String {
        let text = std::mem::take(&mut self.text);
        self.at = 0;
        self.back = None;
        if !text.trim().is_empty() && self.sent.last() != Some(&text) {
            self.sent.push(text.clone());
        }
        text
    }

    /// The word before the cursor: where it starts, and it.
    pub fn word(&self) -> (usize, &str) {
        let before = &self.text[..self.at];
        let start = before.rfind(char::is_whitespace).map_or(0, |n| {
            n + before[n..].chars().next().map_or(0, char::len_utf8)
        });
        (start, &before[start..])
    }

    /// `with` in place of the word before the cursor.
    pub fn complete(&mut self, with: &str) {
        let start = self.word().0;
        self.text.replace_range(start..self.at, with);
        self.at = start + with.len();
    }

    fn insert(&mut self, s: &str) {
        self.text.insert_str(self.at, s);
        self.at += s.len();
    }

    fn left(&self) -> usize {
        let c = self.text[..self.at].chars().next_back();
        self.at - c.map_or(0, char::len_utf8)
    }

    fn right(&self) -> usize {
        let c = self.text[self.at..].chars().next();
        self.at + c.map_or(0, char::len_utf8)
    }

    fn word_left(&self) -> usize {
        let before = self.text[..self.at].trim_end();
        let word = before.trim_end_matches(|c: char| !c.is_whitespace());
        word.len()
    }

    fn word_right(&self) -> usize {
        let rest = self.text[self.at..].trim_start();
        let after = rest.trim_start_matches(|c: char| !c.is_whitespace());
        self.text.len() - after.len()
    }

    /// The start and the end of the cursor's line.
    fn line(&self) -> (usize, usize) {
        let start = self.text[..self.at].rfind('\n').map_or(0, |n| n + 1);
        let end = self.text[self.at..].find('\n');
        (start, end.map_or(self.text.len(), |n| self.at + n))
    }

    /// Another sent text: `up` is an older one.
    fn recall(&mut self, up: bool) {
        let n = self.back.as_ref().map_or(self.sent.len(), |b| b.0);
        let to = if up { n.checked_sub(1) } else { Some(n + 1) };
        let Some(to) = to.filter(|t| *t <= self.sent.len()) else {
            return;
        };
        let typed = match self.back.take() {
            Some((_, typed)) => typed,
            None => self.text.clone(),
        };
        if let Some(text) = self.sent.get(to).cloned() {
            self.set(&text);
            self.back = Some((to, typed));
        } else {
            self.set(&typed);
        }
    }

    /// Whether the key was one for the box.
    pub fn key(&mut self, key: &Key) -> bool {
        let (start, end) = self.line();
        match key {
            Key::Char(c) => self.insert(c.encode_utf8(&mut [0; 4])),
            Key::Newline => self.insert("\n"),
            Key::Paste(s) => self.insert(s),
            Key::Backspace => {
                let to = self.left();
                self.text.replace_range(to..self.at, "");
                self.at = to;
            }
            Key::Delete => self.text.replace_range(self.at..self.right(), ""),
            Key::Left => self.at = self.left(),
            Key::Right => self.at = self.right(),
            Key::WordLeft => self.at = self.word_left(),
            Key::WordRight => self.at = self.word_right(),
            Key::Home | Key::Ctrl('a') => self.at = start,
            Key::End | Key::Ctrl('e') => self.at = end,
            Key::Ctrl('u') => {
                self.text.replace_range(start..self.at, "");
                self.at = start;
            }
            Key::Ctrl('k') => self.text.replace_range(self.at..end, ""),
            Key::Ctrl('w') => {
                let to = self.word_left();
                self.text.replace_range(to..self.at, "");
                self.at = to;
            }
            Key::Up | Key::Down => {
                let up = *key == Key::Up;
                let column = self.text[start..self.at].chars().count();
                // the line above or below, or what was sent before
                let to = if up {
                    start
                        .checked_sub(1)
                        .map(|e| (self.text[..e].rfind('\n').map_or(0, |n| n + 1), e))
                } else {
                    (end < self.text.len()).then(|| {
                        let s = end + 1;
                        (
                            s,
                            self.text[s..].find('\n').map_or(self.text.len(), |n| s + n),
                        )
                    })
                };
                match to {
                    Some((s, e)) => {
                        let line = self.text[s..e].char_indices().nth(column);
                        self.at = line.map_or(e, |(n, _)| s + n);
                    }
                    None => self.recall(up),
                }
            }
            _ => return false,
        }
        true
    }

    /// The text in rows of `w` columns, and the cursor's column and row.
    pub fn rows(&self, w: usize) -> (Vec<String>, (usize, usize)) {
        let (mut rows, mut used, mut cursor) = (vec![String::new()], 0, (0, 0));
        for (n, c) in self.text.char_indices() {
            let wide = if c == '\t' { 1 } else { width_of(c) };
            if used + wide > w && c != '\n' {
                rows.push(String::new());
                used = 0;
            }
            if n == self.at {
                cursor = (used, rows.len() - 1);
            }
            if c == '\n' {
                rows.push(String::new());
                used = 0;
            } else if let Some(row) = rows.last_mut() {
                row.push(if c == '\t' { ' ' } else { c });
                used += wide;
            }
        }
        if self.at == self.text.len() {
            if used >= w {
                rows.push(String::new());
                used = 0;
            }
            cursor = (used, rows.len() - 1);
        }
        (rows, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(e: &mut Editor, keys: &[Key]) {
        for k in keys {
            assert!(e.key(k), "{k:?}");
        }
    }

    #[test]
    fn typing_moving_and_erasing() {
        let mut e = Editor::default();
        typed(&mut e, &[Key::Paste("one two é".into()), Key::Backspace]);
        assert_eq!(e.text(), "one two ");
        typed(&mut e, &[Key::Ctrl('w'), Key::Char('2'), Key::WordLeft]);
        typed(&mut e, &[Key::WordLeft, Key::Delete, Key::Char('O')]);
        assert_eq!(e.text(), "One 2");
        typed(
            &mut e,
            &[Key::End, Key::Newline, Key::Paste("three".into())],
        );
        typed(&mut e, &[Key::Up, Key::Home, Key::Ctrl('k')]);
        assert_eq!(e.text(), "\nthree");
        typed(&mut e, &[Key::Down, Key::End, Key::Ctrl('u'), Key::Left]);
        typed(&mut e, &[Key::Left, Key::WordRight, Key::Right]);
        assert_eq!(e.text(), "\n");
        assert!(!e.key(&Key::Enter));
    }

    #[test]
    fn what_was_sent_comes_back() {
        let mut e = Editor::default();
        for s in ["first", "second", "second", " "] {
            e.set(s);
            assert_eq!(e.take(), s);
        }
        e.set("draft");
        let mut after = |k: Key| {
            e.key(&k);
            e.text().to_string()
        };
        assert_eq!(after(Key::Up), "second");
        assert_eq!(after(Key::Up), "first");
        assert_eq!(after(Key::Up), "first");
        assert_eq!(after(Key::Down), "second");
        assert_eq!(after(Key::Down), "draft");
        assert_eq!(after(Key::Down), "draft");
    }

    #[test]
    fn the_word_at_the_cursor_is_completed() {
        let mut e = Editor::default();
        e.set("look at @ba");
        assert_eq!(e.word(), (8, "@ba"));
        e.complete("src/band.py ");
        assert_eq!(e.text(), "look at src/band.py ");
        assert_eq!(e.word().1, "");
    }

    #[test]
    fn rows_follow_the_width() {
        let mut e = Editor::default();
        assert_eq!(e.rows(4), (vec!["".into()], (0, 0)));
        e.set("abcd界x\ny");
        let (rows, at) = e.rows(4);
        assert_eq!(
            (rows, at),
            (vec!["abcd".into(), "界x".into(), "y".into()], (1, 2))
        );
        e.set("abcd");
        assert_eq!(e.rows(4), (vec!["abcd".into(), "".into()], (0, 1)));
        e.key(&Key::Left);
        assert_eq!(e.rows(4), (vec!["abcd".into()], (3, 0)));
    }
}
