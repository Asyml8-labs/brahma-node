// SPDX-License-Identifier: AGPL-3.0-only
//! Keys from what a terminal sends.

use std::time::{Duration, Instant};

/// An Esc is the key alone when nothing follows it for this long.
const ESC: Duration = Duration::from_millis(40);

#[derive(Debug, Clone, PartialEq)]
pub enum Key {
    Char(char),
    Enter,
    /// a new line in the text: Alt+Enter, Shift+Enter where the terminal tells it apart, Ctrl+J
    Newline,
    Tab,
    BackTab,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    WordLeft,
    WordRight,
    Home,
    End,
    PageUp,
    PageDown,
    Esc,
    Ctrl(char),
    Paste(String),
    /// lines up (negative: down)
    Wheel(i32),
}

const PASTE_END: &[u8] = b"\x1b[201~";

/// Bytes not read as keys yet.
#[derive(Default)]
pub struct Parser {
    buf: Vec<u8>,
    fed: Option<Instant>,
}

impl Parser {
    /// The keys in `bytes`. A sequence cut in the middle waits for its rest.
    pub fn feed(&mut self, bytes: &[u8], now: Instant) -> Vec<Key> {
        self.buf.extend_from_slice(bytes);
        self.fed = Some(now);
        let mut keys = Vec::new();
        while let Some((key, n)) = next(&self.buf) {
            self.buf.drain(..n);
            keys.extend(key);
        }
        keys
    }

    /// How long an Esc still waits, when one does: it is the key, unless more comes at once.
    pub fn waits(&self, now: Instant) -> Option<Duration> {
        let fed = self.fed.filter(|_| self.buf == b"\x1b")?;
        Some(ESC.saturating_sub(now - fed))
    }

    /// The Esc that waited long enough.
    pub fn due(&mut self, now: Instant) -> Option<Key> {
        self.waits(now).filter(Duration::is_zero)?;
        self.buf.clear();
        Some(Key::Esc)
    }
}

/// The first key of `b` (None: bytes that mean nothing here) and its length.
fn next(b: &[u8]) -> Option<(Option<Key>, usize)> {
    let first = *b.first()?;
    let one = |k| Some((Some(k), 1));
    match first {
        b'\r' => one(Key::Enter),
        b'\n' => one(Key::Newline),
        b'\t' => one(Key::Tab),
        0x7f | 0x08 => one(Key::Backspace),
        0x1b => escape(b),
        0 => Some((None, 1)),
        c @ 1..0x1b => one(Key::Ctrl(char::from(c + b'a' - 1))),
        0x1c..0x20 => Some((None, 1)),
        _ => {
            let n = match first {
                0..0x80 => 1,
                0xc2..0xe0 => 2,
                0xe0..0xf0 => 3,
                0xf0..0xf5 => 4,
                _ => return Some((None, 1)),
            };
            if b.len() < n {
                return None;
            }
            match std::str::from_utf8(&b[..n]) {
                Ok(s) => Some((s.chars().next().map(Key::Char), n)),
                Err(_) => Some((None, 1)),
            }
        }
    }
}

fn escape(b: &[u8]) -> Option<(Option<Key>, usize)> {
    match *b.get(1)? {
        b'[' => sequence(b),
        b'O' => {
            let key = match *b.get(2)? {
                b'A' => Some(Key::Up),
                b'B' => Some(Key::Down),
                b'C' => Some(Key::Right),
                b'D' => Some(Key::Left),
                b'H' => Some(Key::Home),
                b'F' => Some(Key::End),
                b'M' => Some(Key::Enter),
                _ => None,
            };
            Some((key, 3))
        }
        b'\r' | b'\n' => Some((Some(Key::Newline), 2)),
        b'b' => Some((Some(Key::WordLeft), 2)),
        b'f' => Some((Some(Key::WordRight), 2)),
        0x7f | 0x08 => Some((Some(Key::Ctrl('w')), 2)),
        0x1b => Some((Some(Key::Esc), 1)),
        _ => Some((None, 2)),
    }
}

/// `ESC [ numbers letter`.
fn sequence(b: &[u8]) -> Option<(Option<Key>, usize)> {
    let end = 2 + b[2..].iter().position(|c| (0x40..=0x7e).contains(c))?;
    let args = std::str::from_utf8(&b[2..end]).unwrap_or("");
    let done = end + 1;
    if b[end] == b'~' && args == "200" {
        let len = b[done..]
            .windows(PASTE_END.len())
            .position(|w| w == PASTE_END)?;
        let text = String::from_utf8_lossy(&b[done..done + len]);
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        return Some((Some(Key::Paste(text)), done + len + PASTE_END.len()));
    }
    if let Some(mouse) = args.strip_prefix('<') {
        let key = match mouse.split(';').next() {
            Some("64") => Some(Key::Wheel(3)),
            Some("65") => Some(Key::Wheel(-3)),
            _ => None,
        };
        return Some((key, done));
    }
    let nums: Vec<u32> = args.split(';').filter_map(|n| n.parse().ok()).collect();
    // 1 + Shift 1, Alt 2, Ctrl 4
    let held = nums.get(1).map_or(0, |m| m.saturating_sub(1));
    let word = held & 6 != 0;
    let key = match (b[end], nums.first()) {
        (b'A', _) => Some(Key::Up),
        (b'B', _) => Some(Key::Down),
        (b'C', _) if word => Some(Key::WordRight),
        (b'D', _) if word => Some(Key::WordLeft),
        (b'C', _) => Some(Key::Right),
        (b'D', _) => Some(Key::Left),
        (b'H', _) | (b'~', Some(1 | 7)) => Some(Key::Home),
        (b'F', _) | (b'~', Some(4 | 8)) => Some(Key::End),
        (b'Z', _) => Some(Key::BackTab),
        (b'~', Some(3)) => Some(Key::Delete),
        (b'~', Some(5)) => Some(Key::PageUp),
        (b'~', Some(6)) => Some(Key::PageDown),
        (b'u', Some(13)) => Some(if held > 0 { Key::Newline } else { Key::Enter }),
        (b'~', Some(27)) if nums.get(2) == Some(&13) => Some(Key::Newline),
        _ => None,
    };
    Some((key, done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Key::*;

    fn keys(s: &str) -> Vec<Key> {
        Parser::default().feed(s.as_bytes(), Instant::now())
    }

    #[test]
    fn what_terminals_send() {
        assert_eq!(keys("aé界😀"), ['a', 'é', '界', '😀'].map(Char));
        assert_eq!(
            keys("\r\n\t\x7f\x03\x1b\r"),
            [Enter, Newline, Tab, Backspace, Ctrl('c'), Newline]
        );
        assert_eq!(
            keys("\x1b[A\x1bOB\x1b[1;5C\x1bb\x1b[Z\x1b[3~\x1b[6~"),
            [Up, Down, WordRight, WordLeft, BackTab, Delete, PageDown]
        );
        assert_eq!(
            keys("\x1b[13;2u\x1b[27;2;13~\x1b[13u"),
            [Newline, Newline, Enter]
        );
        assert_eq!(
            keys("\x1b[<64;10;5M\x1b[<65;1;1M\x1b[<0;1;1M\x1b[99Xz"),
            [Wheel(3), Wheel(-3), Char('z')]
        );
    }

    #[test]
    fn a_paste_is_one_key_and_sends_nothing() {
        let got = keys("\x1b[200~one\r\ntwo\x1b[A\x1b[201~x");
        assert_eq!(got, [Paste("one\ntwo\x1b[A".into()), Char('x')]);
    }

    #[test]
    fn a_cut_sequence_waits_and_a_lone_esc_is_the_key() {
        let (mut p, now) = (Parser::default(), Instant::now());
        assert_eq!(p.feed(b"\x1b", now), []);
        assert_eq!(p.waits(now), Some(ESC));
        assert_eq!(p.feed(b"[A\xc3", now), [Up]);
        assert_eq!(p.waits(now), None);
        assert_eq!(p.feed(b"\xa9", now), [Char('é')]);
        p.feed(b"\x1b", now);
        assert_eq!(p.due(now + ESC / 2), None);
        assert_eq!(p.due(now + ESC), Some(Esc));
        assert_eq!(p.due(now + ESC), None);
    }
}
