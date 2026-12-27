// SPDX-License-Identifier: AGPL-3.0-only
//! The reply read aloud while it is written (the chat's `speak`):
//! the streamed text is cut into speakable pieces as soon as each one is complete
//! (speak.rs has the splitter), and each piece is synthesized in order by the node's
//! text-to-speech (the senses host, else a LAN member's speech:tts; senses.rs), so the first
//! sentence sounds while the model still writes. Each piece becomes a `speech` event on the
//! chat's stream; a failure ends the speaking with one `speech_error`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use regex::Regex;
use serde_json::{json, Value};
use tokio::sync::mpsc;

/// Synthesizes one piece of text: the tts result ({wav_b64, sr, ms, audio_s, engine, voice}).
pub trait Tts: Send + Sync {
    fn say(&self, text: String) -> BoxFuture<'static, Result<Value, String>>;
}

/// Words a "." does not end a sentence after (tts._ABBREV).
const ABBREV: [&str; 22] = [
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx", "no",
    "fig", "inc", "ltd", "co", "u.s", "u.k", "a.m", "p.m",
];

/// What the code fence becomes when spoken.
pub const CODE_NOTE: &str = "There is code on screen.";

fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1` -> the text between the marks (emphasis out).
fn unemphasize(t: &str) -> String {
    let cs: Vec<char> = t.chars().collect();
    let mut out = String::with_capacity(t.len());
    let mut i = 0;
    'scan: while i < cs.len() {
        for d in ["**", "__", "*", "_"] {
            let d: Vec<char> = d.chars().collect();
            let n = d.len();
            if cs.len() < i + n || cs[i..i + n] != d[..] {
                continue;
            }
            let start = i + n;
            if start >= cs.len() || cs[start].is_whitespace() {
                continue;
            }
            // the shortest group (no line break) that ends on a non-space before the same mark
            let mut j = start + 1;
            while j <= cs.len() && cs[j - 1] != '\n' {
                if !cs[j - 1].is_whitespace() && cs.len() >= j + n && cs[j..j + n] == d[..] {
                    out.extend(&cs[start..j]);
                    i = j + n;
                    continue 'scan;
                }
                j += 1;
            }
        }
        out.push(cs[i]);
        i += 1;
    }
    out
}

/// tts.clean_for_speech: markdown and links out, so they are not read character by character.
pub fn clean_for_speech(text: &str) -> String {
    let re = |p: &str| Regex::new(p).expect("pattern");
    let t = re(r"\[([^\]]+)\]\((?:https?://)?[^)]+\)").replace_all(text, "$1");
    let t = re(r"https?://\S+").replace_all(&t, "a link on screen");
    let t = re(r"`([^`]*)`").replace_all(&t, "$1");
    let t = unemphasize(&t);
    let t = re(r"(?m)^\s{0,3}#{1,6}\s*").replace_all(&t, "");
    let t = re(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+").replace_all(&t, "");
    let t = re(r"[ \t]+").replace_all(&t, " ");
    t.trim().to_string()
}

/// tts.SentenceSplitter: feed streamed text, get back speakable pieces as soon as each one is
/// complete. A piece ends at . ! ? (not after a common abbreviation, an initial or a list number)
/// or at a blank line; the first may end at a clause once it is `first_min` characters long;
/// any is cut at a space at `max_len`. Fenced code is not spoken: one note is said instead.
pub struct Splitter {
    buf: String,
    pub first_min: usize,
    pub max_len: usize,
    pub min_len: usize,
    pieces: usize,
    /// inside fenced code: the length of the run of backticks that opened it (a closing run is
    /// at least as long, so a ``` line inside a ```` block is code)
    fence: Option<usize>,
    code_noted: bool,
}

impl Default for Splitter {
    fn default() -> Splitter {
        Splitter::new(40, 220, 2)
    }
}

/// The first whole run of at least `min` backticks in `s` (byte range). A run that reaches the
/// end of `s` may still grow, so it counts only once it is `last` text: a closing run longer
/// than its opener is still one fence.
fn fence_run(s: &str, min: usize, last: bool) -> Option<std::ops::Range<usize>> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'`' {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && b[i] == b'`' {
            i += 1;
        }
        let at_end = i == b.len();
        if i - start >= min && (!at_end || last) {
            return Some(start..i);
        }
    }
    None
}

/// The byte offset of character `n` of `s`.
fn at(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(i, _)| i)
}

impl Splitter {
    pub fn new(first_min: usize, max_len: usize, min_len: usize) -> Splitter {
        Splitter {
            buf: String::new(),
            first_min,
            max_len: max_len.max(1), // a cut must move forward
            min_len,
            pieces: 0,
            fence: None,
            code_noted: false,
        }
    }

    pub fn feed(&mut self, text: &str) -> Vec<String> {
        self.buf.push_str(text);
        self.drain(false)
    }

    pub fn flush(&mut self) -> Vec<String> {
        self.drain(true)
    }

    /// A piece with any word in it is said: `min_len` only decides where pieces end, so a short
    /// answer ("4", "C++.") is never lost.
    fn emit(&mut self, s: &str, out: &mut Vec<String>) {
        let s = clean_for_speech(s);
        if s.chars().any(word_char) {
            out.push(s);
            self.pieces += 1;
        }
    }

    fn drain(&mut self, last: bool) -> Vec<String> {
        let mut out = Vec::new();
        loop {
            if let Some(open) = self.fence {
                let Some(run) = fence_run(&self.buf, open, last) else {
                    // code is never spoken: keep only a run of backticks at the end, which may
                    // grow into the closing fence, so a long block costs neither rescans nor memory
                    let keep = if last {
                        self.buf.len()
                    } else {
                        self.buf.trim_end_matches('`').len()
                    };
                    self.buf.drain(..keep);
                    return out;
                };
                let rest = &self.buf[run.end..];
                self.buf = rest
                    .split_once('\n')
                    .map(|(_, after)| after.to_string())
                    .unwrap_or_default();
                self.fence = None;
                continue;
            }
            let fence = fence_run(&self.buf, 3, last);
            // a run of backticks at the end may still grow: the text before it waits for it
            let waiting = fence.is_none() && !last && self.buf.ends_with('`');
            let head = match (&fence, waiting) {
                (Some(r), _) => self.buf[..r.start].to_string(),
                (None, true) => self.buf.trim_end_matches('`').to_string(),
                (None, false) => self.buf.clone(),
            };
            if let Some(cut) = self.boundary(&head) {
                let b = at(&head, cut);
                self.emit(&head[..b], &mut out);
                self.buf = self.buf[b..].trim_start().to_string();
                continue;
            }
            if let Some(r) = fence {
                self.emit(&head, &mut out);
                if !self.code_noted {
                    out.push(CODE_NOTE.to_string());
                    self.code_noted = true;
                }
                self.buf = self.buf[r.end..].to_string();
                self.fence = Some(r.len());
                continue;
            }
            if last {
                let b = std::mem::take(&mut self.buf);
                self.emit(&b, &mut out);
            }
            return out;
        }
    }

    /// The character index just past the first complete piece of `s`, or None.
    fn boundary(&self, s: &str) -> Option<usize> {
        let cs: Vec<char> = s.chars().collect();
        let n = cs.len();
        let mut i = 0;
        while i < n {
            let Some((end, punct)) = Self::piece_end(&cs, i) else {
                i += 1;
                continue;
            };
            if end > self.max_len {
                break; // too long to wait for its end: cut at max_len below
            }
            if punct == Some(".".to_string()) && Self::not_an_end(&cs[..i]) {
                i = end;
                continue;
            }
            let piece: String = cs[..end].iter().collect();
            if piece.trim().chars().count() >= self.min_len {
                return Some(end);
            }
            i = end;
        }
        if self.pieces == 0 && n >= self.first_min {
            let lim = n.min(self.max_len);
            let mut last = None;
            for k in 0..lim {
                if ",;:\u{2014}\u{2013}".contains(cs[k]) && k + 1 < lim && cs[k + 1].is_whitespace()
                {
                    last = Some(k + 1);
                }
            }
            if let Some(e) = last.filter(|&e| e >= 20) {
                return Some(e);
            }
        }
        if n >= self.max_len {
            let j = cs[..self.max_len].iter().rposition(|&c| c == ' ');
            return Some(match j {
                Some(j) if j > 0 => j,
                _ => self.max_len,
            });
        }
        None
    }

    /// A match at `i` of `([.!?…]+)["')\]]*(?=\s)|\n\s*\n|\n(?=[ \t]*(?:[-*•]|\d+[.)])\s)`:
    /// (its end, the punctuation when it is the first kind).
    fn piece_end(cs: &[char], i: usize) -> Option<(usize, Option<String>)> {
        let n = cs.len();
        let punct = |c: char| ".!?\u{2026}".contains(c);
        if punct(cs[i]) {
            let mut j = i;
            while j < n && punct(cs[j]) {
                j += 1;
            }
            let p: String = cs[i..j].iter().collect();
            while j < n && "\"')]".contains(cs[j]) {
                j += 1;
            }
            return (j < n && cs[j].is_whitespace()).then_some((j, Some(p)));
        }
        if cs[i] != '\n' {
            return None;
        }
        // a blank line: up to the last line break of the run of white space
        let mut j = i + 1;
        let mut last_nl = None;
        while j < n && cs[j].is_whitespace() {
            if cs[j] == '\n' {
                last_nl = Some(j);
            }
            j += 1;
        }
        if let Some(k) = last_nl {
            return Some((k + 1, None));
        }
        // a line that starts a list item
        let mut j = i + 1;
        while j < n && (cs[j] == ' ' || cs[j] == '\t') {
            j += 1;
        }
        if j < n && "-*\u{2022}".contains(cs[j]) {
            return (j + 1 < n && cs[j + 1].is_whitespace()).then_some((i + 1, None));
        }
        let d = j;
        while j < n && cs[j].is_ascii_digit() {
            j += 1;
        }
        if j > d
            && j < n
            && (cs[j] == '.' || cs[j] == ')')
            && j + 1 < n
            && cs[j + 1].is_whitespace()
        {
            return Some((i + 1, None));
        }
        None
    }

    /// A "." after "Dr", an initial ("J"), or a list number at the start of a line ("1").
    fn not_an_end(before: &[char]) -> bool {
        let b = match before.last() {
            Some('\n') => &before[..before.len() - 1],
            _ => before,
        };
        let k = b
            .iter()
            .rposition(|&c| !(word_char(c) || c == '.'))
            .map_or(0, |k| k + 1);
        let w: String = b[k..].iter().collect::<String>().to_lowercase();
        if ABBREV.contains(&w.as_str()) {
            return true;
        }
        let wc: Vec<char> = w.chars().collect();
        if wc.len() == 1 && wc[0].is_ascii_lowercase() {
            return true;
        }
        if wc.is_empty() || !wc.iter().all(|c| c.is_ascii_digit()) {
            return false;
        }
        // the digits begin their line, after spaces or tabs at most
        let d = b
            .iter()
            .rposition(|c| !c.is_ascii_digit())
            .map_or(0, |k| k + 1);
        let s = b[..d]
            .iter()
            .rposition(|&c| c != ' ' && c != '\t')
            .map_or(0, |k| k + 1);
        s == 0 || b[s - 1] == '\n'
    }
}

/// One reply's speaking: pieces go to the synthesis task in order; its events come back.
pub struct Speaker {
    split: Splitter,
    jobs: Option<mpsc::UnboundedSender<String>>,
    events: mpsc::UnboundedReceiver<Value>,
    cancel: Arc<AtomicBool>,
}

impl Speaker {
    /// Starts the synthesis task (on the current runtime). `t_ms` counts from here.
    pub fn start(tts: Arc<dyn Tts>) -> Speaker {
        let (jobs, mut rx) = mpsc::unbounded_channel::<String>();
        let (tx, events) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let t0 = Instant::now();
        tokio::spawn(async move {
            let mut seq = 0u64;
            while let Some(text) = rx.recv().await {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let r = tts.say(text.clone()).await;
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let r = r.and_then(|r| {
                    for k in ["wav_b64", "sr"] {
                        if r.get(k).is_none() {
                            return Err(format!("KeyError: '{k}'"));
                        }
                    }
                    Ok(r)
                });
                let ev = match r {
                    Ok(r) => {
                        let g = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
                        let t_ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
                        json!({"type": "speech", "seq": seq, "text": text, "wav_b64": g("wav_b64"),
                               "sr": g("sr"), "ms": g("ms"), "audio_s": g("audio_s"),
                               "engine": g("engine"), "voice": g("voice"), "t_ms": t_ms})
                    }
                    Err(e) => {
                        let _ = tx.send(json!({"type": "speech_error", "error": e}));
                        return;
                    }
                };
                if tx.send(ev).is_err() {
                    return;
                }
                seq += 1;
            }
        });
        Speaker {
            split: Splitter::default(),
            jobs: Some(jobs),
            events,
            cancel,
        }
    }

    fn put(&self, pieces: Vec<String>) {
        if let Some(j) = &self.jobs {
            for p in pieces {
                let _ = j.send(p);
            }
        }
    }

    /// A token's text.
    pub fn feed(&mut self, text: &str) {
        let p = self.split.feed(text);
        self.put(p);
    }

    /// The reply ended: what is left is spoken, then the events end.
    pub fn finish(&mut self) {
        let p = self.split.flush();
        self.put(p);
        self.jobs = None;
    }

    /// The next `speech` or `speech_error` event; None once the speaking is over.
    pub async fn next(&mut self) -> Option<Value> {
        self.events.recv().await
    }
}

impl Drop for Speaker {
    /// The page went: nothing more is synthesized.
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_tokens(sp: &mut Splitter, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let cs: Vec<char> = text.chars().collect();
        for ch in cs.chunks(3) {
            out.extend(sp.feed(&ch.iter().collect::<String>()));
        }
        out.extend(sp.flush());
        out
    }

    #[test]
    fn markdown_and_links_are_not_read_aloud() {
        assert_eq!(
            clean_for_speech("See **this** [doc](https://x.y/z) or https://a.b/c `x` _it_"),
            "See this doc or a link on screen x it"
        );
        assert_eq!(
            clean_for_speech("## Title\n- one\n2. two"),
            "Title\none\ntwo"
        );
        assert_eq!(clean_for_speech("a * b * c"), "a * b * c");
    }

    // ported from tests/test_voice.py (SentenceSplitter)
    #[test]
    fn each_sentence_comes_as_soon_as_it_ends() {
        let mut sp = Splitter::default();
        assert!(sp.feed("Hello there").is_empty());
        assert_eq!(sp.feed(". How are"), vec!["Hello there."]);
        assert_eq!(sp.feed(" you? I am"), vec!["How are you?"]);
        assert_eq!(sp.flush(), vec!["I am"]);
    }

    #[test]
    fn short_answers_are_said_and_a_zero_cap_still_ends() {
        let mut sp = Splitter::default();
        assert!(sp.feed("4").is_empty());
        assert_eq!(sp.flush(), vec!["4"]);
        assert_eq!(
            feed_tokens(&mut Splitter::default(), "Yes. C++. "),
            vec!["Yes.", "C++."]
        );
        assert_eq!(
            feed_tokens(&mut Splitter::default(), "... `` **"),
            Vec::<String>::new()
        );
        let out = feed_tokens(&mut Splitter::new(40, 0, 2), "hello");
        assert_eq!(out.concat(), "hello");
    }

    #[test]
    fn abbreviations_numbers_and_initials_stay_together() {
        let out = feed_tokens(
            &mut Splitter::new(1000, 220, 2),
            "Dr. Smith paid $3.50 at 5 p.m. today, e.g. for J. R. R. Tolkien's book. Done.",
        );
        assert_eq!(
            out,
            vec![
                "Dr. Smith paid $3.50 at 5 p.m. today, e.g. for J. R. R. Tolkien's book.",
                "Done."
            ]
        );
    }

    #[test]
    fn the_first_piece_can_end_at_a_clause_and_long_text_is_cut() {
        let mut sp = Splitter::new(40, 220, 2);
        let out = sp.feed("Well, this is a fairly long opening clause, and then it goes on");
        assert_eq!(out, vec!["Well, this is a fairly long opening clause,"]);
        let long = "word ".repeat(60);
        let out = feed_tokens(&mut Splitter::new(40, 100, 2), &long);
        assert!(out.len() >= 2 && out.iter().all(|p| p.chars().count() <= 100));
    }

    #[test]
    fn a_sentence_needs_white_space_after_its_mark() {
        let mut sp = Splitter::default();
        assert_eq!(
            sp.feed("The capital of Australia is Canberra. It was"),
            vec!["The capital of Australia is Canberra."]
        );
        assert!(sp.feed(" chosen in 1908 as a compromise!").is_empty());
        assert_eq!(
            sp.feed(" Next"),
            vec!["It was chosen in 1908 as a compromise!"]
        );
        assert_eq!(sp.flush(), vec!["Next"]);
        let first = Splitter::new(40, 220, 2)
            .feed("Well, there are several things to consider here, and the first one is");
        assert!(first[0].ends_with(',') && first[0].chars().count() >= 20);
        let out = feed_tokens(&mut Splitter::new(40, 100, 2), &"word ".repeat(80));
        assert!(out.len() >= 4 && out.iter().all(|p| p.chars().count() <= 100));
    }

    #[test]
    fn code_and_markdown_are_not_read() {
        let text = "Here is the function:\n```python\ndef f():\n    return 1. \n```\nCall **f** with `x`. See https://x.org/a.";
        let out = feed_tokens(&mut Splitter::default(), text);
        assert!(out.iter().any(|p| p == CODE_NOTE));
        assert!(!out
            .iter()
            .any(|p| p.contains("def f") || p.contains("return")));
        assert!(out.iter().any(|p| p == "Call f with x."));
        assert!(out.iter().any(|p| p.contains("a link on screen")));
        assert_eq!(
            clean_for_speech("## Title\n- one\n- two [docs](http://a.b)"),
            "Title\none\ntwo docs"
        );
    }

    #[test]
    fn code_is_noted_once_and_not_read() {
        let text = "Here it is:\n```python\nprint('x')\n```\nAnd more:\n```\ny\n```\nDone now.";
        let out = feed_tokens(&mut Splitter::default(), text);
        assert_eq!(
            out,
            vec!["Here it is:", CODE_NOTE, "And more:", "Done now."]
        );
        let out = feed_tokens(
            &mut Splitter::default(),
            "1. First thing\n2. Second thing\n",
        );
        assert_eq!(out, vec!["First thing", "Second thing"]);
    }

    #[test]
    fn no_piece_is_longer_than_max_len() {
        let mut sp = Splitter::new(40, 10, 2);
        let mut out = sp.feed("hello world. Next");
        out.extend(sp.flush());
        assert_eq!(out, vec!["hello", "world.", "Next"]);
        assert!(out.iter().all(|p| p.chars().count() <= 10));
    }

    #[test]
    fn a_longer_fence_holds_a_shorter_one_as_code() {
        let text = "````\n```\nx=1\n```\n````\nDone.";
        let mut sp = Splitter::default();
        let mut out = sp.feed(text);
        out.extend(sp.flush());
        assert_eq!(out, vec![CODE_NOTE, "Done."]);
        // the same streamed a few characters at a time: a run of backticks split across feeds
        assert_eq!(
            feed_tokens(&mut Splitter::default(), text),
            vec![CODE_NOTE, "Done."]
        );
        assert_eq!(
            feed_tokens(&mut Splitter::default(), "Say `x` here. Then ``y``."),
            vec!["Say x here.", "Then y."]
        );
        // a closing run longer than its opener is one fence, wherever the feeds split it
        let text = "````\ncode\n```````\nDone.";
        for cut in 0..=text.len() {
            let mut sp = Splitter::default();
            let mut out = sp.feed(&text[..cut]);
            out.extend(sp.feed(&text[cut..]));
            out.extend(sp.flush());
            assert_eq!(out, vec![CODE_NOTE, "Done."], "cut at {cut}");
        }
    }

    #[test]
    fn a_long_code_block_keeps_the_buffer_small() {
        let mut s = Splitter::default();
        let mut out = s.feed("Look:\n```rust\n");
        for _ in 0..65_536 {
            out.extend(s.feed("x;é"));
            assert!(s.buf.len() <= 4, "{}", s.buf.len());
        }
        // a closing fence split across two feeds still ends the block
        out.extend(s.feed("`"));
        out.extend(s.feed("``\nAfter the code, one more line."));
        out.extend(s.flush());
        assert_eq!(
            out,
            vec!["Look:", CODE_NOTE, "After the code, one more line."]
        );
    }
}
