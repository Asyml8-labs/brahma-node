// SPDX-License-Identifier: AGPL-3.0-only
//! Patterns written for Oniguruma (Ruby syntax, what `tokenizers` compiles them with) rewritten
//! for the `regex` crate, which matches the same leftmost-first way but has no look-around.
//!
//! Differences handled:
//!   - `^` and `$` are line anchors in Ruby syntax: `(?m:^)`, `(?m:$)`; `(?m)` means dot-all: `(?s)`.
//!   - `\w` follows Oniguruma's Unicode word class (letters, marks, numbers, connector
//!     punctuation); `\h`/`\H` are hex digits; `\e` is escape; `\p{^X}` is `\P{X}`.
//!   - inside a class, `--` and `~~` are literal (the regex crate reads them as set operations).
//!   - the pair `\s+(?!\S)|\s+` as top-level alternatives: a run of whitespace that is followed by
//!     something else gives its last character to what follows. It becomes `\s+`, and the caller
//!     gives that character back (see `Splitter`). Any other look-around, atomic group, possessive
//!     quantifier, back-reference, word boundary, `\Z`, `\G`, `\K`, `\R`, `\X` or POSIX bracket
//!     is refused: the result could differ from `tokenizers`.

use regex::Regex;

pub struct Translated {
    /// The pattern for the regex crate.
    pub regex: String,
    /// The alternatives before the whitespace pair, when there was one (maybe empty).
    pub before_ws: Option<String>,
}

// Oniguruma's \w is the regex crate's Unicode word class without the two join controls and
// with the Latin-1 superscripts and fractions (checked code point by code point in
// tests/tokenizer_hf.rs). Written as class items, so it can go inside another class.
const WORD: &str = r"[\w&&[^\x{200C}\x{200D}]]\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}";
const WS_LOOKAHEAD: &str = r"\s+(?!\S)";
const WS_PLAIN: &str = r"\s+";

fn refuse(what: &str) -> String {
    format!("{what} has no exact equivalent in the regex crate")
}

/// Rewrites `pattern`. With `pair`, the `\s+(?!\S)|\s+` pair is allowed at the top level.
pub fn translate(pattern: &str, pair: bool) -> Result<Translated, String> {
    // top-level alternatives of the original text
    let alts = split_top(pattern)?;
    let mut out_alts = Vec::with_capacity(alts.len());
    let mut before_ws = None;
    let mut i = 0;
    while i < alts.len() {
        if pair
            && before_ws.is_none()
            && alts[i] == WS_LOOKAHEAD
            && alts.get(i + 1).is_some_and(|a| *a == WS_PLAIN)
        {
            let before: Vec<&String> = out_alts.iter().collect();
            before_ws = Some(
                before
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
            out_alts.push(WS_PLAIN.to_string());
            i += 2;
            continue;
        }
        out_alts.push(rewrite(alts[i])?);
        i += 1;
    }
    Ok(Translated {
        regex: out_alts.join("|"),
        before_ws,
    })
}

/// Splits at `|` outside groups and classes.
fn split_top(p: &str) -> Result<Vec<&str>, String> {
    let b = p.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut class = 0i32;
    let mut start = 0;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'[' => class += 1,
            b']' if class > 0 => class -= 1,
            b'(' if class == 0 => depth += 1,
            b')' if class == 0 => depth -= 1,
            b'|' if class == 0 && depth == 0 => {
                out.push(&p[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 || class != 0 {
        return Err("unbalanced pattern".into());
    }
    out.push(&p[start..]);
    Ok(out)
}

/// Copies an escape sequence starting at `chars[i]` (the backslash), rewritten; returns the
/// index after it.
fn escape(chars: &[char], i: usize, in_class: bool, out: &mut String) -> Result<usize, String> {
    let Some(&c) = chars.get(i + 1) else {
        return Err("pattern ends with a backslash".into());
    };
    let mut j = i + 2;
    match c {
        'w' if in_class => out.push_str(WORD),
        'w' => out.push_str(&format!("[{WORD}]")),
        'W' if in_class => return Err(refuse(r"\W inside a class")),
        'W' => out.push_str(&format!("[^{WORD}]")),
        'b' if in_class => out.push_str(r"\x08"),
        'b' | 'B' => return Err(refuse(r"a word boundary (Oniguruma's word class differs)")),
        'h' if in_class => out.push_str("0-9a-fA-F"),
        'h' => out.push_str("[0-9a-fA-F]"),
        'H' if in_class => return Err(refuse(r"\H inside a class")),
        'H' => out.push_str("[^0-9a-fA-F]"),
        'e' => out.push_str(r"\x1B"),
        's' | 'S' | 'd' | 'D' | 'n' | 'r' | 't' | 'f' | 'v' | 'a' | 'A' | 'z' => {
            out.push('\\');
            out.push(c);
        }
        'p' | 'P' => {
            // \p{..}, \p{^..}, or \pL
            let neg_upper = c == 'P';
            if chars.get(j) == Some(&'{') {
                let close = chars[j..]
                    .iter()
                    .position(|&x| x == '}')
                    .ok_or("unclosed \\p{")?;
                let name: String = chars[j + 1..j + close].iter().collect();
                let (neg, name) = match name.strip_prefix('^') {
                    Some(n) => (!neg_upper, n.to_string()),
                    None => (neg_upper, name),
                };
                out.push_str(if neg { r"\P{" } else { r"\p{" });
                out.push_str(&name);
                out.push('}');
                j += close + 1;
            } else if let Some(&n) = chars.get(j) {
                out.push('\\');
                out.push(c);
                out.push(n);
                j += 1;
            } else {
                return Err("bad \\p".into());
            }
        }
        'x' => {
            out.push_str("\\x");
            if chars.get(j) == Some(&'{') {
                let close = chars[j..]
                    .iter()
                    .position(|&x| x == '}')
                    .ok_or("unclosed \\x{")?;
                out.extend(&chars[j..=j + close]);
                j += close + 1;
            } else {
                let hex: String = chars[j..]
                    .iter()
                    .take(2)
                    .take_while(|c| c.is_ascii_hexdigit())
                    .collect();
                if hex.is_empty() {
                    return Err("bad \\x".into());
                }
                out.push_str(&format!("{{{hex}}}"));
                j += hex.len();
            }
        }
        'u' => {
            let hex: String = chars[j..]
                .iter()
                .take(4)
                .take_while(|c| c.is_ascii_hexdigit())
                .collect();
            if hex.len() != 4 {
                return Err("bad \\u escape".into());
            }
            out.push_str(&format!("\\x{{{hex}}}"));
            j += 4;
        }
        '0'..='9' => return Err(refuse("a back-reference or octal escape")),
        'k' | 'g' => return Err(refuse("a back-reference or subroutine call")),
        'Z' | 'G' | 'K' | 'R' | 'X' | 'N' | 'O' | 'y' | 'Y' => {
            return Err(refuse(&format!("\\{c}")))
        }
        c if c.is_ascii_alphanumeric() => return Err(refuse(&format!("\\{c}"))),
        c if c.is_ascii() => {
            out.push('\\');
            out.push(c);
        }
        c => out.push_str(&regex::escape(&c.to_string())),
    }
    Ok(j)
}

/// Rewrites one alternative (or any sub-pattern).
fn rewrite(p: &str) -> Result<String, String> {
    let chars: Vec<char> = p.chars().collect();
    let mut out = String::with_capacity(p.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' => i = escape(&chars, i, false, &mut out)?,
            '[' => i = class(&chars, i, &mut out)?,
            '(' => {
                if chars.get(i + 1) == Some(&'?') {
                    let rest: String = chars[i + 2..].iter().take(3).collect();
                    if rest.starts_with('=')
                        || rest.starts_with('!')
                        || rest.starts_with("<=")
                        || rest.starts_with("<!")
                    {
                        return Err(refuse(&format!("look-around in {p:?}")));
                    }
                    if rest.starts_with('>') || rest.starts_with('~') {
                        return Err(refuse("an atomic or absent group"));
                    }
                    if rest.starts_with('#') {
                        return Err(refuse("a comment group"));
                    }
                    if rest.starts_with(':') || rest.starts_with('<') || rest.starts_with('P') {
                        out.push_str("(?");
                        i += 2;
                        continue;
                    }
                    // inline flags: (?imx-imx) or (?imx-imx:
                    let mut j = i + 2;
                    let mut flags = String::new();
                    while j < chars.len() && chars[j] != ')' && chars[j] != ':' {
                        match chars[j] {
                            'i' | 'x' | '-' => flags.push(chars[j]),
                            'm' => flags.push('s'),
                            f => return Err(refuse(&format!("the inline flag {f:?}"))),
                        }
                        j += 1;
                    }
                    if j >= chars.len() {
                        return Err("unclosed group".into());
                    }
                    out.push_str("(?");
                    out.push_str(&flags);
                    out.push(chars[j]);
                    i = j + 1;
                } else {
                    out.push('(');
                    i += 1;
                }
            }
            '^' => {
                out.push_str("(?m:^)");
                i += 1;
            }
            '$' => {
                out.push_str("(?m:$)");
                i += 1;
            }
            '*' | '+' | '?' | '}' => {
                out.push(c);
                i += 1;
                if chars.get(i) == Some(&'+') {
                    return Err(refuse("a possessive quantifier"));
                }
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Copies a character class starting at `chars[i]` (the `[`); returns the index after it.
fn class(chars: &[char], i: usize, out: &mut String) -> Result<usize, String> {
    out.push('[');
    let mut j = i + 1;
    if chars.get(j) == Some(&'^') {
        out.push('^');
        j += 1;
    }
    let mut first = true;
    while j < chars.len() {
        let c = chars[j];
        match c {
            ']' if !first => {
                out.push(']');
                return Ok(j + 1);
            }
            ']' => {
                out.push_str(r"\]");
                j += 1;
            }
            '\\' => j = escape(chars, j, true, out)?,
            '[' if chars.get(j + 1) == Some(&':') => {
                return Err(refuse("a POSIX bracket class"));
            }
            '[' => j = class(chars, j, out)?,
            '-' if chars.get(j + 1) == Some(&'-') => {
                out.push_str(r"\-\-");
                j += 2;
            }
            '~' if chars.get(j + 1) == Some(&'~') => {
                out.push_str(r"\~\~");
                j += 2;
            }
            '&' if chars.get(j + 1) == Some(&'&') => {
                out.push_str("&&");
                j += 2;
            }
            c => {
                out.push(c);
                j += 1;
            }
        }
        first = false;
    }
    Err("unclosed character class".into())
}

/// A compiled split pattern, with the whitespace look-ahead done by hand.
pub struct Splitter {
    re: Regex,
    before_ws: Option<Option<Regex>>,
}

impl Splitter {
    pub fn new(pattern: &str) -> Result<Splitter, String> {
        let t = translate(pattern, true)?;
        let re = Regex::new(&t.regex).map_err(|e| e.to_string())?;
        let before_ws = match t.before_ws {
            None => None,
            Some(b) if b.is_empty() => Some(None),
            Some(b) => Some(Some(
                Regex::new(&format!("^(?:{b})")).map_err(|e| e.to_string())?,
            )),
        };
        Ok(Splitter { re, before_ws })
    }

    pub fn literal(s: &str) -> Splitter {
        Splitter {
            re: Regex::new(&regex::escape(s)).unwrap(),
            before_ws: None,
        }
    }

    /// The matches in `text`, as Oniguruma finds them.
    pub fn find_iter(&self, text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        let mut last_end: Option<usize> = None;
        while at <= text.len() {
            let Some(m) = self.re.find_at(text, at) else {
                break;
            };
            let (s, mut e) = (m.start(), m.end());
            if s == e && last_end == Some(e) {
                // no empty match right after the previous one: move on a character
                match text[at..].chars().next() {
                    Some(c) => {
                        at += c.len_utf8();
                        continue;
                    }
                    None => break,
                }
            }
            if let Some(before) = &self.before_ws {
                e = self.lookahead_end(text, s, e, before.as_ref());
            }
            out.push((s, e));
            last_end = Some(e);
            at = if e > s {
                e
            } else {
                match text[e..].chars().next() {
                    Some(c) => e + c.len_utf8(),
                    None => text.len() + 1,
                }
            };
            if s == e && at > text.len() {
                break;
            }
        }
        out
    }

    /// Where `\s+(?!\S)|\s+` would have stopped a match that the plain `\s+` took to `e`.
    fn lookahead_end(&self, text: &str, s: usize, e: usize, before: Option<&Regex>) -> usize {
        if e >= text.len() {
            return e;
        }
        let m = &text[s..e];
        if !m.chars().all(char::is_whitespace) {
            return e;
        }
        let next_ws = text[e..].chars().next().is_some_and(char::is_whitespace);
        if next_ws {
            return e; // not the whole run: an earlier alternative stopped it
        }
        if before.is_some_and(|b| b.is_match(&text[s..])) {
            return e;
        }
        let last = m.chars().next_back().unwrap();
        if m.len() > last.len_utf8() {
            e - last.len_utf8()
        } else {
            e
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(p: &str, t: &str) -> Vec<String> {
        let s = Splitter::new(p).unwrap();
        s.find_iter(t)
            .into_iter()
            .map(|(a, b)| t[a..b].to_string())
            .collect()
    }

    #[test]
    fn whitespace_pair() {
        let gpt2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        assert_eq!(split(gpt2, "a   b  "), ["a", "  ", " b", "  "]);
        assert_eq!(split(gpt2, "a b"), ["a", " b"]);
        assert!(translate(r"a(?=b)", true).is_err());
        assert!(translate(r"\s+(?!\S)", true).is_err());
    }
}
