// SPDX-License-Identifier: AGPL-3.0-only
//! Template text to tokens, as Jinja2's lexer with trim_blocks and lstrip_blocks: newlines
//! normalized and one trailing newline dropped, `-`/`+` whitespace control, raw blocks, and
//! braces balanced inside tags so `}}` closes only at depth zero.

use crate::{err, Result};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tok {
    Data(String),
    VarBegin,
    VarEnd,
    BlockBegin,
    BlockEnd,
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub tok: Tok,
    pub line: usize,
}

const OPS: [&str; 25] = [
    "//", "**", "==", "!=", ">=", "<=", "+", "-", "/", "*", "%", "~", "[", "]", "(", ")", "{", "}",
    ">", "<", "=", ".", ":", "|", ",",
];

/// Python's str.isspace (what `\s` matches in a str pattern).
pub(crate) fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn trim_end_py(s: &str) -> &str {
    s.trim_end_matches(py_space)
}

fn skip_ws(s: &str, mut i: usize) -> usize {
    while let Some(c) = s[i..].chars().next() {
        if !py_space(c) {
            break;
        }
        i += c.len_utf8();
    }
    i
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    out: Vec<Token>,
    line_starting: bool,
    line: usize,
    line_pos: usize,
}

pub(crate) fn tokenize(source: &str) -> Result<Vec<Token>> {
    let mut src = source.replace("\r\n", "\n").replace('\r', "\n");
    if src.ends_with('\n') {
        src.pop();
    }
    let mut lx = Lexer {
        src: &src,
        pos: 0,
        out: Vec::new(),
        line_starting: true,
        line: 1,
        line_pos: 0,
    };
    lx.run()?;
    Ok(lx.out)
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Var,
    Block,
    Comment,
    Raw,
}

impl<'a> Lexer<'a> {
    fn line(&mut self) -> usize {
        if self.pos > self.line_pos {
            self.line += self.src.as_bytes()[self.line_pos..self.pos]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            self.line_pos = self.pos;
        }
        self.line
    }

    fn push(&mut self, tok: Tok) {
        let line = self.line();
        self.out.push(Token { tok, line });
    }

    fn push_data(&mut self, text: &str) {
        if !text.is_empty() {
            let line = self.line();
            self.out.push(Token {
                tok: Tok::Data(text.to_string()),
                line,
            });
        }
    }

    /// The text before a tag, after `-` and lstrip_blocks.
    fn strip_before<'t>(&self, text: &'t str, sign: Option<char>, kind: Kind) -> &'t str {
        if sign == Some('-') {
            return trim_end_py(text);
        }
        if sign != Some('+') && kind != Kind::Var {
            let l_pos = text.rfind('\n').map_or(0, |i| i + 1);
            if l_pos > 0 || self.line_starting {
                let tail = &text[l_pos..];
                if !tail.is_empty() && tail.chars().all(py_space) {
                    return &text[..l_pos];
                }
            }
        }
        text
    }

    /// `{%(-|+)?\s*raw\s*(-%}\s*|%})` at `at`: the end of the match.
    fn raw_begin(&self, at: usize) -> Option<usize> {
        let s = self.src;
        let mut i = at + 2;
        if matches!(s.as_bytes().get(i), Some(b'-') | Some(b'+')) {
            i += 1;
        }
        i = skip_ws(s, i);
        if !s[i..].starts_with("raw") {
            return None;
        }
        i = skip_ws(s, i + 3);
        if s[i..].starts_with("-%}") {
            return Some(skip_ws(s, i + 3));
        }
        if s[i..].starts_with("%}") {
            return Some(i + 2);
        }
        None
    }

    /// The first `{%(-|+)?\s*endraw\s*(+%}|-%}\s*|%}\n?)` from `from`: (start, sign, end).
    fn raw_end(&self, from: usize) -> Option<(usize, Option<char>, usize)> {
        let s = self.src;
        let mut search = from;
        while let Some(off) = s[search..].find("{%") {
            let at = search + off;
            let mut i = at + 2;
            let sign = match s.as_bytes().get(i) {
                Some(b'-') => Some('-'),
                Some(b'+') => Some('+'),
                _ => None,
            };
            if sign.is_some() {
                i += 1;
            }
            i = skip_ws(s, i);
            if s[i..].starts_with("endraw") {
                let j = skip_ws(s, i + 6);
                if s[j..].starts_with("+%}") {
                    return Some((at, sign, j + 3));
                }
                if s[j..].starts_with("-%}") {
                    return Some((at, sign, skip_ws(s, j + 3)));
                }
                if s[j..].starts_with("%}") {
                    let mut e = j + 2;
                    if s[e..].starts_with('\n') {
                        e += 1;
                    }
                    return Some((at, sign, e));
                }
            }
            search = at + 2;
        }
        None
    }

    fn run(&mut self) -> Result<()> {
        let s = self.src;
        loop {
            // the next tag start
            let mut found = None;
            let mut search = self.pos;
            while let Some(off) = s[search..].find('{') {
                let at = search + off;
                match s.as_bytes().get(at + 1) {
                    Some(b'{') => {
                        found = Some((at, Kind::Var));
                        break;
                    }
                    Some(b'%') => {
                        let kind = if self.raw_begin(at).is_some() {
                            Kind::Raw
                        } else {
                            Kind::Block
                        };
                        found = Some((at, kind));
                        break;
                    }
                    Some(b'#') => {
                        found = Some((at, Kind::Comment));
                        break;
                    }
                    _ => search = at + 1,
                }
            }
            let Some((at, kind)) = found else {
                let rest = &s[self.pos..];
                self.push_data(rest);
                return Ok(());
            };
            let sign = match s.as_bytes().get(at + 2) {
                Some(b'-') => Some('-'),
                Some(b'+') => Some('+'),
                _ => None,
            };
            let text = self.strip_before(&s[self.pos..at], sign, kind);
            self.push_data(text);
            self.line_starting = false;
            let after = at + 2 + sign.is_some() as usize;
            self.pos = after;
            match kind {
                Kind::Comment => self.comment()?,
                Kind::Raw => {
                    let start = self.raw_begin(at).unwrap_or(after);
                    self.line_starting = s[..start].ends_with('\n');
                    self.pos = start;
                    let (end_at, end_sign, end) = self
                        .raw_end(start)
                        .ok_or_else(|| self.fail("Missing end of raw directive"))?;
                    let body = self.strip_before(&s[start..end_at], end_sign, Kind::Raw);
                    self.push_data(body);
                    self.pos = end;
                    self.line_starting = s[..end].ends_with('\n');
                }
                Kind::Var => {
                    self.push(Tok::VarBegin);
                    self.tag(Kind::Var)?;
                }
                Kind::Block => {
                    self.push(Tok::BlockBegin);
                    self.tag(Kind::Block)?;
                }
            }
        }
    }

    fn fail(&self, msg: &str) -> crate::Error {
        let line = self.src[..self.pos.min(self.src.len())]
            .matches('\n')
            .count()
            + 1;
        err(format!("{} (line {})", msg, line))
    }

    fn comment(&mut self) -> Result<()> {
        let s = self.src;
        {
            let Some(off) = s[self.pos..].find("#}") else {
                return Err(self.fail("Missing end of comment tag"));
            };
            let at = self.pos + off;
            // `+#}` and `-#}` if the sign sits right before, else a plain `#}`
            let end = if at > self.pos && s.as_bytes()[at - 1] == b'-' {
                skip_ws(s, at + 2)
            } else if at > self.pos && s.as_bytes()[at - 1] == b'+' {
                at + 2
            } else {
                let mut e = at + 2;
                if s[e..].starts_with('\n') {
                    e += 1;
                }
                e
            };
            self.pos = end;
            self.line_starting = s[..end].ends_with('\n');
        }
        Ok(())
    }

    /// Tokens inside `{{ }}` or `{% %}` up to the closing tag.
    fn tag(&mut self, kind: Kind) -> Result<()> {
        let s = self.src;
        let mut balance: Vec<u8> = Vec::new();
        loop {
            let i = self.pos;
            if i >= s.len() {
                return Err(self.fail(if kind == Kind::Var {
                    "unexpected end of template, expected '}}'"
                } else {
                    "unexpected end of template, expected '%}'"
                }));
            }
            let rest = &s[i..];
            if balance.is_empty() {
                if kind == Kind::Block {
                    if rest.starts_with("+%}") {
                        self.pos = i + 3;
                        self.push(Tok::BlockEnd);
                        self.line_starting = false;
                        return Ok(());
                    }
                    if rest.starts_with("-%}") {
                        self.pos = skip_ws(s, i + 3);
                        self.push(Tok::BlockEnd);
                        self.line_starting = s[..self.pos].ends_with('\n');
                        return Ok(());
                    }
                    if rest.starts_with("%}") {
                        self.pos = i + 2;
                        if s[self.pos..].starts_with('\n') {
                            self.pos += 1;
                        }
                        self.push(Tok::BlockEnd);
                        self.line_starting = s[..self.pos].ends_with('\n');
                        return Ok(());
                    }
                } else {
                    if rest.starts_with("-}}") {
                        self.pos = skip_ws(s, i + 3);
                        self.push(Tok::VarEnd);
                        self.line_starting = s[..self.pos].ends_with('\n');
                        return Ok(());
                    }
                    if rest.starts_with("}}") {
                        self.pos = i + 2;
                        self.push(Tok::VarEnd);
                        self.line_starting = false;
                        return Ok(());
                    }
                }
            }
            let c = rest.chars().next().unwrap_or(' ');
            if py_space(c) {
                self.pos = skip_ws(s, i);
                continue;
            }
            if c.is_ascii_digit() {
                self.number(i)?;
                continue;
            }
            if c == '_' || c.is_alphabetic() {
                let end = rest
                    .char_indices()
                    .find(|&(_, ch)| !(ch == '_' || ch.is_alphanumeric()))
                    .map_or(rest.len(), |(j, _)| j);
                self.push(Tok::Name(rest[..end].to_string()));
                self.pos = i + end;
                continue;
            }
            if c == '\'' || c == '"' {
                self.string(i, c)?;
                continue;
            }
            let Some(op) = OPS.iter().find(|op| rest.starts_with(**op)) else {
                return Err(self.fail(&format!("unexpected char {:?}", c)));
            };
            match *op {
                "(" | "[" | "{" => balance.push(op.as_bytes()[0]),
                ")" | "]" | "}" => {
                    let want = match *op {
                        ")" => b'(',
                        "]" => b'[',
                        _ => b'{',
                    };
                    match balance.pop() {
                        Some(b) if b == want => {}
                        Some(_) => return Err(self.fail(&format!("unexpected '{}'", op))),
                        None => return Err(self.fail(&format!("unexpected '{}'", op))),
                    }
                }
                _ => {}
            }
            self.push(Tok::Op(op));
            self.pos = i + op.len();
        }
    }

    fn number(&mut self, i: usize) -> Result<()> {
        let s = self.src;
        let b = s.as_bytes();
        let digits = |mut j: usize| {
            // (\d+_)*\d+
            let start = j;
            while j < b.len()
                && (b[j].is_ascii_digit()
                    || (b[j] == b'_' && j > start && j + 1 < b.len() && b[j + 1].is_ascii_digit()))
            {
                j += 1;
            }
            j
        };
        let after_dot = i > 0 && b[i - 1] == b'.';
        let int_end = digits(i);
        if !after_dot {
            // float: digits ((.digits)? e[+-]?digits | .digits)
            let mut j = int_end;
            let mut is_float = false;
            if j + 1 < b.len() && b[j] == b'.' && b[j + 1].is_ascii_digit() {
                j = digits(j + 1);
                is_float = true;
            }
            if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
                let mut k = j + 1;
                if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
                    k += 1;
                }
                if k < b.len() && b[k].is_ascii_digit() {
                    j = digits(k);
                    is_float = true;
                }
            }
            if is_float {
                let text: String = s[i..j].chars().filter(|&c| c != '_').collect();
                let f = text.parse::<f64>().map_err(|_| self.fail("bad float"))?;
                self.push(Tok::Float(f));
                self.pos = j;
                return Ok(());
            }
        }
        // integer: 0b / 0o / 0x prefixes, or decimal
        if b[i] == b'0'
            && i + 1 < b.len()
            && matches!(b[i + 1], b'b' | b'B' | b'o' | b'O' | b'x' | b'X')
        {
            let radix = match b[i + 1] {
                b'b' | b'B' => 2,
                b'o' | b'O' => 8,
                _ => 16,
            };
            let mut j = i + 2;
            while j < b.len() && (b[j] == b'_' || (b[j] as char).is_digit(radix)) {
                j += 1;
            }
            let text: String = s[i + 2..j].chars().filter(|&c| c != '_').collect();
            if !text.is_empty() {
                let v = i64::from_str_radix(&text, radix)
                    .map_err(|_| self.fail("integer too large"))?;
                self.push(Tok::Int(v));
                self.pos = j;
                return Ok(());
            }
        }
        let end = if b[i] == b'0' {
            // 0(_?0)*
            let mut j = i + 1;
            while j < b.len()
                && (b[j] == b'0' || (b[j] == b'_' && j + 1 < b.len() && b[j + 1] == b'0'))
            {
                j += 1;
            }
            j
        } else {
            int_end
        };
        let text: String = s[i..end].chars().filter(|&c| c != '_').collect();
        let v = text
            .parse::<i64>()
            .map_err(|_| self.fail("integer too large"))?;
        self.push(Tok::Int(v));
        self.pos = end;
        Ok(())
    }

    fn string(&mut self, i: usize, q: char) -> Result<()> {
        let s = self.src;
        let mut j = i + 1;
        let b = s.as_bytes();
        loop {
            if j >= b.len() {
                return Err(self.fail(&format!("unexpected char {:?}", q)));
            }
            match b[j] {
                b'\\' => j += 2,
                c if c as char == q => break,
                _ => j += 1,
            }
        }
        if j >= b.len() {
            return Err(self.fail(&format!("unexpected char {:?}", q)));
        }
        let body = &s[i + 1..j];
        self.push(Tok::Str(unescape(body)));
        self.pos = j + 1;
        Ok(())
    }
}

/// Python's unicode-escape decoding of a string literal body; unknown escapes stay as written.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    let hex = |cs: &[char], i: usize, n: usize| -> Option<u32> {
        if i + n > cs.len() {
            return None;
        }
        let t: String = cs[i..i + n].iter().collect();
        if t.chars().all(|c| c.is_ascii_hexdigit()) {
            u32::from_str_radix(&t, 16).ok()
        } else {
            None
        }
    };
    while i < cs.len() {
        let c = cs[i];
        if c != '\\' || i + 1 >= cs.len() {
            out.push(c);
            i += 1;
            continue;
        }
        let n = cs[i + 1];
        i += 2;
        match n {
            '\n' => {}
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'a' => out.push('\u{7}'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\u{b}'),
            '0'..='7' => {
                let mut v = n.to_digit(8).unwrap_or(0);
                let mut k = 0;
                while k < 2 && i < cs.len() && cs[i].is_digit(8) {
                    v = v * 8 + cs[i].to_digit(8).unwrap_or(0);
                    i += 1;
                    k += 1;
                }
                out.push(char::from_u32(v).unwrap_or('\u{fffd}'));
            }
            'x' | 'u' | 'U' => {
                let len = match n {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                match hex(&cs, i, len).and_then(char::from_u32) {
                    Some(ch) => {
                        out.push(ch);
                        i += len;
                    }
                    None => {
                        out.push('\\');
                        out.push(n);
                    }
                }
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(src: &str) -> String {
        tokenize(src)
            .unwrap()
            .into_iter()
            .filter_map(|t| match t.tok {
                Tok::Data(d) => Some(d),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn whitespace_control() {
        assert_eq!(data("  {% if x %}\n  a\n  {% endif %}\n"), "  a\n");
        assert_eq!(data("a  {%+ if %}b"), "a  b");
        assert_eq!(data("a \n {{- x }}"), "a");
        assert_eq!(
            data("{% raw %}\n  {{ a }}\n{% endraw %}\nx"),
            "\n  {{ a }}\nx"
        );
    }

    #[test]
    fn strings_unescape() {
        assert_eq!(unescape(r"a\nb\x41\u00e9\d"), "a\nbAé\\d");
    }

    #[test]
    fn braces_balance() {
        let toks = tokenize("{{ {'a': {'b': 1}} }}").unwrap();
        assert_eq!(toks.last().unwrap().tok, Tok::VarEnd);
        assert_eq!(toks.iter().filter(|t| t.tok == Tok::VarEnd).count(), 1);
    }
}
