// SPDX-License-Identifier: AGPL-3.0-only
//! Constrained decoding for tool calls (docs/brahma-bot.md, "Tool calling in the engine").
//!
//! While the model writes a tool call, every sampled token must keep the call a valid prefix of a
//! call that parses, names a real tool and fits that tool's schema. The formats are the two
//! Qwen's chat templates teach and MiniCPM5's (the reply parser, dataplane chatapi/tools.rs, reads
//! them all):
//!
//! ```text
//! json: <tool_call>{"name": NAME, "arguments": {KEY: VALUE, ...}}</tool_call>
//! xml:  <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
//! attr: <function name="NAME"><param name="KEY">VALUE</param>...</function>
//! ```
//!
//! An attr value that holds `<` is written `<![CDATA[VALUE]]>`.
//!
//! Arguments are checked against the schema's top level: known keys only (when it lists
//! properties), each at most once, every required key before the object closes, and each value of
//! its declared type (string, number, integer, boolean, null, enum, array, object; a number must
//! read as a finite f64, as the reply parser reads it). Values inside
//! an array or a nested object only need to be well-formed JSON: nested schemas are not enforced
//! below the top level, which is what the parser's check reads back too.
//!
//! The grammar reads bytes, not characters: a token can end inside a UTF-8 character, and every
//! byte of a multi-byte character is a plain string byte to JSON. Text outside a call is left
//! alone, except that a call can't start inside `<think>`.
//!
//! `Guard` is the per-chat state the token loop consults (gen::Constraint): it keeps the reply's
//! bytes and says, for a candidate token, whether the call it is inside would still be valid.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use crate::gen::Constraint;
use crate::tokenizer::Tokenizer;

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";
const CDATA: &[u8] = b"<![CDATA[";
const THINK: &[u8] = b"<think>";
const UNTHINK: &[u8] = b"</think>";
const WS: &[u8] = b" \t\n\r";
/// A longer run of whitespace is refused: a constrained model can loop on it.
pub const MAX_WS: usize = 16;

/// The tool-call format a chat template teaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    Xml,
    /// MiniCPM5's
    Attr,
}

impl Format {
    /// What starts a call.
    pub fn open(self) -> &'static str {
        match self {
            Format::Attr => "<function",
            _ => OPEN,
        }
    }

    /// What ends one.
    pub fn close(self) -> &'static str {
        match self {
            Format::Attr => "</function>",
            _ => CLOSE,
        }
    }
}

/// The tool-call format a chat template teaches, or None: a template without one would drop the
/// tools unseen (Qwen1.5) or teach a format the reply parser can't read (Granite's
/// `<|tool_call|>`), so such a model is not asked for tool calls at all.
pub fn format_of(template: Option<&str>) -> Option<Format> {
    let t = template.unwrap_or("");
    if t.contains("<function=") {
        Some(Format::Xml)
    } else if t.contains("<function name=") {
        Some(Format::Attr)
    } else if t.contains(OPEN) {
        Some(Format::Json)
    } else {
        None
    }
}

/// The tools a reply may call: name -> its parameters' JSON Schema.
pub type Tools = HashMap<String, Value>;

/// The tools of a checked request (`[{"type": "function", "function": {name, parameters}}]`, as
/// the API boundary leaves them) by name.
pub fn tools_by_name(specs: &Value) -> Tools {
    let mut out = Tools::new();
    for t in specs.as_array().into_iter().flatten() {
        let f = t.get("function").unwrap_or(t);
        if let Some(name) = f.get("name").and_then(Value::as_str) {
            let schema = f
                .get("parameters")
                .filter(|p| !p.is_null())
                .or_else(|| f.get("input_schema"))
                .cloned()
                .unwrap_or(Value::Null);
            out.insert(name.to_string(), schema);
        }
    }
    out
}

/// Why the reader stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The text ended inside the call: a valid prefix so far.
    Incomplete,
    /// No valid call starts with this text.
    Invalid,
}

use Stop::{Incomplete, Invalid};

type R<T> = Result<T, Stop>;

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() || needle.len() > hay.len() - from {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// The last start of `needle` in `hay[..end]` (as Python's rfind(needle, 0, end)).
fn rfind(hay: &[u8], needle: &[u8], end: usize) -> Option<usize> {
    let end = end.min(hay.len());
    if needle.len() > end {
        return None;
    }
    (0..=end - needle.len())
        .rev()
        .find(|&i| &hay[i..i + needle.len()] == needle)
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    find(hay, needle, 0).is_some()
}

fn strip_ws(s: &[u8]) -> &[u8] {
    let a = s.iter().position(|c| !WS.contains(c)).unwrap_or(s.len());
    let b = s.iter().rposition(|c| !WS.contains(c)).map_or(a, |i| i + 1);
    &s[a..b.max(a)]
}

/// Which names a key or tool name may take.
enum Names<'a> {
    Set(Vec<&'a str>),
    /// every name, for a schema that lists no properties
    Any,
}

impl Names<'_> {
    fn has(&self, n: &[u8]) -> bool {
        match self {
            Names::Set(v) => v.iter().any(|x| x.as_bytes() == n),
            Names::Any => !n.is_empty() && !n.iter().any(|c| b"<>/ \n".contains(c)),
        }
    }

    fn may_start(&self, n: &[u8]) -> bool {
        match self {
            Names::Set(v) => v.iter().any(|x| x.as_bytes().starts_with(n)),
            Names::Any => self.has(n),
        }
    }
}

/// A number's text: JSON's number (`prefix`: or a prefix of one, each part optional).
fn num_shape(t: &[u8], prefix: bool) -> bool {
    let digits = |i: &mut usize| {
        let s = *i;
        while *i < t.len() && t[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - s
    };
    let mut i = 0;
    if t.first() == Some(&b'-') {
        i += 1;
    }
    let s = i;
    let n = digits(&mut i);
    if (n > 1 && t[s] == b'0') || (n == 0 && !prefix) {
        return false;
    }
    if t.get(i) == Some(&b'.') {
        i += 1;
        if digits(&mut i) == 0 && !prefix {
            return false;
        }
    }
    if matches!(t.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(t.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if digits(&mut i) == 0 && !prefix {
            return false;
        }
    }
    i == t.len()
}

/// A number's text reads as a finite f64: the reply parser (serde_json) refuses one that
/// overflows, as 1e999.
fn finite(t: &[u8]) -> bool {
    std::str::from_utf8(t)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .is_some_and(f64::is_finite)
}

/// A recursive-descent reader over a call's text: Incomplete at the end of the text.
struct P<'a> {
    s: &'a [u8],
    i: usize,
    tools: &'a Tools,
}

fn props_of(schema: &Value) -> Option<&serde_json::Map<String, Value>> {
    schema.get("properties").and_then(Value::as_object)
}

fn required_of(schema: &Value) -> Vec<&str> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// A schema's enum when every value is a string.
fn str_enum(schema: &Value) -> Option<Vec<&str>> {
    let a = schema.get("enum")?.as_array()?;
    a.iter().map(Value::as_str).collect()
}

const KNOWN: [&str; 7] = [
    "string", "number", "integer", "boolean", "null", "array", "object",
];

impl<'a> P<'a> {
    fn new(s: &'a [u8], tools: &'a Tools) -> P<'a> {
        P { s, i: 0, tools }
    }

    fn peek(&self) -> R<u8> {
        self.s.get(self.i).copied().ok_or(Incomplete)
    }

    fn take(&mut self) -> R<u8> {
        let c = self.peek()?;
        self.i += 1;
        Ok(c)
    }

    fn ws(&mut self) -> R<()> {
        let mut n = 0;
        while self.i < self.s.len() && WS.contains(&self.s[self.i]) {
            self.i += 1;
            n += 1;
        }
        if n > MAX_WS {
            return Err(Invalid);
        }
        Ok(())
    }

    fn lit(&mut self, word: &[u8]) -> R<()> {
        for &ch in word {
            if self.take()? != ch {
                return Err(Invalid);
            }
        }
        Ok(())
    }

    /// The index of the one of `words` the text spells next (none may be a prefix of another).
    fn one_of(&mut self, words: &[&[u8]]) -> R<usize> {
        let mut left: Vec<usize> = (0..words.len()).collect();
        let mut k = 0;
        loop {
            if let Some(&w) = left.iter().find(|&&w| words[w].len() == k) {
                return Ok(w);
            }
            let c = self.take()?;
            left.retain(|&w| words[w][k] == c);
            if left.is_empty() {
                return Err(Invalid);
            }
            k += 1;
        }
    }

    /// A name from `names`, ended by `end`.
    fn name_until(&mut self, end: u8, names: &Names) -> R<&'a [u8]> {
        let start = self.i;
        loop {
            if self.i >= self.s.len() {
                let got = &self.s[start..];
                if !got.is_empty() && !names.may_start(got) {
                    return Err(Invalid);
                }
                return Err(Incomplete);
            }
            if self.s[self.i] == end {
                let got = &self.s[start..self.i];
                if !names.has(got) {
                    return Err(Invalid);
                }
                self.i += 1;
                return Ok(got);
            }
            self.i += 1;
        }
    }

    // JSON values

    fn string(&mut self, en: Option<&[&str]>) -> R<()> {
        self.lit(b"\"")?;
        let start = self.i;
        let fits = |v: &[u8]| en.map_or(true, |e| e.iter().any(|x| x.as_bytes().starts_with(v)));
        loop {
            if self.i >= self.s.len() {
                if !fits(&self.s[start..]) {
                    return Err(Invalid);
                }
                return Err(Incomplete);
            }
            let c = self.s[self.i];
            if c == b'"' {
                let got = &self.s[start..self.i];
                if let Some(e) = en {
                    if !e.iter().any(|x| x.as_bytes() == got) {
                        return Err(Invalid);
                    }
                }
                self.i += 1;
                return Ok(());
            }
            // checked per byte: no dead end
            if !fits(&self.s[start..self.i + 1]) {
                return Err(Invalid);
            }
            if c == b'\\' {
                self.i += 1;
                let e = self.take()?;
                if e == b'u' {
                    for _ in 0..4 {
                        if !self.take()?.is_ascii_hexdigit() {
                            return Err(Invalid);
                        }
                    }
                } else if !b"\"\\/bfnrt".contains(&e) {
                    return Err(Invalid);
                }
                continue;
            }
            if c < 0x20 {
                return Err(Invalid);
            }
            self.i += 1;
        }
    }

    fn number(&mut self, integer: bool) -> R<()> {
        let start = self.i;
        while self.i < self.s.len() && b"-+.eE0123456789".contains(&self.s[self.i]) {
            self.i += 1;
        }
        let tok = &self.s[start..self.i];
        let frac = tok.iter().any(|c| matches!(c, b'.' | b'e' | b'E'));
        if self.i >= self.s.len() {
            // the number may go on; one whose exponent already overflows only grows
            let exp = tok
                .iter()
                .position(|c| matches!(c, b'e' | b'E'))
                .is_some_and(|e| tok[e + 1..].iter().any(u8::is_ascii_digit));
            if !num_shape(tok, true) || (integer && frac) || (exp && !finite(tok)) {
                return Err(Invalid);
            }
            return Err(Incomplete);
        }
        if !num_shape(tok, false) || (integer && frac) || !finite(tok) {
            return Err(Invalid);
        }
        Ok(())
    }

    fn value(&mut self, schema: Option<&Value>) -> R<()> {
        let empty = Value::Null;
        let schema = schema.unwrap_or(&empty);
        if let Some(e) = str_enum(schema) {
            return self.string(Some(&e));
        }
        let c = self.peek()?;
        let mut want: Vec<&str> = match schema.get("type") {
            Some(Value::String(s)) => vec![s.as_str()],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !want.iter().any(|w| KNOWN.contains(w)) {
            want.clear(); // an unknown type: any value
        }
        let any = want.is_empty();
        let wants = |k: &str| any || want.contains(&k);
        if c == b'"' && wants("string") {
            self.string(None)
        } else if (c == b'-' || c.is_ascii_digit()) && (wants("number") || wants("integer")) {
            self.number(!any && !want.contains(&"number"))
        } else if c == b't' && wants("boolean") {
            self.lit(b"true")
        } else if c == b'f' && wants("boolean") {
            self.lit(b"false")
        } else if c == b'n' && wants("null") {
            self.lit(b"null")
        } else if c == b'[' && wants("array") {
            self.array()
        } else if c == b'{' && wants("object") {
            self.obj(None)
        } else {
            Err(Invalid)
        }
    }

    fn array(&mut self) -> R<()> {
        self.lit(b"[")?;
        self.ws()?;
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.value(None)?;
            self.ws()?;
            match self.take()? {
                b']' => return Ok(()),
                b',' => self.ws()?,
                _ => return Err(Invalid),
            }
        }
    }

    /// A JSON object; with `schema`, only its keys, each once, required ones before the close.
    fn obj(&mut self, schema: Option<&Value>) -> R<()> {
        let props = schema.and_then(props_of);
        let required = schema.map(required_of).unwrap_or_default();
        let mut used: Vec<Vec<u8>> = Vec::new();
        self.lit(b"{")?;
        self.ws()?;
        let mut first = true;
        loop {
            let c = self.peek()?;
            if c == b'}' {
                if !required
                    .iter()
                    .all(|r| used.iter().any(|u| u == r.as_bytes()))
                {
                    return Err(Invalid);
                }
                self.i += 1;
                return Ok(());
            }
            if !first {
                if c != b',' {
                    return Err(Invalid);
                }
                self.i += 1;
                self.ws()?;
            }
            let key: Vec<u8> = match props {
                Some(p) => {
                    let left: Vec<&str> = p
                        .keys()
                        .map(String::as_str)
                        .filter(|k| !used.iter().any(|u| u == k.as_bytes()))
                        .collect();
                    if left.is_empty() {
                        return Err(Invalid);
                    }
                    self.lit(b"\"")?;
                    self.name_until(b'"', &Names::Set(left))?.to_vec()
                }
                None => {
                    let s = self.i + 1;
                    self.string(None)?;
                    self.s[s..self.i - 1].to_vec()
                }
            };
            self.ws()?;
            self.lit(b":")?;
            self.ws()?;
            let sub = props.and_then(|p| p.get(std::str::from_utf8(&key).unwrap_or("")));
            used.push(key);
            match props {
                Some(_) => self.value(Some(sub.unwrap_or(&Value::Null)))?,
                None => self.value(None)?,
            }
            self.ws()?;
            first = false;
        }
    }

    fn schema(&self, name: &[u8]) -> &'a Value {
        let tools: &'a Tools = self.tools;
        std::str::from_utf8(name)
            .ok()
            .and_then(|n| tools.get(n))
            .unwrap_or(&Value::Null)
    }

    fn tool_names(&self) -> Names<'a> {
        let tools: &'a Tools = self.tools;
        Names::Set(tools.keys().map(String::as_str).collect())
    }

    // the call formats

    fn json_call(&mut self) -> R<()> {
        self.ws()?;
        self.lit(b"{")?;
        self.ws()?;
        self.lit(b"\"name\"")?;
        self.ws()?;
        self.lit(b":")?;
        self.ws()?;
        self.lit(b"\"")?;
        let name = self.name_until(b'"', &self.tool_names())?;
        let schema = self.schema(name);
        self.ws()?;
        self.lit(b",")?;
        self.ws()?;
        self.lit(b"\"arguments\"")?;
        self.ws()?;
        self.lit(b":")?;
        self.ws()?;
        self.obj(Some(schema))?;
        self.ws()?;
        self.lit(b"}")?;
        self.ws()?;
        self.lit(CLOSE.as_bytes())
    }

    fn xml_call(&mut self) -> R<()> {
        self.ws()?;
        self.lit(b"<function=")?;
        let name = self.name_until(b'>', &self.tool_names())?;
        self.params(name, Format::Xml)?;
        self.ws()?;
        self.lit(CLOSE.as_bytes())
    }

    fn attr_call(&mut self) -> R<()> {
        self.lit(b" name=\"")?;
        let name = self.name_until(b'"', &self.tool_names())?;
        self.lit(b">")?;
        self.params(name, Format::Attr)
    }

    /// The tagged parameters of a call to `name`, up to and with `</function>`: known ones, each
    /// once, and every required one.
    fn params(&mut self, name: &[u8], fmt: Format) -> R<()> {
        let attr = fmt == Format::Attr;
        let (open, end): (&[u8], u8) = if attr {
            (b"<param name=\"", b'"')
        } else {
            (b"<parameter=", b'>')
        };
        let schema = self.schema(name);
        let props = props_of(schema);
        let required = required_of(schema);
        let mut used: Vec<&[u8]> = Vec::new();
        loop {
            self.ws()?;
            let left = match props {
                Some(p) => Names::Set(
                    p.keys()
                        .map(String::as_str)
                        .filter(|k| !used.contains(&k.as_bytes()))
                        .collect(),
                ),
                None => Names::Any,
            };
            let done = required.iter().all(|r| used.contains(&r.as_bytes()));
            // only the tags that can still lead somewhere
            let mut tags: Vec<&[u8]> = Vec::new();
            if !matches!(&left, Names::Set(v) if v.is_empty()) {
                tags.push(open);
            }
            if done {
                tags.push(b"</function>");
            }
            let tag = tags[self.one_of(&tags)?];
            if tag == b"</function>" {
                return Ok(());
            }
            let key = self.name_until(end, &left)?;
            used.push(key);
            let sub = props
                .and_then(|p| p.get(std::str::from_utf8(key).unwrap_or("")))
                .unwrap_or(&Value::Null);
            if attr {
                self.lit(b">")?;
                self.attr_value(sub)?;
            } else {
                self.text_value(sub, b"</parameter>")?;
            }
        }
    }

    /// A value up to `</param>`, plain (no `<` in it) or in a CDATA block.
    fn attr_value(&mut self, schema: &Value) -> R<()> {
        const END: &[u8] = b"</param>";
        let rest = &self.s[self.i..];
        if rest.starts_with(CDATA) {
            self.i += CDATA.len();
            return self.text_value(schema, b"]]></param>");
        }
        if CDATA.starts_with(rest) {
            return Err(Incomplete);
        }
        if let Some(j) = rest.iter().position(|&c| c == b'<') {
            let tag = &rest[j..];
            if !tag.starts_with(END) && !END.starts_with(tag) {
                return Err(Invalid);
            }
        }
        self.text_value(schema, END)
    }

    /// Text up to `end`. A typed value (not a plain string) must be JSON of its type, an enum's
    /// value one of the enum, as the reply parser's check reads them.
    fn text_value(&mut self, schema: &Value, end: &[u8]) -> R<()> {
        let j = find(self.s, end, self.i);
        let closed = j.is_some();
        let mut region = match j {
            Some(j) => &self.s[self.i..j],
            None => &self.s[self.i..],
        };
        // the text stops partway into `end`
        let mut ending = false;
        if !closed {
            for k in (1..=(end.len() - 1).min(region.len())).rev() {
                if region.ends_with(&end[..k]) {
                    region = &region[..region.len() - k];
                    ending = true;
                    break;
                }
            }
        }
        let whole = closed || ending; // the value must be complete here
        if contains(region, b"</function>") {
            // the reply parser would end the call there
            return Err(Invalid);
        }
        let ty = schema.get("type");
        if let Some(e) = str_enum(schema) {
            let v = strip_ws(region);
            let ok = if whole {
                e.iter().any(|x| x.as_bytes() == v)
            } else {
                e.iter().any(|x| x.as_bytes().starts_with(v))
            };
            if !ok {
                return Err(Invalid);
            }
        } else if !matches!(ty, None | Some(Value::Null))
            && ty.and_then(Value::as_str) != Some("string")
        {
            let a = region
                .iter()
                .position(|c| !WS.contains(c))
                .unwrap_or(region.len());
            let mut v = region[a..].to_vec();
            if whole {
                v.push(b'\n'); // the newline ends a number
            }
            let mut sub = P::new(&v, self.tools);
            match sub.value(Some(schema)) {
                Err(Incomplete) => {
                    if whole {
                        return Err(Invalid);
                    }
                }
                Err(Invalid) => return Err(Invalid),
                Ok(()) => {
                    let rest = &v[sub.i..];
                    if !strip_ws(rest).is_empty() || rest.len() > MAX_WS {
                        return Err(Invalid);
                    }
                }
            }
        }
        match j {
            Some(j) => {
                self.i = j + end.len();
                Ok(())
            }
            None => Err(Incomplete),
        }
    }
}

/// `body` (the text after the format's opening tag) starts a valid call, or is one up to and with
/// its closing tag.
pub fn valid_prefix(body: &[u8], tools: &Tools, fmt: Format) -> bool {
    // the reply parser cuts calls and thinking out by these tags, so a value may not hold them
    let close = fmt.close().as_bytes();
    if [fmt.open().as_bytes(), THINK, UNTHINK]
        .iter()
        .any(|t| contains(body, t))
    {
        return false;
    }
    let c = find(body, close, 0);
    if let Some(c) = c {
        if c + close.len() != body.len() {
            return false;
        }
    }
    let mut p = P::new(body, tools);
    let r = match fmt {
        Format::Xml => p.xml_call(),
        Format::Json => p.json_call(),
        Format::Attr => p.attr_call(),
    };
    match r {
        // the closing tag inside a value would end the call early
        Err(Incomplete) => c.is_none(),
        Err(Invalid) => false,
        Ok(()) => p.i == body.len(),
    }
}

/// Where a reply's text is, for the grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// inside `<think>`: no call may start
    Think,
    /// writing a call whose text starts at this byte
    Call(usize),
    Free,
}

/// The mode at the end of `text`.
pub fn state(text: &[u8], fmt: Format) -> Mode {
    let open = fmt.open().as_bytes();
    let from = rfind(text, fmt.close().as_bytes(), text.len()).map_or(0, |c| c + 1);
    let at = |o: Option<usize>| o.map_or(-1, |x| x as isize);
    if let Some(o) = find(text, open, from) {
        if at(rfind(text, THINK, o)) <= at(rfind(text, UNTHINK, o)) {
            // a value can't hold these tags (valid_prefix)
            return Mode::Call(o + open.len());
        }
    }
    if at(rfind(text, THINK, text.len())) > at(rfind(text, UNTHINK, text.len())) {
        return Mode::Think;
    }
    Mode::Free
}

/// Each token's text as the grammar reads it: its bytes, none for a special token (the reply's
/// text leaves those out too).
pub fn token_texts(tok: &Tokenizer) -> Vec<Vec<u8>> {
    (0..tok.vocab_size() as u32)
        .map(|id| {
            if tok.is_special(id) {
                Vec::new()
            } else {
                tok.decode_bytes(&[id], false)
            }
        })
        .collect()
}

/// What the guard did over a reply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuardStats {
    /// steps it checked
    pub steps: u64,
    /// steps where no likely token continued the call
    pub dead: u64,
}

/// One chat's tool-call grammar: the gen::Constraint for a request with tools.
#[derive(Clone)]
pub struct Guard {
    tools: Tools,
    fmt: Format,
    texts: Arc<Vec<Vec<u8>>>,
    eos: Vec<u32>,
    /// token ids that start a call (banned inside `<think>`)
    open_ids: Vec<u32>,
    /// the reply so far
    text: Vec<u8>,
    mode: Mode,
    /// the start of a call no likely token could continue: left to the parser, unchecked
    dead_at: Option<usize>,
    pub stats: GuardStats,
}

impl Guard {
    /// `texts`: token_texts of the model's tokenizer; `eos`: the ids that end the reply.
    pub fn new(
        tools: Tools,
        fmt: Format,
        texts: Arc<Vec<Vec<u8>>>,
        eos: Vec<u32>,
        open_ids: Vec<u32>,
    ) -> Guard {
        Guard {
            tools,
            fmt,
            texts,
            eos,
            open_ids,
            text: Vec::new(),
            mode: Mode::Free,
            dead_at: None,
            stats: GuardStats::default(),
        }
    }

    pub fn format(&self) -> Format {
        self.fmt
    }

    pub fn text(&self) -> &[u8] {
        &self.text
    }

    fn text_of(&self, t: u32) -> &[u8] {
        self.texts.get(t as usize).map_or(&[][..], Vec::as_slice)
    }
}

impl Constraint for Guard {
    fn active(&mut self) -> bool {
        self.mode = state(&self.text, self.fmt);
        match self.mode {
            Mode::Free => false,
            Mode::Call(start) if self.dead_at == Some(start) => false,
            _ => {
                self.stats.steps += 1;
                true
            }
        }
    }

    fn allows(&mut self, t: u32) -> bool {
        match self.mode {
            Mode::Free => true,
            Mode::Think => !self.open_ids.contains(&t),
            Mode::Call(start) => {
                if self.eos.contains(&t) {
                    return false; // a call can't end the reply half written
                }
                let s = self.text_of(t);
                if s.is_empty() {
                    return false; // a step that adds nothing
                }
                let mut body = Vec::with_capacity(self.text.len() - start + s.len());
                body.extend_from_slice(&self.text[start..]);
                body.extend_from_slice(s);
                valid_prefix(&body, &self.tools, self.fmt)
            }
        }
    }

    fn dead(&mut self) {
        self.stats.dead += 1;
        if let Mode::Call(start) = self.mode {
            self.dead_at = Some(start);
        }
    }

    fn push(&mut self, t: u32) {
        let texts = self.texts.clone();
        if let Some(s) = texts.get(t as usize) {
            self.text.extend_from_slice(s);
        }
    }

    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Tools {
        let mut t = Tools::new();
        t.insert(
            "browser_navigate".into(),
            json!({"properties": {"url": {"type": "string"}}, "required": ["url"]}),
        );
        t.insert(
            "browser_click".into(),
            json!({"properties": {"ref": {"type": "string"}, "double": {"type": "boolean"},
                "button": {"type": "string", "enum": ["left", "right"]}}, "required": ["ref"]}),
        );
        t.insert(
            "browser_wait_for".into(),
            json!({"properties": {"time": {"type": "number"}, "count": {"type": "integer"},
                "texts": {"type": "array"}}}),
        );
        t.insert("browser_snapshot".into(), json!({"properties": {}}));
        t
    }

    const JSON_OK: &str = "\n{\"name\": \"browser_click\", \"arguments\": {\"ref\": \"e7\", \"double\": false, \"button\": \"left\"}}\n</tool_call>";
    const XML_OK: &str = "\n<function=browser_wait_for>\n<parameter=time>\n2.5\n</parameter>\n<parameter=texts>\n[\"a\", 1]\n</parameter>\n</function>\n</tool_call>";

    const ATTR_OK: &str = " name=\"browser_wait_for\"><param name=\"time\">2.5</param><param name=\"texts\">[\"a\", 1]</param></function>";
    const CDATA_OK: &str = " name=\"browser_navigate\"><param name=\"url\"><![CDATA[a <b> & ]] c\nd]]></param></function>";

    #[test]
    fn every_prefix_of_a_valid_call_is_accepted() {
        let t = tools();
        for (fmt, call) in [
            (Format::Json, JSON_OK),
            (Format::Xml, XML_OK),
            (Format::Attr, ATTR_OK),
            (Format::Attr, CDATA_OK),
        ] {
            let b = call.as_bytes();
            for i in 0..=b.len() {
                assert!(valid_prefix(&b[..i], &t, fmt), "{fmt:?} {:?}", &call[..i]);
            }
            let mut more = b.to_vec();
            more.push(b'x');
            assert!(!valid_prefix(&more, &t, fmt));
        }
    }

    #[test]
    fn invalid_calls_are_refused() {
        let t = tools();
        let spaces = format!("{{{}", " ".repeat(40));
        let bad_json = [
            "{\"name\": \"rm\"",
            "{\"name\": \"browser_click\", \"arguments\": {\"href\"",
            "{\"name\": \"browser_click\", \"arguments\": {}}", // ref is required
            "{\"name\": \"browser_click\", \"arguments\": {\"ref\": 7",
            "{\"name\": \"browser_click\", \"arguments\": {\"ref\": \"e\", \"button\": \"middle\"",
            "{\"name\": \"browser_wait_for\", \"arguments\": {\"count\": 1.5",
            "{\"name\": \"browser_click\", \"arguments\": {\"ref\": \"e\", \"ref\"",
            spaces.as_str(),
        ];
        for b in bad_json {
            assert!(!valid_prefix(b.as_bytes(), &t, Format::Json), "{b}");
        }
        let bad_xml = [
            "<function=rm>",
            "<function=browser_navigate>\n</function>",
            "<function=browser_wait_for>\n<parameter=time>\nsoon\n</parameter>",
            "<function=browser_click>\n<parameter=button>\nmid",
        ];
        for b in bad_xml {
            assert!(!valid_prefix(b.as_bytes(), &t, Format::Xml), "{b}");
        }
        let bad_attr = [
            "=rm>",
            " name=\"rm\"",
            " name=\"browser_navigate\"></function>", // url is required
            " name=\"browser_navigate\"><param name=\"href\"",
            " name=\"browser_navigate\"><param name=\"url\">a<b",
            " name=\"browser_navigate\"><param name=\"url\"><![CDATA[</function>",
            " name=\"browser_wait_for\"><param name=\"time\">soon</param>",
            " name=\"browser_wait_for\"><param name=\"time\"><![CDATA[soon]]></param>",
            " name=\"browser_click\"><param name=\"button\">mid",
        ];
        for b in bad_attr {
            assert!(!valid_prefix(b.as_bytes(), &t, Format::Attr), "{b}");
        }
        assert_eq!(
            format_of(Some("<tool_call> <function name=\"x\">")),
            Some(Format::Attr)
        );
        assert_eq!(
            format_of(Some("{% if tools %}<function=x>")),
            Some(Format::Xml)
        );
        assert_eq!(format_of(Some("<tool_call>")), Some(Format::Json));
        assert_eq!(format_of(Some("{{ messages }}")), None);
        assert_eq!(format_of(None), None);
    }

    #[test]
    fn values_are_checked_by_their_schema_type() {
        let t = tools();
        let ok = |s: &str| valid_prefix(s.as_bytes(), &t, Format::Json);
        let call = |args: &str| {
            format!("{{\"name\": \"browser_wait_for\", \"arguments\": {{{args}}}}}</tool_call>")
        };
        assert!(ok(&call("\"time\": -2.5e3, \"count\": 3")));
        assert!(ok(&call(
            "\"texts\": [\"a\\n\\u00e9\", {\"x\": [1, null]}, true]"
        )));
        assert!(!ok(&call("\"time\": 01")));
        assert!(!ok(&call("\"count\": 1e2")));
        assert!(!ok(&call("\"texts\": \"a\"")));
        assert!(!ok(&call("\"time\": \"2\"")));
        assert!(!ok(&call("\"texts\": [\"a\\q\"]")));
        // the reply parser refuses a number that overflows
        assert!(!ok(&call("\"time\": 6E5066")));
        assert!(!ok(
            "{\"name\": \"browser_wait_for\", \"arguments\": {\"time\": 1e999"
        ));
        assert!(ok(
            "{\"name\": \"browser_wait_for\", \"arguments\": {\"time\": 1e30"
        ));
        assert!(ok(&call("\"time\": 1e-999")));
        // a string may hold any UTF-8, split across tokens anywhere
        let s = "{\"name\": \"browser_navigate\", \"arguments\": {\"url\": \"caf\u{e9}\"}}";
        let b = s.as_bytes();
        for i in 0..=b.len() {
            assert!(valid_prefix(&b[..i], &t, Format::Json), "{i}"); // also inside the é
        }
        // a call can't close early or carry tags the reply parser cuts by
        assert!(!ok(
            "{\"name\": \"browser_navigate\", \"arguments\": {\"url\": \"</tool_call>"
        ));
        assert!(!ok(
            "{\"name\": \"browser_navigate\", \"arguments\": {\"url\": \"<think>"
        ));
    }

    #[test]
    fn a_schema_without_properties_takes_any_key_and_value() {
        let mut t = Tools::new();
        t.insert("free".into(), json!({}));
        t.insert("typed".into(), json!({"type": "object"}));
        for name in ["free", "typed"] {
            let c = format!(
                "{{\"name\": \"{name}\", \"arguments\": {{\"k\": [1, {{\"a\": \"b\"}}], \"z\": null}}}}</tool_call>"
            );
            assert!(valid_prefix(c.as_bytes(), &t, Format::Json), "{c}");
            let x = format!(
                "<function={name}>\n<parameter=anything>\nsome text\n</parameter>\n</function></tool_call>"
            );
            assert!(valid_prefix(x.as_bytes(), &t, Format::Xml), "{x}");
            let bad = format!("<function={name}>\n<parameter=a b>");
            assert!(!valid_prefix(bad.as_bytes(), &t, Format::Xml), "{bad}");
        }
    }

    #[test]
    fn state_follows_think_and_calls() {
        let call = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}</tool_call>";
        let think = "<think>I should check the weather.</think>";
        assert_eq!(
            state(b"<think>I should check the weather", Format::Json),
            Mode::Think
        );
        assert_eq!(state(think.as_bytes(), Format::Json), Mode::Free);
        let partial = format!("{think}{}", &call[..call.len() - CLOSE.len()]);
        assert_eq!(
            state(partial.as_bytes(), Format::Json),
            Mode::Call(think.len() + OPEN.len())
        );
        let done = format!("{think}{call}");
        assert_eq!(state(done.as_bytes(), Format::Json), Mode::Free);
        // a <tool_call> inside thinking is not a call
        assert_eq!(
            state(b"<think>maybe <tool_call>{", Format::Json),
            Mode::Think
        );
        // the Ergo template's tool (tests/test_task_000078_repro.py): every prefix is valid
        let mut t = Tools::new();
        t.insert(
            "get_weather".into(),
            json!({"type": "object", "properties": {"city": {"type": "string"},
                "days": {"type": "integer"}}, "required": ["city"]}),
        );
        let body = &call.as_bytes()[OPEN.len()..];
        for i in 0..=body.len() {
            assert!(valid_prefix(&body[..i], &t, Format::Json), "{i}");
        }
    }

    #[test]
    fn an_attr_call_starts_and_ends_at_its_function_tags() {
        let st = |s: &str| state(s.as_bytes(), Format::Attr);
        assert_eq!(st("Sure.\n<function"), Mode::Call(15));
        assert_eq!(st(&format!("<function{ATTR_OK}")), Mode::Free);
        assert_eq!(
            st(&format!("<function{ATTR_OK}\n<function name")),
            Mode::Call(ATTR_OK.len() + 19)
        );
        assert_eq!(st("<think>maybe <function name"), Mode::Think);
    }

    fn guard(vocab: &[&str], tools: Tools, eos: Vec<u32>, open: Vec<u32>) -> Guard {
        let texts = vocab.iter().map(|t| t.as_bytes().to_vec()).collect();
        Guard::new(tools, Format::Json, Arc::new(texts), eos, open)
    }

    fn pick(g: &mut Guard, logits: &[f32]) -> u32 {
        let p = crate::sample::Params::greedy();
        let mut rng = crate::sample::Rng::new(0);
        crate::gen::draw(logits, &p, None, &mut rng, Some(g))
    }

    #[test]
    fn no_call_starts_while_thinking_and_free_text_is_left_alone() {
        let mut g = guard(
            &["a", "<tool_call>", "<think>", "</think>"],
            tools(),
            vec![],
            vec![1],
        );
        let logits = [0.0, 9.0, -1.0, -1.0];
        g.push(2); // <think>
        assert_eq!(pick(&mut g, &logits), 0);
        g.push(0);
        g.push(3); // </think>
        assert_eq!(pick(&mut g, &logits), 1);
        assert_eq!(g.stats.steps, 1, "free text is not checked");
    }

    #[test]
    fn a_call_never_ends_the_reply_half_written() {
        let vocab = [
            "<tool_call>",
            "{\"name\": \"browser_snapshot\"",
            "<eos>",
            "x",
        ];
        let mut g = guard(&vocab, tools(), vec![2], vec![0]);
        g.push(0);
        assert_eq!(pick(&mut g, &[0.0, 1.0, 9.0, 5.0]), 1);
        g.push(1);
        // neither the end token nor "x" continues it: nothing likely fits, the step is dead
        assert_eq!(pick(&mut g, &[0.0, 0.0, 9.0, 5.0]), 2);
        assert_eq!(g.stats.dead, 1);
    }

    #[test]
    fn a_dead_call_stops_being_checked_until_the_next() {
        // a schema that needs an argument it doesn't list: after "{" no token fits
        let mut t = Tools::new();
        t.insert("a".into(), json!({"properties": {}, "required": ["x"]}));
        let vocab = [
            "{",
            "}",
            "\"",
            "z",
            "<tool_call>",
            "{\"name\": \"a\", \"arguments\": ",
            "</tool_call>",
        ];
        let mut g = guard(&vocab, t, vec![], vec![4]);
        for id in [4, 5, 0] {
            g.push(id);
        }
        let logits = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(pick(&mut g, &logits), 3);
        assert_eq!((g.stats.dead, g.stats.steps), (1, 1));
        g.push(3);
        assert_eq!(pick(&mut g, &logits), 3);
        assert_eq!((g.stats.dead, g.stats.steps), (1, 1), "not checked again");
        g.push(6); // the dead call closes; a new one is checked again
        g.push(4);
        assert_eq!(pick(&mut g, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0]), 5);
        assert_eq!(g.stats.steps, 2);
    }

    #[test]
    fn tools_by_name_reads_checked_specs() {
        let specs = json!([{"type": "function", "function": {"name": "a", "parameters": {"x": 1}}},
            {"name": "b", "input_schema": {"y": 2}}]);
        let t = tools_by_name(&specs);
        assert_eq!(t["a"], json!({"x": 1}));
        assert_eq!(t["b"], json!({"y": 2}));
    }
}
