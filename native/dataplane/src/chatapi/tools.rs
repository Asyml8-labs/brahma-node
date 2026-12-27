// SPDX-License-Identifier: AGPL-3.0-only
//! Function tools at the API boundary (toolgrammar.check_tools / check_stop) and tool calls in a
//! model's reply (toolcalls.parse, and the OpenAI shaping the compatible API did on top of it).
//!
//! A reply's calls come in the formats Qwen's and MiniCPM5's chat templates teach:
//!
//! ```text
//! Hermes JSON (Qwen3 and many others): <tool_call>{"name": ..., "arguments": {...}}</tool_call>
//! Qwen3-Coder XML: <tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>
//! MiniCPM5: <function name="NAME"><param name="KEY">value or <![CDATA[value]]></param></function>
//! ```
//!
//! A call drafted while thinking (`<think>...</think>`) is not run. `ReplyReader` reads a reply to a
//! request with tools as it is written; `parse` reads a whole one.

use brahma_engine::toolgrammar::{tools_by_name, Tools, CLOSE, OPEN};
use serde_json::{json, Map, Value};

use super::pyjson;

pub const MAX_TOOLS: usize = 128;
/// Of the specs, as JSON.
pub const MAX_TOOLS_BYTES: usize = 256_000;
pub const MAX_STOPS: usize = 4;
pub const MAX_STOP_CHARS: usize = 64;

fn good_name(s: &str) -> bool {
    let n = s.chars().count();
    (1..=64).contains(&n)
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
}

/// `tools` as the chat template takes them (`[{"type": "function", "function": {...}}]`), checked
/// at the API boundary; a bare {name, description, parameters | input_schema} is wrapped. None for
/// no tools; Err with the message the API answers 400 with.
pub fn check_tools(tools: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(tools) = tools.filter(|t| pyjson::truthy(t)) else {
        return Ok(None);
    };
    let list = match tools {
        Value::Array(a) if a.len() <= MAX_TOOLS => a,
        _ => return Err(format!("tools: a list of at most {MAX_TOOLS}")),
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let f = match t {
            Value::Object(o) => o.get("function").unwrap_or(t),
            _ => &Value::Null,
        };
        let name = f
            .as_object()
            .and_then(|o| o.get("name"))
            .and_then(Value::as_str)
            .filter(|n| good_name(n));
        let (Some(fo), Some(name)) = (f.as_object(), name) else {
            return Err(
                "tools: each needs a name of letters, digits and _ . : - (at most 64)".into(),
            );
        };
        let params = match fo.get("parameters") {
            Some(p) => p.clone(),
            None => fo.get("input_schema").cloned().unwrap_or(Value::Null),
        };
        let params = if pyjson::truthy(&params) {
            params
        } else {
            json!({"type": "object", "properties": {}})
        };
        if !params.is_object() {
            return Err(format!(
                "tools: {name}'s parameters must be a JSON Schema object"
            ));
        }
        let description = match fo.get("description") {
            Some(d) if pyjson::truthy(d) => pyjson::str_of(d),
            _ => String::new(),
        };
        out.push(json!({"type": "function", "function": {
            "name": name, "description": description, "parameters": params}}));
    }
    let out = Value::Array(out);
    if pyjson::chars(&pyjson::dumps(&out)) > MAX_TOOLS_BYTES {
        return Err(format!(
            "tools: at most {} kB of specs",
            MAX_TOOLS_BYTES / 1000
        ));
    }
    let mut names: Vec<&str> = out
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    let n = names.len();
    names.sort_unstable();
    names.dedup();
    if names.len() != n {
        return Err("tools: names must be unique".into());
    }
    Ok(Some(out))
}

/// The stop strings of a request: none, one string, or a list of at most MAX_STOPS strings of
/// 1..=MAX_STOP_CHARS characters.
pub fn check_stop(stop: Option<&Value>) -> Result<Vec<String>, String> {
    let bad = || format!("stop: at most {MAX_STOPS} strings of 1-{MAX_STOP_CHARS} characters");
    match stop {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if (1..=MAX_STOP_CHARS).contains(&s.chars().count()) {
                Ok(vec![s.clone()])
            } else {
                Err(bad())
            }
        }
        Some(Value::Array(a)) if a.len() <= MAX_STOPS => a
            .iter()
            .map(|s| match s.as_str() {
                Some(s) if (1..=MAX_STOP_CHARS).contains(&s.chars().count()) => Ok(s.to_string()),
                _ => Err(bad()),
            })
            .collect(),
        Some(_) => Err(bad()),
    }
}

// -- toolcalls.parse ---------------------------------------------------------------------------

/// The text with every `<think>...</think>` (or an unclosed one to the end) removed.
fn drop_thinking(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("<think>") {
        out.push_str(&rest[..i]);
        let after = &rest[i + "<think>".len()..];
        match after.find("</think>") {
            Some(j) => rest = &after[j + "</think>".len()..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Each `<tool_call>` body (to its `</tool_call>` or the end), and the text outside them.
fn split_calls(text: &str) -> (Vec<&str>, String) {
    let mut bodies = Vec::new();
    let mut outside = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(OPEN) {
        outside.push_str(&rest[..i]);
        let after = &rest[i + OPEN.len()..];
        match after.find(CLOSE) {
            Some(j) => {
                bodies.push(&after[..j]);
                rest = &after[j + CLOSE.len()..];
            }
            None => {
                bodies.push(after);
                rest = "";
                break;
            }
        }
    }
    outside.push_str(rest);
    (bodies, outside)
}

/// `<function=NAME>...` at the start of a call: (NAME, the body to `</function>` or the end).
fn xml_function(body: &str) -> Option<(&str, &str)> {
    let rest = body.strip_prefix("<function=")?;
    let end = rest.find(|c: char| c == '>' || c.is_whitespace())?;
    if end == 0 || !rest[end..].starts_with('>') {
        return None;
    }
    let name = &rest[..end];
    let inner = &rest[end + 1..];
    let inner = match inner.find("</function>") {
        Some(j) => &inner[..j],
        None => inner,
    };
    Some((name, inner))
}

/// Every `<parameter=KEY>\n?value\n?</parameter>` in an XML call, as strings (later keys win).
fn xml_parameters(body: &str) -> Map<String, Value> {
    let mut out = Map::new();
    let mut pos = 0;
    while let Some(i) = body[pos..].find("<parameter=") {
        let start = pos + i;
        let rest = &body[start + "<parameter=".len()..];
        let end = rest.find(|c: char| c == '>' || c.is_whitespace());
        let Some(end) = end.filter(|&e| e > 0 && rest[e..].starts_with('>')) else {
            pos = start + 1;
            continue;
        };
        let key = &rest[..end];
        let value_start = &rest[end + 1..];
        let Some(close) = value_start.find("</parameter>") else {
            break;
        };
        let mut v = &value_start[..close];
        v = v.strip_prefix('\n').unwrap_or(v);
        v = v.strip_suffix('\n').unwrap_or(v);
        out.insert(key.to_string(), Value::String(v.to_string()));
        pos = start + "<parameter=".len() + end + 1 + close + "</parameter>".len();
    }
    out
}

/// MiniCPM5's call from its NAME on (what follows ATTR_OPEN): `NAME"><param name="KEY">value...`.
/// None when it names none of the request's tools: a reply may be about such markup.
fn attr_call(body: &str, tools: &Tools) -> Option<Value> {
    let (name, mut rest) = body.split_once("\">")?;
    let mut args = Map::new();
    while let Some((_, after)) = rest.split_once("<param name=\"") {
        let Some((key, value)) = after.split_once("\">") else {
            break;
        };
        let (value, end) = match value.strip_prefix("<![CDATA[") {
            Some(v) => (v, "]]></param>"),
            None => (value, "</param>"),
        };
        let Some((value, after)) = value.split_once(end) else {
            break;
        };
        args.insert(key.to_string(), Value::String(value.to_string()));
        rest = after;
    }
    type_values(&mut args, tools.get(name)?);
    Some(json!({"name": name, "arguments": args}))
}

fn json_call(body: &str) -> Result<Value, String> {
    let obj: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let o = obj
        .as_object()
        .ok_or_else(|| "'list' object has no attribute 'get'".to_string())?;
    let mut args = match o.get("arguments") {
        Some(a) => a.clone(),
        None => o.get("parameters").cloned().unwrap_or_else(|| json!({})),
    };
    if let Value::String(s) = &args {
        args = serde_json::from_str(s).map_err(|e| e.to_string())?;
    }
    match (o.get("name").and_then(Value::as_str), args.is_object()) {
        (Some(name), true) => Ok(json!({"name": name, "arguments": args})),
        _ => Err("needs a string name and an object of arguments".into()),
    }
}

/// One call's body: `{"name", "arguments"}`, or `{"error"}` when it can't be read. With `tools`,
/// an XML call's values, which the format writes as text, get their schema's types.
fn read_call(body: &str, tools: Option<&Tools>) -> Value {
    let body = body.trim();
    if let Some((name, inner)) = xml_function(body) {
        let mut args = xml_parameters(inner);
        if let Some(schema) = tools.and_then(|t| t.get(name)) {
            type_values(&mut args, schema);
        }
        return json!({"name": name, "arguments": args});
    }
    match json_call(body) {
        Ok(c) => c,
        Err(e) => json!({
            "error": format!("unreadable tool call ({e}): {}", pyjson::cut(body, 200))
        }),
    }
}

/// A value of this schema is written as plain text in an XML call, not as JSON (the rule the
/// call grammar, engine toolgrammar.rs, writes them by).
fn plain_text(schema: &Value) -> bool {
    if let Some(e) = schema.get("enum").and_then(Value::as_array) {
        return e.iter().all(Value::is_string);
    }
    match schema.get("type") {
        Some(Value::Null) | None => match ["anyOf", "oneOf"]
            .iter()
            .find_map(|k| schema.get(*k).and_then(Value::as_array))
        {
            Some(any) => any.iter().any(plain_text),
            None => true,
        },
        Some(t) => t == "string",
    }
}

/// The XML call's string values read as the JSON their schema asks for; one that isn't JSON
/// stays the text the model wrote.
fn type_values(args: &mut Map<String, Value>, schema: &Value) {
    for (k, v) in args.iter_mut() {
        let Some(p) = schema.get("properties").and_then(|p| p.get(k)) else {
            continue;
        };
        if plain_text(p) {
            continue;
        }
        if let Some(typed) = v.as_str().and_then(|s| serde_json::from_str(s).ok()) {
            *v = typed;
        }
    }
}

/// A reply -> (its text outside tool calls, `[{"name", "arguments"} | {"error"}]`).
pub fn parse(text: &str) -> (String, Vec<Value>) {
    let text = drop_thinking(text);
    let (bodies, outside) = split_calls(&text);
    let calls = bodies.into_iter().map(|b| read_call(b, None)).collect();
    (outside.trim().to_string(), calls)
}

// -- OpenAI tool calls ---------------------------------------------------------------------------

fn call_id() -> String {
    use rand::RngCore;
    let mut b = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut b);
    format!("call_{}", hex::encode(b))
}

/// One OpenAI function tool call; arguments are always a JSON string.
pub fn tool_call(name: &str, arguments: Option<&Value>, id: Option<&Value>) -> Value {
    let arguments = match arguments {
        Some(Value::String(s)) => {
            if serde_json::from_str::<Value>(s).is_ok() {
                s.clone()
            } else {
                pyjson::dumps(&Value::String(s.clone()))
            }
        }
        Some(Value::Null) | None => "{}".to_string(),
        Some(other) => pyjson::dumps(other),
    };
    let id = match id {
        Some(v) if pyjson::truthy(v) => v.clone(),
        _ => Value::String(call_id()),
    };
    json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
}

/// Tool calls from a reply or an engine's result as OpenAI function calls: (content when the
/// value carries one, the calls). Accepts {"content", "tool_calls" | "calls"}, one call
/// ({"name", ...} or {"function": ...}), or a list of calls; anything without a name is dropped.
pub fn normalise(raw: &Value) -> (Option<String>, Vec<Value>) {
    let mut content = None;
    let mut raw = raw.clone();
    if let Value::Object(o) = &raw {
        if let Some(c) = o.get("content") {
            content = c.as_str().map(str::to_string);
        }
        raw = if let Some(t) = o.get("tool_calls") {
            t.clone()
        } else if let Some(t) = o.get("calls") {
            t.clone()
        } else if o.contains_key("name") || o.contains_key("function") {
            Value::Array(vec![raw.clone()])
        } else {
            return (content, Vec::new());
        };
    }
    if raw.is_object() {
        raw = Value::Array(vec![raw]);
    }
    let Value::Array(items) = raw else {
        return (content, Vec::new());
    };
    let mut calls = Vec::new();
    for item in &items {
        let Some(io) = item.as_object() else { continue };
        let empty = Map::new();
        let f = match io.get("function") {
            Some(Value::Object(f)) => f,
            Some(_) => &empty,
            None => io,
        };
        let Some(name) = f
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
        else {
            continue;
        };
        let default = json!({});
        let args = f
            .get("arguments")
            .or_else(|| io.get("arguments"))
            .unwrap_or(&default);
        calls.push(tool_call(name, Some(args), io.get("id")));
    }
    (content, calls)
}

/// Qwen-style `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks: (the text without
/// them, or the whole text when none parsed; the calls). An unclosed block stays in the text.
pub fn inline_tool_calls(text: &str) -> (String, Vec<Value>) {
    if !text.contains(OPEN) {
        return (text.to_string(), Vec::new());
    }
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(OPEN) {
        content.push_str(&rest[..i]);
        let after = &rest[i + OPEN.len()..];
        let Some(j) = after.find(CLOSE) else {
            content.push_str(OPEN);
            content.push_str(after);
            rest = "";
            break;
        };
        let block = &after[..j];
        rest = &after[j + CLOSE.len()..];
        if let Ok(obj) = serde_json::from_str::<Value>(block.trim()) {
            calls.extend(normalise(&obj).1);
        }
    }
    content.push_str(rest);
    if calls.is_empty() {
        (text.to_string(), calls)
    } else {
        (content.trim().to_string(), calls)
    }
}

/// The calls in a reply to a request that named no tools: `parse`'s when it found named ones (its text outside the calls is the
/// content), else the Qwen blocks `inline_tool_calls` reads.
pub fn parse_tool_text(text: &str) -> (String, Vec<Value>) {
    let (content, found) = parse(text);
    let (_, calls) = normalise(&Value::Array(found));
    if !calls.is_empty() {
        return (content, calls);
    }
    inline_tool_calls(text)
}

// -- a reply read as it is written ---------------------------------------------------------------

const THINK: &str = "<think>";
const UNTHINK: &str = "</think>";
const ATTR_OPEN: &str = "<function name=\"";
const ATTR_CLOSE: &str = "</function>";

/// A part of a reply that can go out before the reply ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    Thinking(String),
}

#[derive(Clone, Copy, PartialEq)]
enum At {
    Text,
    Think,
    Call,
    /// a call in MiniCPM5's format
    AttrCall,
}

impl At {
    /// The tags that end this part of a reply, and what each starts.
    fn tags(self) -> &'static [(&'static str, At)] {
        match self {
            At::Text => &[
                (OPEN, At::Call),
                (ATTR_OPEN, At::AttrCall),
                (THINK, At::Think),
            ],
            At::Think => &[(UNTHINK, At::Text)],
            At::Call => &[(CLOSE, At::Text)],
            At::AttrCall => &[(ATTR_CLOSE, At::Text)],
        }
    }

    fn is_call(self) -> bool {
        matches!(self, At::Call | At::AttrCall)
    }
}

/// Text sent without the whitespace around it: what may turn out to be the end is kept back.
#[derive(Default)]
struct Trimmed {
    started: bool,
    space: String,
}

impl Trimmed {
    fn push(&mut self, s: &str) -> Option<String> {
        let s = if self.started { s } else { s.trim_start() };
        let body = s.trim_end();
        if body.is_empty() {
            self.space.push_str(s);
            return None;
        }
        self.started = true;
        let out = std::mem::take(&mut self.space) + body;
        self.space.push_str(&s[body.len()..]);
        Some(out)
    }
}

/// Splits a reply to a request with tools into its text, its thinking and its calls as the
/// tokens come. Text goes out at once; only what may be a tag, and the calls themselves, are
/// held. A call drafted inside `<think>` is thinking, not a call.
pub struct ReplyReader {
    tools: Tools,
    at: At,
    /// the reply's text not yet sorted: in a call, its whole body so far
    buf: String,
    text: Trimmed,
    thinking: Trimmed,
    /// a reply that opens as a JSON object: a small model often writes its call without the
    /// tags, so it is held to its end and read as one (`bare_call`)
    bare: String,
    /// as OpenAI function calls
    calls: Vec<Value>,
}

/// Whether a reply that starts with `s` may still be a call without its tags: a JSON object,
/// alone or in a code fence.
fn may_be_bare(s: &str) -> bool {
    let s = s.trim_start();
    let inner = s
        .strip_prefix("```")
        .map(|r| r.strip_prefix("json").unwrap_or(r).trim_start());
    match inner {
        Some(r) => r.is_empty() || r.starts_with('{') || "json".starts_with(r),
        None => s.starts_with('{') || (!s.is_empty() && "```".starts_with(s)),
    }
}

/// The call a whole reply makes when it is nothing but one, without the tags, for one of the
/// request's own tools.
fn bare_call(s: &str, tools: &Tools) -> Option<Value> {
    let s = s.trim();
    let body = match s.strip_prefix("```") {
        Some(r) => r.strip_prefix("json").unwrap_or(r).strip_suffix("```")?,
        None => s,
    };
    let call = json_call(body.trim()).ok()?;
    let known = call["name"].as_str().is_some_and(|n| tools.contains_key(n));
    known.then_some(call)
}

/// How much of the end of `s` may be the start of a tag that ends `at`.
fn tag_start(s: &str, at: At) -> usize {
    at.tags()
        .iter()
        .flat_map(|(t, _)| (1..t.len()).filter(|&n| s.ends_with(&t[..n])))
        .max()
        .unwrap_or(0)
}

impl ReplyReader {
    /// `tools`: the request's, as `check_tools` returned them.
    pub fn new(tools: &Value) -> ReplyReader {
        ReplyReader {
            tools: tools_by_name(tools),
            at: At::Text,
            buf: String::new(),
            text: Trimmed::default(),
            thinking: Trimmed::default(),
            bare: String::new(),
            calls: Vec::new(),
        }
    }

    fn emit(&mut self, s: &str, out: &mut Vec<Piece>) {
        match self.at {
            At::Think => out.extend(self.thinking.push(s).map(Piece::Thinking)),
            _ if self.text.started => out.extend(self.text.push(s).map(Piece::Text)),
            _ => {
                self.bare.push_str(s);
                if !may_be_bare(&self.bare) {
                    let s = std::mem::take(&mut self.bare);
                    out.extend(self.text.push(&s).map(Piece::Text));
                }
            }
        }
    }

    /// A call's body, and the tag that ended it. One that can't be read stays where it is, as text.
    fn call(&mut self, body: &str, close: &str, out: &mut Vec<Piece>) {
        let (open, call) = match self.at {
            At::AttrCall => (ATTR_OPEN, attr_call(body, &self.tools)),
            _ => (OPEN, Some(read_call(body, Some(&self.tools)))),
        };
        let raw = [open, body, close].concat();
        let mut found = call.map_or_else(Vec::new, |c| normalise(&c).1);
        if found.is_empty() {
            found = inline_tool_calls(&raw).1;
        }
        if found.is_empty() {
            out.extend(self.text.push(&raw).map(Piece::Text));
        }
        self.calls.extend(found);
    }

    pub fn push(&mut self, token: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        // a call is searched for its end only where the new text can hold it
        let mut from = if self.at.is_call() {
            self.buf.len() - tag_start(&self.buf, self.at)
        } else {
            0
        };
        self.buf.push_str(token);
        loop {
            let found = self
                .at
                .tags()
                .iter()
                .filter_map(|&(t, to)| self.buf[from..].find(t).map(|i| (from + i, t, to)))
                .min_by_key(|f| f.0);
            let Some((i, tag, to)) = found else { break };
            let rest = self.buf.split_off(i + tag.len());
            let mut part = std::mem::replace(&mut self.buf, rest);
            part.truncate(i);
            if self.at.is_call() {
                self.call(&part, tag, &mut out);
            } else {
                self.emit(&part, &mut out);
            }
            self.at = to;
            from = 0;
        }
        if !self.at.is_call() {
            let held = self
                .buf
                .split_off(self.buf.len() - tag_start(&self.buf, self.at));
            let part = std::mem::replace(&mut self.buf, held);
            self.emit(&part, &mut out);
        }
        out
    }

    /// The end of the reply: what was still held (a call left open ends with it), and the calls
    /// as OpenAI function calls.
    pub fn finish(mut self) -> (Vec<Piece>, Vec<Value>) {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        if self.at.is_call() {
            self.call(&rest, "", &mut out);
        } else {
            self.emit(&rest, &mut out);
        }
        match bare_call(&self.bare, &self.tools) {
            Some(call) => self.calls.extend(normalise(&call).1),
            None => out.extend(self.text.push(&self.bare).map(Piece::Text)),
        }
        (out, self.calls)
    }
}

// -- a conversation's earlier calls --------------------------------------------------------------

/// The assistant messages' `tool_calls` with their arguments as an object: OpenAI's clients send
/// the JSON string they were given, and Qwen3-Coder's chat template can't render one.
pub fn open_arguments(messages: &mut [Value]) -> Result<(), String> {
    for (i, m) in messages.iter_mut().enumerate() {
        let calls = match m.get_mut("tool_calls") {
            None | Some(Value::Null) => continue,
            Some(Value::Array(a)) => a,
            Some(_) => return Err(format!("messages[{i}]: tool_calls must be a list")),
        };
        for c in calls {
            let f = match c.get_mut("function") {
                Some(Value::Object(f)) if f.get("name").is_some_and(Value::is_string) => f,
                _ => {
                    return Err(format!(
                        "messages[{i}]: each tool call needs a function with a name"
                    ))
                }
            };
            let args = match f.get("arguments") {
                None | Some(Value::Null) => Some(json!({})),
                Some(Value::String(s)) if s.trim().is_empty() => Some(json!({})),
                Some(Value::String(s)) => serde_json::from_str(s).ok(),
                Some(v) => Some(v.clone()),
            };
            let Some(args) = args.filter(Value::is_object) else {
                return Err(format!(
                    "messages[{i}]: a tool call's arguments must be a JSON object"
                ));
            };
            f.insert("arguments".into(), args);
        }
    }
    Ok(())
}
