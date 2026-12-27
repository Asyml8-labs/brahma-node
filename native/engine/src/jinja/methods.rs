// SPDX-License-Identifier: AGPL-3.0-only
//! The Python methods of str, list and dict a template may call. Methods that change a list or
//! dict are refused, as in Jinja2's ImmutableSandboxedEnvironment.

use super::eval::{slice_indices, CallArgs};
use super::lexer::py_space;
use super::ops::str_format;
use super::value::{decode_key, encode_key, py_eq, Map, Obj, Value};
use crate::{err, Result};

const STR_METHODS: &[&str] = &[
    "capitalize",
    "casefold",
    "center",
    "count",
    "endswith",
    "find",
    "format",
    "index",
    "isalnum",
    "isalpha",
    "isascii",
    "isdecimal",
    "isdigit",
    "isidentifier",
    "islower",
    "isnumeric",
    "isspace",
    "istitle",
    "isupper",
    "join",
    "ljust",
    "lower",
    "lstrip",
    "partition",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rjust",
    "rpartition",
    "rsplit",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "strip",
    "swapcase",
    "title",
    "upper",
    "zfill",
    "expandtabs",
    "format_map",
];
const LIST_METHODS: &[&str] = &["count", "index", "copy"];
const LIST_MUTATING: &[&str] = &[
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort",
];
const DICT_METHODS: &[&str] = &["copy", "get", "items", "keys", "values"];
const DICT_MUTATING: &[&str] = &["clear", "pop", "popitem", "setdefault", "update"];

/// The bound method `obj.name`, an unsafe placeholder for a refused one, or None.
pub(crate) fn lookup(obj: &Value, name: &str) -> Option<Value> {
    let (safe, unsafe_): (&[&str], &[&str]) = match obj {
        Value::Str(_) | Value::Markup(_) => (STR_METHODS, &[]),
        Value::List(_) => (LIST_METHODS, LIST_MUTATING),
        Value::Tuple(_) => (&["count", "index"], &[]),
        Value::Map(_) => (DICT_METHODS, DICT_MUTATING),
        Value::Float(_) => (&["is_integer"], &[]),
        _ => (&[], &[]),
    };
    if safe.contains(&name) {
        return Some(Value::obj(Obj::Method(obj.clone(), name.into())));
    }
    if unsafe_.contains(&name) {
        return Some(Value::undefined(format!(
            "access to attribute '{}' of '{}' object is unsafe.",
            name,
            obj.type_name()
        )));
    }
    None
}

fn arg_str<'a>(v: &'a Value, what: &str) -> Result<&'a str> {
    v.as_str()
        .ok_or_else(|| err(format!("{} must be str, not {}", what, v.type_name())))
}

fn opt_int(v: &Option<Value>) -> Result<Option<i64>> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(v) => v.as_int().map(Some).ok_or_else(|| {
            err(format!(
                "slice indices must be integers or None, not {}",
                v.type_name()
            ))
        }),
    }
}

/// The characters of `s` in [start, end) as Python's str methods clamp them.
fn window(chars: &[char], start: &Option<Value>, end: &Option<Value>) -> Result<(usize, usize)> {
    let (a, b, _) = slice_indices(chars.len() as i64, opt_int(start)?, opt_int(end)?, None)?;
    Ok((a as usize, (b.max(a)) as usize))
}

fn find_chars(hay: &[char], needle: &[char], from: usize, to: usize, rev: bool) -> Option<usize> {
    if needle.len() > to.saturating_sub(from) {
        return None;
    }
    let last = to - needle.len();
    if rev {
        (from..=last)
            .rev()
            .find(|&i| hay[i..i + needle.len()] == *needle)
    } else {
        (from..=last).find(|&i| hay[i..i + needle.len()] == *needle)
    }
}

pub(crate) fn strip_chars<'a>(s: &'a str, chars: Option<&str>, left: bool, right: bool) -> &'a str {
    let f = |c: char| match chars {
        Some(cs) => cs.contains(c),
        None => py_space(c),
    };
    let mut r = s;
    if left {
        r = r.trim_start_matches(f);
    }
    if right {
        r = r.trim_end_matches(f);
    }
    r
}

/// Python's str.split / rsplit.
pub(crate) fn split(s: &str, sep: Option<&str>, maxsplit: i64, rev: bool) -> Result<Vec<String>> {
    let max = if maxsplit < 0 {
        usize::MAX
    } else {
        maxsplit as usize
    };
    match sep {
        Some("") => Err(err("empty separator")),
        Some(sep) => {
            let mut parts: Vec<String> = Vec::new();
            if rev {
                let mut rest = s;
                while parts.len() < max {
                    match rest.rfind(sep) {
                        Some(i) => {
                            parts.push(rest[i + sep.len()..].to_string());
                            rest = &rest[..i];
                        }
                        None => break,
                    }
                }
                parts.push(rest.to_string());
                parts.reverse();
            } else {
                let mut rest = s;
                while parts.len() < max {
                    match rest.find(sep) {
                        Some(i) => {
                            parts.push(rest[..i].to_string());
                            rest = &rest[i + sep.len()..];
                        }
                        None => break,
                    }
                }
                parts.push(rest.to_string());
            }
            Ok(parts)
        }
        None => {
            let mut parts: Vec<String> = Vec::new();
            if rev {
                let mut rest = s.trim_end_matches(py_space);
                while !rest.is_empty() {
                    if parts.len() == max {
                        parts.push(rest.to_string());
                        rest = "";
                        break;
                    }
                    match rest.rfind(py_space) {
                        Some(i) => {
                            let ch = rest[i..].chars().next().map_or(1, |c| c.len_utf8());
                            parts.push(rest[i + ch..].to_string());
                            rest = rest[..i].trim_end_matches(py_space);
                        }
                        None => {
                            parts.push(rest.to_string());
                            rest = "";
                        }
                    }
                }
                let _ = rest;
                parts.reverse();
            } else {
                let mut rest = s.trim_start_matches(py_space);
                while !rest.is_empty() {
                    if parts.len() == max {
                        parts.push(rest.to_string());
                        break;
                    }
                    match rest.find(py_space) {
                        Some(i) => {
                            parts.push(rest[..i].to_string());
                            rest = rest[i..].trim_start_matches(py_space);
                        }
                        None => {
                            parts.push(rest.to_string());
                            break;
                        }
                    }
                }
            }
            Ok(parts)
        }
    }
}

/// Python's str.splitlines boundaries.
fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{b}'
            | '\u{c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

pub(crate) fn splitlines(s: &str, keepends: bool) -> Vec<String> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut start = 0;
    while i < cs.len() {
        if is_line_break(cs[i]) {
            let mut end = i + 1;
            if cs[i] == '\r' && cs.get(i + 1) == Some(&'\n') {
                end += 1;
            }
            let line: String = if keepends {
                cs[start..end].iter().collect()
            } else {
                cs[start..i].iter().collect()
            };
            out.push(line);
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < cs.len() {
        out.push(cs[start..].iter().collect());
    }
    out
}

fn is_cased(c: char) -> bool {
    c.is_lowercase()
        || c.is_uppercase()
        || (c.to_uppercase().next() != Some(c))
        || (c.to_lowercase().next() != Some(c))
}

/// Python's str.title.
pub(crate) fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for c in s.chars() {
        if prev_cased {
            out.extend(c.to_lowercase());
        } else {
            out.push_str(&title_case(c));
        }
        prev_cased = is_cased(c);
    }
    out
}

fn title_case(c: char) -> String {
    match c {
        'ǆ' | 'ǅ' | 'Ǆ' => "ǅ".into(),
        'ǉ' | 'ǈ' | 'Ǉ' => "ǈ".into(),
        'ǌ' | 'ǋ' | 'Ǌ' => "ǋ".into(),
        'ǳ' | 'ǲ' | 'Ǳ' => "ǲ".into(),
        c => c.to_uppercase().collect(),
    }
}

/// Python's str.capitalize.
pub(crate) fn py_capitalize(s: &str) -> String {
    let mut cs = s.chars();
    match cs.next() {
        None => String::new(),
        Some(f) => {
            let mut out = title_case(f);
            out.extend(cs.flat_map(|c| c.to_lowercase()));
            out
        }
    }
}

pub(crate) fn py_lower(s: &str) -> String {
    s.to_lowercase()
}

pub(crate) fn py_upper(s: &str) -> String {
    s.to_uppercase()
}

fn justify(s: &str, width: i64, fill: char, how: char) -> String {
    let n = s.chars().count() as i64;
    if width <= n {
        return s.to_string();
    }
    let pad = (width - n) as usize;
    let f = |k: usize| std::iter::repeat(fill).take(k).collect::<String>();
    match how {
        '<' => format!("{}{}", s, f(pad)),
        '>' => format!("{}{}", f(pad), s),
        _ => {
            // Python's center puts the extra space on the right unless the width is odd
            let left = pad / 2 + (pad & width as usize & 1);
            format!("{}{}{}", f(left), s, f(pad - left))
        }
    }
}

pub(crate) fn center(s: &str, width: i64, fill: char) -> String {
    justify(s, width, fill, '^')
}

fn fill_char(v: &Option<Value>) -> Result<char> {
    match v {
        None => Ok(' '),
        Some(Value::Str(s)) if s.chars().count() == 1 => Ok(s.chars().next().unwrap_or(' ')),
        Some(_) => Err(err("The fill character must be exactly one character long")),
    }
}

fn affix_match(
    s: &str,
    v: &Value,
    start: &Option<Value>,
    end: &Option<Value>,
    ends: bool,
    name: &str,
) -> Result<bool> {
    let chars: Vec<char> = s.chars().collect();
    let (a, b) = window(&chars, start, end)?;
    let sub: String = if a <= b {
        chars[a..b].iter().collect()
    } else {
        String::new()
    };
    let one = |p: &Value| -> Result<bool> {
        let p = p.as_str().ok_or_else(|| {
            err(format!(
                "{} first arg must be str or a tuple of str, not {}",
                name,
                p.type_name()
            ))
        })?;
        if a > chars.len() {
            return Ok(false);
        }
        Ok(if ends {
            sub.ends_with(p)
        } else {
            sub.starts_with(p)
        })
    };
    match v {
        Value::Tuple(items) => {
            for p in items.iter() {
                if one(p)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        p => one(p),
    }
}

pub(crate) fn call(recv: &Value, name: &str, args: CallArgs) -> Result<Value> {
    match recv {
        Value::Str(s) | Value::Markup(s) => str_method(s, name, args),
        Value::List(l) | Value::Tuple(l) => match name {
            "copy" => {
                args.bind("copy", &[])?;
                Ok(Value::from(l.to_vec()))
            }
            "count" => {
                let a = args.bind("count", &["value"])?;
                let v = a[0]
                    .clone()
                    .ok_or_else(|| err("count() takes exactly one argument (0 given)"))?;
                Ok(Value::from(l.iter().filter(|x| py_eq(x, &v)).count()))
            }
            "index" => {
                let a = args.bind("index", &["value", "start", "stop"])?;
                let v = a[0]
                    .clone()
                    .ok_or_else(|| err("index expected at least 1 argument, got 0"))?;
                let (from, to, _) =
                    slice_indices(l.len() as i64, opt_int(&a[1])?, opt_int(&a[2])?, None)?;
                (from.max(0)..to.max(0))
                    .find(|&i| py_eq(&l[i as usize], &v))
                    .map(Value::Int)
                    .ok_or_else(|| err(format!("{} is not in list", v.repr().unwrap_or_default())))
            }
            _ => Err(err(format!(
                "'{}' object has no attribute '{}'",
                recv.type_name(),
                name
            ))),
        },
        Value::Map(m) => dict_method(m, name, args),
        Value::Float(f) if name == "is_integer" => Ok(Value::Bool(f.fract() == 0.0)),
        _ => Err(err(format!(
            "'{}' object has no attribute '{}'",
            recv.type_name(),
            name
        ))),
    }
}

fn dict_method(m: &Map, name: &str, args: CallArgs) -> Result<Value> {
    match name {
        "get" => {
            let a = args.bind("get", &["key", "default"])?;
            let k = a[0]
                .clone()
                .ok_or_else(|| err("get expected at least 1 argument, got 0"))?;
            let d = a[1].clone().unwrap_or(Value::None);
            Ok(m.get(&encode_key(&k)?).cloned().unwrap_or(d))
        }
        "items" => {
            args.bind("items", &[])?;
            Ok(Value::from(
                m.iter()
                    .map(|(k, v)| Value::tuple(vec![decode_key(k), v.clone()]))
                    .collect::<Vec<_>>(),
            ))
        }
        "keys" => {
            args.bind("keys", &[])?;
            Ok(Value::from(
                m.keys().map(|k| decode_key(k)).collect::<Vec<_>>(),
            ))
        }
        "values" => {
            args.bind("values", &[])?;
            Ok(Value::from(m.values().cloned().collect::<Vec<_>>()))
        }
        "copy" => {
            args.bind("copy", &[])?;
            Ok(Value::from(m.clone()))
        }
        _ => Err(err(format!("'dict' object has no attribute '{}'", name))),
    }
}

fn str_method(s: &str, name: &str, args: CallArgs) -> Result<Value> {
    let strs = |v: Vec<String>| Value::from(v.into_iter().map(Value::from).collect::<Vec<_>>());
    Ok(match name {
        "format" => Value::from(str_format(s, &args.pos, &args.kw)?),
        "format_map" => {
            let a = args.bind("format_map", &["mapping"])?;
            let m = a[0]
                .clone()
                .ok_or_else(|| err("format_map() takes exactly one argument (0 given)"))?;
            let kw: Vec<(String, Value)> = match &m {
                Value::Map(m) => m.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                _ => return Err(err("format_map() argument must be a mapping")),
            };
            Value::from(str_format(s, &[], &kw)?)
        }
        "strip" | "lstrip" | "rstrip" => {
            let a = args.bind(name, &["chars"])?;
            let chars = match &a[0] {
                None | Some(Value::None) => None,
                Some(v) => Some(arg_str(v, &format!("{} arg", name))?.to_string()),
            };
            Value::from(strip_chars(
                s,
                chars.as_deref(),
                name != "rstrip",
                name != "lstrip",
            ))
        }
        "split" | "rsplit" => {
            let a = args.bind(name, &["sep", "maxsplit"])?;
            let sep = match &a[0] {
                None | Some(Value::None) => None,
                Some(v) => Some(arg_str(v, "sep")?.to_string()),
            };
            let max = match &a[1] {
                None => -1,
                Some(v) => v
                    .as_int()
                    .ok_or_else(|| err("maxsplit must be an integer"))?,
            };
            strs(split(s, sep.as_deref(), max, name == "rsplit")?)
        }
        "splitlines" => {
            let a = args.bind("splitlines", &["keepends"])?;
            strs(splitlines(s, a[0].as_ref().is_some_and(|v| v.truthy())))
        }
        "startswith" | "endswith" => {
            let a = args.bind(name, &["prefix", "start", "end"])?;
            let p = a[0]
                .clone()
                .ok_or_else(|| err(format!("{}() takes at least 1 argument (0 given)", name)))?;
            Value::Bool(affix_match(s, &p, &a[1], &a[2], name == "endswith", name)?)
        }
        "replace" => {
            let a = args.bind("replace", &["old", "new", "count"])?;
            let old = arg_str(
                a[0].as_ref()
                    .ok_or_else(|| err("replace expected at least 2 arguments, got 0"))?,
                "replace() argument 1",
            )?;
            let new = arg_str(
                a[1].as_ref()
                    .ok_or_else(|| err("replace expected at least 2 arguments, got 1"))?,
                "replace() argument 2",
            )?;
            let count = match &a[2] {
                None => -1,
                Some(v) => v.as_int().ok_or_else(|| err("count must be an integer"))?,
            };
            Value::from(py_replace(s, old, new, count)?)
        }
        "find" | "rfind" | "index" | "rindex" | "count" => {
            let a = args.bind(name, &["sub", "start", "end"])?;
            let sub = arg_str(
                a[0].as_ref()
                    .ok_or_else(|| err(format!("{} expected at least 1 argument, got 0", name)))?,
                "must be str",
            )?;
            let chars: Vec<char> = s.chars().collect();
            let needle: Vec<char> = sub.chars().collect();
            let (from, to) = window(&chars, &a[1], &a[2])?;
            if name == "count" {
                if from > chars.len() {
                    return Ok(Value::Int(0));
                }
                if needle.is_empty() {
                    return Ok(Value::from(to.saturating_sub(from) + 1));
                }
                let mut n = 0;
                let mut i = from;
                while let Some(j) = find_chars(&chars, &needle, i, to, false) {
                    n += 1;
                    i = j + needle.len();
                }
                return Ok(Value::from(n));
            }
            let found = if from > chars.len() {
                None
            } else {
                find_chars(&chars, &needle, from, to, name.starts_with('r'))
            };
            match found {
                Some(i) => Value::from(i),
                None if name.ends_with("find") => Value::Int(-1),
                None => return Err(err("substring not found")),
            }
        }
        "join" => {
            let a = args.bind("join", &["iterable"])?;
            let items = a[0]
                .clone()
                .ok_or_else(|| err("join() takes exactly one argument (0 given)"))?
                .iter_values()?;
            let mut parts = Vec::with_capacity(items.len());
            for (i, v) in items.iter().enumerate() {
                parts.push(
                    v.as_str()
                        .ok_or_else(|| {
                            err(format!(
                                "sequence item {}: expected str instance, {} found",
                                i,
                                v.type_name()
                            ))
                        })?
                        .to_string(),
                );
            }
            super::filters::check_join(&parts, s)?;
            Value::from(parts.join(s))
        }
        "upper" => Value::from(py_upper(s)),
        "lower" => Value::from(py_lower(s)),
        "casefold" => Value::from(s.to_lowercase()),
        "swapcase" => Value::from(
            s.chars()
                .flat_map(|c| -> Vec<char> {
                    if c.is_uppercase() {
                        c.to_lowercase().collect()
                    } else if c.is_lowercase() {
                        c.to_uppercase().collect()
                    } else {
                        vec![c]
                    }
                })
                .collect::<String>(),
        ),
        "title" => Value::from(py_title(s)),
        "capitalize" => Value::from(py_capitalize(s)),
        "center" | "ljust" | "rjust" => {
            let a = args.bind(name, &["width", "fillchar"])?;
            let w = a[0]
                .as_ref()
                .and_then(|v| v.as_int())
                .ok_or_else(|| err(format!("{}() requires an integer width", name)))?;
            let how = match name {
                "ljust" => '<',
                "rjust" => '>',
                _ => '^',
            };
            Value::from(justify(s, w.min(1 << 20), fill_char(&a[1])?, how))
        }
        "zfill" => {
            let a = args.bind("zfill", &["width"])?;
            let w = a[0]
                .as_ref()
                .and_then(|v| v.as_int())
                .ok_or_else(|| err("zfill() requires an integer width"))?;
            let n = s.chars().count() as i64;
            if w <= n {
                Value::from(s)
            } else {
                let pad = "0".repeat((w.min(1 << 20) - n) as usize);
                match s.chars().next() {
                    Some(c @ ('+' | '-')) => Value::from(format!("{}{}{}", c, pad, &s[1..])),
                    _ => Value::from(format!("{}{}", pad, s)),
                }
            }
        }
        "partition" | "rpartition" => {
            let a = args.bind(name, &["sep"])?;
            let sep = arg_str(
                a[0].as_ref().ok_or_else(|| {
                    err(format!("{}() takes exactly one argument (0 given)", name))
                })?,
                "sep",
            )?;
            if sep.is_empty() {
                return Err(err("empty separator"));
            }
            let found = if name == "partition" {
                s.find(sep)
            } else {
                s.rfind(sep)
            };
            let parts = match found {
                Some(i) => [&s[..i], sep, &s[i + sep.len()..]],
                None if name == "partition" => [s, "", ""],
                None => ["", "", s],
            };
            Value::tuple(parts.iter().map(|p| Value::from(*p)).collect())
        }
        "removeprefix" | "removesuffix" => {
            let a = args.bind(name, &["affix"])?;
            let p = arg_str(
                a[0].as_ref().ok_or_else(|| {
                    err(format!("{}() takes exactly one argument (0 given)", name))
                })?,
                "affix",
            )?;
            Value::from(if name == "removeprefix" {
                s.strip_prefix(p).unwrap_or(s)
            } else {
                s.strip_suffix(p).unwrap_or(s)
            })
        }
        "expandtabs" => {
            let a = args.bind("expandtabs", &["tabsize"])?;
            let size = a[0]
                .as_ref()
                .and_then(|v| v.as_int())
                .unwrap_or(8)
                .clamp(0, 1 << 10) as usize;
            let mut out = String::new();
            let mut col = 0;
            for c in s.chars() {
                match c {
                    '\t' => {
                        if size > 0 {
                            let n = size - col % size;
                            if out.len() + n > super::eval::MAX_OUTPUT {
                                return Err(err("string too large"));
                            }
                            out.extend(std::iter::repeat(' ').take(n));
                            col += n;
                        }
                    }
                    '\n' | '\r' => {
                        out.push(c);
                        col = 0;
                    }
                    c => {
                        out.push(c);
                        col += 1;
                    }
                }
            }
            Value::from(out)
        }
        "isdigit" | "isdecimal" | "isnumeric" => {
            args.bind(name, &[])?;
            Value::Bool(
                !s.is_empty()
                    && s.chars().all(|c| {
                        if name == "isnumeric" {
                            c.is_numeric()
                        } else {
                            c.is_ascii_digit()
                                || ('\u{660}'..='\u{669}').contains(&c)
                                || ('\u{ff10}'..='\u{ff19}').contains(&c)
                        }
                    }),
            )
        }
        "isalpha" => Value::Bool(!s.is_empty() && s.chars().all(char::is_alphabetic)),
        "isalnum" => Value::Bool(!s.is_empty() && s.chars().all(char::is_alphanumeric)),
        "isascii" => Value::Bool(s.is_ascii()),
        "isspace" => Value::Bool(!s.is_empty() && s.chars().all(py_space)),
        "isidentifier" => Value::Bool(
            s.chars()
                .next()
                .is_some_and(|c| c == '_' || c.is_alphabetic())
                && s.chars().all(|c| c == '_' || c.is_alphanumeric()),
        ),
        "islower" => Value::Bool(s.chars().any(is_cased) && !s.chars().any(|c| c.is_uppercase())),
        "isupper" => Value::Bool(s.chars().any(is_cased) && !s.chars().any(|c| c.is_lowercase())),
        "istitle" => Value::Bool(s.chars().any(is_cased) && py_title(s) == s),
        _ => return Err(err(format!("'str' object has no attribute '{}'", name))),
    })
}

/// Python's str.replace, including an empty `old`.
pub(crate) fn py_replace(s: &str, old: &str, new: &str, count: i64) -> Result<String> {
    let max = if count < 0 {
        usize::MAX
    } else {
        count as usize
    };
    let hits = if old.is_empty() {
        s.chars().count().saturating_add(1)
    } else {
        s.matches(old).count()
    }
    .min(max);
    if hits.saturating_mul(new.len()).saturating_add(s.len()) > super::eval::MAX_OUTPUT {
        return Err(err("string too large"));
    }
    if old.is_empty() {
        let mut out = String::new();
        let mut n = 0;
        for c in s.chars() {
            if n < max {
                out.push_str(new);
                n += 1;
            }
            out.push(c);
        }
        if n < max {
            out.push_str(new);
        }
        if out.len() > super::eval::MAX_OUTPUT {
            return Err(err("string too large"));
        }
        return Ok(out);
    }
    if count < 0 {
        let out = s.replace(old, new);
        if out.len() > super::eval::MAX_OUTPUT {
            return Err(err("string too large"));
        }
        return Ok(out);
    }
    Ok(s.replacen(old, new, max))
}
