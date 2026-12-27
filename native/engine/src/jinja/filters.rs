// SPDX-License-Identifier: AGPL-3.0-only
//! Jinja2's built-in filters, with transformers' `tojson` (json.dumps with ensure_ascii=False).

use std::collections::HashSet;

use super::eval::{getattr, getitem, CallArgs};
use super::methods::{
    center, py_capitalize, py_lower, py_replace, py_upper, split, splitlines, strip_chars,
};
use super::ops::{binop, parse_float, parse_int, printf};
use super::parser::BinOp;
use super::value::{decode_key, fmt_float, py_cmp, to_json, JsonOpts, Map, Obj, Value};
use crate::{err, Result};

const FILTERS: &[&str] = &[
    "abs",
    "attr",
    "batch",
    "capitalize",
    "center",
    "count",
    "d",
    "default",
    "dictsort",
    "e",
    "escape",
    "filesizeformat",
    "first",
    "float",
    "forceescape",
    "format",
    "groupby",
    "indent",
    "int",
    "items",
    "join",
    "last",
    "length",
    "list",
    "lower",
    "map",
    "max",
    "min",
    "pprint",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "round",
    "safe",
    "select",
    "selectattr",
    "slice",
    "sort",
    "string",
    "striptags",
    "sum",
    "title",
    "tojson",
    "trim",
    "truncate",
    "unique",
    "upper",
    "urlencode",
    "wordcount",
];

pub(crate) fn exists(name: &str) -> bool {
    FILTERS.contains(&name)
}

/// Jinja's soft_str: str() of anything, "" for Undefined.
fn s(v: &Value) -> Result<String> {
    v.to_str()
}

fn need(a: &[Option<Value>], i: usize, filter: &str, what: &str) -> Result<Value> {
    a[i].clone().ok_or_else(|| {
        err(format!(
            "{}() missing 1 required positional argument: '{}'",
            filter, what
        ))
    })
}

fn flag(v: &Option<Value>, default: bool) -> bool {
    v.as_ref().map_or(default, |v| v.truthy())
}

fn int_arg(v: &Option<Value>, default: i64, what: &str) -> Result<i64> {
    match v {
        None => Ok(default),
        Some(v) => v.as_int().ok_or_else(|| {
            err(format!(
                "{} must be an integer, not {}",
                what,
                v.type_name()
            ))
        }),
    }
}

/// make_attrgetter: dotted parts, digits as indexes, each looked up with getitem.
fn attr_path(attribute: &Value) -> Vec<Value> {
    match attribute {
        Value::Str(a) => a
            .split('.')
            .map(|p| match p.parse::<i64>() {
                Ok(i) if p.chars().all(|c| c.is_ascii_digit()) => Value::Int(i),
                _ => Value::from(p),
            })
            .collect(),
        v => vec![v.clone()],
    }
}

fn get_path(item: &Value, path: &[Value], default: &Option<Value>) -> Result<Value> {
    let mut v = item.clone();
    for p in path {
        v = getitem(&v, p)?;
        if let (Some(d), true) = (default, v.is_undefined()) {
            v = d.clone();
        }
    }
    Ok(v)
}

fn ignore_case(v: Value) -> Value {
    match &v {
        Value::Str(s) => Value::from(py_lower(s)),
        _ => v,
    }
}

/// The key a sort/min/max/unique uses for an item.
fn key_of(item: &Value, attribute: &Option<Value>, case_sensitive: bool) -> Result<Value> {
    let v = match attribute {
        Some(a) if !matches!(a, Value::None) => get_path(item, &attr_path(a), &None)?,
        _ => item.clone(),
    };
    Ok(if case_sensitive { v } else { ignore_case(v) })
}

/// Keys from a comma-separated attribute list (sort's make_multi_attrgetter).
fn multi_key(item: &Value, attribute: &Option<Value>, case_sensitive: bool) -> Result<Value> {
    match attribute {
        Some(Value::Str(a)) if a.contains(',') => {
            let mut keys = Vec::new();
            for part in a.split(',') {
                let v = get_path(item, &attr_path(&Value::from(part)), &None)?;
                keys.push(if case_sensitive { v } else { ignore_case(v) });
            }
            Ok(Value::from(keys))
        }
        _ => key_of(item, attribute, case_sensitive),
    }
}

fn sort_values(items: &mut [(Value, Value)], reverse: bool) -> Result<()> {
    let mut failure = None;
    items.sort_by(|a, b| {
        let o = match py_cmp(&a.0, &b.0) {
            Ok(o) => o,
            Err(e) => {
                failure.get_or_insert(e);
                std::cmp::Ordering::Equal
            }
        };
        if reverse {
            o.reverse()
        } else {
            o
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// A hashable stand-in for set membership, as Python hashes str, numbers, None and tuples.
fn hash_key(v: &Value) -> Result<String> {
    Ok(match v {
        Value::Str(s) => format!("s{}", s),
        Value::None => "N".into(),
        Value::Bool(_) | Value::Int(_) => format!("n{}", v.as_int().unwrap_or(0)),
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 9e18 => format!("n{}", *f as i64),
        Value::Float(f) => format!("f{}", fmt_float(*f)),
        Value::Tuple(t) => {
            let mut k = String::from("t(");
            for x in t.iter() {
                k.push_str(&hash_key(x)?);
                k.push('\u{0}');
            }
            k
        }
        v => return Err(err(format!("unhashable type: '{}'", v.type_name()))),
    })
}

pub(crate) fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&#34;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

fn first_of(v: &Value) -> Result<Value> {
    if let Value::Object(o) = v {
        if let Obj::Iter(state, _) = &*o.0 {
            let mut st = state.lock().map_err(|_| err("iterator poisoned"))?;
            if let Some(list) = st.items.as_mut() {
                if !list.is_empty() {
                    return Ok(list.remove(0));
                }
            }
            if let Some(e) = st.error.take() {
                return Err(e);
            }
            return Ok(Value::undefined("No first item, sequence was empty."));
        }
    }
    Ok(v.iter_values()?
        .into_iter()
        .next()
        .unwrap_or_else(|| Value::undefined("No first item, sequence was empty.")))
}

pub(crate) fn apply(name: &str, v: Value, args: CallArgs) -> Result<Value> {
    // Markup survives only the filters that keep it; the others see a plain str
    let v = match (&v, name) {
        (Value::Markup(_), "safe" | "e" | "escape" | "string" | "format") => {
            return markup_filter(name, v, args)
        }
        _ => v.plain(),
    };
    let bind = |names: &[&str]| args.bind(name, names);
    Ok(match name {
        "abs" => {
            bind(&[])?;
            match &v {
                Value::Int(i) => {
                    Value::Int(i.checked_abs().ok_or_else(|| err("integer overflow"))?)
                }
                Value::Bool(b) => Value::Int(*b as i64),
                Value::Float(f) => Value::Float(f.abs()),
                Value::Undefined(_) => return Err(v.undefined_error()),
                v => {
                    return Err(err(format!(
                        "bad operand type for abs(): '{}'",
                        v.type_name()
                    )))
                }
            }
        }
        "attr" => {
            let a = bind(&["name"])?;
            let n = need(&a, 0, name, "name")?;
            match n.as_str() {
                Some(n) if !n.starts_with('_') => match &v {
                    Value::Map(_) => super::methods::lookup(&v, n).unwrap_or_else(|| {
                        Value::undefined(format!("'dict object' has no attribute '{}'", n))
                    }),
                    _ => getattr(&v, n)?,
                },
                _ => Value::undefined("attribute is unsafe or not a string"),
            }
        }
        "batch" => {
            let a = bind(&["linecount", "fill_with"])?;
            let n = int_arg(&a[0], 0, "linecount")?;
            if n <= 0 {
                return Err(err("batch size must be positive"));
            }
            if a[1].is_some() {
                super::ops::check_items(n as usize)?;
            }
            let items = v.iter_values()?;
            let mut out = Vec::new();
            for chunk in items.chunks(n as usize) {
                let mut c = chunk.to_vec();
                if let Some(f) = &a[1] {
                    while c.len() < n as usize {
                        c.push(f.clone());
                    }
                }
                out.push(Value::from(c));
            }
            Value::iter(out, "generator")
        }
        "capitalize" => {
            bind(&[])?;
            Value::from(py_capitalize(&s(&v)?))
        }
        "center" => {
            let a = bind(&["width"])?;
            Value::from(center(
                &s(&v)?,
                int_arg(&a[0], 80, "width")?.min(1 << 20),
                ' ',
            ))
        }
        "count" | "length" => {
            bind(&[])?;
            Value::from(v.len()?)
        }
        "d" | "default" => {
            let a = bind(&["default_value", "boolean"])?;
            let d = a[0].clone().unwrap_or_else(|| Value::from(""));
            if v.is_undefined() || (flag(&a[1], false) && !v.truthy()) {
                d
            } else {
                v
            }
        }
        "dictsort" => {
            let a = bind(&["case_sensitive", "by", "reverse"])?;
            let case = flag(&a[0], false);
            let pos = match a[1]
                .as_ref()
                .and_then(|b| b.as_str().map(String::from))
                .as_deref()
            {
                None | Some("key") => 0,
                Some("value") => 1,
                Some(_) => return Err(err("You can only sort by either \"key\" or \"value\"")),
            };
            let m = match &v {
                Value::Map(m) => m.clone(),
                v => {
                    return Err(err(format!(
                        "'{}' object has no attribute 'items'",
                        v.type_name()
                    )))
                }
            };
            let mut items: Vec<(Value, Value)> = m
                .iter()
                .map(|(k, x)| {
                    let pair = [decode_key(k), x.clone()];
                    let key = if case {
                        pair[pos].clone()
                    } else {
                        ignore_case(pair[pos].clone())
                    };
                    (key, Value::tuple(pair.to_vec()))
                })
                .collect();
            sort_values(&mut items, flag(&a[2], false))?;
            Value::from(items.into_iter().map(|(_, p)| p).collect::<Vec<_>>())
        }
        "e" | "escape" | "forceescape" => {
            bind(&[])?;
            Value::Markup(html_escape(&s(&v)?).into())
        }
        "filesizeformat" => {
            let a = bind(&["binary"])?;
            let binary = flag(&a[0], false);
            let bytes = match &v {
                Value::Str(x) => parse_float(x)
                    .ok_or_else(|| err(format!("could not convert string to float: '{}'", x)))?,
                v => v.as_f64().ok_or_else(|| {
                    err(format!(
                        "float() argument must be a string or a real number, not '{}'",
                        v.type_name()
                    ))
                })?,
            };
            let base: f64 = if binary { 1024.0 } else { 1000.0 };
            let prefixes = if binary {
                ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB", "ZiB", "YiB"]
            } else {
                ["kB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB"]
            };
            if bytes == 1.0 {
                Value::from("1 Byte")
            } else if bytes < base {
                Value::from(format!("{} Bytes", bytes as i64))
            } else {
                let mut out = String::new();
                for (i, p) in prefixes.iter().enumerate() {
                    let unit = base.powi(i as i32 + 2);
                    if bytes < unit || i == prefixes.len() - 1 {
                        out = format!("{:.1} {}", base * bytes / unit, p);
                        break;
                    }
                }
                Value::from(out)
            }
        }
        "first" => {
            bind(&[])?;
            first_of(&v)?
        }
        "float" => {
            let a = bind(&["default"])?;
            let d = a[0].clone().unwrap_or(Value::Float(0.0));
            match &v {
                Value::Float(_) => v,
                Value::Int(_) | Value::Bool(_) => Value::Float(v.as_f64().unwrap_or(0.0)),
                Value::Str(x) => parse_float(x).map(Value::Float).unwrap_or(d),
                _ => d,
            }
        }
        "format" => {
            if !args.pos.is_empty() && !args.kw.is_empty() {
                return Err(err(
                    "can't handle positional and keyword arguments at the same time",
                ));
            }
            let fmt = s(&v)?;
            if !args.kw.is_empty() {
                Value::from(printf(
                    &fmt,
                    &Value::from(args.kw.iter().cloned().collect::<Map>()),
                )?)
            } else {
                Value::from(printf(&fmt, &Value::tuple(args.pos.clone()))?)
            }
        }
        "groupby" => {
            let a = bind(&["attribute", "default", "case_sensitive"])?;
            let attr = need(&a, 0, name, "attribute")?;
            let path = attr_path(&attr);
            let case = flag(&a[2], false);
            let mut keyed = Vec::new();
            for item in v.iter_values()? {
                let k = get_path(&item, &path, &a[1])?;
                keyed.push((if case { k } else { ignore_case(k) }, item));
            }
            sort_values(&mut keyed, false)?;
            let mut groups: Vec<(Value, Vec<Value>)> = Vec::new();
            for (k, item) in keyed {
                match groups.last_mut() {
                    Some((gk, items)) if super::value::py_eq(gk, &k) => items.push(item),
                    _ => groups.push((k, vec![item])),
                }
            }
            let mut out = Vec::new();
            for (k, items) in groups {
                let grouper = if case {
                    k
                } else {
                    get_path(&items[0], &path, &a[1])?
                };
                out.push(Value::tuple(vec![grouper, Value::from(items)]));
            }
            Value::from(out)
        }
        "indent" => {
            let a = bind(&["width", "first", "blank"])?;
            let ind = match &a[0] {
                Some(Value::Str(w)) => w.to_string(),
                Some(w) => " ".repeat(
                    w.as_int()
                        .ok_or_else(|| err("indent width must be an integer or string"))?
                        .clamp(0, 1 << 16) as usize,
                ),
                None => "    ".into(),
            };
            let mut text = s(&v)?;
            text.push('\n');
            let lines = splitlines(&text, false);
            let grown = lines
                .len()
                .saturating_mul(ind.len())
                .saturating_add(text.len());
            if grown > super::eval::MAX_OUTPUT {
                return Err(err("string too large"));
            }
            let mut rv = if flag(&a[2], false) {
                lines.join(&format!("\n{}", ind))
            } else {
                let mut it = lines.into_iter();
                let mut rv = it.next().unwrap_or_default();
                let rest: Vec<String> = it
                    .map(|l| {
                        if l.is_empty() {
                            l
                        } else {
                            format!("{}{}", ind, l)
                        }
                    })
                    .collect();
                if !rest.is_empty() {
                    rv.push('\n');
                    rv.push_str(&rest.join("\n"));
                }
                rv
            };
            if flag(&a[1], false) {
                rv = format!("{}{}", ind, rv);
            }
            Value::from(rv)
        }
        "int" => {
            let a = bind(&["default", "base"])?;
            let d = a[0].clone().unwrap_or(Value::Int(0));
            let base = int_arg(&a[1], 10, "base")?;
            match &v {
                Value::Int(_) => v,
                Value::Bool(b) => Value::Int(*b as i64),
                Value::Float(f) => {
                    if f.is_nan() {
                        d
                    } else if f.is_infinite() || f.abs() >= 9.2e18 {
                        return Err(err("cannot convert float infinity to integer"));
                    } else {
                        Value::Int(f.trunc() as i64)
                    }
                }
                Value::Str(x) => match parse_int(x, base.clamp(0, 36) as u32) {
                    Some(i) => Value::Int(i),
                    None => match parse_float(x) {
                        Some(f) if f.is_finite() && f.abs() < 9.2e18 => {
                            Value::Int(f.trunc() as i64)
                        }
                        Some(f) if f.is_infinite() => {
                            return Err(err("cannot convert float infinity to integer"))
                        }
                        _ => d,
                    },
                },
                _ => d,
            }
        }
        "items" => {
            bind(&[])?;
            match &v {
                Value::Undefined(_) => Value::iter(Vec::new(), "generator"),
                Value::Map(m) => Value::iter(
                    m.iter()
                        .map(|(k, x)| Value::tuple(vec![decode_key(k), x.clone()]))
                        .collect(),
                    "generator",
                ),
                _ => return Err(err("Can only get item pairs from a mapping.")),
            }
        }
        "join" => {
            let a = bind(&["d", "attribute"])?;
            let sep = match &a[0] {
                Some(d) => s(d)?,
                None => String::new(),
            };
            let mut items = v.iter_values()?;
            if let Some(attr) = &a[1] {
                if !matches!(attr, Value::None) {
                    let path = attr_path(attr);
                    items = items
                        .iter()
                        .map(|i| get_path(i, &path, &None))
                        .collect::<Result<_>>()?;
                }
            }
            let parts = items.iter().map(s).collect::<Result<Vec<_>>>()?;
            check_join(&parts, &sep)?;
            Value::from(parts.join(&sep))
        }
        "last" => {
            bind(&[])?;
            if let Value::Object(o) = &v {
                if matches!(&*o.0, Obj::Iter(..)) {
                    return Err(err(format!("'{}' object is not reversible", v.type_name())));
                }
            }
            v.iter_values()?
                .pop()
                .unwrap_or_else(|| Value::undefined("No last item, sequence was empty."))
        }
        "list" => {
            bind(&[])?;
            Value::from(v.iter_values()?)
        }
        "lower" => {
            bind(&[])?;
            Value::from(py_lower(&s(&v)?))
        }
        "upper" => {
            bind(&[])?;
            Value::from(py_upper(&s(&v)?))
        }
        "title" => {
            bind(&[])?;
            Value::from(jinja_title(&s(&v)?))
        }
        "map" => {
            // a generator: nothing runs for a falsy value, and a failure waits for iteration
            if !v.truthy() {
                return Ok(Value::iter(Vec::new(), "generator"));
            }
            let mut out = Vec::new();
            let r = (|| -> Result<()> {
                let items = v.iter_values()?;
                if args.pos.is_empty() {
                    let mut attribute = None;
                    let mut default = None;
                    for (k, x) in &args.kw {
                        match k.as_str() {
                            "attribute" => attribute = Some(x.clone()),
                            "default" => default = Some(x.clone()),
                            k => return Err(err(format!("Unexpected keyword argument '{}'", k))),
                        }
                    }
                    let attribute =
                        attribute.ok_or_else(|| err("map requires a filter argument"))?;
                    let path = attr_path(&attribute);
                    for item in items {
                        out.push(get_path(&item, &path, &default)?);
                    }
                } else {
                    let fname = args.pos[0]
                        .as_str()
                        .ok_or_else(|| err("map requires a filter name"))?
                        .to_string();
                    if !exists(&fname) {
                        return Err(err(format!("No filter named '{}'.", fname)));
                    }
                    for item in items {
                        let a = CallArgs {
                            pos: args.pos[1..].to_vec(),
                            kw: args.kw.clone(),
                        };
                        out.push(apply(&fname, item, a)?);
                    }
                }
                Ok(())
            })();
            Value::iter_failing(out, r.err(), "generator")
        }
        "max" | "min" => {
            let a = bind(&["case_sensitive", "attribute"])?;
            let case = flag(&a[0], false);
            let items = v.iter_values()?;
            if items.is_empty() {
                return Ok(Value::undefined("No aggregated item, sequence was empty."));
            }
            let mut best = items[0].clone();
            let mut best_key = key_of(&best, &a[1], case)?;
            for item in items.into_iter().skip(1) {
                let k = key_of(&item, &a[1], case)?;
                let o = py_cmp(&k, &best_key)?;
                let better = if name == "max" {
                    o == std::cmp::Ordering::Greater
                } else {
                    o == std::cmp::Ordering::Less
                };
                if better {
                    best = item;
                    best_key = k;
                }
            }
            best
        }
        "pprint" => {
            bind(&[])?;
            Value::from(pformat(&v)?)
        }
        "select" | "reject" | "selectattr" | "rejectattr" => {
            if !v.truthy() {
                return Ok(Value::iter(Vec::new(), "generator"));
            }
            let mut out = Vec::new();
            let r = (|| -> Result<()> {
                let by_attr = name.ends_with("attr");
                let keep_if = name.starts_with("select");
                let off = by_attr as usize;
                let path = if by_attr {
                    let attr = args
                        .pos
                        .first()
                        .cloned()
                        .ok_or_else(|| err("Missing parameter for attribute name"))?;
                    Some(attr_path(&attr))
                } else {
                    None
                };
                let test = args.pos.get(off).cloned();
                let test_name = match &test {
                    Some(t) => Some(
                        t.as_str()
                            .ok_or_else(|| err("test name must be a string"))?
                            .to_string(),
                    ),
                    None => None,
                };
                if let Some(t) = &test_name {
                    if !super::tests::exists(t) {
                        return Err(err(format!("No test named '{}'.", t)));
                    }
                }
                let targs = CallArgs {
                    pos: args.pos.iter().skip(off + 1).cloned().collect(),
                    kw: args.kw.clone(),
                };
                for item in v.iter_values()? {
                    let x = match &path {
                        Some(p) => get_path(&item, p, &None)?,
                        None => item.clone(),
                    };
                    let ok = match &test_name {
                        Some(t) => super::tests::apply(t, &x, &targs)?,
                        None => x.truthy(),
                    };
                    if ok == keep_if {
                        out.push(item);
                    }
                }
                Ok(())
            })();
            Value::iter_failing(out, r.err(), "generator")
        }
        "replace" => {
            let a = bind(&["old", "new", "count"])?;
            let old = s(&need(&a, 0, name, "old")?)?;
            let new = s(&need(&a, 1, name, "new")?)?;
            let count = match &a[2] {
                None | Some(Value::None) => -1,
                Some(c) => c.as_int().ok_or_else(|| err("count must be an integer"))?,
            };
            Value::from(py_replace(&s(&v)?, &old, &new, count)?)
        }
        "reverse" => {
            bind(&[])?;
            match &v {
                Value::Str(x) => Value::from(x.chars().rev().collect::<String>()),
                Value::List(_) | Value::Tuple(_) | Value::Map(_) => {
                    let mut items = v.iter_values()?;
                    items.reverse();
                    let kind = match &v {
                        Value::List(_) => "list_reverseiterator",
                        Value::Map(_) => "dict_reversekeyiterator",
                        _ => "reversed",
                    };
                    Value::iter(items, kind)
                }
                _ => {
                    let mut items = v
                        .iter_values()
                        .map_err(|_| err("argument must be iterable"))?;
                    items.reverse();
                    Value::from(items)
                }
            }
        }
        "round" => {
            let a = bind(&["precision", "method"])?;
            let prec = int_arg(&a[0], 0, "precision")?.clamp(-400, 400);
            let method = match &a[1] {
                Some(m) => s(m)?,
                None => "common".into(),
            };
            if !matches!(method.as_str(), "common" | "ceil" | "floor") {
                return Err(err("method must be common, ceil or floor"));
            }
            match &v {
                Value::Int(_) | Value::Bool(_) if method == "common" => {
                    let i = v.as_int().unwrap_or(0);
                    if prec >= 0 {
                        Value::Int(i)
                    } else {
                        let m = 10i64
                            .checked_pow((-prec) as u32)
                            .ok_or_else(|| err("integer overflow"))?;
                        let q = i.div_euclid(m);
                        let r = i.rem_euclid(m);
                        let up = r > m - r || (r == m - r && q % 2 != 0);
                        (q + up as i64)
                            .checked_mul(m)
                            .map(Value::Int)
                            .ok_or_else(|| err("integer overflow"))?
                    }
                }
                _ => {
                    let x = v.as_f64().ok_or_else(|| {
                        err(format!(
                            "type {} doesn't define __round__ method",
                            v.type_name()
                        ))
                    })?;
                    Value::Float(round_float(x, prec, &method))
                }
            }
        }
        "safe" => {
            bind(&[])?;
            Value::Markup(s(&v)?.into())
        }
        "slice" => {
            let a = bind(&["slices", "fill_with"])?;
            let n = int_arg(&a[0], 0, "slices")?;
            if n <= 0 {
                return Err(err("slices must be positive"));
            }
            super::ops::check_items(n as usize)?;
            let seq = v.iter_values()?;
            let len = seq.len();
            let per = len / n as usize;
            let extra = len % n as usize;
            let mut offset = 0;
            let mut out = Vec::new();
            for i in 0..n as usize {
                let start = offset + i * per;
                if i < extra {
                    offset += 1;
                }
                let end = offset + (i + 1) * per;
                let mut tmp = seq[start.min(len)..end.min(len)].to_vec();
                if let Some(f) = &a[1] {
                    if i >= extra {
                        tmp.push(f.clone());
                    }
                }
                out.push(Value::from(tmp));
            }
            Value::iter(out, "generator")
        }
        "sort" => {
            let a = bind(&["reverse", "case_sensitive", "attribute"])?;
            let case = flag(&a[1], false);
            let mut items = Vec::new();
            for item in v.iter_values()? {
                items.push((multi_key(&item, &a[2], case)?, item));
            }
            sort_values(&mut items, flag(&a[0], false))?;
            Value::from(items.into_iter().map(|(_, i)| i).collect::<Vec<_>>())
        }
        "string" => {
            bind(&[])?;
            Value::from(s(&v)?)
        }
        "striptags" => {
            bind(&[])?;
            Value::from(striptags(&s(&v)?))
        }
        "sum" => {
            let a = bind(&["attribute", "start"])?;
            let mut total = a[1].clone().unwrap_or(Value::Int(0));
            for item in v.iter_values()? {
                let x = match &a[0] {
                    Some(attr) if !matches!(attr, Value::None) => {
                        get_path(&item, &attr_path(attr), &None)?
                    }
                    _ => item,
                };
                if matches!(total, Value::Str(_)) {
                    return Err(err("sum() can't sum strings [use ''.join(seq) instead]"));
                }
                total = binop(BinOp::Add, &total, &x)?;
            }
            total
        }
        "tojson" => {
            let a = bind(&["ensure_ascii", "indent", "separators", "sort_keys"])?;
            let indent = match &a[1] {
                None | Some(Value::None) => None,
                Some(Value::Str(x)) => Some(x.to_string()),
                Some(i) => Some(
                    " ".repeat(
                        i.as_int()
                            .ok_or_else(|| err("indent must be an integer or string"))?
                            .clamp(0, 1 << 10) as usize,
                    ),
                ),
            };
            let (item_sep, key_sep) = match &a[2] {
                None | Some(Value::None) => (
                    if indent.is_some() {
                        ",".into()
                    } else {
                        ", ".into()
                    },
                    ": ".into(),
                ),
                Some(sep) => {
                    let parts = sep.iter_values()?;
                    if parts.len() != 2 {
                        return Err(err("separators must be a pair of strings"));
                    }
                    (s(&parts[0])?, s(&parts[1])?)
                }
            };
            let o = JsonOpts {
                ensure_ascii: flag(&a[0], false),
                indent,
                item_sep,
                key_sep,
                sort_keys: flag(&a[3], false),
            };
            Value::from(to_json(&v, &o)?)
        }
        "trim" => {
            let a = bind(&["chars"])?;
            let chars = match &a[0] {
                None | Some(Value::None) => None,
                Some(c) => Some(s(c)?),
            };
            Value::from(strip_chars(&s(&v)?, chars.as_deref(), true, true))
        }
        "truncate" => {
            let a = bind(&["length", "killwords", "end", "leeway"])?;
            let text = s(&v)?;
            let length = int_arg(&a[0], 255, "length")?;
            let end = match &a[2] {
                Some(e) => s(e)?,
                None => "...".into(),
            };
            let leeway = int_arg(&a[3], 5, "leeway")?;
            let end_len = end.chars().count() as i64;
            if length < end_len {
                return Err(err(format!(
                    "expected length >= {}, got {}",
                    end_len, length
                )));
            }
            if leeway < 0 {
                return Err(err(format!("expected leeway >= 0, got {}", leeway)));
            }
            let chars: Vec<char> = text.chars().collect();
            if chars.len() as i64 <= length.saturating_add(leeway) {
                return Ok(Value::from(text));
            }
            let head: String = chars[..(length - end_len) as usize].iter().collect();
            if flag(&a[1], false) {
                Value::from(head + &end)
            } else {
                let cut = split(&head, Some(" "), 1, true)?
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                Value::from(cut + &end)
            }
        }
        "unique" => {
            let a = bind(&["case_sensitive", "attribute"])?;
            let case = flag(&a[0], false);
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for item in v.iter_values()? {
                let k = hash_key(&key_of(&item, &a[1], case)?)?;
                if seen.insert(k) {
                    out.push(item);
                }
            }
            Value::iter(out, "generator")
        }
        "urlencode" => {
            bind(&[])?;
            let quote = |x: &str, safe: &str| -> String {
                let mut o = String::new();
                for b in x.bytes() {
                    if b.is_ascii_alphanumeric()
                        || b"_.-~".contains(&b)
                        || safe.as_bytes().contains(&b)
                    {
                        o.push(b as char);
                    } else {
                        o.push_str(&format!("%{:02X}", b));
                    }
                }
                o
            };
            match &v {
                Value::Str(x) => Value::from(quote(x, "/")),
                Value::Map(m) => Value::from(
                    m.iter()
                        .map(|(k, x)| {
                            Ok(format!(
                                "{}={}",
                                quote(&s(&decode_key(k))?, ""),
                                quote(&s(x)?, "")
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?
                        .join("&"),
                ),
                other => Value::from(quote(&s(other)?, "/")),
            }
        }
        "wordcount" => {
            bind(&[])?;
            let text = s(&v)?;
            let mut n = 0;
            let mut in_word = false;
            for c in text.chars() {
                let w = c.is_alphanumeric() || c == '_';
                if w && !in_word {
                    n += 1;
                }
                in_word = w;
            }
            Value::from(n)
        }
        _ => return Err(err(format!("No filter named '{}'.", name))),
    })
}

/// A filter that keeps a Markup value marked: safe and escape leave it as it is, string keeps
/// it, format escapes the arguments.
fn markup_filter(name: &str, v: Value, args: CallArgs) -> Result<Value> {
    match name {
        "format" => {
            if !args.pos.is_empty() && !args.kw.is_empty() {
                return Err(err(
                    "can't handle positional and keyword arguments at the same time",
                ));
            }
            let esc = |x: &Value| match x {
                Value::Str(s) => Value::Markup(html_escape(s).into()),
                x => x.clone(),
            };
            let a = if !args.kw.is_empty() {
                Value::from(
                    args.kw
                        .iter()
                        .map(|(k, x)| (k.clone(), esc(x)))
                        .collect::<Map>(),
                )
            } else {
                Value::tuple(args.pos.iter().map(esc).collect())
            };
            Ok(Value::Markup(printf(&s(&v)?, &a)?.into()))
        }
        _ => {
            args.bind(name, &[])?;
            Ok(v)
        }
    }
}

/// Jinja's title filter: capitalize each piece after a run of `-`, whitespace, ( { [ <.
fn jinja_title(s: &str) -> String {
    let mut out = String::new();
    let mut piece = String::new();
    let mut in_sep = false;
    let is_sep = |c: char| c == '-' || super::lexer::py_space(c) || "({[<".contains(c);
    let flush = |piece: &mut String, out: &mut String| {
        let mut cs = piece.chars();
        if let Some(f) = cs.next() {
            out.extend(f.to_uppercase());
            out.push_str(&cs.as_str().to_lowercase());
        }
        piece.clear();
    };
    for c in s.chars() {
        let sep = is_sep(c);
        if sep != in_sep && !piece.is_empty() {
            flush(&mut piece, &mut out);
        }
        in_sep = sep;
        piece.push(c);
    }
    flush(&mut piece, &mut out);
    out
}

fn round_float(x: f64, prec: i64, method: &str) -> f64 {
    if !x.is_finite() {
        return x;
    }
    match method {
        "ceil" | "floor" => {
            let m = 10f64.powi(prec as i32);
            let y = x * m;
            (if method == "ceil" {
                y.ceil()
            } else {
                y.floor()
            }) / m
        }
        _ => {
            if prec >= 0 {
                if prec > 300 {
                    return x;
                }
                format!("{:.*}", prec as usize, x).parse().unwrap_or(x)
            } else {
                let m = 10f64.powi((-prec) as i32);
                let y = x / m;
                let r = y.round();
                let r = if (y - y.trunc()).abs() == 0.5 {
                    2.0 * (y / 2.0).round()
                } else {
                    r
                };
                r * m
            }
        }
    }
}

fn striptags(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("<!--") {
            match r.find("-->") {
                Some(i) => rest = &r[i + 3..],
                None => {
                    out.push_str(rest);
                    break;
                }
            }
        } else if rest.starts_with('<') && rest[1..].find('>').is_some() {
            let i = rest[1..].find('>').unwrap_or(0);
            rest = &rest[i + 2..];
        } else {
            let c = rest.chars().next().unwrap_or(' ');
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    let joined = split(&out, None, -1, false).unwrap_or_default().join(" ");
    joined
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#34;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// pprint.pformat for values that fit on a line: repr with dict keys sorted.
fn pformat(v: &Value) -> Result<String> {
    match v {
        Value::Map(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut parts = Vec::new();
            for k in keys {
                let ks = decode_key(k).repr()?;
                parts.push(format!(
                    "{}: {}",
                    ks,
                    pformat(m.get(k).unwrap_or(&Value::None))?
                ));
            }
            Ok(format!("{{{}}}", parts.join(", ")))
        }
        Value::List(l) => Ok(format!(
            "[{}]",
            l.iter()
                .map(pformat)
                .collect::<Result<Vec<_>>>()?
                .join(", ")
        )),
        v => v.repr(),
    }
}

/// Refuses a join whose result would pass the output cap.
pub(crate) fn check_join<S: AsRef<str>>(parts: &[S], sep: &str) -> Result<()> {
    let total = parts.iter().fold(0usize, |n, p| {
        n.saturating_add(p.as_ref().len()).saturating_add(sep.len())
    });
    if total > super::eval::MAX_OUTPUT {
        return Err(err("string too large"));
    }
    Ok(())
}
