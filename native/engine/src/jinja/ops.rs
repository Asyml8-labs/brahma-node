// SPDX-License-Identifier: AGPL-3.0-only
//! Python arithmetic on template values, `%` formatting and the format-spec mini-language.

use super::eval::{getattr, getitem, MAX_OUTPUT};
use super::parser::BinOp;
use super::value::{fmt_float, Value};
use crate::{err, Result};

fn unsupported(sym: &str, a: &Value, b: &Value) -> crate::Error {
    err(format!(
        "unsupported operand type(s) for {}: '{}' and '{}'",
        sym,
        a.type_name(),
        b.type_name()
    ))
}

fn overflow() -> crate::Error {
    err("integer overflow (Python would use a big integer)")
}

/// Most items one list may hold.
pub(crate) const MAX_ITEMS: usize = 1 << 22;

pub(crate) fn check_items(n: usize) -> Result<()> {
    if n > MAX_ITEMS {
        return Err(err("sequence too large"));
    }
    Ok(())
}

fn repeat<T: Clone>(items: &[T], n: i64) -> Result<Vec<T>> {
    if n <= 0 || items.is_empty() {
        return Ok(Vec::new());
    }
    if (items.len() as u128) * (n as u128) > MAX_OUTPUT as u128 {
        return Err(err("repeated sequence too large"));
    }
    if std::mem::size_of::<T>() > 1 {
        check_items(items.len().saturating_mul(n as usize))?;
    }
    let mut out = Vec::with_capacity(items.len() * n as usize);
    for _ in 0..n {
        out.extend_from_slice(items);
    }
    Ok(out)
}

pub(crate) fn py_floordiv_f(a: f64, b: f64) -> f64 {
    let m = py_mod_f(a, b);
    let div = (a - m) / b;
    if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0.0f64.copysign(a / b)
    }
}

pub(crate) fn py_mod_f(a: f64, b: f64) -> f64 {
    let mut m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m += b;
        }
    } else {
        m = 0.0f64.copysign(b);
    }
    m
}

pub(crate) fn binop(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    if a.is_undefined() {
        return Err(a.undefined_error());
    }
    if b.is_undefined() {
        return Err(b.undefined_error());
    }
    if let (Value::Markup(_), _) | (_, Value::Markup(_)) = (a, b) {
        if let Some(v) = markup_op(op, a, b)? {
            return Ok(v);
        }
        return binop(op, &a.clone().plain(), &b.clone().plain());
    }
    let ints = match (a.as_int(), b.as_int()) {
        (Some(x), Some(y)) => Some((x, y)),
        _ => None,
    };
    let floats = match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => Some((x, y)),
        _ => None,
    };
    match op {
        BinOp::Add => {
            if let Some((x, y)) = ints {
                return x.checked_add(y).map(Value::Int).ok_or_else(overflow);
            }
            if let Some((x, y)) = floats {
                return Ok(Value::Float(x + y));
            }
            match (a, b) {
                (Value::Str(x), Value::Str(y)) => {
                    if x.len() + y.len() > MAX_OUTPUT {
                        return Err(err("string too large"));
                    }
                    let mut s = String::with_capacity(x.len() + y.len());
                    s.push_str(x);
                    s.push_str(y);
                    Ok(Value::from(s))
                }
                (Value::List(x), Value::List(y)) => {
                    check_items(x.len() + y.len())?;
                    Ok(Value::from([x.items(), y.items()].concat()))
                }
                (Value::Tuple(x), Value::Tuple(y)) => {
                    check_items(x.len() + y.len())?;
                    Ok(Value::tuple([x.items(), y.items()].concat()))
                }
                (Value::Str(_), _) => Err(err(format!(
                    "can only concatenate str (not \"{}\") to str",
                    b.type_name()
                ))),
                (Value::List(_), _) => Err(err(format!(
                    "can only concatenate list (not \"{}\") to list",
                    b.type_name()
                ))),
                (Value::Tuple(_), _) => Err(err(format!(
                    "can only concatenate tuple (not \"{}\") to tuple",
                    b.type_name()
                ))),
                _ => Err(unsupported("+", a, b)),
            }
        }
        BinOp::Sub => {
            if let Some((x, y)) = ints {
                return x.checked_sub(y).map(Value::Int).ok_or_else(overflow);
            }
            if let Some((x, y)) = floats {
                return Ok(Value::Float(x - y));
            }
            Err(unsupported("-", a, b))
        }
        BinOp::Mul => {
            if let Some((x, y)) = ints {
                return x.checked_mul(y).map(Value::Int).ok_or_else(overflow);
            }
            if let Some((x, y)) = floats {
                return Ok(Value::Float(x * y));
            }
            match (a, b) {
                (Value::Str(s), n) | (n, Value::Str(s)) if n.as_int().is_some() => {
                    let n = n.as_int().unwrap_or(0);
                    let chars: Vec<char> = s.chars().collect();
                    Ok(Value::from(
                        repeat(&chars, n)?.into_iter().collect::<String>(),
                    ))
                }
                (Value::List(l), n) | (n, Value::List(l)) if n.as_int().is_some() => {
                    Ok(Value::from(repeat(l.items(), n.as_int().unwrap_or(0))?))
                }
                (Value::Tuple(l), n) | (n, Value::Tuple(l)) if n.as_int().is_some() => {
                    Ok(Value::tuple(repeat(l.items(), n.as_int().unwrap_or(0))?))
                }
                (Value::Str(_), _)
                | (_, Value::Str(_))
                | (Value::List(_), _)
                | (_, Value::List(_)) => Err(err(format!(
                    "can't multiply sequence by non-int of type '{}'",
                    b.type_name()
                ))),
                _ => Err(unsupported("*", a, b)),
            }
        }
        BinOp::Div => {
            let Some((x, y)) = floats else {
                return Err(unsupported("/", a, b));
            };
            if y == 0.0 {
                return Err(err("division by zero"));
            }
            if let Some((p, q)) = ints {
                // exact for integers a float can hold
                if p.unsigned_abs() < (1 << 53) && q.unsigned_abs() < (1 << 53) {
                    return Ok(Value::Float(p as f64 / q as f64));
                }
            }
            Ok(Value::Float(x / y))
        }
        BinOp::FloorDiv => {
            if let Some((x, y)) = ints {
                if y == 0 {
                    return Err(err("integer division or modulo by zero"));
                }
                let q = x.checked_div(y).ok_or_else(overflow)?;
                return Ok(Value::Int(if x % y != 0 && ((x < 0) != (y < 0)) {
                    q - 1
                } else {
                    q
                }));
            }
            if let Some((x, y)) = floats {
                if y == 0.0 {
                    return Err(err("float floor division by zero"));
                }
                return Ok(Value::Float(py_floordiv_f(x, y)));
            }
            Err(unsupported("//", a, b))
        }
        BinOp::Mod => {
            if let Value::Str(fmt) = a {
                return printf(fmt, b).map(Value::from);
            }
            if let Some((x, y)) = ints {
                if y == 0 {
                    return Err(err("integer division or modulo by zero"));
                }
                let r = x.checked_rem(y).unwrap_or(0);
                return Ok(Value::Int(if r != 0 && ((r < 0) != (y < 0)) {
                    r + y
                } else {
                    r
                }));
            }
            if let Some((x, y)) = floats {
                if y == 0.0 {
                    return Err(err("float modulo"));
                }
                return Ok(Value::Float(py_mod_f(x, y)));
            }
            Err(unsupported("%", a, b))
        }
        BinOp::Pow => {
            if let Some((x, y)) = ints {
                if y >= 0 {
                    // 0, 1 and -1 stay small under any power
                    match x {
                        0 | 1 => return Ok(Value::Int(if y == 0 { 1 } else { x })),
                        -1 => return Ok(Value::Int(if y % 2 == 0 { 1 } else { -1 })),
                        _ => {}
                    }
                    let e = u32::try_from(y).map_err(|_| overflow())?;
                    return x.checked_pow(e).map(Value::Int).ok_or_else(overflow);
                }
                if x == 0 {
                    return Err(err("0.0 cannot be raised to a negative power"));
                }
                return Ok(Value::Float((x as f64).powf(y as f64)));
            }
            if let Some((x, y)) = floats {
                if x == 0.0 && y < 0.0 {
                    return Err(err("0.0 cannot be raised to a negative power"));
                }
                if x < 0.0 && y.fract() != 0.0 {
                    return Err(err(
                        "a negative number raised to a fractional power is complex",
                    ));
                }
                let r = x.powf(y);
                if r.is_infinite() && x.is_finite() && y.is_finite() {
                    return Err(err("(34, 'Numerical result out of range')"));
                }
                return Ok(Value::Float(r));
            }
            Err(unsupported("** or pow()", a, b))
        }
    }
}

/// Markup arithmetic: `+` escapes a plain str joined to it, `%` escapes the arguments.
fn markup_op(op: BinOp, a: &Value, b: &Value) -> Result<Option<Value>> {
    let esc = |v: &Value| -> Option<String> {
        match v {
            Value::Markup(s) => Some(s.to_string()),
            Value::Str(s) => Some(super::filters::html_escape(s)),
            _ => None,
        }
    };
    Ok(match (op, a) {
        (BinOp::Add, _) => match (esc(a), esc(b)) {
            (Some(x), Some(y)) => Some(Value::Markup(format!("{}{}", x, y).into())),
            _ => None,
        },
        (BinOp::Mod, Value::Markup(fmt)) => {
            let escape_arg = |x: &Value| match x {
                Value::Str(s) => Value::Markup(super::filters::html_escape(s).into()),
                x => x.clone(),
            };
            let args = match b {
                Value::Tuple(t) => Value::tuple(t.iter().map(escape_arg).collect()),
                Value::Map(m) => Value::from(
                    m.iter()
                        .map(|(k, x)| (k.clone(), escape_arg(x)))
                        .collect::<super::value::Map>(),
                ),
                x => escape_arg(x),
            };
            Some(Value::Markup(printf(fmt, &args)?.into()))
        }
        (BinOp::Mul, Value::Markup(s)) if b.as_int().is_some() => {
            let chars: Vec<char> = s.chars().collect();
            Some(Value::Markup(
                repeat(&chars, b.as_int().unwrap_or(0))?
                    .into_iter()
                    .collect::<String>()
                    .into(),
            ))
        }
        _ => None,
    })
}

pub(crate) fn neg(v: &Value) -> Result<Value> {
    match v {
        Value::Int(i) => i.checked_neg().map(Value::Int).ok_or_else(overflow),
        Value::Bool(b) => Ok(Value::Int(-(*b as i64))),
        Value::Float(f) => Ok(Value::Float(-f)),
        Value::Undefined(_) => Err(v.undefined_error()),
        v => Err(err(format!(
            "bad operand type for unary -: '{}'",
            v.type_name()
        ))),
    }
}

pub(crate) fn pos(v: &Value) -> Result<Value> {
    match v {
        Value::Int(_) | Value::Float(_) => Ok(v.clone()),
        Value::Bool(b) => Ok(Value::Int(*b as i64)),
        Value::Undefined(_) => Err(v.undefined_error()),
        v => Err(err(format!(
            "bad operand type for unary +: '{}'",
            v.type_name()
        ))),
    }
}

/// Python's `int()` of a value: floats truncate, strings parse (underscores between digits
/// allowed, whitespace stripped).
pub(crate) fn parse_int(s: &str, base: u32) -> Option<i64> {
    let t = s.trim_matches(super::lexer::py_space);
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let mut base = base;
    let mut body = body;
    let lower = body.to_ascii_lowercase();
    if (base == 16 && lower.starts_with("0x"))
        || (base == 8 && lower.starts_with("0o"))
        || (base == 2 && lower.starts_with("0b"))
    {
        body = &body[2..];
    } else if base == 0 {
        base = 10;
        for (p, b) in [("0x", 16), ("0o", 8), ("0b", 2)] {
            if lower.starts_with(p) {
                base = b;
                body = &body[2..];
            }
        }
    }
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    if !clean.chars().all(|c| c.is_digit(base)) {
        return None;
    }
    let v = i64::from_str_radix(&clean, base).ok()?;
    Some(if neg { -v } else { v })
}

/// Python's `float()` of a string.
pub(crate) fn parse_float(s: &str) -> Option<f64> {
    let t = s.trim_matches(super::lexer::py_space);
    let lower = t.to_ascii_lowercase();
    let body = lower.trim_start_matches(['+', '-']);
    if matches!(body, "inf" | "infinity" | "nan") {
        return lower.parse::<f64>().ok().or(Some(if body == "nan" {
            f64::NAN
        } else if lower.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }));
    }
    if t.is_empty() || t.contains("__") || t.starts_with('_') || t.ends_with('_') {
        return None;
    }
    let clean: String = t.chars().filter(|&c| c != '_').collect();
    if !clean
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'))
    {
        return None;
    }
    clean.parse::<f64>().ok()
}

/// A parsed format spec: [[fill]align][sign][#][0][width][grouping][.precision][type].
#[derive(Default)]
struct Spec {
    fill: Option<char>,
    align: Option<char>,
    sign: Option<char>,
    alt: bool,
    zero: bool,
    width: usize,
    grouping: Option<char>,
    precision: Option<usize>,
    ty: Option<char>,
}

fn parse_spec(s: &str) -> Result<Spec> {
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut sp = Spec::default();
    let is_align = |c: char| matches!(c, '<' | '>' | '^' | '=');
    if cs.len() >= 2 && is_align(cs[1]) {
        sp.fill = Some(cs[0]);
        sp.align = Some(cs[1]);
        i = 2;
    } else if !cs.is_empty() && is_align(cs[0]) {
        sp.align = Some(cs[0]);
        i = 1;
    }
    if i < cs.len() && matches!(cs[i], '+' | '-' | ' ') {
        sp.sign = Some(cs[i]);
        i += 1;
    }
    if i < cs.len() && cs[i] == '#' {
        sp.alt = true;
        i += 1;
    }
    if i < cs.len() && cs[i] == '0' {
        sp.zero = true;
        i += 1;
    }
    let start = i;
    while i < cs.len() && cs[i].is_ascii_digit() {
        i += 1;
    }
    if i > start {
        sp.width = cs[start..i]
            .iter()
            .collect::<String>()
            .parse()
            .map_err(|_| err("Too many decimal digits in format string"))?;
    }
    if i < cs.len() && matches!(cs[i], ',' | '_') {
        sp.grouping = Some(cs[i]);
        i += 1;
    }
    if i < cs.len() && cs[i] == '.' {
        i += 1;
        let start = i;
        while i < cs.len() && cs[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err(err("Format specifier missing precision"));
        }
        sp.precision = Some(
            cs[start..i]
                .iter()
                .collect::<String>()
                .parse()
                .map_err(|_| err("Too many decimal digits in format string"))?,
        );
    }
    if i < cs.len() {
        sp.ty = Some(cs[i]);
        i += 1;
    }
    if i < cs.len() {
        return Err(err("Invalid format specifier"));
    }
    if sp.width > 1 << 20 || sp.precision.unwrap_or(0) > 1 << 20 {
        return Err(err("format width too large"));
    }
    Ok(sp)
}

fn group(digits: &str, sep: char, every: usize) -> String {
    let n = digits.len();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (n - i) % every == 0 {
            out.push(sep);
        }
        out.push(c);
    }
    out
}

fn pad(body: &str, sign: &str, sp: &Spec, default_align: char) -> String {
    let fill = sp.fill.unwrap_or(if sp.zero && sp.align.is_none() {
        '0'
    } else {
        ' '
    });
    let align = sp
        .align
        .unwrap_or(if sp.zero { '=' } else { default_align });
    let len = sign.chars().count() + body.chars().count();
    if len >= sp.width {
        return format!("{}{}", sign, body);
    }
    let n = sp.width - len;
    let f = |k: usize| std::iter::repeat(fill).take(k).collect::<String>();
    match align {
        '<' => format!("{}{}{}", sign, body, f(n)),
        '^' => format!("{}{}{}{}", f(n / 2), sign, body, f(n - n / 2)),
        '=' => format!("{}{}{}", sign, f(n), body),
        _ => format!("{}{}{}", f(n), sign, body),
    }
}

/// Python's exponent notation: 1.500000e+03.
fn fmt_exp(x: f64, prec: usize, upper: bool) -> String {
    let s = format!("{:.*e}", prec, x);
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let r = format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs());
    if upper {
        r.to_uppercase()
    } else {
        r
    }
}

/// Python's 'g' formatting of a finite non-negative number.
fn fmt_general(x: f64, prec: usize, alt: bool, upper: bool) -> String {
    let p = if prec == 0 { 1 } else { prec };
    if x == 0.0 {
        let mut s = String::from("0");
        if alt {
            s.push('.');
            s.extend(std::iter::repeat('0').take(p - 1));
        }
        return s;
    }
    let e = format!("{:.*e}", p - 1, x);
    let exp: i32 = e
        .split_once('e')
        .map(|(_, e)| e.parse().unwrap_or(0))
        .unwrap_or(0);
    let mut s = if exp >= -4 && exp < p as i32 {
        format!("{:.*}", (p as i32 - 1 - exp).max(0) as usize, x)
    } else {
        fmt_exp(x, p - 1, upper)
    };
    if !alt {
        // strip trailing zeros of the fraction
        let (m, rest) = match s.find(['e', 'E']) {
            Some(i) => (s[..i].to_string(), s[i..].to_string()),
            None => (s.clone(), String::new()),
        };
        let m = if m.contains('.') {
            m.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            m
        };
        s = m + &rest;
    }
    s
}

fn fmt_number(v: &Value, sp: &Spec) -> Result<String> {
    let ty = sp.ty;
    let is_int = matches!(v, Value::Int(_) | Value::Bool(_));
    let neg;
    let mut body: String;
    match ty {
        Some('d') | Some('b') | Some('o') | Some('x') | Some('X') | Some('c') | Some('n')
        | None
            if is_int =>
        {
            let i = v.as_int().unwrap_or(0);
            neg = i < 0;
            let u = i.unsigned_abs();
            body = match ty {
                Some('b') => format!("{:b}", u),
                Some('o') => format!("{:o}", u),
                Some('x') => format!("{:x}", u),
                Some('X') => format!("{:X}", u),
                Some('c') => {
                    return Ok(pad(
                        &char::from_u32(i as u32)
                            .map(String::from)
                            .unwrap_or_default(),
                        "",
                        sp,
                        '<',
                    ))
                }
                _ => u.to_string(),
            };
            if let Some(g) = sp.grouping {
                body = group(&body, g, if matches!(ty, Some('d') | None) { 3 } else { 4 });
            }
            if sp.alt {
                let prefix = match ty {
                    Some('b') => "0b",
                    Some('o') => "0o",
                    Some('x') => "0x",
                    Some('X') => "0X",
                    _ => "",
                };
                body = format!("{}{}", prefix, body);
            }
        }
        Some('e') | Some('E') | Some('f') | Some('F') | Some('g') | Some('G') | Some('%')
        | None => {
            let x = v.as_f64().unwrap_or(0.0);
            neg = x.is_sign_negative() && !(x == 0.0 && ty.is_none());
            let a = x.abs();
            let prec = sp.precision.unwrap_or(6);
            body = if a.is_nan() {
                "nan".into()
            } else if a.is_infinite() {
                "inf".into()
            } else {
                match ty {
                    Some('e') | Some('E') => fmt_exp(a, prec, ty == Some('E')),
                    Some('f') | Some('F') => format!("{:.*}", prec, a),
                    Some('%') => format!("{:.*}%", prec, a * 100.0),
                    Some('g') | Some('G') => fmt_general(a, prec, sp.alt, ty == Some('G')),
                    _ => match sp.precision {
                        None => fmt_float(a),
                        Some(p) => {
                            let s = fmt_general(a, p, sp.alt, false);
                            if s.contains(['.', 'e', 'n', 'i']) {
                                s
                            } else {
                                s + ".0"
                            }
                        }
                    },
                }
            };
            if matches!(ty, Some('F') | Some('G') | Some('E')) {
                body = body.to_uppercase();
            }
            if let Some(g) = sp.grouping {
                let (int, rest) = match body.find(|c: char| !c.is_ascii_digit()) {
                    Some(i) => (body[..i].to_string(), body[i..].to_string()),
                    None => (body.clone(), String::new()),
                };
                body = group(&int, g, 3) + &rest;
            }
        }
        Some(t) => {
            return Err(err(format!(
                "Unknown format code '{}' for object of type '{}'",
                t,
                v.type_name()
            )));
        }
    }
    let sign = if neg {
        "-"
    } else {
        match sp.sign {
            Some('+') => "+",
            Some(' ') => " ",
            _ => "",
        }
    };
    Ok(pad(&body, sign, sp, '>'))
}

/// format(value, spec), as Python's built-in.
pub(crate) fn format_value(v: &Value, spec: &str) -> Result<String> {
    if spec.is_empty() {
        return v.to_str();
    }
    let sp = parse_spec(spec)?;
    match v {
        Value::Str(s) => {
            if !matches!(sp.ty, None | Some('s')) {
                return Err(err(format!(
                    "Unknown format code '{}' for object of type 'str'",
                    sp.ty.unwrap_or(' ')
                )));
            }
            if sp.sign.is_some() {
                return Err(err("Sign not allowed in string format specifier"));
            }
            let body: String = match sp.precision {
                Some(p) => s.chars().take(p).collect(),
                None => s.to_string(),
            };
            Ok(pad(&body, "", &sp, '<'))
        }
        v if v.is_number() => fmt_number(v, &sp),
        Value::Undefined(_) => Ok(pad("", "", &sp, '<')),
        v => {
            if sp.ty.is_none() && sp.sign.is_none() && sp.precision.is_none() {
                Ok(pad(&v.to_str()?, "", &sp, '<'))
            } else {
                Err(err(format!(
                    "unsupported format string passed to {}.__format__",
                    v.type_name()
                )))
            }
        }
    }
}

/// str.format(*args, **kwargs).
pub(crate) fn str_format(fmt: &str, args: &[Value], kwargs: &[(String, Value)]) -> Result<String> {
    let cs: Vec<char> = fmt.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    let mut auto = 0usize;
    let mut manual = false;
    let mut automatic = false;
    while i < cs.len() {
        let c = cs[i];
        if c == '}' {
            if cs.get(i + 1) == Some(&'}') {
                out.push('}');
                i += 2;
                continue;
            }
            return Err(err("Single '}' encountered in format string"));
        }
        if c != '{' {
            out.push(c);
            i += 1;
            continue;
        }
        if cs.get(i + 1) == Some(&'{') {
            out.push('{');
            i += 2;
            continue;
        }
        // a field up to the matching '}'
        let mut depth = 1;
        let mut j = i + 1;
        while j < cs.len() {
            match cs[j] {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        if j >= cs.len() {
            return Err(err("expected '}' before end of string"));
        }
        let field: String = cs[i + 1..j].iter().collect();
        i = j + 1;
        let (name_part, spec) = match field.find(':') {
            Some(k) => (&field[..k], &field[k + 1..]),
            None => (field.as_str(), ""),
        };
        let (name_part, conv) = match name_part.find('!') {
            Some(k) => (&name_part[..k], Some(&name_part[k + 1..])),
            None => (name_part, None),
        };
        // the first part of the field name, then .attr and [key] parts
        let first_end = name_part.find(['.', '[']).unwrap_or(name_part.len());
        let first = &name_part[..first_end];
        let mut v = if first.is_empty() {
            if manual {
                return Err(err(
                    "cannot switch from manual field specification to automatic field numbering",
                ));
            }
            let v = args.get(auto).cloned().ok_or_else(|| {
                err(format!(
                    "Replacement index {} out of range for positional args tuple",
                    auto
                ))
            })?;
            auto += 1;
            automatic = true;
            v
        } else if let Ok(n) = first.parse::<usize>() {
            if automatic {
                return Err(err(
                    "cannot switch from automatic field numbering to manual field specification",
                ));
            }
            manual = true;
            args.get(n).cloned().ok_or_else(|| {
                err(format!(
                    "Replacement index {} out of range for positional args tuple",
                    n
                ))
            })?
        } else {
            kwargs
                .iter()
                .find(|(k, _)| k == first)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| err(format!("'{}'", first)))?
        };
        let mut rest = &name_part[first_end..];
        while !rest.is_empty() {
            if let Some(r) = rest.strip_prefix('.') {
                let end = r.find(['.', '[']).unwrap_or(r.len());
                if r[..end].starts_with('_') {
                    return Err(err(format!(
                        "access to attribute '{}' is unsafe",
                        &r[..end]
                    )));
                }
                v = getattr(&v, &r[..end])?;
                rest = &r[end..];
            } else if let Some(r) = rest.strip_prefix('[') {
                let end = r
                    .find(']')
                    .ok_or_else(|| err("Missing ']' in format string"))?;
                let key = &r[..end];
                let k = match key.parse::<i64>() {
                    Ok(n) => Value::Int(n),
                    Err(_) => Value::from(key),
                };
                v = getitem(&v, &k)?;
                rest = &r[end + 1..];
            } else {
                return Err(err(
                    "Only '.' or '[' may follow ']' in format field specifier",
                ));
            }
        }
        if v.is_undefined() {
            // str.format on Undefined prints it empty
        }
        let v = match conv {
            None => v,
            Some("r") | Some("a") => Value::from(v.repr()?),
            Some("s") => Value::from(v.to_str()?),
            Some(c) => return Err(err(format!("Unknown conversion specifier {}", c))),
        };
        // nested fields in the spec
        let spec = if spec.contains('{') {
            str_format(spec, args, kwargs)?
        } else {
            spec.to_string()
        };
        out.push_str(&format_value(&v, &spec)?);
        if out.len() > MAX_OUTPUT {
            return Err(err("string too large"));
        }
    }
    Ok(out)
}

/// `fmt % args`, Python's printf-style formatting.
pub(crate) fn printf(fmt: &str, args: &Value) -> Result<String> {
    let cs: Vec<char> = fmt.chars().collect();
    let mapping = args.as_map();
    let list: Vec<Value> = match args {
        Value::Tuple(t) => t.to_vec(),
        Value::Map(_) => Vec::new(),
        v => vec![v.clone()],
    };
    let mut next = 0usize;
    let mut out = String::new();
    let mut i = 0;
    let take = |next: &mut usize| -> Result<Value> {
        let v = list
            .get(*next)
            .cloned()
            .ok_or_else(|| err("not enough arguments for format string"))?;
        *next += 1;
        Ok(v)
    };
    while i < cs.len() {
        if cs[i] != '%' {
            out.push(cs[i]);
            i += 1;
            continue;
        }
        i += 1;
        let mut key = None;
        if cs.get(i) == Some(&'(') {
            let end = cs[i..]
                .iter()
                .position(|&c| c == ')')
                .ok_or_else(|| err("incomplete format key"))?;
            key = Some(cs[i + 1..i + end].iter().collect::<String>());
            i += end + 1;
        }
        let mut sp = Spec::default();
        while let Some(&c) = cs.get(i) {
            match c {
                '-' => sp.align = Some('<'),
                '+' => sp.sign = Some('+'),
                ' ' => {
                    if sp.sign.is_none() {
                        sp.sign = Some(' ')
                    }
                }
                '#' => sp.alt = true,
                '0' => sp.zero = true,
                _ => break,
            }
            i += 1;
        }
        if cs.get(i) == Some(&'*') {
            sp.width = take(&mut next)?.as_int().unwrap_or(0).max(0) as usize;
            i += 1;
        } else {
            let start = i;
            while cs.get(i).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
            }
            if i > start {
                sp.width = cs[start..i].iter().collect::<String>().parse().unwrap_or(0);
            }
        }
        if cs.get(i) == Some(&'.') {
            i += 1;
            if cs.get(i) == Some(&'*') {
                sp.precision = Some(take(&mut next)?.as_int().unwrap_or(0).max(0) as usize);
                i += 1;
            } else {
                let start = i;
                while cs.get(i).is_some_and(|c| c.is_ascii_digit()) {
                    i += 1;
                }
                sp.precision = Some(cs[start..i].iter().collect::<String>().parse().unwrap_or(0));
            }
        }
        if sp.width > 1 << 20 || sp.precision.unwrap_or(0) > 1 << 20 {
            return Err(err("format width too large"));
        }
        while matches!(cs.get(i), Some('h') | Some('l') | Some('L')) {
            i += 1;
        }
        let conv = *cs.get(i).ok_or_else(|| err("incomplete format"))?;
        i += 1;
        if conv == '%' {
            out.push('%');
            continue;
        }
        let v = match &key {
            Some(k) => mapping
                .ok_or_else(|| err("format requires a mapping"))?
                .get(k)
                .cloned()
                .ok_or_else(|| err(format!("'{}'", k)))?,
            None => take(&mut next)?,
        };
        if sp.zero && sp.align.is_none() {
            sp.align = Some('=');
            sp.fill = Some('0');
        } else {
            sp.zero = false;
        }
        let s = match conv {
            's' | 'r' | 'a' => {
                let s = if conv == 's' { v.to_str()? } else { v.repr()? };
                let s: String = match sp.precision {
                    Some(p) => s.chars().take(p).collect(),
                    None => s,
                };
                sp.fill = Some(' ');
                pad(&s, "", &sp, '>')
            }
            'd' | 'i' | 'u' => {
                let n = match &v {
                    Value::Float(f) => Value::Int(f.trunc() as i64),
                    v if v.as_int().is_some() => v.clone(),
                    v => {
                        return Err(err(format!(
                            "%d format: a real number is required, not {}",
                            v.type_name()
                        )))
                    }
                };
                sp.ty = Some('d');
                fmt_number(&n, &sp)?
            }
            'x' | 'X' | 'o' => {
                let n = v.as_int().ok_or_else(|| {
                    err(format!(
                        "%{} format: an integer is required, not {}",
                        conv,
                        v.type_name()
                    ))
                })?;
                sp.ty = Some(conv);
                fmt_number(&Value::Int(n), &sp)?
            }
            'f' | 'F' | 'e' | 'E' | 'g' | 'G' => {
                let x = v
                    .as_f64()
                    .ok_or_else(|| err(format!("must be real number, not {}", v.type_name())))?;
                sp.ty = Some(conv);
                fmt_number(&Value::Float(x), &sp)?
            }
            'c' => match &v {
                Value::Str(s) if s.chars().count() == 1 => s.to_string(),
                v => char::from_u32(v.as_int().unwrap_or(0) as u32)
                    .map(String::from)
                    .unwrap_or_default(),
            },
            c => return Err(err(format!("unsupported format character '{}'", c))),
        };
        out.push_str(&s);
        if out.len() > MAX_OUTPUT {
            return Err(err("string too large"));
        }
    }
    if mapping.is_none() && next < list.len() {
        return Err(err("not all arguments converted during string formatting"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_specs() {
        assert_eq!(format_value(&Value::Float(1.23456), ".2f").unwrap(), "1.23");
        assert_eq!(format_value(&Value::Int(42), "05d").unwrap(), "00042");
        assert_eq!(
            format_value(&Value::Int(1234567), ",").unwrap(),
            "1,234,567"
        );
        assert_eq!(format_value(&Value::from("ab"), ">4").unwrap(), "  ab");
        assert_eq!(
            format_value(&Value::Float(1234.5), "e").unwrap(),
            "1.234500e+03"
        );
        assert_eq!(
            format_value(&Value::Float(0.00001234), "g").unwrap(),
            "1.234e-05"
        );
        assert_eq!(
            str_format(
                "{} {name} {0}",
                &[Value::Int(1)],
                &[("name".into(), Value::from("x"))]
            )
            .unwrap_err()
            .0,
            "cannot switch from automatic field numbering to manual field specification"
        );
        assert_eq!(
            printf(
                "%s-%05.1f|%-3d|",
                &Value::tuple(vec![Value::from("a"), Value::Float(2.25), Value::Int(7)])
            )
            .unwrap(),
            "a-002.2|7  |"
        );
    }

    #[test]
    fn floor_and_mod() {
        assert_eq!(
            binop(BinOp::FloorDiv, &Value::Int(7), &Value::Int(-2)).unwrap(),
            Value::Int(-4)
        );
        assert_eq!(
            binop(BinOp::Mod, &Value::Int(-7), &Value::Int(3)).unwrap(),
            Value::Int(2)
        );
        assert_eq!(
            binop(BinOp::Mod, &Value::Float(-7.5), &Value::Int(2)).unwrap(),
            Value::Float(0.5)
        );
    }
}
