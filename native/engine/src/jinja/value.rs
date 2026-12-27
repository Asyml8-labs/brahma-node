// SPDX-License-Identifier: AGPL-3.0-only
//! Template values with Python's semantics: truthiness, `==` across numbers, ordering, `str()`,
//! `repr()`, and `json.dumps` as the transformers `tojson` filter calls it.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;

use super::eval::MacroDef;
use super::parser::ForLoop;
use crate::{err, Result};

/// Keys that are not strings (a template's `{1: 'a'}`) are kept in a Map's string keys behind
/// this mark; `encode_key` and `decode_key` convert.
const KEY_MARK: char = '\u{0}';

/// The Map key of a hashable value.
pub(crate) fn encode_key(v: &Value) -> Result<String> {
    Ok(match v {
        Value::Str(s) | Value::Markup(s) if s.starts_with(KEY_MARK) => {
            format!("{}s{}", KEY_MARK, s)
        }
        Value::Str(s) | Value::Markup(s) => s.to_string(),
        Value::Bool(_) | Value::Int(_) => format!("{}i{}", KEY_MARK, v.as_int().unwrap_or(0)),
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 9.0e15 => {
            format!("{}i{}", KEY_MARK, *f as i64)
        }
        Value::Float(f) => format!("{}f{:x}", KEY_MARK, f.to_bits()),
        Value::None => format!("{}n", KEY_MARK),
        v => return Err(err(format!("unhashable type: '{}'", v.type_name()))),
    })
}

/// The value a Map key stands for.
pub(crate) fn decode_key(k: &str) -> Value {
    let Some(rest) = k.strip_prefix(KEY_MARK) else {
        return Value::from(k);
    };
    let (tag, body) = rest.split_at(rest.char_indices().nth(1).map_or(rest.len(), |(i, _)| i));
    match tag {
        "s" => Value::from(body),
        "i" => body.parse().map(Value::Int).unwrap_or(Value::None),
        "f" => u64::from_str_radix(body, 16)
            .map(|b| Value::Float(f64::from_bits(b)))
            .unwrap_or(Value::None),
        _ => Value::None,
    }
}

/// Nesting deeper than this is refused (repr, json, comparisons and stored namespace values).
pub(crate) const MAX_DEPTH: usize = 256;

/// A template value.
#[derive(Clone, Debug)]
pub enum Value {
    /// A missing variable, attribute or item. The text is the error raised when it is used.
    Undefined(Option<Arc<str>>),
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    /// A string marked safe (the `safe` and `escape` filters): `+` and `%` HTML-escape the
    /// plain strings they combine it with, as markupsafe.Markup does.
    Markup(Arc<str>),
    List(Arc<List>),
    Tuple(Arc<List>),
    Map(Arc<Map>),
    /// Functions, macros, namespaces and loop objects made while rendering.
    Object(Object),
}

/// The items of a list or tuple.
#[derive(Clone, Debug, Default)]
pub struct List {
    items: Vec<Value>,
    depth: u32,
}

impl List {
    pub fn new(items: Vec<Value>) -> List {
        let depth = items.iter().map(|v| v.depth()).max().unwrap_or(0) + 1;
        List { items, depth }
    }
    pub fn items(&self) -> &[Value] {
        &self.items
    }
}

impl std::ops::Deref for List {
    type Target = [Value];
    fn deref(&self) -> &[Value] {
        &self.items
    }
}

/// An insertion-ordered string -> Value map (a Python dict).
#[derive(Clone, Debug, Default)]
pub struct Map {
    entries: IndexMap<String, Value>,
    depth: u32,
}

impl Map {
    pub fn new() -> Map {
        Map::default()
    }
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<Value>) {
        let value = value.into();
        self.depth = self.depth.max(value.depth() + 1);
        self.entries.insert(key.into(), value);
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.get(key)
    }
    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.entries.iter()
    }
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }
    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.entries.values()
    }
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.depth = 0;
    }
}

impl FromIterator<(String, Value)> for Map {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(iter: I) -> Map {
        let mut m = Map::new();
        for (k, v) in iter {
            m.insert(k, v);
        }
        m
    }
}

/// Something only a render makes: a function, macro, namespace, loop or bound method.
#[derive(Clone)]
pub struct Object(pub(crate) Arc<Obj>);

impl std::fmt::Debug for Object {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.repr())
    }
}

pub(crate) enum Obj {
    Namespace(Mutex<Map>),
    Builtin(Builtin),
    Method(Value, Arc<str>),
    Macro(Arc<MacroDef>),
    Loop(LoopInfo),
    Joiner(String, Mutex<bool>),
    Cycler(Vec<Value>, Mutex<usize>),
    /// A one-pass iterator (a filter's generator): truthy, no len(), used up by iterating.
    /// The error, if any, comes after the items (the generator failed there).
    Iter(Mutex<IterState>, &'static str),
}

pub(crate) struct IterState {
    pub items: Option<Vec<Value>>,
    pub error: Option<crate::Error>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Builtin {
    Range,
    Dict,
    DictFromKeys,
    Namespace,
    RaiseException,
    StrftimeNow,
    Joiner,
    Cycler,
    Lipsum,
}

pub(crate) struct LoopInfo {
    pub index0: usize,
    pub length: usize,
    pub prev: Option<Value>,
    pub next: Option<Value>,
    pub depth0: usize,
    pub recursive: Option<Arc<ForLoop>>,
    pub changed: Arc<Mutex<Option<Vec<Value>>>>,
}

impl Obj {
    fn type_name(&self) -> &'static str {
        match self {
            Obj::Namespace(_) => "Namespace",
            Obj::Builtin(_) | Obj::Method(..) => "builtin_function_or_method",
            Obj::Macro(_) => "Macro",
            Obj::Loop(_) => "LoopContext",
            Obj::Joiner(..) => "Joiner",
            Obj::Cycler(..) => "Cycler",
            Obj::Iter(_, kind) => kind,
        }
    }
    fn repr(&self) -> String {
        match self {
            Obj::Namespace(_) => "<Namespace>".into(),
            Obj::Builtin(b) => format!("<function {}>", builtin_name(*b)),
            Obj::Method(v, name) => {
                format!("<built-in method {} of {} object>", name, v.type_name())
            }
            Obj::Macro(m) => format!("<Macro '{}'>", m.name),
            Obj::Loop(l) => format!("<LoopContext {}/{}>", l.index0 + 1, l.length),
            Obj::Joiner(..) => "<Joiner>".into(),
            Obj::Cycler(..) => "<Cycler>".into(),
            Obj::Iter(_, kind) => format!("<{} object>", kind),
        }
    }
}

pub(crate) fn builtin_name(b: Builtin) -> &'static str {
    match b {
        Builtin::Range => "range",
        Builtin::Dict => "dict",
        Builtin::DictFromKeys => "fromkeys",
        Builtin::Namespace => "namespace",
        Builtin::RaiseException => "raise_exception",
        Builtin::StrftimeNow => "strftime_now",
        Builtin::Joiner => "joiner",
        Builtin::Cycler => "cycler",
        Builtin::Lipsum => "lipsum",
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::Str(s.into())
    }
}
impl From<String> for Value {
    fn from(s: String) -> Value {
        Value::Str(s.into())
    }
}
impl From<bool> for Value {
    fn from(b: bool) -> Value {
        Value::Bool(b)
    }
}
impl From<i64> for Value {
    fn from(i: i64) -> Value {
        Value::Int(i)
    }
}
impl From<i32> for Value {
    fn from(i: i32) -> Value {
        Value::Int(i as i64)
    }
}
impl From<usize> for Value {
    fn from(i: usize) -> Value {
        Value::Int(i as i64)
    }
}
impl From<f64> for Value {
    fn from(f: f64) -> Value {
        Value::Float(f)
    }
}
impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Value {
        Value::List(Arc::new(List::new(v)))
    }
}
impl From<Map> for Value {
    fn from(m: Map) -> Value {
        Value::Map(Arc::new(m))
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Value {
        v.map_or(Value::None, Into::into)
    }
}

impl Value {
    /// A JSON value. serde_json without `preserve_order` sorts object keys; `Value::parse_json`
    /// keeps the order of the text, as Python's json.loads does.
    pub fn from_json(v: &serde_json::Value) -> Value {
        match v {
            serde_json::Value::Null => Value::None,
            serde_json::Value::Bool(b) => Value::Bool(*b),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(i) => Value::Int(i),
                None => Value::Float(n.as_f64().unwrap_or(f64::NAN)),
            },
            serde_json::Value::String(s) => Value::from(s.as_str()),
            serde_json::Value::Array(a) => {
                Value::from(a.iter().map(Value::from_json).collect::<Vec<_>>())
            }
            serde_json::Value::Object(o) => Value::from(
                o.iter()
                    .map(|(k, v)| (k.clone(), Value::from_json(v)))
                    .collect::<Map>(),
            ),
        }
    }

    /// Parses JSON text, keeping object keys in the order they come.
    pub fn parse_json(text: &str) -> Result<Value> {
        let mut p = JsonParser {
            s: text.as_bytes(),
            text,
            i: 0,
        };
        p.ws();
        let v = p.value(0)?;
        p.ws();
        if p.i != p.s.len() {
            return Err(p.fail("extra data"));
        }
        Ok(v)
    }

    pub(crate) fn undefined(hint: impl Into<String>) -> Value {
        Value::Undefined(Some(hint.into().into()))
    }

    pub(crate) fn obj(o: Obj) -> Value {
        Value::Object(Object(Arc::new(o)))
    }

    /// A one-pass iterator over `items`, as a filter's generator.
    pub(crate) fn iter(items: Vec<Value>, kind: &'static str) -> Value {
        Value::obj(Obj::Iter(
            Mutex::new(IterState {
                items: Some(items),
                error: None,
            }),
            kind,
        ))
    }

    /// A generator that yields `items`, then fails with `error`.
    pub(crate) fn iter_failing(
        items: Vec<Value>,
        error: Option<crate::Error>,
        kind: &'static str,
    ) -> Value {
        Value::obj(Obj::Iter(
            Mutex::new(IterState {
                items: Some(items),
                error,
            }),
            kind,
        ))
    }

    pub(crate) fn tuple(items: Vec<Value>) -> Value {
        Value::Tuple(Arc::new(List::new(items)))
    }

    pub fn is_undefined(&self) -> bool {
        matches!(self, Value::Undefined(_))
    }

    /// A Markup as a plain string; anything else as it is.
    pub(crate) fn plain(self) -> Value {
        match self {
            Value::Markup(s) => Value::Str(s),
            v => v,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Markup(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&Map> {
        match self {
            Value::Map(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(l) | Value::Tuple(l) => Some(l),
            _ => None,
        }
    }

    pub(crate) fn depth(&self) -> u32 {
        match self {
            Value::List(l) | Value::Tuple(l) => l.depth,
            Value::Map(m) => m.depth,
            Value::Object(o) => match &*o.0 {
                Obj::Namespace(m) => m.try_lock().map(|m| m.depth + 1).unwrap_or(1),
                Obj::Method(v, _) => v.depth() + 1,
                _ => 1,
            },
            _ => 0,
        }
    }

    /// The error a use of an undefined value raises.
    pub(crate) fn undefined_error(&self) -> crate::Error {
        match self {
            Value::Undefined(Some(h)) => err(h.to_string()),
            _ => err("value is undefined"),
        }
    }

    /// Python's type name, for error messages.
    pub(crate) fn type_name(&self) -> &'static str {
        match self {
            Value::Undefined(_) => "Undefined",
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Markup(_) => "Markup",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Map(_) => "dict",
            Value::Object(o) => o.0.type_name(),
        }
    }

    /// Jinja's name for an object in "has no attribute" messages.
    pub(crate) fn object_type_repr(&self) -> String {
        match self {
            Value::None => "None".into(),
            v => format!("{} object", v.type_name()),
        }
    }

    /// Python truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            Value::Undefined(_) | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) | Value::Markup(s) => !s.is_empty(),
            Value::List(l) | Value::Tuple(l) => !l.is_empty(),
            Value::Map(m) => !m.is_empty(),
            Value::Object(_) => true,
        }
    }

    pub(crate) fn is_number(&self) -> bool {
        matches!(self, Value::Bool(_) | Value::Int(_) | Value::Float(_))
    }

    /// int or bool as an integer.
    pub(crate) fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Bool(b) => Some(*b as i64 as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// len(); Undefined has length 0.
    pub(crate) fn len(&self) -> Result<usize> {
        match self {
            Value::Undefined(_) => Ok(0),
            Value::Str(s) | Value::Markup(s) => Ok(s.chars().count()),
            Value::List(l) | Value::Tuple(l) => Ok(l.len()),
            Value::Map(m) => Ok(m.len()),
            Value::Object(o) => match &*o.0 {
                Obj::Namespace(_) => Err(err("object of type 'Namespace' has no len()")),
                Obj::Loop(l) => Ok(l.length),
                _ => Err(err(format!(
                    "object of type '{}' has no len()",
                    self.type_name()
                ))),
            },
            v => Err(err(format!(
                "object of type '{}' has no len()",
                v.type_name()
            ))),
        }
    }

    /// The items `for` and the sequence filters walk: a dict gives its keys, a string its
    /// characters, Undefined nothing.
    pub(crate) fn iter_values(&self) -> Result<Vec<Value>> {
        match self {
            Value::Undefined(_) => Ok(Vec::new()),
            Value::List(l) | Value::Tuple(l) => Ok(l.to_vec()),
            Value::Map(m) => Ok(m.keys().map(|k| decode_key(k)).collect()),
            Value::Str(s) | Value::Markup(s) => {
                Ok(s.chars().map(|c| Value::from(c.to_string())).collect())
            }
            Value::Object(o) => match &*o.0 {
                Obj::Iter(state, _) => {
                    let mut st = state.lock().map_err(|_| err("iterator poisoned"))?;
                    let items = st.items.take().unwrap_or_default();
                    match st.error.take() {
                        Some(e) => Err(e),
                        None => Ok(items),
                    }
                }
                Obj::Namespace(_) => Err(err("'Namespace' object is not iterable")),
                _ => Err(err(format!(
                    "'{}' object is not iterable",
                    self.type_name()
                ))),
            },
            v => Err(err(format!("'{}' object is not iterable", v.type_name()))),
        }
    }

    /// str(): what `{{ value }}` prints.
    pub fn to_str(&self) -> Result<String> {
        match self {
            Value::Str(s) | Value::Markup(s) => Ok(s.to_string()),
            Value::Undefined(_) => Ok(String::new()),
            v => {
                let mut s = String::new();
                repr_into(v, &mut s, 0)?;
                Ok(s)
            }
        }
    }

    /// repr().
    pub(crate) fn repr(&self) -> Result<String> {
        let mut s = String::new();
        repr_into(self, &mut s, 0)?;
        Ok(s)
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_str().unwrap_or_default())
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Value) -> bool {
        py_eq(self, other)
    }
}

/// Python's `==`: 1 == 1.0 == True, a tuple never equals a list.
pub(crate) fn py_eq(a: &Value, b: &Value) -> bool {
    eq_depth(a, b, 0)
}

fn eq_depth(a: &Value, b: &Value, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    if let (Some(x), Some(y)) = (a.as_str(), b.as_str()) {
        return x == y;
    }
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(_), _) | (_, Value::Float(_)) if a.is_number() && b.is_number() => {
            num_eq(a, b)
        }
        (x, y) if x.is_number() && y.is_number() => x.as_int() == y.as_int(),
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::None, Value::None) => true,
        (Value::Undefined(_), Value::Undefined(_)) => true,
        (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(p, q)| eq_depth(p, q, depth + 1))
        }
        (Value::Map(x), Value::Map(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| eq_depth(v, w, depth + 1)))
        }
        (Value::Object(x), Value::Object(y)) => Arc::ptr_eq(&x.0, &y.0),
        _ => false,
    }
}

fn num_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Float(f), other) | (other, Value::Float(f)) => {
            let i = other.as_int().unwrap_or(0);
            // exact comparison of an integer with a float, as Python does
            f.is_finite() && f.fract() == 0.0 && {
                let r = *f;
                if r.abs() < 9.0e15 {
                    r as i64 == i
                } else {
                    (i as f64) == r && (r as i128) == i as i128
                }
            }
        }
        _ => false,
    }
}

/// Python's `<` ordering; None means the types do not compare (a TypeError).
pub(crate) fn py_cmp(a: &Value, b: &Value) -> Result<std::cmp::Ordering> {
    cmp_depth(a, b, 0)
}

fn cmp_depth(a: &Value, b: &Value, depth: usize) -> Result<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if depth > MAX_DEPTH {
        return Err(err("maximum recursion depth exceeded in comparison"));
    }
    if let (Some(x), Some(y)) = (a.as_str(), b.as_str()) {
        return Ok(x.cmp(y));
    }
    match (a, b) {
        (x, y) if x.is_number() && y.is_number() => match (x, y) {
            (Value::Float(_), _) | (_, Value::Float(_)) => {
                let (p, q) = (x.as_f64().unwrap_or(0.0), y.as_f64().unwrap_or(0.0));
                Ok(p.partial_cmp(&q).unwrap_or(Ordering::Equal))
            }
            _ => Ok(x.as_int().cmp(&y.as_int())),
        },
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                if !eq_depth(p, q, depth + 1) {
                    return cmp_depth(p, q, depth + 1);
                }
            }
            Ok(x.len().cmp(&y.len()))
        }
        _ => Err(err(format!(
            "'<' not supported between instances of '{}' and '{}'",
            a.type_name(),
            b.type_name()
        ))),
    }
}

/// Python's float repr: the shortest text that reads back, exponent outside 1e-4..1e16.
pub(crate) fn fmt_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let neg = f < 0.0;
    let (digits, exp) = shortest_digits(f.abs());
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = exp as usize + 1;
            if digits.len() <= int_len {
                out.push_str(&digits);
                out.extend(std::iter::repeat('0').take(int_len - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        } else {
            out.push_str("0.");
            out.extend(std::iter::repeat('0').take((-exp - 1) as usize));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    out
}

fn sci_parts(s: &str) -> (String, i32) {
    let (mant, exp) = s.split_once('e').unwrap_or((s, "0"));
    (
        mant.chars().filter(|c| c.is_ascii_digit()).collect(),
        exp.parse().unwrap_or(0),
    )
}

/// The shortest digits that read back as `f` (positive, finite) and their decimal exponent.
/// Where two such strings are equally near, Python's repr takes the even last digit.
fn shortest_digits(f: f64) -> (String, i32) {
    let (digits, exp) = sci_parts(&format!("{:e}", f));
    let n = digits.len();
    // the exact value, 25 digits past the shortest: a tie reads "5000..." there
    let (exact, eexp) = sci_parts(&format!("{:.*e}", n - 1 + 25, f));
    if eexp != exp && !(eexp + 1 == exp) {
        return (digits, exp);
    }
    if eexp != exp
        || exact.len() < n + 1
        || &exact[n..n + 1] != "5"
        || exact[n + 1..].bytes().any(|b| b != b'0')
    {
        return (digits, exp);
    }
    let low = exact[..n].to_string();
    let mut high: Vec<u8> = low.bytes().collect();
    let mut i = n;
    let mut carry = true;
    while carry && i > 0 {
        i -= 1;
        if high[i] == b'9' {
            high[i] = b'0';
        } else {
            high[i] += 1;
            carry = false;
        }
    }
    if carry {
        return (digits, exp);
    }
    let high = String::from_utf8(high).unwrap_or_default();
    let reads_back = |d: &str| {
        format!("{}.{}e{}", &d[..1], &d[1..], exp)
            .parse::<f64>()
            .is_ok_and(|g| g == f)
    };
    let even = |d: &str| d.as_bytes()[n - 1] % 2 == 0;
    for cand in [&low, &high] {
        if even(cand) && reads_back(cand) {
            let trimmed = cand.trim_end_matches('0');
            return (
                if trimmed.is_empty() {
                    "0".into()
                } else {
                    trimmed.to_string()
                },
                exp,
            );
        }
    }
    (digits, exp)
}

/// Characters Python's repr escapes (not str.isprintable), as far as this table goes.
pub(crate) fn py_printable(c: char) -> bool {
    let u = c as u32;
    !(u < 0x20
        || (0x7f..=0xa0).contains(&u)
        || u == 0xad
        || (0x600..=0x605).contains(&u)
        || u == 0x61c
        || u == 0x6dd
        || u == 0x70f
        || u == 0x8e2
        || u == 0x1680
        || u == 0x180e
        || (0x2000..=0x200f).contains(&u)
        || (0x2028..=0x202f).contains(&u)
        || (0x205f..=0x2064).contains(&u)
        || (0x2066..=0x206f).contains(&u)
        || u == 0x3000
        || (0xd800..=0xf8ff).contains(&u)
        || u == 0xfeff
        || (0xfff9..=0xfffb).contains(&u)
        || u == 0x110bd
        || (0x1d173..=0x1d17a).contains(&u)
        || u == 0xe0001
        || (0xe0020..=0xe007f).contains(&u)
        || u >= 0xf0000)
}

pub(crate) fn repr_str(s: &str, out: &mut String) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !py_printable(c) => {
                let u = c as u32;
                let _ = if u < 0x100 {
                    write!(out, "\\x{:02x}", u)
                } else if u < 0x10000 {
                    write!(out, "\\u{:04x}", u)
                } else {
                    write!(out, "\\U{:08x}", u)
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

fn repr_map(m: &Map, out: &mut String, depth: usize) -> Result<()> {
    out.push('{');
    for (i, (k, v)) in m.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        repr_into(&decode_key(k), out, depth + 1)?;
        out.push_str(": ");
        repr_into(v, out, depth + 1)?;
    }
    out.push('}');
    Ok(())
}

fn repr_into(v: &Value, out: &mut String, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(err(
            "maximum recursion depth exceeded while getting the repr of an object",
        ));
    }
    let limit = super::eval::MAX_OUTPUT;
    if out.len() > limit || v.as_str().is_some_and(|s| out.len() + s.len() > limit) {
        return Err(err("string too large"));
    }
    match v {
        Value::Undefined(_) => out.push_str("Undefined"),
        Value::None => out.push_str("None"),
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Int(i) => {
            let _ = write!(out, "{}", i);
        }
        Value::Float(f) => out.push_str(&fmt_float(*f)),
        Value::Str(s) => repr_str(s, out),
        Value::Markup(s) => {
            out.push_str("Markup(");
            repr_str(s, out);
            out.push(')');
        }
        Value::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr_into(x, out, depth + 1)?;
            }
            out.push(']');
        }
        Value::Tuple(l) => {
            out.push('(');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr_into(x, out, depth + 1)?;
            }
            if l.len() == 1 {
                out.push(',');
            }
            out.push(')');
        }
        Value::Map(m) => repr_map(m, out, depth)?,
        Value::Object(o) => match &*o.0 {
            Obj::Namespace(m) => {
                // a namespace inside its own repr prints as {...}, as Python does
                let id = Arc::as_ptr(&o.0) as usize;
                if REPR_ACTIVE.with(|a| a.borrow().contains(&id)) {
                    out.push_str("<Namespace {...}>");
                    return Ok(());
                }
                let m = m.lock().map(|m| m.clone()).unwrap_or_default();
                REPR_ACTIVE.with(|a| a.borrow_mut().push(id));
                out.push_str("<Namespace ");
                let r = repr_map(&m, out, depth + 1);
                REPR_ACTIVE.with(|a| a.borrow_mut().pop());
                r?;
                out.push('>');
            }
            obj => out.push_str(&obj.repr()),
        },
    }
    Ok(())
}

thread_local! {
    /// Namespaces whose repr is being written on this thread.
    static REPR_ACTIVE: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// json.dumps options.
pub(crate) struct JsonOpts {
    pub ensure_ascii: bool,
    pub indent: Option<String>,
    pub item_sep: String,
    pub key_sep: String,
    pub sort_keys: bool,
}

/// json.dumps(value, ...) as Python writes it.
pub(crate) fn to_json(v: &Value, o: &JsonOpts) -> Result<String> {
    let mut out = String::new();
    json_into(v, o, &mut out, 0)?;
    Ok(out)
}

fn json_str(s: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ascii && (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_into(v: &Value, o: &JsonOpts, out: &mut String, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(err(
            "maximum recursion depth exceeded while encoding a JSON object",
        ));
    }
    let limit = super::eval::MAX_OUTPUT;
    if out.len() > limit || v.as_str().is_some_and(|s| out.len() + s.len() > limit) {
        return Err(err("string too large"));
    }
    let newline = |out: &mut String, level: usize| {
        if let Some(ind) = &o.indent {
            out.push('\n');
            for _ in 0..level {
                out.push_str(ind);
            }
        }
    };
    match v {
        Value::None => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{}", i);
        }
        Value::Float(f) => {
            if f.is_nan() {
                out.push_str("NaN")
            } else if f.is_infinite() {
                out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" })
            } else {
                out.push_str(&fmt_float(*f))
            }
        }
        Value::Str(s) | Value::Markup(s) => json_str(s, o.ensure_ascii, out),
        Value::List(l) | Value::Tuple(l) => {
            if l.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                json_into(x, o, out, depth + 1)?;
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Map(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            let mut entries: Vec<(String, &Value)> = Vec::new();
            for (k, x) in m.iter() {
                let k = match decode_key(k) {
                    Value::Str(s) => s.to_string(),
                    Value::Int(i) => i.to_string(),
                    Value::Float(f) if f.is_nan() => "NaN".into(),
                    Value::Float(f) if f.is_infinite() => {
                        if f > 0.0 {
                            "Infinity".into()
                        } else {
                            "-Infinity".into()
                        }
                    }
                    Value::Float(f) => fmt_float(f),
                    _ => "null".into(),
                };
                entries.push((k, x));
            }
            if o.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (k, x)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                json_str(&k, o.ensure_ascii, out);
                out.push_str(&o.key_sep);
                json_into(x, o, out, depth + 1)?;
            }
            newline(out, depth);
            out.push('}');
        }
        other => {
            return Err(err(format!(
                "Object of type {} is not JSON serializable",
                other.type_name()
            )));
        }
    }
    Ok(())
}

struct JsonParser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

impl JsonParser<'_> {
    fn fail(&self, what: &str) -> crate::Error {
        err(format!("invalid JSON: {} at byte {}", what, self.i))
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, lit: &str) -> bool {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > 128 {
            return Err(self.fail("nesting too deep"));
        }
        match self.s.get(self.i) {
            None => Err(self.fail("unexpected end")),
            Some(b'{') => {
                self.i += 1;
                let mut m = Map::new();
                self.ws();
                if self.eat("}") {
                    return Ok(Value::from(m));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err(self.fail("expected a key"));
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return Err(self.fail("expected ':'"));
                    }
                    self.ws();
                    let v = self.value(depth + 1)?;
                    m.insert(k, v);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("}") {
                        return Ok(Value::from(m));
                    }
                    return Err(self.fail("expected ',' or '}'"));
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Ok(Value::from(items));
                }
                loop {
                    self.ws();
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("]") {
                        return Ok(Value::from(items));
                    }
                    return Err(self.fail("expected ',' or ']'"));
                }
            }
            Some(b'"') => Ok(Value::from(self.string()?)),
            Some(b't') if self.eat("true") => Ok(Value::Bool(true)),
            Some(b'f') if self.eat("false") => Ok(Value::Bool(false)),
            Some(b'n') if self.eat("null") => Ok(Value::None),
            Some(b'N') if self.eat("NaN") => Ok(Value::Float(f64::NAN)),
            Some(b'I') if self.eat("Infinity") => Ok(Value::Float(f64::INFINITY)),
            Some(b'-') if self.eat("-Infinity") => Ok(Value::Float(f64::NEG_INFINITY)),
            Some(c) if *c == b'-' || c.is_ascii_digit() => self.number(),
            Some(_) => Err(self.fail("unexpected character")),
        }
    }
    fn number(&mut self) -> Result<Value> {
        let start = self.i;
        let mut float = false;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'0'..=b'9' => {}
                b'.' | b'e' | b'E' | b'+' | b'-' => float = true,
                _ => break,
            }
            self.i += 1;
        }
        let t = &self.text[start..self.i];
        if !float {
            if let Ok(i) = t.parse::<i64>() {
                return Ok(Value::Int(i));
            }
        }
        t.parse::<f64>()
            .map(Value::Float)
            .map_err(|_| self.fail("bad number"))
    }
    fn hex4(&mut self) -> Result<u32> {
        let h = self
            .text
            .get(self.i..self.i + 4)
            .ok_or_else(|| self.fail("bad \\u escape"))?;
        let v = u32::from_str_radix(h, 16).map_err(|_| self.fail("bad \\u escape"))?;
        self.i += 4;
        Ok(v)
    }
    fn string(&mut self) -> Result<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                self.i += 1;
            }
            out.push_str(&self.text[start..self.i]);
            match self.s.get(self.i) {
                None => return Err(self.fail("unterminated string")),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => {
                    self.i += 1;
                    let c = *self.s.get(self.i).ok_or_else(|| self.fail("bad escape"))?;
                    self.i += 1;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut u = self.hex4()?;
                            if (0xd800..0xdc00).contains(&u) && self.s[self.i..].starts_with(b"\\u")
                            {
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xdc00..0xe000).contains(&lo) {
                                    u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                                } else {
                                    self.i = save;
                                }
                            }
                            out.push(char::from_u32(u).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err(self.fail("bad escape")),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_python() {
        for (f, s) in [
            (1e16, "1e+16"),
            (1.5e-5, "1.5e-05"),
            (0.1 + 0.2, "0.30000000000000004"),
            (2.0, "2.0"),
            (123456789.125, "123456789.125"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (-2.5e-7, "-2.5e-07"),
            (1.2345e100, "1.2345e+100"),
        ] {
            assert_eq!(fmt_float(f), s);
        }
    }

    #[test]
    fn floats_repr_like_python() {
        for (bits, want) in [
            (0x430c6bf526340002, "1000000000000000.2"),
            (0x430c6bf526340006, "1000000000000000.8"),
            (0x431c6bf526340002, "2000000000000000.5"),
            (0x432c6bf526340002, "4000000000000001.0"),
            (0x4341c37937e08001, "1.0000000000000002e+16"),
            (0x4340000000000000, "9007199254740992.0"),
            (0x0000000000000001, "5e-324"),
            (0x7fefffffffffffff, "1.7976931348623157e+308"),
            (0x3fb999999999999a, "0.1"),
            (0x3e90c6f7a0b5ed8d, "2.5e-07"),
            (0x40fe240c00000000, "123456.75"),
            (0x4480f0cf064dd592, "1e+22"),
            (0x44b52d02c7e14af6, "1e+23"),
            (0x4331c37937e08000, "5000000000000000.0"),
            (0x415027c70e1aef14, "4235036.220393915"),
            (0x430fb5351e2feb8a, "1115620502797681.2"),
            (0x4338072cd6fe64b8, "6763288608007352.0"),
            (0x42e8f2a0d5f4b3b3, "219442876229021.6"),
            (0x429140e23238ad00, "4742592630315.25"),
            (0x403d48159a88fc6c, "29.281579645580152"),
            (0x3fa450c4e6c3f33a, "0.0396787196823198"),
            (0x438a0e705b6e6e40, "2.346952040821412e+17"),
            (0x412865a6e1988ada, "799443.4406169311"),
            (0x3fab03f5f8130c43, "0.05276459363224053"),
            (0x42ec60650e25717a, "249602702912395.8"),
            (0x43dfbb63f06d3ff0, "9.146124480387465e+18"),
            (0x41461ff43bab6c3a, "2899944.4661689075"),
            (0x430c01055a8be47c, "985302731685007.5"),
            (0x3f928bc8f3c64af8, "0.01811136234170882"),
            (0x41b7cbc633333c80, "399230515.2001419"),
            (0x41c84cff57324a96, "815398574.3929012"),
            (0x4311ad5ed388a248, "1243924347889810.0"),
            (0x42c9dfdbcc22af59, "56898511979870.695"),
            (0x4246251b54594360, "190223657138.52637"),
            (0x42d622bd7fb22640, "97353855846553.0"),
            (0x42692b17d707107f, "864777320504.5155"),
            (0x3fce095707923987, "0.23466003293692614"),
            (0x40c930bc9403560e, "12897.473266999263"),
            (0x429db7f318bfd1f2, "8168973676532.486"),
            (0x4246013e83868a2a, "189020309261.0794"),
            (0x43888e5e01762742, "2.2118188299668077e+17"),
            (0x43808b3f9e4795d2, "1.4901455942600147e+17"),
            (0x3feb4511349aae91, "0.8521810557771962"),
            (0x436994571bda792e, "5.759981014507762e+16"),
        ] {
            assert_eq!(fmt_float(f64::from_bits(bits)), want);
        }
    }

    #[test]
    fn json_keeps_order() {
        let v = Value::parse_json(r#"{"b": 1, "a": [1.5, "x\u00e9\ud83c\udf89", null, true]}"#)
            .unwrap();
        let o = JsonOpts {
            ensure_ascii: false,
            indent: None,
            item_sep: ", ".into(),
            key_sep: ": ".into(),
            sort_keys: false,
        };
        assert_eq!(
            to_json(&v, &o).unwrap(),
            "{\"b\": 1, \"a\": [1.5, \"xé🎉\", null, true]}"
        );
        assert_eq!(
            v.repr().unwrap(),
            "{'b': 1, 'a': [1.5, 'xé🎉', None, True]}"
        );
    }

    #[test]
    fn equality_across_numbers() {
        assert!(py_eq(&Value::Int(1), &Value::Float(1.0)));
        assert!(py_eq(&Value::Bool(true), &Value::Int(1)));
        assert!(!py_eq(&Value::tuple(vec![]), &Value::from(Vec::new())));
    }
}
