// SPDX-License-Identifier: AGPL-3.0-only
//! Runs a parsed template: scopes as Jinja2 keeps them (a frame per loop iteration, macro call
//! and with block; macros read the template's top level when called and their enclosing locals
//! as they were when defined), loops with `loop`, macros with caller/varargs/kwargs, and the
//! sandbox's attribute rules.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::parser::{Args, CmpOp, Expr, ForLoop, MacroNode, Stmt, Target};
use super::value::{
    decode_key, encode_key, py_cmp, py_eq, Builtin, LoopInfo, Map, Obj, Value, MAX_DEPTH,
};
use super::{filters, methods, ops, strftime, tests, Clock};
use crate::{err, Result};

/// The most text one render may produce.
pub const MAX_OUTPUT: usize = 64 << 20;
/// The most loop iterations and calls one render may run.
const MAX_STEPS: u64 = 20_000_000;
/// The deepest nesting of macro calls and recursive loops.
const MAX_CALL_DEPTH: usize = 64;
/// Deepest nesting of statements and expressions being evaluated at once.
const MAX_EVAL_NEST: usize = 4096;
/// Most namespace() objects one render may create.
const MAX_NAMESPACES: usize = 100_000;

type Frame = HashMap<String, Value>;

pub(crate) struct MacroDef {
    pub name: String,
    node: Arc<MacroNode>,
    closure: Arc<Frame>,
}

impl std::fmt::Debug for MacroDef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<Macro '{}'>", self.name)
    }
}

/// Positional and keyword arguments of a call.
#[derive(Default, Debug)]
pub(crate) struct CallArgs {
    pub pos: Vec<Value>,
    pub kw: Vec<(String, Value)>,
}

impl CallArgs {
    /// Binds to Python parameters `names` of function `func`: each slot is the value given
    /// positionally or by keyword, None when left out. Unknown or doubled arguments are errors.
    pub fn bind(&self, func: &str, names: &[&str]) -> Result<Vec<Option<Value>>> {
        if self.pos.len() > names.len() {
            return Err(err(format!(
                "{}() takes at most {} argument(s) ({} given)",
                func,
                names.len(),
                self.pos.len()
            )));
        }
        let mut out: Vec<Option<Value>> = vec![None; names.len()];
        for (i, v) in self.pos.iter().enumerate() {
            out[i] = Some(v.clone());
        }
        for (k, v) in &self.kw {
            let Some(i) = names.iter().position(|n| n == k) else {
                return Err(err(format!(
                    "{}() got an unexpected keyword argument '{}'",
                    func, k
                )));
            };
            if out[i].is_some() {
                return Err(err(format!(
                    "{}() got multiple values for argument '{}'",
                    func, k
                )));
            }
            out[i] = Some(v.clone());
        }
        Ok(out)
    }
}

enum Flow {
    Normal,
    Break,
    Continue,
}

pub(crate) struct Ctx<'a> {
    vars: &'a Map,
    frames: Vec<Frame>,
    now: Clock,
    namespaces: Vec<Arc<Obj>>,
    steps: u64,
    depth: usize,
    nest: usize,
}

pub(crate) fn render(body: &[Stmt], vars: &Map, now: Clock) -> Result<String> {
    let mut ctx = Ctx {
        vars,
        frames: vec![Frame::new()],
        now,
        namespaces: Vec::new(),
        steps: 0,
        depth: 0,
        nest: 0,
    };
    let mut out = String::new();
    let r = ctx.exec(body, &mut out);
    // break reference cycles between namespaces
    for ns in &ctx.namespaces {
        if let Obj::Namespace(m) = &**ns {
            if let Ok(mut m) = m.lock() {
                m.clear();
            }
        }
    }
    r.map(|_| out)
}

fn write(out: &mut String, s: &str) -> Result<()> {
    if out.len() + s.len() > MAX_OUTPUT {
        return Err(err("the template's output is too large"));
    }
    out.push_str(s);
    Ok(())
}

impl Ctx<'_> {
    fn tick(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(err("the template ran too long"));
        }
        Ok(())
    }

    fn lookup(&self, name: &str) -> Value {
        for f in self.frames.iter().rev() {
            if let Some(v) = f.get(name) {
                return v.clone();
            }
        }
        if let Some(v) = self.vars.get(name) {
            return v.clone();
        }
        let b = match name {
            "range" => Builtin::Range,
            "dict" => Builtin::Dict,
            "namespace" => Builtin::Namespace,
            "raise_exception" => Builtin::RaiseException,
            "strftime_now" => Builtin::StrftimeNow,
            "joiner" => Builtin::Joiner,
            "cycler" => Builtin::Cycler,
            "lipsum" => Builtin::Lipsum,
            _ => return Value::undefined(format!("'{}' is undefined", name)),
        };
        Value::obj(Obj::Builtin(b))
    }

    fn set_local(&mut self, name: &str, v: Value) {
        if let Some(f) = self.frames.last_mut() {
            f.insert(name.to_string(), v);
        }
    }

    fn assign(&mut self, t: &Target, v: Value) -> Result<()> {
        match t {
            Target::Name(n) => {
                if v.depth() as usize > MAX_DEPTH {
                    return Err(err("value nested too deeply"));
                }
                self.set_local(n, v);
                Ok(())
            }
            Target::Tuple(ts) => {
                let items = v.iter_values()?;
                if items.len() != ts.len() {
                    return Err(err(if items.len() < ts.len() {
                        format!(
                            "not enough values to unpack (expected {}, got {})",
                            ts.len(),
                            items.len()
                        )
                    } else {
                        format!("too many values to unpack (expected {})", ts.len())
                    }));
                }
                for (t, v) in ts.iter().zip(items) {
                    self.assign(t, v)?;
                }
                Ok(())
            }
            Target::Attr(ns, attr) => {
                let target = self.lookup(ns);
                let Value::Object(o) = &target else {
                    return Err(err("cannot assign attribute on non-namespace object"));
                };
                let Obj::Namespace(m) = &*o.0 else {
                    return Err(err("cannot assign attribute on non-namespace object"));
                };
                if attr.starts_with('_') {
                    return Err(err("chat templates cannot store underscore attributes"));
                }
                if v.depth() as usize > MAX_DEPTH {
                    return Err(err("value nested too deeply"));
                }
                m.lock()
                    .map_err(|_| err("namespace poisoned"))?
                    .insert(attr.clone(), v);
                Ok(())
            }
        }
    }

    fn exec(&mut self, body: &[Stmt], out: &mut String) -> Result<Flow> {
        self.nest += 1;
        if self.nest > MAX_EVAL_NEST {
            return Err(err("maximum recursion depth exceeded"));
        }
        let r = self.exec_inner(body, out);
        self.nest -= 1;
        r
    }

    fn exec_inner(&mut self, body: &[Stmt], out: &mut String) -> Result<Flow> {
        for s in body {
            match s {
                Stmt::Text(t) => write(out, t)?,
                Stmt::Output(e) => {
                    let v = self.eval(e)?;
                    match &v {
                        Value::Str(s) => write(out, s)?,
                        v => write(out, &v.to_str()?)?,
                    }
                }
                Stmt::If(branches, else_body) => {
                    let mut taken = None;
                    for (c, b) in branches {
                        if self.eval(c)?.truthy() {
                            taken = Some(b);
                            break;
                        }
                    }
                    let flow = self.exec(taken.unwrap_or(else_body), out)?;
                    if !matches!(flow, Flow::Normal) {
                        return Ok(flow);
                    }
                }
                Stmt::For(f) => {
                    let it = self.eval(&f.iter)?;
                    self.run_for(f, it, 0, out)?;
                }
                Stmt::Set(t, e) => {
                    let v = self.eval(e)?;
                    self.assign(t, v)?;
                }
                Stmt::SetBlock(t, filters, b) => {
                    let mut s = String::new();
                    self.frames.push(Frame::new());
                    let r = self.exec(b, &mut s);
                    self.frames.pop();
                    r?;
                    let mut v = Value::from(s);
                    for (name, args) in filters {
                        let a = self.eval_args(args)?;
                        v = filters::apply(name, v, a)?;
                    }
                    self.assign(t, v)?;
                }
                Stmt::Macro(m) => {
                    let def = self.make_macro(m);
                    self.set_local(&m.name, def);
                }
                Stmt::CallBlock(m, call) => {
                    let caller = self.make_macro(m);
                    let Expr::Call(f, args) = call else {
                        return Err(err("expected call"));
                    };
                    let fv = self.eval(f)?;
                    let mut a = self.eval_args(args)?;
                    a.kw.push(("caller".into(), caller));
                    let v = self.call(&fv, a)?;
                    write(out, &v.to_str()?)?;
                }
                Stmt::FilterBlock(filters, b) => {
                    let mut s = String::new();
                    self.frames.push(Frame::new());
                    let r = self.exec(b, &mut s);
                    self.frames.pop();
                    r?;
                    let mut v = Value::from(s);
                    for (name, args) in filters {
                        let a = self.eval_args(args)?;
                        v = filters::apply(name, v, a)?;
                    }
                    write(out, &v.to_str()?)?;
                }
                Stmt::With(targets, b) => {
                    let mut vals = Vec::new();
                    for (t, e) in targets {
                        vals.push((t, self.eval(e)?));
                    }
                    self.frames.push(Frame::new());
                    let r = (|| {
                        for (t, v) in vals {
                            self.assign(t, v)?;
                        }
                        self.exec(b, out)
                    })();
                    self.frames.pop();
                    let flow = r?;
                    if !matches!(flow, Flow::Normal) {
                        return Ok(flow);
                    }
                }
                Stmt::Scope(b) => {
                    self.frames.push(Frame::new());
                    let r = self.exec(b, out);
                    self.frames.pop();
                    let flow = r?;
                    if !matches!(flow, Flow::Normal) {
                        return Ok(flow);
                    }
                }
                Stmt::Break => return Ok(Flow::Break),
                Stmt::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::Normal)
    }

    fn make_macro(&self, m: &Arc<MacroNode>) -> Value {
        let mut closure = Frame::new();
        for f in &self.frames[1..] {
            for (k, v) in f {
                closure.insert(k.clone(), v.clone());
            }
        }
        Value::obj(Obj::Macro(Arc::new(MacroDef {
            name: m.name.clone(),
            node: m.clone(),
            closure: Arc::new(closure),
        })))
    }

    fn run_for(
        &mut self,
        f: &Arc<ForLoop>,
        iterable: Value,
        depth0: usize,
        out: &mut String,
    ) -> Result<()> {
        let mut items = iterable.iter_values()?;
        if let Some(c) = &f.cond {
            let mut kept = Vec::new();
            for item in items {
                self.tick()?;
                self.frames.push(Frame::new());
                let r = self
                    .assign(&f.target, item.clone())
                    .and_then(|_| self.eval(c));
                self.frames.pop();
                if r?.truthy() {
                    kept.push(item);
                }
            }
            items = kept;
        }
        if items.is_empty() {
            self.frames.push(Frame::new());
            let r = self.exec(&f.else_body, out);
            self.frames.pop();
            r?;
            return Ok(());
        }
        let changed = Arc::new(Mutex::new(None));
        let n = items.len();
        for i in 0..n {
            self.tick()?;
            let info = LoopInfo {
                index0: i,
                length: n,
                prev: if i > 0 {
                    Some(items[i - 1].clone())
                } else {
                    None
                },
                next: items.get(i + 1).cloned(),
                depth0,
                recursive: if f.recursive { Some(f.clone()) } else { None },
                changed: changed.clone(),
            };
            self.frames.push(Frame::new());
            let r = self.assign(&f.target, items[i].clone()).and_then(|_| {
                self.set_local("loop", Value::obj(Obj::Loop(info)));
                self.exec(&f.body, out)
            });
            self.frames.pop();
            if let Flow::Break = r? {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn eval_args(&mut self, a: &Args) -> Result<CallArgs> {
        let mut c = CallArgs::default();
        for e in &a.pos {
            c.pos.push(self.eval(e)?);
        }
        for (k, e) in &a.kw {
            c.kw.push((k.clone(), self.eval(e)?));
        }
        if let Some(e) = &a.star {
            c.pos.extend(self.eval(e)?.iter_values()?);
        }
        if let Some(e) = &a.dstar {
            match self.eval(e)? {
                Value::Map(m) => {
                    for (k, v) in m.iter() {
                        match decode_key(k) {
                            Value::Str(k) => c.kw.push((k.to_string(), v.clone())),
                            _ => return Err(err("keywords must be strings")),
                        }
                    }
                }
                v => {
                    return Err(err(format!(
                        "argument after ** must be a mapping, not {}",
                        v.type_name()
                    )))
                }
            }
        }
        Ok(c)
    }

    /// Evaluates `e`, charging steps for large values it creates.
    pub(crate) fn eval(&mut self, e: &Expr) -> Result<Value> {
        self.nest += 1;
        if self.nest > MAX_EVAL_NEST {
            return Err(err("maximum recursion depth exceeded"));
        }
        let v = self.eval_inner(e);
        self.nest -= 1;
        let v = v?;
        if matches!(
            e,
            Expr::Bin(..) | Expr::Concat(_) | Expr::Call(..) | Expr::Filter(..)
        ) {
            let size = match &v {
                Value::Str(s) | Value::Markup(s) => s.len() / 64,
                Value::List(l) | Value::Tuple(l) => l.len() / 4,
                Value::Map(m) => m.len() / 4,
                _ => 0,
            };
            self.steps += size as u64;
            if self.steps > MAX_STEPS {
                return Err(err("the template ran too long"));
            }
        }
        Ok(v)
    }

    fn eval_inner(&mut self, e: &Expr) -> Result<Value> {
        Ok(match e {
            Expr::Const(v) => v.clone(),
            Expr::Name(n) => self.lookup(n),
            Expr::List(items) => {
                let mut v = Vec::with_capacity(items.len());
                for x in items {
                    v.push(self.eval(x)?);
                }
                Value::from(v)
            }
            Expr::Tuple(items) => {
                let mut v = Vec::with_capacity(items.len());
                for x in items {
                    v.push(self.eval(x)?);
                }
                Value::tuple(v)
            }
            Expr::Dict(items) => {
                let mut m = Map::new();
                for (k, x) in items {
                    let k = self.eval(k)?;
                    let v = self.eval(x)?;
                    m.insert(dict_key(&k)?, v);
                }
                Value::from(m)
            }
            Expr::Attr(x, name) => getattr(&self.eval(x)?.plain(), name)?,
            Expr::Item(x, k) => {
                let obj = self.eval(x)?.plain();
                let key = self.eval(k)?.plain();
                getitem(&obj, &key)?
            }
            Expr::Slice(x, parts) => {
                let obj = self.eval(x)?.plain();
                let mut p = [Value::None, Value::None, Value::None];
                for (i, part) in parts.iter().enumerate() {
                    if let Some(e) = part {
                        p[i] = self.eval(e)?;
                    }
                }
                slice(&obj, &p[0], &p[1], &p[2])?
            }
            Expr::Call(f, args) => {
                let fv = self.eval(f)?;
                let a = self.eval_args(args)?;
                self.call(&fv, a)?
            }
            Expr::Filter(x, name, args) => {
                let v = self.eval(x)?;
                let a = self.eval_args(args)?;
                filters::apply(name, v, a)?
            }
            Expr::Test(x, name, args) => {
                let v = self.eval(x)?;
                let a = self.eval_args(args)?;
                Value::Bool(tests::apply(name, &v, &a)?)
            }
            Expr::Not(x) => Value::Bool(!self.eval(x)?.truthy()),
            Expr::Neg(x) => ops::neg(&self.eval(x)?)?,
            Expr::Pos(x) => ops::pos(&self.eval(x)?)?,
            Expr::Bin(op, a, b) => {
                let a = self.eval(a)?;
                let b = self.eval(b)?;
                ops::binop(*op, &a, &b)?
            }
            Expr::Concat(items) => {
                let mut s = String::new();
                for x in items {
                    let v = self.eval(x)?;
                    s.push_str(&v.to_str()?);
                    if s.len() > MAX_OUTPUT {
                        return Err(err("string too large"));
                    }
                }
                Value::from(s)
            }
            Expr::And(a, b) => {
                let a = self.eval(a)?;
                if a.truthy() {
                    self.eval(b)?
                } else {
                    a
                }
            }
            Expr::Or(a, b) => {
                let a = self.eval(a)?;
                if a.truthy() {
                    a
                } else {
                    self.eval(b)?
                }
            }
            Expr::Compare(first, rest) => {
                let mut left = self.eval(first)?.plain();
                for (op, r) in rest {
                    let right = self.eval(r)?.plain();
                    if !compare(*op, &left, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Value::Bool(true)
            }
            Expr::Cond(c, a, b) => {
                if self.eval(c)?.truthy() {
                    self.eval(a)?
                } else if let Some(b) = b {
                    self.eval(b)?
                } else {
                    Value::undefined("the inline if-expression on line evaluated to false and no else section was defined.")
                }
            }
        })
    }

    pub(crate) fn call(&mut self, f: &Value, args: CallArgs) -> Result<Value> {
        self.tick()?;
        let o = match f {
            Value::Object(o) => o.clone(),
            Value::Undefined(_) => return Err(f.undefined_error()),
            v => return Err(err(format!("'{}' object is not callable", v.type_name()))),
        };
        match &*o.0 {
            Obj::Builtin(b) => self.call_builtin(*b, args),
            Obj::Method(recv, name) => {
                if let Value::Object(ro) = recv {
                    match &*ro.0 {
                        Obj::Loop(l) => return loop_method(l, name, args),
                        Obj::Cycler(items, pos) => {
                            let mut p = pos.lock().map_err(|_| err("cycler poisoned"))?;
                            return Ok(match &**name {
                                "next" => {
                                    let v = items.get(*p).cloned().unwrap_or(Value::None);
                                    *p = (*p + 1) % items.len().max(1);
                                    v
                                }
                                _ => {
                                    *p = 0;
                                    Value::None
                                }
                            });
                        }
                        _ => {}
                    }
                }
                methods::call(recv, name, args)
            }
            Obj::Macro(m) => self.call_macro(m, args),
            Obj::Loop(l) => {
                let Some(f) = &l.recursive else {
                    return Err(err("'LoopContext' object is not callable"));
                };
                if args.pos.len() != 1 || !args.kw.is_empty() {
                    return Err(err("loop() takes exactly one argument"));
                }
                self.depth += 1;
                if self.depth > MAX_CALL_DEPTH {
                    self.depth -= 1;
                    return Err(err("maximum recursion depth exceeded"));
                }
                let mut s = String::new();
                let r = self.run_for(f, args.pos[0].clone(), l.depth0 + 1, &mut s);
                self.depth -= 1;
                r?;
                Ok(Value::from(s))
            }
            Obj::Joiner(sep, used) => {
                let mut u = used.lock().map_err(|_| err("joiner poisoned"))?;
                if *u {
                    Ok(Value::from(sep.as_str()))
                } else {
                    *u = true;
                    Ok(Value::from(""))
                }
            }
            Obj::Namespace(_) | Obj::Cycler(..) | Obj::Iter(..) => {
                Err(err(format!("'{}' object is not callable", f.type_name())))
            }
        }
    }

    fn call_builtin(&mut self, b: Builtin, args: CallArgs) -> Result<Value> {
        match b {
            Builtin::Range => {
                if !args.kw.is_empty() {
                    return Err(err("range() takes no keyword arguments"));
                }
                let mut n = Vec::new();
                for v in &args.pos {
                    n.push(v.as_int().ok_or_else(|| {
                        err(format!(
                            "'{}' object cannot be interpreted as an integer",
                            v.type_name()
                        ))
                    })?);
                }
                let (start, stop, step) = match n.as_slice() {
                    [stop] => (0, *stop, 1),
                    [start, stop] => (*start, *stop, 1),
                    [start, stop, step] => (*start, *stop, *step),
                    _ => {
                        return Err(err(format!(
                            "range expected at most 3 arguments, got {}",
                            n.len()
                        )))
                    }
                };
                if step == 0 {
                    return Err(err("range() arg 3 must not be zero"));
                }
                let len = if step > 0 {
                    if stop > start {
                        ((stop as i128 - start as i128 - 1) / step as i128 + 1) as u128
                    } else {
                        0
                    }
                } else if start > stop {
                    ((start as i128 - stop as i128 - 1) / (-(step as i128)) + 1) as u128
                } else {
                    0
                };
                if len > 100_000 {
                    return Err(err(
                        "Range too big. The sandbox blocks ranges larger than MAX_RANGE (100000).",
                    ));
                }
                Ok(Value::from(
                    (0..len as i64)
                        .map(|i| Value::Int(start + i * step))
                        .collect::<Vec<_>>(),
                ))
            }
            Builtin::Dict => {
                if args.pos.len() > 1 {
                    return Err(err(format!(
                        "dict expected at most 1 argument, got {}",
                        args.pos.len()
                    )));
                }
                let mut m = Map::new();
                if let Some(src) = args.pos.first() {
                    fill_dict(&mut m, src)?;
                }
                for (k, v) in args.kw {
                    m.insert(k, v);
                }
                Ok(Value::from(m))
            }
            Builtin::DictFromKeys => {
                let a = args.bind("fromkeys", &["iterable", "value"])?;
                let keys = a[0]
                    .clone()
                    .ok_or_else(|| err("fromkeys expected at least 1 argument, got 0"))?;
                let v = a[1].clone().unwrap_or(Value::None);
                let mut m = Map::new();
                for k in keys.iter_values()? {
                    m.insert(dict_key(&k)?, v.clone());
                }
                Ok(Value::from(m))
            }
            Builtin::Namespace => {
                let mut m = Map::new();
                if args.pos.len() > 1 {
                    return Err(err(format!(
                        "dict expected at most 1 argument, got {}",
                        args.pos.len()
                    )));
                }
                if let Some(src) = args.pos.first() {
                    fill_dict(&mut m, src)?;
                }
                for (k, v) in args.kw {
                    m.insert(k, v);
                }
                if m.keys().any(|k| k.starts_with('_')) {
                    return Err(err("chat templates cannot store underscore attributes"));
                }
                if m.depth() as usize > MAX_DEPTH {
                    return Err(err("value nested too deeply"));
                }
                if self.namespaces.len() >= MAX_NAMESPACES {
                    return Err(err("too many namespace objects"));
                }
                let o = Arc::new(Obj::Namespace(Mutex::new(m)));
                self.namespaces.push(o.clone());
                Ok(Value::Object(super::value::Object(o)))
            }
            Builtin::RaiseException => {
                let a = args.bind("raise_exception", &["message"])?;
                let msg = a[0].clone().ok_or_else(|| {
                    err("raise_exception() missing 1 required positional argument: 'message'")
                })?;
                Err(err(msg.to_str()?))
            }
            Builtin::StrftimeNow => {
                let a = args.bind("strftime_now", &["fmt"])?;
                let fmt = a[0].clone().ok_or_else(|| {
                    err("strftime_now() missing 1 required positional argument: 'fmt'")
                })?;
                let fmt = fmt
                    .as_str()
                    .ok_or_else(|| err("strftime() argument 1 must be str"))?
                    .to_string();
                Ok(Value::from(strftime::format(&self.now, &fmt)?))
            }
            Builtin::Joiner => {
                let a = args.bind("joiner", &["sep"])?;
                let sep = match &a[0] {
                    Some(v) => v.to_str()?,
                    None => ", ".into(),
                };
                Ok(Value::obj(Obj::Joiner(sep, Mutex::new(false))))
            }
            Builtin::Cycler => {
                if !args.kw.is_empty() {
                    return Err(err("cycler() takes no keyword arguments"));
                }
                if args.pos.is_empty() {
                    return Err(err("at least one item has to be provided"));
                }
                Ok(Value::obj(Obj::Cycler(args.pos, Mutex::new(0))))
            }
            Builtin::Lipsum => Err(err("lipsum() is not available in chat templates")),
        }
    }

    fn call_macro(&mut self, m: &Arc<MacroDef>, args: CallArgs) -> Result<Value> {
        let node = &m.node;
        let n = node.params.len();
        let mut slots: Vec<Option<Value>> = args.pos.iter().take(n).cloned().map(Some).collect();
        let mut kwargs: Vec<(String, Value)> = args.kw;
        let mut found_caller = false;
        while slots.len() < n {
            let name = &node.params[slots.len()].0;
            let v = kwargs
                .iter()
                .position(|(k, _)| k == name)
                .map(|i| kwargs.remove(i).1);
            if name == "caller" {
                found_caller = true;
            }
            slots.push(v);
        }
        let mut locals = Frame::new();
        if node.uses_caller && !found_caller {
            let c = match kwargs.iter().position(|(k, _)| k == "caller") {
                Some(i) => kwargs.remove(i).1,
                None => Value::undefined("No caller defined"),
            };
            locals.insert("caller".into(), c);
        }
        if node.uses_kwargs {
            locals.insert(
                "kwargs".into(),
                Value::from(kwargs.into_iter().collect::<Map>()),
            );
        } else if let Some((k, _)) = kwargs.first() {
            if k == "caller" {
                return Err(err(format!(
                    "macro '{}' was invoked with two values for the special caller argument. This is most likely a bug.",
                    node.name
                )));
            }
            return Err(err(format!(
                "macro '{}' takes no keyword argument '{}'",
                node.name, k
            )));
        }
        if node.uses_varargs {
            locals.insert(
                "varargs".into(),
                Value::tuple(args.pos.iter().skip(n).cloned().collect()),
            );
        } else if args.pos.len() > n {
            return Err(err(format!(
                "macro '{}' takes not more than {} argument(s)",
                node.name, n
            )));
        }
        self.depth += 1;
        if self.depth > MAX_CALL_DEPTH {
            self.depth -= 1;
            return Err(err(
                "maximum recursion depth exceeded while calling a macro",
            ));
        }
        let saved = self.frames.split_off(1);
        self.frames.push((*m.closure).clone());
        self.frames.push(locals);
        let mut out = String::new();
        let r = (|| {
            for ((name, default), v) in node.params.iter().zip(slots) {
                let v = match v {
                    Some(v) => v,
                    None => match default {
                        Some(d) => self.eval(d)?,
                        None => Value::undefined(format!("parameter '{}' was not provided", name)),
                    },
                };
                self.set_local(name, v);
            }
            self.exec(&node.body, &mut out)
        })();
        self.frames.truncate(1);
        self.frames.extend(saved);
        self.depth -= 1;
        r?;
        Ok(Value::from(out))
    }
}

fn loop_method(l: &LoopInfo, name: &str, args: CallArgs) -> Result<Value> {
    match name {
        "cycle" => {
            if args.pos.is_empty() {
                return Err(err("no items for cycling given"));
            }
            Ok(args.pos[l.index0 % args.pos.len()].clone())
        }
        "changed" => {
            let mut c = l.changed.lock().map_err(|_| err("loop poisoned"))?;
            let now = args.pos;
            let same = c.as_ref().is_some_and(|prev: &Vec<Value>| {
                prev.len() == now.len() && prev.iter().zip(now.iter()).all(|(a, b)| py_eq(a, b))
            });
            if same {
                return Ok(Value::Bool(false));
            }
            *c = Some(now);
            Ok(Value::Bool(true))
        }
        _ => Err(err(format!(
            "'LoopContext' object has no attribute '{}'",
            name
        ))),
    }
}

fn fill_dict(m: &mut Map, src: &Value) -> Result<()> {
    match src {
        Value::Map(src) => {
            for (k, v) in src.iter() {
                m.insert(k.clone(), v.clone());
            }
        }
        v => {
            for (i, pair) in v.iter_values()?.into_iter().enumerate() {
                let kv = pair.iter_values().map_err(|_| {
                    err(format!(
                        "cannot convert dictionary update sequence element #{} to a sequence",
                        i
                    ))
                })?;
                if kv.len() != 2 {
                    return Err(err(format!(
                        "dictionary update sequence element #{} has length {}; 2 is required",
                        i,
                        kv.len()
                    )));
                }
                m.insert(dict_key(&kv[0])?, kv[1].clone());
            }
        }
    }
    Ok(())
}

pub(crate) fn dict_key(k: &Value) -> Result<String> {
    encode_key(k)
}

pub(crate) fn compare(op: CmpOp, a: &Value, b: &Value) -> Result<bool> {
    use std::cmp::Ordering::*;
    Ok(match op {
        CmpOp::Eq => py_eq(a, b),
        CmpOp::Ne => !py_eq(a, b),
        CmpOp::In => contains(b, a)?,
        CmpOp::NotIn => !contains(b, a)?,
        _ => {
            if a.is_undefined() {
                return Err(a.undefined_error());
            }
            if b.is_undefined() {
                return Err(b.undefined_error());
            }
            let o = py_cmp(a, b).map_err(|e| {
                let sym = match op {
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    _ => ">=",
                };
                if e.0.starts_with("'<'") {
                    err(format!(
                        "'{}' not supported between instances of '{}' and '{}'",
                        sym,
                        a.type_name(),
                        b.type_name()
                    ))
                } else {
                    e
                }
            })?;
            match op {
                CmpOp::Lt => o == Less,
                CmpOp::Le => o != Greater,
                CmpOp::Gt => o == Greater,
                _ => o != Less,
            }
        }
    })
}

/// `item in container`.
pub(crate) fn contains(container: &Value, item: &Value) -> Result<bool> {
    match container {
        Value::Str(s) => match item {
            Value::Str(i) => Ok(s.contains(&**i)),
            Value::Undefined(_) => Err(item.undefined_error()),
            v => Err(err(format!(
                "'in <string>' requires string as left operand, not {}",
                v.type_name()
            ))),
        },
        Value::List(l) | Value::Tuple(l) => Ok(l.iter().any(|x| py_eq(x, item))),
        Value::Map(m) => match item {
            Value::Undefined(_) => Ok(false),
            item => Ok(m.contains_key(&encode_key(item)?)),
        },
        Value::Undefined(_) => Ok(false),
        Value::Object(o) if matches!(&*o.0, Obj::Iter(..)) => {
            Ok(container.iter_values()?.iter().any(|x| py_eq(x, item)))
        }
        v => Err(err(format!(
            "argument of type '{}' is not iterable",
            v.type_name()
        ))),
    }
}

fn undefined_attr(obj: &Value, name: &str) -> Value {
    Value::undefined(
        format!("{:?} has no attribute {:?}", obj.object_type_repr(), name).replace('"', "'"),
    )
}

/// `obj.name` in the sandbox: methods first, then items.
pub(crate) fn getattr(obj: &Value, name: &str) -> Result<Value> {
    Ok(match obj {
        Value::Undefined(_) => return Err(obj.undefined_error()),
        Value::Map(m) => match methods::lookup(obj, name) {
            Some(v) => v,
            None => m
                .get(name)
                .cloned()
                .unwrap_or_else(|| undefined_attr(obj, name)),
        },
        // groupby's (grouper, list) named tuples
        Value::Tuple(t) if t.len() == 2 && (name == "grouper" || name == "list") => {
            t[if name == "grouper" { 0 } else { 1 }].clone()
        }
        Value::Int(_) | Value::Bool(_) | Value::Float(_)
            if matches!(name, "real" | "imag" | "numerator" | "denominator") =>
        {
            match (name, obj) {
                ("real", Value::Float(f)) => Value::Float(*f),
                ("imag", Value::Float(_)) => Value::Float(0.0),
                ("real" | "numerator", v) if v.as_int().is_some() => {
                    Value::Int(v.as_int().unwrap_or(0))
                }
                ("imag", _) => Value::Int(0),
                ("denominator", v) if v.as_int().is_some() => Value::Int(1),
                _ => undefined_attr(obj, name),
            }
        }
        Value::Str(_)
        | Value::Markup(_)
        | Value::List(_)
        | Value::Tuple(_)
        | Value::Int(_)
        | Value::Float(_)
        | Value::Bool(_) => methods::lookup(obj, name).unwrap_or_else(|| undefined_attr(obj, name)),
        Value::None => undefined_attr(obj, name),
        Value::Object(o) => match &*o.0 {
            Obj::Namespace(m) => {
                let m = m.lock().map_err(|_| err("namespace poisoned"))?;
                m.get(name)
                    .cloned()
                    .unwrap_or_else(|| undefined_attr(obj, name))
            }
            Obj::Loop(l) => loop_attr(obj, l, name),
            Obj::Builtin(Builtin::Dict) if name == "fromkeys" => {
                Value::obj(Obj::Builtin(Builtin::DictFromKeys))
            }
            Obj::Macro(m) => match name {
                "name" => Value::from(m.name.as_str()),
                "arguments" => Value::tuple(
                    m.node
                        .params
                        .iter()
                        .map(|p| Value::from(p.0.as_str()))
                        .collect(),
                ),
                "catch_kwargs" => Value::Bool(m.node.uses_kwargs),
                "catch_varargs" => Value::Bool(m.node.uses_varargs),
                "caller" => Value::Bool(m.node.uses_caller),
                _ => undefined_attr(obj, name),
            },
            Obj::Cycler(items, pos) => match name {
                "next" | "reset" => Value::obj(Obj::Method(obj.clone(), name.into())),
                "current" => {
                    let p = *pos.lock().map_err(|_| err("cycler poisoned"))?;
                    items.get(p).cloned().unwrap_or(Value::None)
                }
                "items" => Value::from(items.clone()),
                _ => undefined_attr(obj, name),
            },
            _ => undefined_attr(obj, name),
        },
    })
}

fn loop_attr(obj: &Value, l: &LoopInfo, name: &str) -> Value {
    match name {
        "index" => Value::from(l.index0 + 1),
        "index0" => Value::from(l.index0),
        "revindex" => Value::from(l.length - l.index0),
        "revindex0" => Value::from(l.length - l.index0 - 1),
        "first" => Value::Bool(l.index0 == 0),
        "last" => Value::Bool(l.index0 + 1 == l.length),
        "length" => Value::from(l.length),
        "depth" => Value::from(l.depth0 + 1),
        "depth0" => Value::from(l.depth0),
        "previtem" => l
            .prev
            .clone()
            .unwrap_or_else(|| Value::undefined("there is no previous item")),
        "nextitem" => l
            .next
            .clone()
            .unwrap_or_else(|| Value::undefined("there is no next item")),
        "cycle" | "changed" => Value::obj(Obj::Method(obj.clone(), name.into())),
        _ => undefined_attr(obj, name),
    }
}

/// `obj[key]`: items first, then attributes for string keys.
pub(crate) fn getitem(obj: &Value, key: &Value) -> Result<Value> {
    let no_element = || {
        if let Value::Str(k) = key {
            undefined_attr(obj, k)
        } else {
            let r = key.repr().unwrap_or_default();
            Value::undefined(format!("{} has no element {}", obj.object_type_repr(), r))
        }
    };
    Ok(match obj {
        Value::Undefined(_) => return Err(obj.undefined_error()),
        Value::Map(m) => match m.get(&encode_key(key).unwrap_or_default()) {
            Some(v) => v.clone(),
            None => match key {
                Value::Str(k) => methods::lookup(obj, k).unwrap_or_else(no_element),
                _ => no_element(),
            },
        },
        Value::List(l) | Value::Tuple(l) => match key.as_int() {
            Some(i) => {
                let n = l.len() as i64;
                let j = if i < 0 { i + n } else { i };
                if j >= 0 && j < n {
                    l[j as usize].clone()
                } else {
                    no_element()
                }
            }
            None => match key {
                Value::Str(k) => methods::lookup(obj, k).unwrap_or_else(no_element),
                _ => no_element(),
            },
        },
        Value::Str(s) => match key.as_int() {
            Some(i) => {
                let n = s.chars().count() as i64;
                let j = if i < 0 { i + n } else { i };
                if j >= 0 && j < n {
                    Value::from(
                        s.chars()
                            .nth(j as usize)
                            .map(String::from)
                            .unwrap_or_default(),
                    )
                } else {
                    no_element()
                }
            }
            None => match key {
                Value::Str(k) => methods::lookup(obj, k).unwrap_or_else(no_element),
                _ => no_element(),
            },
        },
        Value::Object(_) => match key {
            Value::Str(k) => getattr(obj, k)?,
            _ => no_element(),
        },
        _ => match key {
            Value::Str(k) => getattr(obj, k)?,
            _ => no_element(),
        },
    })
}

/// Python's slice.indices(): (start, stop, step) clamped to a sequence of `len`.
pub(crate) fn slice_indices(
    len: i64,
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
) -> Result<(i64, i64, i64)> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(err("slice step cannot be zero"));
    }
    let adj = |v: Option<i64>, default: i64, lo: i64, hi: i64| -> i64 {
        match v {
            None => default,
            Some(v) if v < 0 => (v + len).max(lo),
            Some(v) => v.min(hi),
        }
    };
    if step > 0 {
        Ok((adj(start, 0, 0, len), adj(stop, len, 0, len), step))
    } else {
        Ok((
            adj(start, len - 1, -1, len - 1),
            adj(stop, -1, -1, len - 1),
            step,
        ))
    }
}

fn slice_positions(
    len: usize,
    start: &Value,
    stop: &Value,
    step: &Value,
) -> Result<Option<Vec<usize>>> {
    let get = |v: &Value| -> std::result::Result<Option<i64>, ()> {
        match v {
            Value::None => Ok(None),
            v => v.as_int().map(Some).ok_or(()),
        }
    };
    let (Ok(a), Ok(b), Ok(c)) = (get(start), get(stop), get(step)) else {
        return Ok(None);
    };
    let (mut i, stop, step) = slice_indices(len as i64, a, b, c)?;
    let mut out = Vec::new();
    if step > 0 {
        while i < stop {
            out.push(i as usize);
            match i.checked_add(step) {
                Some(n) => i = n,
                None => break,
            }
        }
    } else {
        while i > stop {
            out.push(i as usize);
            match i.checked_add(step) {
                Some(n) => i = n,
                None => break,
            }
        }
    }
    Ok(Some(out))
}

pub(crate) fn slice(obj: &Value, start: &Value, stop: &Value, step: &Value) -> Result<Value> {
    let undefined = || Value::undefined(format!("{} has no element slice", obj.object_type_repr()));
    match obj {
        Value::Undefined(_) => Err(obj.undefined_error()),
        Value::List(l) | Value::Tuple(l) => {
            let Some(pos) = slice_positions(l.len(), start, stop, step)? else {
                return Ok(undefined());
            };
            let items: Vec<Value> = pos.into_iter().map(|i| l[i].clone()).collect();
            Ok(if matches!(obj, Value::Tuple(_)) {
                Value::tuple(items)
            } else {
                Value::from(items)
            })
        }
        Value::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let Some(pos) = slice_positions(chars.len(), start, stop, step)? else {
                return Ok(undefined());
            };
            Ok(Value::from(
                pos.into_iter().map(|i| chars[i]).collect::<String>(),
            ))
        }
        _ => Ok(undefined()),
    }
}

impl Map {
    pub(crate) fn depth(&self) -> u32 {
        self.values().map(|v| v.depth()).max().unwrap_or(0) + 1
    }
}
