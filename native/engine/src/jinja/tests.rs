// SPDX-License-Identifier: AGPL-3.0-only
//! Jinja2's built-in tests (`x is defined`, `x is string`, ...).

use super::eval::{compare, contains, CallArgs};
use super::parser::CmpOp;
use super::value::{Obj, Value};
use crate::{err, Result};

pub(crate) fn exists(name: &str) -> bool {
    matches!(
        name,
        "defined"
            | "undefined"
            | "none"
            | "boolean"
            | "false"
            | "true"
            | "integer"
            | "float"
            | "number"
            | "string"
            | "mapping"
            | "iterable"
            | "sequence"
            | "callable"
            | "sameas"
            | "escaped"
            | "in"
            | "odd"
            | "even"
            | "divisibleby"
            | "lower"
            | "upper"
            | "eq"
            | "equalto"
            | "=="
            | "ne"
            | "!="
            | "lt"
            | "lessthan"
            | "<"
            | "le"
            | "<="
            | "gt"
            | "greaterthan"
            | ">"
            | "ge"
            | ">="
            | "filter"
            | "test"
    )
}

fn one(name: &str, a: &CallArgs) -> Result<Value> {
    let b = a.bind(name, &["other"])?;
    b[0].clone()
        .ok_or_else(|| err(format!("{}() missing 1 required positional argument", name)))
}

pub(crate) fn apply(name: &str, v: &Value, a: &CallArgs) -> Result<bool> {
    if let Value::Markup(_) = v {
        if name == "escaped" {
            return Ok(true);
        }
        return apply(name, &v.clone().plain(), a);
    }
    let int_of = |v: &Value| -> Result<i64> {
        match v {
            Value::Undefined(_) => Err(v.undefined_error()),
            Value::Float(f) if f.fract() == 0.0 => Ok(*f as i64),
            v => v.as_int().ok_or_else(|| {
                err(format!(
                    "unsupported operand type(s) for %: '{}' and 'int'",
                    v.type_name()
                ))
            }),
        }
    };
    Ok(match name {
        "defined" => !v.is_undefined(),
        "undefined" => v.is_undefined(),
        "none" => matches!(v, Value::None),
        "boolean" => matches!(v, Value::Bool(_)),
        "false" => matches!(v, Value::Bool(false)),
        "true" => matches!(v, Value::Bool(true)),
        "integer" => matches!(v, Value::Int(_)),
        "float" => matches!(v, Value::Float(_)),
        "number" => v.is_number(),
        "string" => matches!(v, Value::Str(_)),
        "mapping" => matches!(v, Value::Map(_)),
        "iterable" => {
            matches!(
                v,
                Value::Str(_)
                    | Value::List(_)
                    | Value::Tuple(_)
                    | Value::Map(_)
                    | Value::Undefined(_)
            ) || matches!(v, Value::Object(o) if matches!(&*o.0, Obj::Iter(..)))
        }
        "sequence" => {
            matches!(
                v,
                Value::Str(_)
                    | Value::List(_)
                    | Value::Tuple(_)
                    | Value::Map(_)
                    | Value::Undefined(_)
            ) || matches!(v, Value::Object(o) if matches!(&*o.0, Obj::Loop(_)))
        }
        "callable" => {
            matches!(v, Value::Undefined(_))
                || matches!(v, Value::Object(o) if !matches!(&*o.0, Obj::Namespace(_) | Obj::Cycler(..) | Obj::Iter(..)))
        }
        "sameas" => {
            let o = one(name, a)?;
            match (v, &o) {
                (Value::None, Value::None) => true,
                (Value::Bool(x), Value::Bool(y)) => x == y,
                (Value::Undefined(_), _) | (_, Value::Undefined(_)) => false,
                (Value::Object(x), Value::Object(y)) => std::sync::Arc::ptr_eq(&x.0, &y.0),
                (Value::Int(x), Value::Int(y)) => x == y && (-5..=256).contains(x),
                (Value::Str(x), Value::Str(y)) | (Value::Markup(x), Value::Markup(y)) => {
                    std::sync::Arc::ptr_eq(x, y)
                }
                (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
                    std::sync::Arc::ptr_eq(x, y)
                }
                (Value::Map(x), Value::Map(y)) => std::sync::Arc::ptr_eq(x, y),
                _ => false,
            }
        }
        "escaped" => false,
        "in" => contains(&one(name, a)?, v)?,
        "odd" => int_of(v)?.rem_euclid(2) == 1,
        "even" => int_of(v)?.rem_euclid(2) == 0,
        "divisibleby" => {
            let n = int_of(&one(name, a)?)?;
            if n == 0 {
                return Err(err("integer division or modulo by zero"));
            }
            int_of(v)?.checked_rem(n).unwrap_or(0) == 0
        }
        "lower" => match v {
            Value::Str(s) => s.to_lowercase() == **s,
            v => v.to_str()?.to_lowercase() == v.to_str()?,
        },
        "upper" => match v {
            Value::Str(s) => s.to_uppercase() == **s,
            v => v.to_str()?.to_uppercase() == v.to_str()?,
        },
        "eq" | "equalto" | "==" => compare(CmpOp::Eq, v, &one(name, a)?)?,
        "ne" | "!=" => compare(CmpOp::Ne, v, &one(name, a)?)?,
        "lt" | "lessthan" | "<" => compare(CmpOp::Lt, v, &one(name, a)?)?,
        "le" | "<=" => compare(CmpOp::Le, v, &one(name, a)?)?,
        "gt" | "greaterthan" | ">" => compare(CmpOp::Gt, v, &one(name, a)?)?,
        "ge" | ">=" => compare(CmpOp::Ge, v, &one(name, a)?)?,
        "filter" => {
            let n = one(name, a)?;
            n.as_str().is_some_and(super::filters::exists)
        }
        "test" => {
            let n = one(name, a)?;
            n.as_str().is_some_and(exists)
        }
        _ => return Err(err(format!("No test named '{}'.", name))),
    })
}
