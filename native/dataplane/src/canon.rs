// SPDX-License-Identifier: AGPL-3.0-only
//! Canonical JSON: the bytes membership signatures and digests cover. Sorted keys, no spaces, and
//! everything outside printable ASCII escaped as `\uXXXX` (surrogate pairs above the BMP), which is
//! what `json.dumps(obj, sort_keys=True, separators=(",", ":"))` wrote while these parts of the node
//! were Python: the bytes on the wire did not change when they moved here. Never change them.

use serde_json::Value;

/// The canonical bytes of `v`.
pub fn canon(v: &Value) -> Vec<u8> {
    let mut out = String::new();
    write(v, &mut out);
    out.into_bytes()
}

fn write(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write(&m[k], out);
            }
            out.push('}');
        }
    }
}

fn write_str(s: &str, out: &mut String) {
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
            ' '..='~' => out.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
        }
    }
    out.push('"');
}

/// Python's truth of a JSON value: false, null, 0, "", [] and {} are false.
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

/// A JSON integer (never a bool, never a float).
pub fn int(v: Option<&Value>) -> Option<i64> {
    v.and_then(Value::as_i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sorted_compact_ascii() {
        let v =
            json!({"b": [1, 2.5, null], "a": "é\u{1F600}\"\n\u{7f}", "c": {"z": true, "y": false}});
        assert_eq!(
            String::from_utf8(canon(&v)).unwrap(),
            r#"{"a":"\u00e9\ud83d\ude00\"\n\u007f","b":[1,2.5,null],"c":{"y":false,"z":true}}"#
        );
        assert!(truthy(Some(&json!(1))) && !truthy(Some(&json!(0.0))) && !truthy(Some(&json!(""))));
        assert_eq!(int(Some(&json!(true))), None);
    }
}
