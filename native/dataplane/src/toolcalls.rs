// SPDX-License-Identifier: AGPL-3.0-only
//! The tool calls the bot and Brahma Code run from a model's reply (chatapi/tools.rs `parse`, and
//! MiniCPM5's `<function name="NAME"><param name="KEY">value or <![CDATA[value]]></param></function>`),
//! checked against the tools before anything runs. A malformed call goes back to the model as an
//! error to correct.

use crate::chatapi::{pyjson, tools};
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";

static ATTR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<function name="([^">]+)">(.*?)(?:</function>|$)"#).expect("a regex")
});
static ATTR_PARAM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<param name="([^">]+)">(?:<!\[CDATA\[(.*?)\]\]>|([^<]*))</param>"#)
        .expect("a regex")
});

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub args: Map<String, Value>,
}

/// A call as written, or why it can't be read.
pub type Written = Result<Call, String>;

/// The reply's text outside its tool calls, and the calls. Values written as XML are text here;
/// `check` gives them their types.
pub fn parse(reply: &str) -> (String, Vec<Written>) {
    let (text, found) = tools::parse(reply);
    let mut calls: Vec<Written> = found.into_iter().map(written).collect();
    for f in ATTR.captures_iter(&text) {
        let args = ATTR_PARAM.captures_iter(&f[2]).map(|p| {
            let value = p.get(2).or(p.get(3)).map_or("", |v| v.as_str());
            (p[1].to_string(), value.into())
        });
        calls.push(Ok(Call {
            name: f[1].to_string(),
            args: args.collect(),
        }));
    }
    (ATTR.replace_all(&text, "").trim().to_string(), calls)
}

fn written(mut call: Value) -> Written {
    match (call["name"].take(), call["arguments"].take()) {
        (Value::String(name), Value::Object(args)) => Ok(Call { name, args }),
        _ => Err(call["error"].as_str().unwrap_or("no call").to_string()),
    }
}

/// A reply that was stopped at the end of its first call, with that call closed: the history
/// then shows the model what it meant.
pub fn closed(reply: String) -> String {
    let end = reply.trim_end();
    if reply.contains(OPEN) && !end.ends_with(CLOSE) {
        return format!("{end}\n{CLOSE}");
    }
    reply
}

/// Give `call` the types its tool's schema asks for, or say why it can't run. `tools` are MCP
/// tools as JSON (connectors/client.rs).
pub fn check(call: &mut Call, tools: &[Value]) -> Result<(), String> {
    let Some(tool) = tools.iter().find(|t| t["name"] == *call.name) else {
        let mut names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        names.sort_unstable();
        return Err(format!(
            "no tool named {}; the tools are: {}",
            pyjson::repr_str(&call.name),
            names.join(", ")
        ));
    };
    let schema = &tool["input_schema"];
    for (k, v) in &mut call.args {
        let Some(kind) = schema["properties"][k.as_str()]["type"].as_str() else {
            continue;
        };
        if let (Value::String(s), true) = (&*v, kind != "string") {
            *v = serde_json::from_str(s).map_err(|_| {
                let shown = pyjson::repr_str(pyjson::cut(s, 50));
                format!("{}: {k} should be {kind}, got {shown}", call.name)
            })?;
        }
    }
    let required = schema["required"].as_array().into_iter().flatten();
    let missing: Vec<&str> = required
        .filter_map(Value::as_str)
        .filter(|k| !call.args.contains_key(*k))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!("{} needs {}", call.name, missing.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn offered() -> Vec<Value> {
        vec![
            json!({"name": "go", "input_schema": {"required": ["url"]}}),
            json!({"name": "wait", "input_schema": {"properties": {
                "time": {"type": "number"}, "text": {"type": "string"}}}}),
        ]
    }

    fn first(reply: &str) -> Written {
        parse(reply).1.remove(0)
    }

    fn call(name: &str, args: Value) -> Written {
        Ok(Call {
            name: name.into(),
            args: args.as_object().unwrap().clone(),
        })
    }

    #[test]
    fn every_format_is_read_and_thinking_is_not() {
        let hermes = r#"<tool_call>{"name": "go", "arguments": {"url": "u"}}</tool_call>"#;
        assert_eq!(
            parse(&format!("<think>{hermes}</think>done")),
            ("done".into(), vec![])
        );
        assert_eq!(parse(&format!("<think>{hermes}")), (String::new(), vec![]));
        let (text, calls) = parse(&format!("Opening it. {hermes}{hermes}"));
        assert_eq!((text.as_str(), calls.len()), ("Opening it.", 2));
        assert_eq!(calls[0], call("go", json!({"url": "u"})));
        for same in [
            r#"<tool_call>{"name": "go", "parameters": {"url": "u"}}"#,
            r#"<tool_call>{"name": "go", "arguments": "{\"url\": \"u\"}"}</tool_call>"#,
            "<tool_call>\n<function=go>\n<parameter=url>\nu\n</parameter>\n</function>\n</tool_call>",
            r#"<function name="go"><param name="url">u</param></function>"#,
            r#"<function name="go"><param name="url"><![CDATA[u]]></param></function>"#,
        ] {
            assert_eq!(first(same), call("go", json!({"url": "u"})), "{same}");
        }
        let code =
            r#"<function name="go"><param name="url"><![CDATA[a </b> < c]]></param></function>"#;
        assert_eq!(first(code), call("go", json!({"url": "a </b> < c"})));
        // MiniCPM5's: two in a row, lines in a CDATA block, and an empty value
        let (text, calls) = parse(
            "Ok.\n<function name=\"go\"><param name=\"url\">u</param></function>\n<function \
             name=\"f\"><param name=\"a\"><![CDATA[<b>\n&]]></param><param name=\"b\"></param></function>",
        );
        let f = call("f", json!({"a": "<b>\n&", "b": ""}));
        assert_eq!(text, "Ok.");
        assert_eq!(calls, [call("go", json!({"url": "u"})), f]);
        for bad in [
            "{oops",
            "[1]",
            r#"{"name": 3}"#,
            r#"{"name": "a", "arguments": [1]}"#,
        ] {
            let e = first(&format!("<tool_call>{bad}</tool_call>")).unwrap_err();
            assert!(
                e.starts_with("unreadable tool call (") && e.ends_with(bad),
                "{e}"
            );
        }
    }

    #[test]
    fn a_call_is_checked_and_typed_by_the_schema() {
        let check = |w: Written| {
            let mut c = w.unwrap();
            check(&mut c, &offered()).map(|()| Value::Object(c.args))
        };
        assert_eq!(check(call("go", json!({}))).unwrap_err(), "go needs url");
        assert_eq!(
            check(call("rm", json!({}))).unwrap_err(),
            "no tool named 'rm'; the tools are: go, wait"
        );
        let xml = |t: &str| {
            first(&format!(
                "<tool_call><function=wait><parameter=time>{t}</parameter>\
                 <parameter=text>42</parameter></function></tool_call>"
            ))
        };
        assert_eq!(check(xml("2")), Ok(json!({"time": 2, "text": "42"})));
        assert_eq!(
            check(xml("soon")).unwrap_err(),
            "wait: time should be number, got 'soon'"
        );
    }

    #[test]
    fn a_reply_cut_at_the_stop_string_is_closed() {
        assert_eq!(
            closed("<tool_call>{}\n".into()),
            "<tool_call>{}\n</tool_call>"
        );
        let mini = r#"<function name="f"></function>"#;
        for whole in ["done", "<tool_call>{}</tool_call> ", mini] {
            assert_eq!(closed(whole.into()), whole);
        }
    }
}
