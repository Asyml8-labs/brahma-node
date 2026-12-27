// SPDX-License-Identifier: AGPL-3.0-only
//! Effort: one chat setting in place of temperature and max tokens (brahma/effort.py).
//!
//! A level above or below the default adds a short instruction to the end of the latest user
//! message. No level limits the reply's length: it ends when the model ends it, or when the
//! context is full (chat/node.rs). Temperature is the same for every level: the model's own,
//! unless the request sets one.
//!
//! The instruction goes in the user's turn, not the system message: on Qwen1.5-MoE-A2.7B a system
//! instruction barely changed the reply, while the same words in the user turn did. Every request
//! prefills the whole conversation, so where it goes costs no cache.

use serde_json::{Map, Value};

use super::pyjson;

/// The sampling a request and the model's generation_config.json leave unset.
pub const TEMPERATURE: f64 = 0.7;
pub const TOP_P: f64 = 0.9;
/// 0 = no top-k cut
pub const TOP_K: i64 = 0;
/// 1 = off
pub const REPETITION_PENALTY: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    pub id: &'static str,
    pub label: &'static str,
    /// shown in the chat's menu
    pub note: &'static str,
    /// added to the latest user message; None adds nothing
    pub hint: Option<&'static str>,
}

pub const LEVELS: [Level; 4] = [
    Level {
        id: "low",
        label: "Low",
        note: "Short, quick answers",
        hint: Some("Answer briefly and directly, in a few sentences."),
    },
    Level {
        id: "medium",
        label: "Medium",
        note: "Balanced (default)",
        hint: None,
    },
    Level {
        id: "high",
        label: "High",
        note: "Longer, more careful answers",
        hint: Some(
            "Think the question through carefully, then give a complete, well-organized answer.",
        ),
    },
    Level {
        id: "max",
        label: "Max",
        note: "Step by step, the longest answers",
        hint: Some(
            "Work through the question step by step before answering. Check your reasoning, \
             then give a thorough final answer.",
        ),
    },
];

pub const DEFAULT: &str = "medium";

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub level: &'static str,
    /// the request's own limit on the reply; None: none
    pub max_new: Option<usize>,
    /// None: the model's own
    pub temperature: Option<f64>,
    pub hint: Option<&'static str>,
}

/// Python's int() of a request value: whole numbers, floats cut toward zero, booleans, and
/// decimal text.
pub fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|x| x.is_finite())
                .map(|x| x.trunc() as i64)
        }),
        Value::String(s) => s.trim().replace('_', "").parse().ok(),
        _ => None,
    }
}

/// Python's float() of a request value: numbers, booleans and numeric text (nan, inf included).
pub fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(*b as i64 as f64),
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let t = s.trim().to_ascii_lowercase();
            match t.as_str() {
                "nan" | "+nan" | "-nan" => Some(f64::NAN),
                "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
                "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
                _ => t.parse().ok(),
            }
        }
        _ => None,
    }
}

/// The generation settings for a chat request body. Err on an unknown level or a max_new /
/// temperature that is not a number.
pub fn resolve(body: &Map<String, Value>) -> Result<Settings, String> {
    let name = match body.get("effort") {
        None | Some(Value::Null) => Value::String(DEFAULT.into()),
        Some(Value::String(s)) if s.is_empty() => Value::String(DEFAULT.into()),
        Some(v) => v.clone(),
    };
    let ids: Vec<&str> = LEVELS.iter().map(|l| l.id).collect();
    let lv = name
        .as_str()
        .and_then(|n| LEVELS.iter().find(|l| l.id == n.to_lowercase()))
        .ok_or_else(|| {
            format!(
                "unknown effort {}: use one of {}",
                pyjson::repr(&name),
                ids.join(", ")
            )
        })?;
    let numbers = || "max_new and temperature must be numbers".to_string();
    let max_new = match body.get("max_new") {
        None | Some(Value::Null) => None,
        Some(v) => Some(py_int(v).ok_or_else(numbers)?),
    };
    let temperature = match body.get("temperature") {
        None | Some(Value::Null) => None,
        Some(v) => Some(py_float(v).ok_or_else(numbers)?),
    };
    if max_new.is_some_and(|n| n < 1) {
        return Err("max_new must be at least 1".into());
    }
    if temperature.is_some_and(|t| !t.is_finite()) {
        return Err("temperature must be a finite number".into());
    }
    Ok(Settings {
        level: lv.id,
        max_new: max_new.map(|n| n as usize),
        temperature,
        hint: lv.hint,
    })
}

/// The messages with the level's instruction at the end of the latest user message (the one a
/// resumed reply answers, too). Without a text user message it goes in the system message.
pub fn apply(messages: &[Value], hint: Option<&str>) -> Vec<Value> {
    let mut msgs = messages.to_vec();
    let Some(hint) = hint.filter(|h| !h.is_empty()) else {
        return msgs;
    };
    let joined = |text: &str| {
        let t = text.trim_end();
        if t.is_empty() {
            hint.to_string()
        } else {
            format!("{t}\n\n{hint}")
        }
    };
    let last_user = msgs
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    if let Some(i) = last_user {
        if let Some(text) = msgs[i].get("content").and_then(Value::as_str) {
            let t = joined(text);
            msgs[i]["content"] = Value::String(t);
            return msgs;
        }
    }
    if let Some(first) = msgs.first() {
        if first.get("role").and_then(Value::as_str) == Some("system") {
            if let Some(text) = first.get("content").and_then(Value::as_str) {
                let t = joined(text);
                msgs[0]["content"] = Value::String(t);
                return msgs;
            }
        }
    }
    let mut out = vec![serde_json::json!({"role": "system", "content": hint})];
    out.extend(msgs);
    out
}

/// The levels for the chat page, in order.
pub fn menu() -> Vec<Value> {
    LEVELS
        .iter()
        .map(|l| serde_json::json!({"id": l.id, "label": l.label, "note": l.note}))
        .collect()
}
