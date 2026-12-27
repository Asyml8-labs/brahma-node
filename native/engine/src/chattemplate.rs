// SPDX-License-Identifier: AGPL-3.0-only
//! A model's chat template, rendered as transformers' apply_chat_template(tokenize=False) does:
//! messages, tools and documents as given, the special tokens of tokenizer_config.json and extra variables as template variables, and
//! continue_final_message cutting the text after the final message's content.

use std::path::Path;

use crate::jinja::{Clock, Map, Template, Value};
use crate::{err, Result};

const TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";
const NAMED: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

pub struct ChatTemplate {
    source: String,
    template: Template,
    tokens: Map,
}

/// What apply_chat_template is called with besides the messages.
#[derive(Clone, Debug)]
pub struct Apply {
    pub tools: Option<Value>,
    pub documents: Option<Value>,
    pub add_generation_prompt: bool,
    pub continue_final_message: bool,
    /// Extra template variables (enable_thinking, ...); they win over the special tokens.
    pub vars: Map,
    /// The time strftime_now formats.
    pub now: Clock,
}

impl Default for Apply {
    fn default() -> Apply {
        Apply {
            tools: None,
            documents: None,
            add_generation_prompt: false,
            continue_final_message: false,
            vars: Map::new(),
            now: Clock::now_local(),
        }
    }
}

fn read_json(path: &Path) -> Result<Option<Value>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Value::parse_json(&text)
            .map(Some)
            .map_err(|e| err(format!("{}: {}", path.display(), e))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err(format!("{}: {}", path.display(), e))),
    }
}

/// The file as Python's text mode reads it (transformers opens chat_template.jinja that way):
/// "\r\n" and a lone "\r" become "\n", so a template saved with Windows line endings renders the same.
fn universal_newlines(s: String) -> String {
    if !s.contains('\r') {
        return s;
    }
    s.replace("\r\n", "\n").replace('\r', "\n")
}

impl ChatTemplate {
    /// chat_template.jinja, else tokenizer_config.json's "chat_template" (the one named
    /// "default" of a list); None when the model has none. The special-token variables
    /// (bos_token, eos_token, ...) come from tokenizer_config.json, a string or {"content"}.
    pub fn from_dir(dir: &Path) -> Result<Option<ChatTemplate>> {
        let cfg = read_json(&dir.join("tokenizer_config.json"))?;
        let cfg = cfg.as_ref().and_then(Value::as_map);
        let mut tokens = Map::new();
        if let Some(cfg) = cfg {
            for name in NAMED {
                match cfg.get(name) {
                    None | Some(Value::None) => {}
                    Some(Value::Map(t)) => {
                        tokens.insert(name, t.get("content").cloned().unwrap_or(Value::None))
                    }
                    Some(t) => tokens.insert(name, t.clone()),
                }
            }
        }
        let source = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(s) => Some(universal_newlines(s)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                match cfg.and_then(|c| c.get("chat_template")) {
                    Some(Value::Str(s)) => Some(s.to_string()),
                    Some(Value::List(list)) => list.iter().find_map(|t| {
                        let t = t.as_map()?;
                        if t.get("name").and_then(Value::as_str) == Some("default") {
                            t.get("template").and_then(Value::as_str).map(String::from)
                        } else {
                            None
                        }
                    }),
                    _ => None,
                }
            }
            Err(e) => {
                return Err(err(format!(
                    "{}: {}",
                    dir.join("chat_template.jinja").display(),
                    e
                )))
            }
        };
        match source {
            Some(s) if !s.is_empty() => ChatTemplate::new(&s, tokens).map(Some),
            _ => Ok(None),
        }
    }

    /// A template from its text, with the special-token variables to pass it.
    pub fn new(source: &str, tokens: Map) -> Result<ChatTemplate> {
        Ok(ChatTemplate {
            source: source.to_string(),
            template: Template::new(source)?,
            tokens,
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// The special-token variables (bos_token, eos_token, ...) the template gets.
    pub fn tokens(&self) -> &Map {
        &self.tokens
    }

    /// transformers' apply_chat_template(tokenize=False).
    pub fn apply(&self, messages: &Value, opts: &Apply) -> Result<String> {
        let mut chat = messages.clone();
        let mut fin = None;
        if opts.continue_final_message {
            let (c, f) = mark_final(messages)?;
            chat = c;
            fin = Some(f);
        }
        let mut ctx = Map::new();
        for (k, v) in self.tokens.iter() {
            ctx.insert(k.clone(), v.clone());
        }
        for (k, v) in opts.vars.iter() {
            if matches!(
                k.as_str(),
                "messages" | "tools" | "documents" | "add_generation_prompt"
            ) {
                return Err(err(format!(
                    "render() got multiple values for keyword argument '{}'",
                    k
                )));
            }
            ctx.insert(k.clone(), v.clone());
        }
        ctx.insert("messages", chat);
        ctx.insert("tools", opts.tools.clone().unwrap_or(Value::None));
        ctx.insert("documents", opts.documents.clone().unwrap_or(Value::None));
        ctx.insert("add_generation_prompt", opts.add_generation_prompt);
        let text = self.template.render(&ctx, opts.now)?;
        let Some(fin) = fin else {
            return Ok(text);
        };
        let tag = TAG.trim_end();
        let stripped = fin.trim_matches(crate::jinja::py_space);
        if !text.contains(stripped) || !text.contains(tag) {
            return Err(err("the chat template removed part of the final message"));
        }
        let at = text.rfind(tag).unwrap_or(0);
        Ok(if text[at..].starts_with(TAG) {
            text[..at].to_string()
        } else {
            text[..at]
                .trim_end_matches(crate::jinja::py_space)
                .to_string()
        })
    }
}

/// The messages with the tag after the final message's text, and that text.
fn mark_final(messages: &Value) -> Result<(Value, String)> {
    let list = messages
        .as_list()
        .ok_or_else(|| err("messages must be a list"))?;
    let last = list.last().ok_or_else(|| err("list index out of range"))?;
    let msg = last.as_map().ok_or_else(|| {
        err(format!(
            "'{}' object has no attribute 'get'",
            last.type_name()
        ))
    })?;
    let content = msg.get("content").cloned().unwrap_or(Value::None);
    let (new_content, fin) = match &content {
        Value::List(_) | Value::Tuple(_) => {
            let blocks = content.as_list().unwrap_or(&[]);
            let mut found = None;
            for (i, b) in blocks.iter().enumerate().rev() {
                let has = match b {
                    Value::Map(m) => m.contains_key("text"),
                    Value::Str(s) | Value::Markup(s) => s.contains("text"),
                    Value::List(l) | Value::Tuple(l) => l.iter().any(|x| x == &Value::from("text")),
                    Value::Undefined(_)
                    | Value::None
                    | Value::Bool(_)
                    | Value::Int(_)
                    | Value::Float(_)
                    | Value::Object(_) => {
                        return Err(err(format!(
                            "argument of type '{}' is not iterable",
                            b.type_name()
                        )))
                    }
                };
                if has {
                    found = Some(i);
                    break;
                }
            }
            let i = found.ok_or_else(|| err("the final message has no text to continue"))?;
            let Value::Map(block) = &blocks[i] else {
                return Err(err("string indices must be integers"));
            };
            let text = block.get("text").cloned().unwrap_or(Value::None);
            let Value::Str(text) = text else {
                return Err(err(format!(
                    "unsupported operand type(s) for +: '{}' and 'str'",
                    text.type_name()
                )));
            };
            let mut nb = (**block).clone();
            nb.insert("text", format!("{}{}", text, TAG));
            let mut items = blocks.to_vec();
            items[i] = Value::from(nb);
            let v = if matches!(content, Value::Tuple(_)) {
                Value::tuple(items)
            } else {
                Value::from(items)
            };
            (v, text.to_string())
        }
        Value::None => return Err(err("the final message has no content to continue")),
        Value::Str(s) => (Value::from(format!("{}{}", s, TAG)), s.to_string()),
        v => {
            return Err(err(format!(
                "unsupported operand type(s) for +: '{}' and 'str'",
                v.type_name()
            )))
        }
    };
    let mut m = msg.clone();
    m.insert("content", new_content);
    let mut items = list.to_vec();
    let n = items.len();
    items[n - 1] = Value::from(m);
    Ok((Value::from(items), fin))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "brahma-chattemplate-{}-{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn now() -> Clock {
        Clock {
            year: 2026,
            month: 3,
            day: 5,
            hour: 14,
            minute: 7,
            second: 9,
        }
    }

    #[test]
    fn jinja_file_wins_and_tokens_load() {
        let d = tmp_dir("file");
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{"chat_template": "config", "bos_token": {"content": "<s>", "lstrip": false}, "eos_token": "</s>", "pad_token": null}"#,
        )
        .unwrap();
        std::fs::write(
            d.join("chat_template.jinja"),
            "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}{{ pad_token is defined }}\n",
        )
        .unwrap();
        let t = ChatTemplate::from_dir(&d).unwrap().unwrap();
        let msgs = Value::parse_json(r#"[{"role": "user", "content": "hi"}]"#).unwrap();
        let out = t
            .apply(
                &msgs,
                &Apply {
                    now: now(),
                    ..Apply::default()
                },
            )
            .unwrap();
        assert_eq!(out, "<s>hi</s>False");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn jinja_file_is_read_in_text_mode() {
        let d = tmp_dir("crlf");
        std::fs::write(
            d.join("chat_template.jinja"),
            "{% for m in messages %}\r\n{{ m.content }}\r{% endfor %}\r\n",
        )
        .unwrap();
        let t = ChatTemplate::from_dir(&d).unwrap().unwrap();
        assert_eq!(
            t.source(),
            "{% for m in messages %}\n{{ m.content }}\n{% endfor %}\n"
        );
        let msgs = Value::parse_json(r#"[{"role": "user", "content": "hi"}]"#).unwrap();
        let out = t
            .apply(
                &msgs,
                &Apply {
                    now: now(),
                    ..Apply::default()
                },
            )
            .unwrap();
        assert_eq!(out, "hi\n");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn named_templates_use_default() {
        let d = tmp_dir("named");
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D{{ add_generation_prompt }}"}]}"#,
        )
        .unwrap();
        let t = ChatTemplate::from_dir(&d).unwrap().unwrap();
        assert_eq!(t.source(), "D{{ add_generation_prompt }}");
        let out = t.apply(
            &Value::from(Vec::new()),
            &Apply {
                add_generation_prompt: true,
                now: now(),
                ..Apply::default()
            },
        );
        assert_eq!(out.unwrap(), "DTrue");
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{"chat_template": [{"name": "rag", "template": "R"}]}"#,
        )
        .unwrap();
        assert!(ChatTemplate::from_dir(&d).unwrap().is_none());
        std::fs::remove_file(d.join("tokenizer_config.json")).unwrap();
        assert!(ChatTemplate::from_dir(&d).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn continue_final_message() {
        let t = ChatTemplate::new(
            "{% for m in messages %}<{{ m.role }}>{{ m.content if m.content is string else m.content[0].text }}</{{ m.role }}>\n{% endfor %}",
            Map::new(),
        )
        .unwrap();
        let msgs = Value::parse_json(
            r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "Once upon "}]"#,
        )
        .unwrap();
        let o = Apply {
            continue_final_message: true,
            now: now(),
            ..Apply::default()
        };
        assert_eq!(
            t.apply(&msgs, &o).unwrap(),
            "<user>a</user>\n<assistant>Once upon "
        );
        let parts = Value::parse_json(
            r#"[{"role": "assistant", "content": [{"type": "text", "text": "x y"}]}]"#,
        )
        .unwrap();
        assert_eq!(t.apply(&parts, &o).unwrap(), "<assistant>x y");
        let none = Value::parse_json(r#"[{"role": "assistant", "content": null}]"#).unwrap();
        assert_eq!(
            t.apply(&none, &o).unwrap_err().0,
            "the final message has no content to continue"
        );
        let dropped = ChatTemplate::new("{{ messages[0].role }}", Map::new()).unwrap();
        assert_eq!(
            dropped.apply(&msgs, &o).unwrap_err().0,
            "the chat template removed part of the final message"
        );
    }

    #[test]
    fn strftime_and_vars() {
        let t = ChatTemplate::new(
            "{{ strftime_now('%d %B %Y') }} {{ enable_thinking }} {{ tools|length }}",
            Map::new(),
        )
        .unwrap();
        let mut vars = Map::new();
        vars.insert("enable_thinking", false);
        let o = Apply {
            vars,
            tools: Some(Value::parse_json("[1, 2]").unwrap()),
            now: now(),
            ..Apply::default()
        };
        assert_eq!(
            t.apply(&Value::from(Vec::new()), &o).unwrap(),
            "05 March 2026 False 2"
        );
        let mut bad = Map::new();
        bad.insert("messages", 1);
        assert!(t
            .apply(&Value::from(Vec::new()), &Apply { vars: bad, ..o })
            .is_err());
    }
}
