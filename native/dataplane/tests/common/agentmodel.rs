// SPDX-License-Identifier: AGPL-3.0-only
//! A scripted model behind OpenAI's API, for the agents' tests: `calls` are the tool calls it
//! makes, one per turn.

use serde_json::{json, Value};
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Default)]
struct Seen {
    asked: Vec<Value>,
    keys: Vec<String>,
    held: bool,
}

struct Script {
    calls: Vec<(String, Value)>,
    context: u64,
    tools: bool,
    seen: Mutex<Seen>,
    let_go: Condvar,
}

pub struct Model {
    pub port: u16,
    script: Arc<Script>,
}

impl Model {
    pub fn new(calls: Vec<(String, Value)>, context: u64, tools: bool) -> Model {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let script = Arc::new(Script {
            calls,
            context,
            tools,
            seen: Mutex::default(),
            let_go: Condvar::new(),
        });
        let s = script.clone();
        std::thread::spawn(move || {
            for c in l.incoming().flatten() {
                let s = s.clone();
                std::thread::spawn(move || s.answer(c));
            }
        });
        Model { port, script }
    }

    /// The chats it was asked for.
    pub fn asked(&self) -> Vec<Value> {
        self.script.seen.lock().unwrap().asked.clone()
    }

    /// The node's keys that came with the requests.
    #[allow(dead_code)]
    pub fn keys(&self) -> Vec<String> {
        self.script.seen.lock().unwrap().keys.clone()
    }

    /// Keep the answers back, or let them go.
    #[allow(dead_code)]
    pub fn hold(&self, on: bool) {
        self.script.seen.lock().unwrap().held = on;
        self.script.let_go.notify_all();
    }
}

impl Script {
    fn answer(&self, c: TcpStream) -> Option<()> {
        let mut c = BufReader::new(c);
        let mut first = String::new();
        c.read_line(&mut first).ok()?;
        let (mut length, mut key) = (0, String::new());
        loop {
            let mut l = String::new();
            c.read_line(&mut l).ok()?;
            let Some((k, v)) = l.trim().split_once(':') else {
                break;
            };
            match k.to_lowercase().as_str() {
                "content-length" => length = v.trim().parse().ok()?,
                "x-brahma-local" => key = v.trim().into(),
                _ => {}
            }
        }
        let mut body = vec![0; length];
        c.read_exact(&mut body).ok()?;
        let body: Value = serde_json::from_slice(&body).unwrap_or_default();
        let mut seen = self.seen.lock().unwrap();
        if !seen.keys.contains(&key) {
            seen.keys.push(key);
        }
        let mut out = c.into_inner();
        let mut say = |kind: &str, text: String| {
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\n");
            let head = format!("{head}Content-Length: {}\r\n\r\n{text}", text.len());
            out.write_all(head.as_bytes()).ok()
        };
        let path = first.split(' ').nth(1)?;
        if path == "/v1/models" {
            let one = json!({"id": "test-model", "context_length": self.context});
            return say("application/json", json!({"data": [one]}).to_string());
        }
        if path == "/api/show" {
            let can = if self.tools { "tools" } else { "completion" };
            return say(
                "application/json",
                json!({"capabilities": [can]}).to_string(),
            );
        }
        assert_eq!(path, "/v1/chat/completions");
        seen.asked.push(body.clone());
        let wait = Duration::from_secs(30);
        drop(
            self.let_go
                .wait_timeout_while(seen, wait, |s| s.held)
                .unwrap(),
        );
        let messages = body["messages"].as_array().map_or(&[][..], |m| m);
        let n = messages.iter().filter(|m| m["role"] == "tool").count();
        let has_tools = body["tools"].as_array().is_some_and(|t| !t.is_empty());
        let (said, why) = match self.calls.get(n).filter(|_| has_tools) {
            Some((name, args)) => (
                json!({"role": "assistant", "tool_calls": [{
                    "index": 0, "id": format!("c{n}"), "type": "function",
                    "function": {"name": name, "arguments": args.to_string()}}]}),
                "tool_calls",
            ),
            None => {
                let text = if has_tools { "All done." } else { "A title" };
                (json!({"role": "assistant", "content": text}), "stop")
            }
        };
        let chunk = |object: &str, choice: Value| {
            json!({"id": "x", "object": object, "created": 1, "model": "test-model",
                   "choices": [choice],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        };
        if body["stream"] != true {
            let all = json!({"index": 0, "message": said, "finish_reason": why});
            return say(
                "application/json",
                chunk("chat.completion", all).to_string(),
            );
        }
        let parts = [(said, Value::Null), (json!({}), why.into())].map(|(delta, why)| {
            let c = json!({"index": 0, "delta": delta, "finish_reason": why});
            format!("data: {}\n\n", chunk("chat.completion.chunk", c))
        });
        say("text/event-stream", parts.concat() + "data: [DONE]\n\n")
    }
}
