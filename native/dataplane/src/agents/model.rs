// SPDX-License-Identifier: AGPL-3.0-only
//! This node's own model with tools, over OpenAI's /v1/chat/completions on the dashboard's port
//! (dashfront.rs), with this launch's key. Nothing here talks to another machine.

use super::{Halt, Served, Stop};
use crate::asknode::{send, Incoming};
use http_body_util::{BodyExt as _, Limited};
use serde_json::{json, Value};
use std::future::Future;
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const REPLY_TOKENS: u64 = 4096;
/// Without a byte: a slow machine reading a long prompt.
const WAIT: Duration = Duration::from_secs(1800);
/// For a model to load: a large one from a slow disk takes minutes.
const LOADING: Duration = Duration::from_secs(600);
/// How often Stop is looked at.
const LOOK: Duration = Duration::from_millis(50);

const NOT_RUNNING: &str = "The model is not running. Start Mybrahma again if this stays.";
const CUT_OFF: &str = "The model stopped in the middle of its answer. Try again.";

pub struct Model {
    handle: tokio::runtime::Handle,
    stop: Stop,
    pub served: Served,
}

/// A task that ends with the one who waits for it: Stop hangs up on the model, which ends its work.
struct Task(tokio::task::JoinHandle<()>);

impl Drop for Task {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl Model {
    /// The model `name`, or the one loaded.
    pub fn find(
        handle: tokio::runtime::Handle,
        port: u16,
        key: &str,
        name: Option<&str>,
        stop: Stop,
    ) -> Result<Model, Halt> {
        let mut me = Model {
            handle,
            stop,
            served: Served {
                port,
                key: key.into(),
                ..Served::default()
            },
        };
        let end = Instant::now() + LOADING;
        let doc = loop {
            let doc = me.ask("GET", "/v1/models", Value::Null)?;
            // none yet: Mybrahma was just opened, and the question waits for the model
            if !doc["data"].as_array().is_some_and(Vec::is_empty) {
                break doc;
            }
            if Instant::now() >= end {
                return Halt::fail("No model is loaded yet. Try again in a moment.");
            }
            me.stop.check()?;
            std::thread::sleep(LOOK * 5);
        };
        let Some(all) = doc["data"].as_array() else {
            return Halt::fail("The model did not answer. Try again in a moment.");
        };
        let found = match name {
            Some(n) => all.iter().find(|m| m["id"] == n),
            None => all.first(),
        };
        let Some(m) = found else {
            let n = name.unwrap_or_default();
            return Halt::fail(format!("The model {n} is not loaded."));
        };
        me.served.name = m["id"].as_str().unwrap_or_default().into();
        let context = m["context_length"].as_u64().filter(|&c| c > 0);
        me.served.context = context.unwrap_or(8192);
        Ok(me)
    }

    /// The model reads pictures.
    pub fn sees(&self) -> Result<bool, Halt> {
        match self.ask("POST", "/api/show", json!({"model": self.served.name})) {
            Err(Halt::Stopped) => Err(Halt::Stopped),
            Err(Halt::Fail(_)) => Ok(false),
            Ok(doc) => {
                let can = doc["capabilities"].as_array();
                Ok(can.is_some_and(|c| c.iter().any(|x| x == "vision")))
            }
        }
    }

    /// `work` on the node's threads, given up on at Stop.
    fn wait<T: Send + 'static>(
        &self,
        work: impl Future<Output = T> + Send + 'static,
    ) -> Result<T, Halt> {
        let (tx, rx) = mpsc::channel();
        let _task = Task(self.handle.spawn(async move {
            let _ = tx.send(work.await);
        }));
        self.next(&rx)?.ok_or(Halt::Fail(NOT_RUNNING.into()))
    }

    /// The next thing sent, or None when there is no more.
    fn next<T>(&self, rx: &mpsc::Receiver<T>) -> Result<Option<T>, Halt> {
        loop {
            self.stop.check()?;
            match rx.recv_timeout(LOOK) {
                Ok(v) => return Ok(Some(v)),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }

    fn ask(&self, method: &'static str, path: &'static str, body: Value) -> Result<Value, Halt> {
        let (port, key) = (self.served.port, self.served.key.clone());
        let got = self.wait(async move {
            let r = open(port, &key, method, path, body).await?;
            let raw = Limited::new(r.into_body(), 4 << 20).collect();
            let raw = tokio::time::timeout(WAIT, raw).await.ok();
            let raw = raw.and_then(Result::ok).map(|b| b.to_bytes());
            Ok(raw.and_then(|b| serde_json::from_slice(&b).ok()))
        })?;
        got.map(Option::unwrap_or_default).map_err(Halt::Fail)
    }

    /// (text, tool calls as the API gives them) of one reply; `on_text` gets the text as it comes.
    pub fn reply(
        &self,
        messages: &[Value],
        tools: &[Value],
        on_text: &mut dyn FnMut(&str),
    ) -> Result<(String, Vec<Value>), Halt> {
        let mut body = json!({"model": self.served.name, "messages": messages, "stream": true,
                              "max_tokens": REPLY_TOKENS});
        if !tools.is_empty() {
            body["tools"] = tools.into();
        }
        let (port, key) = (self.served.port, self.served.key.clone());
        let (tx, rx) = mpsc::channel::<Result<bytes::Bytes, String>>();
        let _task = Task(self.handle.spawn(async move {
            let mut from = match open(port, &key, "POST", "/v1/chat/completions", body).await {
                Ok(r) => r.into_body(),
                Err(why) => return drop(tx.send(Err(why))),
            };
            while let Ok(Some(Ok(f))) = tokio::time::timeout(WAIT, from.frame()).await {
                if let Ok(data) = f.into_data() {
                    if tx.send(Ok(data)).is_err() {
                        return;
                    }
                }
            }
        }));
        let (mut text, mut calls, mut ended) = (String::new(), Vec::new(), false);
        let mut left: Vec<u8> = Vec::new();
        while let Some(got) = self.next(&rx)? {
            left.extend_from_slice(&got.map_err(Halt::Fail)?);
            while let Some(n) = left.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = left.drain(..=n).collect();
                let Some(data) = line.strip_prefix(b"data:").map(<[u8]>::trim_ascii) else {
                    continue;
                };
                if data == b"[DONE]" {
                    return Ok((text, calls));
                }
                let Ok(ev) = serde_json::from_slice::<Value>(data) else {
                    continue;
                };
                if let Some(e) = ev.get("error") {
                    return Halt::fail(could_not(e));
                }
                for ch in ev["choices"].as_array().into_iter().flatten() {
                    let d = &ch["delta"];
                    if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
                        text.push_str(t);
                        on_text(t);
                    }
                    calls.extend(d["tool_calls"].as_array().into_iter().flatten().cloned());
                    ended = ended || ch["finish_reason"].as_str().is_some_and(|r| !r.is_empty());
                }
            }
        }
        match ended {
            true => Ok((text, calls)),
            false => Halt::fail(CUT_OFF),
        }
    }
}

fn could_not(error: &Value) -> String {
    let why = error["message"].as_str().or(error.as_str());
    format!("The model could not answer: {}", why.unwrap_or("an error"))
}

/// A response that began well, or what to tell the owner.
async fn open(
    port: u16,
    key: &str,
    method: &str,
    path: &str,
    body: Value,
) -> Result<Incoming, String> {
    let body = match body {
        Value::Null => String::new(),
        v => v.to_string(),
    };
    let r = tokio::time::timeout(WAIT, send(port, method, path, key, body)).await;
    let r = r.map_err(|_| NOT_RUNNING)?.map_err(|_| NOT_RUNNING)?;
    let status = r.status();
    if status == 200 {
        return Ok(r);
    }
    let raw = Limited::new(r.into_body(), 1 << 20).collect().await.ok();
    let doc = raw.and_then(|b| serde_json::from_slice::<Value>(&b.to_bytes()).ok());
    Err(match doc.as_ref().and_then(|d| d.get("error")) {
        Some(e) => could_not(e),
        None => format!("The model could not answer: status {}", status.as_u16()),
    })
}
