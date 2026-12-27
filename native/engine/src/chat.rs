// SPDX-License-Identifier: AGPL-3.0-only
//! A chat on a model folder with nothing but Rust: the chat template renders the conversation, the
//! tokenizer encodes it, the node's token loop (gen.rs, here with one chat at a time) runs prompt
//! and decode steps and picks each token, and the text streams out as whole UTF-8 characters
//! until an end token, a stop or the token limit. This is what the phone apps run when they are
//! away from a desktop node.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brahma_kernels::matrix::Dtype;
use serde_json::Value;

use crate::chattemplate::{Apply, ChatTemplate};
use crate::disk::DiskExperts;
use crate::folder::Folder;
use crate::gen::{Event, GenOptions, Generator, Request};
use crate::jinja::{Clock, Map, Value as Jinja};
use crate::kv::KvType;
use crate::sample::Params;
use crate::tokenizer::{DecodeStream, Tokenizer};
use crate::{err, Remote, Result};

/// How a model folder is opened on a device.
#[derive(Debug, Clone)]
pub struct Options {
    /// precision of the dense layers and the experts
    pub dtype: Dtype,
    /// KV cache precision
    pub kv: KvType,
    /// bytes of experts kept in RAM; the rest are read from storage when the router picks them
    pub expert_budget: usize,
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dtype: Dtype::Q8_0,
            kv: KvType::F16,
            expert_budget: 1 << 30,
            threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        }
    }
}

/// What one reply generates with.
#[derive(Debug, Clone)]
pub struct Generate {
    pub params: Params,
    pub max_tokens: usize,
    pub seed: u64,
    /// the time the template's strftime_now prints (the device's local time)
    pub now: Clock,
}

/// Why a reply ended, and its counts.
#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    /// "stop" (an end token), "length" (max_tokens) or "cancel"
    pub reason: &'static str,
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub prompt_secs: f64,
    pub decode_secs: f64,
}

pub struct Chat {
    pub folder: Folder,
    tok: Tokenizer,
    template: ChatTemplate,
    eos: Vec<u32>,
    experts: Arc<DiskExperts>,
    gen: Generator,
    cancel: Arc<AtomicBool>,
}

impl Chat {
    /// Opens a model folder whose tokenizer/ has the tokenizer and a chat template.
    pub fn open(dir: &Path, o: &Options) -> Result<Chat> {
        let mut folder = Folder::open(dir)?;
        folder.mtp = false; // no guesses here (below), so its weights would only take memory
        let tdir = dir.join("tokenizer");
        let tok = Tokenizer::from_dir(&tdir)?;
        let template = ChatTemplate::from_dir(&tdir)?
            .ok_or_else(|| err(format!("{}: no chat template", tdir.display())))?;
        let eos = end_tokens(dir, &tok);
        if eos.is_empty() {
            return Err(err(format!("{}: no end token", dir.display())));
        }
        let model = Arc::new(folder.model(o.dtype)?);
        let experts = Arc::new(DiskExperts::new(
            &folder,
            o.dtype,
            o.expert_budget,
            o.threads,
        ));
        // one chat at a time, prompts whole, nothing kept between replies: the phone's reply is
        // the one the token loop gives a chat alone
        let gen = Generator::new(
            model,
            Some(experts.clone() as Arc<dyn Remote + Send + Sync>),
            GenOptions {
                threads: o.threads.max(1),
                kv: o.kv.for_head_dim(folder.cfg.head_dim),
                max_sessions: 1,
                prompt_chunk_ms: 0.0,
                prefix_cache_bytes: 0,
                speculate: 0,
                mtp: crate::draft::Mtp::Off,
            },
        );
        Ok(Chat {
            folder,
            tok,
            template,
            eos,
            experts,
            gen,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    /// A flag that stops the reply in progress at its next token (set from any thread).
    pub fn canceller(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// Expert files read from storage so far.
    pub fn expert_reads(&self) -> u64 {
        self.experts.reads()
    }

    /// The prompt's tokens for `messages` (a list of {"role", "content", ...} maps, as the
    /// template reads them), with the text that starts the assistant's turn.
    pub fn prompt(&self, messages: &Jinja, now: Clock) -> Result<Vec<u32>> {
        let opts = Apply {
            tools: None,
            documents: None,
            add_generation_prompt: true,
            continue_final_message: false,
            vars: Map::new(),
            now,
        };
        Ok(self
            .tok
            .encode(&self.template.apply(messages, &opts)?, false))
    }

    /// Generates the assistant's reply to `messages`, calling `on_text` with each piece of text
    /// as it is decided (never half a UTF-8 character). `on_text` returns false to stop.
    pub fn reply(
        &self,
        messages: &Jinja,
        g: &Generate,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<Done> {
        self.cancel.store(false, Ordering::SeqCst);
        let ids = self.prompt(messages, g.now)?;
        let rx = self.gen.submit(Request {
            prompt: ids,
            params: g.params,
            seed: g.seed,
            max_new: g.max_tokens,
            eos: self.eos.clone(),
            stop_ids: Vec::new(),
            cache_scope: None,
            cancel: self.cancel.clone(),
            tag: 0,
            constraint: None,
            probe: false,
            lens: 0,
            edit: None,
            images: Vec::new(),
        });
        let mut text = DecodeStream::new(false);
        let mut stopped = false;
        let f = loop {
            match rx.recv() {
                Ok(Event::Token { id, .. }) => {
                    if stopped || self.tok.is_special(id) {
                        continue;
                    }
                    let Some(piece) = text.step(&self.tok, id) else {
                        continue;
                    };
                    if !piece.is_empty() && !on_text(&piece) {
                        stopped = true;
                        self.cancel.store(true, Ordering::SeqCst);
                    }
                }
                Ok(Event::Prefill { .. }) => {}
                Ok(Event::Done(f)) => break f,
                Err(_) => return Err(err("the token loop stopped")),
            }
        };
        if f.reason == "error" {
            return Err(err(f.error.unwrap_or_else(|| "generation failed".into())));
        }
        let rest = text.finish(&self.tok);
        if !rest.is_empty() && !stopped {
            on_text(&rest);
        }
        Ok(Done {
            reason: match f.reason {
                _ if stopped => "cancel",
                "eos" => "stop",
                r => r,
            },
            prompt_tokens: f.prompt_tokens,
            new_tokens: f.new_tokens,
            prompt_secs: f.ttft_s,
            decode_secs: (f.elapsed_s - f.ttft_s).max(0.0),
        })
    }
}

/// End tokens: generation_config.json's eos_token_id (a number or a list), else the tokenizer's
/// eos_token from tokenizer_config.json.
fn end_tokens(dir: &Path, tok: &Tokenizer) -> Vec<u32> {
    let read = |p: &Path| -> Option<Value> {
        serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
    };
    let mut out = Vec::new();
    if let Some(v) =
        read(&dir.join("generation_config.json")).and_then(|g| g.get("eos_token_id").cloned())
    {
        match v {
            Value::Number(n) => out.extend(n.as_u64().map(|x| x as u32)),
            Value::Array(a) => out.extend(a.iter().filter_map(Value::as_u64).map(|x| x as u32)),
            _ => {}
        }
    }
    if let Some(t) = read(&dir.join("tokenizer").join("tokenizer_config.json"))
        .and_then(|c| c.get("eos_token").cloned())
    {
        let name = match &t {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("content").and_then(Value::as_str).map(str::to_string),
            _ => None,
        };
        if let Some(id) = name.and_then(|s| tok.token_id(&s)) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

/// Bytes in, whole UTF-8 characters out: a character split across tokens waits for its tail.
#[derive(Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.held) {
                Ok(s) => {
                    out.push_str(s);
                    self.held.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.held[..good]).unwrap_or_default());
                    match e.error_len() {
                        // an incomplete character at the end: keep it for the next token
                        None => {
                            self.held.drain(..good);
                            return out;
                        }
                        // bytes that can never be UTF-8: show the replacement character
                        Some(bad) => {
                            out.push('\u{fffd}');
                            self.held.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    /// What is left at the end (an unfinished character shows as the replacement character).
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.held).into_owned();
        self.held.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::Utf8Stream;

    #[test]
    fn characters_wait_for_their_tails() {
        let mut s = Utf8Stream::default();
        let e = "é🙂".as_bytes();
        assert_eq!(s.push(&e[..1]), "");
        assert_eq!(s.push(&e[1..3]), "é");
        assert_eq!(s.push(&e[3..5]), "");
        assert_eq!(s.push(&e[5..]), "🙂");
        assert_eq!(s.push(b"a\xffb"), "a\u{fffd}b");
        assert_eq!(s.push(&e[2..4]), "");
        assert_eq!(s.finish(), "\u{fffd}");
    }
}
