// SPDX-License-Identifier: AGPL-3.0-only
//! What the chat page asks the Python node for: the subsystems that stay there for now, each a
//! `front_` op over the bridge (chat/ops.rs `BridgeNode`; brahma/node.py `_front_op`), all JSON:
//!
//! * `front_capabilities` `{"refs": [..]}` -> `{ref: bool}`: capabilities.enabled for each
//!   ("perception.hearing" gates speak, ambient and voice_input; "perception.vision" the camera;
//!   "attachments.photos" and "attachments.recordings" the models that read attached files).
//! * `front_pick_model` `{"messages", "files": [{"name", "mime"}], "scope"}` -> `{"model",
//!   "reason"}`: for a chat that names no model on a node hosting several, the one the
//!   orchestrator picks from the prompt (orchestrator.py: vision for images, a code or maths model
//!   for code or maths, the same model for a later turn of the same chat).
//!
//! The rest are the camera and speech, which this process has from the senses host itself
//! (senses/look.rs and senses/speech.rs):
//!
//! * `front_eyes` `{"eyes": {look_id, include_frame} or {state}}` -> `{"items": [...], "frame":
//!   base64 or null, "caption": bool}`: the report of a camera look this dashboard made, as
//!   attachment items, and its JPEG: for the model itself where it reads pictures, and otherwise,
//!   with `caption`, described here like an attached picture.
//! * `front_sounds` `{"sounds": {sound_id} or {state}}` -> `{"items": [...]}`: what the microphone
//!   heard when the user asked Brahma to listen.
//! * `front_ambient` `{"max_chars"}` -> `{"transcript", "minutes"}`: the room's transcript (empty
//!   while the host is down).
//! * `front_tts` `{"text", "engine", "voice"?}` -> the senses host's tts result
//!   (`{wav_b64, sr, ms, audio_s, engine, voice}`).
//! * `front_mesh_tts` `{"text", "voice"?}` -> the same from a LAN member's speech:tts service
//!   vertex, for a node with no text-to-speech of its own (only a trusted member, never a
//!   federated peer: the reply's words leave the node whole, in every privacy mode).
//!
//! Attached files are read by brahma-media in this process's own parsers (`extract`).
//!
//! Errors come back as the node raised them ("TypeName: message"), which is what the page shows.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use brahma_media::extract::{self, Extractor, Switches};
use brahma_media::sniff::{sniff, IMAGES, RECORDINGS};
use futures::future::BoxFuture;
use serde_json::{json, Value};

use super::context::{self, File};
use super::speak::Tts;
use crate::chat::media::base64_data;

/// One `front_` op to the node, answered with its JSON.
pub trait NodeAsk: Send + Sync {
    fn ask(
        &self,
        op: &str,
        req: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>>;
}

const QUICK: Duration = Duration::from_secs(15);
/// One piece of speech (ChatSpeaker's 60 s, and the bridge's own time).
const TTS: Duration = Duration::from_secs(65);

fn list(v: &Value, k: &str) -> Result<Vec<Value>, String> {
    match v.get(k) {
        Some(Value::Array(a)) => Ok(a.clone()),
        _ => Err(format!("the node's answer has no {k} list")),
    }
}

/// (model, reason) the node's orchestrator picks for a chat that names no model.
pub async fn pick_model(
    node: &dyn NodeAsk,
    messages: &[Value],
    files: &[File],
    scope: &str,
) -> Result<(String, String), String> {
    let files: Vec<Value> = files
        .iter()
        .map(|f| json!({"name": f.name, "mime": f.mime}))
        .collect();
    let v = node
        .ask(
            "front_pick_model",
            json!({"messages": messages, "files": files, "scope": scope}),
            QUICK,
        )
        .await?;
    let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    match text("model") {
        m if m.is_empty() => Err("the node's answer names no model".into()),
        m => Ok((m, text("reason"))),
    }
}

/// Which of `refs` are on.
pub async fn enabled(node: &dyn NodeAsk, refs: &[&str]) -> Result<HashMap<String, bool>, String> {
    let v = node
        .ask("front_capabilities", json!({"refs": refs}), QUICK)
        .await?;
    Ok(refs
        .iter()
        .map(|r| {
            (
                r.to_string(),
                v.get(*r).and_then(Value::as_bool) == Some(true),
            )
        })
        .collect())
}

/// The camera look a request names, as attachment items, and its JPEG when the model reads
/// pictures itself (`reads`).
pub async fn eyes(
    node: &dyn NodeAsk,
    reader: Option<Arc<Extractor>>,
    eyes: &Value,
    reads: bool,
) -> Result<(Vec<Value>, Option<Vec<u8>>), String> {
    let v = node.ask("front_eyes", json!({"eyes": eyes}), QUICK).await?;
    let mut items = list(&v, "items")?;
    let (Some(frame), Some(look)) = (v["frame"].as_str(), items.first_mut()) else {
        return Ok((items, None));
    };
    let frame = base64_data(frame).map_err(|e| format!("the camera frame: {e}"))?;
    if reads {
        look["picture"] = true.into(); // the words around it say so (context.rs)
        return Ok((items, Some(frame)));
    }
    if let (Some(reader), true) = (reader, v["caption"] == true) {
        let frame = File {
            name: "camera.jpg".into(),
            data: frame,
            mime: Some("image/jpeg".into()),
        };
        // part of the look: a file of its own would be one "the user attached"
        for told in extract(node, reader, vec![frame]).await? {
            let text = told["text"].as_str().unwrap_or("").trim();
            if !text.is_empty() {
                let seen = look["text"].as_str().unwrap_or("");
                look["text"] = format!("{seen}\nThe whole view: {text}").into();
            }
        }
    }
    Ok((items, None))
}

/// What the microphone heard when the user asked Brahma to listen, as attachment items.
pub async fn sounds(
    node: &dyn NodeAsk,
    sounds: &Value,
    hearing: bool,
) -> Result<Vec<Value>, String> {
    let off = json!({"state": "off"});
    let req = json!({"sounds": if hearing { sounds } else { &off }});
    list(&node.ask("front_sounds", req, QUICK).await?, "items")
}

const PHOTOS: &str = "attachments.photos";
const RECORDS: &str = "attachments.recordings";

/// Attached files converted to text, one item each, off the async threads: a model may take
/// minutes over a recording. The node is asked for the owner's switches of the models these
/// files need.
pub async fn extract(
    node: &dyn NodeAsk,
    reader: Arc<Extractor>,
    files: Vec<File>,
) -> Result<Vec<Value>, String> {
    let kinds: Vec<&str> = files.iter().map(|f| sniff(&f.data)).collect();
    let any = |of: &[&str], more: &[&str]| kinds.iter().any(|k| of.contains(k) || more.contains(k));
    let mut refs = Vec::new();
    if any(&IMAGES, &["pdf", "mp4"]) {
        refs.push(PHOTOS);
    }
    if any(&RECORDINGS, &["mp4"]) {
        refs.push(RECORDS);
    }
    let caps = if refs.is_empty() {
        HashMap::new()
    } else {
        enabled(node, &refs).await?
    };
    let on = |r: &str| caps.get(r).copied().unwrap_or(false);
    let on = Switches {
        photos: on(PHOTOS),
        recordings: on(RECORDS),
    };
    let items = tokio::task::spawn_blocking(move || {
        let files: Vec<extract::File> = files
            .iter()
            .map(|f| extract::File {
                name: &f.name,
                data: &f.data,
                mime: f.mime.as_deref(),
            })
            .collect();
        reader.files(&files, on)
    })
    .await
    .map_err(|e| format!("reading the attached files failed: {e}"))??;
    items
        .iter()
        .map(|a| serde_json::to_value(a).map_err(|e| e.to_string()))
        .collect()
}

/// The room's transcript and the minutes it covers.
pub async fn ambient(node: &dyn NodeAsk) -> Result<(String, i64), String> {
    let v = node
        .ask(
            "front_ambient",
            json!({"max_chars": context::AMBIENT_CONTEXT_CHARS}),
            QUICK,
        )
        .await?;
    let tr = v
        .get("transcript")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok((tr, v.get("minutes").and_then(Value::as_i64).unwrap_or(15)))
}

/// Speech for the chat's reply: the senses host, else (it has no text-to-speech) a LAN
/// member's (senses/speech.rs mesh_tts), which is always one inside the trusted scope: even a mesh-mode
/// chat shows untrusted members middle-layer states only, never its text.
pub struct NodeTts {
    pub node: Arc<dyn NodeAsk>,
    pub voice: Value,
    pub engine: String,
}

impl Tts for NodeTts {
    fn say(&self, text: String) -> BoxFuture<'static, Result<Value, String>> {
        let node = self.node.clone();
        let voice = self.voice.clone();
        let mut args = json!({"text": text, "engine": self.engine});
        let mut remote = json!({"text": text});
        if super::pyjson::truthy(&voice) {
            args["voice"] = voice.clone();
            remote["voice"] = voice;
        }
        Box::pin(async move {
            match node.ask("front_tts", args, TTS).await {
                Err(e) if e.contains(brahma_senses::models::NO_VOICE) => {
                    node.ask("front_mesh_tts", remote, TTS).await
                }
                r => r,
            }
        })
    }
}
