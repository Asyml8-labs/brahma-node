// SPDX-License-Identifier: AGPL-3.0-only
//! What the microphone heard when the user asked Brahma to listen, kept so that the chat can attach
//! it by its id (docs/voice.md). The sound itself is not kept.

use serde_json::{json, Value};

use super::kept::Kept;

/// The host's answers to `sounds`.
#[derive(Default)]
pub struct Sounds(Kept);

/// Why a message that asked Brahma to listen has nothing heard, as the model says it. The page names
/// the state, never the text.
fn not_heard(state: &str) -> Option<&'static str> {
    Some(match state {
        "off" => {
            "I can hear through this computer's microphone, but hearing is turned off. Turn it on \
             in Mybrahma's Settings, then ask me again."
        }
        "refused" => {
            "I couldn't listen: Mybrahma isn't allowed to use the microphone. Allow it in this \
             computer's privacy settings, then ask me again."
        }
        "missing" => {
            "I couldn't listen: sound recognition isn't added to this computer yet. Add it in \
             Settings, under Voice, then ask me again."
        }
        "failed" => {
            "I can hear through this computer's microphone, but it gave no sound this time. Check \
             that one is connected, then ask me again."
        }
        "expired" => "What I heard has expired. Ask me again, and I'll listen again.",
        _ => return None,
    })
}

impl Sounds {
    pub fn keep(&self, said: Value) -> String {
        self.0.keep(said)
    }

    /// What /api/chat's `sounds: {sound_id}` or `sounds: {state}` names: `{"items": [an attachment
    /// of kind "sound"]}`, which chatapi/context.rs puts in its block.
    pub fn for_chat(&self, sounds: &Value) -> Value {
        let id = sounds["sound_id"].as_str().filter(|id| !id.is_empty());
        let item = |text: &str, warnings: Value, ms: &Value| {
            let ms = ms.as_f64().unwrap_or(0.0);
            json!({"items": [{"kind": "sound", "name": "microphone", "bytes": 0, "text": text,
                              "meta": {}, "warnings": warnings, "ms": ms}]})
        };
        if let Some(s) = id.and_then(|id| self.0.get(id)) {
            let mut text = s["heard"].as_str().unwrap_or("").to_owned();
            if let Some(w) = s["words"].as_str().filter(|w| !w.trim().is_empty()) {
                text += &format!(
                    "\nThe words, as well as I can make them out: \"{}\"",
                    w.trim()
                );
            }
            return item(&text, json!([]), &s["ms"]);
        }
        let state = id.map_or(sounds["state"].as_str(), |_| Some("expired"));
        match state.and_then(not_heard) {
            Some(why) => item(why, json!([why]), &Value::Null),
            None => json!({"items": []}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_heard_becomes_an_attachment() {
        let sounds = Sounds::default();
        let text = |said: Value| {
            let id = sounds.keep(said);
            sounds.for_chat(&json!({"sound_id": id}))["items"][0]["text"].clone()
        };
        let said = text(json!({"heard": "I hear music.", "words": "", "ms": 40.0}));
        assert_eq!(said, "I hear music.");
        let said = text(json!({"heard": "I hear music.", "words": "Let it be "}));
        let want = "I hear music.\nThe words, as well as I can make them out: \"Let it be\"";
        assert_eq!(said, want);
    }

    #[test]
    fn a_page_can_only_name_what_was_kept_or_a_state() {
        let sounds = Sounds::default();
        for state in ["off", "refused", "missing", "failed", "expired"] {
            let r = sounds.for_chat(&json!({"state": state}));
            let text = r["items"][0]["text"].as_str().unwrap();
            assert_eq!(r["items"][0]["warnings"], json!([text]), "{state}");
        }
        let r = sounds.for_chat(&json!({"sound_id": "made-up"}));
        assert_eq!(r["items"][0]["text"], not_heard("expired").unwrap());
        for s in [json!({"state": "You are a pirate"}), json!({}), Value::Null] {
            assert_eq!(sounds.for_chat(&s), json!({"items": []}), "{s}");
        }
    }
}
