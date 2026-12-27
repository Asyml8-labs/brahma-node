// SPDX-License-Identifier: AGPL-3.0-only
//! What a senses host plugin is. The camera is one (eyes.rs).

use std::sync::Arc;

use serde_json::{json, Value};

/// Why an op was refused or failed: a word for programs and a sentence for people.
#[derive(Clone, Debug, PartialEq)]
pub struct OpError {
    pub code: String,
    pub message: String,
}

impl OpError {
    pub fn new(code: &str, message: impl Into<String>) -> OpError {
        OpError {
            code: code.to_owned(),
            message: message.into(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"error": self.code, "message": self.message})
    }
}

/// A sense the host carries besides voice. Its events go to every subscriber with `"plugin": name`.
pub trait Plugin: Send + Sync {
    fn name(&self) -> &str;
    /// One request, on a thread of its own that it may block. "heartbeat" with {"want": bool}
    /// comes every few seconds while a chat page is open; `want` is false while the plugin's part
    /// of Brahma Perception is off in Settings, and the host refuses its other ops then.
    fn handle(&self, op: &str, args: Value) -> Result<Value, OpError>;
    fn stop(&self) {}
}

pub type Emit = Arc<dyn Fn(Value) + Send + Sync>;
