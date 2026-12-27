// SPDX-License-Identifier: AGPL-3.0-only
//! A reply written here and not by a model, sent as a `ChatService` so the page streams it, reads
//! it aloud and ends it like any other reply. It needs no model loaded.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde_json::json;
use tokio::sync::mpsc;

use crate::chat::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};

pub struct Fixed {
    text: String,
    node: u32,
}

impl Fixed {
    pub fn new(text: String, node: u32) -> Fixed {
        Fixed { text, node }
    }
}

impl ChatService for Fixed {
    fn start(&self, _req: ChatRequest) -> Result<ChatHandle, ChatError> {
        let (tx, events) = mpsc::unbounded_channel();
        for ev in [
            json!({"type": "token", "text": self.text, "step": 0, "ms": 0}),
            json!({"type": "result", "text": self.text, "new_tokens": 0, "stop": "eos", "node": self.node}),
        ] {
            let _ = tx.send(ev);
        }
        Ok(ChatHandle {
            events,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    fn models(&self) -> Vec<ModelInfo> {
        Vec::new()
    }

    fn load(&self, _model: Option<&str>) -> Load {
        Load::default()
    }

    fn node_id(&self) -> u32 {
        self.node
    }
}
