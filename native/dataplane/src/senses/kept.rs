// SPDX-License-Identifier: AGPL-3.0-only
//! The senses' last few answers, kept in memory for a short time so that the chat can attach one by
//! its id. A page names the id and never sends the text, so nothing else can pass for what the
//! camera saw or the microphone heard.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::auth;

const KEPT: usize = 4;
const TTL: Duration = Duration::from_secs(300);

struct One {
    id: String,
    at: Instant,
    said: Value,
}

#[derive(Default)]
pub(super) struct Kept(Mutex<VecDeque<One>>);

impl Kept {
    fn all(&self) -> MutexGuard<'_, VecDeque<One>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keeps an answer and gives its id.
    pub(super) fn keep(&self, said: Value) -> String {
        self.keep_at(said, Instant::now())
    }

    fn keep_at(&self, said: Value, at: Instant) -> String {
        let id = auth::token_hex(8);
        let mut kept = self.all();
        kept.retain(|o| at.duration_since(o.at) <= TTL);
        if kept.len() == KEPT {
            kept.pop_front();
        }
        let one = One {
            id: id.clone(),
            at,
            said,
        };
        kept.push_back(one);
        id
    }

    pub(super) fn get(&self, id: &str) -> Option<Value> {
        let kept = self.all();
        let o = kept.iter().find(|o| o.id == id && o.at.elapsed() <= TTL)?;
        Some(o.said.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_last_few_fresh_answers_are_kept() {
        let kept = Kept::default();
        let ids: Vec<_> = (0..5).map(|n| kept.keep(n.into())).collect();
        assert_eq!(kept.get(&ids[0]), None);
        assert_eq!(kept.get(&ids[1]), Some(1.into()));
        assert_eq!(kept.get("made-up"), None);
        let Some(long_ago) = Instant::now().checked_sub(TTL + Duration::from_secs(1)) else {
            return; // this machine started just now
        };
        let kept = Kept::default();
        let old = kept.keep_at(1.into(), long_ago);
        assert_eq!(kept.get(&old), None);
        kept.keep(2.into());
        assert_eq!(kept.all().len(), 1);
    }
}
