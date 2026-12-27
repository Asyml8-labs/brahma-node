// SPDX-License-Identifier: AGPL-3.0-only
//! A conversation that would outgrow the model's context window: the runner shortens it before the
//! node would. The node leaves out the oldest messages, whatever they are (chat/window.rs); here
//! that could be the request itself. This keeps the rules, the request being worked on with a list
//! of the earlier ones and of the files changed, and the latest steps.

use super::cli::REPLY_TOKENS;
use crate::chat::window::prompt_room;
use crate::chatapi::context::break_role_marks;
use crate::chatapi::pyjson::{chars, cut};
use serde_json::Value;
use std::collections::BTreeSet;

/// What the owner is told.
pub(super) const SAID: &str =
    "This conversation was filling the model's context, so its older part was left out. The model \
     keeps your request, a list of the earlier ones and of the files it changed, and the latest steps.";

/// Around the list at the start of a request.
const OPEN: &str = "[The older part of this conversation was left out to make room.";
const CLOSE: &str = "\n(End of the list.)]\n\n";
/// How many earlier requests are listed, and how much of each.
const REQUESTS: usize = 12;
const REQUEST_CHARS: usize = 240;
const FILES: usize = 40;

/// How large the prompts of one conversation come out.
#[derive(Default)]
pub(super) struct Room {
    /// a prompt's characters, its tokens, and the context window
    seen: Option<(usize, u64, u64)>,
}

fn text(m: &Value) -> &str {
    m["content"].as_str().unwrap_or("")
}

fn size(messages: &[Value]) -> usize {
    messages.iter().map(|m| chars(text(m))).sum()
}

impl Room {
    /// What the node counted for the prompt `messages`.
    pub fn saw(&mut self, messages: &[Value], done: &Value) {
        let n = |k: &str| done[k].as_u64().filter(|n| *n > 0);
        if let (Some(tokens), Some(context)) = (n("prompt_tokens"), n("context")) {
            self.seen = Some((size(messages).max(1), tokens, context));
        }
    }

    /// The characters a prompt may have, with a tenth to spare: the count is an estimate.
    fn limit(&self) -> Option<usize> {
        let (chars, tokens, context) = self.seen?;
        let room = prompt_room(context as usize, Some(REPLY_TOKENS as usize)) * 9 / 10;
        Some((room as f64 * chars as f64 / tokens as f64) as usize)
    }

    /// Shorten `messages` to half the room when they no longer fit in it: whether it did. They are
    /// the rules, then the owner and the model in turn; `goal` is the request being worked on,
    /// `earlier` the ones before it, `files` what was changed.
    pub fn make(
        &self,
        messages: &mut Vec<Value>,
        goal: &mut usize,
        earlier: &[String],
        files: &BTreeSet<String>,
    ) -> bool {
        let Some(limit) = self.limit().filter(|l| size(messages) > *l) else {
            return false;
        };
        let before = messages.len();
        // the earlier requests with their answers, oldest first
        while *goal > 2 && size(messages) > limit / 2 {
            messages.drain(1..3);
            *goal -= 2;
        }
        // then this one's oldest steps, a call with its result, but never the last
        let mut at = *goal + 1;
        while at + 2 < messages.len() && size(messages) > limit / 2 {
            if text(&messages[at + 1]).starts_with("<tool_response") {
                messages.drain(at..at + 2);
            } else {
                at += 2; // what the tests or the review said of the change
            }
        }
        if messages.len() == before {
            return false;
        }
        let asked = text(&messages[*goal]);
        let asked = match asked.strip_prefix(OPEN).and_then(|t| t.split_once(CLOSE)) {
            Some((_, asked)) => asked,
            None => asked,
        };
        let asked = listed(earlier, files) + asked;
        messages[*goal]["content"] = asked.into();
        true
    }
}

fn listed(earlier: &[String], files: &BTreeSet<String>) -> String {
    let mut out = OPEN.to_string();
    if !earlier.is_empty() {
        out += "\nThe owner's earlier requests:";
        for r in &earlier[earlier.len().saturating_sub(REQUESTS)..] {
            let r = break_role_marks(cut(r, REQUEST_CHARS)).replace('\n', " ");
            out += &format!("\n- {r}");
        }
    }
    if !files.is_empty() {
        out += "\nFiles you changed since the last commit (read one again before you edit it):";
        for f in files.iter().take(FILES) {
            out += &format!("\n- {}", break_role_marks(f));
        }
    }
    out + CLOSE
}

#[cfg(test)]
mod tests {
    use super::super::agent::{message, wrap};
    use super::*;
    use serde_json::json;

    /// The rules, two answered requests, then one with `steps` steps of 1,000 characters.
    fn talk(steps: usize) -> Vec<Value> {
        let mut m = vec![message("system", "rules".into())];
        for (asked, said) in [("first", "one"), ("second", "two")] {
            m.push(message("user", asked.into()));
            m.push(message("assistant", said.repeat(400)));
        }
        m.push(message("user", "third".into()));
        for n in 0..steps {
            m.push(message("assistant", format!("step {n} ").repeat(140)));
            m.push(message("user", wrap("edit", &format!("done {n}"))));
        }
        m
    }

    fn room(messages: &[Value], context: u64) -> Room {
        let mut r = Room::default();
        let tokens = size(messages) / 4;
        r.saw(
            messages,
            &json!({"prompt_tokens": tokens, "context": context}),
        );
        r
    }

    #[test]
    fn a_conversation_that_fits_stays_whole() {
        let mut m = talk(3);
        let (whole, mut goal) = (m.clone(), 5);
        assert!(!Room::default().make(&mut m, &mut goal, &[], &BTreeSet::new()));
        assert!(!room(&whole, 100_000).make(&mut m, &mut goal, &[], &BTreeSet::new()));
        assert_eq!((m, goal), (whole, 5));
    }

    #[test]
    fn the_request_its_last_step_and_a_list_of_the_rest_stay() {
        let mut m = talk(30);
        let mut goal = 5;
        let earlier = ["first".to_string(), "second\nline".to_string()];
        let files = BTreeSet::from(["a.py".to_string()]);
        let r = room(&m, 8192);
        assert!(r.make(&mut m, &mut goal, &earlier, &files));
        assert!(size(&m) < 8192 * 4 / 2, "{}", size(&m));
        assert_eq!((goal, text(&m[0])), (1, "rules"));
        let asked = text(&m[1]);
        assert!(asked.starts_with(OPEN) && asked.ends_with("(End of the list.)]\n\nthird"));
        assert!(asked.contains("\n- first\n- second line\n") && asked.contains("\n- a.py\n"));
        assert!(text(&m[m.len() - 2]).starts_with("step 29 "));
        assert!(text(&m[m.len() - 1]).contains("done 29"));
        let turns = m[1..]
            .chunks(2)
            .all(|p| p[0]["role"] == "user" && p.get(1).map_or(true, |a| a["role"] == "assistant"));
        assert!(turns, "the roles stay in turn");

        // again: one list, not two
        for n in 30..60 {
            m.push(message("assistant", format!("step {n} ").repeat(140)));
            m.push(message("user", wrap("edit", "done")));
        }
        assert!(r.make(&mut m, &mut goal, &earlier, &files));
        assert_eq!(text(&m[1]).matches(OPEN).count(), 1);
        assert!(text(&m[1]).ends_with("\n\nthird"));
    }

    #[test]
    fn what_the_review_said_stays() {
        let mut m = talk(30);
        m[9] = message("user", "The review of your change asked for fixes".into());
        let r = room(&m, 8192);
        assert!(r.make(&mut m, &mut 5, &[], &BTreeSet::new()));
        assert!(m.iter().any(|m| text(m).starts_with("The review")));
    }
}
