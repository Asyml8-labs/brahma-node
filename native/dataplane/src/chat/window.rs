// SPDX-License-Identifier: AGPL-3.0-only
//! A chat longer than the model's context window: which of its oldest turns the model is no longer
//! sent.
//!
//! The cut depends only on the messages before it, so it stays where it is while the chat grows
//! and the prefix cache keeps serving the turns after it. When the kept turns outgrow the window
//! again the cut moves on to half of it, once, instead of by a turn on every message (which would
//! have the whole window read again each time).

use serde_json::Value;

/// The most tokens held back for a reply that sets no limit of its own.
const REPLY_ROOM: usize = 8192;

/// The tokens a prompt may take of a window of `context`: what a reply of `max_new` leaves (None:
/// REPLY_ROOM), at least three quarters.
pub fn prompt_room(context: usize, max_new: Option<usize>) -> usize {
    context - max_new.unwrap_or(REPLY_ROOM).min(context / 4)
}

fn role(m: &Value) -> &str {
    m.get("role").and_then(Value::as_str).unwrap_or("")
}

/// Instructions stay whatever the chat's length.
fn fixed(m: &Value) -> bool {
    matches!(role(m), "system" | "developer")
}

/// How many of `turns` (their tokens, oldest first) go so that `base` and the rest fit in `room`.
/// The last turn always stays.
fn cut(base: usize, turns: &[usize], room: usize) -> usize {
    let (mut sum, mut from) = (base, 0);
    for (i, &t) in turns.iter().enumerate() {
        sum += t;
        if sum > room {
            while from < i && sum > room / 2 {
                sum -= turns[from];
                from += 1;
            }
        }
    }
    from
}

/// The messages without the oldest turns that don't fit in `room` tokens, and how many messages
/// went. A turn is a user message with everything up to the next one, so a tool's result never
/// loses the call it answers. `count`: a message's tokens as the prompt spells it.
pub fn fit(
    msgs: &[Value],
    room: usize,
    base: usize,
    count: &dyn Fn(&Value) -> usize,
) -> (Vec<Value>, usize) {
    let mut turn = 0;
    let mut turns = vec![0usize];
    let mut base = base;
    let mut of = Vec::with_capacity(msgs.len());
    let mut begun = false;
    for m in msgs {
        if fixed(m) {
            base += count(m);
            of.push(None);
            continue;
        }
        if role(m) == "user" && begun {
            turn += 1;
            turns.push(0);
        }
        begun = true;
        turns[turn] += count(m);
        of.push(Some(turn));
    }
    let from = cut(base, &turns, room);
    let kept: Vec<Value> = msgs
        .iter()
        .zip(&of)
        .filter(|(_, t)| t.map_or(true, |t| t >= from))
        .map(|(m, _)| m.clone())
        .collect();
    let gone = msgs.len() - kept.len();
    (kept, gone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat(turns: usize) -> Vec<Value> {
        let mut v = vec![json!({"role": "system", "content": "rules"})];
        for i in 0..turns {
            v.push(json!({"role": "user", "content": format!("q{i}")}));
            v.push(json!({"role": "assistant", "content": format!("a{i}")}));
        }
        v.pop(); // the last question is still open
        v
    }

    fn ten(_: &Value) -> usize {
        10
    }

    #[test]
    fn a_chat_that_fits_keeps_every_message() {
        let c = chat(5);
        assert_eq!(fit(&c, 100, 0, &ten), (c.clone(), 0));
    }

    #[test]
    fn the_oldest_turns_go_and_the_instructions_and_last_question_stay() {
        let c = chat(6);
        let (kept, gone) = fit(&c, 100, 0, &ten);
        assert!(gone > 0 && gone % 2 == 0, "whole turns: {gone}");
        assert_eq!(kept[0], c[0]);
        assert_eq!(kept[1]["role"], "user");
        assert_eq!(kept[1..], c[1 + gone..]);
        assert!(kept.len() * 10 <= 100);
    }

    #[test]
    fn the_cut_stays_put_while_the_chat_grows() {
        let mut moves = 0;
        let mut last = 0;
        for n in 1..200 {
            let (kept, gone) = fit(&chat(n), 400, 0, &ten);
            assert!(gone >= last, "a turn came back");
            assert!(kept.len() * 10 <= 400, "{n} turns: {}", kept.len());
            moves += usize::from(gone > last);
            last = gone;
        }
        // 400 tokens hold 20 turns and a cut drops about 10 of them
        assert!((15..=22).contains(&moves), "{moves}");
    }

    #[test]
    fn a_tool_result_keeps_its_call_and_a_lone_long_turn_stays_whole() {
        let mut c = chat(3);
        c.extend([
            json!({"role": "assistant", "tool_calls": [1]}),
            json!({"role": "tool", "content": "r"}),
            json!({"role": "tool", "content": "r"}),
        ]);
        let (kept, _) = fit(&c, 30, 0, &ten);
        let roles: Vec<&str> = kept.iter().map(role).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "tool"]);
    }

    #[test]
    fn a_reply_keeps_at_most_a_quarter_of_the_window() {
        assert_eq!(prompt_room(1 << 20, None), (1 << 20) - 8192);
        assert_eq!(prompt_room(4096, None), 3072);
        assert_eq!(prompt_room(4096, Some(100)), 3996);
        assert_eq!(prompt_room(4096, Some(1 << 30)), 3072);
    }
}
