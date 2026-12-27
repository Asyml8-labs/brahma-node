// SPDX-License-Identifier: AGPL-3.0-only
//! Speculative decoding's guesser: prompt lookup, and when to use the model's own (mtp.rs).
//!
//! A decode step costs one round of expert calls per layer whatever its row count, so a chat's
//! speed is set by trips, not rows. A speculative step guesses the next few tokens, runs the
//! chat's next token and the guesses through every layer in one pass, and keeps the guesses the
//! model agrees with (sample::judge) plus one token of the model's own. The guess: the chat's last
//! few tokens are looked up earlier in the prompt and reply, and what followed them there is the
//! guess. It costs microseconds and needs no second model.
//!
//! Where lookup finds nothing, a model with a multi-token prediction head can guess with that. Its
//! guesses cost real work, and whether they pay depends on the machine: `Pace` times both ways of
//! decoding as chats run and keeps to the faster one.

use std::collections::{BTreeMap, HashMap};

/// Most guesses checked in one pass.
pub const MAX_DRAFT: usize = 6;

/// Prompt lookup over one chat's tokens so far (prompt and reply), updated as tokens are kept.
/// For n from max_n down to min_n, the latest earlier place where the chat's last n tokens
/// occurred is found in an index of every n-gram, and the tokens that followed it are the guess.
pub struct Drafter {
    min_n: usize,
    max_n: usize,
    ctx: Vec<u32>,
    idx: HashMap<usize, HashMap<Vec<u32>, usize>>,
    upto: usize,
}

impl Drafter {
    pub fn new(ids: &[u32]) -> Self {
        Self::with(ids, 3, 2)
    }

    pub fn with(ids: &[u32], max_n: usize, min_n: usize) -> Self {
        let min_n = min_n.max(1);
        Drafter {
            min_n,
            max_n,
            ctx: ids.to_vec(),
            idx: (min_n..=max_n).map(|n| (n, HashMap::new())).collect(),
            upto: 0,
        }
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        self.ctx.extend_from_slice(tokens);
    }

    /// Up to k guessed tokens to follow the chat so far (empty when nothing matches).
    pub fn propose(&mut self, k: usize) -> Vec<u32> {
        if k == 0 {
            return vec![];
        }
        let l = self.ctx.len();
        // Continuation positions < l only: the chat's own last n-gram is not in the table yet, so
        // a hit is always an earlier occurrence with at least one token after it.
        for c in self.upto.max(self.min_n)..l {
            for (&n, tab) in self.idx.iter_mut() {
                if c >= n {
                    tab.insert(self.ctx[c - n..c].to_vec(), c);
                }
            }
        }
        self.upto = self.upto.max(l);
        for n in (self.min_n..=self.max_n).rev() {
            if l < n {
                continue;
            }
            if let Some(&c) = self.idx[&n].get(&self.ctx[l - n..]) {
                return self.ctx[c..(c + k).min(l)].to_vec();
            }
        }
        vec![]
    }
}

/// How many tokens to guess next: one more after a pass that kept every guess, one fewer after a
/// pass that kept none.
#[derive(Debug, Clone, Copy)]
pub struct Window {
    pub k: usize,
    pub lo: usize,
    pub hi: usize,
}

impl Default for Window {
    fn default() -> Self {
        Window {
            k: 3,
            lo: 1,
            hi: MAX_DRAFT,
        }
    }
}

impl Window {
    pub fn update(&mut self, drafted: usize, kept: usize) {
        if drafted > 0 && kept == drafted {
            self.k = (self.k + 1).min(self.hi);
        } else if drafted > 0 && kept == 0 {
            self.k = self.k.saturating_sub(1).max(self.lo);
        }
    }
}

/// Whether the model's multi-token prediction head guesses (mtp.rs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mtp {
    Off,
    /// while it measures faster than decoding without it (`Pace`)
    #[default]
    Auto,
    On,
}

impl std::str::FromStr for Mtp {
    type Err = String;

    fn from_str(s: &str) -> Result<Mtp, String> {
        match s {
            "off" => Ok(Mtp::Off),
            "auto" => Ok(Mtp::Auto),
            "on" => Ok(Mtp::On),
            _ => Err(format!("{s:?} is not auto, on or off")),
        }
    }
}

/// Steps timed at a stretch before a way of decoding is judged.
const TRIAL: u32 = 16;
/// Steps between two trials of the slower way: doubled each time it is still the slower one.
const GAP: u32 = 256;
const MAX_GAP: u32 = 8192;
/// How much of the past a timed step keeps.
const KEEP: f64 = 0.97;

/// Seconds a token by each way of decoding.
#[derive(Debug, Clone, Copy, Default)]
struct Timed {
    secs: f64,
    tokens: f64,
    steps: u32,
}

impl Timed {
    fn per_token(&self) -> f64 {
        self.secs / self.tokens.max(1.0)
    }
}

/// Which way of decoding is faster on this machine, plain steps or steps with the head's guesses,
/// from the time they took. Both are tried first, then the faster one runs and the other is tried
/// again now and then: other work on the machine and the kind of text both move the answer.
#[derive(Debug, Clone)]
pub struct Pace {
    plain: Timed,
    head: Timed,
    /// the way running now, and its steps left before the next choice
    on: bool,
    left: u32,
    trying: bool,
    gap: u32,
}

impl Default for Pace {
    fn default() -> Pace {
        Pace {
            plain: Timed::default(),
            head: Timed::default(),
            on: true,
            left: TRIAL,
            trying: true,
            gap: GAP,
        }
    }
}

impl Pace {
    /// The next step takes the head's guesses.
    pub fn on(&self) -> bool {
        self.on
    }

    /// A step by the way `on()` named took `secs` for `tokens`.
    pub fn note(&mut self, secs: f64, tokens: usize) {
        let t = if self.on {
            &mut self.head
        } else {
            &mut self.plain
        };
        t.secs = t.secs * KEEP + secs;
        t.tokens = t.tokens * KEEP + tokens as f64;
        t.steps = t.steps.saturating_add(1);
        self.left -= 1;
        if self.left > 0 {
            return;
        }
        if self.head.steps < TRIAL || self.plain.steps < TRIAL {
            self.on = !self.on;
            self.left = TRIAL;
            return;
        }
        let best = self.head.per_token() < self.plain.per_token();
        if self.trying {
            // the way tried is `on`: still the slower one, it waits longer for the next trial
            self.gap = if self.on == best {
                GAP
            } else {
                (self.gap * 2).min(MAX_GAP)
            };
            self.trying = false;
            self.on = best;
            self.left = self.gap;
        } else {
            self.trying = true;
            self.on = !best;
            self.left = TRIAL;
        }
    }

    pub fn summary(&self) -> serde_json::Value {
        let ms = |t: &Timed| match t.steps {
            0 => serde_json::Value::Null,
            _ => ((t.per_token() * 1e5).round() / 100.0).into(),
        };
        serde_json::json!({
            "on": self.on,
            "ms_per_token": {"head": ms(&self.head), "plain": ms(&self.plain)},
            "steps": {"head": self.head.steps, "plain": self.plain.steps},
        })
    }
}

/// What speculation did, for the node's stats.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub passes: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub tokens: u64,
    pub plain: u64,
    pub by_len: BTreeMap<usize, u64>,
    /// of these, the multi-token prediction head's
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
}

impl Stats {
    pub fn note(&mut self, drafted: usize, kept: usize) {
        self.passes += 1;
        self.drafted += drafted as u64;
        self.accepted += kept as u64;
        self.tokens += kept as u64 + 1;
        *self.by_len.entry(drafted).or_default() += 1;
    }

    /// `note` for the head's guesses.
    pub fn note_mtp(&mut self, drafted: usize, kept: usize) {
        self.note(drafted, kept);
        self.mtp_drafted += drafted as u64;
        self.mtp_accepted += kept as u64;
    }

    pub fn summary(&self) -> serde_json::Value {
        let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
        serde_json::json!({
            "passes": self.passes, "plain_steps": self.plain, "drafted": self.drafted,
            "accepted": self.accepted,
            "acceptance": if self.drafted > 0 { r3(self.accepted as f64 / self.drafted as f64) } else { 0.0 },
            "mtp": {"drafted": self.mtp_drafted, "accepted": self.mtp_accepted},
            "tokens_per_pass": if self.passes > 0 { r3(self.tokens as f64 / self.passes as f64) } else { 0.0 },
            "draft_lengths": self.by_len.iter().map(|(k, v)| (k.to_string(), serde_json::Value::from(*v))).collect::<serde_json::Map<_, _>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_latest_earlier_continuation() {
        let mut d = Drafter::new(&[1, 2, 3, 4, 9, 1, 2, 3, 5, 1, 2, 3]);
        assert_eq!(d.propose(2), vec![5, 1]); // the latest "1 2 3" was followed by 5
        d.extend(&[5]);
        assert_eq!(d.propose(3), vec![1, 2, 3]);
        assert!(Drafter::new(&[1, 2, 3]).propose(4).is_empty());
        assert!(Drafter::new(&[7, 7]).propose(0).is_empty());
    }

    #[test]
    fn falls_back_to_shorter_ngrams() {
        let mut d = Drafter::new(&[5, 6, 8, 1, 6, 8]);
        assert_eq!(d.propose(1), vec![1]); // "6 8" matches, "1 6 8" does not
    }

    /// Runs `steps` steps where the head's cost `head` seconds a token and plain ones `plain`; returns
    /// how many took the head's guesses.
    fn run(p: &mut Pace, steps: usize, head: f64, plain: f64) -> usize {
        let mut on = 0;
        for _ in 0..steps {
            on += p.on() as usize;
            let (each, tokens) = if p.on() { (head, 2) } else { (plain, 1) };
            p.note(each * tokens as f64, tokens);
        }
        on
    }

    #[test]
    fn pace_keeps_to_the_faster_way() {
        let mut p = Pace::default();
        assert!(run(&mut p, 10_000, 0.8, 1.0) > 9_700);
        let mut p = Pace::default();
        assert!(run(&mut p, 10_000, 1.2, 1.0) < 200);
        // the head becomes the faster way: found at the next trials
        run(&mut p, 20_000, 0.5, 1.0);
        assert!(p.on());
        assert!(run(&mut p, 2_000, 0.5, 1.0) > 1_800);
    }

    #[test]
    fn window_grows_and_shrinks() {
        let mut w = Window::default();
        w.update(3, 3);
        assert_eq!(w.k, 4);
        w.update(4, 0);
        w.update(3, 0);
        w.update(2, 0);
        w.update(1, 0);
        assert_eq!(w.k, 1);
        for _ in 0..10 {
            w.update(w.k, w.k);
        }
        assert_eq!(w.k, MAX_DRAFT);
    }
}
