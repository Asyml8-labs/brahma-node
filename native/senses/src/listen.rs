// SPDX-License-Identifier: AGPL-3.0-only
//! Listening modes: what a heard utterance means.
//!
//! * Direct: push to talk. The microphone is on while the user holds the button, so everything heard
//!   is said to Brahma, and each finished utterance becomes a prompt.
//! * Ambient: the microphone stays on, and Brahma takes only what is said to it: an utterance with its
//!   name ("Brahma, ...", "Hey Mybrahma ...", "What's the time, Brahma?"), and what follows at once
//!   (`FOLLOW_S`, or `WAKE_FOLLOW_S` after a bare "Brahma"). Everything else is dropped, neither shown,
//!   kept nor sent. Only while a call is transcribed (opt-in call capture) are both sides kept, in
//!   memory only, for `AMBIENT_MINUTES` (at most `AMBIENT_MAX_ITEMS` lines).
//!
//! In both modes "Brahma, stop listening" (or just "stop listening" in direct mode) pauses the
//! microphone, and "stop talking" or "be quiet" stops Brahma's speech. Speech from the other side
//! of a call (speaker "others", opt-in call capture) is never a prompt: it only goes into the
//! transcript.

use std::collections::VecDeque;
use std::sync::OnceLock;

use regex::Regex;

pub const AMBIENT_MINUTES: u32 = 15;
pub const AMBIENT_MAX_ITEMS: usize = 2000;
/// Characters kept of each line.
pub const AMBIENT_MAX_CHARS: usize = 1000;
pub const WAKE_FOLLOW_S: f64 = 8.0;
/// Speech that begins this soon after something said to Brahma goes on with it (the page waits as
/// long for more, vWait in chat.html).
pub const FOLLOW_S: f64 = 2.0;
/// A partial shows that someone is still talking: the next one comes within this.
const TALKING_S: f64 = 3.0;
/// Going on talking counts for at most this long without the name.
const ONE_REQUEST_S: f64 = 45.0;

/// The spellings speech-to-text gives for "Brahma" and "Mybrahma" (Apple and Parakeet both vary).
const NAME: &str =
    r"(?i)\b(?:my[\s-]?)?(?:brahma|bramha|brama|bramah|brahmah|bramma|brahmma|brahama|bharma)\b";
/// The name first, perhaps after a greeting. There it may also have lost its B, if a pause follows.
const WAKE: &str = r"(?i)^\W*(?:(?:hey|hi|okay|ok|o\.k\.)\b)?\W*(?:(?:my[\s-]?)?(?:brahma|bramha|brama|bramah|brahmah|bramma|brahmma|brahama|bharma)\b|rama(?:\s*[,.:;!?]|\s*$))[\s,.:;!?-]*";
const STOP_LISTENING: &str =
    r"(?i)\b(?:stop|pause|quit)\s+listening\b|\bdon'?t\s+listen\b|\bmute\s+(?:the\s+)?mic";
const STOP_TALKING: &str = r"(?i)^\W*(?:(?:please\s+)?(?:stop\s+talking|be\s+quiet|quiet|shut\s+up|stop|enough|hush)(?:\s+please)?)\W*$";

struct Phrases {
    name: Regex,
    wake: Regex,
    stop_listening: Regex,
    stop_talking: Regex,
}

fn phrases() -> &'static Phrases {
    static P: OnceLock<Phrases> = OnceLock::new();
    P.get_or_init(|| {
        let re = |s| Regex::new(s).expect("a fixed pattern");
        Phrases {
            name: re(NAME),
            wake: re(WAKE),
            stop_listening: re(STOP_LISTENING),
            stop_talking: re(STOP_TALKING),
        }
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    pub text: String,
    /// "me" (this computer's microphone or the browser's) or "others" (call capture).
    pub speaker: String,
    /// When the utterance ended, in seconds since the epoch.
    pub t: f64,
}

impl Heard {
    pub fn new(text: &str, speaker: &str, t: f64) -> Heard {
        Heard {
            text: text.to_owned(),
            speaker: speaker.to_owned(),
            t,
        }
    }
}

/// The room's transcript, bounded and in memory. Nothing here is written to disk.
#[derive(Default)]
pub struct AmbientBuffer {
    items: VecDeque<Heard>,
}

impl AmbientBuffer {
    pub fn add(&mut self, mut h: Heard) {
        if let Some((i, _)) = h.text.char_indices().nth(AMBIENT_MAX_CHARS) {
            h.text.truncate(i);
        }
        self.prune(h.t);
        if self.items.len() == AMBIENT_MAX_ITEMS {
            self.items.pop_front();
        }
        self.items.push_back(h);
    }

    fn prune(&mut self, now: f64) {
        while (self.items.front()).is_some_and(|h| now - h.t > f64::from(AMBIENT_MINUTES) * 60.0) {
            self.items.pop_front();
        }
    }

    /// What was heard in the last `minutes` (all that is kept, for None), oldest first.
    pub fn recent(&mut self, minutes: Option<f64>, now: f64) -> Vec<Heard> {
        self.prune(now);
        let span = minutes.unwrap_or(f64::INFINITY) * 60.0;
        let within = self.items.iter().filter(|h| now - h.t <= span);
        within.cloned().collect()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The newest lines that fit in `max_chars`, oldest first, as "HH:MM:SS Me: ...", with the
    /// time of day that `clock` gives for a time.
    pub fn transcript(
        &mut self,
        minutes: Option<f64>,
        max_chars: usize,
        now: f64,
        clock: impl Fn(f64) -> String,
    ) -> String {
        let (mut lines, mut used) = (Vec::new(), 0);
        for h in self.recent(minutes, now).iter().rev() {
            let who = if h.speaker == "others" {
                "Others"
            } else {
                "Me"
            };
            let line = format!("{} {who}: {}", clock(h.t), h.text);
            used += line.chars().count() + 1;
            if used > max_chars {
                break;
            }
            lines.push(line);
        }
        lines.reverse();
        lines.join("\n")
    }
}

/// Whether `text` starts with the wake phrase, and what follows it.
pub fn strip_wake(text: &str) -> (bool, &str) {
    match phrases().wake.find(text) {
        Some(m) => (true, text[m.end()..].trim()),
        None => (false, text.trim()),
    }
}

/// Whether `text` has Brahma's name in it.
fn named(text: &str) -> bool {
    strip_wake(text).0 || phrases().name.is_match(text)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Prompt,
    Ambient,
    Pause,
    StopSpeaking,
    Ignore,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Prompt => "prompt",
            Kind::Ambient => "ambient",
            Kind::Pause => "pause",
            Kind::StopSpeaking => "stop_speaking",
            Kind::Ignore => "ignore",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub kind: Kind,
    pub prompt: String,
    pub addressed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Direct,
    Ambient,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "direct" => Some(Mode::Direct),
            "ambient" => Some(Mode::Ambient),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Direct => "direct",
            Mode::Ambient => "ambient",
        }
    }
}

/// Turns heard utterances into prompts, commands or transcript lines.
pub struct Interpreter {
    pub mode: Mode,
    /// Ambient: what ends by then is said to Brahma, name or not.
    open_until: f64,
    /// When its name was last heard.
    named_at: f64,
}

impl Interpreter {
    pub fn new(mode: Mode) -> Interpreter {
        Interpreter {
            mode,
            open_until: 0.0,
            named_at: 0.0,
        }
    }

    /// Whether an utterance still being said, `text` so far, is said to Brahma.
    pub fn hearing(&mut self, text: &str, now: f64) -> bool {
        if self.mode == Mode::Direct {
            return true;
        }
        // "Rama" alone may go on as "Rama was a prince"
        if phrases().name.is_match(text) || matches!(strip_wake(text), (true, r) if !r.is_empty()) {
            self.named_at = now;
        } else if now > self.open_until || now - self.named_at > ONE_REQUEST_S {
            return false;
        }
        self.open_until = self.open_until.max(now + TALKING_S);
        true
    }

    /// What `h` means; `speaking` while Brahma's own voice is playing.
    pub fn decide(&mut self, h: &Heard, speaking: bool) -> Decision {
        let be = |kind, prompt: &str, addressed| Decision {
            kind,
            prompt: prompt.to_owned(),
            addressed,
        };
        let text = h.text.trim();
        if text.is_empty() {
            return be(Kind::Ignore, "", false);
        }
        if h.speaker == "others" {
            return be(Kind::Ambient, "", false);
        }
        let (first, rest) = strip_wake(text);
        let addressed = first || named(text);
        let direct = self.mode == Mode::Direct;
        if phrases().stop_listening.is_match(text) && (addressed || direct) {
            return be(Kind::Pause, "", addressed);
        }
        if phrases().stop_talking.is_match(rest) && (first || (speaking && direct)) {
            return be(Kind::StopSpeaking, "", addressed);
        }
        if direct {
            let said = if first && !rest.is_empty() {
                rest
            } else {
                text
            };
            return be(Kind::Prompt, said, true);
        }
        let open = std::mem::take(&mut self.open_until);
        if addressed {
            self.named_at = h.t;
        } else if h.t > open || h.t - self.named_at > ONE_REQUEST_S {
            return be(Kind::Ambient, "", false);
        }
        if first && rest.is_empty() {
            self.open_until = h.t + WAKE_FOLLOW_S;
            return be(Kind::Ambient, "", true);
        }
        self.open_until = h.t + FOLLOW_S;
        be(Kind::Prompt, if first { rest } else { text }, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn me(text: &str, t: f64) -> Heard {
        Heard::new(text, "me", t)
    }

    #[test]
    fn the_transcript_is_bounded_by_time_and_count() {
        let now = 1_000_000.0;
        let mut b = AmbientBuffer::default();
        for i in 0..AMBIENT_MAX_ITEMS + 3 {
            b.add(me(&format!("line {i}"), now - 100.0));
        }
        assert_eq!(b.len(), AMBIENT_MAX_ITEMS);
        assert_eq!(b.recent(None, now)[0].text, "line 3");
        b.add(Heard::new(&"é".repeat(5000), "others", now));
        let last = b.recent(None, now).pop().unwrap();
        assert_eq!(last.text.chars().count(), AMBIENT_MAX_CHARS);

        let mut old = AmbientBuffer::default();
        old.add(me("long ago", now - 16.0 * 60.0));
        old.add(me("a while ago", now - 5.0 * 60.0));
        old.add(me("just now", now));
        let at = |_| "12:00:00".to_owned();
        assert_eq!(
            old.transcript(None, 12_000, now, at),
            "12:00:00 Me: a while ago\n12:00:00 Me: just now"
        );
        assert_eq!(
            old.transcript(Some(1.0), 12_000, now, at),
            "12:00:00 Me: just now"
        );
        assert_eq!(
            old.transcript(None, 40, now, at),
            "12:00:00 Me: just now",
            "the newest lines that fit"
        );
        old.clear();
        assert!(old.is_empty());
    }

    #[test]
    fn the_wake_phrase_in_its_spellings() {
        for (s, rest) in [
            (
                "Brahma, what did we just discuss?",
                "what did we just discuss?",
            ),
            ("hey brahma what time is it", "what time is it"),
            ("OK Bramha. Summarize that.", "Summarize that."),
            ("Brahma.", ""),
            ("Mybrahma, are you there?", "are you there?"),
            ("my Brahma what's up", "what's up"),
            ("Brama, hello", "hello"),
            ("Rama.", ""),
            ("Hey Rama, what's new?", "what's new?"),
        ] {
            assert_eq!(strip_wake(s), (true, rest), "{s}");
        }
        for s in [
            "Let's ask Brahma later",
            "grandma said hi",
            "The Brahmaputra river",
            "Rama was a prince",
            "We drove to Alabama.",
        ] {
            assert!(!strip_wake(s).0, "{s}");
        }
    }

    #[test]
    fn direct_mode_takes_everything_as_a_prompt() {
        let mut d = Interpreter::new(Mode::Direct);
        let mut kind = |text: &str, speaking| d.decide(&me(text, 5000.0), speaking).kind;
        assert_eq!(kind("what is two plus two", false), Kind::Prompt);
        assert_eq!(kind("stop listening", false), Kind::Pause);
        assert_eq!(kind("stop", true), Kind::StopSpeaking);
        assert_eq!(
            kind("stop", false),
            Kind::Prompt,
            "nothing is playing: a prompt"
        );
        assert_eq!(kind("  ", false), Kind::Ignore);
        let named = d.decide(&me("Brahma, what is two plus two", 5000.0), false);
        assert_eq!(named.prompt, "what is two plus two");
        let call = Heard::new("they said hello", "others", 5000.0);
        assert_eq!(d.decide(&call, false).kind, Kind::Ambient);
    }

    #[test]
    fn ambient_mode_takes_only_what_is_said_to_brahma() {
        let t = 5000.0;
        let mut a = Interpreter::new(Mode::Ambient);
        let mut said = |text: &str, t| {
            let d = a.decide(&me(text, t), true);
            (d.kind, d.prompt)
        };
        let prompt = |s: &str| (Kind::Prompt, s.to_owned());
        let nothing = (Kind::Ambient, String::new());
        assert_eq!(said("we should ship on friday", t), nothing);
        assert_eq!(said("Brahma, what's new?", t), prompt("what's new?"));
        assert_eq!(said("In Paris.", t + 1.5), prompt("In Paris."), "going on");
        assert_eq!(said("and then lunch", t + 4.0), nothing);
        let asked = "What's the time, my Brahma?";
        assert_eq!(said(asked, t + 10.0), prompt(asked), "its name anywhere");

        let t = t + 100.0;
        assert_eq!(said("Brahma", t), nothing);
        assert_eq!(said("summarize it", t + 7.0), prompt("summarize it"));
        assert_eq!(said("Brahma", t + 20.0), nothing);
        assert_eq!(said("too late", t + 40.0), nothing);
        for other in ["stop listening please", "stop", "Grandma called."] {
            assert_eq!(said(other, t + 50.0), nothing, "{other}");
        }
        assert_eq!(said("Brahma, stop.", t + 50.0).0, Kind::StopSpeaking);
        assert_eq!(said("Brahma, stop listening", t + 50.0).0, Kind::Pause);
    }

    #[test]
    fn a_long_sentence_after_the_name_is_heard_to_its_end() {
        let mut a = Interpreter::new(Mode::Ambient);
        assert!(!a.hearing("we should", 5000.0));
        a.decide(&me("Brahma", 5000.0), false);
        for i in 1..=15 {
            assert!(a.hearing("tell me", 5000.0 + f64::from(i)), "{i}");
        }
        let d = a.decide(&me("tell me a long story", 5016.0), false);
        assert_eq!(d.kind, Kind::Prompt);
        assert!(!a.hearing("so anyway", 5020.0));
        // half a sentence is not taken for the name
        assert!(!a.hearing("Rama", 5500.0));
        let d = a.decide(&me("Rama was a prince", 5501.0), false);
        assert_eq!(d.kind, Kind::Ambient);
        assert!(a.hearing("Rama, what", 5600.0) && a.hearing("Brahma", 5600.0));
        // others who talk on and on are not taken for the same request
        a.decide(&me("Brahma, hello", 6000.0), false);
        let on = (1..100).take_while(|i| a.hearing("bla", 6000.0 + f64::from(*i)));
        assert_eq!(on.count(), 45);
    }
}
