// SPDX-License-Identifier: AGPL-3.0-only
//! What a chat says about Brahma, Mybrahma, Asyml8 and their founder, whichever model is loaded.
//!
//! No open model knows Brahma, and a small one makes it up. So a question about Brahma or Asyml8
//! gets the passages that match it from what the help bot on asyml8.com and mybrahma.com answers
//! from (about.json, written with the bot's own copy by scripts/build_helpbot_knowledge.py), in
//! front of the user's message. They are compiled in: nothing is looked up online, and a chat
//! about anything else is left as it was, at no cost.
//!
//! Questions about Sunil Madhu always send people to sunilmadhu.me. That reply is fixed and no
//! model writes it, because a model told to give only a link may still add a made-up biography.
//!
//! `topic` reads only what the user typed, oldest message first, so "how do I install it?" after
//! "what is Brahma?" is still about Brahma.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Value};

pub const FOUNDER_URL: &str = "https://sunilmadhu.me";

/// What the latest message is about.
#[derive(Debug, Clone, PartialEq)]
pub enum Topic {
    /// nothing here: the chat goes to the model as it is
    Other,
    /// Brahma, Mybrahma or Asyml8: what goes in front of the message
    Brahma(String),
    /// Sunil Madhu: the whole reply
    Founder(String),
}

/// The most characters of passages one message gets (about 350 tokens: on a slow computer every
/// 100 tokens of prompt cost seconds).
const MAX_CHARS: usize = 1400;
const MAX_PASSAGES: usize = 3;
/// A message longer than this is mostly pasted text; what it asks is at its start or its end.
const ENDS: usize = 30;
/// How many turns about Brahma may pass before "he" no longer means the founder.
const FOUNDER_TURNS: usize = 2;

struct Passage {
    title: String,
    text: String,
    /// term -> times it occurs, a title's terms counted three times
    terms: HashMap<String, f64>,
    len: f64,
    weight: f64,
}

struct Library {
    intro: String,
    passages: Vec<Passage>,
    idf: HashMap<String, f64>,
    avg: f64,
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let v: Value = serde_json::from_str(include_str!("about.json")).expect("about.json");
        let field = |p: &Value, k: &str| p[k].as_str().unwrap_or_default().to_string();
        let passages: Vec<Passage> = v
            .as_array()
            .expect("about.json is a list")
            .iter()
            .map(|p| {
                let (title, text) = (field(p, "title"), field(p, "text"));
                let mut terms = HashMap::new();
                for t in terms_of(&text) {
                    *terms.entry(t).or_insert(0.0) += 1.0;
                }
                for t in terms_of(&title) {
                    *terms.entry(t).or_insert(0.0) += 3.0;
                }
                // the FAQs are written as answers; the white paper is long and technical
                let weight = if title.is_empty() || title.ends_with('?') {
                    1.5
                } else if p["url"].as_str().is_some_and(|u| u.contains("whitepaper")) {
                    0.6
                } else {
                    1.0
                };
                let len = terms.values().sum();
                Passage {
                    title,
                    text,
                    terms,
                    len,
                    weight,
                }
            })
            .collect();
        let n = passages.len() as f64;
        let mut df: HashMap<String, f64> = HashMap::new();
        for t in passages.iter().flat_map(|p| p.terms.keys()) {
            *df.entry(t.clone()).or_insert(0.0) += 1.0;
        }
        Library {
            intro: passages[0].text.clone(),
            avg: passages.iter().map(|p| p.len).sum::<f64>() / n,
            idf: df
                .into_iter()
                .map(|(t, d)| (t, (1.0 + (n - d + 0.5) / (d + 0.5)).ln()))
                .collect(),
            passages,
        }
    })
}

/// Lower-case words; "Sunil's" is "sunil" and "s".
fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Words that say nothing about which passage answers.
const STOP: &str = "a about am an and any are as asyml8 at be been but by can could did do does \
for from get had has have he her him his how i if in into is it its just like many me mean more much \
my mybrahma brahma no not of on or our out please s she so some t tell than that the their them then \
there these they thing this to up us use using was we were what when where which who whom whose why \
will with work would you your ok okay thanks hi hello hey explain describe know want need actually";

fn stop() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| STOP.split_whitespace().collect())
}

fn stem(w: &str) -> String {
    for end in ["ing", "es", "ed", "s", "e"] {
        if let Some(r) = w.strip_suffix(end) {
            if r.chars().count() >= 3 && !(end == "s" && r.ends_with('s')) {
                return r.to_string();
            }
        }
    }
    w.to_string()
}

fn terms_of(s: &str) -> Vec<String> {
    words(s)
        .iter()
        .filter(|w| !stop().contains(w.as_str()))
        .map(|w| stem(w))
        .collect()
}

/// The words the passages use for what people ask with other words.
const SAME: [(&str, &str); 24] = [
    ("price", "cost free plan"),
    ("pay", "cost free plan"),
    ("cost", "free plan"),
    ("expensive", "cost free"),
    ("subscription", "plan pro cost"),
    ("private", "prompt words stay privacy"),
    ("privacy", "prompt words stay private"),
    ("secret", "prompt words stay private"),
    ("chats", "prompt reply"),
    ("conversations", "prompt reply"),
    ("data", "prompt words stay"),
    ("link", "join add machine peer"),
    ("connect", "join add machine peer"),
    ("pair", "join add machine phone"),
    ("device", "machine phone tablet"),
    ("devices", "machine phone tablet"),
    ("computer", "machine mac windows linux"),
    ("computers", "machine mac windows linux"),
    ("setup", "install download"),
    ("download", "install"),
    ("offline", "own node stay"),
    ("broken", "bugs support help"),
    ("error", "bugs support help"),
    ("contact", "email help"),
];

/// The passages that answer `asked`, best first; `min` is the lowest score one may have.
fn search(asked: &str, min: f64) -> Vec<&'static Passage> {
    let lib = library();
    let mut query: HashMap<String, f64> = HashMap::new();
    for w in words(asked) {
        if let Some((_, also)) = SAME.iter().find(|(k, _)| *k == w) {
            for a in also.split(' ') {
                query.entry(stem(a)).or_insert(0.4);
            }
        }
    }
    for t in terms_of(asked) {
        query.insert(t, 1.0);
    }
    let mut hits: Vec<(f64, &Passage)> = lib
        .passages
        .iter()
        .map(|p| {
            // BM25
            let s: f64 = query
                .iter()
                .filter_map(|(t, w)| {
                    let tf = p.terms.get(t)?;
                    let norm = tf + 1.2 * (0.25 + 0.75 * p.len / lib.avg);
                    Some(w * lib.idf[t] * tf * 2.2 / norm)
                })
                .sum();
            (s * p.weight, p)
        })
        .filter(|(s, _)| *s > min)
        .collect();
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    // a passage far below the best one is about something else
    let floor = hits.first().map_or(0.0, |h| h.0 * 0.45);
    let mut room = MAX_CHARS;
    let mut out = Vec::new();
    for (s, p) in hits {
        if s < floor || out.len() == MAX_PASSAGES {
            break;
        }
        if p.text.len() <= room {
            room -= p.text.len();
            out.push(p);
        }
    }
    out
}

// -- what a message is about -----------------------------------------------------------------------

/// `pat` with \b on both sides, over the message's words joined by one space.
fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(&format!(r"\b(?:{pat})\b")).expect("a pattern"))
}

macro_rules! says {
    ($text:expr, $pat:expr) => {{
        static R: OnceLock<Regex> = OnceLock::new();
        re(&R, $pat).is_match($text)
    }};
}

const COMPANY: &str =
    "asyml ?8|asyml|asyml8s|assyml8|asymml8|asylm8|asmyl8|asym8|asiml8|asyml ate|mybrahma|mybrama";
const PROJECT: &str = "brahma|brahmas|brama|bhrama|brahama|barhma";
/// The Hindu god, the cattle, the chicken and the beer.
const OTHER_BRAHMA: &str = "hindu|hindus|hinduism|gods?|goddess|deity|deities|vishnu|shiva|saraswati|vedas?|\
vedic|puranas?|trimurti|temples?|mytholog\\w*|religio\\w*|upanishads?|lord|kumaris?|muhurta|bulls?|cows?|\
cattle|chickens?|hens?|roosters?|eggs?|breeds?|beers?|brewery|lager";
const ROLE: &str =
    "founders?|co ?founders?|ceo|chief executive|creators?|inventors?|owners?|boss|president";
const DID: &str =
    "founded|co ?founded|created|creates|made|makes|built|started|owns|invented|developed|\
develops|designed|leads|runs|wrote";
const PERSON: &str =
    "he|him|his|she|her|hers|they|them|their|theirs|this person|that person|this guy|that guy";
/// What people ask about a person.
const LIFE: &str = "old|age|born|birthday|birthplace|studied|study|education|educated|university|college|school|\
degree|net worth|worth|rich|married|wife|husband|spouse|partner|family|kids|children|nationality|career|\
background|biography|bio|linkedin|twitter|instagram|resume|cv|experience|job|jobs|worked|before that|\
previously|before|earlier|other companies|live|lives|from|socure|instnt|famous|qualifications|awards";

fn asks(t: &str) -> bool {
    !says!(t, "^(?:please )?(?:write|make|create|draft|compose|translate|summarize|summarise|rewrite|generate|draw)") && says!(
        t,
        "who|whos|what|whats|when|where|which|why|how|hows|is|are|was|were|do|does|did|can|could|will|would|\
should|has|have|tell me|more about|know|explain|describe"
    )
}

/// The edits that turn one word into the other, two swapped letters counted as one.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            d[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                let sub = d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]);
                let mut m = sub.min(d[i - 1][j] + 1).min(d[i][j - 1] + 1);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    m = m.min(d[i - 2][j - 2] + 1);
                }
                m
            };
        }
    }
    d[a.len()][b.len()]
}

fn is_sunil(w: &str) -> bool {
    w == "suneel" || (w.len() >= 4 && distance(w, "sunil") <= 1)
}

fn is_madhu(w: &str) -> bool {
    ["madhoo", "madhou", "madoo"].contains(&w) || (w.len() >= 4 && distance(w, "madhu") <= 1)
}

#[derive(PartialEq)]
enum Name {
    /// first and last name, in either order
    Full,
    /// "Sunil" alone, not one followed by another last name or called "my friend"
    First,
    No,
}

/// Whether the message names Sunil Madhu, spelled right or nearly.
fn named(w: &[String]) -> Name {
    let mut first = false;
    for (i, x) in w.iter().enumerate() {
        let joined = x.len() >= 9 && distance(x, "sunilmadhu") <= 2;
        let next = w.get(i + 1).map(String::as_str);
        let pair =
            next.is_some_and(|n| (is_sunil(x) && is_madhu(n)) || (is_madhu(x) && is_sunil(n)));
        if joined || pair {
            return Name::Full;
        }
        if x == "sunil" || x == "suneel" {
            let theirs = i > 0
                && says!(
                    w[i - 1].as_str(),
                    "my|our|friend|brother|cousin|uncle|dad|father|son|husband|colleague|boss|manager|neighbor|\
neighbour|doctor|dr|named|called|for|dear|hi|hey"
                );
            let own = next.map_or(true, |n| {
                stop().contains(n)
                    || says!(n, LIFE)
                    || says!(n, ROLE)
                    || says!(n, DID)
                    || says!(n, "found|create|make|build|start|invent|own|run|working|doing|still|also|really|study")
            });
            first |= own && !theirs;
        }
    }
    if first {
        Name::First
    } else {
        Name::No
    }
}

/// The part of a message that can be the question: all of a short one, the ends of a long one.
fn question(typed: &str) -> Vec<String> {
    let mut w = words(typed);
    if w.len() > 3 * ENDS {
        let tail = w.split_off(w.len() - ENDS);
        w.truncate(ENDS);
        w.extend(tail);
    }
    w
}

#[derive(Clone, Copy, PartialEq)]
enum About {
    Other,
    Brahma,
    Founder,
}

/// What one message is about, after a message about `last`; `founder`: the founder came up
/// within the last few turns; `other_sunil`: the user spoke of a Sunil of their own.
fn about(typed: &str, last: About, founder: bool, other_sunil: bool) -> About {
    let w = question(typed);
    let t = w.join(" ");
    let t = t.as_str();
    let company = says!(t, COMPANY);
    let brand = company || (says!(t, PROJECT) && !says!(t, OTHER_BRAHMA));
    let ours = last != About::Other;
    let short = w.len() <= 25;

    // the founder, by name
    let letter =
        says!(t, "(?:write|draft|send|compose|reply).* (?:to|for) \\w+") && !says!(t, LIFE);
    match named(&w) {
        Name::Full if !letter => return About::Founder,
        Name::First if !letter => {
            let who = says!(t, "who is|whos|who s|who was|tell me about|know about");
            if brand || ours || (who && short && !other_sunil) {
                return About::Founder;
            }
        }
        _ => {}
    }
    // by role: "who founded Asyml8?", "is their CEO ...", and "who owns the company?" after a
    // message about Brahma
    let role_of_ours = {
        static OF: OnceLock<Regex> = OnceLock::new();
        static WHO: OnceLock<Regex> = OnceLock::new();
        static APP: OnceLock<Regex> = OnceLock::new();
        static WORLD: OnceLock<Regex> = OnceLock::new();
        let who = re(
            &WHO,
            &format!("who(?: s| is| are| was| has| actually| really| originally)* (?:the )?(?:{DID}|{ROLE}|behind)"),
        )
        .is_match(t);
        let of = re(
            &OF,
            &format!(
                "(?:the|its|their|{COMPANY}|{PROJECT}|s) (?:{ROLE})|(?:{ROLE}) (?:of|at|for|behind) (?:the )?(?:{COMPANY}|{PROJECT}|company|app)"
            ),
        )
        .is_match(t);
        let world = re(
            &WORLD,
            "fundó|fundo|fundador|fundadora|fundou|fondé|fondateur|gegründet|gründer|fondatore|fondato|oprichter",
        )
        .is_match(t);
        let app = re(
            &APP,
            &format!("(?:{DID}|{ROLE} of|behind) (?:it|this|this app|the app|this program|this software|the company|that company)"),
        )
        .is_match(t);
        (brand && (who || of || world))
            || (who && app && (ours || t.contains("app")))
            || (ours
                && short
                && (says!(t, "the (?:founder|ceo|owner|creator)") || (who && w.len() <= 5)))
    };
    // "who made you?" asks about the model, which the chat's own note answers (chatapi/context.rs)
    if !brand
        && says!(
            t,
            "(?:who|what|which model) (?:are|r) (?:you|u)|(?:made|makes|built|created|developed|trained|designed) you|\
your (?:name|maker|creator|developer|model|version)"
        )
    {
        return About::Other;
    }
    if role_of_ours {
        return About::Founder;
    }
    // by "he", "they" or "what about before that?" after an answer about the founder
    let product = says!(
        t,
        "install|download|app|apps|model|models|gpu|price|pricing|cost|costs|plan|plans|license|enterprise|chats?|\
privacy|private|phone|mesh|node|nodes|machine|machines|sell|offer|product|products|it"
    );
    if founder && short && asks(t) && !brand {
        let he = says!(
            t,
            "he|him|his|she|her|hers|this person|that person|this guy|that guy"
        );
        let they = says!(t, PERSON) && !product;
        let bare = last == About::Founder && w.len() <= 8 && says!(t, LIFE) && !product;
        let more =
            last == About::Founder && says!(t, "tell me more|more about|know more|what else");
        if he || they || bare || (more && !product) {
            return About::Founder;
        }
    }
    if last == About::Founder && w.len() <= 5 && !product {
        // "and before that?", "any kids?", "go on"
        if says!(t, LIFE) || says!(t, "^(?:go on|more|continue|and then|anything else)") {
            return About::Founder;
        }
    }

    if brand {
        return About::Brahma;
    }
    // the app without its name
    if short
        && asks(t)
        && (says!(t, "this app|this program|this software|activation key")
            || says!(
                t,
                "(?:link|pair|add|connect) (?:a|an|my|another|other|new|more|two|the)(?: \\w+)? \
(?:devices?|machines?|computers?|phones?|laptops?)$"
            )
            || says!(
                t,
                "(?:my|our|these|this) (?:chats?|conversations?|messages|prompts) (?:\\w+ )*\
(?:private|secure|safe|stored|saved|sent|shared|uploaded|recorded|read|seen)"
            )
            || says!(
                t,
                "(?:see|read|store|save|send|share|upload|record|keep) (?:my|our|these|this) \
(?:chats?|conversations?|messages|prompts)"
            )
            || says!(
                t,
                "(?:bring|import|move|transfer) (?:over )?(?:my|our) (?:\\w+ )?\
(?:chats?|conversations?|chat history)"
            ))
    {
        return About::Brahma;
    }
    // a follow-up: it points back, or it asks for something the passages have
    if ours && short && (asks(t) || says!(t, "^(?:and|on|for|with)")) {
        let elsewhere = says!(
            t,
            "time is it|what day|what date|weather|poem|story|joke|recipe|translate"
        );
        let back = says!(
            t,
            "it|its|they|them|their|the app|the company|the software|the project|there|^and|what about|how about|^on|^for|^with"
        );
        let terms: HashSet<String> = terms_of(t).into_iter().collect();
        let covered = || {
            search(t, 3.0)
                .first()
                .is_some_and(|p| terms.iter().all(|x| p.terms.contains_key(x)) && p.weight > 1.0)
        };
        if !elsewhere && (back || (!terms.is_empty() && w.len() <= 12 && covered())) {
            return About::Brahma;
        }
    }
    About::Other
}

/// What the latest of the user's messages is about, and what to do about it. `typed`: what the
/// user typed, oldest first, without attached text.
pub fn topic(typed: &[&str]) -> Topic {
    let Some((now, before)) = typed.split_last() else {
        return Topic::Other;
    };
    let (mut last, mut since, mut other_sunil) = (About::Other, usize::MAX, false);
    let mut step = |m: &str| {
        let got = about(m, last, since <= FOUNDER_TURNS, other_sunil);
        since = match got {
            About::Founder => 0,
            About::Brahma => since.saturating_add(1),
            About::Other => usize::MAX,
        };
        other_sunil |= got != About::Founder && words(m).iter().any(|w| is_sunil(w));
        let was = last;
        last = got;
        (got, was)
    };
    for m in before {
        step(m);
    }
    let (got, was) = step(now);
    match got {
        About::Other => Topic::Other,
        About::Founder => Topic::Founder(founder(now, was)),
        About::Brahma => {
            // a follow-up is looked up with the question it follows
            let named = {
                let t = question(now).join(" ");
                says!(&t, COMPANY) || says!(&t, PROJECT)
            };
            let mut hits = search(&question(now).join(" "), 2.0);
            if hits.is_empty() && !named && was == About::Brahma {
                if let Some(p) = before.last() {
                    hits = search(&question(p).join(" "), 2.0);
                }
            }
            if hits.is_empty() {
                // "what is Brahma?" and "what does Asyml8 do?" have no word to look up but the
                // name. With less than this a small model fills the gap by repeating itself.
                let company = {
                    let t = question(now).join(" ");
                    says!(&t, "asyml ?8|asyml|asyml8s") && !says!(&t, PROJECT)
                };
                let titles = if company {
                    ["What is Brahma?", "Can my business use it?"]
                } else {
                    ["What is Brahma?", "Does it cost anything?"]
                };
                hits.extend(
                    titles
                        .iter()
                        .filter_map(|t| library().passages.iter().find(|p| p.title == *t)),
                );
            }
            Topic::Brahma(facts(&hits))
        }
    }
}

fn founder(now: &str, was: About) -> String {
    if was == About::Founder {
        return format!(
            "For anything about Sunil Madhu, the founder of Asyml8, see {FOUNDER_URL}."
        );
    }
    let t = question(now).join(" ");
    static WHAT: OnceLock<Regex> = OnceLock::new();
    let both = re(
        &WHAT,
        &format!("(?:what(?: s| is| are| does| do)?|whats|about|explain|describe) (?:{COMPANY}|{PROJECT})"),
    )
    .is_match(&t);
    let who = format!(
        "Sunil Madhu founded Asyml8, the company that makes Brahma and the Mybrahma app. For anything about Sunil, see {FOUNDER_URL}."
    );
    if both {
        format!("{}\n\n{who}", library().intro)
    } else {
        who
    }
}

fn facts(hits: &[&Passage]) -> String {
    let lib = library();
    let mut out = format!(
        "Facts about Brahma and Asyml8, from asyml8.com:\n<facts>\n{}",
        lib.intro
    );
    for p in hits.iter().filter(|p| p.text != lib.intro) {
        out.push_str("\n\n");
        if !p.title.is_empty() {
            out.push_str(&p.title);
            out.push('\n');
        }
        out.push_str(&p.text);
    }
    out.push_str(
        "\n</facts>\nAnswer the message below from these facts in one short paragraph and don't mention the facts. Copy \
commands, links and numbers exactly. If the facts don't answer it, say you don't know and suggest help@asyml8.com.",
    );
    out
}

/// A reply's finished sentences (lowercase, 30 characters or more), where its unfinished one starts,
/// and where a sentence came up for the second time.
fn sentences(reply: &str) -> (HashSet<String>, usize, Option<usize>) {
    let mut seen = HashSet::new();
    let mut start = 0;
    for (i, c) in reply.char_indices() {
        let end = i + c.len_utf8();
        let ends = c == '\n'
            || (matches!(c, '.' | '!' | '?') && reply[end..].starts_with(char::is_whitespace));
        if ends {
            let said = reply[start..end].trim();
            if said.chars().count() >= 30 && !seen.insert(said.to_lowercase()) {
                return (seen, start, Some(start));
            }
            start = end;
        }
    }
    (seen, start, None)
}

/// Where a reply made from the facts starts to repeat itself: the byte at which a whole sentence
/// comes up for the second time. A small model that has said all it knows goes round in circles, and
/// an answer from the facts has no reason to say a sentence twice (a poem or a table may).
pub fn said_twice(reply: &str) -> Option<usize> {
    sentences(reply).2
}

/// A streamed answer from the facts for a screen that can't take text back (the phone's): a sentence
/// that so far reads like an earlier one waits until it differs.
#[derive(Default)]
pub struct Once {
    said: String,
    shown: usize,
}

impl Once {
    /// The text to show now for the next piece of the reply; None when it repeats itself and ends.
    pub fn add(&mut self, piece: &str) -> Option<&str> {
        self.said.push_str(piece);
        let (seen, start, again) = sentences(&self.said);
        if again.is_some() {
            return None;
        }
        let open = self.said[start..].trim().to_lowercase();
        let wait = !open.is_empty() && seen.iter().any(|s| s.starts_with(&open));
        let end = if wait {
            start.max(self.shown)
        } else {
            self.said.len()
        };
        let from = std::mem::replace(&mut self.shown, end);
        Some(&self.said[from..end])
    }

    /// What still waits when the reply ends by itself.
    pub fn rest(&self) -> &str {
        &self.said[self.shown..]
    }
}

/// What the user typed in each of their messages, without the attached text in front of it.
fn typed(messages: &[Value]) -> Vec<&str> {
    messages
        .iter()
        .filter(|m| m["role"] == "user")
        .filter_map(|m| m["content"].as_str())
        .map(|t| t.rsplit("</attachment>").next().unwrap_or("").trim())
        .collect()
}

/// `topic` of a conversation as the chat APIs carry it.
pub fn topic_of(messages: &[Value]) -> Topic {
    topic(&typed(messages))
}

/// The conversation with `facts` in front of the latest user message.
pub fn with_facts(messages: &[Value], facts: &str) -> Vec<Value> {
    let mut msgs = messages.to_vec();
    if let Some(m) = msgs.iter_mut().rev().find(|m| m["role"] == "user") {
        if let Some(q) = m["content"].as_str() {
            m["content"] = json!(format!("{facts}\n\n{q}"));
        }
    }
    msgs
}

#[cfg(test)]
#[path = "about_tests.rs"]
mod tests;
