// SPDX-License-Identifier: AGPL-3.0-only
//! Added tokens (`AddedVocabulary`): found in the text before the model runs, leftmost-longest,
//! first those with `normalized: false` in the raw text, then those with `normalized: true` in
//! the normalized remainder (matched by their normalized form). `lstrip`/`rstrip` take the spaces
//! beside a match into it, and a `single_word` token only matches between non-word characters.

use std::collections::HashMap;

use regex::Regex;

use super::normalizer::{Normalizer, Piece};
use super::pretok::Split;

#[derive(Clone, Debug, PartialEq)]
pub struct AddedToken {
    pub content: String,
    pub single_word: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
    pub special: bool,
}

/// A byte trie over the patterns, for leftmost-longest search.
struct Matcher {
    kids: Vec<Vec<(u8, u32)>>,
    value: Vec<Option<u32>>,
    first: [bool; 256],
}

impl Matcher {
    fn new(patterns: &[(&str, u32)]) -> Option<Matcher> {
        if patterns.is_empty() {
            return None;
        }
        let mut m = Matcher {
            kids: vec![Vec::new()],
            value: vec![None],
            first: [false; 256],
        };
        for &(p, id) in patterns {
            if p.is_empty() {
                continue;
            }
            m.first[p.as_bytes()[0] as usize] = true;
            let mut n = 0usize;
            for &b in p.as_bytes() {
                n = match m.kids[n].binary_search_by_key(&b, |e| e.0) {
                    Ok(i) => m.kids[n][i].1 as usize,
                    Err(i) => {
                        let new = m.kids.len();
                        m.kids.push(Vec::new());
                        m.value.push(None);
                        m.kids[n].insert(i, (b, new as u32));
                        new
                    }
                };
            }
            m.value[n] = Some(id);
        }
        Some(m)
    }

    /// The longest pattern starting at `at`: (end, id).
    fn longest_at(&self, text: &[u8], at: usize) -> Option<(usize, u32)> {
        let mut n = 0usize;
        let mut best = None;
        for (i, &b) in text[at..].iter().enumerate() {
            match self.kids[n].binary_search_by_key(&b, |e| e.0) {
                Ok(j) => n = self.kids[n][j].1 as usize,
                Err(_) => break,
            }
            if let Some(id) = self.value[n] {
                best = Some((at + i + 1, id));
            }
        }
        best
    }

    /// The leftmost-longest match at or after `from`.
    fn find(&self, text: &str, from: usize) -> Option<(usize, usize, u32)> {
        let b = text.as_bytes();
        let mut at = from;
        while at < b.len() {
            if self.first[b[at] as usize] {
                if let Some((end, id)) = self.longest_at(b, at) {
                    return Some((at, end, id));
                }
            }
            at += 1;
        }
        None
    }
}

pub struct Added {
    /// content -> id
    pub map: HashMap<String, u32>,
    /// id -> token
    pub by_id: HashMap<u32, AddedToken>,
    /// id -> normalized content, where normalizing changed it
    pub normalized: HashMap<u32, String>,
    pub special: std::collections::HashSet<String>,
    raw: Option<Matcher>,
    norm: Option<Matcher>,
    starts_word: Regex,
    ends_word: Regex,
}

impl Added {
    /// `AddedVocabulary::add_tokens` for the tokens of a tokenizer.json, in order. Ids come from
    /// the model's vocabulary when the content is there, else count up from its size.
    pub fn new(
        tokens: Vec<AddedToken>,
        model_id: impl Fn(&str) -> Option<u32>,
        model_size: usize,
        normalizer: Option<&Normalizer>,
    ) -> Added {
        let mut a = Added {
            map: HashMap::new(),
            by_id: HashMap::new(),
            normalized: HashMap::new(),
            special: Default::default(),
            raw: None,
            norm: None,
            starts_word: Regex::new(r"^\w").unwrap(),
            ends_word: Regex::new(r"\w$").unwrap(),
        };
        let mut next = model_size as u32;
        for t in tokens {
            if t.content.is_empty() {
                continue;
            }
            if let Some(id) = a.map.get(&t.content) {
                if a.by_id.get(id) == Some(&t) {
                    continue;
                }
            }
            let id = match a
                .map
                .get(&t.content)
                .copied()
                .or_else(|| model_id(&t.content))
            {
                Some(id) => id,
                None => {
                    next += 1;
                    next - 1
                }
            };
            if t.normalized {
                if let Some(n) = normalizer {
                    let s = n.normalize_str(&t.content);
                    if s != t.content {
                        a.normalized.insert(id, s);
                    }
                }
            }
            a.map.insert(t.content.clone(), id);
            if t.special {
                a.special.insert(t.content.clone());
            }
            a.by_id.insert(id, t);
        }
        let mut raw = Vec::new();
        let mut norm = Vec::new();
        for (id, t) in &a.by_id {
            if t.normalized {
                let p = a.normalized.get(id).unwrap_or(&t.content);
                norm.push((p.as_str(), *id));
            } else {
                raw.push((t.content.as_str(), *id));
            }
        }
        // deterministic when two tokens share a pattern: the larger id wins, as later inserts do
        raw.sort_by_key(|e| e.1);
        norm.sort_by_key(|e| e.1);
        a.raw = Matcher::new(&raw);
        a.norm = Matcher::new(&norm);
        a
    }

    /// The token string of an added id, as `simple_id_to_token` gives it.
    pub fn token(&self, id: u32) -> Option<&str> {
        let t = self.by_id.get(&id)?;
        Some(
            self.normalized
                .get(&id)
                .map_or(t.content.as_str(), String::as_str),
        )
    }

    /// `find_matches`: (start, end, Some(id)) for tokens, None for the text between.
    fn find_matches(&self, s: &str, m: &Matcher) -> Vec<(usize, usize, Option<u32>)> {
        let mut out = Vec::new();
        let mut start_offset = 0;
        let mut from = 0;
        while let Some((ms, me, id)) = m.find(s, from) {
            from = me;
            let t = &self.by_id[&id];
            let (mut start, mut stop) = (ms, me);
            if t.single_word {
                let start_space = start == 0 || !self.ends_word.is_match(&s[..start]);
                let stop_space = stop == s.len() || !self.starts_word.is_match(&s[stop..]);
                if !stop_space || !start_space {
                    continue;
                }
            }
            if t.lstrip {
                let trimmed = s[..start].trim_end_matches(char::is_whitespace).len();
                start = trimmed.max(start_offset);
            }
            if t.rstrip {
                let rest = &s[stop..];
                stop += rest.len() - rest.trim_start_matches(char::is_whitespace).len();
            }
            if start_offset < start {
                out.push((start_offset, start, None));
            }
            out.push((start, stop, Some(id)));
            start_offset = stop;
        }
        if start_offset != s.len() {
            out.push((start_offset, s.len(), None));
        }
        out
    }

    fn split_into(&self, p: &Piece, m: Option<&Matcher>, out: &mut Vec<Split>) {
        let spans = match m {
            Some(m) if !p.s.is_empty() => self.find_matches(&p.s, m),
            _ => vec![(0, p.s.len(), None)],
        };
        for (s, e, id) in spans {
            if e <= s {
                continue;
            }
            match id {
                Some(id) => out.push(Split::Token(id)),
                None => out.push(Split::Text(p.slice(s, e))),
            }
        }
    }

    /// `extract_and_normalize`: the text cut at added tokens, the rest normalized.
    pub fn extract_and_normalize(&self, normalizer: Option<&Normalizer>, text: &str) -> Vec<Split> {
        let root = Piece::new(text);
        let mut first = Vec::new();
        self.split_into(&root, self.raw.as_ref(), &mut first);
        let mut out = Vec::with_capacity(first.len());
        for sp in first {
            match sp {
                Split::Text(mut p) => {
                    if let Some(n) = normalizer {
                        n.apply(&mut p);
                    }
                    self.split_into(&p, self.norm.as_ref(), &mut out);
                }
                t => out.push(t),
            }
        }
        out
    }
}
