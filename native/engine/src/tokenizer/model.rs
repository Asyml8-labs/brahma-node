// SPDX-License-Identifier: AGPL-3.0-only
//! The models that turn one pre-tokenized word into ids: BPE, Unigram, WordPiece and WordLevel,
//! each exactly as `tokenizers` runs it.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

use serde_json::Value;

use super::{bad, get_bool, get_str, Result};

/// Words up to this many bytes are cached (as `tokenizers` does).
const CACHE_WORD: usize = 256;
const CACHE_SIZE: usize = 10_000;

struct Cache(Mutex<HashMap<String, Vec<u32>>>);

impl Cache {
    fn new() -> Cache {
        Cache(Mutex::new(HashMap::new()))
    }

    fn get(&self, w: &str) -> Option<Vec<u32>> {
        self.0.lock().ok()?.get(w).cloned()
    }

    fn put(&self, w: &str, ids: &[u32]) {
        if w.len() >= CACHE_WORD {
            return;
        }
        if let Ok(mut m) = self.0.lock() {
            if m.len() < CACHE_SIZE {
                m.insert(w.to_string(), ids.to_vec());
            }
        }
    }
}

pub struct Bpe {
    pub vocab: HashMap<String, u32>,
    vocab_r: HashMap<u32, String>,
    merges: HashMap<(u32, u32), (u32, u32)>, // pair -> (rank, new id)
    unk: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    prefix: Option<String>,
    suffix: Option<String>,
    ignore_merges: bool,
    cache: Cache,
}

pub struct Unigram {
    vocab: Vec<(String, f64)>,
    ids: HashMap<String, u32>,
    trie: Trie,
    min_score: f64,
    unk_id: Option<usize>,
    byte_fallback: bool,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

pub struct WordPiece {
    vocab: HashMap<String, u32>,
    vocab_r: HashMap<u32, String>,
    unk: String,
    prefix: String,
    max_chars: usize,
}

pub struct WordLevel {
    vocab: HashMap<String, u32>,
    vocab_r: HashMap<u32, String>,
    unk: String,
}

pub enum Model {
    Bpe(Bpe),
    Unigram(Unigram),
    WordPiece(WordPiece),
    WordLevel(WordLevel),
}

fn str_vocab(v: &Value) -> Result<HashMap<String, u32>> {
    let obj = v
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("model vocab must be an object"))?;
    obj.iter()
        .map(|(k, id)| {
            let id = id
                .as_u64()
                .filter(|&i| i <= u32::MAX as u64)
                .ok_or_else(|| bad(format!("vocab id of {k:?} is not a number")))?;
            Ok((k.clone(), id as u32))
        })
        .collect()
}

fn reverse(vocab: &HashMap<String, u32>) -> HashMap<u32, String> {
    vocab.iter().map(|(k, v)| (*v, k.clone())).collect()
}

fn opt_string(v: &Value, key: &str) -> Option<String> {
    get_str(v, key).map(str::to_string)
}

impl Model {
    pub fn from_json(v: &Value) -> Result<Model> {
        let kind = match get_str(v, "type") {
            Some(k) => k.to_string(),
            None if v.get("merges").is_some() => "BPE".into(),
            None if v.get("vocab").is_some_and(Value::is_array) => "Unigram".into(),
            None if v.get("max_input_chars_per_word").is_some() => "WordPiece".into(),
            None => "WordLevel".into(),
        };
        match kind.as_str() {
            "BPE" => Ok(Model::Bpe(Bpe::from_json(v)?)),
            "Unigram" => Ok(Model::Unigram(Unigram::from_json(v)?)),
            "WordPiece" => {
                let vocab = str_vocab(v)?;
                Ok(Model::WordPiece(WordPiece {
                    vocab_r: reverse(&vocab),
                    vocab,
                    unk: opt_string(v, "unk_token").unwrap_or_else(|| "[UNK]".into()),
                    prefix: opt_string(v, "continuing_subword_prefix")
                        .unwrap_or_else(|| "##".into()),
                    max_chars: v
                        .get("max_input_chars_per_word")
                        .and_then(Value::as_u64)
                        .unwrap_or(100) as usize,
                }))
            }
            "WordLevel" => {
                let vocab = str_vocab(v)?;
                Ok(Model::WordLevel(WordLevel {
                    vocab_r: reverse(&vocab),
                    vocab,
                    unk: opt_string(v, "unk_token").unwrap_or_else(|| "<unk>".into()),
                }))
            }
            other => Err(bad(format!("model type {other:?} is not supported"))),
        }
    }

    /// Entries in the model's vocabulary (`Model::get_vocab_size`).
    pub fn vocab_size(&self) -> usize {
        match self {
            Model::Bpe(m) => m.vocab.len(),
            Model::Unigram(m) => m.vocab.len(),
            Model::WordPiece(m) => m.vocab.len(),
            Model::WordLevel(m) => m.vocab.len(),
        }
    }

    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        match self {
            Model::Bpe(m) => m.vocab.get(t).copied(),
            Model::Unigram(m) => m.ids.get(t).copied(),
            Model::WordPiece(m) => m.vocab.get(t).copied(),
            Model::WordLevel(m) => m.vocab.get(t).copied(),
        }
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        match self {
            Model::Bpe(m) => m.vocab_r.get(&id).map(String::as_str),
            Model::Unigram(m) => m.vocab.get(id as usize).map(|e| e.0.as_str()),
            Model::WordPiece(m) => m.vocab_r.get(&id).map(String::as_str),
            Model::WordLevel(m) => m.vocab_r.get(&id).map(String::as_str),
        }
    }

    pub fn is_bpe(&self) -> bool {
        matches!(self, Model::Bpe(_))
    }

    /// The ids of one word.
    pub fn tokenize(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        match self {
            Model::Bpe(m) => m.tokenize(word, out),
            Model::Unigram(m) => m.tokenize(word, out),
            Model::WordPiece(m) => m.tokenize(word, out),
            Model::WordLevel(m) => {
                if let Some(&id) = m.vocab.get(word).or_else(|| m.vocab.get(&m.unk)) {
                    out.push(id);
                }
            }
        }
    }
}

impl Bpe {
    fn from_json(v: &Value) -> Result<Bpe> {
        if let Some(d) = v.get("dropout").and_then(Value::as_f64) {
            if d != 0.0 {
                return Err(bad(format!(
                    "BPE dropout {d} makes tokenization random; only null or 0 is supported"
                )));
            }
        }
        let vocab = str_vocab(v)?;
        let prefix = opt_string(v, "continuing_subword_prefix");
        let prefix_len = prefix.as_ref().map_or(0, String::len);
        let pairs: Vec<(String, String)> = match v.get("merges") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                let mut legacy_rank = 0;
                for m in items {
                    match m {
                        Value::String(s) => {
                            if s.starts_with("#version") {
                                continue;
                            }
                            legacy_rank += 1;
                            let parts: Vec<&str> = s.split(' ').collect();
                            if parts.len() != 2 {
                                return Err(bad(format!("bad merge on line {legacy_rank}: {s:?}")));
                            }
                            out.push((parts[0].to_string(), parts[1].to_string()));
                        }
                        Value::Array(p) if p.len() == 2 => out.push((
                            p[0].as_str()
                                .ok_or_else(|| bad("bad merge pair"))?
                                .to_string(),
                            p[1].as_str()
                                .ok_or_else(|| bad("bad merge pair"))?
                                .to_string(),
                        )),
                        _ => return Err(bad("bad merge entry")),
                    }
                }
                out
            }
            Some(_) => return Err(bad("BPE merges must be a list")),
        };
        let mut merges = HashMap::with_capacity(pairs.len());
        for (rank, (a, b)) in pairs.iter().enumerate() {
            let missing = |t: &str| bad(format!("merge token {t:?} is not in the vocabulary"));
            let ia = *vocab.get(a).ok_or_else(|| missing(a))?;
            let ib = *vocab.get(b).ok_or_else(|| missing(b))?;
            let tail = b.get(prefix_len.min(b.len())..).unwrap_or("");
            let joined = format!("{a}{tail}");
            let new = *vocab.get(&joined).ok_or_else(|| missing(&joined))?;
            merges.insert((ia, ib), (rank as u32, new));
        }
        Ok(Bpe {
            vocab_r: reverse(&vocab),
            vocab,
            merges,
            unk: opt_string(v, "unk_token"),
            fuse_unk: get_bool(v, "fuse_unk").unwrap_or(false),
            byte_fallback: get_bool(v, "byte_fallback").unwrap_or(false),
            prefix,
            suffix: opt_string(v, "end_of_word_suffix"),
            ignore_merges: get_bool(v, "ignore_merges").unwrap_or(false),
            cache: Cache::new(),
        })
    }

    fn tokenize(&self, word: &str, out: &mut Vec<u32>) {
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
                return;
            }
        }
        if let Some(ids) = self.cache.get(word) {
            out.extend_from_slice(&ids);
            return;
        }
        let ids = self.merge_word(word);
        self.cache.put(word, &ids);
        out.extend_from_slice(&ids);
    }

    /// `BPE::merge_word` + `Word::merge_all`: symbols in a linked list, merges from a heap
    /// ordered by (rank, position).
    fn merge_word(&self, w: &str) -> Vec<u32> {
        let mut syms: Vec<u32> = Vec::with_capacity(w.len());
        let mut unk: Option<u32> = None;
        let unk_id = self.unk.as_ref().and_then(|u| self.vocab.get(u).copied());
        let mut it = w.char_indices().peekable();
        let mut buf = String::new();
        while let Some((i, c)) = it.next() {
            let end = it.peek().map_or(w.len(), |&(e, _)| e);
            let piece = &w[i..end];
            buf.clear();
            if i > 0 {
                if let Some(p) = &self.prefix {
                    buf.push_str(p);
                }
            }
            buf.push_str(piece);
            if end == w.len() {
                if let Some(s) = &self.suffix {
                    buf.push_str(s);
                }
            }
            let _ = c;
            if let Some(&id) = self.vocab.get(buf.as_str()) {
                if let Some(u) = unk.take() {
                    syms.push(u);
                }
                syms.push(id);
                continue;
            }
            if self.byte_fallback {
                let bytes: Option<Vec<u32>> = buf
                    .bytes()
                    .map(|b| self.vocab.get(&format!("<0x{b:02X}>")).copied())
                    .collect();
                if let Some(bytes) = bytes {
                    // as `tokenizers`: a pending unk stays pending across byte tokens
                    syms.extend(bytes);
                    continue;
                }
            }
            if let Some(u) = unk_id {
                match unk {
                    Some(_) if self.fuse_unk => {}
                    Some(prev) => {
                        syms.push(prev);
                        unk = Some(u);
                    }
                    None => unk = Some(u),
                }
            }
        }
        if let Some(u) = unk {
            syms.push(u);
        }
        if syms.len() < 2 || self.merges.is_empty() {
            return syms;
        }
        let n = syms.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (1..=n as isize)
            .map(|i| if i == n as isize { -1 } else { i })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&(rank, new)) = self.merges.get(&(syms[i], syms[i + 1])) {
                heap.push(Reverse((rank, i, new)));
            }
        }
        while let Some(Reverse((_, pos, new))) = heap.pop() {
            if !alive[pos] || next[pos] < 0 {
                continue;
            }
            let right = next[pos] as usize;
            match self.merges.get(&(syms[pos], syms[right])) {
                Some(&(_, id)) if id == new => {}
                _ => continue,
            }
            syms[pos] = new;
            alive[right] = false;
            next[pos] = next[right];
            if next[right] >= 0 {
                prev[next[right] as usize] = pos as isize;
            }
            if prev[pos] >= 0 {
                let p = prev[pos] as usize;
                if let Some(&(rank, id)) = self.merges.get(&(syms[p], syms[pos])) {
                    heap.push(Reverse((rank, p, id)));
                }
            }
            if next[pos] >= 0 {
                let nx = next[pos] as usize;
                if let Some(&(rank, id)) = self.merges.get(&(syms[pos], syms[nx])) {
                    heap.push(Reverse((rank, pos, id)));
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut i = 0isize;
        while i >= 0 {
            out.push(syms[i as usize]);
            i = next[i as usize];
        }
        out
    }
}

/// A byte trie for common-prefix search, children kept as sorted edge lists.
struct Trie {
    // node -> (first edge, edge count); edges are (byte, child)
    nodes: Vec<(u32, u32)>,
    edges: Vec<(u8, u32)>,
    leaf: Vec<bool>,
}

impl Trie {
    fn build(keys: &[&[u8]]) -> Trie {
        // a plain trie first, then flattened
        let mut kids: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut leaf = vec![false];
        for k in keys {
            let mut n = 0usize;
            for &b in k.iter() {
                let found = match kids[n].binary_search_by_key(&b, |e| e.0) {
                    Ok(i) => kids[n][i].1 as usize,
                    Err(i) => {
                        let id = kids.len();
                        kids.push(Vec::new());
                        leaf.push(false);
                        kids[n].insert(i, (b, id as u32));
                        id
                    }
                };
                n = found;
            }
            leaf[n] = true;
        }
        let mut nodes = Vec::with_capacity(kids.len());
        let mut edges = Vec::new();
        for k in kids {
            nodes.push((edges.len() as u32, k.len() as u32));
            edges.extend(k);
        }
        Trie { nodes, edges, leaf }
    }

    /// Byte lengths of the keys that are prefixes of `text`, shortest first.
    fn prefixes(&self, text: &[u8], out: &mut Vec<usize>) {
        out.clear();
        let mut n = 0usize;
        for (i, &b) in text.iter().enumerate() {
            let (start, len) = self.nodes[n];
            let kids = &self.edges[start as usize..(start + len) as usize];
            match kids.binary_search_by_key(&b, |e| e.0) {
                Ok(j) => n = kids[j].1 as usize,
                Err(_) => return,
            }
            if self.leaf[n] {
                out.push(i + 1);
            }
        }
    }
}

/// Unknown pieces score this far below the lowest piece.
const UNK_PENALTY: f64 = 10.0;

impl Unigram {
    fn from_json(v: &Value) -> Result<Unigram> {
        let items = v
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("Unigram vocab must be a list"))?;
        let mut vocab = Vec::with_capacity(items.len());
        for it in items {
            let pair = it.as_array().filter(|p| p.len() == 2);
            let (Some(t), Some(s)) = (
                pair.and_then(|p| p[0].as_str()),
                pair.and_then(|p| p[1].as_f64()),
            ) else {
                return Err(bad("Unigram vocab entries must be [piece, score]"));
            };
            vocab.push((t.to_string(), s));
        }
        let unk_id = v.get("unk_id").and_then(Value::as_u64).map(|u| u as usize);
        if let Some(u) = unk_id {
            if vocab.is_empty() {
                return Err(bad("Unigram vocabulary is empty"));
            }
            if u >= vocab.len() {
                return Err(bad("Unigram unk_id is not in the vocabulary"));
            }
        }
        Ok(Unigram::new(
            vocab,
            unk_id,
            get_bool(v, "byte_fallback").unwrap_or(false),
        ))
    }

    pub fn new(vocab: Vec<(String, f64)>, unk_id: Option<usize>, byte_fallback: bool) -> Unigram {
        let mut ids = HashMap::with_capacity(vocab.len());
        let mut min_score = f64::INFINITY;
        for (i, (t, s)) in vocab.iter().enumerate() {
            ids.insert(t.clone(), i as u32);
            if *s < min_score {
                min_score = *s;
            }
        }
        let keys: Vec<&[u8]> = vocab.iter().map(|(t, _)| t.as_bytes()).collect();
        let trie = Trie::build(&keys);
        Unigram {
            vocab,
            ids,
            trie,
            min_score,
            unk_id,
            byte_fallback,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// The best segmentation of `s` (`encode_optimized`), unknown runs fused.
    fn encode<'a>(&self, s: &'a str) -> Vec<&'a str> {
        #[derive(Clone)]
        struct Node {
            id: usize,
            score: f64,
            start: Option<usize>,
        }
        let size = s.len();
        let unk_score = self.min_score - UNK_PENALTY;
        let mut best = vec![
            Node {
                id: 0,
                score: 0.0,
                start: None
            };
            size + 1
        ];
        let bytes = s.as_bytes();
        let mut lens = Vec::new();
        let mut at = 0;
        while at < size {
            let here = best[at].score;
            let mblen = s[at..].chars().next().unwrap().len_utf8();
            let mut single = false;
            self.trie.prefixes(&bytes[at..], &mut lens);
            for &len in &lens {
                let key = &s[at..at + len];
                let id = self.ids[key] as usize;
                let cand = self.vocab[id].1 + here;
                let t = &mut best[at + len];
                if t.start.is_none() || cand > t.score {
                    t.score = cand;
                    t.start = Some(at);
                    t.id = id;
                }
                if len == mblen {
                    single = true;
                }
            }
            if !single {
                let t = &mut best[at + mblen];
                let cand = unk_score + here;
                if t.start.is_none() || cand > t.score {
                    t.score = cand;
                    t.start = Some(at);
                    // without an unk id `tokenizers` fails the whole encode; the run is dropped
                    t.id = self.unk_id.unwrap_or(usize::MAX);
                }
            }
            at += mblen;
        }
        let mut out = Vec::new();
        let mut end = size;
        let mut unk_end: Option<usize> = None;
        while end > 0 {
            let n = &best[end];
            let start = n.start.unwrap();
            let is_unk = Some(n.id) == self.unk_id || n.id == usize::MAX;
            if is_unk {
                if unk_end.is_none() {
                    unk_end = Some(end);
                }
            } else {
                if let Some(ue) = unk_end.take() {
                    out.push(&s[end..ue]);
                }
                out.push(&s[start..end]);
            }
            end = start;
        }
        if let Some(ue) = unk_end {
            out.push(&s[0..ue]);
        }
        out.reverse();
        out
    }

    fn tokenize(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(ids) = self.cache.lock().ok().and_then(|c| c.get(word).cloned()) {
            out.extend(ids);
            return;
        }
        let mut ids = Vec::new();
        for piece in self.encode(word) {
            if let Some(&id) = self.ids.get(piece) {
                ids.push(id);
                continue;
            }
            if self.byte_fallback {
                let bytes: Option<Vec<u32>> = piece
                    .bytes()
                    .map(|b| self.ids.get(&format!("<0x{b:02X}>")).copied())
                    .collect();
                if let Some(b) = bytes {
                    ids.extend(b);
                    continue;
                }
            }
            if let Some(u) = self.unk_id {
                ids.push(u as u32);
            }
        }
        if word.len() < CACHE_WORD {
            if let Ok(mut c) = self.cache.lock() {
                if c.len() < CACHE_SIZE {
                    c.insert(word.to_string(), ids.clone());
                }
            }
        }
        out.extend(ids);
    }
}

impl WordPiece {
    fn tokenize(&self, word: &str, out: &mut Vec<u32>) {
        let unk = || self.vocab.get(&self.unk).copied();
        if word.chars().count() > self.max_chars {
            out.extend(unk());
            return;
        }
        let mut subs = Vec::new();
        let mut start = 0;
        while start < word.len() {
            let mut end = word.len();
            let mut found = None;
            while start < end {
                let sub = if start > 0 {
                    format!("{}{}", self.prefix, &word[start..end])
                } else {
                    word[start..end].to_string()
                };
                if let Some(&id) = self.vocab.get(&sub) {
                    found = Some(id);
                    break;
                }
                end -= sub.chars().next_back().map_or(1, char::len_utf8);
            }
            match found {
                Some(id) => subs.push(id),
                None => {
                    out.extend(unk());
                    return;
                }
            }
            start = end;
        }
        out.extend(subs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trie_prefixes() {
        let t = Trie::build(&[b"a", b"ab", b"abc", b"b"]);
        let mut v = Vec::new();
        t.prefixes(b"abd", &mut v);
        assert_eq!(v, [1, 2]);
    }
}
