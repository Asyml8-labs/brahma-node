// SPDX-License-Identifier: AGPL-3.0-only
//! Speech to text with Whisper, everything but the network itself: the 30-second windows of a
//! long recording, the search for each window's words, and joining the windows where they overlap.
//! It follows what transformers' speech pipeline does with chunk_length_s=30.

use std::cmp::Ordering;
use std::path::Path;

use brahma_engine::tokenizer::Tokenizer;
use serde::Deserialize;

use crate::mel::{LogMel, WINDOW};

/// Why a recording was not transcribed.
pub type Result<T> = std::result::Result<T, String>;

/// Each window shares this much with the one before it (5 s on each side of the join).
const OVERLAP: usize = WINDOW / 3;
/// Word sequences kept at each step of the search.
const BEAMS: usize = 5;

/// The Whisper network.
pub trait Network {
    /// The encoder's reading of one window.
    type Heard;
    /// The decoder's state after the tokens so far, one row for each sequence.
    type Cache;

    /// `mel` is LogMel::features' output.
    fn encode(&self, mel: &[f32]) -> Result<Self::Heard>;

    /// Runs the decoder over a new sequence: the logits after its last token.
    fn start(&self, tokens: &[u32], heard: &Self::Heard) -> Result<(Vec<f32>, Self::Cache)>;

    /// Adds one token to each sequence: `next` holds the row of `cache` it continues and the
    /// token. Gives the logits of each sequence, one after the other.
    fn step(
        &self,
        next: &[(usize, u32)],
        heard: &Self::Heard,
        cache: Self::Cache,
    ) -> Result<(Vec<f32>, Self::Cache)>;
}

/// The parts of generation_config.json that are used.
#[derive(Debug, Clone, Deserialize)]
struct Config {
    decoder_start_token_id: u32,
    eos_token_id: u32,
    no_timestamps_token_id: u32,
    max_length: usize,
    suppress_tokens: Vec<u32>,
    begin_suppress_tokens: Vec<u32>,
    lang_to_id: std::collections::HashMap<String, u32>,
    task_to_id: std::collections::HashMap<String, u32>,
}

pub struct Transcriber<N> {
    network: N,
    mel: LogMel,
    config: Config,
    transcribe: u32,
    tokenizer: Tokenizer,
}

/// A sequence of the search: its words so far and the log-probability of them all.
#[derive(Debug, Clone)]
struct Beam {
    words: Vec<u32>,
    score: f32,
}

fn best_first(a: f32, b: f32) -> Ordering {
    b.total_cmp(&a)
}

impl<N: Network> Transcriber<N> {
    /// `dir` holds generation_config.json, tokenizer.json and tokenizer_config.json.
    pub fn new(network: N, dir: &Path) -> Result<Transcriber<N>> {
        let path = dir.join("generation_config.json");
        let config: Config = std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let transcribe = *config
            .task_to_id
            .get("transcribe")
            .ok_or("generation_config.json has no transcribe task")?;
        let tokenizer = Tokenizer::from_dir(dir).map_err(|e| e.to_string())?;
        Ok(Transcriber {
            network,
            mel: LogMel::new(),
            config,
            transcribe,
            tokenizer,
        })
    }

    /// The words of a recording: mono samples at audio::SAMPLE_RATE.
    pub fn text(&self, samples: &[f32]) -> Result<String> {
        let mut joined = Joined::default();
        let mut rest = samples;
        while !rest.is_empty() {
            joined.add(self.window(&rest[..rest.len().min(WINDOW)])?);
            if rest.len() <= WINDOW {
                break;
            }
            rest = &rest[WINDOW - OVERLAP..];
        }
        let text = self.tokenizer.decode(&joined.finish(), false);
        Ok(text.trim().to_string())
    }

    /// The word tokens of one window.
    fn window(&self, samples: &[f32]) -> Result<Vec<u32>> {
        let c = &self.config;
        let heard = self.network.encode(&self.mel.features(samples))?;
        let (logits, _) = self.network.start(&[c.decoder_start_token_id], &heard)?;
        let language = c
            .lang_to_id
            .values()
            .copied()
            .filter(|&id| (id as usize) < logits.len())
            .min_by(|&a, &b| best_first(logits[a as usize], logits[b as usize]).then(a.cmp(&b)))
            .ok_or("the speech model knows no language")?;
        let prompt = [
            c.decoder_start_token_id,
            language,
            self.transcribe,
            c.no_timestamps_token_id,
        ];
        let mut words = self.search(&prompt, &heard)?;
        // Every token from the end-of-text token up is a marker, not a word.
        words.retain(|&w| w < c.eos_token_id);
        // Whisper writes music and noise as rows of dots.
        let text = self.tokenizer.decode(&words, false);
        if !text.contains(char::is_alphanumeric) {
            words.clear();
        }
        Ok(words)
    }

    /// Beam search: the most probable sequence after `prompt` for its length.
    fn search(&self, prompt: &[u32], heard: &N::Heard) -> Result<Vec<u32>> {
        let room = self.config.max_length.saturating_sub(prompt.len());
        let mut running = vec![Beam {
            words: Vec::new(),
            score: 0.0,
        }];
        let mut finished: Vec<Beam> = Vec::new();
        let (mut logits, mut cache) = self.network.start(prompt, heard)?;
        for made in 1..=room {
            let ahead = self.continuations(&running, &logits)?;
            let mut next = Vec::with_capacity(BEAMS);
            let mut beams = Vec::with_capacity(BEAMS);
            for (rank, &(row, token, score)) in ahead.iter().enumerate() {
                let ends = token == self.config.eos_token_id;
                let mut words = running[row].words.clone();
                words.push(token);
                if (ends || made == room) && rank < BEAMS {
                    finished.push(Beam {
                        words,
                        score: score / made as f32,
                    });
                } else if !ends && next.len() < BEAMS {
                    next.push((row, token));
                    beams.push(Beam { words, score });
                }
            }
            finished.sort_by(|a, b| best_first(a.score, b.score));
            finished.truncate(BEAMS);
            // Until enough have ended and none still running is better for its length.
            let hopeful = beams.first().is_some_and(|b| {
                finished.len() < BEAMS || b.score / made as f32 > finished[BEAMS - 1].score
            });
            if !hopeful || made == room {
                break;
            }
            running = beams;
            (logits, cache) = self.network.step(&next, heard, cache)?;
        }
        Ok(finished
            .into_iter()
            .next()
            .map_or(Vec::new(), |best| best.words))
    }

    /// The most probable ways to go on from `running`, best first: (row, token, log-probability
    /// of the whole). Twice BEAMS of them, so enough are left when some end.
    fn continuations(&self, running: &[Beam], logits: &[f32]) -> Result<Vec<(usize, u32, f32)>> {
        let c = &self.config;
        let vocab = logits.len() / running.len();
        if vocab == 0 || logits.len() != vocab * running.len() {
            return Err("the speech model gave no result".into());
        }
        let mut best: Vec<(usize, u32, f32)> = Vec::with_capacity(2 * BEAMS + 1);
        for (row, (beam, logits)) in running.iter().zip(logits.chunks_exact(vocab)).enumerate() {
            let top = logits.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = logits.iter().map(|&v| f64::from(v - top).exp()).sum();
            let whole = top + sum.ln() as f32;
            for (token, &logit) in logits.iter().enumerate() {
                let score = logit - whole + beam.score;
                let full = best.len() == 2 * BEAMS;
                if full && score <= best[best.len() - 1].2 || score.is_nan() {
                    continue;
                }
                let token = token as u32;
                if c.suppress_tokens.contains(&token)
                    || beam.words.is_empty() && c.begin_suppress_tokens.contains(&token)
                {
                    continue;
                }
                let at = best.partition_point(|b| b.2 >= score);
                best.insert(at, (row, token, score));
                best.truncate(2 * BEAMS);
            }
        }
        Ok(best)
    }
}

/// The windows' words, joined where neighbours say the same.
#[derive(Default)]
struct Joined {
    done: Vec<u32>,
    /// The last window's words, whose end the next window may correct.
    open: Vec<u32>,
}

impl Joined {
    /// Slides the new words along the open ones and joins at the middle of the best match: the
    /// share of words that agree, with a little more for a longer stretch.
    fn add(&mut self, words: Vec<u32>) {
        if words.is_empty() {
            return;
        }
        let (left, right) = (&self.open, &words);
        let (mut best, mut join) = (0.0, (left.len(), 0));
        for i in 1..left.len() + right.len() {
            let l = left.len().saturating_sub(i)..left.len().min(left.len() + right.len() - i);
            let r = i.saturating_sub(left.len())..right.len().min(i);
            let same = left[l.clone()]
                .iter()
                .zip(&right[r.clone()])
                .filter(|(a, b)| a == b)
                .count();
            let score = same as f64 / i as f64 + i as f64 / 10_000.0;
            if same > 1 && score > best {
                best = score;
                join = ((l.start + l.end) / 2, (r.start + r.end) / 2);
            }
        }
        self.open.truncate(join.0);
        self.done.append(&mut self.open);
        self.open.extend_from_slice(&words[join.1..]);
    }

    fn finish(mut self) -> Vec<u32> {
        self.done.append(&mut self.open);
        self.done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Scores that depend on every token of a sequence, as testdata/transcribe/make.py makes them,
    /// and a cache that is the sequences themselves, so a mixed-up row shows.
    #[derive(Default)]
    struct Script {
        seed: u64,
        /// What each window says; the scripted scores when empty.
        says: Vec<Vec<u32>>,
        encoded: RefCell<usize>,
        prompts: RefCell<Vec<Vec<u32>>>,
    }

    const VOCAB: u32 = 16;
    const EOS: u32 = 10;

    impl Script {
        fn scores(&self, tokens: &[u32], window: usize) -> Vec<f32> {
            if let Some(words) = self.says.get(window) {
                let next = match tokens.len() {
                    1 => 13,
                    n => words.get(n - 4).copied().unwrap_or(EOS),
                };
                return (0..VOCAB)
                    .map(|t| if t == next { 20.0 } else { 0.0 })
                    .collect();
            }
            let h = tokens
                .iter()
                .fold(self.seed, |h, &t| (h * 31 + u64::from(t) + 1) % 1_000_003);
            (0..u64::from(VOCAB))
                .map(|t| ((h * (t + 7) * 2_654_435 % 10_007) as f64 / 10_007.0 * 6.0) as f32)
                .collect()
        }
    }

    impl Network for Script {
        type Heard = usize;
        type Cache = Vec<Vec<u32>>;

        fn encode(&self, mel: &[f32]) -> Result<usize> {
            assert_eq!(mel.len(), crate::mel::BANDS * crate::mel::FRAMES);
            Ok(self.encoded.replace_with(|n| *n + 1))
        }

        fn start(&self, tokens: &[u32], heard: &usize) -> Result<(Vec<f32>, Self::Cache)> {
            self.prompts.borrow_mut().push(tokens.to_vec());
            Ok((self.scores(tokens, *heard), vec![tokens.to_vec()]))
        }

        fn step(
            &self,
            next: &[(usize, u32)],
            heard: &usize,
            cache: Self::Cache,
        ) -> Result<(Vec<f32>, Self::Cache)> {
            let rows: Vec<Vec<u32>> = next
                .iter()
                .map(|&(row, token)| [cache[row].as_slice(), &[token]].concat())
                .collect();
            Ok((
                rows.iter().flat_map(|r| self.scores(r, *heard)).collect(),
                rows,
            ))
        }
    }

    /// Nine words, a to i, and a dot, then the markers: end, start, en, fr, transcribe, no timestamps.
    fn transcriber(script: Script) -> Transcriber<Script> {
        let dir = tempfile::tempdir().unwrap();
        let vocab: serde_json::Map<String, serde_json::Value> = ('a'..='i')
            .chain(['.'])
            .enumerate()
            .map(|(i, c)| (format!("\u{120}{c}"), i.into()))
            .collect();
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "added_tokens": (EOS..VOCAB)
                .map(|id| serde_json::json!({"id": id, "content": format!("<|{id}|>"), "special": true}))
                .collect::<Vec<_>>(),
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        });
        let config = serde_json::json!({
            "decoder_start_token_id": 11, "eos_token_id": EOS, "no_timestamps_token_id": 15,
            "max_length": 24, "suppress_tokens": [3], "begin_suppress_tokens": [5, EOS],
            "lang_to_id": {"<|en|>": 12, "<|fr|>": 13},
            "task_to_id": {"transcribe": 14},
        });
        for (name, json) in [
            ("tokenizer.json", tokenizer),
            ("generation_config.json", config),
        ] {
            std::fs::write(dir.path().join(name), json.to_string()).unwrap();
        }
        Transcriber::new(script, dir.path()).unwrap()
    }

    /// What transformers gave for the same scores and windows.
    fn python() -> serde_json::Value {
        serde_json::from_str(include_str!("../testdata/transcribe/python.json")).unwrap()
    }

    fn words(v: &serde_json::Value) -> Vec<u32> {
        serde_json::from_value(v.clone()).unwrap()
    }

    #[test]
    fn the_search_picks_what_transformers_picks() {
        for case in python()["beams"].as_array().unwrap() {
            let t = transcriber(Script {
                seed: case["seed"].as_u64().unwrap(),
                ..Script::default()
            });
            let mut got = t.search(&[11, 12, 14, 15], &0).unwrap();
            got.retain(|&w| w < EOS);
            assert_eq!(got, words(&case["words"]), "seed {}", case["seed"]);
        }
    }

    #[test]
    fn windows_join_as_transformers_joins_them() {
        for case in python()["joins"].as_array().unwrap() {
            let mut joined = Joined::default();
            for w in case["windows"].as_array().unwrap() {
                joined.add(words(w));
            }
            assert_eq!(joined.finish(), words(&case["words"]), "{case}");
        }
    }

    #[test]
    fn a_long_recording_is_heard_in_overlapping_windows() {
        let t = transcriber(Script {
            says: vec![vec![0, 1, 2, 4], vec![2, 4, 6, 7], vec![6, 7, 8]],
            ..Script::default()
        });
        // 30 s, then 20 s more for each further window.
        let text = t.text(&vec![0.0; WINDOW + 2 * (WINDOW - OVERLAP)]).unwrap();
        assert_eq!(text, "a b c e g h i");
        assert_eq!(*t.network.encoded.borrow(), 3);
        let prompts = t.network.prompts.borrow();
        assert_eq!(prompts[..2], [vec![11], vec![11, 13, 14, 15]]);
    }

    #[test]
    fn nothing_said_is_no_text() {
        let t = transcriber(Script {
            says: vec![vec![]],
            ..Script::default()
        });
        assert_eq!(t.text(&[]).unwrap(), "");
        assert_eq!(*t.network.encoded.borrow(), 0);
    }

    #[test]
    fn a_window_of_dots_is_not_speech() {
        const DOT: u32 = 9;
        let t = transcriber(Script {
            says: vec![vec![0, 1, DOT], vec![DOT; 8], vec![6, 7, DOT]],
            ..Script::default()
        });
        let text = t.text(&vec![0.0; WINDOW + 2 * (WINDOW - OVERLAP)]).unwrap();
        assert_eq!(text, "a b . g h .");
        let t = transcriber(Script {
            says: vec![vec![DOT; 8]],
            ..Script::default()
        });
        assert_eq!(t.text(&[0.0; 16]).unwrap(), "");
    }
}
