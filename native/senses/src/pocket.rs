// SPDX-License-Identifier: AGPL-3.0-only
//! Pocket TTS, Kyutai's 100M-parameter English voice (github.com/kyutai-labs/pocket-tts), as
//! ONNX graphs. A language model reads the text after a stored recording of the voice and emits
//! one 32-number latent per 80 ms, each made from noise by a small flow network; the Mimi decoder
//! turns the latents into 24 kHz sound. The text rules and constants are those of the reference
//! package, pocket-tts 4.0.1.

use brahma_onnx::{Options, Session, Tensor, Type};
use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use crate::tts::Speech;
use crate::wording::spoken;

/// The model's folder under BRAHMA_HOME/models.
pub const DIR: &str = "tts-pocket";
pub const NAME: &str = "Pocket TTS";
pub const LICENSE: &str = "CC-BY-4.0";
pub const ATTRIBUTION: &str = "Pocket TTS by Kyutai, CC BY 4.0; ONNX export by KevinAHM; \
     voice Alba by Alba MacKenna, CC BY 4.0; voice Marius from Kyutai's voice donations, CC0";

/// A voice's id, which is its file's name, and the name people see.
pub const VOICES: &[(&str, &str)] = &[("alba", "Alba"), ("marius", "Marius")];

/// A file of the model: where it goes under `DIR`, and where it comes from on Hugging Face.
pub struct File {
    pub to: &'static str,
    pub hub: &'static str,
    pub revision: &'static str,
    pub from: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

const ONNX: &str = "KevinAHM/pocket-tts-onnx";
const ONNX_REVISION: &str = "58a6d00cf13d239b6748cb0769f35c580a8f606c";
const KYUTAI: &str = "kyutai/pocket-tts-without-voice-cloning";
const KYUTAI_REVISION: &str = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739";

pub const FILES: &[File] = &[
    File {
        to: "flow_lm_main_int8.onnx",
        hub: ONNX,
        revision: ONNX_REVISION,
        from: "onnx/english_2026-04/flow_lm_main_int8.onnx",
        size: 76_341_079,
        sha256: "f9bd8106b79a0192c1c43399ab938fb24900a95c1c599870d75a884e99000116",
    },
    File {
        to: "flow_lm_flow_int8.onnx",
        hub: ONNX,
        revision: ONNX_REVISION,
        from: "onnx/english_2026-04/flow_lm_flow_int8.onnx",
        size: 9_962_530,
        sha256: "3dd781ee5abee9e195320bf0106bebd6372a852b3b36352524ee78b40554635d",
    },
    File {
        to: "mimi_decoder_int8.onnx",
        hub: ONNX,
        revision: ONNX_REVISION,
        from: "onnx/english_2026-04/mimi_decoder_int8.onnx",
        size: 22_684_077,
        sha256: "3630450a3297a101792a6ac66619ebc70ab916b265e6220c2afaef8b1673f925",
    },
    File {
        to: "text_conditioner.onnx",
        hub: ONNX,
        revision: ONNX_REVISION,
        from: "onnx/english_2026-04/text_conditioner.onnx",
        size: 16_388_344,
        sha256: "4ecee995fb69f85c7a7493d11f7b5ee15d9950facc7ab3f5c9c49ef1e03847bb",
    },
    File {
        to: "LICENSE",
        hub: ONNX,
        revision: ONNX_REVISION,
        from: "onnx/LICENSE",
        size: 18_655,
        sha256: "fe7b4ce83b8381cc5b216bbb4af73c570688d1b819c73bbaed8ca401f4677cd6",
    },
    File {
        to: "tokenizer.json",
        hub: KYUTAI,
        revision: KYUTAI_REVISION,
        from: "languages/english_2026-04/tokenizer.json",
        size: 245_020,
        sha256: "f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687",
    },
    File {
        to: "alba.safetensors",
        hub: KYUTAI,
        revision: KYUTAI_REVISION,
        from: "languages/english_2026-04/embeddings/alba.safetensors",
        size: 6_244_152,
        sha256: "1b704240aa9da36ab32ac05c46a8a9172031c82bc07dbab9df834f0063b24985",
    },
    File {
        to: "marius.safetensors",
        hub: KYUTAI,
        revision: KYUTAI_REVISION,
        from: "languages/english_2026-04/embeddings/marius.safetensors",
        size: 6_244_152,
        sha256: "e919b89ed4f621728f925071b9a26f249dc716fe5b795df4c4e99d2fe1a3d8de",
    },
];

const SAMPLE_RATE: u32 = 24_000;
const LATENT: usize = 32;
const FRAMES_PER_SECOND: f64 = 12.5;
/// The noise's variance.
const TEMPERATURE: f32 = 0.3;
/// The model says it is done when its end logit passes this, but never in the first frames.
const EOS_LOGIT: f32 = -4.0;
const FRAMES_BEFORE_EOS: usize = 6;
/// The model learned from single sentences: longer text is cut into chunks of this many tokens.
const CHUNK_TOKENS: usize = 50;
/// Latents the decoder takes at once. Its attention cache holds 62 and looks back over 16.
const DECODE_FRAMES: usize = 12;

pub struct PocketSpeech {
    pub samples: Vec<f32>,
    pub sr: u32,
}

pub struct Pocket {
    text: Session,
    main: Session,
    flow: Session,
    mimi: Session,
    /// The names of `main`'s and `mimi`'s state, in and out.
    main_state: State,
    mimi_state: State,
    /// Positions `main`'s cache holds: the voice, the text and the speech.
    cache: usize,
    tokenizer: Tokenizer,
    voices: HashMap<&'static str, Voice>,
}

impl Pocket {
    /// The model in the folder `dir`, whose graphs run on `threads` threads (0 for the default).
    pub fn open(dir: &Path, threads: usize) -> Result<Pocket, String> {
        let opt = Options { threads };
        let open = |f: &str| Session::open(&dir.join(f), &opt).map_err(String::from);
        let main = open("flow_lm_main_int8.onnx")?;
        let mimi = open("mimi_decoder_int8.onnx")?;
        let (main_state, mimi_state) = (State::of(&main)?, State::of(&mimi)?);
        let cache = main_state
            .ports
            .iter()
            .find_map(|p| (p.shape.len() == 5).then(|| p.shape[2] as usize))
            .ok_or("Pocket TTS: the language model has no attention cache")?;
        let mut voices = HashMap::new();
        for (id, _) in VOICES {
            voices.insert(*id, Voice::read(&dir.join(format!("{id}.safetensors")))?);
        }
        Ok(Pocket {
            text: open("text_conditioner.onnx")?,
            flow: open("flow_lm_flow_int8.onnx")?,
            tokenizer: Tokenizer::read(&dir.join("tokenizer.json"))?,
            main,
            mimi,
            main_state,
            mimi_state,
            cache,
            voices,
        })
    }

    /// Runs every graph once, so the first reply doesn't wait for their set-up.
    pub fn warm(&self) -> Result<(), String> {
        self.synthesize("Hi.", VOICES[0].0).map(drop)
    }

    /// `text` in the voice `voice`, one of `VOICES`.
    pub fn synthesize(&self, text: &str, voice: &str) -> Result<PocketSpeech, String> {
        let mut noise = Noise::new();
        self.synthesize_from(&spoken(text), voice, &mut |x| {
            x.fill_with(|| noise.normal())
        })
    }

    /// `synthesize`, with how it went.
    pub fn speak(&self, text: &str, voice: &str) -> Result<Speech, String> {
        let t = Instant::now();
        let r = self.synthesize(text, voice)?;
        Ok(Speech::new(r.samples, r.sr, t.elapsed(), NAME, voice))
    }

    /// `synthesize` with the standard normal noise that `noise` writes, 32 numbers a frame. The
    /// same noise gives the same speech.
    pub fn synthesize_from(
        &self,
        text: &str,
        voice: &str,
        noise: &mut dyn FnMut(&mut [f32]),
    ) -> Result<PocketSpeech, String> {
        let voice = self
            .voices
            .get(voice)
            .ok_or_else(|| format!("Pocket TTS has no voice {voice:?}"))?;
        // What the cache holds past the voice: n tokens and the frames allowed for them
        let room = self.cache.saturating_sub(voice.len);
        let most = (1..room).take_while(|n| n + frames_for(*n) <= room).count();
        let mut samples = Vec::new();
        for chunk in self.tokenizer.chunks(text, most)? {
            let latents = self.latents(&chunk, voice, noise)?;
            self.decode(&latents, &mut samples)?;
        }
        Ok(PocketSpeech {
            samples,
            sr: SAMPLE_RATE,
        })
    }

    /// The speech latents of one chunk, as the decoder wants them.
    fn latents(
        &self,
        chunk: &Chunk,
        voice: &Voice,
        noise: &mut dyn FnMut(&mut [f32]),
    ) -> Result<Vec<f32>, String> {
        let n = chunk.tokens.len();
        let ids = Tensor::new(&[1, n as i64], chunk.tokens.clone())?;
        let text = one(self.text.run(&[("token_ids", &ids)], &[])?)?;
        let none = Tensor::new(&[1, 0, LATENT as i64], Vec::<f32>::new())?;
        let mut state = self.main_state.start(Some(voice))?;
        let step = |sequence: &Tensor, text: &Tensor, state: &mut Vec<Tensor>| {
            let first = [("sequence", sequence), ("text_embeddings", text)];
            self.main_state.run(&self.main, &first, state)
        };
        step(&none, &text, &mut state)?;

        let no_text = Tensor::new(&[1, 0, text.shape()[2]], Vec::<f32>::new())?;
        let (s, t) = (
            Tensor::new(&[1, 1], vec![0f32])?,
            Tensor::new(&[1, 1], vec![1f32])?,
        );
        // Not-a-number stands for the start of speech
        let mut last = vec![f32::NAN; LATENT];
        let (mut out, mut end) = (Vec::new(), None);
        for frame in 0..frames_for(n) {
            let sequence = Tensor::new(&[1, 1, LATENT as i64], last)?;
            let mut r = step(&sequence, &no_text, &mut state)?.into_iter();
            let (condition, eos) = (r.next().ok_or(SHORT)?, r.next().ok_or(SHORT)?);
            if end.is_none() && frame >= FRAMES_BEFORE_EOS && eos.data::<f32>()?[0] > EOS_LOGIT {
                end = Some(frame + chunk.tail);
            }
            if end.is_some_and(|e| frame >= e) {
                return Ok(out);
            }
            // One step of the flow, from noise at time 0 to the latent at time 1
            let mut x = vec![0f32; LATENT];
            noise(&mut x);
            x.iter_mut().for_each(|v| *v *= TEMPERATURE.sqrt());
            let from = Tensor::new(&[1, LATENT as i64], x)?;
            let inputs = [("c", &condition), ("s", &s), ("t", &t), ("x", &from)];
            let flow = one(self.flow.run(&inputs, &[])?)?;
            last = from
                .data::<f32>()?
                .iter()
                .zip(flow.data::<f32>()?)
                .map(|(a, b)| a + b)
                .collect();
            out.extend_from_slice(&last);
        }
        log::warn!("Pocket TTS did not finish a sentence of {n} tokens in the time it had");
        Ok(out)
    }

    /// Appends the sound of `latents` to `samples`.
    fn decode(&self, latents: &[f32], samples: &mut Vec<f32>) -> Result<(), String> {
        let start = samples.len();
        let mut state = self.mimi_state.start(None)?;
        for part in latents.chunks(DECODE_FRAMES * LATENT) {
            let shape = [1, (part.len() / LATENT) as i64, LATENT as i64];
            let latent = Tensor::new(&shape, part.to_vec())?;
            let audio =
                one(self
                    .mimi_state
                    .run(&self.mimi, &[("latent", &latent)], &mut state)?)?;
            samples.extend_from_slice(audio.data::<f32>()?);
        }
        // A fresh decoder starts with a click: fade the first 5 ms in
        let fade = SAMPLE_RATE as usize / 200;
        for (i, x) in samples[start..].iter_mut().take(fade).enumerate() {
            *x *= i as f32 / (fade - 1) as f32;
        }
        Ok(())
    }
}

const SHORT: &str = "Pocket TTS: a graph returned too few outputs";

fn one(out: Vec<Tensor>) -> Result<Tensor, String> {
    out.into_iter().next().ok_or_else(|| SHORT.into())
}

/// The most frames `tokens` tokens of text may take: 3 tokens a second, and 2 seconds more.
fn frames_for(tokens: usize) -> usize {
    ((tokens as f64 / 3.0 + 2.0) * FRAMES_PER_SECOND).ceil() as usize
}

// -- state ---------------------------------------------------------------------------------

/// The state a graph takes as `state_N` and returns as `out_state_N`.
struct State {
    ports: Vec<brahma_onnx::Port>,
    /// The graph's outputs, its results before its state.
    outputs: Vec<String>,
}

impl State {
    fn of(s: &Session) -> Result<State, String> {
        let ports: Vec<_> = s
            .inputs()
            .iter()
            .filter(|p| p.name.starts_with("state_"))
            .cloned()
            .collect();
        let is_state = |n: &str| n.starts_with("out_state_");
        let results = s.outputs().iter().filter(|p| !is_state(&p.name));
        let mut outputs: Vec<String> = results.map(|p| p.name.clone()).collect();
        outputs.extend(ports.iter().map(|p| format!("out_{}", p.name)));
        if ports.iter().any(|p| p.shape.iter().any(|d| *d < 0)) || outputs.len() == ports.len() {
            return Err("Pocket TTS: a graph's state is not what this version reads".into());
        }
        Ok(State { ports, outputs })
    }

    /// The state before anything was read, or after `voice`.
    fn start(&self, voice: Option<&Voice>) -> Result<Vec<Tensor>, String> {
        let mut caches = voice.iter().flat_map(|v| &v.caches);
        self.ports
            .iter()
            .map(|p| {
                let n = p.shape.iter().product::<i64>() as usize;
                Ok(match (p.ty, voice) {
                    (Type::Bool, _) => Tensor::new(&p.shape, vec![true; n])?,
                    (Type::I64, v) => {
                        Tensor::new(&p.shape, vec![v.map_or(0, |v| v.len as i64); n])?
                    }
                    (Type::F32, Some(v)) if n > 0 => {
                        let cache = caches
                            .next()
                            .ok_or("Pocket TTS: the voice has too few layers")?;
                        Tensor::new(&p.shape, v.fill(cache, &p.shape)?)?
                    }
                    (Type::F32, _) => Tensor::new(&p.shape, vec![0f32; n])?,
                    (ty, _) => return Err(format!("Pocket TTS: a state of type {ty:?}")),
                })
            })
            .collect()
    }

    /// Runs `s` on `inputs` and `state`, replaces the state, and returns the results.
    fn run(
        &self,
        s: &Session,
        inputs: &[(&str, &Tensor)],
        state: &mut Vec<Tensor>,
    ) -> Result<Vec<Tensor>, String> {
        let mut all = inputs.to_vec();
        all.extend(self.ports.iter().map(|p| p.name.as_str()).zip(state.iter()));
        let names: Vec<&str> = self.outputs.iter().map(String::as_str).collect();
        let mut out = s.run(&all, &names)?;
        *state = out.split_off(self.outputs.len() - self.ports.len());
        Ok(out)
    }
}

/// The language model's attention cache after it heard a recording of the voice.
struct Voice {
    len: usize,
    /// One a layer: keys then values, each `len` positions of `width` numbers.
    caches: Vec<Vec<f32>>,
    width: usize,
}

impl Voice {
    fn read(path: &Path) -> Result<Voice, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Voice::parse(&bytes).ok_or_else(|| format!("{}: not a voice of Pocket TTS", path.display()))
    }

    /// A safetensors file: the header's length, the header (JSON), then the tensors' bytes.
    fn parse(bytes: &[u8]) -> Option<Voice> {
        let (n, rest) = bytes.split_at_checked(8)?;
        let n = usize::try_from(u64::from_le_bytes(n.try_into().ok()?)).ok()?;
        let (header, data) = rest.split_at_checked(n)?;
        let header: Value = serde_json::from_slice(header).ok()?;
        let tensor = |name: &str, ty: &str| {
            let t = header.get(name).filter(|t| t["dtype"] == ty)?;
            let at = |i: usize| usize::try_from(t["data_offsets"][i].as_u64()?).ok();
            let shape: Option<Vec<usize>> = t["shape"]
                .as_array()?
                .iter()
                .map(|d| usize::try_from(d.as_u64()?).ok())
                .collect();
            Some((shape?, data.get(at(0)?..at(1)?)?))
        };
        let mut v = Voice {
            len: 0,
            caches: Vec::new(),
            width: 0,
        };
        for layer in 0.. {
            let name = |k: &str| format!("transformer.layers.{layer}.self_attn/{k}");
            let Some((shape, cache)) = tensor(&name("cache"), "F32") else {
                break;
            };
            let [2, 1, len, heads, dim] = shape[..] else {
                return None;
            };
            let (_, offset) = tensor(&name("offset"), "I64")?;
            let offset = i64::from_le_bytes(offset.try_into().ok()?);
            let width = heads.checked_mul(dim)?;
            let same = layer == 0 || (v.len, v.width) == (len, width);
            let size = width.checked_mul(len)?.checked_mul(8)?;
            if !same || offset != len as i64 || cache.len() != size || len == 0 {
                return None;
            }
            (v.len, v.width) = (len, width);
            let floats = cache.chunks_exact(4);
            v.caches.push(
                floats
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            );
        }
        (!v.caches.is_empty()).then_some(v)
    }

    /// `cache` in the shape the graph has for it, not-a-number where nothing was heard yet.
    fn fill(&self, cache: &[f32], shape: &[i64]) -> Result<Vec<f32>, String> {
        let [2, 1, room, heads, dim] = shape[..] else {
            return Err(format!("Pocket TTS: an attention cache of shape {shape:?}"));
        };
        let (room, width) = (room as usize, (heads * dim) as usize);
        if width != self.width || room < self.len {
            return Err("Pocket TTS: the voice was made for another model".into());
        }
        let mut out = vec![f32::NAN; 2 * room * width];
        for (to, from) in out
            .chunks_exact_mut(room * width)
            .zip(cache.chunks_exact(self.len * width))
        {
            to[..from.len()].copy_from_slice(from);
        }
        Ok(out)
    }
}

// -- noise ---------------------------------------------------------------------------------

/// Normal noise (Box and Muller's method over SplitMix64), seeded by the standard library's
/// random hash keys. It varies the voice and needs no secrecy.
struct Noise {
    state: u64,
    spare: Option<f32>,
}

impl Noise {
    fn new() -> Noise {
        let seed = std::collections::hash_map::RandomState::new();
        Noise {
            state: seed.build_hasher().finish(),
            spare: None,
        }
    }

    /// Between 0 (never 0 itself) and 1.
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f32 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.uniform()).sin_cos();
        self.spare = Some((r * sin) as f32);
        (r * cos) as f32
    }
}

// -- text ----------------------------------------------------------------------------------

/// A piece of text the model reads at once.
#[derive(Debug, PartialEq)]
pub struct Chunk {
    pub text: String,
    pub tokens: Vec<i64>,
    /// Frames to go on for after the model says it is done.
    pub tail: usize,
}

/// `text` as the model learned to read it: straight apostrophes, single spaces, a capital first
/// and a full stop last. None when nothing is left.
fn prepare(text: &str) -> Option<String> {
    static STRAY: OnceLock<Regex> = OnceLock::new();
    let stray = STRAY.get_or_init(|| Regex::new(r"([.!?…])\s*[,;:]").expect("a valid pattern"));
    let text = text.replace(['’', '‘'], "'");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let text = stray.replace_all(&text, "$1");
    let first = text.chars().next()?;
    let mut out = String::with_capacity(text.len() + 1);
    if first.is_uppercase() {
        out.push(first);
    } else {
        out.extend(first.to_uppercase());
    }
    out.push_str(&text[first.len_utf8()..]);

    // A sentence without an end gets one: "Hi" and "(hi)" a full stop after, "Hi," one in place
    // of the comma
    let core = out.trim_end_matches(['"', '\'', '”', '’', ')', ']', '»', ' ']);
    let weak = [',', ';', ':', '-', '–', '—'];
    match core.chars().last() {
        None | Some('.' | '!' | '?' | '…') => {}
        Some(c) if weak.contains(&c) => {
            let closers = out[core.len()..].trim().to_string();
            let kept = core
                .trim_end_matches(|c| c == ' ' || weak.contains(&c))
                .len();
            out.truncate(kept);
            out.push('.');
            out.push_str(&closers);
        }
        Some(_) => out.push('.'),
    }
    Some(out)
}

/// The model's SentencePiece vocabulary, from its tokenizer.json. Each word, with the "▁" that
/// stands for the space before it, becomes the pieces with the highest total score; a character
/// in no piece becomes its UTF-8 bytes.
pub struct Tokenizer {
    pieces: Vec<String>,
    /// The text pieces: id and score.
    ids: HashMap<String, (i64, f64)>,
    /// The id of byte 0; the others follow.
    byte0: i64,
    /// Bytes of the longest piece.
    longest: usize,
    /// What a character in no piece scores.
    unknown: f64,
    ends: HashSet<i64>,
    pauses: HashSet<i64>,
}

impl Tokenizer {
    pub fn read(path: &Path) -> Result<Tokenizer, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&bytes)
            .ok()
            .and_then(|v| Tokenizer::parse(&v))
            .ok_or_else(|| format!("{}: not Pocket TTS's tokenizer", path.display()))
    }

    fn parse(v: &Value) -> Option<Tokenizer> {
        let vocab = v["model"]["vocab"].as_array()?;
        let mut t = Tokenizer {
            pieces: Vec::with_capacity(vocab.len()),
            ids: HashMap::with_capacity(vocab.len()),
            byte0: 0,
            longest: 0,
            unknown: 0.0,
            ends: HashSet::new(),
            pauses: HashSet::new(),
        };
        for p in vocab {
            t.pieces.push(p[0].as_str()?.to_string());
        }
        // The control pieces (<unk>, <s>, </s>, <pad>) come first, then the 256 bytes
        let byte0 = t.pieces.iter().position(|p| p == "<0x00>")?;
        if t.pieces.get(byte0 + 255)? != "<0xFF>" {
            return None;
        }
        t.byte0 = byte0 as i64;
        for (i, p) in vocab.iter().enumerate().skip(byte0 + 256) {
            let score = p[1].as_f64()?;
            t.longest = t.longest.max(t.pieces[i].len());
            t.unknown = t.unknown.min(score - 10.0);
            t.ids.insert(t.pieces[i].clone(), (i as i64, score));
        }
        t.ends = t.encode(".!...?").into_iter().skip(1).collect();
        t.pauses = t.encode(",;:").into_iter().skip(1).collect();
        Some(t)
    }

    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        if !text.is_empty() {
            let text = format!("▁{}", text.replace(' ', "▁"));
            let mut rest = text.as_str();
            while !rest.is_empty() {
                let skip = "▁".len().min(rest.len());
                let end = rest[skip..].find('▁').map_or(rest.len(), |i| skip + i);
                self.word(&rest[..end], &mut out);
                rest = &rest[end..];
            }
        }
        out
    }

    fn word(&self, word: &str, out: &mut Vec<i64>) {
        // For each place in the word: the best score up to it, where its last piece starts, and
        // that piece's id (None for a character in no piece)
        let mut best: Vec<Option<(f64, usize, Option<i64>)>> = vec![None; word.len() + 1];
        best[0] = Some((0.0, 0, None));
        for (at, c) in word.char_indices() {
            let Some((score, ..)) = best[at] else {
                continue;
            };
            let mut offer = |to: usize, s: f64, id| {
                if !best[to].is_some_and(|(b, ..)| s <= b) {
                    best[to] = Some((s, at, id));
                }
            };
            let first = at + c.len_utf8();
            for to in first..=word.len().min(at + self.longest) {
                if let Some((id, s)) = word.get(at..to).and_then(|p| self.ids.get(p)) {
                    offer(to, score + s, Some(*id));
                }
            }
            if !self.ids.contains_key(&word[at..first]) {
                offer(first, score + self.unknown, None);
            }
        }
        let (start, mut at) = (out.len(), word.len());
        while at > 0 {
            let Some((_, from, id)) = best[at] else {
                return;
            };
            match id {
                Some(id) => out.push(id),
                None => out.extend(word[from..at].bytes().rev().map(|b| self.byte0 + b as i64)),
            }
            at = from;
        }
        out[start..].reverse();
    }

    pub fn decode(&self, tokens: &[i64]) -> String {
        let mut bytes = Vec::new();
        for t in tokens {
            match u8::try_from(t - self.byte0) {
                Ok(b) => bytes.push(b),
                Err(_) => bytes.extend(self.pieces[*t as usize].bytes()),
            }
        }
        let text = String::from_utf8_lossy(&bytes).replace('▁', " ");
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }

    /// `text` cut at the ends of sentences, and long sentences at their commas, into chunks of
    /// `CHUNK_TOKENS` tokens where that can be done; a chunk never has more than `most`.
    pub fn chunks(&self, text: &str, most: usize) -> Result<Vec<Chunk>, String> {
        let text = prepare(text).ok_or("There is nothing to say")?;
        let tokens = self.encode(&text);
        let mut parts = Vec::new();
        for s in self.split(&tokens, &self.ends, true) {
            if s.len() <= CHUNK_TOKENS {
                parts.push((s.len(), self.decode(s)));
                continue;
            }
            let again = self.encode(self.decode(s).trim());
            for p in self.split(&again, &self.pauses, false) {
                parts.push((p.len(), self.decode(p)));
            }
        }
        let mut joined: Vec<(usize, String)> = Vec::new();
        for (n, text) in parts {
            match joined.last_mut() {
                Some((have, last)) if *have + n <= CHUNK_TOKENS => {
                    *have += n;
                    last.push(' ');
                    last.push_str(&text);
                }
                _ => joined.push((n, text)),
            }
        }
        let mut out = Vec::new();
        for (_, text) in joined {
            self.fit(&text, most.max(CHUNK_TOKENS), &mut out)?;
        }
        Ok(out)
    }

    /// Adds `text` as a chunk, or in halves when it has more than `most` tokens.
    fn fit(&self, text: &str, most: usize, out: &mut Vec<Chunk>) -> Result<(), String> {
        let Some(text) = prepare(text) else {
            return Ok(());
        };
        let tokens = self.encode(&text);
        if tokens.len() > most {
            let middle = text.len() / 2;
            let cut = text
                .char_indices()
                .filter(|(i, _)| *i > 0)
                .min_by_key(|(i, c)| (*c != ' ', i.abs_diff(middle)))
                .map(|(i, _)| i)
                .ok_or("Pocket TTS: the text does not fit the model")?;
            self.fit(&text[..cut], most, out)?;
            return self.fit(&text[cut..], most, out);
        }
        let tail = if text.split_whitespace().count() <= 4 {
            5
        } else {
            3
        };
        out.push(Chunk { text, tokens, tail });
        Ok(())
    }

    /// `tokens` cut after each run of `at` tokens, but not at a decimal point if `decimals`.
    fn split<'a>(&self, tokens: &'a [i64], at: &HashSet<i64>, decimals: bool) -> Vec<&'a [i64]> {
        let mut cuts = vec![0];
        for i in 1..tokens.len() {
            if !at.contains(&tokens[i - 1]) || at.contains(&tokens[i]) {
                continue;
            }
            let decimal = || {
                let (before, after) = (self.decode(&tokens[..i]), self.decode(&tokens[i..]));
                let digit = |c: Option<char>| c.is_some_and(char::is_numeric);
                before
                    .strip_suffix('.')
                    .is_some_and(|b| digit(b.chars().last()))
                    && digit(after.chars().next())
            };
            if !(decimals && decimal()) {
                cuts.push(i);
            }
        }
        cuts.push(tokens.len());
        cuts.windows(2).map(|w| &tokens[w[0]..w[1]]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_is_made_ready_as_in_the_reference() {
        for (text, want) in [
            ("hello", "Hello."),
            ("  It’s\n\nfine,  ok?  ", "It's fine, ok?"),
            ("“Hi?”, she said", "“Hi?”, she said."),
            ("Hi?, she said", "Hi? she said."),
            ("well,", "Well."),
            ("(so - )", "(so.)"),
            ("he said \"go\"", "He said \"go\"."),
            ("...", "..."),
        ] {
            assert_eq!(prepare(text).as_deref(), Some(want));
        }
        assert_eq!(prepare(" \n"), None);
    }

    fn tokenizer() -> Tokenizer {
        let mut vocab = vec![json!(["<unk>", 0.0]), json!(["<s>", 0.0])];
        vocab.extend((0..256).map(|b| json!([format!("<0x{b:02X}>"), 0.0])));
        let words = [
            ("▁", -3.0),
            ("a", -4.0),
            ("b", -4.0),
            ("▁a", -3.5),
            ("ab", -5.0),
        ];
        let marks = [(".", -3.0), ("!", -5.0), ("?", -5.0), (",", -3.0)];
        vocab.extend(words.iter().chain(&marks).map(|(p, s)| json!([p, s])));
        Tokenizer::parse(&json!({"model": {"vocab": vocab}})).unwrap()
    }

    #[test]
    fn a_word_becomes_its_best_pieces() {
        let t = tokenizer();
        let first = 258;
        // "▁a" + "b" scores -7.5, "▁" + "ab" -8
        assert_eq!(t.encode("ab a"), [first + 3, first + 2, first + 3]);
        // In no piece: its bytes
        assert_eq!(t.encode("é"), [first, 2 + 0xc3, 2 + 0xa9]);
        assert_eq!(t.decode(&t.encode("ab é a.")), "ab é a.");
        assert!(t.encode("").is_empty());
        // Markup that names a control piece is only text
        assert!(!t.encode("<s>").contains(&1));
    }

    #[test]
    fn a_decimal_point_does_not_end_a_sentence() {
        let t = tokenizer();
        let tokens = t.encode("a 1.5 b. a?! b");
        let parts = t.split(&tokens, &t.ends, true);
        let text: Vec<String> = parts.iter().map(|p| t.decode(p)).collect();
        assert_eq!(text, ["a 1.5 b.", "a?!", "b"]);
    }

    #[test]
    fn a_voice_is_read_from_safetensors() {
        let file = |offset: i64| {
            let header = json!({
                "transformer.layers.0.self_attn/cache":
                    {"dtype": "F32", "shape": [2, 1, 2, 1, 1], "data_offsets": [0, 16]},
                "transformer.layers.0.self_attn/offset":
                    {"dtype": "I64", "shape": [1], "data_offsets": [16, 24]},
            })
            .to_string();
            let mut b = (header.len() as u64).to_le_bytes().to_vec();
            b.extend(header.bytes());
            b.extend([1f32, 2.0, 3.0, 4.0].iter().flat_map(|x| x.to_le_bytes()));
            b.extend(offset.to_le_bytes());
            b
        };
        let v = Voice::parse(&file(2)).unwrap();
        let full = v.fill(&v.caches[0], &[2, 1, 3, 1, 1]).unwrap();
        assert_eq!(
            (&full[..2], &full[3..5]),
            (&[1.0, 2.0][..], &[3.0, 4.0][..])
        );
        assert!(full[2].is_nan() && full[5].is_nan());
        assert!(v.fill(&v.caches[0], &[2, 1, 1, 1, 1]).is_err());
        assert!(Voice::parse(&file(3)).is_none());
        let cut = file(2);
        assert!((0..cut.len()).all(|n| Voice::parse(&cut[..n]).is_none()));
    }

    #[test]
    fn noise_is_normal() {
        let mut n = Noise::new();
        let x: Vec<f64> = (0..50_000).map(|_| n.normal() as f64).collect();
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / x.len() as f64;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.04,
            "{mean} {var}"
        );
        assert_ne!(Noise::new().normal(), Noise::new().normal());
    }
}
