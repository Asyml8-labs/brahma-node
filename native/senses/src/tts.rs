// SPDX-License-Identifier: AGPL-3.0-only
//! Text to speech: Kokoro-82M through ONNX Runtime, with macOS's `say` as the fallback.
//!
//! Phonemes come from espeak-ng (espeak.rs). A chat reply is split into speakable pieces by the
//! front as it is written (chatapi/speak.rs); each piece comes here.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use brahma_onnx::{Options, Session, Tensor};
use regex::Regex;
use serde_json::{json, Value};

use crate::espeak;
use crate::wording::spoken;

/// American English female, "Heart".
pub const DEFAULT_VOICE: &str = "af_heart";
/// Characters for one call; more is cut off.
pub const MAX_TEXT: usize = 2000;
/// Kokoro's context is 512 tokens including the two pads.
const MAX_PHONEMES: usize = 500;
const SAMPLE_RATE: u32 = 24000;
const ENGINE: &str = "Kokoro-82M";
const MODEL: &str = "onnx/model_quantized.onnx";
/// Numbers in one style vector; a voice holds one vector for each length of text.
const STYLE: usize = 256;

/// Kokoro's vocabulary: runs of characters with consecutive tokens, from the first's.
const VOCAB: &[(i64, &str)] = &[
    (1, ";:,.!?"),
    (9, "—…\"()“”"),
    (16, " \u{303}ʣʥʦʨᵝꭧAI"),
    (31, "O"),
    (33, "Q"),
    (35, "ST"),
    (39, "W"),
    (41, "Yᵊabcdef"),
    (50, "hijklmnopqrstuvwxyzɑɐɒæ"),
    (75, "βɔɕç"),
    (80, "ɖðʤə"),
    (85, "ɚɛɜ"),
    (90, "ɟ"),
    (92, "ɡ"),
    (99, "ɥ"),
    (101, "ɨɪʝ"),
    (110, "ɯɰŋɳɲɴø"),
    (118, "ɸθœ"),
    (123, "ɹ"),
    (125, "ɾɻ"),
    (128, "ʁɽʂʃʈʧ"),
    (135, "ʊʋ"),
    (138, "ʌɣɤ"),
    (142, "χʎ"),
    (147, "ʒʔ"),
    (156, "ˈˌː"),
    (162, "ʰ"),
    (164, "ʲ"),
    (169, "↓"),
    (171, "→↗↘"),
    (177, "ᵻ"),
];

fn token(c: char) -> Option<i64> {
    VOCAB
        .iter()
        .find_map(|(first, run)| Some(first + run.chars().position(|r| r == c)? as i64))
}

/// What a synthesis gave: mono samples in -1..1, and how it went.
#[derive(Debug, Clone)]
pub struct Speech {
    pub samples: Vec<f32>,
    pub sr: u32,
    /// Milliseconds it took.
    pub ms: f64,
    pub audio_s: f64,
    pub engine: &'static str,
    pub voice: String,
    /// Time taken over the audio's length; none when there is no audio.
    pub rtf: Option<f64>,
}

fn round(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().unwrap_or(x)
}

impl Speech {
    pub(crate) fn new(
        samples: Vec<f32>,
        sr: u32,
        took: Duration,
        engine: &'static str,
        voice: &str,
    ) -> Self {
        let ms = took.as_secs_f64() * 1e3;
        let audio_s = samples.len() as f64 / f64::from(sr);
        Speech {
            sr,
            ms: round(ms, 1),
            audio_s: round(audio_s, 3),
            engine,
            voice: voice.to_owned(),
            rtf: (!samples.is_empty()).then(|| round(ms / 1e3 / audio_s, 4)),
            samples,
        }
    }

    /// Everything but the samples.
    pub fn to_json(&self) -> Value {
        json!({
            "sr": self.sr,
            "ms": self.ms,
            "audio_s": self.audio_s,
            "engine": self.engine,
            "voice": self.voice,
            "rtf": self.rtf,
        })
    }
}

/// A 16-bit mono WAV file.
pub fn wav_bytes(samples: &[f32], sr: u32) -> Vec<u8> {
    let len = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// Python's idea of white space, which the reference splits and strips on.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// The text to speak: trimmed, and cut to MAX_TEXT characters.
fn clip(text: &str) -> &str {
    let text = strip(text);
    match text.char_indices().nth(MAX_TEXT) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

// -- Kokoro --------------------------------------------------------------------------------

/// The voices in a Kokoro folder.
pub fn voices(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join("voices"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some(e.file_name().to_str()?.strip_suffix(".bin")?.to_owned()))
        .filter(|n| n.contains('_'))
        .collect();
    names.sort();
    names
}

/// `text`'s phonemes, only those Kokoro knows.
fn phonemes(text: &str, lang: &str) -> Result<String, String> {
    let ipa: String = espeak::phonemize(text, lang)?
        .chars()
        .filter(|c| token(*c).is_some())
        .collect();
    Ok(strip(&ipa).to_owned())
}

/// `text` cut at the white space after a clause mark.
fn clauses(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = text;
    loop {
        let gap = rest
            .char_indices()
            .zip(rest.chars().skip(1))
            .find_map(|((at, mark), next)| {
                (",.;:!?".contains(mark) && is_space(next)).then_some(at + mark.len_utf8())
            });
        let Some(gap) = gap else {
            parts.push(rest);
            return parts;
        };
        parts.push(&rest[..gap]);
        rest = rest[gap..].trim_start_matches(is_space);
    }
}

/// The text's phonemes in pieces that fit Kokoro's context, split at clause marks.
fn pieces(
    text: &str,
    mut phonemes: impl FnMut(&str) -> Result<String, String>,
) -> Result<Vec<String>, String> {
    let len = |s: &str| s.chars().count();
    let all = phonemes(text)?;
    if len(&all) <= MAX_PHONEMES {
        return Ok(vec![all]);
    }
    let (mut out, mut cur) = (Vec::new(), String::new());
    for part in clauses(text) {
        let p = phonemes(part)?;
        if !cur.is_empty() && len(&cur) + len(&p) + 1 > MAX_PHONEMES {
            out.push(std::mem::take(&mut cur));
        }
        if cur.is_empty() {
            cur = p;
        } else {
            cur = strip(&format!("{cur} {p}")).to_owned();
        }
        while let Some((end, _)) = cur.char_indices().nth(MAX_PHONEMES) {
            let rest = cur.split_off(end);
            out.push(std::mem::replace(&mut cur, rest));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Kokoro, ready to speak. Calls from several threads run side by side, except in espeak.
pub struct Kokoro {
    session: Session,
    voice_dir: PathBuf,
    voices: Mutex<HashMap<String, Arc<[f32]>>>,
}

impl Kokoro {
    /// Loads the model in `dir` and espeak-ng. `threads` 0 uses the machine's cores.
    pub fn open(dir: &Path, threads: usize) -> Result<Kokoro, String> {
        espeak::ready()?;
        Ok(Kokoro {
            session: Session::open(&dir.join(MODEL), &Options { threads })?,
            voice_dir: dir.join("voices"),
            voices: Mutex::default(),
        })
    }

    fn voice(&self, name: &str) -> Result<Arc<[f32]>, String> {
        let shape = |n: &str| {
            let b = n.as_bytes();
            let lower = |b: &[u8]| b.iter().all(u8::is_ascii_lowercase);
            b.len() > 3 && lower(&b[..2]) && b[2] == b'_' && lower(&b[3..])
        };
        if !shape(name) {
            return Err(format!("unknown voice {}", quoted(name)));
        }
        let mut voices = self.voices.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(v) = voices.get(name) {
            return Ok(v.clone());
        }
        let path = self.voice_dir.join(format!("{name}.bin"));
        if !path.is_file() {
            return Err(format!("voice {} is not installed", quoted(name)));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.is_empty() || bytes.len() % (STYLE * 4) != 0 {
            return Err(format!("{} is damaged", path.display()));
        }
        let v: Arc<[f32]> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        voices.insert(name.to_owned(), v.clone());
        Ok(v)
    }

    /// Speaks one word, so that the first real call is quick.
    pub fn warm(&self) -> Result<Duration, String> {
        let t0 = Instant::now();
        self.synthesize("Ready.", DEFAULT_VOICE, 1.0)?;
        Ok(t0.elapsed())
    }

    pub fn synthesize(&self, text: &str, voice: &str, speed: f32) -> Result<Speech, String> {
        let text = &spoken(clip(text));
        // the British voices were trained on British phonemes
        let lang = if voice.starts_with('b') {
            "en-gb"
        } else {
            "en-us"
        };
        let styles = self.voice(voice)?;
        let t0 = Instant::now();
        let mut samples = Vec::new();
        for piece in pieces(text, |t| phonemes(t, lang))? {
            let mut ids = vec![0];
            ids.extend(piece.chars().filter_map(token).take(MAX_PHONEMES));
            let n = ids.len() - 1;
            if n == 0 {
                continue;
            }
            ids.push(0);
            let style = styles
                .chunks_exact(STYLE)
                .nth(n)
                .unwrap_or(&styles[styles.len() - STYLE..]);
            let ids = Tensor::new(&[1, ids.len() as i64], ids)?;
            let style = Tensor::new(&[1, STYLE as i64], style.to_vec())?;
            let speed = Tensor::new(&[1], vec![speed])?;
            let out = self.session.run(
                &[("input_ids", &ids), ("style", &style), ("speed", &speed)],
                &[],
            )?;
            let wave = out.first().ok_or("Kokoro gave no audio")?;
            samples.extend_from_slice(wave.data::<f32>()?);
        }
        Ok(Speech::new(
            samples,
            SAMPLE_RATE,
            t0.elapsed(),
            ENGINE,
            voice,
        ))
    }
}

/// A name in an error, in single quotes.
fn quoted(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '"' => out.push(c),
            '\'' if q == '"' => out.push(c),
            _ => out.extend(c.escape_debug()),
        }
    }
    out.push(q);
    out
}

// -- macOS say -----------------------------------------------------------------------------

const SAY: &str = "/usr/bin/say";

/// Whether this computer has macOS's `say`.
pub fn say_available() -> bool {
    cfg!(target_os = "macos") && Path::new(SAY).is_file()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quality {
    Premium,
    Enhanced,
    Standard,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SayVoice {
    pub name: String,
    pub locale: String,
    pub quality: Quality,
}

impl SayVoice {
    pub fn to_json(&self) -> Value {
        let quality = match self.quality {
            Quality::Premium => "premium",
            Quality::Enhanced => "enhanced",
            Quality::Standard => "standard",
        };
        json!({"name": self.name, "locale": self.locale, "quality": quality})
    }
}

/// What a program wrote: its output and its errors.
struct Output {
    stdout: String,
    stderr: String,
}

/// Runs a program with `input` on its stdin, and ends it if it takes longer than `limit`.
fn run(cmd: &mut Command, input: &str, limit: Duration) -> Result<Output, String> {
    fn reader(mut from: impl Read + Send + 'static) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = from.read_to_end(&mut b);
            let _ = tx.send(String::from_utf8_lossy(&b).into_owned());
        });
        rx
    }
    let name = cmd.get_program().to_string_lossy().into_owned();
    let end = Instant::now() + limit;
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{name} did not start: {e}"))?;
    let stdin = child.stdin.take();
    let input = input.to_owned();
    std::thread::spawn(move || {
        if let Some(mut stdin) = stdin {
            // a program that ends without reading its input says why in its errors
            let _ = stdin.write_all(input.as_bytes());
        }
    });
    let stdout = child.stdout.take().map(reader);
    let stderr = child.stderr.take().map(reader);
    let left = || end.saturating_duration_since(Instant::now());
    let read = |rx: Option<mpsc::Receiver<String>>| rx.and_then(|r| r.recv_timeout(left()).ok());
    let output = match (read(stdout), read(stderr)) {
        (Some(stdout), Some(stderr)) => Some(Output { stdout, stderr }),
        _ => None,
    };
    loop {
        match child.try_wait() {
            Ok(Some(_)) if output.is_some() => break,
            Ok(None) if output.is_some() && !left().is_zero() => {
                std::thread::sleep(Duration::from_millis(2));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{name} took longer than {} seconds",
                    limit.as_secs()
                ));
            }
        }
    }
    output.ok_or_else(|| format!("{name} gave no answer"))
}

fn parse_say_voices(list: &str) -> Vec<SayVoice> {
    static LINE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"^(.+?)\s{2,}([a-z]{2}_[A-Za-z0-9_@=]+)\s+#").ok());
    list.lines()
        .filter_map(|line| {
            let m = LINE.as_ref()?.captures(line)?;
            let name = strip(&m[1]).to_owned();
            let quality = if name.contains("(Premium)") {
                Quality::Premium
            } else if name.contains("(Enhanced)") {
                Quality::Enhanced
            } else {
                Quality::Standard
            };
            Some(SayVoice {
                name,
                locale: m[2].to_owned(),
                quality,
            })
        })
        .collect()
}

/// The voices `say` has; none where it can't tell.
pub fn say_voices() -> Vec<SayVoice> {
    run(
        Command::new(SAY).args(["-v", "?"]),
        "",
        Duration::from_secs(5),
    )
    .map(|o| parse_say_voices(&o.stdout))
    .unwrap_or_default()
}

fn best(voices: &[SayVoice], locale: &str) -> Option<String> {
    let of = |prefix: &str| {
        voices
            .iter()
            .filter(|v| v.locale.starts_with(prefix))
            .min_by_key(|v| v.quality)
    };
    of(locale)
        .or_else(|| of("en"))
        .filter(|v| v.quality != Quality::Standard)
        .map(|v| v.name.clone())
}

/// The best voice for a locale (en_US), or for English. None if it is only a standard one:
/// then `say` picks its own.
pub fn best_say_voice(locale: &str) -> Option<String> {
    best(&say_voices(), locale)
}

/// A file only this user can read, removed when dropped.
struct TempFile(PathBuf);

impl TempFile {
    fn new(dir: &Path) -> Result<TempFile, String> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        let mut open = std::fs::OpenOptions::new();
        open.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
            builder.mode(0o700);
            open.mode(0o600);
        }
        builder.create(dir).map_err(failed)?;
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("say-{}-{n}.wav", std::process::id()));
            match open.open(&path) {
                Ok(_) => return Ok(TempFile(path)),
                // left by a process that had the same id
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(failed(e)),
            }
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The samples and the rate of a 16-bit PCM WAV file.
fn read_wav(b: &[u8]) -> Option<(Vec<f32>, u32)> {
    if b.get(..4)? != b"RIFF" || b.get(8..12)? != b"WAVE" {
        return None;
    }
    let u32_at = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let (mut at, mut sr) = (12, None);
    loop {
        let len = u32_at(at + 4)? as usize;
        let body = at + 8;
        match b.get(at..at + 4)? {
            b"fmt " => {
                let bits = u16::from_le_bytes(b.get(body + 14..body + 16)?.try_into().ok()?);
                sr = Some(u32_at(body + 4)?).filter(|sr| *sr > 0 && bits == 16);
            }
            b"data" => {
                let data = &b[body..body.checked_add(len)?.min(b.len())];
                let samples = data
                    .chunks_exact(2)
                    .map(|s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0)
                    .collect();
                return Some((samples, sr?));
            }
            _ => {}
        }
        at = body.checked_add(len)?.checked_add(len & 1)?;
    }
}

/// Speaks through `say`, by way of a WAV file in `run_dir`.
pub fn say_synthesize(
    text: &str,
    voice: Option<&str>,
    rate: Option<u32>,
    run_dir: &Path,
) -> Result<Speech, String> {
    say_with(
        Path::new(SAY),
        text,
        voice,
        rate,
        run_dir,
        Duration::from_secs(60),
    )
}

fn say_with(
    say: &Path,
    text: &str,
    voice: Option<&str>,
    rate: Option<u32>,
    run_dir: &Path,
    limit: Duration,
) -> Result<Speech, String> {
    let file = TempFile::new(run_dir)?;
    let t0 = Instant::now();
    let voice = voice.filter(|v| !v.is_empty());
    let mut cmd = Command::new(say);
    if let Some(r) = rate.filter(|r| *r > 0) {
        cmd.arg("-r").arg(r.to_string());
    }
    if let Some(v) = voice {
        cmd.arg("-v").arg(v);
    }
    // the text goes in on stdin, so that it is never taken for a flag
    cmd.arg("-o").arg(&file.0);
    cmd.args(["--file-format=WAVE", "--data-format=LEI16@22050", "-f", "-"]);
    let out = run(&mut cmd, &spoken(clip(text)), limit)?;
    let bytes = std::fs::read(&file.0).map_err(|e| format!("say's audio was not read: {e}"))?;
    let (samples, sr) = read_wav(&bytes).ok_or_else(|| {
        let why = out.stderr.trim();
        if why.is_empty() {
            "say gave no audio".to_owned()
        } else {
            format!("say gave no audio: {why}")
        }
    })?;
    Ok(Speech::new(
        samples,
        sr,
        t0.elapsed(),
        "macOS say",
        voice.unwrap_or("system default"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vocabulary_is_whole() {
        assert_eq!(
            VOCAB.iter().map(|(_, r)| r.chars().count()).sum::<usize>(),
            114
        );
        for (c, id) in [
            ('"', 11),
            ('\u{303}', 17),
            ('I', 25),
            ('f', 48),
            ('z', 68),
            ('æ', 72),
            ('ᵻ', 177),
        ] {
            assert_eq!(token(c), Some(id), "{c}");
        }
        assert_eq!(token('g'), None);
    }

    #[test]
    fn a_wav_file_is_pythons() {
        let w = wav_bytes(&[0.0, 0.5, -0.5, 1.5, -2.0], 24000);
        let head = b"RIFF\x2e\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data\x0a\0\0\0";
        assert_eq!(&w[..44], head);
        let s: Vec<i16> = w[44..]
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(s, [0, 16383, -16383, 32767, -32767]);
        let (back, sr) = read_wav(&w).unwrap();
        assert_eq!((back.len(), sr), (5, 24000));
    }

    #[test]
    fn results_are_rounded() {
        let s = Speech::new(
            vec![0.0; 24000],
            24000,
            Duration::from_micros(123_456),
            ENGINE,
            "af_heart",
        );
        assert_eq!(
            s.to_json(),
            json!({"sr": 24000, "ms": 123.5, "audio_s": 1.0, "engine": "Kokoro-82M", "voice": "af_heart", "rtf": 0.1235})
        );
        let s = Speech::new(vec![], 24000, Duration::ZERO, ENGINE, "af_heart");
        assert_eq!(s.to_json()["rtf"], Value::Null);
    }

    #[test]
    fn long_text_is_cut_at_clauses() {
        assert_eq!(clauses("a, b.c  d!\n e"), ["a,", "b.c  d!", "e"]);
        let same = |t: &str| Ok(t.to_owned());
        assert_eq!(pieces("short, one", same).unwrap(), ["short, one"]);
        let text = format!(
            "{}, {}, {}",
            "a".repeat(300),
            "b".repeat(190),
            "c".repeat(1200)
        );
        let lens: Vec<usize> = pieces(&text, same)
            .unwrap()
            .iter()
            .map(String::len)
            .collect();
        assert_eq!(lens, [493, 500, 500, 200]);
    }

    #[test]
    fn text_is_trimmed_then_cut() {
        assert_eq!(clip("  hé \n"), "hé");
        assert_eq!(clip(&"é".repeat(MAX_TEXT + 5)).chars().count(), MAX_TEXT);
    }

    #[test]
    fn a_voice_name_is_quoted_as_python_does() {
        assert_eq!(quoted("../x"), "'../x'");
        assert_eq!(quoted("it's"), "\"it's\"");
        assert_eq!(quoted("a\"b'\n"), "'a\"b\\'\\n'");
    }

    #[test]
    fn says_best_voice() {
        let list = "Ava (Premium)       en_US    # Hello! My name is Ava.\n\
                    Eddy (English (UK)) en_GB    # Hello\n\
                    Zoe (Enhanced)      en_US    # Hello\n\
                    Alex  not a voice\n\
                    Thomas              fr_FR    # Bonjour";
        let v = parse_say_voices(list);
        // one space only between the longest name and its locale: skipped, as in Python
        let names: Vec<&str> = v.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["Ava (Premium)", "Zoe (Enhanced)", "Thomas"]);
        assert_eq!(best(&v, "en_US").as_deref(), Some("Ava (Premium)"));
        assert_eq!(best(&v, "en_GB").as_deref(), Some("Ava (Premium)"));
        assert_eq!(best(&v[2..], "fr"), None);
    }

    #[cfg(unix)]
    #[test]
    fn says_file_is_always_removed() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let wav = tmp.path().join("in.wav");
        std::fs::write(&wav, wav_bytes(&[0.5; 2205], 22050)).unwrap();
        let fake = |name: &str, body: &str| {
            let p = tmp.path().join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        let args = tmp.path().join("args");
        let good = fake(
            "good",
            &format!(
                "echo \"$1 $2 $3 $4 $5\" > {a}; cat >> {a}; cp {w} \"$6\"",
                a = args.display(),
                w = wav.display()
            ),
        );
        let bad = fake("bad", "echo no such voice >&2; exit 1");
        let slow = fake("slow", "exec sleep 20");
        let limit = Duration::from_secs(10);
        let s = say_with(&good, " -v hi ", Some("Ava"), Some(180), &run_dir, limit).unwrap();
        assert_eq!((s.samples.len(), s.sr, s.audio_s), (2205, 22050, 0.1));
        assert_eq!((s.engine, s.voice.as_str()), ("macOS say", "Ava"));
        assert_eq!(
            std::fs::read_to_string(&args).unwrap(),
            "-r 180 -v Ava -o\n-v hi"
        );
        let e = say_with(&bad, "hi", None, None, &run_dir, limit).unwrap_err();
        assert_eq!(e, "say gave no audio: no such voice");
        let t0 = Instant::now();
        assert!(say_with(
            &slow,
            "hi",
            None,
            None,
            &run_dir,
            Duration::from_millis(200)
        )
        .is_err());
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert_eq!(std::fs::read_dir(&run_dir).unwrap().count(), 0);
    }
}
