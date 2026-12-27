// SPDX-License-Identifier: AGPL-3.0-only
//! IPA phonemes from espeak-ng, with the text's punctuation kept, as Kokoro was trained on them.
//!
//! The espeak-ng library (GPL-3.0-or-later) is loaded at run time with its data folder, from the
//! first of:
//!
//! 1. `BRAHMA_ESPEAK`, the folder that holds the library and `espeak-ng-data`;
//! 2. `espeak-ng` beside this program, or in `lib` beside that folder;
//! 3. the Python environment this program is installed in (its espeakng_loader package).
//!
//! The rules here (what splits an utterance, how quotes and brackets are put back) are
//! phonemizer 3.6's, reimplemented, since the voices were tuned on its output: a comma or a full
//! stop ends an utterance, the words around quotes and brackets are pronounced together, and the
//! separator inside a number stays with it.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null;
use std::sync::{Mutex, MutexGuard, PoisonError};

use brahma_onnx::dylib::Library;

use crate::tts::{is_space, strip};

// -- the library ---------------------------------------------------------------------------

/// espeak_VOICE's first fields, the ones read here.
#[repr(C)]
struct Voice {
    name: *const c_char,
    /// A priority byte, then the language code.
    languages: *const c_char,
    identifier: *const c_char,
}

type Initialize = unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int;
type ListVoices = unsafe extern "C" fn(*const c_void) -> *const *const Voice;
type SetVoice = unsafe extern "C" fn(*const c_char) -> c_int;
type ToPhonemes = unsafe extern "C" fn(*mut *const c_void, c_int, c_int) -> *const c_char;

const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
/// Report a failed start instead of ending the process.
const DONT_EXIT: c_int = 0x8000;
const UTF8: c_int = 1;
/// IPA, with '_' between phonemes.
const IPA: c_int = (b'_' as c_int) << 8 | 0x02;
/// espeak keeps its data folder's path in a buffer this long.
const MAX_DATA_PATH: usize = if cfg!(windows) { 230 } else { 160 };

struct Espeak {
    set_voice: SetVoice,
    to_phonemes: ToPhonemes,
    /// Language code to voice, the first of each language: espeak lists them best first.
    voices: Vec<(String, CString)>,
    current: String,
}

/// espeak keeps its state in globals: one caller at a time, for the whole process.
static ESPEAK: Mutex<Option<Espeak>> = Mutex::new(None);

fn is_library(name: &str) -> bool {
    matches!(
        name,
        "libespeak-ng.so"
            | "libespeak-ng.so.1"
            | "libespeak-ng.dylib"
            | "libespeak-ng.1.dylib"
            | "espeak-ng.dll"
            | "libespeak-ng.dll"
    )
}

/// The library and the data folder in `dir`.
fn in_folder(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let mut libs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(is_library))
        .map(|e| e.path())
        .collect();
    libs.sort();
    let data = dir.join("espeak-ng-data");
    // Without its phontab, older releases of the library end the process.
    data.join("phontab")
        .is_file()
        .then(|| libs.into_iter().next())
        .flatten()
        .map(|l| (l, data))
}

fn find() -> Result<(PathBuf, PathBuf), String> {
    if let Some(p) = std::env::var_os("BRAHMA_ESPEAK").filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        return in_folder(&p).ok_or_else(|| {
            format!(
                "BRAHMA_ESPEAK is {}, which does not hold espeak-ng and its data",
                p.display()
            )
        });
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut dirs = Vec::new();
    if let Some(bin) = exe.parent() {
        dirs.push(bin.join("espeak-ng"));
        if let Some(root) = bin.parent() {
            dirs.push(root.join("lib/espeak-ng"));
            dirs.push(root.join("Lib/site-packages/espeakng_loader"));
            if let Ok(d) = std::fs::read_dir(root.join("lib")) {
                dirs.extend(
                    d.flatten()
                        .filter(|e| e.file_name().to_string_lossy().starts_with("python3"))
                        .map(|e| e.path().join("site-packages/espeakng_loader")),
                );
            }
        }
    }
    dirs.iter().find_map(|d| in_folder(d)).ok_or_else(|| {
        "espeak-ng, which Brahma's voice needs, is not installed on this node (looked beside Brahma's program; BRAHMA_ESPEAK names another folder)".into()
    })
}

/// The data path to hand espeak, which silently drops one that is too long for it: then a link
/// to the folder, in Brahma's own run folder, stands in for it.
fn short_enough(data: PathBuf) -> Result<PathBuf, String> {
    if data.as_os_str().len() < MAX_DATA_PATH {
        return Ok(data);
    }
    let too_long = |e: String| {
        format!(
            "the path to espeak-ng's data is too long for it ({} bytes at most) and no shorter link could be made: {e}",
            MAX_DATA_PATH - 1
        )
    };
    let run = crate::models::brahma_home().join("run");
    let link = run.join("espeak-ng-data");
    if link.as_os_str().len() >= MAX_DATA_PATH {
        return Err(too_long(format!("{} is too long too", link.display())));
    }
    #[cfg(unix)]
    {
        if std::fs::read_link(&link).is_ok_and(|t| t == data) {
            return Ok(link);
        }
        let _ = std::fs::remove_file(&link);
        std::fs::create_dir_all(&run)
            .and_then(|()| std::os::unix::fs::symlink(&data, &link))
            .map_err(|e| too_long(e.to_string()))?;
        Ok(link)
    }
    #[cfg(not(unix))]
    Err(too_long("links need a privilege on Windows".into()))
}

impl Espeak {
    fn load() -> Result<Espeak, String> {
        let (lib, data) = find()?;
        let lib = Library::open(&lib)?;
        let data = std::path::absolute(&data).map_err(|e| e.to_string())?;
        let data = short_enough(data)?;
        let path = data
            .to_str()
            .and_then(|p| CString::new(p).ok())
            .ok_or_else(|| format!("espeak-ng can't read its data from {}", data.display()))?;
        // SAFETY: the signatures are speak_lib.h's, and the library is never closed. What
        // espeak_ListVoices returns is a null-terminated array of voices whose strings are
        // copied before espeak is called again.
        unsafe {
            let init: Initialize = std::mem::transmute(lib.symbol(c"espeak_Initialize")?);
            let list: ListVoices = std::mem::transmute(lib.symbol(c"espeak_ListVoices")?);
            let set_voice: SetVoice = std::mem::transmute(lib.symbol(c"espeak_SetVoiceByName")?);
            let to_phonemes: ToPhonemes =
                std::mem::transmute(lib.symbol(c"espeak_TextToPhonemes")?);
            if init(AUDIO_OUTPUT_SYNCHRONOUS, 0, path.as_ptr(), DONT_EXIT) <= 0 {
                return Err(format!(
                    "espeak-ng did not start with its data in {}",
                    data.display()
                ));
            }
            let mut voices: Vec<(String, CString)> = Vec::new();
            let mut v = list(null());
            while !v.is_null() && !(*v).is_null() {
                let voice = &**v;
                v = v.add(1);
                if voice.languages.is_null() || voice.identifier.is_null() {
                    continue;
                }
                let lang = CStr::from_ptr(voice.languages).to_bytes();
                let lang = String::from_utf8_lossy(lang.get(1..).unwrap_or_default()).into_owned();
                let id = CStr::from_ptr(voice.identifier).to_owned();
                // mbrola's voices need another program
                if !id.to_bytes().starts_with(b"mb") && !voices.iter().any(|(l, _)| *l == lang) {
                    voices.push((lang, id));
                }
            }
            Ok(Espeak {
                set_voice,
                to_phonemes,
                voices,
                current: String::new(),
            })
        }
    }

    fn select(&mut self, lang: &str) -> Result<(), String> {
        if self.current == lang {
            return Ok(());
        }
        let (_, id) = self
            .voices
            .iter()
            .find(|(l, _)| l == lang)
            .ok_or_else(|| format!("espeak-ng has no voice for {lang}"))?;
        self.current.clear();
        // SAFETY: a NUL-terminated name; ESPEAK's lock is held.
        if unsafe { (self.set_voice)(id.as_ptr()) } != 0 {
            return Err(format!("espeak-ng did not load its voice for {lang}"));
        }
        self.current = lang.to_owned();
        Ok(())
    }

    /// One utterance's phonemes: words, each followed by a space.
    fn utterance(&mut self, text: &str) -> String {
        let bytes = text.as_bytes();
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
        let text = CString::new(&bytes[..end]).unwrap_or_default();
        let mut at: *const c_void = text.as_ptr().cast();
        let mut clauses: Vec<String> = Vec::new();
        while !at.is_null() {
            // SAFETY: `at` points into `text`, which outlives the loop; espeak moves it past the
            // clause it read, and sets it to null at the end. Its answer is copied at once.
            let p = unsafe { (self.to_phonemes)(&mut at, UTF8, IPA) };
            if !p.is_null() {
                let p = unsafe { CStr::from_ptr(p) }.to_string_lossy();
                if !p.is_empty() {
                    clauses.push(p.into_owned());
                }
            }
        }
        words(&clauses.join(" "))
    }
}

/// espeak's answer with its phoneme separators and line ends gone, a space after each word.
fn words(raw: &str) -> String {
    let line = strip(raw).replace('\n', " ").replace("  ", " ");
    if line.is_empty() {
        return String::new();
    }
    // espeak now and then leaves separators at the end of a word: a space may stand after them
    let mut out = String::with_capacity(line.len());
    for word in line.split(' ') {
        out.extend(strip(word).chars().filter(|c| *c != '_'));
        out.push(' ');
    }
    out
}

fn lock() -> MutexGuard<'static, Option<Espeak>> {
    ESPEAK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Loads espeak-ng if it isn't yet, so that a missing one is told early.
pub fn ready() -> Result<(), String> {
    let mut g = lock();
    if g.is_none() {
        *g = Some(Espeak::load()?);
    }
    Ok(())
}

/// `text` in IPA with stress marks, its punctuation in place. `lang` is an espeak language code
/// (en-us, en-gb). Lines stay lines; empty ones are dropped.
pub fn phonemize(text: &str, lang: &str) -> Result<String, String> {
    let lines = lines(text);
    if lines.is_empty() {
        return Ok(String::new());
    }
    let mut g = lock();
    if g.is_none() {
        *g = Some(Espeak::load()?);
    }
    let Some(espeak) = g.as_mut() else {
        return Err("espeak-ng did not start".into());
    };
    espeak.select(lang)?;
    Ok(phonemize_lines(&lines, |t| espeak.utterance(t)))
}

// -- punctuation ---------------------------------------------------------------------------

const MARKS: &str = ";:!?¡¿—…\"«»“”(){}[]";
/// Marks unless they stand between two digits.
const DECIMAL: &str = ",.";
/// Marks that don't end an utterance.
const INLINE: &str = "\"«»“”‘’„‹›()[]{}";

#[derive(Debug, PartialEq)]
enum Part {
    /// An index into the chunks.
    Chunk(usize),
    Mark(String),
}

fn lines(text: &str) -> Vec<&str> {
    let ends = ['\r', '\n'];
    strip(text)
        .trim_matches(ends)
        .split('\n')
        .map(|l| l.trim_matches(ends))
        .filter(|l| !strip(l).is_empty())
        .collect()
}

/// Splits a line at its marks (with the white space around them), adding what is between them
/// to `chunks`.
fn split(line: &str, chunks: &mut Vec<String>) -> Vec<Part> {
    let cs: Vec<char> = line.chars().collect();
    let digit = |i: Option<usize>| {
        i.and_then(|i| cs.get(i))
            .is_some_and(|c| c.is_ascii_digit())
    };
    let is_mark = |i: usize| {
        MARKS.contains(cs[i])
            || (DECIMAL.contains(cs[i]) && !(digit(i.checked_sub(1)) && digit(Some(i + 1))))
    };
    let mut parts = Vec::new();
    let mut chunk = |parts: &mut Vec<Part>, from: usize, to: usize| {
        if from < to {
            parts.push(Part::Chunk(chunks.len()));
            chunks.push(cs[from..to].iter().collect());
        }
    };
    let (mut cursor, mut i) = (0, 0);
    while i < cs.len() {
        // a run of marks and white space, which counts if it has a mark in it
        let (start, mut marks) = (i, false);
        while i < cs.len() && (is_space(cs[i]) || is_mark(i)) {
            marks |= is_mark(i);
            i += 1;
        }
        if marks {
            chunk(&mut parts, cursor, start);
            parts.push(Part::Mark(cs[start..i].iter().collect()));
            cursor = i;
        }
        if i == start {
            i += 1;
        }
    }
    chunk(&mut parts, cursor, cs.len());
    parts
}

fn is_inline(mark: &str) -> bool {
    let mut marks = mark.chars().filter(|c| !is_space(*c)).peekable();
    marks.peek().is_some() && marks.all(|c| INLINE.contains(c))
}

/// The runs of chunks of a line that have only quotes or brackets between them.
fn inline_groups(lines: &[Vec<Part>]) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    for parts in lines {
        let mut group: Vec<usize> = Vec::new();
        for (n, part) in parts.iter().enumerate() {
            let Part::Chunk(c) = part else { continue };
            // two chunks always have a mark between them
            let joined = n >= 2 && matches!(&parts[n - 1], Part::Mark(m) if is_inline(m));
            if !joined && !group.is_empty() {
                groups.push(std::mem::take(&mut group));
            }
            group.push(*c);
        }
        groups.push(group);
    }
    groups.retain(|g| g.len() > 1);
    groups
}

fn count_words(s: &str) -> usize {
    s.split(' ').filter(|w| !w.is_empty()).count()
}

/// `whole`, a group phonemized together, cut into one piece per chunk. `alone` holds the chunks
/// phonemized by themselves: only if they have as many words each does a mark's place show.
fn cut(whole: &str, alone: &[&str]) -> Option<Vec<String>> {
    let counts: Vec<usize> = alone.iter().map(|s| count_words(s)).collect();
    if counts.contains(&0) || count_words(whole) != counts.iter().sum::<usize>() {
        return None;
    }
    let pieces: Vec<&str> = whole.split(' ').collect();
    let (mut cuts, mut seen, mut next) = (vec![0], 0, counts[0]);
    for (n, piece) in pieces.iter().enumerate() {
        if piece.is_empty() {
            continue;
        }
        if seen == next && cuts.len() < counts.len() {
            next += counts[cuts.len()];
            cuts.push(n);
        }
        seen += 1;
    }
    cuts.push(pieces.len());
    Some(
        cuts.windows(2)
            .map(|w| pieces[w[0]..w[1]].join(" "))
            .collect(),
    )
}

fn phonemize_lines(lines: &[&str], mut utterance: impl FnMut(&str) -> String) -> String {
    let mut chunks = Vec::new();
    let lines: Vec<Vec<Part>> = lines.iter().map(|l| split(l, &mut chunks)).collect();
    let mut spoken: Vec<String> = chunks.iter().map(|c| utterance(c)).collect();
    for group in inline_groups(&lines) {
        let text: Vec<&str> = group.iter().map(|c| chunks[*c].as_str()).collect();
        let whole = utterance(&text.join(" "));
        let alone: Vec<&str> = group.iter().map(|c| spoken[*c].as_str()).collect();
        if let Some(pieces) = cut(&whole, &alone) {
            for (c, piece) in group.into_iter().zip(pieces) {
                spoken[c] = piece;
            }
        }
    }
    let lines: Vec<String> = lines.iter().map(|parts| join(parts, &spoken)).collect();
    lines.join("\n")
}

/// A line's chunks and marks put back together. A mark takes the place of the space after the
/// word before it, and a line ends in a space.
fn join(parts: &[Part], spoken: &[String]) -> String {
    let mut out = String::new();
    let mut ends_in_mark = false;
    for part in parts {
        match part {
            Part::Mark(m) => {
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push_str(m);
                ends_in_mark = true;
            }
            Part::Chunk(c) if !spoken[*c].is_empty() => {
                out.push_str(&spoken[*c]);
                ends_in_mark = false;
            }
            Part::Chunk(_) => {}
        }
    }
    if ends_in_mark && !out.ends_with(' ') {
        out.push(' ');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speaks each word as itself.
    fn echo(text: &str) -> String {
        words(text)
    }

    #[test]
    fn marks_split_a_line_but_not_a_number() {
        let mut chunks = Vec::new();
        let parts = split("It is 1,234.5 (or so), he said.", &mut chunks);
        assert_eq!(chunks, ["It is 1,234.5", "or so", "he said"]);
        let mark = |s: &str| Part::Mark(s.into());
        assert_eq!(
            parts,
            [
                Part::Chunk(0),
                mark(" ("),
                Part::Chunk(1),
                mark("), "),
                Part::Chunk(2),
                mark("."),
            ]
        );
        assert_eq!(inline_groups(&[parts]), [[0, 1]]);
    }

    #[test]
    fn punctuation_goes_back_where_it_was() {
        let say = |t: &str| phonemize_lines(&lines(t), echo);
        assert_eq!(say("hello, my world!"), "hello, my world! ");
        assert_eq!(say("  one \r\n\n two  \n"), "one \ntwo ");
        assert_eq!(say("the \"big\" one"), "the \"big\" one ");
        assert_eq!(say("..."), "... ");
        assert_eq!(say(" \n "), "");
    }

    #[test]
    fn a_group_is_cut_at_its_marks() {
        assert_eq!(
            cut("a b c ", &["a ", "b c "]),
            Some(vec!["a".to_string(), "b c ".to_string()])
        );
        assert_eq!(cut("ab c ", &["a ", "b c "]), None);
        assert_eq!(cut("a ", &["a ", ""]), None);
    }

    #[test]
    fn espeaks_separators_go() {
        assert_eq!(words("h_ə_l_ˈoʊ w_ˈɜː_l_d__ \n"), "həlˈoʊ wˈɜːld ");
        assert_eq!(words(" \n"), "");
    }
}
