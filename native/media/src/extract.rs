// SPDX-License-Identifier: AGPL-3.0-only
//! Attached files into what the chat shows and the model reads: text, and what to warn about.
//!
//!   text, code   the text, capped at TEXT_CHARS
//!   pdf          the text of its first PDF_PAGES pages; a scan's first pages go to the captioner
//!   office       Word, PowerPoint and Excel files as text
//!   3d           what an STL, OBJ or 3MF file's shape measures
//!   image        a description and the text in it, from the captioner
//!   audio        a transcript of its first MAX_AUDIO_S seconds
//!   video        its stills described, where there are any, and its sound track transcribed
//!   unsupported  why nothing could be read, so the model can tell the user
//!
//! `Extractor` puts the pieces together and decodes nothing itself: `Parse` opens untrusted
//! bytes (outside this process), and `Caption` and `Transcribe` are the two optional models. No
//! file makes it fail: what goes wrong is in the result's warnings.

use std::any::Any;
use std::collections::hash_map::RandomState;
use std::collections::VecDeque;
use std::hash::BuildHasher;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::audio::AudioMeta;
use crate::image::ImageMeta;
use crate::limits::*;
use crate::office::{self, Office};
use crate::pdf::{self, Pdf};
use crate::shape::{self, Shape};
use crate::sniff::{sniff, IMAGES, RECORDINGS};
use crate::text::{self, cap, clean_name, commas, mb, strip, Kind};
use crate::video::{Sound, Video, NO_PICTURES};
use crate::{Error, Result, Rgb};

/// Why an iPhone photo did not open, by what its owner can do about it.
const NO_HEIC: &str = if cfg!(windows) {
    "this PC has no codec for HEIC and AVIF pictures; install HEIF Image Extensions and HEVC Video \
     Extensions from the Microsoft Store, or export it as JPEG or PNG"
} else if cfg!(target_os = "macos") {
    "this version of macOS cannot open it; export it as JPEG or PNG"
} else {
    "HEIC and AVIF pictures are read on Macs and Windows PCs only; export it as JPEG or PNG"
};

/// Opens untrusted files, each call for at most `limit` (Error::Timeout past it).
pub trait Parse: Send + Sync {
    /// See image::open.
    fn image(
        &self,
        data: &[u8],
        max_pixels: usize,
        side: usize,
        limit: Duration,
    ) -> Result<(Rgb, ImageMeta)>;
    /// See audio::read.
    fn audio(&self, data: &[u8], max_s: f64, limit: Duration) -> Result<(Vec<f32>, AudioMeta)>;
    /// See video::read; with stills when something can decode them.
    fn video(&self, data: &[u8], max_s: f64, side: usize, limit: Duration) -> Result<Video>;
    /// See pdf::read.
    fn pdf(&self, data: &[u8], limits: &pdf::Limits, limit: Duration) -> Result<Pdf>;
    /// See office::read.
    fn office(
        &self,
        data: &[u8],
        text_chars: usize,
        rows: usize,
        limit: Duration,
    ) -> Result<Office>;
    /// See shape::read.
    fn shape(
        &self,
        data: &[u8],
        format: shape::Format,
        side: usize,
        limit: Duration,
    ) -> Result<Shape>;
}

/// What to ask a captioner for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Want {
    Description,
    Text,
    Both,
}

/// What an image model made of a picture; what was not asked for is empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Captioned {
    pub model: String,
    pub description: String,
    pub text: String,
}

/// The image model: a picture into words.
pub trait Caption: Send + Sync {
    fn caption(&self, image: &Rgb, want: Want) -> Result<Captioned>;
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Transcript {
    pub model: String,
    pub text: String,
}

/// The speech model: mono samples at audio::SAMPLE_RATE into words.
pub trait Transcribe: Send + Sync {
    fn transcribe(&self, samples: &[f32]) -> Result<Transcript>;
}

/// The two optional models, each None while it is not installed.
pub trait Models: Send + Sync {
    fn captioner(&self) -> Option<Arc<dyn Caption>>;
    fn transcriber(&self) -> Option<Arc<dyn Transcribe>>;
}

/// Which of the owner's switches are on (Settings, Photos and recordings).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Switches {
    pub photos: bool,
    pub recordings: bool,
}

/// An attached file as it came.
#[derive(Debug, Clone, Copy)]
pub struct File<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub mime: Option<&'a str>,
}

/// One file as text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Attachment {
    pub kind: &'static str,
    pub name: String,
    pub bytes: usize,
    pub text: String,
    pub meta: Map<String, Value>,
    pub warnings: Vec<String>,
    /// How long reading it took.
    pub ms: f64,
}

impl Attachment {
    fn new(kind: &'static str, file: &File) -> Attachment {
        Attachment {
            kind,
            name: file.name.to_string(),
            bytes: file.data.len(),
            text: String::new(),
            meta: Map::new(),
            warnings: Vec::new(),
            ms: 0.0,
        }
    }

    fn unsupported(file: &File, why: impl Into<String>) -> Attachment {
        let mut a = Attachment::new("unsupported", file);
        a.warn(why);
        a
    }

    fn set(&mut self, key: &str, value: impl Into<Value>) {
        self.meta.insert(key.into(), value.into());
    }

    fn warn(&mut self, why: impl Into<String>) {
        self.warnings.push(why.into());
    }

    /// Sets the text, cut to TEXT_CHARS; true when it was.
    fn put(&mut self, text: &str, what: &str) -> bool {
        let (kept, cut) = cap(text, TEXT_CHARS, what);
        self.text = kept.into_owned();
        cut
    }
}

/// The per-message limits, before anything is decoded. The error is what the chat shows.
pub fn check_limits(
    sizes: impl ExactSizeIterator<Item = usize>,
) -> std::result::Result<(), String> {
    let files = sizes.len();
    if files > MAX_FILES {
        return Err(format!(
            "{files} files attached; the limit is {MAX_FILES} per message."
        ));
    }
    let total = sizes.sum();
    if total > MAX_TOTAL_BYTES {
        return Err(format!(
            "Attachments total {}; the limit is {} per message.",
            mb(total),
            mb(MAX_TOTAL_BYTES)
        ));
    }
    Ok(())
}

const ARCHIVE: &str =
    "Archives are not supported (Word, Excel and PowerPoint files are); attach the files inside \
     it, or export the document as PDF or plain text.";
const BINARY: &str =
    "This looks like a binary file that is not text, PDF, image or audio, so it cannot be read.";

/// The model for one kind of file, or what to tell the user to do to have one.
enum Model<T: ?Sized> {
    Ready(Arc<T>),
    Missing(String),
}

fn model<T: ?Sized>(
    on: bool,
    get: impl FnOnce() -> Option<Arc<T>>,
    does: &str,
    add: &str,
) -> Model<T> {
    if !on {
        return Model::Missing(format!(
            "To have Brahma {does}, turn it on in Settings, under Photos and recordings."
        ));
    }
    match get() {
        Some(m) => Model::Ready(m),
        None => Model::Missing(format!(
            "To have Brahma {does}, add the model in Settings, under Photos and recordings, or \
             run: brahma models add {add}. It runs on this machine."
        )),
    }
}

/// What a result depends on besides the clock: the file's bytes (as two keyed hashes and their
/// length), its name and type, and for each model whether it is installed and switched on.
type Key = (
    u64,
    u64,
    usize,
    String,
    Option<String>,
    Switches,
    bool,
    bool,
);

pub struct Extractor {
    parse: Arc<dyn Parse>,
    models: Arc<dyn Models>,
    times: Times,
    slots: Arc<Slots>,
    seeds: [RandomState; 2],
    /// Recent results, the latest used last.
    cache: Mutex<VecDeque<(Key, Attachment)>>,
}

impl Extractor {
    pub fn new(parse: Arc<dyn Parse>, models: Arc<dyn Models>, times: Times) -> Extractor {
        Extractor {
            parse,
            models,
            times,
            slots: Arc::new(Slots {
                free: Mutex::new(MODEL_WORKERS),
                freed: Condvar::new(),
            }),
            seeds: [RandomState::new(), RandomState::new()],
            cache: Mutex::new(VecDeque::new()),
        }
    }

    /// A message's files as text, one after the other: this blocks, for minutes when a model
    /// reads them. A file read recently gives the same result again. Err: a per-message limit.
    pub fn files(
        &self,
        files: &[File],
        on: Switches,
    ) -> std::result::Result<Vec<Attachment>, String> {
        check_limits(files.iter().map(|f| f.data.len()))?;
        Ok(files.iter().map(|f| self.cached(f, on)).collect())
    }

    /// A picture's RGB pixels, no longer than `side`: for a model that reads pictures itself, or to
    /// draw over.
    pub fn picture(&self, data: &[u8], side: usize) -> Result<(Rgb, ImageMeta)> {
        self.parse
            .image(data, MAX_IMAGE_PIXELS, side, self.times.parse)
    }

    /// Four views of a 3D model (shape::VIEWS), for a model that reads pictures itself. None for
    /// any other file, and for one that can't be drawn.
    pub fn views(&self, file: &File) -> Option<Rgb> {
        let format = is_shape(file.name, file.data)?;
        let drawn = self
            .parse
            .shape(file.data, format, IMAGE_SIDE, self.times.parse);
        drawn.ok()?.views
    }

    fn cached(&self, file: &File, on: Switches) -> Attachment {
        let key: Key = (
            self.seeds[0].hash_one(file.data),
            self.seeds[1].hash_one(file.data),
            file.data.len(),
            clean_name(file.name),
            file.mime.map(str::to_string),
            on,
            self.models.captioner().is_some(),
            self.models.transcriber().is_some(),
        );
        let mut cache = lock(&self.cache);
        if let Some(hit) = cache.iter().position(|(k, _)| *k == key) {
            if let Some(entry) = cache.remove(hit) {
                let found = entry.1.clone();
                cache.push_back(entry);
                return found;
            }
        }
        drop(cache);
        let a = self.file(file, on);
        let slow = |w: &String| w.contains("took longer") || w.contains("ran out of time");
        if !a.warnings.iter().any(slow) {
            let mut cache = lock(&self.cache);
            cache.retain(|(k, _)| *k != key);
            cache.push_back((key, a.clone()));
            while cache.len() > CACHE_ITEMS {
                cache.pop_front();
            }
        }
        a
    }

    /// One file as text. The type comes from its first bytes; the name and the MIME type only
    /// decide between text and code.
    pub fn file(&self, file: &File, on: Switches) -> Attachment {
        let t0 = Instant::now();
        let name = clean_name(file.name);
        let file = File {
            name: &name,
            ..*file
        };
        let size = file.data.len();
        let mut a = if size > MAX_FILE_BYTES {
            let why = format!(
                "File is {}; the limit is {} per file.",
                mb(size),
                mb(MAX_FILE_BYTES)
            );
            let mut a = Attachment::unsupported(&file, why);
            a.set("reason", "too_large");
            a
        } else if size == 0 {
            Attachment::unsupported(&file, "The file is empty.")
        } else {
            let format = sniff(file.data);
            // a mistake in a reader must not break the chat
            let mut a = catch_unwind(AssertUnwindSafe(|| self.read(&file, format, on)))
                .unwrap_or_else(|p| {
                    log::error!(
                        "reading an attached {format} file failed: {}",
                        panicked(&*p)
                    );
                    Attachment::unsupported(&file, "Could not read the file (an internal error).")
                });
            let ext = text::extension(&name);
            let claimed = match ext.as_str() {
                "jpg" | "jpeg" => "jpeg",
                "png" | "gif" | "webp" | "pdf" | "wav" | "mp3" | "m4a" | "heic" => ext.as_str(),
                _ => format,
            };
            if claimed != format {
                a.warnings.insert(
                    0,
                    format!(
                        "The name says .{ext} but the content is {format}; it was read as {format}."
                    ),
                );
            }
            a
        };
        a.ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
        a
    }

    fn read(&self, file: &File, format: &'static str, on: Switches) -> Attachment {
        if let Some(shape) = shape::format(file.name, format, file.data) {
            return self.shape(file, format, shape);
        }
        match format {
            "text" => plain(file),
            "pdf" => self.pdf(file, on),
            "zip" => self.office(file),
            "mp4" => self.video(file, on),
            f if IMAGES.contains(&f) => self.image(file, f, on),
            f if RECORDINGS.contains(&f) => self.audio(file, f, on),
            f => {
                let mut a = Attachment::unsupported(file, BINARY);
                a.set("format", f);
                a
            }
        }
    }

    fn captioner(&self, on: Switches) -> Model<dyn Caption> {
        let get = || self.models.captioner();
        model(on.photos, get, "describe photos", "vision")
    }

    fn transcriber(&self, on: Switches) -> Model<dyn Transcribe> {
        let get = || self.models.transcriber();
        model(on.recordings, get, "transcribe recordings", "audio")
    }

    /// Asks the image model about a picture, for at most `limit`.
    fn caption(
        &self,
        model: &Arc<dyn Caption>,
        image: Rgb,
        want: Want,
        limit: Duration,
    ) -> Result<Captioned> {
        let model = model.clone();
        let mut c = self.slots.run(limit, move || model.caption(&image, want))?;
        c.description = strip(&c.description).to_string();
        c.text = strip(&c.text).to_string();
        if c.model.is_empty() {
            c.model = "an image model".into();
        }
        Ok(c)
    }

    fn transcribe(&self, model: &Arc<dyn Transcribe>, samples: Vec<f32>) -> Result<Transcript> {
        let model = model.clone();
        let run = move || model.transcribe(&samples);
        let mut t = self.slots.run(self.times.transcribe, run)?;
        t.text = strip(&t.text).to_string();
        if t.model.is_empty() {
            t.model = "a speech model".into();
        }
        Ok(t)
    }

    fn pdf(&self, file: &File, on: Switches) -> Attachment {
        let captioner = self.captioner(on);
        let limits = pdf::Limits {
            pages: PDF_PAGES,
            text_chars: TEXT_CHARS,
            ocr_pages: match captioner {
                Model::Ready(_) => PDF_OCR_PAGES,
                Model::Missing(_) => 0,
            },
            max_pixels: MAX_IMAGE_PIXELS,
            side: IMAGE_SIDE,
            max_image_bytes: MAX_FILE_BYTES,
        };
        let mut a = Attachment::new("pdf", file);
        let pdf = match self.parse.pdf(file.data, &limits, self.times.pdf) {
            Ok(p) => p,
            Err(Error::Timeout(e)) => {
                a.warn(format!("Could not read the PDF: it {e}."));
                return a;
            }
            Err(e) => {
                return Attachment::unsupported(file, format!("Not a readable PDF ({e})."));
            }
        };
        a.set("pages", pdf.pages);
        if pdf.encrypted {
            a.set("encrypted", true);
            a.warn("The PDF is password-protected; it cannot be read.");
            return a;
        }
        let mut texts = pdf.texts;
        a.set("pages_read", texts.len());
        if pdf.pages > texts.len() {
            a.warn(format!(
                "Only the first {} of {} pages are used.",
                texts.len(),
                pdf.pages
            ));
        }
        let blank = texts.iter().filter(|t| t.is_empty()).count();
        if blank > 0 && blank == texts.len() {
            // no text layer at all, likely a scan: the captioner reads a few pages
            let (read, how) = match &captioner {
                Model::Ready(c) => (self.ocr(c, pdf.scans, &mut a), String::new()),
                Model::Missing(how) => (Vec::new(), format!(" without the photo model. {how}")),
            };
            let mut pages: Vec<usize> = Vec::new();
            for (page, text) in read {
                if let Some(t) = texts.get_mut(page) {
                    *t = text;
                    pages.push(page + 1);
                }
            }
            if pages.is_empty() {
                let end = if how.is_empty() { "." } else { &how };
                a.warn(format!(
                    "This PDF has no extractable text (it may be scanned). OCR is not done for \
                     PDFs{end}"
                ));
            } else {
                let list: Vec<String> = pages.iter().map(usize::to_string).collect();
                a.warn(format!(
                    "No text layer (a scan?). Pages {} were read by the image model, which can \
                     misread text; other pages were not read.",
                    list.join(", ")
                ));
                a.set("ocr_pages", pages);
            }
        } else if blank > 0 {
            a.warn(format!(
                "{blank} page(s) have no text layer and were skipped."
            ));
        }
        let parts: Vec<String> = texts
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(i, t)| format!("[page {}]\n{t}", i + 1))
            .collect();
        if a.put(&parts.join("\n\n"), "PDF") {
            a.set("truncated", true);
            a.warn(format!(
                "Long PDF: only the first {} characters are used.",
                commas(TEXT_CHARS)
            ));
        }
        a.set("chars", a.text.chars().count());
        a
    }

    /// The text the captioner reads on scanned pages: (page from 0, text), under one time limit.
    fn ocr(
        &self,
        captioner: &Arc<dyn Caption>,
        scans: Vec<(usize, Rgb)>,
        a: &mut Attachment,
    ) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        let deadline = Instant::now() + self.times.caption;
        for (page, image) in scans {
            let Some(left) = left(deadline) else { break };
            match self.caption(captioner, image, Want::Text, left) {
                Ok(c) => {
                    let said = c.text.to_lowercase();
                    if !matches!(said.as_str(), "" | "none" | "none." | "no text") {
                        out.push((page, c.text));
                    }
                }
                Err(Error::Timeout(_)) => {
                    a.warn("OCR of the scanned pages ran out of time.");
                    break;
                }
                Err(e) => log::warn!("reading a scanned page failed: {e}"),
            }
        }
        out
    }

    fn image(&self, file: &File, format: &str, on: Switches) -> Attachment {
        let mut a = Attachment::new("image", file);
        let (image, meta) = match self.picture(file.data, IMAGE_SIDE) {
            Ok(r) => r,
            Err(Error::Timeout(e)) => {
                a.warn(format!("Could not decode the image: it {e}."));
                return a;
            }
            Err(e) => {
                let why = match e {
                    Error::TooLarge(_) => format!(
                        "the image is too large (over {} megapixels)",
                        MAX_IMAGE_PIXELS / 1_000_000
                    ),
                    Error::Unsupported(_) if format == "heic" => NO_HEIC.into(),
                    Error::Unsupported(_) => {
                        "not an image format this node opens (PNG, JPEG, GIF, WebP, BMP, TIFF)"
                            .into()
                    }
                    e => e.to_string(),
                };
                return Attachment::unsupported(file, format!("Could not open the image: {why}."));
            }
        };
        a.set("width", meta.width);
        a.set("height", meta.height);
        a.set("format", meta.format);
        a.set("scaled_to", vec![image.width, image.height]);
        if let Some(n) = meta.frames {
            a.set("frames", n);
            a.warn(format!(
                "Animated image: only the first of {n} frames is used."
            ));
        }
        let captioner = match self.captioner(on) {
            Model::Ready(c) => c,
            Model::Missing(how) => {
                a.text =
                    "No description available. Only the image's size and format are known.".into();
                a.warn(format!(
                    "Brahma only knows the image's size and format. {how}"
                ));
                return a;
            }
        };
        let c = match self.caption(&captioner, image, Want::Both, self.times.caption) {
            Ok(c) => c,
            Err(Error::Timeout(e)) => {
                a.text = "No description available (captioning timed out).".into();
                a.warn(format!(
                    "Captioning {e}; only the image's size and format are known."
                ));
                return a;
            }
            Err(e) => {
                a.text = "No description available (captioning failed).".into();
                a.warn(format!(
                    "Captioning failed ({e}); only the image's size and format are known."
                ));
                return a;
            }
        };
        let said = c.text.to_lowercase();
        let seen = match said.trim_end_matches('.') {
            "" | "none" | "no text" | "there is no text" | "n/a" => {
                "Text in the image: none found.".to_string()
            }
            _ => format!(
                "Text in the image (machine-read, may contain errors): {}",
                c.text
            ),
        };
        a.text = format!(
            "Description (machine-generated by {}; it can be wrong): {}\n{seen}",
            c.model,
            or(&c.description, "(none)")
        );
        a.set("captioner", c.model);
        a
    }

    fn audio(&self, file: &File, format: &str, on: Switches) -> Attachment {
        let max_s = f64::from(MAX_AUDIO_S);
        let (samples, meta) = match self.parse.audio(file.data, max_s, self.times.parse) {
            Ok(r) => r,
            Err(e) => {
                let why = match e {
                    Error::Timeout(e) => format!("Could not read the audio: it {e}."),
                    e => format!("Could not read the audio ({e})."),
                };
                let mut a = Attachment::unsupported(file, why);
                a.set("format", format);
                return a;
            }
        };
        let mut a = Attachment::new("audio", file);
        a.set("duration_s", meta.duration_s);
        a.set("sample_rate", meta.sample_rate);
        a.set("channels", meta.channels);
        if let Some(bits) = meta.bits {
            a.set("bits", bits);
        }
        a.set("format", format);
        if meta.damaged {
            a.warn("Part of the recording is damaged and was skipped.");
        }
        if meta.duration_s > max_s {
            a.warn(format!(
                "Long recording: only the first {} minutes of {:.1} are transcribed.",
                MAX_AUDIO_S / 60,
                meta.duration_s / 60.0
            ));
            a.set("transcribed_s", MAX_AUDIO_S);
        }
        let transcriber = match self.transcriber(on) {
            Model::Ready(t) => t,
            Model::Missing(how) => {
                a.text =
                    "No transcript available. Only the recording's length and format are known."
                        .into();
                a.warn(format!(
                    "Brahma only knows the recording's length and format. {how}"
                ));
                return a;
            }
        };
        match self.transcribe(&transcriber, samples) {
            Ok(t) => {
                if t.text.is_empty() {
                    a.warn("No speech was recognised.");
                }
                a.text = spoken("Transcript", &t);
                a.set("transcriber", t.model);
            }
            Err(Error::Timeout(e)) => {
                a.text = "No transcript available (transcription timed out).".into();
                a.warn(format!("Transcription {e}."));
            }
            Err(e) => {
                a.text = "No transcript available (transcription failed).".into();
                a.warn(format!("Transcription failed ({e})."));
            }
        }
        a
    }

    /// A video as a description of its stills, where something decoded any, and a transcript of
    /// its sound track. No model watches the video itself.
    fn video(&self, file: &File, on: Switches) -> Attachment {
        let max_s = f64::from(MAX_AUDIO_S);
        let video = match self
            .parse
            .video(file.data, max_s, IMAGE_SIDE, self.times.video)
        {
            Ok(v) => v,
            // a voice recording in an MP4 or WebM container
            Err(Error::Unreadable(e)) if e == NO_PICTURES => {
                let mp4 = file.data.get(4..8) == Some(b"ftyp");
                return self.audio(file, if mp4 { "m4a" } else { "webm" }, on);
            }
            Err(e) => {
                let why = match e {
                    Error::Timeout(e) => format!("Could not read the video: it {e}."),
                    e => format!("Could not read the video ({e})."),
                };
                let mut a = Attachment::unsupported(file, why);
                a.set("format", "video");
                return a;
            }
        };
        let mut a = Attachment::new("video", file);
        let m = video.meta;
        let mut lines = vec![format!(
            "Video: {} s, {}x{}, {}.",
            general(m.duration_s),
            m.width,
            m.height,
            m.codec
        )];
        a.set("format", "video");
        a.set("width", m.width);
        a.set("height", m.height);
        a.set("duration_s", m.duration_s);
        a.set("codec", m.codec);
        a.set("fps", m.fps);
        self.describe(video.stills, on, &mut lines, &mut a);
        match video.sound {
            Sound::Silent => lines.push("Sound: none.".into()),
            Sound::Unreadable(e) => a.warn(format!("The sound track could not be read ({e}).")),
            Sound::Track(samples, meta) => {
                if meta.damaged {
                    a.warn("Part of the sound track is damaged and was skipped.");
                }
                match self.transcriber(on) {
                    Model::Missing(how) => {
                        a.warn(format!("The sound track is not transcribed. {how}"));
                    }
                    Model::Ready(t) => {
                        match self.transcribe(&t, samples) {
                            Ok(t) => {
                                lines.push(spoken("Sound track transcript", &t));
                                a.set("transcriber", t.model);
                            }
                            Err(Error::Timeout(e)) => a.warn(format!("Transcription {e}.")),
                            Err(e) => a.warn(format!("Transcription failed ({e}).")),
                        }
                        if meta.duration_s > max_s {
                            a.warn(format!(
                                "Only the first {} minutes of sound are transcribed.",
                                MAX_AUDIO_S / 60
                            ));
                        }
                    }
                }
            }
        }
        a.text = lines.join("\n");
        a
    }

    /// A video's stills in words, a line each, under one time limit.
    fn describe(
        &self,
        stills: Vec<(f64, Rgb)>,
        on: Switches,
        lines: &mut Vec<String>,
        a: &mut Attachment,
    ) {
        if stills.is_empty() {
            a.warn(if crate::system::lacks_media_features() {
                "The video's pictures were not read: this copy of Windows has no media features. \
                 On Windows N, add the Media Feature Pack in Settings, under Optional features. \
                 Only the video's sound track is read."
            } else {
                "The video's pictures were not read: this node cannot decode them. Only its \
                 sound track is read."
            });
            return;
        }
        a.warn(format!(
            "Only {} still picture{} from the video and its sound track are read; nothing \
             watches the motion between them.",
            stills.len(),
            if stills.len() == 1 { "" } else { "s" }
        ));
        let captioner = match self.captioner(on) {
            Model::Ready(c) => c,
            Model::Missing(how) => {
                a.warn(format!("The pictures are not described. {how}"));
                return;
            }
        };
        let deadline = Instant::now() + self.times.caption;
        let mut by = None;
        for (t, image) in stills {
            let said = match left(deadline) {
                Some(left) => self.caption(&captioner, image, Want::Description, left),
                None => Err(Error::Timeout(String::new())),
            };
            let said = match said {
                Ok(c) => {
                    by = Some(c.model);
                    or(&c.description, "(none)").to_string()
                }
                Err(Error::Timeout(_)) => {
                    a.warn("Describing the pictures ran out of time; the rest are not described.");
                    break;
                }
                Err(e) => format!("(not described: {e})"),
            };
            let s = t.max(0.0) as u64;
            lines.push(format!("Picture at {}:{:02}: {said}", s / 60, s % 60));
        }
        if let Some(model) = by {
            lines.insert(
                1,
                format!("The pictures are described by {model}; it can be wrong."),
            );
            a.set("captioner", model);
        }
    }

    fn shape(&self, file: &File, sniffed: &str, format: shape::Format) -> Attachment {
        match self.parse.shape(file.data, format, 0, self.times.parse) {
            Ok(shape) => {
                let mut a = Attachment::new("3d", file);
                a.meta = shape.meta;
                a.put(&shape.text, "description");
                a
            }
            Err(e) => {
                let why = match e {
                    Error::Timeout(e) => format!("Could not measure the 3D model: it {e}."),
                    e => format!("Could not measure the 3D model ({e})."),
                };
                // what is written in it can still be read
                let mut a = if sniffed == "text" {
                    plain(file)
                } else {
                    Attachment::unsupported(file, "")
                };
                a.warnings.retain(|w| !w.is_empty());
                a.warnings.insert(0, why);
                a
            }
        }
    }

    fn office(&self, file: &File) -> Attachment {
        let parsed = self
            .parse
            .office(file.data, TEXT_CHARS, SHEET_ROWS, self.times.parse);
        let office = match parsed {
            Ok(o) => o,
            Err(e) => {
                let why = match e {
                    Error::Timeout(e) => format!("Could not read the file: it {e}."),
                    Error::Unsupported(e) if e == office::NOT_OFFICE => ARCHIVE.into(),
                    e => format!("Could not read the document ({e})."),
                };
                let mut a = Attachment::unsupported(file, why);
                a.set("format", "zip");
                return a;
            }
        };
        let mut a = Attachment::new("office", file);
        a.meta = office.meta;
        let format = a.meta.get("format").and_then(Value::as_str);
        let sheet = format == Some("xlsx");
        let what = match format {
            Some("pptx") => "presentation",
            Some("xlsx") => "spreadsheet",
            _ => "document",
        };
        if a.put(&office.text, what) {
            a.warn(format!(
                "Long {what}: only the first {} characters are used.",
                commas(TEXT_CHARS)
            ));
        }
        if a.meta.contains_key("rows_capped") {
            a.warn(format!(
                "Only the first {} rows of a sheet are read.",
                commas(SHEET_ROWS)
            ));
        }
        if sheet {
            a.warn(
                "A formula is read as the value saved with it; dates may show as serial numbers.",
            );
        }
        if text::is_blank(&a.text) {
            a.warn(format!(
                "No text was found in this {what} (pictures and charts are not read)."
            ));
        }
        a
    }
}

/// The 3D format of a file this node reads as a shape.
pub fn is_shape(name: &str, data: &[u8]) -> Option<shape::Format> {
    if data.len() > MAX_FILE_BYTES {
        return None;
    }
    shape::format(name, sniff(data), data)
}

/// A text or source file.
fn plain(file: &File) -> Attachment {
    let (raw, encoding) = text::decode(file.data);
    let body = raw.replace("\r\n", "\n").replace('\0', "");
    let (kind, key, value) = match text::kind(file.name, file.mime) {
        Kind::Code(lang) => ("code", "lang", lang),
        Kind::Text(format) => ("text", "format", format),
    };
    let mut a = Attachment::new(kind, file);
    let chars = body.chars().count();
    let lines = body.matches('\n').count() + usize::from(!body.is_empty());
    a.meta = [
        ("encoding", json!(encoding)),
        ("chars", json!(chars)),
        ("lines", json!(lines)),
        (key, json!(value)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    if encoding == "latin-1" {
        a.warn("Not valid UTF-8; read as Latin-1, so some characters may be wrong.");
    }
    if a.put(&body, "file") {
        a.set("truncated", true);
        a.warn(format!(
            "Long file: only the first {} of {} characters are used.",
            commas(TEXT_CHARS),
            commas(chars)
        ));
    }
    if text::is_blank(&body) {
        a.warn("The file is empty.");
    }
    a
}

fn or<'a>(s: &'a str, empty: &'a str) -> &'a str {
    if s.is_empty() {
        empty
    } else {
        s
    }
}

/// A transcript under the line that says a model wrote it.
fn spoken(what: &str, t: &Transcript) -> String {
    let (text, _) = cap(&t.text, TEXT_CHARS, "transcript");
    format!(
        "{what} (machine-generated by {}; it can mishear words):\n{}",
        t.model,
        or(&text, "(no speech found)")
    )
}

/// What is left until `deadline`, when it is worth starting another model run.
fn left(deadline: Instant) -> Option<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    (left > Duration::from_secs(1)).then_some(left)
}

/// A number with six significant digits and no trailing zeros (Python's `:g`, below a million).
fn general(x: f64) -> String {
    let whole = if x >= 1.0 { x.log10() as usize + 1 } else { 1 };
    let s = format!("{x:.*}", 6usize.saturating_sub(whole));
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn panicked(p: &(dyn Any + Send)) -> &str {
    p.downcast_ref::<&str>()
        .copied()
        .or_else(|| p.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown")
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many model runs may go on at once. A run past its time limit can't be stopped: the chat
/// goes on without it, and it keeps its slot until it is through.
struct Slots {
    free: Mutex<usize>,
    freed: Condvar,
}

/// A taken slot, free again when dropped.
struct Slot(Arc<Slots>);

impl Drop for Slot {
    fn drop(&mut self) {
        *lock(&self.0.free) += 1;
        self.0.freed.notify_one();
    }
}

impl Slots {
    /// Runs `f` on its own thread and waits at most `limit` for a slot and its answer.
    fn run<T: Send + 'static>(
        self: &Arc<Self>,
        limit: Duration,
        f: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let deadline = Instant::now() + limit;
        let late = || Error::Timeout(format!("took longer than {:.0} s", limit.as_secs_f64()));
        let (mut free, waited) = self
            .freed
            .wait_timeout_while(lock(&self.free), limit, |free| *free == 0)
            .unwrap_or_else(PoisonError::into_inner);
        if waited.timed_out() {
            return Err(late());
        }
        *free -= 1;
        drop(free);
        let slot = Slot(self.clone());
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("brahma-media".into())
            .spawn(move || {
                let r = f();
                drop(slot);
                // nobody listens past the time limit
                let _ = tx.send(r);
            })
            .map_err(|e| Error::Unreadable(format!("no thread for the model: {e}")))?;
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(late()),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(Error::Unreadable("the model stopped unexpectedly".into()))
            }
        }
    }
}

#[cfg(test)]
#[path = "extract_tests.rs"]
mod tests;
