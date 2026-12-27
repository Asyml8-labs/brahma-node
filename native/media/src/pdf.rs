// SPDX-License-Identifier: AGPL-3.0-only
//! The text of a PDF, page by page, and the pictures of a scanned one.
//!
//! lopdf reads the file's structure: objects, compressed streams, damaged cross-reference tables
//! and encryption that opens without a password. What a page says is worked out here:
//!
//! * `lexer`   the tokens of content streams, CMaps and Type 1 fonts
//! * `content` runs a page's instructions, forms included, to find each string's place
//! * `fonts`, `cmap`, `cff`, `builtin`  from the bytes of a string to characters and widths
//! * `layout`  from placed strings to lines of text
//! * `scan`    the largest picture on a page, for a document without a text layer
//!
//! The file is untrusted. Every stream has a limit on its unpacked size, everything unpacked and
//! drawn counts against one budget for the document ([`Work`]), and nothing here calls itself
//! deeper than [`MAX_FORMS`].

mod builtin;
mod cff;
mod cmap;
mod content;
mod fonts;
mod layout;
mod lexer;
mod scan;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use lopdf::{DecompressError, Dictionary, Document, LoadOptions, Object, ObjectId, Stream};

use crate::{Error, Result, Rgb};
use content::Reader;
use fonts::Font;
use layout::Layout;

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Pages read.
    pub pages: usize,
    /// Reading stops once this much text is found.
    pub text_chars: usize,
    /// Scanned pages whose picture is returned (0: none).
    pub ocr_pages: usize,
    pub max_pixels: usize,
    pub side: usize,
    pub max_image_bytes: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pdf {
    pub pages: usize,
    /// Locked with a password: nothing was read.
    pub encrypted: bool,
    /// Text of each page read; empty for a page without a text layer.
    pub texts: Vec<String>,
    /// With no text layer at all: (page from 0, its largest picture).
    pub scans: Vec<(usize, Rgb)>,
}

/// Unpacked size of one page's or form's instructions.
const MAX_CONTENT: usize = 64 << 20;
/// Unpacked size of all streams that hold other objects, together.
const MAX_OBJECT_STREAMS: usize = 128 << 20;
/// Values in those streams, together. lopdf takes 120 bytes for each, however short.
const MAX_VALUES: usize = 4_000_000;
/// Forms drawn inside forms.
const MAX_FORMS: usize = 12;
/// Levels of the page tree.
const MAX_TREE: usize = 64;
/// Fonts kept from page to page.
const MAX_FONT_BYTES: usize = 64 << 20;

/// What is left of the work one document may cause, in bytes unpacked and read. It ends a file
/// whose forms draw each other many times over.
struct Work(usize);

impl Work {
    fn new() -> Work {
        Work(400_000_000)
    }

    fn spend(&mut self, bytes: usize) {
        self.0 = self.0.saturating_sub(bytes);
    }

    fn spent(&self) -> bool {
        self.0 == 0
    }

    /// The stream's contents, or `None` if they are damaged or larger than `max`.
    fn unpack(&mut self, stream: &Stream, max: usize) -> Option<Vec<u8>> {
        self.spend(1000 + stream.content.len());
        if self.spent() {
            return None;
        }
        let data = stream.get_plain_content_with_limit(max).ok();
        self.spend(data.as_ref().map_or(max, Vec::len));
        data
    }
}

/// The fonts read so far, by the address of their dictionary, which stays put while the
/// document is open.
#[derive(Default)]
struct Fonts {
    known: HashMap<*const Dictionary, Rc<Font>>,
    bytes: usize,
}

impl Fonts {
    fn get(&mut self, doc: &Document, dict: &Dictionary, work: &mut Work) -> Rc<Font> {
        let key: *const Dictionary = dict;
        if let Some(font) = self.known.get(&key) {
            return font.clone();
        }
        let font = Rc::new(Font::read(doc, dict, work));
        if self.bytes > MAX_FONT_BYTES {
            *self = Fonts::default();
        }
        self.bytes += font.size();
        self.known.insert(key, font.clone());
        font
    }
}

/// The value of `key`, followed through references.
fn get<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    dict.get_deref(key, doc).ok()
}

/// The dictionary at `key`.
fn find<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Dictionary> {
    get(doc, dict, key)?.as_dict().ok()
}

/// The first `N` numbers of the array at `key`.
fn numbers<const N: usize>(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<[f64; N]> {
    let list = get(doc, dict, key)?.as_array().ok()?.get(..N)?;
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(list) {
        *slot = doc.dereference(item).ok()?.1.as_float_f64().ok()?;
    }
    Some(out)
}

thread_local! {
    /// The bytes and values `object_streams_within_limit` may still unpack; lopdf takes a plain
    /// function.
    static OBJECT_STREAMS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// Unpacks the streams that hold other objects as lopdf comes to them, and leaves out those
/// past [`MAX_OBJECT_STREAMS`] and [`MAX_VALUES`]: lopdf itself only limits the bytes of each one.
fn object_streams_within_limit(id: ObjectId, object: &mut Object) -> Option<(ObjectId, Object)> {
    if let Object::Stream(stream) = object {
        if stream.dict.has_type(b"ObjStm") {
            let (bytes, values) = OBJECT_STREAMS.get();
            let unpacked = stream.decompress_with_limit(bytes);
            // Unpacking up to the limit is the work of the whole budget, also when it fails there.
            let bytes = match &unpacked {
                Err(lopdf::Error::Decompress(DecompressError::MemoryLimitExceeded { .. })) => 0,
                _ => bytes.saturating_sub(stream.content.len()),
            };
            // A value starts after white space or with a delimiter of its own.
            let starts = stream.content.windows(2).filter(|pair| {
                matches!(pair[1], b'/' | b'(' | b'<' | b'[')
                    || pair[0].is_ascii_whitespace() && !pair[1].is_ascii_whitespace()
            });
            let left = values.checked_sub(starts.count());
            OBJECT_STREAMS.set((bytes, left.unwrap_or(values)));
            unpacked.ok()?;
            left?;
        }
    }
    // An object from an object stream is kept as returned here, one from the file itself as it
    // is after the call. Object streams hold no streams, so those need no copy.
    let copy = match object {
        Object::Stream(_) => Object::Null,
        other => other.clone(),
    };
    Some((id, copy))
}

fn load(data: &[u8], force_reconstruct: bool) -> lopdf::Result<Document> {
    OBJECT_STREAMS.set((MAX_OBJECT_STREAMS, MAX_VALUES));
    let options = LoadOptions {
        filter: Some(object_streams_within_limit),
        max_decompressed_size: Some(MAX_OBJECT_STREAMS),
        force_reconstruct,
        ..LoadOptions::default()
    };
    Document::load_mem_with_options(data, options)
}

/// A page and the resources it uses, its own or from the tree above it.
struct Page<'a> {
    dict: &'a Dictionary,
    resources: Option<&'a Dictionary>,
}

/// The pages in order. A tree that loops back or repeats a page is read once.
fn pages(doc: &Document) -> Vec<Page<'_>> {
    let mut pages = Vec::new();
    let root = doc.catalog().ok().and_then(|c| find(doc, c, b"Pages"));
    let mut seen: HashSet<*const Dictionary> = HashSet::new();
    let mut stack = Vec::from_iter(root.map(|root| (root, None, 0)));
    while let Some((dict, above, depth)) = stack.pop() {
        if !seen.insert(dict) {
            continue;
        }
        let resources = find(doc, dict, b"Resources").or(above);
        match get(doc, dict, b"Kids").and_then(|k| k.as_array().ok()) {
            Some(kids) if depth < MAX_TREE => {
                let kids = kids.iter().rev();
                let kids = kids.filter_map(|kid| doc.dereference(kid).ok()?.1.as_dict().ok());
                stack.extend(kids.map(|kid| (kid, resources, depth + 1)));
            }
            Some(_) => {}
            None if depth > 0 || dict.has_type(b"Page") => pages.push(Page { dict, resources }),
            None => {}
        }
    }
    pages
}

/// The page's instructions; a page may split them over several streams.
fn content(doc: &Document, page: &Page, work: &mut Work) -> Vec<u8> {
    let mut out = Vec::new();
    let Some(contents) = get(doc, page.dict, b"Contents") else {
        return out;
    };
    let parts = match contents {
        Object::Array(parts) => &parts[..],
        one => std::slice::from_ref(one),
    };
    for part in parts {
        if let Ok((_, Object::Stream(stream))) = doc.dereference(part) {
            let left = MAX_CONTENT - out.len();
            out.extend(
                work.unpack(stream, left.saturating_sub(1))
                    .unwrap_or_default(),
            );
            out.push(b'\n');
        }
        if work.spent() || out.len() >= MAX_CONTENT {
            break;
        }
    }
    out
}

/// The page count of a locked file. Only text and pictures are encrypted, not the structure, so
/// it can be read by ignoring the lock; 0 where the page tree is inside an encrypted stream.
fn locked_pages(data: &[u8]) -> usize {
    let mut open = data.to_vec();
    let mut at = 0;
    while let Some(next) = open[at..].windows(8).position(|w| w == b"/Encrypt") {
        at += next + 1;
        open[at] = b'X';
    }
    let doc = load(&open, false).ok();
    doc.map_or(0, |doc| pages(&doc).len())
}

pub fn read(data: &[u8], limits: &Limits) -> Result<Pdf> {
    let unreadable = |e: lopdf::Error| Error::Unreadable(format!("the PDF is damaged: {e}"));
    let mut doc = load(data, false).map_err(unreadable)?;
    if doc.is_encrypted() {
        return Ok(Pdf {
            pages: locked_pages(data),
            encrypted: true,
            ..Pdf::default()
        });
    }
    // A cross-reference table can read well and still point at the wrong places.
    if pages(&doc).is_empty() {
        doc = load(data, true).map_err(unreadable)?;
    }
    let pages = pages(&doc);
    if pages.is_empty() {
        return Err(Error::Unreadable("the PDF has no pages".into()));
    }
    let mut work = Work::new();
    let mut fonts = Fonts::default();
    let mut pdf = Pdf {
        pages: pages.len(),
        ..Pdf::default()
    };
    let enough = limits.text_chars.saturating_add(limits.text_chars / 5);
    let mut total = 0;
    for page in pages.iter().take(limits.pages) {
        let content = content(&doc, page, &mut work);
        let mut reader = Reader {
            doc: &doc,
            fonts: &mut fonts,
            work: &mut work,
            layout: Layout::default(),
            max_chars: enough - total,
            active: Vec::new(),
        };
        reader.page(&content, page.resources);
        let text = reader.layout.finish();
        total += text.chars().count();
        pdf.texts.push(text);
        if total > enough {
            break;
        }
    }
    if pdf.texts.iter().all(String::is_empty) {
        let scanned = pages.iter().take(pdf.texts.len()).enumerate();
        for (i, page) in scanned.take(limits.ocr_pages) {
            // A budget of its own: the pictures are what is left to read.
            let mut work = Work::new();
            let content = content(&doc, page, &mut work);
            let picture = scan::largest(&doc, page.resources, &content, limits, &mut work);
            pdf.scans.extend(picture.map(|rgb| (i, rgb)));
        }
    }
    Ok(pdf)
}
