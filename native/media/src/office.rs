// SPDX-License-Identifier: AGPL-3.0-only
//! The text of a Word, PowerPoint or Excel file (.docx, .pptx, .xlsx): paragraphs, slides with
//! their notes, or each sheet's rows as tab-separated values (a formula gives the value saved
//! with it). Pictures, charts, comments and tracked changes are not read.
//!
//! The file is a zip archive of XML parts. Each part is read as a stream of elements, under a
//! limit on what one part and all of them together may unpack to, and a part that is not
//! well-formed to its end fails the file.

pub(crate) mod xml;
pub(crate) mod zip;

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use self::xml::{Event, Xml, COMPAT, DRAWING, NONE, RELS, SHEET, WORD};
use self::zip::Zip;
use crate::text::{clip, is_blank};
use crate::{Error, Result};

/// One XML part, unpacked.
const MEMBER_BYTES: u64 = 64 << 20;
/// Every part one file reads, unpacked (a zip bomb stops here).
const TOTAL_BYTES: u64 = 256 << 20;
/// The furthest column empty cells are written out to.
const MAX_COLUMN: usize = 4096;
/// The error for an archive that is something else.
pub const NOT_OFFICE: &str = "not a Word, Excel or PowerPoint file";

#[derive(Debug, Clone, PartialEq)]
pub struct Office {
    pub text: String,
    /// "format" (docx, pptx, xlsx) and what was read: paragraphs, slides, sheets.
    pub meta: Map<String, Value>,
}

/// The text of an Office file, at most twice `text_chars` characters of it (the caller trims to
/// `text_chars` and says so) and `rows` rows of each sheet.
pub fn read(data: &[u8], text_chars: usize, rows: usize) -> Result<Office> {
    let mut parts = Parts {
        zip: Zip::open(data)?,
        read: 0,
        member_bytes: MEMBER_BYTES,
    };
    parts.document(text_chars.saturating_mul(2), rows)
}

struct Parts<'a> {
    zip: Zip<'a>,
    read: u64,
    member_bytes: u64,
}

fn object(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

impl Parts<'_> {
    fn document(&mut self, room: usize, rows: usize) -> Result<Office> {
        let starts = |z: &Zip, p: &str| z.names().any(|n| n.starts_with(p));
        let (mut text, meta) = if self.zip.has("word/document.xml") {
            self.word(room)?
        } else if starts(&self.zip, "ppt/slides/slide") {
            self.slides(room)?
        } else if starts(&self.zip, "xl/worksheets/sheet") {
            self.sheets(room, rows)?
        } else {
            return Err(Error::Unsupported(NOT_OFFICE.into()));
        };
        text.truncate(clip(&text, room).len());
        Ok(Office {
            text,
            meta: object(meta),
        })
    }

    /// A part's bytes, its unpacked size checked against both limits before it is unpacked.
    fn part(&mut self, name: &str) -> Result<Vec<u8>> {
        let size = self.zip.size(name).unwrap_or(0);
        self.read = self.read.saturating_add(size);
        if size > self.member_bytes || self.read > TOTAL_BYTES {
            return Err(Error::TooLarge(
                "the document unpacks to more than this node reads".into(),
            ));
        }
        self.zip.read(name)
    }

    /// The parts named `prefix`, a number and ".xml", in the numbers' order.
    fn numbered(&self, prefix: &str) -> Vec<String> {
        let mut found: Vec<(usize, &str, &str)> = self
            .zip
            .names()
            .filter_map(|n| {
                let digits = n.strip_prefix(prefix)?.strip_suffix(".xml")?;
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let value = digits.trim_start_matches('0');
                Some((value.len(), value, n))
            })
            .collect();
        found.sort_unstable();
        found.into_iter().map(|(_, _, n)| n.to_string()).collect()
    }

    /// The links of a relationships part, in order.
    fn links(&mut self, name: &str) -> Result<Vec<Link>> {
        let raw = self.part(name)?;
        let text = xml::decode(&raw)?;
        let mut x = Xml::new(&text)?;
        let mut out = Vec::new();
        while let Some(ev) = x.next()? {
            if let (Event::Start(e), 2) = (ev, x.depth()) {
                out.push(Link {
                    id: e.attr(NONE, "Id").map(str::to_string),
                    kind: e.attr(NONE, "Type").unwrap_or("").to_string(),
                    target: e.attr(NONE, "Target").unwrap_or("").to_string(),
                });
            }
        }
        Ok(out)
    }

    /// The files a deck's or workbook's main part lists under `folder`, in the order shown, each
    /// with the "name" it gives them. The part names a relationship, and that names the file.
    fn listed(
        &mut self,
        folder: &str,
        part: &str,
        is_entry: fn(&xml::Element) -> bool,
    ) -> Result<Vec<(String, String)>> {
        let main = format!("{folder}{part}.xml");
        let rels = format!("{folder}_rels/{part}.xml.rels");
        if !self.zip.has(&main) || !self.zip.has(&rels) {
            return Ok(Vec::new());
        }
        let target: HashMap<Option<String>, String> = self
            .links(&rels)?
            .into_iter()
            .map(|l| (l.id, l.target.trim_start_matches('/').to_string()))
            .collect();
        let raw = self.part(&main)?;
        let text = xml::decode(&raw)?;
        let mut x = Xml::new(&text)?;
        let mut out = Vec::new();
        while let Some(ev) = x.next()? {
            let Event::Start(e) = ev else { continue };
            if !is_entry(&e) {
                continue;
            }
            let id = e.attr(RELS, "id").map(str::to_string);
            let t = target.get(&id).map(String::as_str).unwrap_or("");
            let file = if t.starts_with(folder) {
                t.to_string()
            } else {
                format!("{folder}{t}")
            };
            if self.zip.has(&file) {
                out.push((file, e.attr(NONE, "name").unwrap_or("").to_string()));
            }
        }
        Ok(out)
    }

    /// One line per paragraph, in document order. A text box is saved twice (mc:Choice and a VML
    /// mc:Fallback copy) inside an outer paragraph: the fallback is skipped, and a paragraph's
    /// line holds its own text, not the text of paragraphs nested in it.
    fn word(&mut self, room: usize) -> Result<(String, Value)> {
        let raw = self.part("word/document.xml")?;
        let text = xml::decode(&raw)?;
        let mut x = Xml::new(&text)?;
        // lines past `room` can't show: each one before them takes a character
        let mut lines: Vec<String> = Vec::new();
        let mut paragraphs = 0usize;
        let mut inside: Vec<(usize, usize)> = Vec::new(); // open paragraphs: (depth, line)
        let mut skip: Option<usize> = None; // the depth of the fallback being skipped
        let mut in_text = false; // in a w:t, before any element inside it
        while let Some(ev) = x.next()? {
            let depth = x.depth();
            match ev {
                Event::Start(e) => {
                    in_text = false;
                    if skip.is_some() || depth == 1 {
                        continue;
                    }
                    if e.is(COMPAT, "Fallback") {
                        skip = Some(depth);
                        continue;
                    }
                    if e.is(WORD, "p") {
                        inside.push((depth, paragraphs));
                        paragraphs += 1;
                        if lines.len() <= room {
                            lines.push(String::new());
                        }
                        continue;
                    }
                    let Some(line) = inside.last().and_then(|&(_, k)| lines.get_mut(k)) else {
                        continue;
                    };
                    if e.is(WORD, "t") {
                        in_text = true;
                    } else if e.is(WORD, "tab") {
                        line.push('\t');
                    } else if e.is(WORD, "br") || e.is(WORD, "cr") {
                        line.push('\n');
                    }
                }
                Event::End => {
                    in_text = false;
                    if skip.is_some_and(|d| depth < d) {
                        skip = None;
                    }
                    if inside.last().is_some_and(|&(d, _)| depth < d) {
                        inside.pop();
                    }
                }
                Event::Text(t) => {
                    if !in_text {
                        continue;
                    }
                    if let Some(line) = inside.last().and_then(|&(_, k)| lines.get_mut(k)) {
                        line.push_str(&t);
                    }
                }
            }
        }
        Ok((
            lines.join("\n"),
            json!({"format": "docx", "paragraphs": paragraphs}),
        ))
    }

    fn slides(&mut self, room: usize) -> Result<(String, Value)> {
        // The deck lists its slides in the order shown; a file's number need not match
        // (python-pptx leaves a moved slide in its old file).
        let mut slides: Vec<String> = self
            .listed("ppt/", "presentation", |e| {
                e.ns != NONE && e.local == "sldId"
            })?
            .into_iter()
            .map(|(f, _)| f)
            .filter(|f| f.starts_with("ppt/slides/"))
            .collect();
        if slides.is_empty() {
            slides = self.numbered("ppt/slides/slide");
        }
        let mut out: Vec<String> = Vec::new();
        let mut n = 0;
        for name in &slides {
            let mut text = self.runs(name, DRAWING, "p")?.paragraphs(room, |_| true);
            // Notes files are numbered in the order they were made, not by slide: the slide's
            // link file names its own.
            let file = name.rsplit('/').next().unwrap_or("");
            let rels = format!("ppt/slides/_rels/{file}.rels");
            let mut note = None;
            if self.zip.has(&rels) {
                let links = self.links(&rels)?;
                note = links
                    .iter()
                    .find(|l| l.kind.ends_with("/notesSlide"))
                    .map(|l| join("ppt/slides", &l.target));
            }
            if let Some(note) = note.filter(|f| self.zip.has(f)) {
                // not the slide number
                let words = |p: &str| !p.trim().chars().all(is_digit);
                let notes = self.runs(&note, DRAWING, "p")?.paragraphs(room, words);
                if !notes.is_empty() {
                    text.push_str("\nNotes: ");
                    text.push_str(&notes);
                }
            }
            n += text.chars().count();
            out.push(format!("[slide {}]\n{text}", out.len() + 1));
            if n > room {
                break;
            }
        }
        let meta = json!({"format": "pptx", "slides": slides.len(), "slides_read": out.len()});
        Ok((out.join("\n\n"), meta))
    }

    fn sheets(&mut self, room: usize, rows: usize) -> Result<(String, Value)> {
        let shared = if self.zip.has("xl/sharedStrings.xml") {
            self.runs("xl/sharedStrings.xml", SHEET, "si")?
        } else {
            Runs::default()
        };
        // The workbook lists its tabs in order, chart sheets too; its relationships say which
        // file each is. So a sheet's name comes from its own entry, not from its place among the
        // worksheet files.
        let mut tabs = self.listed("xl/", "workbook", |e| e.is(SHEET, "sheet"))?;
        tabs.retain(|(f, _)| f.starts_with("xl/worksheets/"));
        let names: HashMap<String, String> = tabs.iter().cloned().collect();
        let sheets: Vec<String> = if tabs.is_empty() {
            self.numbered("xl/worksheets/sheet")
        } else {
            tabs.into_iter().map(|(f, _)| f).collect()
        };
        let mut out: Vec<String> = Vec::new();
        let mut table = Table {
            shared: &shared,
            room,
            rows,
            used: 0,
            capped: false,
        };
        for name in &sheets {
            let raw = self.part(name)?;
            let lines = table.read(&xml::decode(&raw)?)?;
            let title = match names.get(name).filter(|n| !n.is_empty()) {
                Some(n) => n.clone(),
                None => (out.len() + 1).to_string(),
            };
            out.push(format!("[sheet {title}]\n{}", lines.join("\n")));
            if table.used > room {
                break;
            }
        }
        let mut meta = json!({"format": "xlsx", "sheets": sheets.len(), "sheets_read": out.len()});
        if table.capped {
            meta["rows_capped"] = json!(rows);
        }
        Ok((out.join("\n\n"), meta))
    }

    /// The text of the `t` elements inside each `outer` of a part.
    fn runs(&mut self, name: &str, ns: xml::Ns, outer: &str) -> Result<Runs> {
        let raw = self.part(name)?;
        let text = xml::decode(&raw)?;
        let mut x = Xml::new(&text)?;
        let mut runs = Runs::default();
        let mut inside: Vec<(usize, usize)> = Vec::new(); // open `outer`s: (depth, item)
        let mut ink = 0; // the end of the last run that is not blank
        let mut in_text = false;
        while let Some(ev) = x.next()? {
            let depth = x.depth();
            match ev {
                Event::Start(e) => {
                    in_text = !inside.is_empty() && e.is(ns, "t");
                    if e.is(ns, outer) {
                        inside.push((depth, runs.items.len()));
                        let at = runs.text.len();
                        runs.items.push(Run {
                            start: at,
                            end: at,
                            blank: true,
                        });
                    }
                }
                Event::End => {
                    in_text = false;
                    if inside.last().is_some_and(|&(d, _)| depth < d) {
                        if let Some(r) = inside.pop().and_then(|(_, i)| runs.items.get_mut(i)) {
                            r.end = runs.text.len();
                            r.blank = ink <= r.start;
                        }
                    }
                }
                Event::Text(t) => {
                    if in_text {
                        runs.text.push_str(&t);
                        if !is_blank(&t) {
                            ink = runs.text.len();
                        }
                    }
                }
            }
        }
        Ok(runs)
    }
}

struct Link {
    id: Option<String>,
    kind: String,
    target: String,
}

struct Run {
    start: usize,
    end: usize,
    blank: bool,
}

/// The texts of a part's paragraphs or shared strings, held once: one inside another is a part
/// of the same run.
#[derive(Default)]
struct Runs {
    text: String,
    items: Vec<Run>,
}

impl Runs {
    fn get(&self, i: usize) -> &str {
        self.items.get(i).map_or("", |r| &self.text[r.start..r.end])
    }

    /// The paragraphs that are not blank and that `keep` takes, a line each, up to the first
    /// that passes `room` characters.
    fn paragraphs(&self, room: usize, keep: fn(&str) -> bool) -> String {
        let mut out = String::new();
        let mut n = 0;
        for r in self.items.iter().filter(|r| !r.blank) {
            let p = &self.text[r.start..r.end];
            if !keep(p) {
                continue;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            let p = clip(p, room + 1);
            out.push_str(p);
            n += p.chars().count();
            if n > room {
                break;
            }
        }
        out
    }
}

/// Python's str.isdigit for one character: decimal digits, superscripts and circled digits, but
/// not fractions or the letters and marks for larger numbers.
fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
        || c.is_numeric()
            && !matches!(c, '¼'..='¾' | '\u{2150}'..='\u{218B}' | '\u{3007}'..='\u{33FF}')
}

/// posixpath.normpath(posixpath.join(folder, target)).
fn join(folder: &str, target: &str) -> String {
    if target.starts_with('/') {
        return target.to_string();
    }
    let mut out: Vec<&str> = Vec::new();
    for s in folder.split('/').chain(target.split('/')) {
        match s {
            "" | "." => {}
            ".." if out.last().is_some_and(|&l| l != "..") => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

/// A cell address's column, from 0: "A1" is 0, "AB12" is 27. None without an address.
fn column(address: &str) -> Option<usize> {
    let mut n = 0usize;
    for c in address.chars().take_while(|c| c.is_alphabetic()) {
        let v = match c.to_ascii_uppercase() {
            u @ 'A'..='Z' => u as usize - 64,
            _ => MAX_COLUMN + 2,
        };
        n = n.saturating_mul(26).saturating_add(v);
    }
    n.checked_sub(1)
}

struct Cell {
    depth: usize,
    kind: String,
    column: Option<usize>,
    /// The text of its first `v`.
    value: String,
    has_value: bool,
    /// The text of every `t` in it (kind inlineStr).
    inline: String,
}

/// Reads worksheets, counting the characters all of them give.
struct Table<'a> {
    shared: &'a Runs,
    room: usize,
    rows: usize,
    used: usize,
    capped: bool,
}

enum Reading {
    Nothing,
    Value,
    Inline,
}

impl Table<'_> {
    fn read(&mut self, text: &str) -> Result<Vec<String>> {
        let mut x = Xml::new(text)?;
        let mut lines = Vec::new();
        let mut seen = 0;
        let mut row: Option<(usize, Vec<String>)> = None; // (depth, cells)
        let mut cell: Option<Cell> = None;
        let mut reading = Reading::Nothing;
        let mut done = false; // the rest is only checked to be whole
        while let Some(ev) = x.next()? {
            let depth = x.depth();
            if done {
                continue;
            }
            match ev {
                Event::Start(e) => {
                    reading = Reading::Nothing;
                    if let Some(c) = cell.as_mut() {
                        if c.kind == "inlineStr" {
                            if e.is(SHEET, "t") {
                                reading = Reading::Inline;
                            }
                        } else if e.is(SHEET, "v") && depth == c.depth + 1 && !c.has_value {
                            c.has_value = true;
                            reading = Reading::Value;
                        }
                    } else if row.is_some() {
                        if e.is(SHEET, "c") {
                            cell = Some(Cell {
                                depth,
                                kind: e.attr(NONE, "t").unwrap_or("").to_string(),
                                column: column(e.attr(NONE, "r").unwrap_or("")),
                                value: String::new(),
                                has_value: false,
                                inline: String::new(),
                            });
                        }
                    } else if e.is(SHEET, "row") {
                        if seen >= self.rows {
                            self.capped = true;
                            done = true;
                            continue;
                        }
                        seen += 1;
                        row = Some((depth, Vec::new()));
                    }
                }
                Event::Text(t) => match (&reading, cell.as_mut()) {
                    (Reading::Inline, Some(c)) => c.inline.push_str(&t),
                    (Reading::Value, Some(c)) => c.value.push_str(&t),
                    _ => {}
                },
                Event::End => {
                    reading = Reading::Nothing;
                    let Some((row_depth, cells)) = row.as_mut() else {
                        continue;
                    };
                    if cell.as_ref().is_some_and(|c| depth < c.depth) {
                        if let Some(c) = cell.take() {
                            self.put(cells, c)?;
                        }
                    }
                    done = self.used > self.room;
                    if done || depth < *row_depth {
                        let line = cells.join("\t");
                        let line = line.trim_end_matches('\t');
                        if !line.is_empty() {
                            lines.push(line.to_string());
                        }
                        row = None;
                    }
                }
            }
        }
        Ok(lines)
    }

    /// Adds a cell to its row, under its own column: Excel saves only the filled cells, each with
    /// its address. Counted cell by cell, because many cells can point at one long shared string,
    /// so a small file can hold far more text than `room`.
    fn put(&mut self, cells: &mut Vec<String>, c: Cell) -> Result<()> {
        let val = match c.kind.as_str() {
            "inlineStr" => c.inline.as_str(),
            _ if c.value.is_empty() => "",
            "s" => match shared_index(&c.value)? {
                Some(i) => self.shared.get(i),
                None => "",
            },
            _ => c.value.as_str(), // a number, a date serial, or a formula's last value
        };
        let had = cells.len();
        if let Some(k) = c.column.filter(|&k| k > had && k <= MAX_COLUMN) {
            cells.resize(k, String::new());
        }
        let val = clip(val, self.room + 1);
        cells.push(val.replace(['\t', '\n'], " "));
        self.used += cells.len() - had + val.chars().count();
        Ok(())
    }
}

/// A shared string's number; None for one no table has.
fn shared_index(v: &str) -> Result<Option<usize>> {
    let t = v.trim();
    let digits = t.strip_prefix(['-', '+']).unwrap_or(t);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Unreadable(format!(
            "invalid literal for int() with base 10: '{}'",
            clip(v, 80)
        )));
    }
    Ok(t.parse().ok())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const W: &str = "xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'";
    const A: &str = "xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'";
    const S: &str = "xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'";

    /// A zip archive of deflated members. `claim`: the unpacked size the directory gives each.
    pub(crate) fn archive(files: &[(&str, &str)], claim: Option<u32>) -> Vec<u8> {
        use std::io::Write;
        let (mut out, mut dir) = (Vec::new(), Vec::new());
        for (name, text) in files {
            let mut e = flate2::write::DeflateEncoder::new(Vec::new(), Default::default());
            e.write_all(text.as_bytes()).unwrap();
            let packed = e.finish().unwrap();
            let mut crc = flate2::Crc::new();
            crc.update(text.as_bytes());
            let mut head = vec![20, 0, 0, 0, 8, 0, 0, 0, 0, 0];
            head.extend(crc.sum().to_le_bytes());
            head.extend((packed.len() as u32).to_le_bytes());
            head.extend(claim.unwrap_or(text.len() as u32).to_le_bytes());
            head.extend((name.len() as u16).to_le_bytes());
            head.extend([0, 0]);
            dir.extend(b"PK\x01\x02\x14\x00");
            dir.extend(&head);
            dir.extend([0; 10]);
            dir.extend((out.len() as u32).to_le_bytes());
            dir.extend(name.as_bytes());
            out.extend(b"PK\x03\x04");
            out.extend(&head);
            out.extend(name.as_bytes());
            out.extend(packed);
        }
        let at = out.len() as u32;
        out.extend(&dir);
        out.extend(b"PK\x05\x06\0\0\0\0");
        out.extend([files.len() as u16; 2].iter().flat_map(|n| n.to_le_bytes()));
        out.extend((dir.len() as u32).to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend([0, 0]);
        out
    }

    fn text(files: &[(&str, &str)]) -> String {
        read(&archive(files, None), 60_000, 2000).unwrap().text
    }

    fn word(body: &str) -> String {
        format!("<w:document {W}><w:body>{body}</w:body></w:document>")
    }

    // Written by python-docx, python-pptx (its third slide moved to the front, notes on another)
    // and openpyxl (a chart sheet first, an empty sheet last), then cut to the parts read here;
    // python.json is media_parse.office_extract's answer for each.
    #[test]
    fn files_the_python_libraries_write_read_as_the_python_reads_them() {
        let want: Value =
            serde_json::from_str(include_str!("../testdata/office/python.json")).unwrap();
        for (name, data) in [
            (
                "report.docx",
                &include_bytes!("../testdata/office/report.docx")[..],
            ),
            ("deck.pptx", include_bytes!("../testdata/office/deck.pptx")),
            ("book.xlsx", include_bytes!("../testdata/office/book.xlsx")),
        ] {
            let got = read(data, 60_000, 2000).unwrap();
            assert_eq!(got.text, want[name]["text"], "{name}");
            assert_eq!(Value::Object(got.meta), want[name]["meta"], "{name}");
            // bytes in front of the archive (a self-extracting file) shift its offsets
            let moved = [b"in front", data].concat();
            assert_eq!(read(&moved, 60_000, 2000).unwrap().text, got.text);
            for n in (0..data.len()).step_by(7) {
                assert!(read(&data[..n], 60_000, 2000).is_err(), "{name} cut at {n}");
                let mut d = data.to_vec();
                d[n] ^= 0x55;
                let _ = read(&d, 60_000, 2000);
            }
        }
    }

    #[test]
    fn a_word_text_box_is_read_once() {
        let mc = "xmlns:mc='http://schemas.openxmlformats.org/markup-compatibility/2006'";
        let inner = "<w:p><w:r><w:t>Sidebar</w:t></w:r></w:p>";
        let body = format!(
            "<w:p><w:r><w:t>Before</w:t></w:r><mc:AlternateContent {mc}><mc:Choice>{inner}</mc:Choice>\
             <mc:Fallback>{inner}</mc:Fallback></mc:AlternateContent><w:r><w:tab/><w:t>and after</w:t>\
             </w:r></w:p><w:p/><w:p><w:r><w:t>End</w:t></w:r></w:p>"
        );
        assert_eq!(
            text(&[("word/document.xml", &word(&body))]),
            "Before\tand after\nSidebar\n\nEnd"
        );
    }

    #[test]
    fn slides_without_a_list_go_by_number_and_cells_keep_their_columns() {
        let slide = |t: &str| format!("<s {A}><a:p><a:r><a:t>{t}</a:t></a:r></a:p></s>");
        assert_eq!(
            text(&[
                ("ppt/slides/slide10.xml", &slide("Tenth")),
                ("ppt/slides/slide2.xml", &slide("Second")),
            ]),
            "[slide 1]\nSecond\n\n[slide 2]\nTenth"
        );
        let sheet = format!(
            "<worksheet {S}><sheetData><row><c t='s'><v>1</v></c><c t='s'><v>9</v></c><c r='D1'>\
             <f>1+1</f><v>2</v></c><c r='B1' t='inlineStr'><is><t>a</t><r><t>b</t></r></is></c></row>\
             <row/><row><c r='AB3'><v>7</v></c><c r='XFD3'><v>8</v></c></row></sheetData></worksheet>"
        );
        let strings = format!("<sst {S}><si><t>x</t></si><si><t>y</t><r><t>z</t></r></si></sst>");
        let files = [
            ("xl/worksheets/sheet1.xml", sheet.as_str()),
            ("xl/sharedStrings.xml", &strings),
        ];
        let far = "\t".repeat(27);
        assert_eq!(text(&files), format!("[sheet 1]\nyz\t\t\t2\tab\n{far}7\t8"));
        let capped = read(&archive(&files, None), 60_000, 1).unwrap();
        assert_eq!(capped.meta["rows_capped"], 1);
        assert_eq!(capped.text, "[sheet 1]\nyz\t\t\t2\tab");
    }

    #[test]
    fn long_files_stop_at_the_room_they_have() {
        // every cell points at one long shared string: megabytes of cells in a small file
        let long = format!("<sst {S}><si><t>{}</t></si></sst>", "y".repeat(30_000));
        let row = format!("<row>{}</row>", "<c t='s'><v>0</v></c>".repeat(4));
        let sheet = format!("<worksheet {S}>{}</worksheet>", row.repeat(500));
        let files = [
            ("xl/sharedStrings.xml", long.as_str()),
            ("xl/worksheets/sheet1.xml", &sheet),
            ("xl/worksheets/sheet2.xml", &sheet),
        ];
        let got = read(&archive(&files, None), 1000, 2000).unwrap();
        assert_eq!(
            (got.text.len(), &got.meta["sheets_read"]),
            (2000, &json!(1))
        );
        let many = word(&"<w:p/>".repeat(50_000));
        let got = read(&archive(&[("word/document.xml", &many)], None), 1000, 10).unwrap();
        assert_eq!(
            (got.text.len(), &got.meta["paragraphs"]),
            (1000 * 2, &json!(50_000))
        );
    }

    #[test]
    fn bombs_dtds_and_other_archives_are_refused() {
        let doc = word("<w:p><w:r><w:t>hello</w:t></w:r></w:p>");
        let one = [("word/document.xml", doc.as_str())];
        let refused = |data: &[u8]| read(data, 1000, 10).unwrap_err();
        assert!(matches!(
            refused(&archive(&one, Some(MEMBER_BYTES as u32 + 1))),
            Error::TooLarge(_)
        ));
        // a size smaller than what is there is not believed either
        assert!(matches!(
            refused(&archive(&one, Some(5))),
            Error::Unreadable(_)
        ));
        let evil = format!("<!DOCTYPE d [<!ENTITY a 'aaaa'>]>{doc}");
        assert_eq!(
            refused(&archive(&[("word/document.xml", &evil)], None)),
            Error::Unreadable(xml::REFUSED.into())
        );
        assert_eq!(
            refused(&archive(&[("a.txt", "hello")], None)),
            Error::Unsupported(NOT_OFFICE.into())
        );
        assert_eq!(
            refused(&[b"PK\x03\x04".as_slice(), &[0; 100]].concat()),
            Error::Unreadable("File is not a zip file".into())
        );
        // the limit on all parts together
        let sheet = format!("<worksheet {S}/>");
        let names: Vec<String> = (1..=5)
            .map(|i| format!("xl/worksheets/sheet{i}.xml"))
            .collect();
        let files: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), &*sheet)).collect();
        assert!(matches!(
            refused(&archive(&files, Some(60 << 20))),
            Error::TooLarge(_)
        ));
    }

    #[test]
    fn addresses_and_paths() {
        assert_eq!(
            ["A1", "AB12", "", "7"].map(column),
            [Some(0), Some(27), None, None]
        );
        assert!(column(&"Z".repeat(100)).unwrap() > MAX_COLUMN);
        assert_eq!(
            join("ppt/slides", "../notesSlides/n1.xml"),
            "ppt/notesSlides/n1.xml"
        );
        assert_eq!(join("ppt/slides", "../../../x"), "../x");
    }
}
