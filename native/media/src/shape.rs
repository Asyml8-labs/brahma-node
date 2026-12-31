// SPDX-License-Identifier: AGPL-3.0-only
//! 3D model files (STL, OBJ, 3MF) as words and as a picture.
//!
//! Such a file is almost all coordinates: they fill a language model's context and tell it
//! nothing. So the shape is measured here (`measure`): its size, volume, separate pieces, round
//! holes, whether it is closed, and how it could stand on a printer's bed. A model that reads
//! pictures also gets four views of it (`draw`).
//!
//! Only what the triangles settle is said. STL and OBJ files have no unit, so none is made up.

mod draw;
mod measure;
mod read;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::text::{clip, commas, extension};
use crate::{Error, Result, Rgb};
use measure::{Facts, Round};

/// Triangles in one file, copies of an object included. A 25 MB STL file has half a million.
const MAX_TRIANGLES: usize = 3_000_000;
/// A text file no longer than this is also given as it is, for whoever wants to edit it.
const SOURCE_BYTES: usize = 4000;
/// Named parts, pieces and sizes of round features that are listed one by one.
const LISTED: usize = 12;
/// Where the views of `Shape::views` are, for the model that gets the picture.
pub const VIEWS: &str = "top left, from the front right and above; top right, from the back left \
     and below; bottom left, from the front (X to the right, Z up); bottom right, from above (X to \
     the right, Y up). Each view is scaled to fill its quarter";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Format {
    Stl,
    Obj,
    ThreeMf,
}

impl Format {
    fn name(self) -> &'static str {
        match self {
            Format::Stl => "stl",
            Format::Obj => "obj",
            Format::ThreeMf => "3mf",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
    pub text: String,
    /// "format", "triangles", "closed" and, where the file gives one, "unit".
    pub meta: Map<String, Value>,
    /// Four views in one square picture (`VIEWS`), when it was asked for and could be drawn.
    pub views: Option<Rgb>,
}

/// Triangles over shared points.
#[derive(Debug, Default)]
struct Mesh {
    points: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    /// The names of the file's parts, and which one each triangle is in.
    parts: Vec<String>,
    part_of: Vec<u32>,
    /// The unit the file gives, already converted to millimetres.
    unit: Option<String>,
}

impl Mesh {
    fn add(&mut self, t: [u32; 3], part: u32) -> Result<()> {
        if self.triangles.len() >= MAX_TRIANGLES {
            return Err(Error::TooLarge(format!(
                "the 3D model has more than {} triangles",
                commas(MAX_TRIANGLES)
            )));
        }
        self.triangles.push(t);
        self.part_of.push(part);
        Ok(())
    }
}

/// The 3D format of a file that `sniff` calls `sniffed`. Its content decides; the name only helps
/// where an OBJ file starts with something unusual.
pub fn format(name: &str, sniffed: &str, data: &[u8]) -> Option<Format> {
    match sniffed {
        "zip" => read::is_3mf(data).then_some(Format::ThreeMf),
        "text" if read::is_text_stl(data) => Some(Format::Stl),
        "text" if read::is_obj(data, extension(name) == "obj") => Some(Format::Obj),
        // a binary STL starts with 80 bytes of anything
        _ => read::is_binary_stl(data, extension(name) == "stl").then_some(Format::Stl),
    }
}

/// Measures the file, and draws it `side` pixels wide and high (0: no picture).
pub fn read(data: &[u8], format: Format, side: usize) -> Result<Shape> {
    let mut mesh = match format {
        Format::Stl => read::stl(data)?,
        Format::Obj => read::obj(data)?,
        Format::ThreeMf => read::three_mf(data)?,
    };
    if mesh.triangles.is_empty() {
        return Err(Error::Unreadable("it has no surfaces".into()));
    }
    let facts = measure::measure(&mut mesh)?;
    let mut text = describe(&mesh, &facts, format);
    if format != Format::ThreeMf && data.len() <= SOURCE_BYTES {
        if let Ok(source) = std::str::from_utf8(data) {
            if !source.contains('\0') {
                text += &format!("\nThe file itself:\n{}", source.trim_end());
            }
        }
    }
    let mut meta = Map::new();
    meta.insert("format".into(), json!(format.name()));
    meta.insert("triangles".into(), json!(facts.triangles));
    meta.insert("closed".into(), json!(facts.closed()));
    if let Some(unit) = &mesh.unit {
        meta.insert("unit".into(), json!(unit));
    }
    let views = (side > 0).then(|| draw::views(&mesh, &facts, side));
    Ok(Shape {
        text,
        meta,
        views: views.flatten(),
    })
}

/// At least four digits that count and two decimals, without zeros at the end.
fn num(x: f64) -> String {
    let whole = if x == 0.0 {
        0
    } else {
        x.abs().log10().floor() as i32
    };
    let s = format!("{x:.*}", (3 - whole).clamp(2, 9) as usize);
    match s.trim_end_matches('0').trim_end_matches('.') {
        "-0" => "0".into(),
        s => s.into(),
    }
}

fn size(s: [f64; 3]) -> String {
    format!("{} x {} x {}", num(s[0]), num(s[1]), num(s[2]))
}

fn count(n: usize, what: &str) -> String {
    format!("{} {what}{}", commas(n), if n == 1 { "" } else { "s" })
}

fn describe(mesh: &Mesh, f: &Facts, format: Format) -> String {
    let u = if mesh.unit.is_some() { " mm" } else { "" };
    let mut out = vec![format!(
        "A 3D model ({}), measured from its {}. Lengths are along X x Y x Z.",
        format.name().to_uppercase(),
        count(f.triangles, "triangle")
    )];
    out.push(match mesh.unit.as_deref() {
        Some("millimeter") => "Unit: millimetres, as the file says.".into(),
        Some(unit) => {
            format!("Unit: the file's is the {unit}; everything here is in millimetres.")
        }
        None => "Unit: not in the file, so these are bare numbers. Slicers take them as \
                 millimetres; a CAD program may have exported centimetres or inches."
            .into(),
    });
    out.push(format!("Size: {}{u}", size(f.size())));
    let square = if u.is_empty() { "square units" } else { "mm²" };
    out.push(format!("Surface area: {} {square}", num(f.area)));
    if f.closed() {
        let cm3 = f.volume / 1000.0;
        out.push(if u.is_empty() {
            format!(
                "Volume: {} cubic units ({} cm³ if the unit is millimetres)",
                num(f.volume),
                num(cm3)
            )
        } else {
            format!("Volume: {} mm³ ({} cm³)", num(f.volume), num(cm3))
        });
        out.push(format!(
            "Closed: yes, every edge joins two triangles, so it is a solid.{}",
            if f.inside_out {
                " Its surfaces face inwards; slicers usually turn them round."
            } else {
                ""
            }
        ));
    } else {
        let mut why = Vec::new();
        if f.open_edges > 0 {
            why.push(format!(
                "{} with a triangle on one side only (gaps)",
                count(f.open_edges, "edge")
            ));
        }
        if f.crowded_edges > 0 {
            why.push(format!(
                "{} shared by more than two triangles",
                count(f.crowded_edges, "edge")
            ));
        }
        if f.turned_edges > 0 {
            why.push(format!(
                "{} between triangles that face opposite ways",
                count(f.turned_edges, "edge")
            ));
        }
        out.push(format!(
            "Closed: no: {}. Its volume can't be measured. A slicer may repair it.",
            why.join(", ")
        ));
    }
    pieces(f, u, &mut out);
    parts(mesh, f, u, &mut out);
    rounds(f, u, &mut out);
    standing(f, u, &mut out);
    out.push(
        "Not measured: wall thickness, rounded corners, cones, threads and what the part is for. \
         Round holes that cross others or have uneven ends may be missing above; lengths are of \
         their straight part."
            .into(),
    );
    out.join("\n")
}

fn pieces(f: &Facts, u: &str, out: &mut Vec<String>) {
    if f.pieces.len() < 2 {
        return;
    }
    let mut line = format!("Pieces that don't touch: {}.", commas(f.pieces.len()));
    if f.hollows > 0 {
        line += &format!(
            " {} of them bound{} an empty space inside the solid.",
            commas(f.hollows),
            if f.hollows == 1 { "s" } else { "" }
        );
    }
    let sizes: Vec<String> = f.pieces.iter().take(LISTED).map(|&s| size(s)).collect();
    let largest = if f.pieces.len() > LISTED {
        "The largest"
    } else {
        "Their sizes"
    };
    let unit = if u.is_empty() { "" } else { " in mm" };
    out.push(format!("{line} {largest}{unit}: {}", sizes.join("; ")));
}

/// A part's name on one line, short enough that a file can't put a story there.
fn part_name(name: &str) -> String {
    let clean = name.replace(char::is_control, " ");
    let clean = clean.trim();
    if clean.is_empty() {
        "(no name)".into()
    } else {
        clip(clean, 60).to_string()
    }
}

fn parts(mesh: &Mesh, f: &Facts, u: &str, out: &mut Vec<String>) {
    let named: Vec<String> = mesh
        .parts
        .iter()
        .zip(&f.parts)
        .filter_map(|(name, &size_of)| {
            let s = size_of?;
            Some(format!("\"{}\" {}", part_name(name), size(s)))
        })
        .collect();
    // one part without a name says nothing
    if named.is_empty() || mesh.parts.iter().all(|n| n.trim().is_empty()) {
        return;
    }
    let more = named.len().saturating_sub(LISTED);
    let mut line = format!(
        "Parts named in the file, with their sizes{}: {}",
        if u.is_empty() { "" } else { " in mm" },
        named[..named.len() - more].join("; ")
    );
    if more > 0 {
        line += &format!("; and {} more", commas(more));
    }
    out.push(line);
}

/// An axis in words: a letter along one, else its direction.
fn axis(a: [f64; 3]) -> String {
    match (0..3).find(|&i| a[i].abs() > 0.9999) {
        Some(i) => format!("along {}", ["X", "Y", "Z"][i]),
        None => format!("along ({}, {}, {})", num(a[0]), num(a[1]), num(a[2])),
    }
}

fn rounds(f: &Facts, u: &str, out: &mut Vec<String>) {
    let tiny = 1e-5 * f.size().iter().fold(0.0, |a: f64, &b| a.max(b));
    // the same diameter, length, axis and side of the surface, as they are written
    let mut kinds: Vec<(String, bool, Vec<&Round>)> = Vec::new();
    for r in &f.rounds {
        let what = format!(
            "{}{u} across, {}{u} long, {}",
            num(r.radius * 2.0),
            num(r.length),
            axis(r.axis)
        );
        match kinds
            .iter_mut()
            .find(|(w, h, _)| *w == what && *h == r.hole)
        {
            Some((_, _, all)) => all.push(r),
            None => kinds.push((what, r.hole, vec![r])),
        }
    }
    for hole in [true, false] {
        let of: Vec<_> = kinds.iter().filter(|k| k.1 == hole).collect();
        if of.is_empty() {
            continue;
        }
        let mut lines: Vec<String> = of
            .iter()
            .take(LISTED)
            .map(|(what, _, all)| {
                let at: Vec<String> = all
                    .iter()
                    .take(LISTED)
                    .map(|r| {
                        // a middle of 0.00000001 is 0 that was calculated
                        let at = r.at.map(|v| if v.abs() < tiny { 0.0 } else { v });
                        format!("({}, {}, {})", num(at[0]), num(at[1]), num(at[2]))
                    })
                    .collect();
                let more = if all.len() > LISTED {
                    " and others"
                } else {
                    ""
                };
                format!(
                    "- {} x {what}, centred at {}{more}",
                    all.len(),
                    at.join(" ")
                )
            })
            .collect();
        if of.len() > LISTED {
            lines.push(format!("- and {} more sizes", commas(of.len() - LISTED)));
        }
        let title = if !f.closed() {
            "Round walls found, holes or pins"
        } else if hole {
            "Round holes found"
        } else {
            "Round outsides found (pins, bosses, discs)"
        };
        out.push(format!("{title}:\n{}", lines.join("\n")));
    }
}

fn standing(f: &Facts, u: &str, out: &mut Vec<String>) {
    if !f.closed() {
        return;
    }
    let mut lines = Vec::new();
    for (i, s) in f.standing.iter().enumerate() {
        let side = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"][i];
        lines.push(format!(
            "- {side} side down{}: {} flat on the bed, {} overhanging, {} high",
            if side == "-Z" {
                " (as in the file)"
            } else {
                ""
            },
            num(s.flat),
            num(s.overhang),
            num(s.height),
        ));
    }
    out.push(format!(
        "How it could stand on a printer's bed. Overhanging: area{} that faces down more than 45° \
         from upright and may need support; short bridges and the roofs of small holes count too.\n{}",
        if u.is_empty() { "" } else { " in mm²" },
        lines.join("\n")
    ));
}
