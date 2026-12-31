// SPDX-License-Identifier: AGPL-3.0-only
//! STL (binary and text), OBJ and 3MF files as triangles. Colours, textures and curves are not
//! read.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::{Mesh, MAX_TRIANGLES};
use crate::office::xml::{self, Element, Event, Xml, MODEL, NONE, PACKAGE, PRODUCTION};
use crate::office::zip::Zip;
use crate::{Error, Result};

fn bad<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::Unreadable(why.into()))
}

/// A coordinate no part has: past it, volumes lose their digits.
const FAR: f32 = 1e12;

fn coordinate(v: f32) -> Result<f32> {
    if v.is_finite() && v.abs() <= FAR {
        Ok(v)
    } else {
        bad("a coordinate is not a usable number")
    }
}

fn number(token: &[u8]) -> Result<f32> {
    match std::str::from_utf8(token).map(str::parse::<f32>) {
        Ok(Ok(v)) => coordinate(v),
        _ => bad("a coordinate is not a number"),
    }
}

fn words(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(u8::is_ascii_whitespace)
        .filter(|w| !w.is_empty())
}

fn point<'a>(mut words: impl Iterator<Item = &'a [u8]>) -> Result<[f32; 3]> {
    let mut p = [0.0; 3];
    for v in &mut p {
        match words.next() {
            Some(w) => *v = number(w)?,
            None => return bad("a point has fewer than three coordinates"),
        }
    }
    Ok(p)
}

/// A point's place in the mesh. There are never more points than three a triangle needs.
fn index(n: usize) -> Result<u32> {
    match u32::try_from(n) {
        Ok(i) if n <= 3 * MAX_TRIANGLES => Ok(i),
        _ => Err(Error::TooLarge("the 3D model has too many points".into())),
    }
}

// -- STL ------------------------------------------------------------------------------------------

const STL_HEAD: usize = 84;
const STL_TRIANGLE: usize = 50;

/// The size is what the triangle count asks for. Some programs add bytes at the end: then the
/// name must say STL too.
pub fn is_binary_stl(data: &[u8], named: bool) -> bool {
    let Some(n) = data.get(80..STL_HEAD) else {
        return false;
    };
    let n = u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize;
    let want = n.saturating_mul(STL_TRIANGLE).saturating_add(STL_HEAD);
    n > 0 && (data.len() == want || named && data.len() > want)
}

/// "solid", then a line that starts a facet or ends the solid.
pub fn is_text_stl(data: &[u8]) -> bool {
    let head = &data[..data.len().min(4096)];
    let mut lines = head
        .split(|&b| b == b'\n' || b == b'\r')
        .filter_map(|l| words(l).next());
    let is = |w: Option<&[u8]>, want: &[u8]| w.is_some_and(|w| w.eq_ignore_ascii_case(want));
    is(lines.next(), b"solid") && {
        let next = lines.next();
        is(next, b"facet") || is(next, b"endsolid")
    }
}

pub fn stl(data: &[u8]) -> Result<Mesh> {
    let mut mesh = Mesh::default();
    if !is_text_stl(data) {
        mesh.parts.push(String::new());
        let n = data.get(80..STL_HEAD).unwrap_or(&[0; 4]);
        let n = u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize;
        let body = data.get(STL_HEAD..).unwrap_or_default();
        for t in body.chunks_exact(STL_TRIANGLE).take(n) {
            // its normal, 12 bytes, is not used: many programs write zeros
            let first = index(mesh.points.len())?;
            for p in t[12..48].chunks_exact(12) {
                let v =
                    |i: usize| coordinate(f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]));
                mesh.points.push([v(0)?, v(4)?, v(8)?]);
            }
            mesh.add([first, first + 1, first + 2], 0)?;
        }
        return Ok(mesh);
    }
    let mut corners = 0;
    for line in data.split(|&b| b == b'\n' || b == b'\r') {
        let mut words = words(line);
        let Some(word) = words.next() else { continue };
        if word.eq_ignore_ascii_case(b"vertex") {
            mesh.points.push(point(words)?);
            corners += 1;
        } else if word.eq_ignore_ascii_case(b"endfacet") {
            if corners != 3 {
                return bad("a facet does not have three corners");
            }
            corners = 0;
            let first = index(mesh.points.len())? - 3;
            let part = (mesh.parts.len() - 1) as u32;
            mesh.add([first, first + 1, first + 2], part)?;
        } else if word.eq_ignore_ascii_case(b"solid") {
            let name: Vec<&[u8]> = words.collect();
            mesh.parts
                .push(String::from_utf8_lossy(&name.join(&b' ')).into_owned());
        }
    }
    if corners != 0 {
        return bad("it ends early");
    }
    Ok(mesh)
}

// -- OBJ ------------------------------------------------------------------------------------------

/// What a line of an OBJ file can start with.
const OBJ_WORDS: [&[u8]; 14] = [
    b"v", b"vt", b"vn", b"vp", b"f", b"l", b"p", b"g", b"o", b"s", b"usemtl", b"mtllib", b"cstype",
    b"deg",
];

/// Every whole line of the first 8 KB is an OBJ line, a point among them; with the name, one point
/// is enough. (A compiled `.obj` is binary and never gets here.)
pub fn is_obj(data: &[u8], named: bool) -> bool {
    let whole = data.len() <= 8192;
    let mut lines: Vec<&[u8]> = data[..data.len().min(8192)]
        .split(|&b| b == b'\n' || b == b'\r')
        .collect();
    if !whole {
        lines.pop();
    }
    let mut points = 0;
    for line in lines {
        let mut words = words(line);
        let Some(word) = words.next() else { continue };
        if word.starts_with(b"#") {
            continue;
        }
        if word == b"v" && point(words).is_ok() {
            points += 1;
        } else if !named && !OBJ_WORDS.contains(&word) {
            return false;
        }
    }
    // a long comment can push the points past the start
    points > 0 || named && data.windows(3).any(|w| w == b"\nv ")
}

/// One corner of a face, "7", "7/1", "7/1/3" or "7//3", as a point's place; negative numbers count
/// back from the last point so far.
fn corner(word: &[u8], points: usize) -> Result<u32> {
    let first = word.split(|&b| b == b'/').next().unwrap_or_default();
    let n = std::str::from_utf8(first)
        .ok()
        .and_then(|s| s.parse::<i64>().ok());
    let at = match n {
        Some(n) if n > 0 => n - 1,
        Some(n) if n < 0 => points as i64 + n,
        _ => return bad("a face names no point"),
    };
    match usize::try_from(at) {
        Ok(i) if i < points => index(i),
        _ => bad("a face names a point the file does not have"),
    }
}

pub fn obj(data: &[u8]) -> Result<Mesh> {
    let mut mesh = Mesh::default();
    let mut parts: HashMap<String, u32> = HashMap::new();
    let (mut object, mut part) = (String::new(), None);
    let mut face = Vec::new();
    let mut joined: Vec<u8> = Vec::new();
    for line in data.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        // a backslash at the end carries a line on
        if let Some(start) = line.strip_suffix(b"\\") {
            joined.extend(start);
            joined.push(b' ');
            continue;
        }
        let line = if joined.is_empty() {
            line
        } else {
            joined.extend(line);
            &joined
        };
        {
            let mut words = words(line);
            match words.next() {
                Some(b"v") => mesh.points.push(point(words)?),
                Some(b"f") => {
                    face.clear();
                    for w in words {
                        face.push(corner(w, mesh.points.len())?);
                    }
                    if face.len() < 3 {
                        return bad("a face has fewer than three corners");
                    }
                    let part = *part.get_or_insert_with(|| {
                        let new = parts.len() as u32;
                        let at = *parts.entry(object.clone()).or_insert(new);
                        if at == new {
                            mesh.parts.push(object.clone());
                        }
                        at
                    });
                    for t in split(&face, &mesh.points) {
                        mesh.add(t, part)?;
                    }
                }
                Some(b"g" | b"o") => {
                    let name: Vec<&[u8]> = words.collect();
                    object = String::from_utf8_lossy(&name.join(&b' ')).into_owned();
                    part = None;
                }
                _ => {}
            }
        }
        joined.clear();
    }
    Ok(mesh)
}

/// A face with more corners than this is cut into a fan, which is right unless it has dents.
const CLIPPED: usize = 512;

/// A flat face as triangles, by cutting off one ear after the other.
fn split(face: &[u32], points: &[[f32; 3]]) -> Vec<[u32; 3]> {
    let fan =
        |f: &[u32]| -> Vec<[u32; 3]> { (1..f.len() - 1).map(|i| [f[0], f[i], f[i + 1]]).collect() };
    if face.len() == 3 || face.len() > CLIPPED {
        return fan(face);
    }
    let p = |i: u32| points[i as usize].map(f64::from);
    // the face's normal (Newell), and the two axes it is flattest on
    let mut n = [0.0; 3];
    for (i, &a) in face.iter().enumerate() {
        let (a, b) = (p(a), p(face[(i + 1) % face.len()]));
        for (k, n) in n.iter_mut().enumerate() {
            let (u, v) = ((k + 1) % 3, (k + 2) % 3);
            *n += (a[u] - b[u]) * (a[v] + b[v]);
        }
    }
    let k = (0..3).fold(0, |m, k| if n[k].abs() > n[m].abs() { k } else { m });
    let (u, v) = if n[k] >= 0.0 {
        ((k + 1) % 3, (k + 2) % 3)
    } else {
        ((k + 2) % 3, (k + 1) % 3)
    };
    let turn = |a: u32, b: u32, c: u32| {
        let (a, b, c) = (p(a), p(b), p(c));
        (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u])
    };
    let mut left = face.to_vec();
    let mut out = Vec::with_capacity(face.len() - 2);
    while left.len() > 3 {
        let m = left.len();
        let ear = (0..m).find(|&i| {
            let (a, b, c) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
            turn(a, b, c) > 0.0
                && !left.iter().any(|&q| {
                    ![a, b, c].contains(&q)
                        && turn(a, b, q) >= 0.0
                        && turn(b, c, q) >= 0.0
                        && turn(c, a, q) >= 0.0
                })
        });
        let Some(i) = ear else {
            break; // crossed or without area
        };
        out.push([left[(i + m - 1) % m], left[i], left[(i + 1) % m]]);
        left.remove(i);
    }
    out.extend(fan(&left));
    out
}

// -- 3MF ------------------------------------------------------------------------------------------

/// All model parts of one file, unpacked.
const UNPACKED: u64 = 256 << 20;
/// Objects inside objects, and objects placed in all.
const DEPTH: usize = 16;
const PLACED: usize = 100_000;
const ROOT: &str = "3D/3dmodel.model";

/// A zip archive with a 3D model in it: its members' names are not packed.
pub fn is_3mf(data: &[u8]) -> bool {
    let name = ROOT.as_bytes();
    // the archive's list of members is at its end
    let tail = &data[data.len().saturating_sub(1 << 20)..];
    tail.windows(name.len())
        .any(|w| w.eq_ignore_ascii_case(name))
}

/// Three rows that turn and scale, and one that moves: a point is a row in front of them.
type Place = [[f64; 3]; 4];

const HERE: Place = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
];

fn moved(p: [f64; 3], m: &Place) -> [f64; 3] {
    std::array::from_fn(|k| p[0] * m[0][k] + p[1] * m[1][k] + p[2] * m[2][k] + m[3][k])
}

/// First `a`, then `b`.
fn then(a: &Place, b: &Place) -> Place {
    let mut out = [[0.0; 3]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        *row = moved(a[i], b);
        if i < 3 {
            for k in 0..3 {
                row[k] -= b[3][k];
            }
        }
    }
    out
}

fn mirrors(m: &Place) -> bool {
    let [a, b, c, _] = m;
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
        < 0.0
}

/// One object put somewhere: the model part it is in (None: this one), its number, its place.
struct Put {
    file: Option<String>,
    id: u32,
    place: Place,
}

#[derive(Default)]
struct Object {
    name: String,
    /// Printed as support, not part of the model.
    support: bool,
    points: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    uses: Vec<Put>,
}

#[derive(Default)]
struct Model {
    unit: String,
    objects: HashMap<u32, Object>,
    build: Vec<Put>,
}

fn whole(e: &Element, name: &str) -> Result<u32> {
    match e.attr(NONE, name).map(|v| v.trim().parse()) {
        Some(Ok(n)) => Ok(n),
        _ => bad(format!("a {} has no valid {name}", e.local)),
    }
}

fn put(e: &Element) -> Result<Put> {
    let mut place = HERE;
    if let Some(t) = e.attr(NONE, "transform") {
        let v: Vec<f64> = words(t.as_bytes())
            .map(|w| number(w).map(f64::from))
            .collect::<Result<_>>()?;
        if v.len() != 12 {
            return bad("a transform does not have 12 numbers");
        }
        for (row, v) in place.iter_mut().zip(v.chunks_exact(3)) {
            row.copy_from_slice(v);
        }
    }
    let file = e.attr(PRODUCTION, "path");
    Ok(Put {
        file: file.map(|p| p.trim_start_matches('/').to_string()),
        id: whole(e, "objectid")?,
        place,
    })
}

fn model(raw: &[u8]) -> Result<Model> {
    let text = xml::decode(raw)?;
    let mut x = Xml::new(&text)?;
    let mut out = Model {
        unit: "millimeter".into(),
        ..Model::default()
    };
    let (mut now, mut triangles) = (0, 0);
    while let Some(event) = x.next()? {
        let Event::Start(e) = event else { continue };
        if e.ns != MODEL {
            continue;
        }
        match e.local {
            "model" => {
                if let Some(u) = e.attr(NONE, "unit") {
                    out.unit = u.to_string();
                }
            }
            "object" => {
                now = whole(&e, "id")?;
                let o = Object {
                    name: ["name", "partnumber"]
                        .iter()
                        .find_map(|a| e.attr(NONE, a))
                        .unwrap_or("")
                        .to_string(),
                    support: matches!(e.attr(NONE, "type"), Some("support" | "solidsupport")),
                    ..Object::default()
                };
                if out.objects.insert(now, o).is_some() {
                    return bad("two objects have the same number");
                }
            }
            "item" => out.build.push(put(&e)?),
            "component" | "vertex" | "triangle" => {
                let Some(o) = out.objects.get_mut(&now) else {
                    return bad("a shape outside an object");
                };
                match e.local {
                    "component" => o.uses.push(put(&e)?),
                    "vertex" => {
                        let axes = ["x", "y", "z"].map(|a| e.attr(NONE, a).unwrap_or(""));
                        o.points
                            .push(point(axes.iter().map(|a| a.trim().as_bytes()))?);
                    }
                    _ => {
                        triangles += 1;
                        if triangles > MAX_TRIANGLES {
                            return Err(Error::TooLarge(
                                "the 3D model has too many triangles".into(),
                            ));
                        }
                        o.triangles
                            .push([whole(&e, "v1")?, whole(&e, "v2")?, whole(&e, "v3")?]);
                    }
                }
            }
            _ => {}
        }
    }
    let known = |o: &Object| {
        let n = o.points.len();
        o.triangles.iter().flatten().all(|&i| (i as usize) < n)
    };
    if !out.objects.values().all(known) {
        return bad("a triangle names a point the file does not have");
    }
    Ok(out)
}

struct Package<'a> {
    zip: Zip<'a>,
    read: u64,
    models: HashMap<String, Rc<Model>>,
}

impl Package<'_> {
    fn part(&mut self, name: &str) -> Result<Vec<u8>> {
        self.read = self
            .read
            .saturating_add(self.zip.size(name).unwrap_or_default());
        if self.read > UNPACKED {
            return Err(Error::TooLarge(
                "the 3D model unpacks to more than this node reads".into(),
            ));
        }
        self.zip.read(name)
    }

    /// The model part the package starts with.
    fn root(&mut self) -> Result<String> {
        if self.zip.has("_rels/.rels") {
            let raw = self.part("_rels/.rels")?;
            let text = xml::decode(&raw)?;
            let mut x = Xml::new(&text)?;
            while let Some(event) = x.next()? {
                let Event::Start(e) = event else { continue };
                let kind = e.attr(NONE, "Type").unwrap_or("");
                if e.is(PACKAGE, "Relationship") && kind.ends_with("/3dmodel") {
                    let target = e.attr(NONE, "Target").unwrap_or("");
                    return Ok(target.trim_start_matches('/').to_string());
                }
            }
        }
        Ok(ROOT.into())
    }

    fn model(&mut self, name: &str) -> Result<Rc<Model>> {
        if let Some(m) = self.models.get(name) {
            return Ok(m.clone());
        }
        let raw = self.part(name)?;
        let m = Rc::new(model(&raw)?);
        self.models.insert(name.to_string(), m.clone());
        Ok(m)
    }
}

/// The unit in millimetres.
fn millimetres(unit: &str) -> Option<f64> {
    Some(match unit {
        "micron" => 0.001,
        "millimeter" => 1.0,
        "centimeter" => 10.0,
        "inch" => 25.4,
        "foot" => 304.8,
        "meter" => 1000.0,
        _ => return None,
    })
}

pub fn three_mf(data: &[u8]) -> Result<Mesh> {
    let mut package = Package {
        zip: Zip::open(data)?,
        read: 0,
        models: HashMap::new(),
    };
    let root_name = package.root()?;
    let root = package.model(&root_name)?;
    let Some(scale) = millimetres(&root.unit) else {
        return bad("its unit is not one that 3MF has");
    };
    let mut mesh = Mesh {
        unit: Some(root.unit.clone()),
        ..Mesh::default()
    };
    // what is still to be placed: the part it is named in, the object, its place, its depth and
    // the name of what holds it
    let mut todo: Vec<(String, u32, Place, usize, String)> = Vec::new();
    let push = |todo: &mut Vec<_>, from: &str, p: &Put, outer: &Place, depth, name: &str| {
        let file = p.file.clone().unwrap_or_else(|| from.to_string());
        todo.push((file, p.id, then(&p.place, outer), depth, name.to_string()));
    };
    let mut whole_size = HERE;
    for (i, row) in whole_size.iter_mut().take(3).enumerate() {
        row[i] = scale;
    }
    if root.build.is_empty() {
        // nothing is set to be printed: every object no other one uses
        let used: HashSet<u32> = root
            .objects
            .values()
            .flat_map(|o| &o.uses)
            .filter(|p| p.file.is_none())
            .map(|p| p.id)
            .collect();
        let mut ids: Vec<u32> = root.objects.keys().copied().collect();
        ids.retain(|id| !used.contains(id));
        ids.sort_unstable();
        for id in ids {
            todo.push((root_name.clone(), id, whole_size, 0, String::new()));
        }
    }
    for p in &root.build {
        push(&mut todo, &root_name, p, &whole_size, 0, "");
    }
    todo.reverse();
    let mut placed = 0;
    while let Some((file, id, place, depth, outer)) = todo.pop() {
        placed += 1;
        if depth > DEPTH || placed + todo.len() > PLACED {
            return Err(Error::TooLarge(
                "the 3D model's objects are nested too deeply or too often".into(),
            ));
        }
        let model = package.model(&file)?;
        let Some(o) = model.objects.get(&id) else {
            return bad("it places an object it does not have");
        };
        if o.support {
            continue;
        }
        let name = if o.name.is_empty() { &outer } else { &o.name };
        for p in o.uses.iter().rev() {
            push(&mut todo, &file, p, &place, depth + 1, name);
        }
        if o.triangles.is_empty() {
            continue;
        }
        let first = index(mesh.points.len() + o.points.len())? - o.points.len() as u32;
        if mesh.triangles.len() + o.triangles.len() > MAX_TRIANGLES {
            return Err(Error::TooLarge(
                "the 3D model has too many triangles".into(),
            ));
        }
        for p in &o.points {
            let [x, y, z] = moved(p.map(f64::from), &place).map(|v| v as f32);
            mesh.points
                .push([coordinate(x)?, coordinate(y)?, coordinate(z)?]);
        }
        let part = mesh.parts.len() as u32;
        mesh.parts.push(name.clone());
        let turned = mirrors(&place);
        for &[a, b, c] in &o.triangles {
            let (b, c) = if turned { (c, b) } else { (b, c) };
            mesh.add([first + a, first + b, first + c], part)?;
        }
    }
    Ok(mesh)
}
