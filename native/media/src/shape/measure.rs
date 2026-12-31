// SPDX-License-Identifier: AGPL-3.0-only
//! What a shape's triangles say about it.

use std::collections::HashMap;

use super::Mesh;
use crate::Result;

pub type V = [f64; 3];

pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a` with length 1; zero stays zero.
pub fn unit(a: V) -> V {
    let n = dot(a, a).sqrt();
    if n > 0.0 {
        a.map(|x| x / n)
    } else {
        a
    }
}

/// The smallest box around some points.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    low: V,
    high: V,
}

impl Bounds {
    const NONE: Bounds = Bounds {
        low: [f64::INFINITY; 3],
        high: [f64::NEG_INFINITY; 3],
    };

    fn add(&mut self, p: V) {
        for k in 0..3 {
            self.low[k] = self.low[k].min(p[k]);
            self.high[k] = self.high[k].max(p[k]);
        }
    }

    fn size(&self) -> V {
        sub(self.high, self.low)
    }
}

/// A wall that goes all the way round a straight axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Round {
    pub axis: V,
    pub radius: f64,
    pub length: f64,
    /// The middle of its axis.
    pub at: V,
    /// The material is outside it.
    pub hole: bool,
}

/// How the shape stands with one side of its box down.
#[derive(Debug, Clone, Copy, Default)]
pub struct Standing {
    /// Area that lies on the bed.
    pub flat: f64,
    /// Area that faces down more than 45 degrees from upright, above the bed.
    pub overhang: f64,
    pub height: f64,
}

#[derive(Debug)]
pub struct Facts {
    pub triangles: usize,
    pub low: V,
    pub high: V,
    pub area: f64,
    pub volume: f64,
    pub inside_out: bool,
    /// Edges with one triangle, with more than two, and with two that face opposite ways.
    pub open_edges: usize,
    pub crowded_edges: usize,
    pub turned_edges: usize,
    /// The size of each piece that touches no other, the largest first.
    pub pieces: Vec<V>,
    /// Pieces that are the wall of an empty space inside another.
    pub hollows: usize,
    /// The size of each named part that has triangles.
    pub parts: Vec<Option<V>>,
    pub rounds: Vec<Round>,
    /// With -X, +X, -Y, +Y, -Z and +Z down.
    pub standing: [Standing; 6],
    /// Each triangle's direction, outwards where the shape is closed.
    pub normals: Vec<[f32; 3]>,
}

impl Facts {
    pub fn closed(&self) -> bool {
        self.open_edges + self.crowded_edges + self.turned_edges == 0
    }

    pub fn size(&self) -> V {
        sub(self.high, self.low)
    }
}

/// Makes points at the same place one point.
fn weld(mesh: &mut Mesh) {
    // -0 and 0 are one place
    let key = |p: &[f32; 3]| p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
    let mut order: Vec<([u32; 3], u32)> = mesh.points.iter().map(key).zip(0..).collect();
    order.sort_unstable();
    let mut to = vec![0; order.len()];
    let mut points: Vec<[f32; 3]> = Vec::new();
    for (i, (place, old)) in order.iter().enumerate() {
        if i == 0 || order[i - 1].0 != *place {
            points.push(mesh.points[*old as usize]);
        }
        to[*old as usize] = points.len() as u32 - 1;
    }
    mesh.points = points;
    renumber(mesh, &to);
}

/// How far apart two points may be that a program meant as one, for each unit of the shape's size:
/// some round each triangle's corners on their own.
const SAME: f64 = 5e-6;

/// Makes points that nearly are at the same place one point.
fn weld_near(mesh: &mut Mesh, size: f64) {
    let near = SAME * size;
    let mut cells: HashMap<[i64; 3], u32> = HashMap::new();
    let to: Vec<u32> = (0..)
        .zip(&mesh.points)
        .map(|(i, p)| {
            // a cell is two `near` wide, so what is near lies in this cell or in the seven on the
            // sides the point is closer to
            let at = p.map(|v| f64::from(v) / (2.0 * near));
            let cell = at.map(|v| v.floor() as i64);
            let side = at.map(|v| if v - v.floor() < 0.5 { -1 } else { 1 });
            let found = (0..8).find_map(|n| {
                let there = std::array::from_fn(|k| cell[k] + side[k] * (n >> k & 1));
                let j = *cells.get(&there)?;
                let d = sub(mesh.points[j as usize].map(f64::from), p.map(f64::from));
                (dot(d, d) <= near * near).then_some(j)
            });
            found.unwrap_or_else(|| {
                cells.entry(cell).or_insert(i);
                i
            })
        })
        .collect();
    renumber(mesh, &to);
}

/// Gives the triangles their points' new places, and drops those that keep no area.
fn renumber(mesh: &mut Mesh, to: &[u32]) {
    let mut parts = mesh.part_of.iter();
    let mut kept = Vec::with_capacity(mesh.part_of.len());
    mesh.triangles.retain_mut(|t| {
        let part = parts.next().copied().unwrap_or(0);
        *t = t.map(|i| to[i as usize]);
        let whole = t[0] != t[1] && t[1] != t[2] && t[2] != t[0];
        if whole {
            kept.push(part);
        }
        whole
    });
    mesh.part_of = kept;
}

/// Sets that can be joined.
struct Sets(Vec<u32>);

impl Sets {
    fn new(n: usize) -> Sets {
        Sets((0..n as u32).collect())
    }

    fn of(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let up = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = up;
            i = up;
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.of(a), self.of(b));
        self.0[a as usize] = b;
    }
}

/// An edge between exactly two triangles that face the same way.
struct Edge {
    ends: [u32; 2],
    sides: [u32; 2],
}

pub fn measure(mesh: &mut Mesh) -> Result<Facts> {
    weld(mesh);
    let mut joints = edges(mesh);
    if joints.open > 0 {
        let mut all = Bounds::NONE;
        for t in &mesh.triangles {
            for &i in t {
                all.add(mesh.points[i as usize].map(f64::from));
            }
        }
        weld_near(mesh, all.size().iter().fold(0.0, |a, &b| a.max(b)));
        joints = edges(mesh);
    }
    let Edges {
        good: edges,
        open: open_edges,
        crowded: crowded_edges,
        turned: turned_edges,
    } = joints;
    if mesh.triangles.is_empty() {
        return Err(crate::Error::Unreadable(
            "its triangles have no area".into(),
        ));
    }
    let mut all = Bounds::NONE;
    let mut parts = vec![Bounds::NONE; mesh.parts.len()];
    let mut pieces = Sets::new(mesh.points.len());
    for (t, &part) in mesh.triangles.iter().zip(&mesh.part_of) {
        for &i in t {
            let p = mesh.points[i as usize].map(f64::from);
            all.add(p);
            parts[part as usize].add(p);
        }
        pieces.join(t[0], t[1]);
        pieces.join(t[1], t[2]);
    }
    // from the middle, where numbers are small
    let middle: V = std::array::from_fn(|k| (all.low[k] + all.high[k]) / 2.0);
    let at = |i: u32| sub(mesh.points[i as usize].map(f64::from), middle);

    let (mut area, mut volume) = (0.0, 0.0);
    let mut normals = Vec::with_capacity(mesh.triangles.len());
    let mut areas = Vec::with_capacity(mesh.triangles.len());
    let mut by_piece: HashMap<u32, (Bounds, f64)> = HashMap::new();
    for t in &mesh.triangles {
        let [a, b, c] = t.map(at);
        let n = cross(sub(b, a), sub(c, a));
        let v = dot(a, cross(b, c)) / 6.0;
        let s = dot(n, n).sqrt() / 2.0;
        area += s;
        volume += v;
        areas.push(s);
        normals.push(unit(n).map(|x| x as f32));
        let piece = by_piece
            .entry(pieces.of(t[0]))
            .or_insert((Bounds::NONE, 0.0));
        piece.1 += v;
        for p in [a, b, c] {
            piece.0.add(p);
        }
    }

    let closed = open_edges + crowded_edges + turned_edges == 0;
    let inside_out = closed && volume < 0.0;
    if inside_out {
        volume = -volume;
        for n in &mut normals {
            *n = n.map(|x| -x);
        }
    }
    let sign = if inside_out { -1.0 } else { 1.0 };
    let hollows = if closed {
        by_piece.values().filter(|p| p.1 * sign < 0.0).count()
    } else {
        0
    };
    let mut sizes: Vec<V> = by_piece.values().map(|p| p.0.size()).collect();
    let bulk = |s: &V| s[0] * s[1] * s[2];
    sizes.sort_unstable_by(|a, b| {
        bulk(b)
            .total_cmp(&bulk(a))
            .then_with(|| dot(*b, *b).total_cmp(&dot(*a, *a)))
    });
    let standing = standing(mesh, &normals, &areas, &all);
    let mut rounds = rounds(mesh, &normals, &edges, dot(all.size(), all.size()).sqrt());
    // in an order that does not change from one reading to the next
    rounds.sort_by(|a, b| {
        let key = |r: &Round| [-r.radius, r.at[0], r.at[1], r.at[2]];
        let (a, b) = (key(a), key(b));
        let first = a.iter().zip(&b).map(|(a, b)| a.total_cmp(b));
        first
            .into_iter()
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(Facts {
        triangles: mesh.triangles.len(),
        low: all.low,
        high: all.high,
        area,
        volume,
        inside_out,
        open_edges,
        crowded_edges,
        turned_edges,
        pieces: sizes,
        hollows,
        parts: parts
            .iter()
            .map(|b| (b.low[0] <= b.high[0]).then(|| b.size()))
            .collect(),
        rounds,
        standing,
        normals,
    })
}

/// The good edges, and how many have one triangle, more than two, or two that face opposite ways.
struct Edges {
    good: Vec<Edge>,
    open: usize,
    crowded: usize,
    turned: usize,
}

fn edges(mesh: &Mesh) -> Edges {
    // (the two points, the lower first; the triangle; whether it goes from the lower to the higher)
    let mut all: Vec<(u64, u32)> = Vec::with_capacity(mesh.triangles.len() * 3);
    for (i, t) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = u64::from(a.min(b)) << 32 | u64::from(a.max(b));
            all.push((key, (i as u32) << 1 | u32::from(a < b)));
        }
    }
    all.sort_unstable();
    let mut out = Edges {
        good: Vec::new(),
        open: 0,
        crowded: 0,
        turned: 0,
    };
    for same in all.chunk_by(|a, b| a.0 == b.0) {
        match same {
            [_] => out.open += 1,
            [a, b] if a.1 & 1 == b.1 & 1 => out.turned += 1,
            [a, b] => out.good.push(Edge {
                ends: [(a.0 >> 32) as u32, a.0 as u32],
                sides: [a.1 >> 1, b.1 >> 1],
            }),
            _ => out.crowded += 1,
        }
    }
    out
}

fn standing(mesh: &Mesh, normals: &[[f32; 3]], areas: &[f64], all: &Bounds) -> [Standing; 6] {
    let size = all.size();
    let near = 1e-4 * size.iter().fold(0.0, |a: f64, &b| a.max(b));
    std::array::from_fn(|side| {
        let (k, up) = (side / 2, side % 2 == 1);
        let bed = if up { all.high[k] } else { all.low[k] };
        let mut s = Standing {
            height: size[k],
            ..Standing::default()
        };
        for ((t, n), area) in mesh.triangles.iter().zip(normals).zip(areas) {
            let down = f64::from(if up { n[k] } else { -n[k] });
            // a slope of exactly 45 degrees prints without support
            if down < std::f64::consts::FRAC_1_SQRT_2 + 1e-3 {
                continue;
            }
            let on_bed = |&i: &u32| (f64::from(mesh.points[i as usize][k]) - bed).abs() <= near;
            if down > 0.999 && t.iter().all(on_bed) {
                s.flat += area;
            } else {
                s.overhang += area;
            }
        }
        s
    })
}

/// Triangles this close to one plane are one face (the cosine of half a degree).
const FLAT: f64 = 0.99996;
/// The sharpest turn between two strips of a round wall: a circle drawn with 12 sides.
const TURN: f64 = 0.857;
/// How parallel the strips' edges are (the cosine of one degree).
const PARALLEL: f64 = 0.99985;
/// How far a point may be from the circle, for each unit of its radius.
const OFF: f64 = 2e-4;
/// Directions remembered for one face. A strip of a round wall has one, or a few more where its
/// ends are rounded off too.
const DIRECTIONS: usize = 6;

/// The walls that go all the way round. A program that writes triangles makes such a wall of flat
/// strips, whose long edges run along the axis and lie on the true circle: strips are followed
/// from edge to edge, and their edges must then fit a circle with no gap.
fn rounds(mesh: &Mesh, normals: &[[f32; 3]], edges: &[Edge], extent: f64) -> Vec<Round> {
    let normal = |t: u32| normals[t as usize].map(f64::from);
    let at = |i: u32| mesh.points[i as usize].map(f64::from);
    let turn = |e: &Edge| dot(normal(e.sides[0]), normal(e.sides[1]));
    let mut faces = Sets::new(mesh.triangles.len());
    for e in edges.iter().filter(|e| turn(e) >= FLAT) {
        faces.join(e.sides[0], e.sides[1]);
    }
    // a node is a face together with one direction of its smooth edges
    let mut nodes: HashMap<u32, Vec<(u32, V)>> = HashMap::new();
    let mut links = Vec::new();
    let mut n = 0;
    for (i, e) in edges.iter().enumerate() {
        if !(TURN..FLAT).contains(&turn(e)) {
            continue;
        }
        let along = unit(sub(at(e.ends[1]), at(e.ends[0])));
        let pair = e.sides.map(|t| {
            let known = nodes.entry(faces.of(t)).or_default();
            if let Some((id, _)) = known.iter().find(|(_, d)| dot(*d, along).abs() >= PARALLEL) {
                return Some(*id);
            }
            if known.len() >= DIRECTIONS {
                return None;
            }
            known.push((n, along));
            n += 1;
            Some(n - 1)
        });
        if let [Some(a), Some(b)] = pair {
            links.push((a, b, i));
        }
    }
    let mut walls = Sets::new(n as usize);
    for &(a, b, _) in &links {
        walls.join(a, b);
    }
    let mut by_wall: HashMap<u32, Vec<usize>> = HashMap::new();
    for &(a, _, i) in &links {
        by_wall.entry(walls.of(a)).or_default().push(i);
    }
    // walls whose faces also bend another way at their ends (a ball, a ring)
    let mut bends: HashMap<u32, (usize, usize)> = HashMap::new();
    for of_face in nodes.values() {
        for (id, _) in of_face {
            let b = bends.entry(walls.of(*id)).or_default();
            b.0 += 1;
            b.1 += usize::from(of_face.len() > 1);
        }
    }
    by_wall
        .iter()
        .filter(|(_, wall)| wall.len() >= 12)
        .filter_map(|(id, wall)| {
            let r = circle(mesh, normals, wall.iter().map(|&i| &edges[i]), extent)?;
            let (all, bent) = bends.get(id).copied().unwrap_or_default();
            (bent * 10 < all * 9 || r.length > r.radius).then_some(r)
        })
        .collect()
}

/// The round wall these edges lie on, if they fit one.
fn circle<'a>(
    mesh: &Mesh,
    normals: &[[f32; 3]],
    wall: impl Iterator<Item = &'a Edge> + Clone,
    extent: f64,
) -> Option<Round> {
    let at = |i: u32| mesh.points[i as usize].map(f64::from);
    // the longest edge gives the axis best
    let mut axis = [0.0; 3];
    for e in wall.clone() {
        let d = sub(at(e.ends[1]), at(e.ends[0]));
        if dot(d, d) > dot(axis, axis) {
            axis = d;
        }
    }
    axis = unit(axis);
    let main = (0..3).fold(0, |m, k| {
        if axis[k].abs() > axis[m].abs() + 1e-9 {
            k
        } else {
            m
        }
    });
    if axis[main] < 0.0 {
        axis = axis.map(|x| -x);
    }
    let mut other = [0.0; 3];
    other[(main + 1) % 3] = 1.0;
    let u = unit(cross(other, axis));
    let v = cross(axis, u);
    let origin = at(wall.clone().next()?.ends[0]);
    let flat = |i: u32| {
        let d = sub(at(i), origin);
        (dot(d, u), dot(d, v), dot(d, axis))
    };
    let points = || wall.clone().flat_map(|e| e.ends).map(flat);
    // least squares for x² + y² = a x + b y + c, around the points' mean
    let n = points().count() as f64;
    let (mx, my) = points().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (mut xx, mut xy, mut yy, mut xz, mut yz) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y, _) in points() {
        let (x, y) = (x - mx, y - my);
        let z = x * x + y * y;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xz += x * z;
        yz += y * z;
    }
    let det = xx * yy - xy * xy;
    if det <= 1e-9 * xx * yy {
        return None;
    }
    let cx = mx + (xz * yy - yz * xy) / det / 2.0;
    let cy = my + (yz * xx - xz * xy) / det / 2.0;
    let away = |x: f64, y: f64| (x - cx).hypot(y - cy);
    let radius = points().map(|(x, y, _)| away(x, y)).sum::<f64>() / n;
    let off = OFF * radius + 2e-6 * extent;
    if points().any(|(x, y, _)| (away(x, y) - radius).abs() > off) {
        return None;
    }
    let mut angles: Vec<f64> = points().map(|(x, y, _)| (y - cy).atan2(x - cx)).collect();
    angles.sort_unstable_by(f64::total_cmp);
    let round = angles[0] + std::f64::consts::TAU - angles[angles.len() - 1];
    let gap = angles.windows(2).fold(round, |g, w| g.max(w[1] - w[0]));
    if gap > 32f64.to_radians() {
        return None;
    }
    let ends = |f: fn(f64, f64) -> f64, from| points().fold(from, |m, p| f(m, p.2));
    let (low, high) = (
        ends(f64::min, f64::INFINITY),
        ends(f64::max, f64::NEG_INFINITY),
    );
    // the wall faces its axis, or away from it
    let mut faces_out = 0.0;
    for e in wall.clone() {
        let (x, y, _) = flat(e.ends[0]);
        for &t in &e.sides {
            let n = normals[t as usize].map(f64::from);
            faces_out += dot(n, u) * (x - cx) + dot(n, v) * (y - cy);
        }
    }
    let mid = (low + high) / 2.0;
    Some(Round {
        axis,
        radius,
        length: high - low,
        at: std::array::from_fn(|k| origin[k] + u[k] * cx + v[k] * cy + axis[k] * mid),
        hole: faces_out < 0.0,
    })
}
