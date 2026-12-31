// SPDX-License-Identifier: AGPL-3.0-only
//! A shape as a picture: four views without perspective, lit from the viewer's upper left, with
//! dark lines where the surface bends sharply or something is in front of something else.

use super::measure::{cross, dot, sub, unit, Facts, V};
use super::Mesh;
use crate::Rgb;

/// Each pixel of the picture is the mean of this many squared.
const FINE: usize = 2;
/// Pixels looked at for one picture. A real part needs far fewer; a file made to be slow gets none.
const WORK: usize = 1 << 30;
/// The part of a view's width that the shape fills.
const FILL: f64 = 0.9;
const PAPER: [f64; 3] = [255.0, 255.0, 255.0];
const PAINT: [f64; 3] = [150.0, 180.0, 215.0];
const LINE: [f64; 3] = [30.0, 40.0, 55.0];
const NOTHING: u32 = u32::MAX;

/// Which way the viewer is, and which way is up in the view: the order of `super::VIEWS`.
const FROM: [(V, V); 4] = [
    ([1.0, -1.3, 0.9], [0.0, 0.0, 1.0]),
    ([-1.0, 1.3, -0.9], [0.0, 0.0, 1.0]),
    ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
];

/// The four views in a square of `side` pixels, or None when they would take too long.
pub fn views(mesh: &Mesh, facts: &Facts, side: usize) -> Option<Rgb> {
    let tile = side / 2;
    let mut rgb = vec![255; side * side * 3];
    let mut work = WORK;
    for (k, &(eye, up)) in FROM.iter().enumerate() {
        let (left, top) = (k % 2 * tile, k / 2 * tile);
        let view = view(mesh, facts, tile, eye, up, &mut work)?;
        for y in 0..tile {
            let to = ((top + y) * side + left) * 3;
            rgb[to..to + tile * 3].copy_from_slice(&view[y * tile * 3..][..tile * 3]);
        }
    }
    Rgb::new(side, side, rgb).ok()
}

fn view(
    mesh: &Mesh,
    facts: &Facts,
    tile: usize,
    eye: V,
    up: V,
    work: &mut usize,
) -> Option<Vec<u8>> {
    let toward = unit(eye);
    let right = unit(cross(up, toward));
    let up = cross(toward, right);
    let n = tile * FINE;
    // the shape's own middle in this view, not its box's
    let seen: Vec<V> = mesh
        .points
        .iter()
        .map(|p| {
            let p = sub(p.map(f64::from), facts.low);
            [dot(p, right), dot(p, up), dot(p, toward)]
        })
        .collect();
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &seen {
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let wide = (high[0] - low[0]).max(high[1] - low[1]);
    let scale = FILL * n as f64 / wide.max(f64::MIN_POSITIVE);
    let half = n as f64 / 2.0;
    // pixels to the right, pixels down, and pixels towards the viewer
    let seen: Vec<V> = seen
        .iter()
        .map(|p| {
            [
                half + (p[0] - (low[0] + high[0]) / 2.0) * scale,
                half - (p[1] - (low[1] + high[1]) / 2.0) * scale,
                (p[2] - low[2]) * scale,
            ]
        })
        .collect();

    let mut depth = vec![f32::NEG_INFINITY; n * n];
    let mut front = vec![NOTHING; n * n];
    for (i, t) in mesh.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|i| seen[i as usize]);
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-12 {
            continue;
        }
        let span = |k: usize| {
            let low = a[k].min(b[k]).min(c[k]) - 0.5;
            let high = a[k].max(b[k]).max(c[k]) - 0.5;
            // inside the view by FILL, whatever the numbers are
            (
                low.ceil().max(0.0) as usize,
                (high.floor().max(-1.0) + 1.0) as usize,
            )
        };
        let ((x0, x1), (y0, y1)) = (span(0), span(1));
        let (x1, y1) = (x1.min(n), y1.min(n));
        *work = work.checked_sub(1 + x1.saturating_sub(x0) * y1.saturating_sub(y0))?;
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let wb = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / area;
                let wc = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area;
                if wb < 0.0 || wc < 0.0 || wb + wc > 1.0 {
                    continue;
                }
                let z = (a[2] + wb * (b[2] - a[2]) + wc * (c[2] - a[2])) as f32;
                if z > depth[y * n + x] {
                    depth[y * n + x] = z;
                    front[y * n + x] = i as u32;
                }
            }
        }
    }

    // each triangle's direction as the viewer has it: right, down, towards
    let facing = |i: u32| {
        let m = facts.normals[i as usize].map(f64::from);
        let m = [dot(m, right), -dot(m, up), dot(m, toward)];
        // an open shape may show its back
        if m[2] < 0.0 {
            m.map(|v| -v)
        } else {
            m
        }
    };
    let light = unit([-0.4, -0.6, 1.0]);
    let line = |x: usize, y: usize, x2: usize, y2: usize| {
        let (p, q) = (y * n + x, y2 * n + x2);
        match (front[p], front[q]) {
            (NOTHING, NOTHING) => false,
            (NOTHING, _) | (_, NOTHING) => true,
            (i, j) if i == j => false,
            (i, j) => {
                let (a, b) = (facing(i), facing(j));
                if dot(a, b) < 0.9 {
                    return true;
                }
                // where a smooth surface would be one pixel on, and where it is
                let step = |m: V| {
                    let d = if x2 > x { m[0] } else { m[1] };
                    -d / m[2].max(0.02)
                };
                let (gone, want) = (f64::from(depth[q] - depth[p]), (step(a), step(b)));
                let slack = 4.0 + (want.0 - want.1).abs();
                (gone - want.0).abs() > slack && (gone - want.1).abs() > slack
            }
        }
    };
    let mut fine = vec![PAPER; n * n];
    for y in 0..n {
        for x in 0..n {
            let i = front[y * n + x];
            if x + 1 < n && line(x, y, x + 1, y) || y + 1 < n && line(x, y, x, y + 1) {
                fine[y * n + x] = LINE;
            } else if i != NOTHING {
                let bright = 0.35 + 0.65 * dot(facing(i), light).max(0.0);
                fine[y * n + x] = PAINT.map(|c| (c * bright * 1.15).min(255.0));
            }
        }
    }
    let mut out = Vec::with_capacity(tile * tile * 3);
    for y in 0..tile {
        for x in 0..tile {
            let mut sum = [0.0; 3];
            for dy in 0..FINE {
                for dx in 0..FINE {
                    let dot = fine[(y * FINE + dy) * n + x * FINE + dx];
                    sum = std::array::from_fn(|k| sum[k] + dot[k]);
                }
            }
            out.extend(sum.map(|v: f64| (v / (FINE * FINE) as f64).round() as u8));
        }
    }
    Some(out)
}
