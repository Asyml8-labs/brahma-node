// SPDX-License-Identifier: AGPL-3.0-only
//! Reading text: PP-OCRv6 small. One model marks where writing is, a second tells which lines are
//! upside down, a third reads each line. The steps and numbers around them are RapidOCR's.

use std::path::Path;

use brahma_onnx::{Options, Session, Tensor};

use crate::resize::{cubic, linear_bytes, planes};
use crate::{round, said, Result, Rgb, IMAGENET_MEAN, IMAGENET_STD};

/// The picture is brought inside these sides first.
const SHORTEST: usize = 30;
const LONGEST: usize = 2000;
/// A picture this much wider than tall gets black above and below.
const WIDE: f64 = 8.0;
/// The side the first model needs at least.
const LOOK: usize = 736;
/// How sure a pixel, a line's place and its words must be.
const INK: f32 = 0.3;
const PLACE: f64 = 0.5;
const WORDS: f64 = 0.5;
/// How sure the second model must be that a line is upside down.
const TURNED: f32 = 0.9;
/// How far a line's box is grown: the first model marks only the middle of the letters.
const GROW: f64 = 1.6;
const MOST: usize = 1000;
/// Lines are read together, this many at a time.
const BATCH: usize = 6;
const TALL: usize = 48;
/// The second model looks at a line stretched to this.
const CHECK: (usize, usize) = (160, 80);
const READ_WIDTH: usize = 320;

type P = [f64; 2];
type Quad = [P; 4];

/// One line of text.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    pub confidence: f64,
    /// Left, top, right, bottom, 0 to 1 of the picture.
    pub bounds: [f64; 4],
}

pub struct Reader {
    places: Session,
    turned: Session,
    words: Session,
    /// What each of the third model's answers stands for; the first is "nothing".
    letters: Vec<String>,
}

impl Reader {
    /// `dir` holds the three models and the third one's settings, as `files::FILES` names them.
    pub fn open(dir: &Path) -> Result<Reader> {
        let open = |name: &str| Session::open(&dir.join(name), &Options::default()).map_err(said);
        let path = dir.join("read.yml");
        let settings =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut letters = vec![String::new()];
        letters.extend(listed(&settings, "character_dict:"));
        letters.push(" ".into());
        Ok(Reader {
            places: open("find.onnx")?,
            turned: open("turn.onnx")?,
            words: open("read.onnx")?,
            letters,
        })
    }

    /// Every line, in reading order.
    pub fn read(&self, img: &Rgb) -> Result<Vec<Line>> {
        if img.width == 0 || img.height == 0 {
            return Ok(Vec::new());
        }
        let sized = within(img);
        let (page, above) = padded(&sized);
        let quads = self.find(&page)?;
        let mut crops: Vec<Rgb> = quads.iter().map(|q| cut(&page, q)).collect();
        for c in &mut crops {
            if self.upside_down(c)? {
                c.rgb = c.rgb.chunks_exact(3).rev().flatten().copied().collect();
            }
        }
        let read = self.words(&crops)?;
        let (sx, sy) = (sized.width as f64, sized.height as f64);
        let mut lines = Vec::new();
        for (q, (text, confidence)) in quads.iter().zip(read) {
            if confidence < WORDS || text.trim().is_empty() {
                continue;
            }
            let x = q.map(|p| (p[0] / sx).clamp(0.0, 1.0));
            let y = q.map(|p| ((p[1] - above as f64) / sy).clamp(0.0, 1.0));
            let low = |v: [f64; 4]| round(v.into_iter().fold(1.0, f64::min), 4);
            let high = |v: [f64; 4]| round(v.into_iter().fold(0.0, f64::max), 4);
            lines.push(Line {
                text,
                confidence: round(confidence, 3),
                bounds: [low(x), low(y), high(x), high(y)],
            });
        }
        let row = |l: &Line| (l.bounds[1] * 20.0).round_ties_even();
        lines.sort_by(|a, b| {
            let by_row = row(a).total_cmp(&row(b));
            by_row.then(a.bounds[0].total_cmp(&b.bounds[0]))
        });
        Ok(lines)
    }

    /// Where the lines are, as corners from the top left round, top to bottom.
    fn find(&self, img: &Rgb) -> Result<Vec<Quad>> {
        let short = img.width.min(img.height);
        let ratio = (LOOK as f64 / short as f64).max(1.0);
        let (w, h) = (whole(img.width, ratio), whole(img.height, ratio));
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let ready = linear_bytes(img, w, h);
        let mut pixels = vec![0.0; w * h * 3];
        lay(&ready, &mut pixels, w);
        let ink = run(&self.places, &[1, 3, h as i64, w as i64], pixels)?;
        let ink = ink.data::<f32>().map_err(said)?;
        if ink.len() != w * h {
            return Err("the text model gave an answer of the wrong size".into());
        }
        let mut quads = Vec::new();
        for blob in blobs(ink, w, h).iter().take(MOST) {
            let (quad, side) = tightest(blob);
            if side < 3.0 || inside(ink, w, h, &quad) < PLACE {
                continue;
            }
            let (quad, side) = tightest(&grown(&quad));
            if side < 5.0 {
                continue;
            }
            let to = |v: f64, from: usize, to: usize| {
                let v = (v / from as f64 * to as f64).round_ties_even();
                v.clamp(0.0, to as f64).min(to as f64 - 1.0)
            };
            let quad = clockwise(quad.map(|[x, y]| [to(x, w, img.width), to(y, h, img.height)]));
            if apart(quad[0], quad[1]) as usize > 3 && apart(quad[0], quad[3]) as usize > 3 {
                quads.push(quad);
            }
        }
        quads.sort_by(|a, b| a[0][1].total_cmp(&b[0][1]));
        // boxes less than 10 pixels below the one before are on its row, and go left to right
        let mut start = 0;
        for i in 1..=quads.len() {
            if i == quads.len() || quads[i][0][1] - quads[i - 1][0][1] >= 10.0 {
                quads[start..i].sort_by(|a, b| a[0][0].total_cmp(&b[0][0]));
                start = i;
            }
        }
        Ok(quads)
    }

    fn upside_down(&self, line: &Rgb) -> Result<bool> {
        let (w, h) = CHECK;
        let pixels = planes(&linear_bytes(line, w, h), IMAGENET_MEAN, IMAGENET_STD);
        let out = run(&self.turned, &[1, 3, h as i64, w as i64], pixels)?;
        let out = out.data::<f32>().map_err(said)?;
        Ok(out.len() == 2 && out[1] > TURNED)
    }

    /// Each line's text and how sure the model is.
    fn words(&self, lines: &[Rgb]) -> Result<Vec<(String, f64)>> {
        let ratio = |l: &Rgb| l.width as f64 / l.height as f64;
        // lines of like length are read together, since the short ones are padded to the longest
        let mut order: Vec<usize> = (0..lines.len()).collect();
        order.sort_by(|&a, &b| ratio(&lines[a]).total_cmp(&ratio(&lines[b])));
        let mut out = vec![(String::new(), 0.0); lines.len()];
        for group in order.chunks(BATCH) {
            let widest = group.iter().map(|&i| ratio(&lines[i]));
            let widest = widest.fold(READ_WIDTH as f64 / TALL as f64, f64::max);
            let width = (TALL as f64 * widest) as usize;
            let each = 3 * TALL * width;
            let mut pixels = vec![0.0; group.len() * each];
            for (&i, p) in group.iter().zip(pixels.chunks_exact_mut(each)) {
                lay(&to_height(&lines[i], width), p, width);
            }
            let shape = [group.len() as i64, 3, TALL as i64, width as i64];
            let found = run(&self.words, &shape, pixels)?;
            let &[_, steps, kinds] = found.shape() else {
                return Err("the text model gave an answer of the wrong shape".into());
            };
            if kinds as usize != self.letters.len() {
                return Err("the text model's answers don't fit its list of letters".into());
            }
            let found = found.data::<f32>().map_err(said)?;
            let each = (steps * kinds) as usize;
            for (&i, f) in group.iter().zip(found.chunks_exact(each.max(1))) {
                out[i] = self.spell(f);
            }
        }
        Ok(out)
    }

    /// The likeliest letter at each step, with repeats and "nothing" left out.
    fn spell(&self, steps: &[f32]) -> (String, f64) {
        let (mut text, mut sum, mut n, mut last) = (String::new(), 0.0, 0, 0);
        for step in steps.chunks_exact(self.letters.len()) {
            let mut best = 0;
            for (i, v) in step.iter().enumerate() {
                if *v > step[best] {
                    best = i;
                }
            }
            if best != last && best != 0 {
                text.push_str(&self.letters[best]);
                sum += step[best] as f64;
                n += 1;
            }
            last = best;
        }
        (text, if n > 0 { sum / n as f64 } else { 0.0 })
    }
}

/// The one-letter entries under `name`, the last list in a YAML file.
fn listed<'a>(yaml: &'a str, name: &str) -> impl Iterator<Item = String> + 'a {
    let list = yaml.split_once(name).map_or("", |(_, l)| l);
    // only a newline ends a line here: some of the letters are other kinds of line end
    list.split('\n').filter_map(|l| {
        let v = l.strip_prefix("  - ")?;
        let quoted = |q: char| v.strip_prefix(q)?.strip_suffix(q);
        Some(match (quoted('\''), quoted('"')) {
            (Some(v), _) => v.replace("''", "'"),
            (_, Some(v)) => v.replace("\\\\", "\\"),
            _ => v.to_string(),
        })
    })
}

fn run(session: &Session, shape: &[i64], pixels: Vec<f32>) -> Result<Tensor> {
    let input = Tensor::new(shape, pixels).map_err(said)?;
    let (from, to) = (&session.inputs()[0].name, &session.outputs()[0].name);
    let mut out = session.run(&[(from, &input)], &[to]).map_err(said)?;
    out.pop()
        .ok_or_else(|| "the text model gave no answer".into())
}

/// `v` times `ratio`, to a whole number of the 32 pixels the first model works in.
fn whole(v: usize, ratio: f64) -> usize {
    ((v as f64 * ratio).trunc() / 32.0).round_ties_even() as usize * 32
}

/// The picture with its sides between SHORTEST and LONGEST.
fn within(img: &Rgb) -> Rgb {
    let mut img = img.clone();
    let mut resize = |ratio: fn(&Rgb) -> f64, wrong: fn(&Rgb) -> bool| {
        if wrong(&img) {
            let k = ratio(&img);
            let (w, h) = (whole(img.width, k).max(32), whole(img.height, k).max(32));
            img = linear_bytes(&img, w, h);
        }
    };
    resize(
        |i| LONGEST as f64 / i.width.max(i.height) as f64,
        |i| i.width.max(i.height) > LONGEST,
    );
    resize(
        |i| SHORTEST as f64 / i.width.min(i.height) as f64,
        |i| i.width.min(i.height) < SHORTEST,
    );
    img
}

/// A very low or very wide picture with black above and below, and how much above.
fn padded(img: &Rgb) -> (Rgb, usize) {
    let (w, h) = (img.width, img.height);
    if h > SHORTEST && w as f64 / h as f64 <= WIDE {
        return (img.clone(), 0);
    }
    let pad = (((w as f64 / WIDE) as usize).max(SHORTEST) * 2).abs_diff(h) / 2;
    let mut rgb = vec![0; w * pad * 3];
    rgb.extend_from_slice(&img.rgb);
    rgb.resize(w * (h + 2 * pad) * 3, 0);
    let height = h + 2 * pad;
    (
        Rgb {
            width: w,
            height,
            rgb,
        },
        pad,
    )
}

/// A line TALL pixels high, and no wider than `most`.
fn to_height(img: &Rgb, most: usize) -> Rgb {
    let w = (TALL as f64 * (img.width as f64 / img.height as f64)).ceil() as usize;
    linear_bytes(img, w.clamp(1, most), TALL)
}

/// Puts a picture at the left of planes `width` across: blue, green, red, each -1 to 1.
fn lay(img: &Rgb, planes: &mut [f32], width: usize) {
    let plane = planes.len() / 3;
    for (i, p) in img.rgb.chunks_exact(3).enumerate() {
        let at = i / img.width * width + i % img.width;
        for c in 0..3 {
            planes[c * plane + at] = ((p[2 - c] as f64 / 255.0 - 0.5) / 0.5) as f32;
        }
    }
}

/// The edge pixels of each patch of ink, after every inked pixel also inks the ones to its
/// right and below.
fn blobs(ink: &[f32], w: usize, h: usize) -> Vec<Vec<P>> {
    let on = |x: usize, y: usize| ink[y * w + x] > INK;
    let mut left = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, y0) = (x.saturating_sub(1), y.saturating_sub(1));
            left[y * w + x] = on(x, y) || on(x0, y) || on(x, y0) || on(x0, y0);
        }
    }
    let mut out = Vec::new();
    let mut todo = Vec::new();
    for i in 0..w * h {
        if !left[i] {
            continue;
        }
        // the first and last pixel of each row are enough for the shape around it
        let mut rows = std::collections::BTreeMap::<usize, (usize, usize)>::new();
        left[i] = false;
        todo.push(i);
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            let row = rows.entry(y).or_insert((x, x));
            *row = (row.0.min(x), row.1.max(x));
            for v in y.saturating_sub(1)..(y + 2).min(h) {
                for u in x.saturating_sub(1)..(x + 2).min(w) {
                    if std::mem::take(&mut left[v * w + u]) {
                        todo.push(v * w + u);
                    }
                }
            }
        }
        let ends = |(&y, &(a, b)): (&usize, &(usize, usize))| [[a, y], [b, y]];
        let points = rows.iter().flat_map(ends);
        out.push(points.map(|[x, y]| [x as f64, y as f64]).collect());
    }
    out
}

fn apart(a: P, b: P) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Which side of the line from `a` to `b` the point `c` is on, and by how much.
fn side(a: P, b: P, c: P) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// The points a string pulled tight around them all would touch.
fn hull(points: &[P]) -> Vec<P> {
    let mut p = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let half = |points: &mut dyn Iterator<Item = &P>| {
        let mut out: Vec<P> = Vec::new();
        for &c in points {
            while out.len() > 1 && side(out[out.len() - 2], out[out.len() - 1], c) <= 0.0 {
                out.pop();
            }
            out.push(c);
        }
        out.pop();
        out
    };
    let mut out = half(&mut p.iter());
    out.extend(half(&mut p.iter().rev()));
    out
}

/// The smallest turned rectangle around the points, from its top left corner round, and its
/// shorter side.
fn tightest(points: &[P]) -> (Quad, f64) {
    let hull = hull(points);
    let mut best = (f64::INFINITY, [hull[0]; 4], 0.0);
    for (i, &a) in hull.iter().enumerate() {
        let b = hull[(i + 1) % hull.len()];
        let long = apart(a, b);
        if long == 0.0 {
            continue;
        }
        let u = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
        let along = |p: &P| p[0] * u[0] + p[1] * u[1];
        let across = |p: &P| p[1] * u[0] - p[0] * u[1];
        let ends = |f: &dyn Fn(&P) -> f64| {
            let v = hull.iter().map(f);
            v.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(v), h.max(v))
            })
        };
        let ((l, r), (t, d)) = (ends(&along), ends(&across));
        let area = (r - l) * (d - t);
        if area < best.0 {
            let at = |a: f64, c: f64| [a * u[0] - c * u[1], a * u[1] + c * u[0]];
            best = (
                area,
                [at(l, t), at(r, t), at(r, d), at(l, d)],
                (r - l).min(d - t),
            );
        }
    }
    (clockwise(best.1), best.2)
}

/// The corners from the top left round.
fn clockwise(mut q: Quad) -> Quad {
    q.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let [a, b, c, d] = q;
    let (tl, bl) = if b[1] > a[1] { (a, b) } else { (b, a) };
    let (tr, br) = if d[1] > c[1] { (c, d) } else { (d, c) };
    [tl, tr, br, bl]
}

/// The mean of the ink inside a box.
fn inside(ink: &[f32], w: usize, h: usize, q: &Quad) -> f64 {
    let q = q.map(|p| p.map(f64::floor));
    let ys = q.map(|p| p[1]);
    let top = ys.into_iter().fold(f64::INFINITY, f64::min).max(0.0) as usize;
    let end = ys.into_iter().fold(0.0, f64::max).min(h as f64 - 1.0) as usize;
    let (mut sum, mut n) = (0.0, 0);
    for y in top..=end {
        let (mut l, mut r) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..4 {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            let (a, b) = if a[1] <= b[1] { (a, b) } else { (b, a) };
            let v = y as f64;
            if v < a[1] || v > b[1] {
                continue;
            }
            let at = |v: f64| a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]);
            let (s, e) = if a[1] == b[1] {
                (a[0], b[0])
            } else {
                (at(v), at(v))
            };
            l = l.min(s).min(e);
            r = r.max(s).max(e);
        }
        if l > r {
            continue;
        }
        let l = l.round().max(0.0) as usize;
        let r = r.round().clamp(0.0, w as f64 - 1.0) as usize;
        for v in ink.get(y * w + l..=y * w + r).unwrap_or_default() {
            sum += *v as f64;
            n += 1;
        }
    }
    if n > 0 {
        sum / n as f64
    } else {
        0.0
    }
}

/// The outline of a box pushed out on every side with rounded corners, on whole pixels
/// (Clipper's offset, which RapidOCR uses).
fn grown(q: &Quad) -> Vec<P> {
    let next = |i: usize| (i + 1) % 4;
    let area = (0..4)
        .map(|i| q[i][0] * q[next(i)][1] - q[next(i)][0] * q[i][1])
        .sum::<f64>();
    let round_it = (0..4).map(|i| apart(q[i], q[next(i)])).sum::<f64>();
    let by = (area / 2.0).abs() * GROW / round_it;
    let q = q.map(|p| p.map(f64::trunc));
    let steps = std::f64::consts::PI / (1.0 - 0.25 / by.max(0.25)).acos();
    let steps = steps.min(by * std::f64::consts::PI) / std::f64::consts::TAU;
    let out = |i: usize| {
        let (a, b) = (q[i], q[next(i)]);
        // the corners go clockwise on the screen, so outside is on the left
        let n = apart(a, b).max(1e-9);
        ((b[1] - a[1]) / n, (a[0] - b[0]) / n)
    };
    let mut points = Vec::new();
    for (i, corner) in q.iter().enumerate() {
        let (from, to) = (out((i + 3) % 4), out(i));
        let turn = (from.0 * to.1 - from.1 * to.0).atan2(from.0 * to.0 + from.1 * to.1);
        let count = (steps * turn.abs()).round().max(1.0);
        for k in 0..=count as usize {
            let (s, c) = (turn * k as f64 / count).sin_cos();
            let (x, y) = (from.0 * c - from.1 * s, from.0 * s + from.1 * c);
            points.push([(corner[0] + x * by).round(), (corner[1] + y * by).round()]);
        }
    }
    points
}

/// The box's piece of the picture, laid flat, and turned a quarter when it is upright.
fn cut(img: &Rgb, q: &Quad) -> Rgb {
    let w = apart(q[0], q[1]).max(apart(q[2], q[3])) as usize;
    let h = apart(q[0], q[3]).max(apart(q[1], q[2])) as usize;
    let (w, h) = (w.max(1), h.max(1));
    // the flat piece's unit square to the picture's corners (Heckbert's square to quad)
    let sum = [0, 1].map(|c| q[0][c] - q[1][c] + q[2][c] - q[3][c]);
    let (a, b) = (
        [0, 1].map(|c| q[1][c] - q[2][c]),
        [0, 1].map(|c| q[3][c] - q[2][c]),
    );
    let det = a[0] * b[1] - b[0] * a[1];
    let g = (sum[0] * b[1] - b[0] * sum[1]) / det;
    let k = (a[0] * sum[1] - sum[0] * a[1]) / det;
    let (g, k) = if det == 0.0 { (0.0, 0.0) } else { (g, k) };
    let along = [0, 1].map(|c| q[1][c] - q[0][c] + g * q[1][c]);
    let down = [0, 1].map(|c| q[3][c] - q[0][c] + k * q[3][c]);
    let pixel = |x: i64, y: i64, c: usize| {
        let x = x.clamp(0, img.width as i64 - 1) as usize;
        let y = y.clamp(0, img.height as i64 - 1) as usize;
        img.rgb[(y * img.width + x) * 3 + c] as f32
    };
    let mut rgb = Vec::with_capacity(w * h * 3);
    for v in 0..h {
        for u in 0..w {
            let (u, v) = (u as f64 / w as f64, v as f64 / h as f64);
            let z = g * u + k * v + 1.0;
            // positions are rounded to 1/32 of a pixel
            let at = [0, 1].map(|c| {
                let p = (along[c] * u + down[c] * v + q[0][c]) / z;
                (p * 32.0).round_ties_even() as i64
            });
            let (wx, wy) = (
                cubic((at[0] & 31) as f32 / 32.0),
                cubic((at[1] & 31) as f32 / 32.0),
            );
            let (x, y) = ((at[0] >> 5) - 1, (at[1] >> 5) - 1);
            for c in 0..3 {
                let mut sum = 0.0;
                for (j, wy) in wy.iter().enumerate() {
                    for (i, wx) in wx.iter().enumerate() {
                        sum += pixel(x + i as i64, y + j as i64, c) * wx * wy;
                    }
                }
                rgb.push(sum.round_ties_even().clamp(0.0, 255.0) as u8);
            }
        }
    }
    if (h as f64) < w as f64 * 1.5 {
        return Rgb {
            width: w,
            height: h,
            rgb,
        };
    }
    // a quarter turn to the left
    let mut turned = Vec::with_capacity(rgb.len());
    for x in (0..w).rev() {
        for y in 0..h {
            turned.extend_from_slice(&rgb[(y * w + x) * 3..][..3]);
        }
    }
    Rgb {
        width: h,
        height: w,
        rgb: turned,
    }
}
