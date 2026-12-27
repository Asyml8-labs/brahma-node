// SPDX-License-Identifier: AGPL-3.0-only
//! Faces, hands with their gestures, and bodies: Google's MediaPipe models with the steps MediaPipe
//! runs around them. A face is found, never recognised: there is no model that could.

use std::path::Path;

use brahma_onnx::{Options, Session, Tensor};

use crate::tflite::{to_onnx, unbundle};
use crate::warp::{warp, Affine, Edge};
use crate::{Result, Rgb};

/// A point of the picture, 0 to 1 from its left and top; `z` is depth on the scale of `x`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// How sure the model is that the point can be seen (bodies only).
    pub visibility: f32,
}

/// Something found by one of the detectors: its box and points, 0 to 1 of the picture.
#[derive(Clone, Debug)]
pub struct Found {
    pub score: f32,
    /// left, top, right, bottom
    pub bounds: [f32; 4],
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Debug)]
pub struct Hand {
    pub points: Vec<Point>,
    /// The hand as MediaPipe names it: the person's own left or right in a picture that isn't mirrored.
    pub right: bool,
    /// MediaPipe's gesture ("Thumb_Up", or "None") and its score.
    pub gesture: (&'static str, f32),
}

/// A turned rectangle: centre and size as fractions of the picture, angle in radians.
#[derive(Clone, Copy, Debug)]
struct Roi {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    angle: f32,
}

fn session(model: &[u8]) -> Result<Session> {
    Session::from_bytes(&to_onnx(model)?, &Options { threads: 2 }).map_err(|e| e.to_string())
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn run(s: &Session, inputs: &[Tensor], outputs: &[&str]) -> Result<Vec<Vec<f32>>> {
    let names: Vec<String> = (0..inputs.len()).map(|i| format!("x{i}")).collect();
    let inputs: Vec<(&str, &Tensor)> = names.iter().map(String::as_str).zip(inputs).collect();
    let out = s.run(&inputs, outputs).map_err(|e| e.to_string())?;
    out.iter()
        .map(|t| {
            t.data::<f32>()
                .map(<[f32]>::to_vec)
                .map_err(|e| e.to_string())
        })
        .collect()
}

/// The square `side` of pixels under `roi`, as the model takes it: values from `lo` to 1.
fn crop(img: &Rgb, roi: &Roi, side: usize, lo: f32, edge: Edge) -> Result<Tensor> {
    let (iw, ih) = (img.width as f64, img.height as f64);
    let (w, h) = (
        roi.w as f64 * iw / side as f64,
        roi.h as f64 * ih / side as f64,
    );
    let (sin, cos) = (roi.angle as f64).sin_cos();
    let half = side as f64 / 2.0;
    let m: Affine = [
        cos * w,
        -sin * h,
        roi.cx as f64 * iw - half * (cos * w - sin * h),
        sin * w,
        cos * h,
        roi.cy as f64 * ih - half * (sin * w + cos * h),
    ];
    let px = warp(img, &m, side, side, edge);
    let v = px
        .iter()
        .map(|&p| p as f32 * (1.0 - lo) / 255.0 + lo)
        .collect();
    let side = side as i64;
    Tensor::new(&[1, side, side, 3], v).map_err(|e| e.to_string())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One of MediaPipe's single-shot detectors.
struct Detector {
    model: Session,
    side: usize,
    lo: f32,
    anchors: Vec<[f32; 2]>,
    points: usize,
}

impl Detector {
    /// `layers` are the output grids: cells per side, and boxes per cell.
    fn new(
        model: &[u8],
        side: usize,
        lo: f32,
        layers: &[(usize, usize)],
        points: usize,
    ) -> Result<Detector> {
        let mut anchors = Vec::new();
        for &(n, per_cell) in layers {
            for y in 0..n {
                for x in 0..n {
                    let c = [(x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32];
                    anchors.extend(std::iter::repeat(c).take(per_cell));
                }
            }
        }
        Ok(Detector {
            model: session(model)?,
            side,
            lo,
            anchors,
            points,
        })
    }

    /// Everything scored `threshold` or better, best first, overlapping finds merged.
    fn find(&self, img: &Rgb, threshold: f32) -> Result<Vec<Found>> {
        // the picture fits the square with black bars
        let (iw, ih) = (img.width as f32, img.height as f32);
        let long = iw.max(ih);
        let all = Roi {
            cx: 0.5,
            cy: 0.5,
            w: long / iw,
            h: long / ih,
            angle: 0.0,
        };
        let out = run(
            &self.model,
            &[crop(img, &all, self.side, self.lo, Edge::Black)?],
            &["y0", "y1"],
        )?;
        let (boxes, scores) = (&out[0], &out[1]);
        let n = 4 + 2 * self.points;
        if boxes.len() != self.anchors.len() * n || scores.len() != self.anchors.len() {
            return Err("the detector's answer has an unexpected size".into());
        }
        let side = self.side as f32;
        let mut found: Vec<Found> = Vec::new();
        for (i, a) in self.anchors.iter().enumerate() {
            let score = sigmoid(scores[i].clamp(-100.0, 100.0));
            if score < threshold {
                continue;
            }
            let b = &boxes[i * n..(i + 1) * n];
            // from the square to the picture
            let x = |v: f32| (v / side + a[0] - 0.5) * all.w + 0.5;
            let y = |v: f32| (v / side + a[1] - 0.5) * all.h + 0.5;
            found.push(Found {
                score,
                bounds: [
                    x(b[0] - b[2] / 2.0),
                    y(b[1] - b[3] / 2.0),
                    x(b[0] + b[2] / 2.0),
                    y(b[1] + b[3] / 2.0),
                ],
                points: b[4..].chunks_exact(2).map(|p| [x(p[0]), y(p[1])]).collect(),
            });
        }
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(merge(found, 0.3))
    }
}

fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let all = area(a) + area(b) - w * h;
    if all > 0.0 {
        w * h / all
    } else {
        0.0
    }
}

/// MediaPipe's weighted suppression: finds that overlap the best one become one, averaged by score.
fn merge(mut left: Vec<Found>, threshold: f32) -> Vec<Found> {
    let mut out = Vec::new();
    while !left.is_empty() {
        let best = left[0].clone();
        let (same, rest): (Vec<Found>, Vec<Found>) = left
            .into_iter()
            .partition(|f| overlap(&f.bounds, &best.bounds) > threshold);
        left = rest;
        if same.is_empty() {
            // a box without an area overlaps nothing, not even itself
            left.remove(0);
            continue;
        }
        let total: f32 = same.iter().map(|f| f.score).sum();
        let mean =
            |v: &dyn Fn(&Found) -> f32| same.iter().map(|f| v(f) * f.score).sum::<f32>() / total;
        out.push(Found {
            score: best.score,
            bounds: std::array::from_fn(|i| mean(&|f| f.bounds[i])),
            points: (0..best.points.len())
                .map(|i| [mean(&|f| f.points[i][0]), mean(&|f| f.points[i][1])])
                .collect(),
        });
    }
    out
}

/// The turn that points the line from `a` to `b` at `target` radians, a quarter turn being up.
fn turn(target: f32, a: [f32; 2], b: [f32; 2], w: f32, h: f32) -> f32 {
    use std::f32::consts::PI;
    let t = target - (-(b[1] - a[1]) * h).atan2((b[0] - a[0]) * w);
    t - 2.0 * PI * ((t + PI) / (2.0 * PI)).floor()
}

/// Points of a `side`-pixel crop under `roi`, as points of the picture.
fn place(p: &mut Point, roi: &Roi, side: f32) {
    let (x, y) = (p.x / side - 0.5, p.y / side - 0.5);
    let (sin, cos) = roi.angle.sin_cos();
    p.x = (cos * x - sin * y) * roi.w + roi.cx;
    p.y = (sin * x + cos * y) * roi.h + roi.cy;
    p.z = p.z / side * roi.w;
}

/// Bodies stand upright in their crop.
const UP: f32 = std::f32::consts::FRAC_PI_2;
/// MediaPipe means 90 degrees for hands too, but passes 90 as radians. Every hand is 27 degrees off
/// upright, and matching that is what gives MediaPipe's answers.
const HAND_UP: f32 = 90.0;

pub struct Faces(Detector);

impl Faces {
    /// From blaze_face_short_range.tflite.
    pub fn open(path: &Path) -> Result<Faces> {
        Ok(Faces(Detector::new(
            &read(path)?,
            128,
            -1.0,
            &[(16, 2), (8, 6)],
            6,
        )?))
    }

    /// Faces, best first. The first two points of each are the eyes.
    pub fn find(&self, img: &Rgb) -> Result<Vec<Found>> {
        self.0.find(img, 0.5)
    }
}

const GESTURES: [&str; 8] = [
    "None",
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "Thumb_Down",
    "Thumb_Up",
    "Victory",
    "ILoveYou",
];
const MAX_HANDS: usize = 4;
const MAX_BODIES: usize = 4;

pub struct Hands {
    palms: Detector,
    points: Session,
    embed: Session,
    classify: Session,
}

impl Hands {
    /// From gesture_recognizer.task.
    pub fn open(path: &Path) -> Result<Hands> {
        let file = read(path)?;
        let hand = unbundle(&file, "hand_landmarker.task")?;
        let gesture = unbundle(&file, "hand_gesture_recognizer.task")?;
        let palms = unbundle(hand, "hand_detector.tflite")?;
        Ok(Hands {
            palms: Detector::new(palms, 192, 0.0, &[(24, 2), (12, 6)], 7)?,
            points: session(unbundle(hand, "hand_landmarks_detector.tflite")?)?,
            embed: session(unbundle(gesture, "gesture_embedder.tflite")?)?,
            classify: session(unbundle(gesture, "canned_gesture_classifier.tflite")?)?,
        })
    }

    pub fn find(&self, img: &Rgb) -> Result<Vec<Hand>> {
        let (iw, ih) = (img.width as f32, img.height as f32);
        let mut hands: Vec<Hand> = Vec::new();
        for palm in self.palms.find(img, 0.5)?.iter().take(MAX_HANDS) {
            // the palm's box, turned by the line from the wrist to the middle finger, moved and grown to the whole hand
            let angle = turn(HAND_UP, palm.points[0], palm.points[2], iw, ih);
            let [l, t, r, b] = palm.bounds;
            let (w, h) = ((r - l) * iw, (b - t) * ih);
            let (sin, cos) = angle.sin_cos();
            let long = w.max(h) * 2.6;
            let roi = Roi {
                cx: (l + r) / 2.0 + h * 0.5 * sin / iw,
                cy: (t + b) / 2.0 - h * 0.5 * cos / ih,
                w: long / iw,
                h: long / ih,
                angle,
            };
            let x = crop(img, &roi, 224, 0.0, Edge::Repeat)?;
            let out = run(&self.points, &[x], &["y0", "y1", "y2", "y3"])?;
            if out[1][0] < 0.5 {
                continue;
            }
            let mut points: Vec<Point> = out[0]
                .chunks_exact(3)
                .map(|p| Point {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                    visibility: 1.0,
                })
                .collect();
            points.iter_mut().for_each(|p| place(p, &roi, 224.0));
            if hands.iter().any(|h| same_hand(&h.points, &points, iw, ih)) {
                continue;
            }
            let side = out[2][0];
            // the world points: turned back like the others, in metres
            let world: Vec<[f32; 3]> = out[3]
                .chunks_exact(3)
                .map(|p| [cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]])
                .collect();
            let gesture = self.gesture(&points, &world, side, iw, ih)?;
            hands.push(Hand {
                points,
                right: side >= 0.5,
                gesture,
            });
        }
        Ok(hands)
    }

    fn gesture(
        &self,
        points: &[Point],
        world: &[[f32; 3]],
        side: f32,
        w: f32,
        h: f32,
    ) -> Result<(&'static str, f32)> {
        let long = w.max(h);
        let flat: Vec<[f32; 3]> = points
            .iter()
            .map(|p| {
                [
                    (p.x - 0.5) * w / long + 0.5,
                    (p.y - 0.5) * h / long + 0.5,
                    p.z,
                ]
            })
            .collect();
        let tensor = |shape: &[i64], v: Vec<f32>| Tensor::new(shape, v).map_err(|e| e.to_string());
        let inputs = [
            tensor(&[1, 21, 3], centred(&flat))?,
            tensor(&[1, 1], vec![side])?,
            tensor(&[1, 21, 3], centred(world))?,
        ];
        let e = run(&self.embed, &inputs, &["y0"])?.remove(0);
        let p = run(&self.classify, &[tensor(&[1, 128], e)?], &["y0"])?.remove(0);
        let (i, &score) = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or("no gesture scores")?;
        Ok((GESTURES.get(i).copied().unwrap_or("None"), score))
    }
}

/// Points measured from the first, on the scale of the longer side of their box.
fn centred(p: &[[f32; 3]]) -> Vec<f32> {
    let range = |i: usize| {
        let (lo, hi) = p.iter().fold((f32::MAX, f32::MIN), |(lo, hi), q| {
            (lo.min(q[i]), hi.max(q[i]))
        });
        hi - lo
    };
    let scale = range(0).max(range(1)).max(1e-5);
    p.iter()
        .flat_map(|q| (0..3).map(|i| (q[i] - p[0][i]) / scale))
        .collect()
}

/// Two finds of one hand: half of the points or more nearly coincide.
fn same_hand(a: &[Point], b: &[Point], w: f32, h: f32) -> bool {
    let far = |p: &Point, q: &Point| ((p.x - q.x) * w).hypot((p.y - q.y) * h);
    let size = |p: &[Point]| {
        [5, 17]
            .iter()
            .map(|&i| far(&p[0], &p[i]))
            .fold(0.0, f32::max)
    };
    let near = 0.2 * size(a).max(size(b));
    a.iter().zip(b).filter(|(p, q)| far(p, q) < near).count() >= 10
}

pub struct Bodies {
    people: Detector,
    points: Session,
}

impl Bodies {
    /// From pose_landmarker_lite.task.
    pub fn open(path: &Path) -> Result<Bodies> {
        let file = read(path)?;
        let layers = [(28, 2), (14, 2), (7, 6)];
        Ok(Bodies {
            people: Detector::new(
                unbundle(&file, "pose_detector.tflite")?,
                224,
                -1.0,
                &layers,
                4,
            )?,
            points: session(unbundle(&file, "pose_landmarks_detector.tflite")?)?,
        })
    }

    /// The 33 points of each body.
    pub fn find(&self, img: &Rgb) -> Result<Vec<Vec<Point>>> {
        let (iw, ih) = (img.width as f32, img.height as f32);
        let mut bodies = Vec::new();
        for f in self.people.find(img, 0.5)?.iter().take(MAX_BODIES) {
            // the first point is the middle of the hips, the second a point on the circle around the body
            let (c, e) = (f.points[0], f.points[1]);
            let long = ((e[0] - c[0]) * iw).hypot((e[1] - c[1]) * ih) * 2.0 * 1.25;
            let roi = Roi {
                cx: c[0],
                cy: c[1],
                w: long / iw,
                h: long / ih,
                angle: turn(UP, c, e, iw, ih),
            };
            let x = crop(img, &roi, 256, 0.0, Edge::Repeat)?;
            let out = run(&self.points, &[x], &["y0", "y1", "y3"])?;
            if out[1][0] < 0.5 {
                continue;
            }
            let mut points = Vec::with_capacity(33);
            for (i, p) in out[0].chunks_exact(5).take(33).enumerate() {
                let (x, y) = refine(p[0] / 256.0, p[1] / 256.0, &out[2], i);
                let mut p = Point {
                    x: x * 256.0,
                    y: y * 256.0,
                    z: p[2],
                    visibility: sigmoid(p[3]),
                };
                place(&mut p, &roi, 256.0);
                points.push(p);
            }
            bodies.push(points);
        }
        Ok(bodies)
    }
}

/// A body point moved to the centre of its spot in the 64 x 64 heat map, where the map is sure of it.
fn refine(x: f32, y: f32, heat: &[f32], i: usize) -> (f32, f32) {
    const N: i64 = 64;
    let (cx, cy) = ((x * N as f32) as i64, (y * N as f32) as i64);
    if !(0..N).contains(&cx) || !(0..N).contains(&cy) {
        return (x, y);
    }
    let (mut sum, mut best, mut sx, mut sy) = (0f32, 0f32, 0f32, 0f32);
    for r in (cy - 3).max(0)..(cy + 4).min(N) {
        for c in (cx - 3).max(0)..(cx + 4).min(N) {
            let v = sigmoid(heat[((r * N + c) * 39) as usize + i]);
            sum += v;
            best = best.max(v);
            sx += c as f32 * v;
            sy += r as f32 * v;
        }
    }
    if best >= 0.5 && sum > 0.0 {
        (sx / sum / N as f32, sy / sum / N as f32)
    } else {
        (x, y)
    }
}
