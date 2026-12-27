// SPDX-License-Identifier: AGPL-3.0-only
//! The models on this machine: opened when first asked, let go of when nobody asks for a while.
//!
//! Nothing here downloads. `brahma models add camera` puts the files into one folder.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::camera::lock;
use crate::depth::Depth;
use crate::find::Finder;
use crate::gestures::Shape;
use crate::gpu::Net;
use crate::objects::{Objects, Thing};
use crate::ocr::{Line, Reader};
use crate::people::{Bodies, Faces, Found, Hands, Point};
use crate::resize::Plane;
use crate::scene::{ms, Body, Face, Models};
use crate::{round, Result, Rgb};

/// A model nobody asked for this long gives its memory back.
const IDLE: Duration = Duration::from_secs(600);

/// Each model's key, its name, and the files it needs.
#[rustfmt::skip]
const FILES: [(&str, &str, &[&str]); 7] = [
    ("detector", "RF-DETR Medium", &["rf-detr-medium.onnx"]),
    ("grounding", "Grounding DINO tiny", &["grounding-dino-tiny/brahma.onnx",
        "grounding-dino-tiny/model.safetensors", "grounding-dino-tiny/tokenizer.json"]),
    ("depth", "Depth Anything V2 Small", &["depth-anything-v2-small.onnx"]),
    ("ocr", "PP-OCRv6 small", &["pp-ocr/find.onnx", "pp-ocr/turn.onnx", "pp-ocr/read.onnx", "pp-ocr/read.yml"]),
    ("hands", "MediaPipe Gesture Recognizer", &["mediapipe/gesture_recognizer.task"]),
    ("pose", "MediaPipe Pose Landmarker lite", &["mediapipe/pose_landmarker_lite.task"]),
    ("faces", "MediaPipe BlazeFace short range", &["mediapipe/blaze_face_short_range.tflite"]),
];

/// The models a look works without. They are added on their own (`brahma/senses/eyes_models.py`).
pub const EXTRA: [&str; 2] = ["grounding", "depth"];

/// Every model's key.
pub fn keys() -> Vec<&'static str> {
    FILES.iter().map(|f| f.0).collect()
}

#[derive(Clone, Default)]
struct Times {
    loaded: bool,
    load_ms: Option<f64>,
    last_ms: Option<f64>,
    calls: u64,
    used: Option<Instant>,
}

struct Slot<T> {
    key: &'static str,
    /// Held while the model runs: one picture at a time.
    model: Mutex<Option<T>>,
    times: Mutex<Times>,
}

impl<T> Slot<T> {
    fn new(key: &'static str) -> Slot<T> {
        Slot {
            key,
            model: Mutex::new(None),
            times: Mutex::default(),
        }
    }

    fn run<R>(
        &self,
        dir: &Path,
        open: impl FnOnce(&Path) -> Result<T>,
        f: impl FnOnce(&T) -> Result<R>,
    ) -> Result<R> {
        let mut held = lock(&self.model);
        let model = match &mut *held {
            Some(m) => m,
            none => {
                if let Some(p) = missing(dir, self.key) {
                    let add = if matches!(self.key, "grounding" | "depth") {
                        "vision-perception"
                    } else {
                        "camera"
                    };
                    return Err(format!(
                        "{} is not installed (brahma models add {add})",
                        p.display()
                    ));
                }
                let t = Instant::now();
                let m = none.insert(open(dir)?);
                let mut times = lock(&self.times);
                times.loaded = true;
                times.load_ms = Some(ms(t));
                m
            }
        };
        let t = Instant::now();
        let out = f(model);
        let mut times = lock(&self.times);
        times.last_ms = Some(ms(t));
        times.calls += 1;
        times.used = Some(Instant::now());
        out
    }

    fn rest(&self, idle: Duration) {
        // a model that is running now is not idle
        let Ok(mut held) = self.model.try_lock() else {
            return;
        };
        let mut times = lock(&self.times);
        if times.used.is_some_and(|u| u.elapsed() >= idle) {
            *held = None;
            times.loaded = false;
            times.used = None;
        }
    }

    fn times(&self) -> Times {
        lock(&self.times).clone()
    }

    /// Where the model runs; null if it is not loaded, or running at this moment.
    fn place(&self, net: impl Fn(&T) -> &Net) -> Value {
        let held = self.model.try_lock().ok();
        let model = held.as_ref().and_then(|m| m.as_ref());
        model.map_or(Value::Null, |m| net(m).status())
    }
}

/// The first file of a model that is not there.
fn missing(dir: &Path, key: &str) -> Option<PathBuf> {
    let (_, _, files) = FILES.iter().find(|f| f.0 == key)?;
    let there = |p: &PathBuf| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0);
    files.iter().map(|f| dir.join(f)).find(|p| !there(p))
}

/// The models in one folder.
pub struct Local {
    dir: PathBuf,
    objects: Slot<Objects>,
    finder: Slot<Finder>,
    depth: Slot<Depth>,
    reader: Slot<Reader>,
    hands: Slot<Hands>,
    bodies: Slot<Bodies>,
    faces: Slot<Faces>,
}

impl Local {
    pub fn new(dir: PathBuf) -> Local {
        Local {
            dir,
            objects: Slot::new("detector"),
            finder: Slot::new("grounding"),
            depth: Slot::new("depth"),
            reader: Slot::new("ocr"),
            hands: Slot::new("hands"),
            bodies: Slot::new("pose"),
            faces: Slot::new("faces"),
        }
    }
}

fn inside(b: [f32; 4]) -> [f64; 4] {
    b.map(|v| round(v.clamp(0.0, 1.0) as f64, 4))
}

/// What a body's 33 points say.
fn body(points: &[Point], mirrored: bool) -> Option<Body> {
    let seen = |i: usize| points[i].visibility > 0.5;
    let shown: Vec<&Point> = points.iter().filter(|p| p.visibility > 0.5).collect();
    if shown.is_empty() {
        return None;
    }
    let least = |f: fn(&Point) -> f32| shown.iter().map(|p| f(p)).fold(f32::INFINITY, f32::min);
    let most = |f: fn(&Point) -> f32| shown.iter().map(|p| f(p)).fold(f32::NEG_INFINITY, f32::max);
    let raised =
        [("left", 15, 11), ("right", 16, 12)]
            .into_iter()
            .filter(|&(_, wrist, shoulder)| {
                seen(wrist) && seen(shoulder) && points[wrist].y < points[shoulder].y - 0.03
            });
    let facing = (seen(11) && seen(12)).then(|| {
        if (points[11].x > points[12].x) != mirrored {
            "toward camera"
        } else {
            "away from camera"
        }
    });
    let at = |i: usize| [points[i].x, points[i].y].map(|v| round(v as f64, 4));
    Some(Body {
        bounds: inside([least(|p| p.x), least(|p| p.y), most(|p| p.x), most(|p| p.y)]),
        raised: raised.map(|r| r.0).collect(),
        facing,
        upper_only: !seen(25) && !seen(26),
        joints: (11..=16)
            .chain(23..=28)
            .filter(|&i| seen(i))
            .map(|i| (i, at(i)))
            .collect(),
    })
}

fn face(f: &Found) -> Face {
    Face {
        bounds: inside(f.bounds),
        confidence: round(f.score as f64, 3),
        eyes: f
            .points
            .iter()
            .take(2)
            .map(|p| p.map(|v| round(v as f64, 4)))
            .collect(),
    }
}

impl Models for Local {
    fn objects(&self, img: &Rgb, threshold: f32) -> Result<Vec<Thing>> {
        let open = |d: &Path| Objects::open(&d.join("rf-detr-medium.onnx"));
        self.objects
            .run(&self.dir, open, |m| m.find(img, threshold))
    }

    fn hands(&self, img: &Rgb, mirrored: bool) -> Result<Vec<Shape>> {
        let open = |d: &Path| Hands::open(&d.join("mediapipe/gesture_recognizer.task"));
        let hands = self.hands.run(&self.dir, open, |m| m.find(img))?;
        Ok(hands.iter().map(|h| Shape::read(h, mirrored)).collect())
    }

    fn bodies(&self, img: &Rgb, mirrored: bool) -> Result<Vec<Body>> {
        let open = |d: &Path| Bodies::open(&d.join("mediapipe/pose_landmarker_lite.task"));
        let bodies = self.bodies.run(&self.dir, open, |m| m.find(img))?;
        Ok(bodies.iter().filter_map(|b| body(b, mirrored)).collect())
    }

    fn faces(&self, img: &Rgb) -> Result<Vec<Face>> {
        let open = |d: &Path| Faces::open(&d.join("mediapipe/blaze_face_short_range.tflite"));
        let faces = self.faces.run(&self.dir, open, |m| m.find(img))?;
        Ok(faces.iter().map(face).collect())
    }

    fn text(&self, img: &Rgb) -> Result<Vec<Line>> {
        self.reader.run(
            &self.dir,
            |d| Reader::open(&d.join("pp-ocr")),
            |m| m.read(img),
        )
    }

    fn depth(&self, img: &Rgb) -> Result<Plane> {
        let open = |d: &Path| Depth::open(&d.join("depth-anything-v2-small.onnx"));
        self.depth.run(&self.dir, open, |m| m.estimate(img))
    }

    fn find(&self, img: &Rgb, phrases: &[&str], threshold: f32) -> Result<Vec<Thing>> {
        let open = |d: &Path| Finder::open(&d.join("grounding-dino-tiny"));
        self.finder
            .run(&self.dir, open, |m| m.find(img, phrases, threshold))
    }

    fn status(&self) -> Value {
        let times = [
            self.objects.times(),
            self.finder.times(),
            self.depth.times(),
            self.reader.times(),
            self.hands.times(),
            self.bodies.times(),
            self.faces.times(),
        ];
        let one = |((key, name, _), t): (&(&str, &str, &[&str]), Times)| {
            let v = json!({"model": name, "loaded": t.loaded, "load_ms": t.load_ms,
                "last_ms": t.last_ms, "calls": t.calls});
            (key.to_string(), v)
        };
        let mut all = Value::Object(FILES.iter().zip(times).map(one).collect());
        all["detector"]["runs"] = self.objects.place(|m| &m.0);
        all["grounding"]["runs"] = self.finder.place(|m| &m.net);
        all["depth"]["runs"] = self.depth.place(|m| &m.0);
        all
    }

    fn files(&self) -> Value {
        let mut out = Map::new();
        for (key, _, files) in FILES {
            let there = missing(&self.dir, key).is_none();
            let path = there.then(|| self.dir.join(files[0]).display().to_string());
            out.insert(key.into(), json!({"installed": there, "path": path}));
        }
        Value::Object(out)
    }

    fn rest(&self) {
        self.objects.rest(IDLE);
        self.finder.rest(IDLE);
        self.depth.rest(IDLE);
        self.reader.rest(IDLE);
        self.hands.rest(IDLE);
        self.bodies.rest(IDLE);
        self.faces.rest(IDLE);
    }
}
