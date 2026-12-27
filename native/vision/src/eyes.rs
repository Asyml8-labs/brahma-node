// SPDX-License-Identifier: AGPL-3.0-only
//! Eyes: what lets a chat see (docs/vision.md). One object with named operations:
//!
//! | op | args | answer |
//! |---|---|---|
//! | heartbeat | want | the gate's state; the chat page sends it every 5 s |
//! | pause, resume | | the gate's state (pause closes the camera now) |
//! | look | parts?, image_jpeg_b64?, include_image? | report, text, seen, summary, image_jpeg_b64, ms, source |
//! | find | query, image_jpeg_b64?, threshold? | query, matches, text, ms, source |
//! | read_text | image_jpeg_b64? | lines, text, ms, source |
//! | watch_start, watch_stop | config? | the gate's state |
//! | events | since, wait_s? | events, cursor (waits at most 15 s) |
//! | preview | | a small image_jpeg_b64, only while the camera is live |
//! | track | image_jpeg_b64? | one small frame and what is tracked in it, for the live view |
//! | status | brief? | camera, gate, watcher, models, files |
//! | warm | parts? | loads models |
//!
//! What this code holds to:
//!
//! * The camera opens only while vision is on in Settings, a chat page asked for it in the last
//!   ten seconds, and the user has not paused it. A thread closes it within a second after that.
//!   The command line is the one exception: it opens the camera for a command the user typed.
//! * Pictures stay in memory, and only the newest is held.
//! * Faces are found and counted, never recognised.
//! * A call from another node (`remote_caller`, set only by the node's own check) is refused while
//!   the camera is off, and each that succeeds is recorded for the chat page to show.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Map, Value};

use crate::camera::{lock, Camera};
use crate::gestures::Tracker;
use crate::scene::{analyze, line, ms, position, Models, Parts};
use crate::watch::{Config, Watcher};
use crate::{clock, jpeg, now, Result, Rgb};

/// What another node may ask for.
const REMOTE_OPS: [&str; 4] = ["look", "find", "read_text", "events"];
const REMOTE_LOG: usize = 20;
/// The camera stops this long after the chat page last asked for it.
const PAGE_GONE: f64 = 10.0;
const MOST_BYTES: usize = 8 << 20;
const MOST_PIXELS: usize = 40_000_000;
/// The longest side of a picture that is returned, by what it is for.
const LOOK_SIDE: usize = 1024;
const PREVIEW_SIDE: usize = 240;
const TRACK_SIDE: usize = 480;
/// The live view looks for objects at most this often, and for at most a fifth of the time.
const OBJECTS_EVERY: f64 = 1.0;
const OBJECTS_SHARE: f64 = 5.0;
/// A wave or a swipe stays named this long.
const MOTION_SHOWN: f64 = 1.5;
const MOST_QUERY: usize = 200;
const MOST_PHRASES: usize = 8;
const MOST_EVENTS: usize = 200;
/// How long to leave a camera alone that would not open.
const CAMERA_RETRY: f64 = 60.0;
const CHECK_EVERY: Duration = Duration::from_millis(500);

/// Why an operation was refused: a code for the page, and words.
struct Refused(&'static str, String);
type Answer = std::result::Result<Value, Refused>;

impl From<String> for Refused {
    fn from(e: String) -> Refused {
        Refused("internal", e)
    }
}

/// How a picture that was sent in is read.
#[derive(Clone, Copy)]
pub struct Pictures {
    /// Width and height, from the header alone.
    pub size: fn(&[u8]) -> Result<(usize, usize)>,
    pub decode: fn(&[u8]) -> Result<Rgb>,
}

/// What the eyes are made of.
pub struct Setup {
    pub models: Arc<dyn Models>,
    pub camera: Camera,
    pub pictures: Pictures,
    /// Whether vision is on in Settings.
    pub allowed: Box<dyn Fn() -> bool + Send + Sync>,
    /// False for a command the user typed: no chat page is needed.
    pub need_page: bool,
    /// Told every event.
    pub tell: Box<dyn Fn(&Value) + Send + Sync>,
}

/// Seconds that only go forward.
type Seconds = Box<dyn Fn() -> f64 + Send + Sync>;

#[derive(Default)]
struct Page {
    asked: Option<f64>,
    want: bool,
    paused: bool,
}

#[derive(Default)]
struct Events {
    list: VecDeque<(u64, Value)>,
    last: u64,
}

#[derive(Default)]
struct Watching {
    thread: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
}

#[derive(Default)]
struct Live {
    /// The objects last looked for, and when.
    objects: Vec<Value>,
    looked: f64,
    gestures: Tracker,
    motion: Option<(f64, Value)>,
}

#[derive(Default)]
struct Trouble {
    why: Option<String>,
    at: f64,
}

pub struct Eyes {
    setup: Setup,
    seconds: Seconds,
    page: Mutex<Page>,
    events: Mutex<Events>,
    came: Condvar,
    stopped: AtomicBool,
    watching: Mutex<Watching>,
    live: Mutex<Live>,
    trouble: Mutex<Trouble>,
    opening: AtomicBool,
    remote: Mutex<VecDeque<Value>>,
}

struct Picture {
    img: Arc<Rgb>,
    at: f64,
    source: &'static str,
}

fn picture64(img: &Rgb, side: usize, quality: u32) -> Value {
    STANDARD.encode(jpeg::encode(img, side, quality)).into()
}

fn on(args: &Value, key: &str, or: bool) -> bool {
    match args.get(key) {
        None | Some(Value::Null) => or,
        Some(Value::Bool(b)) => *b,
        Some(v) => v.as_f64() != Some(0.0) && v.as_str() != Some(""),
    }
}

impl Eyes {
    pub fn new(setup: Setup) -> Arc<Eyes> {
        let start = Instant::now();
        Eyes::with_clock(setup, Box::new(move || start.elapsed().as_secs_f64()))
    }

    pub(crate) fn with_clock(setup: Setup, seconds: Seconds) -> Arc<Eyes> {
        Arc::new(Eyes {
            setup,
            seconds,
            page: Mutex::default(),
            events: Mutex::default(),
            came: Condvar::new(),
            stopped: AtomicBool::new(false),
            watching: Mutex::default(),
            live: Mutex::default(),
            trouble: Mutex::default(),
            opening: AtomicBool::new(false),
            remote: Mutex::default(),
        })
    }

    /// Starts the thread that closes the camera when no chat page wants it.
    pub fn start(self: &Arc<Self>) -> Result<()> {
        let eyes: Weak<Eyes> = Arc::downgrade(self);
        let run = move || loop {
            std::thread::sleep(CHECK_EVERY);
            let Some(eyes) = eyes.upgrade() else { return };
            if eyes.stopped.load(Ordering::SeqCst) {
                return;
            }
            eyes.enforce();
            eyes.setup.models.rest();
        };
        let thread = std::thread::Builder::new()
            .name("brahma-eyes-gate".into())
            .spawn(run);
        thread.map(drop).map_err(|e| e.to_string())
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.came.notify_all();
        self.stop_watching();
        self.setup.camera.close();
    }

    pub fn camera(&self) -> &Camera {
        &self.setup.camera
    }

    fn page_here(&self, page: &Page) -> bool {
        page.asked
            .is_some_and(|t| (self.seconds)() - t <= PAGE_GONE)
    }

    /// Whether the camera may be on, or why not.
    fn may_look(&self) -> std::result::Result<(), Refused> {
        if self.stopped.load(Ordering::SeqCst) {
            return Err(Refused("camera_off", "The camera is off.".into()));
        }
        if !self.setup.need_page {
            return Ok(());
        }
        let on = (self.setup.allowed)();
        let page = lock(&self.page);
        let why = if !on {
            "vision is turned off in Settings"
        } else if page.paused {
            "paused"
        } else if !self.page_here(&page) {
            "no chat page is open"
        } else if !page.want {
            "off"
        } else {
            return Ok(());
        };
        let e = format!(
            "The camera is off ({why}). It runs only while a Brahma chat page is open and not paused."
        );
        Err(Refused("camera_off", e))
    }

    /// Closes the camera and stops watching when they may no longer run.
    pub(crate) fn enforce(&self) {
        if self.may_look().is_err() {
            self.stop_watching();
            if self.setup.camera.is_open() {
                self.setup.camera.close();
            }
        }
    }

    fn picture(&self, args: &Value) -> std::result::Result<Picture, Refused> {
        if let Some(sent) = args["image_jpeg_b64"].as_str().filter(|s| !s.is_empty()) {
            let img = Arc::new(self.sent(sent)?);
            return Ok(Picture {
                img,
                at: now(),
                source: "image",
            });
        }
        self.may_look()?;
        let f = self.setup.camera.read(0.0, Duration::from_secs(3))?;
        Ok(Picture {
            img: f.img,
            at: f.at,
            source: "camera",
        })
    }

    fn sent(&self, s: &str) -> std::result::Result<Rgb, Refused> {
        let s = s
            .strip_prefix("data:")
            .and_then(|s| s.split_once(','))
            .map_or(s, |(_, s)| s);
        if s.len() / 4 * 3 > MOST_BYTES + 4 {
            return Err(Refused(
                "too_large",
                format!("image is over {} MB", MOST_BYTES >> 20),
            ));
        }
        let bad = |e: &str| Refused("bad_request", e.into());
        let data = STANDARD
            .decode(s)
            .map_err(|_| bad("image_jpeg_b64 is not valid base64"))?;
        let odd = |_| bad("could not decode the image (JPEG or PNG expected)");
        let (w, h) = (self.setup.pictures.size)(&data).map_err(odd)?;
        if w.saturating_mul(h) > MOST_PIXELS {
            let most = MOST_PIXELS / 1_000_000;
            let e = format!("image is {w}x{h}; the limit is {most} megapixels");
            return Err(Refused("too_large", e));
        }
        (self.setup.pictures.decode)(&data).map_err(odd)
    }

    /// Runs one operation. A refusal is an answer too: {"error": code, "message": words}.
    pub fn handle(self: &Arc<Self>, op: &str, args: &Value) -> Value {
        let answer = match args.get("remote_caller").filter(|c| !c.is_null()) {
            Some(caller) => self.remote(op, args, caller),
            None => self.run(op, args),
        };
        answer.unwrap_or_else(|Refused(code, e)| json!({"error": code, "message": e}))
    }

    /// Another node: a few operations, never with its own picture, and never unseen.
    fn remote(self: &Arc<Self>, op: &str, args: &Value, caller: &Value) -> Answer {
        if !REMOTE_OPS.contains(&op) {
            return Err(Refused(
                "refused",
                format!("{op} is not offered to other nodes"),
            ));
        }
        if self.may_look().is_err() {
            return Err(Refused(
                "camera_off",
                "The camera is off on that machine.".into(),
            ));
        }
        let mut args = args.as_object().cloned().unwrap_or_default();
        args.remove("remote_caller");
        args.remove("image_jpeg_b64");
        let out = self.run(op, &Value::Object(args))?;
        let caller = caller
            .as_str()
            .map_or_else(|| caller.to_string(), String::from);
        let caller: String = caller.chars().take(64).collect();
        let mut log = lock(&self.remote);
        if log.len() == REMOTE_LOG {
            log.pop_front();
        }
        log.push_back(json!({"at": now(), "caller": caller, "op": op}));
        Ok(out)
    }

    fn run(self: &Arc<Self>, op: &str, args: &Value) -> Answer {
        match op {
            "heartbeat" => {
                {
                    let mut page = lock(&self.page);
                    page.asked = Some((self.seconds)());
                    page.want = on(args, "want", true);
                }
                self.enforce();
                if self.setup.need_page && self.may_look().is_ok() {
                    self.open_soon();
                }
                Ok(self.brief())
            }
            "pause" => {
                lock(&self.page).paused = true;
                self.enforce();
                Ok(self.brief())
            }
            "resume" => {
                lock(&self.page).paused = false;
                Ok(self.brief())
            }
            "look" => self.look(args),
            "find" => self.find(args),
            "read_text" => self.read_text(args),
            "preview" => self.preview(),
            "track" => self.track(args),
            "warm" => self.warm(args),
            "status" if on(args, "brief", false) => Ok(self.brief()),
            "status" => Ok(self.status()),
            "watch_start" => self.watch(args),
            "watch_stop" => {
                self.stop_watching();
                Ok(self.brief())
            }
            "events" => Ok(self.events_since(args)),
            _ => Err(Refused("unknown_op", format!("eyes has no op {op:?}"))),
        }
    }

    /// Opens the camera behind the page's back, so its light and preview come on. When that fails
    /// the page is told why, and uses the browser's camera.
    fn open_soon(self: &Arc<Self>) {
        let failed = lock(&self.trouble).at;
        if self.setup.camera.is_open()
            || now() - failed < CAMERA_RETRY
            || self.opening.swap(true, Ordering::SeqCst)
        {
            return;
        }
        let eyes = self.clone();
        let run = move || {
            if eyes.may_look().is_ok() {
                let opened = eyes.setup.camera.open();
                // turned off while it was opening: that is no fault of the camera
                if eyes.may_look().is_ok() {
                    let mut t = lock(&eyes.trouble);
                    t.at = if opened.is_err() { now() } else { 0.0 };
                    t.why = opened.err();
                } else {
                    eyes.setup.camera.close();
                }
            }
            eyes.opening.store(false, Ordering::SeqCst);
        };
        if std::thread::Builder::new()
            .name("brahma-eyes-open".into())
            .spawn(run)
            .is_err()
        {
            self.opening.store(false, Ordering::SeqCst);
        }
    }

    fn look(&self, args: &Value) -> Answer {
        let start = Instant::now();
        let parts = Parts::named(args.get("parts"));
        let p = self.picture(args)?;
        let capture = ms(start);
        let t = Instant::now();
        let mirrored = on(args, "mirrored", false);
        let report = analyze(&p.img, self.setup.models.as_ref(), parts, mirrored, p.at);
        let analysis = ms(t);
        let t = Instant::now();
        let mut out = json!({
            "report": report.json(), "text": report.text(), "seen": report.seen(),
            "summary": report.summary(), "source": p.source, "parts": parts.names(),
        });
        if on(args, "include_image", true) {
            out["image_jpeg_b64"] = picture64(&p.img, LOOK_SIDE, 80);
        }
        out["ms"] = json!({"capture": capture, "analysis": analysis, "encode": ms(t),
            "total": ms(start), "models": report.times});
        Ok(out)
    }

    /// What `find` and `read_text` add to an answer.
    fn finish(
        &self,
        args: &Value,
        p: &Picture,
        start: Instant,
        capture: f64,
        mut out: Value,
    ) -> Value {
        let total = ms(start);
        out["source"] = p.source.into();
        out["captured_at"] = clock(p.at, "%H:%M:%S").into();
        out["ms"] =
            json!({"capture": capture, "model": crate::round(total - capture, 1), "total": total});
        if on(args, "include_image", false) {
            out["image_jpeg_b64"] = picture64(&p.img, LOOK_SIDE, 80);
        }
        out
    }

    fn find(&self, args: &Value) -> Answer {
        let asked: Vec<String> = match &args["query"] {
            Value::Array(list) => list
                .iter()
                .map(|v| v.as_str().map_or_else(|| v.to_string(), String::from))
                .collect(),
            v => v
                .as_str()
                .unwrap_or("")
                .split(',')
                .map(String::from)
                .collect(),
        };
        let asked = asked.iter().map(|p| p.trim()).filter(|p| !p.is_empty());
        let phrases: Vec<String> = asked
            .map(|p| p.chars().take(MOST_QUERY).collect())
            .take(MOST_PHRASES)
            .collect();
        if phrases.is_empty() {
            let e = "find needs a query, for example 'red mug, USB cable'";
            return Err(Refused("bad_request", e.into()));
        }
        let least = args["threshold"].as_f64().unwrap_or(0.3).clamp(0.1, 0.9);
        let start = Instant::now();
        let p = self.picture(args)?;
        let capture = ms(start);
        let words: Vec<&str> = phrases.iter().map(String::as_str).collect();
        let found = self.setup.models.find(&p.img, &words, least as f32)?;
        let list = phrases.join(", ");
        let text = if found.is_empty() {
            format!("Grounding DINO did not find {list} above confidence {least}.")
        } else {
            let one = |t: &crate::objects::Thing| {
                format!("{} ({:.2}) {}", t.label, t.confidence, position(&t.bounds))
            };
            let all: Vec<String> = found.iter().take(20).map(one).collect();
            format!(
                "Grounding DINO looked for {list} (threshold {least}): {}.",
                all.join("; ")
            )
        };
        let matches: Value = (1..)
            .zip(&found)
            .map(|(i, t)| {
                json!({"id": format!("f{i}"), "label": t.label, "confidence": t.confidence,
                "box": t.bounds, "position": position(&t.bounds)})
            })
            .collect();
        let out = json!({"query": phrases, "matches": matches, "text": text});
        Ok(self.finish(args, &p, start, capture, out))
    }

    fn read_text(&self, args: &Value) -> Answer {
        let start = Instant::now();
        let p = self.picture(args)?;
        let capture = ms(start);
        let lines = self.setup.models.text(&p.img)?;
        let text = if lines.is_empty() {
            "No text read.".into()
        } else {
            let one = |t: &crate::ocr::Line| format!("\n\"{}\" ({:.2})", t.text, t.confidence);
            let all: String = lines.iter().map(one).collect();
            format!("Text read by PP-OCR (may contain errors), in reading order:{all}")
        };
        let placed = |t: &crate::ocr::Line| {
            let mut v = line(t);
            v["position"] = position(&t.bounds).into();
            v
        };
        let out = json!({"lines": lines.iter().map(placed).collect::<Value>(), "text": text});
        Ok(self.finish(args, &p, start, capture, out))
    }

    fn preview(&self) -> Answer {
        if self.may_look().is_err() || !self.setup.camera.is_open() {
            return Err(Refused("camera_off", "The camera is off.".into()));
        }
        let f = self.setup.camera.read(0.0, Duration::from_secs(1))?;
        Ok(json!({"image_jpeg_b64": picture64(&f.img, PREVIEW_SIDE, 60), "captured_at": f.at}))
    }

    /// One small frame and what the models see in it now. The chat page draws it beside the camera
    /// button. Only what a wave or a swipe is read from is kept.
    fn track(&self, args: &Value) -> Answer {
        let mut live = lock(&self.live);
        let start = Instant::now();
        let p = self.picture(args)?;
        let models = self.setup.models.as_ref();
        let mut errors = Map::new();
        // one missing model must not blank the view
        fn keep<T: Default>(errors: &mut Map<String, Value>, key: &str, r: Result<T>) -> T {
            r.unwrap_or_else(|e| {
                errors.insert(key.into(), e.into());
                T::default()
            })
        }
        let faces = keep(&mut errors, "faces", models.faces(&p.img));
        let hands = keep(&mut errors, "hands", models.hands(&p.img, false));
        let bodies = keep(&mut errors, "pose", models.bodies(&p.img, false));
        let took = models.status()["detector"]["last_ms"]
            .as_f64()
            .unwrap_or(0.0)
            / 1e3;
        let since = p.at - live.looked;
        if !(0.0..OBJECTS_EVERY.max(took * OBJECTS_SHARE)).contains(&since) {
            let things = keep(&mut errors, "detector", models.objects(&p.img, 0.45));
            let things = things.iter().filter(|t| t.label != "person");
            live.objects = things
                .map(|t| json!({"label": t.label, "confidence": t.confidence, "box": t.bounds}))
                .collect();
            live.looked = p.at;
        }
        for made in live.gestures.update(&hands, p.at) {
            if made.motion {
                live.motion = Some((p.at, json!({"hand": made.hand, "gesture": made.gesture})));
            }
        }
        if live
            .motion
            .as_ref()
            .is_some_and(|m| p.at - m.0 > MOTION_SHOWN)
        {
            live.motion = None;
        }
        let hand = |h: &crate::gestures::Shape| {
            json!({"hand": h.hand, "gesture": h.gesture, "fingers_up": h.fingers.len(),
                "box": h.bounds, "landmarks": h.joints})
        };
        let body = |b: &crate::scene::Body| {
            let joints: Map<String, Value> = b
                .joints
                .iter()
                .map(|(i, at)| (i.to_string(), json!(at)))
                .collect();
            json!({"box": b.bounds, "landmarks": joints})
        };
        let mut out = json!({
            "captured_at": p.at, "source": p.source, "width": p.img.width, "height": p.img.height,
            "faces": faces.iter().map(|f| json!({"box": f.bounds, "eyes": f.eyes})).collect::<Value>(),
            "hands": hands.iter().map(hand).collect::<Value>(),
            "people": bodies.iter().map(body).collect::<Value>(),
            "objects": live.objects,
            "motion": live.motion.as_ref().map(|m| &m.1),
        });
        if !errors.is_empty() {
            out["model_errors"] = Value::Object(errors);
        }
        // a page that sent its own picture already has it
        if p.source == "camera" {
            out["image_jpeg_b64"] = picture64(&p.img, TRACK_SIDE, 70);
        }
        out["ms"] = ms(start).into();
        Ok(out)
    }

    fn warm(&self, args: &Value) -> Answer {
        let named: Vec<&str> = args["parts"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let parts = if named.is_empty() {
            vec!["detector", "hands", "pose", "faces"]
        } else {
            named
        };
        let gray = Rgb {
            width: 640,
            height: 480,
            rgb: vec![128; 640 * 480 * 3],
        };
        let m = self.setup.models.as_ref();
        let mut out = Map::new();
        for key in parts {
            let t = Instant::now();
            let done = match key {
                "detector" => m.objects(&gray, 0.45).map(drop),
                "grounding" => m.find(&gray, &["cup"], 0.3).map(drop),
                "depth" => m.depth(&gray).map(drop),
                "ocr" => m.text(&gray).map(drop),
                "hands" => m.hands(&gray, false).map(drop),
                "pose" => m.bodies(&gray, false).map(drop),
                "faces" => m.faces(&gray).map(drop),
                _ => continue,
            };
            let load = &m.status()[key]["load_ms"];
            out.insert(
                key.into(),
                match done {
                    Ok(()) => json!({"ok": true, "ms": ms(t), "load_ms": load}),
                    Err(e) => json!({"ok": false, "error": e}),
                },
            );
        }
        Ok(json!({"warmed": out}))
    }

    fn brief(&self) -> Value {
        let on = (self.setup.allowed)();
        let page = lock(&self.page);
        let gate = json!({
            "page_alive": self.page_here(&page), "want": page.want, "paused": page.paused,
            "capability_on": on, "timeout_s": PAGE_GONE,
            "seconds_since_heartbeat": page.asked.map(|t| crate::round((self.seconds)() - t, 1)),
        });
        drop(page);
        let watching = lock(&self.watching)
            .thread
            .as_ref()
            .is_some_and(|t| !t.is_finished());
        let remote = lock(&self.remote);
        json!({
            "plugin": "eyes", "gate": gate, "camera_live": self.setup.camera.is_open(),
            "camera_error": lock(&self.trouble).why, "watching": watching,
            "require_page": self.setup.need_page, "remote_last": remote.back(),
            "remote_count": remote.len(),
        })
    }

    fn status(&self) -> Value {
        let mut out = self.brief();
        out["remote_uses"] = lock(&self.remote).iter().cloned().collect();
        out["camera"] = self.setup.camera.status();
        out["models"] = self.setup.models.status();
        out["files"] = self.setup.models.files();
        out["event_cursor"] = lock(&self.events).last.into();
        out
    }

    fn watch(self: &Arc<Self>, args: &Value) -> Answer {
        if self.may_look().is_err() {
            let e = "The camera is off; open a chat page (and un-pause) to watch.";
            return Err(Refused("camera_off", e.into()));
        }
        {
            let mut w = lock(&self.watching);
            if !w.thread.as_ref().is_some_and(|t| !t.is_finished()) {
                let cfg = Config::from_json(&args["config"]);
                let stop = Arc::new(AtomicBool::new(false));
                let (eyes, s) = (self.clone(), stop.clone());
                let thread = std::thread::Builder::new()
                    .name("brahma-eyes-watch".into())
                    .spawn(move || eyes.keep_watching(cfg, &s))
                    .map_err(|e| e.to_string())?;
                *w = Watching {
                    thread: Some(thread),
                    stop,
                };
            }
        }
        Ok(self.brief())
    }

    /// Asks the watcher to stop. It does so after the picture it is on.
    fn stop_watching(&self) {
        let mut w = lock(&self.watching);
        w.stop.store(true, Ordering::SeqCst);
        w.thread = None;
    }

    fn keep_watching(&self, cfg: Config, stop: &AtomicBool) {
        self.publish(json!({"type": "status", "state": "watching"}));
        let every = Duration::from_secs_f64(1.0 / cfg.fps.clamp(0.5, 10.0));
        let mut watcher = Watcher::new(cfg, now());
        let mut last = 0.0;
        while !stop.load(Ordering::SeqCst) && self.may_look().is_ok() {
            let seen = self
                .setup
                .camera
                .read(last, Duration::from_secs(3))
                .and_then(|f| {
                    if f.at > last {
                        last = f.at;
                        watcher.observe(&f.img, self.setup.models.as_ref(), f.at)?;
                    }
                    Ok(watcher.flush(f.at))
                });
            match seen {
                Ok(Some(event)) => self.publish(event),
                Ok(None) => {}
                Err(_) if stop.load(Ordering::SeqCst) || self.may_look().is_err() => break,
                Err(e) => {
                    self.publish(json!({"type": "status", "state": "error", "message": e}));
                    break;
                }
            }
            std::thread::sleep(every);
        }
        self.publish(json!({"type": "status", "state": "stopped"}));
    }

    fn publish(&self, mut event: Value) {
        {
            let mut events = lock(&self.events);
            events.last += 1;
            let id = events.last;
            event["id"] = id.into();
            event["plugin"] = "eyes".into();
            if events.list.len() == MOST_EVENTS {
                events.list.pop_front();
            }
            events.list.push_back((id, event.clone()));
        }
        self.came.notify_all();
        (self.setup.tell)(&event);
    }

    fn events_since(&self, args: &Value) -> Value {
        let since = args["since"].as_u64().unwrap_or(0);
        let wait = args["wait_s"].as_f64().unwrap_or(0.0).clamp(0.0, 15.0);
        let end = Instant::now() + Duration::from_secs_f64(wait);
        let mut events = lock(&self.events);
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let new = events
                .list
                .iter()
                .filter(|e| e.0 > since)
                .map(|e| e.1.clone());
            let new: Vec<Value> = new.collect();
            if !new.is_empty() || left.is_zero() || self.stopped.load(Ordering::SeqCst) {
                return json!({"events": new, "cursor": events.last});
            }
            let woken = self.came.wait_timeout(events, left);
            events = woken.unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}
