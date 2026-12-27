// SPDX-License-Identifier: AGPL-3.0-only
//! Watching: says what changed, and only once it is steady. A thing must be seen for about a
//! second to have appeared and be missing for two and a half to be gone, and changes close
//! together are told as one. The time is passed in, so this is tested without a camera.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::gestures::Tracker;
use crate::objects::{overlap, Thing};
use crate::ocr::Line;
use crate::scene::{position, quality, Models};
use crate::{clock, Result, Rgb};

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub fps: f64,
    pub objects: bool,
    pub people: bool,
    pub gestures: bool,
    /// Reading text every few seconds; off unless asked for, since screens and posters are noisy.
    pub text: bool,
    pub min_confidence: f64,
    /// Things never to tell of.
    pub ignore: Vec<String>,
    /// Over 0: also say "still watching" this often, in seconds.
    pub heartbeat_s: f64,
}

impl Config {
    /// The usual settings with those `v` names changed; one of the wrong kind is passed over.
    pub fn from_json(v: &Value) -> Config {
        let number = |k: &str, or: f64| v[k].as_f64().unwrap_or(or);
        let on = |k: &str, or: bool| v[k].as_bool().unwrap_or(or);
        let ignore = v["ignore"].as_array().into_iter().flatten();
        Config {
            fps: number("fps", 4.0),
            objects: on("objects", true),
            people: on("people", true),
            gestures: on("gestures", true),
            text: on("text", false),
            min_confidence: number("min_confidence", 0.55),
            ignore: ignore
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect(),
            heartbeat_s: number("heartbeat_s", 0.0),
        }
    }
}

const APPEAR: f64 = 1.0;
const GONE: f64 = 2.5;
/// How far a thing's middle goes before it has moved.
const MOVED: f64 = 0.18;
/// How long to wait after a change for more, and how long at most.
const SETTLE: f64 = 1.2;
const SETTLE_MOST: f64 = 4.0;
const READ_EVERY: f64 = 3.0;

struct Track {
    label: String,
    bounds: [f64; 4],
    first: f64,
    last: f64,
    hits: usize,
    /// Where it was when last told of.
    told: Option<[f64; 4]>,
    /// Since when it has been somewhere else. The model's box around a thing half in view can
    /// jump back and forth.
    away: Option<f64>,
}

#[derive(Clone)]
struct Change {
    kind: &'static str,
    text: String,
    label: String,
    detail: Value,
}

pub struct Watcher {
    cfg: Config,
    tracks: Vec<Track>,
    gestures: Tracker,
    people: usize,
    people_next: Option<(usize, f64)>,
    dark: bool,
    read: BTreeMap<String, f64>,
    read_once: Vec<String>,
    last_read: f64,
    pending: Vec<Change>,
    pending_since: Option<f64>,
    last_change: f64,
    last_told: f64,
    started: bool,
}

fn middle(b: &[f64; 4]) -> [f64; 2] {
    [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
}

fn shift(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let (a, b) = (middle(a), middle(b));
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs()
}

fn plural(label: &str) -> String {
    let es = ["s", "sh", "ch"].iter().any(|e| label.ends_with(e));
    format!("{label}{}", if es { "es" } else { "s" })
}

impl Watcher {
    pub fn new(cfg: Config, now: f64) -> Watcher {
        Watcher {
            cfg,
            tracks: Vec::new(),
            gestures: Tracker::default(),
            people: 0,
            people_next: None,
            dark: false,
            read: BTreeMap::new(),
            read_once: Vec::new(),
            last_read: 0.0,
            pending: Vec::new(),
            pending_since: None,
            last_change: 0.0,
            last_told: now,
            started: false,
        }
    }

    pub fn observe(&mut self, img: &Rgb, models: &dyn Models, t: f64) -> Result<()> {
        let dark = quality(img).brightness < 0.12;
        if dark != self.dark {
            self.dark = dark;
            let text = if dark {
                "The view went dark (camera covered or lights off)."
            } else {
                "The view is visible again."
            };
            self.add(t, "lighting", text.into(), "", Value::Null);
        }
        if dark {
            return Ok(());
        }
        if self.cfg.objects || self.cfg.people {
            let mut things = models.objects(img, self.cfg.min_confidence as f32)?;
            things.retain(|d| !self.cfg.ignore.contains(&d.label));
            // bodies only: the face model also fires on pets and pictures
            let (people, things) = things.into_iter().partition(|d| d.label == "person");
            if self.cfg.objects {
                self.things(things, t);
            }
            if self.cfg.people {
                self.count(&people, t);
            }
        }
        if self.cfg.gestures {
            for g in self.gestures.update(&models.hands(img, false)?, t) {
                if !g.motion && matches!(g.gesture, "open_palm" | "fist") {
                    continue;
                }
                let hand = if g.hand == "left" { "Left" } else { "Right" };
                let text = format!("{hand} hand: {}.", g.gesture.replace('_', " "));
                self.add(
                    t,
                    "gesture",
                    text,
                    "",
                    json!({"gesture": g.gesture, "hand": g.hand}),
                );
            }
        }
        if self.cfg.text && t - self.last_read > READ_EVERY {
            self.last_read = t;
            self.lines(&models.text(img)?, t);
        }
        Ok(())
    }

    fn things(&mut self, mut seen: Vec<Thing>, t: f64) {
        for track in &mut self.tracks {
            let mut best = (0.0, None);
            for (i, d) in seen
                .iter()
                .enumerate()
                .filter(|(_, d)| d.label == track.label)
            {
                let mut score = overlap(&track.bounds, &d.bounds);
                if score < 0.1 && shift(&track.bounds, &d.bounds) < 0.25 {
                    score = 0.1; // a moving thing may hardly overlap where it was
                }
                if score > best.0 {
                    best = (score, Some(i));
                }
            }
            if let Some(i) = best.1 {
                track.bounds = seen.remove(i).bounds;
                track.last = t;
                track.hits += 1;
            }
        }
        self.tracks.extend(seen.into_iter().map(|d| Track {
            label: d.label,
            bounds: d.bounds,
            first: t,
            last: t,
            hits: 1,
            told: None,
            away: None,
        }));
        let mut told = Vec::new();
        self.tracks.retain_mut(|k| {
            let label = &k.label;
            if t - k.last >= GONE {
                if k.told.is_some() {
                    told.push((
                        "gone",
                        format!("The {label} is no longer visible."),
                        label.clone(),
                    ));
                }
                return false;
            }
            if k.last != t {
                return true;
            }
            let now = position(&k.bounds);
            match k.told {
                None if t - k.first >= APPEAR && k.hits >= 3 => {
                    let an = if label.starts_with(['a', 'e', 'i', 'o', 'u']) {
                        "An"
                    } else {
                        "A"
                    };
                    told.push((
                        "appeared",
                        format!("{an} {label} appeared ({now})."),
                        label.clone(),
                    ));
                    k.told = Some(k.bounds);
                }
                Some(was) if shift(&was, &k.bounds) <= MOVED => k.away = None,
                Some(was) if t - *k.away.get_or_insert(t) >= APPEAR => {
                    k.away = None;
                    let text = format!("The {label} moved ({} → {now}).", position(&was));
                    told.push(("moved", text, label.clone()));
                    k.told = Some(k.bounds);
                }
                _ => {}
            }
            true
        });
        for (kind, text, label) in told {
            self.add(t, kind, text, &label, json!({"label": label}));
        }
    }

    fn count(&mut self, seen: &[Thing], t: f64) {
        let n = seen.len();
        if n == self.people {
            self.people_next = None;
            return;
        }
        let since = match self.people_next {
            Some((m, since)) if m == n => since,
            _ => {
                self.people_next = Some((n, t));
                return;
            }
        };
        if t - since < if n > self.people { APPEAR } else { GONE } {
            return;
        }
        let before = std::mem::replace(&mut self.people, n);
        self.people_next = None;
        let text = match (before, n) {
            (_, 0) => "Nobody is in view any more.".into(),
            (0, 1) => format!("A person came into view ({}).", position(&seen[0].bounds)),
            (0, n) => format!("{n} people came into view."),
            (b, n) if n > b => format!("Another person came into view; {n} people visible."),
            (_, 1) => "Someone left; 1 person visible.".into(),
            (_, n) => format!("Someone left; {n} people visible."),
        };
        self.add(t, "people", text, "", json!({"people": n}));
    }

    /// A line is told when it was read twice running, and not again for two minutes.
    fn lines(&mut self, seen: &[Line], t: f64) {
        let good = |l: &&Line| l.text.trim().chars().count() >= 3 && l.confidence > 0.8;
        let mut lines: Vec<&str> = seen.iter().filter(good).map(|l| l.text.trim()).collect();
        lines.sort_unstable();
        lines.dedup();
        let before = std::mem::take(&mut self.read_once);
        for line in lines {
            match self.read.get_mut(line) {
                Some(last) if t - *last < 120.0 => *last = t,
                _ if before.iter().any(|b| b == line) => {
                    self.read.insert(line.into(), t);
                    self.add(
                        t,
                        "text",
                        format!("Text visible: \"{line}\"."),
                        "",
                        json!({"text": line}),
                    );
                }
                _ => self.read_once.push(line.into()),
            }
        }
        self.read.retain(|_, last| t - *last < 120.0);
    }

    fn add(&mut self, t: f64, kind: &'static str, text: String, label: &str, detail: Value) {
        self.pending.push(Change {
            kind,
            text,
            label: label.into(),
            detail,
        });
        self.pending_since.get_or_insert(t);
        self.last_change = t;
    }

    fn in_view(&self) -> String {
        let mut counts = BTreeMap::<&str, usize>::new();
        for k in self.tracks.iter().filter(|k| k.told.is_some()) {
            *counts.entry(&k.label).or_default() += 1;
        }
        let mut parts = match self.people {
            0 => vec![],
            1 => vec!["1 person".to_string()],
            n => vec![format!("{n} people")],
        };
        let one = |(l, n): (&&str, &usize)| {
            if *n > 1 {
                format!("{n} {}", plural(l))
            } else {
                l.to_string()
            }
        };
        parts.extend(counts.iter().map(one));
        if parts.is_empty() {
            return "nothing notable".into();
        }
        parts.join(", ")
    }

    /// What there is to tell now, if anything.
    pub fn flush(&mut self, t: f64) -> Option<Value> {
        if !self.started {
            // the first report waits for things to settle and says what is there
            if t - *self.pending_since.get_or_insert(t) < APPEAR + SETTLE {
                return None;
            }
            self.started = true;
            self.pending.clear();
            self.pending_since = None;
            let text = format!("Started watching. In view: {}.", self.in_view());
            return Some(self.event(t, "start", text, &[]));
        }
        let since = self.pending_since.unwrap_or(t);
        let settled = t - self.last_change >= SETTLE || t - since >= SETTLE_MOST;
        if !self.pending.is_empty() && settled {
            let changes = std::mem::take(&mut self.pending);
            self.pending_since = None;
            let text = format!("{} Now in view: {}.", merged(&changes), self.in_view());
            let one = changes.iter().all(|c| c.kind == changes[0].kind);
            return Some(self.event(
                t,
                if one { changes[0].kind } else { "scene" },
                text,
                &changes,
            ));
        }
        if self.cfg.heartbeat_s > 0.0 && t - self.last_told >= self.cfg.heartbeat_s {
            let text = format!("Still watching. In view: {}.", self.in_view());
            return Some(self.event(t, "heartbeat", text, &[]));
        }
        None
    }

    fn event(&mut self, t: f64, kind: &str, text: String, changes: &[Change]) -> Value {
        self.last_told = t;
        let change = |c: &Change| {
            let mut v = json!({"kind": c.kind, "text": c.text});
            if let Some(d) = c.detail.as_object() {
                v.as_object_mut().expect("an object").extend(d.clone());
            }
            v
        };
        json!({
            "type": "event", "kind": kind, "ts": clock(t, "%Y-%m-%dT%H:%M:%S"), "text": text,
            "changes": changes.iter().map(change).collect::<Value>(),
        })
    }
}

/// "A cat appeared. A cat appeared." as "2 cats appeared."
fn merged(changes: &[Change]) -> String {
    let mut out = Vec::new();
    for (i, c) in changes.iter().enumerate() {
        let same = |o: &&Change| o.kind == c.kind && o.label == c.label;
        let n = changes.iter().filter(same).count();
        if n == 1 || !matches!(c.kind, "appeared" | "gone") {
            out.push(c.text.clone());
        } else if !changes[..i].iter().any(|o| same(&o)) {
            let label = plural(&c.label);
            out.push(if c.kind == "appeared" {
                format!("{n} {label} appeared.")
            } else {
                format!("The {n} {label} are no longer visible.")
            });
        }
    }
    out.join(" ")
}
