// SPDX-License-Identifier: AGPL-3.0-only
//! The eyes with stand-ins for the models, the camera and the clock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use crate::camera::{lock, Camera, Shot, Source};
use crate::eyes::{Eyes, Pictures, Setup};
use crate::gestures::{Shape, Tracker};
use crate::objects::Thing;
use crate::ocr::Line;
use crate::resize::Plane;
use crate::scene::{analyze, Body, Face, Models, Parts};
use crate::watch::{Config, Watcher};
use crate::{jpeg, Result, Rgb};

/// What the stand-in models see.
#[derive(Default)]
struct Scene {
    things: Vec<Thing>,
    hands: Vec<Shape>,
    faces: Vec<Face>,
    bodies: Vec<Body>,
    lines: Vec<Line>,
    broken: Vec<&'static str>,
}

#[derive(Default)]
struct Stub {
    scene: Mutex<Scene>,
    looks: AtomicUsize,
}

impl Stub {
    fn new(scene: Scene) -> Arc<Stub> {
        Arc::new(Stub {
            scene: Mutex::new(scene),
            looks: AtomicUsize::new(0),
        })
    }

    fn give<T: Clone>(&self, key: &str, f: impl Fn(&Scene) -> &Vec<T>) -> Result<Vec<T>> {
        let s = lock(&self.scene);
        if s.broken.contains(&key) {
            return Err(format!("{key} broke"));
        }
        Ok(f(&s).clone())
    }
}

impl Models for Stub {
    fn objects(&self, _: &Rgb, _: f32) -> Result<Vec<Thing>> {
        self.looks.fetch_add(1, Ordering::SeqCst);
        self.give("objects", |s| &s.things)
    }
    fn hands(&self, _: &Rgb, _: bool) -> Result<Vec<Shape>> {
        self.give("hands", |s| &s.hands)
    }
    fn bodies(&self, _: &Rgb, _: bool) -> Result<Vec<Body>> {
        self.give("pose", |s| &s.bodies)
    }
    fn faces(&self, _: &Rgb) -> Result<Vec<Face>> {
        self.give("faces", |s| &s.faces)
    }
    fn text(&self, _: &Rgb) -> Result<Vec<Line>> {
        self.give("text", |s| &s.lines)
    }
    fn depth(&self, _: &Rgb) -> Result<Plane> {
        Err("no depth".into())
    }
    fn find(&self, _: &Rgb, _: &[&str], _: f32) -> Result<Vec<Thing>> {
        self.give("find", |s| &s.things)
    }
    fn status(&self) -> Value {
        json!({})
    }
    fn files(&self) -> Value {
        json!({})
    }
}

fn thing(label: &str, bounds: [f64; 4]) -> Thing {
    Thing {
        label: label.into(),
        confidence: 0.9,
        bounds,
        also: Vec::new(),
    }
}

fn cup() -> Thing {
    thing("cup", [0.4, 0.4, 0.5, 0.6])
}

fn hand(x: f64, gesture: &'static str, fingers: usize) -> Shape {
    let all = ["thumb", "index", "middle", "ring", "pinky"];
    Shape {
        hand: "right",
        gesture: Some(gesture),
        confidence: Some(0.9),
        fingers: all[..fingers].to_vec(),
        bounds: [x - 0.07, 0.38, x + 0.07, 0.62],
        joints: vec![[x, 0.45]; 21],
    }
}

fn face() -> Face {
    let eyes = vec![[0.45, 0.2], [0.55, 0.2]];
    Face {
        bounds: [0.4, 0.1, 0.6, 0.3],
        confidence: 0.9,
        eyes,
    }
}

/// A picture with something in it, or a black one.
fn picture(light: bool) -> Rgb {
    let (width, height) = (320, 180);
    let one = |i: usize| {
        if light && (i / 3 / 7 + i / 3 / width / 5) % 2 == 0 {
            220
        } else {
            0
        }
    };
    Rgb {
        width,
        height,
        rgb: (0..width * height * 3).map(one).collect(),
    }
}

fn no_jpeg(_: &[u8]) -> Result<Rgb> {
    Err("not a JPEG".into())
}

struct Fake;

impl Source for Fake {
    fn next(&mut self) -> Result<Option<Shot>> {
        std::thread::sleep(Duration::from_millis(5));
        Ok(Some(Shot::Rgb(picture(true))))
    }
}

struct Stand {
    eyes: Arc<Eyes>,
    opened: Arc<AtomicUsize>,
    /// Milliseconds.
    clock: Arc<AtomicUsize>,
}

impl Stand {
    fn new(models: Arc<Stub>, need_page: bool) -> Stand {
        let (opened, clock) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (o, c) = (opened.clone(), clock.clone());
        let camera = Camera::new(
            0,
            Box::new(move |_, _, _| {
                o.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(Fake))
            }),
            no_jpeg,
        );
        let pictures = Pictures {
            size: |b| match b {
                b"big" => Ok((9000, 9000)),
                b"picture" => Ok((320, 180)),
                _ => Err("not a picture".into()),
            },
            decode: |_| Ok(picture(true)),
        };
        let setup = Setup {
            models,
            camera,
            pictures,
            allowed: Box::new(|| true),
            need_page,
            tell: Box::new(|_| ()),
        };
        let seconds = Box::new(move || c.load(Ordering::SeqCst) as f64 / 1e3);
        Stand {
            eyes: Eyes::with_clock(setup, seconds),
            opened,
            clock,
        }
    }

    fn ask(&self, op: &str, args: Value) -> Value {
        self.eyes.handle(op, &args)
    }

    fn wait(&self, seconds: usize) {
        self.clock.fetch_add(seconds * 1000, Ordering::SeqCst);
        self.eyes.enforce();
    }

    fn live(&self) -> bool {
        self.ask("status", json!({"brief": true}))["camera_live"] == true
    }
}

#[test]
fn a_report_names_what_a_hand_holds_and_which_model_failed() {
    let models = Stub::new(Scene {
        things: vec![cup(), thing("person", [0.1, 0.0, 0.9, 1.0])],
        hands: vec![hand(0.45, "thumbs_up", 1)],
        faces: vec![face()],
        broken: vec!["pose"],
        ..Scene::default()
    });
    let r = analyze(
        &picture(true),
        models.as_ref(),
        Parts::default(),
        false,
        0.0,
    );
    let v = r.json();
    assert_eq!(v["objects"][0]["label"], "cup");
    assert_eq!(v["people"]["count_estimate"], 1);
    assert_eq!(v["people"]["faces_visible"], 1);
    assert_eq!(
        v["hands"][0]["possibly_holding"],
        json!({"id": 1, "label": "cup"})
    );
    assert_eq!(v["model_errors"], json!({"pose": "pose broke"}));
    let text = r.text();
    assert!(
        text.contains("#1 cup") && text.contains("thumbs up"),
        "{text}"
    );
    assert!(text.contains("never identified"), "{text}");
    assert!(
        r.summary().contains("Not available: pose"),
        "{}",
        r.summary()
    );
}

#[test]
fn a_model_that_failed_is_not_reported_as_seeing_nothing() {
    let models = Stub::new(Scene::default());
    let look = |broken: Vec<&'static str>| {
        lock(&models.scene).broken = broken;
        let parts = Parts {
            text: true,
            ..Parts::default()
        };
        analyze(&picture(true), models.as_ref(), parts, false, 0.0)
    };
    let r = look(vec![]);
    let (text, summary) = (r.text(), r.summary());
    for nothing in [
        "none of the 80",
        "People: about 0",
        "Hands: none",
        "Text: none",
    ] {
        assert!(text.contains(nothing), "{nothing} in {text}");
    }
    assert!(summary.contains("No people detected"), "{summary}");
    let r = look(vec!["objects", "pose", "faces", "hands", "text"]);
    let (text, summary) = (r.text(), r.summary());
    assert_eq!(text.matches("not checked").count(), 4, "{text}");
    assert!(
        !text.contains("none") && !text.contains("about 0"),
        "{text}"
    );
    assert!(summary.starts_with("Not available: "), "{summary}");
    // the models that did run can't rule a person out when one that finds people failed
    let r = look(vec!["faces"]);
    assert!(r.text().contains("People: not checked"), "{}", r.text());
    assert!(!r.summary().contains("No people"), "{}", r.summary());
}

#[test]
fn the_chat_is_told_in_plain_words() {
    let models = Stub::new(Scene {
        things: vec![cup(), thing("person", [0.1, 0.0, 0.9, 1.0])],
        hands: vec![hand(0.45, "thumbs_up", 1)],
        faces: vec![face()],
        bodies: vec![Body {
            bounds: [0.2, 0.1, 0.8, 0.9],
            facing: Some("toward camera"),
            ..Body::default()
        }],
        ..Scene::default()
    });
    let seen = analyze(
        &picture(true),
        models.as_ref(),
        Parts::default(),
        false,
        0.0,
    )
    .seen();
    assert!(
        seen.starts_with("One person is in view: center, facing the camera. Face visible."),
        "{seen}"
    );
    assert!(
        seen.contains("thumbs up, 1 finger up, maybe holding the cup."),
        "{seen}"
    );
    // a small model says it can't see when it reads of detectors and their limits
    for word in ["RF-DETR", "MediaPipe", "COCO", "detect", "identified"] {
        assert!(!seen.contains(word), "{word} in {seen}");
    }
    let look = || {
        let (img, parts) = (picture(true), Parts::default());
        analyze(&img, models.as_ref(), parts, false, 0.0).seen()
    };
    lock(&models.scene).broken = vec!["faces"];
    let seen = look();
    assert!(!seen.contains("ace visible"), "{seen}");
    lock(&models.scene).broken = vec!["objects", "pose", "faces", "hands"];
    let seen = look();
    assert!(seen.contains("add them in Settings"), "{seen}");
}

#[test]
fn the_watcher_holds_and_batches_changes() {
    let models = Stub::new(Scene::default());
    let mut w = Watcher::new(Config::from_json(&Value::Null), 0.0);
    let (mut t, mut events) = (0.0, Vec::new());
    let mut run = |things: Vec<Thing>, light: bool, until: f64| {
        lock(&models.scene).things = things;
        let from = events.len();
        while t < until {
            w.observe(&picture(light), models.as_ref(), t).unwrap();
            events.extend(w.flush(t).map(|e| (t, e)));
            t += 0.25;
        }
        events[from..].to_vec()
    };
    let kinds = |e: &[(f64, Value)]| e.iter().map(|e| e.1["kind"].clone()).collect::<Vec<_>>();
    assert_eq!(kinds(&run(vec![], true, 3.0)), ["start"]);
    // half a second is a flicker
    assert!(run(vec![cup()], true, 3.5).is_empty());
    assert!(run(vec![], true, 6.0).is_empty());
    let got = run(vec![cup()], true, 10.0);
    assert_eq!(kinds(&got), ["appeared"]);
    assert!(got[0].1["text"].as_str().unwrap().contains("cup"));
    // a second in view, then 1.2 s for more changes
    assert!((8.2..8.8).contains(&got[0].0), "{}", got[0].0);
    let more = [
        thing("book", [0.7, 0.1, 0.9, 0.3]),
        thing("laptop", [0.0, 0.5, 0.3, 0.9]),
    ];
    let got = run([vec![cup()], more.to_vec()].concat(), true, 14.0);
    assert_eq!(got.len(), 1, "changes close together are one event");
    assert_eq!(got[0].1["changes"].as_array().unwrap().len(), 2);
    let got = run(vec![], true, 19.0);
    assert_eq!(kinds(&got), ["gone"]);
    // a couch half in view: its box jumps, and only a place it stays in is a move
    let couch = |x: f64| vec![thing("couch", [x, 0.5, x + 0.5, 0.9])];
    assert_eq!(kinds(&run(couch(0.1), true, 22.0)), ["appeared"]);
    for i in 0..12 {
        let x = if i % 2 == 0 { 0.32 } else { 0.1 };
        assert!(run(couch(x), true, 22.5 + 0.5 * i as f64).is_empty());
    }
    assert_eq!(kinds(&run(couch(0.32), true, 32.0)), ["moved"]);
    run(vec![], true, 36.0);
    let got = run(vec![], false, 39.0);
    let changes = got.iter().flat_map(|e| e.1["changes"].as_array().unwrap());
    assert!(changes.map(|c| &c["kind"]).any(|k| k == "lighting"));
}

#[test]
fn the_camera_runs_only_while_a_page_asks() {
    let s = Stand::new(
        Stub::new(Scene {
            things: vec![cup()],
            ..Scene::default()
        }),
        true,
    );
    assert_eq!(s.ask("look", json!({}))["error"], "camera_off");
    assert_eq!(s.ask("track", json!({}))["error"], "camera_off");
    assert_eq!(
        s.opened.load(Ordering::SeqCst),
        0,
        "no page yet: the camera must stay off"
    );
    s.ask("heartbeat", json!({"want": true}));
    let r = s.ask("look", json!({}));
    assert_eq!(
        (r["source"].as_str(), s.live()),
        (Some("camera"), true),
        "{r}"
    );
    s.wait(9);
    assert!(s.live(), "ten seconds are not over");
    s.wait(2);
    assert!(!s.live(), "the page is gone");
    assert_eq!(s.ask("look", json!({}))["error"], "camera_off");
    s.ask("heartbeat", json!({"want": true}));
    assert!(s.ask("look", json!({})).get("error").is_none());
    s.ask("pause", json!({}));
    assert!(!s.live(), "pause closes the camera at once");
    assert_eq!(s.ask("look", json!({}))["error"], "camera_off");
    s.ask("resume", json!({}));
    s.ask("heartbeat", json!({"want": false}));
    assert_eq!(s.ask("look", json!({}))["error"], "camera_off");
    s.eyes.stop();
}

#[test]
fn a_thread_closes_the_camera() {
    let s = Stand::new(Stub::new(Scene::default()), true);
    s.eyes.start().unwrap();
    s.ask("heartbeat", json!({}));
    s.ask("look", json!({"include_image": false}));
    assert!(s.live());
    s.clock.fetch_add(11_000, Ordering::SeqCst);
    let closed = (0..60).any(|_| {
        std::thread::sleep(Duration::from_millis(50));
        !s.live()
    });
    assert!(closed);
    s.eyes.stop();
}

/// Never gives a picture.
struct Shut;

impl Source for Shut {
    fn next(&mut self) -> Result<Option<Shot>> {
        std::thread::sleep(Duration::from_millis(5));
        Ok(None)
    }
}

#[test]
fn closing_ends_an_opening_that_waits() {
    let camera = Arc::new(Camera::new(
        0,
        Box::new(|_, _, _| Ok(Box::new(Shut))),
        no_jpeg,
    ));
    let c = camera.clone();
    let opening = std::thread::spawn(move || c.open());
    while !camera.is_open() {
        std::thread::yield_now();
    }
    let t = std::time::Instant::now();
    camera.close();
    assert_eq!(
        opening.join().unwrap().unwrap_err(),
        "The camera was closed."
    );
    assert!(t.elapsed() < Duration::from_secs(1) && !camera.is_open());
}

#[test]
fn what_is_sent_in_is_checked() {
    let s = Stand::new(Stub::new(Scene::default()), false);
    let look = |b64: &str| s.ask("look", json!({"image_jpeg_b64": b64}))["error"].clone();
    assert_eq!(look("not base64!"), "bad_request");
    assert_eq!(look("aGVsbG8="), "bad_request", "not a picture");
    assert_eq!(look("Ymln"), "too_large", "81 megapixels");
    assert_eq!(look(&"A".repeat(12 << 20)), "too_large");
    assert_eq!(look("data:image/png;base64,cGljdHVyZQ=="), Value::Null);
    assert_eq!(s.ask("nope", json!({}))["error"], "unknown_op");
    assert_eq!(
        s.ask("find", json!({"query": " , "}))["error"],
        "bad_request"
    );
    assert_eq!(s.opened.load(Ordering::SeqCst), 0);
}

#[test]
fn another_node_sees_only_a_live_camera_and_is_recorded() {
    let s = Stand::new(
        Stub::new(Scene {
            things: vec![cup()],
            ..Scene::default()
        }),
        true,
    );
    let look = json!({"remote_caller": 3, "include_image": false, "image_jpeg_b64": "x"});
    assert_eq!(s.ask("look", look.clone())["error"], "camera_off");
    s.ask("heartbeat", json!({"want": true}));
    assert_eq!(
        s.ask("look", look)["source"],
        "camera",
        "it cannot send its own picture"
    );
    let beat = s.ask("heartbeat", json!({"want": true}));
    assert_eq!(
        (&beat["remote_last"]["caller"], &beat["remote_last"]["op"]),
        (&json!("3"), &json!("look"))
    );
    assert_eq!(beat["remote_count"], 1);
    for op in ["pause", "track", "preview", "status"] {
        assert_eq!(s.ask(op, json!({"remote_caller": 3}))["error"], "refused");
    }
    s.eyes.stop();
}

#[test]
fn the_live_view_says_what_is_tracked() {
    let models = Stub::new(Scene {
        things: vec![cup(), thing("person", [0.0, 0.0, 1.0, 1.0])],
        hands: vec![hand(0.5, "open_palm", 5)],
        faces: vec![face()],
        bodies: vec![Body {
            joints: vec![(11, [0.4, 0.4])],
            ..Body::default()
        }],
        ..Scene::default()
    });
    let s = Stand::new(models.clone(), true);
    s.ask("heartbeat", json!({"want": true}));
    let r = s.ask("track", json!({}));
    assert_eq!(
        r["objects"],
        json!([{"label": "cup", "confidence": 0.9, "box": [0.4, 0.4, 0.5, 0.6]}])
    );
    assert_eq!(r["faces"][0]["eyes"][1], json!([0.55, 0.2]));
    assert_eq!(r["hands"][0]["gesture"], "open_palm");
    assert_eq!(r["people"][0]["landmarks"], json!({"11": [0.4, 0.4]}));
    assert!(r["image_jpeg_b64"].as_str().unwrap().starts_with("/9j/"));
    s.ask("track", json!({}));
    assert_eq!(
        models.looks.load(Ordering::SeqCst),
        1,
        "objects at most once a second"
    );
    assert!(!s.ask("look", json!({})).to_string().contains("landmarks"));
    lock(&models.scene).broken = vec!["faces"];
    let r = s.ask("track", json!({"image_jpeg_b64": "cGljdHVyZQ=="}));
    assert_eq!(
        (&r["model_errors"]["faces"], &r["faces"]),
        (&json!("faces broke"), &json!([]))
    );
    assert!(
        r.get("image_jpeg_b64").is_none(),
        "a page that sent its picture has it"
    );
    s.eyes.stop();
}

#[test]
fn a_wave_has_a_name() {
    let mut tracker = Tracker::default();
    let made: Vec<_> = (0..8)
        .flat_map(|i| {
            let x = if i % 2 == 0 { 0.5 } else { 0.6 };
            tracker.update(&[hand(x, "open_palm", 5)], 100.0 + i as f64 * 0.15)
        })
        .collect();
    assert!(made
        .iter()
        .any(|m| m.motion && m.gesture == "wave" && m.hand == "right"));
}

#[test]
fn watching_tells_its_events() {
    let s = Stand::new(Stub::new(Scene::default()), true);
    assert_eq!(s.ask("watch_start", json!({}))["error"], "camera_off");
    s.ask("heartbeat", json!({}));
    assert_eq!(
        s.ask("watch_start", json!({"config": {"fps": 10}}))["watching"],
        true
    );
    let first = s.ask("events", json!({"since": 0, "wait_s": 5}));
    assert_eq!(
        (&first["events"][0]["state"], &first["events"][0]["id"]),
        (&json!("watching"), &json!(1))
    );
    let next = s.ask("events", json!({"since": 1, "wait_s": 10}));
    assert!(
        next["events"][0]["text"]
            .as_str()
            .unwrap()
            .starts_with("Started watching"),
        "{next}"
    );
    s.ask("pause", json!({}));
    let last = s.ask("events", json!({"since": next["cursor"], "wait_s": 5}));
    assert_eq!(last["events"][0]["state"], "stopped");
    s.eyes.stop();
}

#[test]
fn a_jpeg_is_whole_and_no_larger_than_asked() {
    let j = jpeg::encode(&picture(true), 100, 80);
    assert_eq!(
        (&j[..4], &j[j.len() - 2..]),
        (&b"\xff\xd8\xff\xe0"[..], &b"\xff\xd9"[..])
    );
    let at = j.windows(2).position(|w| w == b"\xff\xc0").unwrap();
    assert_eq!(j[at + 5..at + 9], [0, 56, 0, 100], "56 high, 100 wide");
}
