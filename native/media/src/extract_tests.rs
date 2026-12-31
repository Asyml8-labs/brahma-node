// SPDX-License-Identifier: AGPL-3.0-only
//! `extract` with a scripted parser and scripted models.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

/// Answers every file with what `parsed` says, in the shape testdata/extract keeps it.
struct Script {
    parsed: Value,
    asked: AtomicUsize,
}

impl Script {
    fn new(parsed: Value) -> Arc<Script> {
        Arc::new(Script {
            parsed,
            asked: AtomicUsize::new(0),
        })
    }

    /// The answer, or the error it names.
    fn answer(&self, limit: Duration) -> Result<&Value> {
        self.asked.fetch_add(1, SeqCst);
        if self.parsed.get("timeout").is_some() {
            return Err(Error::Timeout(format!(
                "took longer than {} s",
                limit.as_secs()
            )));
        }
        let word = |k: &str| self.parsed.get(k).and_then(Value::as_str).map(String::from);
        match (word("unsupported"), word("large"), word("unreadable")) {
            (Some(m), _, _) => Err(Error::Unsupported(m)),
            (_, Some(m), _) => Err(Error::TooLarge(m)),
            (_, _, Some(m)) => Err(Error::Unreadable(m)),
            _ => Ok(&self.parsed),
        }
    }
}

fn grey(w: usize, h: usize) -> Rgb {
    Rgb::new(w, h, vec![9; w * h * 3]).unwrap()
}

fn of<T: serde::de::DeserializeOwned>(v: &Value) -> T {
    serde_json::from_value(v.clone()).unwrap()
}

impl Parse for Script {
    fn image(&self, _: &[u8], _: usize, _: usize, limit: Duration) -> Result<(Rgb, ImageMeta)> {
        let v = self.answer(limit)?;
        let [w, h]: [usize; 2] = of(&v["size"]);
        Ok((grey(w, h), of(&v["meta"])))
    }

    fn audio(&self, _: &[u8], _: f64, limit: Duration) -> Result<(Vec<f32>, AudioMeta)> {
        let v = self.answer(limit)?;
        Ok((vec![0.0; of(&v["samples"])], of(&v["meta"])))
    }

    fn video(&self, _: &[u8], _: f64, _: usize, limit: Duration) -> Result<Video> {
        let v = self.answer(limit)?;
        let (m, a) = (&v["meta"], &v["audio"]);
        Ok(Video {
            meta: crate::video::VideoMeta {
                width: of(&m["width"]),
                height: of(&m["height"]),
                duration_s: of(&m["duration_s"]),
                codec: of(&m["codec"]),
                fps: of(&m["fps"]),
            },
            stills: of::<Vec<f64>>(&v["stills"])
                .into_iter()
                .map(|t| (t, grey(2, 2)))
                .collect(),
            sound: match a["error"].as_str() {
                Some(e) => Sound::Unreadable(e.into()),
                None if a.is_null() => Sound::Silent,
                None => Sound::Track(vec![0.0; of(&v["samples"])], of(a)),
            },
        })
    }

    fn pdf(&self, _: &[u8], limits: &pdf::Limits, limit: Duration) -> Result<Pdf> {
        let v = self.answer(limit)?;
        let scans: Vec<usize> = v.get("scans").map(of).unwrap_or_default();
        Ok(Pdf {
            pages: of(&v["pages"]),
            encrypted: v["encrypted"] == true,
            texts: of(&v["texts"]),
            scans: scans
                .into_iter()
                .take(limits.ocr_pages)
                .map(|p| (p, grey(2, 2)))
                .collect(),
        })
    }

    fn office(&self, _: &[u8], _: usize, _: usize, limit: Duration) -> Result<Office> {
        let v = self.answer(limit)?;
        Ok(Office {
            text: of(&v["text"]),
            meta: of(&v["meta"]),
        })
    }

    fn shape(&self, _: &[u8], _: shape::Format, side: usize, limit: Duration) -> Result<Shape> {
        let v = self.answer(limit)?;
        Ok(Shape {
            text: of(&v["text"]),
            meta: of(&v["meta"]),
            views: (side > 0).then(|| grey(side, side)),
        })
    }
}

type Reply<T> = Box<dyn Fn() -> Result<T> + Send + Sync>;

/// Models that answer as scripted; None: not installed.
#[derive(Default)]
struct Scripted {
    eye: Option<Arc<Eye>>,
    ear: Option<Arc<Ear>>,
}

struct Eye(Reply<Captioned>);
struct Ear(Reply<Transcript>);

impl Caption for Eye {
    fn caption(&self, _: &Rgb, want: Want) -> Result<Captioned> {
        let mut c = (self.0)()?;
        if want == Want::Text {
            c.description.clear();
        }
        if want == Want::Description {
            c.text.clear();
        }
        Ok(c)
    }
}

impl Transcribe for Ear {
    fn transcribe(&self, _: &[f32]) -> Result<Transcript> {
        (self.0)()
    }
}

impl Models for Scripted {
    fn captioner(&self) -> Option<Arc<dyn Caption>> {
        self.eye.clone().map(|e| e as _)
    }

    fn transcriber(&self) -> Option<Arc<dyn Transcribe>> {
        self.ear.clone().map(|e| e as _)
    }
}

fn eye(f: impl Fn() -> Result<Captioned> + Send + Sync + 'static) -> Scripted {
    Scripted {
        eye: Some(Arc::new(Eye(Box::new(f)))),
        ear: None,
    }
}

fn ear(f: impl Fn() -> Result<Transcript> + Send + Sync + 'static) -> Scripted {
    Scripted {
        eye: None,
        ear: Some(Arc::new(Ear(Box::new(f)))),
    }
}

const BOTH: Switches = Switches {
    photos: true,
    recordings: true,
};
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

fn file<'a>(name: &'a str, data: &'a [u8]) -> File<'a> {
    File {
        name,
        data,
        mime: None,
    }
}

fn picture() -> Arc<Script> {
    Script::new(json!({"size": [4, 3], "meta": {"width": 4, "height": 3, "format": "png"}}))
}

fn read(parsed: Value, models: Scripted, data: &[u8]) -> Attachment {
    let x = Extractor::new(Script::new(parsed), Arc::new(models), Times::default());
    x.file(&file("f", data), BOTH)
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Strings of a case with their long runs written out: "{{y*60001}}" is 60,001 times "y".
fn long(v: &mut Value) {
    match v {
        Value::String(s) => {
            while let Some((a, rest)) = s.split_once("{{") {
                let (run, b) = rest.split_once("}}").unwrap();
                let (c, n) = run.split_once('*').unwrap();
                *s = format!("{a}{}{b}", c.repeat(n.parse().unwrap()));
            }
        }
        Value::Array(a) => a.iter_mut().for_each(long),
        Value::Object(o) => o.values_mut().for_each(long),
        _ => {}
    }
}

// testdata/extract/python.jsonl: brahma/media.py process_attachment's results for a parser and
// models that answer as each line says ("parsed", "vision", "audio", the switches "on").
#[test]
fn every_kind_of_file_reads_as_the_python_reads_it() {
    let mut n = 0;
    for line in include_str!("../testdata/extract/python.jsonl").lines() {
        let mut c: Value = serde_json::from_str(line).unwrap();
        long(&mut c);
        let vision: Option<Map<String, Value>> = of(&c["vision"]);
        let audio: Option<String> = of(&c["audio"]);
        let mut models = Scripted::default();
        if let Some(v) = vision {
            models.eye = eye(move || {
                Ok(Captioned {
                    model: "eye".into(),
                    description: of(&v["description"]),
                    text: of(&v["text"]),
                })
            })
            .eye;
        }
        if let Some(text) = audio {
            models.ear = ear(move || {
                Ok(Transcript {
                    model: "ear".into(),
                    text: text.clone(),
                })
            })
            .ear;
        }
        let [photos, recordings]: [bool; 2] = of(&c["on"]);
        let x = Extractor::new(
            Script::new(c["parsed"].clone()),
            Arc::new(models),
            Times::default(),
        );
        let data = hex(c["data"].as_str().unwrap());
        let on = Switches { photos, recordings };
        let got = x.file(&file(c["name"].as_str().unwrap(), &data), on);
        let mut got = serde_json::to_value(got).unwrap();
        assert!(got.as_object_mut().unwrap().remove("ms").is_some());
        assert_eq!(got, c["want"], "{} {}", c["name"], c["parsed"]);
        n += 1;
    }
    assert_eq!(n, 37);
}

// testdata/text/python.jsonl: 300 random files with brahma/media.py's sniff and, for those that
// are text, its _text result.
#[test]
fn text_and_formats_are_told_as_the_python_tells_them() {
    for line in include_str!("../testdata/text/python.jsonl").lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let data = hex(c["data"].as_str().unwrap());
        assert_eq!(sniff(&data), c["sniff"], "{line}");
        if c["sniff"] == "text" {
            let name = clean_name(c["name"].as_str().unwrap());
            let a = plain(&File {
                name: &name,
                data: &data,
                mime: c["mime"].as_str(),
            });
            let got = serde_json::to_value(a).unwrap();
            for k in ["kind", "name", "text", "meta", "warnings"] {
                assert_eq!(got[k], c[k], "{k}: {line}");
            }
        }
    }
}

#[test]
fn what_could_not_be_read_says_why() {
    let why = |parsed: Value, data: &[u8]| {
        let a = read(parsed, Scripted::default(), data);
        assert_eq!(a.kind, "unsupported");
        a.warnings.join("|")
    };
    let heic = b"\0\0\0\x18ftypheic";
    assert_eq!(
        why(json!({"large": "9000x9000"}), PNG),
        "Could not open the image: the image is too large (over 60 megapixels)."
    );
    assert_eq!(
        why(json!({"unsupported": "x"}), PNG),
        "Could not open the image: not an image format this node opens (PNG, JPEG, GIF, WebP, \
         BMP, TIFF)."
    );
    assert_eq!(
        why(json!({"unsupported": "x"}), heic),
        format!("Could not open the image: {NO_HEIC}.")
    );
    assert_eq!(
        why(json!({"unreadable": "no audio track"}), b"fLaC"),
        "Could not read the audio (no audio track)."
    );
    assert_eq!(
        why(json!({"unreadable": "damaged"}), b"%PDF-1"),
        "Not a readable PDF (damaged)."
    );
    let zip = b"PK\x03\x04";
    assert_eq!(
        why(json!({"unsupported": office::NOT_OFFICE}), zip),
        ARCHIVE
    );
    assert_eq!(
        why(json!({"unreadable": "damaged"}), zip),
        "Could not read the document (damaged)."
    );
    let huge = vec![b'a'; MAX_FILE_BYTES + 1];
    let script = picture();
    let x = Extractor::new(script, Arc::new(Scripted::default()), Times::default());
    let a = x.file(&file("huge.txt", &huge), BOTH);
    assert_eq!(
        a.warnings,
        ["File is 25.0 MB; the limit is 25.0 MB per file."]
    );
    assert_eq!(a.meta["reason"], "too_large");
}

#[test]
fn a_3d_file_is_its_measurements_and_one_that_cannot_be_measured_is_its_text() {
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let a = read(
        json!({"text": "A model", "meta": {"triangles": 1}}),
        Scripted::default(),
        obj,
    );
    assert_eq!((a.kind, &*a.text), ("3d", "A model"));
    assert_eq!(a.meta["triangles"], 1);
    assert!(a.warnings.is_empty());
    let a = read(json!({"large": "9000x9000"}), Scripted::default(), obj);
    assert_ne!(a.kind, "3d");
    assert!(a.text.starts_with("v 0 0 0"));
    assert!(
        a.warnings[0].starts_with("Could not measure the 3D model ("),
        "{:?}",
        a.warnings
    );
}

#[test]
fn a_video_nothing_decodes_the_pictures_of_says_so() {
    let mp4 = b"\0\0\0\x18ftypisom";
    let parsed = json!({"meta": {"width": 8, "height": 6, "duration_s": 2.0, "codec": "h264", "fps": 5.0},
                        "stills": [], "audio": {"duration_s": 2.0, "sample_rate": 48000, "channels": 1},
                        "samples": 9});
    let said = || {
        Ok(Transcript {
            model: "ear".into(),
            text: "hi".into(),
        })
    };
    let a = read(parsed, ear(said), mp4);
    assert_eq!(a.kind, "video");
    let why = if crate::system::lacks_media_features() {
        "this copy of Windows has no media features. On Windows N, add the Media Feature Pack in \
         Settings, under Optional features. Only the video's sound track is read."
    } else {
        "this node cannot decode them. Only its sound track is read."
    };
    assert_eq!(
        a.warnings,
        [format!("The video's pictures were not read: {why}")]
    );
    assert_eq!(
        a.text,
        "Video: 2 s, 8x6, h264.\nSound track transcript (machine-generated by ear; it can mishear \
         words):\nhi"
    );
}

#[test]
fn a_voice_recording_in_a_video_container_is_read_as_audio() {
    struct Voice;
    impl Models for Voice {
        fn captioner(&self) -> Option<Arc<dyn Caption>> {
            None
        }
        fn transcriber(&self) -> Option<Arc<dyn Transcribe>> {
            None
        }
    }
    impl Parse for Voice {
        fn image(&self, _: &[u8], _: usize, _: usize, _: Duration) -> Result<(Rgb, ImageMeta)> {
            unreachable!()
        }
        fn audio(&self, _: &[u8], _: f64, _: Duration) -> Result<(Vec<f32>, AudioMeta)> {
            let meta = json!({"duration_s": 2.0, "sample_rate": 16000, "channels": 1});
            Ok((vec![0.0; 9], of(&meta)))
        }
        fn video(&self, _: &[u8], _: f64, _: usize, _: Duration) -> Result<Video> {
            Err(Error::Unreadable(NO_PICTURES.into()))
        }
        fn pdf(&self, _: &[u8], _: &pdf::Limits, _: Duration) -> Result<Pdf> {
            panic!("a mistake in a reader")
        }
        fn office(&self, _: &[u8], _: usize, _: usize, _: Duration) -> Result<Office> {
            unreachable!()
        }
        fn shape(&self, _: &[u8], _: shape::Format, _: usize, _: Duration) -> Result<Shape> {
            unreachable!()
        }
    }
    let x = Extractor::new(Arc::new(Voice), Arc::new(Voice), Times::default());
    for (data, format) in [
        (&b"\0\0\0\x18ftypmp42"[..], "m4a"),
        (b"\x1a\x45\xdf\xa3", "webm"),
    ] {
        let a = x.file(&file("Recording", data), BOTH);
        assert_eq!((a.kind, &a.meta["format"]), ("audio", &json!(format)));
    }
    // a reader's own mistake costs its file, not the chat
    let a = x.file(&file("a.pdf", b"%PDF-1"), BOTH);
    assert_eq!(a.kind, "unsupported");
    assert_eq!(a.warnings, ["Could not read the file (an internal error)."]);
}

#[test]
fn a_slow_model_does_not_hold_the_chat_and_two_run_at_once() {
    let running = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let seen = running.clone();
    let slow = move || {
        let now = seen.0.fetch_add(1, SeqCst) + 1;
        seen.1.fetch_max(now, SeqCst);
        std::thread::sleep(Duration::from_millis(600));
        seen.0.fetch_sub(1, SeqCst);
        Ok(Captioned::default())
    };
    let times = Times {
        caption: Duration::from_millis(100),
        ..Times::default()
    };
    let x = Extractor::new(picture(), Arc::new(eye(slow)), times);
    let t0 = Instant::now();
    for _ in 0..4 {
        let a = x.files(&[file("p.png", PNG)], BOTH).unwrap().remove(0);
        assert_eq!(a.text, "No description available (captioning timed out).");
        assert!(a.warnings[0].starts_with("Captioning took longer than "));
    }
    assert!(t0.elapsed() < Duration::from_millis(590), "waits add up");
    std::thread::sleep(Duration::from_millis(700));
    // the two that found no slot never ran, and the slots are free again
    assert_eq!((running.0.load(SeqCst), running.1.load(SeqCst)), (0, 2));
    assert_eq!(*lock(&x.slots.free), MODEL_WORKERS);
}

#[test]
fn a_model_that_fails_or_panics_is_reported() {
    let x = |f: fn() -> Result<Captioned>| {
        Extractor::new(picture(), Arc::new(eye(f)), Times::default())
    };
    let failing = x(|| Err(Error::Unreadable("no weights".into())));
    let a = failing.file(&file("p.png", PNG), BOTH);
    assert_eq!(a.text, "No description available (captioning failed).");
    assert_eq!(
        a.warnings,
        ["Captioning failed (no weights); only the image's size and format are known."]
    );
    let panicking = x(|| panic!("a mistake in a model"));
    let a = panicking.file(&file("p.png", PNG), BOTH);
    assert!(a.warnings[0].contains("the model stopped unexpectedly"));
    assert_eq!(*lock(&panicking.slots.free), MODEL_WORKERS);
    let a = read(
        json!({"samples": 1, "meta": {"duration_s": 1.0, "sample_rate": 8000, "channels": 1}}),
        ear(|| Err(Error::Unreadable("no weights".into()))),
        b"fLaC",
    );
    assert_eq!(a.text, "No transcript available (transcription failed).");
}

#[test]
fn a_file_sent_again_is_not_read_again() {
    let script = picture();
    let x = Extractor::new(
        script.clone(),
        Arc::new(Scripted::default()),
        Times::default(),
    );
    let ask = |f: File, on| x.files(&[f], on).unwrap().remove(0);
    let first = ask(file("p.png", PNG), BOTH);
    assert_eq!(ask(file("dir/p.png", PNG), BOTH), first);
    assert_eq!(script.asked.load(SeqCst), 1);
    // another name, type, switch or content is another result
    let off = Switches::default();
    let other = [PNG, b"x"].concat();
    ask(file("q.png", PNG), BOTH);
    ask(
        File {
            mime: Some("image/png"),
            ..file("p.png", PNG)
        },
        BOTH,
    );
    assert_ne!(ask(file("p.png", PNG), off).warnings, first.warnings);
    ask(file("p.png", &other), BOTH);
    assert_eq!(script.asked.load(SeqCst), 5);
    // the first is used again, so of 16 more it is the last to go
    for i in 0..CACHE_ITEMS {
        ask(file("p.png", PNG), BOTH);
        ask(file(&format!("{i}.png"), PNG), BOTH);
    }
    assert_eq!(script.asked.load(SeqCst), 5 + CACHE_ITEMS);
    assert_eq!(lock(&x.cache).len(), CACHE_ITEMS);
}

#[test]
fn a_message_has_its_limits() {
    let x = Extractor::new(picture(), Arc::new(Scripted::default()), Times::default());
    assert_eq!(
        x.files(&[file("a", b"a"); 6], BOTH),
        Err("6 files attached; the limit is 5 per message.".into())
    );
    assert_eq!(
        check_limits([21 << 20; 2].into_iter()),
        Err("Attachments total 42.0 MB; the limit is 40.0 MB per message.".into())
    );
    assert_eq!(check_limits([20 << 20; 2].into_iter()), Ok(()));
}

#[test]
fn six_significant_digits() {
    for (x, want) in [
        (0.0, "0"),
        (0.04, "0.04"),
        (4.0, "4"),
        (63.25, "63.25"),
        (1234.567, "1234.57"),
        (10.0, "10"),
        (123456.7, "123457"),
    ] {
        assert_eq!(general(x), want);
    }
}
