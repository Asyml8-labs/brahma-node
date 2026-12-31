// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use brahma_media::audio::AudioMeta;
use brahma_media::extract::Parse;
use brahma_media::image::ImageMeta;
use brahma_media::limits::Times;
use brahma_media::office::Office;
use brahma_media::pdf;
use brahma_media::shape::{Format, Shape};
use brahma_media::video::Video;
use futures::future::BoxFuture;

/// The node as the service asks it: a voice.
struct Node;

impl NodeAsk for Node {
    fn ask(
        &self,
        op: &str,
        req: Value,
        _: Duration,
    ) -> BoxFuture<'static, std::result::Result<Value, String>> {
        let r = match op {
            "front_speech" if req["engine"] == "kokoro" && req["voice"].is_string() => {
                Ok(json!({"wav_b64": B64.encode(b"RIFF"), "sr": 24000, "audio_s": 1.5}))
            }
            _ => Err(format!("{op} failed")),
        };
        Box::pin(async move { r })
    }
}

/// Every file but "no" is a grey 600 x 300 picture.
struct Files;

impl Parse for Files {
    fn image(
        &self,
        data: &[u8],
        _: usize,
        side: usize,
        _: Duration,
    ) -> brahma_media::Result<(Rgb, ImageMeta)> {
        assert_eq!(side, INPUT_SIDE);
        if data == b"no" {
            return Err(brahma_media::Error::Unreadable("not a picture".into()));
        }
        let (width, height) = (600, 300);
        let image = Rgb::new(width, height, vec![128; width * height * 3]).unwrap();
        let meta = ImageMeta {
            width,
            height,
            format: "png".into(),
            frames: None,
        };
        Ok((image, meta))
    }

    fn audio(&self, _: &[u8], _: f64, _: Duration) -> brahma_media::Result<(Vec<f32>, AudioMeta)> {
        unreachable!("only pictures are drawn over")
    }

    fn video(&self, _: &[u8], _: f64, _: usize, _: Duration) -> brahma_media::Result<Video> {
        unreachable!("only pictures are drawn over")
    }

    fn pdf(&self, _: &[u8], _: &pdf::Limits, _: Duration) -> brahma_media::Result<pdf::Pdf> {
        unreachable!("only pictures are drawn over")
    }

    fn office(&self, _: &[u8], _: usize, _: usize, _: Duration) -> brahma_media::Result<Office> {
        unreachable!("only pictures are drawn over")
    }

    fn shape(&self, _: &[u8], _: Format, _: usize, _: Duration) -> brahma_media::Result<Shape> {
        unreachable!("only pictures are drawn over")
    }
}

fn files() -> Arc<Extractor> {
    let none = brahma_media::models::Installed::new(Path::new("/nowhere"), 1);
    Arc::new(Extractor::new(
        Arc::new(Files),
        Arc::new(none),
        Times::default(),
    ))
}

/// Steps of 20 ms; fails, or gives what a model would.
struct Fake;

impl Pipe for Fake {
    fn run(
        &self,
        ask: &Ask,
        over: Option<Image>,
        run: &mut Run,
    ) -> std::result::Result<Made, Error> {
        for i in 0..ask.steps {
            std::thread::sleep(Duration::from_millis(20));
            run.stepped(i + 1, ask.steps)?;
        }
        match &*ask.prompt {
            "bad" => return Err(Error::BadOutput("the model gave NaN".into())),
            "panic" => panic!("a bug"),
            _ => {}
        }
        let (width, height) = (ask.width, ask.height);
        let img = over.unwrap_or(Image {
            width,
            height,
            rgb: vec![7; width * height * 3],
        });
        assert_eq!((img.width, img.height), (width, height));
        Ok(match ask.model.task {
            "image" => Made::Picture(img),
            "video" => Made::Clip(vec![img; ask.frames]),
            _ => Made::Sound(Sound {
                rate: 48000,
                channels: vec![vec![0.0; (ask.seconds * 48000.0) as usize]; 2],
            }),
        })
    }
}

fn gib(n: u64) -> u64 {
    n << 30
}

fn no_gpu() -> Vec<DeviceInfo> {
    Vec::new()
}

/// A home where the models named are installed.
fn home_with(ids: &[&str]) -> tempfile::TempDir {
    let home = tempfile::tempdir().unwrap();
    for id in ids {
        let m = models::find(id).unwrap();
        let dir = m.path(home.path());
        for f in m
            .made()
            .iter()
            .chain(&["onnx/model_quantized.onnx", "voices/af_heart.bin"])
        {
            let f = dir.join(f);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "x").unwrap();
        }
        let man = json!({"complete": true, "outputs": {}});
        std::fs::write(dir.join("manifest.json"), man.to_string()).unwrap();
    }
    home
}

fn machine(home: &Path) -> Machine {
    Machine {
        home: home.into(),
        memory: || Some((gib(60), gib(64))),
        load: Some(Box::new(|_, _, _| Ok(Box::new(Fake)))),
        devices: no_gpu,
    }
}

const ALL: [&str; 5] = [
    "flux1-schnell-q4",
    "segmind-vega-rt",
    "wan2.1-t2v-1.3b",
    "acestep-v15-xl-turbo",
    "kokoro-82m",
];

fn with(limits: Settings) -> (tempfile::TempDir, Arc<Service>) {
    let home = home_with(&ALL);
    let s = Service::new(limits, Arc::new(Node), Some(files()), machine(home.path()));
    (home, s)
}

fn checked(p: Value, id: &str) -> Result<Ask> {
    let l = Settings::default();
    parse(p.as_object().unwrap(), &l, models::find(id).unwrap(), None)
}

#[test]
fn requests_are_checked_against_the_limits() {
    let vega = |mut p: Value| {
        p["prompt"] = json!("a fox");
        checked(p, "segmind-vega-rt").map_err(|e| e.text)
    };
    let a = vega(json!({"seed": 4.0, "width": 517})).unwrap();
    assert_eq!((a.width, a.height, a.steps, a.seed), (512, 768, 4, 4));
    let no = |p: Value, why: &str| assert_eq!(vega(p).unwrap_err(), why);
    no(json!({"seed": -1}), "seed must be 0 to 4294967295");
    no(json!({"seed": 1.5}), "seed must be a whole number");
    no(json!({"seed": true}), "seed must be a whole number");
    no(json!({"steps": 9}), "steps must be 1 to 8");
    no(json!({"steps": 0}), "steps must be 1 to 8");
    let px = "width must be 256 to 1024 px for image on this node";
    no(json!({"width": 1040}), px);
    no(json!({"width": 128}), px);
    let say = |p: Value| checked(p, "segmind-vega-rt").map_err(|e| e.text);
    assert_eq!(say(json!({})).unwrap_err(), "generate needs a prompt");
    assert!(say(json!({"prompt": "  "})).is_err());
    assert!(say(json!({"prompt": "é".repeat(2000)})).is_ok());
    assert!(say(json!({"prompt": "é".repeat(2001)})).is_err());

    let clip = |p| checked(p, "wan2.1-t2v-1.3b").map_err(|e| e.text);
    let a = clip(json!({"prompt": "x", "frames": 20})).unwrap();
    assert_eq!((a.width, a.height, a.frames, a.fps), (480, 272, 17, 16));
    let e = clip(json!({"prompt": "x", "frames": 82})).unwrap_err();
    assert_eq!(e, "frames must be 5 to 81");
    assert!(clip(json!({"prompt": "x", "fps": 31})).is_err());

    let song = |p| checked(p, "acestep-v15-xl-turbo").map_err(|e| e.text);
    assert_eq!(song(json!({"prompt": "x"})).unwrap().seconds, 15.0);
    let e = song(json!({"prompt": "x", "seconds": 61})).unwrap_err();
    assert_eq!(e, "seconds must be 1 to 60");
    assert!(song(json!({"prompt": "x", "lyrics": 5})).is_err());

    let talk = |p| checked(p, "kokoro-82m").map_err(|e| e.text);
    assert_eq!(talk(json!({"prompt": "x"})).unwrap().voice, "af_heart");
    assert!(talk(json!({"prompt": "x", "voice": "../x"})).is_err());
    assert!(talk(json!({"prompt": "x", "voice": "af_"})).is_err());
    let e = talk(json!({"prompt": "x", "speed": 3})).unwrap_err();
    assert_eq!(e, "speed must be 0.5 to 2");
}

#[test]
fn a_picture_to_draw_over_sets_the_size() {
    let l = Settings::default();
    let m = models::find("segmind-vega-rt").unwrap();
    let ask = |p: Value, over| parse(p.as_object().unwrap(), &l, m, Some(over));
    let a = ask(json!({"prompt": "x"}), (4000, 2000)).unwrap();
    assert_eq!((a.width, a.height, a.strength), (1024, 512, 0.6));
    let a = ask(json!({"prompt": "x", "height": 256}), (600, 300)).unwrap();
    assert_eq!((a.width, a.height), (592, 256));
    assert!(ask(json!({"prompt": "x", "strength": 0}), (600, 300)).is_err());
    assert!(ask(json!({"prompt": "x"}), (600, 100)).is_err());
}

#[test]
fn a_request_names_its_task() {
    assert_eq!(task_of(&json!({})).unwrap(), ("image", "image"));
    let audio = json!({"modality": "audio"});
    assert_eq!(task_of(&audio).unwrap(), ("audio", "speech"));
    let e = task_of(&json!({"modality": "audio", "task": "image"})).unwrap_err();
    assert_eq!(e.text, "task for audio must be one of speech, music");
    assert!(task_of(&json!({"modality": "smell"})).is_err());
    assert_eq!(task_of(&json!([])).unwrap_err().text, "send a JSON object");
}

#[tokio::test]
async fn every_task_gives_its_file() {
    let (_home, s) = with(Settings::default());
    let p = json!({"prompt": "a fox", "width": 256, "height": 256, "seed": 9});
    let r = s.generate(&p).await.unwrap();
    assert_eq!(r["mime"], "image/png");
    assert_eq!(
        (&r["model"], &r["seed"]),
        (&json!("segmind-vega-rt"), &json!(9))
    );
    assert_eq!(
        (&r["backend"], &r["strength"]),
        (&json!("cpu"), &Value::Null)
    );
    let file = B64.decode(r["data_b64"].as_str().unwrap()).unwrap();
    assert_eq!(r["bytes"], json!(file.len()));
    assert_eq!(&file[1..4], b"PNG");

    let p = json!({"prompt": "x", "image_b64": "data:image/png;base64,aGk=", "strength": 0.5});
    let r = s.generate(&p).await.unwrap();
    assert_eq!((&r["width"], &r["height"]), (&json!(592), &json!(288)));
    assert_eq!(r["strength"], 0.5);
    assert_eq!(r["load_ms"], 0, "the model was still there");
    let no = json!({"prompt": "x", "image_b64": B64.encode("no")});
    assert_eq!(s.generate(&no).await.unwrap_err().why, Why::Request);
    let no = json!({"prompt": "x", "image_b64": "%%"});
    assert_eq!(
        s.generate(&no).await.unwrap_err().text,
        "image_b64 is not base64"
    );

    let p = json!({"modality": "video", "prompt": "x", "width": 128, "height": 128, "frames": 5,
                   "steps": 1});
    let r = s.generate(&p).await.unwrap();
    assert_eq!(
        (&r["mime"], &r["frames"]),
        (&json!("image/webp"), &json!(5))
    );
    assert_eq!(r["seconds"], 0.31);

    let p = json!({"modality": "audio", "task": "music", "prompt": "x", "seconds": 2});
    let r = s.generate(&p).await.unwrap();
    assert_eq!((&r["sr"], &r["channels"]), (&json!(48000), &json!(2)));
    assert_eq!(r["seconds"], 2.0);

    let p = json!({"modality": "audio", "prompt": "hello"});
    let r = s.generate(&p).await.unwrap();
    assert_eq!(
        (&r["voice"], &r["seconds"]),
        (&json!("af_heart"), &json!(1.5))
    );

    let st = s.status();
    assert_eq!(st["stats"]["generated"], 5);
    assert_eq!(st["stats"]["loads"], 3);
    assert_eq!(st["loaded"]["model"], "acestep-v15-xl-turbo");
    assert_eq!(st["busy"], false);
}

#[test]
fn members_are_asked_one_at_a_time_too() {
    let (_home, s) = with(Settings::default());
    let turn = s.ask_member().unwrap();
    assert_eq!(s.ask_member().unwrap_err().status(), 429);
    drop(turn);
    assert!(s.ask_member().is_ok());
}

#[tokio::test]
async fn one_at_a_time_and_the_next_is_told() {
    let (_home, s) = with(Settings::default());
    let p = json!({"prompt": "x", "steps": 8, "width": 256, "height": 256});
    let (a, b) = tokio::join!(s.generate(&p), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(s.status()["busy"], true);
        s.generate(&p).await
    });
    assert!(a.is_ok());
    let e = b.unwrap_err();
    assert_eq!(
        (e.why, e.status(), e.name()),
        (Why::Busy, 429, "GenerateBusy")
    );
    assert_eq!(s.status()["stats"]["busy"], 1);
}

#[tokio::test]
async fn leaving_or_the_time_limit_stops_it() {
    let (_home, s) = with(Settings {
        timeout_s: 0.1,
        ..Settings::default()
    });
    let p = json!({"prompt": "x", "steps": 8, "width": 256, "height": 256});
    let e = s.generate(&p).await.unwrap_err();
    assert_eq!((e.why, e.status()), (Why::Timeout, 504));

    let (_home, s) = with(Settings::default());
    let left = tokio::time::timeout(Duration::from_millis(30), s.generate(&p)).await;
    assert!(left.is_err());
    // it ends at its next step, long before its eighth
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(s.status()["busy"], false);
    assert_eq!(s.status()["stats"]["generated"], 0);
    assert!(s.generate(&p).await.is_ok());
}

#[tokio::test]
async fn a_failed_generation_says_so_and_the_next_runs() {
    let (_home, s) = with(Settings::default());
    for bad in ["bad", "panic"] {
        let p = json!({"prompt": bad, "steps": 1, "width": 256, "height": 256});
        let e = s.generate(&p).await.unwrap_err();
        assert_eq!((e.why, e.status()), (Why::Failed, 500), "{e}");
    }
    let p = json!({"prompt": "x", "steps": 1, "width": 256, "height": 256});
    assert!(s.generate(&p).await.is_ok());
    assert_eq!(s.status()["stats"]["refused"], 2);
}

#[tokio::test]
async fn the_model_goes_when_idle() {
    let (_home, s) = with(Settings {
        idle_unload_s: 0.1,
        ..Settings::default()
    });
    let p = json!({"prompt": "x", "steps": 1, "width": 256, "height": 256});
    s.generate(&p).await.unwrap();
    assert!(!s.status()["loaded"].is_null());
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(s.status()["loaded"].is_null());
}

#[tokio::test]
async fn memory_is_checked_before_anything_is_loaded() {
    let home = home_with(&ALL);
    let ask = |memory, load| {
        let mut m = machine(home.path());
        m.memory = memory;
        let s = Service::new(Settings::default(), Arc::new(Node), Some(files()), m);
        async move {
            let p = json!({"prompt": "x", "steps": 1});
            let r = s.generate(&p).await;
            assert_eq!(s.status()["stats"]["loads"], load);
            r.map(|_| ()).map_err(|e| (e.status(), e.text))
        }
    };
    let (n, e) = ask(|| Some((gib(4), gib(5))), 0).await.unwrap_err();
    assert!(n == 507 && e.contains("5 GB in all"), "{e}");
    let (n, e) = ask(|| Some((gib(4), gib(64))), 0).await.unwrap_err();
    assert!(n == 507 && e.contains("4.0 GB free now"), "{e}");
    ask(|| None, 1).await.unwrap();
}

#[tokio::test]
async fn what_is_missing_is_named() {
    let home = home_with(&["segmind-vega-rt"]);
    let s = Service::new(
        Settings::default(),
        Arc::new(Node),
        Some(files()),
        machine(home.path()),
    );
    let e = s.pick("music", None).unwrap_err();
    assert_eq!((e.why, e.status()), (Why::Unavailable, 503));
    assert!(e.text.ends_with("(brahma models add music)"), "{e}");
    let e = s.pick("speech", None).unwrap_err();
    assert!(e.text.ends_with("(brahma models add tts)"), "{e}");
    assert_eq!(s.pick("image", None).unwrap().id, "segmind-vega-rt");
    let e = s
        .pick("image", Some(&json!("wan2.1-t2v-1.3b")))
        .unwrap_err();
    assert_eq!(e.why, Why::Request);
    let e = s
        .pick("image", Some(&json!("flux1-schnell-q4")))
        .unwrap_err();
    assert_eq!(e.why, Why::Unavailable);

    let all = s.entries();
    assert_eq!(all.len(), MODELS.len());
    let of = |id: &str| all.iter().find(|e| e["id"] == id).unwrap();
    assert_eq!(of("segmind-vega-rt")["available"], true);
    assert_eq!(of("segmind-vega-rt")["default_for_task"], true);
    let why = &of("flux1-schnell-q4")["why_not"];
    assert_eq!(why, "not installed (brahma models add image)");
}

#[tokio::test]
async fn off_is_off_and_only_trusted_is_announced() {
    let of = |service| {
        with(Settings {
            service,
            ..Settings::default()
        })
    };
    let (_home, s) = of(Mode::Off);
    let e = s.generate(&json!({"prompt": "x"})).await.unwrap_err();
    assert_eq!((e.why, e.status()), (Why::Off, 403));
    assert!(s.telemetry().is_null());
    assert!(s.entries().iter().all(|e| e["available"] == false));
    let (_home, s) = of(Mode::Local);
    assert!(s.telemetry().is_null());
    let (_home, s) = of(Mode::Trusted);
    let t = s.telemetry();
    assert_eq!(t["tasks"], json!(["image", "video", "speech", "music"]));
}

#[test]
fn settings_come_as_json() {
    let s: Settings = serde_json::from_str(r#"{"service": "off", "threads": 3}"#).unwrap();
    assert_eq!((s.service, s.threads, s.image_max_px), (Mode::Off, 3, 1024));
    assert!(serde_json::from_str::<Settings>(r#"{"device": "tpu"}"#).is_err());
    assert!(serde_json::from_str::<Settings>(r#"{"nothing": 1}"#).is_err());
}

/// The GPU each setting takes, and the picture model that comes first there.
#[test]
fn a_gpu_gets_flux_and_the_processor_the_lighter_model() {
    let gpu = |api: &str, integrated| {
        let mut d = DeviceInfo::default();
        (d.api, d.integrated) = (api.into(), integrated);
        d
    };
    let first = |device, all: &[DeviceInfo]| {
        let at = placed(device, all).0;
        (at.api.clone(), ranked("image", &at)[0].id)
    };
    let (flux, vega) = ("flux1-schnell-q4", "segmind-vega-rt");
    let two = [gpu("metal", true), gpu("cuda", false)];
    assert_eq!(first(Use::Auto, &two), ("cuda".into(), flux));
    assert_eq!(first(Use::Auto, &two[..1]), ("metal".into(), flux));
    assert_eq!(first(Use::Cpu, &two), ("cpu".into(), vega));
    let other = [gpu("vulkan", false)];
    assert_eq!(first(Use::Auto, &other), ("cpu".into(), vega));
    assert_eq!(first(Use::Gpu, &other), ("vulkan".into(), flux));
}
