// SPDX-License-Identifier: AGPL-3.0-only
//! The camera in the senses host: brahma-vision's eyes (native/vision) behind the host's `Plugin`,
//! with this machine's camera, the models under BRAHMA_HOME and the switch in Settings. And the
//! camera's commands, which `brahma senses eyes` runs (brahma/senses/eyes_cli.py):
//!
//! ```text
//! brahma-expertd eyes doctor [--camera]
//! brahma-expertd eyes look [--find WORDS | --read-text] [--image FILE] [--parts PART...]
//!                          [--repeat N] [--json] [--save-jpeg FILE]
//! brahma-expertd eyes watch [--seconds N] [--fps N] [--text]
//! ```
//!
//! A command opens the camera for itself, in its own process.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use brahma_vision::camera::Camera;
use brahma_vision::eyes::{Eyes, Pictures, Setup};
use brahma_vision::models::{self, Local};
use brahma_vision::{webcam, Rgb};
use serde_json::{json, Map, Value};

use super::part_on;
use super::plugin::{Emit, OpError, Plugin};

const USAGE: &str = "usage: brahma-expertd eyes doctor [--camera]
       brahma-expertd eyes look [--find WORDS | --read-text] [--image FILE] [--parts PART...]
                                [--repeat N] [--json] [--save-jpeg FILE]
       brahma-expertd eyes watch [--seconds N] [--fps N] [--text]";
/// The longest `doctor` waits for the GPU.
const GPU_WAIT: Duration = Duration::from_secs(600);
const PARTS: [&str; 5] = ["objects", "people", "hands", "text", "depth"];
/// More than any camera or phone photo; a larger one is refused before this by its header.
const MOST_PIXELS: usize = 64_000_000;

fn size(data: &[u8]) -> Result<(usize, usize), String> {
    let (w, h, _) = brahma_media::image::size(data).map_err(|e| e.to_string())?;
    Ok((w, h))
}

pub(super) fn decode(data: &[u8]) -> Result<Rgb, String> {
    let (img, _) = brahma_media::image::decode(data, MOST_PIXELS).map_err(|e| e.to_string())?;
    Ok(img)
}

/// `need_page`: the camera opens only while a chat page wants it. A command does without.
fn open(home: &Path, need_page: bool, tell: Box<dyn Fn(&Value) + Send + Sync>) -> Arc<Eyes> {
    let number = std::env::var("BRAHMA_EYES_CAMERA")
        .ok()
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or(0);
    let settings = home.to_owned();
    let models = home.join("models").join("vision-perception");
    Eyes::new(Setup {
        models: Arc::new(Local::new(models)),
        camera: Camera::new(number, Box::new(webcam::open), decode),
        pictures: Pictures { size, decode },
        allowed: Box::new(move || part_on(&settings, "vision")),
        need_page,
        tell,
    })
}

pub struct EyesPlugin(Arc<Eyes>);

impl EyesPlugin {
    pub fn new(home: &Path, emit: Emit) -> EyesPlugin {
        let eyes = open(home, true, Box::new(move |event| emit(event.clone())));
        if let Err(e) = eyes.start() {
            // without the thread that closes it, the camera must not open
            log::error!("the camera is unavailable: {e}");
            eyes.stop();
        }
        EyesPlugin(eyes)
    }
}

impl Plugin for EyesPlugin {
    fn name(&self) -> &str {
        "eyes"
    }

    fn handle(&self, op: &str, args: Value) -> Result<Value, OpError> {
        let answer = self.0.handle(op, &args);
        match answer["error"].as_str() {
            Some(code) => Err(OpError::new(code, answer["message"].as_str().unwrap_or(""))),
            None => Ok(answer),
        }
    }

    fn stop(&self) {
        self.0.stop();
    }
}

// -- the commands -------------------------------------------------------------------------------

/// Flags read in order, each with what follows it.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    camera: bool,
    find: Option<String>,
    read_text: bool,
    image: Option<PathBuf>,
    parts: Vec<String>,
    repeat: usize,
    json: bool,
    save: Option<PathBuf>,
    seconds: f64,
    fps: f64,
    text: bool,
}

fn asked(args: &[String]) -> Result<Asked, String> {
    let mut a = Asked {
        repeat: 1,
        fps: 4.0,
        ..Asked::default()
    };
    let mut args = args.iter().peekable();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        let number = |v: &String| {
            v.parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n >= 0.0)
                .ok_or(format!("{flag} needs a number, not {v:?}"))
        };
        match flag.as_str() {
            "--camera" => a.camera = true,
            "--find" => a.find = Some(value()?.clone()),
            "--read-text" => a.read_text = true,
            "--image" => a.image = Some(value()?.into()),
            "--repeat" => a.repeat = (number(value()?)? as usize).max(1),
            "--json" => a.json = true,
            "--save-jpeg" => a.save = Some(value()?.into()),
            "--seconds" => a.seconds = number(value()?)?,
            "--fps" => a.fps = number(value()?)?,
            "--text" => a.text = true,
            "--parts" => {
                while let Some(p) = args.next_if(|p| !p.starts_with("--")) {
                    if !PARTS.contains(&p.as_str()) {
                        return Err(format!("--parts takes {}, not {p:?}", PARTS.join(", ")));
                    }
                    a.parts.push(p.clone());
                }
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(a)
}

/// `brahma-expertd eyes ...`. Returns the exit code.
pub fn cli(args: &[String]) -> i32 {
    let (name, rest) = args
        .split_first()
        .map_or(("", args), |(n, rest)| (n.as_str(), rest));
    let run = match name {
        "doctor" => doctor,
        "look" => look,
        "watch" => watch,
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    let a = match asked(rest) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("brahma-expertd: eyes: {e}\n{USAGE}");
            return 2;
        }
    };
    let eyes = open(
        &brahma_senses::models::brahma_home(),
        false,
        Box::new(|_| {}),
    );
    let done = run(&eyes, &a);
    eyes.stop();
    done.unwrap_or_else(|e| {
        eprintln!("{e}");
        1
    })
}

/// An operation's answer, or its refusal in words.
fn ask(eyes: &Arc<Eyes>, op: &str, args: &Value) -> Result<Value, String> {
    let answer = eyes.handle(op, args);
    match answer.get("error") {
        Some(e) => Err(format!(
            "error: {}",
            answer["message"].as_str().unwrap_or(&e.to_string())
        )),
        None => Ok(answer),
    }
}

/// Loads every model, times it, and opens the camera once if asked to.
fn doctor(eyes: &Arc<Eyes>, a: &Asked) -> Result<i32, String> {
    let mut bad = false;
    if a.camera {
        let t = Instant::now();
        match eyes.camera().read(0.0, Duration::from_secs(5)) {
            Ok(f) => println!(
                "camera: ok {}x{} in {} ms (closed again)",
                f.img.width,
                f.img.height,
                t.elapsed().as_millis()
            ),
            Err(e) => {
                bad = true;
                println!("camera: FAILED {e}");
            }
        }
        eyes.camera().close();
    } else {
        println!("camera: not checked (add --camera to open it once)");
    }
    let files = ask(eyes, "status", &json!({}))?["files"].take();
    let absent = |key: &str| models::EXTRA.contains(&key) && files[key]["installed"] == false;
    let (absent, here): (Vec<_>, Vec<_>) = models::keys().into_iter().partition(|k| absent(k));
    for name in absent {
        println!("  {name:<10} not added (brahma models add vision-perception)");
    }
    let all = json!({"parts": here});
    let warmed = ask(eyes, "warm", &all)?;
    for (name, v) in warmed["warmed"].as_object().unwrap_or(&Map::new()) {
        if v["ok"] == true {
            println!(
                "  {name:<10} ok  load {} ms, first call {} ms",
                v["load_ms"], v["ms"]
            );
        } else {
            bad = true;
            println!("  {name:<10} FAILED  {}", v["error"].as_str().unwrap_or(""));
        }
    }
    on_gpu(eyes, &all)?;
    Ok(bad.into())
}

/// Lets each model that may move to Apple's GPU have its trial, and prints how it went.
fn on_gpu(eyes: &Arc<Eyes>, all: &Value) -> Result<(), String> {
    // the trial starts at a model's second picture
    ask(eyes, "warm", all)?;
    let start = Instant::now();
    let models = loop {
        let models = ask(eyes, "status", &json!({}))?["models"].take();
        let waits = |m: &Map<_, Value>| m.values().any(|v| v["runs"]["on"] == "trying");
        if !models.as_object().is_some_and(waits) || start.elapsed() > GPU_WAIT {
            break models;
        }
        if start.elapsed() < Duration::from_millis(300) {
            println!("trying the GPU (the first time takes a minute or more)");
        }
        std::thread::sleep(Duration::from_millis(300));
    };
    for (name, v) in models.as_object().unwrap_or(&Map::new()) {
        let r = &v["runs"];
        let why = r["note"].as_str();
        match (r["on"].as_str(), why) {
            (Some("gpu"), _) => println!(
                "  {name:<10} on the GPU: {} ms a picture, against {} ms on the CPU",
                r["gpu_ms"], r["cpu_ms"]
            ),
            (Some("trying"), _) => println!("  {name:<10} the GPU is still not ready"),
            (_, Some(why)) => println!("  {name:<10} on the CPU: {} ms. {why}", r["cpu_ms"]),
            _ => {}
        }
    }
    Ok(())
}

fn look(eyes: &Arc<Eyes>, a: &Asked) -> Result<i32, String> {
    let mut args = json!({"include_image": a.save.is_some()});
    if let Some(path) = &a.image {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        args["image_jpeg_b64"] = STANDARD.encode(data).into();
    } else {
        eprintln!("camera: on for this command");
    }
    if !a.parts.is_empty() {
        args["parts"] = json!(a.parts);
    }
    let op = match &a.find {
        Some(words) => {
            args["query"] = words.as_str().into();
            "find"
        }
        None if a.read_text => "read_text",
        None => "look",
    };
    let start = Instant::now();
    let mut r = Value::Null;
    for i in 1..=a.repeat {
        let t = Instant::now();
        r = ask(eyes, op, &args)?;
        if a.repeat > 1 {
            eprintln!("run {i}: {} ms", t.elapsed().as_millis());
        }
    }
    let picture = r.as_object_mut().and_then(|r| r.remove("image_jpeg_b64"));
    if let (Some(path), Some(b64)) = (&a.save, picture.as_ref().and_then(Value::as_str)) {
        let data = STANDARD.decode(b64).map_err(|e| e.to_string())?;
        std::fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if a.json {
        println!("{r:#}");
    } else {
        println!("{}", r["text"].as_str().unwrap_or(""));
        eprintln!(
            "\n[{op}: {} ms; the first run includes loading the models; {:.1} s in all]",
            r["ms"]["total"],
            start.elapsed().as_secs_f64()
        );
    }
    // a part that could not be checked is an answer that is missing, not an empty one
    let failed = r["report"]["model_errors"].is_object();
    Ok(failed.into())
}

/// The watcher's events, one JSON object per line, until the time is up or Ctrl-C.
fn watch(eyes: &Arc<Eyes>, a: &Asked) -> Result<i32, String> {
    let config = json!({"config": {"text": a.text, "fps": a.fps}});
    ask(eyes, "watch_start", &config)?;
    eprintln!("camera: on while watching (Ctrl-C to stop)");
    let start = Instant::now();
    let mut since = json!(0);
    while a.seconds == 0.0 || start.elapsed().as_secs_f64() < a.seconds {
        let r = ask(eyes, "events", &json!({"since": since, "wait_s": 2}))?;
        for e in r["events"].as_array().into_iter().flatten() {
            println!("{e}");
            if e["type"] == "status" && e["state"] == "stopped" {
                return Ok(1); // the camera went away
            }
        }
        since = r["cursor"].clone();
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<Asked, String> {
        asked(&line.split(' ').map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn options_are_read_and_wrong_ones_refused() {
        let a = read("--image a.jpg --parts people hands --json --repeat 0").unwrap();
        assert_eq!(a.image, Some("a.jpg".into()));
        assert_eq!(a.parts, ["people", "hands"]);
        assert!(a.json && a.repeat == 1);
        let refused = |line| read(line).unwrap_err();
        assert!(refused("--parts faces").contains("objects, people"));
        assert_eq!(refused("--find"), "--find needs a value");
        assert!(refused("--seconds long").contains("needs a number"));
        assert_eq!(refused("--loud"), "unknown option --loud");
    }

    #[test]
    fn the_plugin_refuses_with_a_code_while_no_page_is_open() {
        let home = tempfile::tempdir().unwrap();
        let p = EyesPlugin::new(home.path(), Arc::new(|_| {}));
        assert_eq!(p.name(), "eyes");
        let e = p.handle("look", json!({})).unwrap_err();
        assert_eq!(e.code, "camera_off");
        assert!(e.message.contains("no chat page is open"), "{}", e.message);
        let st = p.handle("status", json!({})).unwrap();
        assert_eq!(st["camera_live"], false, "{st}");
        assert_eq!(p.handle("dance", json!({})).unwrap_err().code, "unknown_op");
        p.stop();
    }
}
