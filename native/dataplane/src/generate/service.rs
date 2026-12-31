// SPDX-License-Identifier: AGPL-3.0-only
//! The node's generation service: checks a request against the node's limits, picks the model, keeps
//! one model in memory at a time and lets it go when idle, runs one generation at a time, and hands
//! out the file. Whatever it refuses, it refuses with the reason in words.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use brahma_generate::ace::{Ace, MusicJob, Sound};
use brahma_generate::flux::Flux;
use brahma_generate::vega::Vega;
use brahma_generate::wan::{VideoJob, Wan};
use brahma_generate::{webp, Error, Image, ImageJob, Run};
use brahma_ggml_sys::backend::{devices, find as open_spec, Device, DeviceInfo};
use brahma_media::extract::Extractor;
use brahma_media::image::fit;
use brahma_media::Rgb;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::encode;
use super::models::{self, Model, Net, KIND, MODALITIES, MODELS, TASKS};
use crate::chatapi::senses::NodeAsk;
use crate::chats::default_home;

pub const MAX_PROMPT: usize = 2000;
pub const MAX_LYRICS: usize = 2000;
/// The largest picture to draw over: bytes of its file, and pixels.
pub const MAX_INPUT_BYTES: usize = 12 << 20;
const MAX_INPUT_PIXELS: usize = 4096 * 4096;
/// Its longest side once decoded.
const INPUT_SIDE: usize = 4096;
/// The quality of a clip's frames.
const CLIP_QUALITY: f32 = 80.0;
const GIB: f64 = (1u64 << 30) as f64;

/// Why a request got nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// the request is wrong, or was cancelled
    Request,
    Off,
    Busy,
    Unavailable,
    Timeout,
    NoMemory,
    Failed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub why: Why,
    pub text: String,
}

impl Refusal {
    pub fn new(why: Why, text: impl Into<String>) -> Refusal {
        Refusal {
            why,
            text: text.into(),
        }
    }

    pub fn status(&self) -> u16 {
        self.names().0
    }

    /// The kind of refusal as the API names it.
    pub fn name(&self) -> &'static str {
        self.names().1
    }

    fn names(&self) -> (u16, &'static str) {
        match self.why {
            Why::Request => (400, "GenerateError"),
            Why::Off => (403, "GenerateOff"),
            Why::Busy => (429, "GenerateBusy"),
            Why::Failed => (500, "GenerateFailed"),
            Why::Unavailable => (503, "GenerateUnavailable"),
            Why::Timeout => (504, "GenerateTimeout"),
            Why::NoMemory => (507, "GenerateNoMemory"),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

pub type Result<T> = std::result::Result<T, Refusal>;

fn bad(text: impl Into<String>) -> Refusal {
    Refusal::new(Why::Request, text)
}

/// Who may have this node generate: nobody, this machine, or also the members it trusts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Off,
    Local,
    Trusted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Use {
    Auto,
    Cpu,
    Gpu,
}

/// The node's settings (config.json, brahma/config.py), as `--generate` hands them over.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub service: Mode,
    pub device: Use,
    pub image_max_px: i64,
    pub image_max_steps: i64,
    pub video_max_px: i64,
    pub video_max_frames: i64,
    pub video_max_steps: i64,
    pub audio_max_s: f64,
    pub concurrency: usize,
    pub timeout_s: f64,
    pub idle_unload_s: f64,
    /// 0: every core but one
    pub threads: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            service: Mode::Local,
            device: Use::Auto,
            image_max_px: 1024,
            image_max_steps: 8,
            video_max_px: 832,
            video_max_frames: 81,
            video_max_steps: 50,
            audio_max_s: 60.0,
            concurrency: 1,
            timeout_s: 3600.0,
            idle_unload_s: 600.0,
            threads: 0,
        }
    }
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Local => "local",
            Mode::Trusted => "trusted",
        }
    }
}

/// What a model runs on.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    /// metal, cuda, rocm, vulkan or cpu
    pub api: String,
    /// as ggml-sys' `find` takes it
    spec: String,
    /// shares the machine's memory
    shared: bool,
}

impl Place {
    fn cpu() -> Place {
        Place {
            api: "cpu".into(),
            spec: "ggml-cpu".into(),
            shared: true,
        }
    }

    fn of(d: &DeviceInfo) -> Place {
        Place {
            api: d.api.clone(),
            spec: format!("{}:{}", d.api, d.index),
            shared: d.integrated || d.api == "metal",
        }
    }
}

/// What the models run on, and the GPU's name. Metal, CUDA and ROCm are used unasked, Vulkan only
/// with generate_device = gpu; a GPU that computes on its own comes before one that shares the
/// processor's memory.
fn placed(device: Use, all: &[DeviceInfo]) -> (Place, Option<String>) {
    let apis: &[&str] = match device {
        Use::Cpu => &[],
        Use::Auto => &["metal", "cuda", "rocm"],
        Use::Gpu => &["metal", "cuda", "rocm", "vulkan"],
    };
    let rank = |d: &&DeviceInfo| (d.integrated, apis.iter().position(|a| *a == d.api));
    let of = all.iter().filter(|d| apis.contains(&&*d.api));
    match of.min_by_key(rank) {
        Some(d) => (Place::of(d), Some(d.description.clone())),
        None => (Place::cpu(), None),
    }
}

/// The models of a task, the one to use first: on the CPU the lighter picture model goes first.
fn ranked(task: &str, on: &Place) -> Vec<&'static Model> {
    let mut v: Vec<_> = models::of(task).collect();
    if on.api == "cpu" {
        v.sort_by(|a, b| a.weights_gb[1].total_cmp(&b.weights_gb[1]));
    }
    v
}

/// The model of a task to install on this machine.
pub fn best(task: &str) -> Option<&'static Model> {
    ranked(task, &placed(Use::Auto, &devices()).0)
        .first()
        .copied()
}

/// What a request asks for, checked.
#[derive(Clone, Debug)]
pub struct Ask {
    pub model: &'static Model,
    pub prompt: String,
    pub seed: u32,
    pub steps: usize,
    pub width: usize,
    pub height: usize,
    pub strength: f64,
    pub frames: usize,
    pub fps: usize,
    pub seconds: f64,
    pub lyrics: String,
    pub voice: String,
    pub speed: f64,
}

/// What a model made.
pub enum Made {
    Picture(Image),
    Clip(Vec<Image>),
    Sound(Sound),
}

/// A model in memory.
pub trait Pipe: Send {
    fn run(
        &self,
        ask: &Ask,
        over: Option<Image>,
        run: &mut Run,
    ) -> std::result::Result<Made, Error>;
}

type Loader =
    Box<dyn Fn(&Model, &Path, &Place) -> std::result::Result<Box<dyn Pipe>, Error> + Send + Sync>;

enum Weights {
    Flux(Flux),
    Vega(Vega),
    Wan(Wan),
    Ace(Ace),
}

/// The models themselves (brahma-generate) on a device.
struct Real {
    weights: Weights,
    dev: Device,
}

impl Real {
    fn load(m: &Model, dir: &Path, at: &Place, threads: usize) -> std::result::Result<Real, Error> {
        let info = open_spec(&at.spec).map_err(Error::Failed)?;
        let dev = Device::open(info).map_err(Error::Failed)?;
        dev.set_threads(threads);
        let weights = match m.net {
            Net::Flux => Weights::Flux(Flux::load(&dev, dir, threads)?),
            Net::Vega => Weights::Vega(Vega::load(&dev, dir, threads)?),
            Net::Wan => Weights::Wan(Wan::load(&dev, dir, threads)?),
            Net::Ace => Weights::Ace(Ace::load(&dev, dir, threads)?),
            Net::Kokoro => return Err(Error::Failed(format!("{} runs in the node", m.name))),
        };
        Ok(Real { weights, dev })
    }
}

impl Pipe for Real {
    fn run(
        &self,
        ask: &Ask,
        over: Option<Image>,
        run: &mut Run,
    ) -> std::result::Result<Made, Error> {
        let (prompt, steps, seed) = (ask.prompt.clone(), ask.steps, ask.seed);
        let (width, height) = (ask.width, ask.height);
        let picture = |prompt| ImageJob {
            prompt,
            width,
            height,
            steps,
            seed,
            redraw: over.map(|i| (i, ask.strength as f32)),
        };
        Ok(match &self.weights {
            Weights::Flux(m) => Made::Picture(m.image(&self.dev, &picture(prompt), run)?),
            Weights::Vega(m) => Made::Picture(m.image(&self.dev, &picture(prompt), run)?),
            Weights::Wan(m) => {
                let job = VideoJob {
                    prompt,
                    width,
                    height,
                    frames: ask.frames,
                    steps,
                    seed,
                };
                Made::Clip(m.video(&self.dev, &job, run)?)
            }
            Weights::Ace(m) => {
                let job = MusicJob {
                    prompt,
                    lyrics: ask.lyrics.clone(),
                    seconds: ask.seconds as f32,
                    steps,
                    seed,
                };
                Made::Sound(m.music(&self.dev, &job, run)?)
            }
        })
    }
}

struct Loaded {
    model: &'static Model,
    at: Place,
    pipe: Box<dyn Pipe>,
}

#[derive(Default)]
struct Stats {
    generated: AtomicU64,
    refused: AtomicU64,
    busy: AtomicU64,
    loads: AtomicU64,
    last_ms: AtomicU64,
}

/// What the service reads of the machine; the tests bring their own.
pub struct Machine {
    pub home: PathBuf,
    /// (available, total) bytes
    pub memory: fn() -> Option<(u64, u64)>,
    pub load: Option<Loader>,
    pub devices: fn() -> Vec<DeviceInfo>,
}

impl Default for Machine {
    fn default() -> Machine {
        Machine {
            home: default_home(),
            memory: crate::sysmem::memory,
            load: None,
            devices,
        }
    }
}

pub struct Service {
    pub limits: Settings,
    machine: Machine,
    node: Arc<dyn NodeAsk>,
    files: Option<Arc<Extractor>>,
    place: OnceLock<(Place, Option<String>)>,
    /// how many requests may run or wait
    admit: Arc<tokio::sync::Semaphore>,
    /// the same for requests that a trusted member does for this node
    asking: tokio::sync::Semaphore,
    /// the model in memory; held while it generates
    loaded: Mutex<Option<Loaded>>,
    /// the same model's name, for whoever must not wait
    shown: Mutex<Option<(&'static Model, Place)>>,
    running: AtomicBool,
    /// counts generations, for the idle timer
    turn: AtomicU64,
    stats: Stats,
}

/// Stops a generation when whoever asked for it is gone.
struct Leave(Arc<AtomicBool>);

impl Drop for Leave {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

fn whole(p: &Map<String, Value>, k: &str) -> Result<Option<i64>> {
    let v = match p.get(k) {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let f = v.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9e15);
    f.map(|f| Some(f as i64))
        .ok_or_else(|| bad(format!("{k} must be a whole number")))
}

fn number(p: &Map<String, Value>, k: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = match p.get(k) {
        None | Some(Value::Null) => Some(default),
        Some(v) => v.as_f64(),
    };
    v.filter(|v| (lo..=hi).contains(v))
        .ok_or_else(|| bad(format!("{k} must be {lo} to {hi}")))
}

fn text<'a>(p: &'a Map<String, Value>, k: &str) -> Option<&'a Value> {
    p.get(k).filter(|v| !v.is_null() && *v != "")
}

/// The modality and the task a request names.
pub fn task_of(p: &Value) -> Result<(&'static str, &'static str)> {
    let p = p.as_object().ok_or_else(|| bad("send a JSON object"))?;
    let named = |k| text(p, k).map(|v| v.as_str().unwrap_or("?"));
    let modality = named("modality").unwrap_or("image");
    if !MODALITIES.contains(&modality) {
        let all = MODALITIES.join(", ");
        return Err(bad(format!("modality must be one of {all}")));
    }
    let of: Vec<_> = TASKS.iter().filter(|t| t.1 == modality).collect();
    let task = named("task").unwrap_or(of[0].0);
    match of.iter().find(|t| t.0 == task) {
        Some(t) => Ok((t.1, t.0)),
        None => {
            let all: Vec<_> = of.iter().map(|t| t.0).collect();
            let all = all.join(", ");
            Err(bad(format!("task for {modality} must be one of {all}")))
        }
    }
}

/// The file of the picture to draw over.
fn input(p: &Map<String, Value>) -> Result<Option<Vec<u8>>> {
    let Some(v) = text(p, "image_b64") else {
        return Ok(None);
    };
    let s = v
        .as_str()
        .filter(|s| s.len() <= MAX_INPUT_BYTES * 4 / 3 + 64);
    let s = s.ok_or_else(|| {
        let mb = MAX_INPUT_BYTES >> 20;
        bad(format!("the input image is over {mb} MB"))
    })?;
    let s = match s.strip_prefix("data:") {
        Some(rest) => rest.split_once(',').map_or(rest, |x| x.1),
        None => s,
    };
    let data = B64.decode(s).map_err(|_| bad("image_b64 is not base64"))?;
    Ok(Some(data))
}

/// A request checked against the node's limits. `over` is the size of the picture to draw over.
pub fn parse(
    p: &Map<String, Value>,
    limits: &Settings,
    model: &'static Model,
    over: Option<(usize, usize)>,
) -> Result<Ask> {
    let speech = model.task == "speech";
    let prompt = p.get("prompt").and_then(Value::as_str).unwrap_or("").trim();
    if prompt.is_empty() {
        let what = if speech {
            " (the text to read aloud)"
        } else {
            ""
        };
        return Err(bad(format!("generate needs a prompt{what}")));
    }
    if prompt.chars().count() > MAX_PROMPT {
        return Err(bad(format!("the prompt is over {MAX_PROMPT} characters")));
    }
    let seed = match whole(p, "seed")? {
        None => rand::random(),
        Some(s) => u32::try_from(s).map_err(|_| bad("seed must be 0 to 4294967295"))?,
    };
    let mut ask = Ask {
        model,
        prompt: prompt.into(),
        seed,
        steps: 1,
        width: 0,
        height: 0,
        strength: 0.6,
        frames: 0,
        fps: models::FPS,
        seconds: 0.0,
        lyrics: String::new(),
        voice: models::VOICE.into(),
        speed: 1.0,
    };
    let modality = model.modality();
    let most = model.max_steps as i64;
    let cap = match modality {
        "image" => limits.image_max_steps.min(most),
        "video" => limits.video_max_steps.min(most),
        _ => most,
    };
    if modality != "audio" {
        let (least, cap) = match modality {
            "image" => (256, limits.image_max_px),
            _ => (128, limits.video_max_px),
        };
        let mut size = (model.size.0 as i64, model.size.1 as i64);
        size = (size.0.min(cap), size.1.min(cap));
        if let Some((w, h)) = over {
            // the picture's own size, within the node's
            let s = (cap as f64 / w.max(h) as f64).min(1.0);
            let of = |v: usize| (v as f64 * s).round_ties_even() as i64;
            size = (of(w), of(h));
            ask.strength = number(p, "strength", 0.6, 0.05, 1.0)?;
        }
        let side = |k: &str, default: i64| {
            let v = whole(p, k)?.unwrap_or(default);
            if v < least || v > cap {
                let m = format!("{k} must be {least} to {cap} px for {modality} on this node");
                return Err(bad(m));
            }
            Ok(v as usize / 16 * 16)
        };
        ask.width = side("width", size.0)?;
        ask.height = side("height", size.1)?;
    }
    let steps = whole(p, "steps")?.unwrap_or(cap.min(model.steps as i64));
    if steps < 1 || steps > cap {
        return Err(bad(format!("steps must be 1 to {cap}")));
    }
    ask.steps = steps as usize;
    match model.task {
        "video" => {
            let cap = limits.video_max_frames;
            let f = whole(p, "frames")?.unwrap_or(cap.min(models::FRAMES as i64));
            if f < 5 || f > cap {
                return Err(bad(format!("frames must be 5 to {cap}")));
            }
            ask.frames = (f as usize - 1) / 4 * 4 + 1; // the model makes them in fours
            let fps = whole(p, "fps")?.unwrap_or(models::FPS as i64);
            if !(4..=30).contains(&fps) {
                return Err(bad("fps must be 4 to 30"));
            }
            ask.fps = fps as usize;
        }
        "music" => {
            let cap = limits.audio_max_s;
            ask.seconds = number(p, "seconds", models::SECONDS.min(cap), 1.0, cap)?;
            let lyrics = match text(p, "lyrics") {
                None => Some(""),
                Some(v) => v.as_str().filter(|s| s.chars().count() <= MAX_LYRICS),
            };
            let lyrics = lyrics.ok_or_else(|| {
                bad(format!(
                    "lyrics must be text of at most {MAX_LYRICS} characters"
                ))
            })?;
            ask.lyrics = lyrics.into();
        }
        "speech" => {
            if let Some(v) = text(p, "voice") {
                let v = v.as_str().unwrap_or("");
                let small = |s: &str| s.bytes().all(|b| b.is_ascii_lowercase());
                let ok = v
                    .split_once('_')
                    .is_some_and(|(a, b)| a.len() == 2 && small(a) && !b.is_empty() && small(b));
                if !ok {
                    return Err(bad("voice must look like af_heart"));
                }
                ask.voice = v.into();
            }
            ask.speed = number(p, "speed", 1.0, 0.5, 2.0)?;
        }
        _ => {}
    }
    Ok(ask)
}

/// GB one request needs besides the model, from measured peaks (docs/generation.md).
fn working_gb(a: &Ask, at: &Place) -> f64 {
    let mp = (a.width * a.height) as f64 / 1048576.0;
    let cpu = at.api == "cpu";
    match a.model.net {
        Net::Flux => 1.0 + 6.0 * mp,
        Net::Vega if cpu => 1.0 + 6.0 * mp,
        Net::Vega => 1.0 + 9.5 * mp,
        Net::Wan => {
            let tokens = ((a.frames - 1) / 4 + 1) * (a.width / 16) * (a.height / 16);
            2.0 + 4.0 * tokens as f64 / 10_000.0
        }
        Net::Ace => 1.0 + 0.08 * a.seconds,
        Net::Kokoro => 0.3,
    }
}

impl Model {
    fn gb(&self, at: &Place) -> f64 {
        self.weights_gb[usize::from(at.api == "cpu")]
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn stopped(e: Error) -> Refusal {
    let why = match e {
        Error::Cancelled => Why::Request,
        Error::Timeout => Why::Timeout,
        Error::BadOutput(_) | Error::Failed(_) => Why::Failed,
    };
    Refusal::new(why, e.to_string())
}

impl Service {
    fn busy(&self, doing: &str) -> Refusal {
        let n = self.limits.concurrency.max(1);
        let m = format!("this node is already {doing} ({n} at a time); try again shortly");
        Refusal::new(Why::Busy, m)
    }

    /// Leave to pass a request to a member; hold it until the answer is dealt with.
    pub fn ask_member(&self) -> Result<tokio::sync::SemaphorePermit<'_>> {
        self.asking
            .try_acquire()
            .map_err(|_| self.busy("waiting for a member"))
    }

    /// `files` decodes the pictures to draw over; None refuses them.
    pub fn new(
        limits: Settings,
        node: Arc<dyn NodeAsk>,
        files: Option<Arc<Extractor>>,
        machine: Machine,
    ) -> Arc<Service> {
        let n = limits.concurrency.max(1);
        Arc::new(Service {
            limits,
            machine,
            node,
            files,
            place: OnceLock::new(),
            admit: Arc::new(tokio::sync::Semaphore::new(n)),
            asking: tokio::sync::Semaphore::new(n),
            loaded: Mutex::new(None),
            shown: Mutex::new(None),
            running: AtomicBool::new(false),
            turn: AtomicU64::new(0),
            stats: Stats::default(),
        })
    }

    /// A generation runs, for this computer or a linked one.
    pub fn working(&self) -> bool {
        self.admit.available_permits() < self.limits.concurrency.max(1)
    }

    pub fn mode(&self) -> Mode {
        self.limits.service
    }

    fn place(&self) -> &(Place, Option<String>) {
        let device = self.limits.device;
        self.place.get_or_init(|| match device {
            Use::Cpu => (Place::cpu(), None), // without asking the drivers
            _ => placed(device, &(self.machine.devices)()),
        })
    }

    fn at(&self, m: &Model) -> Place {
        match m.net {
            Net::Kokoro => Place::cpu(),
            _ => self.place().0.clone(),
        }
    }

    /// The model a request runs on: the one it names, else the first installed one of its task.
    pub fn pick(&self, task: &str, wanted: Option<&Value>) -> Result<&'static Model> {
        if self.mode() == Mode::Off {
            let m = "generation is off on this node (generate_service = off)";
            return Err(Refusal::new(Why::Off, m));
        }
        let all = ranked(task, &self.place().0);
        let of = match wanted.filter(|v| !v.is_null()) {
            None => all,
            Some(w) => match all.iter().find(|m| w == m.id) {
                Some(m) => vec![*m],
                None => {
                    let ids: Vec<_> = all.iter().map(|m| m.id).collect();
                    let ids = ids.join(", ");
                    return Err(bad(format!("{w} is not a {task} model ({ids})")));
                }
            },
        };
        if let Some(m) = of.iter().find(|m| m.installed(&self.machine.home)) {
            return Ok(m);
        }
        let names: Vec<_> = of.iter().map(|m| m.name).collect();
        Err(Refusal::new(
            Why::Unavailable,
            format!(
                "no {task} model this node can run: {} not installed ({})",
                match names[..] {
                    [one] => format!("{one} is"),
                    _ => format!("{} are", names.join(" and ")),
                },
                match of[0].net {
                    Net::Kokoro => of[0].command(),
                    _ => format!("brahma models add {task}"),
                }
            ),
        ))
    }

    pub fn why_not(&self, task: &str) -> Option<String> {
        self.pick(task, None).err().map(|e| e.text)
    }

    pub fn status(&self) -> Value {
        let (at, gpu) = self.place();
        let l = &self.limits;
        let s = &self.stats;
        let n = |a: &AtomicU64| a.load(Relaxed);
        let tasks: Map<String, Value> = TASKS
            .iter()
            .map(|t| {
                let why = self.why_not(t.0);
                let v = json!({"available": why.is_none(), "why_not": why});
                (t.0.to_string(), v)
            })
            .collect();
        let shown = self.shown.lock().unwrap().clone();
        json!({
            "kind": KIND,
            "service": l.service.name(),
            "device": match l.device { Use::Auto => "auto", Use::Cpu => "cpu", Use::Gpu => "gpu" },
            "host": {
                "platform": format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
                "backend": at.api,
                "gpu": gpu,
            },
            "tasks": tasks,
            "loaded": shown.map(|(m, at)| json!({"model": m.id, "backend": at.api})),
            "busy": self.running.load(Relaxed),
            "limits": {
                "image_max_px": l.image_max_px, "image_max_steps": l.image_max_steps,
                "video_max_px": l.video_max_px, "video_max_frames": l.video_max_frames,
                "video_max_steps": l.video_max_steps, "audio_max_s": l.audio_max_s,
                "concurrency": l.concurrency.max(1), "timeout_s": l.timeout_s,
            },
            "stats": {
                "generated": n(&s.generated), "refused": n(&s.refused), "busy": n(&s.busy),
                "loads": n(&s.loads),
                "last_ms": (n(&s.generated) > 0).then(|| n(&s.last_ms)),
            },
        })
    }

    /// The models as the node's registry lists them.
    pub fn entries(&self) -> Vec<Value> {
        let entry = |m: &Model| {
            let (at, installed) = (self.at(m), m.installed(&self.machine.home));
            let on = self.mode() != Mode::Off;
            let why = if !on {
                Some("generation is off on this node".to_string())
            } else if !installed {
                Some(format!("not installed ({})", m.command()))
            } else {
                None
            };
            let modality = m.modality();
            let backends: &[&str] = match m.net {
                Net::Kokoro => &["cpu"],
                _ => &["metal", "cuda", "rocm", "vulkan", "cpu"],
            };
            json!({
                "id": m.id, "kind": KIND, "modality": modality, "task": m.task, "name": m.name,
                "license": m.license, "upstream": m.upstream, "backends": backends,
                "backend": at.api, "weights_gb": m.gb(&at), "installed": installed,
                "available": why.is_none(), "why_not": why,
                "default_for_task": ranked(m.task, &self.place().0)[0].id == m.id,
                "op": "generate", "api": "/api/generate",
                "inputs": if modality == "image" { vec!["text", "image"] } else { vec!["text"] },
                "outputs": [match modality {
                    "image" => "image/png",
                    "video" => "image/webp",
                    _ => "audio/wav",
                }],
                "local_only": self.mode() != Mode::Trusted, "service": self.mode().name(),
            })
        };
        MODELS.iter().map(entry).collect()
    }

    /// What this node announces: nothing while it is local only (nobody else may use it).
    pub fn telemetry(&self) -> Value {
        let open = |t: &&(&str, &str)| self.why_not(t.0).is_none();
        let tasks: Vec<_> = TASKS.iter().filter(open).map(|t| t.0).collect();
        if self.mode() != Mode::Trusted || tasks.is_empty() {
            return Value::Null;
        }
        json!({"tasks": tasks, "gpu": self.place().1})
    }

    /// Refuses a generation this machine has no memory for. `now` is the model in memory.
    fn room(&self, a: &Ask, at: &Place, now: Option<&Loaded>) -> Result<()> {
        let same = |l: &&Loaded| l.model.id == a.model.id && l.at == *at;
        let weights = match now.filter(same) {
            Some(_) => 0.0,
            None => a.model.gb(at),
        };
        let freed = now
            .filter(|l| !same(l) && l.at.shared == at.shared)
            .map_or(0.0, |l| l.model.gb(&l.at));
        let need = weights + working_gb(a, at);
        let what = format!("{} with {} on {}", a.model.task, a.model.name, at.api);
        let none = |m: String| Err(Refusal::new(Why::NoMemory, m));
        if !at.shared {
            let all = (self.machine.devices)();
            let d = all.iter().find(|d| Place::of(d) == *at);
            let free = d.map_or(f64::INFINITY, |d| d.free as f64 / GIB) + freed;
            if free < need {
                return none(format!(
                    "{what} needs about {need:.1} GB of GPU memory and the GPU has {free:.1} GB \
                     free; try a smaller size, or generate_device = cpu"
                ));
            }
            return Ok(());
        }
        let Some((free, total)) = (self.machine.memory)() else {
            return Ok(()); // unknown: let the allocation fail rather than guess
        };
        let (free, total) = (free as f64 / GIB + freed, total as f64 / GIB);
        if need > total * 0.9 {
            return none(format!(
                "{what} needs about {need:.1} GB and this machine has {total:.0} GB in all; it \
                 cannot run here at this size"
            ));
        }
        if free < need {
            return none(format!(
                "{what} needs about {need:.1} GB free and this machine has {free:.1} GB free now; \
                 close something or try a smaller size"
            ));
        }
        Ok(())
    }

    fn unload(&self, loaded: &mut Option<Loaded>) {
        *self.shown.lock().unwrap() = None;
        *loaded = None;
    }

    /// Loads the model if it isn't there and runs it: (the file's fields, the file, ms, load ms).
    fn make(&self, a: &Ask, over: Option<Image>, gone: &AtomicBool) -> Result<(Value, u64, u64)> {
        // a generation that panicked left nothing half done here: the model is loaded again
        let mut loaded = self.loaded.lock().unwrap_or_else(|e| {
            self.loaded.clear_poison();
            let mut l = e.into_inner();
            self.unload(&mut l);
            l
        });
        self.running.store(true, Relaxed);
        let _idle = scopeguard(|| self.running.store(false, Relaxed));
        if gone.load(Relaxed) {
            return Err(stopped(Error::Cancelled));
        }
        let at = self.at(a.model);
        self.room(a, &at, loaded.as_ref())?;
        let t = Instant::now();
        let there = |l: &Loaded| l.model.id == a.model.id && l.at == at;
        if !loaded.as_ref().is_some_and(there) {
            self.unload(&mut loaded);
            let dir = a.model.path(&self.machine.home);
            let pipe = match &self.machine.load {
                Some(f) => f(a.model, &dir, &at),
                None => {
                    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                    let n = match self.limits.threads {
                        0 => cores.saturating_sub(1).max(1),
                        n => n,
                    };
                    Real::load(a.model, &dir, &at, n).map(|r| Box::new(r) as Box<dyn Pipe>)
                }
            };
            *loaded = Some(Loaded {
                model: a.model,
                at: at.clone(),
                pipe: pipe.map_err(stopped)?,
            });
            *self.shown.lock().unwrap() = Some((a.model, at));
            self.stats.loads.fetch_add(1, Relaxed);
        }
        let load_ms = t.elapsed().as_millis() as u64;
        let t = Instant::now();
        let cancelled = || gone.load(Relaxed);
        let mut run = Run {
            deadline: Some(t + Duration::from_secs_f64(self.limits.timeout_s.clamp(0.0, 1e8))),
            cancelled: Some(&cancelled),
            ..Run::default()
        };
        let redrawn = over.is_some();
        let pipe = &loaded.as_ref().expect("loaded above").pipe;
        let made = pipe.run(a, over, &mut run).map_err(stopped)?;
        let ms = t.elapsed().as_millis() as u64;
        Ok((file(a, made, redrawn), ms, load_ms))
    }

    /// Lets the model go once nothing was made for the idle time.
    fn arm_idle(self: &Arc<Self>) {
        let idle = self.limits.idle_unload_s;
        let turn = self.turn.fetch_add(1, Relaxed) + 1;
        if idle <= 0.0 {
            return;
        }
        let me = Arc::downgrade(self);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs_f64(idle.min(1e8))).await;
            let Some(me) = me.upgrade() else { return };
            if me.turn.load(Relaxed) == turn {
                if let Ok(mut l) = me.loaded.try_lock() {
                    me.unload(&mut l);
                }
            }
        });
    }

    /// Checks a request, picks its model and makes what it asks for. Dropping the future stops the
    /// generation at its next step.
    pub async fn generate(self: &Arc<Self>, p: &Value) -> Result<Value> {
        let r = self.admitted(p).await;
        let count = match r.as_ref().map_err(|e| e.why) {
            Ok(_) | Err(Why::Request | Why::Timeout) => return r,
            Err(Why::Busy) => &self.stats.busy,
            Err(_) => &self.stats.refused,
        };
        count.fetch_add(1, Relaxed);
        r
    }

    async fn admitted(self: &Arc<Self>, p: &Value) -> Result<Value> {
        let (modality, task) = task_of(p)?;
        let p = p.as_object().ok_or_else(|| bad("send a JSON object"))?;
        let m = self.pick(task, p.get("model"))?;
        let given = match modality {
            "image" => input(p)?,
            _ => None,
        };
        if given.is_none() {
            parse(p, &self.limits, m, None)?;
        }
        let permit = self.admit.clone().try_acquire_owned();
        let permit = permit.map_err(|_| self.busy("generating"))?;
        let over = match given {
            Some(data) => Some(self.picture(data).await?),
            None => None,
        };
        let ask = parse(
            p,
            &self.limits,
            m,
            over.as_ref().map(|i| (i.width, i.height)),
        )?;
        let (mut out, ms, load_ms) = if m.net == Net::Kokoro {
            let t = Instant::now();
            let out = self.speak(&ask).await?;
            drop(permit);
            (out, t.elapsed().as_millis() as u64, 0)
        } else {
            let (me, a) = (self.clone(), ask.clone());
            let gone = Arc::new(AtomicBool::new(false));
            let _leave = Leave(gone.clone());
            let work = tokio::task::spawn_blocking(move || {
                let _permit = permit; // held until the work ends, not until the caller leaves
                let over = over.map(|i| {
                    let i = fit(&i, a.width, a.height);
                    Image {
                        width: i.width,
                        height: i.height,
                        rgb: i.rgb,
                    }
                });
                me.make(&a, over, &gone)
            });
            let r = work.await;
            self.arm_idle();
            r.map_err(|e| Refusal::new(Why::Failed, format!("the generation failed: {e}")))??
        };
        self.stats.generated.fetch_add(1, Relaxed);
        self.stats.last_ms.store(ms, Relaxed);
        let rest = json!({
            "kind": KIND, "modality": modality, "task": task, "model": m.id, "license": m.license,
            "backend": self.at(m).api, "seed": ask.seed, "steps": ask.steps, "ms": ms,
            "load_ms": load_ms, "node_local": true,
        });
        if let (Value::Object(o), Value::Object(r)) = (&mut out, rest) {
            o.extend(r);
        }
        Ok(out)
    }

    /// The picture to draw over, decoded by a parser process of its own.
    async fn picture(&self, data: Vec<u8>) -> Result<Rgb> {
        let no = || bad("the input image is not a PNG, JPEG, WebP or GIF this node can open");
        let files = self.files.clone().ok_or_else(no)?;
        let read = tokio::task::spawn_blocking(move || files.picture(&data, INPUT_SIDE)).await;
        let (image, meta) = read.map_err(|_| no())?.map_err(|e| {
            log::info!("an input picture was refused: {e}");
            no()
        })?;
        if meta.width * meta.height > MAX_INPUT_PIXELS {
            let mp = MAX_INPUT_PIXELS >> 20;
            return Err(bad(format!("the input image is over {mp} megapixels")));
        }
        Ok(image)
    }

    /// Speech, by the senses host (its `speak_file` op).
    async fn speak(&self, a: &Ask) -> Result<Value> {
        let req = json!({"text": a.prompt, "engine": "kokoro", "voice": a.voice, "speed": a.speed});
        let wait = Duration::from_secs_f64(self.limits.timeout_s.clamp(1.0, 1e8));
        let v = self.node.ask("front_speech", req, wait).await;
        let v = v.map_err(|e| Refusal::new(Why::Failed, e))?;
        let wav = v["wav_b64"].as_str().and_then(|s| B64.decode(s).ok());
        let wav = wav.ok_or_else(|| Refusal::new(Why::Failed, "the voice model gave no sound"))?;
        Ok(json!({
            "mime": "audio/wav", "sr": v["sr"], "channels": 1, "seconds": v["audio_s"],
            "voice": a.voice, "bytes": wav.len(), "data_b64": v["wav_b64"],
        }))
    }
}

/// What was made, as a file and the fields that describe it.
fn file(a: &Ask, made: Made, redrawn: bool) -> Value {
    let (mut v, data) = match made {
        Made::Picture(i) => {
            let v = json!({"mime": "image/png", "width": i.width, "height": i.height,
                           "strength": redrawn.then_some(a.strength)});
            (v, encode::png(&i))
        }
        Made::Clip(f) => {
            let ms = (1000.0 / a.fps as f64).round_ties_even() as usize;
            let v = json!({
                "mime": "image/webp", "width": f[0].width, "height": f[0].height,
                "frames": f.len(), "fps": a.fps, "seconds": round2(f.len() as f64 / a.fps as f64),
            });
            (v, webp::animation(&f, ms, CLIP_QUALITY))
        }
        Made::Sound(s) => {
            let len = s.channels.first().map_or(0, Vec::len);
            let v = json!({"mime": "audio/wav", "sr": s.rate, "channels": s.channels.len(),
                           "seconds": round2(len as f64 / s.rate as f64)});
            (v, encode::wav(&s.channels, s.rate))
        }
    };
    v["bytes"] = json!(data.len());
    v["data_b64"] = json!(B64.encode(data));
    v
}

/// Runs `f` at the end of the scope.
fn scopeguard<F: FnMut()>(f: F) -> impl Drop {
    struct G<F: FnMut()>(F);
    impl<F: FnMut()> Drop for G<F> {
        fn drop(&mut self) {
            (self.0)()
        }
    }
    G(f)
}

#[cfg(test)]
#[path = "service_tests.rs"]
mod tests;
