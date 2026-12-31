// SPDX-License-Identifier: AGPL-3.0-only
//! The host's state, its ops and its watchdog (see mod.rs).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use brahma_senses::listen::{self, AmbientBuffer, Heard, Interpreter, Kind, Mode};
use brahma_senses::pocket::{self, Pocket};
use brahma_senses::sounds::Sounds;
use brahma_senses::stt::{pcm16_to_float, Parakeet, Transcript, SR};
use brahma_senses::tts::{self, Kokoro};
use brahma_senses::vad::{self, Endpointer, Vad};
use brahma_senses::{espeak, models};
use serde_json::{json, Map, Value};

use super::ears::{self, Ears, Want};
use super::play::{self, Speakers};
use super::plugin::{Emit, OpError, Plugin};
use super::{part_on, Queue, Slot};
use crate::auth;

/// One transcribe call.
const MAX_TRANSCRIBE_S: usize = 60;
/// One clip to name the sounds of.
const MAX_SOUNDS_S: usize = 10;
/// One streamed chunk of the browser's microphone.
const MAX_AUDIO_CHUNK_S: usize = 2;
const MAX_PLAY_BYTES: usize = 16 << 20;
/// No page heartbeat for this long: stop listening.
const HEARTBEAT_S: f64 = 10.0;
/// The microphone stays ducked this long after speech ends (the room's echo).
const SPEAK_TAIL_S: f64 = 0.35;
/// A "speaking" flag the page never cleared expires.
const SPEAK_MAX_S: f64 = 120.0;
/// How often the browser's path gives a partial transcript.
const PARTIAL_EVERY_S: f64 = 0.6;
/// The macOS listener has this long to turn its microphone off and finish the last words.
const REST_S: f64 = 2.5;
/// Exit after this long with nothing to do: the models use memory.
const IDLE_EXIT_S: f64 = 30.0 * 60.0;
/// Pages remembered.
const MAX_PAGES: usize = 64;
/// Events that may wait for a subscriber before it counts as gone.
const EVENT_QUEUE: usize = 4096;

pub(super) const HEARING_OFF: &str =
    "Camera and voice (voice) is turned off on this machine. Turn it on in \
    Settings (/settings) or with: brahma capabilities enable perception.hearing";
pub const VISION_OFF: &str =
    "Camera and voice (camera) is turned off on this machine. Turn it on in \
    Settings (/settings) or with: brahma capabilities enable perception.vision";

/// Ops allowed while hearing is off: housekeeping, the pages' heartbeat, plugin calls (each plugin
/// has its own switch), turning things off, and speech for a file (/speak), which isn't the chat's
/// voice.
const ALWAYS: [&str; 8] = [
    "status",
    "heartbeat",
    "page_closed",
    "plugin",
    "pause",
    "stop_playback",
    "ambient_clear",
    "speak_file",
];

pub type MakePlugin = Box<dyn FnOnce(Emit) -> Arc<dyn Plugin> + Send + Sync>;

pub struct Options {
    pub home: PathBuf,
    /// Stop when this process ends.
    pub parent: Option<u32>,
    /// The other senses, by name, each made with what sends its events.
    pub plugins: Vec<(&'static str, MakePlugin)>,
    /// Why this build has no Kokoro (the enterprise build: eSpeak NG is GPL).
    pub without_kokoro: Option<String>,
    pub heartbeat_s: f64,
}

impl Options {
    pub fn new(home: PathBuf) -> Options {
        Options {
            home,
            parent: None,
            plugins: Vec::new(),
            without_kokoro: None,
            heartbeat_s: HEARTBEAT_S,
        }
    }
}

/// Where the sound comes from: the macOS listener, or PCM the chat page streams.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    Native,
    Browser,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Source::Native => "native",
            Source::Browser => "browser",
        }
    }

    fn engine(self) -> &'static str {
        match self {
            Source::Native => "apple",
            Source::Browser => "parakeet",
        }
    }
}

struct State {
    listening: bool,
    paused: bool,
    /// Why listening last stopped.
    stopped: Option<String>,
    /// Push to talk: the button was let go, and what was said until then is still being written down.
    finishing: bool,
    /// The microphone hears; false while the macOS listener starts.
    ready: bool,
    source: Option<Source>,
    want: Want,
    /// The page that submits the prompts.
    owner: Option<String>,
    /// When each page was last heard from.
    pages: BTreeMap<String, f64>,
    speaking_until: f64,
    ducked: bool,
    ears: Option<Ears>,
    /// Counts the listeners started, so a message of an old one is known.
    rests: u64, // counts talk's releases, so that an earlier one's end is not taken for this one's
    rested: u64, // the last release after which the macOS listener said its microphone is off
    ears_run: u64,
    ears_error: Option<String>,
    partial_busy: bool,
    last_partial: f64,
    last_activity: f64,
    heard: u64,
    interp: Interpreter,
    ambient: AmbientBuffer,
}

/// A WAV file to play, and how often playback had been stopped when it was queued.
type Sound = (u64, Vec<u8>);
type Mic = Endpointer<Box<dyn Vad + Send>>;
type Handler = fn(&Host, &Value) -> Result<Value, OpError>;

pub struct Host {
    me: Weak<Host>,
    o: Options,
    pub token: String,
    st: Mutex<State>,
    /// The browser path's endpointer. Locked after `st` is released, never before it is taken.
    mic: Mutex<Option<Mic>>,
    vad_name: OnceLock<&'static str>,
    stt: Slot<Parakeet>,
    kokoro: Slot<Kokoro>,
    pocket: Slot<Pocket>,
    sounds: Slot<Sounds>,
    hear: Queue,
    speak: Queue,
    subs: Mutex<Vec<SyncSender<Arc<str>>>>,
    plugins: Vec<Arc<dyn Plugin>>,
    speakers: Speakers,
    to_play: Mutex<Option<Sender<Sound>>>,
    /// How many sounds wait for the speakers, and how often they were told to stop.
    playing: Mutex<(usize, u64)>,
    stopped: (Mutex<bool>, Condvar),
}

fn failed(e: impl Into<String>) -> OpError {
    OpError::new("internal", e)
}

fn bad(e: impl Into<String>) -> OpError {
    OpError::new("bad_request", e)
}

/// `a[key]` as Python's `args.get(key)` gives it: true for anything but null, false, 0 and "".
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn page_of(a: &Value) -> String {
    let p = a["page"].as_str().filter(|p| !p.is_empty());
    p.unwrap_or("page").chars().take(64).collect()
}

fn pcm(a: &Value, key: &str) -> Result<Vec<u8>, OpError> {
    B64.decode(a[key].as_str().unwrap_or(""))
        .map_err(|e| bad(format!("{key} is not base64: {e}")))
}

/// The time of day at `t`, as the transcript shows it.
fn clock(t: f64) -> String {
    #[cfg(unix)]
    {
        // SAFETY: localtime_r writes the zeroed tm this function owns.
        let tm = unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            libc::localtime_r(&(t as libc::time_t), &mut tm);
            tm
        };
        format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
    }
    #[cfg(windows)]
    {
        // The system's offset now stands for the last minutes' too.
        let mut now = SystemTime::default();
        // SAFETY: it writes the struct this function owns.
        unsafe { GetLocalTime(&mut now) };
        let of_day =
            i64::from(now.hour) * 3600 + i64::from(now.minute) * 60 + i64::from(now.second);
        let s = (of_day - (auth::now() - t).round() as i64).rem_euclid(86_400);
        format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    }
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    ms: u16,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetLocalTime(t: *mut SystemTime);
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut core::ffi::c_void;
    fn WaitForSingleObject(h: *mut core::ffi::c_void, ms: u32) -> u32;
    fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
}

/// Whether the process `pid` still runs.
fn alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        // SAFETY: signal 0 only asks.
        let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
        r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        const WAIT_TIMEOUT: u32 = 258;
        const ERROR_ACCESS_DENIED: i32 = 5;
        // SAFETY: a handle this function opens and closes.
        unsafe {
            let h = OpenProcess(SYNCHRONIZE, 0, pid);
            if h.is_null() {
                return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
            }
            let r = WaitForSingleObject(h, 0);
            CloseHandle(h);
            r == WAIT_TIMEOUT
        }
    }
}

/// Whether the host has had nothing to do for so long that it should go.
fn idle(now: f64, last: f64, listening: bool, subscribers: usize) -> bool {
    !listening && subscribers == 0 && now - last > IDLE_EXIT_S
}

/// What this machine can do, from file checks alone. `kokoro`: this build has it.
pub(super) fn available(home: &Path, kokoro: bool, apple_stt: bool) -> Value {
    let macos = ears::macos_major();
    json!({"stt": models::STT.installed(home), "tts": kokoro && models::TTS.installed(home),
           "pocket": models::POCKET.installed(home), "vad": models::VAD.installed(home),
           "sounds": models::SOUNDS.installed(home),
           "apple_stt": apple_stt, "say": tts::say_available(),
           "macos": (macos > 0).then_some(macos)})
}

impl Host {
    pub fn new(mut o: Options) -> Arc<Host> {
        Arc::new_cyclic(|me: &Weak<Host>| {
            let plugins = std::mem::take(&mut o.plugins)
                .into_iter()
                .map(|(name, make)| make(Host::emitter(me, name)))
                .collect();
            Host {
                me: me.clone(),
                o,
                token: auth::token_urlsafe(32),
                st: Mutex::new(State {
                    listening: false,
                    paused: false,
                    source: None,
                    want: Want::default(),
                    owner: None,
                    pages: BTreeMap::new(),
                    speaking_until: 0.0,
                    ducked: false,
                    ears: None,
                    stopped: None,
                    finishing: false,
                    ready: false,
                    rests: 0,
                    rested: 0,
                    ears_run: 0,
                    ears_error: None,
                    partial_busy: false,
                    last_partial: 0.0,
                    last_activity: auth::now(),
                    heard: 0,
                    interp: Interpreter::new(Mode::Direct),
                    ambient: AmbientBuffer::default(),
                }),
                mic: Mutex::new(None),
                vad_name: OnceLock::new(),
                stt: Slot::new(),
                kokoro: Slot::new(),
                pocket: Slot::new(),
                sounds: Slot::new(),
                hear: Queue::new("senses-stt"),
                speak: Queue::new("senses-tts"),
                subs: Mutex::default(),
                plugins,
                speakers: Speakers::default(),
                to_play: Mutex::new(None),
                playing: Mutex::new((0, 0)),
                stopped: Default::default(),
            }
        })
    }

    /// What a plugin called `name` sends its events with.
    fn emitter(me: &Weak<Host>, name: &'static str) -> Emit {
        let me = me.clone();
        Arc::new(move |mut ev| {
            if let (Some(h), Some(o)) = (me.upgrade(), ev.as_object_mut()) {
                o.insert("plugin".into(), name.into());
                h.emit(&ev);
            }
        })
    }

    pub(super) fn home(&self) -> &std::path::Path {
        &self.o.home
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mic(&self) -> MutexGuard<'_, Option<Mic>> {
        self.mic.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn me(&self) -> Arc<Host> {
        self.me.upgrade().expect("called through its own Arc")
    }

    // -- models ---------------------------------------------------------------------------------

    fn has_kokoro(&self) -> bool {
        self.o.without_kokoro.is_none() && models::TTS.installed(&self.o.home)
    }

    fn has_runtime(&self) -> Result<(), String> {
        if brahma_senses::runtime_installed() {
            return Ok(());
        }
        Err(models::no_runtime(self.o.without_kokoro.is_some()))
    }

    fn stt(&self) -> Result<Arc<Parakeet>, String> {
        self.stt.get(|| {
            if !models::STT.installed(&self.o.home) {
                return Err(models::NO_VOICE.into());
            }
            self.has_runtime()?;
            let p = Parakeet::open(&models::STT.path(&self.o.home), 0)?;
            p.warm()?;
            Ok(p)
        })
    }

    fn kokoro(&self) -> Result<Arc<Kokoro>, String> {
        self.kokoro.get(|| {
            self.has_runtime()?;
            espeak::ready()?;
            let k = Kokoro::open(&models::TTS.path(&self.o.home), 0)?;
            k.warm()?;
            Ok(k)
        })
    }

    fn pocket(&self) -> Result<Arc<Pocket>, String> {
        self.pocket.get(|| {
            self.has_runtime()?;
            let p = Pocket::open(&models::POCKET.path(&self.o.home), 2)?; // more don't make it faster
            p.warm()?;
            Ok(p)
        })
    }

    /// Loads speech to text in its queue, while the page asks for the microphone.
    fn load_stt(&self) {
        let h = self.me();
        self.hear.push(move || {
            if let Err(e) = h.stt() {
                h.emit(&json!({"event": "error", "error": format!("speech-to-text failed: {e}")}));
            }
        });
    }

    fn transcribe(&self, audio: &[f32]) -> Result<Transcript, String> {
        self.stt()?.transcribe(audio)
    }

    // -- events ---------------------------------------------------------------------------------

    /// The events from now on, as lines.
    pub(super) fn subscribe(&self) -> Receiver<Arc<str>> {
        let (tx, rx) = sync_channel(EVENT_QUEUE);
        self.subs.lock().unwrap().push(tx);
        rx
    }

    /// Sends `ev` to every subscriber; one that has stopped reading is dropped.
    fn emit(&self, ev: &Value) {
        let mut subs = self.subs.lock().unwrap();
        if !subs.is_empty() {
            let line: Arc<str> = format!("{ev}\n").into();
            subs.retain(|s| s.try_send(line.clone()).is_ok());
        }
    }

    fn available(&self) -> Value {
        let home = &self.o.home;
        available(home, self.o.without_kokoro.is_none(), ears::available(home))
    }

    pub(super) fn status(&self) -> Value {
        let available = self.available();
        let now = auth::now();
        let st = self.state();
        let live = |t: &&f64| now - **t < self.o.heartbeat_s;
        json!({"listening": st.listening, "paused": st.paused, "mode": st.interp.mode.as_str(),
               "source": st.source.map(Source::name), "engine": st.source.map(Source::engine),
               "headphones": st.want.headphones, "speaking": now < st.speaking_until,
               "ducked": st.ducked, "call_capture": st.want.call.is_some(), "owner": st.owner,
               "pages": st.pages.values().filter(live).count(),
               "ambient_items": st.ambient.len(), "ambient_minutes": listen::AMBIENT_MINUTES,
               "heard": st.heard, "ears_error": st.ears_error, "available": available,
               "loaded": {"stt": self.stt.loaded(), "tts": self.kokoro.loaded(),
                          "pocket": self.pocket.loaded(), "vad": self.vad_name.get()},
               "ready": st.ready, "stopped": st.stopped.as_deref().filter(|_| !st.listening),
               "plugins": self.plugins.iter().map(|p| p.name()).collect::<Vec<_>>(),
               "pid": std::process::id()})
    }

    fn status_event(&self, reason: Option<&str>) {
        let mut ev = self.status();
        ev["event"] = "status".into();
        if let Some(r) = reason {
            ev["reason"] = r.into();
        }
        self.emit(&ev);
    }

    // -- the ops --------------------------------------------------------------------------------

    /// Runs one op, if the switches in Settings allow it.
    pub(super) fn call(&self, op: &str, args: &Value) -> Result<Value, OpError> {
        let handler: Handler = match op {
            "listen" => Host::listen,
            "pause" => |h, a| Ok(h.pause(a["reason"].as_str().unwrap_or("paused"))),
            "resume" => Host::resume,
            "talk" => Host::talk,
            "mode" => Host::mode,
            "heartbeat" => Host::heartbeat,
            "page_closed" => Host::page_closed,
            "speaking" => Host::speaking,
            "play" => Host::play,
            "stop_playback" => Host::stop_playback,
            "audio" => Host::audio,
            "transcribe" => Host::transcribe_op,
            "sounds" => Host::sounds_op,
            "tts" | "speak_file" => Host::tts,
            "voices" => Host::voices,
            "ambient" => Host::ambient,
            "ambient_clear" => Host::ambient_clear,
            "status" => |h, _| Ok(h.status()),
            "warm" => Host::warm,
            "plugin" => |h, a| {
                let of = |k| a[k].as_str().unwrap_or("");
                h.plugin(of("name"), of("op"), a["args"].clone())
            },
            _ => return Err(OpError::new("unknown_op", format!("unknown op {op}"))),
        };
        self.state().last_activity = auth::now();
        if !ALWAYS.contains(&op) && !self.hearing() {
            return Err(OpError::new("capability_off", HEARING_OFF));
        }
        handler(self, args)
    }

    /// Hearing is on in Settings.
    fn hearing(&self) -> bool {
        part_on(&self.o.home, "hearing")
    }

    // -- listening ------------------------------------------------------------------------------

    fn listen(&self, a: &Value) -> Result<Value, OpError> {
        if a["on"] == false {
            self.stop_listening("turned off");
            return Ok(self.status());
        }
        let mode = match &a["mode"] {
            Value::Null => None,
            m => Some(m.as_str().and_then(Mode::parse).ok_or_else(no_such_mode)?),
        };
        let call = call_capture(a)?;
        let native = matches!(a["source"].as_str(), None | Some("auto" | "native"))
            && a["engine"] != "parakeet"
            && ears::available(&self.o.home);
        if !native && !models::STT.installed(&self.o.home) {
            return Err(OpError::new("no_voice", models::NO_VOICE));
        }
        if truthy(&a["talk"]) {
            self.hush();
        }
        let page = page_of(a);
        let restart = {
            let mut st = self.state();
            if let Some(m) = mode {
                st.interp.mode = m;
            }
            st.want.headphones = a["headphones"].as_bool().unwrap_or(st.want.headphones);
            st.pages.insert(page.clone(), auth::now());
            st.owner = Some(page);
            st.paused = false;
            let other = st.want.call != call;
            st.want.call = call;
            st.ears.is_none() || other
        };
        if native {
            if restart {
                self.start_ears()?;
            }
            self.state().source = Some(Source::Native);
        } else {
            self.stop_ears();
            self.start_mic()?;
        }
        {
            let mut st = self.state();
            (st.listening, st.stopped, st.finishing) = (true, None, false);
        }
        self.status_event(None);
        Ok(self.status())
    }

    /// The browser's path: the endpointer ready for a new stream, and speech to text loading.
    fn start_mic(&self) -> Result<(), OpError> {
        let mut mic = self.mic();
        match &mut *mic {
            Some(m) => m.reset(),
            None => {
                let (v, name) = vad::load(&self.o.home).map_err(failed)?;
                let _ = self.vad_name.set(name);
                *mic = Some(Endpointer::new(v));
            }
        }
        drop(mic);
        {
            let mut st = self.state();
            (st.source, st.ready) = (Some(Source::Browser), true);
        }
        self.load_stt();
        Ok(())
    }

    fn stop_listening(&self, reason: &str) {
        let was = {
            let mut st = self.state();
            (st.paused, st.finishing) = (false, false);
            if st.listening {
                st.stopped = Some(reason.to_owned());
            }
            std::mem::take(&mut st.listening)
        };
        self.stop_ears();
        if was {
            log::info!("stopped listening: {reason}");
        }
        self.status_event(Some(reason));
    }

    /// Pauses listening (the button, or by voice): the macOS listener ends, so the microphone is
    /// really off.
    fn pause(&self, reason: &str) -> Value {
        let listening = {
            let mut st = self.state();
            (st.paused, st.finishing) = (st.listening, false);
            st.listening
        };
        if listening {
            self.stop_ears();
            self.forget_half_heard();
            self.status_event(Some(reason));
        }
        self.status()
    }

    fn resume(&self, _: &Value) -> Result<Value, OpError> {
        let (resumed, native) = {
            let mut st = self.state();
            let resumed = st.listening && std::mem::take(&mut st.paused);
            (resumed, st.source == Some(Source::Native))
        };
        if resumed {
            if native && !self.tell_ears("wake") {
                self.start_ears()?;
            }
            self.status_event(Some("resumed"));
        }
        Ok(self.status())
    }

    /// Push to talk. `on`: the button is pressed, so Brahma stops talking and listens at once. Off:
    /// it was let go, so the microphone goes off, what was said is written down to its end, and a
    /// "released" event says that nothing more comes. The macOS listener rests until the next
    /// press: started anew, it would miss the first words.
    fn talk(&self, a: &Value) -> Result<Value, OpError> {
        if truthy(&a["on"]) {
            self.hush();
            self.state().finishing = false;
            return self.resume(a);
        }
        let (native, ready, rest) = {
            let mut st = self.state();
            if !st.listening || st.paused {
                drop(st);
                return Ok(self.status());
            }
            st.rests += 1;
            let native = st.source == Some(Source::Native);
            // a listener still starting has heard nothing: there is no end to wait for
            (st.paused, st.finishing) = (true, st.ready || !native);
            (native, st.ready, st.rests)
        };
        let h = self.me();
        if native {
            self.tell_ears(&format!("rest {rest}"));
            if !ready {
                self.status_event(Some("let go"));
                return Ok(self.status());
            }
            self.rest_in_time();
        } else {
            // silence ends the utterance; the microphone's own is not waited for
            let ended = match &mut *self.mic() {
                Some(m) => m.feed(&vec![0.0; SR]),
                None => Ok(Vec::new()),
            };
            for s in ended.map_err(failed)? {
                self.transcribe_segment(s);
            }
            self.forget_half_heard();
            self.hear.push(move || h.released(rest));
        }
        self.status_event(Some("let go"));
        let mut st = self.status();
        (st["finishing"], st["rest"]) = (true.into(), rest.into());
        Ok(st)
    }

    /// Ends the macOS listener if it does not say within REST_S that its microphone is off.
    fn rest_in_time(&self) {
        let h = self.me();
        let (run, rest) = {
            let st = h.state();
            (st.ears_run, st.rests)
        };
        std::thread::spawn(move || {
            let by = Instant::now() + Duration::from_secs_f64(REST_S);
            let ears = loop {
                std::thread::sleep(Duration::from_millis(100));
                let mut st = h.state();
                if !st.paused || st.ears_run != run || st.rests != rest || st.rested == rest {
                    return;
                }
                if Instant::now() >= by {
                    break st.ears.take();
                }
            };
            if let Some(e) = ears {
                e.stop();
            }
            h.released(rest);
        });
    }

    /// All of what was said before release number `rest` is written down.
    fn released(&self, rest: u64) {
        {
            let mut st = self.state();
            if !st.finishing || st.rests != rest {
                return; // pressed again since
            }
            st.finishing = false;
        }
        self.emit(&json!({"event": "released", "rest": rest}));
    }

    /// Brahma stops talking, and the microphone is not held back for its voice.
    fn hush(&self) {
        let _ = self.stop_playback(&Value::Null);
        self.state().speaking_until = 0.0;
        self.duck(false);
    }

    /// Whether there is a listener and it was told.
    fn tell_ears(&self, word: &str) -> bool {
        self.state().ears.as_mut().is_some_and(|e| e.say(word))
    }

    fn mode(&self, a: &Value) -> Result<Value, OpError> {
        let m = a["mode"].as_str().and_then(Mode::parse);
        self.state().interp.mode = m.ok_or_else(no_such_mode)?;
        self.status_event(None);
        Ok(self.status())
    }

    fn forget_half_heard(&self) {
        if let Some(m) = &mut *self.mic() {
            m.reset();
        }
    }

    /// A chat page is open. `page` keeps the microphone's page alive; `want` goes to the plugins
    /// (the camera's switch). A heartbeat without `want` never reaches a plugin, so the voice page
    /// alone can't turn a camera on.
    pub(super) fn heartbeat(&self, a: &Value) -> Result<Value, OpError> {
        let mut out = Map::new();
        {
            let mut st = self.state();
            if truthy(&a["page"]) {
                st.pages.insert(page_of(a), auth::now());
                if st.pages.len() > MAX_PAGES {
                    let oldest = st.pages.iter().min_by(|a, b| a.1.total_cmp(b.1));
                    if let Some(p) = oldest.map(|(p, _)| p.clone()) {
                        st.pages.remove(&p);
                    }
                }
            }
            let voice = json!({"listening": st.listening, "paused": st.paused});
            out.insert("voice".into(), voice);
        }
        if let Some(want) = a.get("want") {
            for p in &self.plugins {
                let r = self.plugin(p.name(), "heartbeat", json!({"want": truthy(want)}));
                out.insert(p.name().into(), r.unwrap_or_else(|e| e.to_json()));
            }
        }
        Ok(out.into())
    }

    fn page_closed(&self, a: &Value) -> Result<Value, OpError> {
        self.state().pages.remove(&page_of(a));
        self.look_after();
        Ok(self.status())
    }

    /// The watchdog's round: stops listening when hearing was turned off or no page is left, and
    /// ends the ducking once Brahma has stopped speaking.
    fn look_after(&self) {
        let now = auth::now();
        if !self.hearing() {
            if self.state().listening {
                self.stop_listening("Brahma Perception hearing is turned off");
            }
            self.state().ambient.clear();
        }
        let (alone, unduck) = {
            let mut st = self.state();
            let within = self.o.heartbeat_s;
            let live = |t: f64| now - t < within;
            let newest = (st.pages.iter())
                .filter(|(_, t)| live(**t))
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(p, _)| p.clone());
            let owner_live = (st.owner.as_ref())
                .and_then(|o| st.pages.get(o))
                .is_some_and(|t| live(*t));
            if st.listening && !owner_live && newest.is_some() {
                st.owner = newest.clone();
            }
            (
                st.listening && newest.is_none(),
                st.ducked && now >= st.speaking_until + SPEAK_TAIL_S,
            )
        };
        if alone {
            self.stop_listening("no chat page open");
        }
        if unduck {
            self.duck(false);
        }
    }

    // -- echo control ---------------------------------------------------------------------------

    /// The page plays Brahma's voice, or has stopped. Without headphones the microphone is ducked
    /// meanwhile, and `SPEAK_TAIL_S` after; with them it stays open, so the user can interrupt.
    fn speaking(&self, a: &Value) -> Result<Value, OpError> {
        let on = truthy(&a["on"]);
        let for_s = a["for_s"].as_f64().unwrap_or(30.0).min(SPEAK_MAX_S);
        self.set_speaking(on, for_s);
        Ok(json!({"speaking": on, "ducked": self.state().ducked}))
    }

    fn set_speaking(&self, on: bool, for_s: f64) {
        let headphones = {
            let mut st = self.state();
            st.speaking_until = auth::now() + if on { for_s } else { 0.0 };
            st.want.headphones
        };
        if on {
            if !headphones {
                self.duck(true);
            }
            return;
        }
        let me = self.me.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(SPEAK_TAIL_S));
            if let Some(h) = me.upgrade() {
                let quiet = auth::now() >= h.state().speaking_until; // not speaking again
                if quiet {
                    h.duck(false);
                }
            }
        });
    }

    fn duck(&self, on: bool) {
        {
            let mut st = self.state();
            if std::mem::replace(&mut st.ducked, on) == on {
                return;
            }
            if let Some(e) = &mut st.ears {
                e.say(if on { "pause" } else { "resume" });
            }
        }
        if on {
            self.forget_half_heard(); // it is Brahma's own voice
        }
        self.emit(&json!({"event": "duck", "on": on}));
    }

    // -- this machine's speakers ----------------------------------------------------------------

    fn play(&self, a: &Value) -> Result<Value, OpError> {
        let wav = pcm(a, "wav_b64")?;
        if wav.len() > MAX_PLAY_BYTES || play::seconds(&wav).is_none() {
            return Err(bad("send a WAV of at most 16 MB"));
        }
        if !play::available() {
            return Err(failed("no audio player on this machine"));
        }
        let mut to_play = self.to_play.lock().unwrap();
        let tx = to_play.get_or_insert_with(|| {
            let (tx, rx) = channel::<Sound>();
            let me = self.me.clone();
            std::thread::spawn(move || {
                for (stops, wav) in rx {
                    let Some(h) = me.upgrade() else { return };
                    h.play_one(stops, &wav);
                }
            });
            tx
        });
        let mut playing = self.playing.lock().unwrap();
        playing.0 += 1;
        let _ = tx.send((playing.1, wav));
        Ok(json!({"queued": playing.0}))
    }

    /// Plays `wav`, unless playback was stopped since it was queued (after `stops` stops).
    fn play_one(&self, stops: u64, wav: &[u8]) {
        let secs = play::seconds(wav).unwrap_or(0.0);
        let wanted = self.playing.lock().unwrap().1 == stops;
        if wanted {
            self.set_speaking(true, (secs + 1.0).min(SPEAK_MAX_S));
            let shown = (secs * 100.0).round() / 100.0;
            self.emit(&json!({"event": "playback", "on": true, "seconds": shown}));
            let name = format!("play-{}.wav", auth::token_hex(6));
            let file = self.o.home.join("run").join(name);
            let played = auth::write_private(&file, wav).and_then(|()| self.speakers.play(&file));
            let _ = std::fs::remove_file(&file);
            if let Err(e) = played {
                log::warn!("playback: {e}");
            }
        }
        let last = {
            let mut p = self.playing.lock().unwrap();
            p.0 = p.0.saturating_sub(1);
            p.0 == 0
        };
        if last {
            self.set_speaking(false, 0.0);
            self.emit(&json!({"event": "playback", "on": false}));
        }
    }

    fn stop_playback(&self, _: &Value) -> Result<Value, OpError> {
        self.playing.lock().unwrap().1 += 1;
        self.speakers.stop();
        Ok(json!({"stopped": true}))
    }

    // -- the macOS listener ---------------------------------------------------------------------

    fn start_ears(&self) -> Result<(), OpError> {
        self.stop_ears();
        let exe = ears::binary(&self.o.home)
            .ok_or_else(|| failed("the ears listener is not built: brahma senses build"))?;
        let mut st = self.state();
        (st.ears_error, st.ready) = (None, false);
        st.ears_run += 1;
        let (run, me) = (st.ears_run, self.me.clone());
        let started = Ears::start(&exe, &st.want, move |m| {
            if let Some(h) = me.upgrade() {
                match m {
                    Some(m) => h.ears_said(run, &m),
                    None => h.ears_ended(run),
                }
            }
        });
        let mut e = started.map_err(|e| failed(format!("{}: {e}", exe.display())))?;
        if st.ducked {
            e.say("pause");
        }
        st.ears = Some(e);
        Ok(())
    }

    fn stop_ears(&self) {
        let ears = self.state().ears.take();
        if let Some(e) = ears {
            e.stop();
        }
    }

    fn ears_said(&self, run: u64, m: &Value) {
        if self.state().ears_run != run {
            return;
        }
        let text = m["text"].as_str().unwrap_or("");
        let speaker = m["speaker"].as_str().unwrap_or("me");
        match m["type"].as_str() {
            Some("partial") => self.partial(text, speaker),
            Some("utterance") => {
                let how = json!({"engine": "apple", "seconds": m["seconds"]});
                self.utterance(text, speaker, how);
            }
            Some("status") if m["state"] == "resting" => {
                let rest = m["rest"].as_u64().unwrap_or(0);
                self.state().rested = rest;
                self.released(rest);
            }
            Some("status") if m["state"] == "listening" => {
                let (new, let_go) = {
                    let mut st = self.state();
                    (!std::mem::replace(&mut st.ready, true), st.paused)
                };
                if new {
                    self.status_event(None);
                    if let_go {
                        self.rest_in_time();
                    }
                }
            }
            Some("status") if m["state"] == "error" => {
                let why = m["message"].as_str().unwrap_or("ears failed").to_owned();
                log::warn!("ears: {why}");
                self.state().ears_error = Some(why);
                self.status_event(Some("ears error"));
            }
            _ => {}
        }
    }

    /// The listener ended by itself (no permission, no microphone): the page goes on with the
    /// browser's microphone and Parakeet when that is installed.
    fn ears_ended(&self, run: u64) {
        let (ears, why, rest) = {
            let mut st = self.state();
            if st.ears_run != run || st.ears.is_none() {
                return; // stopped by the host
            }
            let why = st.ears_error.clone().unwrap_or_else(|| "exited".into());
            let why = format!("native listener stopped: {why}");
            (st.ears.take(), why, st.rests)
        };
        if let Some(e) = ears {
            e.stop();
        }
        if !models::STT.installed(&self.o.home) || self.start_mic().is_err() {
            let mut st = self.state();
            st.listening = false;
            st.stopped = Some(why.clone());
        }
        self.status_event(Some(&why));
        self.released(rest); // all it heard is written down
    }

    // -- the browser's microphone ---------------------------------------------------------------

    /// A chunk of 16 kHz mono 16-bit PCM.
    fn audio(&self, a: &Value) -> Result<Value, OpError> {
        let ducked = {
            let st = self.state();
            if !st.listening || st.source != Some(Source::Browser) || st.paused {
                return Ok(json!({"accepted": false}));
            }
            st.ducked
        };
        let raw = pcm(a, "pcm_b64")?;
        if raw.len() > MAX_AUDIO_CHUNK_S * SR * 2 {
            return Err(bad(format!("audio chunk over {MAX_AUDIO_CHUNK_S} s")));
        }
        if ducked {
            return Ok(json!({"accepted": false, "ducked": true}));
        }
        let (segments, in_speech, current) = {
            let mut mic = self.mic();
            let Some(m) = &mut *mic else {
                return Ok(json!({"accepted": false, "ducked": false}));
            };
            let s = m.feed(&pcm16_to_float(&raw)).map_err(failed)?;
            let current = m.current().filter(|c| c.len() > SR / 2);
            (s, m.in_speech(), current.map(<[f32]>::to_vec))
        };
        for s in segments {
            self.transcribe_segment(s);
        }
        if let Some(audio) = current {
            self.transcribe_partial(audio);
        }
        Ok(json!({"accepted": true, "in_speech": in_speech}))
    }

    fn transcribe_partial(&self, audio: Vec<f32>) {
        {
            let mut st = self.state();
            let now = auth::now();
            if st.partial_busy || now - st.last_partial < PARTIAL_EVERY_S {
                return;
            }
            (st.partial_busy, st.last_partial) = (true, now);
        }
        /// Clears the flag also when the transcription panics.
        struct Done(Arc<Host>);
        impl Drop for Done {
            fn drop(&mut self) {
                self.0.state().partial_busy = false;
            }
        }
        let done = Done(self.me());
        self.hear.push(move || {
            let h = &done.0;
            let r = h.transcribe(&audio);
            let still = h.mic().as_ref().is_some_and(Endpointer::in_speech);
            if let (Ok(r), true) = (r, still) {
                h.partial(&r.text, "me");
            }
        });
    }

    fn transcribe_segment(&self, s: vad::Segment) {
        let (h, ended) = (self.me(), Instant::now());
        self.hear.push(move || match h.transcribe(&s.audio) {
            Ok(r) => {
                let since = (ended.elapsed().as_secs_f64() * 1e4).round() / 10.0;
                let how = json!({"engine": "parakeet", "stt_ms": r.ms, "audio_s": r.audio_s,
                                 "vad": h.vad_name.get(), "since_end_ms": since,
                                 "final": s.is_final});
                h.utterance(&r.text, "me", how);
            }
            Err(e) => {
                h.emit(&json!({"event": "error", "error": format!("speech-to-text failed: {e}")}));
            }
        });
    }

    // -- what was heard -------------------------------------------------------------------------

    fn partial(&self, text: &str, speaker: &str) {
        if text.is_empty() {
            return;
        }
        let over = {
            let mut st = self.state();
            let now = auth::now();
            if speaker == "me" && !st.interp.hearing(text, now) {
                return; // not said to Brahma
            }
            now < st.speaking_until && st.want.headphones && speaker == "me"
        };
        if over {
            self.emit(&json!({"event": "barge_in"}));
        }
        self.emit(&json!({"event": "partial", "text": text, "speaker": speaker}));
    }

    fn utterance(&self, text: &str, speaker: &str, how: Value) {
        let text = text.trim();
        let (d, over, mut ev) = {
            let mut st = self.state();
            if text.is_empty() || !st.listening || (st.paused && !st.finishing) {
                return;
            }
            let now = auth::now();
            st.heard += 1;
            st.last_activity = now;
            let speaking = now < st.speaking_until;
            let h = Heard::new(text, speaker, now);
            let d = st.interp.decide(&h, speaking);
            if matches!(d.kind, Kind::Prompt | Kind::Ambient) && st.want.call.is_some() {
                st.ambient.add(h);
            }
            if speaker == "me" && d.kind == Kind::Ambient && !d.addressed {
                return; // not said to Brahma
            }
            let ev = json!({"event": "utterance", "text": text, "speaker": speaker,
                            "kind": d.kind.as_str(), "prompt": d.prompt, "addressed": d.addressed,
                            "mode": st.interp.mode.as_str(), "owner": st.owner,
                            "source": st.source.map(Source::name)});
            (d, speaking && st.want.headphones && speaker == "me", ev)
        };
        if over {
            self.emit(&json!({"event": "barge_in"}));
        }
        if let (Some(ev), Value::Object(how)) = (ev.as_object_mut(), how) {
            ev.extend(how);
        }
        self.emit(&ev);
        match d.kind {
            Kind::Pause => {
                // on a thread of its own: this may be the listener's, which the pause waits for
                let h = self.me();
                std::thread::spawn(move || h.pause("voice command"));
            }
            Kind::StopSpeaking => {
                self.emit(&json!({"event": "command", "command": "stop_speaking"}));
            }
            _ => {}
        }
    }

    // -- one-shot services ----------------------------------------------------------------------

    fn transcribe_op(&self, a: &Value) -> Result<Value, OpError> {
        let raw = pcm(a, "pcm_b64")?;
        if a.get("sr").is_some_and(|sr| sr.as_u64() != Some(SR as u64)) {
            return Err(bad("send 16 kHz mono 16-bit PCM"));
        }
        if raw.len() > MAX_TRANSCRIBE_S * SR * 2 {
            return Err(bad(format!("audio over {MAX_TRANSCRIBE_S} s")));
        }
        let h = self.me();
        let r = (self.hear).run(move || h.transcribe(&pcm16_to_float(&raw)));
        r.map(|t| t.to_json()).map_err(failed)
    }

    /// A few seconds of the room, which the user asked Brahma to listen to: {heard: the kinds of
    /// sound in words, words: what is sung or said, "" without Parakeet, ms}.
    fn sounds_op(&self, a: &Value) -> Result<Value, OpError> {
        let raw = pcm(a, "pcm_b64")?;
        if raw.len() > MAX_SOUNDS_S * SR * 2 {
            return Err(bad(format!("audio over {MAX_SOUNDS_S} s")));
        }
        if !models::SOUNDS.installed(&self.o.home) {
            return Err(OpError::new("no_sounds", models::NO_SOUNDS));
        }
        let h = self.me();
        let r = self.hear.run(move || {
            let (t, audio) = (Instant::now(), pcm16_to_float(&raw));
            let sounds = h.sounds.get(|| {
                h.has_runtime()?;
                Sounds::open(&models::SOUNDS.path(&h.o.home))
            })?;
            let heard = sounds.hear(&audio)?;
            let any = !heard.clear.is_empty() || !heard.maybe.is_empty();
            let words = match any && models::STT.installed(&h.o.home) {
                true => h.transcribe(&audio)?.text,
                false => String::new(),
            };
            let ms = (t.elapsed().as_secs_f64() * 1e3).round();
            Ok(json!({"heard": heard.text(), "words": words, "ms": ms}))
        });
        r.map_err(failed)
    }

    /// {text, engine: auto | kokoro | pocket | say, voice?, speed?, rate?} -> a WAV and how it went.
    fn tts(&self, a: &Value) -> Result<Value, OpError> {
        let text = a["text"].as_str().unwrap_or("").to_owned();
        if text.trim().is_empty() {
            return Err(bad("nothing to say"));
        }
        if text.chars().count() > tts::MAX_TEXT {
            return Err(bad(format!("text over {} characters", tts::MAX_TEXT)));
        }
        let voice = a["voice"].as_str().filter(|v| !v.is_empty());
        let voice = voice.map(str::to_owned);
        let speed = a["speed"].as_f64().unwrap_or(1.0) as f32;
        let rate = a["rate"].as_u64().map(|r| r as u32);
        let engine = a["engine"].as_str().unwrap_or("auto").to_owned();
        let h = self.me();
        let r = self.speak.run(move || {
            let has_pocket = models::POCKET.installed(&h.o.home);
            let (mut voice, mut engine) = (voice, engine.as_str());
            if engine == "auto"
                && pocket::VOICES
                    .iter()
                    .any(|(id, _)| Some(*id) == voice.as_deref())
            {
                // another node of the mesh asks for a voice by its name alone
                if has_pocket {
                    engine = "pocket";
                } else {
                    voice = None;
                }
            }
            let auto = engine == "auto";
            let speech = if (auto || engine == "kokoro") && h.has_kokoro() {
                let voice = voice.as_deref().unwrap_or(tts::DEFAULT_VOICE);
                h.kokoro()?.synthesize(&text, voice, speed)?
            } else if (auto || engine == "pocket") && has_pocket {
                let voice = voice.as_deref().unwrap_or(pocket::VOICES[0].0);
                h.pocket()?.speak(&text, voice)?
            } else if (auto || engine == "say") && tts::say_available() {
                let voice = match engine {
                    "say" => voice,
                    _ => tts::best_say_voice("en_US"),
                };
                tts::say_synthesize(&text, voice.as_deref(), rate, &h.o.home.join("run"))?
            } else {
                return Err(models::NO_VOICE.to_owned());
            };
            let mut out = speech.to_json();
            out["wav_b64"] = B64
                .encode(tts::wav_bytes(&speech.samples, speech.sr))
                .into();
            Ok(out)
        });
        r.map_err(failed)
    }

    fn voices(&self, _: &Value) -> Result<Value, OpError> {
        let home = &self.o.home;
        let kokoro = if self.has_kokoro() {
            tts::voices(&models::TTS.path(home))
        } else {
            Vec::new()
        };
        let pocket: Vec<Value> = if models::POCKET.installed(home) {
            (pocket::VOICES.iter())
                .map(|(id, name)| json!({"id": id, "name": name}))
                .collect()
        } else {
            Vec::new()
        };
        let say = tts::say_voices().iter().map(|v| v.to_json()).collect();
        let default = if !kokoro.is_empty() {
            format!("kokoro:{}", tts::DEFAULT_VOICE)
        } else if !pocket.is_empty() {
            format!("pocket:{}", pocket::VOICES[0].0)
        } else {
            "say".to_owned()
        };
        Ok(
            json!({"kokoro": kokoro, "pocket": pocket, "say": Value::Array(say), "default": default}),
        )
    }

    fn ambient(&self, a: &Value) -> Result<Value, OpError> {
        let minutes = a["minutes"].as_f64().filter(|m| *m > 0.0);
        let most = a["max_chars"].as_u64().unwrap_or(12_000) as usize;
        let now = auth::now();
        let mut st = self.state();
        let items = st.ambient.recent(minutes, now);
        let newest = &items[items.len().saturating_sub(500)..];
        let items: Vec<Value> = newest
            .iter()
            .map(|h| json!({"t": h.t, "speaker": h.speaker, "text": h.text}))
            .collect();
        let transcript = st.ambient.transcript(minutes, most, now, clock);
        Ok(json!({"items": items, "transcript": transcript, "minutes": listen::AMBIENT_MINUTES}))
    }

    fn ambient_clear(&self, _: &Value) -> Result<Value, OpError> {
        self.state().ambient.clear();
        Ok(json!({"cleared": true}))
    }

    /// Loads the models a voice chat will need, so that the first answer doesn't wait for them.
    fn warm(&self, a: &Value) -> Result<Value, OpError> {
        let mut out = Map::new();
        let since = |t: Instant| ((t.elapsed().as_secs_f64() * 100.0).round() / 100.0).into();
        if a.get("tts").map_or(true, truthy) && self.has_kokoro() {
            let (h, t) = (self.me(), Instant::now());
            (self.speak.run(move || h.kokoro().map(drop))).map_err(failed)?;
            out.insert("tts_s".into(), since(t));
        }
        if truthy(&a["stt"]) && models::STT.installed(&self.o.home) {
            let (h, t) = (self.me(), Instant::now());
            (self.hear.run(move || h.stt().map(drop))).map_err(failed)?;
            out.insert("stt_s".into(), since(t));
        }
        Ok(out.into())
    }

    // -- plugins --------------------------------------------------------------------------------

    pub(super) fn plugin(&self, name: &str, op: &str, mut args: Value) -> Result<Value, OpError> {
        let Some(p) = self.plugins.iter().find(|p| p.name() == name) else {
            return Err(OpError::new("unknown_op", format!("no plugin {name:?}")));
        };
        if args.is_null() {
            args = json!({});
        }
        if !part_on(&self.o.home, "vision") {
            match op {
                "heartbeat" => args = json!({"want": false}), // the camera goes off
                "status" | "pause" | "watch_stop" => {}
                _ => return Err(OpError::new("capability_off", VISION_OFF)),
            }
        }
        p.handle(op, args)
    }

    // -- the host's life ------------------------------------------------------------------------

    /// Starts the watchdog.
    pub(super) fn start(&self) {
        let me = self.me.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(h) = me.upgrade() else { return };
            h.look_after();
            let gone = h.o.parent.filter(|p| !alive(*p));
            if let Some(p) = gone {
                log::info!("parent {p} is gone; exiting");
                return h.shutdown();
            }
            let subscribers = h.subs.lock().unwrap().len();
            let (last, listening) = {
                let st = h.state();
                (st.last_activity, st.listening)
            };
            if idle(auth::now(), last, listening, subscribers) {
                log::info!("idle; exiting");
                return h.shutdown();
            }
        });
    }

    pub(super) fn shutdown(&self) {
        *self.stopped.0.lock().unwrap() = true;
        self.stopped.1.notify_all();
    }

    /// Returns after `shutdown`, with the microphone and the plugins off.
    pub(super) fn wait(&self) {
        let mut stopped = self.stopped.0.lock().unwrap();
        while !*stopped {
            stopped = self.stopped.1.wait(stopped).unwrap();
        }
        drop(stopped);
        self.state().listening = false;
        self.stop_ears();
        self.speakers.stop();
        for p in &self.plugins {
            p.stop();
        }
    }
}

fn no_such_mode() -> OpError {
    bad("mode is direct or ambient")
}

/// Whose sound a `listen` asks for besides the microphone.
fn call_capture(a: &Value) -> Result<Option<String>, OpError> {
    let cc = &a["call_capture"];
    if !truthy(cc) {
        return Ok(None);
    }
    if !truthy(&a["consent"]) {
        return Err(OpError::new(
            "refused",
            "call capture needs the consent box checked: in some places everyone on a call must \
             agree before it is transcribed",
        ));
    }
    let app = cc.as_str().unwrap_or("all").to_lowercase();
    let name = app.replace(['.', '-', ','], "");
    if name.is_empty() || !name.chars().all(char::is_alphanumeric) {
        return Err(bad(
            "call capture app must be a name like zoom, teams, meet, facetime, all",
        ));
    }
    Ok(Some(app))
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
