// SPDX-License-Identifier: AGPL-3.0-only
//! What the node's front does with the senses host besides the dashboard's routes (web.rs): it
//! speaks the chat's replies and reads the room's transcript for them (`ask`), and it serves speech
//! to the LAN mesh (`serve`), where a node without a model asks one that has it.
//!
//! ```text
//! op            request                                   reply
//! speech_tts    {text, voice?}                            {wav_b64, sr, ms, audio_s, engine, voice}
//! speech_stt    {pcm_b64 (16 kHz mono int16), sr: 16000}  {text, model, ms, audio_s}
//! speech_status {}                                        what this node can serve
//! ```
//!
//! Private by default (`--speech-service private`): the ops answer only on the LAN mesh port,
//! where members are admitted by the mesh key (or mTLS). The federation port refuses them
//! (server.rs), and a reply's words never go to a federated or untrusted member, so a user's
//! audio and Brahma's replies never go to an internet peer. "off" refuses every remote call.
//! Sizes are checked before anything is decoded.
//!
//! The node says how to start the host with the control op `senses` (`control`).

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use super::client::{Client, Error, Launch, START_WAIT};
use super::look::Looks;
use super::plugin::OpError;
use super::sound::Sounds;
use super::{ears, eyes_mesh, host, part_on};
use crate::coordinator::nodelink;
use crate::hosting::Route;
use crate::server::Engine;

/// The speech ops a LAN member may call.
pub const OPS: [&str; 3] = ["speech_tts", "speech_stt", "speech_status"];
pub const MAX_TTS_CHARS: usize = 1000;
const MAX_STT_S: usize = 30;
const SR: usize = 16000;
const MAX_STT_B64: usize = MAX_STT_S * SR * 2 * 4 / 3 + 8;
const MAX_VOICE_CHARS: usize = 40;
/// One piece of speech or one clip.
const JOB: Duration = Duration::from_secs(60);
/// A whole text spoken into a file.
const FILE: Duration = Duration::from_secs(300);
/// The room's transcript.
const AMBIENT: Duration = Duration::from_secs(5);

/// This machine's senses host, as the node said to start it.
pub struct Voice {
    pub client: Client,
    /// LAN members may ask for speech
    service: bool,
    pub(super) looks: Arc<Looks>,
    pub(super) sounds: Arc<Sounds>,
    pub(super) mesh_eyes: Arc<eyes_mesh::Seen>,
}

const HOST_DOWN: &str = "The senses host is not running. It starts when a chat page turns the \
    camera or voice on.";

impl Voice {
    pub fn new(launch: Launch, service: bool) -> Voice {
        Voice {
            client: Client::new(launch),
            service,
            looks: Arc::default(),
            sounds: Arc::default(),
            mesh_eyes: Arc::default(),
        }
    }

    /// Whether `part` of Brahma Perception is on in Settings.
    pub(super) fn on(&self, part: &str) -> bool {
        part_on(&self.client.launch().home, part)
    }

    /// What this machine can do, without asking the host.
    pub(super) fn available(&self) -> Value {
        let l = self.client.launch();
        let kokoro = !l.args.iter().any(|a| a == "--without-kokoro");
        // the listener comes with the Python package, which knows where it is
        let apple = ears::macos_major() >= 26
            && (l.env.contains_key("BRAHMA_EARS_BIN") || ears::available(&l.home));
        host::available(&l.home, kokoro, apple)
    }

    /// `Client::call` off the async threads.
    pub(super) async fn call(
        &self,
        op: &'static str,
        args: Value,
        timeout: Duration,
        wait: Duration,
    ) -> Result<Value, Error> {
        let c = self.client.clone();
        tokio::task::spawn_blocking(move || c.call(op, &args, timeout, Some(wait)))
            .await
            .unwrap_or_else(|e| Err(Error::Failed(e.to_string())))
    }

    /// One op of the camera. Never starts a host: only a page's heartbeat does.
    pub(super) async fn eyes(
        &self,
        op: &'static str,
        args: Value,
        timeout: Duration,
    ) -> Result<Value, OpError> {
        let c = self.client.clone();
        let args = json!({"name": "eyes", "op": op, "args": args});
        match tokio::task::spawn_blocking(move || c.call("plugin", &args, timeout, None)).await {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(Error::Refused(e))) => Err(e),
            Ok(Err(_)) => Err(OpError::new("host_down", HOST_DOWN)),
            Err(e) => Err(OpError::new("failed", e.to_string())),
        }
    }
}

/// Control op `senses` {home, exe, args, env, service}: how the senses host is started, and
/// whether LAN members may ask for speech ("private") or not ("off").
pub fn control(engine: &Engine, req: &Value) -> Value {
    let launch: Launch = match serde_json::from_value(req.clone()) {
        Ok(l) => l,
        Err(e) => return json!({"ok": false, "error": format!("senses: {e}")}),
    };
    if !launch.home.is_absolute() {
        return json!({"ok": false, "error": "senses: home is not an absolute path"});
    }
    let mut now = engine.voice.write().unwrap();
    let mut next = Voice::new(launch.clone(), req["service"] == "private");
    if let Some(v) = now.as_ref() {
        v.client.relaunch(launch); // it keeps its backoff
        next.client = v.client.clone();
        next.looks = v.looks.clone();
        next.sounds = v.sounds.clone();
        next.mesh_eyes = v.mesh_eyes.clone();
    }
    *now = Some(Arc::new(next));
    json!({"ok": true})
}

fn voice(engine: &Engine) -> Result<Arc<Voice>, String> {
    engine
        .voice()
        .ok_or_else(|| "SensesUnavailable: the node is starting; try again in a moment".to_string())
}

/// The chat's `front_eyes`, `front_sounds`, `front_ambient`, `front_tts` and `front_mesh_tts`
/// (chatapi/senses.rs) and the
/// generation service's `front_speech` (generate/service.rs), which are answered here; None for
/// any other op.
pub async fn ask(engine: &Engine, op: &str, req: &Value) -> Option<Result<Value, String>> {
    Some(match op {
        "front_eyes" => voice(engine).map(|v| v.looks.for_chat(&req["eyes"])),
        "front_sounds" => voice(engine).map(|v| v.sounds.for_chat(&req["sounds"])),
        "front_ambient" => ambient(engine, req).await,
        "front_tts" => synthesize(engine, req).await,
        "front_mesh_tts" => mesh_tts(engine, req).await,
        "front_speech" => speak_file(engine, req).await,
        _ => return None,
    })
}

/// The room's transcript and the minutes it covers; empty while the host is down (the chat goes
/// on without it).
async fn ambient(engine: &Engine, req: &Value) -> Result<Value, String> {
    let args = json!({"max_chars": req["max_chars"]});
    let r = voice(engine)?
        .call("ambient", args, AMBIENT, Duration::ZERO)
        .await
        .unwrap_or_default();
    let minutes = r["minutes"].as_u64();
    Ok(json!({"transcript": r["transcript"].as_str().unwrap_or(""),
             "minutes": minutes.unwrap_or(brahma_senses::listen::AMBIENT_MINUTES as u64)}))
}

/// One piece of a reply.
async fn synthesize(engine: &Engine, req: &Value) -> Result<Value, String> {
    let v = voice(engine)?;
    let r = v.call("tts", req.clone(), JOB, START_WAIT).await;
    r.map_err(|e| e.to_string())
}

/// Speech for a file (`brahma generate speech`, /speak), which may be long: whoever asks gives up
/// first (`generate_timeout_s`).
async fn speak_file(engine: &Engine, req: &Value) -> Result<Value, String> {
    let v = voice(engine)?;
    let r = v.call("speak_file", req.clone(), FILE, START_WAIT).await;
    r.map_err(|e| e.to_string())
}

/// Whether a member's report says it can speak.
fn speaks(report: &Value) -> bool {
    ["tts", "pocket", "say"]
        .iter()
        .any(|k| report["senses"][k] == true)
}

/// Whether the member on `route` may be sent a reply's words: a trusted one on this LAN.
fn may_read_replies(route: &Route) -> bool {
    route.trusted && route.cert.is_none() && route.via.is_none()
}

/// Speech from a LAN member that has a voice, for a node with none. Never a federated peer and
/// never a member outside the trusted scope, in any privacy mode: the text is the reply's own
/// words, which even a mesh-mode chat shows an untrusted member nothing of.
async fn mesh_tts(engine: &Engine, req: &Value) -> Result<Value, String> {
    let text = req["text"].as_str().unwrap_or("");
    let mut payload = json!({"text": text.chars().take(MAX_TTS_CHARS).collect::<String>()});
    if let Some(v) = req["voice"].as_str().filter(|v| !v.is_empty()) {
        payload["voice"] = v.into();
    }
    if let Some(c) = engine.coordinator() {
        for (node, report) in c.fresh_reports() {
            if node == c.node_id || !speaks(&report) {
                continue;
            }
            let Ok(route) = nodelink::route_to(engine, node).await else {
                continue;
            };
            if !may_read_replies(&route) {
                continue;
            }
            return nodelink::call_on(engine, &route, "speech_tts", &payload, JOB).await;
        }
    }
    Err(
        "RuntimeError: no text-to-speech on this node or its LAN mesh: brahma models add tts"
            .into(),
    )
}

/// A speech op's arguments for the host, checked: its op and args; None for `speech_status`.
fn checked(op: &str, p: &Value) -> Result<Option<(&'static str, Value)>, String> {
    let bad = |m: String| Err(format!("ValueError: {op}{m}"));
    match op {
        "speech_status" => Ok(None),
        "speech_tts" => {
            let Some(text) = p["text"].as_str().filter(|t| !t.trim().is_empty()) else {
                return bad(" needs text".into());
            };
            if text.chars().count() > MAX_TTS_CHARS {
                return bad(format!(": text over {MAX_TTS_CHARS} characters"));
            }
            let mut args = json!({"text": text});
            if let Some(v) = p["voice"].as_str() {
                args["voice"] = v.chars().take(MAX_VOICE_CHARS).collect::<String>().into();
            }
            Ok(Some(("tts", args)))
        }
        "speech_stt" => {
            use base64::Engine as _;
            let Some(b) = p["pcm_b64"].as_str().filter(|b| !b.is_empty()) else {
                return bad(" needs pcm_b64 (16 kHz mono 16-bit PCM)".into());
            };
            if b.len() > MAX_STT_B64 {
                return bad(format!(": audio over {MAX_STT_S} s"));
            }
            if !p["sr"].is_null() && p["sr"].as_f64() != Some(SR as f64) {
                return bad(": send 16 kHz audio".into());
            }
            let b64 = base64::engine::general_purpose::STANDARD;
            if b64.decode(b).is_err() {
                return bad(": pcm_b64 is not base64".into());
            }
            Ok(Some(("transcribe", json!({"pcm_b64": b, "sr": SR}))))
        }
        _ => bad(": not a speech op".into()),
    }
}

/// One of `OPS` for a LAN member.
pub async fn serve(engine: &Engine, op: &str, body: &str) -> Result<Value, String> {
    let v = voice(engine)?;
    if !v.on("hearing") {
        return Err(format!("CapabilityOff: {}", host::HEARING_OFF));
    }
    if !v.service {
        return Err("PermissionError: speech services are off on this node".into());
    }
    let p: Value = match body {
        "" => json!({}),
        b => serde_json::from_str(b).map_err(|e| format!("ValueError: {e}"))?,
    };
    let Some((op, args)) = checked(op, &p)? else {
        return Ok(v.available());
    };
    let r = v.call(op, args, JOB, START_WAIT).await;
    r.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_members_request_is_checked_before_it_reaches_the_host() {
        let err = |op, p| checked(op, &p).unwrap_err();
        for text in [json!(null), json!("  "), json!(7)] {
            assert!(err("speech_tts", json!({"text": text})).contains("needs text"));
        }
        assert!(err("speech_tts", json!({"text": "é".repeat(1001)})).contains("over 1000"));
        let ok = checked(
            "speech_tts",
            &json!({"text": "é".repeat(1000), "voice": "v".repeat(99)}),
        );
        let (op, args) = ok.unwrap().unwrap();
        assert_eq!((op, args["voice"].as_str().unwrap().len()), ("tts", 40));

        assert!(err("speech_stt", json!({})).contains("needs pcm_b64"));
        assert!(err(
            "speech_stt",
            json!({"pcm_b64": "A".repeat(MAX_STT_B64 + 1)})
        )
        .contains("30 s"));
        assert!(err("speech_stt", json!({"pcm_b64": "AAAA", "sr": 44100})).contains("16 kHz"));
        assert!(err("speech_stt", json!({"pcm_b64": "!!!!"})).contains("base64"));
        let ok = checked("speech_stt", &json!({"pcm_b64": "AAAA", "sr": 16000}));
        assert_eq!(ok.unwrap().unwrap().0, "transcribe");
        assert_eq!(checked("speech_status", &json!({})), Ok(None));
    }

    #[test]
    fn a_reply_is_never_spoken_by_an_untrusted_or_far_member() {
        let ok = |r: Value| may_read_replies(&serde_json::from_value(r).unwrap());
        let at = "10.0.0.4:7000";
        assert!(ok(json!({"address": at, "trusted": true})));
        assert!(!ok(json!({"address": at})));
        assert!(!ok(json!({"address": at, "trusted": true, "cert": "aa"})));
        assert!(!ok(json!({"address": at, "trusted": true, "via": 7})));
    }

    #[test]
    fn a_member_speaks_with_any_engine() {
        assert!(speaks(&json!({"senses": {"tts": false, "say": true}})));
        assert!(speaks(&json!({"senses": {"pocket": true}})));
        assert!(!speaks(&json!({"senses": {"stt": true, "tts": false}})));
        assert!(!speaks(&json!({})));
    }
}
