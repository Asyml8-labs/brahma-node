// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma's engine for the phone and tablet apps, as a small C API (include/brahma_mobile.h).
//!
//! The apps call it when they are away from a desktop node: open a converted model folder, then
//! ask for replies that stream back through a callback. Swift calls it directly (a static library
//! in an XCFramework); Kotlin through a JNI shim in the Android app. Everything crosses the
//! boundary as UTF-8 C strings and JSON, so neither side shares a struct layout with the other.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::atomic::Ordering;

use brahma_engine::about::{self, Topic};
use brahma_engine::chat::{Chat, Done, Generate, Options};
use brahma_engine::jinja::{Clock, Value as Jinja};
use brahma_engine::sample::Params;
use brahma_engine::KvType;
use brahma_kernels::Dtype;
use serde_json::{json, Value};

/// An open model: what brahma_open returns and every other call takes.
pub struct BrahmaChat {
    chat: Chat,
}

/// Called with each piece of reply text (UTF-8, NUL-terminated, valid only during the call).
/// Return nonzero to keep going, 0 to stop the reply.
pub type TextCallback = extern "C" fn(user: *mut c_void, text: *const c_char) -> c_int;

fn cstr<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Ok("");
    }
    // Safety: the caller passes a NUL-terminated string that outlives the call.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| "argument is not UTF-8".to_string())
}

fn out(s: String) -> *mut c_char {
    CString::new(s.replace('\0', ""))
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

fn set_err(err: *mut *mut c_char, msg: String) {
    if !err.is_null() {
        // Safety: the caller passes a pointer to a writable char* (or NULL).
        unsafe { *err = out(msg) };
    }
}

fn json_obj(s: &str) -> Result<Value, String> {
    if s.trim().is_empty() {
        return Ok(json!({}));
    }
    let v: Value = serde_json::from_str(s).map_err(|e| format!("bad JSON: {e}"))?;
    if v.is_object() {
        Ok(v)
    } else {
        Err("expected a JSON object".into())
    }
}

/// Options JSON: {"dtype": "q8_0", "kv": "f16", "expert_budget_mb": 1024, "threads": 4}, all optional.
pub fn options(v: &Value) -> Result<Options, String> {
    let mut o = Options::default();
    if let Some(d) = v.get("dtype").and_then(Value::as_str) {
        o.dtype = Dtype::parse(d).map_err(|e| e.to_string())?;
    }
    if let Some(k) = v.get("kv").and_then(Value::as_str) {
        o.kv = KvType::parse(k).map_err(|e| e.to_string())?;
    }
    if let Some(mb) = v.get("expert_budget_mb").and_then(Value::as_u64) {
        o.expert_budget = (mb as usize) << 20;
    }
    if let Some(t) = v.get("threads").and_then(Value::as_u64) {
        o.threads = (t as usize).max(1);
    }
    Ok(o)
}

/// Generate JSON: {"temperature", "top_p", "top_k", "repetition_penalty", "max_tokens", "seed",
/// "now": "YYYY-MM-DDTHH:MM:SS" (the time a chat template prints; the device's local time when
/// absent)}.
pub fn generate(v: &Value) -> Result<Generate, String> {
    let f = |k: &str, d: f64| v.get(k).and_then(Value::as_f64).unwrap_or(d);
    let now = match v.get("now").and_then(Value::as_str) {
        Some(s) => parse_now(s).ok_or_else(|| format!("now {s:?} is not YYYY-MM-DDTHH:MM:SS"))?,
        None => Clock::now_local(),
    };
    Ok(Generate {
        params: Params {
            temperature: f("temperature", 0.0) as f32,
            top_p: f("top_p", 1.0) as f32,
            top_k: f("top_k", 0.0) as usize,
            repetition_penalty: f("repetition_penalty", 1.0) as f32,
        },
        max_tokens: f("max_tokens", 512.0) as usize,
        seed: v.get("seed").and_then(Value::as_u64).unwrap_or(0),
        now,
    })
}

/// "YYYY-MM-DD", optionally with "THH:MM" or "THH:MM:SS".
fn parse_now(s: &str) -> Option<Clock> {
    let (date, time) = s.split_once('T').unwrap_or((s, "00:00:00"));
    let num = |x: Option<&str>| x?.parse::<u32>().ok();
    let mut d = date.splitn(3, '-');
    let year = d.next()?.parse::<i32>().ok()?;
    let (month, day) = (num(d.next())?, num(d.next())?);
    let mut t = time.splitn(3, ':');
    let (hour, minute) = (num(t.next())?, num(t.next())?);
    let second = match t.next() {
        Some(x) => num(Some(x))?,
        None => 0,
    };
    let ok = (1..=12).contains(&month)
        && (1..=31).contains(&day)
        && hour < 24
        && minute < 60
        && second < 60;
    ok.then_some(Clock {
        year,
        month,
        day,
        hour,
        minute,
        second,
    })
}

/// Messages JSON: [{"role": "user", "content": "..."}, ...].
pub fn messages(s: &str) -> Result<Vec<Value>, String> {
    let v: Value = serde_json::from_str(s).map_err(|e| format!("bad messages JSON: {e}"))?;
    let Value::Array(a) = v else {
        return Err("messages must be a JSON array".into());
    };
    if a.is_empty() {
        return Err("no messages".into());
    }
    if a.iter()
        .any(|m| m.get("role").and_then(Value::as_str).is_none())
    {
        return Err("a message has no role".into());
    }
    Ok(a)
}

fn done_json(d: &Done, reads: u64) -> String {
    json!({
        "reason": d.reason,
        "prompt_tokens": d.prompt_tokens,
        "new_tokens": d.new_tokens,
        "prompt_secs": d.prompt_secs,
        "decode_secs": d.decode_secs,
        "tok_s": if d.decode_secs > 0.0 { d.new_tokens as f64 / d.decode_secs } else { 0.0 },
        "expert_reads": reads,
    })
    .to_string()
}

/// Opens the model folder `dir` (arch.json, dense.safetensors, experts/, tokenizer/). NULL on
/// failure, with the reason in *err (free it with brahma_free).
///
/// # Safety
/// `dir` and `options_json` are NUL-terminated UTF-8 (options may be NULL); `err` is NULL or a
/// writable pointer.
#[no_mangle]
pub unsafe extern "C" fn brahma_open(
    dir: *const c_char,
    options_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut BrahmaChat {
    let r = (|| {
        let dir = cstr(dir)?;
        let o = options(&json_obj(cstr(options_json)?)?)?;
        Chat::open(Path::new(dir), &o).map_err(|e| e.to_string())
    })();
    match r {
        Ok(chat) => Box::into_raw(Box::new(BrahmaChat { chat })),
        Err(e) => {
            set_err(err, e);
            ptr::null_mut()
        }
    }
}

/// Generates the assistant's reply to `messages_json`, streaming text to `cb`. Blocks until the
/// reply ends; run it off the UI thread. Returns a JSON object (free with brahma_free):
/// {"reason": "stop"|"length"|"cancel", "prompt_tokens", "new_tokens", "tok_s", ...} or
/// {"error": "..."}.
///
/// # Safety
/// `chat` came from brahma_open and is not closed; the strings are NUL-terminated UTF-8
/// (`generate_json` may be NULL); `cb` is safe to call with `user` from this thread.
#[no_mangle]
pub unsafe extern "C" fn brahma_reply(
    chat: *const BrahmaChat,
    messages_json: *const c_char,
    generate_json: *const c_char,
    cb: Option<TextCallback>,
    user: *mut c_void,
) -> *mut c_char {
    let Some(c) = chat.as_ref() else {
        return out(json!({"error": "no model open"}).to_string());
    };
    let r = (|| {
        let mut msgs = messages(cstr(messages_json)?)?;
        let g = generate(&json_obj(cstr(generate_json)?)?)?;
        let say = |piece: &str| match (cb, CString::new(piece.replace('\0', ""))) {
            (Some(f), Ok(s)) => f(user, s.as_ptr()) != 0,
            _ => true,
        };
        // as the desktop's chat (chatapi/page.rs): Brahma's own facts, and the founder's fixed reply
        match about::topic_of(&msgs) {
            Topic::Founder(reply) => {
                say(&reply);
                return Ok(None);
            }
            Topic::Brahma(facts) => {
                msgs = about::with_facts(&msgs, &facts);
                let (mut once, mut again) = (about::Once::default(), false);
                let mut d = c
                    .chat
                    .reply(&Jinja::from_json(&Value::Array(msgs)), &g, |piece| {
                        let new = once.add(piece);
                        again = new.is_none();
                        new.is_some_and(|t| t.is_empty() || say(t))
                    })
                    .map_err(|e| e.to_string())?;
                if again {
                    d.reason = "stop";
                } else if d.reason != "cancel" && !once.rest().is_empty() {
                    say(once.rest());
                }
                return Ok(Some(d));
            }
            Topic::Other => {}
        }
        c.chat
            .reply(&Jinja::from_json(&Value::Array(msgs)), &g, say)
            .map(Some)
            .map_err(|e| e.to_string())
    })();
    out(match r {
        Ok(Some(d)) => done_json(&d, c.chat.expert_reads()),
        Ok(None) => {
            json!({"reason": "stop", "prompt_tokens": 0, "new_tokens": 0, "prompt_secs": 0.0,
                           "decode_secs": 0.0, "tok_s": 0.0, "expert_reads": c.chat.expert_reads()})
            .to_string()
        }
        Err(e) => json!({ "error": e }).to_string(),
    })
}

/// Stops the reply in progress (from any thread); brahma_reply returns with reason "cancel".
///
/// # Safety
/// `chat` came from brahma_open and is not closed.
#[no_mangle]
pub unsafe extern "C" fn brahma_cancel(chat: *const BrahmaChat) {
    if let Some(c) = chat.as_ref() {
        c.chat.canceller().store(true, Ordering::SeqCst);
    }
}

/// Closes a model opened by brahma_open (no reply may be running on it).
///
/// # Safety
/// `chat` came from brahma_open and is closed once.
#[no_mangle]
pub unsafe extern "C" fn brahma_close(chat: *mut BrahmaChat) {
    if !chat.is_null() {
        drop(Box::from_raw(chat));
    }
}

/// Frees a string this library returned.
///
/// # Safety
/// `s` came from this library and is freed once.
#[no_mangle]
pub unsafe extern "C" fn brahma_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times() {
        let c = |year, month, day, hour, minute, second| Clock {
            year,
            month,
            day,
            hour,
            minute,
            second,
        };
        assert_eq!(
            parse_now("2026-12-20T09:05:07"),
            Some(c(2026, 12, 20, 9, 5, 7))
        );
        assert_eq!(
            parse_now("2026-12-20T23:59"),
            Some(c(2026, 12, 20, 23, 59, 0))
        );
        assert_eq!(parse_now("2026-12-20"), Some(c(2026, 12, 20, 0, 0, 0)));
        assert_eq!(parse_now("2026-13-01"), None);
        assert_eq!(parse_now("2026-12-20T24:00:00"), None);
        assert_eq!(parse_now("2026-12-20T10"), None);
        assert_eq!(parse_now("yesterday"), None);
    }

    #[test]
    fn json_arguments() {
        let o = options(&json!({"dtype": "q4_k", "expert_budget_mb": 300, "threads": 2})).unwrap();
        assert_eq!(
            (o.dtype, o.expert_budget, o.threads),
            (Dtype::Q4K, 300 << 20, 2)
        );
        assert!(options(&json!({"dtype": "q3"})).is_err());
        let g =
            generate(&json!({"temperature": 0.7, "max_tokens": 9, "now": "2027-01-11T08:30:00"}))
                .unwrap();
        assert_eq!((g.max_tokens, g.now.month, g.now.hour), (9, 1, 8));
        assert!((g.params.temperature - 0.7).abs() < 1e-6);
        assert!(generate(&json!({"now": "soon"})).is_err());
        let m = messages(r#"[{"role":"system","content":"x"},{"role":"user","content":"hi"}]"#)
            .unwrap();
        assert_eq!(m[1]["content"], "hi");
        assert!(messages("[]").is_err());
        assert!(messages(r#"[{"content":"hi"}]"#).is_err());
    }

    #[test]
    fn open_reports_why() {
        let dir = CString::new("/nonexistent/model").unwrap();
        let mut err: *mut c_char = ptr::null_mut();
        let h = unsafe { brahma_open(dir.as_ptr(), ptr::null(), &mut err) };
        assert!(h.is_null());
        let msg = unsafe { CStr::from_ptr(err) }.to_str().unwrap().to_string();
        unsafe { brahma_free(err) };
        assert!(msg.contains("arch.json"), "{msg}");
        let r =
            unsafe { brahma_reply(ptr::null(), ptr::null(), ptr::null(), None, ptr::null_mut()) };
        let s = unsafe { CStr::from_ptr(r) }.to_str().unwrap().to_string();
        unsafe { brahma_free(r) };
        assert!(s.contains("no model open"));
    }
}
