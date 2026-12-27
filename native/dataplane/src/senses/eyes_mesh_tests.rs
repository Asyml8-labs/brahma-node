// SPDX-License-Identifier: AGPL-3.0-only
//! Who may use this node's camera from another one, and what leaves with the answer.

use brahma_vision::{jpeg, Rgb};

use super::*;

const KEY: &str = "mesh-key";
const NOW: f64 = 1_800_000_000.0;
const PRIVATE: Policy = Policy {
    private: true,
    frames: false,
};

fn sign(key: &str, service: &str, args: Value, nonce: &str) -> Value {
    let ts = NOW as i64;
    let mac = signed(key, service, &args, 2, ts, nonce).finalize();
    json!({"service": service, "args": args, "caller": 2, "ts": ts, "nonce": nonce,
           "mac": hex::encode(mac.into_bytes())})
}

fn why(r: Result<Asked, OpError>) -> (String, String) {
    let e = r.unwrap_err();
    (e.code, e.message)
}

#[test]
fn a_member_asks_once_with_the_mesh_key() {
    let seen = Seen::default();
    let ask = |req: &Value, at| check(&req.to_string(), Some(KEY), &PRIVATE, &seen, at);
    let args = json!({"parts": ["objects", "x", 3], "image_jpeg_b64": "AA", "include_image": true});
    let req = sign(KEY, "look", args, "a");
    let want = Asked {
        caller: 2,
        op: "look",
        args: json!({"parts": ["objects"], "include_image": false, "remote_caller": 2}),
    };
    assert_eq!(ask(&req, NOW), Ok(want));
    assert_eq!(why(ask(&req, NOW + 59.0)).1, "replayed request");
    let old = sign(KEY, "look", json!({}), "b");
    assert_eq!(why(ask(&old, NOW + 61.0)).1, "stale request");

    let mut forged = sign("other-key", "look", json!({}), "c");
    assert!(why(ask(&forged, NOW)).1.starts_with("bad MAC"));
    forged["mac"] = Value::Null;
    assert!(why(ask(&forged, NOW)).1.starts_with("bad MAC"));
    let mut changed = sign(KEY, "find", json!({"query": "keys"}), "d");
    changed["args"]["query"] = "a face".into();
    assert!(why(ask(&changed, NOW)).1.starts_with("bad MAC"));
    let mut other = sign(KEY, "look", json!({}), "e");
    other["caller"] = 3.into();
    assert!(why(ask(&other, NOW)).1.starts_with("bad MAC"));

    assert_eq!(
        why(ask(&sign(KEY, "smell", json!({}), "f"), NOW)).0,
        "unknown_service"
    );
    assert_eq!(why(ask(&json!({"service": "look"}), NOW)).0, "bad_request");
    let long = sign(KEY, "find", json!({"query": "x".repeat(5000)}), "g");
    assert_eq!(why(ask(&long, NOW)).0, "too_large");
}

#[test]
fn a_camera_is_not_shared_unless_the_owner_says_so() {
    let req = sign(KEY, "look", json!({}), "a").to_string();
    let seen = Seen::default();
    let local = Policy {
        private: false,
        frames: true,
    };
    let (code, m) = why(check(&req, Some(KEY), &local, &seen, NOW));
    assert!(code == "refused" && m.contains("not shared"));
    for none in [None, Some("")] {
        let m = why(check(&req, none, &PRIVATE, &seen, NOW)).1;
        assert!(m.contains("has no key"));
    }
}

#[test]
fn a_service_takes_only_its_own_arguments() {
    let find = clean("find", &json!({"query": "é".repeat(300), "threshold": 0}));
    assert_eq!(find, json!({"query": "é".repeat(200)}));
    let watch = clean("watch", &json!({"since": 4, "wait_s": 1e9}));
    assert_eq!(watch, json!({"since": 4, "wait_s": 10.0}));
    assert_eq!(clean("read_text", &json!({"x": 1})), json!({}));
}

#[tokio::test]
async fn a_caller_must_call_from_its_members_address() {
    let view = json!({"members": {"2": {"host": "10.0.0.2", "board": 0},
                                  "9": {"host": "10.0.0.9", "board": INTERNET_BOARD}}});
    let host = |n| member_host(Some(&view), n);
    assert_eq!(host(2).as_deref(), Some("10.0.0.2"));
    assert_eq!((host(3), host(9)), (None, None));
    assert_eq!(member_host(None, 2), None);
    for (from, host, ok) in [
        ("10.0.0.2", "10.0.0.2", true),
        ("::ffff:10.0.0.2", "10.0.0.2", true),
        ("10.0.0.3", "10.0.0.2", false),
        ("::1", "127.0.0.1", true),
        ("127.0.0.1", "localhost", true),
        ("fe80::1", "[fe80::1%en0]", true),
        ("127.0.0.1", "", false),
        ("127.0.0.1", "no such host", false),
    ] {
        let from = from.parse().unwrap();
        assert_eq!(same_host(from, host).await, ok, "{from} {host}");
    }
}

fn picture(noise: bool) -> Value {
    let mut x = 7u32;
    let mut pixel = |i: usize| {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if noise {
            (x >> 24) as u8
        } else {
            [120, 90, 60][i % 3]
        }
    };
    let img = Rgb {
        width: 1024,
        height: 768,
        rgb: (0..1024 * 768 * 3).map(&mut pixel).collect(),
    };
    STANDARD.encode(jpeg::encode(&img, 1024, 90)).into()
}

#[test]
fn a_reply_is_bounded_and_has_a_frame_only_when_frames_are_shared() {
    let look = json!({"text": "a cup", "image_jpeg_b64": "AAAA",
                      "report": {"objects": [], "coordinate_system": "long words"}});
    let want = json!({"text": "a cup", "report": {"objects": []}});
    assert_eq!(bounded(look.clone(), false), want);
    assert_eq!(bounded(look, true)["image_jpeg_b64"], "AAAA");

    for text in ["t", "\u{1}", "é"] {
        let huge = json!({"text": text.repeat(200_000), "summary": "s".repeat(200_000),
                          "report": {"x": "y".repeat(200_000)}, "ms": {"total": 1}});
        let r = bounded(huge, true);
        assert!(r.to_string().len() <= MAX_REPLY && r["trimmed"] == true);
        assert!(r["text"].as_str().unwrap().len() > 1000 && r["ms"]["total"] == 1);
    }

    let big = picture(true);
    assert!(big.as_str().unwrap().len() > MAX_REPLY);
    let r = bounded(json!({"text": "a cup", "image_jpeg_b64": big}), true);
    assert!(r.to_string().len() <= MAX_REPLY);
    let small = STANDARD
        .decode(r["image_jpeg_b64"].as_str().expect("a smaller frame"))
        .unwrap();
    assert!(crate::senses::eyes::decode(&small).unwrap().width < 1024);
    let full = json!({"text": "t".repeat(63_000), "image_jpeg_b64": picture(false)});
    assert!(bounded(full, true)["frame_dropped"].is_string());
}
