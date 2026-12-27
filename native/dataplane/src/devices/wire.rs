// SPDX-License-Identifier: AGPL-3.0-only
//! Attach protocol v1, the parent's half: keys, proofs, frame sealing and the raw weight format
//! (docs/attach-protocol.md). Byte for byte what brahma/devices/wire.py does for the Python
//! reference device; the golden values are in devices/fixtures/v1/crypto.json.
//!
//! * device key: HKDF-SHA256(ikm = mesh key or devices.json secret, UTF-8; no salt;
//!   info = "brahma-device-v1|" + device id), 32 bytes
//! * proofs: HMAC-SHA256(key, "brahma-attach-v1|" role "|" device id "|" device nonce
//!   parent nonce u32-LE(parent node id)), role "parent" or "device"
//! * session keys: HKDF-SHA256(key, salt = device nonce || parent nonce,
//!   info = "brahma-attach-v1|session"), 64 bytes: device-to-parent key, then parent-to-device
//! * a frame on the wire: seq (u64 LE) || body. Handshake frames have seq 0 and a clear body;
//!   every later frame has seq 1, 2, ... per direction and an AES-256-GCM body (nonce = the
//!   4-byte direction tag || seq header, aad = the seq header).

use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use prost::Message;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use sha2::{Digest, Sha256};

use super::apb;
use super::apb::frame::Kind;

pub const VERSION: u32 = 1;
pub const PROTOCOL: &[u8] = b"brahma-attach-v1";
pub const PATH: &str = "/brahma/attach/v1";
pub const NONCE_BYTES: usize = 32;
pub const KEY_BYTES: usize = 32;
/// bytes per WebSocket message
pub const MAX_MESSAGE: usize = 8 << 20;
/// weight bytes per WeightChunk
pub const CHUNK: usize = 1 << 20;
pub const HEARTBEAT_S: f64 = 2.0;
pub const IDLE_CLOSE_S: f64 = 10.0;
/// direction tags in the AES-GCM nonce
pub const D2P: [u8; 4] = *b"d2p\0";
pub const P2D: [u8; 4] = *b"p2d\0";

/// The peer broke the protocol; the connection must close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError(pub String);

impl std::fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProtocolError {}

fn perr(s: impl Into<String>) -> ProtocolError {
    ProtocolError(s.into())
}

fn hkdf(ikm: &[u8], salt: Option<&[u8]>, info: &[u8], out: &mut [u8]) {
    Hkdf::<Sha256>::new(salt, ikm)
        .expand(info, out)
        .expect("HKDF output of at most 64 bytes");
}

pub fn device_key(mesh_key: &str, device_id: &str) -> [u8; KEY_BYTES] {
    let mut info = b"brahma-device-v1|".to_vec();
    info.extend_from_slice(device_id.as_bytes());
    let mut k = [0u8; KEY_BYTES];
    hkdf(mesh_key.as_bytes(), None, &info, &mut k);
    k
}

fn proof(role: &[u8], key: &[u8], device_id: &str, dn: &[u8], pn: &[u8], node: u32) -> [u8; 32] {
    let mut m = Hmac::<Sha256>::new_from_slice(key).expect("HMAC takes any key");
    for part in [
        PROTOCOL,
        b"|",
        role,
        b"|",
        device_id.as_bytes(),
        b"|",
        dn,
        pn,
        &node.to_le_bytes(),
    ] {
        m.update(part);
    }
    m.finalize().into_bytes().into()
}

pub fn parent_proof(key: &[u8], device_id: &str, dn: &[u8], pn: &[u8], node: u32) -> [u8; 32] {
    proof(b"parent", key, device_id, dn, pn, node)
}

pub fn device_proof(key: &[u8], device_id: &str, dn: &[u8], pn: &[u8], node: u32) -> [u8; 32] {
    proof(b"device", key, device_id, dn, pn, node)
}

/// -> (device-to-parent key, parent-to-device key)
pub fn session_keys(key: &[u8], dn: &[u8], pn: &[u8]) -> ([u8; 32], [u8; 32]) {
    let mut salt = dn.to_vec();
    salt.extend_from_slice(pn);
    let mut info = PROTOCOL.to_vec();
    info.extend_from_slice(b"|session");
    let mut okm = [0u8; 2 * KEY_BYTES];
    hkdf(key, Some(&salt), &info, &mut okm);
    let (mut a, mut b) = ([0u8; 32], [0u8; 32]);
    a.copy_from_slice(&okm[..32]);
    b.copy_from_slice(&okm[32..]);
    (a, b)
}

/// The frame kinds that travel in the clear (seq 0): the handshake and an Error.
fn clear_kind(k: &Option<Kind>) -> bool {
    matches!(
        k,
        Some(Kind::Hello(_) | Kind::Challenge(_) | Kind::Proof(_) | Kind::Error(_))
    )
}

pub fn kind_name(k: &Option<Kind>) -> &'static str {
    match k {
        None => "nothing",
        Some(Kind::Hello(_)) => "hello",
        Some(Kind::Challenge(_)) => "challenge",
        Some(Kind::Proof(_)) => "proof",
        Some(Kind::Capabilities(_)) => "capabilities",
        Some(Kind::Assign(_)) => "assign",
        Some(Kind::WeightChunk(_)) => "weight_chunk",
        Some(Kind::Loaded(_)) => "loaded",
        Some(Kind::Release(_)) => "release",
        Some(Kind::Call(_)) => "call",
        Some(Kind::Result(_)) => "result",
        Some(Kind::Heartbeat(_)) => "heartbeat",
        Some(Kind::Goodbye(_)) => "goodbye",
        Some(Kind::Error(_)) => "error",
    }
}

pub fn frame(kind: Kind) -> apb::Frame {
    apb::Frame { kind: Some(kind) }
}

/// A handshake frame: seq 0, then the Frame protobuf in the clear.
pub fn clear(f: &apb::Frame) -> Result<Vec<u8>, ProtocolError> {
    if !clear_kind(&f.kind) {
        return Err(perr(format!(
            "{} may not be sent in the clear",
            kind_name(&f.kind)
        )));
    }
    let mut out = 0u64.to_le_bytes().to_vec();
    f.encode(&mut out).expect("a Vec grows");
    Ok(out)
}

pub fn open_clear(msg: &[u8]) -> Result<apb::Frame, ProtocolError> {
    if msg.len() < 8 || msg[..8] != [0u8; 8] {
        return Err(perr("expected a clear handshake frame (seq 0)"));
    }
    let f = apb::Frame::decode(&msg[8..]).map_err(|e| perr(format!("bad frame: {e}")))?;
    if !clear_kind(&f.kind) {
        return Err(perr(format!("{} sent in the clear", kind_name(&f.kind))));
    }
    Ok(f)
}

fn aead(key: &[u8; 32]) -> LessSafeKey {
    LessSafeKey::new(UnboundKey::new(&AES_256_GCM, key).expect("a 32-byte key"))
}

fn nonce(dir: &[u8; 4], head: &[u8; 8]) -> Nonce {
    let mut n = [0u8; 12];
    n[..4].copy_from_slice(dir);
    n[4..].copy_from_slice(head);
    Nonce::assume_unique_for_key(n)
}

/// Seals outgoing frames: seq (u64 LE, from 1) || AES-256-GCM(key, nonce = dir || seq, aad = seq).
pub struct Sealer {
    key: LessSafeKey,
    dir: [u8; 4],
    pub seq: u64,
}

impl Sealer {
    pub fn new(key: &[u8; 32], dir: [u8; 4]) -> Sealer {
        Sealer {
            key: aead(key),
            dir,
            seq: 0,
        }
    }

    pub fn seal(&mut self, f: &apb::Frame) -> Vec<u8> {
        self.seq += 1;
        let head = self.seq.to_le_bytes();
        let mut body = f.encode_to_vec();
        self.key
            .seal_in_place_append_tag(nonce(&self.dir, &head), Aad::from(head), &mut body)
            .expect("AES-GCM seals any message under 64 GB");
        let mut out = head.to_vec();
        out.extend_from_slice(&body);
        out
    }
}

/// Opens incoming sealed frames; any gap, replay, reorder or bad tag is a ProtocolError.
pub struct Opener {
    key: LessSafeKey,
    dir: [u8; 4],
    pub seq: u64,
}

impl Opener {
    pub fn new(key: &[u8; 32], dir: [u8; 4]) -> Opener {
        Opener {
            key: aead(key),
            dir,
            seq: 0,
        }
    }

    pub fn open(&mut self, msg: &[u8]) -> Result<apb::Frame, ProtocolError> {
        if msg.len() < 8 + 16 {
            return Err(perr("short frame"));
        }
        let mut head = [0u8; 8];
        head.copy_from_slice(&msg[..8]);
        let seq = u64::from_le_bytes(head);
        if seq != self.seq.wrapping_add(1) {
            return Err(perr(format!(
                "sequence {seq}, expected {}",
                self.seq.wrapping_add(1)
            )));
        }
        let mut body = msg[8..].to_vec();
        let plain = self
            .key
            .open_in_place(nonce(&self.dir, &head), Aad::from(head), &mut body)
            .map_err(|_| perr("bad frame tag"))?;
        let f = apb::Frame::decode(&*plain).map_err(|e| perr(format!("bad frame: {e}")))?;
        self.seq = seq;
        Ok(f)
    }
}

/// Exact byte length of a Tensor's data: INT8 and INT4 carry whole groups of 64, padding
/// included. None for an encoding v1 does not have.
pub fn tensor_bytes(numel: usize, encoding: i32) -> Option<usize> {
    let groups = numel.div_ceil(64);
    match apb::Encoding::try_from(encoding).ok()? {
        apb::Encoding::Fp32 => numel.checked_mul(4),
        apb::Encoding::Fp16 => numel.checked_mul(2),
        apb::Encoding::Int8 => groups.checked_mul(2 + 64),
        apb::Encoding::Int4 => groups.checked_mul(2 + 32),
    }
}

/// The ExpertSpec of a brahma-expert-raw-v1 payload: FP16 little-endian gate [F,H] || up [F,H]
/// || down [H,F], row-major.
pub fn spec_for(eid: &str, payload: &[u8], hidden: usize, ffn: usize) -> apb::ExpertSpec {
    apb::ExpertSpec {
        expert_id: eid.to_string(),
        hidden: hidden as u32,
        ffn: ffn as u32,
        size: payload.len() as u64,
        sha256: Sha256::digest(payload).to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture(name: &str) -> Value {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../devices/fixtures/v1/");
        serde_json::from_slice(&std::fs::read(format!("{p}{name}")).unwrap()).unwrap()
    }

    fn hx(v: &Value) -> Vec<u8> {
        hex::decode(v.as_str().unwrap()).unwrap()
    }

    #[test]
    fn matches_the_v1_crypto_fixture() {
        let c = fixture("crypto.json");
        let did = c["device_id"].as_str().unwrap();
        let key = device_key(c["mesh_key"].as_str().unwrap(), did);
        assert_eq!(key.to_vec(), hx(&c["device_key"]));
        let (dn, pn) = (hx(&c["device_nonce"]), hx(&c["parent_nonce"]));
        let node = c["parent_node_id"].as_u64().unwrap() as u32;
        assert_eq!(
            parent_proof(&key, did, &dn, &pn, node).to_vec(),
            hx(&c["parent_proof"])
        );
        assert_eq!(
            device_proof(&key, did, &dn, &pn, node).to_vec(),
            hx(&c["device_proof"])
        );
        let (d2p, p2d) = session_keys(&key, &dn, &pn);
        assert_eq!(d2p.to_vec(), hx(&c["k_d2p"]));
        assert_eq!(p2d.to_vec(), hx(&c["k_p2d"]));
        for s in c["sealed"].as_array().unwrap() {
            let (k, tag) = if s["direction"] == "d2p" {
                (&d2p, D2P)
            } else {
                (&p2d, P2D)
            };
            let wire = hx(&s["wire"]);
            let before = s["seq"].as_u64().unwrap() - 1;
            let mut o = Opener::new(k, tag);
            o.seq = before;
            let f = o.open(&wire).unwrap();
            assert_eq!(f.encode_to_vec(), hx(&s["frame"]));
            // and the sealer makes the same bytes
            let mut sl = Sealer::new(k, tag);
            sl.seq = before;
            assert_eq!(sl.seal(&f), wire);
            // a replay is refused
            assert!(o.open(&wire).is_err());
        }
        let hello = open_clear(&hx(&c["clear_hello_wire"])).unwrap();
        let Some(Kind::Hello(h)) = &hello.kind else {
            panic!("not a hello")
        };
        assert_eq!(h.device_id, did);
        assert_eq!(clear(&hello).unwrap(), hx(&c["clear_hello_wire"]));
    }

    #[test]
    fn frames_fixture_decodes() {
        let c = fixture("frames.json");
        for f in c["frames"].as_array().unwrap() {
            let raw = hx(&f["hex"]);
            let got = apb::Frame::decode(&*raw).unwrap();
            assert_eq!(kind_name(&got.kind), f["name"].as_str().unwrap());
            assert_eq!(got.encode_to_vec(), raw);
        }
    }

    #[test]
    fn tampering_and_clear_kinds() {
        let k = [7u8; 32];
        let mut s = Sealer::new(&k, P2D);
        let f = frame(Kind::Heartbeat(apb::Heartbeat::default()));
        let mut w = s.seal(&f);
        let last = w.len() - 1;
        w[last] ^= 1;
        assert_eq!(
            Opener::new(&k, P2D).open(&w).unwrap_err().0,
            "bad frame tag"
        );
        // the other direction's key schedule does not open it
        let w = Sealer::new(&k, P2D).seal(&f);
        assert!(Opener::new(&k, D2P).open(&w).is_err());
        assert!(clear(&f).is_err());
        assert!(open_clear(&w).is_err());
        assert_eq!(tensor_bytes(65, apb::Encoding::Int4 as i32), Some(68));
        assert_eq!(tensor_bytes(64, apb::Encoding::Int8 as i32), Some(66));
        assert_eq!(tensor_bytes(3, apb::Encoding::Fp16 as i32), Some(6));
        assert_eq!(tensor_bytes(3, 9), None);
    }
}
