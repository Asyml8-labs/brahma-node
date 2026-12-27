// SPDX-License-Identifier: AGPL-3.0-only
//! Sealed mesh keys (docs/mybrahma-api.md, "Sealed mesh keys") and the node's identity key.
//!
//! When a device is evicted, the evicting device makes a new LAN mesh key and sends it to each of
//! the account's other devices sealed to that device's identity key, so the mothership, which
//! relays it, can't read it. The seal is libsodium's `crypto_box_seal` to the X25519 form of the
//! recipient's Ed25519 key:
//!
//! ```text
//! blob = epk || crypto_box(payload, nonce = BLAKE2b-24(epk || pk), pk, esk)
//! ```
//!
//! `crypto_box` is X25519, then HSalsa20, then XSalsa20-Poly1305 (the tag first). ring has none of
//! X25519 with a static key, Salsa20 or a bare Poly1305, so they are written out here: X25519 over
//! 5x51-bit limbs (constant time, RFC 7748), the Salsa20 core and Poly1305 (the 26-bit limb form).
//! The unit tests check them against blobs PyNaCl made (tests/fixtures/mybrahma_sealed_vectors.json),
//! so the node and the Android and Apple apps (libsodium) read each other's keys.
//!
//! The payload is signed JSON; `open_mesh_key` checks the signature and who it is for. Whether the
//! sender is one of the account's devices is the caller's check (agent.rs): only it knows the
//! devices.

use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha512};
use subtle::ConstantTimeEq;

use crate::blake2b::blake2b;
use crate::lanmesh;

/// 32-byte ephemeral key + 16-byte tag
pub const SEAL_BYTES: usize = 48;
/// the mothership's bounds on a stored blob
pub const MIN_BLOB: usize = 49;
pub const MAX_BLOB: usize = 1024;
const CONTEXT: &str = "mybrahma-mesh-key-v1";

// -- the node's Ed25519 identity ---------------------------------------------------------------

/// The node's identity key (BRAHMA_HOME/node.key, PKCS#8 PEM, brahma/identity.py), with its seed:
/// the X25519 secret that opens sealed mesh keys derives from it.
pub struct Ident {
    pair: Ed25519KeyPair,
    seed: [u8; 32],
    /// the public key, hex
    pub key: String,
}

impl Ident {
    pub fn from_seed(seed: [u8; 32]) -> Result<Ident, String> {
        let pair = Ed25519KeyPair::from_seed_unchecked(&seed).map_err(|e| e.to_string())?;
        let key = hex::encode(pair.public_key().as_ref());
        Ok(Ident { pair, seed, key })
    }

    /// The key in `path` (a PKCS#8 PEM, as identity.load_or_create writes it).
    pub fn load(path: &std::path::Path) -> Result<Ident, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let der = pem::parse(raw).map_err(|e| format!("{}: {e}", path.display()))?;
        let der = der.contents();
        // the seed is the OCTET STRING inside the privateKey OCTET STRING: 04 22 04 20 <32 bytes>
        let at = der
            .windows(4)
            .position(|w| w == [0x04, 0x22, 0x04, 0x20])
            .filter(|i| der.len() >= i + 36)
            .ok_or_else(|| format!("{}: not an Ed25519 key", path.display()))?;
        let seed: [u8; 32] = der[at + 4..at + 36].try_into().expect("32 bytes");
        let me = Ident::from_seed(seed)?;
        let check = Ed25519KeyPair::from_pkcs8_maybe_unchecked(der)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if check.public_key().as_ref() != me.pair.public_key().as_ref() {
            return Err(format!("{}: not an Ed25519 key", path.display()));
        }
        Ok(me)
    }

    pub fn sign(&self, data: &[u8]) -> String {
        hex::encode(self.pair.sign(data).as_ref())
    }

    /// crypto_sign_ed25519_sk_to_curve25519: the clamped first half of SHA-512(seed).
    fn x25519_secret(&self) -> [u8; 32] {
        let h = Sha512::digest(self.seed);
        let mut k: [u8; 32] = h[..32].try_into().expect("32 bytes");
        k[0] &= 248;
        k[31] &= 127;
        k[31] |= 64;
        k
    }
}

// -- GF(2^255 - 19), 5 limbs of 51 bits --------------------------------------------------------

type Fe = [u64; 5];
const MASK: u64 = (1 << 51) - 1;
const ONE: Fe = [1, 0, 0, 0, 0];

fn fe_load(b: &[u8; 32]) -> Fe {
    let at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"));
    [
        at(0) & MASK,
        (at(6) >> 3) & MASK,
        (at(12) >> 6) & MASK,
        (at(19) >> 1) & MASK,
        (at(24) >> 12) & MASK,
    ]
}

fn carry(mut h: Fe) -> Fe {
    for i in 0..4 {
        h[i + 1] += h[i] >> 51;
        h[i] &= MASK;
    }
    h[0] += 19 * (h[4] >> 51);
    h[4] &= MASK;
    h[1] += h[0] >> 51;
    h[0] &= MASK;
    h
}

fn fe_bytes(h: &Fe) -> [u8; 32] {
    let mut t = carry(*h);
    // t < 2^255 + a little: subtract p once if t >= p
    let mut q = (t[0] + 19) >> 51;
    for limb in t.iter().skip(1) {
        q = (limb + q) >> 51;
    }
    t[0] += 19 * q;
    for i in 0..4 {
        t[i + 1] += t[i] >> 51;
        t[i] &= MASK;
    }
    t[4] &= MASK;
    let mut out = [0u8; 32];
    let (mut acc, mut bits, mut at) = (0u128, 0u32, 0usize);
    for limb in t {
        acc |= (limb as u128) << bits;
        bits += 51;
        while bits >= 8 {
            out[at] = acc as u8;
            acc >>= 8;
            bits -= 8;
            at += 1;
        }
    }
    out[at] = acc as u8;
    out
}

fn add(a: &Fe, b: &Fe) -> Fe {
    carry([
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
    ])
}

/// a - b, adding 4p first so no limb goes negative.
fn sub(a: &Fe, b: &Fe) -> Fe {
    const P4_0: u64 = 0x1F_FFFF_FFFF_FFB4;
    const P4_N: u64 = 0x1F_FFFF_FFFF_FFFC;
    carry([
        a[0] + P4_0 - b[0],
        a[1] + P4_N - b[1],
        a[2] + P4_N - b[2],
        a[3] + P4_N - b[3],
        a[4] + P4_N - b[4],
    ])
}

fn reduce_wide(r: [u128; 5]) -> Fe {
    let mut r = r;
    for i in 0..4 {
        r[i + 1] += r[i] >> 51;
        r[i] &= MASK as u128;
    }
    let top = r[4] >> 51;
    r[4] &= MASK as u128;
    let mut h: Fe = [
        r[0] as u64,
        r[1] as u64,
        r[2] as u64,
        r[3] as u64,
        r[4] as u64,
    ];
    h[0] += (top * 19) as u64;
    h[1] += h[0] >> 51;
    h[0] &= MASK;
    h
}

fn mul(a: &Fe, b: &Fe) -> Fe {
    let m = |x: u64, y: u64| (x as u128) * (y as u128);
    let (b1, b2, b3, b4) = (b[1] * 19, b[2] * 19, b[3] * 19, b[4] * 19);
    reduce_wide([
        m(a[0], b[0]) + m(a[1], b4) + m(a[2], b3) + m(a[3], b2) + m(a[4], b1),
        m(a[0], b[1]) + m(a[1], b[0]) + m(a[2], b4) + m(a[3], b3) + m(a[4], b2),
        m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + m(a[3], b4) + m(a[4], b3),
        m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + m(a[4], b4),
        m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]),
    ])
}

fn mul_small(a: &Fe, k: u64) -> Fe {
    reduce_wide(a.map(|x| (x as u128) * (k as u128)))
}

/// a^(p-2) = 1/a (the exponent is public, so plain square-and-multiply).
fn invert(a: &Fe) -> Fe {
    let mut e = [0xffu8; 32];
    e[0] = 0xeb;
    e[31] = 0x7f;
    let mut r = ONE;
    for i in (0..255).rev() {
        r = mul(&r, &r);
        if (e[i / 8] >> (i % 8)) & 1 == 1 {
            r = mul(&r, a);
        }
    }
    r
}

fn cswap(swap: u64, a: &mut Fe, b: &mut Fe) {
    let mask = 0u64.wrapping_sub(swap);
    for i in 0..5 {
        let t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}

/// X25519(k, u) (RFC 7748, the Montgomery ladder).
fn x25519(scalar: &[u8; 32], u: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    let x1 = fe_load(u);
    let (mut x2, mut z2, mut x3, mut z3) = (ONE, [0u64; 5], x1, ONE);
    let mut swap = 0u64;
    for t in (0..255).rev() {
        let bit = ((k[t / 8] >> (t % 8)) & 1) as u64;
        swap ^= bit;
        cswap(swap, &mut x2, &mut x3);
        cswap(swap, &mut z2, &mut z3);
        swap = bit;
        let a = add(&x2, &z2);
        let aa = mul(&a, &a);
        let b = sub(&x2, &z2);
        let bb = mul(&b, &b);
        let e = sub(&aa, &bb);
        let c = add(&x3, &z3);
        let d = sub(&x3, &z3);
        let da = mul(&d, &a);
        let cb = mul(&c, &b);
        let s = add(&da, &cb);
        x3 = mul(&s, &s);
        let s = sub(&da, &cb);
        z3 = mul(&x1, &mul(&s, &s));
        x2 = mul(&aa, &bb);
        z2 = mul(&e, &add(&aa, &mul_small(&e, 121665)));
    }
    cswap(swap, &mut x2, &mut x3);
    cswap(swap, &mut z2, &mut z3);
    fe_bytes(&mul(&x2, &invert(&z2)))
}

const BASEPOINT: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

/// crypto_sign_ed25519_pk_to_curve25519: Montgomery u = (1 + y) / (1 - y).
pub fn ed25519_pk_to_x25519(pk: &[u8]) -> Result<[u8; 32], String> {
    let pk: [u8; 32] = pk
        .try_into()
        .map_err(|_| "an Ed25519 public key is 32 bytes".to_string())?;
    let mut masked = pk;
    masked[31] &= 0x7f;
    let y = fe_load(&masked);
    if fe_bytes(&y) != masked || masked == fe_bytes(&ONE) {
        return Err("not an Ed25519 public key".into()); // y >= p, or 1 - y = 0
    }
    Ok(fe_bytes(&mul(&add(&ONE, &y), &invert(&sub(&ONE, &y)))))
}

// -- Salsa20, Poly1305, secretbox -------------------------------------------------------------

const SIGMA: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

fn rounds(s: &[u32; 16]) -> [u32; 16] {
    let mut x = *s;
    let qr = |x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize| {
        x[b] ^= x[a].wrapping_add(x[d]).rotate_left(7);
        x[c] ^= x[b].wrapping_add(x[a]).rotate_left(9);
        x[d] ^= x[c].wrapping_add(x[b]).rotate_left(13);
        x[a] ^= x[d].wrapping_add(x[c]).rotate_left(18);
    };
    for _ in 0..10 {
        qr(&mut x, 0, 4, 8, 12);
        qr(&mut x, 5, 9, 13, 1);
        qr(&mut x, 10, 14, 2, 6);
        qr(&mut x, 15, 3, 7, 11);
        qr(&mut x, 0, 1, 2, 3);
        qr(&mut x, 5, 6, 7, 4);
        qr(&mut x, 10, 11, 8, 9);
        qr(&mut x, 15, 12, 13, 14);
    }
    x
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().expect("4 bytes"))
}

fn salsa_state(key: &[u8; 32], middle: &[u8; 16]) -> [u32; 16] {
    let k = |i: usize| le32(&key[4 * i..]);
    let m = |i: usize| le32(&middle[4 * i..]);
    [
        SIGMA[0],
        k(0),
        k(1),
        k(2),
        k(3),
        SIGMA[1],
        m(0),
        m(1),
        m(2),
        m(3),
        SIGMA[2],
        k(4),
        k(5),
        k(6),
        k(7),
        SIGMA[3],
    ]
}

fn hsalsa20(key: &[u8; 32], nonce16: &[u8; 16]) -> [u8; 32] {
    let x = rounds(&salsa_state(key, nonce16));
    let mut out = [0u8; 32];
    for (i, w) in [x[0], x[5], x[10], x[15], x[6], x[7], x[8], x[9]]
        .iter()
        .enumerate()
    {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn salsa20_stream(key: &[u8; 32], nonce8: &[u8], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n + 64);
    let mut counter = 0u64;
    while out.len() < n {
        let mut middle = [0u8; 16];
        middle[..8].copy_from_slice(nonce8);
        middle[8..].copy_from_slice(&counter.to_le_bytes());
        let s = salsa_state(key, &middle);
        let x = rounds(&s);
        for (a, b) in x.iter().zip(s.iter()) {
            out.extend_from_slice(&a.wrapping_add(*b).to_le_bytes());
        }
        counter += 1;
    }
    out.truncate(n);
    out
}

/// Poly1305 (RFC 8439) of `msg` under the one-time `key`.
fn poly1305(key: &[u8], msg: &[u8]) -> [u8; 16] {
    const M26: u32 = 0x3ff_ffff;
    let r0 = le32(&key[0..]) & 0x3ff_ffff;
    let r1 = (le32(&key[3..]) >> 2) & 0x3ff_ff03;
    let r2 = (le32(&key[6..]) >> 4) & 0x3ff_c0ff;
    let r3 = (le32(&key[9..]) >> 6) & 0x3f0_3fff;
    let r4 = (le32(&key[12..]) >> 8) & 0x00f_ffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
    let mut h = [0u32; 5];
    for chunk in msg.chunks(16) {
        let mut block = [0u8; 17];
        block[..chunk.len()].copy_from_slice(chunk);
        let hibit = if chunk.len() == 16 {
            1 << 24
        } else {
            block[chunk.len()] = 1;
            0
        };
        h[0] += le32(&block[0..]) & M26;
        h[1] += (le32(&block[3..]) >> 2) & M26;
        h[2] += (le32(&block[6..]) >> 4) & M26;
        h[3] += (le32(&block[9..]) >> 6) & M26;
        h[4] += (le32(&block[12..]) >> 8) | hibit;
        let m = |a: u32, b: u32| (a as u64) * (b as u64);
        let mut d = [
            m(h[0], r0) + m(h[1], s4) + m(h[2], s3) + m(h[3], s2) + m(h[4], s1),
            m(h[0], r1) + m(h[1], r0) + m(h[2], s4) + m(h[3], s3) + m(h[4], s2),
            m(h[0], r2) + m(h[1], r1) + m(h[2], r0) + m(h[3], s4) + m(h[4], s3),
            m(h[0], r3) + m(h[1], r2) + m(h[2], r1) + m(h[3], r0) + m(h[4], s4),
            m(h[0], r4) + m(h[1], r3) + m(h[2], r2) + m(h[3], r1) + m(h[4], r0),
        ];
        for i in 0..4 {
            d[i + 1] += d[i] >> 26;
            h[i] = (d[i] as u32) & M26;
        }
        h[4] = (d[4] as u32) & M26;
        h[0] += ((d[4] >> 26) as u32) * 5;
        h[1] += h[0] >> 26;
        h[0] &= M26;
    }
    // full carry, then h - p if h >= p
    for i in 1..5 {
        h[i] += h[i - 1] >> 26;
        h[i - 1] &= M26;
    }
    h[0] += (h[4] >> 26) * 5;
    h[4] &= M26;
    h[1] += h[0] >> 26;
    h[0] &= M26;
    let mut g = [0u32; 5];
    let mut c = 5u32;
    for i in 0..4 {
        g[i] = h[i] + c;
        c = g[i] >> 26;
        g[i] &= M26;
    }
    g[4] = h[4].wrapping_add(c).wrapping_sub(1 << 26);
    let keep_g = (g[4] >> 31).wrapping_sub(1); // all ones when g4 did not borrow
    for i in 0..5 {
        h[i] = (h[i] & !keep_g) | (g[i] & keep_g);
    }
    let w = [
        h[0] | (h[1] << 26),
        (h[1] >> 6) | (h[2] << 20),
        (h[2] >> 12) | (h[3] << 14),
        (h[3] >> 18) | (h[4] << 8),
    ];
    let mut out = [0u8; 16];
    let mut f = 0u64;
    for i in 0..4 {
        f += w[i] as u64 + le32(&key[16 + 4 * i..]) as u64;
        out[4 * i..4 * i + 4].copy_from_slice(&(f as u32).to_le_bytes());
        f >>= 32;
    }
    out
}

/// crypto_secretbox_easy: tag || ciphertext (XSalsa20-Poly1305).
fn secretbox(msg: &[u8], nonce: &[u8; 24], key: &[u8; 32]) -> Vec<u8> {
    let sub = hsalsa20(key, nonce[..16].try_into().expect("16 bytes"));
    let stream = salsa20_stream(&sub, &nonce[16..], 32 + msg.len());
    let c: Vec<u8> = msg.iter().zip(&stream[32..]).map(|(a, b)| a ^ b).collect();
    let mut out = poly1305(&stream[..32], &c).to_vec();
    out.extend(c);
    out
}

fn secretbox_open(sealed: &[u8], nonce: &[u8; 24], key: &[u8; 32]) -> Result<Vec<u8>, String> {
    if sealed.len() < 16 {
        return Err("sealed box too short".into());
    }
    let sub = hsalsa20(key, nonce[..16].try_into().expect("16 bytes"));
    let (tag, c) = sealed.split_at(16);
    let stream = salsa20_stream(&sub, &nonce[16..], 32 + c.len());
    if !bool::from(poly1305(&stream[..32], c).ct_eq(tag)) {
        return Err("sealed box does not open with this key".into());
    }
    Ok(c.iter().zip(&stream[32..]).map(|(a, b)| a ^ b).collect())
}

fn box_key(sk: &[u8; 32], pk: &[u8; 32]) -> Result<[u8; 32], String> {
    let shared = x25519(sk, pk);
    if bool::from(shared.ct_eq(&[0u8; 32])) {
        return Err("bad key: a low-order point".into());
    }
    Ok(hsalsa20(&shared, &[0u8; 16]))
}

fn seal_nonce(epk: &[u8; 32], pk: &[u8; 32]) -> [u8; 24] {
    let mut both = epk.to_vec();
    both.extend_from_slice(pk);
    blake2b(24, &both).try_into().expect("24 bytes")
}

/// crypto_box_seal to an X25519 public key. `ephemeral` only for test vectors.
fn seal_with(msg: &[u8], recipient: &[u8; 32], esk: [u8; 32]) -> Result<Vec<u8>, String> {
    let epk = x25519(&esk, &BASEPOINT);
    let mut out = epk.to_vec();
    out.extend(secretbox(
        msg,
        &seal_nonce(&epk, recipient),
        &box_key(&esk, recipient)?,
    ));
    Ok(out)
}

/// crypto_box_seal_open with an X25519 secret.
fn seal_open(blob: &[u8], sk: &[u8; 32]) -> Result<Vec<u8>, String> {
    if blob.len() < SEAL_BYTES {
        return Err("sealed box too short".into());
    }
    let own_pk = x25519(sk, &BASEPOINT);
    let epk: [u8; 32] = blob[..32].try_into().expect("32 bytes");
    secretbox_open(&blob[32..], &seal_nonce(&epk, &own_pk), &box_key(sk, &epk)?)
}

// -- the mesh-key payload -----------------------------------------------------------------------

/// An opened, signed mesh key: the key's text, the device that made it, its sealed time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshKey {
    pub mesh_key: String,
    pub from: String,
    pub ts: i64,
}

fn signed_text(sender: &str, recipient: &str, mesh_key: &str, ts: i64) -> String {
    format!("{CONTEXT}\n{sender}\n{recipient}\n{mesh_key}\n{ts}")
}

fn payload(ident: &Ident, recipient: &str, mesh_key: &str, ts: i64) -> String {
    let s = |v: &str| serde_json::Value::from(v).to_string();
    format!(
        "{{\"v\":1,\"mesh_key\":{},\"from\":{},\"to\":{},\"ts\":{ts},\"sig\":{}}}",
        s(mesh_key),
        s(&ident.key),
        s(recipient),
        s(&ident.sign(signed_text(&ident.key, recipient, mesh_key, ts).as_bytes()))
    )
}

/// The blob for one recipient (its Ed25519 public key, hex).
pub fn seal_mesh_key(
    ident: &Ident,
    recipient: &str,
    mesh_key: &str,
    ts: i64,
) -> Result<Vec<u8>, String> {
    seal_mesh_key_with(ident, recipient, mesh_key, ts, rand::random())
}

fn seal_mesh_key_with(
    ident: &Ident,
    recipient: &str,
    mesh_key: &str,
    ts: i64,
    esk: [u8; 32],
) -> Result<Vec<u8>, String> {
    if !lanmesh::valid_key(recipient) {
        return Err("recipient is not an Ed25519 public key".into());
    }
    let xpk = ed25519_pk_to_x25519(&hex::decode(recipient).expect("valid hex"))?;
    let blob = seal_with(
        payload(ident, recipient, mesh_key, ts).as_bytes(),
        &xpk,
        esk,
    )?;
    if !(MIN_BLOB..=MAX_BLOB).contains(&blob.len()) {
        return Err("sealed mesh key out of bounds".into());
    }
    Ok(blob)
}

/// The payload if the blob is for this identity and its signature verifies.
pub fn open_mesh_key(ident: &Ident, blob: &[u8]) -> Result<MeshKey, String> {
    if !(MIN_BLOB..=MAX_BLOB).contains(&blob.len()) {
        return Err("sealed mesh key out of bounds".into());
    }
    let plain = seal_open(blob, &ident.x25519_secret())?;
    let p: serde_json::Value = serde_json::from_slice(&plain)
        .map_err(|e| format!("sealed mesh key is not readable: {e}"))?;
    if p.get("v").and_then(serde_json::Value::as_i64) != Some(1) {
        return Err("unknown sealed mesh key version".into());
    }
    let text = |k: &str| p.get(k).and_then(serde_json::Value::as_str);
    let (mk, to, sig) = (text("mesh_key"), text("to"), text("sig"));
    let ts = p.get("ts").and_then(serde_json::Value::as_i64);
    let (Some(mk), Some(ts), Some(sig)) = (mk, ts, sig) else {
        return Err("sealed mesh key payload is malformed".into());
    };
    if !(32..=256).contains(&mk.chars().count()) {
        return Err("sealed mesh key payload is malformed".into());
    }
    if to != Some(ident.key.as_str()) {
        return Err("sealed mesh key is for another device".into());
    }
    let from = text("from").unwrap_or("");
    if !lanmesh::valid_key(from)
        || !lanmesh::verify(from, sig, signed_text(from, &ident.key, mk, ts).as_bytes())
    {
        return Err("sealed mesh key signature does not verify".into());
    }
    Ok(MeshKey {
        mesh_key: mk.into(),
        from: from.into(),
        ts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jose::{b64d, b64e};
    use serde_json::Value;

    fn vectors() -> Vec<Value> {
        let v: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/mybrahma_sealed_vectors.json"
        ))
        .unwrap();
        v["vectors"].as_array().unwrap().clone()
    }

    fn seed(v: &Value, k: &str) -> [u8; 32] {
        hex::decode(v[k].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap()
    }

    #[test]
    fn rfc7748_x25519_and_rfc8439_poly1305() {
        let h = |s: &str| -> [u8; 32] { hex::decode(s).unwrap().try_into().unwrap() };
        let k = h("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
        let u = h("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
        assert_eq!(
            hex::encode(x25519(&k, &u)),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
        );
        let alice = h("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        assert_eq!(
            hex::encode(x25519(&alice, &BASEPOINT)),
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        );
        let key = hex::decode("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b")
            .unwrap();
        assert_eq!(
            hex::encode(poly1305(&key, b"Cryptographic Forum Research Group")),
            "a8061dc1305136c6c22b8baf0c0127a9"
        );
    }

    // tests/test_mybrahma_node.py::test_sealed_mesh_keys_match_libsodium, moved here
    #[test]
    fn sealed_mesh_keys_match_libsodium() {
        let vec = vectors();
        assert_eq!(vec.len(), 3);
        for v in &vec {
            let rec = Ident::from_seed(seed(v, "recipient_seed")).unwrap();
            assert_eq!(rec.key, v["recipient"].as_str().unwrap());
            let xpk = ed25519_pk_to_x25519(&hex::decode(&rec.key).unwrap()).unwrap();
            assert_eq!(hex::encode(xpk), v["recipient_x25519"].as_str().unwrap());
            let blob = b64d(v["sealed"].as_str().unwrap()).unwrap();
            let plain = seal_open(&blob, &rec.x25519_secret()).unwrap();
            assert_eq!(
                String::from_utf8(plain).unwrap(),
                v["plaintext"].as_str().unwrap()
            );
            let fixed = seal_with(
                v["plaintext"].as_str().unwrap().as_bytes(),
                &xpk,
                seed(v, "ephemeral"),
            )
            .unwrap();
            assert_eq!(b64e(&fixed), v["fixed"].as_str().unwrap());
            let p = open_mesh_key(&rec, &blob).unwrap();
            assert_eq!(
                p,
                MeshKey {
                    mesh_key: v["mesh_key"].as_str().unwrap().into(),
                    from: v["sender"].as_str().unwrap().into(),
                    ts: v["ts"].as_i64().unwrap(),
                }
            );
            // this module's own payload, sealed and opened again, byte for byte the PyNaCl plaintext
            let sender = Ident::from_seed(seed(v, "sender_seed")).unwrap();
            let mk = v["mesh_key"].as_str().unwrap();
            let ts = v["ts"].as_i64().unwrap();
            assert_eq!(
                payload(&sender, &rec.key, mk, ts),
                v["plaintext"].as_str().unwrap()
            );
            let mine = seal_mesh_key(&sender, &rec.key, mk, ts).unwrap();
            assert_eq!(open_mesh_key(&rec, &mine).unwrap(), p);
        }
        // a flipped bit, another recipient, a forged signature: all refused
        let rec = Ident::from_seed(seed(&vec[0], "recipient_seed")).unwrap();
        let other = Ident::from_seed(seed(&vec[1], "recipient_seed")).unwrap();
        let good = b64d(vec[0]["sealed"].as_str().unwrap()).unwrap();
        let mut blob = good.clone();
        blob[60] ^= 1;
        assert!(open_mesh_key(&rec, &blob).is_err());
        assert!(open_mesh_key(&other, &good).is_err());
        let mut forged: Value =
            serde_json::from_str(vec[0]["plaintext"].as_str().unwrap()).unwrap();
        forged["mesh_key"] = Value::from("f".repeat(48)); // the signature no longer covers it
        let xpk = ed25519_pk_to_x25519(&hex::decode(&rec.key).unwrap()).unwrap();
        let blob = seal_with(forged.to_string().as_bytes(), &xpk, rand::random()).unwrap();
        assert!(open_mesh_key(&rec, &blob)
            .unwrap_err()
            .contains("signature"));
    }

    #[test]
    fn the_node_key_file_loads_with_its_seed() {
        let dir = tempfile::tempdir().unwrap();
        let s = seed(&vectors()[0], "recipient_seed");
        // what Python's cryptography writes (PKCS#8 v1)
        let mut der = hex::decode("302e020100300506032b657004220420").unwrap();
        der.extend_from_slice(&s);
        let path = dir.path().join("node.key");
        std::fs::write(&path, pem::encode(&pem::Pem::new("PRIVATE KEY", der))).unwrap();
        let id = Ident::load(&path).unwrap();
        assert_eq!(id.key, vectors()[0]["recipient"].as_str().unwrap());
        assert_eq!(id.seed, s);
    }
}
