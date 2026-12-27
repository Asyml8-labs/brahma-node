// SPDX-License-Identifier: AGPL-3.0-only
//! BLAKE2b (RFC 7693), unkeyed, any digest size up to 64 bytes: the hash Python's
//! `hashlib.blake2b(data, digest_size=n)` computes. Node ids (`identity.ring_id`) and the ring's
//! and the DHT's 64-bit positions (`hashing.stable_hash64`) are BLAKE2b digests, so the federation
//! handshake and the public pool must compute exactly the same ones.

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for (i, w) in m.iter_mut().enumerate() {
        *w = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    for s in &SIGMA {
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// The `out_len`-byte (1..=64) BLAKE2b digest of `data`.
pub fn blake2b(out_len: usize, data: &[u8]) -> Vec<u8> {
    assert!(
        (1..=64).contains(&out_len),
        "BLAKE2b digests are 1 to 64 bytes"
    );
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ out_len as u64;
    let mut t: u128 = 0;
    let mut rest = data;
    while rest.len() > 128 {
        t += 128;
        compress(&mut h, rest[..128].try_into().unwrap(), t, false);
        rest = &rest[128..];
    }
    let mut last = [0u8; 128];
    last[..rest.len()].copy_from_slice(rest);
    t += rest.len() as u128;
    compress(&mut h, &last, t, true);
    let mut out = Vec::with_capacity(64);
    for w in h {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.truncate(out_len);
    out
}

/// `hashing.stable_hash64`: the ring's and the DHT's position of a string.
pub fn stable_hash64(s: &str) -> u64 {
    u64::from_be_bytes(blake2b(8, s.as_bytes()).try_into().unwrap())
}

/// `identity.key_id`: a node key's id, 32 hex digits.
pub fn key_id(key_hex: &str) -> Option<String> {
    let raw = hex::decode(key_hex).ok()?;
    Some(hex::encode(blake2b(16, &raw)))
}

/// `identity.ring_id`: the node id a key derives, in the range machine ids use.
pub fn ring_id(key_hex: &str) -> Option<i64> {
    let id = key_id(key_hex)?;
    let n = i64::from_str_radix(&id[..8], 16).ok()?;
    Some(1000 + n % 60000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_7693_and_python_vectors() {
        // RFC 7693 appendix A: BLAKE2b-512("abc")
        assert_eq!(
            hex::encode(blake2b(64, b"abc")),
            "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1\
             7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
        );
        // hashlib.blake2b(b"", digest_size=8) and over a two-block input
        assert_eq!(hex::encode(blake2b(8, b"")), "e4a6a0577479b2b4");
        assert_eq!(
            hex::encode(blake2b(16, &[7u8; 200])),
            "712793b5b138a37f5b5c248cb5dea206"
        );
        assert_eq!(hex::encode(blake2b(8, &[1u8; 128])), "06af64b260c495fb");
        // identity.key_id / ring_id and hashing.stable_hash64
        let k = "11".repeat(32);
        assert_eq!(key_id(&k).unwrap(), "7f9c299f1d9bbe856fbf2c98f0f91435");
        assert_eq!(ring_id(&k), Some(21703));
        assert_eq!(stable_hash64(&format!("dht:{k}")), 1361954686365897431);
        assert_eq!(stable_hash64("granite:L14.E3"), 16739225974574510852);
    }
}
