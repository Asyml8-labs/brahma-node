// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! DEFLATE decoding (RFC 1951) for status lists, with an output cap. A small canonical-Huffman
//! decoder in the style of zlib's puff.c: status lists are fetched rarely and are small, so
//! clarity wins over speed here.

pub enum InflateError {
    TooLarge,
    Bad(&'static str),
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<u32, InflateError> {
        while self.cnt < n {
            let b = *self
                .data
                .get(self.pos)
                .ok_or(InflateError::Bad("the stream ends early"))?;
            self.pos += 1;
            self.buf |= u32::from(b) << self.cnt;
            self.cnt += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        self.buf >>= n;
        self.cnt -= n;
        Ok(v)
    }
}

const MAXBITS: usize = 15;

struct Huffman {
    count: [u16; MAXBITS + 1],
    symbol: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, InflateError> {
        let mut count = [0u16; MAXBITS + 1];
        for &l in lengths {
            count[l as usize] += 1;
        }
        let mut left: i32 = 1;
        for &c in &count[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(InflateError::Bad("an over-subscribed Huffman code"));
            }
        }
        let mut offs = [0u16; MAXBITS + 1];
        for l in 1..MAXBITS {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        count[0] = 0;
        Ok(Huffman { count, symbol })
    }

    fn decode(&self, b: &mut Bits) -> Result<u16, InflateError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAXBITS {
            code |= b.need(1)? as i32;
            let count = i32::from(self.count[len]);
            if code - count < first {
                return Ok(self.symbol[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(InflateError::Bad("a code that is not in the Huffman table"))
    }
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn codes(
    b: &mut Bits,
    out: &mut Vec<u8>,
    lit: &Huffman,
    dist: &Huffman,
    limit: usize,
) -> Result<(), InflateError> {
    loop {
        let sym = lit.decode(b)? as usize;
        if sym < 256 {
            if out.len() >= limit {
                return Err(InflateError::TooLarge);
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let i = sym - 257;
            if i >= 29 {
                return Err(InflateError::Bad("a bad length code"));
            }
            let len = LBASE[i] as usize + b.need(u32::from(LEXT[i]))? as usize;
            let d = dist.decode(b)? as usize;
            if d >= 30 {
                return Err(InflateError::Bad("a bad distance code"));
            }
            let back = DBASE[d] as usize + b.need(u32::from(DEXT[d]))? as usize;
            if back > out.len() {
                return Err(InflateError::Bad("a distance before the start"));
            }
            if out.len() + len > limit {
                return Err(InflateError::TooLarge);
            }
            let start = out.len() - back;
            for k in 0..len {
                out.push(out[start + k]);
            }
        }
    }
}

/// Raw DEFLATE data, and how many input bytes it took. More output than `limit` is refused.
pub fn inflate(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize), InflateError> {
    let mut b = Bits {
        data,
        pos: 0,
        buf: 0,
        cnt: 0,
    };
    let mut out = Vec::new();
    loop {
        let last = b.need(1)?;
        match b.need(2)? {
            0 => {
                b.buf = 0;
                b.cnt = 0;
                let h = data
                    .get(b.pos..b.pos + 4)
                    .ok_or(InflateError::Bad("the stream ends early"))?;
                let len = u16::from_le_bytes([h[0], h[1]]);
                if len != !u16::from_le_bytes([h[2], h[3]]) {
                    return Err(InflateError::Bad("a stored block's length check fails"));
                }
                b.pos += 4;
                let chunk = data
                    .get(b.pos..b.pos + len as usize)
                    .ok_or(InflateError::Bad("the stream ends early"))?;
                if out.len() + chunk.len() > limit {
                    return Err(InflateError::TooLarge);
                }
                out.extend_from_slice(chunk);
                b.pos += len as usize;
            }
            1 => {
                let mut l = [0u8; 288];
                l[..144].fill(8);
                l[144..256].fill(9);
                l[256..280].fill(7);
                l[280..].fill(8);
                let lit = Huffman::new(&l)?;
                let dist = Huffman::new(&[5u8; 30])?;
                codes(&mut b, &mut out, &lit, &dist, limit)?;
            }
            2 => {
                let nlen = b.need(5)? as usize + 257;
                let ndist = b.need(5)? as usize + 1;
                let ncode = b.need(4)? as usize + 4;
                if nlen > 286 || ndist > 30 {
                    return Err(InflateError::Bad("too many codes"));
                }
                const ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl = [0u8; 19];
                for &o in &ORDER[..ncode] {
                    cl[o] = b.need(3)? as u8;
                }
                let lencode = Huffman::new(&cl)?;
                let mut lens = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let sym = lencode.decode(&mut b)?;
                    let (val, rep) = match sym {
                        0..=15 => (sym as u8, 1),
                        16 => {
                            if i == 0 {
                                return Err(InflateError::Bad("a repeat with nothing before it"));
                            }
                            (lens[i - 1], 3 + b.need(2)? as usize)
                        }
                        17 => (0, 3 + b.need(3)? as usize),
                        _ => (0, 11 + b.need(7)? as usize),
                    };
                    if i + rep > nlen + ndist {
                        return Err(InflateError::Bad("too many code lengths"));
                    }
                    lens[i..i + rep].fill(val);
                    i += rep;
                }
                if lens[256] == 0 {
                    return Err(InflateError::Bad("no end-of-block code"));
                }
                let lit = Huffman::new(&lens[..nlen])?;
                let dist = Huffman::new(&lens[nlen..])?;
                codes(&mut b, &mut out, &lit, &dist, limit)?;
            }
            _ => return Err(InflateError::Bad("a reserved block type")),
        }
        if last == 1 {
            return Ok((out, b.pos));
        }
    }
}

/// A zlib (RFC 1950) stream: header, DEFLATE data, Adler-32 of the output.
pub fn zlib(data: &[u8], limit: usize) -> Result<Vec<u8>, InflateError> {
    let bad = InflateError::Bad;
    if data.len() < 6 {
        return Err(bad("the stream ends early"));
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0f != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(bad("not a zlib stream"));
    }
    if flg & 0x20 != 0 {
        return Err(bad("a preset dictionary is not supported"));
    }
    let (out, used) = inflate(&data[2..], limit)?;
    let tail = data
        .get(2 + used..2 + used + 4)
        .ok_or(bad("the stream ends early"))?;
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &out {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    if u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) != (b << 16 | a) {
        return Err(bad("its checksum does not match"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn b64(s: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD.decode(s).unwrap()
    }

    fn expect() -> Vec<u8> {
        // b"brahma status list " * 40 + bytes(range(256)) + bytes(300), as the vectors below.
        let mut v = b"brahma status list ".repeat(40);
        v.extend((0..=255u8).collect::<Vec<_>>());
        v.extend([0u8; 300]);
        v
    }

    #[test]
    fn python_zlib_streams_at_every_level_decode() {
        // Made with Python's zlib.compress(expect(), level) for levels 0 (stored), 1 and 9.
        for z in VECTORS {
            let out = zlib(&b64(z), 1 << 20).ok().expect("decodes");
            assert_eq!(out, expect());
        }
    }

    #[test]
    fn caps_truncation_and_corruption_are_refused() {
        let z = b64(VECTORS[2]);
        assert!(matches!(zlib(&z, 100), Err(InflateError::TooLarge)));
        for n in [0, 1, 2, 5, z.len() / 2, z.len() - 1] {
            assert!(zlib(&z[..n], 1 << 20).is_err(), "{n}");
        }
        let mut bent = z.clone();
        let at = bent.len() - 2;
        bent[at] ^= 1;
        assert!(zlib(&bent, 1 << 20).is_err());
        for i in 2..z.len() {
            let mut c = z.clone();
            c[i] ^= 0x55;
            let _ = zlib(&c, 1 << 20); // never panics
        }
    }

    const VECTORS: [&str; 3] = [
        include_str!("testdata/zlib0.b64"),
        include_str!("testdata/zlib1.b64"),
        include_str!("testdata/zlib9.b64"),
    ];
}
