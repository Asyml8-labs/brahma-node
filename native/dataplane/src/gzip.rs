// SPDX-License-Identifier: AGPL-3.0-only
//! DEFLATE (RFC 1951) with its zlib (RFC 1950) and gzip (RFC 1952) wrappers, in-tree because the
//! build is offline and has no compression crate.
//!
//! * Decoding: a small canonical-Huffman inflater in the style of zlib's puff.c, with an output
//!   cap. It reads any valid stream (stored, fixed and dynamic Huffman blocks), so it reads what
//!   Python's `zlib`/`gzip` write at every level. Used by the saved-chats store (chats.rs, chat
//!   files are `<id>.json.gz`) and by the VC status lists (auth/ee/vc/status.rs).
//! * Encoding: LZ77 (hash chains over the 32 KiB window) into blocks with Huffman codes fitted to
//!   them, about as small as zlib's.
//! * CRC-32 (the gzip checksum) and Adler-32 (the zlib one).

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InflateError {
    /// More output than the caller allows.
    TooLarge,
    /// Not a valid stream, with what is wrong.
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

/// The order the code lengths' own code lengths are sent in.
const CLORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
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
                let mut cl = [0u8; 19];
                for &o in &CLORDER[..ncode] {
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
    if u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) != adler32(&out) {
        return Err(bad("its checksum does not match"));
    }
    Ok(out)
}

/// Adler-32 (RFC 1950), the zlib checksum.
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for part in data.chunks(5552) {
        for &x in part {
            a += u32::from(x);
            b += a;
        }
        (a, b) = (a % 65521, b % 65521);
    }
    b << 16 | a
}

const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[n] = c;
        n += 1;
    }
    t
};

/// CRC-32 (ISO 3309, as gzip and Python's `zlib.crc32`).
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c = CRC_TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// A gzip file's contents, read as Python's `gzip.decompress` reads them: one member after
/// another (their contents joined), NUL padding between and after members skipped, each
/// member's CRC-32 and length checked. Empty input is empty output. More output than `limit`
/// is refused.
pub fn gunzip(mut data: &[u8], limit: usize) -> Result<Vec<u8>, InflateError> {
    let bad = InflateError::Bad;
    let mut out = Vec::new();
    loop {
        if data.is_empty() {
            return Ok(out);
        }
        if data.len() < 10 || data[0] != 0x1f || data[1] != 0x8b {
            return Err(bad("not a gzip stream"));
        }
        if data[2] != 8 {
            return Err(bad("an unknown compression method"));
        }
        let flg = data[3];
        let mut i = 10;
        if flg & 4 != 0 {
            let x = data.get(i..i + 2).ok_or(bad("the stream ends early"))?;
            i += 2 + (usize::from(x[0]) | usize::from(x[1]) << 8);
        }
        for bit in [8u8, 16] {
            if flg & bit != 0 {
                i += data
                    .get(i..)
                    .ok_or(bad("the stream ends early"))?
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or(bad("the stream ends early"))?
                    + 1;
            }
        }
        if flg & 2 != 0 {
            i += 2;
        }
        let body = data.get(i..).ok_or(bad("the stream ends early"))?;
        let room = limit.saturating_sub(out.len());
        let (part, used) = inflate(body, room)?;
        let tail = body
            .get(used..used + 8)
            .ok_or(bad("the stream ends early"))?;
        let crc = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let size = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        if crc != crc32(&part) {
            return Err(bad("its CRC does not match"));
        }
        if size != part.len() as u32 {
            return Err(bad("its length does not match"));
        }
        out.extend_from_slice(&part);
        data = &body[used + 8..];
        while let [0, rest @ ..] = data {
            data = rest;
        }
    }
}

// -- encoding ---------------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    cnt: u32,
}

impl BitWriter {
    /// `n` bits of `v`, least significant first.
    fn put(&mut self, v: u32, n: u32) {
        self.buf |= u64::from(v) << self.cnt;
        self.cnt += n;
        while self.cnt >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.cnt -= 8;
        }
    }

    /// A Huffman code of `n` bits: sent most significant bit first.
    fn code(&mut self, code: u32, n: u32) {
        self.put(code.reverse_bits() >> (32 - n), n);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.cnt > 0 {
            self.out.push(self.buf as u8);
        }
        self.out
    }
}

/// One step of a block: a byte, or `len` bytes seen `dist` bytes ago (`len` 0: the byte `dist`).
#[derive(Clone, Copy)]
struct Step {
    len: u16,
    dist: u16,
}

/// The length and distance symbols of a match.
fn match_symbols(len: usize, dist: usize) -> (usize, usize) {
    let last = |t: &[u16], v: usize| t.iter().rposition(|&b| b as usize <= v).unwrap_or(0);
    (last(&LBASE, len), last(&DBASE, dist))
}

/// Code lengths of at most `max` bits for symbols used `freq` times (Huffman's; rarer symbols are
/// counted up where a code would be longer).
fn lengths(freq: &[u32], max: u8) -> Vec<u8> {
    let mut out = vec![0u8; freq.len()];
    let used: Vec<usize> = (0..freq.len()).filter(|&i| freq[i] > 0).collect();
    if used.len() < 2 {
        // a lone code still takes a bit
        used.iter().for_each(|&i| out[i] = 1);
        return out;
    }
    let mut floor = 1;
    loop {
        let mut heap: std::collections::BinaryHeap<_> = used
            .iter()
            .enumerate()
            .map(|(k, &i)| std::cmp::Reverse((freq[i].max(floor), k)))
            .collect();
        let mut up = vec![0usize; used.len() * 2 - 1];
        let mut next = used.len();
        while let (Some(a), Some(b)) = (heap.pop(), heap.pop()) {
            let ((fa, a), (fb, b)) = (a.0, b.0);
            (up[a], up[b]) = (next, next);
            if next + 1 == up.len() {
                break;
            }
            heap.push(std::cmp::Reverse((fa + fb, next)));
            next += 1;
        }
        let mut depth = vec![0u32; up.len()];
        for i in (0..up.len() - 1).rev() {
            depth[i] = depth[up[i]] + 1;
        }
        if depth[..used.len()].iter().all(|&d| d <= u32::from(max)) {
            for (k, &i) in used.iter().enumerate() {
                out[i] = depth[k] as u8;
            }
            return out;
        }
        floor = floor * 2 + 1;
    }
}

/// The canonical codes of the lengths (RFC 1951, 3.2.2).
fn canonical(lens: &[u8]) -> Vec<u32> {
    let mut first = [0u32; 17];
    for &l in lens.iter().filter(|&&l| l > 0) {
        first[l as usize + 1] += 1;
    }
    for l in 1..17 {
        first[l] = (first[l] + first[l - 1]) << 1;
    }
    let code = |&l: &u8| {
        let c = first[l as usize];
        first[l as usize] += u32::from(l > 0);
        c
    };
    lens.iter().map(code).collect()
}

/// The code lengths as run-length symbols, each with its extra bits.
fn runs(lens: &[u8]) -> Vec<(usize, u32, u32)> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i < lens.len() {
        let l = lens[i];
        let n = lens[i..].iter().take_while(|&&x| x == l).count();
        let (n, sym, bits, low) = match (l, n) {
            (0, 11..) => (n.min(138), 18, 7, 11),
            (0, 3..) => (n, 17, 3, 3),
            (_, 4..) => {
                out.push((l as usize, 0, 0));
                i += 1;
                ((n - 1).min(6), 16, 2, 3)
            }
            _ => (1, l as usize, 0, 1),
        };
        out.push((sym, (n - low) as u32, bits));
        i += n;
    }
    out
}

/// One block, in codes fitted to it.
fn block(w: &mut BitWriter, steps: &[Step], last: bool) {
    let (mut lit, mut dst) = (vec![0u32; 286], vec![0u32; 30]);
    lit[256] = 1;
    for s in steps {
        if s.len == 0 {
            lit[s.dist as usize] += 1;
        } else {
            let (l, d) = match_symbols(s.len.into(), usize::from(s.dist) + 1);
            lit[257 + l] += 1;
            dst[d] += 1;
        }
    }
    let (mut ll, mut dl) = (lengths(&lit, 15), lengths(&dst, 15));
    let end = |v: &[u8]| v.iter().rposition(|&l| l > 0).map_or(0, |i| i + 1);
    ll.truncate(end(&ll).max(257));
    dl.truncate(end(&dl).max(1));
    let head = runs(&[&ll[..], &dl[..]].concat());
    let mut freq = vec![0u32; 19];
    head.iter().for_each(|r| freq[r.0] += 1);
    let cl = lengths(&freq, 7);
    let count = (4..=19).rev().find(|&n| cl[CLORDER[n - 1]] > 0);
    let count = count.unwrap_or(4);
    w.put(u32::from(last), 1);
    w.put(2, 2);
    w.put(ll.len() as u32 - 257, 5);
    w.put(dl.len() as u32 - 1, 5);
    w.put(count as u32 - 4, 4);
    for &i in &CLORDER[..count] {
        w.put(cl[i].into(), 3);
    }
    let cc = canonical(&cl);
    for (sym, extra, bits) in head {
        w.code(cc[sym], cl[sym].into());
        w.put(extra, bits);
    }
    let (lc, dc) = (canonical(&ll), canonical(&dl));
    for s in steps {
        if s.len == 0 {
            w.code(lc[s.dist as usize], ll[s.dist as usize].into());
            continue;
        }
        let (len, dist) = (s.len as usize, s.dist as usize + 1);
        let (l, d) = match_symbols(len, dist);
        w.code(lc[257 + l], ll[257 + l].into());
        w.put((len - LBASE[l] as usize) as u32, LEXT[l].into());
        w.code(dc[d], dl[d].into());
        w.put((dist - DBASE[d] as usize) as u32, DEXT[d].into());
    }
    w.code(lc[256], ll[256].into());
}

/// Steps in one block.
const BLOCK: usize = 1 << 16;
const WINDOW: usize = 32 * 1024;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const HASH_BITS: u32 = 15;
const MAX_CHAIN: usize = 128;
const GOOD_ENOUGH: usize = 128;

fn hash3(d: &[u8], i: usize) -> usize {
    let v = u32::from(d[i]) << 16 | u32::from(d[i + 1]) << 8 | u32::from(d[i + 2]);
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

/// Raw DEFLATE: LZ77 over a 32 KiB window, in blocks with Huffman codes of their own.
pub fn deflate(data: &[u8]) -> Vec<u8> {
    const NONE: u32 = u32::MAX;
    let mut w = BitWriter {
        out: Vec::with_capacity(data.len() / 2 + 16),
        buf: 0,
        cnt: 0,
    };
    let mut steps = Vec::with_capacity(BLOCK);
    let mut head = vec![NONE; 1 << HASH_BITS];
    let mut prev = vec![NONE; data.len()];
    let insert = |head: &mut Vec<u32>, prev: &mut Vec<u32>, i: usize| {
        if i + MIN_MATCH <= data.len() {
            let h = hash3(data, i);
            prev[i] = head[h];
            head[h] = i as u32;
        }
    };
    let mut i = 0;
    while i < data.len() {
        let (mut best_len, mut best_dist) = (0usize, 0usize);
        if i + MIN_MATCH <= data.len() {
            let max = (data.len() - i).min(MAX_MATCH);
            let mut cand = head[hash3(data, i)];
            let mut chain = 0;
            while cand != NONE && chain < MAX_CHAIN {
                let c = cand as usize;
                if i - c > WINDOW {
                    break;
                }
                if data[c + best_len.min(max - 1)] == data[i + best_len.min(max - 1)] {
                    let n = data[c..c + max]
                        .iter()
                        .zip(&data[i..i + max])
                        .take_while(|(a, b)| a == b)
                        .count();
                    if n > best_len {
                        best_len = n;
                        best_dist = i - c;
                        if n >= GOOD_ENOUGH.min(max) {
                            break;
                        }
                    }
                }
                cand = prev[c];
                chain += 1;
            }
        }
        if best_len >= MIN_MATCH {
            steps.push(Step {
                len: best_len as u16,
                dist: (best_dist - 1) as u16,
            });
            for k in i..i + best_len {
                insert(&mut head, &mut prev, k);
            }
            i += best_len;
        } else {
            steps.push(Step {
                len: 0,
                dist: data[i].into(),
            });
            insert(&mut head, &mut prev, i);
            i += 1;
        }
        if steps.len() == BLOCK {
            block(&mut w, &steps, false);
            steps.clear();
        }
    }
    block(&mut w, &steps, true);
    w.finish()
}

/// The zlib form of `data`, as PNG files hold it.
pub fn to_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9c];
    out.extend_from_slice(&deflate(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// A gzip file (one member) holding `data`, as Python's `gzip.compress(data, mtime=0)` frames
/// it: no name, mtime 0, OS 255 (unknown).
pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
    out.extend_from_slice(&deflate(data));
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn b64(s: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(s.trim())
            .unwrap()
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
            let out = zlib(&b64(z), 1 << 20).expect("decodes");
            assert_eq!(out, expect());
        }
    }

    #[test]
    fn what_is_written_reads_back() {
        let mut x = 7u32;
        let mut noise = |n: usize, m: u32| -> Vec<u8> {
            let next = |_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                ((x >> 16) % m) as u8
            };
            (0..n).map(next).collect()
        };
        // more steps than one block holds, few and many symbols, one symbol, none
        let cases = [
            noise(200_000, 256),
            noise(300_000, 5),
            vec![9; 100_000],
            b"abcabcabcabcabc".to_vec(),
            vec![1],
            vec![],
        ];
        for d in cases {
            assert_eq!(inflate(&deflate(&d), d.len()).unwrap().0, d);
            assert_eq!(zlib(&to_zlib(&d), d.len()).unwrap(), d);
        }
    }

    /// Counts that double give Huffman codes as long as there are symbols.
    #[test]
    fn code_lengths_stay_within_their_limit() {
        let freq: Vec<u32> = (0..30).map(|i| 1 << i).collect();
        for max in [7, 15] {
            let l = lengths(&freq, max);
            assert!(l.iter().all(|&l| 0 < l && l <= max));
            let full: f64 = l.iter().map(|&l| 0.5f64.powi(l.into())).sum();
            assert_eq!(full, 1.0);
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

    #[test]
    fn crc32_matches_the_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    fn sample(n: usize, seed: u64) -> Vec<u8> {
        // text-like: words from a small vocabulary, some random bytes, long repeats
        let words: [&[u8]; 8] = [
            b"the ",
            b"chat ",
            b"brahma ",
            b"\xe6\xbc\xa2",
            b"node ",
            b"\n",
            b"{\"role\":",
            b"0123456789",
        ];
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match s % 11 {
                0 => out.push((s >> 8) as u8),
                1 if out.len() > 300 => {
                    let from = out.len() - 1 - (s >> 16) as usize % 300;
                    for k in 0..(s >> 32) as usize % 300 {
                        out.push(out[from + k]);
                    }
                }
                _ => out.extend_from_slice(words[(s >> 20) as usize % 8]),
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn deflate_round_trips_and_compresses_text() {
        for (n, seed) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (100, 5),
            (70_000, 6),
            (300_000, 7),
        ] {
            let d = sample(n, seed);
            let z = gzip(&d);
            assert_eq!(gunzip(&z, usize::MAX).unwrap(), d, "{n}");
        }
        let text = b"Lorem ipsum dolor sit amet, the chat goes on and on. ".repeat(2000);
        assert!(gzip(&text).len() * 20 < text.len());
        let zeros = vec![0u8; 1 << 20];
        assert!(gzip(&zeros).len() < 10_000);
        assert_eq!(gunzip(&gzip(&zeros), usize::MAX).unwrap(), zeros);
    }

    #[test]
    fn gunzip_reads_members_and_padding_like_python() {
        let mut two = gzip(b"hello ");
        two.extend_from_slice(&[0, 0, 0]);
        two.extend_from_slice(&gzip(b"world"));
        two.push(0);
        assert_eq!(gunzip(&two, 100).unwrap(), b"hello world");
        assert_eq!(gunzip(b"", 100).unwrap(), b"");
        assert!(gunzip(b"not gzip", 100).is_err());
        let z = gzip(&sample(5000, 9));
        assert!(matches!(gunzip(&z, 100), Err(InflateError::TooLarge)));
        for n in [1, 9, 10, 11, z.len() / 2, z.len() - 1] {
            assert!(gunzip(&z[..n], 1 << 20).is_err(), "{n}");
        }
        let mut bent = z.clone();
        bent[12..20].fill(0xff);
        assert!(gunzip(&bent, 1 << 20).is_err());
        for i in 0..z.len() {
            let mut c = z.clone();
            c[i] ^= 0x55;
            let _ = gunzip(&c, 1 << 20); // never panics
        }
    }

    const VECTORS: [&str; 3] = [
        include_str!("testdata/gzip/zlib0.b64"),
        include_str!("testdata/gzip/zlib1.b64"),
        include_str!("testdata/gzip/zlib9.b64"),
    ];
}
