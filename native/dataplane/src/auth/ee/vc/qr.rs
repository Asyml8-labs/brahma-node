// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! QR codes (ISO/IEC 18004) for the wallet page: byte mode, error correction level M,
//! versions 1 to 40, mask chosen by the standard's penalty score. Drawn as SVG.

const BLOCKS_M: [(usize, usize, usize, usize, usize); 40] = [
    (10, 1, 16, 0, 0),
    (16, 1, 28, 0, 0),
    (26, 1, 44, 0, 0),
    (18, 2, 32, 0, 0),
    (24, 2, 43, 0, 0),
    (16, 4, 27, 0, 0),
    (18, 4, 31, 0, 0),
    (22, 2, 38, 2, 39),
    (22, 3, 36, 2, 37),
    (26, 4, 43, 1, 44),
    (30, 1, 50, 4, 51),
    (22, 6, 36, 2, 37),
    (22, 8, 37, 1, 38),
    (24, 4, 40, 5, 41),
    (24, 5, 41, 5, 42),
    (28, 7, 45, 3, 46),
    (28, 10, 46, 1, 47),
    (26, 9, 43, 4, 44),
    (26, 3, 44, 11, 45),
    (26, 3, 41, 13, 42),
    (26, 17, 42, 0, 0),
    (28, 17, 46, 0, 0),
    (28, 4, 47, 14, 48),
    (28, 6, 45, 14, 46),
    (28, 8, 47, 13, 48),
    (28, 19, 46, 4, 47),
    (28, 22, 45, 3, 46),
    (28, 3, 45, 23, 46),
    (28, 21, 45, 7, 46),
    (28, 19, 47, 10, 48),
    (28, 2, 46, 29, 47),
    (28, 10, 46, 23, 47),
    (28, 14, 46, 21, 47),
    (28, 14, 46, 23, 47),
    (28, 12, 47, 26, 48),
    (28, 6, 47, 34, 48),
    (28, 29, 46, 14, 47),
    (28, 13, 46, 32, 47),
    (28, 40, 47, 7, 48),
    (28, 18, 47, 31, 48),
];

fn data_capacity(v: usize) -> usize {
    let (_, n1, d1, n2, d2) = BLOCKS_M[v - 1];
    n1 * d1 + n2 * d2
}

/// GF(256) with x^8 + x^4 + x^3 + x^2 + 1.
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut r = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            r ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1d;
        }
        b >>= 1;
    }
    r
}

/// Reed-Solomon remainder of `data` for `n` error correction bytes.
fn rs(data: &[u8], n: usize) -> Vec<u8> {
    // Generator (x - a^0)(x - a^1)...(x - a^(n-1)), coefficients highest first, leading 1 dropped.
    let mut gen = vec![0u8; n];
    gen[n - 1] = 1;
    let mut root = 1u8;
    for _ in 0..n {
        for j in 0..n {
            gen[j] = gf_mul(gen[j], root);
            if j + 1 < n {
                gen[j] ^= gen[j + 1];
            }
        }
        root = gf_mul(root, 2);
    }
    let mut rem = vec![0u8; n];
    for &b in data {
        let f = b ^ rem[0];
        rem.rotate_left(1);
        rem[n - 1] = 0;
        for j in 0..n {
            rem[j] ^= gf_mul(gen[j], f);
        }
    }
    rem
}

/// Data codewords (with padding) followed by error correction, interleaved.
fn codewords(bytes: &[u8], v: usize) -> Vec<u8> {
    let cap = data_capacity(v);
    let mut bits: Vec<bool> = Vec::new();
    let put = |val: usize, n: usize, bits: &mut Vec<bool>| {
        for i in (0..n).rev() {
            bits.push(val >> i & 1 == 1);
        }
    };
    put(4, 4, &mut bits);
    put(bytes.len(), if v < 10 { 8 } else { 16 }, &mut bits);
    for &b in bytes {
        put(b as usize, 8, &mut bits);
    }
    let room = cap * 8 - bits.len();
    put(0, room.min(4), &mut bits);
    let pad = (8 - bits.len() % 8) % 8;
    put(0, pad, &mut bits);
    let mut data: Vec<u8> = bits
        .chunks(8)
        .map(|c| c.iter().fold(0u8, |a, &b| a << 1 | u8::from(b)))
        .collect();
    let mut p = [0xecu8, 0x11].into_iter().cycle();
    while data.len() < cap {
        data.push(p.next().expect("cycle"));
    }
    let (ec, n1, d1, n2, d2) = BLOCKS_M[v - 1];
    let mut blocks = Vec::new();
    let mut at = 0;
    for (n, d) in [(n1, d1), (n2, d2)] {
        for _ in 0..n {
            blocks.push(&data[at..at + d]);
            at += d;
        }
    }
    let ecs: Vec<Vec<u8>> = blocks.iter().map(|b| rs(b, ec)).collect();
    let mut out = Vec::new();
    for i in 0..d1.max(d2) {
        for b in &blocks {
            if let Some(&x) = b.get(i) {
                out.push(x);
            }
        }
    }
    for i in 0..ec {
        for e in &ecs {
            out.push(e[i]);
        }
    }
    out
}

struct Grid {
    n: usize,
    dark: Vec<bool>,
    fixed: Vec<bool>,
}

impl Grid {
    fn set(&mut self, x: usize, y: usize, d: bool) {
        self.dark[y * self.n + x] = d;
        self.fixed[y * self.n + x] = true;
    }
    fn get(&self, x: usize, y: usize) -> bool {
        self.dark[y * self.n + x]
    }
}

fn bch(data: u32, poly: u32, bits: u32) -> u32 {
    let deg = 32 - poly.leading_zeros() - 1;
    let mut r = data << deg;
    for i in (deg..deg + bits).rev() {
        if r >> i & 1 == 1 {
            r ^= poly << (i - deg);
        }
    }
    data << deg | r
}

fn alignment(v: usize) -> Vec<usize> {
    if v == 1 {
        return vec![];
    }
    let n = v / 7 + 2;
    let size = v * 4 + 17;
    let step = if v == 32 {
        26
    } else {
        (v * 4 + n * 2 + 1) / (n * 2 - 2) * 2
    };
    let mut out: Vec<usize> = (0..n - 1).map(|i| size - 7 - i * step).collect();
    out.push(6);
    out.reverse();
    out
}

fn function_patterns(v: usize) -> Grid {
    let n = v * 4 + 17;
    let mut g = Grid {
        n,
        dark: vec![false; n * n],
        fixed: vec![false; n * n],
    };
    for i in 0..n {
        g.set(6, i, i % 2 == 0);
        g.set(i, 6, i % 2 == 0);
    }
    for (cx, cy) in [(3, 3), (n - 4, 3), (3, n - 4)] {
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let (x, y) = (cx as i32 + dx, cy as i32 + dy);
                if x >= 0 && y >= 0 && (x as usize) < n && (y as usize) < n {
                    let d = dx.abs().max(dy.abs());
                    g.set(x as usize, y as usize, d != 2 && d != 4);
                }
            }
        }
    }
    let al = alignment(v);
    let last = al.len().saturating_sub(1);
    for (i, &ax) in al.iter().enumerate() {
        for (j, &ay) in al.iter().enumerate() {
            if (i == 0 && j == 0) || (i == 0 && j == last) || (i == last && j == 0) {
                continue;
            }
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let d = dx.abs().max(dy.abs());
                    g.set((ax as i32 + dx) as usize, (ay as i32 + dy) as usize, d != 1);
                }
            }
        }
    }
    format_bits(&mut g, 0);
    if v >= 7 {
        let bits = bch(v as u32, 0x1f25, 6);
        for i in 0..18 {
            let d = bits >> i & 1 == 1;
            let (a, b) = (n - 11 + i % 3, i / 3);
            g.set(a, b, d);
            g.set(b, a, d);
        }
    }
    g
}

fn format_bits(g: &mut Grid, mask: u32) {
    // Level M is 00.
    let bits = bch(mask, 0x537, 5) ^ 0x5412;
    let n = g.n;
    let bit = |i: u32| bits >> i & 1 == 1;
    for i in 0..=5 {
        g.set(8, i, bit(i as u32));
    }
    g.set(8, 7, bit(6));
    g.set(8, 8, bit(7));
    g.set(7, 8, bit(8));
    for i in 9..15 {
        g.set(14 - i, 8, bit(i as u32));
    }
    for i in 0..8 {
        g.set(n - 1 - i, 8, bit(i as u32));
    }
    for i in 8..15 {
        g.set(8, n - 15 + i, bit(i as u32));
    }
    g.set(8, n - 8, true);
}

fn place(g: &mut Grid, data: &[u8]) {
    let n = g.n;
    let mut i = 0usize;
    let mut right = n as i32 - 1;
    while right >= 1 {
        if right == 6 {
            right = 5;
        }
        for vert in 0..n {
            for j in 0..2 {
                let x = (right - j) as usize;
                let upward = (right + 1) & 2 == 0;
                let y = if upward { n - 1 - vert } else { vert };
                if !g.fixed[y * n + x] && i < data.len() * 8 {
                    g.dark[y * n + x] = data[i >> 3] >> (7 - (i & 7)) & 1 == 1;
                    i += 1;
                }
            }
        }
        right -= 2;
    }
}

fn apply_mask(g: &mut Grid, m: u32) {
    let n = g.n;
    for y in 0..n {
        for x in 0..n {
            let flip = match m {
                0 => (x + y) % 2 == 0,
                1 => y % 2 == 0,
                2 => x % 3 == 0,
                3 => (x + y) % 3 == 0,
                4 => (x / 3 + y / 2) % 2 == 0,
                5 => x * y % 2 + x * y % 3 == 0,
                6 => (x * y % 2 + x * y % 3) % 2 == 0,
                _ => ((x + y) % 2 + x * y % 3) % 2 == 0,
            };
            if flip && !g.fixed[y * n + x] {
                g.dark[y * n + x] ^= true;
            }
        }
    }
}

fn penalty(g: &Grid) -> usize {
    let n = g.n;
    let mut score = 0;
    let line = |get: &dyn Fn(usize) -> bool| -> usize {
        let mut s = 0;
        let mut run = 1;
        for i in 1..n {
            if get(i) == get(i - 1) {
                run += 1;
            } else {
                if run >= 5 {
                    s += run - 2;
                }
                run = 1;
            }
        }
        if run >= 5 {
            s += run - 2;
        }
        // 1:1:3:1:1 finder-like runs with four light modules on either side.
        let pat = [true, false, true, true, true, false, true];
        for i in 0..n.saturating_sub(6) {
            if (0..7).all(|k| get(i + k) == pat[k]) {
                let before = (i.saturating_sub(4)..i).all(|k| !get(k)) && i >= 4;
                let after = i + 11 <= n && (i + 7..i + 11).all(|k| !get(k));
                if before || after {
                    s += 40;
                }
            }
        }
        s
    };
    for y in 0..n {
        score += line(&|x| g.get(x, y));
    }
    for x in 0..n {
        score += line(&|y| g.get(x, y));
    }
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let c = g.get(x, y);
            if c == g.get(x + 1, y) && c == g.get(x, y + 1) && c == g.get(x + 1, y + 1) {
                score += 3;
            }
        }
    }
    let dark = g.dark.iter().filter(|&&d| d).count();
    let total = n * n;
    // 10 points per full 5% that the dark share is away from 50%.
    score + (dark * 20).abs_diff(total * 10) / total * 10
}

/// The QR symbol for `bytes`, with the given mask or the best one: its side and its modules
/// (row-major, true is dark).
fn build(bytes: &[u8], mask: Option<u32>) -> Option<(usize, Vec<bool>)> {
    let v = (1..=40).find(|&v| {
        let header = 4 + if v < 10 { 8 } else { 16 };
        header + bytes.len() * 8 <= data_capacity(v) * 8
    })?;
    let data = codewords(bytes, v);
    let mut best: Option<(usize, Grid)> = None;
    for m in mask.map_or(0..8, |m| m..m + 1) {
        let mut g = function_patterns(v);
        place(&mut g, &data);
        apply_mask(&mut g, m);
        format_bits(&mut g, m);
        let p = penalty(&g);
        if best.as_ref().map_or(true, |b| p < b.0) {
            best = Some((p, g));
        }
    }
    let g = best?.1;
    Some((g.n, g.dark))
}

pub fn encode(bytes: &[u8]) -> Option<(usize, Vec<bool>)> {
    build(bytes, None)
}

/// An SVG of the QR code for `text`, with a four-module quiet zone and a title.
pub fn svg(text: &str, title: &str) -> Option<String> {
    let (n, dark) = encode(text.as_bytes())?;
    let size = n + 8;
    let mut path = String::new();
    for y in 0..n {
        let mut x = 0;
        while x < n {
            if dark[y * n + x] {
                let start = x;
                while x < n && dark[y * n + x] {
                    x += 1;
                }
                path.push_str(&format!(
                    "M{} {}h{}v1h-{}z",
                    start + 4,
                    y + 4,
                    x - start,
                    x - start
                ));
            } else {
                x += 1;
            }
        }
    }
    Some(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {size} {size}\" \
         shape-rendering=\"crispEdges\"><title>{title}</title>\
         <rect width=\"{size}\" height=\"{size}\" fill=\"#fff\"/>\
         <path fill=\"#000\" d=\"{path}\"/></svg>"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize, dark: &[bool]) -> Vec<String> {
        dark.chunks(n)
            .map(|r| r.iter().map(|&d| if d { '1' } else { '0' }).collect())
            .collect()
    }

    /// Symbols made by segno 1.6 (byte mode, level M, no boost, forced mask): "<mask> <text>"
    /// then the rows. segno adds a whole zero byte after the terminator when the bits already
    /// end on a byte boundary; the vectors were made with that one step patched to the
    /// standard's "pad to the boundary" (ISO/IEC 18004 7.4.10).
    #[test]
    fn symbols_match_segno_for_every_mask() {
        let mut lines = include_str!("testdata/qr_segno.txt").lines();
        let mut seen = 0;
        while let Some(head) = lines.next() {
            let (mask, text) = head.split_once(' ').expect("header");
            let (n, dark) = build(text.as_bytes(), Some(mask.parse().unwrap())).unwrap();
            let want: Vec<&str> = lines.by_ref().take(n).collect();
            assert_eq!(rows(n, &dark), want, "mask {mask}, {} bytes", text.len());
            seen += 1;
        }
        assert!(seen >= 8);
    }

    #[test]
    fn long_urls_fit_and_too_long_text_does_not() {
        assert!(encode(&[b'a'; 2331]).is_some());
        assert!(encode(&[b'a'; 2332]).is_none());
        let svg = svg("openid4vp://?client_id=x", "QR").unwrap();
        assert!(svg.starts_with("<svg") && svg.contains("<title>QR</title>"));
    }
}
