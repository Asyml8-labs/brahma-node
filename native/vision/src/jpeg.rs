// SPDX-License-Identifier: AGPL-3.0-only
//! Writing JPEG: baseline, colour at half size, the standard's own tables (ITU T.81, Annex K).

use std::borrow::Cow;

use brahma_engine::image::resize_bicubic;

use crate::Rgb;

#[rustfmt::skip]
const LIGHT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
#[rustfmt::skip]
const COLOUR: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];
#[rustfmt::skip]
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// A Huffman table as the file stores it: how many codes have each length, and their values.
struct Table {
    counts: [u8; 16],
    values: &'static [u8],
}

const STEPS: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const LIGHT_DC: Table = Table {
    counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    values: STEPS,
};
const COLOUR_DC: Table = Table {
    counts: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    values: STEPS,
};
const LIGHT_AC: Table = Table {
    counts: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
    values: b"\x01\x02\x03\x00\x04\x11\x05\x12\x21\x31\x41\x06\x13\x51\x61\x07\x22\x71\x14\x32\x81\
\x91\xa1\x08\x23\x42\xb1\xc1\x15\x52\xd1\xf0\x24\x33\x62\x72\x82\x09\x0a\x16\x17\x18\x19\x1a\x25\
\x26\x27\x28\x29\x2a\x34\x35\x36\x37\x38\x39\x3a\x43\x44\x45\x46\x47\x48\x49\x4a\x53\x54\x55\x56\
\x57\x58\x59\x5a\x63\x64\x65\x66\x67\x68\x69\x6a\x73\x74\x75\x76\x77\x78\x79\x7a\x83\x84\x85\x86\
\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\
\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\
\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa",
};
const COLOUR_AC: Table = Table {
    counts: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
    values: b"\x00\x01\x02\x03\x11\x04\x05\x21\x31\x06\x12\x41\x51\x07\x61\x71\x13\x22\x32\x81\x08\
\x14\x42\x91\xa1\xb1\xc1\x09\x23\x33\x52\xf0\x15\x62\x72\xd1\x0a\x16\x24\x34\xe1\x25\xf1\x17\x18\
\x19\x1a\x26\x27\x28\x29\x2a\x35\x36\x37\x38\x39\x3a\x43\x44\x45\x46\x47\x48\x49\x4a\x53\x54\x55\
\x56\x57\x58\x59\x5a\x63\x64\x65\x66\x67\x68\x69\x6a\x73\x74\x75\x76\x77\x78\x79\x7a\x82\x83\x84\
\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\
\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\
\xd8\xd9\xda\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa",
};

impl Table {
    /// Each value's code and its length.
    fn codes(&self) -> [(u16, u8); 256] {
        let mut out = [(0, 0); 256];
        let (mut code, mut at) = (0u32, 0);
        for (len, &n) in (1..).zip(&self.counts) {
            for _ in 0..n {
                out[self.values[at] as usize] = (code as u16, len);
                code += 1;
                at += 1;
            }
            code <<= 1;
        }
        out
    }
}

struct Bits {
    out: Vec<u8>,
    held: u32,
    n: u8,
}

impl Bits {
    fn put(&mut self, code: u16, len: u8) {
        self.held = self.held << len | code as u32;
        self.n += len;
        while self.n >= 8 {
            self.n -= 8;
            let b = (self.held >> self.n) as u8;
            self.out.push(b);
            if b == 255 {
                self.out.push(0);
            }
        }
    }

    /// A number as the file writes it: its length's code, then its bits.
    fn number(&mut self, v: i32, zeros: u8, codes: &[(u16, u8); 256]) {
        let len = (32 - v.unsigned_abs().leading_zeros()) as u8;
        let (code, n) = codes[(zeros << 4 | len) as usize];
        self.put(code, n);
        let bits = if v < 0 { v - 1 } else { v };
        self.put((bits & ((1 << len) - 1)) as u16, len);
    }
}

fn huffman(out: &mut Vec<u8>) {
    for (id, t) in [
        (0, &LIGHT_DC),
        (16, &LIGHT_AC),
        (1, &COLOUR_DC),
        (17, &COLOUR_AC),
    ] {
        out.extend([255, 0xc4]);
        out.extend((19 + t.values.len() as u16).to_be_bytes());
        out.push(id);
        out.extend(t.counts);
        out.extend(t.values);
    }
}

/// A webcam's JPEG with its Huffman tables: many leave out the standard's own.
pub(crate) fn whole(jpeg: &[u8]) -> Cow<'_, [u8]> {
    let mut at = 2;
    while let Some(&[255, kind, a, b]) = jpeg.get(at..at + 4) {
        match kind {
            0xc4 => break,
            0xda => {
                let mut out = jpeg[..at].to_vec();
                huffman(&mut out);
                out.extend(&jpeg[at..]);
                return out.into();
            }
            _ => at += 2 + u16::from_be_bytes([a, b]) as usize,
        }
    }
    jpeg.into()
}

/// The picture as a JPEG of `quality` (1 to 100), made smaller first when a side is over `side`.
pub fn encode(img: &Rgb, side: usize, quality: u32) -> Vec<u8> {
    let long = img.width.max(img.height);
    let small;
    let img = if long > side {
        let to = |v: usize| ((v * side) as f64 / long as f64).round().max(1.0) as usize;
        small = resize_bicubic(img, to(img.width), to(img.height));
        &small
    } else {
        img
    };
    let q = quality.clamp(1, 100);
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let table = |t: &[u8; 64]| t.map(|v| ((v as u32 * scale + 50) / 100).clamp(1, 255) as u8);
    let tables = [table(&LIGHT), table(&COLOUR)];

    let mut out = b"\xff\xd8\xff\xe0\0\x10JFIF\0\x01\x01\0\0\x01\0\x01\0\0".to_vec();
    for (i, t) in tables.iter().enumerate() {
        out.extend([255, 0xdb, 0, 67, i as u8]);
        out.extend(ZIGZAG.map(|k| t[k]));
    }
    let [h1, h0] = (img.height as u16).to_be_bytes();
    let [w1, w0] = (img.width as u16).to_be_bytes();
    out.extend([
        255, 0xc0, 0, 17, 8, h1, h0, w1, w0, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1,
    ]);
    huffman(&mut out);
    out.extend([255, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]);

    let codes = [
        [LIGHT_DC.codes(), LIGHT_AC.codes()],
        [COLOUR_DC.codes(), COLOUR_AC.codes()],
    ];
    let waves: [[f32; 8]; 8] = std::array::from_fn(|u| {
        std::array::from_fn(|x| {
            let c = if u == 0 { 0.5f32.sqrt() } else { 1.0 };
            c / 2.0 * ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos()
        })
    });
    let mut bits = Bits { out, held: 0, n: 0 };
    let mut last = [0; 3];
    let mut block = |bits: &mut Bits, part: usize, v: &[[f32; 8]; 8]| {
        let t = usize::from(part > 0);
        // the cosine transform, over the rows and then down the columns
        let rows = v.map(|r| waves.map(|w| (0..8).map(|x| r[x] * w[x]).sum::<f32>()));
        let whole: [i32; 64] = std::array::from_fn(|i| {
            let k = ZIGZAG[i];
            let sum: f32 = (0..8).map(|y| rows[y][k % 8] * waves[k / 8][y]).sum();
            (sum / tables[t][k] as f32).round() as i32
        });
        bits.number(whole[0] - last[part], 0, &codes[t][0]);
        last[part] = whole[0];
        let mut zeros = 0;
        for &v in &whole[1..] {
            if v == 0 {
                zeros += 1;
                continue;
            }
            while zeros > 15 {
                let (code, n) = codes[t][1][0xf0];
                bits.put(code, n);
                zeros -= 16;
            }
            bits.number(v, zeros, &codes[t][1]);
            zeros = 0;
        }
        if zeros > 0 {
            let (code, n) = codes[t][1][0];
            bits.put(code, n);
        }
    };
    for top in (0..img.height).step_by(16) {
        for left in (0..img.width).step_by(16) {
            let mut light = [[[0f32; 8]; 8]; 4];
            let mut colour = [[[0f32; 8]; 8]; 2];
            for y in 0..16 {
                for x in 0..16 {
                    // past the edge, the last pixel again
                    let at =
                        (top + y).min(img.height - 1) * img.width + (left + x).min(img.width - 1);
                    let [r, g, b] = [0, 1, 2].map(|c| img.rgb[at * 3 + c] as f32);
                    light[y / 8 * 2 + x / 8][y % 8][x % 8] =
                        0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    colour[0][y / 2][x / 2] += (-0.168_736 * r - 0.331_264 * g + 0.5 * b) / 4.0;
                    colour[1][y / 2][x / 2] += (0.5 * r - 0.418_688 * g - 0.081_312 * b) / 4.0;
                }
            }
            light.iter().for_each(|v| block(&mut bits, 0, v));
            block(&mut bits, 1, &colour[0]);
            block(&mut bits, 2, &colour[1]);
        }
    }
    bits.put(127, 7);
    bits.out.extend([255, 0xd9]);
    bits.out
}
