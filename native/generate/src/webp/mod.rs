// SPDX-License-Identifier: AGPL-3.0-only
//! Animated WebP, which browsers play in an <img> without a video codec: every frame a VP8 key
//! frame (RFC 6386) in a RIFF file. Prediction modes are chosen by what they cost in bits and error,
//! and the token probabilities are fitted to each frame; the method and its constants follow libwebp.
mod tables;
mod vp8;

use crate::Image;

fn chunk(out: &mut Vec<u8>, name: &[u8; 4], body: &[u8]) {
    out.extend(name);
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
}

fn u24(v: usize) -> [u8; 3] {
    [v as u8, (v >> 8) as u8, (v >> 16) as u8]
}

/// Frames of one size shown `ms` milliseconds each, over and over; quality 0 to 100.
pub fn animation(frames: &[Image], ms: usize, quality: f32) -> Vec<u8> {
    let Some(first) = frames.first() else {
        return Vec::new();
    };
    let (w, h) = (first.width, first.height);
    let coded: Vec<Vec<u8>> = std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let work = frames.chunks(frames.len().div_ceil(threads)).map(|part| {
            let code = move |f: &Image| vp8::frame(w, h, &f.rgb, quality);
            s.spawn(move || part.iter().map(code).collect::<Vec<_>>())
        });
        let work: Vec<_> = work.collect();
        work.into_iter()
            .flat_map(|t| t.join().expect("encoding a frame"))
            .collect()
    });
    let mut body = b"WEBP".to_vec();
    let mut head = vec![0x02, 0, 0, 0]; // it moves
    head.extend(u24(w - 1));
    head.extend(u24(h - 1));
    chunk(&mut body, b"VP8X", &head);
    chunk(&mut body, b"ANIM", &[255, 255, 255, 255, 0, 0]); // white behind, forever
    for frame in coded {
        let mut f = vec![0; 6]; // at the top left
        f.extend(u24(w - 1));
        f.extend(u24(h - 1));
        f.extend(u24(ms));
        f.push(0x02); // in place of the one before
        chunk(&mut f, b"VP8 ", &frame);
        chunk(&mut body, b"ANMF", &f);
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    chunk(&mut out, b"RIFF", &body);
    out
}
