// SPDX-License-Identifier: AGPL-3.0-only
//! The first frame of a GIF on its canvas, and how many frames there are.

use super::header::{damaged, le16, part, Header};
use crate::{Result, Rgb};

/// A picture block, with what the control block before it said.
struct Frame<'a> {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    interlaced: bool,
    /// Its own colours: three bytes each.
    palette: Option<&'a [u8]>,
    transparent: Option<u8>,
    /// Bits of a colour index in the compressed data, then where its blocks start.
    bits: u8,
    blocks: usize,
}

struct Walk<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Walk<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = part(self.data, self.at, n)?;
        self.at += n;
        Some(b)
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    /// The next block of a run; None at the run's end.
    fn block(&mut self) -> Option<&'a [u8]> {
        match self.byte()? {
            0 => None,
            n => self.take(usize::from(n)),
        }
    }

    fn palette(&mut self, flags: u8) -> Option<Option<&'a [u8]>> {
        if flags & 0x80 == 0 {
            return Some(None);
        }
        self.take(6 << (flags & 7)).map(Some)
    }

    /// The next frame, leaving the walk after its pixels.
    fn frame(&mut self) -> Option<Frame<'a>> {
        let mut transparent = None;
        loop {
            match self.byte()? {
                b';' => return None,
                b'!' => {
                    let control = self.byte()? == 0xF9;
                    while let Some(b) = self.block() {
                        if control && b.len() >= 4 {
                            transparent = (b[0] & 1 != 0).then_some(b[3]);
                        }
                    }
                }
                b',' => {
                    let b = self.take(9)?;
                    let palette = self.palette(b[8])?;
                    let bits = self.byte()?;
                    let blocks = self.at;
                    while self.block().is_some() {}
                    return Some(Frame {
                        left: le16(b, 0)?,
                        top: le16(b, 2)?,
                        width: le16(b, 4)?,
                        height: le16(b, 6)?,
                        interlaced: b[8] & 0x40 != 0,
                        palette,
                        transparent,
                        bits,
                        blocks,
                    });
                }
                _ => {}
            }
        }
    }
}

/// The canvas size, the shared palette, and a walk that starts at the first frame.
fn open(data: &[u8]) -> Option<(usize, usize, Option<&[u8]>, Walk<'_>)> {
    let mut walk = Walk { data, at: 0 };
    let screen = walk.take(13)?;
    let palette = walk.palette(screen[10])?;
    Some((le16(screen, 6)?, le16(screen, 8)?, palette, walk))
}

pub fn header(data: &[u8]) -> Option<Header> {
    let (width, height, _, mut walk) = open(data)?;
    let first = walk.frame()?;
    let mut frames = 1;
    while walk.frame().is_some() {
        frames += 1;
    }
    Some(Header {
        format: "gif",
        // A first frame that hangs over the edge widens the canvas
        width: width.max(first.left + first.width),
        height: height.max(first.top + first.height),
        frames,
        orientation: 1,
    })
}

pub fn read(data: &[u8], header: &Header) -> Result<Rgb> {
    let (_, _, shared, mut walk) = open(data).ok_or_else(damaged)?;
    let frame = walk.frame().ok_or_else(damaged)?;
    let indices = unpack(data, &frame).ok_or_else(damaged)?;
    // Without colours an index is a grey level, and Pillow then leaves transparency out. A palette
    // of just those levels counts as none.
    let palette = frame.palette.or(shared).filter(|p| {
        p.chunks_exact(3)
            .enumerate()
            .any(|(i, c)| c.iter().any(|&v| usize::from(v) != i))
    });
    let color = |i: u8| match palette {
        Some(_) if frame.transparent == Some(i) => [255; 3],
        Some(p) => match part(p, usize::from(i) * 3, 3) {
            Some(c) => [c[0], c[1], c[2]],
            None => [0; 3],
        },
        None => [i; 3],
    };
    let mut rgb = color(frame.transparent.unwrap_or(0)).repeat(header.width * header.height);
    let mut rows = indices.chunks(frame.width.max(1));
    let passes: &[(usize, usize)] = if frame.interlaced {
        &[(0, 8), (4, 8), (2, 4), (1, 2)]
    } else {
        &[(0, 1)]
    };
    for &(start, step) in passes {
        for y in (start..frame.height).step_by(step) {
            let at = ((frame.top + y) * header.width + frame.left) * 3;
            let row = rows.next().unwrap_or(&[]);
            for (px, &i) in rgb[at..].chunks_exact_mut(3).zip(row) {
                px.copy_from_slice(&color(i));
            }
        }
    }
    Rgb::new(header.width, header.height, rgb).map_err(|_| damaged())
}

/// The frame's colour indices, row after row as stored. None when the data is not valid or holds
/// too few.
fn unpack(data: &[u8], frame: &Frame) -> Option<Vec<u8>> {
    const CODES: usize = 4096;
    let size = frame.width * frame.height;
    if frame.bits > 11 {
        return None;
    }
    let clear = 1usize << frame.bits;
    let end = clear + 1;
    // A code past `end` stands for the string of another code and one more index
    let mut prefix = [0u16; CODES];
    let mut suffix = [0u8; CODES];
    let mut next = end + 1;
    let mut width = u32::from(frame.bits) + 1;
    let mut last: Option<usize> = None;
    let mut first = 0u8;
    let mut string = Vec::with_capacity(CODES);
    let mut out = Vec::with_capacity(size);
    let (mut held, mut nheld) = (0u32, 0u32);
    let mut blocks = Walk {
        data,
        at: frame.blocks,
    };
    let mut block = [].iter();
    while out.len() < size {
        while nheld < width {
            let b = match block.next() {
                Some(b) => *b,
                None => {
                    block = blocks.block()?.iter();
                    continue;
                }
            };
            held |= u32::from(b) << nheld;
            nheld += 8;
        }
        let code = (held & ((1 << width) - 1)) as usize;
        held >>= width;
        nheld -= width;
        if code == clear {
            next = end + 1;
            width = u32::from(frame.bits) + 1;
            last = None;
            continue;
        }
        if code == end
            || code > next
            || (code == next && last.is_none())
            || (last.is_none() && code > end)
        {
            return None;
        }
        // A code used in the step that defines it is the last string and its own first index
        let mut c = code;
        if code == next {
            string.push(first);
            c = last?;
        }
        while c > end {
            string.push(suffix[c]);
            c = usize::from(prefix[c]);
        }
        first = c as u8;
        string.push(first);
        out.extend(string.drain(..).rev());
        if let Some(l) = last {
            if next < CODES {
                prefix[next] = l as u16;
                suffix[next] = first;
                next += 1;
                if next == 1 << width && width < 12 {
                    width += 1;
                }
            }
        }
        last = Some(code);
    }
    out.truncate(size);
    Some(out)
}
