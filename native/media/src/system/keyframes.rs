// SPDX-License-Identifier: AGPL-3.0-only
//! Whole pictures out of an MP4 or MOV file: which samples to decode for the stills. VideoToolbox
//! decodes samples but opens no files, and a key frame decodes without any other. Media Foundation
//! opens files, but passes over edit lists, so it gets each key frame in a file of its own.

use std::borrow::Cow;

use crate::video::{be, boxes, child, mp4_video};

/// A sample entry's fields before its own boxes (ISO/IEC 14496-12, VisualSampleEntry).
const ENTRY_BYTES: usize = 86;
/// Key frames looked at: more than any file under the size limit needs.
const MAX_KEYS: usize = 1 << 20;

#[derive(Debug, Clone, PartialEq)]
pub struct Track<'a> {
    pub codec: u32,
    pub width: u16,
    pub height: u16,
    /// The box that sets the decoder up: its type and contents.
    pub config: Option<([u8; 4], Cow<'a, [u8]>)>,
}

/// Pictures' times in seconds and their samples' bytes.
pub type Frames<'a> = Vec<(f64, Cow<'a, [u8]>)>;

/// The video track, and for each of `times` the last key frame at or before it: its time and
/// bytes. A key frame found twice is given once. Of HEVC, only the base layer. None for a file that
/// is laid out otherwise.
pub fn find<'a>(data: &'a [u8], times: &[f64]) -> Option<(Track<'a>, Frames<'a>)> {
    let trak = mp4_video(data)?;
    let mdia = child(trak, b"mdia")?;
    let scale = {
        let mdhd = child(mdia, b"mdhd")?;
        be(mdhd, if mdhd.first()? == &1 { 20 } else { 12 }, 4).filter(|&s| s > 0)? as f64
    };
    let stbl = child(child(mdia, b"minf")?, b"stbl")?;
    let entry = child(stbl, b"stsd")?.get(8..)?;
    let entry = entry.get(..usize::try_from(be(entry, 0, 4)?).ok()?)?;
    let configs: [&[u8; 4]; 5] = [b"avcC", b"hvcC", b"av1C", b"vpcC", b"esds"];
    let config = boxes(entry.get(ENTRY_BYTES..).unwrap_or_default())
        .find_map(|(kind, body)| Some((**configs.iter().find(|c| *c == &kind)?, body)));
    let base = config.filter(|(kind, _)| kind == b"hvcC");
    let base = base.and_then(|(_, body)| hevc_config(body));
    let prefix = base.as_ref().map(|(_, prefix)| *prefix);
    let config = config.map(|(kind, body)| match base {
        Some((base, _)) => (kind, Cow::Owned(base)),
        None => (kind, Cow::Borrowed(body)),
    });
    let track = Track {
        codec: be(entry, 4, 4)? as u32,
        width: be(entry, 32, 2)? as u16,
        height: be(entry, 34, 2)? as u16,
        config,
    };
    let samples = Samples::read(stbl)?;
    let start = child(trak, b"edts").and_then(first_shown).unwrap_or(0);
    let keys: Vec<(f64, u64)> = samples
        .keys()
        .into_iter()
        .map(|(at, i)| ((at.saturating_sub(start)) as f64 / scale, i))
        .collect();
    let mut last = None;
    let mut found = Vec::new();
    for t in times {
        let key = keys.iter().take_while(|(at, _)| at <= t).last();
        let &(at, i) = key.or(keys.first())?;
        if last.replace(i) != Some(i) {
            let bytes = samples.bytes(data, i)?;
            let base = prefix.and_then(|n| hevc_sample(bytes, n));
            found.push((at.max(0.0), base.map_or(Cow::Borrowed(bytes), Cow::Owned)));
        }
    }
    Some((track, found))
}

/// An MP4 file with this one picture.
#[cfg(any(windows, test))]
pub fn alone(track: &Track, frame: &[u8]) -> Vec<u8> {
    fn boxed(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
        let body = parts.concat();
        let size = (body.len() as u32 + 8).to_be_bytes();
        [&size[..], kind, &body].concat()
    }
    /// A box of 32-bit numbers.
    fn table(kind: &[u8; 4], numbers: &[u32]) -> Vec<u8> {
        let bytes: Vec<u8> = numbers.iter().flat_map(|n| n.to_be_bytes()).collect();
        boxed(kind, &[&bytes])
    }
    const ONE: u32 = 1 << 16; // in 16.16 fixed point
    const PLAIN: [u32; 9] = [ONE, 0, 0, 0, ONE, 0, 0, 0, 1 << 30]; // a matrix that turns nothing
    const MS: u32 = 1000;
    let (width, height) = (u32::from(track.width), u32::from(track.height));

    let ftyp = boxed(b"ftyp", &[b"isom\0\0\x02\0isommp42"]);
    let mdat = boxed(b"mdat", &[frame]);
    let at = ftyp.len() as u32 + 8;

    let mut entry = vec![0; ENTRY_BYTES - 8];
    entry[7] = 1; // the data is in this file
    entry[24..26].copy_from_slice(&track.width.to_be_bytes());
    entry[26..28].copy_from_slice(&track.height.to_be_bytes());
    entry[28..32].copy_from_slice(&(72 * ONE).to_be_bytes());
    entry[32..36].copy_from_slice(&(72 * ONE).to_be_bytes());
    entry[41] = 1; // one picture in a sample
    entry[75] = 24; // bits of colour
    entry[76..].fill(0xFF); // no colour table
    if let Some((kind, body)) = &track.config {
        entry.extend(boxed(kind, &[body]));
    }
    let entry = boxed(&track.codec.to_be_bytes(), &[&entry]);
    let stbl = boxed(
        b"stbl",
        &[
            &boxed(b"stsd", &[&[0, 0, 0, 0, 0, 0, 0, 1], &entry]),
            &table(b"stts", &[0, 1, 1, MS]),
            &table(b"stss", &[0, 1, 1]),
            &table(b"stsc", &[0, 1, 1, 1, 1]),
            &table(b"stsz", &[0, 0, 1, frame.len() as u32]),
            &table(b"stco", &[0, 1, at]),
        ],
    );
    let here = table(b"url ", &[1]);
    let dref = boxed(b"dref", &[&[0, 0, 0, 0, 0, 0, 0, 1], &here]);
    let minf = boxed(
        b"minf",
        &[
            &table(b"vmhd", &[1, 0, 0]),
            &boxed(b"dinf", &[&dref]),
            &stbl,
        ],
    );
    let hdlr = boxed(b"hdlr", &[&[0; 8], b"vide", &[0; 13]]);
    let mdhd = table(b"mdhd", &[0, 0, 0, MS, MS, 0x55C4_0000]); // no language
    let mdia = boxed(b"mdia", &[&mdhd, &hdlr, &minf]);

    let mut tkhd = vec![3, 0, 0, 1, 0, MS, 0, 0, 0, 0]; // in use, track 1
    tkhd.extend(PLAIN);
    tkhd.extend([width * ONE, height * ONE]);
    let trak = boxed(b"trak", &[&table(b"tkhd", &tkhd), &mdia]);
    let mut mvhd = vec![0, 0, 0, MS, MS, ONE, 0x0100_0000, 0, 0];
    mvhd.extend(PLAIN);
    mvhd.extend([0, 0, 0, 0, 0, 0, 2]);
    let moov = boxed(b"moov", &[&table(b"mvhd", &mvhd), &trak]);
    [ftyp, mdat, moov].concat()
}

// Apple's videos with a transparent background hold it as a second HEVC layer, and spatial videos
// the other eye's picture. VideoToolbox answers "bad data" to the first kind unless its second
// layer and the messages about it are gone (ISO/IEC 14496-15, HEVCDecoderConfigurationRecord).

/// A unit's type and layer (ITU-T H.265, 7.3.1.2).
fn hevc_unit(unit: &[u8]) -> Option<(u8, u8)> {
    let (a, b) = (*unit.first()?, *unit.get(1)?);
    Some((a >> 1 & 0x3F, (a & 1) << 5 | b >> 3))
}

/// The base layer's parameter sets of an hvcC box, as an hvcC box without messages (SEI), and how
/// many bytes give a unit's length in the samples.
fn hevc_config(body: &[u8]) -> Option<(Vec<u8>, usize)> {
    const HEAD: usize = 22;
    const MESSAGES: [u8; 2] = [39, 40];
    let mut out = body.get(..=HEAD)?.to_vec();
    out[HEAD] = 0;
    let mut at = HEAD + 1;
    for _ in 0..body[HEAD] {
        let (kind, units) = (*body.get(at)?, be(body, at + 1, 2)?);
        at += 3;
        let (start, mut kept) = (out.len(), 0u16);
        out.extend([kind, 0, 0]);
        for _ in 0..units {
            let end = at + 2 + be(body, at, 2)? as usize;
            let (of, layer) = hevc_unit(body.get(at + 2..end)?)?;
            if layer == 0 && !MESSAGES.contains(&of) {
                out.extend(&body[at..end]);
                kept += 1;
            }
            at = end;
        }
        if kept > 0 {
            out[start + 1..start + 3].copy_from_slice(&kept.to_be_bytes());
            out[HEAD] += 1;
        } else {
            out.truncate(start);
        }
    }
    Some((out, usize::from(body[HEAD - 1] & 3) + 1))
}

/// A sample's units of the base layer. `prefix`: the bytes that give a unit's length.
fn hevc_sample(sample: &[u8], prefix: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(sample.len());
    let mut at = 0;
    while at < sample.len() {
        let start = at + prefix;
        let end = start.checked_add(be(sample, at, prefix)? as usize)?;
        if hevc_unit(sample.get(start..end)?)?.1 == 0 {
            out.extend(&sample[at..end]);
        }
        at = end;
    }
    Some(out)
}

/// The time of the first picture shown, where the track's edit list starts it later than zero.
fn first_shown(edts: &[u8]) -> Option<i64> {
    let elst = child(edts, b"elst")?;
    let (row, wide) = if elst.first()? == &1 {
        (20, 8)
    } else {
        (12, 4)
    };
    let starts = elst.get(8..)?.chunks_exact(row);
    let mut starts = starts.filter_map(|r| match (be(r, wide, wide)?, wide) {
        (v, 4) => Some(i64::from(v as u32 as i32)),
        (v, _) => Some(v as i64),
    });
    starts.find(|&v| v >= 0) // -1: nothing is shown yet
}

/// The tables that say where each sample is.
struct Samples<'a> {
    /// Runs of samples of one length: (count, length).
    durations: &'a [u8],
    /// Runs of samples shown as long after their place in the file's order: (count, delay).
    delays: &'a [u8],
    /// The key frames, counted from 1. None: every sample is one.
    keys: Option<&'a [u8]>,
    /// Runs of chunks with as many samples each: (first chunk, samples, entry), counted from 1.
    runs: &'a [u8],
    /// Each chunk's place in the file, in numbers of `wide` bytes.
    chunks: &'a [u8],
    wide: usize,
    /// Every sample's size, or 0 when `sizes` holds one for each.
    size: u64,
    sizes: &'a [u8],
    count: u64,
}

impl<'a> Samples<'a> {
    fn read(stbl: &'a [u8]) -> Option<Samples<'a>> {
        // after a table's version, flags and `skip` bytes: its count and its rows
        let table = |kind: &[u8], skip: usize| {
            let b = child(stbl, kind)?;
            Some((be(b, 4 + skip, 4)?, b.get(8 + skip..)?))
        };
        let (count, sizes) = table(b"stsz", 4)?;
        let (chunks, wide) = match table(b"stco", 0) {
            Some((_, t)) => (t, 4),
            None => (table(b"co64", 0)?.1, 8),
        };
        Some(Samples {
            durations: table(b"stts", 0)?.1,
            delays: table(b"ctts", 0).map_or(&[], |t| t.1),
            keys: table(b"stss", 0).map(|t| t.1),
            runs: table(b"stsc", 0)?.1,
            chunks,
            wide,
            size: be(child(stbl, b"stsz")?, 4, 4)?,
            sizes,
            count: Some(count).filter(|&n| n > 0)?,
        })
    }

    /// The key frames: when each is shown, in the track's own units, and its sample.
    fn keys(&self) -> Vec<(i64, u64)> {
        let mut durations = Runs::new(self.durations);
        let mut delays = Runs::new(self.delays);
        let mut time = |i| {
            let start = i64::try_from(durations.at(i).1).unwrap_or(i64::MAX);
            start.saturating_add(i64::from(delays.at(i).0 as i32))
        };
        match self.keys {
            Some(keys) => {
                let keys = keys
                    .chunks_exact(4)
                    .filter_map(|k| be(k, 0, 4)?.checked_sub(1));
                keys.take(MAX_KEYS).map(|i| (time(i), i)).collect()
            }
            None => (0..self.count.min(MAX_KEYS as u64))
                .map(|i| (time(i), i))
                .collect(),
        }
    }

    fn size(&self, i: u64) -> Option<u64> {
        if self.size > 0 {
            return Some(self.size);
        }
        be(self.sizes, usize::try_from(i).ok()?.checked_mul(4)?, 4)
    }

    fn bytes(&self, data: &'a [u8], i: u64) -> Option<&'a [u8]> {
        let mut first = 0u64; // the run's first sample
        let mut rows = self.runs.chunks_exact(12).peekable();
        while let Some(run) = rows.next() {
            let (chunk, each) = (be(run, 0, 4)?.checked_sub(1)?, be(run, 4, 4)?);
            let next = match rows.peek() {
                Some(r) => be(r, 0, 4)?.checked_sub(1)?,
                None => u64::from(u32::MAX),
            };
            let here = next.checked_sub(chunk)?.checked_mul(each)?;
            if i - first >= here {
                first = first.checked_add(here)?;
                continue;
            }
            let chunk = usize::try_from(chunk + (i - first) / each).ok()?;
            let mut at = be(self.chunks, chunk.checked_mul(self.wide)?, self.wide)?;
            for before in i - (i - first) % each..i {
                at = at.checked_add(self.size(before)?)?;
            }
            let at = usize::try_from(at).ok()?;
            return data.get(at..at.checked_add(usize::try_from(self.size(i)?).ok()?)?);
        }
        None
    }
}

/// A table of runs, (count, value), read for samples in ascending order.
struct Runs<'a> {
    rows: std::slice::ChunksExact<'a, u8>,
    /// The run at hand: its first sample, its length, its value; and the sum of all values before.
    first: u64,
    count: u64,
    value: u32,
    sum: u64,
}

impl<'a> Runs<'a> {
    fn new(table: &'a [u8]) -> Runs<'a> {
        Runs {
            rows: table.chunks_exact(8),
            first: 0,
            count: 0,
            value: 0,
            sum: 0,
        }
    }

    /// Sample `i`'s value, and the sum of the values before it.
    fn at(&mut self, i: u64) -> (u32, u64) {
        while i >= self.first + self.count {
            let Some(row) = self.rows.next() else {
                return (0, self.sum);
            };
            let word =
                |at: usize| u32::from_be_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
            self.sum = self.sum.saturating_add(self.count * u64::from(self.value));
            self.first += self.count;
            (self.count, self.value) = (u64::from(word(0)), word(4));
        }
        let before = i.saturating_sub(self.first) * u64::from(self.value);
        (self.value, self.sum.saturating_add(before))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H264: &[u8] = include_bytes!("../../testdata/system/h264.mp4");
    const HEVC: &[u8] = include_bytes!("../../testdata/system/hevc.mov");
    const TIMES: [f64; 5] = [0.0, 1.0, 3.99, 7.2, 60.0];

    #[test]
    fn the_key_frame_before_each_time_is_found() {
        // Key frames every second; the sizes are what ffprobe -show_packets says
        for (data, codec, config, sizes) in [
            (
                H264,
                b"avc1",
                b"avcC",
                [(0.0, 749), (1.0, 63), (3.0, 64), (7.0, 54)],
            ),
            (
                HEVC,
                b"hvc1",
                b"hvcC",
                [(0.0, 34), (1.0, 37), (3.0, 37), (7.0, 31)],
            ),
        ] {
            let (track, found) = find(data, &TIMES).unwrap();
            assert_eq!(track.codec, u32::from_be_bytes(*codec));
            assert_eq!((track.width, track.height), (128, 96));
            assert_eq!(track.config.unwrap().0, *config);
            let got: Vec<(f64, usize)> = found.iter().map(|(t, b)| (*t, b.len())).collect();
            assert_eq!(got, sizes);
            for (_, sample) in found {
                // length-prefixed units that fill the sample
                let mut at = 0;
                while at < sample.len() {
                    at += 4 + be(&sample, at, 4).unwrap() as usize;
                }
                assert_eq!(at, sample.len());
            }
        }
    }

    #[test]
    fn of_hevc_only_the_base_layer_is_kept() {
        let raw = |kind: &[u8]| {
            let i = HEVC.windows(4).position(|w| w == kind).unwrap();
            let n = be(HEVC, i - 4, 4).unwrap() as usize;
            &HEVC[i + 4..i - 4 + n]
        };
        let (base, prefix) = hevc_config(raw(b"hvcC")).unwrap();
        assert_eq!(prefix, 4);
        assert_eq!(hevc_config(&base).unwrap(), (base.clone(), 4));
        // a second layer's parameter set (type 34, layer 1) beside the first's, and a message
        let mut layered = base.clone();
        layered[22] += 2;
        layered.extend([0xA2, 0, 1, 0, 3, 34 << 1, 1 << 3 | 1, 9]);
        layered.extend([0xA7, 0, 1, 0, 3, 39 << 1, 1, 9]);
        assert_eq!(hevc_config(&layered).unwrap().0, base);
        for n in 0..layered.len() {
            let _ = hevc_config(&layered[..n]);
        }

        let (_, found) = find(HEVC, &[1.0]).unwrap();
        let sample = found[0].1.to_vec();
        let second = [0, 0, 0, 3, 19 << 1, 1 << 3 | 1, 9];
        let both = [&sample[..], &second].concat();
        assert_eq!(hevc_sample(&both, 4), Some(sample));
        assert_eq!(hevc_sample(&both[..both.len() - 1], 4), None);
    }

    #[test]
    fn a_picture_alone_makes_a_file() {
        for data in [H264, HEVC] {
            let (track, found) = find(data, &TIMES).unwrap();
            for (_, frame) in &found {
                let file = alone(&track, frame);
                let (meta, sound) = crate::video::probe(&file).unwrap();
                let facts = (meta.width, meta.height, meta.duration_s, sound);
                assert_eq!(facts, (128, 96, 1.0, false));
                let again = find(&file, &[0.5]).unwrap();
                assert_eq!(again, (track.clone(), vec![(0.0, frame.clone())]));
            }
        }
    }

    #[test]
    fn damaged_tables_do_not_break_it() {
        for data in [H264, HEVC] {
            for i in 0..data.len() {
                let _ = find(&data[..i], &TIMES);
                for v in [0, 1, 0x7F, 0xFF] {
                    let mut d = data.to_vec();
                    d[i] = v;
                    let _ = find(&d, &TIMES);
                }
            }
        }
    }
}
