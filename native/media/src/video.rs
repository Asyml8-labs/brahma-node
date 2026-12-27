// SPDX-License-Identifier: AGPL-3.0-only
//! A video's size, length and codec from its container (MP4 and MOV, WebM and Matroska, AVI),
//! and its sound track. Its pictures come from the operating system's decoder (system.rs).

use serde::{Deserialize, Serialize};

use crate::audio::{self, AudioMeta};
use crate::limits::{MAX_IMAGE_PIXELS, VIDEO_STILLS};
use crate::{image, system, Error, Result, Rgb};

/// The error for a container with sound only: a voice recording saved as MP4 or WebM.
pub const NO_PICTURES: &str = "no video track";
/// Boxes or elements looked at in one container level.
const MAX_ITEMS: usize = 10_000;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    /// 0 when the file does not say.
    pub duration_s: f64,
    pub codec: String,
    pub fps: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Sound {
    /// The video has no sound track.
    Silent,
    /// Mono samples at audio::SAMPLE_RATE.
    Track(Vec<f32>, AudioMeta),
    /// There is one, but it could not be decoded, and why.
    Unreadable(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    pub meta: VideoMeta,
    /// Pictures spread over its length, each with its time in seconds. Empty when nothing
    /// decoded any.
    pub stills: Vec<(f64, Rgb)>,
    pub sound: Sound,
}

/// The video's facts, stills no larger than `side`, and the first `max_s` seconds of its sound.
pub fn read(data: &[u8], max_s: f64, side: usize) -> Result<Video> {
    let (meta, has_sound) = probe(data)?;
    let size = u64::from(meta.width) * u64::from(meta.height);
    let mut stills: Vec<(f64, Rgb)> = Vec::new();
    if (1..=MAX_IMAGE_PIXELS as u64).contains(&size) {
        let turn = turn(data);
        system::stills(
            data,
            &meta,
            &still_times(meta.duration_s),
            &mut |at, img| {
                let at = (at * 100.0).round() / 100.0;
                // a short clip gives the same picture again
                if stills.last().map_or(true, |(last, _)| *last != at) {
                    stills.push((at, image::thumbnail(image::turn(img, turn), side)));
                }
            },
        );
    }
    let sound = if has_sound {
        match audio::read(data, max_s) {
            Ok((samples, meta)) => Sound::Track(samples, meta),
            Err(e) => Sound::Unreadable(e.to_string()),
        }
    } else {
        Sound::Silent
    };
    Ok(Video {
        meta,
        stills,
        sound,
    })
}

/// The middle of each of VIDEO_STILLS equal parts, or the start when the length is not known.
fn still_times(length: f64) -> Vec<f64> {
    if length <= 0.0 {
        return vec![0.0];
    }
    let part = length / VIDEO_STILLS as f64;
    (0..VIDEO_STILLS).map(|i| part * (i as f64 + 0.5)).collect()
}

/// The first video track's facts, and whether there is a sound track.
pub fn probe(data: &[u8]) -> Result<(VideoMeta, bool)> {
    let found = if data.starts_with(b"\x1a\x45\xdf\xa3") {
        matroska(data)
    } else if data.starts_with(b"RIFF") {
        avi(data)
    } else {
        mp4(data)
    };
    let (video, sound) =
        found.ok_or_else(|| Error::Unreadable("its container is damaged".into()))?;
    let mut meta = video.ok_or_else(|| Error::Unreadable(NO_PICTURES.into()))?;
    let round = |x: f64| (x * 100.0).round() / 100.0;
    meta.duration_s = if meta.duration_s.is_finite() {
        round(meta.duration_s)
    } else {
        0.0
    };
    meta.fps = meta.fps.filter(|f| f.is_finite() && *f > 0.0).map(round);
    Ok((meta, sound))
}

type Found = Option<(Option<VideoMeta>, bool)>;

pub(crate) fn be(b: &[u8], at: usize, n: usize) -> Option<u64> {
    let s = b.get(at..at.checked_add(n)?)?;
    Some(s.iter().fold(0, |v, &x| v << 8 | u64::from(x)))
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The codec's usual name for a four-character code.
fn codec(code: &[u8]) -> String {
    let code = code.to_ascii_lowercase();
    match code.as_slice() {
        b"avc1" | b"avc3" | b"h264" | b"x264" => "h264".into(),
        b"hvc1" | b"hev1" | b"hevc" | b"h265" => "hevc".into(),
        b"mp4v" | b"xvid" | b"divx" | b"dx50" | b"fmp4" => "mpeg4".into(),
        b"av01" => "av1".into(),
        b"vp08" | b"vp80" => "vp8".into(),
        b"vp09" | b"vp90" => "vp9".into(),
        b"mjpg" | b"jpeg" | b"mjpa" | b"mjpb" => "mjpeg".into(),
        b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" => "prores".into(),
        c if c.iter().all(u8::is_ascii_alphanumeric) => String::from_utf8_lossy(c).into_owned(),
        _ => "unknown codec".into(),
    }
}

// -- MP4 and MOV ------------------------------------------------------------------------------

/// The boxes of one level: (type, contents). A box cut off by the end of the file ends the list.
pub(crate) fn boxes(mut data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let kind = data.get(4..8)?;
        let (head, size) = match be(data, 0, 4)? {
            0 => (8, data.len() as u64),
            1 => (16, be(data, 8, 8)?),
            n => (8, n),
        };
        let size = usize::try_from(size).ok()?;
        let body = data.get(head..size)?;
        data = &data[size..];
        Some((kind, body))
    })
    .take(MAX_ITEMS)
}

pub(crate) fn child<'a>(data: &'a [u8], kind: &[u8]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _)| *k == kind).map(|(_, b)| b)
}

/// The length in seconds of an mvhd or mdhd box.
pub(crate) fn seconds(b: &[u8]) -> Option<f64> {
    let (scale, length, unknown) = if b.first()? == &1 {
        (be(b, 20, 4)?, be(b, 24, 8)?, u64::MAX)
    } else {
        (be(b, 12, 4)?, be(b, 16, 4)?, u64::from(u32::MAX))
    };
    (scale > 0 && length != unknown).then(|| length as f64 / scale as f64)
}

/// The first video track of an MP4 or MOV file.
pub(crate) fn mp4_video(data: &[u8]) -> Option<&[u8]> {
    let traks = boxes(child(data, b"moov")?).filter(|(k, _)| *k == b"trak");
    traks.map(|(_, b)| b).find(|trak| {
        let hdlr = child(trak, b"mdia").and_then(|m| child(m, b"hdlr"));
        hdlr.and_then(|h| h.get(8..12)) == Some(b"vide")
    })
}

/// How a video's pictures are to be turned, as an EXIF orientation: a phone held upright stores
/// them on their side and says so in the track's matrix. Other containers do not say.
fn turn(data: &[u8]) -> u8 {
    let matrix = || {
        let tkhd = child(mp4_video(data)?, b"tkhd")?;
        let at = if tkhd.first()? == &1 { 52 } else { 40 };
        let sign = |i: usize| be(tkhd, at + i, 4).map(|v| (v as u32 as i32).signum());
        Some([sign(0)?, sign(4)?, sign(12)?, sign(16)?])
    };
    match matrix() {
        Some([0, 1, -1, 0]) => 6,
        Some([-1, 0, 0, -1]) => 3,
        Some([0, -1, 1, 0]) => 8,
        _ => 1,
    }
}

fn mp4(data: &[u8]) -> Found {
    let moov = child(data, b"moov")?;
    let whole = child(moov, b"mvhd").and_then(seconds).unwrap_or(0.0);
    let mut video = None;
    let mut sound = false;
    for (_, trak) in boxes(moov).filter(|(k, _)| *k == b"trak") {
        let Some(mdia) = child(trak, b"mdia") else {
            continue;
        };
        match child(mdia, b"hdlr").and_then(|h| h.get(8..12)) {
            Some(b"soun") => sound = true,
            Some(b"vide") if video.is_none() => video = mp4_track(mdia, whole),
            _ => {}
        }
    }
    Some((video, sound))
}

fn mp4_track(mdia: &[u8], whole: f64) -> Option<VideoMeta> {
    let stbl = child(child(mdia, b"minf")?, b"stbl")?;
    let entry = child(stbl, b"stsd")?.get(8..)?;
    let own = child(mdia, b"mdhd").and_then(seconds).filter(|&s| s > 0.0);
    let frames = child(stbl, b"stsz").and_then(|b| be(b, 8, 4));
    Some(VideoMeta {
        width: be(entry, 32, 2)? as u32,
        height: be(entry, 34, 2)? as u32,
        duration_s: own.unwrap_or(whole),
        codec: codec(entry.get(4..8)?),
        fps: own.zip(frames).map(|(s, n)| n as f64 / s),
    })
}

// -- WebM and Matroska ------------------------------------------------------------------------

/// An EBML number: its value and length. `keep`: with its length mark, as ids are written.
/// None for a size of all ones, which means "unknown".
fn vint(data: &[u8], keep: bool) -> Option<(u64, usize)> {
    let first = *data.first()?;
    let len = first.leading_zeros() as usize + 1;
    let v = be(data, 0, len.min(8)).filter(|_| len <= 8)?;
    if keep {
        return Some((v, len));
    }
    let all = (1u64 << (7 * len)) - 1;
    (v & all != all).then_some((v & all, len))
}

/// The elements of one level: (id, contents). One of unknown size runs to the end of the data.
fn elements(mut data: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    std::iter::from_fn(move || {
        let (id, n) = vint(data, true)?;
        data = &data[n..];
        let first = *data.first()?;
        let (size, n) = match vint(data, false) {
            Some((size, n)) => (usize::try_from(size).unwrap_or(usize::MAX), n),
            None => (usize::MAX, first.leading_zeros() as usize + 1),
        };
        let rest = data.get(n..)?;
        let (body, after) = rest.split_at(size.min(rest.len()));
        data = after;
        Some((id, body))
    })
    .take(MAX_ITEMS)
}

fn element(data: &[u8], id: u64) -> Option<&[u8]> {
    elements(data).find(|(i, _)| *i == id).map(|(_, b)| b)
}

fn uint(data: &[u8], id: u64) -> Option<u64> {
    element(data, id).and_then(|b| be(b, 0, b.len().min(8)))
}

fn matroska(data: &[u8]) -> Found {
    let segment = element(data, 0x1853_8067)?;
    let mut length = 0.0;
    let mut tracks = None;
    for (id, body) in elements(segment) {
        match id {
            0x1549_A966 => {
                let scale = uint(body, 0x2A_D7B1).unwrap_or(1_000_000) as f64;
                let ticks = match element(body, 0x4489) {
                    Some(b) if b.len() == 4 => f64::from(f32::from_bits(be(b, 0, 4)? as u32)),
                    Some(b) if b.len() == 8 => f64::from_bits(be(b, 0, 8)?),
                    _ => 0.0,
                };
                length = ticks * scale / 1e9;
            }
            0x1654_AE6B => tracks = Some(body),
            _ => {}
        }
    }
    let mut video = None;
    let mut sound = false;
    for (_, track) in elements(tracks?).filter(|(id, _)| *id == 0xAE) {
        match uint(track, 0x83) {
            Some(1) if video.is_none() => video = matroska_track(track, length),
            Some(2) => sound = true,
            _ => {}
        }
    }
    Some((video, sound))
}

fn matroska_track(track: &[u8], length: f64) -> Option<VideoMeta> {
    let size = element(track, 0xE0)?;
    let name = String::from_utf8_lossy(element(track, 0x86)?).into_owned();
    let codec = match name.as_str() {
        "V_MPEG4/ISO/AVC" => "h264".into(),
        "V_MPEGH/ISO/HEVC" => "hevc".into(),
        "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" => "mpeg4".into(),
        "V_MS/VFW/FOURCC" => element(track, 0x63A2)
            .and_then(|b| b.get(16..20))
            .map_or("unknown codec".into(), codec),
        n => n
            .strip_prefix("V_")
            .filter(|n| n.len() <= 12 && n.bytes().all(|b| b.is_ascii_alphanumeric()))
            .map_or("unknown codec".into(), str::to_lowercase),
    };
    Some(VideoMeta {
        width: uint(size, 0xB0)? as u32,
        height: uint(size, 0xBA)? as u32,
        duration_s: length,
        codec,
        fps: uint(track, 0x23_E383).map(|ns| 1e9 / ns as f64),
    })
}

// -- AVI --------------------------------------------------------------------------------------

/// The chunks of one level: (id, contents), each padded to an even length.
fn chunks(mut data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let id = data.get(..4)?;
        let size = le32(data, 4)? as usize;
        let rest = &data[8..];
        let body = &rest[..size.min(rest.len())];
        data = rest.get(size.saturating_add(size & 1)..).unwrap_or(b"");
        Some((id, body))
    })
    .take(MAX_ITEMS)
}

/// The contents of the LIST chunks of type `kind`.
fn list<'a>(data: &'a [u8], kind: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
    chunks(data)
        .filter(|(id, _)| *id == b"LIST")
        .filter_map(move |(_, b)| b.strip_prefix(kind))
}

fn avi(data: &[u8]) -> Found {
    let head = list(data.get(12..)?, b"hdrl").next()?;
    let main = chunks(head).find(|(id, _)| *id == b"avih")?.1;
    let frame_s = f64::from(le32(main, 0)?) / 1e6;
    let mut video = None;
    let mut sound = false;
    for stream in list(head, b"strl") {
        let Some((_, h)) = chunks(stream).find(|(id, _)| *id == b"strh") else {
            continue;
        };
        if h.starts_with(b"auds") {
            sound = true;
        } else if h.starts_with(b"vids") && video.is_none() {
            video = Some(VideoMeta {
                width: le32(main, 32)?,
                height: le32(main, 36)?,
                duration_s: f64::from(le32(main, 16)?) * frame_s,
                codec: codec(h.get(4..8)?),
                fps: (frame_s > 0.0).then(|| 1.0 / frame_s),
            });
        }
    }
    Some((video, sound))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two seconds of a plain grey 96x64 picture at 5 frames a second, written with PyAV: H.264
    // and AAC, VP9 and Opus, MPEG-4 without sound; and AAC alone. The values are PyAV's too.
    const MP4: &[u8] = include_bytes!("../testdata/video/clip.mp4");
    const WEBM: &[u8] = include_bytes!("../testdata/video/clip.webm");
    const AVI: &[u8] = include_bytes!("../testdata/video/clip.avi");
    const VOICE: &[u8] = include_bytes!("../testdata/video/voice.mp4");

    #[test]
    fn the_containers_say_what_the_video_is() {
        for (data, codec, length, sound) in [
            (MP4, "h264", 2.0, true),
            (WEBM, "vp9", 2.01, true),
            (AVI, "mpeg4", 2.0, false),
        ] {
            let want = VideoMeta {
                width: 96,
                height: 64,
                duration_s: length,
                codec: codec.into(),
                fps: Some(5.0),
            };
            assert_eq!(probe(data), Ok((want, sound)));
        }
        assert_eq!(probe(VOICE), Err(Error::Unreadable(NO_PICTURES.into())));
        assert_eq!(read(AVI, 1.0, 64).unwrap().sound, Sound::Silent);
    }

    #[test]
    fn damaged_containers_do_not_break_the_reader() {
        for data in [MP4, WEBM, AVI, VOICE] {
            for n in 0..data.len() {
                let _ = probe(&data[..n]);
            }
            for i in 0..data.len() {
                for v in [0, 1, 0x7F, 0xFF] {
                    let mut d = data.to_vec();
                    d[i] = v;
                    let _ = probe(&d);
                }
            }
        }
    }
}
