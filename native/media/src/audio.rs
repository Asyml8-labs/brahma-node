// SPDX-License-Identifier: AGPL-3.0-only
//! Recordings, and the sound track of a video, to mono samples at Whisper's rate.
//!
//! PCM and float WAV is read here; every other format is demuxed by symphonia, which also decodes
//! all of them but Opus (`opus`). Both
//! feed `Resampler` a block at a time, so memory follows the seconds kept at 16 kHz, not the rate
//! or the channel count a file claims.

use std::io::Cursor;

use serde::{Deserialize, Serialize};
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::errors::Error as Symphonia;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::packet::Packet;
use symphonia::core::units::{Duration, TimeBase};

use crate::opus::{self, Opus};
use crate::{Error, Result};

/// Whisper's sample rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// What the chat shows for a file whose sound does not decode.
const INVALID: &str = "Invalid data found when processing input";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioMeta {
    pub duration_s: f64,
    pub sample_rate: u32,
    pub channels: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits: Option<u32>,
    /// Some packets did not decode and were skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub damaged: bool,
}

/// The first `max_s` seconds as mono samples at SAMPLE_RATE.
pub fn read(data: &[u8], max_s: f64) -> Result<(Vec<f32>, AudioMeta)> {
    match Wav::parse(data)? {
        Some(wav) => wav.read(max_s),
        None => read_compressed(data, max_s),
    }
}

fn unreadable(m: impl Into<String>) -> Error {
    Error::Unreadable(m.into())
}

/// Seconds to two decimals.
fn round2(s: f64) -> f64 {
    (s * 100.0).round_ties_even() / 100.0
}

// -- resampling ----------------------------------------------------------------------------------

/// Taps of the low-pass filter.
const TAPS: usize = 65;

/// The low-pass filter used before the rate is lowered: a windowed sinc with its cutoff at 0.9 of
/// the new Nyquist frequency.
fn low_pass(rate: u32) -> [f32; TAPS] {
    use std::f64::consts::PI;
    let fc = 0.5 * f64::from(SAMPLE_RATE) / f64::from(rate) * 0.9;
    let k: [f64; TAPS] = std::array::from_fn(|i| {
        let t = 2.0 * fc * (i as f64 - (TAPS / 2) as f64);
        let sinc = if t == 0.0 {
            1.0
        } else {
            (PI * t).sin() / (PI * t)
        };
        sinc * (0.54 - 0.46 * (2.0 * PI * i as f64 / (TAPS - 1) as f64).cos())
    });
    let sum: f64 = k.iter().sum();
    k.map(|v| (v / sum) as f32)
}

/// `k` over `x`, summed in eight lanes.
fn dot(x: &[f32], k: &[f32; TAPS]) -> f32 {
    let mut lanes = [0f32; 8];
    let (xs, ks) = (x[..TAPS].chunks_exact(8), k.chunks_exact(8));
    let tail = xs.remainder()[0] * ks.remainder()[0];
    for (a, b) in xs.zip(ks) {
        for ((l, a), b) in lanes.iter_mut().zip(a).zip(b) {
            *l += a * b;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// Mono samples at any rate in, SAMPLE_RATE out: the low-pass filter when the rate is lowered,
/// then linear interpolation.
struct Resampler {
    kernel: Option<[f32; TAPS]>,
    /// Input samples from one output sample to the next.
    step: f64,
    /// Input not used up yet; `start` is the index of its first sample. With a filter, the input
    /// has half its length of silence before and after it.
    buf: Vec<f32>,
    start: usize,
    /// Input samples taken.
    taken: usize,
    made: usize,
    /// The last filtered input sample and its index.
    last: (usize, f32),
}

impl Resampler {
    fn new(rate: u32, step: f64) -> Resampler {
        let kernel = (rate > SAMPLE_RATE).then(|| low_pass(rate));
        Resampler {
            buf: vec![0.0; if kernel.is_some() { TAPS / 2 } else { 0 }],
            kernel,
            step,
            start: 0,
            taken: 0,
            made: 0,
            last: (usize::MAX, 0.0),
        }
    }

    /// Input sample `i`, filtered. The caller has checked that its samples are in `buf`.
    fn at(&mut self, i: usize) -> f32 {
        if self.last.0 != i {
            let x = &self.buf[i - self.start..];
            self.last = (i, self.kernel.as_ref().map_or_else(|| x[0], |k| dot(x, k)));
        }
        self.last.1
    }

    /// Output sample `made`, from input samples `i` and `next`.
    fn make(&mut self, i: usize, next: usize, frac: f64, out: &mut Vec<f32>) {
        let a = f64::from(self.at(i));
        let b = f64::from(self.at(next));
        out.push(((b - a) * frac + a) as f32);
        self.made += 1;
    }

    /// Takes a block and appends the samples it completes, while `out` is shorter than `cap`.
    fn push(&mut self, block: &[f32], out: &mut Vec<f32>, cap: usize) {
        self.buf.extend_from_slice(block);
        self.taken += block.len();
        let reach = if self.kernel.is_some() { TAPS } else { 1 };
        let end = self.start + self.buf.len();
        while out.len() < cap {
            let pos = self.made as f64 * self.step;
            let i = pos as usize;
            if i + 1 + reach > end {
                break;
            }
            self.make(i, i + 1, pos - i as f64, out);
        }
        let used = ((self.made as f64 * self.step) as usize - self.start).min(self.buf.len());
        self.buf.drain(..used);
        self.start += used;
    }

    /// The samples left once the input has ended, up to `total` made in all.
    fn finish(mut self, total: usize, out: &mut Vec<f32>, cap: usize) {
        if self.taken == 0 {
            return;
        }
        if self.kernel.is_some() {
            self.buf.resize(self.buf.len() + TAPS / 2, 0.0);
        }
        let end = self.taken - 1;
        while self.made < total && out.len() < cap {
            let pos = self.made as f64 * self.step;
            let i = (pos as usize).min(end);
            self.make(i, (i + 1).min(end), pos - i as f64, out);
        }
    }
}

/// Samples that `n` at `rate` become at SAMPLE_RATE.
fn resampled_len(n: usize, rate: u32) -> usize {
    (n as f64 * f64::from(SAMPLE_RATE) / f64::from(rate)).round_ties_even() as usize
}

/// The mean of each frame's channels. A value that is not a number, which a damaged float file can
/// hold, counts as silence.
fn mix(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    mono.clear();
    mono.extend(interleaved.chunks_exact(channels).map(|f| {
        let m = f.iter().sum::<f32>() / channels as f32;
        if m.is_finite() {
            m
        } else {
            0.0
        }
    }));
}

// -- WAV -----------------------------------------------------------------------------------------

/// Frames of a WAV file converted at a time.
const WAV_BLOCK: usize = 4096;

/// A WAV file whose samples are stored uncompressed.
struct Wav<'a> {
    float: bool,
    /// Bytes of one sample.
    width: usize,
    channels: usize,
    rate: u32,
    /// Frames by the data chunk's own size, which a file cut short does not reach.
    frames: usize,
    data: &'a [u8],
}

impl<'a> Wav<'a> {
    /// None for a file that is not WAV, or holds a compressed format.
    fn parse(file: &'a [u8]) -> Result<Option<Wav<'a>>> {
        if file.get(..4) != Some(b"RIFF") || file.get(8..12) != Some(b"WAVE") {
            return Ok(None);
        }
        let mut rest = &file[12..];
        let mut fmt: Option<&[u8]> = None;
        while let Some((head, body)) = rest.split_first_chunk::<8>() {
            let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
            let chunk = &body[..size.min(body.len())];
            match &head[..4] {
                b"fmt " => fmt = Some(chunk),
                b"data" => {
                    let fmt = fmt.ok_or_else(|| unreadable("data chunk before fmt chunk"))?;
                    return Wav::with_format(fmt, chunk, size);
                }
                _ => {}
            }
            rest = body.get(size + size % 2..).unwrap_or(&[]);
        }
        Err(unreadable("fmt chunk and/or data chunk missing"))
    }

    fn with_format(fmt: &[u8], data: &'a [u8], size: usize) -> Result<Option<Wav<'a>>> {
        let u16_at = |i: usize| fmt.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
        let (Some(mut tag), Some(channels), Some(bits)) = (u16_at(0), u16_at(2), u16_at(14)) else {
            return Err(unreadable("bad WAV header"));
        };
        if tag == 0xFFFE {
            tag = u16_at(24).unwrap_or(0);
        }
        if tag != 1 && tag != 3 {
            return Ok(None);
        }
        let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
        let (channels, width) = (usize::from(channels), usize::from(bits.div_ceil(8)));
        if rate == 0 || channels == 0 || width == 0 {
            return Err(unreadable("bad WAV header"));
        }
        let float = tag == 3;
        if !(if float { &[4, 8][..] } else { &[1, 2, 3, 4] }).contains(&width) {
            return Err(unreadable(format!(
                "{}-bit WAV is not supported",
                8 * width
            )));
        }
        Ok(Some(Wav {
            float,
            width,
            channels,
            rate,
            frames: size / (channels * width),
            data,
        }))
    }

    fn sample(&self, b: &[u8]) -> f32 {
        match (self.float, b) {
            (false, &[a]) => (f32::from(a) - 128.0) / 128.0,
            (false, &[a, b]) => f32::from(i16::from_le_bytes([a, b])) / 32768.0,
            (false, &[a, b, c]) => (i32::from_le_bytes([0, a, b, c]) >> 8) as f32 / 8_388_608.0,
            (false, &[a, b, c, d]) => i32::from_le_bytes([a, b, c, d]) as f32 / 2_147_483_648.0,
            (true, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
            (true, &[a, b, c, d, e, f, g, h]) => {
                f64::from_le_bytes([a, b, c, d, e, f, g, h]) as f32
            }
            _ => 0.0,
        }
    }

    fn read(&self, max_s: f64) -> Result<(Vec<f32>, AudioMeta)> {
        let frame = self.channels * self.width;
        let n = (self.data.len() / frame).min((max_s * f64::from(self.rate)) as usize);
        let total = resampled_len(n, self.rate);
        // The first and last samples stay the first and last.
        let step = n.saturating_sub(1) as f64 / total.saturating_sub(1).max(1) as f64;
        let mut rs = Resampler::new(self.rate, step);
        let mut out = Vec::with_capacity(total);
        let (mut samples, mut mono) = (Vec::new(), Vec::new());
        for block in self.data[..n * frame].chunks(WAV_BLOCK * frame) {
            samples.clear();
            samples.extend(block.chunks_exact(self.width).map(|b| self.sample(b)));
            mix(&samples, self.channels, &mut mono);
            rs.push(&mono, &mut out, total);
        }
        rs.finish(total, &mut out, total);
        let meta = AudioMeta {
            duration_s: round2(self.frames as f64 / f64::from(self.rate)),
            sample_rate: self.rate,
            channels: self.channels,
            bits: Some(8 * self.width as u32),
            damaged: false,
        };
        Ok((out, meta))
    }
}

// -- everything else -----------------------------------------------------------------------------

enum Decoder {
    Opus(Box<Opus>),
    Other(Box<dyn AudioDecoder>),
}

impl Decoder {
    /// Puts a packet's samples, the channels interleaved, into `out`: its rate and channels, or
    /// None when the packet is damaged.
    fn decode(&mut self, packet: &Packet, out: &mut Vec<f32>) -> Option<(u32, usize)> {
        match self {
            Decoder::Opus(d) => {
                let channels = d.channels;
                out.clear();
                out.extend_from_slice(d.decode(&packet.data)?);
                Some((opus::RATE, channels))
            }
            Decoder::Other(d) => {
                let block = d.decode(packet).ok()?;
                let (rate, channels) = (block.spec().rate(), block.spec().channels().count());
                block.copy_to_vec_interleaved(out);
                (rate > 0 && channels > 0).then_some((rate, channels))
            }
        }
    }
}

/// A sound track being decoded.
struct Playing {
    id: u32,
    decoder: Decoder,
    time_base: Option<TimeBase>,
}

/// The file's first sound track and its decoder.
fn first_track(format: &dyn FormatReader) -> Result<Playing> {
    let track = format
        .first_track(TrackType::Audio)
        .ok_or_else(|| unreadable("no audio track"))?;
    let Some(CodecParameters::Audio(params)) = &track.codec_params else {
        return Err(unreadable("no audio track"));
    };
    let decoder = if params.codec == CODEC_ID_OPUS {
        let head = params.extra_data.as_deref().unwrap_or_default();
        Decoder::Opus(Box::new(Opus::new(head)?))
    } else {
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| match e {
                Symphonia::Unsupported(m) => {
                    unreadable(format!("its sound format is not read: {m}"))
                }
                _ => unreadable(INVALID),
            })?;
        Decoder::Other(decoder)
    };
    Ok(Playing {
        id: track.id,
        decoder,
        time_base: track.time_base,
    })
}

fn seconds(d: Duration, base: Option<TimeBase>) -> f64 {
    base.map_or(0.0, |b| {
        d.get() as f64 * f64::from(b.numer.get()) / f64::from(b.denom.get())
    })
}

fn read_compressed(data: &[u8], max_s: f64) -> Result<(Vec<f32>, AudioMeta)> {
    let source = MediaSourceStream::new(Box::new(Cursor::new(data)), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|_| unreadable(INVALID))?;
    let mut track = first_track(format.as_ref())?;
    let stated = format
        .tracks()
        .iter()
        .find(|t| t.id == track.id)
        .and_then(|t| t.duration)
        .map(|d| seconds(d, track.time_base))
        .or_else(|| {
            let info = format.media_info();
            info.duration.map(|d| seconds(d, info.time_base))
        })
        .unwrap_or(0.0);

    let cap = (max_s * f64::from(SAMPLE_RATE)) as usize;
    let mut out = Vec::new();
    let (mut samples, mut mono) = (Vec::new(), Vec::new());
    let mut rs: Option<(u32, Resampler)> = None;
    let mut first: Option<(u32, usize)> = None;
    let (mut packets_s, mut damaged) = (0.0, false);
    let flush = |rs: Option<(u32, Resampler)>, out: &mut Vec<f32>| {
        if let Some((rate, rs)) = rs {
            let total = resampled_len(rs.taken, rate);
            rs.finish(total, out, cap);
        }
    };
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Symphonia::ResetRequired) => {
                // A second stream follows the first in the same file.
                match first_track(format.as_ref()) {
                    Ok(t) => track = t,
                    Err(_) => break,
                }
                continue;
            }
            Err(_) => {
                damaged = true;
                break;
            }
        };
        if packet.track_id != track.id {
            continue;
        }
        packets_s += seconds(packet.dur, track.time_base);
        if out.len() >= cap {
            if stated > 0.0 {
                break;
            }
            continue; // only the length is still wanted
        }
        let Some((rate, channels)) = track.decoder.decode(&packet, &mut samples) else {
            damaged = true;
            continue;
        };
        mix(&samples, channels, &mut mono);
        first.get_or_insert((rate, channels));
        if rs.as_ref().map(|(r, _)| *r) != Some(rate) {
            let step = f64::from(rate) / f64::from(SAMPLE_RATE);
            flush(rs.replace((rate, Resampler::new(rate, step))), &mut out);
        }
        if let Some((_, rs)) = &mut rs {
            rs.push(&mono, &mut out, cap);
        }
    }
    flush(rs, &mut out);
    let Some((sample_rate, channels)) = first else {
        return Err(unreadable(INVALID));
    };
    let duration = if stated > 0.0 { stated } else { packets_s };
    let meta = AudioMeta {
        duration_s: round2(duration),
        sample_rate,
        channels,
        bits: None,
        damaged,
    };
    Ok((out, meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// testdata/audio holds the same synthetic voice in each format; make.py there made them.
    macro_rules! file {
        ($name:literal) => {
            include_bytes!(concat!("../testdata/audio/", $name)).as_slice()
        };
    }

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let align = channels * bits.div_ceil(8);
        let mut w = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        w.extend(tag.to_le_bytes());
        w.extend(channels.to_le_bytes());
        w.extend(rate.to_le_bytes());
        w.extend((rate * u32::from(align)).to_le_bytes());
        w.extend(align.to_le_bytes());
        w.extend(bits.to_le_bytes());
        w.extend(b"data");
        w.extend((data.len() as u32).to_le_bytes());
        w.extend(data);
        w
    }

    /// The correlation of `x` with `want` at the shift, up to `most`, where they agree best.
    fn agreement(x: &[f32], want: &[f32], most: usize) -> f64 {
        (0..=most)
            .map(|lag| {
                let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
                for (&a, &b) in x[lag..].iter().zip(want) {
                    let (a, b) = (f64::from(a), f64::from(b));
                    xy += a * b;
                    xx += a * a;
                    yy += b * b;
                }
                xy / (xx * yy).sqrt()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_wav_file_gives_pythons_samples() {
        let (x, meta) = read(file!("stereo24.wav"), 600.0).unwrap();
        let want = floats(file!("stereo24.wav.python.f32"));
        assert_eq!(x.len(), want.len());
        for (i, (a, b)) in x.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-6, "sample {i}: {a}, Python {b}");
        }
        let json = serde_json::to_value(&meta).unwrap();
        let want =
            serde_json::json!({"duration_s": 0.2, "sample_rate": 44100, "channels": 2, "bits": 24});
        assert_eq!(json, want);
    }

    #[test]
    fn every_wav_sample_type_reads() {
        let x = [0.5f32, -0.25, 0.125, -1.0];
        let as_int = |bits: u32| x.map(|v| (f64::from(v) * f64::from(1u32 << (bits - 1))) as i64);
        let bytes = |bits: u32| -> Vec<u8> {
            let w = bits as usize / 8;
            as_int(bits)
                .iter()
                .flat_map(|v| v.to_le_bytes()[..w].to_vec())
                .collect()
        };
        let u8s: Vec<u8> = as_int(8).iter().map(|v| (v + 128) as u8).collect();
        let f32s: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f64s: Vec<u8> = x.iter().flat_map(|v| f64::from(*v).to_le_bytes()).collect();
        for (tag, bits, data) in [
            (1, 8, u8s),
            (1, 16, bytes(16)),
            (1, 24, bytes(24)),
            (1, 32, bytes(32)),
            (3, 32, f32s),
            (3, 64, f64s),
        ] {
            let (got, meta) = read(&wav(tag, 1, SAMPLE_RATE, bits, &data), 1.0).unwrap();
            assert_eq!((got.as_slice(), meta.bits), (&x[..], Some(u32::from(bits))));
        }
    }

    #[test]
    fn a_long_recording_stops_at_the_limit_and_keeps_its_length() {
        let data = vec![128u8; 3 * 8000];
        let (x, meta) = read(&wav(1, 1, 8000, 8, &data), 1.0).unwrap();
        assert_eq!((x.len(), meta.duration_s), (16_000, 3.0));
        let (x, meta) = read(file!("voice.mp3"), 0.5).unwrap();
        assert_eq!((x.len(), meta.duration_s), (8_000, 1.5));
    }

    #[test]
    fn compressed_sound_agrees_with_pythons() {
        let want = floats(file!("voice.flac.python.f32"));
        // AAC and Opus keep the encoder's own silence, up to 1024 samples at an end, which the Python
        // drops.
        for (name, data, lead) in [
            ("flac", file!("voice.flac"), 0),
            ("mp3", file!("voice.mp3"), 0),
            ("ogg", file!("voice.ogg"), 0),
            ("opus", file!("voice.opus"), 120),
            ("webm", file!("video.webm"), 0),
            ("m4a", file!("voice.m4a"), 750),
            ("mp4", file!("video.mp4"), 750),
        ] {
            let (x, meta) = read(data, 600.0).unwrap();
            let r = agreement(&x, &want, lead);
            assert!(r > 0.99, "{name}: correlation {r}");
            assert!(
                x.len().abs_diff(want.len()) <= lead * 2 + 100,
                "{name}: {} samples, Python {}",
                x.len(),
                want.len()
            );
            assert!((meta.duration_s - 1.5).abs() < 0.08, "{name}: {meta:?}");
            // Opus is always 48 kHz inside
            let rate = if name == "opus" { 48_000 } else { 22_050 };
            assert_eq!((meta.sample_rate, meta.channels), (rate, 1), "{name}");
            assert!(!meta.damaged, "{name}");
        }
    }

    #[test]
    fn a_damaged_stretch_is_skipped() {
        let mut data = file!("voice.m4a").to_vec();
        let whole = read(&data, 600.0).unwrap().0.len();
        let (from, to) = (data.len() / 3, data.len() / 2);
        data[from..to].fill(0x55);
        let (x, meta) = read(&data, 600.0).unwrap();
        assert!(meta.damaged && x.len() > whole / 3, "{meta:?} {}", x.len());
    }

    #[test]
    fn what_cannot_be_read_says_why() {
        let why = |d: &[u8]| match read(d, 600.0) {
            Err(Error::Unreadable(m)) => m,
            r => panic!("{r:?}"),
        };
        assert_eq!(why(file!("silent.mp4")), "no audio track");
        assert_eq!(why(b"ID3\x04\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"), INVALID);
        assert_eq!(why(b""), INVALID);
        assert_eq!(
            why(&wav(1, 1, 8000, 40, &[0; 10])),
            "40-bit WAV is not supported"
        );
        assert_eq!(why(&wav(1, 0, 8000, 16, &[0; 10])), "bad WAV header");
        assert_eq!(
            why(b"RIFF\0\0\0\0WAVE"),
            "fmt chunk and/or data chunk missing"
        );
    }

    #[test]
    fn damaged_files_never_panic() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for data in [
            file!("stereo24.wav"),
            file!("voice.flac"),
            file!("voice.mp3"),
            file!("voice.ogg"),
            file!("voice.opus"),
            file!("voice.m4a"),
            file!("video.mp4"),
            file!("video.webm"),
        ] {
            for _ in 0..12 {
                let mut d = data.to_vec();
                for _ in 0..8 {
                    let at = random(d.len().min(2000));
                    d[at] = [0, 0xFF, random(256) as u8][random(3)];
                }
                d.truncate(d.len() - random(d.len() / 2));
                if let Ok((x, _)) = read(&d, 2.0) {
                    assert!(x.len() <= 32_000 && x.iter().all(|v| v.is_finite()));
                }
            }
        }
    }
}
