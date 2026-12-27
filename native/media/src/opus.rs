// SPDX-License-Identifier: AGPL-3.0-only
//! Opus sound (voice messages of most phone apps, WebM videos), which symphonia finds in its
//! container but does not decode.

use opuscule::{Decoder, MsDecoder, SampleRate};

use crate::{Error, Result};

/// The rate it is decoded at.
pub const RATE: u32 = 48_000;
/// Samples of the longest packet, 120 ms, for one channel.
const MAX_PACKET: usize = 5760;
/// More channels than this is a header nobody writes.
const MAX_CHANNELS: usize = 8;

pub struct Opus {
    layout: MsDecoder,
    streams: Vec<Decoder>,
    pub channels: usize,
    gain: f32,
    /// Samples a channel still to drop: the encoder's run-in.
    skip: usize,
    pcm: Vec<f32>,
}

impl Opus {
    /// `head` is the stream's OpusHead packet (RFC 7845, section 5.1).
    pub fn new(head: &[u8]) -> Result<Opus> {
        let bad = || Error::Unreadable("Invalid data found when processing input".into());
        if head.len() < 19 || !head.starts_with(b"OpusHead") {
            return Err(bad());
        }
        let channels = usize::from(head[9]);
        let (streams, coupled, mapping) = match (head[18], channels) {
            (0, 1) => (1, 0, &[0][..]),
            (0, 2) => (1, 1, &[0, 1][..]),
            (1.., 1..=MAX_CHANNELS) => {
                let mapping = head.get(21..21 + channels).ok_or_else(bad)?;
                (usize::from(head[19]), usize::from(head[20]), mapping)
            }
            _ => return Err(bad()),
        };
        // A stream no channel plays would only cost time
        if streams > channels {
            return Err(bad());
        }
        let layout = MsDecoder::new(channels, streams, coupled, mapping).map_err(|_| bad())?;
        let streams = (0..layout.nb_streams())
            .map(|s| Decoder::new(SampleRate::Hz48000, layout.stream_channels(s)))
            .collect();
        // An MP4 file's own form of the header is version 0 and big-endian
        let number = |at: usize| match head[8] {
            0 => u16::from_be_bytes([head[at], head[at + 1]]),
            _ => u16::from_le_bytes([head[at], head[at + 1]]),
        };
        let gain = f32::from(number(16) as i16) / 256.0;
        Ok(Opus {
            layout,
            streams,
            channels,
            gain: 10f32.powf(gain / 20.0),
            skip: usize::from(number(10)),
            pcm: vec![0.0; MAX_PACKET * channels],
        })
    }

    /// A packet's samples, the channels interleaved. None when it is damaged.
    pub fn decode(&mut self, packet: &[u8]) -> Option<&[f32]> {
        if packet.is_empty() {
            return None;
        }
        let n = self
            .layout
            .decode(&mut self.streams, Some(packet), &mut self.pcm, false)
            .ok()?;
        let dropped = self.skip.min(n);
        self.skip -= dropped;
        let out = self
            .pcm
            .get_mut(dropped * self.channels..n * self.channels)?;
        if self.gain != 1.0 {
            out.iter_mut().for_each(|v| *v *= self.gain);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_says_what_to_drop_in_either_byte_order() {
        let mut head = b"OpusHead\x01\x02\x38\x01\x80\xbb\0\0\0\0\0".to_vec();
        let opus = Opus::new(&head).unwrap();
        assert_eq!((opus.channels, opus.skip, opus.gain), (2, 312, 1.0));
        head[8] = 0;
        head[10..12].copy_from_slice(&[0x01, 0x38]);
        assert_eq!(Opus::new(&head).unwrap().skip, 312);
        for (at, bad) in [(9, 0), (9, 3), (18, 1), (0, 0)] {
            let mut head = head.clone();
            head[at] = bad;
            assert!(Opus::new(&head).is_err());
        }
    }
}
