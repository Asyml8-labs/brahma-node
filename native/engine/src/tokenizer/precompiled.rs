// SPDX-License-Identifier: AGPL-3.0-only
//! SentencePiece's precompiled character map (the `Precompiled` normalizer, and a .model file's
//! normalizer_spec): a darts-clone double-array trie from UTF-8 keys to offsets of NUL-terminated
//! replacements. The blob is a little-endian u32 trie size in bytes, the trie's u32 units, then the
//! replacement strings.
//!
//! Applied as `tokenizers` (spm_precompiled) does: each extended grapheme cluster shorter than 6
//! bytes is looked up whole first, otherwise (or when it has no entry) each of its characters. A
//! lookup takes the shortest key that is a prefix of the text looked up.

use super::normalizer::Piece;
use super::unicode::graphemes;
use super::{bad, Result};

pub struct Precompiled {
    units: Vec<u32>,
    normalized: Vec<u8>,
}

impl Precompiled {
    pub fn new(blob: &[u8]) -> Result<Precompiled> {
        if blob.len() < 4 {
            return Err(bad("precompiled charsmap too short"));
        }
        let size = u32::from_le_bytes(blob[..4].try_into().unwrap()) as usize;
        if size % 4 != 0 || 4 + size > blob.len() {
            return Err(bad("precompiled charsmap: bad trie size"));
        }
        let units = blob[4..4 + size]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let normalized = blob[4 + size..].to_vec();
        if std::str::from_utf8(&normalized).is_err() {
            return Err(bad("precompiled charsmap: replacements are not UTF-8"));
        }
        Ok(Precompiled { units, normalized })
    }

    fn unit(&self, i: usize) -> Option<u32> {
        self.units.get(i).copied()
    }

    /// The value of the shortest key that is a prefix of `key`.
    fn first_prefix_value(&self, key: &[u8]) -> Option<usize> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut pos = 0usize;
        let mut unit = self.unit(pos)?;
        pos ^= offset(unit);
        for &c in key {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            unit = self.unit(pos)?;
            if (unit & ((1 << 31) | 0xFF)) != c as u32 {
                return None;
            }
            pos ^= offset(unit);
            if (unit >> 8) & 1 == 1 {
                return Some((self.unit(pos)? & ((1 << 31) - 1)) as usize);
            }
        }
        None
    }

    /// The replacement for `chunk`, if the map has one.
    pub fn transform(&self, chunk: &str) -> Option<&str> {
        let at = self.first_prefix_value(chunk.as_bytes())?;
        let rest = self.normalized.get(at..)?;
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        std::str::from_utf8(&rest[..end]).ok()
    }

    pub fn apply(&self, p: &mut Piece) {
        let mut dest: Vec<(char, isize)> = Vec::with_capacity(p.s.len());
        let mut modified = false;
        // as spm_precompiled's `replace`: new characters replace old ones in order, extra new
        // ones are insertions, and missing ones fold into the last character written
        fn replace(dest: &mut Vec<(char, isize)>, old: &str, new: &str) {
            let diff = new.chars().count() as isize - old.chars().count() as isize;
            dest.extend(new.chars().map(|c| (c, 0)));
            if diff > 0 {
                for e in dest.iter_mut().rev().take(diff as usize) {
                    e.1 = 1;
                }
            } else if diff < 0 {
                if let Some(e) = dest.last_mut() {
                    e.1 += diff;
                }
            }
        }
        for g in graphemes(&p.s) {
            if g.len() < 6 {
                if let Some(n) = self.transform(g) {
                    modified = true;
                    replace(&mut dest, g, n);
                    continue;
                }
            }
            for (i, c) in g.char_indices() {
                let part = &g[i..i + c.len_utf8()];
                if let Some(n) = self.transform(part) {
                    modified = true;
                    replace(&mut dest, part, n);
                } else {
                    dest.push((c, 0));
                }
            }
        }
        if modified {
            p.transform(&dest, 0);
        }
    }
}
