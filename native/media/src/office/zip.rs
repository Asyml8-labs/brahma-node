// SPDX-License-Identifier: AGPL-3.0-only
//! Reading named members of a zip archive (APPNOTE.TXT) held in memory: stored and deflated ones,
//! with zip64 sizes, and bytes in front of the archive allowed for as Python's zipfile does.

use std::collections::HashMap;
use std::io::Read;

use crate::{Error, Result};

#[derive(Debug, Clone, Copy)]
struct Member<'a> {
    /// The name's bytes, as the directory has them.
    name: &'a [u8],
    method: u16,
    encrypted: bool,
    crc: u32,
    packed: u64,
    size: u64,
    offset: u64,
}

pub struct Zip<'a> {
    data: &'a [u8],
    members: HashMap<String, Member<'a>>,
}

fn bad(m: impl Into<String>) -> Error {
    Error::Unreadable(m.into())
}

fn le(b: &[u8], at: usize, n: usize) -> Option<u64> {
    let s = b.get(at..at.checked_add(n)?)?;
    Some(s.iter().rev().fold(0, |v, &x| v << 8 | u64::from(x)))
}

const END: &[u8] = b"PK\x05\x06";
const END_SIZE: usize = 22;
const ENTRY_SIZE: usize = 46;

/// Where the central directory's end record is: the last one within a comment's reach of the end.
fn end_record(data: &[u8]) -> Option<usize> {
    let from = data.len().saturating_sub(END_SIZE + 0xFFFF);
    let tail = &data[from..];
    let last = tail.len().checked_sub(END_SIZE)?;
    (0..=last)
        .rev()
        .find(|&i| tail[i..].starts_with(END))
        .map(|i| from + i)
}

/// The directory's size and offset from a zip64 end record, when its locator is in front of `end`.
/// With where the record starts, which is where the directory ends.
fn zip64_end(data: &[u8], end: usize) -> Option<(u64, u64, usize)> {
    let loc = end.checked_sub(20)?;
    if !data[loc..].starts_with(b"PK\x06\x07") {
        return None;
    }
    let rec = loc.checked_sub(56)?;
    if !data[rec..].starts_with(b"PK\x06\x06") {
        return None;
    }
    Some((le(data, rec + 40, 8)?, le(data, rec + 48, 8)?, rec))
}

impl<'a> Zip<'a> {
    pub fn open(data: &'a [u8]) -> Result<Zip<'a>> {
        let not_zip = || bad("File is not a zip file");
        let end = end_record(data).ok_or_else(not_zip)?;
        let (size, offset, dir_end) = match zip64_end(data, end) {
            Some(z) => z,
            None => (
                le(data, end + 12, 4).ok_or_else(not_zip)?,
                le(data, end + 16, 4).ok_or_else(not_zip)?,
                end,
            ),
        };
        let start = (dir_end as u64).checked_sub(size).ok_or_else(not_zip)?;
        // bytes in front of the archive shift every offset in it
        let shift = start.checked_sub(offset).ok_or_else(not_zip)?;
        let mut dir = &data[start as usize..dir_end];
        let mut members = HashMap::new();
        while !dir.is_empty() {
            let damaged = || bad("the archive's directory is damaged");
            if dir.len() < ENTRY_SIZE || !dir.starts_with(b"PK\x01\x02") {
                return Err(damaged());
            }
            let n = |at, len| le(dir, at, len).unwrap_or(0);
            let (name, extra, comment) = (n(28, 2) as usize, n(30, 2) as usize, n(32, 2) as usize);
            let raw = dir.get(ENTRY_SIZE..ENTRY_SIZE + name).ok_or_else(damaged)?;
            let mut m = Member {
                name: raw,
                method: n(10, 2) as u16,
                encrypted: n(8, 2) & 1 != 0,
                crc: n(16, 4) as u32,
                packed: n(20, 4),
                size: n(24, 4),
                offset: n(42, 4),
            };
            let at = ENTRY_SIZE + name;
            let extras = dir.get(at..at + extra).ok_or_else(damaged)?;
            zip64_sizes(extras, &mut m).ok_or_else(damaged)?;
            m.offset = m.offset.checked_add(shift).ok_or_else(damaged)?;
            let raw = raw.split(|&b| b == 0).next().unwrap_or(raw);
            members.insert(String::from_utf8_lossy(raw).into_owned(), m);
            dir = dir.get(at + extra + comment..).ok_or_else(damaged)?;
        }
        Ok(Zip { data, members })
    }

    pub fn has(&self, name: &str) -> bool {
        self.members.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.members.keys().map(String::as_str)
    }

    /// The unpacked size the directory gives a member.
    pub fn size(&self, name: &str) -> Option<u64> {
        self.members.get(name).map(|m| m.size)
    }

    /// A member unpacked: never more than the size its entry gives, and refused when what came
    /// out is not what its checksum says.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let m = self
            .members
            .get(name)
            .ok_or_else(|| bad(format!("the archive has no {name}")))?;
        let damaged = || bad(format!("{name} is damaged in the archive"));
        let at = usize::try_from(m.offset).map_err(|_| damaged())?;
        let head = self.data.get(at..).ok_or_else(damaged)?;
        if !head.starts_with(b"PK\x03\x04") {
            return Err(damaged());
        }
        if m.encrypted {
            return Err(bad(format!(
                "File '{name}' is encrypted, password required for extraction"
            )));
        }
        let name_len = le(head, 26, 2).ok_or_else(damaged)? as usize;
        let extra_len = le(head, 28, 2).ok_or_else(damaged)? as usize;
        // both headers must name the same member
        if head.get(30..30 + name_len) != Some(m.name) {
            return Err(damaged());
        }
        let body = head.get(30 + name_len + extra_len..).ok_or_else(damaged)?;
        let packed = usize::try_from(m.packed).map_err(|_| damaged())?;
        let body = &body[..packed.min(body.len())];
        let mut out = Vec::new();
        match m.method {
            0 => body.take(m.size).read_to_end(&mut out),
            8 => flate2::bufread::DeflateDecoder::new(body)
                .take(m.size)
                .read_to_end(&mut out),
            _ => {
                return Err(bad(
                    "the archive uses a compression method this node does not read",
                ))
            }
        }
        .map_err(|_| damaged())?;
        let mut crc = flate2::Crc::new();
        crc.update(&out);
        if crc.sum() != m.crc {
            return Err(bad(format!("Bad CRC-32 for file '{name}'")));
        }
        Ok(out)
    }
}

/// The 64-bit sizes and offset of an entry whose 32-bit fields are all ones.
fn zip64_sizes(mut extra: &[u8], m: &mut Member) -> Option<()> {
    while extra.len() >= 4 {
        let (id, len) = (le(extra, 0, 2)?, le(extra, 2, 2)? as usize);
        let field = extra.get(4..4 + len)?;
        if id == 1 {
            let mut at = 0;
            for v in [&mut m.size, &mut m.packed, &mut m.offset] {
                if *v == 0xFFFF_FFFF {
                    *v = le(field, at, 8)?;
                    at += 8;
                }
            }
        }
        extra = &extra[4 + len..];
    }
    Some(())
}
