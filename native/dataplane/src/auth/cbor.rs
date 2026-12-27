// SPDX-License-Identifier: AGPL-3.0-only
//! The CBOR WebAuthn needs (RFC 8949): attestation objects, authenticator data's credential key
//! and extensions, COSE keys. Definite lengths only (authenticators use nothing else), nesting
//! capped, and `decode` reports how many bytes the item took, because authenticator data packs a
//! key and extensions back to back with no length in front.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Cbor {
    /// Major types 0 and 1: -2^64 ..= 2^64-1.
    Int(i128),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<Cbor>),
    Map(Vec<(Cbor, Cbor)>),
    Tag(u64, Box<Cbor>),
    Bool(bool),
    Null,
    Undefined,
    Float(f64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CborError(pub String);

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CborError {}

fn err<T>(msg: &str) -> Result<T, CborError> {
    Err(CborError(msg.into()))
}

const MAX_DEPTH: usize = 16;

impl Cbor {
    /// The value under an integer or text key of a map.
    pub fn get(&self, key: &Cbor) -> Option<&Cbor> {
        match self {
            Cbor::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn int_key(&self, k: i128) -> Option<&Cbor> {
        self.get(&Cbor::Int(k))
    }

    pub fn text_key(&self, k: &str) -> Option<&Cbor> {
        self.get(&Cbor::Text(k.into()))
    }

    pub fn as_int(&self) -> Option<i128> {
        match self {
            Cbor::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Cbor::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Cbor::Text(t) => Some(t),
            _ => None,
        }
    }
}

/// Decode one item from the front of `data`: (item, bytes it took).
pub fn decode(data: &[u8]) -> Result<(Cbor, usize), CborError> {
    let mut pos = 0;
    let v = item(data, &mut pos, 0)?;
    Ok((v, pos))
}

/// Decode exactly one item: trailing bytes are an error.
pub fn decode_all(data: &[u8]) -> Result<Cbor, CborError> {
    let (v, n) = decode(data)?;
    if n != data.len() {
        return err("trailing bytes after the CBOR item");
    }
    Ok(v)
}

fn take<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], CborError> {
    let end = pos.checked_add(n).filter(|&e| e <= data.len());
    match end {
        Some(e) => {
            let s = &data[*pos..e];
            *pos = e;
            Ok(s)
        }
        None => err("the CBOR ends early"),
    }
}

/// The argument of a head: (value, was it indefinite).
fn arg(data: &[u8], pos: &mut usize, info: u8) -> Result<u64, CborError> {
    Ok(match info {
        0..=23 => info as u64,
        24 => take(data, pos, 1)?[0] as u64,
        25 => u16::from_be_bytes(take(data, pos, 2)?.try_into().unwrap()) as u64,
        26 => u32::from_be_bytes(take(data, pos, 4)?.try_into().unwrap()) as u64,
        27 => u64::from_be_bytes(take(data, pos, 8)?.try_into().unwrap()),
        31 => return err("indefinite-length CBOR is not accepted"),
        _ => return err("malformed CBOR head"),
    })
}

fn len(n: u64, data: &[u8], pos: usize) -> Result<usize, CborError> {
    // a length can never exceed the bytes left (every element takes at least one)
    match usize::try_from(n) {
        Ok(n) if n <= data.len() - pos => Ok(n),
        _ => err("the CBOR ends early"),
    }
}

fn item(data: &[u8], pos: &mut usize, depth: usize) -> Result<Cbor, CborError> {
    if depth > MAX_DEPTH {
        return err("CBOR nested too deeply");
    }
    let head = take(data, pos, 1)?[0];
    let (major, info) = (head >> 5, head & 0x1f);
    if major == 7 {
        return Ok(match info {
            20 => Cbor::Bool(false),
            21 => Cbor::Bool(true),
            22 => Cbor::Null,
            23 => Cbor::Undefined,
            25 => Cbor::Float(half(u16::from_be_bytes(
                take(data, pos, 2)?.try_into().unwrap(),
            ))),
            26 => Cbor::Float(f32::from_be_bytes(take(data, pos, 4)?.try_into().unwrap()) as f64),
            27 => Cbor::Float(f64::from_be_bytes(take(data, pos, 8)?.try_into().unwrap())),
            _ => return err("unsupported CBOR simple value"),
        });
    }
    let n = arg(data, pos, info)?;
    Ok(match major {
        0 => Cbor::Int(n as i128),
        1 => Cbor::Int(-1 - n as i128),
        2 => Cbor::Bytes(take(data, pos, len(n, data, *pos)?)?.to_vec()),
        3 => {
            let b = take(data, pos, len(n, data, *pos)?)?;
            Cbor::Text(
                String::from_utf8(b.to_vec())
                    .map_err(|_| CborError("CBOR text is not UTF-8".into()))?,
            )
        }
        4 => {
            let n = len(n, data, *pos)?;
            let mut a = Vec::with_capacity(n);
            for _ in 0..n {
                a.push(item(data, pos, depth + 1)?);
            }
            Cbor::Array(a)
        }
        5 => {
            let n = len(n, data, *pos)?;
            let mut m: Vec<(Cbor, Cbor)> = Vec::with_capacity(n);
            for _ in 0..n {
                let k = item(data, pos, depth + 1)?;
                let v = item(data, pos, depth + 1)?;
                if m.iter().any(|(e, _)| *e == k) {
                    return err("duplicate key in a CBOR map");
                }
                m.push((k, v));
            }
            Cbor::Map(m)
        }
        _ => Cbor::Tag(n, Box::new(item(data, pos, depth + 1)?)),
    })
}

fn half(h: u16) -> f64 {
    let (exp, mant) = ((h >> 10) & 0x1f, (h & 0x3ff) as f64);
    let v = match exp {
        0 => mant * 2f64.powi(-24),
        31 if mant == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + mant / 1024.0) * 2f64.powi(e as i32 - 15),
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

/// Encode (definite lengths, shortest heads, map order as given). Tests build authenticator
/// output with it.
pub fn encode(v: &Cbor) -> Vec<u8> {
    let mut out = Vec::new();
    put(v, &mut out);
    out
}

fn head(major: u8, n: u64, out: &mut Vec<u8>) {
    let m = major << 5;
    match n {
        0..=23 => out.push(m | n as u8),
        24..=0xff => out.extend_from_slice(&[m | 24, n as u8]),
        0x100..=0xffff => {
            out.push(m | 25);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(m | 26);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        }
        _ => {
            out.push(m | 27);
            out.extend_from_slice(&n.to_be_bytes());
        }
    }
}

fn put(v: &Cbor, out: &mut Vec<u8>) {
    match v {
        Cbor::Int(i) if *i >= 0 => head(0, *i as u64, out),
        Cbor::Int(i) => head(1, (-1 - *i) as u64, out),
        Cbor::Bytes(b) => {
            head(2, b.len() as u64, out);
            out.extend_from_slice(b);
        }
        Cbor::Text(t) => {
            head(3, t.len() as u64, out);
            out.extend_from_slice(t.as_bytes());
        }
        Cbor::Array(a) => {
            head(4, a.len() as u64, out);
            a.iter().for_each(|x| put(x, out));
        }
        Cbor::Map(m) => {
            head(5, m.len() as u64, out);
            for (k, x) in m {
                put(k, out);
                put(x, out);
            }
        }
        Cbor::Tag(t, x) => {
            head(6, *t, out);
            put(x, out);
        }
        Cbor::Bool(b) => out.push(if *b { 0xf5 } else { 0xf4 }),
        Cbor::Null => out.push(0xf6),
        Cbor::Undefined => out.push(0xf7),
        Cbor::Float(f) => {
            out.push(0xfb);
            out.extend_from_slice(&f.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn rfc8949_examples() {
        for (h, v) in [
            ("00", Cbor::Int(0)),
            ("17", Cbor::Int(23)),
            ("1818", Cbor::Int(24)),
            ("1bffffffffffffffff", Cbor::Int(u64::MAX as i128)),
            ("3bffffffffffffffff", Cbor::Int(-(u64::MAX as i128) - 1)),
            ("20", Cbor::Int(-1)),
            ("390100", Cbor::Int(-257)),
            ("4401020304", Cbor::Bytes(vec![1, 2, 3, 4])),
            ("6449455446", Cbor::Text("IETF".into())),
            ("f4", Cbor::Bool(false)),
            ("f6", Cbor::Null),
            ("f93c00", Cbor::Float(1.0)),
            ("f9c400", Cbor::Float(-4.0)),
            (
                "c11a514b67b0",
                Cbor::Tag(1, Box::new(Cbor::Int(1363896240))),
            ),
            (
                "a201020304",
                Cbor::Map(vec![
                    (Cbor::Int(1), Cbor::Int(2)),
                    (Cbor::Int(3), Cbor::Int(4)),
                ]),
            ),
            (
                "8301820203820405",
                Cbor::Array(vec![
                    Cbor::Int(1),
                    Cbor::Array(vec![Cbor::Int(2), Cbor::Int(3)]),
                    Cbor::Array(vec![Cbor::Int(4), Cbor::Int(5)]),
                ]),
            ),
        ] {
            assert_eq!(decode_all(&hex(h)).unwrap(), v, "{h}");
            if !matches!(v, Cbor::Float(_)) {
                assert_eq!(encode(&v), hex(h), "{h}");
            }
        }
    }

    #[test]
    fn decode_reports_what_it_took() {
        let mut b = hex("a201020304");
        b.extend_from_slice(&[0xa0]);
        assert_eq!(decode(&b).unwrap().1, 5);
        assert!(decode_all(&b).is_err());
    }

    #[test]
    fn bad_input_is_refused_not_a_crash() {
        for h in [
            "",
            "5f",                 // indefinite bytes
            "9f01ff",             // indefinite array
            "1a0000",             // short argument
            "5bffffffffffffffff", // huge length
            "9bffffffffffffffff",
            "62c328",     // text that is not UTF-8
            "a201020103", // duplicate key
            "fc",
        ] {
            assert!(decode(&hex(h)).is_err(), "{h}");
        }
        let deep = vec![0x81u8; 100];
        assert!(decode(&deep).is_err());
    }
}
