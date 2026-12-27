// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Revocation: is a credential still good, according to the issuer, right now?
//!
//! Two formats, one rule: a credential that carries a status is checked, and if the check
//! cannot be made (the list does not answer, is not signed by the same issuer, is stale or
//! malformed) the sign-in is refused. A credential with no status is accepted on its signature
//! and dates alone.
//!
//! ```text
//! IETF Token Status List (draft-ietf-oauth-status-list-21), for SD-JWT VC:
//!     "status": {"status_list": {"idx": 42, "uri": "https://.../lists/1"}}
//!     The uri answers a Status List Token (typ statuslist+jwt) whose sub is that uri, signed
//!     by a key of the credential's issuer. status_list.lst is base64url ZLIB-DEFLATE, `bits`
//!     bits per entry, entry 0 in the least significant bits of byte 0. Any value but 0
//!     (VALID) refuses: 1 is INVALID (revoked), 2 SUSPENDED.
//!
//! W3C Bitstring Status List v1.0, for jwt_vc_json and ldp_vc:
//!     "credentialStatus": {"type": "BitstringStatusListEntry", "statusPurpose": "revocation",
//!                          "statusListIndex": "94567", "statusListCredential": "https://..."}
//!     The status list credential is fetched and verified like any credential from that
//!     issuer. Its encodedList is multibase base64url GZIP; entry 0 is the left-most bit. A set
//!     bit for "revocation" or "suspension" refuses. Entries for other purposes ("refresh",
//!     "message") say nothing about validity and are not read.
//! ```

use super::inflate::{self, InflateError};
use super::issuers::{verify_issued, Issuer};
use super::{dids, fail, repr, w3c, Shared, VcResult, LEEWAY_S};
use crate::auth::jose;
use futures::future::BoxFuture;
use serde_json::{Map, Value};

/// 16 MB of status bits, decompressed.
pub const MAX_LIST_BYTES: usize = 1 << 24;
const CHECKED_PURPOSES: [&str; 2] = ["revocation", "suspension"];

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn inflated<T>(r: Result<T, InflateError>) -> VcResult<T> {
    r.map_err(|e| match e {
        InflateError::TooLarge => super::err("the status list is too large"),
        InflateError::Bad(why) => super::err(format!("the status list does not decompress: {why}")),
    })
}

/// Raw DEFLATE inside a zlib (RFC 1950) or gzip (RFC 1952) wrapper, at most MAX_LIST_BYTES.
pub fn inflate(data: &[u8], gz: bool) -> VcResult<Vec<u8>> {
    if !gz {
        return inflated(inflate::zlib(data, MAX_LIST_BYTES));
    }
    let bad = || super::err("the status list does not decompress: not a gzip stream");
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 8 {
        return Err(bad());
    }
    let flg = data[3];
    let mut i = 10;
    if flg & 4 != 0 {
        let n = *data.get(i).ok_or_else(bad)? as usize
            | (*data.get(i + 1).ok_or_else(bad)? as usize) << 8;
        i += 2 + n;
    }
    for bit in [8u8, 16] {
        if flg & bit != 0 {
            i += data
                .get(i..)
                .ok_or_else(bad)?
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(bad)?
                + 1;
        }
    }
    if flg & 2 != 0 {
        i += 2;
    }
    let body = data.get(i..data.len().saturating_sub(8)).ok_or_else(bad)?;
    let out = inflated(inflate::inflate(body, MAX_LIST_BYTES))?.0;
    let tail = &data[data.len() - 8..];
    let (crc, size) = (
        u32::from_le_bytes(tail[..4].try_into().expect("4 bytes")),
        u32::from_le_bytes(tail[4..].try_into().expect("4 bytes")),
    );
    if crc != crc32(&out) || size != out.len() as u32 {
        return Err(super::err(
            "the status list does not decompress: its checksum does not match",
        ));
    }
    Ok(out)
}

async fn fetch_list(sh: &Shared, url: &str, accept: &'static str) -> VcResult<Vec<u8>> {
    let (code, raw, _) = sh
        .fetch
        .get_accept(url.to_string(), accept)
        .await
        .map_err(|e| {
            super::err(format!(
            "the issuer's status list cannot be fetched, so the credential cannot be checked: {}",
            e.0
        ))
        })?;
    if code != 200 {
        return fail(format!(
            "the issuer's status list answered {code}, so the credential cannot be checked"
        ));
    }
    Ok(raw)
}

/// Refuse an SD-JWT VC whose IETF Token Status List entry is not VALID.
pub async fn check_token_status(
    sh: &Shared,
    status: &Value,
    issuer: &Issuer,
    now: f64,
) -> VcResult<()> {
    let Some(sl) = status.get("status_list").and_then(Value::as_object) else {
        return fail("the credential carries a status this node cannot check (no status_list)");
    };
    let (Some(idx), Some(uri)) = (
        sl.get("idx").and_then(Value::as_u64),
        sl.get("uri").and_then(Value::as_str),
    ) else {
        return fail("the credential's status_list entry needs a non-negative idx and a uri");
    };
    let raw = fetch_list(sh, uri, "application/statuslist+jwt").await?;
    let token = String::from_utf8_lossy(&raw).trim().to_string();
    let (header, payload) = verify_issued(sh, &token, issuer, "status list", now).await?;
    if header.get("typ").and_then(Value::as_str) != Some("statuslist+jwt") {
        return fail(format!(
            "the status list token has typ {}, not statuslist+jwt",
            repr(header.get("typ"))
        ));
    }
    if payload.get("sub").and_then(Value::as_str) != Some(uri) {
        return fail("the status list token is for another list than the credential names");
    }
    if payload
        .get("iss")
        .is_some_and(|i| i.as_str() != Some(issuer.id.as_str()))
    {
        return fail("the status list is signed by another issuer than the credential");
    }
    jose::check_times(&payload, Some(now), LEEWAY_S, false)
        .map_err(|e| super::err(format!("the status list is not current: {}", e.0)))?;
    let lst = payload.get("status_list").and_then(Value::as_object);
    let size = lst
        .and_then(|l| l.get("bits"))
        .and_then(Value::as_u64)
        .filter(|b| [1, 2, 4, 8].contains(b));
    let (Some(size), Some(enc)) = (size, lst.and_then(|l| l.get("lst")).and_then(Value::as_str))
    else {
        return fail("the status list token has no well-formed status_list");
    };
    let packed = jose::b64d(enc).map_err(|_| super::err("the status list is not base64url"))?;
    let bits = inflate(&packed, false)?;
    let pos = idx.saturating_mul(size);
    let Some(&byte) = bits.get((pos / 8) as usize) else {
        return fail("the credential's status index is past the end of the issuer's list");
    };
    let value = (byte >> (pos % 8)) & ((1u16 << size) - 1) as u8;
    match value {
        0 => Ok(()),
        1 => fail("the issuer has revoked (INVALID) this credential"),
        2 => fail("the issuer has suspended this credential"),
        v => fail(format!(
            "the issuer has marked (status {v}) this credential"
        )),
    }
}

fn entries(cred: &Map<String, Value>) -> VcResult<Vec<Map<String, Value>>> {
    let items: Vec<&Value> = match cred.get("credentialStatus") {
        None => return Ok(vec![]),
        Some(Value::Array(a)) => a.iter().collect(),
        Some(v) => vec![v],
    };
    items
        .into_iter()
        .map(|e| e.as_object().cloned())
        .collect::<Option<_>>()
        .ok_or_else(|| super::err("the credential's credentialStatus is malformed"))
}

fn int_of(v: Option<&Value>, default: i64) -> Option<i64> {
    match v {
        None => Some(default),
        Some(Value::Number(n)) => n.as_i64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        Some(Value::Bool(b)) => Some(*b as i64),
        _ => None,
    }
}

/// Refuse a W3C credential whose revocation or suspension bit is set, or cannot be read.
pub fn check_bitstring<'a>(
    sh: &'a Shared,
    cred: &'a Map<String, Value>,
    issuer: &'a Issuer,
    now: f64,
) -> BoxFuture<'a, VcResult<()>> {
    // boxed: the status credential is itself verified by w3c, which checks its status
    Box::pin(async move {
        for e in entries(cred)? {
            if e.get("type").and_then(Value::as_str) != Some("BitstringStatusListEntry") {
                return fail(format!(
                    "the credential carries a status of type {}, which this node cannot check \
                     (BitstringStatusListEntry is supported)",
                    repr(e.get("type"))
                ));
            }
            let Some(purpose) = e
                .get("statusPurpose")
                .and_then(Value::as_str)
                .filter(|p| CHECKED_PURPOSES.contains(p))
            else {
                continue;
            };
            let (Some(idx), Some(size)) = (
                int_of(e.get("statusListIndex").or(Some(&Value::Null)), 0),
                int_of(e.get("statusSize"), 1),
            ) else {
                return fail("the credential's statusListIndex is not a number");
            };
            let url = e.get("statusListCredential").and_then(Value::as_str);
            let Some(url) = url.filter(|_| idx >= 0 && (1..=8).contains(&size)) else {
                return fail("the credential's BitstringStatusListEntry is malformed");
            };
            let raw = fetch_list(
                sh,
                url,
                "application/vc+jwt, application/vc+ld+json, application/json",
            )
            .await?;
            let slc = w3c::verify_status_credential(sh, &raw, issuer, now).await?;
            match slc.get("id") {
                None | Some(Value::Null) => {}
                Some(i) if i.as_str() == Some(url) => {}
                Some(_) => {
                    return fail(
                        "the status list credential is for another list than the credential names",
                    )
                }
            }
            let subj = match slc.get("credentialSubject") {
                Some(Value::Array(a)) if a.len() == 1 => a[0].as_object(),
                Some(Value::Array(_)) => None,
                Some(v) => v.as_object(),
                None => None,
            };
            let Some(subj) = subj
                .filter(|s| s.get("type").and_then(Value::as_str) == Some("BitstringStatusList"))
            else {
                return fail("the status list credential has no BitstringStatusList subject");
            };
            let sp = subj.get("statusPurpose");
            let covers = match sp {
                Some(Value::Array(a)) => a.iter().any(|x| x.as_str() == Some(purpose)),
                Some(v) => v.as_str() == Some(purpose),
                None => false,
            };
            if !covers {
                return fail(format!(
                    "the status list is for {}, not {purpose}",
                    repr(sp)
                ));
            }
            let enc = subj
                .get("encodedList")
                .and_then(Value::as_str)
                .unwrap_or("");
            let bits = inflate(&dids::multibase_decode(enc)?, true)?;
            let (pos, size) = (idx as usize * size as usize, size as usize);
            if (pos + size - 1) / 8 >= bits.len() {
                return fail("the credential's status index is past the end of the issuer's list");
            }
            let value = (pos..pos + size).fold(0u32, |v, i| {
                (v << 1) | ((bits[i / 8] >> (7 - i % 8)) & 1) as u32
            });
            if value != 0 {
                return fail(format!(
                    "the issuer has {} this credential",
                    if purpose == "revocation" {
                        "revoked"
                    } else {
                        "suspended"
                    }
                ));
            }
        }
        Ok(())
    })
}

#[cfg(test)]
/// zlib of `data` in stored blocks (tests and anyone running an issuer next to Brahma).
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[][..]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, c) in chunks.iter().enumerate() {
        out.push(u8::from(i + 1 == chunks.len()));
        let n = c.len() as u16;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(!n).to_le_bytes());
        out.extend_from_slice(c);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

#[cfg(test)]
/// lst for a Token Status List.
pub fn encode_token_list(values: &[u8], bits: u32) -> String {
    let mut out = vec![0u8; (values.len() * bits as usize).div_ceil(8)];
    for (i, &v) in values.iter().enumerate() {
        let p = i * bits as usize;
        out[p / 8] |= (v & ((1u16 << bits) - 1) as u8) << (p % 8);
    }
    jose::b64e(&zlib_stored(&out))
}

#[cfg(test)]
/// encodedList for a Bitstring Status List with the given indexes set.
pub fn encode_bitstring(set_bits: &[usize], length: usize) -> String {
    let mut out = vec![0u8; length / 8];
    for &i in set_bits {
        out[i / 8] |= 0x80 >> (i % 8);
    }
    let z = zlib_stored(&out);
    let mut g = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
    g.extend_from_slice(&z[2..z.len() - 4]);
    g.extend_from_slice(&crc32(&out).to_le_bytes());
    g.extend_from_slice(&(out.len() as u32).to_le_bytes());
    format!("u{}", jose::b64e(&g))
}
