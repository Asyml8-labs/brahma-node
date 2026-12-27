// SPDX-License-Identifier: AGPL-3.0-only
//! Just enough DER to read an X.509 certificate's public key (passkey attestation, SAML IdP
//! certificates) and PEM to find the certificates. Nothing here checks a certificate's own
//! signature, dates or chain: callers pin the certificates they trust.

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;

/// (tag, contents, the rest). Short and long definite lengths only.
pub fn tlv(d: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let tag = *d.first()?;
    let first = *d.get(1)?;
    let (len, hdr) = if first < 0x80 {
        (first as usize, 2)
    } else {
        let n = (first & 0x7f) as usize;
        if n == 0 || n > 4 {
            return None;
        }
        let mut len = 0usize;
        for &b in d.get(2..2 + n)? {
            len = (len << 8) | b as usize;
        }
        (len, 2 + n)
    };
    let end = hdr.checked_add(len)?;
    Some((tag, d.get(hdr..end)?, d.get(end..)?))
}

const EC: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const RSA: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01];
const ED25519: &[u8] = &[0x2b, 0x65, 0x70];
const P256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const P384: &[u8] = &[0x2b, 0x81, 0x04, 0x00, 0x22];
const P521: &[u8] = &[0x2b, 0x81, 0x04, 0x00, 0x23];

/// An X.509 certificate's subject public key as a JWK.
pub fn cert_jwk(cert: &[u8]) -> Option<serde_json::Value> {
    let b = super::jose::b64e;
    let (0x30, c, _) = tlv(cert)? else {
        return None;
    };
    let (0x30, tbs, _) = tlv(c)? else { return None };
    let mut cur = tbs;
    if cur.first() == Some(&0xa0) {
        cur = tlv(cur)?.2; // version
    }
    for _ in 0..5 {
        cur = tlv(cur)?.2; // serial, signature, issuer, validity, subject
    }
    let (0x30, spki, _) = tlv(cur)? else {
        return None;
    };
    let (0x30, alg, rest) = tlv(spki)? else {
        return None;
    };
    let (0x03, bits, _) = tlv(rest)? else {
        return None;
    };
    let (0, key) = bits.split_first().map(|(u, k)| (*u, k))? else {
        return None;
    };
    let (0x06, oid, params) = tlv(alg)? else {
        return None;
    };
    match oid {
        o if o == EC => {
            let (0x06, curve, _) = tlv(params)? else {
                return None;
            };
            let (crv, size) = match curve {
                c if c == P256 => ("P-256", 32),
                c if c == P384 => ("P-384", 48),
                c if c == P521 => ("P-521", 66),
                _ => return None,
            };
            if key.len() != 1 + 2 * size || key[0] != 4 {
                return None;
            }
            Some(serde_json::json!({"kty": "EC", "crv": crv,
                "x": b(&key[1..1 + size]), "y": b(&key[1 + size..])}))
        }
        o if o == RSA => {
            let (0x30, seq, _) = tlv(key)? else {
                return None;
            };
            let (0x02, n, rest) = tlv(seq)? else {
                return None;
            };
            let (0x02, e, _) = tlv(rest)? else {
                return None;
            };
            Some(serde_json::json!({"kty": "RSA", "n": b(n), "e": b(e)}))
        }
        o if o == ED25519 => Some(serde_json::json!({"kty": "OKP", "crv": "Ed25519", "x": b(key)})),
        _ => None,
    }
}

/// The DER of each CERTIFICATE block in PEM text.
pub fn pem_certs(pem: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    let mut rest = pem;
    while let Some(i) = rest.find("-----BEGIN CERTIFICATE-----") {
        let after = &rest[i + 27..];
        let Some(j) = after.find("-----END CERTIFICATE-----") else {
            return Err("a PEM certificate has no END line".into());
        };
        let b64: String = after[..j].chars().filter(|c| !c.is_whitespace()).collect();
        let der = STANDARD
            .decode(b64)
            .map_err(|_| "a PEM certificate is not valid base64".to_string())?;
        if cert_jwk(&der).is_none() {
            return Err(
                "a certificate's public key cannot be read (RSA, P-256/384/521 or Ed25519 only)"
                    .into(),
            );
        }
        out.push(der);
        rest = &after[j + 25..];
    }
    if out.is_empty() {
        return Err("no PEM certificate found".into());
    }
    Ok(out)
}

/// A certificate's validity period as Unix times (notBefore, notAfter).
pub fn cert_validity(cert: &[u8]) -> Option<(i64, i64)> {
    let (0x30, c, _) = tlv(cert)? else {
        return None;
    };
    let (0x30, tbs, _) = tlv(c)? else { return None };
    let mut cur = tbs;
    if cur.first() == Some(&0xa0) {
        cur = tlv(cur)?.2;
    }
    for _ in 0..3 {
        cur = tlv(cur)?.2; // serial, signature, issuer
    }
    let (0x30, v, _) = tlv(cur)? else { return None };
    let (t1, a, rest) = tlv(v)?;
    let (t2, b, _) = tlv(rest)?;
    Some((time(t1, a)?, time(t2, b)?))
}

/// UTCTime (YYMMDDHHMMSSZ) or GeneralizedTime (YYYYMMDDHHMMSSZ).
fn time(tag: u8, v: &[u8]) -> Option<i64> {
    let s = std::str::from_utf8(v).ok()?.strip_suffix('Z')?;
    if !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (y, rest) = match (tag, s.len()) {
        (0x17, 12) => {
            let yy: i64 = s[..2].parse().ok()?;
            (if yy >= 50 { 1900 + yy } else { 2000 + yy }, &s[2..])
        }
        (0x18, 14) => (s[..4].parse().ok()?, &s[4..]),
        _ => return None,
    };
    let n = |i: usize| rest[i..i + 2].parse::<i64>().ok();
    let (mo, d, h, mi, se) = (n(0)?, n(2)?, n(4)?, n(6)?, n(8)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 {
        return None;
    }
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = if yy >= 0 { yy } else { yy - 399 } / 400;
    let yoe = yy - era * 400;
    let doy = (153 * (if mo > 2 { mo - 3 } else { mo + 9 }) + 2) / 5 + d - 1;
    let days = era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
    Some(days * 86400 + h * 3600 + mi * 60 + se)
}

/// An ECDSA signature in DER (SEQUENCE of two INTEGERs) as fixed-size r || s.
pub fn ecdsa_fixed(sig: &[u8], size: usize) -> Option<Vec<u8>> {
    let (tag, body, rest) = tlv(sig)?;
    if tag != 0x30 || !rest.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(2 * size);
    let mut cur = body;
    for _ in 0..2 {
        let (tag, int, next) = tlv(cur)?;
        if tag != 0x02 || int.is_empty() || int[0] & 0x80 != 0 {
            return None;
        }
        let i = int.iter().position(|&x| x != 0).unwrap_or(int.len());
        let v = &int[i..];
        if v.len() > size {
            return None;
        }
        out.extend(std::iter::repeat(0).take(size - v.len()));
        out.extend_from_slice(v);
        cur = next;
    }
    cur.is_empty().then_some(out)
}
