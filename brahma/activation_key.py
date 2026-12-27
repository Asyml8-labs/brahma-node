# SPDX-License-Identifier: AGPL-3.0-only
"""Mybrahma activation keys: format and check symbol, for the apps (docs/mybrahma-api.md, "Activation keys").

    MB1-XXXXX-XXXXX-XXXXX-XXXXX-C

20 data symbols in Crockford base32 (100 random bits) and one check symbol, the 100-bit value modulo 37 in
Crockford's check alphabet (the 32 symbols plus ``*~$=U``). Input is read the Crockford way: case-insensitive,
hyphens and spaces ignored, I and L read as 1, O read as 0.

The check symbol only catches typos, so the app can refuse a mistyped key without a network call. Whether a
key is real is decided by the mothership alone. The same code in TypeScript is
supabase/functions/_shared/activation_key.ts; both are tested against tests/fixtures/mybrahma_key_vectors.json.
"""
from __future__ import annotations

import hashlib
import secrets
from urllib.parse import quote

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECK_ALPHABET = ALPHABET + "*~$=U"
PREFIX = "MB1"


class KeyFormatError(ValueError):
    """`kind` is "format" (not shaped like a key) or "check" (a typo: the check symbol does not match)."""

    def __init__(self, kind: str):
        super().__init__(f"activation key {kind} error")
        self.kind = kind


def _read(c: str, check: bool) -> int:
    c = "1" if c in "IL" else "0" if c == "O" else c
    return (CHECK_ALPHABET if check else ALPHABET).find(c)


def _value(digits: list[int]) -> int:
    v = 0
    for d in digits:
        v = v * 32 + d
    return v


def check_symbol(data: str) -> str:
    """The check symbol for 20 canonical data symbols."""
    digits = [ALPHABET.find(c) for c in data]
    if len(digits) != 20 or min(digits) < 0:
        raise ValueError("need 20 Crockford symbols")
    return CHECK_ALPHABET[_value(digits) % 37]


def _format(data: str, check: str) -> str:
    return f"{PREFIX}-{data[0:5]}-{data[5:10]}-{data[10:15]}-{data[15:20]}-{check}"


def parse(text: str) -> str:
    """The canonical key for what someone typed or pasted; KeyFormatError if it is not one."""
    if not isinstance(text, str) or len(text) > 64:
        raise KeyFormatError("format")
    s = "".join(text.upper().split()).replace("-", "")
    if not s.startswith(PREFIX) or len(s) != len(PREFIX) + 21:
        raise KeyFormatError("format")
    body = s[len(PREFIX):]
    digits = [_read(c, False) for c in body[:20]]
    chk = _read(body[20], True)
    if min(digits) < 0 or chk < 0:
        raise KeyFormatError("format")
    if _value(digits) % 37 != chk:
        raise KeyFormatError("check")
    return _format("".join(ALPHABET[d] for d in digits), CHECK_ALPHABET[chk])


def looks_valid(text: str) -> bool:
    try:
        parse(text)
        return True
    except KeyFormatError:
        return False


def generate() -> str:
    """A new key from 100 random bits. The mothership makes the real ones; this is for tests and tools."""
    v = secrets.randbits(100)
    data = "".join(ALPHABET[(v >> (5 * (19 - i))) & 31] for i in range(20))
    return _format(data, check_symbol(data))


def key_hash(pepper: str, key: str) -> str:
    """hex SHA-256(UTF-8(pepper) || UTF-8(canonical key)), the only form the mothership stores."""
    return hashlib.sha256(pepper.encode() + parse(key).encode()).hexdigest()


def deep_link(key: str) -> str:
    return "mybrahma://activate?key=" + quote(parse(key), safe="*")   # as encodeURIComponent
