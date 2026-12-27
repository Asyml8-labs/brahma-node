# SPDX-License-Identifier: AGPL-3.0-only
"""Writes native/engine/src/tokenizer/unicode_tables.rs, the Unicode data the Rust tokenizer needs.

    python3 scripts/gen_unicode_tables.py

Hugging Face `tokenizers` gets its Unicode data from crates frozen at old Unicode versions, and
the Rust tokenizer has to give the same answers:
  * unicode-normalization-alignments 0.1.12 (NFD/NFC/NFKD/NFKC, and StripAccents' combining marks):
    Unicode 9.0;
  * unicode_categories 0.1.1 (punctuation, Mn, BERT's control characters): Unicode 8.0;
  * unicode-segmentation (graphemes, for the SentencePiece charsmap normalizer).
The normalization data comes from Python's unicodedata, kept to the code points that were already
assigned in 9.0 (decompositions and combining classes of assigned characters never change). Which
code points were assigned in a version (Present_In), Grapheme_Cluster_Break and
Extended_Pictographic come from Perl's core Unicode::UCD module. General categories did change
for a few characters since 8.0/9.0, so the category sets are read from the two crates' own tables
(from ~/.cargo/registry when cached there, else downloaded from static.crates.io).
Two answers come from Rust's std as of the Rust that built the tokenizers wheel (whose Unicode
tables are newer than the crates' but older than today's std): char::is_numeric (the Digits
pre-tokenizer) and char::to_lowercase (the Lowercase normalizer). Those are read from the
`tokenizers` package itself, one code point at a time (pip install tokenizers==0.23.3).
"""
from __future__ import annotations

import glob
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import unicodedata
import urllib.request

OUT = os.path.join(os.path.dirname(__file__), "..", "native", "engine", "src", "tokenizer", "unicode_tables.rs")

PERL = r"""
use strict; use warnings; use Unicode::UCD qw(prop_invlist prop_invmap); use JSON::PP;
my %out = (version => Unicode::UCD::UnicodeVersion());
$out{"in9.0"} = [prop_invlist("Present_In=9.0")];
$out{extpict} = [prop_invlist("Extended_Pictographic")];
my ($list, $map) = prop_invmap("Grapheme_Cluster_Break");
$out{gcb} = [map { [$list->[$_], $map->[$_]] } 0 .. $#$list];
print JSON::PP->new->canonical->encode(\%out);
"""

GCB = ["Other", "CR", "LF", "Control", "Extend", "ZWJ", "Regional_Indicator", "Prepend", "SpacingMark",
       "L", "V", "T", "LV", "LVT"]
GCB_SHORT = {"XX": "Other", "ExtPict_XX": "Other", "CN": "Control", "EX": "Extend", "RI": "Regional_Indicator", "PP": "Prepend",
             "SM": "SpacingMark"}


def crate_file(name: str, version: str, path: str) -> str:
    """One source file of a crates.io crate."""
    cached = glob.glob(os.path.expanduser(f"~/.cargo/registry/cache/*/{name}-{version}.crate"))
    if cached:
        with open(cached[0], "rb") as f:
            data = f.read()
    else:
        url = f"https://static.crates.io/crates/{name}/{name}-{version}.crate"
        with urllib.request.urlopen(url) as r:
            data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        return t.extractfile(f"{name}-{version}/{path}").read().decode("utf-8")


def rust_table(src: str, name: str) -> list[str]:
    """The items of `static NAME ... = &[ ... ];` in a Rust source."""
    m = re.search(r"\b" + name + r"\b[^=]*=\s*&\[(.*?)\];", src, re.S)
    if m is None:
        raise SystemExit(f"{name} not found")
    return m.group(1)


def char_table(src: str, name: str) -> set[int]:
    return {int(x, 16) for x in re.findall(r"'\\u\{([0-9A-Fa-f]+)\}'", rust_table(src, name))}


def invlist_to_set(inv: list[int]) -> set[int]:
    out: set[int] = set()
    for i in range(0, len(inv), 2):
        end = int(inv[i + 1]) if i + 1 < len(inv) else 0x110000
        out.update(range(int(inv[i]), int(end)))
    return out


def ranges(cps) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for c in sorted(cps):
        if out and out[-1][1] + 1 == c:
            out[-1] = (out[-1][0], c)
        else:
            out.append((c, c))
    return out


def valued_ranges(values: dict[int, int]) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for c in sorted(values):
        v = values[c]
        if out and out[-1][1] + 1 == c and out[-1][2] == v:
            out[-1] = (out[-1][0], c, v)
        else:
            out.append((c, c, v))
    return out


def fmt_rows(rows, per_line: int) -> str:
    lines = []
    for i in range(0, len(rows), per_line):
        lines.append("    " + " ".join(rows[i:i + per_line]))
    return "\n".join(lines)


def main() -> None:
    perl = json.loads(subprocess.run(["perl", "-e", PERL], check=True, capture_output=True, text=True).stdout)
    in9 = invlist_to_set(perl["in9.0"])
    chars = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]

    ccc = {c: unicodedata.combining(chr(c)) for c in chars if c in in9 and unicodedata.combining(chr(c))}

    # full decompositions of single characters (Hangul syllables are done by algorithm)
    canon: dict[int, str] = {}
    compat: dict[int, str] = {}
    for c in chars:
        if c not in in9 or 0xAC00 <= c <= 0xD7A3:
            continue
        ch = chr(c)
        d = unicodedata.normalize("NFD", ch)
        if d != ch:
            canon[c] = d
        k = unicodedata.normalize("NFKD", ch)
        if k != d:
            compat[c] = k

    # primary composites: two-character canonical mappings that NFC gives back
    pairs: list[tuple[int, int, int]] = []
    for c in chars:
        if c not in in9 or 0xAC00 <= c <= 0xD7A3:
            continue
        d = unicodedata.decomposition(chr(c))
        if not d or d.startswith("<"):
            continue
        parts = [int(x, 16) for x in d.split()]
        if len(parts) == 2 and unicodedata.normalize("NFC", chr(c)) == chr(c):
            pairs.append((parts[0], parts[1], c))
    pairs.sort()

    def cat(c: int) -> str:
        return unicodedata.category(chr(c))

    # unicode_categories 0.1.1: is_punctuation, is_mark_nonspacing and is_other as written there
    cats = crate_file("unicode_categories", "0.1.1", "src/tables.rs")
    punct: set[int] = set()
    for t in ("CONNECTOR", "DASH", "CLOSE", "FINAL_QUOTE", "INITIAL_QUOTE", "OTHER", "OPEN"):
        punct |= char_table(cats, "PUNCTUATION_" + t)
    mn = char_table(cats, "MARK_NONSPACING")
    other = char_table(cats, "OTHER_CONTROL") | char_table(cats, "OTHER_FORMAT") | char_table(cats, "OTHER_PRIVATE_USE")
    # is_other_private_use matches these ranges before looking at its table
    for a, b in ((0xE000, 0xF8FF), (0xF0000, 0xFFFFD), (0x100000, 0x10FFFD)):
        other.update(range(a, b + 1))
    # unicode-normalization-alignments 0.1.12: is_combining_mark's perfect-hash keys
    norm = crate_file("unicode-normalization-alignments", "0.1.12", "src/tables.rs")
    mark = {int(x, 0) for x in re.findall(r"0x[0-9A-Fa-f]+|\d+", rust_table(norm, "COMBINING_MARK_KV"))}

    # the Rust std behind tokenizers: Digits splits at is_numeric, Lowercase maps to_lowercase
    import tokenizers
    from tokenizers import normalizers, pre_tokenizers
    if tokenizers.__version__ != "0.23.3":
        raise SystemExit("needs tokenizers 0.23.3 (pip install tokenizers==0.23.3)")
    digits = pre_tokenizers.Digits(individual_digits=True)
    numeric = {c for c in chars if len(digits.pre_tokenize_str("a" + chr(c) + "a")) != 1}
    lower_n = normalizers.Lowercase()
    lower: dict[int, str] = {}
    for c in chars:
        lo = lower_n.normalize_str(chr(c))
        if lo != chr(c):
            lower[c] = lo

    gcb_vals: dict[int, int] = {}
    gcb = perl["gcb"]
    for i, (start, name) in enumerate(gcb):
        start = int(start)
        end = int(gcb[i + 1][0]) if i + 1 < len(gcb) else 0x110000
        name = GCB_SHORT.get(name, name)
        if name == "Other":
            continue
        idx = GCB.index(name)
        for c in range(start, end):
            gcb_vals[c] = idx
    extpict = invlist_to_set(perl["extpict"])

    data: list[int] = []
    index: dict[str, int] = {}

    def put(s: str) -> tuple[int, int]:
        if s not in index:
            index[s] = len(data)
            data.extend(ord(x) for x in s)
        return index[s], len(s)

    lower_rows = []
    for c in sorted(lower):
        at, n = put(lower[c])
        lower_rows.append(f"(0x{c:X}, {at}, {n}),")
    canon_rows = []
    for c in sorted(canon):
        at, n = put(canon[c])
        canon_rows.append(f"(0x{c:X}, {at}, {n}),")
    compat_rows = []
    for c in sorted(compat):
        at, n = put(compat[c])
        compat_rows.append(f"(0x{c:X}, {at}, {n}),")

    out = [
        "// SPDX-License-Identifier: AGPL-3.0-only",
        "// Generated by scripts/gen_unicode_tables.py: do not edit.",
        f"// Property values from Python unicodedata {unicodedata.unidata_version}, kept to code points",
        "// assigned in Unicode 9.0, as Hugging Face tokenizers has them; category sets from the",
        "// unicode_categories 0.1.1 and unicode-normalization-alignments 0.1.12 crates' tables;",
        f"// Grapheme_Cluster_Break and Extended_Pictographic from Perl Unicode::UCD {perl['version']}.",
        "",
        "/// Canonical combining classes: (first, last, class).",
        "pub static CCC: &[(u32, u32, u8)] = &[",
        fmt_rows([f"(0x{a:X}, 0x{b:X}, {v})," for a, b, v in valued_ranges(ccc)], 4),
        "];",
        "",
        "// The decomposition tables, each file small enough to review as a diff.",
        'include!("unicode_decomp.rs");',
        'include!("unicode_compat.rs");',
        "",
        "/// char::to_lowercase as tokenizers 0.23.3 has it: (code point, start in DECOMP_DATA, length).",
        "pub static LOWER: &[(u32, u16, u8)] = &[",
        fmt_rows(lower_rows, 5),
        "];",
        "",
        "/// Primary composites: (first, second, composite), sorted.",
        "pub static COMPOSE: &[(u32, u32, u32)] = &[",
        fmt_rows([f"(0x{a:X}, 0x{b:X}, 0x{c:X})," for a, b, c in pairs], 3),
        "];",
        "",
    ]
    for name, doc, cps in [
        ("PUNCTUATION", "unicode_categories' is_punctuation() (Unicode 8.0).", punct),
        ("MARK_NONSPACING", "unicode_categories' is_mark_nonspacing() (Unicode 8.0).", mn),
        ("OTHER", "unicode_categories' is_other(): Cc, Cf and private use (Unicode 8.0).", other),
        ("MARK", "unicode-normalization-alignments' is_combining_mark() (Unicode 9.0).", mark),
        ("EXTENDED_PICTOGRAPHIC", "Extended_Pictographic.", extpict),
        ("NUMERIC", "char::is_numeric as tokenizers 0.23.3 has it.", numeric),
    ]:
        out += [f"/// {doc}", f"pub static {name}: &[(u32, u32)] = &[",
                fmt_rows([f"(0x{a:X}, 0x{b:X})," for a, b in ranges(cps)], 5), "];", ""]
    out += [
        "/// Grapheme_Cluster_Break values other than Other: (first, last, value), values in the order "
        + ", ".join(GCB) + ".",
        "pub static GCB: &[(u32, u32, u8)] = &[",
        fmt_rows([f"(0x{a:X}, 0x{b:X}, {v})," for a, b, v in valued_ranges(gcb_vals)], 4),
        "];",
        "",
    ]
    head = ["// SPDX-License-Identifier: AGPL-3.0-only",
            "// Generated by scripts/gen_unicode_tables.py: do not edit. Included by unicode_tables.rs.", ""]
    decomp = head + [
        "/// Full canonical decompositions: (code point, start in DECOMP_DATA, length).",
        "pub static CANON: &[(u32, u16, u8)] = &[",
        fmt_rows(canon_rows, 5),
        "];",
        "",
        "pub static DECOMP_DATA: &[u32] = &[",
        fmt_rows([f"0x{x:X}," for x in data], 10),
        "];",
        "",
    ]
    compat_out = head + [
        "/// Full compatibility decompositions that differ from the canonical ones.",
        "pub static COMPAT: &[(u32, u16, u8)] = &[",
        fmt_rows(compat_rows, 5),
        "];",
        "",
    ]
    here = os.path.dirname(OUT)
    for path, lines in [(OUT, out), (os.path.join(here, "unicode_decomp.rs"), decomp),
                        (os.path.join(here, "unicode_compat.rs"), compat_out)]:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    print(f"wrote {OUT}: {len(canon)} canonical, {len(compat)} compat, {len(pairs)} pairs, {len(data)} data",
          file=sys.stderr)


if __name__ == "__main__":
    main()
