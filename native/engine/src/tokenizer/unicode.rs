// SPDX-License-Identifier: AGPL-3.0-only
//! Unicode normalization (NFD, NFC, NFKD, NFKC), the general categories the pipeline asks about and
//! extended grapheme clusters, over the tables in unicode_tables.rs. Those tables follow the Unicode
//! versions Hugging Face `tokenizers` was built with (see scripts/gen_unicode_tables.py), so a
//! character assigned later is left alone here exactly as it is there.

use super::unicode_tables as t;

fn in_ranges(c: char, table: &[(u32, u32)]) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(a, b)| {
            if b < c {
                std::cmp::Ordering::Less
            } else if a > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn range_value(c: char, table: &[(u32, u32, u8)]) -> u8 {
    let c = c as u32;
    match table.binary_search_by(|&(a, b, _)| {
        if b < c {
            std::cmp::Ordering::Less
        } else if a > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => table[i].2,
        Err(_) => 0,
    }
}

/// Canonical combining class.
pub fn ccc(c: char) -> u8 {
    if (c as u32) < 0x300 {
        return 0;
    }
    range_value(c, t::CCC)
}

/// General category P* (Pc, Pd, Ps, Pe, Pi, Pf, Po).
pub fn is_punctuation(c: char) -> bool {
    in_ranges(c, t::PUNCTUATION)
}

/// General category Mn.
pub fn is_mark_nonspacing(c: char) -> bool {
    in_ranges(c, t::MARK_NONSPACING)
}

/// Mn, Mc or Me as of Unicode 9.0: what StripAccents removes.
pub fn is_combining_mark(c: char) -> bool {
    in_ranges(c, t::MARK)
}

/// BERT's "control" test: Cc, Cf and private use (Unicode 8.0).
pub fn is_other(c: char) -> bool {
    in_ranges(c, t::OTHER)
}

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

fn lookup_decomp(c: char, table: &[(u32, u16, u8)]) -> Option<&'static [u32]> {
    let cu = c as u32;
    table.binary_search_by_key(&cu, |e| e.0).ok().map(|i| {
        let (_, at, n) = table[i];
        &t::DECOMP_DATA[at as usize..at as usize + n as usize]
    })
}

/// Appends `c` lowercased as tokenizers' Rust std does it (its Unicode lags today's std).
pub fn lowercase(c: char, out: &mut Vec<char>) {
    if c.is_ascii() {
        out.push(c.to_ascii_lowercase());
        return;
    }
    match lookup_decomp(c, t::LOWER) {
        Some(s) => out.extend(s.iter().filter_map(|&u| char::from_u32(u))),
        None => out.push(c),
    }
}

/// char::is_numeric as tokenizers' Rust std has it.
pub fn is_numeric(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_ranges(c, t::NUMERIC)
}

/// Appends the full decomposition of `c` (canonical, or compatibility when `compat`).
pub fn decompose(c: char, compat: bool, out: &mut Vec<char>) {
    let cu = c as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&cu) {
        let si = cu - S_BASE;
        out.push(char::from_u32(L_BASE + si / N_COUNT).unwrap());
        out.push(char::from_u32(V_BASE + (si % N_COUNT) / T_COUNT).unwrap());
        if si % T_COUNT != 0 {
            out.push(char::from_u32(T_BASE + si % T_COUNT).unwrap());
        }
        return;
    }
    if cu < 0xA0 {
        out.push(c);
        return;
    }
    let found = if compat {
        lookup_decomp(c, t::COMPAT).or_else(|| lookup_decomp(c, t::CANON))
    } else {
        lookup_decomp(c, t::CANON)
    };
    match found {
        Some(d) => out.extend(d.iter().map(|&x| char::from_u32(x).unwrap())),
        None => out.push(c),
    }
}

/// Sorts each run of non-starters by combining class, keeping equal classes in order.
fn reorder(chars: &mut [char]) {
    let mut i = 0;
    while i < chars.len() {
        if ccc(chars[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && ccc(chars[i]) != 0 {
            i += 1;
        }
        if i - start > 1 {
            chars[start..i].sort_by_key(|&c| ccc(c));
        }
    }
}

fn compose_pair(a: char, b: char) -> Option<char> {
    let (au, bu) = (a as u32, b as u32);
    if (L_BASE..L_BASE + L_COUNT).contains(&au) && (V_BASE..V_BASE + V_COUNT).contains(&bu) {
        return char::from_u32(S_BASE + ((au - L_BASE) * V_COUNT + (bu - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&au)
        && (au - S_BASE) % T_COUNT == 0
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&bu)
    {
        return char::from_u32(au + (bu - T_BASE));
    }
    t::COMPOSE
        .binary_search_by(|&(x, y, _)| (x, y).cmp(&(au, bu)))
        .ok()
        .map(|i| char::from_u32(t::COMPOSE[i].2).unwrap())
}

/// A normalization form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Nfd,
    Nfc,
    Nfkd,
    Nfkc,
}

/// Normalizes `chars`, each tagged with a value carried along to the characters made from it
/// (a composite keeps its starter's tag).
pub fn normalize_tagged<T: Copy>(chars: &[(char, T)], form: Form) -> Vec<(char, T)> {
    let compat = matches!(form, Form::Nfkd | Form::Nfkc);
    let mut out: Vec<(char, T)> = Vec::with_capacity(chars.len());
    let mut buf = Vec::new();
    for &(c, tag) in chars {
        buf.clear();
        decompose(c, compat, &mut buf);
        out.extend(buf.iter().map(|&d| (d, tag)));
    }
    // canonical ordering, moving tags with their characters
    let mut i = 0;
    while i < out.len() {
        if ccc(out[i].0) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < out.len() && ccc(out[i].0) != 0 {
            i += 1;
        }
        if i - start > 1 {
            out[start..i].sort_by_key(|&(c, _)| ccc(c));
        }
    }
    if matches!(form, Form::Nfd | Form::Nfkd) {
        return out;
    }
    compose(out)
}

/// Canonical composition of a decomposed, canonically ordered sequence.
fn compose<T: Copy>(chars: Vec<(char, T)>) -> Vec<(char, T)> {
    let mut out: Vec<(char, T)> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_ccc: Option<u8> = None; // class of the last character kept after the starter
    for (c, tag) in chars {
        let cc = ccc(c);
        if let Some(s) = starter {
            let blocked = match last_ccc {
                None => false,
                Some(l) => l == 0 || l >= cc,
            };
            if !blocked {
                if let Some(comp) = compose_pair(out[s].0, c) {
                    out[s].0 = comp;
                    continue;
                }
            }
        }
        if cc == 0 {
            starter = Some(out.len());
            last_ccc = None;
        } else {
            last_ccc = Some(cc);
        }
        out.push((c, tag));
    }
    out
}

/// `s` in normalization form `form`.
pub fn normalize(s: &str, form: Form) -> String {
    let compat = matches!(form, Form::Nfkd | Form::Nfkc);
    let mut chars = Vec::with_capacity(s.len());
    for c in s.chars() {
        decompose(c, compat, &mut chars);
    }
    reorder(&mut chars);
    if matches!(form, Form::Nfd | Form::Nfkd) {
        return chars.into_iter().collect();
    }
    compose(chars.into_iter().map(|c| (c, ())).collect())
        .into_iter()
        .map(|(c, _)| c)
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gcb {
    Other,
    Cr,
    Lf,
    Control,
    Extend,
    Zwj,
    Ri,
    Prepend,
    SpacingMark,
    L,
    V,
    T,
    Lv,
    Lvt,
}

fn gcb(c: char) -> Gcb {
    match range_value(c, t::GCB) {
        1 => Gcb::Cr,
        2 => Gcb::Lf,
        3 => Gcb::Control,
        4 => Gcb::Extend,
        5 => Gcb::Zwj,
        6 => Gcb::Ri,
        7 => Gcb::Prepend,
        8 => Gcb::SpacingMark,
        9 => Gcb::L,
        10 => Gcb::V,
        11 => Gcb::T,
        12 => Gcb::Lv,
        13 => Gcb::Lvt,
        _ => Gcb::Other,
    }
}

fn is_ext_pict(c: char) -> bool {
    in_ranges(c, t::EXTENDED_PICTOGRAPHIC)
}

/// Splits `s` into extended grapheme clusters (UAX #29).
pub fn graphemes(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<Gcb> = None;
    let mut ri_count = 0usize; // regional indicators in a row just before here
    let mut emoji_state = 0u8; // 1: ExtPict Extend*, 2: ExtPict Extend* ZWJ
    for (i, c) in s.char_indices() {
        let cur = gcb(c);
        let brk = match prev {
            None => false,
            Some(p) => {
                if p == Gcb::Cr && cur == Gcb::Lf {
                    false
                } else if matches!(p, Gcb::Control | Gcb::Cr | Gcb::Lf)
                    || matches!(cur, Gcb::Control | Gcb::Cr | Gcb::Lf)
                {
                    true
                } else if p == Gcb::L && matches!(cur, Gcb::L | Gcb::V | Gcb::Lv | Gcb::Lvt)
                    || matches!(p, Gcb::Lv | Gcb::V) && matches!(cur, Gcb::V | Gcb::T)
                    || matches!(p, Gcb::Lvt | Gcb::T) && cur == Gcb::T
                    || matches!(cur, Gcb::Extend | Gcb::Zwj | Gcb::SpacingMark)
                    || p == Gcb::Prepend
                    || emoji_state == 2 && is_ext_pict(c)
                {
                    false
                } else {
                    !(p == Gcb::Ri && cur == Gcb::Ri && ri_count % 2 == 1)
                }
            }
        };
        if brk {
            out.push(&s[start..i]);
            start = i;
        }
        ri_count = if cur == Gcb::Ri { ri_count + 1 } else { 0 };
        emoji_state = if is_ext_pict(c) || emoji_state == 1 && cur == Gcb::Extend {
            1
        } else if emoji_state == 1 && cur == Gcb::Zwj {
            2
        } else {
            0
        };
        prev = Some(cur);
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms() {
        assert_eq!(normalize("e\u{301}", Form::Nfc), "\u{e9}");
        assert_eq!(normalize("\u{e9}", Form::Nfd), "e\u{301}");
        assert_eq!(normalize("\u{fb01}", Form::Nfkc), "fi");
        assert_eq!(normalize("\u{ac00}", Form::Nfd), "\u{1100}\u{1161}");
        assert_eq!(normalize("\u{1100}\u{1161}\u{11a8}", Form::Nfc), "\u{ac01}");
        assert_eq!(normalize("a\u{328}\u{301}", Form::Nfc), "\u{105}\u{301}");
        assert_eq!(normalize("\u{1e0b}\u{323}", Form::Nfc), "\u{1e0d}\u{307}");
    }

    #[test]
    fn clusters() {
        assert_eq!(graphemes("ae\u{301}\r\nb"), ["a", "e\u{301}", "\r\n", "b"]);
        assert_eq!(
            graphemes("\u{1f1eb}\u{1f1f7}\u{1f1e9}"),
            ["\u{1f1eb}\u{1f1f7}", "\u{1f1e9}"]
        );
        assert_eq!(
            graphemes("\u{1f468}\u{200d}\u{1f469}x"),
            ["\u{1f468}\u{200d}\u{1f469}", "x"]
        );
        // an Extend after the ZWJ ends the emoji sequence (GB11 needs ZWJ right before)
        assert_eq!(
            graphemes("\u{1f600}\u{200d}\u{301}\u{1f600}"),
            ["\u{1f600}\u{200d}\u{301}", "\u{1f600}"]
        );
    }
}
