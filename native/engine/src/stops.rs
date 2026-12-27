// SPDX-License-Identifier: AGPL-3.0-only
//! Stop strings: the strings that end a reply. Limits are counted in characters (as Python's
//! len); offsets are bytes, always on character boundaries.

use crate::{err, Result};

pub const MAX_STOPS: usize = 4;
pub const MAX_STOP_CHARS: usize = 64;

/// At most MAX_STOPS strings of 1..=MAX_STOP_CHARS characters.
pub fn check_stop(stops: &[String]) -> Result<()> {
    let ok = stops.len() <= MAX_STOPS
        && stops
            .iter()
            .all(|s| (1..=MAX_STOP_CHARS).contains(&s.chars().count()));
    if ok {
        Ok(())
    } else {
        Err(err(format!(
            "stop: at most {MAX_STOPS} strings of 1-{MAX_STOP_CHARS} characters"
        )))
    }
}

/// -> (bytes of `text` before the first stop string, whether one came up, bytes that may be sent
/// now: a tail that could be the start of a stop string waits for the next token).
pub fn cut_stop(text: &str, stops: &[String]) -> (usize, bool, usize) {
    if let Some(cut) = stops.iter().filter_map(|s| text.find(s.as_str())).min() {
        return (cut, true, cut);
    }
    let held = stops
        .iter()
        .flat_map(|s| s.char_indices().skip(1).map(move |(i, _)| &s[..i]))
        .filter(|p| text.ends_with(p))
        .map(str::len)
        .max()
        .unwrap_or(0);
    (text.len(), false, text.len() - held)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn limits() {
        assert!(check_stop(&[]).is_ok());
        assert!(check_stop(&v(&["a", "b", "c", "d"])).is_ok());
        assert!(check_stop(&v(&["a", "b", "c", "d", "e"])).is_err());
        assert!(check_stop(&v(&[""])).is_err());
        assert!(check_stop(&["x".repeat(64)]).is_ok());
        assert!(check_stop(&["x".repeat(65)]).is_err());
        // characters, not bytes
        assert!(check_stop(&["é".repeat(64)]).is_ok());
        assert_eq!(
            check_stop(&v(&[""])).unwrap_err().0,
            "stop: at most 4 strings of 1-64 characters"
        );
    }

    #[test]
    fn cuts_at_the_first_stop() {
        let s = v(&["</tool_call>"]);
        assert_eq!(cut_stop("ab</to", &s), (6, false, 2));
        assert_eq!(cut_stop("ab</tool_call>cd", &s), (2, true, 2));
        assert_eq!(cut_stop("x END y STOP", &v(&["STOP", "END"])), (2, true, 2));
        assert_eq!(cut_stop("hello", &[]), (5, false, 5));
        assert_eq!(cut_stop("", &s), (0, false, 0));
    }

    #[test]
    fn holds_a_possible_start() {
        // the longest tail that starts some stop string waits
        assert_eq!(cut_stop("abc<", &v(&["<|end|>", "<<"])), (4, false, 3));
        assert_eq!(cut_stop("abc<|e", &v(&["<|end|>", "<<"])), (6, false, 3));
        // a whole stop string is a hit, never held
        assert_eq!(cut_stop("ab<<", &v(&["<<"])), (2, true, 2));
        // offsets are bytes on character boundaries
        let t = "日本é";
        let (keep, hit, safe) = cut_stop(t, &v(&["éx"]));
        assert_eq!((keep, hit, &t[..safe]), (t.len(), false, "日本"));
        let (keep, hit, safe) = cut_stop("añoXY", &v(&["XY"]));
        assert_eq!((&"añoXY"[..keep], hit, safe), ("año", true, keep));
    }
}
