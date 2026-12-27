// SPDX-License-Identifier: AGPL-3.0-only
//! Phonemes against phonemizer 3.6.0's with espeak-ng 1.52, taken from the Python voice this
//! replaces. data/phonemes.json holds [text, American, British]. Without espeak-ng there is
//! nothing to compare, and the test passes; BRAHMA_ESPEAK makes it required.

use brahma_senses::espeak;

fn references() -> Vec<(String, [String; 2])> {
    let rows: serde_json::Value = serde_json::from_str(include_str!("data/phonemes.json")).unwrap();
    let s = |v: &serde_json::Value| v.as_str().unwrap().to_owned();
    let rows = rows.as_array().unwrap().iter();
    rows.map(|r| (s(&r[0]), [s(&r[1]), s(&r[2])])).collect()
}

#[test]
fn phonemes_are_phonemizers() {
    if let Err(why) = espeak::ready() {
        assert!(std::env::var_os("BRAHMA_ESPEAK").is_none(), "{why}");
        eprintln!("skipped: {why}");
        return;
    }
    // several threads at once, each switching language: espeak has one state for them all
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for (text, want) in references() {
                    for (lang, want) in ["en-us", "en-gb"].into_iter().zip(want) {
                        let got = espeak::phonemize(&text, lang).unwrap();
                        assert_eq!(got, want, "{lang}: {text:?}");
                    }
                }
            });
        }
    });
    assert!(espeak::phonemize("hello", "xx-none").is_err());
    assert_eq!(espeak::phonemize(" \n ", "en-us").unwrap(), "");
}
