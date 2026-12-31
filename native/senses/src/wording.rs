// SPDX-License-Identifier: AGPL-3.0-only
//! Temperatures and times of day in the words a person says, for every voice engine: "46 F"
//! becomes "46 degrees Fahrenheit" and "7:05 PM" becomes "seven oh five PM". The engines read
//! them letter by letter, stop at the colon, and say "zero zero" for a full hour.
//!
//! Only what is spoken changes: the text on the screen stays as the model wrote it.

use std::sync::LazyLock;

use regex::{Captures, Regex};

/// Spaces within a line, the narrow ones that go before a unit included.
const S: &str = r"[\s&&[^\n]]*";
/// The hour, or the hour and the minutes, of a time.
const CLOCK: &str = r"(2[0-3]|[01]?\d)(?::([0-5]\d))?";
const AM_PM: &str = r"([AaPp])(?:\.[Mm]\.|[Mm]\b)";

fn pattern(p: String) -> Regex {
    Regex::new(&p).expect("a valid pattern")
}

/// `text` as it should be spoken.
pub fn spoken(text: &str) -> String {
    if !text.contains(|c: char| c.is_ascii_digit()) {
        return text.to_owned();
    }
    times(&temperatures(text))
}

/// Puts `say`'s words in place of each match it has words for. `say` gets the match, the text
/// before it and the text after it.
fn replace(
    text: &str,
    re: &Regex,
    say: impl Fn(&Captures, &str, &str) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut done, mut at) = (0, 0);
    while let Some(c) = re.captures_at(text, at) {
        let Some(m) = c.get(0).filter(|m| !m.is_empty()) else {
            break;
        };
        if let Some(words) = say(&c, &text[..m.start()], &text[m.end()..]) {
            out.push_str(&text[done..m.start()]);
            out.push_str(&words);
            done = m.end();
        }
        at = m.end();
    }
    out.push_str(&text[done..]);
    out
}

/// Whether a number can start after `before`: not inside a word, a price, a date or a longer number.
fn starts_a_number(before: &str) -> bool {
    !before.ends_with(|c: char| c.is_alphanumeric() || "_$€£#.,:/+-\u{2212}".contains(c))
}

/// Whether `before` ends in a month: the number after it is a day, not the start of a range.
fn after_a_month(before: &str) -> bool {
    static MONTH: LazyLock<Regex> = LazyLock::new(|| {
        pattern(r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+$".into())
    });
    MONTH.is_match(before)
}

// -- temperatures --------------------------------------------------------------------------

/// "degrees Fahrenheit", after the amount it belongs to.
fn degrees(amount: &str, scale: Option<char>) -> String {
    let one = matches!(amount, "1" | "minus 1");
    let unit = if one { "degree" } else { "degrees" };
    match scale {
        Some('F' | 'f') => format!("{unit} Fahrenheit"),
        Some(_) => format!("{unit} Celsius"),
        None => unit.to_owned(),
    }
}

/// "-5" as "minus 5".
fn amount(number: &str) -> String {
    match number.strip_prefix(['-', '\u{2212}']) {
        Some(n) => format!("minus {n}"),
        None => number.to_owned(),
    }
}

/// Whether a lone "F" or "C" after a number is something else than a temperature: a seat, a
/// grade, a jet, a programming language.
fn is_a_label(before: &str, after: &str) -> bool {
    static NAMED: LazyLock<Regex> = LazyLock::new(|| {
        pattern(
            r"(?i)\b(?:seats?|rows?|rooms?|apt\.?|apartments?|units?|suites?|flats?|gates?|sections?|parts?|exhibits?|fig\.?|figures?|tables?|pages?|chapters?|levels?|floors?|grades?|class(?:es)?|lines?|bus(?:es)?|routes?|steps?|questions?|items?|sizes?|blocks?|buildings?|types?|articles?|forms?|schedules?|appendix|platforms?|stands?|bays?|zones?|numbers?|no\.)\s+(?:\d+\s?[A-Z]?\s*(?:,|and|or|to|&|-|\x{2013})\s*)*$"
                .into(),
        )
    });
    static THING: LazyLock<Regex> = LazyLock::new(|| {
        pattern(
            r"^(?:['\x{2019}&+#*=_]|[-\x{2010}\x{2011}]\w|/[A-Za-z]|:[\\/]|\.\w|\. [a-z]|\s+(?:students?|grades?|batter(?:y|ies)|cells?|capacitors?|atoms?|programs?|programmers?|developers?|compilers?|functions?|files?|librar(?:y|ies)|code|drives?|major|minor|sharp|flat|notes?|clamps?|words?|sections?|sizes?|of|flour|sugar|milk|butter|oil|rice|oats|broth)\b)"
                .into(),
        )
    });
    NAMED.is_match(before) || THING.is_match(after)
}

fn temperatures(text: &str) -> String {
    const N: &str = r"[-\x{2212}]?\d+(?:,\d{3})*(?:\.\d+)?";
    /// The degree sign and the marks written for it, or the word.
    const MARK: &str = r"(?:[°º˚]|deg(?:rees?)?\.?)";
    static RANGE: LazyLock<Regex> = LazyLock::new(|| {
        pattern(format!(
            r"({N}){S}(?:[°º˚]?{S}[FC]|°)?{S}(?:[-\x{{2013}}]|\bto\b){S}({N}){S}({MARK}?){S}([FC])\b"
        ))
    });
    static ONE: LazyLock<Regex> =
        LazyLock::new(|| pattern(format!(r"({N}){S}(?:{MARK}{S}([FCfc])\b|([FC])\b|°)")));
    /// "the 40s F"
    static ABOUT: LazyLock<Regex> =
        LazyLock::new(|| pattern(format!(r"\b(\d{{1,2}}0s){S}([°º˚]?){S}([FC])\b")));
    /// "46°F/8°C"
    static BOTH: LazyLock<Regex> =
        LazyLock::new(|| pattern(format!(r"(Fahrenheit|Celsius){S}/{S}(minus|\d)")));
    static PAIR: LazyLock<Regex> = LazyLock::new(|| pattern(format!(r"\d{S}[FC]{S}/{S}$")));

    let scale = |c: &Captures, n: usize| c.get(n).and_then(|m| m.as_str().chars().next());
    let lone = |before: &str, after: &str| {
        (starts_a_number(before) || PAIR.is_match(before)) && !is_a_label(before, after)
    };
    let inside =
        |before: &str| before.ends_with(|c: char| c.is_ascii_digit() || matches!(c, '.' | ','));

    let text = text.replace('℉', "°F").replace('℃', "°C");
    let text = replace(&text, &RANGE, |c, before, after| {
        let bare = c[3].is_empty() && !c[0].contains('°');
        if !starts_a_number(before) || after_a_month(before) || bare && !lone(before, after) {
            return None;
        }
        let to = amount(&c[2]);
        let unit = degrees(&to, scale(c, 4));
        Some(format!("{} to {to} {unit}", amount(&c[1])))
    });
    let text = replace(&text, &ONE, |c, before, after| {
        if inside(before) || c.get(3).is_some() && !lone(before, after) {
            return None;
        }
        // the hyphen of "sub-20°F" is no minus
        let n = if starts_a_number(before) || before.ends_with('/') {
            amount(&c[1])
        } else {
            c[1].to_owned()
        };
        let unit = degrees(&n, scale(c, 2).or(scale(c, 3)));
        let gap = if after.starts_with(char::is_alphanumeric) {
            " " // "46°N"
        } else {
            ""
        };
        Some(format!("{n} {unit}{gap}"))
    });
    let text = replace(&text, &ABOUT, |c, before, after| {
        if c[2].is_empty() && is_a_label(before, after) {
            return None;
        }
        let unit = if &c[3] == "F" {
            "Fahrenheit"
        } else {
            "Celsius"
        };
        Some(format!("{} {unit}", &c[1]))
    });
    BOTH.replace_all(&text, "$1, $2").into_owned()
}

// -- times ---------------------------------------------------------------------------------

/// 0 to 59 in words.
fn words(n: u32) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 6] = ["", "", "twenty", "thirty", "forty", "fifty"];
    let (ten, one) = (n as usize / 10, n as usize % 10);
    match (ten, one) {
        (0 | 1, _) => ONES[n as usize].to_owned(),
        (_, 0) => TENS[ten].to_owned(),
        _ => format!("{}-{}", TENS[ten], ONES[one]),
    }
}

/// "7:05" as "seven oh five", and a full hour as "seven", "seven o'clock" or "nineteen hundred".
fn clock(hour: &str, minutes: Option<&str>, half_day: bool) -> String {
    let h: u32 = hour.parse().unwrap_or(0);
    let hour = words(h);
    match minutes.and_then(|m| m.parse().ok()) {
        None => hour,
        Some(0) if half_day => hour,
        Some(0) if h == 0 => "midnight".into(),
        Some(0) if h <= 12 => format!("{hour} o'clock"),
        Some(0) => format!("{hour} hundred"),
        Some(m @ 1..=9) => format!("{hour} oh {}", words(m)),
        Some(m) => format!("{hour} {}", words(m)),
    }
}

/// " AM" or " PM". The full stops of "p.m." would be read as the ends of sentences, so one stays
/// only where a sentence ends.
fn half_day(half: Option<regex::Match>, written: &str, after: &str) -> String {
    static GOES_ON: LazyLock<Regex> = LazyLock::new(|| {
        pattern(
            r"^\s+(?:[^A-Z\s]|[A-Z]{2,4}\b|(?:Eastern|Central|Mountain|Pacific|Greenwich|Mon|Tue|Wed|Thu|Fri|Sat|Sun|Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sep|Oct|Nov|Dec))"
                .into(),
        )
    });
    let Some(half) = half else {
        return String::new();
    };
    let half = half.as_str().to_uppercase();
    let ends = written.ends_with('.')
        && (after.trim().is_empty()
            || after.starts_with(char::is_whitespace) && !GOES_ON.is_match(after));
    format!(" {half}M{}", if ends { "." } else { "" })
}

/// The time zone right after a time, where its short name would be read as a word, and its
/// hours before or after UTC. Gives the words and how much of `after` they stand for.
fn zone(after: &str) -> (String, usize) {
    static ZONE: LazyLock<Regex> = LazyLock::new(|| {
        pattern(format!(
            r"^{S}(\(?)(?:(ET|CT|MT|PT)\b|(UTC|GMT){S}([-+\x{{2212}}]){S}(\d{{1,2}})(?::([0-5]\d))?\b)"
        ))
    });
    let Some(c) = ZONE.captures(after) else {
        return (String::new(), 0);
    };
    let words = match c.get(2).map(|z| z.as_str()) {
        Some("ET") => "Eastern Time".to_owned(),
        Some("CT") => "Central Time".to_owned(),
        Some("MT") => "Mountain Time".to_owned(),
        Some(_) => "Pacific Time".to_owned(),
        None => {
            let sign = if &c[4] == "+" { "plus" } else { "minus" };
            let minutes = c.get(6).map(|m| m.as_str());
            format!("{} {sign} {}", &c[3], clock(&c[5], minutes, true))
        }
    };
    (format!(" {}{words}", &c[1]), c[0].len())
}

/// Whether a number goes on in `after`, so that what was read of it is no time.
fn goes_on(after: &str, half_day: bool) -> bool {
    let mut next = after.chars();
    match next.next() {
        Some('/') => !half_day,
        Some('.' | ',') => next.next().is_some_and(|c| c.is_ascii_digit()),
        Some(c) => c.is_alphanumeric() || "_%°:".contains(c),
        None => false,
    }
}

fn times(text: &str) -> String {
    static TIME: LazyLock<Regex> = LazyLock::new(|| {
        pattern(format!(
            r"{CLOCK}(?::([0-5]\d))?(?:{S}{AM_PM})?(?:({S}[-\x{{2013}}]{S}){CLOCK}(?:{S}{AM_PM})?)?"
        ))
    });
    /// The time before in "7 PM ET/4 PM PT"
    static SLASH: LazyLock<Regex> = LazyLock::new(|| pattern(r"[A-Za-z.)]/$".into()));

    let mut out = String::with_capacity(text.len());
    let (mut done, mut at) = (0, 0);
    while let Some(c) = TIME.captures_at(text, at) {
        let Some(m) = c.get(0) else { break };
        let before = &text[..m.start()];
        let of = |n: usize| c.get(n).map(|m| m.as_str());
        let (first, last) = (c.get(4), c.get(8));
        let full = |end: usize, half: bool| !goes_on(&text[end..], half);
        let starts = starts_a_number(before) || SLASH.is_match(before);

        let range = c.get(5).filter(|_| {
            (last.is_some() || of(2).is_some() && of(7).is_some())
                && of(3).is_none()
                && full(m.end(), last.is_some())
                && !after_a_month(before)
        });
        // "7 PM - 20 people" is a time and then something else
        let end = match (range, c.get(5)) {
            (None, Some(dash)) => dash.start(),
            _ => m.end(),
        };
        let one = first.is_some() || of(2).is_some() && of(3).is_none();
        if !starts || range.is_none() && !(one && full(end, first.is_some())) {
            // on to what follows this number
            let rest = &text[end..];
            let skip = |c: char| !(c.is_alphanumeric() || ":.,/".contains(c));
            at = end + rest.find(skip).unwrap_or(rest.len());
            continue;
        }

        let half = first.is_some() || range.is_some() && last.is_some();
        let mut said = clock(&c[1], of(2), half);
        if let Some(s) = of(3).and_then(|s| s.parse().ok()) {
            said += &format!(" and {} second{}", words(s), if s == 1 { "" } else { "s" });
        }
        let (written, after) = (&text[m.start()..end], &text[end..]);
        if range.is_some() {
            said += &half_day(first, "", "");
            said += &format!(" to {}", clock(&c[6], of(7), last.is_some()));
            said += &half_day(last, written, after);
        } else {
            said += &half_day(first, written, after);
        }
        let (named, used) = zone(after);
        out.push_str(&text[done..m.start()]);
        out.push_str(&said);
        out.push_str(&named);
        done = end + used;
        at = done;
    }
    out.push_str(&text[done..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(cases: &[(&str, &str)]) {
        for (written, said) in cases {
            assert_eq!(spoken(written), *said, "{written}");
        }
    }

    #[test]
    fn a_temperature_is_said_in_degrees() {
        all(&[
            ("It's 46 F outside.", "It's 46 degrees Fahrenheit outside."),
            ("It's 46F.", "It's 46 degrees Fahrenheit."),
            ("46°F", "46 degrees Fahrenheit"),
            ("46 °F", "46 degrees Fahrenheit"),
            ("46° F", "46 degrees Fahrenheit"),
            ("46\u{202f}°F", "46 degrees Fahrenheit"),
            ("46℉ or 8℃", "46 degrees Fahrenheit or 8 degrees Celsius"),
            ("46 degrees F", "46 degrees Fahrenheit"),
            ("46 deg. C", "46 degrees Celsius"),
            ("It feels like 46°.", "It feels like 46 degrees."),
            (
                "98.6 F, 1,200°F",
                "98.6 degrees Fahrenheit, 1,200 degrees Fahrenheit",
            ),
            ("1°C, -1 C", "1 degree Celsius, minus 1 degree Celsius"),
            (
                "-5°C or −12 F",
                "minus 5 degrees Celsius or minus 12 degrees Fahrenheit",
            ),
            ("sub-20°F", "sub-20 degrees Fahrenheit"),
            ("46°F (8°C)", "46 degrees Fahrenheit (8 degrees Celsius)"),
            ("46°F/8°C", "46 degrees Fahrenheit, 8 degrees Celsius"),
            ("46F/8C", "46 degrees Fahrenheit, 8 degrees Celsius"),
            (
                "in the 40s F, mid-50s°F",
                "in the 40s Fahrenheit, mid-50s Fahrenheit",
            ),
            (
                "It's 46 F. Bring a coat.",
                "It's 46 degrees Fahrenheit. Bring a coat.",
            ),
        ]);
    }

    #[test]
    fn a_range_of_temperatures_has_a_to() {
        all(&[
            ("45-50°F", "45 to 50 degrees Fahrenheit"),
            ("45–50 F.", "45 to 50 degrees Fahrenheit."),
            ("45°F – 50°F", "45 to 50 degrees Fahrenheit"),
            ("45F-50F", "45 to 50 degrees Fahrenheit"),
            ("-5–3°C", "minus 5 to 3 degrees Celsius"),
            ("-10 to -5°C", "minus 10 to minus 5 degrees Celsius"),
            ("Dec 30 - 46°F", "Dec 30 - 46 degrees Fahrenheit"),
        ]);
    }

    #[test]
    fn another_f_or_c_is_left_alone() {
        for text in [
            "You are in seat 12C.",
            "Seats 12C and 14F are free.",
            "Room 46 F, gate 7C, section 8 C",
            "Six F-16s and 46 F-16s flew.",
            "He got 3 C's and 2 F grades.",
            "12 C. difficile cases",
            "Use 4 C batteries and 2 C flour.",
            "It has 5 C++ files and 3 C functions.",
            "0x46F, #46F, $46 F, B46F, 46Fx, 46 Feet, 46 Cats",
            "Vitamin C, plan F",
            "See Figure 3 C.",
        ] {
            assert_eq!(spoken(text), text);
        }
        assert_eq!(spoken("46°N, 7° W"), "46 degrees N, 7 degrees W");
    }

    #[test]
    fn a_time_is_said_as_people_say_it() {
        all(&[
            ("at 7:32 PM.", "at seven thirty-two PM."),
            ("7:32PM", "seven thirty-two PM"),
            ("7:05 am", "seven oh five AM"),
            ("7:00 PM, 7pm", "seven PM, seven PM"),
            ("at 7:32 p.m. today", "at seven thirty-two PM today"),
            ("It ends at 7 p.m.", "It ends at seven PM."),
            ("until 7 p.m. Then rest", "until seven PM. Then rest"),
            ("at 7 p.m. Friday", "at seven PM Friday"),
            ("19:30, 09:05", "nineteen thirty, nine oh five"),
            (
                "19:00, 09:00, 00:00",
                "nineteen hundred, nine o'clock, midnight",
            ),
            ("23:59", "twenty-three fifty-nine"),
            ("7:32:15 PM", "seven thirty-two and fifteen seconds PM"),
        ]);
    }

    #[test]
    fn a_range_of_times_has_a_to() {
        all(&[
            ("from 5-7 PM", "from five to seven PM"),
            ("5:30–7:00 PM", "five thirty to seven PM"),
            ("9 AM-5 PM", "nine AM to five PM"),
            ("9 a.m. – 5 p.m.", "nine AM to five PM."),
            ("19:00-21:30", "nineteen hundred to twenty-one thirty"),
            ("Dec 5 - 7 PM", "Dec 5 - seven PM"),
            ("7 PM - 20 people", "seven PM - 20 people"),
        ]);
    }

    #[test]
    fn a_time_zone_is_named() {
        all(&[
            ("7:32 PM ET", "seven thirty-two PM Eastern Time"),
            ("7 p.m. PT.", "seven PM Pacific Time."),
            ("7 PM (CT)", "seven PM (Central Time)"),
            (
                "7 PM ET/4 PM PT",
                "seven PM Eastern Time/four PM Pacific Time",
            ),
            ("7:32 PM EST", "seven thirty-two PM EST"),
            ("19:30 GMT+2", "nineteen thirty GMT plus two"),
            ("19:30 UTC-5", "nineteen thirty UTC minus five"),
            ("19:30 UTC+5:30", "nineteen thirty UTC plus five thirty"),
        ]);
    }

    #[test]
    fn other_numbers_are_left_alone() {
        for text in [
            "A 16:9 screen, 1:1000, 25:10, 3:75",
            "It scored 5-7, then 10–12.",
            "2026-12-30T19:38:52Z and 12/30",
            "It ran for 2:05:30.",
            "Call 555-7 or 10.5 AMPs, 7 amps",
            "1010 AM radio, 5 apples, $7 am",
            "no numbers",
        ] {
            assert_eq!(spoken(text), text);
        }
        // said once, the words stay the same
        let once = spoken("46°F at 7:32 PM ET");
        assert_eq!(spoken(&once), once);
    }
}
