// SPDX-License-Identifier: AGPL-3.0-only
//! strftime for `strftime_now`, in the C locale Python's datetime uses on a server.

use std::fmt::Write as _;

use super::Clock;
use crate::{err, Result};

const DAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Days since 1970-01-01 of a proleptic Gregorian date.
pub(crate) fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// (year, month, day) of a day count since 1970-01-01.
pub(crate) fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub(crate) fn format(c: &Clock, fmt: &str) -> Result<String> {
    if !(1..=12).contains(&c.month)
        || !(1..=31).contains(&c.day)
        || c.hour > 23
        || c.minute > 59
        || c.second > 61
    {
        return Err(err("strftime_now: the clock holds an invalid date or time"));
    }
    let y = c.year as i64;
    let days = days_from_civil(y, c.month, c.day);
    let weekday = (days + 3).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let yday = days - days_from_civil(y, 1, 1) + 1;
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(ch) = it.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(f) = it.next() else {
            out.push('%');
            break;
        };
        let _ = match f {
            'a' => write!(out, "{}", &DAYS[weekday][..3]),
            'A' => write!(out, "{}", DAYS[weekday]),
            'b' | 'h' => write!(out, "{}", &MONTHS[c.month as usize - 1][..3]),
            'B' => write!(out, "{}", MONTHS[c.month as usize - 1]),
            'd' => write!(out, "{:02}", c.day),
            'e' => write!(out, "{:2}", c.day),
            'j' => write!(out, "{:03}", yday),
            'm' => write!(out, "{:02}", c.month),
            'y' => write!(out, "{:02}", y.rem_euclid(100)),
            'Y' => write!(out, "{}", y),
            'H' => write!(out, "{:02}", c.hour),
            'I' => write!(
                out,
                "{:02}",
                if c.hour % 12 == 0 { 12 } else { c.hour % 12 }
            ),
            'M' => write!(out, "{:02}", c.minute),
            'S' => write!(out, "{:02}", c.second),
            'p' => write!(out, "{}", if c.hour < 12 { "AM" } else { "PM" }),
            '%' => write!(out, "%"),
            other => {
                return Err(err(format!(
                    "strftime_now: the format %{} is not supported",
                    other
                )))
            }
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        let c = Clock {
            year: 2026,
            month: 3,
            day: 5,
            hour: 14,
            minute: 7,
            second: 9,
        };
        assert_eq!(format(&c, "%Y-%m-%d").unwrap(), "2026-03-05");
        assert_eq!(format(&c, "%d %b %Y").unwrap(), "05 Mar 2026");
        assert_eq!(
            format(&c, "%A %a %B %e %j %I:%M:%S %p %y %%").unwrap(),
            "Thursday Thu March  5 064 02:07:09 PM 26 %"
        );
        assert!(format(&c, "%Z").is_err());
        for d in [-1000, 0, 365, 20000, 100000] {
            let (y, m, dd) = civil_from_days(d);
            assert_eq!(days_from_civil(y, m, dd), d);
        }
    }
}
