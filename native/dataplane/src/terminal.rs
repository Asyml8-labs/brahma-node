// SPDX-License-Identifier: AGPL-3.0-only
//! What `brahma bot` and `brahma code` share: a yes-or-no question in the terminal, text that is
//! safe to print there, and the log of a run's steps.

use crate::bot::policy::Answer;
use serde_json::Value;
use std::io::Write as _;
use std::path::{Path, PathBuf};

fn answer(line: &str) -> Answer {
    match line.trim().chars().next() {
        Some('y' | 'Y') => Answer::Yes,
        Some('a' | 'A') => Answer::Always,
        _ => Answer::No,
    }
}

/// The user's answer to `question`. With no one to ask (no terminal) it is a no.
pub fn ask(question: &str) -> Answer {
    print!("{question}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    // the wait is not this thread's alone: Ctrl-C ends it
    let read = tokio::task::block_in_place(|| std::io::stdin().read_line(&mut line));
    read.map_or(Answer::No, |_| answer(&line))
}

/// `text` with every character that could move the cursor or reorder the line written out: what a
/// model or a repository says can't fake what the user sees.
pub fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let bidi = matches!(c, '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        if bidi || (c.is_control() && !matches!(c, '\n' | '\t')) {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    out
}

/// The steps of one run: <home>/<command>/runs/<UTC time>.jsonl, append-only, readable only by the
/// user.
pub struct Log(PathBuf);

impl Log {
    pub fn new(home: &Path, command: &str) -> Log {
        let t = time::OffsetDateTime::now_utc();
        let name = format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}-{:09}.jsonl",
            t.year(),
            u8::from(t.month()),
            t.day(),
            t.hour(),
            t.minute(),
            t.second(),
            t.nanosecond()
        );
        Log(home.join(command).join("runs").join(name))
    }

    pub fn add(&self, mut step: Value) -> std::io::Result<()> {
        step["t"] = ((crate::auth::now() * 1000.0).round() / 1000.0).into();
        if let Some(dir) = self.0.parent() {
            crate::auth::make_private_dir(dir)?;
        }
        let mut o = std::fs::OpenOptions::new();
        o.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        writeln!(o.open(&self.0)?, "{step}")
    }

    /// Say where the steps are, when there are any.
    pub fn say_where(&self) {
        if self.0.exists() {
            println!("(steps logged in {})", self.0.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_a_yes_is_one() {
        let got = ["y\n", "Yes", "a\n", "", "\n", "no", "ok"].map(answer);
        use Answer::{Always, No, Yes};
        assert_eq!(got, [Yes, Yes, Always, No, No, No, No]);
    }

    #[test]
    fn nothing_printed_moves_the_cursor() {
        let got = plain("é\ta\n\u{1b}[2Jx\r\u{202e}");
        assert_eq!(got, "é\ta\n\\u{1b}[2Jx\\u{d}\\u{202e}");
    }

    #[test]
    fn steps_are_logged_for_the_user_alone() {
        let home = tempfile::tempdir().unwrap();
        let log = Log::new(home.path(), "bot");
        log.add(json!({"step": 1})).unwrap();
        log.add(json!({"step": 2})).unwrap();
        assert!(log.0.starts_with(home.path().join("bot").join("runs")));
        let text = std::fs::read_to_string(&log.0).unwrap();
        let steps: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!((steps[0]["step"].clone(), steps.len()), (json!(1), 2));
        assert!(steps[1]["t"].as_f64().unwrap() > 1.7e9);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&log.0).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }
}
