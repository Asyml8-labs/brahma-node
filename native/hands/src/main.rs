// SPDX-License-Identifier: AGPL-3.0-only
//! brahma-hands: one JSON request a line on stdin, one reply a line on stdout (lib.rs has the format).
//! It ends when stdin closes. Stop kills it.

use std::io::{BufRead as _, Write as _};

fn main() {
    let mut hands = brahma_hands::Hands::new(brahma_hands::screen::Screen);
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { return };
        if line.trim().is_empty() {
            continue;
        }
        let reply = hands.answer(&line);
        if writeln!(out, "{reply}").and_then(|()| out.flush()).is_err() {
            return;
        }
    }
}
