// SPDX-License-Identifier: AGPL-3.0-only
//! The golden egg, Brahma's mark, its six blades turning: brahma/banner.py's frames (tests/test_banner.py
//! checks that they match).

use super::screen::{Screen, GOLD, GREEN};

pub const WIDTH: usize = 30;
pub const HEIGHT: usize = 14;
pub const CAPTION: &str = "AI that runs on the devices you already have.";

/// Rows and columns of the flower's green center.
const CENTER: (std::ops::Range<usize>, std::ops::Range<usize>) = (7..9, 13..17);

/// One sixth of a turn.
#[rustfmt::skip]
pub const FRAMES: [[&str; HEIGHT]; 6] = [
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O      qp_      ___    O("#,
        r#" )O       @@@@, _@@@@      O("#,
        r#" O\       "@@@@d@@@@"      /O"#,
        r#"_O   q@@@@@P q@@p q@@qp_    O_"#,
        r#"`O   `"@@@@L @@@P q@@@@@@   O`"#,
        r#" O(      _@@@@pq@@@,       )O"#,
        r#" `O(     @@@@P J@@@@      )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O       q@p_           O("#,
        r#" )O        @@@@p _q@@@L    O("#,
        r#" O\  ______"@@@Pd@@@@P     /O"#,
        r#"_O   "@@@@@P q@@p @(__      O_"#,
        r#"`O     `"""p @@@P q@@@@@_   O`"#,
        r#" O(     q@@@@pqq@@/""P"""  )O"#,
        r#" `O(   q@@@P" d@@@@       )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O        _@@p          O("#,
        r#" )O         @@@@p  ____,   O("#,
        r#" O\  J@@@@@pJ@@@b@@@@@@`   /O"#,
        r#"_O    `@@@@P q@@p @@P`      O_"#,
        r#"`O      _q@p @@@P q@@@p_    O`"#,
        r#" O(    q@@@@@qqq@@@@@@@@,  )O"#,
        r#" `O(  "PP""` d@@@@        )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O          q@@         O("#,
        r#" )O   _____  q@@@p         O("#,
        r#" O\   `@@@@@p@@@@Lq@@@@@L  /O"#,
        r#"_O      "@@P q@@p @@@@"     O_"#,
        r#"`O     _q@@p @@@P q@p_      O`"#,
        r#" O(  _@@@@@@%@qqp@@@@@@_   )O"#,
        r#" `O(        d@@@@  """P"  )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O           _@@,       O("#,
        r#" )O    J@@p__ q@@@p        O("#,
        r#" O\     @@@@@b@@@@__qqp__  /O"#,
        r#"_O       _@P q@@p @@@@@@"   O_"#,
        r#"`O   _q@@@@p @@@P q@"`      O`"#,
        r#" O(  ""PPP""@@qpq@@@@p     )O"#,
        r#" `O(       q@@@P "P@@@L   )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
    [
        r#"         _oOOOOOOOOo_"#,
        r#"      _OO"          "OO_"#,
        r#"    _O"                "O_"#,
        r#"   )O`                  `O("#,
        r#"  )O     __      _qp      O("#,
        r#" )O     `@@@@_ q@@@@       O("#,
        r#" O\      J@@@@P@@@@"       /O"#,
        r#"_O    __qq@P q@@p @@@@@@p   O_"#,
        r#"`O   @@@@@@p @@@P J@@PP"    O`"#,
        r#" O(     ``_@@@pq@@@@,      )O"#,
        r#" `O(      @@@@P "@@@@_    )O`"#,
        r#"   "O(_                _)O""#,
        r#"      "OOo(________)oOO""#,
        r#"           `'""""'`"#,
    ],
];

pub fn draw(s: &mut Screen, x: usize, y: usize, frame: usize) {
    for (r, row) in FRAMES[frame % FRAMES.len()].iter().enumerate() {
        s.text(x, y + r, s.w, row, GOLD);
        if CENTER.0.contains(&r) {
            let center = row.get(CENTER.1).unwrap_or("");
            s.text(x + CENTER.1.start, y + r, s.w, center, GREEN);
        }
    }
}
