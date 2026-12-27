// SPDX-License-Identifier: AGPL-3.0-only
//! Runs a page's drawing instructions far enough to know which text stands where.

use std::rc::Rc;

use lopdf::{Dictionary, Document, Object};

use super::fonts::Font;
use super::layout::{Layout, Run};
use super::lexer::{Lexer, Token};
use super::{find, get, Fonts, Work, MAX_CONTENT, MAX_FORMS};

/// Saved graphics states. Deeper ones are counted, not kept.
const MAX_STATES: usize = 512;
/// Operands kept for one instruction; a `TJ` list is the only long one.
const MAX_OPERANDS: usize = 100_000;

/// `[a b c d e f]`: x' = ax + cy + e, y' = bx + dy + f.
type Matrix = [f64; 6];

/// Width at size 1 from which a glyph without a character reads as a space.
const BLANK: f64 = 0.1;

const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// First `a`, then `b`.
fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

#[derive(Clone)]
struct State {
    ctm: Matrix,
    font: Option<Rc<Font>>,
    size: f64,
    char_space: f64,
    word_space: f64,
    /// Horizontal scale, 1 for 100%.
    scale: f64,
    leading: f64,
    rise: f64,
}

pub struct Reader<'a> {
    pub doc: &'a Document,
    pub fonts: &'a mut Fonts,
    pub work: &'a mut Work,
    pub layout: Layout,
    /// Reading stops once the page has this many characters.
    pub max_chars: usize,
    /// Forms being drawn, so that one cannot draw itself.
    pub active: Vec<*const Dictionary>,
}

/// The last `N` numbers before an operator.
fn numbers<const N: usize>(args: &[Token]) -> Option<[f64; N]> {
    let args = &args[args.len().checked_sub(N)?..];
    let mut out = [0.0; N];
    for (slot, arg) in out.iter_mut().zip(args) {
        let Token::Num(n) = arg else { return None };
        *slot = *n;
    }
    Some(out)
}

impl Reader<'_> {
    fn stopped(&self) -> bool {
        self.work.spent() || self.layout.chars() > self.max_chars
    }

    pub fn page(&mut self, content: &[u8], resources: Option<&Dictionary>) {
        let state = State {
            ctm: IDENTITY,
            font: None,
            size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            scale: 1.0,
            leading: 0.0,
            rise: 0.0,
        };
        self.run(content, resources, state);
    }

    fn run(&mut self, content: &[u8], resources: Option<&Dictionary>, mut state: State) {
        let mut saved: Vec<State> = Vec::new();
        let mut unsaved = 0usize;
        let (mut tm, mut line) = (IDENTITY, IDENTITY);
        let mut args: Vec<Token> = Vec::new();
        let mut lexer = Lexer::new(content);
        while let Some(token) = lexer.next() {
            let Token::Word(word) = token else {
                if args.len() < MAX_OPERANDS {
                    args.push(token);
                }
                continue;
            };
            match word {
                b"q" if saved.len() < MAX_STATES => saved.push(state.clone()),
                b"q" => unsaved += 1,
                b"Q" if unsaved > 0 => unsaved -= 1,
                b"Q" => state = saved.pop().unwrap_or(state),
                b"cm" => {
                    if let Some(m) = numbers::<6>(&args) {
                        state.ctm = mul(&m, &state.ctm);
                    }
                }
                b"BT" => (tm, line) = (IDENTITY, IDENTITY),
                b"Tm" => {
                    if let Some(m) = numbers::<6>(&args) {
                        (tm, line) = (m, m);
                    }
                }
                b"Td" | b"TD" | b"T*" | b"'" | b"\"" => {
                    let step = match word {
                        b"Td" | b"TD" => numbers::<2>(&args).unwrap_or_default(),
                        _ => [0.0, -state.leading],
                    };
                    if word == b"TD" {
                        state.leading = -step[1];
                    }
                    line = mul(&[1.0, 0.0, 0.0, 1.0, step[0], step[1]], &line);
                    tm = line;
                    if let (b"\"", Some(string)) = (word, args.len().checked_sub(1)) {
                        if let Some([word_space, char_space]) = numbers(&args[..string]) {
                            (state.word_space, state.char_space) = (word_space, char_space);
                        }
                    }
                    if matches!(word, b"'" | b"\"") {
                        self.show(&args, &state, &mut tm);
                    }
                }
                b"Tj" | b"TJ" => self.show(&args, &state, &mut tm),
                b"Tf" => {
                    if let [.., Token::Name(name), Token::Num(size)] = &args[..] {
                        state.size = *size;
                        let font = resources
                            .and_then(|r| find(self.doc, find(self.doc, r, b"Font")?, name));
                        state.font = font.map(|f| self.fonts.get(self.doc, f, self.work));
                    }
                }
                b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Ts" => {
                    if let Some([n]) = numbers(&args) {
                        match word {
                            b"Tc" => state.char_space = n,
                            b"Tw" => state.word_space = n,
                            b"Tz" => state.scale = n / 100.0,
                            b"TL" => state.leading = n,
                            _ => state.rise = n,
                        }
                    }
                }
                b"Do" => {
                    if let Some(Token::Name(name)) = args.last() {
                        self.form(name, resources, &state);
                    }
                }
                b"BI" if lexer.inline_image().is_none() => return,
                _ => {}
            }
            args.clear();
            if self.stopped() {
                return;
            }
        }
    }

    fn form(&mut self, name: &[u8], resources: Option<&Dictionary>, state: &State) {
        let doc = self.doc;
        let Some(Ok(form)) = resources
            .and_then(|r| get(doc, find(doc, r, b"XObject")?, name))
            .map(Object::as_stream)
        else {
            return;
        };
        let subtype = get(doc, &form.dict, b"Subtype").and_then(|s| s.as_name().ok());
        let id: *const Dictionary = &form.dict;
        if subtype != Some(b"Form") || self.active.len() >= MAX_FORMS || self.active.contains(&id) {
            return;
        }
        let Some(content) = self.work.unpack(form, MAX_CONTENT) else {
            return;
        };
        let mut state = state.clone();
        if let Some(matrix) = super::numbers::<6>(doc, &form.dict, b"Matrix") {
            state.ctm = mul(&matrix, &state.ctm);
        }
        self.active.push(id);
        // Old files leave out a form's resources and mean the page's.
        let own = find(doc, &form.dict, b"Resources").or(resources);
        self.run(&content, own, state);
        self.active.pop();
    }

    fn show(&mut self, args: &[Token], state: &State, tm: &mut Matrix) {
        let Some(font) = &state.font else { return };
        for arg in args {
            match arg {
                Token::Num(n) => {
                    let shift = -n / 1000.0 * state.size;
                    *tm = mul(&advance(font, state, shift), tm);
                }
                Token::Str(bytes) => {
                    self.work.spend(8 * bytes.len());
                    let run = string(font, state, tm, bytes);
                    self.layout.add(&run);
                    if self.stopped() {
                        return;
                    }
                }
                _ => {}
            }
        }
    }
}

/// The pen's move by `distance`, down for vertical writing.
fn advance(font: &Font, state: &State, distance: f64) -> Matrix {
    match font.vertical {
        true => [1.0, 0.0, 0.0, 1.0, 0.0, distance],
        false => [1.0, 0.0, 0.0, 1.0, distance * state.scale, 0.0],
    }
}

/// Reads one string and moves the pen past it.
fn string(font: &Font, state: &State, tm: &mut Matrix, bytes: &[u8]) -> Run {
    let shape = [
        state.size * state.scale,
        0.0,
        0.0,
        state.size,
        0.0,
        state.rise,
    ];
    let on_page = |tm: &Matrix| mul(&shape, &mul(tm, &state.ctm));
    let m = on_page(tm);
    let (across, up) = (m[0].hypot(m[1]), m[2].hypot(m[3]));
    // The direction comes from the glyphs, so a negative font size with a flipped matrix is upright.
    let direction = match font.vertical {
        false if across > 0.0 => (m[0] / across, m[1] / across),
        true if up > 0.0 => (-m[2] / up, -m[3] / up),
        _ => (1.0, 0.0),
    };
    let along = |m: &Matrix| m[4] * direction.0 + m[5] * direction.1;
    let mut run = Run {
        start: (m[4], m[5]),
        direction,
        size: if font.vertical { across } else { up },
        space: if font.vertical {
            0.0
        } else {
            font.space * across
        },
        ..Run::default()
    };
    let mut left = along(&m);
    let mut rest = bytes;
    while !rest.is_empty() {
        let from = run.text.len();
        let glyph = font.next(rest, &mut run.text);
        // Often it is the space that a subset font has no name for.
        if run.text.len() == from && glyph.width > BLANK && !run.text.ends_with(' ') {
            run.text.push(' ');
        }
        rest = &rest[glyph.len..];
        let spacing = state.char_space
            + if glyph.word_space {
                state.word_space
            } else {
                0.0
            };
        let move_by = match font.vertical {
            true => spacing - state.size,
            false => glyph.width * state.size + spacing,
        };
        *tm = mul(&advance(font, state, move_by), tm);
        let right = along(&on_page(tm));
        if run.text.len() > from {
            run.glyphs.push((run.text.len(), left, right));
        }
        left = right;
    }
    let m = on_page(tm);
    run.end = (m[4], m[5]);
    run
}
