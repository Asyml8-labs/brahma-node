// SPDX-License-Identifier: AGPL-3.0-only
//! What hands say: shapes read from one picture (counting fingers, an OK sign, a pinch), and
//! movements read from the last second and a half (a wave, a swipe, a push).
//!
//! Swipes are named from the user's side: their left and right as they face the camera, the
//! opposite of the picture's.

use std::collections::{BTreeMap, VecDeque};

use crate::people::Hand;
use crate::round;
use crate::scene::position;

const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "pinky"];

/// A hand in the picture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    /// The person's own hand.
    pub hand: &'static str,
    pub gesture: Option<&'static str>,
    /// How sure the model is, when the gesture is its own reading.
    pub confidence: Option<f64>,
    pub fingers: Vec<&'static str>,
    pub bounds: [f64; 4],
    /// The 21 joints, 0 to 1 of the picture.
    pub joints: Vec<[f64; 2]>,
}

impl Shape {
    pub fn index_tip(&self) -> [f64; 2] {
        self.joints.get(8).copied().unwrap_or([-1.0, -1.0])
    }

    /// Where a pointing finger points, as a direction one long.
    pub fn direction(&self) -> Option<[f64; 2]> {
        if self.gesture != Some("pointing") {
            return None;
        }
        let (tip, knuckle) = (self.joints.get(8)?, self.joints.get(5)?);
        let d = [tip[0] - knuckle[0], tip[1] - knuckle[1]];
        let n = d[0].hypot(d[1]);
        let unit = |v: f64| if n > 1e-6 { round(v / n, 3) } else { 0.0 };
        Some(d.map(unit))
    }

    pub fn read(h: &Hand, mirrored: bool) -> Shape {
        let p: Vec<[f64; 2]> = h.points.iter().map(|p| [p.x as f64, p.y as f64]).collect();
        let named = match h.gesture.0 {
            "Thumb_Up" => Some("thumbs_up"),
            "Thumb_Down" => Some("thumbs_down"),
            "Open_Palm" => Some("open_palm"),
            "Closed_Fist" => Some("fist"),
            "Pointing_Up" => Some("pointing"),
            "Victory" => Some("peace_sign"),
            "ILoveYou" => Some("i_love_you_sign"),
            _ => None,
        };
        let up = extended(&p);
        let gesture = classify(&p, up, named);
        let end = |c: usize, low: bool| {
            let v = p.iter().map(|p| p[c]);
            let v = if low {
                v.fold(1.0, f64::min)
            } else {
                v.fold(0.0, f64::max)
            };
            round(v.clamp(0.0, 1.0), 4)
        };
        let fingers = FINGERS.iter().zip(up).filter(|(_, up)| *up);
        Shape {
            hand: if h.right != mirrored { "right" } else { "left" },
            gesture,
            confidence: (gesture == named).then(|| round(h.gesture.1 as f64, 3)),
            fingers: fingers.map(|(n, _)| *n).collect(),
            bounds: [end(0, true), end(1, true), end(0, false), end(1, false)],
            joints: p.iter().map(|p| p.map(|v| round(v, 4))).collect(),
        }
    }
}

fn apart(p: &[[f64; 2]], a: usize, b: usize) -> f64 {
    (p[a][0] - p[b][0]).hypot(p[a][1] - p[b][1])
}

/// Which fingers are stretched out, thumb first.
fn extended(p: &[[f64; 2]]) -> [bool; 5] {
    let d = |a, b| apart(p, a, b);
    let palm = d(0, 9) + 1e-6;
    let finger =
        |tip, middle, base| d(tip, 0) > d(middle, 0) * 1.15 && d(tip, base) > d(middle, base) * 1.3;
    // a thumb is out when its tip is well away from the palm and the index knuckle
    let thumb = d(4, 9) > palm * 0.75 && d(4, 5) > palm * 0.45 && d(4, 17) > d(3, 17);
    let [index, middle, ring, pinky] = [
        finger(8, 6, 5),
        finger(12, 10, 9),
        finger(16, 14, 13),
        finger(20, 18, 17),
    ];
    [thumb, index, middle, ring, pinky]
}

/// The model's reading, corrected and completed by where the fingers are.
fn classify(p: &[[f64; 2]], up: [bool; 5], named: Option<&'static str>) -> Option<&'static str> {
    let [thumb, index, middle, ring, pinky] = up;
    let touching = apart(p, 4, 8) < (apart(p, 0, 9) + 1e-6) * 0.3;
    let down = !(middle || ring);
    if touching && middle && ring && pinky {
        return Some("ok_sign");
    }
    if touching && matches!(named, None | Some("fist" | "pointing")) {
        return Some("pinch");
    }
    if thumb && pinky && !index && down {
        return Some("call_me");
    }
    if index && pinky && down {
        return Some(if thumb { "i_love_you_sign" } else { "rock_on" });
    }
    named.or(match up {
        [_, true, false, false, false] => Some("pointing"),
        [_, true, true, false, false] => Some("peace_sign"),
        [false, false, false, false, false] => Some("fist"),
        [true, true, true, true, true] => Some("open_palm"),
        _ => None,
    })
}

/// A gesture that was held or made.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    pub hand: &'static str,
    pub gesture: &'static str,
    /// A movement, not a held shape.
    pub motion: bool,
    pub position: String,
}

struct Sample {
    t: f64,
    x: f64,
    y: f64,
    size: f64,
    fingers: usize,
}

#[derive(Default)]
struct Track {
    samples: VecDeque<Sample>,
    held: Option<&'static str>,
    since: f64,
    told: Option<&'static str>,
    quiet_until: f64,
}

/// Turns hands seen picture after picture into gestures, each told once.
#[derive(Default)]
pub struct Tracker {
    hands: BTreeMap<&'static str, Track>,
}

/// A shape held this long is told.
const HOLD: f64 = 0.35;

impl Tracker {
    pub fn update(&mut self, hands: &[Shape], t: f64) -> Vec<Made> {
        let mut out = Vec::new();
        for h in hands {
            let b = h.bounds;
            let track = self.hands.entry(h.hand).or_default();
            track.samples.push_back(Sample {
                t,
                x: (b[0] + b[2]) / 2.0,
                y: (b[1] + b[3]) / 2.0,
                size: (b[2] - b[0]).max(b[3] - b[1]),
                fingers: h.fingers.len(),
            });
            while track.samples.len() > 90 {
                track.samples.pop_front();
            }
            let made = |gesture, motion| Made {
                hand: h.hand,
                gesture,
                motion,
                position: position(&b),
            };
            out.extend(track.shape(h.gesture, t).map(|g| made(g, false)));
            out.extend(track.movement(t).map(|g| made(g, true)));
        }
        // a hand that left the picture starts afresh
        let here = |hand: &str| hands.iter().any(|h| h.hand == hand);
        self.hands.retain(|hand, track| {
            here(hand) || track.samples.back().map_or(true, |s| t - s.t <= 0.5)
        });
        out
    }
}

impl Track {
    fn shape(&mut self, g: Option<&'static str>, t: f64) -> Option<&'static str> {
        if g != self.held {
            (self.held, self.since, self.told) = (g, t, None);
            return None;
        }
        if g.is_none() || self.told == g || t - self.since < HOLD {
            return None;
        }
        self.told = g;
        g
    }

    fn movement(&mut self, t: f64) -> Option<&'static str> {
        if t < self.quiet_until {
            return None;
        }
        let recent = |within: f64| self.samples.iter().filter(move |s| t - s.t <= within);
        let n = recent(1.5).count();
        if n < 5 {
            return None;
        }
        // a wave: an open hand that turns back at least three times
        let open = recent(1.5).filter(|s| s.fingers >= 4).count();
        let (low, high) = recent(1.5).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), s| {
            (l.min(s.x), h.max(s.x))
        });
        if open as f64 / n as f64 > 0.6 && high - low > 0.06 {
            let steps = recent(1.5).zip(recent(1.5).skip(1)).map(|(a, b)| b.x - a.x);
            let ways: Vec<bool> = steps.filter(|d| d.abs() > 0.004).map(|d| d > 0.0).collect();
            if ways.windows(2).filter(|w| w[0] != w[1]).count() >= 3 {
                self.quiet_until = t + 1.5;
                self.samples.clear();
                return Some("wave");
            }
        }
        // a swipe, push or pull: a large, quick change
        let lately = recent(0.6).count();
        let (a, b) = (recent(0.6).next()?, self.samples.back()?);
        if lately < 3 {
            return None;
        }
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let gesture = if dx.abs() > 0.22 && dx.abs() > 2.0 * dy.abs() {
            // the picture's left is the user's right
            if dx < 0.0 {
                "swipe_right"
            } else {
                "swipe_left"
            }
        } else if dy.abs() > 0.22 && dy.abs() > 2.0 * dx.abs() {
            if dy > 0.0 {
                "swipe_down"
            } else {
                "swipe_up"
            }
        } else if a.size > 0.0 && dx.abs() < 0.1 && dy.abs() < 0.1 && b.size / a.size > 1.45 {
            "push"
        } else if a.size > 0.0 && dx.abs() < 0.1 && dy.abs() < 0.1 && b.size / a.size < 0.68 {
            "pull"
        } else {
            return None;
        };
        self.quiet_until = t + 0.8;
        self.samples.clear();
        (self.held, self.told) = (None, None);
        Some(gesture)
    }
}
