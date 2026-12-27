// SPDX-License-Identifier: AGPL-3.0-only
//! The webcam. A thread keeps only the newest picture, in memory, so a read is never an old one,
//! and nothing is written to disk. Closing lets go of the device, which puts its light out.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::{jpeg, now, round, Result, Rgb};

/// A picture as a camera gives it. Most are never looked at, so it is only turned into colours
/// when someone asks.
pub enum Shot {
    Rgb(Rgb),
    Jpeg(Vec<u8>),
    /// Two pixels in four bytes: light, blue, light, red.
    Yuyv {
        width: usize,
        height: usize,
        stride: usize,
        bytes: Vec<u8>,
    },
    /// Four bytes a pixel, blue first, with no gaps between rows.
    Bgrx {
        width: usize,
        height: usize,
        bytes: Vec<u8>,
    },
}

/// Reads a JPEG.
pub type Decode = fn(&[u8]) -> Result<Rgb>;

impl Shot {
    fn picture(&self, decode: Decode) -> Result<Rgb> {
        match self {
            Shot::Rgb(img) => Ok(img.clone()),
            Shot::Jpeg(b) => decode(&jpeg::whole(b)),
            Shot::Yuyv {
                width,
                height,
                stride,
                bytes,
            } => {
                let mut rgb = Vec::with_capacity(width * height * 3);
                for row in bytes.chunks(*stride).take(*height) {
                    for p in row.chunks_exact(4).take(width / 2) {
                        let (b, r) = (p[1] as f32 - 128.0, p[3] as f32 - 128.0);
                        for y in [p[0], p[2]] {
                            let y = 1.164 * (y as f32 - 16.0);
                            let (red, blue) = (y + 1.596 * r, y + 2.017 * b);
                            let green = y - 0.392 * b - 0.813 * r;
                            rgb.extend(
                                [red, green, blue].map(|v| v.round().clamp(0.0, 255.0) as u8),
                            );
                        }
                    }
                }
                full(width / 2 * 2, *height, rgb)
            }
            Shot::Bgrx {
                width,
                height,
                bytes,
            } => {
                let rgb = bytes
                    .chunks_exact(4)
                    .flat_map(|p| [p[2], p[1], p[0]])
                    .collect();
                full(*width, *height, rgb)
            }
        }
    }
}

fn full(width: usize, height: usize, rgb: Vec<u8>) -> Result<Rgb> {
    if rgb.len() != width * height * 3 || rgb.is_empty() {
        return Err("The camera sent half a picture.".into());
    }
    Ok(Rgb { width, height, rgb })
}

/// Something that gives pictures: a webcam, or a stand-in in tests. Letting go of it closes it.
pub trait Source: Send {
    /// The next picture, or None when none came for a moment.
    fn next(&mut self) -> Result<Option<Shot>>;
}

/// Opens camera number `n` at about this size.
pub type Opener = Box<dyn Fn(usize, usize, usize) -> Result<Box<dyn Source>> + Send + Sync>;

pub const WIDTH: usize = 1280;
pub const HEIGHT: usize = 720;
/// The first pictures are often black; how long to wait for a real one.
const WARM_UP: Duration = Duration::from_secs(6);
/// No room is this dark: the lens is still closed.
const BLACK: f64 = 8.0 / 255.0;
/// A picture darker than this (0 to 1) may come from a camera still getting used to the light.
const DIM: f64 = 0.3;
/// A dim picture is taken as it is once it has not become brighter for this long.
const BRIGHTENING: f64 = 0.6;
/// How long closing waits for a camera that does not answer.
const LETTING_GO: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub struct Frame {
    pub img: Arc<Rgb>,
    /// Seconds since 1970.
    pub at: f64,
}

#[derive(Default)]
struct Newest {
    shot: Option<(Arc<Shot>, f64)>,
    /// The reader stops when this no longer is the number it was given.
    turn: u64,
    /// When the camera opened; None while it is closed.
    since: Option<f64>,
    /// Why the reader ended by itself.
    ended: Option<String>,
}

#[derive(Default)]
struct Shared {
    newest: Mutex<Newest>,
    came: Condvar,
    /// The picture last asked for: asking twice between two shots reads it once.
    last: Mutex<Option<Frame>>,
}

pub struct Camera {
    opener: Opener,
    number: usize,
    shared: Arc<Shared>,
    reader: Mutex<Option<JoinHandle<()>>>,
    decode: Decode,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The mean brightness, 0 to 1.
fn light(img: &Rgb) -> f64 {
    let sum: u64 = img.rgb.iter().map(|&v| v as u64).sum();
    sum as f64 / (img.rgb.len().max(1) * 255) as f64
}

/// Tells a dark room from a camera that has just opened: its first pictures are black, then grow brighter.
#[derive(Default)]
struct Exposure {
    /// The brightest so far, and when it came.
    best: Option<(f64, f64)>,
}

impl Exposure {
    /// Whether a picture this bright, taken at `at`, is as good as it gets.
    fn settled(&mut self, light: f64, at: f64) -> bool {
        if light >= DIM {
            return true;
        }
        match self.best {
            _ if light <= BLACK => false,
            Some((best, since)) if light <= best * 1.03 => at - since >= BRIGHTENING,
            _ => {
                self.best = Some((light, at));
                false
            }
        }
    }
}

impl Camera {
    pub fn new(number: usize, opener: Opener, decode: Decode) -> Camera {
        Camera {
            opener,
            number,
            shared: Arc::default(),
            reader: Mutex::default(),
            decode,
        }
    }

    pub fn is_open(&self) -> bool {
        lock(&self.shared.newest).since.is_some()
    }

    /// Opens the camera and waits for its first good picture.
    pub fn open(&self) -> Result<()> {
        let mut held = lock(&self.reader);
        if self.is_open() {
            return Ok(());
        }
        let source = (self.opener)(self.number, WIDTH, HEIGHT)?;
        let turn = {
            let mut n = lock(&self.shared.newest);
            *n = Newest {
                turn: n.turn + 1,
                since: Some(now()),
                ..Newest::default()
            };
            n.turn
        };
        let shared = self.shared.clone();
        let run = move || shared.keep_newest(source, turn);
        match std::thread::Builder::new()
            .name("brahma-camera".into())
            .spawn(run)
        {
            Ok(reader) => *held = Some(reader),
            Err(e) => {
                self.shut(&mut held);
                return Err(format!("could not start the camera: {e}"));
            }
        }
        let end = Instant::now() + WARM_UP;
        let (mut after, mut got, mut exposure) = (0.0, None, Exposure::default());
        while let Some((shot, at)) = self.shared.after(after, end)? {
            let img = shot.picture(self.decode);
            if img.as_ref().is_ok_and(|i| exposure.settled(light(i), at)) {
                return Ok(());
            }
            (after, got) = (at, Some(img.map(drop)));
            if Instant::now() >= end {
                break;
            }
        }
        got.unwrap_or_else(|| {
            self.shut(&mut held);
            Err("The camera opened but produced no frames. Is another app using it?".into())
        })
    }

    /// Also ends an opening that is still waiting for its first picture.
    pub fn close(&self) {
        self.end();
        self.shut(&mut lock(&self.reader));
    }

    /// Tells the reader to stop, and forgets its pictures.
    fn end(&self) {
        {
            let mut n = lock(&self.shared.newest);
            *n = Newest {
                turn: n.turn + 1,
                ..Newest::default()
            };
        }
        self.shared.came.notify_all();
        *lock(&self.shared.last) = None;
    }

    fn shut(&self, held: &mut Option<JoinHandle<()>>) {
        self.end();
        let Some(reader) = held.take() else { return };
        let end = Instant::now() + LETTING_GO;
        while !reader.is_finished() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        if reader.is_finished() {
            let _ = reader.join();
        }
    }

    /// The newest picture, waiting up to `wait` for one taken after `after`. Opens the camera.
    pub fn read(&self, after: f64, wait: Duration) -> Result<Frame> {
        if !self.is_open() {
            self.open()?;
        }
        let shot = self.shared.after(after, Instant::now() + wait)?;
        let (shot, at) = shot.ok_or("No frame available from the camera.")?;
        let mut last = lock(&self.shared.last);
        if let Some(f) = last.as_ref().filter(|f| f.at == at) {
            return Ok(f.clone());
        }
        let frame = Frame {
            img: Arc::new(shot.picture(self.decode)?),
            at,
        };
        if self.is_open() {
            *last = Some(frame.clone());
        }
        Ok(frame)
    }

    pub fn status(&self) -> Value {
        let (since, at) = {
            let n = lock(&self.shared.newest);
            (n.since, n.shot.as_ref().map(|s| s.1))
        };
        json!({
            "open": since.is_some(),
            "camera_index": self.number,
            "resolution": lock(&self.shared.last).as_ref().map(|f| [f.img.width, f.img.height]),
            "seconds_since_last_frame": at.map(|t| round(now() - t, 2)),
            "open_s": since.map(|s| round(now() - s, 1)),
        })
    }
}

impl Shared {
    fn keep_newest(&self, mut source: Box<dyn Source>, turn: u64) {
        loop {
            let got = source.next();
            let mut n = lock(&self.newest);
            if n.turn != turn {
                return;
            }
            match got {
                Ok(Some(shot)) => n.shot = Some((Arc::new(shot), now())),
                Ok(None) => continue,
                Err(e) => {
                    *n = Newest {
                        turn,
                        ended: Some(e),
                        ..Newest::default()
                    }
                }
            }
            self.came.notify_all();
            if n.ended.is_some() {
                drop(n);
                *lock(&self.last) = None;
                return;
            }
        }
    }

    /// The newest shot once it is later than `after`; at `end`, whatever there is.
    fn after(&self, after: f64, end: Instant) -> Result<Option<(Arc<Shot>, f64)>> {
        let mut n = lock(&self.newest);
        loop {
            if let Some(why) = &n.ended {
                return Err(why.clone());
            }
            if n.since.is_none() {
                return Err("The camera was closed.".into());
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || n.shot.as_ref().is_some_and(|s| s.1 > after) {
                return Ok(n.shot.clone());
            }
            n = self
                .came
                .wait_timeout(n, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// When a camera giving these brightnesses, ten a second, is taken as ready.
    fn ready(lights: impl IntoIterator<Item = f64>) -> Option<usize> {
        let mut e = Exposure::default();
        (0..)
            .zip(lights)
            .find_map(|(i, l)| e.settled(l, i as f64 / 10.0).then_some(i))
    }

    #[test]
    fn a_camera_getting_used_to_the_light_is_waited_for() {
        assert_eq!(
            ready([0.0, 0.0, 0.05, 0.08, 0.08, 0.15, 0.25, 0.4, 0.45]),
            Some(7)
        );
        assert_eq!(ready([0.5]), Some(0), "a bright picture is taken at once");
        // a room that stays dim: six pictures after the last that was brighter
        let dim = [0.05, 0.1, 0.14].into_iter().chain([0.141; 20]);
        assert_eq!(ready(dim), Some(8));
        assert_eq!(ready([0.01; 50]), None, "black is no picture");
    }
}
