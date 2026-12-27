// SPDX-License-Identifier: AGPL-3.0-only
//! What Brahma's camera sees (docs/vision.md), on ONNX models run by brahma-onnx.

pub mod camera;
pub mod depth;
pub mod eyes;
pub mod find;
pub mod gestures;
mod gpu;
pub mod jpeg;
pub mod models;
pub mod objects;
pub mod ocr;
pub mod onnx;
pub mod people;
mod resize;
pub mod scene;
pub mod tflite;
mod warp;
pub mod watch;
pub mod webcam;

pub use brahma_engine::image::Rgb;

/// Why a model gave no answer, in words for the user.
pub type Result<T> = std::result::Result<T, String>;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

fn said(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// `v` to `places` decimals.
fn round(v: f64, places: usize) -> f64 {
    format!("{v:.places$}").parse().unwrap_or(v)
}

/// Local time, as strftime writes it. Knows %Y %m %d %H %M %S.
fn clock(at: f64, format: &str) -> String {
    let t = at as libc::time_t;
    // SAFETY: tm is plain numbers, so zeroes are a valid one; both calls only write the one we own.
    let tm = unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        #[cfg(unix)]
        libc::localtime_r(&t, &mut tm);
        #[cfg(windows)]
        libc::localtime_s(&mut tm, &t);
        tm
    };
    let two = |v: i32| format!("{v:02}");
    format
        .replace("%Y", &(tm.tm_year + 1900).to_string())
        .replace("%m", &two(tm.tm_mon + 1))
        .replace("%d", &two(tm.tm_mday))
        .replace("%H", &two(tm.tm_hour))
        .replace("%M", &two(tm.tm_min))
        .replace("%S", &two(tm.tm_sec))
}

/// Seconds since 1970.
fn now() -> f64 {
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    since.map_or(0.0, |d| d.as_secs_f64())
}

#[cfg(test)]
mod tests;
