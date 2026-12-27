// SPDX-License-Identifier: AGPL-3.0-only
//! The machine's own camera, through the system's own interface: Video4Linux on Linux,
//! AVFoundation on a Mac, Media Foundation on Windows.

use crate::camera::Source;
use crate::Result;

#[cfg(target_os = "linux")]
#[path = "webcam/linux.rs"]
mod system;
#[cfg(any(target_os = "macos", windows))]
#[path = "webcam/native.rs"]
mod system;

#[cfg(target_os = "macos")]
const HELP: &str =
    "Allow Brahma to use the camera (System Settings > Privacy & Security > Camera), \
    then try again.";
#[cfg(windows)]
const HELP: &str =
    "Allow desktop apps to use the camera (Settings > Privacy & security > Camera), \
    then try again.";
#[cfg(not(any(target_os = "macos", windows)))]
const HELP: &str = "Connect one, or close the app that is using it, then try again.";

/// Opens camera number `n` as near to this size as it can.
pub fn open(n: usize, width: usize, height: usize) -> Result<Box<dyn Source>> {
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    let source = system::Webcam::open(n, width, height);
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    let source: Result<Box<dyn Source>> = {
        let _ = (n, width, height);
        Err("this system is not supported".into())
    };
    match source {
        Ok(s) => Ok(Box::new(s)),
        Err(why) => Err(format!("Could not open the camera ({why}). {HELP}")),
    }
}
