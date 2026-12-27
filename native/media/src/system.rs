// SPDX-License-Identifier: AGPL-3.0-only
//! The operating system's own decoders, for what this crate does not decode itself: HEIC and AVIF
//! pictures, and the pictures of a video. macOS has them, and Windows has them where their codecs
//! are installed. Linux has none.
//!
//! They run in the parser process like every other decoder (parser.rs).

#[cfg(target_os = "macos")]
#[path = "system/mac.rs"]
mod decoders;
#[cfg(windows)]
#[path = "system/windows.rs"]
mod decoders;
#[cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))]
mod keyframes;
#[cfg(windows)]
#[path = "system/mf.rs"]
mod mf;

#[cfg(not(any(target_os = "macos", windows)))]
mod decoders {
    use crate::video::VideoMeta;
    use crate::{Error, Result, Rgb};

    pub fn image(_: &[u8], _: usize, _: usize) -> Result<(Rgb, (usize, usize))> {
        Err(Error::Unsupported("no decoder for this picture".into()))
    }

    pub fn stills(_: &[u8], _: &VideoMeta, _: &[f64], _: &mut dyn FnMut(f64, Rgb)) {}
}

/// `image(data, max_pixels, side)`: a picture upright, on white, no larger than `side`, and its
/// full size. Error::Unsupported when this system has no decoder for it.
pub use decoders::image;
/// `stills(data, meta, times, each)`: a video's pictures at or shortly before `times` (seconds,
/// ascending), each handed over with its own time at the size and turn it is stored in. None when
/// this system cannot decode the video.
pub use decoders::stills;

/// Whether this is a Windows without its video reader.
pub fn lacks_media_features() -> bool {
    #[cfg(windows)]
    return !decoders::reads_videos();
    #[cfg(not(windows))]
    false
}

/// The RGB pixels of rows of four-byte pixels, whose first three bytes stand in `order`.
#[cfg(any(target_os = "macos", windows))]
fn rgb<'a>(rows: impl Iterator<Item = &'a [u8]>, order: [usize; 3]) -> Vec<u8> {
    let pixels = rows.flat_map(|row| row.chunks_exact(4));
    pixels.flat_map(|px| order.map(|i| px[i])).collect()
}

#[cfg(test)]
mod tests {
    use crate::image::open;
    use crate::video::{read, Sound};
    use crate::{Error, Rgb};

    // testdata/system/make.py writes these
    const CORNERS: &[u8] = include_bytes!("../testdata/system/corners.heic");
    const TURNED: &[u8] = include_bytes!("../testdata/system/turned.heic");
    const H264: &[u8] = include_bytes!("../testdata/system/h264.mp4");
    const HEVC: &[u8] = include_bytes!("../testdata/system/hevc.mov");

    const BLACK: [u8; 3] = [0, 0, 0];
    const RED: [u8; 3] = [220, 30, 30];
    const GREEN: [u8; 3] = [30, 160, 30];
    const BLUE: [u8; 3] = [30, 30, 220];
    const WHITE: [u8; 3] = [240, 240, 240];

    /// Windows has the HEIC and HEVC codecs only where someone installed them.
    fn may_be_missing(what: &str) -> bool {
        if cfg!(windows) {
            eprintln!("not checked: this PC has no codec for {what}");
        }
        cfg!(windows)
    }

    fn is(img: &Rgb, x: usize, y: usize, want: [u8; 3]) {
        let at = (y * img.width + x) * 3;
        let got = &img.rgb[at..at + 3];
        // colour spaces and codecs move a level a little
        let near = got.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 24);
        assert!(near, "{got:?} at {x},{y}, not {want:?}");
    }

    #[test]
    fn heic_photos_open_upright() {
        for (data, stored, shown, corners) in [
            (CORNERS, (128, 96), (64, 48), [RED, GREEN, BLUE, WHITE]),
            (TURNED, (96, 128), (48, 64), [BLUE, RED, WHITE, GREEN]),
        ] {
            let (img, meta) = match open(data, 1_000_000, 64) {
                Err(Error::Unsupported(_)) if !cfg!(target_os = "macos") => {
                    assert!(cfg!(not(windows)) || may_be_missing("HEIC"));
                    continue;
                }
                r => r.unwrap(),
            };
            assert_eq!((meta.width, meta.height), stored);
            assert_eq!(meta.format, "heic");
            assert_eq!((img.width, img.height), shown);
            let (r, b) = (shown.0 - 8, shown.1 - 8);
            for ((x, y), want) in [(8, 8), (r, 8), (8, b), (r, b)].into_iter().zip(corners) {
                is(&img, x, y, want);
            }
            assert!(matches!(open(data, 1000, 64), Err(Error::TooLarge(_))));
            for n in (0..data.len()).step_by(37) {
                let _ = open(&data[..n], 1_000_000, 64);
            }
        }
    }

    #[test]
    fn a_videos_pictures_are_read_upright() {
        for (name, data) in [("H.264", H264), ("HEVC", HEVC)] {
            let video = read(data, 600.0, 64).unwrap();
            assert_eq!((video.meta.width, video.meta.height), (128, 96));
            assert_eq!(video.sound, Sound::Silent);
            if cfg!(not(any(target_os = "macos", windows))) {
                assert_eq!(video.stills, []);
                continue;
            }
            if super::lacks_media_features() {
                assert_eq!(video.stills, []);
                continue;
            }
            if video.stills.is_empty() && name == "HEVC" && may_be_missing(name) {
                continue;
            }
            let times: Vec<f64> = video.stills.iter().map(|(t, _)| *t).collect();
            assert_eq!(times, [1.0, 3.0, 5.0, 7.0], "{name}");
            for ((_, img), want) in video.stills.iter().zip([RED, GREEN, BLUE, WHITE]) {
                assert_eq!((img.width, img.height), (48, 64), "{name}");
                // stored with the black edge on the left, so shown with it on top
                is(img, 24, 3, BLACK);
                is(img, 24, 40, want);
            }
            for n in (0..data.len()).step_by(211) {
                let _ = read(&data[..n], 1.0, 64);
            }
        }
    }

    /// Windows N and a plain Windows Server have no Media Foundation, and Windows starts no
    /// program whose list of DLLs names one it lacks.
    #[test]
    #[cfg(windows)]
    fn a_windows_without_media_features_can_start_this() {
        let me = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let me = me.to_ascii_lowercase();
        let names = |dll: &str| me.windows(dll.len()).any(|w| w == dll.as_bytes());
        assert!(names("kernel32.dll"));
        for dll in ["mfplat", "mfreadwrite", "mf", "mfcore"] {
            assert!(!names(&format!("\0{dll}.dll\0")), "{dll}");
        }
    }

    /// A lookup that failed on a PC with Media Foundation would pass for a Windows without it.
    #[test]
    #[cfg(windows)]
    fn media_features_that_are_there_are_found() {
        let system = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap());
        let there = |dll: &str| system.join("System32").join(dll).is_file();
        let both = there("mfplat.dll") && there("mfreadwrite.dll");
        assert_eq!(super::lacks_media_features(), !both);
    }

    #[test]
    fn a_damaged_video_does_not_break_the_decoder() {
        let data = include_bytes!("../testdata/audio/video.mp4");
        let moov = data.windows(4).position(|w| w == b"moov").unwrap();
        for i in moov..data.len() {
            let mut d = data.to_vec();
            d[i] ^= 0xFF;
            if let Ok((meta, _)) = crate::video::probe(&d) {
                super::stills(&d, &meta, &[0.0], &mut |_, _| {});
            }
        }
    }
}
