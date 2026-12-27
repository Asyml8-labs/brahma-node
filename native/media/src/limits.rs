// SPDX-License-Identifier: AGPL-3.0-only
//! What one message may attach, and how much of each file is read.

use std::time::Duration;

/// Bytes per file.
pub const MAX_FILE_BYTES: usize = 25 << 20;
/// Files per message.
pub const MAX_FILES: usize = 5;
/// Bytes per message, all its files together.
pub const MAX_TOTAL_BYTES: usize = 40 << 20;
/// Characters of text kept per file.
pub const TEXT_CHARS: usize = 60_000;
/// Pages read per PDF.
pub const PDF_PAGES: usize = 50;
/// Scanned pages the image model reads per PDF.
pub const PDF_OCR_PAGES: usize = 3;
/// A larger picture is refused from its header.
pub const MAX_IMAGE_PIXELS: usize = 60_000_000;
/// The longest side a picture is scaled down to.
pub const IMAGE_SIDE: usize = 1024;
/// Pictures taken from a video, spread over its length.
pub const VIDEO_STILLS: usize = 4;
/// Seconds of a recording that are transcribed.
pub const MAX_AUDIO_S: u32 = 600;
/// Rows read per spreadsheet sheet.
pub const SHEET_ROWS: usize = 2000;
/// Results kept: a preview's is used again when the same file is sent.
pub const CACHE_ITEMS: usize = 16;
/// Captioning and transcription runs at once.
pub const MODEL_WORKERS: usize = 2;

/// How long each step may take before the chat goes ahead without it.
#[derive(Debug, Clone, Copy)]
pub struct Times {
    /// Decoding a picture, a recording or an Office file.
    pub parse: Duration,
    pub pdf: Duration,
    pub video: Duration,
    /// Describing a picture, all of a PDF's pages, or all of a video's pictures.
    pub caption: Duration,
    pub transcribe: Duration,
}

impl Default for Times {
    fn default() -> Times {
        Times {
            parse: Duration::from_secs(30),
            pdf: Duration::from_secs(30),
            video: Duration::from_secs(60),
            caption: Duration::from_secs(120),
            transcribe: Duration::from_secs(300),
        }
    }
}
