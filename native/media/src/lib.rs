// SPDX-License-Identifier: AGPL-3.0-only
//! Attachments: files a user attaches in chat, turned into text for a model that reads text only.
//! Everything runs on the chat's own machine and nothing here opens a network connection.
//!
//! The decoders (`image`, `audio`, `pdf`, `office`) are pure functions over untrusted bytes.
//! The node never calls them in its own process: `parser` runs them in a child it can kill, with
//! memory, CPU-time and file limits. `caption` and `transcribe` then run on the decoded pixels
//! and samples, and `extract` puts the pieces together into what the chat shows and the model reads.

pub mod audio;
pub mod caption;
pub mod extract;
pub mod image;
pub mod limits;
pub mod mel;
pub mod models;
pub mod office;
mod opus;
pub mod parser;
pub mod pdf;
pub mod shape;
pub mod sniff;
mod system;
pub mod text;
pub mod transcribe;
pub mod video;
pub mod whisper;

use std::fmt;
use std::io::Read;

use serde::{Deserialize, Serialize};

pub use brahma_engine::image::Rgb;

/// What a zlib stream unpacks to, at most `most` bytes. An error in it gives what came before.
pub fn inflate(data: &[u8], most: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = flate2::read::ZlibDecoder::new(data)
        .take(most)
        .read_to_end(&mut out);
    out
}

/// Why a file could not be read, in words the chat can show.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Error {
    /// Not a format this node opens.
    Unsupported(String),
    /// Over a limit that is checked before decoding (pixels, unpacked size).
    TooLarge(String),
    /// The right format, but damaged or using a feature that is not read.
    Unreadable(String),
    /// Stopped at its time limit, in words that follow "it" ("took longer than 30 s").
    Timeout(String),
    /// The parser needed more memory than it may use.
    OutOfMemory,
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(m)
            | Error::TooLarge(m)
            | Error::Unreadable(m)
            | Error::Timeout(m) => f.write_str(m),
            Error::OutOfMemory => f.write_str("it ran out of memory"),
        }
    }
}

impl std::error::Error for Error {}
