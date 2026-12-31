// SPDX-License-Identifier: AGPL-3.0-only
//! Images a chat sends to a model that reads them itself (a vision tower): the request's files
//! and image parts to RGB pixels.
//!
//! The pixels are decoded by brahma-media (in a parser process, with its limits on a file's
//! pixels and on the longest side); everything after the decode (the resize, the patches, the
//! tower) runs in brahma-engine (image.rs, vision.rs).

use std::sync::Arc;

use base64::Engine as _;
use brahma_engine::image::Rgb;
use brahma_media::extract::{self, Extractor};
use brahma_media::limits::{IMAGE_SIDE, MAX_FILE_BYTES, MAX_TOTAL_BYTES};
use brahma_media::sniff::image_kind;
use brahma_media::text::mb;
use futures::future::BoxFuture;
use serde_json::Value;

use crate::server::Engine;

/// The longest side an image a chat request carries as pixels may have (limits::IMAGE_SIDE is
/// what files are decoded to; this bounds what a caller can hand the front).
pub const MAX_SIDE: usize = 8192;

/// A decoded image, and what is known of its file (width, height, format, frames).
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub image: Rgb,
    pub meta: Value,
}

/// Decodes image files to RGB.
pub trait ImageDecoder: Send + Sync {
    fn decode(&self, data: Vec<u8>) -> BoxFuture<'_, Result<Decoded, String>>;
}

/// Image files decoded by the node's extractor, off the async threads.
pub struct Pictures(pub Arc<Extractor>);

impl Pictures {
    /// The node's own, for a model with a vision tower.
    pub fn of(engine: &Engine) -> Option<Arc<dyn ImageDecoder>> {
        let files = engine.files.get()?.clone();
        Some(Arc::new(Pictures(files)))
    }
}

impl ImageDecoder for Pictures {
    fn decode(&self, data: Vec<u8>) -> BoxFuture<'_, Result<Decoded, String>> {
        let files = self.0.clone();
        Box::pin(async move {
            if image_kind(&data).is_none() {
                return Err("not an image this node opens".to_string());
            }
            let (image, meta) =
                tokio::task::spawn_blocking(move || files.picture(&data, IMAGE_SIDE))
                    .await
                    .map_err(|e| format!("decoding the image failed: {e}"))?
                    .map_err(|e| e.to_string())?;
            Ok(Decoded {
                image,
                meta: serde_json::to_value(meta).map_err(|e| e.to_string())?,
            })
        })
    }
}

/// Base64 file data, with or without a `data:<mime>;base64,` prefix (a data URL).
pub fn base64_data(s: &str) -> Result<Vec<u8>, String> {
    let s = match (s.starts_with("data:"), s.split_once(',')) {
        (true, Some((_, rest))) => rest,
        _ => s,
    };
    if s.len() / 4 * 3 > MAX_TOTAL_BYTES + 4 {
        return Err(format!("a file is over {} MB", MAX_TOTAL_BYTES >> 20));
    }
    base64::engine::general_purpose::STANDARD
        .decode(s.trim())
        .map_err(|_| "data_b64 is not valid base64".to_string())
}

/// The per-message limits, and each file's own.
pub fn check_limits(files: &[&[u8]]) -> Result<(), String> {
    extract::check_limits(files.iter().map(|f| f.len()))?;
    if let Some(f) = files.iter().find(|f| f.len() > MAX_FILE_BYTES) {
        return Err(format!(
            "A file is {}; the limit is {} per file.",
            mb(f.len()),
            mb(MAX_FILE_BYTES)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_urls_and_plain_base64_decode() {
        assert_eq!(base64_data("aGk=").unwrap(), b"hi");
        assert_eq!(base64_data("data:image/png;base64,aGk=").unwrap(), b"hi");
        assert!(base64_data("not base64!").is_err());
        assert!(check_limits(&[&b"a"[..]; 6]).is_err());
        assert!(check_limits(&[&b"a"[..]; 5]).is_ok());
    }
}
