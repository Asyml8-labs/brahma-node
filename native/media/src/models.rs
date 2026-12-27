// SPDX-License-Identifier: AGPL-3.0-only
//! The two optional models as the node keeps them: BRAHMA_HOME/models/vision describes pictures
//! and BRAHMA_HOME/models/audio transcribes speech (Settings, Photos and recordings). A model is
//! opened when a file first needs it and then stays open.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::caption::{self, SmolVlm};
use crate::extract::{Caption, Captioned, Models, Transcribe, Transcript, Want};
use crate::transcribe::Transcriber;
use crate::whisper::{self, Whisper};
use crate::{Error, Result, Rgb};

/// What each folder must hold before its model counts as installed. `brahma models add` downloads
/// these files (brahma/cli.py ATTACHMENT_MODELS).
pub const VISION: [&str; 6] = [
    "onnx/vision_encoder_fp16.onnx",
    "onnx/embed_tokens_fp16.onnx",
    "onnx/decoder_model_merged_fp16.onnx",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];
pub const AUDIO: [&str; 5] = [
    "onnx/encoder_model.onnx",
    "onnx/decoder_model_merged.onnx",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

fn installed(dir: &Path, files: &[&str]) -> bool {
    files.iter().all(|f| dir.join(f).is_file())
}

type Open<M> = fn(&Path, usize) -> std::result::Result<M, String>;

/// A model that opens at its first use. A failed opening is tried again at the next.
struct Lazy<M> {
    dir: PathBuf,
    threads: usize,
    open: Open<M>,
    model: Mutex<Option<Arc<M>>>,
}

impl<M> Lazy<M> {
    fn get(&self) -> Result<Arc<M>> {
        let mut model = self.model.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(m) = &*model {
            return Ok(m.clone());
        }
        let m = Arc::new((self.open)(&self.dir, self.threads).map_err(Error::Unreadable)?);
        *model = Some(m.clone());
        Ok(m)
    }
}

impl Caption for Lazy<SmolVlm> {
    fn caption(&self, image: &Rgb, want: Want) -> Result<Captioned> {
        self.get()?.caption(image, want)
    }
}

impl Transcribe for Lazy<Transcriber<Whisper>> {
    fn transcribe(&self, samples: &[f32]) -> Result<Transcript> {
        let text = self.get()?.text(samples).map_err(Error::Unreadable)?;
        Ok(Transcript {
            model: whisper::NAME.into(),
            text,
        })
    }
}

/// The models under one BRAHMA_HOME.
pub struct Installed {
    vision: Arc<Lazy<SmolVlm>>,
    audio: Arc<Lazy<Transcriber<Whisper>>>,
}

impl Installed {
    /// `threads` for each model's run; 0 uses the machine's cores.
    pub fn new(home: &Path, threads: usize) -> Installed {
        let models = home.join("models");
        Installed {
            vision: Arc::new(Lazy {
                dir: models.join("vision"),
                threads,
                open: caption::open,
                model: Mutex::new(None),
            }),
            audio: Arc::new(Lazy {
                dir: models.join("audio"),
                threads,
                open: whisper::open,
                model: Mutex::new(None),
            }),
        }
    }
}

impl Models for Installed {
    fn captioner(&self) -> Option<Arc<dyn Caption>> {
        installed(&self.vision.dir, &VISION).then(|| self.vision.clone() as _)
    }

    fn transcriber(&self) -> Option<Arc<dyn Transcribe>> {
        installed(&self.audio.dir, &AUDIO).then(|| self.audio.clone() as _)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_counts_once_all_its_files_are_there() {
        let home = tempfile::tempdir().unwrap();
        let models = Installed::new(home.path(), 1);
        let dir = home.path().join("models/audio");
        std::fs::create_dir_all(dir.join("onnx")).unwrap();
        for file in AUDIO {
            assert!(models.transcriber().is_none());
            std::fs::write(dir.join(file), b"not a model").unwrap();
        }
        assert!(models.captioner().is_none());
        // It is there, but does not open: the chat hears why
        let transcriber = models.transcriber().unwrap();
        assert!(transcriber.transcribe(&[0.0; 16]).is_err());
    }
}
