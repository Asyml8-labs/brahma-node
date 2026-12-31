// SPDX-License-Identifier: AGPL-3.0-only
//! Where the speech models live and which are installed. `brahma models add` fetches them
//! (brahma/senses/models.py keeps their sources and pinned revisions).

use std::path::{Path, PathBuf};

/// What the chat shows when a model is missing.
pub const NO_VOICE: &str =
    "Voice isn't set up on this computer yet. Add it in Settings, or run: brahma models add voice";

/// What the page and the chat's model are told when CED-Tiny is missing.
pub const NO_SOUNDS: &str =
    "Hearing music and other sounds isn't set up on this computer yet. Add it in Settings, under \
     Voice, or run: brahma models add voice";

/// BRAHMA_HOME (with ~ as the user's home folder), or the platform's own: ~/.brahma, or
/// %LOCALAPPDATA%\Brahma on Windows (osplat.home).
pub fn brahma_home() -> PathBuf {
    let var = |v: &str| {
        std::env::var_os(v)
            .filter(|h| !h.is_empty())
            .map(PathBuf::from)
    };
    let user = || {
        var("HOME")
            .or_else(|| var("USERPROFILE"))
            .unwrap_or_default()
    };
    if let Some(h) = var("BRAHMA_HOME") {
        return match h.strip_prefix("~") {
            Ok(rest) => user().join(rest),
            Err(_) => h,
        };
    }
    if cfg!(windows) {
        return var("LOCALAPPDATA")
            .unwrap_or_else(|| user().join("AppData").join("Local"))
            .join("Brahma");
    }
    user().join(".brahma")
}

/// What a node without the ONNX Runtime library is told. The installers put it
/// everywhere; the enterprise build's leaves it to the `voice` extra.
pub fn no_runtime(enterprise: bool) -> String {
    let fix = if enterprise {
        "uv pip install --python <the node's venv python> 'brahma-enterprise[voice]'"
    } else if cfg!(windows) {
        ".\\install.ps1 again in your Brahma checkout"
    } else {
        "./install.sh --upgrade in your Brahma checkout, then brahma service restart"
    };
    format!("the voice packages (onnxruntime) are not installed on this node. Run {fix} (docs/voice.md)")
}

/// A speech model: its folder under BRAHMA_HOME/models and the files it can't run without.
pub struct Model {
    pub dir: &'static str,
    pub need: &'static [&'static str],
}

pub const STT: Model = Model {
    dir: "stt-parakeet",
    need: &[
        "encoder-model.int8.onnx",
        "decoder_joint-model.int8.onnx",
        "vocab.txt",
    ],
};
pub const TTS: Model = Model {
    dir: "tts-kokoro",
    need: &["onnx/model_quantized.onnx", "voices/af_heart.bin"],
};
pub const POCKET: Model = Model {
    dir: crate::pocket::DIR,
    need: &[
        "text_conditioner.onnx",
        "flow_lm_main_int8.onnx",
        "flow_lm_flow_int8.onnx",
        "mimi_decoder_int8.onnx",
        "tokenizer.json",
        "alba.safetensors",
        "marius.safetensors",
    ],
};
pub const VAD: Model = Model {
    dir: "vad-silero",
    need: &["silero_vad.onnx"],
};

pub const SOUNDS: Model = Model {
    dir: "sounds-ced",
    need: &["model.onnx", "config.json"],
};

impl Model {
    pub fn path(&self, home: &Path) -> PathBuf {
        home.join("models").join(self.dir)
    }

    pub fn installed(&self, home: &Path) -> bool {
        let d = self.path(home);
        self.need.iter().all(|f| d.join(f).is_file())
    }
}
