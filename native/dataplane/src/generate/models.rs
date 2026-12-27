// SPDX-License-Identifier: AGPL-3.0-only
//! The generation models this node can run, pinned, and what is installed of them.
//!
//! A generation model runs whole on one machine; it is never split into experts or spread over the
//! mesh. Every one runs on any GPU ggml has a backend for and on the CPU alone. Licenses were checked
//! on each model page and in its model card (Nov 2026).
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use brahma_generate::{flux, wan};
use serde_json::{json, Value};

pub const KIND: &str = "generate";
pub const MODALITIES: [&str; 3] = ["image", "video", "audio"];

/// The tasks, each with its modality.
pub const TASKS: [(&str, &str); 4] = [
    ("image", "image"),
    ("video", "video"),
    ("speech", "audio"),
    ("music", "audio"),
];

/// What runs a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Net {
    Flux,
    Vega,
    Wan,
    Ace,
    /// the voice models' (docs/voice.md); installed with them
    Kokoro,
}

#[derive(Debug)]
pub struct Model {
    pub id: &'static str,
    pub net: Net,
    pub task: &'static str,
    pub name: &'static str,
    pub license: &'static str,
    pub upstream: &'static str,
    /// its folder in BRAHMA_HOME/models
    pub dir: &'static str,
    /// GB it holds in memory: on a GPU, on the CPU
    pub weights_gb: [f64; 2],
    pub download_gb: f64,
    pub installed_gb: f64,
    pub steps: usize,
    pub max_steps: usize,
    /// the size it makes unless asked otherwise
    pub size: (usize, usize),
}

pub const MODELS: [Model; 5] = [
    Model {
        id: "flux1-schnell-q4",
        net: Net::Flux,
        task: "image",
        name: "FLUX.1 [schnell], 4-bit",
        license: "Apache-2.0",
        upstream: "black-forest-labs/FLUX.1-schnell",
        dir: "gen-flux1-schnell-q4",
        weights_gb: [9.5, 9.7],
        download_gb: 33.9,
        installed_gb: 9.9,
        steps: 4,
        max_steps: 8,
        size: (1024, 1024),
    },
    Model {
        id: "segmind-vega-rt",
        net: Net::Vega,
        task: "image",
        name: "Segmind Vega + VegaRT (LCM, 4 steps)",
        license: "Apache-2.0",
        upstream: "segmind/Segmind-Vega + segmind/Segmind-VegaRT",
        dir: "gen-segmind-vega-rt",
        weights_gb: [3.3, 6.4],
        download_gb: 3.5,
        installed_gb: 3.5,
        steps: 4,
        max_steps: 8,
        size: (768, 768),
    },
    Model {
        id: "wan2.1-t2v-1.3b",
        net: Net::Wan,
        task: "video",
        name: "Wan2.1 T2V 1.3B",
        license: "Apache-2.0",
        upstream: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        dir: "gen-wan2.1-t2v-1.3b",
        weights_gb: [9.0, 12.0],
        download_gb: 28.9,
        installed_gb: 12.5,
        steps: 20,
        max_steps: 50,
        size: (480, 272),
    },
    Model {
        id: "acestep-v15-xl-turbo",
        net: Net::Ace,
        task: "music",
        name: "ACE-Step 1.5 XL turbo",
        license: "MIT",
        upstream: "ACE-Step/acestep-v15-xl-turbo-diffusers",
        dir: "gen-acestep-v15-xl-turbo",
        weights_gb: [10.4, 10.4],
        download_gb: 11.1,
        installed_gb: 11.1,
        steps: 8,
        max_steps: 16,
        size: (0, 0),
    },
    Model {
        id: "kokoro-82m",
        net: Net::Kokoro,
        task: "speech",
        name: "Kokoro-82M v1.0",
        license: "Apache-2.0",
        upstream: "hexgrad/Kokoro-82M (ONNX export onnx-community/Kokoro-82M-v1.0-ONNX)",
        dir: "tts-kokoro",
        weights_gb: [0.3, 0.3],
        download_gb: 0.12,
        installed_gb: 0.12,
        steps: 1,
        max_steps: 1,
        size: (0, 0),
    },
];

/// The video model's frames and their rate, and the seconds of music, unless asked otherwise.
pub const FRAMES: usize = 17;
pub const FPS: usize = 16;
pub const SECONDS: f64 = 15.0;
pub const VOICE: &str = "af_heart";

pub fn find(id: &str) -> Option<&'static Model> {
    MODELS.iter().find(|m| m.id == id)
}

/// The models of a task, best first.
pub fn of(task: &str) -> impl Iterator<Item = &'static Model> + '_ {
    MODELS.iter().filter(move |m| m.task == task)
}

impl Model {
    pub fn modality(&self) -> &'static str {
        TASKS.iter().find(|t| t.0 == self.task).map_or("", |t| t.1)
    }

    pub fn path(&self, home: &Path) -> PathBuf {
        home.join("models").join(self.dir)
    }

    /// The files made once from the download, which are read in its place.
    pub fn made(&self) -> &'static [&'static str] {
        match self.net {
            Net::Flux => &flux::FILES,
            Net::Wan => &[wan::T5],
            _ => &[],
        }
    }

    /// The pinned files that `made` replaces and that go once it is there.
    pub fn spent(&self, path: &str) -> bool {
        match self.net {
            Net::Flux => true,
            Net::Wan => path.starts_with("text_encoder/") && !path.ends_with("/config.json"),
            _ => false,
        }
    }

    /// Cheap: the manifest a finished install wrote, and its files there (no hashing).
    pub fn installed(&self, home: &Path) -> bool {
        let dir = self.path(home);
        if self.net == Net::Kokoro {
            return KOKORO.iter().all(|f| dir.join(f).is_file());
        }
        let Ok(s) = std::fs::read(dir.join("manifest.json")) else {
            return false;
        };
        let man: Value = serde_json::from_slice(&s).unwrap_or_default();
        man["complete"] == json!(true)
            && self.made().iter().all(|f| dir.join(f).is_file())
            && man["outputs"]
                .as_object()
                .is_some_and(|o| o.keys().all(|f| dir.join(f).is_file()))
    }

    /// The command that installs it.
    pub fn command(&self) -> String {
        match self.net {
            Net::Kokoro => "brahma models add tts".into(),
            _ => format!("brahma models add {}", self.task),
        }
    }
}

/// What the voice models' installer leaves (brahma/senses/models.py).
const KOKORO: [&str; 2] = ["onnx/model_quantized.onnx", "voices/af_heart.bin"];

/// A repository at a commit, and the files wanted from it with their sizes and SHA-256.
pub struct Source {
    pub repo: String,
    pub revision: String,
    pub license: String,
    pub needs_token: bool,
    /// other repositories with the same bytes, for when this one can't be read
    pub mirrors: Vec<(String, String)>,
    /// where in the model's folder its files go
    pub subdir: String,
    pub files: Vec<(String, u64, String)>,
}

fn pins() -> &'static Value {
    static PINS: OnceLock<Value> = OnceLock::new();
    PINS.get_or_init(|| serde_json::from_str(include_str!("pins.json")).expect("pins.json"))
}

pub fn sources(id: &str) -> Vec<Source> {
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let source = |v: &Value| Source {
        repo: text(&v["repo"]),
        revision: text(&v["revision"]),
        license: text(&v["license"]),
        needs_token: v["needs_token"] == json!(true),
        mirrors: v["mirrors"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|m| (text(&m["repo"]), text(&m["revision"])))
            .collect(),
        subdir: text(&v["subdir"]),
        files: v["files"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, f)| (k.clone(), f[0].as_u64().unwrap_or(0), text(&f[1])))
            .collect(),
    };
    pins()[id]
        .as_array()
        .into_iter()
        .flatten()
        .map(source)
        .collect()
}
