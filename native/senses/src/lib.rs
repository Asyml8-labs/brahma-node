// SPDX-License-Identifier: AGPL-3.0-only
//! Brahma's voice (docs/voice.md).
//!
//! * `models`: where the speech models live and which are installed.
//! * `listen`: what a heard utterance means, and the room's transcript.
//! * `vad`: Silero voice activity and the endpointer that cuts a stream into utterances.
//! * `stt`: Parakeet TDT 0.6B v3 speech-to-text.
//! * `tts`: Kokoro-82M and macOS `say`; `espeak` gives Kokoro its phonemes.
//! * `pocket`: Pocket TTS, an optional second voice engine.
//!
//! The process that runs them, and owns the microphone, is brahma-dataplane's `senses` module
//! (`brahma-expertd senses`).

pub mod espeak;
pub mod listen;
pub mod models;
pub mod pocket;
pub mod stt;
pub mod tts;
pub mod vad;

/// Whether the ONNX Runtime library is on this machine.
pub use brahma_onnx::installed as runtime_installed;
