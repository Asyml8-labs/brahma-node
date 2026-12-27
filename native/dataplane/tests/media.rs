// SPDX-License-Identifier: AGPL-3.0-only
//! brahma-expertd as its own parser: attached files opened in a second process of it.

use std::sync::Arc;
use std::time::Duration;

use brahma_media::extract::{Extractor, File, Parse, Switches};
use brahma_media::limits::Times;
use brahma_media::models::Installed;
use brahma_media::parser::Parser;
use brahma_media::Error;

const PICTURE: &[u8] = include_bytes!("../../media/testdata/caption/house.png");
const VOICE: &[u8] = include_bytes!("../../media/testdata/audio/voice.opus");
const LIMIT: Duration = Duration::from_secs(60);

fn parser() -> Parser {
    let program = env!("CARGO_BIN_EXE_brahma-expertd").into();
    Parser::new(program, vec!["media-parse".into()])
}

#[test]
fn the_node_program_opens_files_as_a_parser() {
    let p = parser();
    let (img, meta) = p.image(PICTURE, 1 << 20, 1024, LIMIT).unwrap();
    assert_eq!((img.width, img.height), (400, 700), "{meta:?}");
    let (samples, _) = p.audio(VOICE, 60.0, LIMIT).unwrap();
    assert!((20_000..30_000).contains(&samples.len()));
    let damaged = p.image(&PICTURE[..200], 1 << 20, 1024, LIMIT);
    assert!(matches!(damaged, Err(Error::Unreadable(_))), "{damaged:?}");
}

#[test]
fn without_the_models_a_chat_hears_how_to_add_them() {
    let home = tempfile::tempdir().unwrap();
    let models = Arc::new(Installed::new(home.path(), 1));
    let files = Extractor::new(Arc::new(parser()), models, Times::default());
    let on = Switches {
        photos: true,
        recordings: true,
    };
    let file = |name, data| File {
        name,
        data,
        mime: None,
    };
    let got = files.files(&[file("a.png", PICTURE), file("b.opus", VOICE)], on);
    for (a, kind) in got.unwrap().iter().zip(["vision", "audio"]) {
        let add = format!("brahma models add {kind}");
        assert!(a.warnings.iter().any(|w| w.contains(&add)), "{a:?}");
    }
}
