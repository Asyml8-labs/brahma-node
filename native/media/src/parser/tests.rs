// SPDX-License-Identifier: AGPL-3.0-only
//! The parser process here is this test program started again to run only `child`. The test
//! harness prints to standard output, so a shell first moves the real one to descriptor 3, and
//! `child` puts it back.

use super::*;
use crate::shape::Format;

/// Things no decoder should do, asked for by a job.
#[derive(Debug, Serialize, Deserialize)]
pub enum Act {
    /// Answers this process's id, its limits in the order of limits::limit_self, and how many
    /// environment variables it has.
    Look,
    /// Answers after this many milliseconds.
    Sleep(u64),
    /// Answers the error it gets for writing a byte to a new file, and what the file then holds.
    Write,
    /// Takes memory until it is stopped.
    Hog,
    Panic,
    Exit(i32),
}

impl Act {
    pub fn run(&self, data: &[u8]) -> Vec<u64> {
        match *self {
            Act::Look => {
                let limit = |resource| {
                    let mut l = libc::rlimit {
                        rlim_cur: 0,
                        rlim_max: 0,
                    };
                    // SAFETY: a valid resource and a pointer to a local rlimit.
                    unsafe { libc::getrlimit(resource, &mut l) };
                    l.rlim_cur
                };
                vec![
                    u64::from(std::process::id()),
                    limit(libc::RLIMIT_AS),
                    limit(libc::RLIMIT_CPU),
                    limit(libc::RLIMIT_FSIZE),
                    limit(libc::RLIMIT_NOFILE),
                    limit(libc::RLIMIT_CORE),
                    std::env::vars_os().count() as u64,
                ]
            }
            Act::Sleep(ms) => {
                std::thread::sleep(Duration::from_millis(ms));
                vec![data.len() as u64]
            }
            Act::Write => {
                let path = std::env::temp_dir().join(format!("parser-{}", std::process::id()));
                let wrote = std::fs::write(&path, b"x");
                let len = std::fs::metadata(&path).map_or(0, |m| m.len());
                let _ = std::fs::remove_file(&path);
                let code = wrote.err().and_then(|e| e.raw_os_error()).unwrap_or(0);
                vec![code as u64, len]
            }
            Act::Hog => {
                let mut hog = Vec::new();
                loop {
                    hog.push(vec![1u8; 64 << 20]);
                }
            }
            Act::Panic => panic!("a decoder's bug"),
            Act::Exit(code) => limits::leave(code),
        }
    }
}

const SHELL: &str =
    r#"exec 3>&1 >/dev/null; exec "$0" parser::tests::child --exact --ignored --nocapture"#;

#[test]
#[ignore = "the parser process of the other tests"]
fn child() {
    // SAFETY: both are plain descriptor numbers; a wrong one only makes the call fail.
    unsafe {
        libc::dup2(3, 1);
        libc::close(3);
    }
    child_main()
}

fn parser() -> Parser {
    let me = std::env::current_exe().unwrap();
    Parser::new(
        "/bin/sh".into(),
        vec!["-c".into(), SHELL.into(), me.into_os_string()],
    )
}

const LONG: Duration = Duration::from_secs(20);

fn act(p: &Parser, act: Act, data: &[u8], limit: Duration) -> Result<Vec<u64>> {
    match p.run(Op::Test(act), data, limit)? {
        (Answer::Test(v), _) => Ok(v),
        other => panic!("{other:?}"),
    }
}

fn runs(pid: u32) -> bool {
    // SAFETY: signal 0 only asks whether the process exists.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

#[test]
fn a_refused_write_does_not_end_a_parser() {
    let v = act(&parser(), Act::Write, b"x", LONG).unwrap();
    assert_eq!(v, [libc::EFBIG as u64, 0]);
}

#[test]
fn a_parser_runs_apart_under_its_limits() {
    let p = parser();
    let v = act(&p, Act::Look, b"x", LONG).unwrap();
    assert_ne!(v[0], u64::from(std::process::id()));
    if cfg!(target_os = "linux") {
        assert_eq!(v[1], MEMORY_BYTES as u64);
    }
    assert!((19..=21).contains(&v[2]), "{v:?}");
    assert_eq!(v[3..6], [0, 64, 0]);
    // PATH and LD_LIBRARY_PATH, and what the shell adds (PWD, SHLVL, _)
    assert!(v[6] <= 5, "{v:?}");
    // The next file's parser waits already, and is the one used
    let spare = lock(&p.spare).as_ref().unwrap().id();
    let v = act(&p, Act::Look, b"x", LONG).unwrap();
    assert_eq!(v[0], u64::from(spare));
    let spare = lock(&p.spare).as_ref().unwrap().id();
    assert!(runs(spare));
    drop(p);
    assert!(!runs(spare));
}

#[test]
fn a_3d_file_comes_back_measured_and_drawn() {
    let p = parser();
    let obj = b"v 0 0 0\nv 3 0 0\nv 0 2 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    for side in [0, 64] {
        let here = crate::shape::read(obj, Format::Obj, side).unwrap();
        assert_eq!(here.views.is_some(), side > 0);
        assert_eq!(p.shape(obj, Format::Obj, side, LONG).unwrap(), here);
    }
    let e = p.shape(b"v 0 0 0\n", Format::Obj, 64, LONG).unwrap_err();
    assert_eq!(e, Error::Unreadable("it has no surfaces".into()));
}

#[test]
fn a_picture_comes_back_as_it_was_decoded() {
    let p = parser();
    let file = |name| {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/image/");
        std::fs::read(format!("{dir}{name}")).unwrap()
    };
    let data = file("animated.png");
    assert_eq!(
        p.image(&data, 1_000_000, 40, LONG),
        image::open(&data, 1_000_000, 40)
    );
    assert_eq!(
        p.image(&data, 1000, 40, LONG),
        Err(Error::TooLarge(
            "the image is too large (over 0 megapixels)".into()
        ))
    );
    assert!(matches!(
        p.image(b"no picture", 1000, 40, LONG),
        Err(Error::Unsupported(_))
    ));
    // More than a pipe holds, each way
    let big = vec![7; 5 << 20];
    assert_eq!(act(&p, Act::Sleep(0), &big, LONG), Ok(vec![5 << 20]));
}

#[test]
fn a_stuck_parser_is_killed_at_the_limit() {
    let p = parser();
    let t = Instant::now();
    let r = act(&p, Act::Sleep(60_000), b"x", Duration::from_secs(1));
    assert_eq!(r, Err(Error::Timeout("took longer than 1 s".into())));
    assert!(t.elapsed() < Duration::from_secs(5));
    act(&p, Act::Look, b"x", LONG).unwrap();
}

#[test]
fn a_parser_that_fails_is_reported_and_the_next_one_works() {
    let p = parser();
    assert_eq!(act(&p, Act::Hog, b"x", LONG), Err(Error::OutOfMemory));
    assert_eq!(act(&p, Act::Exit(77), b"x", LONG), Err(Error::OutOfMemory));
    assert_eq!(act(&p, Act::Panic, b"x", LONG), Err(nonsense()));
    assert_eq!(
        act(&p, Act::Exit(3), b"x", LONG),
        Err(Error::Unreadable(
            "the file could not be read: it stopped (exit status: 3)".into()
        ))
    );
    // A spare that died while it waited is replaced
    let spare = lock(&p.spare).as_ref().unwrap().id();
    // SAFETY: the process is this test's own child.
    unsafe { libc::kill(spare as i32, libc::SIGKILL) };
    std::thread::sleep(Duration::from_millis(100));
    act(&p, Act::Look, b"x", LONG).unwrap();
}

#[test]
fn a_third_file_waits_for_its_turn() {
    let p = parser();
    std::thread::scope(|s| {
        for _ in 0..WORKERS {
            s.spawn(|| act(&p, Act::Sleep(1500), b"x", LONG).unwrap());
        }
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(
            act(&p, Act::Look, b"x", Duration::from_millis(200)),
            Err(Error::Timeout(
                "took longer than 0 s (other files were being read)".into()
            ))
        );
        act(&p, Act::Look, b"x", LONG).unwrap();
    });
}

#[test]
fn a_parser_that_answers_nonsense_is_an_error() {
    // The length of a header that is too long, then of one that is not an answer
    for says in [r"\377\377\377\377", r"\0\0\0\002{}", r"\0\0\0\011"] {
        let script = format!("printf '{says}'");
        let p = Parser::new("/bin/sh".into(), vec!["-c".into(), script.into()]);
        let r = p.image(b"x", 1, 1, LONG);
        assert!(matches!(r, Err(Error::Unreadable(_))), "{r:?}");
    }
    let missing = Parser::new("/no/such/program".into(), Vec::new());
    let r = missing.image(b"x", 1, 1, LONG);
    assert!(matches!(r, Err(Error::Unreadable(_))), "{r:?}");
}

#[test]
fn the_watcher_sees_this_process_grow() {
    let before = limits::used_bytes().unwrap();
    let grown = std::hint::black_box(vec![1u8; 200 << 20]);
    let after = limits::used_bytes().unwrap();
    assert!(after > before + (100 << 20), "{before} {after}");
    drop(grown);
}

#[test]
fn a_video_comes_back_with_its_sound() {
    let data = include_bytes!("../../testdata/audio/video.mp4");
    let got = parser()
        .video(data, 600.0, 64, Duration::from_secs(20))
        .unwrap();
    let mut here = video::read(data, 600.0, 64).unwrap();
    // not the pixels: this process has decoded other videos (system/mac.rs)
    for ((at, there), (t, img)) in got.stills.iter().zip(&mut here.stills) {
        assert_eq!((*at, there.width, there.height), (*t, 32, 32));
        for px in there.rgb.chunks_exact(3) {
            assert!(
                px[0] < 24 && px[1].abs_diff(136) < 24 && px[2] < 24,
                "{px:?}"
            ); // plain green
        }
        img.rgb.clone_from(&there.rgb);
    }
    assert_eq!(got, here);
    assert!(matches!(got.sound, Sound::Track(ref s, _) if !s.is_empty()));
    let silent = include_bytes!("../../testdata/audio/silent.mp4");
    let got = parser().video(silent, 600.0, 64, Duration::from_secs(20));
    assert_eq!(got.unwrap().sound, Sound::Silent);
}
