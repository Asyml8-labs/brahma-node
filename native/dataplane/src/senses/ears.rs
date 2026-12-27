// SPDX-License-Identifier: AGPL-3.0-only
//! The macOS listener (brahma/senses/ears_listener, Swift): Apple's own speech-to-text on
//! macOS 26 and later. It owns the microphone while it runs, writes one JSON object per line to
//! its stdout, and takes `pause`, `resume` and `quit` on its stdin.

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::Value;

/// macOS's major version, 0 elsewhere.
pub fn macos_major() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        if !cfg!(target_os = "macos") {
            return 0;
        }
        let out = Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output();
        let v = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        v.ok()
            .and_then(|v| v.split('.').next()?.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// The built listener: BRAHMA_EARS_BIN (the node names the one in its own folder), or
/// BRAHMA_HOME/bin/ears.
pub fn binary(home: &Path) -> Option<PathBuf> {
    std::env::var_os("BRAHMA_EARS_BIN")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .into_iter()
        .chain([home.join("bin").join("ears")])
        .find(|p| p.is_file())
}

pub fn available(home: &Path) -> bool {
    macos_major() >= 26 && binary(home).is_some()
}

/// What the listener is started with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Want {
    /// Whose sound to transcribe besides the microphone: "all", or application names with commas.
    pub call: Option<String>,
    pub headphones: bool,
}

impl Want {
    fn args(&self) -> Vec<String> {
        let mut a = vec!["--partial".to_owned(), "--pause-ms".into(), "500".into()];
        match self.call.as_deref() {
            Some("all") => a.push("--system-audio".into()),
            Some(apps) => {
                for app in apps.split(',').filter(|x| !x.is_empty()) {
                    a.extend(["--app".to_owned(), app.to_owned()]);
                }
            }
            None => {}
        }
        if self.headphones {
            a.push("--headphones".into());
        }
        a
    }
}

pub struct Ears {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Ears {
    /// Starts the listener. `heard` gets each message, then None when its output has ended.
    pub fn start(
        exe: &Path,
        want: &Want,
        heard: impl Fn(Option<Value>) + Send + 'static,
    ) -> std::io::Result<Ears> {
        let args = want.args();
        let mut child = Command::new(exe)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?; // its stderr is the host's log
        log::info!("ears started (pid {}): {}", child.id(), args.join(" "));
        let out = child.stdout.take().expect("piped");
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                if let Ok(m) = serde_json::from_str(&line) {
                    heard(Some(m));
                }
            }
            heard(None);
        });
        Ok(Ears {
            stdin: child.stdin.take(),
            child,
        })
    }

    /// `pause` while Brahma speaks, `resume` after; `rest` turns the microphone off, `wake` on again.
    /// False when it can't be told: it has ended.
    pub fn say(&mut self, word: &str) -> bool {
        let Some(i) = &mut self.stdin else {
            return false;
        };
        writeln!(i, "{word}").and_then(|()| i.flush()).is_ok()
    }

    /// Ends the listener, which turns the microphone off.
    pub fn stop(mut self) {
        self.say("quit");
        self.stdin = None;
        super::play::end(&mut self.child, Duration::from_secs(2));
    }
}
