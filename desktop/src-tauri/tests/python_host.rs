// SPDX-License-Identifier: AGPL-3.0-only
//! The app's executable as the node's Python (src/pyhost.rs), run against a real runtime: the one
//! desktop/runtime/build-runtime.sh puts in src-tauri/runtime (CI builds it before these tests), or
//! $MYBRAHMA_RUNTIME. Without one the tests say so and pass.
#![cfg(unix)]

use mybrahma_lib::pyhost;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

/// The runtime to test against; None (the tests skip) only when there is none at all. A runtime
/// without libpython fails: the app would fall back to python3, which macOS's Local Network
/// permission for Mybrahma does not cover.
fn runtime() -> Option<PathBuf> {
    let d = std::env::var_os(pyhost::RUNTIME_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime"));
    if !d.join("python").is_dir() {
        return None;
    }
    assert!(
        pyhost::libpython(&d.join("python")).is_some(),
        "{} has a Python but no libpython3.X in python/lib: the node would run as python3",
        d.display()
    );
    Some(d)
}

fn link(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mybrahma-pyhost-it-{tag}-{}", std::process::id()));
    let exe = Path::new(env!("CARGO_BIN_EXE_mybrahma"))
        .canonicalize()
        .unwrap();
    pyhost::link(&dir, &exe).unwrap()
}

fn python(link: &Path, rt: &Path, args: &[&str]) -> (bool, String, String) {
    let o = Command::new(link)
        .env(pyhost::RUNTIME_ENV, rt)
        .args(args)
        .output()
        .unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

#[test]
fn the_app_executable_runs_the_runtime_python_isolated() {
    let Some(rt) = runtime() else {
        eprintln!("skipped: no runtime here (desktop/runtime/build-runtime.sh)");
        return;
    };
    let l = link("isolated");
    // -I as the media parser runs it: PYTHON* variables are ignored, the home still holds
    let (ok, out, err) = python(&l, &rt, &["-I", "-c",
        "import sys, json, ssl, ctypes, sqlite3; print(sys.executable); print(sys.prefix); print(sys.flags.isolated)"]);
    assert!(ok, "python did not run: {err}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines[0],
        l.to_string_lossy(),
        "sys.executable is the link, so what the node starts runs the same way"
    );
    assert_eq!(
        Path::new(lines[1]).canonicalize().unwrap(),
        rt.join("python").canonicalize().unwrap()
    );
    assert_eq!(lines[2], "1");
}

#[test]
fn what_python_starts_with_sys_executable_is_python_too() {
    let Some(rt) = runtime() else {
        eprintln!("skipped: no runtime here (desktop/runtime/build-runtime.sh)");
        return;
    };
    let l = link("child");
    // A clean environment, as the media parser and the connector host get (only the test's runtime
    // location is kept: a release finds the runtime beside its executable).
    let code = format!(
        "import subprocess, sys; r = subprocess.run([sys.executable, '-I', '-B', '-c', 'print(6 * 7)'], \
         capture_output=True, text=True, env={{'PATH': '/usr/bin:/bin', '{}': {:?}}}); \
         print(r.returncode, r.stdout.strip(), r.stderr.strip()[-300:])",
        pyhost::RUNTIME_ENV,
        rt.to_string_lossy()
    );
    let (ok, out, err) = python(&l, &rt, &["-c", &code]);
    assert!(ok, "{err}");
    assert!(out.starts_with("0 42"), "child: {out}");
}

#[test]
fn the_node_cli_starts_where_brahma_is_installed() {
    let Some(rt) = runtime() else {
        eprintln!("skipped: no runtime here (desktop/runtime/build-runtime.sh)");
        return;
    };
    let l = link("cli");
    let (ok, out, _) = python(
        &l,
        &rt,
        &[
            "-I",
            "-c",
            "import importlib.util as u; print(bool(u.find_spec('brahma')))",
        ],
    );
    assert!(ok);
    if out.trim() != "True" {
        eprintln!("skipped: Brahma is not installed in this runtime");
        return;
    }
    let (ok, out, err) = python(&l, &rt, &["-I", "-m", "brahma.cli", "--version"]);
    assert!(ok, "brahma --version failed: {err}");
    assert!(!out.trim().is_empty(), "brahma --version printed nothing");
}
