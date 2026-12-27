// SPDX-License-Identifier: AGPL-3.0-only
use std::process::Command;

fn main() {
    // macOS: an extension module leaves the Python symbols to the interpreter that loads it.
    pyo3_build_config::add_extension_module_link_args();
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    println!("cargo:rerun-if-env-changed=VIRTUAL_ENV");
    println!("cargo:rerun-if-env-changed=PYO3_BUILD_EXTENSION_MODULE");

    // brahma supports Python 3.11 to 3.13 (pyproject requires-python). PyO3 builds against
    // PYO3_PYTHON, else the active venv, else `python3` on PATH, which on a Homebrew Mac can be
    // a newer Python. Built that way, the module can link that Python and crash the 3.12 venv
    // on import. Refuse the build instead.
    let cfg = pyo3_build_config::get();
    if let Some(exe) = cfg.executable() {
        let out = Command::new(exe)
            .args([
                "-c",
                "import sys; print(sys.version_info[0], sys.version_info[1])",
            ])
            .output();
        if let Ok(out) = out {
            let s = String::from_utf8_lossy(&out.stdout);
            let mut v = s.split_whitespace().filter_map(|n| n.parse::<u32>().ok());
            if let (Some(major), Some(minor)) = (v.next(), v.next()) {
                if major != 3 || !(11..=13).contains(&minor) {
                    panic!(
                        "brahma_native: PyO3 picked {exe}, which is Python {major}.{minor}; \
                         brahma needs 3.11 to 3.13. Build with the project venv: \
                         `PYO3_PYTHON=<repo>/.venv/bin/python`, or activate the venv, or use \
                         `uvx maturin develop --release -m native/py/Cargo.toml` from it."
                    );
                }
            }
        }
    }

    // Without the extension-module feature, PyO3 links libpython. That is right for
    // `cargo test`, and wrong for a file copied to brahma/_native.abi3.so.
    let ext = std::env::var_os("CARGO_FEATURE_EXTENSION_MODULE").is_some()
        || std::env::var_os("PYO3_BUILD_EXTENSION_MODULE").is_some();
    if !ext && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!(
            "cargo:warning=brahma_native links libpython in this build; do not copy it to \
             brahma/_native.abi3.so. Build the module with maturin or --features extension-module."
        );
    }
}
