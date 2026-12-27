// SPDX-License-Identifier: AGPL-3.0-only
// No console window on Windows in a release build.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // Started as `mybrahma-python`: this process is the node's Python, not the app (src/pyhost.rs).
    #[cfg(unix)]
    if let Some(code) = mybrahma_lib::pyhost::run_if_python() {
        std::process::exit(code);
    }
    mybrahma_lib::run()
}
