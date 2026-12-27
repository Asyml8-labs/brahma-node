// SPDX-License-Identifier: AGPL-3.0-only
fn main() {
    // macOS: the app's executable also runs the node's Python on its main thread (src/pyhost.rs).
    // Give that thread a 16 MiB stack, as CPython's own macOS build links python3
    // (-Wl,-stack_size,1000000), instead of the 8 MiB default, so deep recursion raises
    // RecursionError rather than crashing the node.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg-bins=-Wl,-stack_size,0x1000000");
    }
    tauri_build::build()
}
