// SPDX-License-Identifier: AGPL-3.0-only
//! Builds the webcam's own-language part on a Mac and on Windows. Linux needs none.

fn main() {
    println!("cargo:rerun-if-changed=src/webcam");
    let system = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let mut c = cc::Build::new();
    match system.as_str() {
        "macos" => {
            c.file("src/webcam/mac.m")
                .flag("-fobjc-arc")
                .compile("brahma_webcam");
            for f in ["AVFoundation", "CoreMedia", "CoreVideo", "Foundation"] {
                println!("cargo:rustc-link-lib=framework={f}");
            }
        }
        "windows" => {
            c.cpp(true)
                .std("c++17")
                .file("src/webcam/windows.cpp")
                .compile("brahma_webcam");
            for l in ["mfuuid", "ole32"] {
                println!("cargo:rustc-link-lib={l}");
            }
        }
        _ => {}
    }
}
