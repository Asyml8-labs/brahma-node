#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Builds Brahma's engine for the iPhone and iPad app: native/mobile (Rust, with ggml's Metal
# backend) as a static library for devices and the Apple-silicon simulator, wrapped in
# App/BrahmaMobile.xcframework with its C header and a module map, so Swift can
# `import BrahmaMobile`. Run it on a Mac with Xcode and rustup, before `xcodegen`:
#
#   devices/apple/engine/build_xcframework.sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="$here/../App/BrahmaMobile.xcframework"
work="$repo/native/target/xcframework"
export IPHONEOS_DEPLOYMENT_TARGET=18.0       # the app's deployment target (App/project.yml)

rm -rf "$work" "$out"
mkdir -p "$work/include"
cp "$repo/native/mobile/include/brahma_mobile.h" "$work/include/"
cat > "$work/include/module.modulemap" <<'MAP'
module BrahmaMobile {
    header "brahma_mobile.h"
    link "c++"
    link framework "Foundation"
    link framework "Metal"
    link framework "MetalKit"
    export *
}
MAP

args=""
for target in aarch64-apple-ios aarch64-apple-ios-sim; do
    rustup target add "$target" >/dev/null
    BRAHMA_GGML_CPU=generic BRAHMA_GGML_GPU=metal \
        cargo build --manifest-path "$repo/native/Cargo.toml" -p brahma-mobile --release --target "$target"
    args="$args -library $repo/native/target/$target/release/libbrahma_mobile.a -headers $work/include"
done
# shellcheck disable=SC2086
xcodebuild -create-xcframework $args -output "$out"
echo "built $out"
