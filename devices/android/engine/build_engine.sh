#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Builds Brahma's engine for the Android app: libbrahma_mobile.so (native/mobile, Rust) and the JNI
# shim libbrahma_chat.so (chat_jni.c) for each ABI, into app/build/engine/jniLibs/<abi>/, which
# app/build.gradle.kts packages. Needs the Android NDK (ANDROID_NDK_HOME) and rustup.
#
#   devices/android/engine/build_engine.sh            # arm64-v8a (phones) and x86_64 (emulator)
#   ABIS=arm64-v8a devices/android/engine/build_engine.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="$here/../app/build/engine/jniLibs"
api=29                                     # the app's minSdk
ndk="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the Android NDK}"
host="$(uname -s | tr '[:upper:]' '[:lower:]')-x86_64"
tc="$ndk/toolchains/llvm/prebuilt/$host"
[ -d "$tc" ] || { echo "no NDK toolchain at $tc" >&2; exit 1; }

for abi in ${ABIS:-arm64-v8a x86_64}; do
    case "$abi" in
        arm64-v8a) target=aarch64-linux-android ;;
        x86_64) target=x86_64-linux-android ;;
        *) echo "unknown ABI $abi" >&2; exit 1 ;;
    esac
    rustup target add "$target" >/dev/null
    cc="$tc/bin/${target}${api}-clang"
    up="$(echo "$target" | tr '[:lower:]-' '[:upper:]_')"
    export "CC_${target//-/_}=$cc" "CXX_${target//-/_}=${cc}++" "AR_${target//-/_}=$tc/bin/llvm-ar"
    export "CARGO_TARGET_${up}_LINKER=$cc"
    # ship to every phone of the ABI, CPU kernels only (ggml's Vulkan backend comes later)
    BRAHMA_GGML_CPU=generic BRAHMA_GGML_GPU=none \
        cargo build --manifest-path "$repo/native/Cargo.toml" -p brahma-mobile --release --target "$target"
    mkdir -p "$out/$abi"
    lib="$repo/native/target/$target/release/libbrahma_mobile.so"
    "$tc/bin/llvm-strip" -o "$out/$abi/libbrahma_mobile.so" "$lib"
    "$cc" -shared -fPIC -O2 -Wall -Wextra -Werror -I"$repo/native/mobile/include" "$here/chat_jni.c" \
        -L"$out/$abi" -lbrahma_mobile -o "$out/$abi/libbrahma_chat.so"
    # the NDK's libc++ when ggml's C++ needs it
    stl="$tc/sysroot/usr/lib/$target/libc++_shared.so"
    if "$tc/bin/llvm-readelf" -d "$out/$abi/libbrahma_mobile.so" | grep -q 'libc++_shared'; then cp "$stl" "$out/$abi/"; fi
    ls -la "$out/$abi"
done
