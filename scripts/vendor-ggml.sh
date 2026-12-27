#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Refresh native/ggml-sys/ggml from upstream ggml (MIT): the core, the CPU backend and the GPU
# backends that BRAHMA_GGML_GPU builds (Metal, Vulkan, CUDA, HIP/ROCm; native/ggml-sys/build.rs).
#   scripts/vendor-ggml.sh <commit>
set -euo pipefail
commit="${1:?usage: scripts/vendor-ggml.sh <ggml commit>}"
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git clone --quiet https://github.com/ggml-org/ggml "$tmp/ggml"
git -C "$tmp/ggml" checkout --quiet "$commit"
dst=native/ggml-sys/ggml
rm -rf "$dst"
mkdir -p "$dst/src"
cp -r "$tmp/ggml/include" "$tmp/ggml/cmake" "$tmp/ggml/CMakeLists.txt" "$tmp/ggml/LICENSE" "$tmp/ggml/ggml.pc.in" "$dst/"
cp "$tmp"/ggml/src/*.c "$tmp"/ggml/src/*.cpp "$tmp"/ggml/src/*.h "$tmp"/ggml/src/*.in "$tmp/ggml/src/CMakeLists.txt" "$dst/src/"
for b in ggml-cpu ggml-metal ggml-vulkan ggml-cuda ggml-hip; do
    cp -r "$tmp/ggml/src/$b" "$dst/src/"
done
# our own changes, until upstream has them
for p in native/ggml-sys/patches/*.patch; do
    git apply "$p"
done
echo "upstream https://github.com/ggml-org/ggml commit $(git -C "$tmp/ggml" rev-parse --short HEAD) ($(git -C "$tmp/ggml" log -1 --format=%cs)): include/, cmake/, CMakeLists.txt, src/ core files, src/ggml-cpu/ and the GPU backends src/ggml-{metal,vulkan,cuda,hip}/. With the changes in native/ggml-sys/patches/. Refresh with scripts/vendor-ggml.sh." > "$dst/VENDOR"
echo "vendored ggml $(cat "$dst/VENDOR")"
