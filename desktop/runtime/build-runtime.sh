#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# The macOS DMG's runtime builder, as Mybrahma 0.1.0 had it (.github/workflows/desktop-macos.yml runs
# it): build_runtime.py with the starter model included. One builder does the work for every platform.
#
#   desktop/runtime/build-runtime.sh [OUT]          OUT defaults to desktop/src-tauri/runtime
#   ARCH=x86_64 desktop/runtime/build-runtime.sh    an Intel Mac runtime from an Apple silicon Mac
#   STARTER=none ...                                no starter model (the app downloads it at first launch)
#   STARTER_FROM=~/.brahma/models/minicpm5-15b-a2.5b ... reuse a converted starter instead of converting it
#   REQUIRE_NATIVE=1 ...                            fail when the native kernels don't build (CI does)
#
# Needs python3 3.9 or later, uv (install.sh pins 0.12.23) and, for the native kernels, a Rust toolchain
# (cargo on PATH, or ~/.brahma/cargo from install.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$HOME/.brahma/cargo/bin/cargo" ] && ! command -v cargo >/dev/null 2>&1; then
  export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.brahma/rustup}" CARGO_HOME="${CARGO_HOME:-$HOME/.brahma/cargo}"
  export PATH="$CARGO_HOME/bin:$PATH"
fi
ARGS=(--starter "${STARTER:-minicpm5-15b}")
[ -n "${1:-}" ] && ARGS+=(--out "$1")
exec python3 "$HERE/build_runtime.py" "${ARGS[@]}"
