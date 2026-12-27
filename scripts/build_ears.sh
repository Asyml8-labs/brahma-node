#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Build Brahma's ears listener (Apple SpeechAnalyzer, on-device speech-to-text, macOS 26+).
# Output: brahma/senses/ears_listener/.build/release/ears. `brahma senses build` runs this.
# Needs the Xcode command line tools (xcode-select --install) for `swift`.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
pkg="$here/brahma/senses/ears_listener"
if [ "$(uname -s)" != "Darwin" ]; then
  echo "ears needs macOS 26 or later; this machine uses Parakeet for speech-to-text instead." >&2
  exit 2
fi
major=$(sw_vers -productVersion | cut -d. -f1)
if [ "$major" -lt 26 ]; then
  echo "ears needs macOS 26 or later (this is $(sw_vers -productVersion)); Parakeet is used instead." >&2
  exit 2
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "swift not found: install the Xcode command line tools with: xcode-select --install" >&2
  exit 3
fi
cd "$pkg"
swift build -c release
echo "$pkg/.build/release/ears"
