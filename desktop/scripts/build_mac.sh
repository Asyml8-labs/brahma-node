#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Build Mybrahma for a Mac from this checkout and prove it: the packaged node starts and answers
# a chat, then 8 chats at once five times over (they share experts on the GPU), and the app's signature
# is intact. Run it on an Apple silicon Mac.
#
#   desktop/scripts/build_mac.sh MODEL_DIR [OUT]
#
# ARCH=x86_64 builds the Intel app instead, and tests it under Rosetta: that has no Intel Mac's GPU, so try
# the result on a real one too. That app has no voice (docs/voice.md).
#
# MODEL_DIR is a converted model for the chat test. OUT (default ~/Desktop/mybrahma-mac-<commit>) gets the
# DMG, the updater's .app.tar.gz (its signature is made elsewhere, with the updater key) and
# smoke.json. UPDATER_PUBKEY sets the updater's public key; without it the app never updates itself.
#
# The app is signed ad hoc (identity "-") until there is a Developer ID. An app with no signature at all
# is reported as damaged once it has been downloaded, with no way to open it. Hardened runtime is off:
# with an ad hoc signature it refuses the runtime's own libraries, which have no Team ID to match.
set -euo pipefail
MODEL=${1:?usage: build_mac.sh MODEL_DIR [OUT]}
[ -f "$MODEL/arch.json" ] || { echo "$MODEL holds no arch.json: not a converted model" >&2; exit 1; }
MODEL=$(cd "$MODEL" && pwd)
cd "$(dirname "$0")/../.."
OUT=${2:-$HOME/Desktop/mybrahma-mac-$(git rev-parse --short=8 HEAD)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
ARCH=${ARCH:-arm64}
case $ARCH in
  arm64) TARGET=aarch64-apple-darwin FLOOR=14.0 ;;
  x86_64) TARGET=x86_64-apple-darwin FLOOR=13.0; arch -x86_64 /usr/bin/true ;;       # fails without Rosetta
  *) echo "ARCH is arm64 or x86_64" >&2; exit 1 ;;
esac
# Every compiler here builds for the oldest macOS the app supports. rustc's own default for Intel is 10.12,
# where Swift isn't part of macOS: the engine then looks for Swift's libraries in the app and doesn't start.
export MACOSX_DEPLOYMENT_TARGET=$FLOOR
BUNDLE=desktop/src-tauri/target/$TARGET/release/bundle
APP=$BUNDLE/macos/Mybrahma.app

echo "== runtime"
python3 desktop/runtime/build_runtime.py --arch "$ARCH" --require-native
python3 desktop/runtime/sign_runtime.py -       # the firewall cuts calls to an unsigned program
echo "== app and DMG"
CONFIG=$(mktemp)
printf '{"plugins":{"updater":{"pubkey":"%s"}},"bundle":{"macOS":{"signingIdentity":"-","hardenedRuntime":false,"minimumSystemVersion":"%s"}}}' \
  "${UPDATER_PUBKEY:-}" "$FLOOR" > "$CONFIG"
rm -rf "$BUNDLE"
(cd desktop && npm ci --no-audit --no-fund && CI=true npx tauri build --bundles app,dmg --target "$TARGET" --config "$CONFIG")
rm -f "$CONFIG"
codesign --verify --deep --strict "$APP"        # passes over the runtime's programs, so they are checked next
python3 desktop/runtime/sign_runtime.py --check "$APP/Contents/Resources/runtime"
cp "$BUNDLE"/dmg/*.dmg "$OUT/Mybrahma-macos-$ARCH.dmg"
COPYFILE_DISABLE=1 tar -czf "$OUT/Mybrahma-macos-$ARCH.app.tar.gz" -C "$BUNDLE/macos" Mybrahma.app
echo "== the packaged node answers a chat, then 8 at once"
python3 desktop/scripts/smoke_node.py "$APP/Contents/Resources/runtime" \
  --artifact "$OUT/Mybrahma-macos-$ARCH.dmg" --out "$OUT/smoke.json" --model "$MODEL" --timeout 1200 --rounds 5
echo "BUILT $OUT"
