#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Runs the package tests (swift-testing) on a Mac. With Xcode selected this is plain
# `swift test`. With Command Line Tools only, swift-testing is in the CLT but off the default
# search paths, so they are passed here. Extra arguments go to `swift test`
# (e.g. ./test.sh --filter Session, ./test.sh -c release).
set -eu
cd "$(dirname "$0")"
dev="$(xcode-select -p 2>/dev/null || true)"
case "$dev" in
  */CommandLineTools)
    fw="$dev/Library/Developer/Frameworks"
    lib="$dev/Library/Developer/usr/lib"
    exec swift test -Xswiftc -F -Xswiftc "$fw" -Xlinker -F -Xlinker "$fw" \
      -Xlinker -rpath -Xlinker "$fw" -Xlinker -rpath -Xlinker "$lib" "$@"
    ;;
  *)
    exec swift test "$@"
    ;;
esac
