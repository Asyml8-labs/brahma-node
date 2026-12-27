#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Type-checks the app sources against the macOS SDK, Swift 6 strict concurrency, as far as that
# goes without an iOS SDK: the model, the Keychain store and the SwiftUI views. The UIKit and
# VisionKit files (IOSPlatform.swift, QRScanner.swift) and the iOS-only modifiers are inside
# `#if os(iOS)` and are NOT checked here; only Xcode with the iOS SDK checks them. Nor is
# OfflineEngine.swift (it needs BrahmaMobile.xcframework): the shim stands in for it.
set -eu
cd "$(dirname "$0")/.."
swift build --target BrahmaDevice >/dev/null
swift build --target BrahmaChat >/dev/null
mods="$(swift build --show-bin-path)/Modules"
swiftc -typecheck -swift-version 6 -target arm64-apple-macosx14.0 -I "$mods" \
  App/Brahma/*.swift App/TypecheckShim/MacShim.swift
echo "app sources type-check on macOS (iOS-only parts not checked)"
