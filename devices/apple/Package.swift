// swift-tools-version:6.0
// SPDX-License-Identifier: AGPL-3.0-only
// Brahma light expert host for iPhone, iPad and (for development) macOS.
// The protocol is docs/attach-protocol.md; the golden vectors are devices/fixtures/v1.
//
// Tests use swift-testing. With Xcode selected, `swift test` just works. With Command Line
// Tools only, swift-testing ships in the CLT but is not on the default search paths: run
// `./test.sh` (it passes them to `swift test`).
import PackageDescription

let package = Package(
    name: "BrahmaDevice",
    platforms: [.iOS(.v18), .macOS(.v14)],
    products: [
        .library(name: "BrahmaDevice", targets: ["BrahmaDevice"]),
        .library(name: "BrahmaChat", targets: ["BrahmaChat"]),
        .executable(name: "brahma-device", targets: ["brahma-device"]),
    ],
    targets: [
        .target(name: "BrahmaDevice", path: "Sources/BrahmaDevice"),
        .executableTarget(name: "brahma-device", dependencies: ["BrahmaDevice"], path: "Sources/brahma-device"),
        .testTarget(name: "BrahmaDeviceTests", dependencies: ["BrahmaDevice"], path: "Tests/BrahmaDeviceTests"),
        // chat with the desktop node and the on-device model (Foundation only)
        .target(name: "BrahmaChat", path: "Sources/BrahmaChat"),
        .testTarget(name: "BrahmaChatTests", dependencies: ["BrahmaChat"], path: "Tests/BrahmaChatTests"),
    ]
)
