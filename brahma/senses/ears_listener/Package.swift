// swift-tools-version:6.0
// SPDX-License-Identifier: AGPL-3.0-only
import PackageDescription

let package = Package(
    name: "ears",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(
            name: "ears",
            path: "Sources/ears",
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [
                // Embed an Info.plist so macOS shows proper mic/speech permission prompts.
                .unsafeFlags(["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT",
                              "-Xlinker", "__info_plist", "-Xlinker", "Info.plist"])
            ]
        )
    ]
)
