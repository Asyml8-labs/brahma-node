// SPDX-License-Identifier: AGPL-3.0-only
// Not part of the app. Lets typecheck-macos.sh type-check the app's model and views with the
// macOS SDK (no iOS SDK on a Command Line Tools-only Mac): it stands in for IOSPlatform, which
// is UIKit and compiles to nothing on macOS.
#if os(macOS)
import BrahmaDevice
import Foundation

@MainActor final class IOSPlatform: AppPlatform {
    var platformName: String { "macos" }
    var availableMemory: @Sendable () -> UInt64? { { nil } }
    func beginBackgroundTask(_ name: String) -> Int { 0 }
    func endBackgroundTask(_ token: Int) {}
    func startBatteryMonitoring(_ onChange: @escaping @MainActor @Sendable (BatteryState, Bool) -> Void) { onChange(.charging, false) }
}
#endif

#if !canImport(BrahmaMobile)
import BrahmaChat

/// Stands in for OfflineEngine.swift, which needs BrahmaMobile.xcframework (an iOS build).
final class OfflineEngine: ChatEngine, @unchecked Sendable {
    let source = "device"
    let model = ""
    static func open(dir: URL, expertBudgetMB: Int, threads: Int) throws -> OfflineEngine { throw ChatError("no engine") }
    func reply(turns: [Turn], attachments: [Attachment], speak: Bool,
               sink: @escaping @Sendable (ChatEvent) -> Bool) async throws -> ReplySummary { ReplySummary(reason: "stop") }
}
#endif
