// SPDX-License-Identifier: AGPL-3.0-only
#if os(iOS)
import BrahmaDevice
import os
import UIKit

/// UIKit for AppModel: battery monitoring, the idle timer, background time for Goodbye, and the
/// per-app memory limit.
@MainActor final class IOSPlatform: AppPlatform {
    private var batteryObservers: [NSObjectProtocol] = []
    private var backgroundTasks: [Int: UIBackgroundTaskIdentifier] = [:]
    private var nextTask = 1

    var platformName: String { UIDevice.current.userInterfaceIdiom == .pad ? "ipados" : "ios" }

    var availableMemory: @Sendable () -> UInt64? {
        // What the app may still allocate before the OS ends it (it rises with the
        // increased-memory-limit entitlement). Thread-safe; read on every policy poll.
        { UInt64(os_proc_available_memory()) }
    }

    func beginBackgroundTask(_ name: String) -> Int {
        let key = nextTask
        nextTask += 1
        // The expiration handler runs on the main thread.
        let id = UIApplication.shared.beginBackgroundTask(withName: name) { [weak self] in
            MainActor.assumeIsolated { self?.endBackgroundTask(key) }
        }
        if id != .invalid { backgroundTasks[key] = id }
        return key
    }

    func endBackgroundTask(_ token: Int) {
        if let id = backgroundTasks.removeValue(forKey: token) { UIApplication.shared.endBackgroundTask(id) }
    }

    private static func map(_ s: UIDevice.BatteryState) -> BatteryState {
        switch s {
        case .charging: .charging
        case .full: .full
        case .unplugged: .unplugged
        default: .unknown
        }
    }

    func startBatteryMonitoring(_ onChange: @escaping @MainActor @Sendable (BatteryState, Bool) -> Void) {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let report: @MainActor @Sendable () -> Void = {
            let d = UIDevice.current
            // batteryLevel is -1 when unknown: not low.
            let low = (d.batteryLevel >= 0 && d.batteryLevel < 0.2) || ProcessInfo.processInfo.isLowPowerModeEnabled
            onChange(Self.map(d.batteryState), low)
        }
        report()
        batteryObservers = [UIDevice.batteryStateDidChangeNotification, UIDevice.batteryLevelDidChangeNotification,
                            Notification.Name.NSProcessInfoPowerStateDidChange].map {
            NotificationCenter.default.addObserver(forName: $0, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { report() }
            }
        }
    }
}
#endif
