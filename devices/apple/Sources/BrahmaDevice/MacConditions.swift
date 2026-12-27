// SPDX-License-Identifier: AGPL-3.0-only
#if os(macOS)
import Foundation
import IOKit.ps
import os

/// macOS adapter for the CLI: always "on screen", charging = on AC power (desktops always are),
/// thermal from ProcessInfo, no OS memory limit (the budget is configured).
public final class MacConditions: DeviceConditions {
    private let cache = OSAllocatedUnfairLock<(at: UInt64, charging: Bool)?>(initialState: nil)

    public init() {}

    public func snapshot() -> ConditionSnapshot {
        ConditionSnapshot(active: true, charging: onACPower(), thermal: Thermal(ProcessInfo.processInfo.thermalState), availableMemory: nil)
    }

    private func onACPower() -> Bool {
        let now = DispatchTime.now().uptimeNanoseconds
        if let c = cache.withLock({ $0 }), now - c.at < 2_000_000_000 { return c.charging }
        var ac = true
        if let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
           let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String? {
            ac = type == kIOPSACPowerValue
        }
        let result = ac
        cache.withLock { $0 = (now, result) }
        return result
    }
}
#endif
