// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
import os

/// The app's view of the scene, mirrored from SwiftUI's ScenePhase.
public enum ScenePhaseState: Sendable, Equatable { case active, inactive, background }

/// Mirrored from UIDevice.BatteryState.
public enum BatteryState: Sendable, Equatable { case unknown, unplugged, charging, full }

/// The iPhone and iPad adapter's logic, kept here so it is tested on macOS. The app feeds it
/// scene and battery changes on the main actor; the runner reads snapshots from any thread.
///
/// * Serving needs the app on screen: scene phase `.active`. A short `.inactive` spell (Control
///   Center, a notification, the app switcher peek) counts as on screen for `inactiveGrace`, so a
///   glance at a banner does not drop the parent; `.background` is off screen at once.
/// * Charging means plugged in: `.charging` or `.full` (a full battery on the charger).
/// * Thermal state and available memory are read live when a snapshot is taken.
public final class AppConditions: DeviceConditions {
    private struct State: Sendable {
        var phase: ScenePhaseState = .background
        var inactiveSince: ContinuousClock.Instant?
        var battery: BatteryState = .unknown
        var lowBattery = false
    }
    private let state = OSAllocatedUnfairLock(initialState: State())
    private let inactiveGrace: Duration
    private let thermal: @Sendable () -> Thermal
    private let memory: @Sendable () -> UInt64?
    private let now: @Sendable () -> ContinuousClock.Instant

    public init(inactiveGrace: Duration = .seconds(2),
                thermal: @escaping @Sendable () -> Thermal = { Thermal(ProcessInfo.processInfo.thermalState) },
                memory: @escaping @Sendable () -> UInt64?,
                now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }) {
        self.inactiveGrace = inactiveGrace; self.thermal = thermal; self.memory = memory; self.now = now
    }

    public func setScene(_ p: ScenePhaseState) {
        let t = now()
        state.withLock { s in
            if p == .inactive && s.phase != .inactive { s.inactiveSince = t }
            if p != .inactive { s.inactiveSince = nil }
            s.phase = p
        }
    }

    public func setBattery(_ b: BatteryState, low: Bool = false) { state.withLock { $0.battery = b; $0.lowBattery = low } }

    public func snapshot() -> ConditionSnapshot {
        let t = now()
        let (phase, since, battery, low) = state.withLock { ($0.phase, $0.inactiveSince, $0.battery, $0.lowBattery) }
        let active: Bool
        switch phase {
        case .active: active = true
        case .inactive: active = since.map { t - $0 < inactiveGrace } ?? false
        case .background: active = false
        }
        return ConditionSnapshot(active: active, charging: battery == .charging || battery == .full, lowBattery: low,
                                 thermal: thermal(), availableMemory: memory())
    }
}
