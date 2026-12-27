// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
import os

/// Device thermal state as sent in Capabilities/Heartbeat: 0 nominal, 1 fair, 2 serious, 3 critical
/// (the same order as ProcessInfo.ThermalState).
public enum Thermal: UInt32, Sendable, Comparable, CustomStringConvertible {
    case nominal = 0, fair, serious, critical

    public static func < (a: Thermal, b: Thermal) -> Bool { a.rawValue < b.rawValue }

    public init(_ s: ProcessInfo.ThermalState) {
        switch s {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .critical
        }
    }

    public var description: String {
        switch self { case .nominal: "nominal"; case .fair: "fair"; case .serious: "serious"; case .critical: "critical" }
    }
}

/// What the platform says about the device right now. The app and the CLI fill it in through a
/// `DeviceConditions` adapter; the policy below is the same everywhere and tested on macOS.
public struct ConditionSnapshot: Sendable, Equatable {
    /// The app is on screen and active (iOS: scene phase .active; a visible Split View or Stage
    /// Manager window counts). Always true for the macOS CLI.
    public var active: Bool
    public var charging: Bool
    /// On battery and low (iOS: under 20 %, or Low Power Mode on): never serve then.
    public var lowBattery: Bool
    public var thermal: Thermal
    /// Bytes the OS will still let this process allocate (iOS: os_proc_available_memory()),
    /// or nil where there is no such limit (macOS: the budget is configured).
    public var availableMemory: UInt64?

    public init(active: Bool, charging: Bool, lowBattery: Bool = false, thermal: Thermal, availableMemory: UInt64?) {
        self.active = active; self.charging = charging; self.lowBattery = lowBattery
        self.thermal = thermal; self.availableMemory = availableMemory
    }
}

/// The platform adapter: a cheap, thread-safe read of the current conditions.
public protocol DeviceConditions: Sendable {
    func snapshot() -> ConditionSnapshot
}

/// Conditions set by the owner (tests, the CLI, the app's main-actor observers). Thread-safe.
public final class ManualConditions: DeviceConditions {
    private let lock = OSAllocatedUnfairLock<ConditionSnapshot>(initialState: .init(active: true, charging: true, thermal: .nominal, availableMemory: nil))

    public init(_ s: ConditionSnapshot = .init(active: true, charging: true, thermal: .nominal, availableMemory: nil)) {
        lock.withLock { $0 = s }
    }

    public func snapshot() -> ConditionSnapshot { lock.withLock { $0 } }
    public func update(_ f: @Sendable (inout ConditionSnapshot) -> Void) { lock.withLock { f(&$0) } }
}

/// Whether to serve, and with what, given the conditions. Pure and deterministic.
public struct ServingDecision: Sendable, Equatable {
    public var serve: Bool
    /// Why not, when `serve` is false ("not charging", "app is not on screen", ...).
    public var reason: String?
    public var budgetBytes: UInt64
    public var maxInflight: Int
    public var threads: Int
    public var charging: Bool
    public var thermal: Thermal
}

public struct ServingPolicy: Sendable, Equatable {
    /// iPhone and iPad: serve only while the app is on screen and charging.
    public var requireActive: Bool
    public var requireCharging: Bool
    /// A fixed weight budget (macOS: --budget-mb). When nil the budget comes from available memory.
    public var fixedBudget: UInt64?
    /// Share of the memory the OS still allows that weights may take, after the headroom.
    public var memoryFraction: Double
    /// Memory left alone for the app, the OS and the network buffers.
    public var memoryHeadroom: UInt64
    /// Never more than this (even with a large increased-memory limit).
    public var maxBudget: UInt64
    /// Budgets are rounded down to this, so a budget does not flap with every allocation.
    public var budgetQuantum: UInt64
    public var maxInflight: Int
    public var threads: Int

    public static let mib: UInt64 = 1 << 20

    public init(requireActive: Bool = true, requireCharging: Bool = true, fixedBudget: UInt64? = nil,
                memoryFraction: Double = 0.7, memoryHeadroom: UInt64 = 512 << 20, maxBudget: UInt64 = 12 << 30,
                budgetQuantum: UInt64 = 64 << 20, maxInflight: Int = 4, threads: Int = 4) {
        self.requireActive = requireActive; self.requireCharging = requireCharging; self.fixedBudget = fixedBudget
        self.memoryFraction = memoryFraction; self.memoryHeadroom = memoryHeadroom; self.maxBudget = maxBudget
        self.budgetQuantum = budgetQuantum; self.maxInflight = max(1, maxInflight); self.threads = max(1, threads)
    }

    /// `heldBytes` is what this device already holds. The OS counts it as used, so it is added back:
    /// the budget is a share of the memory the app would have with no weights, for all weights,
    /// held and to come. (Adding it to a share of what is left instead would let the budget creep
    /// up to all free memory as the parent fills it.)
    public func decide(_ s: ConditionSnapshot, heldBytes: UInt64 = 0) -> ServingDecision {
        var d = ServingDecision(serve: true, reason: nil, budgetBytes: 0, maxInflight: maxInflight, threads: threads,
                                charging: s.charging, thermal: s.thermal)
        if let fixed = fixedBudget {
            d.budgetBytes = min(fixed, maxBudget)
        } else if let avail = s.availableMemory {
            let whole = avail &+ heldBytes
            let spare = whole > memoryHeadroom ? whole - memoryHeadroom : 0
            let b = UInt64(Double(spare) * memoryFraction)
            d.budgetBytes = min(b / budgetQuantum * budgetQuantum, maxBudget)
        }
        switch s.thermal {
        case .critical:
            d.serve = false; d.reason = "device is too hot"
        case .serious:                                   // back off: one call at a time, half the threads
            d.maxInflight = 1; d.threads = max(1, threads / 2)
        default: break
        }
        if !s.charging && s.lowBattery { d.serve = false; d.reason = "battery low" }
        if requireCharging && !s.charging { d.serve = false; d.reason = "not charging" }
        if requireActive && !s.active { d.serve = false; d.reason = "app is not on screen" }
        if d.serve && d.budgetBytes == 0 { d.serve = false; d.reason = "no memory to spare" }
        return d
    }

    /// Whether a change is worth a new Capabilities frame: serving limits, charging or thermal
    /// changed, or the budget moved by more than a quantum (hysteresis against allocator noise).
    public static func capabilitiesChanged(_ a: ServingDecision, _ b: ServingDecision, quantum: UInt64 = 64 << 20) -> Bool {
        if a.maxInflight != b.maxInflight || a.threads != b.threads || a.charging != b.charging || a.thermal != b.thermal { return true }
        let diff = a.budgetBytes > b.budgetBytes ? a.budgetBytes - b.budgetBytes : b.budgetBytes - a.budgetBytes
        return diff > quantum
    }
}
