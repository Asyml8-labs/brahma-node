// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
import os
import Testing
@testable import BrahmaDevice

@Suite struct PolicyTests {
    static let gib: UInt64 = 1 << 30, mib: UInt64 = 1 << 20
    let ios = ServingPolicy(requireActive: true, requireCharging: true, fixedBudget: nil, maxInflight: 4, threads: 6)

    func snap(active: Bool = true, charging: Bool = true, thermal: Thermal = .nominal, avail: UInt64? = 4 << 30) -> ConditionSnapshot {
        .init(active: active, charging: charging, thermal: thermal, availableMemory: avail)
    }

    @Test func servesOnlyOnScreenAndCharging() {
        #expect(ios.decide(snap()).serve)
        #expect(ios.decide(snap(charging: false)) .reason == "not charging")
        #expect(!ios.decide(snap(charging: false)).serve)
        #expect(ios.decide(snap(active: false)).reason == "app is not on screen")
        #expect(ios.decide(snap(active: false, charging: false)).reason == "app is not on screen")
        // The macOS CLI may serve on battery when asked to.
        let mac = ServingPolicy(requireActive: false, requireCharging: false, fixedBudget: 512 * Self.mib)
        #expect(mac.decide(snap(active: false, charging: false, avail: nil)).serve)
        // The app with "Serve only while charging" off: on battery yes, off screen still no.
        var onBattery = ios
        onBattery.requireCharging = false
        #expect(onBattery.decide(snap(charging: false)).serve)
        #expect(onBattery.decide(snap(active: false, charging: false)).reason == "app is not on screen")
        // A low battery (or Low Power Mode) stops it; on the charger a low battery does not matter.
        let low = ConditionSnapshot(active: true, charging: false, lowBattery: true, thermal: .nominal, availableMemory: 4 << 30)
        #expect(onBattery.decide(low).reason == "battery low")
        var lowCharging = low
        lowCharging.charging = true
        #expect(onBattery.decide(lowCharging).serve)
    }

    @Test func thermalBackOff() {
        let fair = ios.decide(snap(thermal: .fair))
        #expect(fair.serve && fair.maxInflight == 4 && fair.threads == 6)
        let serious = ios.decide(snap(thermal: .serious))
        #expect(serious.serve && serious.maxInflight == 1 && serious.threads == 3 && serious.thermal == .serious)
        let critical = ios.decide(snap(thermal: .critical))
        #expect(!critical.serve && critical.reason == "device is too hot")
        #expect(Thermal(ProcessInfo.ThermalState.serious) == .serious && Thermal.fair < .serious)
    }

    @Test func budgetComesFromAvailableMemoryAndDoesNotCreep() {
        // 4 GiB available, 512 MiB headroom, 70 %, rounded down to 64 MiB: 2,496 MiB.
        let d0 = ios.decide(snap(avail: 4 * Self.gib))
        #expect(d0.budgetBytes == 2496 * Self.mib)
        // The parent fills it: the OS now reports less available, but held weights are added back,
        // so the budget stays put instead of shrinking (or creeping up).
        let d1 = ios.decide(snap(avail: 4 * Self.gib - d0.budgetBytes), heldBytes: d0.budgetBytes)
        #expect(d1.budgetBytes == d0.budgetBytes)
        // Memory pressure from elsewhere shrinks it.
        let d2 = ios.decide(snap(avail: 1 * Self.gib), heldBytes: d0.budgetBytes)
        #expect(d2.budgetBytes < d0.budgetBytes)
        // Nothing to spare: not serving.
        let d3 = ios.decide(snap(avail: 300 * Self.mib))
        #expect(!d3.serve && d3.budgetBytes == 0 && d3.reason == "no memory to spare")
        // Capped (a 16 GB iPad with the increased-memory limit still stops at maxBudget).
        var p = ios; p.maxBudget = 2 * Self.gib
        #expect(p.decide(snap(avail: 14 * Self.gib)).budgetBytes == 2 * Self.gib)
    }

    @Test func fixedBudgetOnMac() {
        let mac = ServingPolicy(requireActive: false, requireCharging: false, fixedBudget: 512 * Self.mib)
        #expect(mac.decide(snap(avail: nil)).budgetBytes == 512 * Self.mib)
        #expect(mac.decide(snap(avail: 64 * Self.gib)).budgetBytes == 512 * Self.mib)
        // No limit known and none configured: nothing to hold.
        let none = ServingPolicy(requireActive: false, requireCharging: false)
        #expect(!none.decide(snap(avail: nil)).serve)
    }

    @Test func capabilitiesHysteresis() {
        let a = ios.decide(snap(avail: 4 * Self.gib))
        var b = a
        b.budgetBytes += 64 * Self.mib
        #expect(!ServingPolicy.capabilitiesChanged(a, b))
        b.budgetBytes += 64 * Self.mib
        #expect(ServingPolicy.capabilitiesChanged(a, b))
        var c = a; c.charging.toggle()
        #expect(ServingPolicy.capabilitiesChanged(a, c))
        #expect(ServingPolicy.capabilitiesChanged(a, ios.decide(snap(thermal: .serious, avail: 4 * Self.gib))))
    }

    @Test func backoff() {
        let b = Backoff(base: 0.5, cap: 30)
        #expect(b.delay(attempt: 0, random: 1) == 0.5)
        #expect(b.delay(attempt: 3, random: 1) == 4)
        #expect(b.delay(attempt: 30, random: 1) == 30)
        #expect(b.delay(attempt: 30, random: 0) == 0.25)        // never zero: no tight reconnect loop
        #expect(b.delay(attempt: 5, random: 0.5) == 8)
    }

    @Test func manualConditionsAreThreadSafe() async {
        let c = ManualConditions()
        await withTaskGroup(of: Void.self) { g in
            for i in 0..<100 { g.addTask { c.update { $0.charging = i % 2 == 0 } ; _ = c.snapshot() } }
        }
        c.update { $0.thermal = .serious }
        #expect(c.snapshot().thermal == .serious)
    }

    @Test func appConditionsMirrorSceneAndBattery() {
        let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
        let c = AppConditions(inactiveGrace: .seconds(2), thermal: { .fair }, memory: { 3 << 30 }, now: { clock.withLock { $0 } })
        #expect(!c.snapshot().active && !c.snapshot().charging)              // launched: background, battery unknown
        c.setScene(.active); c.setBattery(.charging)
        #expect(c.snapshot() == .init(active: true, charging: true, thermal: .fair, availableMemory: 3 << 30))
        c.setBattery(.full)
        #expect(c.snapshot().charging)
        c.setBattery(.unplugged)
        #expect(!c.snapshot().charging)
        c.setBattery(.charging)
        c.setScene(.inactive)                                                 // a banner or Control Center
        clock.withLock { $0 += .seconds(1) }
        #expect(c.snapshot().active)
        c.setScene(.inactive)                                                 // repeated: the grace does not restart
        clock.withLock { $0 += .milliseconds(1500) }
        #expect(!c.snapshot().active)
        c.setScene(.active)
        #expect(c.snapshot().active)
        c.setScene(.background)                                               // off screen at once
        #expect(!c.snapshot().active)
        let policy = ServingPolicy()
        #expect(policy.decide(c.snapshot()).reason == "app is not on screen")
        c.setScene(.active)
        #expect(policy.decide(c.snapshot()).serve)
    }
}
