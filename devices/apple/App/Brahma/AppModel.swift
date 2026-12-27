// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaDevice
import Foundation
import Observation

/// The UIKit-facing pieces the model needs, behind a protocol so the model has no UIKit in it
/// (IOSPlatform.swift is the real one).
@MainActor protocol AppPlatform: AnyObject, Sendable {
    /// "ios" on iPhone, "ipados" on iPad (the Hello's platform field).
    var platformName: String { get }
    /// Bytes the OS still lets the app allocate (os_proc_available_memory), callable from any thread.
    var availableMemory: @Sendable () -> UInt64? { get }
    /// Asks for a few seconds to send Goodbye after the app leaves the screen.
    func beginBackgroundTask(_ name: String) -> Int
    func endBackgroundTask(_ token: Int)
    /// Reports the battery state and whether it is low (under 20 % or Low Power Mode).
    func startBatteryMonitoring(_ onChange: @escaping @MainActor @Sendable (BatteryState, Bool) -> Void)
}

/// The app's state: the pairing, the runner, and what the screen shows. Serving policy lives in
/// the package (ServingPolicy, AppConditions); this only wires UIKit and SwiftUI to it.
@MainActor @Observable final class AppModel {
    private(set) var link: AttachLink?
    private(set) var status = DeviceStatus()
    /// A link opened from outside the app (URL scheme), waiting for the owner to confirm it.
    var pendingLink: AttachLink?
    var pairingError: String?
    private(set) var enabled: Bool
    /// 0 = automatic (from available memory); otherwise at most this many GiB of weights.
    private(set) var budgetCapGiB: Int
    /// Off: also serve on battery (thermal back-off still applies).
    private(set) var chargingOnly: Bool

    let conditions: AppConditions
    @ObservationIgnored private let platform: AppPlatform
    @ObservationIgnored private var runner: DeviceRunner?
    @ObservationIgnored private var watcher: Task<Void, Never>?
    @ObservationIgnored private var scene: ScenePhaseState = .background
    @ObservationIgnored private let defaults = UserDefaults.standard

    static let appVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"

    init(platform: AppPlatform) {
        self.platform = platform
        conditions = AppConditions(memory: platform.availableMemory)
        enabled = defaults.object(forKey: "serving-enabled") as? Bool ?? true
        budgetCapGiB = defaults.integer(forKey: "budget-cap-gib")
        chargingOnly = defaults.object(forKey: "charging-only") as? Bool ?? true
        link = LinkStore.load()
        platform.startBatteryMonitoring { [weak self] b, low in self?.conditions.setBattery(b, low: low) }
    }

    // MARK: lifecycle

    func scenePhaseChanged(_ p: ScenePhaseState) {
        scene = p
        conditions.setScene(p)
        switch p {
        case .active: startIfNeeded()
        case .background: stop(reason: "app left the screen")
        case .inactive: break            // AppConditions gives a short grace, then the policy says Goodbye
        }
    }

    private func startIfNeeded() {
        guard runner == nil, enabled, let link, scene == .active else { return }
        let pcores = DeviceInfo.performanceCores()
        var policy = ServingPolicy(requireActive: true, requireCharging: chargingOnly, maxInflight: 4, threads: max(2, pcores))
        if budgetCapGiB > 0 { policy.maxBudget = UInt64(budgetCapGiB) << 30 }
        let config = SessionConfig(platform: platform.platformName, appVersion: Self.appVersion, deviceModel: DeviceInfo.model())
        let r = DeviceRunner(link: link, config: config, policy: policy, conditions: conditions, workers: 2)
        runner = r
        let updates = r.statusUpdates
        watcher = Task { [weak self] in
            for await s in updates {
                guard let self else { return }
                self.status = s
            }
        }
        Task { await r.start() }
    }

    private func stop(reason: String) {
        guard let r = runner else { return }
        runner = nil
        let token = platform.beginBackgroundTask("brahma-goodbye")
        let w = watcher
        watcher = nil
        Task { [platform] in
            await r.stop(reason: reason)
            w?.cancel()
            platform.endBackgroundTask(token)
        }
        status.state = .stopped
        status.experts = 0; status.heldBytes = 0; status.inflight = 0
    }

    private func restart(reason: String) {
        stop(reason: reason)
        startIfNeeded()
    }

    // MARK: owner actions

    /// A link the owner pasted or scanned in the app: paired at once.
    func pair(text: String) {
        do {
            adopt(try AttachLink.parse(text))
            pairingError = nil
        } catch {
            pairingError = (error as? LinkError)?.description ?? "That is not a pairing link."
        }
    }

    /// A link opened from another app (the brahma-attach:// URL scheme): any app or web page can
    /// open one, so it waits for the owner to confirm it on screen.
    func open(url: URL) {
        do { pendingLink = try AttachLink.parse(url.absoluteString) } catch {
            pairingError = (error as? LinkError)?.description ?? "That is not a pairing link."
        }
    }

    func confirmPending() {
        if let l = pendingLink { adopt(l) }
        pendingLink = nil
    }

    private func adopt(_ l: AttachLink) {
        stop(reason: "paired again")
        do { try LinkStore.save(l) } catch {
            pairingError = "Could not save the pairing in the Keychain."
            return
        }
        link = l
        status = DeviceStatus()
        startIfNeeded()
    }

    func unpair() {
        stop(reason: "unpaired")
        LinkStore.delete()
        link = nil
        status = DeviceStatus()
    }

    func setEnabled(_ on: Bool) {
        enabled = on
        defaults.set(on, forKey: "serving-enabled")
        if on { startIfNeeded() } else { stop(reason: "paused on the device") }
    }

    func setBudgetCap(_ gib: Int) {
        guard gib != budgetCapGiB else { return }
        budgetCapGiB = gib
        defaults.set(gib, forKey: "budget-cap-gib")
        if runner != nil { restart(reason: "memory limit changed") }
    }

    func setChargingOnly(_ on: Bool) {
        guard on != chargingOnly else { return }
        chargingOnly = on
        defaults.set(on, forKey: "charging-only")
        if runner != nil { restart(reason: "charging setting changed") }
    }
}
