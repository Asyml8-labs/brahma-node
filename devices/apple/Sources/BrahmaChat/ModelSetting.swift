// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// The node's model setting. Every node starts on the default model. In Settings the user can pick
/// any catalog model this device runs alone, from its latest profile (its RAM and free storage);
/// the others show as needing assist from more linked nodes.
public enum ModelSetting {
    /// The default model until the catalog has a phone-size model.
    public static let defaultKey = "granite-3.1-1b-a400m"

    /// A catalog model's sizes: the dense part held in RAM, and every file on disk.
    public struct Model: Sendable, Equatable, Hashable {
        public var key: String
        public var denseBytes: Int64
        public var totalBytes: Int64
        public init(key: String, denseBytes: Int64, totalBytes: Int64) {
            self.key = key; self.denseBytes = denseBytes; self.totalBytes = totalBytes
        }
    }

    /// The device as last profiled.
    public struct Profile: Sendable, Equatable {
        public var ramBytes: Int64
        public var freeDiskBytes: Int64
        public init(ramBytes: Int64, freeDiskBytes: Int64) { self.ramBytes = ramBytes; self.freeDiskBytes = freeDiskBytes }
    }

    public enum Fit: String, Sendable {
        /// the whole model fits in RAM
        case ram
        /// the dense part fits in RAM, the experts stream from storage
        case disk
        /// needs other nodes' memory: pick it after linking devices
        case assist
    }

    /// Share of RAM the model may use: the OS and the app keep the rest.
    public static let ramShare = 0.6

    public static func fit(_ m: Model, _ p: Profile, installed: Bool = false) -> Fit {
        let ram = Int64(Double(p.ramBytes) * ramShare)
        let disk = installed || m.totalBytes <= p.freeDiskBytes
        if disk && m.totalBytes <= ram { return .ram }
        if disk && m.denseBytes <= ram { return .disk }
        return .assist
    }

    /// Whether Settings lets this device pick `m` on its own.
    public static func canPick(_ m: Model, _ p: Profile, installed: Bool = false) -> Bool {
        fit(m, p, installed: installed) != .assist
    }

    /// The model this node runs: the saved choice when this device can run it, else the default.
    public static func current(saved: Model?, _ p: Profile, installed: Bool = true) -> String {
        if let saved, canPick(saved, p, installed: installed) { return saved.key }
        return defaultKey
    }
}
