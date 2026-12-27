// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// Hardware facts for Capabilities, the same on iOS, iPadOS and macOS (sysctl / uname).
public enum DeviceInfo {
    /// "iPhone17,1", "iPad16,3", "Mac16,5".
    public static func model() -> String {
        #if os(macOS)
        if let m = sysctlString("hw.model") { return m }
        #endif
        var u = utsname()
        uname(&u)
        let machine = withUnsafeBytes(of: &u.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        return machine.isEmpty ? "unknown" : machine
    }

    /// Performance cores (Apple silicon splits P and E cores; the kernel runs best on P cores).
    public static func performanceCores() -> Int {
        var n: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, nil, 0) == 0, n > 0 { return Int(n) }
        return max(1, ProcessInfo.processInfo.activeProcessorCount / 2)
    }

    static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        let s = String(decoding: buf.prefix { $0 != 0 }, as: UTF8.self)
        return s.isEmpty ? nil : s
    }
}
