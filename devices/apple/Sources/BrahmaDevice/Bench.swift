// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// Kernel timing for one expert shape: `brahma-device bench`.
public enum KernelBench {
    public struct Sample: Sendable {
        public let rows: Int, threads: Int
        public let msPerCall: Double     // median of the timed calls
        public var msPerRow: Double { msPerCall / Double(rows) }
    }

    /// A random expert of shape H x F (weights ~ N(0, 0.06²) as FP16).
    public static func randomExpert(hidden h: Int, ffn f: Int, seed: UInt64 = 7) -> ExpertWeights {
        var rng = SplitMix(seed: seed)
        var payload = Data(count: 6 * h * f)
        payload.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt16.self)
            for i in 0..<(3 * h * f) { p[i] = Float16(rng.normal() * 0.06).bitPattern.littleEndian }
        }
        return try! ExpertWeights(expertId: "bench", hidden: h, ffn: f, payload: payload)
    }

    /// Times calls cycling through `experts` (one expert: cache-hot; many: weights come from DRAM,
    /// as they do on a device holding gigabytes of experts).
    public static func run(_ experts: [ExpertWeights], rows: Int, threads: Int, iterations: Int = 200) -> Sample {
        let w0 = experts[0]
        var rng = SplitMix(seed: 1)
        let x = (0..<(rows * w0.hidden)).map { _ in rng.normal() }
        var y = [Float](repeating: 0, count: rows * w0.hidden)
        let ws = KernelWorkspace(threads: threads)
        var times: [Double] = []
        times.reserveCapacity(iterations)
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in
                for i in 0..<(iterations + 10) {
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    ws.run(experts[i % experts.count], x: xp.baseAddress!, rows: rows, y: yp.baseAddress!)
                    let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                    if i >= 10 { times.append(dt) }
                }
            }
        }
        times.sort()
        return Sample(rows: rows, threads: threads, msPerCall: times[times.count / 2])
    }
}

/// Deterministic generator for benchmarks and tests (not for anything secret).
public struct SplitMix: Sendable {
    var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    public mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }
    public mutating func normal() -> Float {
        let u1 = max(uniform(), 1e-7), u2 = uniform()
        return (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
    }
}
