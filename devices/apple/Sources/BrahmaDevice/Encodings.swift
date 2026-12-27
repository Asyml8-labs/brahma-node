// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// The four wire encodings of attach protocol v1 (same values as `brahma.cluster.Encoding`).
/// The rules are in docs/attach-protocol.md, "Wire encodings"; the Python reference is brahma/quant.py.
public enum WireEncoding: UInt32, Sendable, CaseIterable, CustomStringConvertible {
    case fp32 = 0, fp16 = 1, int8 = 2, int4 = 3

    public static let group = 64

    public var description: String {
        switch self { case .fp32: "FP32"; case .fp16: "FP16"; case .int8: "INT8"; case .int4: "INT4" }
    }

    /// Exact byte length of an encoded tensor of `numel` values. INT8 and INT4 carry the padding
    /// of the last group, so their body is a whole number of groups.
    public static func byteCount(numel: Int, _ e: WireEncoding) -> Int {
        let groups = (numel + group - 1) / group
        switch e {
        case .fp32: return 4 * numel
        case .fp16: return 2 * numel
        case .int8: return 2 * groups + group * groups
        case .int4: return 2 * groups + (group / 2) * groups
        }
    }
}

public enum EncodingError: Error, Equatable {
    case wrongLength(expected: Int, got: Int)
}

/// Encoders and decoders, byte-exact against devices/fixtures/v1/encodings.json.
/// They work on caller-owned buffers so the hot path allocates nothing but the output.
public enum Codec {
    /// Encodes `x` (FP32, flattened) into a new byte buffer.
    public static func encode(_ x: UnsafeBufferPointer<Float>, _ e: WireEncoding) -> Data {
        let n = x.count
        var out = Data(count: WireEncoding.byteCount(numel: n, e))
        out.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress, n > 0 else { return }
            switch e {
            case .fp32:
                base.copyMemory(from: x.baseAddress!, byteCount: 4 * n)
            case .fp16:
                let dst = base.bindMemory(to: UInt16.self, capacity: n)
                for i in 0..<n { dst[i] = Float16(x[i]).bitPattern.littleEndian }
            case .int8:
                quantize(x, base, levels: 127, lo: -127, hi: 127, nibbles: false)
            case .int4:
                quantize(x, base, levels: 7, lo: -8, hi: 7, nibbles: true)
            }
        }
        return out
    }

    public static func encode(_ x: [Float], _ e: WireEncoding) -> Data {
        x.withUnsafeBufferPointer { encode($0, e) }
    }

    /// Group-wise symmetric quantization. scale = f16(max(absmax / levels, 1e-8)), computed in FP32;
    /// q = clip(rint(x / f32(scale)), lo, hi), rint half to even; a group whose FP16 scale is 0 is all 0.
    private static func quantize(_ x: UnsafeBufferPointer<Float>, _ base: UnsafeMutableRawPointer,
                                 levels: Float, lo: Float, hi: Float, nibbles: Bool) {
        let n = x.count, g = WireEncoding.group
        let groups = (n + g - 1) / g
        let scales = base.bindMemory(to: UInt16.self, capacity: groups)
        let body = (base + 2 * groups).bindMemory(to: UInt8.self, capacity: groups * g)
        var q = [Int32](repeating: 0, count: g)      // one group, reused
        for gi in 0..<groups {
            let start = gi * g, end = min(start + g, n)
            var absmax: Float = 0
            for i in start..<end {
                let a = abs(x[i])
                if a > absmax || a.isNaN { absmax = a }
            }
            let scale16 = Float16(max(absmax / levels, Float(1e-8)))
            scales[gi] = scale16.bitPattern.littleEndian
            let s = Float(scale16)
            for j in 0..<g {
                let i = start + j
                if i >= end || s == 0 { q[j] = 0; continue }
                let r = (x[i] / s).rounded(.toNearestOrEven)
                q[j] = r.isNaN ? 0 : Int32(min(max(r, lo), hi))
            }
            if nibbles {
                let dst = body + gi * (g / 2)
                for j in 0..<(g / 2) {
                    dst[j] = UInt8(q[2 * j] + 8) | (UInt8(q[2 * j + 1] + 8) << 4)
                }
            } else {
                let dst = body + gi * g
                for j in 0..<g { dst[j] = UInt8(bitPattern: Int8(q[j])) }
            }
        }
    }

    /// Decodes `data` holding `out.count` values into `out`. The length must be exact.
    public static func decode(_ data: UnsafeRawBufferPointer, _ e: WireEncoding, into out: UnsafeMutableBufferPointer<Float>) throws {
        let n = out.count
        let expected = WireEncoding.byteCount(numel: n, e)
        guard data.count == expected else { throw EncodingError.wrongLength(expected: expected, got: data.count) }
        guard n > 0, let src = data.baseAddress, let dst = out.baseAddress else { return }
        switch e {
        case .fp32:
            UnsafeMutableRawPointer(dst).copyMemory(from: src, byteCount: 4 * n)
        case .fp16:
            for i in 0..<n {
                dst[i] = Float(Float16(bitPattern: UInt16(littleEndian: src.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self))))
            }
        case .int8, .int4:
            let g = WireEncoding.group
            let groups = (n + g - 1) / g
            let body = src + 2 * groups
            for gi in 0..<groups {
                let s = Float(Float16(bitPattern: UInt16(littleEndian: src.loadUnaligned(fromByteOffset: 2 * gi, as: UInt16.self))))
                let start = gi * g, end = min(start + g, n)
                if e == .int8 {
                    for i in start..<end {
                        dst[i] = Float(Int8(bitPattern: body.load(fromByteOffset: i, as: UInt8.self))) * s
                    }
                } else {
                    for i in start..<end {
                        let b = body.load(fromByteOffset: i >> 1, as: UInt8.self)
                        let nib = (i & 1) == 0 ? b & 0x0F : b >> 4
                        dst[i] = Float(Int32(nib) - 8) * s
                    }
                }
            }
        }
    }

    public static func decode(_ data: Data, _ e: WireEncoding, count: Int) throws -> [Float] {
        var out = [Float](repeating: 0, count: count)
        try data.withUnsafeBytes { raw in
            try out.withUnsafeMutableBufferPointer { try decode(raw, e, into: $0) }
        }
        return out
    }
}
