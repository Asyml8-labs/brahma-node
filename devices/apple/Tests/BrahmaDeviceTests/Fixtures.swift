// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
@testable import BrahmaDevice

/// devices/fixtures/v1, found relative to this file (devices/apple/Tests/BrahmaDeviceTests/).
enum Fixtures {
    static let dir: URL = {
        if let env = ProcessInfo.processInfo.environment["BRAHMA_FIXTURES"] { return URL(fileURLWithPath: env) }
        return URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("fixtures/v1")
    }()

    static func json(_ name: String) throws -> [String: Any] {
        let d = try Data(contentsOf: dir.appendingPathComponent(name))
        return try JSONSerialization.jsonObject(with: d) as! [String: Any]
    }

    static func raw(_ name: String) throws -> Data { try Data(contentsOf: dir.appendingPathComponent(name)) }
}

func hex(_ s: String) -> Data {
    var d = Data(capacity: s.count / 2)
    var it = s.utf8.makeIterator()
    func v(_ c: UInt8) -> UInt8 { c <= 0x39 ? c - 0x30 : (c | 0x20) - 0x61 + 10 }
    while let a = it.next(), let b = it.next() { d.append(v(a) << 4 | v(b)) }
    return d
}

func hexString<D: DataProtocol>(_ d: D) -> String { d.map { String(format: "%02x", $0) }.joined() }

func floats(_ hexText: String) -> [Float] {
    let d = hex(hexText)
    return d.withUnsafeBytes { raw in (0..<(d.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4 * $0, as: UInt32.self))) } }
}

func bitsEqual(_ a: [Float], _ b: [Float]) -> Bool {
    a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
}

func relL2(_ a: [Float], _ ref: [Float]) -> Double {
    var num = 0.0, den = 0.0
    for (x, r) in zip(a, ref) { num += Double(x - r) * Double(x - r); den += Double(r) * Double(r) }
    return (num / max(den, 1e-30)).squareRoot()
}

// MARK: - MessageToDict(preserving_proto_field_name=True), for comparing with frames.json "fields"

enum Dict {
    static let encodingNames = ["FP32", "FP16", "INT8", "INT4"]
    static let statusNames = ["OK", "NOT_HOSTED", "OVERLOADED"]

    static func b64(_ d: Data) -> String { d.base64EncodedString() }

    static func put(_ d: inout [String: Any], _ k: String, _ v: Any?) { if let v { d[k] = v } }
    static func s(_ v: String) -> Any? { v.isEmpty ? nil : v }
    static func u32(_ v: UInt32) -> Any? { v == 0 ? nil : Int(v) }
    static func u64(_ v: UInt64) -> Any? { v == 0 ? nil : String(v) }
    static func b(_ v: Bool) -> Any? { v ? true : nil }
    static func bytes(_ v: Data) -> Any? { v.isEmpty ? nil : b64(v) }
    static func enc(_ v: UInt32) -> Any? { v == 0 ? nil : (Int(v) < encodingNames.count ? encodingNames[Int(v)] as Any : Int(v) as Any) }

    static func tensor(_ t: Attach.Tensor) -> [String: Any] {
        var d: [String: Any] = [:]
        put(&d, "data", bytes(t.data)); put(&d, "encoding", enc(t.encodingRaw))
        if !t.shape.isEmpty { d["shape"] = t.shape.map { Int($0) } }
        return d
    }

    static func frame(_ f: Attach.Frame) -> [String: Any] {
        var d: [String: Any] = [:]
        switch f {
        case .hello(let m):
            put(&d, "version", u32(m.version)); put(&d, "device_id", s(m.deviceId)); put(&d, "device_nonce", bytes(m.deviceNonce))
            put(&d, "platform", s(m.platform)); put(&d, "app_version", s(m.appVersion))
        case .challenge(let m):
            put(&d, "parent_nonce", bytes(m.parentNonce)); put(&d, "parent_proof", bytes(m.parentProof)); put(&d, "parent_node_id", u32(m.parentNodeId))
        case .proof(let m):
            put(&d, "device_proof", bytes(m.deviceProof))
        case .capabilities(let m):
            put(&d, "memory_budget_bytes", u64(m.memoryBudgetBytes)); put(&d, "cores", u32(m.cores))
            if !m.encodings.isEmpty { d["encodings"] = m.encodings.map { encodingNames[Int($0)] } }
            put(&d, "device_model", s(m.deviceModel)); put(&d, "charging", b(m.charging)); put(&d, "thermal", u32(m.thermal))
            put(&d, "max_inflight", u32(m.maxInflight))
        case .assign(let m):
            d["experts"] = m.experts.map { e -> [String: Any] in
                var x: [String: Any] = [:]
                put(&x, "expert_id", s(e.expertId)); put(&x, "hidden", u32(e.hidden)); put(&x, "ffn", u32(e.ffn))
                put(&x, "size", u64(e.size)); put(&x, "sha256", bytes(e.sha256))
                return x
            }
        case .weightChunk(let m):
            put(&d, "expert_id", s(m.expertId)); put(&d, "offset", u64(m.offset)); put(&d, "data", bytes(m.data)); put(&d, "last", b(m.last))
        case .loaded(let m):
            put(&d, "expert_id", s(m.expertId)); put(&d, "ok", b(m.ok)); put(&d, "error", s(m.error))
        case .release(let m):
            d["expert_ids"] = m.expertIds
        case .call(let m):
            put(&d, "call_id", u64(m.callId))
            d["items"] = m.items.map { i -> [String: Any] in
                var x: [String: Any] = [:]
                put(&x, "expert_id", s(i.expertId)); if let t = i.tensor { x["tensor"] = tensor(t) }
                return x
            }
        case .result(let m):
            put(&d, "call_id", u64(m.callId))
            d["items"] = m.items.map { i -> [String: Any] in
                var x: [String: Any] = [:]
                put(&x, "expert_id", s(i.expertId))
                if i.statusRaw != 0 { x["status"] = statusNames[Int(i.statusRaw)] }
                if let t = i.output { x["output"] = tensor(t) }
                return x
            }
            if m.computeMs.bitPattern != 0 { d["compute_ms"] = Double(m.computeMs) }
        case .heartbeat(let m):
            put(&d, "time_ms", u64(m.timeMs)); put(&d, "charging", b(m.charging)); put(&d, "thermal", u32(m.thermal))
        case .goodbye(let m):
            put(&d, "reason", s(m.reason))
        case .error(let m):
            put(&d, "message", s(m.message))
        }
        return [f.kind: d]
    }

    static func canonical(_ o: Any) throws -> String {
        String(data: try JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), encoding: .utf8)!
    }
}
