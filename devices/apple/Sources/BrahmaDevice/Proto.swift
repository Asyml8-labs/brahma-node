// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

// A minimal hand-written protobuf codec for proto/attach.proto (proto3). It writes exactly what the
// Python reference writes: fields in number order, defaults omitted, repeated scalars packed, set
// message fields written even when empty. It reads both packed and unpacked repeated scalars and
// skips unknown fields. Field numbers are frozen by the proto file.

public enum ProtoError: Error, Equatable {
    case truncated, varintOverflow, badWireType(field: UInt32, wireType: UInt8), groupsUnsupported
    case invalidUTF8(field: UInt32), emptyFrame, fieldNumberZero
}

// MARK: - wire primitives

public struct ProtoWriter {
    var bytes: [UInt8] = []

    init(capacity: Int = 64) { bytes.reserveCapacity(capacity) }

    mutating func rawVarint(_ v: UInt64) {
        var v = v
        while v >= 0x80 { bytes.append(UInt8(v & 0x7F) | 0x80); v >>= 7 }
        bytes.append(UInt8(v))
    }

    mutating func tag(_ field: UInt32, _ wire: UInt8) { rawVarint(UInt64(field) << 3 | UInt64(wire)) }

    mutating func uint(_ field: UInt32, _ v: UInt64) {
        guard v != 0 else { return }
        tag(field, 0); rawVarint(v)
    }

    mutating func bool(_ field: UInt32, _ v: Bool) { if v { tag(field, 0); rawVarint(1) } }

    mutating func float(_ field: UInt32, _ v: Float) {
        let bits = v.bitPattern
        guard bits != 0 else { return }
        tag(field, 5)
        withUnsafeBytes(of: bits.littleEndian) { bytes.append(contentsOf: $0) }
    }

    mutating func bytesField(_ field: UInt32, _ v: Data) {
        guard !v.isEmpty else { return }
        tag(field, 2); rawVarint(UInt64(v.count)); bytes.append(contentsOf: v)
    }

    mutating func string(_ field: UInt32, _ v: String) {
        guard !v.isEmpty else { return }
        let u = Array(v.utf8)
        tag(field, 2); rawVarint(UInt64(u.count)); bytes.append(contentsOf: u)
    }

    mutating func packed(_ field: UInt32, _ vs: [UInt32]) {
        guard !vs.isEmpty else { return }
        var inner = ProtoWriter(capacity: vs.count)
        for v in vs { inner.rawVarint(UInt64(v)) }
        tag(field, 2); rawVarint(UInt64(inner.bytes.count)); bytes.append(contentsOf: inner.bytes)
    }

    /// A set message field: always written, even when its encoding is empty.
    mutating func message(_ field: UInt32, _ body: (inout ProtoWriter) -> Void) {
        var inner = ProtoWriter()
        body(&inner)
        tag(field, 2); rawVarint(UInt64(inner.bytes.count)); bytes.append(contentsOf: inner.bytes)
    }
}

public struct ProtoReader {
    let base: UnsafeRawBufferPointer
    var pos: Int
    let end: Int

    init(_ base: UnsafeRawBufferPointer, from: Int = 0, to: Int? = nil) {
        self.base = base; self.pos = from; self.end = to ?? base.count
    }

    var atEnd: Bool { pos >= end }

    mutating func rawVarint() throws -> UInt64 {
        var result: UInt64 = 0, shift: UInt64 = 0
        while true {
            guard pos < end else { throw ProtoError.truncated }
            let b = base[pos]; pos += 1
            if shift == 63 && b > 1 { throw ProtoError.varintOverflow }
            result |= UInt64(b & 0x7F) << shift
            if b < 0x80 { return result }
            shift += 7
            if shift > 63 { throw ProtoError.varintOverflow }
        }
    }

    /// -> (field number, wire type)
    mutating func tag() throws -> (UInt32, UInt8) {
        let t = try rawVarint()
        guard t >> 3 <= UInt64(UInt32.max) else { throw ProtoError.varintOverflow }
        let field = UInt32(t >> 3)
        guard field != 0 else { throw ProtoError.fieldNumberZero }
        return (field, UInt8(t & 7))
    }

    /// Bounds of a length-delimited value.
    mutating func lengthDelimited() throws -> Range<Int> {
        let n = try rawVarint()
        guard n <= UInt64(end - pos) else { throw ProtoError.truncated }
        let r = pos..<(pos + Int(n))
        pos += Int(n)
        return r
    }

    mutating func data() throws -> Data {
        let r = try lengthDelimited()
        return r.isEmpty ? Data() : Data(UnsafeRawBufferPointer(rebasing: base[r]))
    }

    mutating func string(_ field: UInt32) throws -> String {
        let r = try lengthDelimited()
        guard let s = String(bytes: UnsafeRawBufferPointer(rebasing: base[r]), encoding: .utf8) else {
            throw ProtoError.invalidUTF8(field: field)
        }
        return s
    }

    mutating func fixed32() throws -> UInt32 {
        guard end - pos >= 4 else { throw ProtoError.truncated }
        let v = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: pos, as: UInt32.self))
        pos += 4
        return v
    }

    mutating func skip(_ wire: UInt8) throws {
        switch wire {
        case 0: _ = try rawVarint()
        case 1: guard end - pos >= 8 else { throw ProtoError.truncated }; pos += 8
        case 2: _ = try lengthDelimited()
        case 5: guard end - pos >= 4 else { throw ProtoError.truncated }; pos += 4
        default: throw ProtoError.groupsUnsupported
        }
    }

    mutating func sub(_ range: Range<Int>) -> ProtoReader { ProtoReader(base, from: range.lowerBound, to: range.upperBound) }

    /// Repeated uint32/enum: accepts a packed run or a single unpacked value.
    mutating func repeatedUInt32(_ wire: UInt8, field: UInt32, into out: inout [UInt32]) throws {
        if wire == 0 {
            out.append(UInt32(truncatingIfNeeded: try rawVarint()))
        } else if wire == 2 {
            var r = sub(try lengthDelimited())
            while !r.atEnd { out.append(UInt32(truncatingIfNeeded: try r.rawVarint())) }
        } else {
            throw ProtoError.badWireType(field: field, wireType: wire)
        }
    }

    func expect(_ wire: UInt8, _ want: UInt8, _ field: UInt32) throws {
        if wire != want { throw ProtoError.badWireType(field: field, wireType: wire) }
    }
}

/// A message with a protobuf encoding.
public protocol ProtoMessage: Sendable, Equatable {
    init()
    func write(to w: inout ProtoWriter)
    mutating func read(_ r: inout ProtoReader) throws
}

extension ProtoMessage {
    public func serialized() -> Data {
        var w = ProtoWriter()
        write(to: &w)
        return Data(w.bytes)
    }

    public init(serialized data: Data) throws {
        self.init()
        try data.withUnsafeBytes { raw in
            var r = ProtoReader(raw)
            try self.read(&r)
        }
    }

    static func parse(_ r: inout ProtoReader, _ range: Range<Int>) throws -> Self {
        var m = Self()
        var sub = r.sub(range)
        try m.read(&sub)
        return m
    }
}

// MARK: - messages (brahma.attach.v1)

public enum Attach {
    public struct Tensor: ProtoMessage {
        public var data = Data()
        public var encodingRaw: UInt32 = 0
        public var shape: [UInt32] = []
        public init() {}
        public init(data: Data, encoding: WireEncoding, shape: [UInt32]) {
            self.data = data; self.encodingRaw = encoding.rawValue; self.shape = shape
        }
        public var encoding: WireEncoding? { WireEncoding(rawValue: encodingRaw) }

        public func write(to w: inout ProtoWriter) {
            w.bytesField(1, data); w.uint(2, UInt64(encodingRaw)); w.packed(3, shape)
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); data = try r.data()
                case 2: try r.expect(wt, 0, f); encodingRaw = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 3: try r.repeatedUInt32(wt, field: f, into: &shape)
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Hello: ProtoMessage {
        public var version: UInt32 = 0
        public var deviceId = ""
        public var deviceNonce = Data()
        public var platform = ""
        public var appVersion = ""
        public init() {}
        public init(version: UInt32, deviceId: String, deviceNonce: Data, platform: String, appVersion: String) {
            self.version = version; self.deviceId = deviceId; self.deviceNonce = deviceNonce
            self.platform = platform; self.appVersion = appVersion
        }
        public func write(to w: inout ProtoWriter) {
            w.uint(1, UInt64(version)); w.string(2, deviceId); w.bytesField(3, deviceNonce)
            w.string(4, platform); w.string(5, appVersion)
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 0, f); version = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 2: try r.expect(wt, 2, f); deviceId = try r.string(f)
                case 3: try r.expect(wt, 2, f); deviceNonce = try r.data()
                case 4: try r.expect(wt, 2, f); platform = try r.string(f)
                case 5: try r.expect(wt, 2, f); appVersion = try r.string(f)
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Challenge: ProtoMessage {
        public var parentNonce = Data()
        public var parentProof = Data()
        public var parentNodeId: UInt32 = 0
        public init() {}
        public init(parentNonce: Data, parentProof: Data, parentNodeId: UInt32) {
            self.parentNonce = parentNonce; self.parentProof = parentProof; self.parentNodeId = parentNodeId
        }
        public func write(to w: inout ProtoWriter) {
            w.bytesField(1, parentNonce); w.bytesField(2, parentProof); w.uint(3, UInt64(parentNodeId))
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); parentNonce = try r.data()
                case 2: try r.expect(wt, 2, f); parentProof = try r.data()
                case 3: try r.expect(wt, 0, f); parentNodeId = UInt32(truncatingIfNeeded: try r.rawVarint())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Proof: ProtoMessage {
        public var deviceProof = Data()
        public init() {}
        public init(deviceProof: Data) { self.deviceProof = deviceProof }
        public func write(to w: inout ProtoWriter) { w.bytesField(1, deviceProof) }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                if f == 1 { try r.expect(wt, 2, f); deviceProof = try r.data() } else { try r.skip(wt) }
            }
        }
    }

    public struct Capabilities: ProtoMessage {
        public var memoryBudgetBytes: UInt64 = 0
        public var cores: UInt32 = 0
        public var encodings: [UInt32] = []
        public var deviceModel = ""
        public var charging = false
        public var thermal: UInt32 = 0
        public var maxInflight: UInt32 = 0
        public init() {}
        public init(memoryBudgetBytes: UInt64, cores: UInt32, encodings: [UInt32], deviceModel: String,
                    charging: Bool, thermal: UInt32, maxInflight: UInt32) {
            self.memoryBudgetBytes = memoryBudgetBytes; self.cores = cores; self.encodings = encodings
            self.deviceModel = deviceModel; self.charging = charging; self.thermal = thermal; self.maxInflight = maxInflight
        }
        public func write(to w: inout ProtoWriter) {
            w.uint(1, memoryBudgetBytes); w.uint(2, UInt64(cores)); w.packed(3, encodings); w.string(4, deviceModel)
            w.bool(5, charging); w.uint(6, UInt64(thermal)); w.uint(7, UInt64(maxInflight))
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 0, f); memoryBudgetBytes = try r.rawVarint()
                case 2: try r.expect(wt, 0, f); cores = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 3: try r.repeatedUInt32(wt, field: f, into: &encodings)
                case 4: try r.expect(wt, 2, f); deviceModel = try r.string(f)
                case 5: try r.expect(wt, 0, f); charging = try r.rawVarint() != 0
                case 6: try r.expect(wt, 0, f); thermal = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 7: try r.expect(wt, 0, f); maxInflight = UInt32(truncatingIfNeeded: try r.rawVarint())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct ExpertSpec: ProtoMessage {
        public var expertId = ""
        public var hidden: UInt32 = 0
        public var ffn: UInt32 = 0
        public var size: UInt64 = 0
        public var sha256 = Data()
        public init() {}
        public init(expertId: String, hidden: UInt32, ffn: UInt32, size: UInt64, sha256: Data) {
            self.expertId = expertId; self.hidden = hidden; self.ffn = ffn; self.size = size; self.sha256 = sha256
        }
        public func write(to w: inout ProtoWriter) {
            w.string(1, expertId); w.uint(2, UInt64(hidden)); w.uint(3, UInt64(ffn)); w.uint(4, size); w.bytesField(5, sha256)
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); expertId = try r.string(f)
                case 2: try r.expect(wt, 0, f); hidden = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 3: try r.expect(wt, 0, f); ffn = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 4: try r.expect(wt, 0, f); size = try r.rawVarint()
                case 5: try r.expect(wt, 2, f); sha256 = try r.data()
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Assign: ProtoMessage {
        public var experts: [ExpertSpec] = []
        public init() {}
        public init(experts: [ExpertSpec]) { self.experts = experts }
        public func write(to w: inout ProtoWriter) { for e in experts { w.message(1) { e.write(to: &$0) } } }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                if f == 1 { try r.expect(wt, 2, f); experts.append(try .parse(&r, try r.lengthDelimited())) } else { try r.skip(wt) }
            }
        }
    }

    public struct WeightChunk: ProtoMessage {
        public var expertId = ""
        public var offset: UInt64 = 0
        public var data = Data()
        public var last = false
        public init() {}
        public init(expertId: String, offset: UInt64, data: Data, last: Bool) {
            self.expertId = expertId; self.offset = offset; self.data = data; self.last = last
        }
        public func write(to w: inout ProtoWriter) {
            w.string(1, expertId); w.uint(2, offset); w.bytesField(3, data); w.bool(4, last)
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); expertId = try r.string(f)
                case 2: try r.expect(wt, 0, f); offset = try r.rawVarint()
                case 3: try r.expect(wt, 2, f); data = try r.data()
                case 4: try r.expect(wt, 0, f); last = try r.rawVarint() != 0
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Loaded: ProtoMessage {
        public var expertId = ""
        public var ok = false
        public var error = ""
        public init() {}
        public init(expertId: String, ok: Bool, error: String = "") { self.expertId = expertId; self.ok = ok; self.error = error }
        public func write(to w: inout ProtoWriter) { w.string(1, expertId); w.bool(2, ok); w.string(3, error) }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); expertId = try r.string(f)
                case 2: try r.expect(wt, 0, f); ok = try r.rawVarint() != 0
                case 3: try r.expect(wt, 2, f); error = try r.string(f)
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Release: ProtoMessage {
        public var expertIds: [String] = []
        public init() {}
        public init(expertIds: [String]) { self.expertIds = expertIds }
        public func write(to w: inout ProtoWriter) {
            // Repeated strings are written even when empty (they are not packed scalars).
            for s in expertIds { let u = Array(s.utf8); w.tag(1, 2); w.rawVarint(UInt64(u.count)); w.bytes.append(contentsOf: u) }
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                if f == 1 { try r.expect(wt, 2, f); expertIds.append(try r.string(f)) } else { try r.skip(wt) }
            }
        }
    }

    public struct Item: ProtoMessage {
        public var expertId = ""
        public var tensor: Tensor?
        public init() {}
        public init(expertId: String, tensor: Tensor?) { self.expertId = expertId; self.tensor = tensor }
        public func write(to w: inout ProtoWriter) {
            w.string(1, expertId)
            if let t = tensor { w.message(2) { t.write(to: &$0) } }
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); expertId = try r.string(f)
                case 2: try r.expect(wt, 2, f); tensor = try .parse(&r, try r.lengthDelimited())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Call: ProtoMessage {
        public var callId: UInt64 = 0
        public var items: [Item] = []
        public init() {}
        public init(callId: UInt64, items: [Item]) { self.callId = callId; self.items = items }
        public func write(to w: inout ProtoWriter) {
            w.uint(1, callId)
            for i in items { w.message(2) { i.write(to: &$0) } }
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 0, f); callId = try r.rawVarint()
                case 2: try r.expect(wt, 2, f); items.append(try .parse(&r, try r.lengthDelimited()))
                default: try r.skip(wt)
                }
            }
        }
    }

    public enum Status: UInt32, Sendable { case ok = 0, notHosted = 1, overloaded = 2 }

    public struct ItemResult: ProtoMessage {
        public var expertId = ""
        public var statusRaw: UInt32 = 0
        public var output: Tensor?
        public init() {}
        public init(expertId: String, status: Status, output: Tensor? = nil) {
            self.expertId = expertId; self.statusRaw = status.rawValue; self.output = output
        }
        public var status: Status? { Status(rawValue: statusRaw) }
        public func write(to w: inout ProtoWriter) {
            w.string(1, expertId); w.uint(2, UInt64(statusRaw))
            if let t = output { w.message(3) { t.write(to: &$0) } }
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 2, f); expertId = try r.string(f)
                case 2: try r.expect(wt, 0, f); statusRaw = UInt32(truncatingIfNeeded: try r.rawVarint())
                case 3: try r.expect(wt, 2, f); output = try .parse(&r, try r.lengthDelimited())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Result: ProtoMessage {
        public var callId: UInt64 = 0
        public var items: [ItemResult] = []
        public var computeMs: Float = 0
        public init() {}
        public init(callId: UInt64, items: [ItemResult], computeMs: Float) {
            self.callId = callId; self.items = items; self.computeMs = computeMs
        }
        public func write(to w: inout ProtoWriter) {
            w.uint(1, callId)
            for i in items { w.message(2) { i.write(to: &$0) } }
            w.float(3, computeMs)
        }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 0, f); callId = try r.rawVarint()
                case 2: try r.expect(wt, 2, f); items.append(try .parse(&r, try r.lengthDelimited()))
                case 3: try r.expect(wt, 5, f); computeMs = Float(bitPattern: try r.fixed32())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Heartbeat: ProtoMessage {
        public var timeMs: UInt64 = 0
        public var charging = false
        public var thermal: UInt32 = 0
        public init() {}
        public init(timeMs: UInt64, charging: Bool, thermal: UInt32) { self.timeMs = timeMs; self.charging = charging; self.thermal = thermal }
        public func write(to w: inout ProtoWriter) { w.uint(1, timeMs); w.bool(2, charging); w.uint(3, UInt64(thermal)) }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                switch f {
                case 1: try r.expect(wt, 0, f); timeMs = try r.rawVarint()
                case 2: try r.expect(wt, 0, f); charging = try r.rawVarint() != 0
                case 3: try r.expect(wt, 0, f); thermal = UInt32(truncatingIfNeeded: try r.rawVarint())
                default: try r.skip(wt)
                }
            }
        }
    }

    public struct Goodbye: ProtoMessage {
        public var reason = ""
        public init() {}
        public init(reason: String) { self.reason = reason }
        public func write(to w: inout ProtoWriter) { w.string(1, reason) }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                if f == 1 { try r.expect(wt, 2, f); reason = try r.string(f) } else { try r.skip(wt) }
            }
        }
    }

    public struct ErrorMessage: ProtoMessage {
        public var message = ""
        public init() {}
        public init(message: String) { self.message = message }
        public func write(to w: inout ProtoWriter) { w.string(1, message) }
        public mutating func read(_ r: inout ProtoReader) throws {
            while !r.atEnd {
                let (f, wt) = try r.tag()
                if f == 1 { try r.expect(wt, 2, f); message = try r.string(f) } else { try r.skip(wt) }
            }
        }
    }

    /// `Frame { oneof kind { ... } }`. When a message carries several kinds, the last one wins,
    /// as in every protobuf runtime.
    public enum Frame: Sendable, Equatable {
        case hello(Hello), challenge(Challenge), proof(Proof), capabilities(Capabilities), assign(Assign)
        case weightChunk(WeightChunk), loaded(Loaded), release(Release), call(Call), result(Result)
        case heartbeat(Heartbeat), goodbye(Goodbye), error(ErrorMessage)

        public var kind: String {
            switch self {
            case .hello: "hello"; case .challenge: "challenge"; case .proof: "proof"; case .capabilities: "capabilities"
            case .assign: "assign"; case .weightChunk: "weight_chunk"; case .loaded: "loaded"; case .release: "release"
            case .call: "call"; case .result: "result"; case .heartbeat: "heartbeat"; case .goodbye: "goodbye"
            case .error: "error"
            }
        }

        /// The kinds allowed in the clear (seq 0) during the handshake.
        public var isClearKind: Bool {
            switch self { case .hello, .challenge, .proof, .error: true; default: false }
        }

        public func serialized() -> Data {
            var w = ProtoWriter(capacity: 64)
            switch self {
            case .hello(let m): w.message(1) { m.write(to: &$0) }
            case .challenge(let m): w.message(2) { m.write(to: &$0) }
            case .proof(let m): w.message(3) { m.write(to: &$0) }
            case .capabilities(let m): w.message(4) { m.write(to: &$0) }
            case .assign(let m): w.message(5) { m.write(to: &$0) }
            case .weightChunk(let m): w.message(6) { m.write(to: &$0) }
            case .loaded(let m): w.message(7) { m.write(to: &$0) }
            case .release(let m): w.message(8) { m.write(to: &$0) }
            case .call(let m): w.message(9) { m.write(to: &$0) }
            case .result(let m): w.message(10) { m.write(to: &$0) }
            case .heartbeat(let m): w.message(11) { m.write(to: &$0) }
            case .goodbye(let m): w.message(12) { m.write(to: &$0) }
            case .error(let m): w.message(13) { m.write(to: &$0) }
            }
            return Data(w.bytes)
        }

        public init(serialized data: Data) throws {
            self = try data.withUnsafeBytes { try Frame.parse(UnsafeRawBufferPointer($0)) }
        }

        public static func parse(_ raw: UnsafeRawBufferPointer) throws -> Frame {
            var r = ProtoReader(raw)
            var out: Frame?
            while !r.atEnd {
                let (f, wt) = try r.tag()
                guard (1...13).contains(f) else { try r.skip(wt); continue }
                try r.expect(wt, 2, f)
                let range = try r.lengthDelimited()
                switch f {
                case 1: out = .hello(try .parse(&r, range))
                case 2: out = .challenge(try .parse(&r, range))
                case 3: out = .proof(try .parse(&r, range))
                case 4: out = .capabilities(try .parse(&r, range))
                case 5: out = .assign(try .parse(&r, range))
                case 6: out = .weightChunk(try .parse(&r, range))
                case 7: out = .loaded(try .parse(&r, range))
                case 8: out = .release(try .parse(&r, range))
                case 9: out = .call(try .parse(&r, range))
                case 10: out = .result(try .parse(&r, range))
                case 11: out = .heartbeat(try .parse(&r, range))
                case 12: out = .goodbye(try .parse(&r, range))
                default: out = .error(try .parse(&r, range))
                }
            }
            guard let frame = out else { throw ProtoError.emptyFrame }
            return frame
        }
    }
}
