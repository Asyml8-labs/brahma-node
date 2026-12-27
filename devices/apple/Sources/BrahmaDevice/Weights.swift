// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation

/// One expert's weights in brahma-expert-raw-v1: FP16 little-endian gate [F, H], up [F, H],
/// down [H, F], row-major, back to back. The payload is kept as received (FP16), so the memory an
/// expert costs is exactly its `size`; the kernel widens tiles to FP32 as it goes.
/// Immutable after construction; shared by reference between the session and compute workers.
public final class ExpertWeights: @unchecked Sendable {
    public let expertId: String
    public let hidden: Int
    public let ffn: Int
    public let size: Int
    let storage: UnsafeMutableRawPointer

    /// Takes ownership of `storage` (allocated with `ExpertWeights.allocate`).
    init(expertId: String, hidden: Int, ffn: Int, storage: UnsafeMutableRawPointer) {
        self.expertId = expertId; self.hidden = hidden; self.ffn = ffn; self.size = 6 * hidden * ffn
        self.storage = storage
    }

    deinit { free(storage) }

    static func allocate(_ bytes: Int) -> UnsafeMutableRawPointer? {
        var p: UnsafeMutableRawPointer?
        return posix_memalign(&p, 16384, max(bytes, 1)) == 0 ? p : nil
    }

    /// Builds an expert from a whole payload (tests, benchmarks). Checks the size.
    public convenience init(expertId: String, hidden: Int, ffn: Int, payload: Data) throws {
        guard hidden > 0, ffn > 0, payload.count == 6 * hidden * ffn else { throw WeightError.sizeMismatch }
        guard let p = ExpertWeights.allocate(payload.count) else { throw WeightError.outOfMemory }
        payload.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: payload.count) }
        self.init(expertId: expertId, hidden: hidden, ffn: ffn, storage: p)
    }

    var gate: UnsafePointer<UInt16> { UnsafePointer(storage.assumingMemoryBound(to: UInt16.self)) }
    var up: UnsafePointer<UInt16> { gate + hidden * ffn }
    var down: UnsafePointer<UInt16> { gate + 2 * hidden * ffn }
}

public enum WeightError: Error, Equatable, CustomStringConvertible {
    case sizeMismatch, shaMismatch, outOfMemory, overBudget, badSpec(String), outOfOrder, chunkTooLarge

    public var description: String {
        switch self {
        case .sizeMismatch: "size mismatch"
        case .shaMismatch: "sha256 mismatch"
        case .outOfMemory: "out of memory"
        case .overBudget: "over memory budget"
        case .badSpec(let s): "bad expert spec: \(s)"
        case .outOfOrder: "weight chunk out of order"
        case .chunkTooLarge: "weight chunk over 1 MiB"
        }
    }
}

extension Attach.ExpertSpec {
    /// The checks a device makes before it accepts an expert. -> payload size in bytes.
    public func validatedSize(maxBytes: UInt64 = 1 << 34) throws -> Int {
        guard !expertId.isEmpty, expertId.utf8.count <= 128 else { throw WeightError.badSpec("expert id") }
        guard hidden > 0, ffn > 0, hidden <= 1 << 16, ffn <= 1 << 18 else { throw WeightError.badSpec("shape") }
        let (want, overflow) = (UInt64(hidden) * UInt64(ffn)).multipliedReportingOverflow(by: 6)
        guard !overflow, size == want else { throw WeightError.sizeMismatch }
        guard size <= maxBytes else { throw WeightError.badSpec("too large") }
        guard sha256.count == SHA256.byteCount else { throw WeightError.badSpec("sha256") }
        return Int(size)
    }
}

/// Assembles one expert from its WeightChunk frames: offsets must rise from 0 with no gap,
/// at most 1 MiB each, and the SHA-256 is computed as the bytes arrive (no second pass).
final class WeightAssembler {
    let spec: Attach.ExpertSpec
    let size: Int
    private var buffer: UnsafeMutableRawPointer?
    private var hasher = SHA256()
    private(set) var received = 0
    /// A size mismatch found mid-transfer: the bytes are dropped and the expert fails at `last`.
    private(set) var failure: WeightError?

    init(spec: Attach.ExpertSpec, size: Int) throws {
        guard let p = ExpertWeights.allocate(size) else { throw WeightError.outOfMemory }
        self.spec = spec; self.size = size; self.buffer = p
    }

    deinit { discard() }

    /// Frees the buffer if the assembler is dropped without finishing.
    func discard() {
        if let b = buffer { free(b) }
        buffer = nil
    }

    /// Adds one chunk. Throws on a protocol violation (the connection closes); records a size
    /// mismatch as `failure` (the expert is refused with Loaded{ok = false}).
    func add(_ c: Attach.WeightChunk) throws {
        guard c.data.count <= Framing.maxChunk else { throw WeightError.chunkTooLarge }
        guard c.offset == UInt64(received) else { throw WeightError.outOfOrder }
        received += c.data.count
        guard failure == nil else { return }
        guard received <= size, let b = buffer else {
            failure = .sizeMismatch
            discard()
            return
        }
        c.data.withUnsafeBytes { raw in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            (b + (received - raw.count)).copyMemory(from: src, byteCount: raw.count)
            hasher.update(bufferPointer: raw)
        }
    }

    /// After the `last` chunk: the checked expert, or why it was refused.
    func finish() -> Swift.Result<ExpertWeights, WeightError> {
        if let f = failure { discard(); return .failure(f) }
        guard received == size, let b = buffer else { discard(); return .failure(.sizeMismatch) }
        let digest = Data(hasher.finalize())
        guard AttachCrypto.constantTimeEqual(digest, spec.sha256) else { discard(); return .failure(.shaMismatch) }
        buffer = nil                                     // ownership moves to the expert
        return .success(ExpertWeights(expertId: spec.expertId, hidden: Int(spec.hidden), ffn: Int(spec.ffn), storage: b))
    }
}
