// SPDX-License-Identifier: AGPL-3.0-only
import Accelerate
import Foundation

/// The expert kernel (docs/attach-protocol.md, "The expert kernel"), FP32 throughout:
///
///     g = x · gateᵀ,  u = x · upᵀ,  h = silu(g) * u,  y = h · downᵀ
///
/// Weights stay FP16 in memory. Each thread widens a tile of weight rows to FP32 in its own
/// scratch and multiplies it with Accelerate (vDSP_mmul, FP32 accumulate), so an expert costs its
/// FP16 size in RAM and the matrix work runs on the AMX/NEON units. Working in the transposed
/// layout (xᵀ, gᵀ, yᵀ) means every weight tile is a contiguous block of rows and nothing is
/// transposed but the small activations.
///
/// A workspace belongs to one compute worker; it is not used from two threads at once. Its
/// buffers grow to the largest call seen and are reused, so a call allocates nothing.
public final class KernelWorkspace: @unchecked Sendable {
    public let threads: Int
    static let tileRows = 64

    private var xT = Buffer(), gT = Buffer(), uT = Buffer(), yT = Buffer()
    private var tiles: [Buffer]      // per thread: one widened weight tile
    private var acts: [Buffer]       // per thread: silu scratch
    /// Decoded input rows and FP32 output rows, sized by the session for each call.
    var input = Buffer(), output = Buffer()

    public init(threads: Int) {
        self.threads = max(1, threads)
        tiles = (0..<self.threads).map { _ in Buffer() }
        acts = (0..<self.threads).map { _ in Buffer() }
    }

    deinit {
        xT.release(); gT.release(); uT.release(); yT.release(); input.release(); output.release()
        for i in tiles.indices { tiles[i].release(); acts[i].release() }
    }

    /// Up to this many rows, each row is its own matrix-vector product (Accelerate's GEMV path is
    /// several times faster per row than a skinny GEMM); beyond it, one GEMM per weight tile.
    static let gemvRows = 8

    /// y [n, H] = expert(x [n, H]). `x` and `y` may not overlap. `limit` lowers the thread count
    /// for this call (thermal back-off); it never raises it above the workspace's.
    public func run(_ w: ExpertWeights, x: UnsafePointer<Float>, rows n: Int, y: UnsafeMutablePointer<Float>, threads limit: Int? = nil) {
        let threads = min(self.threads, max(1, limit ?? self.threads))
        let h = w.hidden, f = w.ffn, t = Self.tileRows
        precondition(n > 0)
        let small = n <= Self.gemvRows
        let xT = self.xT.reserve(small ? 1 : h * n), gT = self.gT.reserve(f * n), uT = self.uT.reserve(f * n)
        let yT = self.yT.reserve(small ? 1 : h * n)
        for i in 0..<threads {
            _ = tiles[i].reserve(t * max(h, f))
            _ = acts[i].reserve(t * n)
        }
        let a = Args(x: x, y: y, xT: xT, gT: gT, uT: uT, yT: yT, tiles: tiles.map { $0.ptr! }, acts: acts.map { $0.ptr! },
                     gate: w.gate, up: w.up, down: w.down, h: h, f: f, n: n, t: t)
        if small { Self.runRows(a, threads: threads) } else { Self.runBatch(a, threads: threads) }
    }

    /// n <= gemvRows. g, u, h are [n, F] (row j = one input row); y is written in place.
    private static func runRows(_ a: Args, threads: Int) {
        // Phase 1: g = x gateᵀ, u = x upᵀ, h = silu(g) * u in place of g. Split over F.
        parallel(rows: a.f, tile: a.t, threads: threads) { part, r0, r1 in
            let tile = a.tiles[part], act = a.acts[part], h = a.h, f = a.f, n = a.n
            var r = r0
            while r < r1 {
                let rows = vDSP_Length(min(a.t, r1 - r))
                widen(a.gate + r * h, tile, count: Int(rows) * h)
                for j in 0..<n { vDSP_mmul(tile, 1, a.x + j * h, 1, a.gT + j * f + r, 1, rows, 1, vDSP_Length(h)) }
                widen(a.up + r * h, tile, count: Int(rows) * h)
                for j in 0..<n { vDSP_mmul(tile, 1, a.x + j * h, 1, a.uT + j * f + r, 1, rows, 1, vDSP_Length(h)) }
                for j in 0..<n { siluMul(a.gT + j * f + r, a.uT + j * f + r, scratch: act, count: Int(rows)) }
                r += Int(rows)
            }
        }
        // Phase 2: y = h downᵀ. Split over H.
        parallel(rows: a.h, tile: a.t, threads: threads) { part, r0, r1 in
            let tile = a.tiles[part], h = a.h, f = a.f, n = a.n
            var r = r0
            while r < r1 {
                let rows = vDSP_Length(min(a.t, r1 - r))
                widen(a.down + r * f, tile, count: Int(rows) * f)
                for j in 0..<n { vDSP_mmul(tile, 1, a.gT + j * f, 1, a.y + j * h + r, 1, rows, 1, vDSP_Length(f)) }
                r += Int(rows)
            }
        }
    }

    /// n > gemvRows: the transposed layout, so each weight tile is one GEMM.
    private static func runBatch(_ a: Args, threads: Int) {
        let h = a.h, n = a.n
        vDSP_mtrans(a.x, 1, a.xT, 1, vDSP_Length(h), vDSP_Length(n))        // xT [H, n]

        // Phase 1: gᵀ, uᵀ [F, n], then hᵀ = silu(gᵀ) * uᵀ in place of gᵀ. Split over F.
        parallel(rows: a.f, tile: a.t, threads: threads) { part, r0, r1 in
            let tile = a.tiles[part], act = a.acts[part], h = a.h, n = a.n
            var r = r0
            while r < r1 {
                let rows = min(a.t, r1 - r)
                widen(a.gate + r * h, tile, count: rows * h)
                vDSP_mmul(tile, 1, a.xT, 1, a.gT + r * n, 1, vDSP_Length(rows), vDSP_Length(n), vDSP_Length(h))
                widen(a.up + r * h, tile, count: rows * h)
                vDSP_mmul(tile, 1, a.xT, 1, a.uT + r * n, 1, vDSP_Length(rows), vDSP_Length(n), vDSP_Length(h))
                siluMul(a.gT + r * n, a.uT + r * n, scratch: act, count: rows * n)
                r += rows
            }
        }

        // Phase 2: yᵀ [H, n] = down [H, F] · hᵀ [F, n]. Split over H.
        parallel(rows: h, tile: a.t, threads: threads) { part, r0, r1 in
            let tile = a.tiles[part], f = a.f, n = a.n
            var r = r0
            while r < r1 {
                let rows = min(a.t, r1 - r)
                widen(a.down + r * f, tile, count: rows * f)
                vDSP_mmul(tile, 1, a.gT, 1, a.yT + r * n, 1, vDSP_Length(rows), vDSP_Length(n), vDSP_Length(f))
                r += rows
            }
        }

        vDSP_mtrans(a.yT, 1, a.y, 1, vDSP_Length(n), vDSP_Length(h))        // y [n, H]
    }

    /// Splits `rows` into whole tiles over at most `threads` parts and runs them concurrently.
    static func parallel(rows: Int, tile: Int, threads: Int, _ body: @Sendable (Int, Int, Int) -> Void) {
        let tilesTotal = (rows + tile - 1) / tile
        let parts = max(1, min(threads, tilesTotal))
        let per = (tilesTotal + parts - 1) / parts
        if parts == 1 { body(0, 0, rows); return }
        DispatchQueue.concurrentPerform(iterations: parts) { p in
            let r0 = p * per * tile, r1 = min(rows, (p + 1) * per * tile)
            if r0 < r1 { body(p, r0, r1) }
        }
    }

    /// FP16 -> FP32 (exact) with vImage.
    @inline(__always)
    static func widen(_ src: UnsafePointer<UInt16>, _ dst: UnsafeMutablePointer<Float>, count: Int) {
        var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src), height: 1, width: vImagePixelCount(count), rowBytes: 2 * count)
        var d = vImage_Buffer(data: dst, height: 1, width: vImagePixelCount(count), rowBytes: 4 * count)
        vImageConvert_Planar16FtoPlanarF(&s, &d, vImage_Flags(kvImageNoFlags))
    }

    /// g <- g / (1 + e^(-g)) * u
    @inline(__always)
    static func siluMul(_ g: UnsafeMutablePointer<Float>, _ u: UnsafePointer<Float>, scratch e: UnsafeMutablePointer<Float>, count: Int) {
        var n32 = Int32(count)
        let n = vDSP_Length(count)
        vDSP_vneg(g, 1, e, 1, n)
        vvexpf(e, e, &n32)
        var one: Float = 1
        vDSP_vsadd(e, 1, &one, e, 1, n)
        vDSP_vdiv(e, 1, g, 1, g, 1, n)       // g = g / e
        vDSP_vmul(g, 1, u, 1, g, 1, n)
    }
}

/// The pointers one kernel call works on, handed to the worker threads. Each thread writes only
/// its own rows of gᵀ/uᵀ/yᵀ and its own tile and scratch, so sharing them is safe.
private struct Args: @unchecked Sendable {
    let x: UnsafePointer<Float>
    let y, xT, gT, uT, yT: UnsafeMutablePointer<Float>
    let tiles, acts: [UnsafeMutablePointer<Float>]
    let gate, up, down: UnsafePointer<UInt16>
    let h, f, n, t: Int
}

/// A growable FP32 scratch buffer, reused across calls.
struct Buffer {
    private(set) var ptr: UnsafeMutablePointer<Float>?
    private(set) var capacity = 0

    mutating func reserve(_ count: Int) -> UnsafeMutablePointer<Float> {
        if count > capacity || ptr == nil {
            ptr?.deallocate()
            let c = max(count, 16)
            ptr = UnsafeMutablePointer<Float>.allocate(capacity: c)
            capacity = c
        }
        return ptr!
    }

    mutating func release() { ptr?.deallocate(); ptr = nil; capacity = 0 }
}

extension KernelWorkspace {
    /// Convenience for tests and the benchmark: one call on Swift arrays.
    public func run(_ w: ExpertWeights, x: [Float], rows: Int) -> [Float] {
        precondition(x.count == rows * w.hidden)
        var y = [Float](repeating: 0, count: rows * w.hidden)
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in run(w, x: xp.baseAddress!, rows: rows, y: yp.baseAddress!) }
        }
        return y
    }
}
