// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
import os

/// One accepted Call, checked by the session: every item is either an expert it holds with a
/// tensor of the right shape and byte length, or NOT_HOSTED.
struct CallJob: Sendable {
    enum Work: Sendable {
        case compute(ExpertWeights, Attach.Tensor, WireEncoding, rows: Int)
        case notHosted
    }
    let callId: UInt64
    let items: [(expertId: String, work: Work)]
    let threads: Int
}

/// What a worker hands back: the Result frame's protobuf (sealed by the session) and its numbers.
struct CallOutcome: Sendable {
    let callId: UInt64
    let plaintext: Data
    let computeMs: Double
    let items: Int, rows: Int, ok: Int, notHosted: Int
}

/// Compute workers off the network loop. Each worker is a serial queue that owns a kernel
/// workspace (whose buffers are reused call after call), so at most `workers` calls compute at
/// once and the rest wait in the queues; the session bounds the total with max_inflight.
/// Kernels inside a call are multithreaded.
public final class ComputeEngine: Sendable {
    private struct Worker: @unchecked Sendable {    // the workspace is only touched on its queue
        let queue: DispatchQueue
        let workspace: KernelWorkspace
    }
    private let workers: [Worker]
    private let queued: OSAllocatedUnfairLock<[Int]>
    public let threads: Int

    public init(workers: Int = 2, threads: Int = 4) {
        let n = max(1, workers)
        self.threads = max(1, threads)
        self.workers = (0..<n).map { i in
            Worker(queue: DispatchQueue(label: "ai.brahma.device.compute.\(i)", qos: .userInitiated),
                   workspace: KernelWorkspace(threads: max(1, threads)))
        }
        queued = OSAllocatedUnfairLock(initialState: [Int](repeating: 0, count: n))
    }

    func run(_ job: CallJob) async -> CallOutcome {
        let i = queued.withLock { q -> Int in
            let i = q.indices.min { q[$0] < q[$1] }!
            q[i] += 1
            return i
        }
        let w = workers[i]
        return await withCheckedContinuation { cont in
            w.queue.async {
                let out = Self.compute(job, w.workspace)
                self.queued.withLock { $0[i] -= 1 }
                cont.resume(returning: out)
            }
        }
    }

    static func compute(_ job: CallJob, _ ws: KernelWorkspace, sliceBytes: Int = 16 << 20) -> CallOutcome {
        let t0 = DispatchTime.now().uptimeNanoseconds
        var results: [Attach.ItemResult] = []
        results.reserveCapacity(job.items.count)
        var rows = 0, ok = 0, nh = 0
        for (id, work) in job.items {
            switch work {
            case .notHosted:
                results.append(.init(expertId: id, status: .notHosted)); nh += 1
            case .compute(let w, let t, let enc, let n):
                let count = n * w.hidden
                let x = ws.input.reserve(count), y = ws.output.reserve(count)
                do {
                    try t.data.withUnsafeBytes { try Codec.decode($0, enc, into: UnsafeMutableBufferPointer(start: x, count: count)) }
                } catch {
                    // Checked by the session before the job was queued; unreachable.
                    results.append(.init(expertId: id, status: .notHosted)); nh += 1
                    continue
                }
                // Big batches go through the kernel in slices, so its scratch stays near 16 MiB
                // whatever the expert's size (the parent's rows are bounded only by the 8 MiB frame).
                let slice = max(1, min(n, sliceBytes / (4 * max(w.hidden, w.ffn))))
                var r0 = 0
                while r0 < n {
                    let rows = min(slice, n - r0)
                    ws.run(w, x: x + r0 * w.hidden, rows: rows, y: y + r0 * w.hidden, threads: job.threads)
                    r0 += rows
                }
                let data = Codec.encode(UnsafeBufferPointer(start: y, count: count), enc)
                results.append(.init(expertId: id, status: .ok, output: .init(data: data, encoding: enc, shape: t.shape)))
                rows += n; ok += 1
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        let frame = Attach.Frame.result(.init(callId: job.callId, items: results, computeMs: Float(ms)))
        return CallOutcome(callId: job.callId, plaintext: frame.serialized(), computeMs: ms,
                           items: job.items.count, rows: rows, ok: ok, notHosted: nh)
    }
}
