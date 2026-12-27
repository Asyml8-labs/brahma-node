// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation

/// How a session ended.
public enum SessionEnd: Sendable, Equatable, CustomStringConvertible {
    /// We closed cleanly (serving no longer allowed, or the owner stopped it).
    case goodbye(String)
    case parentGoodbye(String)
    case parentError(String)
    /// The parent refused us at the handshake, or could not prove it holds the key. Retrying will
    /// not help until the device is paired again.
    case rejected(String)
    /// The parent broke the protocol; we closed.
    case violation(String)
    /// Nothing heard for the idle timeout.
    case idle
    case transport(String)
    /// The session used its key for 2^32 frames; reconnect for fresh keys.
    case keyExhausted

    public var description: String {
        switch self {
        case .goodbye(let r): "closed: \(r)"
        case .parentGoodbye(let r): "parent said goodbye: \(r)"
        case .parentError(let r): "parent error: \(r)"
        case .rejected(let r): "rejected: \(r)"
        case .violation(let r): "protocol violation: \(r)"
        case .idle: "parent silent for too long"
        case .transport(let r): "connection lost: \(r)"
        case .keyExhausted: "session key used up"
        }
    }

    /// Worth reconnecting with backoff (everything but a refusal and our own goodbye).
    public var retryable: Bool {
        switch self { case .rejected, .goodbye: false; default: true }
    }
}

public struct SessionConfig: Sendable {
    public var platform: String
    public var appVersion: String
    public var deviceModel: String
    public var heartbeatInterval: Duration = .seconds(2)
    public var idleTimeout: Duration = .seconds(10)
    public var handshakeTimeout: Duration = .seconds(10)
    public var maxRowsPerItem = 8192
    public var maxItemsPerCall = 1024
    /// Never logs rows, weights or keys: state changes and counts only.
    public var log: @Sendable (String) -> Void = { _ in }

    public init(platform: String, appVersion: String, deviceModel: String) {
        self.platform = platform; self.appVersion = appVersion; self.deviceModel = deviceModel
    }
}

public struct SessionStats: Sendable, Equatable {
    public var calls: UInt64 = 0
    public var items: UInt64 = 0
    public var rows: UInt64 = 0
    public var notHosted: UInt64 = 0
    public var overloaded: UInt64 = 0
    public var computeMsTotal: Double = 0
    public var bytesIn: UInt64 = 0
    public var bytesOut: UInt64 = 0
    public var meanMs: Double { calls == 0 ? 0 : computeMsTotal / Double(calls) }
    public init() {}
}

public struct SessionSnapshot: Sendable, Equatable {
    public var handshaken: Bool
    public var parentNodeId: UInt32?
    public var experts: Int
    public var heldBytes: UInt64
    public var loading: Int
    public var inflight: Int
    public var stats: SessionStats
    public var decision: ServingDecision
}

/// One connection to the parent: the handshake, then the session flow of
/// docs/attach-protocol.md. All protocol state lives on this actor; compute runs on the
/// engine's workers; one writer task sends frames in the order they were sealed.
public actor DeviceSession {
    public let link: AttachLink
    let config: SessionConfig
    let transport: any AttachTransport
    let engine: ComputeEngine
    var decision: ServingDecision

    private var sealer: Sealer?
    private var opener: Opener?
    private var parentNodeId: UInt32?
    private var experts: [String: ExpertWeights] = [:]
    private var assembling: [String: WeightAssembler] = [:]
    private var discarding: [String: UInt64] = [:]          // refused experts: next expected offset
    private var inflight: Set<UInt64> = []
    private var stats = SessionStats()
    private var lastHeard = ContinuousClock.now
    private var lastSent = ContinuousClock.now
    private var ended: SessionEnd?
    private var endWaiters: [CheckedContinuation<SessionEnd, Never>] = []
    private let outbox: AsyncStream<Data>.Continuation
    private let outStream: AsyncStream<Data>
    private var writer: Task<Void, Never>?
    private var reader: Task<Void, Never>?
    private var ticker: Task<Void, Never>?

    public init(link: AttachLink, config: SessionConfig, transport: any AttachTransport, engine: ComputeEngine,
                decision: ServingDecision) {
        self.link = link; self.config = config; self.transport = transport; self.engine = engine; self.decision = decision
        (outStream, outbox) = AsyncStream.makeStream(of: Data.self)
    }

    // MARK: lifecycle

    /// Runs the session to its end. Cancelling the calling task closes it with Goodbye.
    public func run() async -> SessionEnd {
        let stream = outStream, transport = transport
        writer = Task { [weak self] in
            for await msg in stream {
                do { try await transport.send(msg) } catch {
                    await self?.finish(.transport("\(error.localizedDescription)"))
                    break
                }
            }
            transport.close()
        }
        return await withTaskCancellationHandler {
            do {
                try await handshake()
            } catch let e as SessionEnd {
                finish(e)
                return await waitForEnd()
            } catch {
                finish(.transport(error.localizedDescription))
                return await waitForEnd()
            }
            sendCapabilities()
            let transport = self.transport
            reader = Task { [weak self] in
                while true {
                    let msg: Data
                    do { msg = try await transport.receive() } catch {
                        let why = (error as? TransportError)?.description ?? error.localizedDescription
                        await self?.finish(error as? TransportError == .textMessage ? .violation(why) : .transport(why))
                        return
                    }
                    guard let self else { return }
                    if await !self.handleInbound(msg) { return }
                }
            }
            ticker = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(250))
                    guard let self, await self.tick() else { return }
                }
            }
            return await waitForEnd()
        } onCancel: {
            Task { await self.stop(reason: "stopped") }
        }
    }

    /// Sends Goodbye and closes; returns once the goodbye was handed to the socket (at most ~1 s).
    public func stop(reason: String) async {
        guard ended == nil else { return }
        if sealer != nil { send(.goodbye(.init(reason: reason))) }
        finish(.goodbye(reason))
        // The writer ends once the queue is drained, or when finish()'s forced close (1 s) fails its send.
        await writer?.value
    }

    private func waitForEnd() async -> SessionEnd {
        if let e = ended { return e }
        return await withCheckedContinuation { endWaiters.append($0) }
    }

    func finish(_ e: SessionEnd) {
        guard ended == nil else { return }
        ended = e
        config.log("session ended: \(e)")
        // The reader is not cancelled: cancelling its receive would abort the socket before the
        // writer has flushed a Goodbye. It ends when the socket closes, below.
        ticker?.cancel()
        outbox.finish()                                  // the writer drains, then closes the socket
        let transport = self.transport
        Task { try? await Task.sleep(for: .seconds(1)); transport.close() }
        for (_, a) in assembling { a.discard() }
        assembling.removeAll()
        experts.removeAll()                              // weights are dropped with the session
        for w in endWaiters { w.resume(returning: e) }
        endWaiters.removeAll()
    }

    private func violation(_ why: String) {
        config.log("closing: \(why)")
        if sealer != nil { send(.error(.init(message: "protocol violation"))) }
        finish(.violation(why))
    }

    // MARK: handshake

    private func handshake() async throws {
        let nonce = AttachCrypto.randomBytes(AttachCrypto.nonceBytes)
        let hello = Attach.Frame.hello(.init(version: 1, deviceId: link.deviceId, deviceNonce: nonce,
                                             platform: config.platform, appVersion: config.appVersion))
        sendClear(hello)
        let msg = try await receiveWithTimeout(config.handshakeTimeout)
        let frame: Attach.Frame
        do { frame = try Framing.openClear(msg) } catch { throw SessionEnd.violation("bad handshake frame") }
        let c: Attach.Challenge
        switch frame {
        case .challenge(let ch): c = ch
        case .error(let e): throw SessionEnd.rejected(e.message.isEmpty ? "refused by the parent" : e.message)
        default: throw SessionEnd.violation("expected Challenge, got \(frame.kind)")
        }
        guard c.parentNonce.count == AttachCrypto.nonceBytes else { throw SessionEnd.violation("bad parent nonce") }
        guard AttachCrypto.verifyParentProof(c.parentProof, key: link.key, deviceId: link.deviceId, deviceNonce: nonce,
                                             parentNonce: c.parentNonce, parentNodeId: c.parentNodeId) else {
            throw SessionEnd.rejected("the parent could not prove it holds this device's key")
        }
        let proof = AttachCrypto.deviceProof(key: link.key, deviceId: link.deviceId, deviceNonce: nonce,
                                             parentNonce: c.parentNonce, parentNodeId: c.parentNodeId)
        sendClear(.proof(.init(deviceProof: proof)))
        let (kd, kp) = AttachCrypto.sessionKeys(key: link.key, deviceNonce: nonce, parentNonce: c.parentNonce)
        sealer = Sealer(key: kd, direction: AttachCrypto.d2p)
        opener = Opener(key: kp, direction: AttachCrypto.p2d)
        parentNodeId = c.parentNodeId
        lastHeard = .now
        config.log("attached to node \(c.parentNodeId) at \(link.parentAddress)")
    }

    private func receiveWithTimeout(_ timeout: Duration) async throws -> Data {
        let transport = self.transport
        return try await withThrowingTaskGroup(of: Data.self) { g in
            g.addTask { try await transport.receive() }
            g.addTask { try await Task.sleep(for: timeout); throw TransportError.timeout }
            defer { g.cancelAll() }
            guard let first = try await g.next() else { throw TransportError.closed }
            return first
        }
    }

    // MARK: sending

    private func sendClear(_ f: Attach.Frame) {
        guard ended == nil, let d = try? Framing.clear(f) else { return }
        stats.bytesOut += UInt64(d.count)
        outbox.yield(d)
        lastSent = .now
    }

    private func send(_ f: Attach.Frame) { sendSealed(f.serialized()) }

    private func sendSealed(_ plaintext: Data) {
        guard ended == nil, sealer != nil else { return }
        let d: Data
        do { d = try sealer!.seal(plaintext) } catch {
            finish(.keyExhausted)
            return
        }
        stats.bytesOut += UInt64(d.count)
        outbox.yield(d)
        lastSent = .now
    }

    private func sendCapabilities() {
        let d = decision
        send(.capabilities(.init(memoryBudgetBytes: d.budgetBytes, cores: UInt32(d.threads),
                                 encodings: WireEncoding.allCases.map(\.rawValue), deviceModel: config.deviceModel,
                                 charging: d.charging, thermal: d.thermal.rawValue, maxInflight: UInt32(d.maxInflight))))
    }

    // MARK: policy

    /// A new serving decision from the runner: Goodbye when serving is no longer allowed, new
    /// Capabilities when the limits changed, and experts dropped when the budget shrank below
    /// what is held (memory pressure).
    public func apply(_ d: ServingDecision) async {
        guard ended == nil else { return }
        if !d.serve {
            await stop(reason: d.reason ?? "stopping")
            return
        }
        let old = decision
        decision = d
        guard sealer != nil else { return }
        if ServingPolicy.capabilitiesChanged(old, d) { sendCapabilities() }
        var held = heldBytes
        if held > d.budgetBytes {
            for (id, w) in experts.sorted(by: { $0.value.size > $1.value.size }) where held > d.budgetBytes {
                experts.removeValue(forKey: id)
                held -= UInt64(w.size)
                config.log("dropped \(id): over the memory budget")
            }
        }
    }

    var heldBytes: UInt64 { experts.values.reduce(0) { $0 + UInt64($1.size) } }
    private var pendingBytes: UInt64 { assembling.values.reduce(0) { $0 + UInt64($1.size) } }

    public func snapshot() -> SessionSnapshot {
        SessionSnapshot(handshaken: sealer != nil, parentNodeId: parentNodeId, experts: experts.count, heldBytes: heldBytes,
                        loading: assembling.count, inflight: inflight.count, stats: stats, decision: decision)
    }

    // MARK: receiving

    /// -> false once the session has ended.
    func handleInbound(_ msg: Data) -> Bool {
        guard ended == nil else { return false }
        lastHeard = .now
        stats.bytesIn += UInt64(msg.count)
        let frame: Attach.Frame
        do { frame = try opener!.open(msg) } catch {
            violation("\(error)")
            return false
        }
        switch frame {
        case .assign(let a): handleAssign(a)
        case .weightChunk(let c): handleChunk(c)
        case .release(let r): handleRelease(r)
        case .call(let c): handleCall(c)
        case .heartbeat: break
        case .goodbye(let g): finish(.parentGoodbye(g.reason))
        case .error(let e): finish(.parentError(e.message))
        default: violation("unexpected \(frame.kind) from the parent")
        }
        return ended == nil
    }

    private func handleAssign(_ a: Attach.Assign) {
        for spec in a.experts {
            let id = spec.expertId
            if let old = assembling.removeValue(forKey: id) { old.discard() }
            discarding.removeValue(forKey: id)
            let size: Int
            do { size = try spec.validatedSize() } catch {
                refuse(id, (error as? WeightError)?.description ?? "bad expert spec")
                continue
            }
            let replaced = UInt64(experts[id]?.size ?? 0)
            if heldBytes - replaced + pendingBytes + UInt64(size) > decision.budgetBytes {
                refuse(id, WeightError.overBudget.description)
                continue
            }
            do { assembling[id] = try WeightAssembler(spec: spec, size: size) } catch {
                refuse(id, WeightError.outOfMemory.description)
            }
        }
    }

    /// Loaded{ok = false} now; the expert's chunks that follow are checked for order and dropped.
    private func refuse(_ id: String, _ why: String) {
        discarding[id] = 0
        send(.loaded(.init(expertId: id, ok: false, error: why)))
        config.log("refused \(id): \(why)")
    }

    private func handleChunk(_ c: Attach.WeightChunk) {
        let id = c.expertId
        if let asm = assembling[id] {
            do { try asm.add(c) } catch {
                violation("\(id): \(error)")
                return
            }
            guard c.last else { return }
            assembling.removeValue(forKey: id)
            switch asm.finish() {
            case .success(let w):
                experts[id] = w
                send(.loaded(.init(expertId: id, ok: true)))
                config.log("loaded \(id) (\(w.size >> 10) KiB)")
            case .failure(let e):
                send(.loaded(.init(expertId: id, ok: false, error: e.description)))
                config.log("refused \(id): \(e)")
            }
        } else if let next = discarding[id] {
            guard c.data.count <= Framing.maxChunk, c.offset == next else {
                violation("\(id): weight chunk out of order")
                return
            }
            if c.last { discarding.removeValue(forKey: id) } else { discarding[id] = next + UInt64(c.data.count) }
        } else {
            violation("weight chunk for an expert that was not assigned")
        }
    }

    private func handleRelease(_ r: Attach.Release) {
        for id in r.expertIds {
            experts.removeValue(forKey: id)
            assembling.removeValue(forKey: id)?.discard()
            discarding.removeValue(forKey: id)
        }
    }

    private func handleCall(_ c: Attach.Call) {
        guard !inflight.contains(c.callId) else { violation("call id \(c.callId) is already in flight"); return }
        guard c.items.count <= config.maxItemsPerCall else { violation("call with \(c.items.count) items"); return }
        stats.calls += 1
        stats.items += UInt64(c.items.count)
        if inflight.count >= decision.maxInflight {
            stats.overloaded += UInt64(c.items.count)
            send(.result(.init(callId: c.callId, items: c.items.map { .init(expertId: $0.expertId, status: .overloaded) }, computeMs: 0)))
            return
        }
        var work: [(expertId: String, work: CallJob.Work)] = []
        work.reserveCapacity(c.items.count)
        var anyCompute = false
        for item in c.items {
            guard let w = experts[item.expertId] else { work.append((item.expertId, .notHosted)); continue }
            guard let t = item.tensor, let enc = t.encoding, t.shape.count == 2, Int(t.shape[1]) == w.hidden,
                  t.shape[0] >= 1, Int(t.shape[0]) <= config.maxRowsPerItem,
                  t.data.count == WireEncoding.byteCount(numel: Int(t.shape[0]) * w.hidden, enc) else {
                violation("call \(c.callId): bad tensor for \(item.expertId)")
                return
            }
            work.append((item.expertId, .compute(w, t, enc, rows: Int(t.shape[0]))))
            anyCompute = true
        }
        if !anyCompute {
            stats.notHosted += UInt64(work.count)
            send(.result(.init(callId: c.callId, items: work.map { .init(expertId: $0.expertId, status: .notHosted) }, computeMs: 0)))
            return
        }
        inflight.insert(c.callId)
        let job = CallJob(callId: c.callId, items: work, threads: decision.threads)
        let engine = self.engine
        Task { [weak self] in
            let out = await engine.run(job)
            await self?.complete(out)
        }
    }

    private func complete(_ out: CallOutcome) {
        inflight.remove(out.callId)
        guard ended == nil else { return }
        stats.rows += UInt64(out.rows)
        stats.notHosted += UInt64(out.notHosted)
        stats.computeMsTotal += out.computeMs
        sendSealed(out.plaintext)
    }

    // MARK: timers

    /// -> false once the session has ended.
    func tick() -> Bool {
        guard ended == nil else { return false }
        let now = ContinuousClock.now
        if now - lastHeard > config.idleTimeout { finish(.idle); return false }
        if now - lastSent >= config.heartbeatInterval {
            let ms = UInt64(max(0, Date().timeIntervalSince1970 * 1000))
            send(.heartbeat(.init(timeMs: ms, charging: decision.charging, thermal: decision.thermal.rawValue)))
        }
        return ended == nil
    }
}

extension SessionEnd: Error {}
