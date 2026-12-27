// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation
import Testing
@testable import BrahmaDevice

/// The device session end to end over a real WebSocket on 127.0.0.1, against FakeParent.
@Suite(.serialized) struct SessionTests {
    static func config(idle: Duration = .seconds(10)) -> SessionConfig {
        var c = SessionConfig(platform: "macos", appVersion: "test", deviceModel: "test-mac")
        c.heartbeatInterval = .milliseconds(300)
        c.idleTimeout = idle
        c.handshakeTimeout = .seconds(3)
        if ProcessInfo.processInfo.environment["BRAHMA_TEST_LOG"] != nil { c.log = { print("[device] \($0)") } }
        return c
    }

    static func decision(budget: UInt64 = 64 << 20, maxInflight: Int = 4) -> ServingDecision {
        ServingPolicy(requireActive: true, requireCharging: true, fixedBudget: budget, maxInflight: maxInflight, threads: 2)
            .decide(ManualConditions().snapshot())
    }

    static func start(_ p: FakeParent, decision: ServingDecision = decision(), config: SessionConfig = config())
        -> (DeviceSession, Task<SessionEnd, Never>) {
        let s = DeviceSession(link: p.link, config: config, transport: WebSocketTransport(url: p.link.webSocketURL),
                              engine: ComputeEngine(workers: 2, threads: 2), decision: decision)
        return (s, Task { await s.run() })
    }

    static func expert() throws -> (Attach.ExpertSpec, Data, [String: Any]) {
        let doc = try Fixtures.json("kernel.json")
        let raw = try Fixtures.raw("kernel.raw")
        let spec = Attach.ExpertSpec(expertId: "L3.E7", hidden: 256, ffn: 192, size: UInt64(raw.count), sha256: Data(SHA256.hash(data: raw)))
        return (spec, raw, doc)
    }

    static func end(_ t: Task<SessionEnd, Never>, within: Duration = .seconds(5)) async -> SessionEnd? {
        await withTaskGroup(of: SessionEnd?.self) { g in
            g.addTask { await t.value }
            g.addTask { try? await Task.sleep(for: within); return nil }
            let r = await g.next()!
            g.cancelAll()
            return r
        }
    }

    @Test func handshakeLoadCallReleaseHeartbeatGoodbye() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p)
        let c = try await p.next()
        let hello = try await c.handshake(key: p.key, nodeId: p.nodeId)
        #expect(hello.version == 1 && hello.deviceId == p.deviceId && hello.deviceNonce.count == 32 && hello.platform == "macos")

        guard case .capabilities(let caps) = try await c.frame() else { Issue.record("capabilities first"); return }
        #expect(caps.encodings == [0, 1, 2, 3] && caps.memoryBudgetBytes == 64 << 20 && caps.maxInflight == 4)
        #expect(caps.cores == 2 && caps.charging && caps.deviceModel == "test-mac")

        let (spec, raw, doc) = try Self.expert()
        try await c.assign(spec, payload: raw, chunk: 100_000)
        #expect(try await c.frame() == .loaded(.init(expertId: "L3.E7", ok: true)))

        let calls = doc["calls"] as! [String: [String: String]]
        var items = WireEncoding.allCases.map { e in
            Attach.Item(expertId: "L3.E7", tensor: .init(data: hex(calls[e.description]!["request"]!), encoding: e, shape: [3, 256]))
        }
        items.append(.init(expertId: "L9.E9", tensor: .init(data: Data(count: 12), encoding: .fp16, shape: [3, 2])))
        let callId: UInt64 = (1 << 40) + 5
        try await c.sendFrame(.call(.init(callId: callId, items: items)))
        guard case .result(let r) = try await c.frame() else { Issue.record("result"); return }
        #expect(r.callId == callId && r.items.count == 5 && r.computeMs > 0)
        for (i, e) in WireEncoding.allCases.enumerated() {
            let it = r.items[i]
            #expect(it.expertId == "L3.E7" && it.status == .ok && it.output?.encoding == e && it.output?.shape == [3, 256])
            let y = try Codec.decode(it.output!.data, e, count: 3 * 256)
            let ref = floats(calls[e.description]!["reference_f32"]!)
            let theirs = try Codec.decode(hex(calls[e.description]!["response"]!), e, count: 3 * 256)
            if e == .fp32 {
                #expect(zip(y, ref).allSatisfy { abs($0 - $1) <= 1e-5 + 1e-4 * abs($1) })
            } else {
                #expect(relL2(y, ref) <= max(["FP16": 5e-3, "INT8": 1.2e-2, "INT4": 0.05][e.description]!, 1.01 * relL2(theirs, ref)))
            }
        }
        #expect(r.items[4] == .init(expertId: "L9.E9", status: .notHosted))

        try await c.sendFrame(.release(.init(expertIds: ["L3.E7"])))
        try await c.sendFrame(.call(.init(callId: 9, items: [items[0]])))
        #expect(try await c.frame() == .result(.init(callId: 9, items: [.init(expertId: "L3.E7", status: .notHosted)], computeMs: 0)))

        guard case .heartbeat(let hb) = try await c.frame(timeout: .seconds(3), heartbeats: true) else { Issue.record("heartbeat"); return }
        #expect(hb.timeMs > 1_700_000_000_000 && hb.charging)

        try await c.sendFrame(.goodbye(.init(reason: "parent stopping")))
        #expect(await Self.end(task) == .parentGoodbye("parent stopping"))
    }

    @Test func refusedExpertsAreAnsweredAndTheirChunksDropped() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p, decision: Self.decision(budget: 400_000))
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        let (spec, raw, _) = try Self.expert()

        var badSha = spec; badSha.expertId = "L0.E0"; badSha.sha256 = Data(repeating: 5, count: 32)
        try await c.assign(badSha, payload: raw)
        #expect(try await c.frame() == .loaded(.init(expertId: "L0.E0", ok: false, error: "sha256 mismatch")))

        var badSize = spec; badSize.expertId = "L0.E1"; badSize.size += 2
        try await c.sendFrame(.assign(.init(experts: [badSize])))
        #expect(try await c.frame() == .loaded(.init(expertId: "L0.E1", ok: false, error: "size mismatch")))
        try await c.stream("L0.E1", payload: raw + Data([0, 0]))

        var short = spec; short.expertId = "L0.E2"
        try await c.sendFrame(.assign(.init(experts: [short])))
        try await c.stream("L0.E2", payload: raw.prefix(1000))
        #expect(try await c.frame() == .loaded(.init(expertId: "L0.E2", ok: false, error: "size mismatch")))

        // 294,912 bytes fit in 400,000 once; a second expert at the same time does not.
        var a = spec; a.expertId = "L1.E0"
        var b = spec; b.expertId = "L1.E1"
        try await c.sendFrame(.assign(.init(experts: [a, b])))
        #expect(try await c.frame() == .loaded(.init(expertId: "L1.E1", ok: false, error: "over memory budget")))
        try await c.stream("L1.E0", payload: raw)
        try await c.stream("L1.E1", payload: raw)
        #expect(try await c.frame() == .loaded(.init(expertId: "L1.E0", ok: true)))

        let t = Attach.Tensor(data: Codec.encode([Float](repeating: 0.5, count: 256), .fp16), encoding: .fp16, shape: [1, 256])
        try await c.sendFrame(.call(.init(callId: 1, items: [.init(expertId: "L1.E1", tensor: t), .init(expertId: "L1.E0", tensor: t)])))
        guard case .result(let r) = try await c.frame() else { Issue.record("result"); return }
        #expect(r.items.map(\.status) == [.notHosted, .ok])
        task.cancel()
        #expect(await Self.end(task) == .goodbye("stopped"))
    }

    @Test func wrongParentProofIsRejectedWithoutAProof() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p)
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId, badProof: true)
        guard case .rejected = await Self.end(task) else { Issue.record("expected rejected"); return }
        // The device sent nothing after the Challenge: no Proof, just the close.
        if case .binary = await c.event(timeout: .seconds(2)) { Issue.record("device answered a bad challenge") }
    }

    @Test func refusalAtTheHandshakeIsRejected() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p)
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId, refuse: "revoked")
        #expect(await Self.end(task) == .rejected("revoked"))
    }

    @Test func replayedFrameClosesTheSession() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p)
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        let hb = try c.sealer!.seal(.heartbeat(.init(timeMs: 1, charging: false, thermal: 0)))
        try await c.send(hb)
        try await c.send(hb)
        guard case .violation = await Self.end(task) else { Issue.record("expected violation"); return }
        #expect(try await c.frame() == .error(.init(message: "protocol violation")))
    }

    @Test func textMessageClosesTheSession() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p)
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        try await c.send(Data("hello".utf8), text: true)
        guard case .violation = await Self.end(task) else { Issue.record("expected violation"); return }
    }

    @Test func chunkOutOfOrderOrUnassignedClosesTheSession() async throws {
        for unassigned in [false, true] {
            let p = try await FakeParent()
            defer { p.stop() }
            let (_, task) = Self.start(p)
            let c = try await p.next()
            try await c.handshake(key: p.key, nodeId: p.nodeId)
            _ = try await c.frame()
            let (spec, raw, _) = try Self.expert()
            if !unassigned { try await c.sendFrame(.assign(.init(experts: [spec]))) }
            try await c.sendFrame(.weightChunk(.init(expertId: spec.expertId, offset: 10, data: raw.prefix(10), last: false)))
            guard case .violation = await Self.end(task) else { Issue.record("expected violation"); return }
        }
    }

    @Test func callsBeyondMaxInflightAreOverloaded() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p, decision: Self.decision(maxInflight: 1))
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        let (spec, raw, _) = try Self.expert()
        try await c.assign(spec, payload: raw)
        _ = try await c.frame()
        var rng = SplitMix(seed: 3)
        let rows = 2048
        let x = (0..<(rows * 256)).map { _ in rng.normal() }
        let t = Attach.Tensor(data: Codec.encode(x, .fp16), encoding: .fp16, shape: [UInt32(rows), 256])
        for id in 1...3 as ClosedRange<UInt64> { try await c.sendFrame(.call(.init(callId: id, items: [.init(expertId: "L3.E7", tensor: t)]))) }
        var statuses: [UInt64: Attach.Status] = [:]
        for _ in 0..<3 {
            guard case .result(let r) = try await c.frame(timeout: .seconds(10)) else { Issue.record("result"); return }
            statuses[r.callId] = r.items[0].status
        }
        #expect(statuses.count == 3)
        #expect(statuses[1] == .ok)
        #expect(statuses.values.contains(.overloaded))
        task.cancel()
        _ = await Self.end(task)
    }

    @Test func silentParentIsClosedAfterTheIdleTimeout() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (_, task) = Self.start(p, config: Self.config(idle: .milliseconds(1200)))
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        guard case .heartbeat = try await c.frame(timeout: .seconds(2), heartbeats: true) else { Issue.record("heartbeat"); return }
        #expect(await Self.end(task, within: .seconds(4)) == .idle)
    }

    @Test func policyStopSendsGoodbye() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let (s, task) = Self.start(p)
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c.frame()
        var d = Self.decision()
        d.thermal = .serious; d.maxInflight = 1
        await s.apply(d)
        guard case .capabilities(let caps) = try await c.frame() else { Issue.record("new capabilities"); return }
        #expect(caps.thermal == 2 && caps.maxInflight == 1)
        d.serve = false; d.reason = "not charging"
        await s.apply(d)
        #expect(try await c.frame() == .goodbye(.init(reason: "not charging")))
        #expect(await Self.end(task) == .goodbye("not charging"))
    }
}

@Suite(.serialized) struct RunnerTests {
    @Test func reconnectsPausesResumesAndSaysGoodbye() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let cond = ManualConditions(.init(active: true, charging: true, thermal: .nominal, availableMemory: nil))
        let r = DeviceRunner(link: p.link, config: SessionTests.config(), policy: ServingPolicy(fixedBudget: 32 << 20, threads: 2),
                             conditions: cond, backoff: Backoff(base: 0.05, cap: 0.2), pollInterval: .milliseconds(50), workers: 1)
        await r.start()

        let c1 = try await p.next()
        try await c1.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c1.frame()
        c1.close()                                           // the parent drops the connection

        let c2 = try await p.next()                         // ... and the device comes back
        try await c2.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c2.frame()
        try await waitFor { await r.currentStatus().state == .serving }
        #expect(await r.currentStatus().sessions == 2)

        cond.update { $0.charging = false }                 // unplugged: Goodbye, then paused
        #expect(try await c2.frame() == .goodbye(.init(reason: "not charging")))
        try await waitFor { await r.currentStatus().state == .paused("not charging") }

        cond.update { $0.charging = true }                  // plugged in again: back
        let c3 = try await p.next()
        try await c3.handshake(key: p.key, nodeId: p.nodeId)
        _ = try await c3.frame()

        await r.stop(reason: "app left the screen")
        #expect(try await c3.frame() == .goodbye(.init(reason: "app left the screen")))
        #expect(await r.currentStatus().state == .stopped)
    }

    @Test func rejectedDeviceStopsRetrying() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let r = DeviceRunner(link: p.link, config: SessionTests.config(), policy: ServingPolicy(fixedBudget: 32 << 20, threads: 1),
                             conditions: ManualConditions(), backoff: Backoff(base: 0.05, cap: 0.1), pollInterval: .milliseconds(50), workers: 1)
        await r.start()
        let c = try await p.next()
        try await c.handshake(key: p.key, nodeId: p.nodeId, refuse: "revoked")
        try await waitFor { await r.currentStatus().state == .rejected("revoked") }
        await #expect(throws: (any Error).self) { _ = try await p.next(timeout: .seconds(1)) }
        await r.stop()
    }

    @Test func wrongKeyNeverAttaches() async throws {
        let p = try await FakeParent()
        defer { p.stop() }
        let r = DeviceRunner(link: p.link, config: SessionTests.config(), policy: ServingPolicy(fixedBudget: 32 << 20, threads: 1),
                             conditions: ManualConditions(), backoff: Backoff(base: 0.05, cap: 0.1), pollInterval: .milliseconds(50), workers: 1)
        await r.start()
        let c = try await p.next()
        // A parent that does not hold the key (a different mesh) cannot produce the proof.
        _ = try? await c.handshake(key: SymmetricKey(size: .bits256), nodeId: p.nodeId)
        try await waitFor {
            if case .rejected = await r.currentStatus().state { return true }
            return false
        }
        await r.stop()
    }
}

func waitFor(_ timeout: Duration = .seconds(5), _ cond: @Sendable () async -> Bool) async throws {
    let deadline = ContinuousClock.now + timeout
    while ContinuousClock.now < deadline {
        if await cond() { return }
        try await Task.sleep(for: .milliseconds(20))
    }
    Issue.record("condition not met within \(timeout)")
}
