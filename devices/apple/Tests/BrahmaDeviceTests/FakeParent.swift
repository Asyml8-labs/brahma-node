// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation
@preconcurrency import Network
@testable import BrahmaDevice

/// A tiny parent for in-process tests: a WebSocket server on 127.0.0.1 (Network.framework,
/// NWListener + NWProtocolWebSocket) that speaks the parent side of attach protocol v1.
/// It is not the Python parent; it only exercises the device end to end over a real socket.
final class FakeParent: @unchecked Sendable {
    let listener: NWListener
    let port: UInt16
    let deviceId = "d-0123456789ab"
    let key = AttachCrypto.deviceKey(meshKey: "test-mesh-key-\(UUID().uuidString)", deviceId: "d-0123456789ab")
    let nodeId: UInt32 = 3
    private let accepted = TimedQueue<ParentConnection>()
    private let queue = DispatchQueue(label: "fake-parent")

    var link: AttachLink { AttachLink(host: "127.0.0.1", port: port, deviceId: deviceId, key: key, nodeId: nodeId, name: "test") }

    init() async throws {
        var lastError: Error = TransportError.closed
        for _ in 0..<40 {
            let p = UInt16.random(in: 48100...48999)
            let params = NWParameters.tcp
            let ws = NWProtocolWebSocket.Options()
            ws.autoReplyPing = true
            ws.maximumMessageSize = 16 << 20
            params.defaultProtocolStack.applicationProtocols.insert(ws, at: 0)
            params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: p)!)
            params.allowLocalEndpointReuse = false
            do {
                let l = try NWListener(using: params)
                let ok = try await Self.start(l, queue: queue, accept: accepted)
                if ok { self.listener = l; self.port = p; return }
                l.cancel()
            } catch { lastError = error }
        }
        throw lastError
    }

    private static func start(_ l: NWListener, queue: DispatchQueue, accept: TimedQueue<ParentConnection>) async throws -> Bool {
        l.newConnectionHandler = { c in
            let pc = ParentConnection(c, queue: queue)
            accept.push(pc)
        }
        return await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
            let once = Once()
            l.stateUpdateHandler = { st in
                switch st {
                case .ready: if once.fire() { cont.resume(returning: true) }
                case .failed, .cancelled: if once.fire() { cont.resume(returning: false) }
                default: break
                }
            }
            l.start(queue: queue)
        }
    }

    func next(timeout: Duration = .seconds(5)) async throws -> ParentConnection {
        guard let c = await accepted.next(timeout: timeout) else { throw TransportError.timeout }
        return c
    }

    func stop() { listener.cancel() }
}

final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    func fire() -> Bool { lock.lock(); defer { lock.unlock() }; if done { return false }; done = true; return true }
}

enum ParentEvent: Sendable { case binary(Data), text(String), closed, timeout }

/// An ordered queue with timed waits (pushes come from Network.framework callbacks, in order).
final class TimedQueue<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var buf: [T] = []
    private var waiter: (id: Int, c: CheckedContinuation<T?, Never>)?
    private var gen = 0
    private var closed = false

    func push(_ e: T, closes: Bool = false) {
        lock.lock()
        if closed { lock.unlock(); return }
        if closes { closed = true }
        if let w = waiter { waiter = nil; lock.unlock(); w.c.resume(returning: e); return }
        buf.append(e)
        lock.unlock()
    }

    /// The next element, or nil on timeout (or once closed and drained).
    func next(timeout: Duration) async -> T? {
        await withCheckedContinuation { (c: CheckedContinuation<T?, Never>) in
            lock.lock()
            if !buf.isEmpty { let e = buf.removeFirst(); lock.unlock(); c.resume(returning: e); return }
            if closed { lock.unlock(); c.resume(returning: nil); return }
            gen += 1
            let id = gen
            waiter = (id, c)
            lock.unlock()
            Task { try? await Task.sleep(for: timeout); self.expire(id) }
        }
    }

    private func expire(_ id: Int) {
        lock.lock()
        guard let w = waiter, w.id == id else { lock.unlock(); return }
        waiter = nil
        lock.unlock()
        w.c.resume(returning: nil)
    }
}

final class Inbox: @unchecked Sendable {
    private let q = TimedQueue<ParentEvent>()
    func push(_ e: ParentEvent) {
        if case .closed = e { q.push(e, closes: true) } else { q.push(e) }
    }
    func next(timeout: Duration) async -> ParentEvent { await q.next(timeout: timeout) ?? .timeout }
}

/// The parent's side of one device connection.
final class ParentConnection: @unchecked Sendable {
    let conn: NWConnection
    let inbox = Inbox()
    var sealer: Sealer?
    var opener: Opener?

    init(_ c: NWConnection, queue: DispatchQueue) {
        conn = c
        c.stateUpdateHandler = { [inbox] st in
            switch st {
            case .failed, .cancelled: inbox.push(.closed)
            default: break
            }
        }
        c.start(queue: queue)
        receiveNext()
    }

    private func receiveNext() {
        conn.receiveMessage { [weak self] content, context, _, error in
            guard let self else { return }
            // A last message can arrive together with the error that ends the connection.
            let meta = context?.protocolMetadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata
            switch meta?.opcode {
            case .binary: if let content { self.inbox.push(.binary(content)) } else if error == nil { self.inbox.push(.binary(Data())) }
            case .text: self.inbox.push(.text(String(decoding: content ?? Data(), as: UTF8.self)))
            case .close: self.inbox.push(.closed); return
            default: break
            }
            if error != nil || (content == nil && context?.isFinal == true) { self.inbox.push(.closed); return }
            self.receiveNext()
        }
    }

    /// The next event, or `.timeout`.
    func event(timeout: Duration = .seconds(5)) async -> ParentEvent { await inbox.next(timeout: timeout) }

    func send(_ d: Data, text: Bool = false) async throws {
        let meta = NWProtocolWebSocket.Metadata(opcode: text ? .text : .binary)
        let ctx = NWConnection.ContentContext(identifier: "msg", metadata: [meta])
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            conn.send(content: d, contentContext: ctx, isComplete: true, completion: .contentProcessed { e in
                if let e { cont.resume(throwing: e) } else { cont.resume() }
            })
        }
    }

    func close() { conn.cancel() }

    // MARK: protocol

    enum Fail: Error { case closed, timeout, unexpected(String) }

    func binary(timeout: Duration = .seconds(5)) async throws -> Data {
        switch await event(timeout: timeout) {
        case .binary(let d): return d
        case .text(let t): throw Fail.unexpected("text \(t)")
        case .closed: throw Fail.closed
        case .timeout: throw Fail.timeout
        }
    }

    /// The parent side of the handshake. -> the device's Hello.
    @discardableResult
    func handshake(key: SymmetricKey, nodeId: UInt32, badProof: Bool = false, refuse: String? = nil) async throws -> Attach.Hello {
        guard case .hello(let hello) = try Framing.openClear(try await binary()) else { throw Fail.unexpected("hello") }
        if let refuse {
            try await send(try Framing.clear(.error(.init(message: refuse))))
            return hello
        }
        let pn = AttachCrypto.randomBytes(32)
        var proof = AttachCrypto.parentProof(key: key, deviceId: hello.deviceId, deviceNonce: hello.deviceNonce, parentNonce: pn, parentNodeId: nodeId)
        if badProof { proof[proof.startIndex] ^= 1 }
        try await send(try Framing.clear(.challenge(.init(parentNonce: pn, parentProof: proof, parentNodeId: nodeId))))
        if badProof { return hello }
        guard case .proof(let p) = try Framing.openClear(try await binary()) else { throw Fail.unexpected("proof") }
        guard AttachCrypto.verifyDeviceProof(p.deviceProof, key: key, deviceId: hello.deviceId, deviceNonce: hello.deviceNonce,
                                             parentNonce: pn, parentNodeId: nodeId) else { throw Fail.unexpected("device proof") }
        let (kd, kp) = AttachCrypto.sessionKeys(key: key, deviceNonce: hello.deviceNonce, parentNonce: pn)
        sealer = Sealer(key: kp, direction: AttachCrypto.p2d)
        opener = Opener(key: kd, direction: AttachCrypto.d2p)
        return hello
    }

    func sendFrame(_ f: Attach.Frame) async throws { try await send(try sealer!.seal(f)) }

    /// The next sealed frame from the device, skipping heartbeats unless asked for.
    func frame(timeout: Duration = .seconds(5), heartbeats: Bool = false) async throws -> Attach.Frame {
        while true {
            let f = try opener!.open(try await binary(timeout: timeout))
            if case .heartbeat = f, !heartbeats { continue }
            return f
        }
    }

    /// Assigns one expert and streams its payload in chunks of `chunk` bytes.
    func assign(_ spec: Attach.ExpertSpec, payload: Data, chunk: Int = 100_000) async throws {
        try await sendFrame(.assign(.init(experts: [spec])))
        try await stream(spec.expertId, payload: payload, chunk: chunk)
    }

    func stream(_ id: String, payload: Data, chunk: Int = 100_000) async throws {
        var off = 0
        repeat {
            let end = min(payload.count, off + chunk)
            try await sendFrame(.weightChunk(.init(expertId: id, offset: UInt64(off), data: payload.subdata(in: off..<end), last: end == payload.count)))
            off = end
        } while off < payload.count
    }
}
