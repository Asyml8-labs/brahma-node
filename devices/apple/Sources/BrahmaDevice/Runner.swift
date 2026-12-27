// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// What the app and the CLI show.
public struct DeviceStatus: Sendable, Equatable {
    public enum State: Sendable, Equatable {
        case idle
        /// Not allowed to serve right now (not charging, not on screen, too hot, no memory).
        case paused(String)
        case connecting
        case serving
        /// Lost the parent; reconnecting after a delay.
        case waiting(retryIn: Double, why: String)
        /// The parent refused this device (unknown, revoked, or it could not prove the key).
        case rejected(String)
        case stopped
    }

    public var state: State = .idle
    public var parent: String = ""
    public var parentNodeId: UInt32?
    public var experts = 0
    public var heldBytes: UInt64 = 0
    public var budgetBytes: UInt64 = 0
    public var loading = 0
    public var inflight = 0
    public var maxInflight = 0
    public var threads = 0
    public var calls: UInt64 = 0
    public var rows: UInt64 = 0
    public var notHosted: UInt64 = 0
    public var overloaded: UInt64 = 0
    public var meanMs: Double = 0
    public var charging = false
    public var thermal: Thermal = .nominal
    public var active = false
    public var sessions = 0
    public var lastEnd: String?
    public init() {}
}

/// Reconnect delays: exponential from `base` to `cap`, with full jitter, reset after a session
/// that served for `stableAfter`.
public struct Backoff: Sendable {
    public var base: Double = 0.5
    public var cap: Double = 30
    public var stableAfter: Duration = .seconds(30)
    public init(base: Double = 0.5, cap: Double = 30, stableAfter: Duration = .seconds(30)) {
        self.base = base; self.cap = cap; self.stableAfter = stableAfter
    }

    public func delay(attempt: Int, random: Double) -> Double {
        let top = min(cap, base * pow(2, Double(min(attempt, 20))))
        return max(base / 2, top * min(max(random, 0), 1))
    }
}

/// Keeps a device attached to its parent while the policy allows: connects, runs a session,
/// feeds it policy changes, reconnects with backoff, and publishes status. One per paired link.
public actor DeviceRunner {
    public let link: AttachLink
    let config: SessionConfig
    let policy: ServingPolicy
    let conditions: any DeviceConditions
    let connector: any AttachConnector
    let engine: ComputeEngine
    let backoff: Backoff
    let pollInterval: Duration

    private var status = DeviceStatus()
    private var loop: Task<Void, Never>?
    private var session: DeviceSession?
    private let updates: AsyncStream<DeviceStatus>.Continuation
    /// Status after every change and at least every poll interval while running.
    public nonisolated let statusUpdates: AsyncStream<DeviceStatus>

    public init(link: AttachLink, config: SessionConfig, policy: ServingPolicy, conditions: any DeviceConditions,
                connector: any AttachConnector = WebSocketConnector(), backoff: Backoff = Backoff(),
                pollInterval: Duration = .milliseconds(500), workers: Int = 2) {
        self.link = link; self.config = config; self.policy = policy; self.conditions = conditions
        self.connector = connector; self.backoff = backoff; self.pollInterval = pollInterval
        self.engine = ComputeEngine(workers: workers, threads: policy.threads)
        (statusUpdates, updates) = AsyncStream.makeStream(of: DeviceStatus.self, bufferingPolicy: .bufferingNewest(1))
        status.parent = link.parentAddress
    }

    public func currentStatus() -> DeviceStatus { status }

    public func start() {
        guard loop == nil else { return }
        loop = Task { await self.main() }
    }

    /// Goodbye to the parent and stop (the app leaving the foreground, the CLI on Ctrl-C).
    public func stop(reason: String = "stopped") async {
        let l = loop
        loop = nil
        l?.cancel()
        await session?.stop(reason: reason)
        await l?.value
        set { $0.state = .stopped }
        updates.finish()
    }

    private func set(_ f: (inout DeviceStatus) -> Void) {
        var s = status
        f(&s)
        if s != status { status = s; updates.yield(s) }
    }

    private func observe(_ d: ServingDecision, _ c: ConditionSnapshot) {
        set {
            $0.charging = c.charging; $0.thermal = c.thermal; $0.active = c.active
            $0.budgetBytes = d.budgetBytes; $0.maxInflight = d.maxInflight; $0.threads = d.threads
        }
    }

    private func main() async {
        var attempt = 0
        var rng = SystemRandomNumberGenerator()
        while !Task.isCancelled {
            let c = conditions.snapshot()
            let d = policy.decide(c, heldBytes: 0)
            observe(d, c)
            guard d.serve else {
                set { $0.state = .paused(d.reason ?? "paused") }
                try? await Task.sleep(for: pollInterval)
                continue
            }
            set { $0.state = .connecting }
            let started = ContinuousClock.now
            let end: SessionEnd
            do {
                let t = try await connector.connect(link.webSocketURL)
                end = await serve(over: t, decision: d)
            } catch {
                end = .transport(error.localizedDescription)
            }
            session = nil
            if Task.isCancelled { break }
            set {
                $0.lastEnd = end.description; $0.experts = 0; $0.heldBytes = 0; $0.loading = 0; $0.inflight = 0
            }
            switch end {
            case .rejected(let why):
                set { $0.state = .rejected(why) }
                return                                       // needs a new pairing link
            case .goodbye:
                attempt = 0                                  // our own choice; the policy loop resumes
                continue
            default:
                if ContinuousClock.now - started >= backoff.stableAfter { attempt = 0 }
                let wait = backoff.delay(attempt: attempt, random: Double.random(in: 0...1, using: &rng))
                attempt += 1
                set { $0.state = .waiting(retryIn: wait, why: end.description) }
                config.log("reconnecting in \(String(format: "%.1f", wait)) s (\(end))")
                try? await Task.sleep(for: .seconds(wait))
            }
        }
    }

    /// Runs one session and feeds it the policy until it ends.
    private func serve(over t: any AttachTransport, decision: ServingDecision) async -> SessionEnd {
        let s = DeviceSession(link: link, config: config, transport: t, engine: engine, decision: decision)
        session = s
        set { $0.sessions += 1 }
        return await withTaskGroup(of: SessionEnd?.self) { g in
            g.addTask { await s.run() }
            g.addTask { [conditions, policy, pollInterval] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: pollInterval)
                    if Task.isCancelled { break }
                    let snap = await s.snapshot()
                    let c = conditions.snapshot()
                    let d = policy.decide(c, heldBytes: snap.heldBytes)
                    await s.apply(d)
                    await self.publish(snap, d, c)
                }
                return nil
            }
            var end: SessionEnd = .transport("ended")
            for await r in g {
                if let r { end = r; g.cancelAll() }
            }
            return end
        }
    }

    private func publish(_ snap: SessionSnapshot, _ d: ServingDecision, _ c: ConditionSnapshot) {
        observe(d, c)
        set {
            if snap.handshaken { $0.state = .serving }
            $0.parentNodeId = snap.parentNodeId
            $0.experts = snap.experts; $0.heldBytes = snap.heldBytes; $0.loading = snap.loading; $0.inflight = snap.inflight
            $0.calls = snap.stats.calls; $0.rows = snap.stats.rows; $0.notHosted = snap.stats.notHosted
            $0.overloaded = snap.stats.overloaded; $0.meanMs = snap.stats.meanMs
        }
    }
}
