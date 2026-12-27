// SPDX-License-Identifier: AGPL-3.0-only
// brahma-device: attach this Mac to a Brahma parent as a light expert host, the same code path
// the iPhone and iPad app runs. Logs state and counts, never rows or keys.
//
//   swift run -c release brahma-device '<brahma-attach://… link>' --budget-mb 512
//   echo '<link>' | swift run -c release brahma-device - --budget-mb 512     (keeps it out of `ps`)
//   swift run -c release brahma-device bench
import BrahmaDevice
import Foundation

let version = "0.1.0"

func usage() -> Never {
    print("""
    usage: brahma-device <link|-> [--budget-mb N] [--threads N] [--max-inflight N] [--workers N]
                         [--require-charging] [--stats-every SECONDS]
           brahma-device bench [--hidden H] [--ffn F]

      <link>   the brahma-attach:// link from `brahma device pair` (a secret: it holds the device key).
               "-" reads it from stdin; BRAHMA_ATTACH_LINK is used when no link is given.
    """)
    exit(2)
}

func stamp() -> String {
    let f = DateFormatter()
    f.dateFormat = "HH:mm:ss"
    return f.string(from: Date())
}

func log(_ s: String) {
    print("\(stamp()) \(s)")
    fflush(stdout)
}

var args = Array(CommandLine.arguments.dropFirst())
@MainActor func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name) else { return nil }
    guard i + 1 < args.count else { usage() }
    let v = args[i + 1]
    args.removeSubrange(i...(i + 1))
    return v
}
@MainActor func flag(_ name: String) -> Bool {
    guard let i = args.firstIndex(of: name) else { return false }
    args.remove(at: i)
    return true
}
@MainActor func intOption(_ name: String, _ def: Int) -> Int {
    guard let v = option(name) else { return def }
    guard let n = Int(v), n > 0 else { usage() }
    return n
}

if args.first == "bench" {
    args.removeFirst()
    let h = intOption("--hidden", 1024), f = intOption("--ffn", 512)
    let hot = [KernelBench.randomExpert(hidden: h, ffn: f)]
    let cold = (0..<max(1, (192 << 20) / (6 * h * f))).map { KernelBench.randomExpert(hidden: h, ffn: f, seed: UInt64($0)) }
    print("expert H=\(h) F=\(f) (\((6 * h * f) >> 10) KiB FP16); hot = one expert in cache, cold = cycling \(cold.count) experts (\((cold.count * 6 * h * f) >> 20) MiB)")
    for (label, set) in [("hot", hot), ("cold", cold)] {
        for threads in [1, 2, 4, 8] {
            for rows in [1, 4, 16, 64] {
                let s = KernelBench.run(set, rows: rows, threads: threads, iterations: 256)
                print(label, String(format: "threads=%d rows=%3d  %.3f ms/call  %.4f ms/row", threads, rows, s.msPerCall, s.msPerRow))
            }
        }
    }
    exit(0)
}

let budgetMB = intOption("--budget-mb", 512)
let threads = intOption("--threads", min(4, DeviceInfo.performanceCores()))
let maxInflight = intOption("--max-inflight", 4)
let workers = intOption("--workers", 2)
let statsEvery = intOption("--stats-every", 10)
let requireCharging = flag("--require-charging")
guard args.count <= 1, !(args.first?.hasPrefix("--") ?? false) else { usage() }

var linkText = args.first ?? ProcessInfo.processInfo.environment["BRAHMA_ATTACH_LINK"] ?? ""
if linkText == "-" { linkText = readLine(strippingNewline: true) ?? "" }
guard !linkText.isEmpty else { usage() }
let link: AttachLink
do { link = try AttachLink.parse(linkText) } catch {
    log("error: \(error)")
    exit(2)
}
linkText = ""

var config = SessionConfig(platform: "macos", appVersion: version, deviceModel: DeviceInfo.model())
config.log = { log($0) }
let policy = ServingPolicy(requireActive: false, requireCharging: requireCharging, fixedBudget: UInt64(budgetMB) << 20,
                           maxInflight: maxInflight, threads: threads)
let runner = DeviceRunner(link: link, config: config, policy: policy, conditions: MacConditions(), workers: workers)
log("brahma-device \(version): parent \(link.parentAddress) (node \(link.nodeId)), device \(link.deviceId), budget \(budgetMB) MiB, \(threads) threads, \(workers) workers, max \(maxInflight) in flight")

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)
let (stopSignal, stopper) = AsyncStream.makeStream(of: Int32.self)
let signalSources = [SIGINT, SIGTERM].map { sig in
    let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    src.setEventHandler { stopper.yield(sig) }
    src.resume()
    return src
}

func describe(_ s: DeviceStatus.State) -> String {
    switch s {
    case .idle: "idle"
    case .paused(let r): "paused: \(r)"
    case .connecting: "connecting"
    case .serving: "serving"
    case .waiting(let t, let why): String(format: "retrying in %.1f s (%@)", t, why)
    case .rejected(let r): "rejected: \(r) (pair the device again)"
    case .stopped: "stopped"
    }
}

await runner.start()
let watcher = Task {
    var lastState: DeviceStatus.State?
    var lastStats = ContinuousClock.now
    for await s in runner.statusUpdates {
        if s.state != lastState {
            log("state: \(describe(s.state))")
            lastState = s.state
            if case .rejected = s.state { kill(getpid(), SIGTERM) }
        }
        if ContinuousClock.now - lastStats >= .seconds(statsEvery), s.state == .serving {
            lastStats = .now
            log(String(format: "experts %d (%.1f MiB of %.0f), loading %d, calls %llu, rows %llu, mean %.3f ms, overloaded %llu, not hosted %llu, %@%@",
                       s.experts, Double(s.heldBytes) / 1048576, Double(s.budgetBytes) / 1048576, s.loading, s.calls, s.rows,
                       s.meanMs, s.overloaded, s.notHosted, s.charging ? "on power" : "on battery",
                       s.thermal == .nominal ? "" : ", thermal \(s.thermal)"))
        }
    }
}
for await _ in stopSignal {
    log("stopping")
    await runner.stop(reason: "stopped")
    break
}
watcher.cancel()
_ = signalSources
exit(0)
