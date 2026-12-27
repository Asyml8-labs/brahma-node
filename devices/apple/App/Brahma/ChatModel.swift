// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaChat
import Foundation
import Observation
import Security
#if os(iOS)
import UIKit
#endif

/// The chat screen's state: the conversation, which engine answers (the paired computer on the
/// same Wi-Fi, else this device's own model), pairing with the computer, and the model setting.
@MainActor @Observable final class ChatModel {
    struct Message: Identifiable, Equatable {
        let id = UUID()
        var role: String
        var text: String
        /// "desktop" or "device" for a reply: who answered
        var source = ""
        var photo: Data?
        var failed = false
    }

    private(set) var messages: [Message] = []
    private(set) var busy = false
    /// One line under the conversation: who answers, or why nobody can.
    private(set) var status = ""
    private(set) var desktop: Desktop?
    /// A pairing link opened from outside the app, waiting for the owner to confirm it.
    var pendingPair: URL?
    var pairError: String?

    var speak: Bool { didSet { defaults.set(speak, forKey: "chat-speak") } }
    private(set) var savedModel: String?
    /// Bytes done and in all while a model downloads.
    private(set) var download: (key: String, done: Int64, total: Int64)?

    /// Spoken replies: the computer's voice (WAV) or this device's when it answered itself.
    let voice = Voice()

    @ObservationIgnored private let defaults = UserDefaults.standard
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var downloadTask: Task<Void, Never>?
    @ObservationIgnored private var offline: OfflineEngine?

    /// How the computer lists this device (the User-Agent of its requests).
    static var deviceName: String {
        #if os(iOS)
        "Brahma for " + (UIDevice.current.userInterfaceIdiom == .pad ? "iPad" : "iPhone")
        #else
        "Brahma for Mac"
        #endif
    }

    init() {
        speak = defaults.object(forKey: "chat-speak") as? Bool ?? false
        savedModel = defaults.string(forKey: "chat-model")
        desktop = DesktopStore.load()
    }

    // MARK: the model setting

    static var modelsDir: URL {
        URL.applicationSupportDirectory.appendingPathComponent("models", isDirectory: true)
    }

    func modelDir(_ key: String) -> URL { Self.modelsDir.appendingPathComponent(key, isDirectory: true) }

    /// A model folder is in place once its download finished and checked out.
    func installed(_ key: String) -> Bool {
        FileManager.default.fileExists(atPath: modelDir(key).appendingPathComponent(".complete").path)
    }

    /// This device as it is now: its RAM and the storage free for models.
    func profile() -> ModelSetting.Profile {
        let free = (try? URL.applicationSupportDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
        return .init(ramBytes: Int64(ProcessInfo.processInfo.physicalMemory), freeDiskBytes: free)
    }

    /// The model this device runs: the saved one while it can, else the default.
    var currentModel: String {
        let saved = PhoneCatalog.entries.first { $0.model.key == savedModel }?.model
        return ModelSetting.current(saved: saved, profile(), installed: saved.map { installed($0.key) } ?? false)
    }

    func use(_ key: String) {
        savedModel = key
        defaults.set(key, forKey: "chat-model")
        offline = nil
    }

    /// Downloads a catalog model (only over Wi-Fi: the session forbids cellular).
    func startDownload(_ key: String) {
        guard download == nil else { return }
        download = (key, 0, 0)
        let dir = modelDir(key)
        downloadTask = Task { [weak self] in
            let dl = ModelDownload(base: PhoneCatalog.url(key), dir: dir) {
                let c = URLSessionConfiguration.default
                c.allowsCellularAccess = false
                c.allowsExpensiveNetworkAccess = false
                return c
            }
            do {
                let files = try await dl.manifest()
                let ok = try await dl.run(files) { done, total in
                    Task { @MainActor in self?.download = (key, done, total) }
                    return !Task.isCancelled
                }
                if ok {
                    FileManager.default.createFile(atPath: dir.appendingPathComponent(".complete").path, contents: nil)
                    var excluded = URLResourceValues()
                    excluded.isExcludedFromBackup = true             // gigabytes, downloadable again
                    var d = dir
                    try? d.setResourceValues(excluded)
                }
                self?.download = nil
            } catch {
                self?.download = nil
                self?.status = "Download stopped: \(error). It picks up where it left off next time."
            }
        }
    }

    func stopDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        download = nil
    }

    // MARK: pairing with the computer

    /// A scanned or pasted link from the computer's Settings > Use on your phone.
    func pair(text: String) {
        guard let link = Pairing.anyLink(text) else {
            pairError = "That is not a Brahma phone link. On the computer, open Settings > Use on your phone."
            return
        }
        redeem(link)
    }

    /// A link opened from another app (mybrahma://phone?link=...): any app or web page can open
    /// one, so it waits for the owner to confirm it on screen.
    func open(url: URL) {
        if let link = Pairing.anyLink(url.absoluteString) { pendingPair = link }
    }

    func confirmPair() {
        if let l = pendingPair { redeem(l) }
        pendingPair = nil
    }

    private func redeem(_ link: URL) {
        pairError = nil
        Task {
            do {
                let d = try await Pairing.redeem(link, device: Self.deviceName)
                try DesktopStore.save(d)
                desktop = d
                status = "Paired with the computer at \(link.host ?? "")."
            } catch {
                pairError = "\(error)"
            }
        }
    }

    func forgetDesktop() {
        DesktopStore.delete()
        desktop = nil
    }

    // MARK: chatting

    func send(_ text: String, photo: Attachment?) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !busy, !text.isEmpty || photo != nil else { return }
        let history = messages.filter { !$0.failed && !$0.text.isEmpty }.map { Turn(role: $0.role, content: $0.text) }
            + [Turn(role: "user", content: text)]
        messages.append(Message(role: "user", text: text, photo: photo?.data))
        busy = true
        voice.stop()
        task = Task { await run(history, photo: photo) }
    }

    func stop() {
        task?.cancel()
    }

    func clear() {
        stop()
        messages = []
    }

    private func engine() async -> (any ChatEngine)? {
        let d = desktop.map { DesktopClient(desktop: $0, device: Self.deviceName) }
        let router = ChatRouter(desktop: { d }, device: { nil })
        if let e = await router.pick() { return e }
        return openOffline()
    }

    private func openOffline() -> OfflineEngine? {
        let key = currentModel
        if let o = offline, o.model == key { return o }
        offline = nil
        guard installed(key) else { return nil }
        let ram = ProcessInfo.processInfo.physicalMemory
        let budget = Int(min(1024, ram / 8 >> 20))           // MB of experts kept in RAM
        let threads = max(2, ProcessInfo.processInfo.activeProcessorCount - 2)
        do {
            offline = try OfflineEngine.open(dir: modelDir(key), expertBudgetMB: budget, threads: threads)
        } catch {
            status = "This device's model did not open: \(error)"
        }
        return offline
    }

    private func run(_ history: [Turn], photo: Attachment?) async {
        defer { busy = false }
        guard let e = await engine() else {
            status = desktop == nil
                ? "Pair with your computer in Settings, or download this device's model to chat away from it."
                : "The computer is out of reach and this device's model isn't downloaded yet (Settings > Model)."
            messages[messages.count - 1].failed = true
            return
        }
        if photo != nil && e.source == "device" {
            status = "Photos need the computer: this device's model reads text only."
            messages[messages.count - 1].failed = true
            return
        }
        status = e.source == "desktop" ? "Answering on your computer" : "Answering on this device (\(currentModel))"
        messages.append(Message(role: "assistant", text: "", source: e.source))
        let index = messages.count - 1
        let stream = AsyncStream<ChatEvent>.makeStream()
        let speakDesktop = speak && e.source == "desktop"
        let consumer = Task { @MainActor in
            for await ev in stream.stream {
                switch ev {
                case .text(let t): messages[index].text += t
                case .revise(let t): messages[index].text = t
                case .speech(_, let wav): voice.play(wav)
                }
            }
        }
        do {
            let done = try await e.reply(turns: history, attachments: photo.map { [$0] } ?? [], speak: speakDesktop) { ev in
                stream.continuation.yield(ev)
                return true
            }
            stream.continuation.finish()
            await consumer.value
            if let tps = done.tokensPerSecond, tps > 0 {
                status = (e.source == "desktop" ? "Computer" : "This device") + String(format: ", %.1f tokens/s", tps)
            }
            if speak && e.source == "device" { voice.say(messages[index].text) }
        } catch {
            stream.continuation.finish()
            await consumer.value
            messages[index].failed = true
            if messages[index].text.isEmpty { messages[index].text = "\(error)" }
            status = "\(error)"
        }
    }
}

/// The computer's pairing cookie lets this device into its chat, so it lives only in the
/// Keychain, on this device (never synced or restored elsewhere).
enum DesktopStore {
    private static let base: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                              kSecAttrService as String: "ai.brahma.device",
                                              kSecAttrAccount as String: "desktop-chat"]

    static func load() -> Desktop? {
        var q = base
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return try? JSONDecoder().decode(Desktop.self, from: data)
    }

    static func save(_ d: Desktop) throws {
        SecItemDelete(base as CFDictionary)
        var add = base
        add[kSecValueData as String] = try JSONEncoder().encode(d)
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        add[kSecAttrSynchronizable as String] = false
        let status = SecItemAdd(add as CFDictionary, nil)
        guard status == errSecSuccess else { throw ChatError("Could not save the pairing in the Keychain (\(status)).") }
    }

    static func delete() { SecItemDelete(base as CFDictionary) }
}
