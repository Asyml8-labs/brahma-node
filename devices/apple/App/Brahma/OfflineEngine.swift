// SPDX-License-Identifier: AGPL-3.0-only
#if canImport(BrahmaMobile)
import BrahmaChat
import BrahmaMobile
import Foundation

/// The model on this device, run by Brahma's own engine (native/mobile, built into
/// BrahmaMobile.xcframework by engine/build_xcframework.sh): what answers when the desktop is out
/// of reach. Text only; the app speaks the reply with the device's own voice.
final class OfflineEngine: ChatEngine, @unchecked Sendable {
    let source = "device"
    let model: String
    /// The engine's handle. Replies run one at a time (ChatModel never starts a second); cancel
    /// may come from any thread, which the engine allows.
    private let chat: OpaquePointer

    private init(chat: OpaquePointer, model: String) {
        self.chat = chat
        self.model = model
    }

    deinit { brahma_close(chat) }

    /// Opens the model folder `dir` (arch.json, dense.safetensors, experts/, tokenizer/), with up
    /// to `expertBudgetMB` of experts kept in RAM; the rest are read from storage as needed.
    static func open(dir: URL, expertBudgetMB: Int, threads: Int) throws -> OfflineEngine {
        let opts = json(["dtype": "q8_0", "kv": "f16", "expert_budget_mb": expertBudgetMB, "threads": threads])
        var err: UnsafeMutablePointer<CChar>?
        guard let h = brahma_open(dir.path, opts, &err) else {
            let why = err.map { String(cString: $0) } ?? "the on-device model did not open"
            if let err { brahma_free(err) }
            throw ChatError(why)
        }
        return OfflineEngine(chat: h, model: dir.lastPathComponent)
    }

    /// Hands the engine's text pieces to the reply's sink (through the C callback's user pointer).
    private final class Sink {
        let send: @Sendable (ChatEvent) -> Bool
        init(_ send: @escaping @Sendable (ChatEvent) -> Bool) { self.send = send }
    }

    func reply(turns: [Turn], attachments: [Attachment], speak: Bool,
               sink: @escaping @Sendable (ChatEvent) -> Bool) async throws -> ReplySummary {
        let messages = String(decoding: try JSONEncoder().encode(turns), as: UTF8.self)
        // the chat template's date is the device's local time, which the engine reads itself
        let gen = Self.json(["temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.05, "max_tokens": 1024,
                             "seed": Int.random(in: 0..<(1 << 31))])
        let chat = self.chat
        let out: String = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { k in
                // the engine blocks for the whole reply: its own thread, off Swift's cooperative pool
                let t = Thread {
                    let box = Unmanaged.passRetained(Sink(sink))
                    defer { box.release() }
                    let cb: brahma_text_cb = { user, text in
                        guard let user, let text else { return 1 }
                        let s = Unmanaged<Sink>.fromOpaque(user).takeUnretainedValue()
                        return s.send(.text(String(cString: text))) ? 1 : 0
                    }
                    guard let r = brahma_reply(chat, messages, gen, cb, box.toOpaque()) else {
                        k.resume(throwing: ChatError("the on-device model failed"))
                        return
                    }
                    k.resume(returning: String(cString: r))
                    brahma_free(r)
                }
                t.stackSize = 8 << 20
                t.qualityOfService = .userInitiated
                t.start()
            }
        } onCancel: {
            brahma_cancel(chat)
        }
        let done = (try? JSONSerialization.jsonObject(with: Data(out.utf8))) as? [String: Any] ?? [:]
        if let e = done["error"] as? String { throw ChatError(e) }
        return ReplySummary(reason: done["reason"] as? String ?? "stop", model: model,
                            newTokens: (done["new_tokens"] as? NSNumber)?.intValue,
                            tokensPerSecond: (done["tok_s"] as? NSNumber)?.doubleValue)
    }

    private static func json(_ v: [String: Any]) -> String {
        String(decoding: try! JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]), as: UTF8.self)
    }
}
#endif
