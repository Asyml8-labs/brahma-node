// SPDX-License-Identifier: AGPL-3.0-only
// Chat for the Brahma phone and tablet app: the desktop node over Wi-Fi (brahma/phone.py, the
// computer's Settings > Use on your phone), and the default model on this device when the
// desktop is out of reach. Foundation only, so it builds and tests on Linux too.
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// One turn of a conversation, as the desktop's /api/chat and the on-device engine take it.
public struct Turn: Codable, Sendable, Equatable {
    public var role: String
    public var content: String
    public init(role: String, content: String) { self.role = role; self.content = content }
}

/// A photo or file sent with a message (the desktop reads it; the on-device engine is text only).
public struct Attachment: Sendable {
    public var name: String
    public var mime: String
    public var data: Data
    public init(name: String, mime: String, data: Data) { self.name = name; self.mime = mime; self.data = data }
}

/// What a reply streams out.
public enum ChatEvent: Sendable, Equatable {
    /// more reply text
    case text(String)
    /// the desktop rewrote the reply so far (its self-check): show this in place of it
    case revise(String)
    /// a spoken sentence from the desktop's voice (WAV bytes)
    case speech(text: String, wav: Data)
}

/// How a reply ended.
public struct ReplySummary: Sendable, Equatable {
    /// "stop", "length" or "cancel" (the desktop says "eos" and the like under `stop`)
    public var reason: String
    public var model: String?
    public var newTokens: Int?
    public var tokensPerSecond: Double?
    public init(reason: String, model: String? = nil, newTokens: Int? = nil, tokensPerSecond: Double? = nil) {
        self.reason = reason; self.model = model; self.newTokens = newTokens; self.tokensPerSecond = tokensPerSecond
    }
}

/// Where a reply comes from: the desktop node over Wi-Fi, or the model on this device.
public protocol ChatEngine: Sendable {
    /// "desktop" or "device"
    var source: String { get }
    /// The assistant's reply to `turns`, streamed to `sink` (return false to stop). Cancelling the
    /// calling task stops it too; either way it returns with reason "cancel".
    func reply(turns: [Turn], attachments: [Attachment], speak: Bool,
               sink: @escaping @Sendable (ChatEvent) -> Bool) async throws -> ReplySummary
}

public struct ChatError: Error, CustomStringConvertible, Equatable {
    public var description: String
    public init(_ d: String) { description = d }
}

/// A desktop node this device is paired with: its LAN address and the cookie the pairing gave.
public struct Desktop: Codable, Sendable, Equatable {
    public static let cookieName = "brahma_phone"
    public var base: String
    public var cookie: String
    public init(base: String, cookie: String) { self.base = base; self.cookie = cookie }
}

/// Pairing with a desktop from the link in its Settings > Use on your phone QR code
/// (http://LAN:47190/phone?code=...): the code is redeemed once for the node's cookie.
public enum Pairing {
    /// The pairing link in a scanned or pasted text, or nil.
    public static func phoneLink(_ text: String) -> URL? {
        guard let c = URLComponents(string: text.trimmingCharacters(in: .whitespacesAndNewlines)),
              c.scheme == "http" || c.scheme == "https", let host = c.host, !host.isEmpty,
              c.path == "/phone", let code = query(c)["code"], !code.isEmpty else { return nil }
        return c.url
    }

    /// The pairing link in `text`: the computer's http link itself, or the app link its QR code
    /// can carry for the native apps, mybrahma://phone?link=<the http link, URL-encoded>.
    public static func anyLink(_ text: String) -> URL? {
        if let u = phoneLink(text) { return u }
        guard let c = URLComponents(string: text.trimmingCharacters(in: .whitespacesAndNewlines)),
              c.scheme == "mybrahma", c.host == "phone", let link = query(c)["link"] else { return nil }
        return phoneLink(link)
    }

    public static func query(_ c: URLComponents) -> [String: String] {
        var out: [String: String] = [:]
        for i in c.queryItems ?? [] { out[i.name] = i.value ?? "" }
        return out
    }

    /// The value of cookie `name` in a Set-Cookie header (several cookies may be folded into one
    /// header, comma-separated).
    public static func cookieValue(_ setCookie: String, name: String) -> String? {
        for part in setCookie.split(separator: ",") {
            let first = part.split(separator: ";", maxSplits: 1).first.map(String.init) ?? ""
            let kv = first.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            if kv.count == 2, kv[0] == name, !kv[1].isEmpty { return kv[1] }
        }
        return nil
    }

    /// Redeems `link` for the desktop's cookie. `device` names this phone in the desktop's list.
    public static func redeem(_ link: URL, device: String,
                              configuration: @Sendable () -> URLSessionConfiguration = { .ephemeral }) async throws -> Desktop {
        let cfg = quiet(configuration())
        let session = URLSession(configuration: cfg, delegate: NoRedirects(), delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        var req = URLRequest(url: link)
        req.httpMethod = "POST"
        req.setValue(device, forHTTPHeaderField: "User-Agent")
        let (_, resp) = try await data(session, req)
        let code = resp.statusCode
        let cookie = resp.value(forHTTPHeaderField: "Set-Cookie").flatMap { cookieValue($0, name: Desktop.cookieName) }
        guard code == 303, let cookie else {
            throw ChatError(code == 403
                ? "This pairing code was used or has expired. Make a new one on the computer."
                : "The computer answered \(code); pairing needs a new code from its Settings.")
        }
        var base = "\(link.scheme ?? "http")://\(link.host ?? "")"
        if let p = link.port { base += ":\(p)" }
        return Desktop(base: base, cookie: cookie)
    }

    /// No cookie jar and no cache: the app sends the cookie itself.
    static func quiet(_ c: URLSessionConfiguration) -> URLSessionConfiguration {
        c.httpCookieStorage = nil
        c.httpShouldSetCookies = false
        c.urlCache = nil
        c.requestCachePolicy = .reloadIgnoringLocalCacheData
        return c
    }

    private final class NoRedirects: NSObject, URLSessionTaskDelegate, Sendable {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }
}

/// A request's body and response, on Apple's and Linux's Foundation alike.
func data(_ session: URLSession, _ req: URLRequest) async throws -> (Data, HTTPURLResponse) {
    try await withCheckedThrowingContinuation { k in
        session.dataTask(with: req) { d, r, e in
            if let e { k.resume(throwing: e); return }
            guard let r = r as? HTTPURLResponse else { k.resume(throwing: ChatError("no HTTP response")); return }
            k.resume(returning: (d ?? Data(), r))
        }.resume()
    }
}

/// The desktop node's chat over the LAN, as the paired device.
public struct DesktopClient: ChatEngine {
    public let source = "desktop"
    public let desktop: Desktop
    public let device: String
    private let configuration: @Sendable () -> URLSessionConfiguration

    /// How long the desktop has to answer before the device uses its own model.
    public static let probeSeconds: TimeInterval = 1.5

    /// `configuration` makes each request's session configuration (tests stub the network there).
    public init(desktop: Desktop, device: String,
                configuration: @escaping @Sendable () -> URLSessionConfiguration = { .ephemeral }) {
        self.desktop = desktop
        self.device = device
        self.configuration = configuration
    }

    private func request(_ path: String) -> URLRequest {
        var r = URLRequest(url: URL(string: desktop.base + path)!)
        r.setValue("\(Desktop.cookieName)=\(desktop.cookie)", forHTTPHeaderField: "Cookie")
        r.setValue(device, forHTTPHeaderField: "User-Agent")
        return r
    }

    private func session(timeout: TimeInterval?, delegate: URLSessionDelegate? = nil) -> URLSession {
        let c = Pairing.quiet(configuration())
        if let timeout {
            c.timeoutIntervalForRequest = timeout
            c.timeoutIntervalForResource = timeout
        } else {
            c.timeoutIntervalForRequest = 600         // a long reply's pauses (prefill, tools)
            c.timeoutIntervalForResource = 24 * 3600
        }
        return URLSession(configuration: c, delegate: delegate, delegateQueue: nil)
    }

    /// The desktop answers as this device's node within `probeSeconds` (/api/info with the cookie).
    public func reachable() async -> Bool {
        let s = session(timeout: Self.probeSeconds)
        defer { s.finishTasksAndInvalidate() }
        return (try? await data(s, request("/api/info")))?.1.statusCode == 200
    }

    public static func body(turns: [Turn], attachments: [Attachment], speak: Bool) -> Data {
        var b: [String: Any] = [
            "messages": turns.map { ["role": $0.role, "content": $0.content] },
            "source": "chat",
            "speak": speak,
        ]
        if !attachments.isEmpty {
            b["attachments"] = attachments.map { ["name": $0.name, "mime": $0.mime, "data_b64": $0.data.base64EncodedString()] }
        }
        return try! JSONSerialization.data(withJSONObject: b, options: [.sortedKeys])
    }

    public func reply(turns: [Turn], attachments: [Attachment], speak: Bool,
                      sink: @escaping @Sendable (ChatEvent) -> Bool) async throws -> ReplySummary {
        var req = request("/api/chat")
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Self.body(turns: turns, attachments: attachments, speak: speak)
        let response = ResponseStream()
        let s = session(timeout: nil, delegate: response)
        defer { s.invalidateAndCancel() }
        let task = s.dataTask(with: req)
        return try await withTaskCancellationHandler {
            task.resume()
            var lines = Lines()
            for try await item in response.stream {
                switch item {
                case .status(let code):
                    if code == 401 { throw ChatError("The computer no longer knows this device. Pair it again from its Settings.") }
                    if code != 200 { throw ChatError("The computer answered \(code).") }
                case .bytes(let d):
                    for line in lines.push(d) {
                        if let done = try handle(line, sink: sink) {
                            task.cancel()
                            return done
                        }
                    }
                }
            }
            for line in lines.rest() {
                if let done = try handle(line, sink: sink) { return done }
            }
            if Task.isCancelled { return ReplySummary(reason: "cancel") }
            throw ChatError("The computer stopped answering mid-reply.")
        } onCancel: {
            task.cancel()
        }
    }
}

extension DesktopClient {
    /// One line of the desktop's event stream: the summary when the reply ended there.
    func handle(_ line: String, sink: @Sendable (ChatEvent) -> Bool) throws -> ReplySummary? {
        guard let ev = Sse.event(line) else { return nil }
        switch ev["type"] as? String {
        case "token":
            if !sink(.text(ev["text"] as? String ?? "")) { return ReplySummary(reason: "cancel") }
        case "revise":
            _ = sink(.revise(ev["text"] as? String ?? ""))
        case "speech":
            if let b = ev["wav_b64"] as? String, let wav = Data(base64Encoded: b) {
                _ = sink(.speech(text: ev["text"] as? String ?? "", wav: wav))
            }
        case "error":
            throw ChatError(ev["error"] as? String ?? "the computer's model failed")
        case "done":
            return ReplySummary(reason: ev["stop"] as? String ?? "stop", model: ev["model"] as? String,
                                newTokens: (ev["new_tokens"] as? NSNumber)?.intValue,
                                tokensPerSecond: (ev["tok_s"] as? NSNumber)?.doubleValue)
        default:
            break
        }
        return nil
    }
}

/// A streamed response: its status, then its body as it arrives.
final class ResponseStream: NSObject, URLSessionDataDelegate, Sendable {
    enum Item: Sendable { case status(Int), bytes(Data) }
    let stream: AsyncThrowingStream<Item, Error>
    private let out: AsyncThrowingStream<Item, Error>.Continuation

    override init() {
        (stream, out) = AsyncThrowingStream.makeStream(of: Item.self)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
        out.yield(.status((response as? HTTPURLResponse)?.statusCode ?? 0))
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        out.yield(.bytes(data))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let e = error as? URLError, e.code == .cancelled { out.finish() } else { out.finish(throwing: error) }
    }
}

/// Splits bytes into lines on \n, dropping a trailing \r.
struct Lines {
    private var buffer = Data()

    mutating func push(_ d: Data) -> [String] {
        buffer.append(d)
        var out: [String] = []
        while let nl = buffer.firstIndex(of: 0x0A) {
            var line = buffer[buffer.startIndex..<nl]
            if line.last == 0x0D { line = line.dropLast() }
            out.append(String(decoding: line, as: UTF8.self))
            buffer.removeSubrange(buffer.startIndex...nl)
        }
        return out
    }

    mutating func rest() -> [String] {
        defer { buffer.removeAll() }
        return buffer.isEmpty ? [] : [String(decoding: buffer, as: UTF8.self)]
    }
}

/// Server-sent events as the desktop writes them: one `data: {json}` line per event.
public enum Sse {
    public static func event(_ line: String) -> [String: Any]? {
        guard line.hasPrefix("data:") else { return nil }
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        guard !payload.isEmpty else { return nil }
        return (try? JSONSerialization.jsonObject(with: Data(payload.utf8))) as? [String: Any]
    }
}

/// Which engine answers: the paired desktop when it answers within `DesktopClient.probeSeconds`
/// (on the same Wi-Fi), else the default model on this device, else nothing (the app says why).
public struct ChatRouter: Sendable {
    public let desktop: @Sendable () -> DesktopClient?
    public let device: @Sendable () async -> (any ChatEngine)?
    public init(desktop: @escaping @Sendable () -> DesktopClient?, device: @escaping @Sendable () async -> (any ChatEngine)?) {
        self.desktop = desktop
        self.device = device
    }

    public func pick() async -> (any ChatEngine)? {
        if let d = desktop(), await d.reachable() { return d }
        return await device()
    }
}
