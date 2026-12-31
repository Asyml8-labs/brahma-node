// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import Testing
@testable import BrahmaChat

/// A fake network: each request gets the next canned response for its path.
final class Stub: URLProtocol, @unchecked Sendable {
    struct Response: Sendable {
        var status: Int
        var headers: [String: String] = [:]
        var body: [Data] = []
    }

    nonisolated(unsafe) private static var queue: [String: [Response]] = [:]
    nonisolated(unsafe) private static var seen: [URLRequest] = []
    private static let lock = NSLock()

    static func reset() { lock.withLock { queue = [:]; seen = [] } }
    static func enqueue(_ path: String, _ r: Response) { lock.withLock { queue[path, default: []].append(r) } }
    static var requests: [URLRequest] { lock.withLock { seen } }

    static func configuration() -> URLSessionConfiguration {
        let c = URLSessionConfiguration.ephemeral
        c.protocolClasses = [Stub.self]
        return c
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        var req = request
        if req.httpBody == nil, let s = req.httpBodyStream {     // URLSession hands the body over as a stream
            s.open()
            var d = Data()
            var buf = [UInt8](repeating: 0, count: 1 << 14)
            while s.hasBytesAvailable { let n = s.read(&buf, maxLength: buf.count); if n <= 0 { break }; d.append(buf, count: n) }
            s.close()
            req.httpBody = d
        }
        let r: Response? = Self.lock.withLock {
            Self.seen.append(req)
            return Self.queue[path]?.isEmpty == false ? Self.queue[path]!.removeFirst() : nil
        }
        guard let r else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
            return
        }
        let resp = HTTPURLResponse(url: request.url!, statusCode: r.status, httpVersion: "HTTP/1.1", headerFields: r.headers)!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        for d in r.body { client?.urlProtocol(self, didLoad: d) }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite(.serialized) struct ChatTests {
    init() { Stub.reset() }

    @Test func findsThePairingLink() throws {
        #expect(Pairing.phoneLink(" http://1.2.3.4:47190/phone?code=ab%2Bc ")?.host == "1.2.3.4")
        let u = try #require(Pairing.phoneLink("http://h/phone?code=ab%2Bc"))
        #expect(Pairing.query(URLComponents(url: u, resolvingAgainstBaseURL: false)!)["code"] == "ab+c")
        #expect(Pairing.phoneLink("http://1.2.3.4:47190/chat?code=x") == nil)
        #expect(Pairing.phoneLink("http://1.2.3.4:47190/phone") == nil)
        #expect(Pairing.phoneLink("mybrahma://pair?token=x") == nil)
        let app = "mybrahma://phone?link=http%3A%2F%2F10.0.0.5%3A47190%2Fphone%3Fcode%3Dab%252Bc"
        let l = try #require(Pairing.anyLink(app))
        #expect(l.path == "/phone")
        #expect(Pairing.query(URLComponents(url: l, resolvingAgainstBaseURL: false)!)["code"] == "ab+c")
        #expect(Pairing.anyLink("mybrahma://phone?link=http%3A%2F%2Fevil%2Fchat") == nil)
        #expect(Pairing.cookieValue("brahma_phone=tok; Path=/; HttpOnly", name: "brahma_phone") == "tok")
        #expect(Pairing.cookieValue("a=1; Path=/, brahma_phone=tok; Path=/", name: "brahma_phone") == "tok")
        #expect(Pairing.cookieValue("other=tok; Path=/", name: "brahma_phone") == nil)
    }

    @Test func redeemsTheCodeForTheCookie() async throws {
        Stub.enqueue("/phone", .init(status: 303, headers: [
            "Location": "/chat",
            "Set-Cookie": "brahma_phone=secret; Path=/; Max-Age=10; HttpOnly; SameSite=Strict",
        ]))
        let link = try #require(Pairing.phoneLink("http://10.0.0.5:47190/phone?code=abc"))
        let d = try await Pairing.redeem(link, device: "Brahma for iPad", configuration: Stub.configuration)
        #expect(d == Desktop(base: "http://10.0.0.5:47190", cookie: "secret"))
        let seen = Stub.requests
        #expect(seen.count == 1)                                   // the redirect is not followed
        #expect(seen[0].httpMethod == "POST")
        #expect(seen[0].value(forHTTPHeaderField: "User-Agent") == "Brahma for iPad")

        Stub.enqueue("/phone", .init(status: 403))
        await #expect(throws: ChatError("This pairing code was used or has expired. Make a new one on the computer.")) {
            try await Pairing.redeem(link, device: "x", configuration: Stub.configuration)
        }
    }

    private func desktop() -> DesktopClient {
        DesktopClient(desktop: Desktop(base: "http://10.0.0.5:47190", cookie: "secret"), device: "Brahma for iPhone",
                      configuration: Stub.configuration)
    }

    @Test func streamsAReplyFromTheDesktop() async throws {
        let wav = Data([82, 73, 70, 70])
        let sse = """
            : ping
            data: {"type":"prefill"}
            data: {"type":"token","text":"Hel"}
            data: {"type":"token","text":"lo 🙂"}
            data: {"type":"revise","text":"Hi"}
            data: {"type":"speech","seq":0,"text":"Hi","wav_b64":"\(wav.base64EncodedString())","sr":24000}
            data: {"type":"done","new_tokens":2,"stop":"eos","tok_s":11.5}

            """
        // split inside a line and inside the emoji, as a network would
        let bytes = Data(sse.utf8)
        let cut1 = bytes.count / 3, cut2 = bytes.firstIndex(of: 0xF0)! + 2
        Stub.enqueue("/api/chat", .init(status: 200, headers: ["Content-Type": "text/event-stream"],
                                        body: [bytes[..<cut1], bytes[cut1..<cut2], bytes[cut2...]].map { Data($0) }))
        let got = Box()
        let photo = Attachment(name: "p.jpg", mime: "image/jpeg", data: Data([1, 2, 3]))
        let done = try await desktop().reply(turns: [Turn(role: "user", content: "hi")], attachments: [photo], speak: true) {
            got.append($0); return true
        }
        #expect(done == ReplySummary(reason: "eos", newTokens: 2, tokensPerSecond: 11.5))
        #expect(got.events == [.text("Hel"), .text("lo 🙂"), .revise("Hi"), .speech(text: "Hi", wav: wav)])

        let req = try #require(Stub.requests.last)
        #expect(req.value(forHTTPHeaderField: "Cookie") == "brahma_phone=secret")
        #expect(req.value(forHTTPHeaderField: "User-Agent") == "Brahma for iPhone")
        let body = try #require(try JSONSerialization.jsonObject(with: req.httpBody ?? Data()) as? [String: Any])
        #expect(body["source"] as? String == "chat")
        #expect(body["speak"] as? Bool == true)
        #expect((body["messages"] as? [[String: String]]) == [["role": "user", "content": "hi"]])
        #expect((body["attachments"] as? [[String: String]]) == [["name": "p.jpg", "mime": "image/jpeg", "data_b64": "AQID"]])
    }

    @Test func theSinkCanStopAReply() async throws {
        Stub.enqueue("/api/chat", .init(status: 200, body: [Data("data: {\"type\":\"token\",\"text\":\"a\"}\ndata: {\"type\":\"token\",\"text\":\"b\"}\n".utf8)]))
        let got = Box()
        let done = try await desktop().reply(turns: [], attachments: [], speak: false) { got.append($0); return false }
        #expect(done.reason == "cancel")
        #expect(got.events == [.text("a")])
    }

    @Test func desktopErrorsReachTheApp() async throws {
        Stub.enqueue("/api/chat", .init(status: 401))
        await #expect(throws: ChatError("The computer no longer knows this device. Pair it again from its Settings.")) {
            try await desktop().reply(turns: [], attachments: [], speak: false) { _ in true }
        }
        Stub.enqueue("/api/chat", .init(status: 200, body: [Data("data: {\"type\":\"error\",\"error\":\"out of memory\"}\n".utf8)]))
        await #expect(throws: ChatError("out of memory")) {
            try await desktop().reply(turns: [], attachments: [], speak: false) { _ in true }
        }
        Stub.enqueue("/api/chat", .init(status: 200, body: [Data("data: {\"type\":\"token\",\"text\":\"a\"}\n".utf8)]))
        await #expect(throws: ChatError("The computer stopped answering mid-reply.")) {
            try await desktop().reply(turns: [], attachments: [], speak: false) { _ in true }
        }
    }

    @Test func usesTheDeviceWhenTheDesktopIsAway() async throws {
        struct Device: ChatEngine {
            let source = "device"
            func reply(turns: [Turn], attachments: [Attachment], speak: Bool,
                       sink: @escaping @Sendable (ChatEvent) -> Bool) async throws -> ReplySummary { ReplySummary(reason: "stop") }
        }
        let d = desktop()
        let router = ChatRouter(desktop: { d }, device: { Device() })
        Stub.enqueue("/api/info", .init(status: 200, body: [Data("{}".utf8)]))
        #expect(await router.pick()?.source == "desktop")
        Stub.enqueue("/api/info", .init(status: 401))
        #expect(await router.pick()?.source == "device")
        #expect(await router.pick()?.source == "device")          // nothing answers at all
        #expect(await ChatRouter(desktop: { nil }, device: { nil }).pick() == nil)
    }

    @Test func settingsOffersWhatThisDeviceRunsAlone() {
        let gb: Int64 = 1 << 30
        let granite = ModelSetting.Model(key: ModelSetting.defaultKey, denseBytes: 400 << 20, totalBytes: 2900 << 20)
        let big = ModelSetting.Model(key: "qwen3-30b-a3b", denseBytes: 2 * gb, totalBytes: 31 * gb)
        let huge = ModelSetting.Model(key: "kimi-k2", denseBytes: 20 * gb, totalBytes: 1000 * gb)
        let phone = ModelSetting.Profile(ramBytes: 8 * gb, freeDiskBytes: 100 * gb)
        #expect(ModelSetting.fit(granite, phone) == .ram)
        #expect(ModelSetting.fit(big, phone) == .disk)
        #expect(ModelSetting.fit(huge, phone) == .assist)
        #expect(ModelSetting.fit(big, ModelSetting.Profile(ramBytes: 8 * gb, freeDiskBytes: 10 * gb)) == .assist)
        #expect(ModelSetting.fit(big, ModelSetting.Profile(ramBytes: 8 * gb, freeDiskBytes: 10 * gb), installed: true) == .disk)
        #expect(ModelSetting.current(saved: nil, phone) == ModelSetting.defaultKey)
        #expect(ModelSetting.current(saved: big, phone) == "qwen3-30b-a3b")
        #expect(ModelSetting.current(saved: huge, phone) == ModelSetting.defaultKey)
    }

    @Test func downloadsAndChecksAModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("brahma-dl-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let a = Data("dense weights".utf8), b = Data("expert 0".utf8)
        let tmp = dir.appendingPathComponent("x")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try a.write(to: tmp)
        let shaA = try ModelDownload.sha256(tmp)
        try b.write(to: tmp)
        let shaB = try ModelDownload.sha256(tmp)
        try FileManager.default.removeItem(at: tmp)
        #expect(shaB.count == 64)

        let manifest = """
            {"files":[{"path":"dense.safetensors","size":\(a.count),"sha256":"\(shaA)"},
                      {"path":"experts/L0.E0.safetensors","size":\(b.count),"sha256":"\(shaB.uppercased())"}]}
            """
        let dl = ModelDownload(base: URL(string: "https://dl.example/models/m")!, dir: dir, configuration: Stub.configuration)
        Stub.enqueue("/models/m/manifest.json", .init(status: 200, body: [Data(manifest.utf8)]))
        let files = try await dl.manifest()
        #expect(files.map(\.path) == ["dense.safetensors", "experts/L0.E0.safetensors"])
        #expect(!dl.complete(files))

        // a dropped download left half of the expert: it resumes with a Range request
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("experts"), withIntermediateDirectories: true)
        try b.prefix(3).write(to: dir.appendingPathComponent("experts/L0.E0.safetensors.part"))
        Stub.enqueue("/models/m/dense.safetensors", .init(status: 200, body: [a.prefix(4), a.dropFirst(4)].map { Data($0) }))
        Stub.enqueue("/models/m/experts/L0.E0.safetensors", .init(status: 206, body: [Data(b.dropFirst(3))]))
        let last = Box64()
        #expect(try await dl.run(files) { done, total in last.set(done, total); return true })
        #expect(dl.complete(files))
        #expect(try Data(contentsOf: dir.appendingPathComponent("experts/L0.E0.safetensors")) == b)
        #expect(last.value == [Int64(a.count + b.count), Int64(a.count + b.count)])
        #expect(Stub.requests.last?.value(forHTTPHeaderField: "Range") == "bytes=3-")

        // a corrupt file is thrown away, never moved into place
        try FileManager.default.removeItem(at: dir.appendingPathComponent("dense.safetensors"))
        Stub.enqueue("/models/m/dense.safetensors", .init(status: 200, body: [Data("dense weightz".utf8)]))
        await #expect(throws: ChatError("dense.safetensors: checksum mismatch, downloading it again next time")) {
            try await dl.run(files) { _, _ in true }
        }
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("dense.safetensors").path))
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("dense.safetensors.part").path))

        for bad in [#"{"files":[{"path":"../x","size":1,"sha256":"a"}]}"#, #"{"files":[{"path":"/x","size":1,"sha256":"a"}]}"#,
                    #"{"files":[{"path":"a//b","size":1,"sha256":"a"}]}"#, #"{"nope":1}"#] {
            #expect(throws: ChatError.self) { try ModelDownload.parse(Data(bad.utf8)) }
        }
    }
}

final class Box: @unchecked Sendable {
    private let lock = NSLock()
    private var all: [ChatEvent] = []
    func append(_ e: ChatEvent) { lock.withLock { all.append(e) } }
    var events: [ChatEvent] { lock.withLock { all } }
}

final class Box64: @unchecked Sendable {
    private let lock = NSLock()
    private var v: [Int64] = []
    func set(_ a: Int64, _ b: Int64) { lock.withLock { v = [a, b] } }
    var value: [Int64] { lock.withLock { v } }
}
