// SPDX-License-Identifier: AGPL-3.0-only
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto          // swift-crypto, the same API, where there is no CryptoKit (Linux)
#endif

/// Models a phone or tablet can download. Sizes are the published folders' (dense in RAM at Q8_0,
/// every file on disk).
public enum PhoneCatalog {
    public struct Entry: Sendable {
        public var model: ModelSetting.Model
        public var title: String
    }

    private static let mb: Int64 = 1 << 20

    public static let entries = [
        Entry(model: .init(key: ModelSetting.defaultKey, denseBytes: 400 * mb, totalBytes: 2900 * mb),
              title: "Granite 3.1 1B (default)"),
    ]

    /// Where a model's folder and manifest are published.
    public static func url(_ key: String) -> URL { URL(string: "https://dl.mybrahma.com/models/\(key)")! }
}

/// Downloads a converted model folder for the on-device engine from its manifest:
/// {"files": [{"path": "dense.safetensors", "size": 123, "sha256": "..."}, ...]}.
/// Each file lands as `<path>.part` (resumed with a Range request after a drop), is checked
/// against its SHA-256, then moved into place, so a folder is never half a model. Files already in
/// place with the right size are kept.
public struct ModelDownload: Sendable {
    public struct File: Sendable, Equatable {
        public var path: String
        public var size: Int64
        public var sha256: String
    }

    public let base: URL
    public let dir: URL
    private let configuration: @Sendable () -> URLSessionConfiguration

    public init(base: URL, dir: URL, configuration: @escaping @Sendable () -> URLSessionConfiguration = { .default }) {
        self.base = base
        self.dir = dir
        self.configuration = configuration
    }

    /// The manifest's files; paths stay inside the model folder.
    public static func parse(_ data: Data) throws -> [File] {
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let files = root["files"] as? [Any] else { throw ChatError("model manifest has no files") }
        return try files.map { x in
            guard let m = x as? [String: Any] else { throw ChatError("bad manifest entry") }
            guard let path = m["path"] as? String else { throw ChatError("manifest entry without a path") }
            if path.hasPrefix("/") || path.split(separator: "/", omittingEmptySubsequences: false).contains(where: { $0 == ".." || $0.isEmpty }) {
                throw ChatError("manifest path \(path) leaves the model folder")
            }
            guard let size = (m["size"] as? NSNumber)?.int64Value else { throw ChatError("\(path): no size") }
            guard let sha = m["sha256"] as? String else { throw ChatError("\(path): no sha256") }
            return File(path: path, size: size, sha256: sha)
        }
    }

    public func manifest() async throws -> [File] {
        let s = URLSession(configuration: configuration())
        defer { s.finishTasksAndInvalidate() }
        let (body, r) = try await data(s, URLRequest(url: base.appendingPathComponent("manifest.json")))
        guard r.statusCode == 200 else { throw ChatError("model manifest: HTTP \(r.statusCode)") }
        return try Self.parse(body)
    }

    static func size(_ u: URL) -> Int64 {
        ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? NSNumber)?.int64Value ?? -1
    }

    /// Whether every file is in place (by size).
    public func complete(_ files: [File]) -> Bool {
        files.allSatisfy { Self.size(dir.appendingPathComponent($0.path)) == $0.size }
    }

    /// Downloads what is missing. `progress(done, total)` after each piece; return false to stop
    /// (the .part files stay for next time). Returns whether every file is in place.
    public func run(_ files: [File], progress: @Sendable (Int64, Int64) -> Bool) async throws -> Bool {
        let fm = FileManager.default
        let total = files.reduce(0) { $0 + $1.size }
        var done = files.filter { Self.size(dir.appendingPathComponent($0.path)) == $0.size }.reduce(0) { $0 + $1.size }
        for f in files {
            let dest = dir.appendingPathComponent(f.path)
            if Self.size(dest) == f.size { continue }
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            let part = URL(fileURLWithPath: dest.path + ".part")
            if Self.size(part) > f.size { try? fm.removeItem(at: part) }
            var req = URLRequest(url: base.appendingPathComponent(f.path))
            let have = max(0, Self.size(part))
            if have > 0 { req.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }

            let response = ResponseStream()
            let s = URLSession(configuration: configuration(), delegate: response, delegateQueue: nil)
            defer { s.invalidateAndCancel() }
            let task = s.dataTask(with: req)
            task.resume()
            var out: FileHandle?
            defer { try? out?.close() }
            for try await item in response.stream {
                switch item {
                case .status(let code):
                    let append = code == 206
                    if !append && code != 200 { throw ChatError("\(f.path): HTTP \(code)") }
                    if !append { try? fm.removeItem(at: part) }
                    if !fm.fileExists(atPath: part.path) { _ = fm.createFile(atPath: part.path, contents: nil) }
                    let h = try FileHandle(forWritingTo: part)
                    try h.seekToEnd()
                    out = h
                    done += append ? have : 0
                case .bytes(let d):
                    guard let out else { continue }
                    try out.write(contentsOf: d)
                    done += Int64(d.count)
                    if !progress(done, total) { task.cancel(); return false }
                }
            }
            try out?.close()
            out = nil
            let got = Self.size(part)
            if got != f.size { throw ChatError("\(f.path): \(got) bytes, expected \(f.size)") }
            if try Self.sha256(part).lowercased() != f.sha256.lowercased() {
                try? fm.removeItem(at: part)
                throw ChatError("\(f.path): checksum mismatch, downloading it again next time")
            }
            try? fm.removeItem(at: dest)
            try fm.moveItem(at: part, to: dest)
        }
        return true
    }

    /// The file's SHA-256, hex.
    public static func sha256(_ u: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: u)
        defer { try? h.close() }
        var sha = SHA256()
        while let d = try h.read(upToCount: 1 << 20), !d.isEmpty { sha.update(data: d) }
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
