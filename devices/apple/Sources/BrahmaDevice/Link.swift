// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation

public enum LinkError: Error, Equatable, CustomStringConvertible {
    case notAttachLink, badHost, badPort, missing(String), badKey, badNodeId, badDeviceId, badEncoding

    public var description: String {
        switch self {
        case .notAttachLink: "not a brahma-attach:// link"
        case .badHost: "the link has no valid host"
        case .badPort: "the link has no valid port"
        case .missing(let k): "the link has no \(k)"
        case .badKey: "the device key must be 32 bytes of base64url"
        case .badNodeId: "the node id is not a number"
        case .badDeviceId: "the device id is not valid"
        case .badEncoding: "the link has a bad %-escape"
        }
    }
}

/// A pairing link: `brahma-attach://host:port/?id=d-…&key=<base64url>&node=3&name=…`.
/// It carries the device key, so it is a secret: `description` never prints the key.
public struct AttachLink: Sendable, Equatable, CustomStringConvertible {
    public let host: String
    public let port: UInt16
    public let deviceId: String
    public let key: SymmetricKey
    public let nodeId: UInt32
    public let name: String

    public static let path = "/brahma/attach/v1"
    public static let scheme = "brahma-attach"

    public init(host: String, port: UInt16, deviceId: String, key: SymmetricKey, nodeId: UInt32 = 0, name: String = "") {
        self.host = host; self.port = port; self.deviceId = deviceId; self.key = key; self.nodeId = nodeId; self.name = name
    }

    public static func == (a: AttachLink, b: AttachLink) -> Bool {
        a.host == b.host && a.port == b.port && a.deviceId == b.deviceId && a.nodeId == b.nodeId && a.name == b.name
            && a.key.withUnsafeBytes { ka in b.key.withUnsafeBytes { kb in AttachCrypto.constantTimeEqual(ka, kb) } }
    }

    private var urlHost: String { host.contains(":") ? "[\(host)]" : host }

    /// Where the device connects: `ws://host:port/brahma/attach/v1`.
    public var webSocketURL: URL { URL(string: "ws://\(urlHost):\(port)\(Self.path)")! }

    /// "host:port", for display.
    public var parentAddress: String { "\(urlHost):\(port)" }

    public var description: String { "AttachLink(\(parentAddress), id: \(deviceId), node: \(nodeId), key: <redacted>)" }

    /// The link text, as `brahma device pair` prints it (the key in base64url without padding).
    public func url() -> String {
        let k = key.withUnsafeBytes { Data($0) }
        var q = "id=\(Self.quote(deviceId))&key=\(Self.base64url(k))&node=\(nodeId)"
        if !name.isEmpty { q += "&name=\(Self.quote(name))" }
        return "\(Self.scheme)://\(urlHost):\(port)/?\(q)"
    }

    // MARK: parsing (mirrors brahma/devices/wire.py parse_link: urlsplit + parse_qs)

    public static func parse(_ text: String) throws -> AttachLink {
        let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let sep = s.range(of: "://"), s[..<sep.lowerBound].lowercased() == scheme else { throw LinkError.notAttachLink }
        var rest = s[sep.upperBound...]
        if let hash = rest.firstIndex(of: "#") { rest = rest[..<hash] }
        let authEnd = rest.firstIndex(where: { $0 == "/" || $0 == "?" }) ?? rest.endIndex
        let authority = rest[..<authEnd]
        var query = Substring("")
        if let qm = rest.firstIndex(of: "?") { query = rest[rest.index(after: qm)...] }

        guard !authority.contains("@") else { throw LinkError.badHost }
        let hostPart: Substring, portPart: Substring
        if authority.hasPrefix("[") {
            guard let close = authority.firstIndex(of: "]") else { throw LinkError.badHost }
            hostPart = authority[authority.index(after: authority.startIndex)..<close]
            let after = authority[authority.index(after: close)...]
            guard after.hasPrefix(":") else { throw LinkError.badPort }
            portPart = after.dropFirst()
            guard !hostPart.isEmpty, hostPart.allSatisfy({ $0.isHexDigit || $0 == ":" || $0 == "." }) else { throw LinkError.badHost }
        } else {
            guard let colon = authority.lastIndex(of: ":") else { throw LinkError.badPort }
            hostPart = authority[..<colon]
            portPart = authority[authority.index(after: colon)...]
            guard !hostPart.isEmpty,
                  hostPart.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "." || $0 == "-" || $0 == "_") })
            else { throw LinkError.badHost }
        }
        guard !portPart.isEmpty, portPart.count <= 5, portPart.allSatisfy({ $0.isASCII && $0.isNumber }),
              let port = Int(portPart), port > 0, port <= 65535 else { throw LinkError.badPort }

        var q: [String: String] = [:]
        for pair in query.split(separator: "&", omittingEmptySubsequences: true) {
            guard let eq = pair.firstIndex(of: "=") else { continue }
            let k = try unquotePlus(pair[..<eq]), v = try unquotePlus(pair[pair.index(after: eq)...])
            if v.isEmpty || q[k] != nil { continue }    // parse_qs drops blank values; v[0] is the first
            q[k] = v
        }
        guard let id = q["id"] else { throw LinkError.missing("id") }
        guard id.utf8.count <= 128, id.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") })
        else { throw LinkError.badDeviceId }
        guard let k64 = q["key"] else { throw LinkError.missing("key") }
        guard let key = unbase64url(k64), key.count == AttachCrypto.keyBytes else { throw LinkError.badKey }
        var node: UInt32 = 0
        if let n = q["node"] {
            guard n.allSatisfy({ $0.isASCII && $0.isNumber }), let v = UInt32(n) else { throw LinkError.badNodeId }
            node = v
        }
        return AttachLink(host: String(hostPart).lowercased(), port: UInt16(port), deviceId: id,
                          key: SymmetricKey(data: key), nodeId: node, name: q["name"] ?? "")
    }

    static func unquotePlus(_ s: Substring) throws -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(s.utf8.count)
        var it = Array(s.utf8)[...]
        while let c = it.popFirst() {
            if c == UInt8(ascii: "+") { bytes.append(0x20) }
            else if c == UInt8(ascii: "%") {
                guard it.count >= 2, let hi = hexValue(it.popFirst()!), let lo = hexValue(it.popFirst()!) else { throw LinkError.badEncoding }
                bytes.append(hi << 4 | lo)
            } else { bytes.append(c) }
        }
        guard let out = String(bytes: bytes, encoding: .utf8) else { throw LinkError.badEncoding }
        return out
    }

    private static func hexValue(_ c: UInt8) -> UInt8? {
        switch c {
        case 0x30...0x39: c - 0x30
        case 0x41...0x46: c - 0x41 + 10
        case 0x61...0x66: c - 0x61 + 10
        default: nil
        }
    }

    static func quote(_ s: String) -> String {
        // urllib.parse.quote: keep A-Z a-z 0-9 _ . - ~ and "/", escape the rest of the UTF-8 bytes.
        var out = ""
        for b in s.utf8 {
            switch b {
            case 0x41...0x5A, 0x61...0x7A, 0x30...0x39, 0x5F, 0x2E, 0x2D, 0x7E, 0x2F: out.unicodeScalars.append(Unicode.Scalar(b))
            default: out += String(format: "%%%02X", b)
            }
        }
        return out
    }

    static func base64url(_ d: Data) -> String {
        d.base64EncodedString().replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func unbase64url(_ s: String) -> Data? {
        guard s.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == "=") }) else { return nil }
        var t = s.replacingOccurrences(of: "=", with: "").replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        t += String(repeating: "=", count: (4 - t.count % 4) % 4)
        return Data(base64Encoded: t)
    }
}
