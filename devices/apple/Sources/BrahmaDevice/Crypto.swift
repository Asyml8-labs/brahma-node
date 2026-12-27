// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation
import Security

/// Keys, proofs and frame sealing of attach protocol v1 ("Pairing", "Handshake", "Session").
/// Byte-exact against devices/fixtures/v1/crypto.json.
public enum AttachCrypto {
    public static let protocolTag = Array("brahma-attach-v1".utf8)
    public static let nonceBytes = 32
    public static let keyBytes = 32
    public static let d2p: [UInt8] = [0x64, 0x32, 0x70, 0x00]   // "d2p\0"
    public static let p2d: [UInt8] = [0x70, 0x32, 0x64, 0x00]   // "p2d\0"
    /// A key is never used for more than 2^32 frames.
    public static let maxFrames: UInt64 = 1 << 32

    /// HKDF-SHA256(ikm = mesh key UTF-8, salt = none, info = "brahma-device-v1|" + device id), 32 bytes.
    /// (The parent derives this; a device only receives it in its pairing link.)
    public static func deviceKey(meshKey: String, deviceId: String) -> SymmetricKey {
        HKDF<SHA256>.deriveKey(inputKeyMaterial: SymmetricKey(data: Data(meshKey.utf8)),
                               info: Data(Array("brahma-device-v1|".utf8) + Array(deviceId.utf8)), outputByteCount: keyBytes)
    }

    static func transcript(role: String, deviceId: String, deviceNonce: Data, parentNonce: Data, parentNodeId: UInt32) -> Data {
        var t = Data(protocolTag)
        t.append(contentsOf: Array("|\(role)|".utf8))
        t.append(contentsOf: Array(deviceId.utf8))
        t.append(0x7C)                                  // "|"
        t.append(deviceNonce)
        t.append(parentNonce)
        withUnsafeBytes(of: parentNodeId.littleEndian) { t.append(contentsOf: $0) }
        return t
    }

    public static func parentProof(key: SymmetricKey, deviceId: String, deviceNonce: Data, parentNonce: Data, parentNodeId: UInt32) -> Data {
        Data(HMAC<SHA256>.authenticationCode(
            for: transcript(role: "parent", deviceId: deviceId, deviceNonce: deviceNonce, parentNonce: parentNonce, parentNodeId: parentNodeId),
            using: key))
    }

    public static func deviceProof(key: SymmetricKey, deviceId: String, deviceNonce: Data, parentNonce: Data, parentNodeId: UInt32) -> Data {
        Data(HMAC<SHA256>.authenticationCode(
            for: transcript(role: "device", deviceId: deviceId, deviceNonce: deviceNonce, parentNonce: parentNonce, parentNodeId: parentNodeId),
            using: key))
    }

    /// Constant-time check of the parent's proof (CryptoKit's MAC validation is constant-time).
    public static func verifyParentProof(_ proof: Data, key: SymmetricKey, deviceId: String, deviceNonce: Data,
                                         parentNonce: Data, parentNodeId: UInt32) -> Bool {
        guard proof.count == SHA256.byteCount else { return false }
        return HMAC<SHA256>.isValidAuthenticationCode(
            proof,
            authenticating: transcript(role: "parent", deviceId: deviceId, deviceNonce: deviceNonce, parentNonce: parentNonce, parentNodeId: parentNodeId),
            using: key)
    }

    /// Constant-time check of the device's proof (used by the parent, and by the test parent).
    public static func verifyDeviceProof(_ proof: Data, key: SymmetricKey, deviceId: String, deviceNonce: Data,
                                         parentNonce: Data, parentNodeId: UInt32) -> Bool {
        guard proof.count == SHA256.byteCount else { return false }
        return HMAC<SHA256>.isValidAuthenticationCode(
            proof,
            authenticating: transcript(role: "device", deviceId: deviceId, deviceNonce: deviceNonce, parentNonce: parentNonce, parentNodeId: parentNodeId),
            using: key)
    }

    /// -> (device-to-parent key, parent-to-device key)
    public static func sessionKeys(key: SymmetricKey, deviceNonce: Data, parentNonce: Data) -> (d2p: SymmetricKey, p2d: SymmetricKey) {
        let okm = HKDF<SHA256>.deriveKey(inputKeyMaterial: key, salt: deviceNonce + parentNonce,
                                         info: Data(protocolTag + Array("|session".utf8)), outputByteCount: 2 * keyBytes)
        return okm.withUnsafeBytes { raw in
            (SymmetricKey(data: UnsafeRawBufferPointer(rebasing: raw[0..<keyBytes])),
             SymmetricKey(data: UnsafeRawBufferPointer(rebasing: raw[keyBytes..<(2 * keyBytes)])))
        }
    }

    /// Cryptographically random bytes from the system generator.
    public static func randomBytes(_ n: Int) -> Data {
        var d = Data(count: n)
        let ok = d.withUnsafeMutableBytes { SecRandomCopyBytes(kSecRandomDefault, n, $0.baseAddress!) }
        precondition(ok == errSecSuccess, "system random generator failed")
        return d
    }

    /// Constant-time equality of two byte strings of equal length (length is not secret).
    public static func constantTimeEqual<A: DataProtocol, B: DataProtocol>(_ a: A, _ b: B) -> Bool {
        guard a.count == b.count else { return false }
        var diff: UInt8 = 0
        for (x, y) in zip(a, b) { diff |= x ^ y }
        return diff == 0
    }
}

public enum FrameError: Error, Equatable {
    case shortFrame, expectedClear, notClearKind(String), clearKind(String)
    case sequence(got: UInt64, expected: UInt64), badTag, keyExhausted, tooLarge(Int)
}

public enum Framing {
    /// A WebSocket message is at most 8 MiB.
    public static let maxMessage = 8 << 20
    /// Weight bytes per WeightChunk.
    public static let maxChunk = 1 << 20

    /// A handshake frame: u64le(0) then the Frame protobuf in the clear.
    public static func clear(_ frame: Attach.Frame) throws -> Data {
        guard frame.isClearKind else { throw FrameError.notClearKind(frame.kind) }
        var d = Data(count: 8)
        d.append(frame.serialized())
        return d
    }

    public static func openClear(_ msg: Data) throws -> Attach.Frame {
        guard msg.count >= 8, msg.count <= maxMessage else { throw FrameError.expectedClear }
        let seq = msg.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard seq == 0 else { throw FrameError.expectedClear }
        let f = try Attach.Frame(serialized: msg.dropFirst(8))
        guard f.isClearKind else { throw FrameError.clearKind(f.kind) }
        return f
    }
}

/// Seals outgoing frames: u64le(seq) || AES-256-GCM(k_dir, nonce = dir || u64le(seq), aad = u64le(seq)).
public struct Sealer: Sendable {
    let key: SymmetricKey
    let direction: [UInt8]
    public private(set) var seq: UInt64 = 0

    public init(key: SymmetricKey, direction: [UInt8]) { self.key = key; self.direction = direction }

    public mutating func seal(_ plaintext: Data) throws -> Data {
        guard seq < AttachCrypto.maxFrames else { throw FrameError.keyExhausted }
        seq += 1
        var head = Data(count: 8)
        head.withUnsafeMutableBytes { $0.storeBytes(of: seq.littleEndian, as: UInt64.self) }
        let nonce = try AES.GCM.Nonce(data: direction + head)
        let box = try AES.GCM.seal(plaintext, using: key, nonce: nonce, authenticating: head)
        var out = head
        out.reserveCapacity(8 + plaintext.count + 16)
        out.append(box.ciphertext)
        out.append(box.tag)
        return out
    }

    public mutating func seal(_ frame: Attach.Frame) throws -> Data { try seal(frame.serialized()) }
}

/// Opens incoming sealed frames. Any gap, replay, reorder or bad tag is an error: the connection closes.
public struct Opener: Sendable {
    let key: SymmetricKey
    let direction: [UInt8]
    public private(set) var seq: UInt64 = 0

    public init(key: SymmetricKey, direction: [UInt8]) { self.key = key; self.direction = direction }

    public mutating func openBytes(_ msg: Data) throws -> Data {
        guard msg.count >= 8 + 16 else { throw FrameError.shortFrame }
        guard msg.count <= Framing.maxMessage else { throw FrameError.tooLarge(msg.count) }
        let start = msg.startIndex
        let head = msg[start..<(start + 8)]
        let got = head.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard seq < AttachCrypto.maxFrames, got == seq + 1 else { throw FrameError.sequence(got: got, expected: seq &+ 1) }
        let body = msg[(start + 8)...]
        let plain: Data
        do {
            let box = try AES.GCM.SealedBox(nonce: AES.GCM.Nonce(data: direction + head),
                                            ciphertext: body.dropLast(16), tag: body.suffix(16))
            plain = try AES.GCM.open(box, using: key, authenticating: head)
        } catch {
            throw FrameError.badTag
        }
        seq = got
        return plain
    }

    public mutating func open(_ msg: Data) throws -> Attach.Frame {
        let plain = try openBytes(msg)
        return try Attach.Frame(serialized: plain)
    }
}
