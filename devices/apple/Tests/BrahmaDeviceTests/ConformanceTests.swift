// SPDX-License-Identifier: AGPL-3.0-only
import CryptoKit
import Foundation
import Testing
@testable import BrahmaDevice

/// Conformance against devices/fixtures/v1 (docs/attach-protocol.md, "Conformance").
@Suite struct EncodingConformance {
    @Test func everyEncoderAndDecoderIsExact() throws {
        let doc = try Fixtures.json("encodings.json")
        #expect(doc["group"] as? Int == WireEncoding.group)
        let cases = doc["cases"] as! [[String: Any]]
        #expect(cases.count == 8)
        for c in cases {
            let name = c["name"] as! String
            let x = floats(c["input_f32"] as! String)
            let numel = (c["shape"] as! [Int]).reduce(1, *)
            #expect(x.count == numel)
            let encs = c["encodings"] as! [String: [String: String]]
            for e in WireEncoding.allCases {
                let want = encs[e.description]!
                let bytes = Codec.encode(x, e)
                #expect(hexString(bytes) == want["bytes"]!, "\(name) \(e) encode")
                #expect(bytes.count == WireEncoding.byteCount(numel: numel, e))
                let dec = try Codec.decode(hex(want["bytes"]!), e, count: numel)
                #expect(bitsEqual(dec, floats(want["decoded_f32"]!)), "\(name) \(e) decode")
            }
        }
    }

    @Test func zeroScaleGroupsAndTies() throws {
        // A group whose FP16 scale rounds to 0 is all q = 0 (nibble 8 in INT4).
        let tiny: [Float] = [1e-9, -2e-9] + [Float](repeating: 0, count: 62)
        let i8 = Codec.encode(tiny, .int8), i4 = Codec.encode(tiny, .int4)
        #expect(i8.prefix(2) == Data([0, 0]) && i8.dropFirst(2).allSatisfy { $0 == 0 })
        #expect(i4.prefix(2) == Data([0, 0]) && i4.dropFirst(2).allSatisfy { $0 == 0x88 })
        // rint is half to even: with absmax 7 the INT4 scale is exactly 1.
        let ties: [Float] = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 7]
        let q = try Codec.decode(Codec.encode(ties, .int4), .int4, count: ties.count)
        #expect(q == [0, 2, 2, 0, -2, -2, 7])
    }

    @Test func decoderRejectsWrongLength() {
        #expect(throws: EncodingError.self) { _ = try Codec.decode(Data(count: 5), .fp16, count: 3) }
        #expect(throws: EncodingError.self) { _ = try Codec.decode(Data(count: 65), .int8, count: 3) }
    }
}

@Suite struct KernelConformance {
    static func load() throws -> (ExpertWeights, [String: Any]) {
        let doc = try Fixtures.json("kernel.json")
        let raw = try Fixtures.raw(doc["raw_file"] as! String)
        #expect(raw.count == doc["size"] as! Int)
        #expect(hexString(Data(SHA256.hash(data: raw))) == doc["sha256"] as! String)
        let w = try ExpertWeights(expertId: doc["expert_id"] as! String, hidden: doc["hidden"] as! Int, ffn: doc["ffn"] as! Int, payload: raw)
        return (w, doc)
    }

    @Test(arguments: [1, 2, 4, 7])
    func kernelMatchesReferenceForEveryEncoding(threads: Int) throws {
        let (w, doc) = try Self.load()
        let rows = doc["rows"] as! Int, h = w.hidden
        let calls = doc["calls"] as! [String: [String: String]]
        let tol = doc["tolerance"] as! [String: Any]
        let bounds = tol["rel_l2_decoded"] as! [String: Double]
        let ws = KernelWorkspace(threads: threads)
        let input = floats(doc["input_f32"] as! String)
        for e in WireEncoding.allCases {
            let c = calls[e.description]!
            // The request is the fixture input in this encoding, byte for byte.
            #expect(hexString(Codec.encode(input, e)) == c["request"]!, "\(e) request")
            let x = try Codec.decode(hex(c["request"]!), e, count: rows * h)
            let y = ws.run(w, x: x, rows: rows)
            let ref = floats(c["reference_f32"]!)
            for (a, r) in zip(y, ref) {
                #expect(abs(a - r) <= 1e-5 + 1e-4 * abs(r), "\(e) FP32 kernel")
            }
            // Our encoder on the reference output gives the fixture response exactly.
            #expect(hexString(Codec.encode(ref, e)) == c["response"]!, "\(e) response encoder")
            // Decoding our own response is within the decoded relative-L2 bound of the reference.
            // The spec's INT4 bound (0.05) is below what the reference's own INT4 response reaches
            // on this fixture (0.116; see README "Known gaps"), so the check is: within the bound,
            // or no worse than the reference implementation's own response (+1%).
            let mine = try Codec.decode(Codec.encode(y, e), e, count: rows * h)
            let theirs = try Codec.decode(hex(c["response"]!), e, count: rows * h)
            let bound = max(bounds[e.description]!, 1.01 * relL2(theirs, ref))
            #expect(relL2(mine, ref) <= bound, "\(e) rel L2 \(relL2(mine, ref))")
            if e != .int4 { #expect(relL2(mine, ref) <= bounds[e.description]!) }
            #expect(relL2(mine, theirs) <= (e == .fp32 ? 1e-5 : 0.02), "\(e) vs reference response")
            if e == .fp16 {
                let m = ref.map { abs($0) }.max()!
                #expect(zip(mine, ref).allSatisfy { abs($0 - $1) < 2e-3 * m + 1e-3 })
            }
        }
    }

    @Test func engineSlicesBigBatchesWithTheSameResult() throws {
        let (w, _) = try Self.load()
        var rng = SplitMix(seed: 11)
        let rows = 300
        let x = (0..<(rows * w.hidden)).map { _ in rng.normal() }
        let t = Attach.Tensor(data: Codec.encode(x, .fp32), encoding: .fp32, shape: [UInt32(rows), UInt32(w.hidden)])
        let job = CallJob(callId: 1, items: [("L3.E7", .compute(w, t, .fp32, rows: rows)), ("L0.E0", .notHosted)], threads: 3)
        let whole = ComputeEngine.compute(job, KernelWorkspace(threads: 3))
        let sliced = ComputeEngine.compute(job, KernelWorkspace(threads: 3), sliceBytes: 4 * w.hidden * 7)   // 7 rows at a time
        guard case .result(let a) = try Attach.Frame(serialized: whole.plaintext),
              case .result(let b) = try Attach.Frame(serialized: sliced.plaintext) else { Issue.record("result"); return }
        #expect(a.items.count == 2 && b.items.map(\.status) == [.ok, .notHosted] && whole.rows == rows && whole.ok == 1 && whole.notHosted == 1)
        let ya = try Codec.decode(a.items[0].output!.data, .fp32, count: rows * w.hidden)
        let yb = try Codec.decode(b.items[0].output!.data, .fp32, count: rows * w.hidden)
        #expect(zip(ya, yb).allSatisfy { abs($0 - $1) <= 1e-6 + 1e-5 * abs($1) })
    }

    @Test func workspaceIsReusedAcrossShapes() throws {
        let (w, doc) = try Self.load()
        let h = w.hidden
        let x = floats(doc["input_f32"] as! String)
        let ws = KernelWorkspace(threads: 3)
        let all = ws.run(w, x: x, rows: 3)
        for r in 0..<3 {   // one row at a time gives the same rows (to FP32 rounding)
            let one = ws.run(w, x: Array(x[(r * h)..<((r + 1) * h)]), rows: 1)
            for (a, b) in zip(one, all[(r * h)..<((r + 1) * h)]) { #expect(abs(a - b) <= 1e-6 + 1e-5 * abs(b)) }
        }
        let big = ws.run(w, x: x + x + x + x, rows: 12)
        #expect(Array(big[0..<(3 * h)]) == all || zip(big, all).allSatisfy { abs($0 - $1) <= 1e-6 + 1e-5 * abs($1) })
    }
}

@Suite struct CryptoConformance {
    @Test func keysProofsAndSealedFramesAreByteExact() throws {
        let c = try Fixtures.json("crypto.json")
        let did = c["device_id"] as! String, node = UInt32(c["parent_node_id"] as! Int)
        let key = AttachCrypto.deviceKey(meshKey: c["mesh_key"] as! String, deviceId: did)
        #expect(key.withUnsafeBytes { hexString(Data($0)) } == c["device_key"] as! String)
        let dn = hex(c["device_nonce"] as! String), pn = hex(c["parent_nonce"] as! String)
        let pp = AttachCrypto.parentProof(key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node)
        let dp = AttachCrypto.deviceProof(key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node)
        #expect(hexString(pp) == c["parent_proof"] as! String)
        #expect(hexString(dp) == c["device_proof"] as! String)
        #expect(AttachCrypto.verifyParentProof(pp, key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node))
        var bad = pp; bad[bad.startIndex] ^= 1
        #expect(!AttachCrypto.verifyParentProof(bad, key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node))
        #expect(!AttachCrypto.verifyParentProof(pp.prefix(31), key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node))
        #expect(!AttachCrypto.verifyParentProof(pp, key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node + 1))
        #expect(!AttachCrypto.verifyParentProof(dp, key: key, deviceId: did, deviceNonce: dn, parentNonce: pn, parentNodeId: node))

        let (kd, kp) = AttachCrypto.sessionKeys(key: key, deviceNonce: dn, parentNonce: pn)
        #expect(kd.withUnsafeBytes { hexString(Data($0)) } == c["k_d2p"] as! String)
        #expect(kp.withUnsafeBytes { hexString(Data($0)) } == c["k_p2d"] as! String)

        var sd = Sealer(key: kd, direction: AttachCrypto.d2p), sp = Sealer(key: kp, direction: AttachCrypto.p2d)
        var od = Opener(key: kd, direction: AttachCrypto.d2p), op = Opener(key: kp, direction: AttachCrypto.p2d)
        for s in c["sealed"] as! [[String: Any]] {
            let frame = try Attach.Frame(serialized: hex(s["frame"] as! String))
            #expect(hexString(frame.serialized()) == s["frame"] as! String)
            let d2p = s["direction"] as! String == "d2p"
            let wire = d2p ? try sd.seal(frame) : try sp.seal(frame)
            #expect(hexString(wire) == s["wire"] as! String)
            #expect(UInt64(s["seq"] as! Int) == (d2p ? sd.seq : sp.seq))
            let back = d2p ? try od.open(wire) : try op.open(wire)
            #expect(back == frame)
        }

        let hello = Attach.Frame.hello(.init(version: 1, deviceId: did, deviceNonce: dn, platform: "fixture", appVersion: "0"))
        #expect(hexString(try Framing.clear(hello)) == c["clear_hello_wire"] as! String)
        #expect(try Framing.openClear(hex(c["clear_hello_wire"] as! String)) == hello)
        #expect(throws: FrameError.self) { _ = try Framing.clear(.heartbeat(.init())) }

        let link = try AttachLink.parse(c["link"] as! String)
        #expect(link.host == "192.168.1.10" && link.port == 47180 && link.deviceId == did && link.nodeId == node && link.name == "Fixture tablet")
        #expect(link.key.withUnsafeBytes { hexString(Data($0)) } == c["device_key"] as! String)
        #expect(link.url() == c["link"] as! String)
        #expect(link.webSocketURL.absoluteString == c["ws_url"] as! String)
        #expect(!link.description.contains("qhWT") && link.description.contains("redacted"))
    }

    @Test func openerRejectsReplayGapReorderTamperAndWrongDirection() throws {
        let k = SymmetricKey(size: .bits256)
        var s = Sealer(key: k, direction: AttachCrypto.p2d)
        let f1 = try s.seal(.heartbeat(.init(timeMs: 1, charging: false, thermal: 0)))
        let f2 = try s.seal(.heartbeat(.init(timeMs: 2, charging: false, thermal: 0)))
        let f3 = try s.seal(.goodbye(.init(reason: "x")))

        var o = Opener(key: k, direction: AttachCrypto.p2d)
        #expect(throws: FrameError.sequence(got: 2, expected: 1)) { _ = try o.open(f2) }   // reorder / drop
        _ = try o.open(f1)
        #expect(throws: FrameError.sequence(got: 1, expected: 2)) { _ = try o.open(f1) }   // replay
        var t = f2; t[t.count - 1] ^= 0x80
        #expect(throws: FrameError.badTag) { _ = try o.open(t) }                           // tamper (tag)
        var b = f2; b[9] ^= 1
        #expect(throws: FrameError.badTag) { _ = try o.open(b) }                           // tamper (body)
        _ = try o.open(f2)
        var wrongDir = Opener(key: k, direction: AttachCrypto.d2p)
        #expect(throws: FrameError.badTag) { _ = try wrongDir.open(f1) }                  // reflected
        #expect(throws: FrameError.shortFrame) { _ = try o.open(f3.prefix(20)) }
        _ = try o.open(f3)
        #expect(throws: FrameError.expectedClear) { _ = try Framing.openClear(f1) }
    }

    @Test func constantTimeEqual() {
        #expect(AttachCrypto.constantTimeEqual(Data([1, 2, 3]), Data([1, 2, 3])))
        #expect(!AttachCrypto.constantTimeEqual(Data([1, 2, 3]), Data([1, 2, 4])))
        #expect(!AttachCrypto.constantTimeEqual(Data([1, 2, 3]), Data([1, 2])))
    }
}

@Suite struct FrameConformance {
    @Test func everyFrameDecodesToItsFieldsAndReencodesToTheSameBytes() throws {
        let doc = try Fixtures.json("frames.json")
        let frames = doc["frames"] as! [[String: Any]]
        #expect(frames.count == 13)
        for f in frames {
            let name = f["name"] as! String, h = f["hex"] as! String
            let frame = try Attach.Frame(serialized: hex(h))
            #expect(frame.kind == name)
            #expect(hexString(frame.serialized()) == h, "\(name) re-encode")
            #expect(try Dict.canonical(Dict.frame(frame)) == Dict.canonical(f["fields"]!), "\(name) fields")
        }
    }

    @Test func readerAcceptsUnpackedRepeatsAndSkipsUnknownFields() throws {
        // capabilities with encodings unpacked (field 3 as four varints) and an unknown field 99.
        var w = ProtoWriter()
        w.message(4) { m in
            m.uint(1, 7)
            for e in [0, 1, 2, 3] as [UInt64] { m.tag(3, 0); m.rawVarint(e) }
            m.tag(99, 2); m.rawVarint(3); m.bytes += [1, 2, 3]
            m.tag(98, 5); m.bytes += [0, 0, 0, 0]
        }
        guard case .capabilities(let c) = try Attach.Frame(serialized: Data(w.bytes)) else { Issue.record("kind"); return }
        #expect(c.memoryBudgetBytes == 7 && c.encodings == [0, 1, 2, 3])
    }

    @Test func malformedInputIsRejected() {
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data()) }                 // no kind
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data([0x5a, 0x05, 0x08])) } // truncated
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data([0x5a, 0x02, 0x08] + [0xff])) }
        #expect(throws: ProtoError.self) {                                                             // varint over 64 bits
            _ = try Attach.Frame(serialized: Data([0x5a, 0x0b, 0x08] + [UInt8](repeating: 0xff, count: 9) + [0x02]))
        }
        // The largest 10-byte varint is fine.
        #expect((try? Attach.Frame(serialized: Data([0x5a, 0x0b, 0x08] + [UInt8](repeating: 0xff, count: 9) + [0x01])))
                == .heartbeat(.init(timeMs: .max, charging: false, thermal: 0)))
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data([0x62, 0x03, 0x0a, 0x01, 0xff])) } // bad UTF-8
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data([0x58, 0x01])) }      // frame field as varint
        #expect(throws: ProtoError.self) { _ = try Attach.Frame(serialized: Data([0x5b])) }            // group
    }
}

@Suite struct LinkParsing {
    static let key = "qhWTjH_Pm-YgmLxk_i6Qs-iAmrAB7LJoweW3cKwyMRk"

    @Test func variants() throws {
        let a = try AttachLink.parse("  BRAHMA-ATTACH://Tab.Local:48100/?name=Galaxy+Tab&id=d-0123456789ab&key=\(Self.key)&id=d-ffffffffffff\n")
        #expect(a.host == "tab.local" && a.port == 48100 && a.deviceId == "d-0123456789ab" && a.name == "Galaxy Tab" && a.nodeId == 0)
        let v6 = try AttachLink.parse("brahma-attach://[fe80::1]:47180/?id=d-1&key=\(Self.key)&node=7")
        #expect(v6.host == "fe80::1" && v6.nodeId == 7)
        #expect(v6.webSocketURL.absoluteString == "ws://[fe80::1]:47180/brahma/attach/v1")
        #expect(try AttachLink.parse(v6.url()) == v6)
        let padded = try AttachLink.parse("brahma-attach://h:1?id=d-1&key=\(Self.key)=&name=")
        #expect(padded.name == "")
    }

    @Test func rejects() {
        let bad = [
            "https://h:1/?id=d-1&key=\(Self.key)",
            "brahma-attach://h/?id=d-1&key=\(Self.key)",
            "brahma-attach://h:0/?id=d-1&key=\(Self.key)",
            "brahma-attach://h:70000/?id=d-1&key=\(Self.key)",
            "brahma-attach://user@h:1/?id=d-1&key=\(Self.key)",
            "brahma-attach://h:1/?key=\(Self.key)",
            "brahma-attach://h:1/?id=d-1",
            "brahma-attach://h:1/?id=d-1&key=AAAA",
            "brahma-attach://h:1/?id=d-1&key=\(Self.key)&node=-1",
            "brahma-attach://h:1/?id=d-1&key=\(Self.key)&node=x",
            "brahma-attach://h:1/?id=d%201&key=\(Self.key)",
            "brahma-attach://h:1/?id=d-1&key=\(Self.key)&name=%zz",
            "brahma-attach://h h:1/?id=d-1&key=\(Self.key)",
        ]
        for s in bad { #expect(throws: LinkError.self, "\(s)") { _ = try AttachLink.parse(s) } }
    }
}
