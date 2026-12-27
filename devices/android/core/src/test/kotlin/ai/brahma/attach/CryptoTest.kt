// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** crypto.json: keys, proofs, session keys and sealed frames byte for byte; links parse to the fixture's fields. */
class CryptoTest {
    private val c = Fixtures.json("crypto.json")
    private val id = c["device_id"].asString
    private val node = c["parent_node_id"].asLong
    private val dn = Fixtures.hex(c["device_nonce"].asString)
    private val pn = Fixtures.hex(c["parent_nonce"].asString)

    @Test
    fun keysAndProofs() {
        val key = AttachCrypto.deviceKey(c["mesh_key"].asString, id)
        assertEquals(c["device_key"].asString, Fixtures.toHex(key))
        assertEquals(c["parent_proof"].asString, Fixtures.toHex(AttachCrypto.parentProof(key, id, dn, pn, node)))
        assertEquals(c["device_proof"].asString, Fixtures.toHex(AttachCrypto.deviceProof(key, id, dn, pn, node)))
        val (kd, kp) = AttachCrypto.sessionKeys(key, dn, pn)
        assertEquals(c["k_d2p"].asString, Fixtures.toHex(kd))
        assertEquals(c["k_p2d"].asString, Fixtures.toHex(kp))
    }

    @Test
    fun clearHello() {
        val hello = Hello(1, id, dn, "fixture", "0")
        assertEquals(c["clear_hello_wire"].asString, Fixtures.toHex(AttachCrypto.clear(hello)))
        val back = AttachCrypto.openClear(Fixtures.hex(c["clear_hello_wire"].asString)) as Hello
        assertEquals(id, back.deviceId)
        assertArrayEquals(dn, back.deviceNonce)
        assertThrows(IllegalArgumentException::class.java) { AttachCrypto.clear(Goodbye("x")) }
    }

    @Test
    fun sealedFramesMatchBothWays() {
        val (kd, kp) = AttachCrypto.sessionKeys(Fixtures.hex(c["device_key"].asString), dn, pn)
        val sd = Sealer(kd, AttachCrypto.D2P)
        val sp = Sealer(kp, AttachCrypto.P2D)
        val od = Opener(kd, AttachCrypto.D2P)
        val op = Opener(kp, AttachCrypto.P2D)
        for (f in c["sealed"].asJsonArray) {
            val o = f.asJsonObject
            val plain = Fixtures.hex(o["frame"].asString)
            val wire = o["wire"].asString
            val d2p = o["direction"].asString == "d2p"
            assertEquals(wire, Fixtures.toHex((if (d2p) sd else sp).seal(plain)))
            assertEquals(o["seq"].asLong, if (d2p) sd.seq else sp.seq)
            val opened = (if (d2p) od else op).openBytes(Fixtures.hex(wire))
            assertEquals(o["frame"].asString, Fixtures.toHex(opened))
            // The decoded frame re-encodes to the same bytes.
            assertEquals(o["frame"].asString, Fixtures.toHex(Frames.encode(Frames.decode(plain))))
        }
    }

    @Test
    fun openerRejectsReplayReorderTamperAndWrongDirection() {
        val (kd, kp) = AttachCrypto.sessionKeys(ByteArray(32) { 'k'.code.toByte() }, ByteArray(32) { 'a'.code.toByte() }, ByteArray(32) { 'b'.code.toByte() })
        val s = Sealer(kd, AttachCrypto.D2P)
        val m = (0 until 3).map { s.seal(Heartbeat(it.toLong(), false, 0)) }
        val o = Opener(kd, AttachCrypto.D2P)
        assertThrows(ProtocolException::class.java) { o.open(m[1]) }      // skipped m1
        o.open(m[0])
        assertThrows(ProtocolException::class.java) { o.open(m[0]) }      // replay
        val bad = m[1].copyOf().also { it[it.size - 1] = (it[it.size - 1].toInt() xor 1).toByte() }
        assertThrows(ProtocolException::class.java) { o.open(bad) }       // tampered tag
        val badHead = m[1].copyOf().also { it[9] = (it[9].toInt() xor 1).toByte() }
        assertThrows(ProtocolException::class.java) { o.open(badHead) }   // tampered body
        o.open(m[1])
        assertThrows(ProtocolException::class.java) { Opener(kd, AttachCrypto.P2D).open(m[0]) } // wrong direction
        assertThrows(ProtocolException::class.java) { Opener(kp, AttachCrypto.D2P).open(m[0]) } // wrong key
        assertThrows(ProtocolException::class.java) { o.open(ByteArray(20)) }                     // short
        assertThrows(ProtocolException::class.java) { AttachCrypto.openClear(m[2]) }              // sealed is not clear
        assertThrows(ProtocolException::class.java) {
            AttachCrypto.openClear(ByteArray(8) + Frames.encode(Goodbye("x")))                  // goodbye may not be clear
        }
    }

    @Test
    fun linkParsesToFixtureFields() {
        val l = Link.parse(c["link"].asString)
        assertEquals("192.168.1.10", l.host)
        assertEquals(47180, l.port)
        assertEquals(id, l.deviceId)
        assertEquals(node, l.nodeId)
        assertEquals("Fixture tablet", l.name)
        assertEquals(c["device_key"].asString, Fixtures.toHex(l.key()))
        assertEquals(c["ws_url"].asString, l.wsUrl())
        assertEquals(c["link"].asString, l.url())
        assertFalse(l.toString().contains("qhWT"))
        assertTrue(l.toString().contains("redacted"))
    }

    @Test
    fun linkEdgeCases() {
        val key = "qhWTjH_Pm-YgmLxk_i6Qs-iAmrAB7LJoweW3cKwyMRk"
        val v6 = Link.parse("  brahma-attach://[fd7a:115c::5]:47180/?id=d-0123456789ab&key=$key&node=3  ")
        assertEquals("fd7a:115c::5", v6.host)
        assertEquals("ws://[fd7a:115c::5]:47180/brahma/attach/v1", v6.wsUrl())
        assertEquals(0L, Link.parse("brahma-attach://h.local:1/?id=d-0&key=$key").nodeId)
        for (bad in listOf(
            "https://192.168.1.10:47180/?id=d-1&key=$key",
            "brahma-attach://192.168.1.10/?id=d-1&key=$key",
            "brahma-attach://192.168.1.10:47180/?id=d-1&key=AAAA",
            "brahma-attach://192.168.1.10:47180/?key=$key",
            "brahma-attach://192.168.1.10:47180/?id=d-1",
            "brahma-attach://192.168.1.10:47180/?id=d-1&key=%zz$key",
            "not a link",
        )) {
            val e = assertThrows(IllegalArgumentException::class.java) { Link.parse(bad) }
            assertFalse("error must not echo the key", (e.message ?: "").contains(key))
        }
    }

    @Test
    fun privateAddresses() {
        fun p(s: String) = Link.isPrivate(java.net.InetAddress.getByName(s))
        for (s in listOf("127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.10", "169.254.1.1", "100.64.0.1", "100.127.255.1", "::1", "fe80::1", "fd7a:115c::5"))
            assertTrue(s, p(s))
        for (s in listOf("8.8.8.8", "100.128.0.1", "172.32.0.1", "2001:4860::8888"))
            assertFalse(s, p(s))
    }
}
