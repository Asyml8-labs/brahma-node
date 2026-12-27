// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/** encodings.json: every encoder byte-exact, every decoder bit-exact. */
class EncodingsTest {
    private val names = mapOf("FP32" to Encoding.FP32, "FP16" to Encoding.FP16, "INT8" to Encoding.INT8, "INT4" to Encoding.INT4)

    @Test
    fun groupMatches() {
        assertEquals(WireCodec.GROUP, Fixtures.json("encodings.json")["group"].asInt)
    }

    @Test
    fun encodersAndDecodersMatchFixtures() {
        val cases = Fixtures.json("encodings.json")["cases"].asJsonArray
        var checked = 0
        for (c in cases) {
            val case = c.asJsonObject
            val name = case["name"].asString
            val x = Fixtures.f32(case["input_f32"].asString)
            val numel = case["shape"].asJsonArray.fold(1) { a, d -> a * d.asInt }
            assertEquals(name, numel, x.size)
            for ((en, enc) in case["encodings"].asJsonObject.entrySet()) {
                val e = names.getValue(en)
                val want = Fixtures.hex(enc.asJsonObject["bytes"].asString)
                val got = WireCodec.encode(x, numel, e)
                assertEquals("$name $en bytes", Fixtures.toHex(want), Fixtures.toHex(got))
                assertEquals("$name $en size", want.size.toLong(), WireCodec.size(numel, e))
                val out = FloatArray(numel)
                WireCodec.decode(want, e, numel, out)
                val wantF = Fixtures.f32(enc.asJsonObject["decoded_f32"].asString)
                assertArrayEquals("$name $en decoded", wantF.map { java.lang.Float.floatToRawIntBits(it) }.toIntArray(),
                    out.map { java.lang.Float.floatToRawIntBits(it) }.toIntArray())
                checked++
            }
        }
        assertEquals(8 * 4, checked)
    }

    @Test
    fun zeroScaleGroupsQuantizeToZero() {
        val x = FloatArray(64).also { it[0] = 1e-9f; it[1] = -1e-9f }
        assertEquals("0000" + "88".repeat(32), Fixtures.toHex(WireCodec.encode(x, 64, Encoding.INT4)))
        assertEquals("0000" + "00".repeat(64), Fixtures.toHex(WireCodec.encode(x, 64, Encoding.INT8)))
    }

    @Test
    fun wrongLengthIsRejected() {
        assertThrows(ProtocolException::class.java) { WireCodec.decode(ByteArray(10), Encoding.FP32, 3, FloatArray(3)) }
        assertThrows(ProtocolException::class.java) { WireCodec.decode(ByteArray(34), Encoding.INT4, 65, FloatArray(65)) }
        assertThrows(ProtocolException::class.java) { WireCodec.decode(ByteArray(4), 7, 1, FloatArray(1)) }
    }
}
