// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.MessageDigest

/** kernel.json: FP32 kernel within atol 1e-5 rtol 1e-4; every encoding within its decoded bounds. */
class KernelTest {
    private val k = Fixtures.json("kernel.json")
    private val hidden = k["hidden"].asInt
    private val ffn = k["ffn"].asInt
    private val rows = k["rows"].asInt
    private val names = mapOf("FP32" to Encoding.FP32, "FP16" to Encoding.FP16, "INT8" to Encoding.INT8, "INT4" to Encoding.INT4)

    @Test
    fun rawPayloadMatchesSpec() {
        val raw = Fixtures.bytes("kernel.raw")
        assertEquals(k["size"].asLong, raw.size.toLong())
        assertEquals(6L * hidden * ffn, raw.size.toLong())
        assertEquals(k["sha256"].asString, Fixtures.toHex(MessageDigest.getInstance("SHA-256").digest(raw)))
    }

    private fun runKernel(threads: Int, enc: Int, request: ByteArray): FloatArray {
        val w = Fixtures.kernelExpert()
        KernelPool(threads).use { pool ->
            val x = FloatArray(rows * hidden)
            WireCodec.decode(request, enc, rows * hidden, x)
            val y = FloatArray(rows * hidden)
            ExpertKernel(pool).run(w, x, rows, y, FloatArray(rows * ffn))
            w.release()
            return y
        }
    }

    @Test
    fun matchesReferenceForEveryEncoding() {
        val tol = k["tolerance"].asJsonObject
        val atol = tol["fp32_kernel"].asJsonObject["atol"].asDouble
        val rtol = tol["fp32_kernel"].asJsonObject["rtol"].asDouble
        val relL2 = tol["rel_l2_decoded"].asJsonObject
        for ((en, call) in k["calls"].asJsonObject.entrySet()) {
            val enc = names.getValue(en)
            val c = call.asJsonObject
            val ref = Fixtures.f32(c["reference_f32"].asString)
            val y = runKernel(4, enc, Fixtures.hex(c["request"].asString))
            var worst = 0.0
            for (i in ref.indices) {
                val d = Math.abs(y[i].toDouble() - ref[i])
                assertTrue("$en kernel [$i] $d", d <= atol + rtol * Math.abs(ref[i].toDouble()))
                worst = maxOf(worst, d)
            }
            // Our response in the request's encoding, decoded. brahma/verify.py compares it with the
            // reference sent through the same encoding (the fixture's own response, decoded).
            val resp = WireCodec.encode(y, y.size, enc)
            val fixtureResp = Fixtures.hex(c["response"].asString)
            assertEquals(fixtureResp.size, resp.size)
            val dec = FloatArray(y.size).also { WireCodec.decode(resp, enc, y.size, it) }
            val refEnc = if (enc == Encoding.FP32) ref else FloatArray(y.size).also { WireCodec.decode(fixtureResp, enc, y.size, it) }
            val rel = relL2(dec, refEnc)
            val relRaw = relL2(dec, ref)
            val pyRaw = relL2(refEnc, ref)
            var maxAbs = 0.0; var maxRef = 0.0
            for (i in ref.indices) {
                maxAbs = maxOf(maxAbs, Math.abs(dec[i].toDouble() - ref[i])); maxRef = maxOf(maxRef, Math.abs(ref[i].toDouble()))
            }
            val sameBytes = resp.indices.count { resp[it] == fixtureResp[it] }
            println("kernel $en: max |y-ref| = %.3g; decoded rel L2 vs encoded ref = %.3g (bound %s); vs raw ref = %.3g (Python's own response: %.3g); %d/%d bytes equal the fixture response"
                .format(worst, rel, relL2[en].asDouble, relRaw, pyRaw, sameBytes, resp.size))
            assertTrue("$en rel L2 $rel", rel <= relL2[en].asDouble)
            // Never noticeably worse than the Python parent's own encoding of the reference.
            assertTrue("$en vs raw reference $relRaw, Python $pyRaw", relRaw <= pyRaw * 1.01 + 1e-6)
            if (enc == Encoding.FP16) assertTrue("FP16 max $maxAbs", maxAbs < 2e-3 * maxRef + 1e-3)
        }
    }

    private fun relL2(a: FloatArray, ref: FloatArray): Double {
        var num = 0.0; var den = 0.0
        for (i in ref.indices) { val d = a[i].toDouble() - ref[i]; num += d * d; den += ref[i].toDouble() * ref[i] }
        return Math.sqrt(num / (den + 1e-12))
    }

    @Test
    fun resultsDoNotDependOnThreadCount() {
        val c = k["calls"].asJsonObject["FP32"].asJsonObject
        val req = Fixtures.hex(c["request"].asString)
        val one = runKernel(1, Encoding.FP32, req)
        for (t in intArrayOf(2, 3, 8)) assertArrayEquals(one, runKernel(t, Encoding.FP32, req), 0f)
    }

    @Test
    fun releasedExpertCannotBeAcquired() {
        val w = Fixtures.kernelExpert()
        assertTrue(w.acquire())
        w.release()
        w.release()
        assertEquals(false, w.acquire())
    }
}
