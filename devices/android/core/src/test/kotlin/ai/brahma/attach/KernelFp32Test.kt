// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.Random
import java.util.concurrent.atomic.AtomicInteger

/**
 * Weights are widened from FP16 to FP32 once, at load, and the kernel reads FP32. The outputs must
 * be bit for bit those of the kernel that widened on every call (same values, same summation order).
 */
class KernelFp32Test {
    /**
     * SHA-256 of the output float bits from the kernel at 4ed33f2, which widened FP16 on every call
     * (each stable over 600 runs there, interpreted to fully compiled, 1 and 4 threads).
     */
    private val fp16Kernel = mapOf(
        "37x29 n=1" to "473dc6801b2f65c96f2855489a558185c46c2b175b795d46df745c8f99bfa2ab",
        "37x29 n=3" to "fc0480bf5075e1630c6b2160069b188fa187a9adb0bdc566c3d57e2586a8807f",
        "37x29 n=4" to "4b7a8b64f704131931f871734ab9a8446508b8616a85f4d00b8347927f44e9f0",
        "37x29 n=5" to "b3d88d12cf78acc8489e7c0a0d2bc41ecc104ffd1af254cd01b024ff7c1c23a1",
        "37x29 n=8" to "78b9e1c469fa0e8e525c26231ee3bddf6675317344991ee2730309866e0873ce",
        "37x29 n=64" to "0ee64feb7d15ce0663477aec8b9c963da73d3a93357e24110ff2036a003606a3",
        "64x48 n=1" to "06914e6a4258490d99b1ec7d5d72d6d285c700b0362834301dd3e9c9dbc463bb",
        "64x48 n=3" to "96e6a205b81e0b550afbbb326925564639894b79250c003630ffdc2f332d792f",
        "64x48 n=4" to "6d1ff9890406eff1d0e046237448148a8c85c5184696e6579a5318bf5632a66f",
        "64x48 n=5" to "dad44a0c17715d153ca29429653bc9e7c1b9a1b399f04bc88a55d0750617d24c",
        "64x48 n=8" to "6e92522a28bc717fde4b8b00aa123ad3d4f336d1dffb7ac78f2c2590f4f11863",
        "64x48 n=64" to "d65e17a25c35645781cf9c4b2d9acd793ece166d2d267b5894fc3a147111377e",
        "1024x512 n=1" to "9414380d67b367bc9b6c605e50af0bcacfb59d5c500228867590fb14e2907b2a",
        "1024x512 n=3" to "322913fee4648ef337c8f07c0fd11df5693b754488f8034026321af5304b4f64",
        "1024x512 n=4" to "f2202c0487984dbb873573f583c078925a76c046098388eb7dccc089d7a50a4b",
        "1024x512 n=5" to "a5a6c954ac7a39ecee7ebd6c147b7d7e8dca8718066cef7032086991e4bf183c",
        "1024x512 n=8" to "e9a1f88c29c81a74a5be9d292dd5d992ba3b42e2897854047006589ae2f61c2f",
        "1024x512 n=64" to "69f14308e2868d3d3ebba31ba843f128014a756eb459c09a073c10d376555705",
        "64x48 nonfinite n=1" to "bd0189b8e6e6ab3e87fd07f63087061d591dbe6b524852d5e65e0a74c71c2b5a",
        "64x48 nonfinite n=3" to "783b85253ecee8885be9aa94a8ea3936c3e6ee91d363b1596548f5bc6914dc03",
        "64x48 nonfinite n=4" to "1acc0ecb837a5149d3109aff169efc58877cc84412fd50ced7893e2f12f275b2",
        "64x48 nonfinite n=5" to "587243e14233270a1647a47c88f04f8f24cc37fd98bfcfcaf776a5718c7e54ca",
        "64x48 nonfinite n=8" to "34f4b3efd43fd77d16449c5a4fbf63efdf2ed14022e3f5619f8f3ced7a50e104",
        "64x48 nonfinite n=64" to "ad6b6454c90d30e77f354fd0e93c4482b2242d2fa8035a93d626c9f109456125",
    )

    private data class Shape(val h: Int, val f: Int, val nonFinite: Boolean) {
        val key get() = "${h}x$f" + if (nonFinite) " nonfinite" else ""
    }

    private val shapes = listOf(Shape(37, 29, false), Shape(64, 48, false), Shape(1024, 512, false), Shape(64, 48, true))

    /** Gaussian FP16 weights with a subnormal now and then and, if asked, +Inf, -Inf and NaN. */
    private fun weightsBytes(h: Int, f: Int, seed: Long, nonFinite: Boolean): ByteArray {
        val rnd = Random(seed)
        val count = 3 * h * f
        val raw = ByteArray(2 * count)
        for (i in 0 until count) {
            var bits = Fp16.fromFloat((rnd.nextGaussian() * 0.05).toFloat())
            if (nonFinite && i % 97 == 5) bits = when ((i / 97) % 3) { 0 -> 0x7C00; 1 -> 0xFC00; else -> 0x7E01 }
            if (i % 211 == 3) bits = 0x0001 or (i and 0x8000)
            raw[2 * i] = bits.toByte(); raw[2 * i + 1] = (bits ushr 8).toByte()
        }
        return raw
    }

    private fun hash(y: FloatArray): String {
        val md = MessageDigest.getInstance("SHA-256")
        val b = ByteArray(4)
        for (v in y) {
            // Every NaN as one: which NaN a sum of NaN and Inf terms keeps depends on operand order,
            // which the JIT may swap for a commutative add, in the old kernel as in this one.
            val bits = java.lang.Float.floatToIntBits(v)
            b[0] = bits.toByte(); b[1] = (bits ushr 8).toByte(); b[2] = (bits ushr 16).toByte(); b[3] = (bits ushr 24).toByte()
            md.update(b)
        }
        return Fixtures.toHex(md.digest())
    }

    @Test
    fun outputsAreBitIdenticalToTheKernelThatWidenedEveryCall() {
        for ((si, s) in shapes.withIndex()) {
            val w = ExpertWeights.fromFp16("t", s.h, s.f, weightsBytes(s.h, s.f, 100L + si, s.nonFinite))
            assertEquals(!s.nonFinite, w.finite)
            for (threads in intArrayOf(1, 4)) {
                KernelPool(threads).use { pool ->
                    val k = ExpertKernel(pool)
                    for (n in intArrayOf(1, 3, 4, 5, 8, 64)) {
                        val rnd = Random(7L * n + si)
                        val x = FloatArray(n * s.h) { rnd.nextGaussian().toFloat() }
                        val y = FloatArray(n * s.h)
                        k.run(w, x, n, y, FloatArray(n * s.f))
                        val key = "${s.key} n=$n"
                        assertEquals("$key, $threads threads", fp16Kernel.getValue(key), hash(y))
                    }
                }
            }
            w.release()
        }
    }

    @Test
    fun theKernelNeverWidensAndRepeatsItself() {
        val h = 1024
        val f = 512
        val before = ExpertLoader.widenedHalves.get()
        val w = ExpertWeights.fromFp16("granite", h, f, weightsBytes(h, f, 5, false))
        val loaded = ExpertLoader.widenedHalves.get()
        assertEquals("load widens each half once", 3L * h * f, loaded - before)
        for (threads in intArrayOf(1, 4)) {
            KernelPool(threads).use { pool ->
                val k = ExpertKernel(pool)
                for (n in intArrayOf(1, 8)) {
                    val rnd = Random(n.toLong())
                    val x = FloatArray(n * h) { rnd.nextGaussian().toFloat() }
                    val first = FloatArray(n * h)
                    val second = FloatArray(n * h)
                    k.run(w, x, n, first, FloatArray(n * f))
                    k.run(w, x, n, second, FloatArray(n * f))
                    assertArrayEquals(first, second, 0f)
                }
            }
        }
        assertEquals("calls widen nothing", loaded, ExpertLoader.widenedHalves.get())
        w.release()
    }

    @Test
    fun chunksMayEndAnywhereEvenInsideAHalf() {
        val h = 64
        val f = 48
        for (nonFinite in listOf(false, true)) {
            val raw = weightsBytes(h, f, 9, nonFinite)
            val rnd = Random(3)
            val l = ExpertLoader("c", h, f, DirectAllocator)
            var off = 0
            while (off < raw.size) {
                val n = minOf(raw.size - off, intArrayOf(1, 2, 3, 7, 4095, 8193)[rnd.nextInt(6)])
                l.append(raw, off, n)
                off += n
            }
            assertEquals(raw.size.toLong(), l.bytesReceived)
            val w = l.finish()
            assertEquals(!nonFinite, w.finite)
            val got = FloatArray(3 * h * f).also { w.floats.duplicate().get(it) }
            for (i in got.indices) {
                val half = (raw[2 * i].toInt() and 0xFF) or ((raw[2 * i + 1].toInt() and 0xFF) shl 8)
                // The exact table, NaN payloads included.
                assertEquals("half $i", java.lang.Float.floatToRawIntBits(Fp16.toFloat(half)), java.lang.Float.floatToRawIntBits(got[i]))
            }
            w.release()
        }
    }

    @Test
    fun weightsTakeTwiceThePayloadAndAreFreedOnce() {
        val allocated = AtomicInteger()
        val freed = AtomicInteger()
        val counting = object : WeightAllocator {
            override fun allocate(size: Int): ByteBuffer = DirectAllocator.allocate(size).also { allocated.addAndGet(size) }
            override fun free(buffer: ByteBuffer) { freed.incrementAndGet(); DirectAllocator.free(buffer) }
        }
        val w = ExpertWeights.fromFp16("m", 64, 48, weightsBytes(64, 48, 1, false), counting)
        assertEquals(6L * 64 * 48, w.sizeBytes)
        assertEquals(2 * w.sizeBytes, w.memoryBytes)
        assertEquals(w.memoryBytes, allocated.get().toLong())
        assertTrue(w.acquire())
        w.release()
        assertEquals(0, freed.get())
        w.release()
        assertEquals(1, freed.get())

        val partial = ExpertLoader("p", 64, 48, counting)
        partial.append(ByteArray(101), 0, 101)
        partial.abandon()
        partial.abandon()
        assertEquals(2, freed.get())
        assertFalse(runCatching { partial.finish() }.isSuccess)
    }
}
