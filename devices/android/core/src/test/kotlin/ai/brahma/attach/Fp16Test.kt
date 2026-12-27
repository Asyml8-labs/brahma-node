// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.math.BigDecimal
import java.util.Random

class Fp16Test {
    @Test
    fun knownValues() {
        val cases = mapOf(
            0f to 0x0000, -0f to 0x8000, 1f to 0x3C00, -2f to 0xC000, 65504f to 0x7BFF, 65520f to 0x7C00,
            Float.POSITIVE_INFINITY to 0x7C00, Float.NEGATIVE_INFINITY to 0xFC00, 6.1035156E-5f to 0x0400,
            5.9604645E-8f to 0x0001, 2.9802322E-8f to 0x0000, 2.9802326E-8f to 0x0001, 0.1f to 0x2E66, 1e-8f to 0x0000,
        )
        for ((f, h) in cases) assertEquals("fromFloat($f)", h, Fp16.fromFloat(f))
        assertTrue(Fp16.toFloat(Fp16.fromFloat(Float.NaN)).isNaN())
    }

    @Test
    fun everyHalfRoundTripsAndWideningPathsAgree() {
        val src = ShortArray(65536) { it.toShort() }
        val viaTable = FloatArray(65536)
        val viaBits = FloatArray(65536)
        Fp16.widenAny(src, viaTable, 65536)
        Fp16.widenFinite(src, viaBits, 65536)
        for (h in 0 until 65536) {
            val f = viaTable[h]
            if (Fp16.isNonFinite(h)) {
                assertTrue(f.isInfinite() || f.isNaN())
                if (f.isNaN()) assertEquals(h, Fp16.fromFloat(f)) else assertEquals(h, Fp16.fromFloat(f))
                continue
            }
            assertEquals("half $h", h, Fp16.fromFloat(f))
            assertEquals("half $h widened two ways", java.lang.Float.floatToRawIntBits(f), java.lang.Float.floatToRawIntBits(viaBits[h]))
        }
    }

    /** Ties to even and correct rounding against exact decimal arithmetic on random and boundary floats. */
    @Test
    fun roundsToNearestEven() {
        val rnd = Random(42)
        val finite = (0 until 65536).filter { !Fp16.isNonFinite(it) }
        repeat(200_000) {
            val bits = when (it % 4) {
                0 -> rnd.nextInt()
                1 -> { // exact midpoint between two adjacent halves
                    val h = finite[rnd.nextInt(finite.size - 1)] and 0x7FFE
                    val a = Fp16.toFloat(h).toDouble(); val b = Fp16.toFloat(h + 1).toDouble()
                    java.lang.Float.floatToRawIntBits(((a + b) / 2).toFloat())
                }
                2 -> java.lang.Float.floatToRawIntBits((rnd.nextGaussian() * 1e-5).toFloat())
                else -> java.lang.Float.floatToRawIntBits((rnd.nextGaussian() * 70000).toFloat())
            }
            val f = java.lang.Float.intBitsToFloat(bits)
            if (f.isNaN()) return@repeat
            assertEquals("float $f", reference(f), Fp16.fromFloat(f))
        }
    }

    /** Exact correctly-rounded conversion by brute force over the two neighbouring halves. */
    private fun reference(f: Float): Int {
        val sign = if (java.lang.Float.floatToRawIntBits(f) < 0) 0x8000 else 0
        val a = Math.abs(f)
        if (a.isInfinite()) return sign or 0x7C00
        val x = BigDecimal(a.toDouble())
        // Largest finite half 65504; halves above 65520 overflow (65520 is the midpoint to 2^16, ties to even -> Inf).
        if (x >= BigDecimal(65520)) return sign or 0x7C00
        var lo = 0
        var hi = 0x7BFF
        while (lo < hi) { // largest h with value(h) <= x
            val mid = (lo + hi + 1) / 2
            if (BigDecimal(Fp16.toFloat(mid).toDouble()) <= x) lo = mid else hi = mid - 1
        }
        val down = lo
        if (BigDecimal(Fp16.toFloat(down).toDouble()).compareTo(x) == 0 || down == 0x7BFF && x <= BigDecimal(65504)) return sign or down
        val up = down + 1
        val dLo = x.subtract(BigDecimal(Fp16.toFloat(down).toDouble()))
        val dHi = (if (up == 0x7C00) BigDecimal(65536) else BigDecimal(Fp16.toFloat(up).toDouble())).subtract(x)
        val pick = when (dLo.compareTo(dHi)) {
            -1 -> down
            1 -> up
            else -> if (down and 1 == 0) down else up
        }
        return sign or pick
    }
}
