// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

/**
 * IEEE 754 binary16 <-> binary32, bit-exact with numpy's `astype(np.float16)` (round to nearest,
 * ties to even; overflow to signed infinity; NaN stays NaN with its top payload bits).
 */
object Fp16 {
    /** 2^112: rebases a half's exponent field (bias 15) shifted into a float's (bias 127). */
    private val REBIAS = java.lang.Float.intBitsToFloat((112 + 127) shl 23)
    private val TWO_M24 = java.lang.Float.intBitsToFloat((127 - 24) shl 23)

    /** All 65,536 half values widened, so decoding is one array load. 256 KiB, built once. */
    private val TABLE = FloatArray(65536) { widen(it) }

    @JvmStatic
    fun toFloat(h: Short): Float = TABLE[h.toInt() and 0xFFFF]

    @JvmStatic
    fun toFloat(h: Int): Float = TABLE[h and 0xFFFF]

    /**
     * Widens [n] halves to floats without a table: sign and the low 15 bits are moved into float
     * position and rebased by one multiply. Exact for zeros, subnormals and normals; only valid when
     * no input is Inf or NaN (exponent field 31), which [hasNonFinite] checks once per expert.
     * Being branch- and table-free, the JIT can vectorize it.
     */
    @JvmStatic
    fun widenFinite(src: ShortArray, dst: FloatArray, n: Int) {
        for (i in 0 until n) {
            val h = src[i].toInt()
            dst[i] = java.lang.Float.intBitsToFloat(((h and 0x8000) shl 16) or ((h and 0x7FFF) shl 13)) * REBIAS
        }
    }

    /** Widens [n] halves through the table; correct for every value including Inf and NaN. */
    @JvmStatic
    fun widenAny(src: ShortArray, dst: FloatArray, n: Int) {
        val t = TABLE
        for (i in 0 until n) dst[i] = t[src[i].toInt() and 0xFFFF]
    }

    @JvmStatic
    fun isNonFinite(h: Int): Boolean = (h and 0x7C00) == 0x7C00

    private fun widen(h: Int): Float {
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val man = h and 0x3FF
        return when (exp) {
            0 -> {
                // zero or subnormal: man * 2^-24, exact in float
                val v = man.toFloat() * TWO_M24
                if (sign != 0) -v else v
            }
            31 -> java.lang.Float.intBitsToFloat(sign or 0x7F800000 or (man shl 13))
            else -> java.lang.Float.intBitsToFloat(sign or ((exp - 15 + 127) shl 23) or (man shl 13))
        }
    }

    /** float -> half bits (low 16 bits of the result), numpy's npy_floatbits_to_halfbits with ties to even. */
    @JvmStatic
    fun fromFloat(value: Float): Int = fromFloatBits(java.lang.Float.floatToRawIntBits(value))

    @JvmStatic
    fun fromFloatBits(f: Int): Int {
        val hSgn = (f ushr 16) and 0x8000
        val fExp = f and 0x7F800000
        // Overflow, Inf and NaN.
        if (fExp >= 0x47800000) {
            if (fExp == 0x7F800000) {
                val fSig = f and 0x007FFFFF
                if (fSig != 0) {
                    var ret = 0x7C00 + (fSig ushr 13)
                    if (ret == 0x7C00) ret++          // keep it a NaN
                    return hSgn + ret
                }
                return hSgn + 0x7C00
            }
            return hSgn + 0x7C00
        }
        // Underflow: subnormal half or signed zero.
        if (fExp <= 0x38000000) {
            if (fExp < 0x33000000) return hSgn
            val e = fExp ushr 23
            var fSig = 0x00800000 + (f and 0x007FFFFF)
            fSig = fSig ushr (113 - e)
            // Ties to even: the shift may drop up to 11 bits, so check them in the original too.
            if ((fSig and 0x3FFF) != 0x1000 || (f and 0x7FF) != 0) fSig += 0x1000
            return hSgn + (fSig ushr 13)
        }
        // Normal.
        val hExp = (fExp - 0x38000000) ushr 13
        var fSig = f and 0x007FFFFF
        if ((fSig and 0x3FFF) != 0x1000) fSig += 0x1000
        // A carry out of the significand bumps the exponent, up to Inf: the correct result.
        return hSgn + hExp + (fSig ushr 13)
    }
}
