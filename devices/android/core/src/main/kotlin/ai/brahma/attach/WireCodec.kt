// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

/** Tensor encodings on the wire, same values as `brahma.attach.v1.Encoding` and the mesh. */
object Encoding {
    const val FP32 = 0
    const val FP16 = 1
    const val INT8 = 2
    const val INT4 = 3
    val ALL = intArrayOf(FP32, FP16, INT8, INT4)

    fun name(e: Int): String = when (e) {
        FP32 -> "FP32"; FP16 -> "FP16"; INT8 -> "INT8"; INT4 -> "INT4"; else -> "?$e"
    }
}

/**
 * The four wire encodings, byte-exact with `brahma/quant.py` (docs/attach-protocol.md, "Wire
 * encodings"). Little-endian throughout; INT8 and INT4 use groups of 64 with one FP16 scale each,
 * all scales first, the last group zero-padded.
 */
object WireCodec {
    const val GROUP = 64
    private val TINY = 1e-8f

    fun isKnown(encoding: Int): Boolean = encoding in 0..3

    /** Bytes of [numel] values in [encoding]. */
    fun size(numel: Int, encoding: Int): Long {
        val groups = (numel.toLong() + GROUP - 1) / GROUP
        return when (encoding) {
            Encoding.FP32 -> 4L * numel
            Encoding.FP16 -> 2L * numel
            Encoding.INT8 -> 2L * groups + groups * GROUP
            Encoding.INT4 -> 2L * groups + groups * GROUP / 2
            else -> throw IllegalArgumentException("unknown encoding $encoding")
        }
    }

    /** Encodes x[0 until numel]. */
    fun encode(x: FloatArray, numel: Int, encoding: Int): ByteArray {
        val out = ByteArray(size(numel, encoding).toInt())
        when (encoding) {
            Encoding.FP32 -> for (i in 0 until numel) putI32(out, 4 * i, java.lang.Float.floatToRawIntBits(x[i]))
            Encoding.FP16 -> for (i in 0 until numel) putI16(out, 2 * i, Fp16.fromFloat(x[i]))
            Encoding.INT8 -> encodeGroups(x, numel, out, 127f, -127, 127, false)
            Encoding.INT4 -> encodeGroups(x, numel, out, 7f, -8, 7, true)
            else -> throw IllegalArgumentException("unknown encoding $encoding")
        }
        return out
    }

    private fun encodeGroups(x: FloatArray, numel: Int, out: ByteArray, levels: Float, lo: Int, hi: Int, nibbles: Boolean) {
        val groups = (numel + GROUP - 1) / GROUP
        val body = 2 * groups
        for (g in 0 until groups) {
            val start = g * GROUP
            val end = minOf(start + GROUP, numel)
            var absmax = 0f
            for (i in start until end) {
                val a = Math.abs(x[i])
                if (a > absmax || a.isNaN()) absmax = a
            }
            // scale = f16(max(absmax / levels, 1e-8)); every step is FP32 as in numpy.
            val s32 = absmax / levels
            val scaleBits = Fp16.fromFloat(if (s32 > TINY || s32.isNaN()) s32 else TINY)
            putI16(out, 2 * g, scaleBits)
            val scale = Fp16.toFloat(scaleBits)
            for (k in 0 until GROUP) {
                val i = start + k
                val v = if (i < end) x[i] else 0f
                // A group whose FP16 scale is 0 quantizes to 0 (quant._ratio).
                var q = if (scale != 0f) rintClip(v / scale, lo, hi) else 0
                if (nibbles) {
                    q += 8
                    val idx = body + (start + k) / 2
                    if ((k and 1) == 0) out[idx] = q.toByte()
                    else out[idx] = (out[idx].toInt() or (q shl 4)).toByte()
                } else {
                    out[body + start + k] = q.toByte()
                }
            }
        }
    }

    /** clip(rint(v), lo, hi) with rint rounding half to even; NaN -> 0 so the bytes stay defined. */
    private fun rintClip(v: Float, lo: Int, hi: Int): Int {
        if (v.isNaN()) return 0
        val r = Math.rint(v.toDouble())
        return if (r < lo) lo else if (r > hi) hi else r.toInt()
    }

    /**
     * Decodes [numel] values into out[0 until numel]. [data] must be exactly [size] bytes; a
     * different length is a malformed tensor and throws [ProtocolException].
     */
    fun decode(data: ByteArray, encoding: Int, numel: Int, out: FloatArray) {
        if (!isKnown(encoding)) throw ProtocolException("unknown encoding $encoding")
        if (data.size.toLong() != size(numel, encoding)) {
            throw ProtocolException("${Encoding.name(encoding)} tensor of $numel values has ${data.size} bytes")
        }
        when (encoding) {
            Encoding.FP32 -> for (i in 0 until numel) out[i] = java.lang.Float.intBitsToFloat(getI32(data, 4 * i))
            Encoding.FP16 -> for (i in 0 until numel) out[i] = Fp16.toFloat(getI16(data, 2 * i))
            Encoding.INT8 -> {
                val groups = (numel + GROUP - 1) / GROUP
                val body = 2 * groups
                for (i in 0 until numel) {
                    val scale = Fp16.toFloat(getI16(data, 2 * (i / GROUP)))
                    out[i] = data[body + i].toFloat() * scale
                }
            }
            Encoding.INT4 -> {
                val groups = (numel + GROUP - 1) / GROUP
                val body = 2 * groups
                for (i in 0 until numel) {
                    val scale = Fp16.toFloat(getI16(data, 2 * (i / GROUP)))
                    val b = data[body + i / 2].toInt()
                    val nib = if ((i and 1) == 0) b and 0x0F else (b ushr 4) and 0x0F
                    out[i] = (nib - 8).toFloat() * scale
                }
            }
        }
    }

    internal fun putI16(b: ByteArray, off: Int, v: Int) {
        b[off] = v.toByte(); b[off + 1] = (v ushr 8).toByte()
    }

    internal fun putI32(b: ByteArray, off: Int, v: Int) {
        b[off] = v.toByte(); b[off + 1] = (v ushr 8).toByte(); b[off + 2] = (v ushr 16).toByte(); b[off + 3] = (v ushr 24).toByte()
    }

    internal fun getI16(b: ByteArray, off: Int): Int = (b[off].toInt() and 0xFF) or ((b[off + 1].toInt() and 0xFF) shl 8)

    internal fun getI32(b: ByteArray, off: Int): Int =
        (b[off].toInt() and 0xFF) or ((b[off + 1].toInt() and 0xFF) shl 8) or
            ((b[off + 2].toInt() and 0xFF) shl 16) or ((b[off + 3].toInt() and 0xFF) shl 24)
}
