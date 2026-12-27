// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.math.BigDecimal
import java.math.RoundingMode
import java.util.Random

/**
 * One JSON object on one line, for logs a harness parses (logcat, files). Keys keep insertion
 * order; strings are escaped per RFC 8259; a non-finite double is written as null. Numbers are
 * formatted without the default locale, so a device set to German still writes `0.25`.
 */
class JsonLine {
    private val sb = StringBuilder("{")
    private var first = true

    private fun key(k: String): StringBuilder {
        if (!first) sb.append(',')
        first = false
        quote(sb, k)
        return sb.append(':')
    }

    fun put(k: String, v: String?): JsonLine = apply { if (v == null) key(k).append("null") else quote(key(k), v) }
    fun put(k: String, v: Int): JsonLine = apply { key(k).append(v) }
    fun put(k: String, v: Long): JsonLine = apply { key(k).append(v) }
    fun put(k: String, v: Boolean): JsonLine = apply { key(k).append(v) }

    /** [v] rounded half-even to [decimals] places, trailing zeros dropped. */
    fun put(k: String, v: Double, decimals: Int = 4): JsonLine = apply { key(k).append(number(v, decimals)) }

    override fun toString(): String = "$sb}"

    companion object {
        fun number(v: Double, decimals: Int): String {
            if (!v.isFinite()) return "null"
            val d = BigDecimal(v).setScale(decimals, RoundingMode.HALF_EVEN).stripTrailingZeros()
            return if (d.signum() == 0) "0" else d.toPlainString()
        }

        fun quote(sb: StringBuilder, s: String): StringBuilder {
            sb.append('"')
            for (c in s) {
                when (c) {
                    '"' -> sb.append("\\\"")
                    '\\' -> sb.append("\\\\")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    '\b' -> sb.append("\\b")
                    '\u000C' -> sb.append("\\f")
                    else -> if (c < ' ' || c == ' ' || c == ' ') {
                        sb.append("\\u").append(String.format(java.util.Locale.ROOT, "%04x", c.code))
                    } else {
                        sb.append(c)
                    }
                }
            }
            return sb.append('"')
        }
    }
}

/**
 * Durations in nanoseconds for percentiles. Keeps every sample up to [cap], then a uniform
 * reservoir of [cap] (Algorithm R, fixed seed), so memory stays bounded on long runs. Not
 * thread-safe; callers lock.
 */
class Samples(private val cap: Int = 1 shl 20) {
    private var data = LongArray(minOf(cap, 1024))
    private var size = 0
    private val random = Random(7)

    /** Samples offered, including those the reservoir dropped. */
    var count = 0L
        private set

    var sumNanos = 0L
        private set

    init {
        require(cap > 0)
    }

    fun add(nanos: Long) {
        count++
        sumNanos += nanos
        if (size < cap) {
            if (size == data.size) data = data.copyOf(minOf(cap, data.size * 2))
            data[size++] = nanos
        } else {
            val j = (random.nextDouble() * count).toLong()
            if (j < cap) data[j.toInt()] = nanos
        }
    }

    /** Nearest-rank percentile, [p] in 0..100; 0 when empty. */
    fun percentile(p: Double): Long {
        if (size == 0) return 0
        val sorted = data.copyOf(size).also { it.sort() }
        val rank = Math.ceil(p / 100.0 * size).toInt().coerceIn(1, size)
        return sorted[rank - 1]
    }

    fun meanNanos(): Double = if (count == 0L) 0.0 else sumNanos.toDouble() / count
}

/** An expert shape: hidden size H and expert FFN size F (gate [F,H], up [F,H], down [H,F]). */
data class BenchShape(val name: String, val hidden: Int, val ffn: Int) {
    /** Multiply-adds of one row through gate, up and down, times two. */
    fun flopsPerRow(): Double = 6.0 * hidden * ffn

    companion object {
        /** Granite 3.1 1B-A400M (docs/devices.md): 3.0 MiB FP16 per expert. */
        val GRANITE = BenchShape("granite", 1024, 512)

        /** Qwen1.5-MoE-A2.7B: 16.5 MiB FP16 per expert. */
        val QWEN = BenchShape("qwen", 2048, 1408)

        val KNOWN = listOf(GRANITE, QWEN)

        fun named(name: String): BenchShape? = KNOWN.firstOrNull { it.name == name.trim().lowercase() }
    }
}

data class BenchCase(val shape: BenchShape, val threads: Int, val rows: Int, val encoding: Int)

data class BenchResult(
    val case: BenchCase,
    val calls: Int,
    val p50Nanos: Long,
    val p95Nanos: Long,
    val meanNanos: Double,
) {
    /** Kernel arithmetic per second at the median call. */
    val gflops: Double get() = if (p50Nanos <= 0) 0.0 else case.shape.flopsPerRow() * case.rows / p50Nanos
}

/** What a benchmark line says about the machine. Nothing identifying beyond the model. */
data class BenchDevice(
    val model: String,
    val manufacturer: String,
    val soc: String,
    val abi: String,
    val sdk: Int,
    val cores: Int,
    val runtime: String,
)

/**
 * Times one expert call the way a device serves it: decode the rows from the wire encoding, run
 * the kernel (weights widened from FP16 to FP32 once, at load; FP32 accumulate), encode the result
 * in the same encoding. Each case
 * warms up, then runs for about [caseMs] (at least [minCalls], at most [maxCalls] calls).
 */
class ExpertBench(
    private val allocator: WeightAllocator = DirectAllocator,
    private val caseMs: Long = 1500,
    private val warmupMs: Long = 300,
    private val minCalls: Int = 5,
    private val maxCalls: Int = 5000,
    private val clock: () -> Long = System::nanoTime,
) {
    /** Runs every combination, shapes outermost; [onResult] gets each result as it finishes. */
    fun run(
        shapes: List<BenchShape>,
        threads: List<Int>,
        rows: List<Int>,
        encodings: List<Int>,
        onResult: (BenchResult) -> Unit,
    ) {
        for (shape in shapes) {
            val w = weights(shape)
            try {
                for (t in threads) {
                    KernelPool(t).use { pool ->
                        val kernel = ExpertKernel(pool)
                        for (n in rows) for (e in encodings) onResult(time(kernel, w, BenchCase(shape, pool.threads, n, e)))
                    }
                }
            } finally {
                w.release()
            }
        }
    }

    /** Random FP16 weights of [shape] (gaussian, sd 0.03, fixed seed), loaded as FP32 into [allocator]'s memory. */
    fun weights(shape: BenchShape): ExpertWeights {
        val count = 3 * shape.hidden * shape.ffn
        val rnd = Random(1)
        val raw = ByteArray(2 * count)
        for (i in 0 until count) {
            val bits = Fp16.fromFloat((rnd.nextGaussian() * 0.03).toFloat())
            raw[2 * i] = bits.toByte()
            raw[2 * i + 1] = (bits ushr 8).toByte()
        }
        return ExpertWeights.fromFp16("bench-${shape.name}", shape.hidden, shape.ffn, raw, allocator)
    }

    fun time(kernel: ExpertKernel, w: ExpertWeights, case: BenchCase): BenchResult {
        val n = case.rows
        val numel = n * w.hidden
        val rnd = Random(2L + n)
        val rows = FloatArray(numel) { rnd.nextGaussian().toFloat() }
        val wire = WireCodec.encode(rows, numel, case.encoding)
        val x = FloatArray(numel)
        val h = FloatArray(n * w.ffn)
        val y = FloatArray(numel)
        var sink = 0
        fun call() {
            WireCodec.decode(wire, case.encoding, numel, x)
            kernel.run(w, x, n, y, h)
            sink += WireCodec.encode(y, numel, case.encoding).size
        }
        val warmEnd = clock() + warmupMs * 1_000_000
        var warm = 0
        while (warm < 3 || (clock() < warmEnd && warm < maxCalls)) {
            call(); warm++
        }
        val samples = Samples()
        val end = clock() + caseMs * 1_000_000
        while (samples.count < minCalls || (clock() < end && samples.count < maxCalls)) {
            val t0 = clock()
            call()
            samples.add(clock() - t0)
        }
        if (sink == 42) println()       // keep the encode from being optimized away
        return BenchResult(case, samples.count.toInt(), samples.percentile(50.0), samples.percentile(95.0), samples.meanNanos())
    }

    companion object {
        /** One `BrahmaBench` line: device, case, and ms per call at p50 and p95. */
        fun line(d: BenchDevice, r: BenchResult): String = JsonLine()
            .put("event", "bench")
            .put("model", d.model)
            .put("manufacturer", d.manufacturer)
            .put("soc", d.soc)
            .put("abi", d.abi)
            .put("sdk", d.sdk)
            .put("cores", d.cores)
            .put("runtime", d.runtime)
            .put("threads", r.case.threads)
            .put("shape", r.case.shape.name)
            .put("hidden", r.case.shape.hidden)
            .put("ffn", r.case.shape.ffn)
            .put("rows", r.case.rows)
            .put("encoding", Encoding.name(r.case.encoding))
            .put("calls", r.calls)
            .put("ms_p50", r.p50Nanos / 1e6)
            .put("ms_p95", r.p95Nanos / 1e6)
            .put("ms_mean", r.meanNanos / 1e6)
            .put("ms_per_row_p50", r.p50Nanos / 1e6 / r.case.rows)
            .put("gflops", r.gflops, 3)
            .toString()
    }
}
