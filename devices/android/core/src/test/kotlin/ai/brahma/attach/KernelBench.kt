// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.util.Random

/**
 * `./gradlew :core:bench`: ms per call for a Granite-sized expert (H=1024, F=512, 3 MiB of FP16
 * weights) at several row counts and thread counts, best of many runs after warm-up.
 *
 * `./gradlew :core:bench --args=lines`: the phones' benchmark instead (ExpertBench, the code the
 * debug app's AutomateActivity runs on a device farm): Granite, threads 1 and all, rows 1, 8 and
 * 64, FP16 on the wire, one `BrahmaBench` JSON line per case.
 */
fun main(args: Array<String>) {
    if ("lines" in args) return benchLines()
    val h = 1024
    val f = 512
    val rnd = Random(1)
    val raw = ByteArray(6 * h * f)
    for (i in 0 until 3 * h * f) {
        val bits = Fp16.fromFloat((rnd.nextGaussian() * 0.03).toFloat())
        raw[2 * i] = bits.toByte(); raw[2 * i + 1] = (bits ushr 8).toByte()
    }
    val w = ExpertWeights.fromFp16("bench", h, f, raw)
    val cores = Runtime.getRuntime().availableProcessors()
    println("JVM ${System.getProperty("java.vm.name")} ${System.getProperty("java.version")}, ${System.getProperty("os.arch")}, $cores cores")
    println("expert H=$h F=$f (${raw.size / 1024} KiB FP16, ${w.memoryBytes / 1024} KiB as FP32)")
    for (threads in listOf(1, 4, cores).distinct()) {
        KernelPool(threads).use { pool ->
            val k = ExpertKernel(pool)
            for (n in intArrayOf(1, 8, 64)) {
                val x = FloatArray(n * h) { rnd.nextGaussian().toFloat() }
                val y = FloatArray(n * h)
                val hs = FloatArray(n * f)
                val reps = if (n == 64) 40 else 400
                repeat(reps) { k.run(w, x, n, y, hs) }       // warm-up / JIT
                var best = Long.MAX_VALUE
                var total = 0L
                repeat(reps) {
                    val t0 = System.nanoTime()
                    k.run(w, x, n, y, hs)
                    val dt = System.nanoTime() - t0
                    best = minOf(best, dt); total += dt
                }
                val gflops = 6.0 * h * f * n / best
                println("threads=%2d rows=%3d  best %.3f ms/call (%.4f ms/row), mean %.3f ms/call, %.1f GFLOP/s"
                    .format(threads, n, best / 1e6, best / 1e6 / n, total / 1e6 / reps, gflops))
            }
        }
    }
    w.release()
}

private fun benchLines() {
    val cores = Runtime.getRuntime().availableProcessors()
    val device = BenchDevice(
        "${System.getProperty("os.name")} ${System.getProperty("os.arch")}", "jvm", "", System.getProperty("os.arch"), 0, cores,
        "${System.getProperty("java.vm.name")} ${System.getProperty("java.version")}",
    )
    ExpertBench().run(listOf(BenchShape.GRANITE), listOf(1, cores), listOf(1, 8, 64), listOf(Encoding.FP16)) { r ->
        println(ExpertBench.line(device, r))
    }
}
