// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

/**
 * Arguments of an unattended run (the Android debug build's `ai.brahma.device.AUTOMATE` entry,
 * used on device farms): benchmark the kernel, serve a parent for some minutes, or both. Parsed
 * from string values so the same rules hold for `am start --es` and `--ei` extras. Error messages
 * never contain the link.
 */
data class AutomationArgs(
    val mode: Mode,
    /** The pairing link, if one was given; serving without one uses the stored pairing. */
    val link: String?,
    val minutes: Int,
    val budgetMb: Int?,
    val chargingOnly: Boolean,
    /** Connect to a parent outside the LAN/tailnet ranges (a farm phone reaching a cloud parent). */
    val allowPublic: Boolean,
    val shapes: List<BenchShape>,
    /** Kernel thread counts; 0 means every core. */
    val threads: List<Int>,
    val rows: List<Int>,
    val encodings: List<Int>,
    val benchCaseMs: Long,
    val statsSeconds: Int,
) {
    enum class Mode(val wire: String) {
        BENCH("bench"), SERVE("serve"), BENCH_THEN_SERVE("bench_then_serve");

        val bench: Boolean get() = this != SERVE
        val serve: Boolean get() = this != BENCH
    }

    /** Thread counts with 0 resolved to [cores], duplicates dropped, order kept. */
    fun threadCounts(cores: Int): List<Int> = threads.map { if (it == 0) cores else it }.map { it.coerceIn(1, 64) }.distinct()

    /** Appends every setting except the link to [into] (the `start` line). */
    fun describe(into: JsonLine = JsonLine()): JsonLine = into
        .put("mode", mode.wire)
        .put("has_link", link != null)
        .put("minutes", minutes)
        .put("budget_mb", budgetMb?.toLong() ?: -1L)
        .put("charging_only", chargingOnly)
        .put("allow_public", allowPublic)
        .put("shapes", shapes.joinToString(",") { it.name })
        .put("threads", threads.joinToString(",") { if (it == 0) "all" else it.toString() })
        .put("rows", rows.joinToString(","))
        .put("encodings", encodings.joinToString(",") { Encoding.name(it) })
        .put("bench_ms", benchCaseMs)
        .put("stats_s", statsSeconds)

    companion object {
        const val MAX_MINUTES = 720
        const val MIN_BUDGET_MB = 64
        const val MAX_BUDGET_MB = 16384

        /**
         * Reads the extras through [get] (null when absent). Throws [IllegalArgumentException]
         * with a message safe to log.
         */
        fun parse(get: (String) -> String?): AutomationArgs {
            fun str(k: String): String? = get(k)?.trim()?.takeIf { it.isNotEmpty() }
            fun int(k: String, default: Int, range: IntRange): Int {
                val s = str(k) ?: return default
                val v = s.toIntOrNull() ?: throw IllegalArgumentException("$k must be a whole number")
                if (v !in range) throw IllegalArgumentException("$k must be in ${range.first}..${range.last}")
                return v
            }
            fun bool(k: String, default: Boolean): Boolean = when (str(k)?.lowercase()) {
                null -> default
                "1", "true", "yes", "on" -> true
                "0", "false", "no", "off" -> false
                else -> throw IllegalArgumentException("$k must be true or false")
            }
            fun list(k: String, default: String): List<String> =
                (str(k) ?: default).split(',').map { it.trim() }.filter { it.isNotEmpty() }
                    .ifEmpty { throw IllegalArgumentException("$k is empty") }

            val modeText = (str("mode") ?: "bench_then_serve").lowercase()
            val mode = Mode.values().firstOrNull { it.wire == modeText }
                ?: throw IllegalArgumentException("mode must be bench, serve or bench_then_serve")
            val link = str("link")
            if (link != null) {
                Link.parse(link)           // validates; its messages never include the key
            }
            val budget = str("budget_mb")?.let {
                val v = it.toIntOrNull() ?: throw IllegalArgumentException("budget_mb must be a whole number")
                if (v !in MIN_BUDGET_MB..MAX_BUDGET_MB) throw IllegalArgumentException("budget_mb must be in $MIN_BUDGET_MB..$MAX_BUDGET_MB")
                v
            }
            val shapes = list("shapes", "granite,qwen").map {
                BenchShape.named(it) ?: throw IllegalArgumentException("unknown shape $it (granite, qwen)")
            }.distinct()
            val threads = list("threads", "1,all").map {
                if (it.lowercase() == "all") 0 else it.toIntOrNull()?.takeIf { n -> n in 1..64 }
                    ?: throw IllegalArgumentException("threads must be 1..64 or all")
            }.distinct()
            val rows = list("rows", "1,8,64").map {
                it.toIntOrNull()?.takeIf { n -> n in 1..1024 } ?: throw IllegalArgumentException("rows must be 1..1024")
            }.distinct()
            val encodings = list("encodings", "FP16,INT8").map { e ->
                Encoding.ALL.firstOrNull { Encoding.name(it).equals(e, ignoreCase = true) }
                    ?: throw IllegalArgumentException("unknown encoding $e (FP32, FP16, INT8, INT4)")
            }.distinct()
            return AutomationArgs(
                mode = mode,
                link = link,
                minutes = int("minutes", 5, 1..MAX_MINUTES),
                budgetMb = budget,
                chargingOnly = bool("charging_only", false),
                allowPublic = bool("allow_public", false),
                shapes = shapes,
                threads = threads,
                rows = rows,
                encodings = encodings,
                benchCaseMs = int("bench_ms", 1500, 100..60_000).toLong(),
                statsSeconds = int("stats_s", 10, 1..3600),
            )
        }
    }
}

/** What a serve line reports besides the client's counters. */
data class ServeEnv(
    val model: String,
    val charging: Boolean,
    /** Protocol thermal state, 0 nominal to 3 critical. */
    val thermal: Int,
    val thermalStatus: String,
    val budgetSetMb: Int,
    val availMemMb: Long,
)

object ServeReport {
    /**
     * One `BrahmaServe` line. [event] is `serve` (every few seconds; percentiles over that
     * interval) or `summary` (once at the end; percentiles over the whole run). Counters are
     * totals since the client was created.
     */
    fun line(event: String, elapsedMs: Long, s: AttachStats, window: Samples, env: ServeEnv): String = JsonLine()
        .put("event", event)
        .put("t_s", elapsedMs / 1000.0, 1)
        .put("model", env.model)
        .put("state", s.state.name.lowercase())
        .put("connected", s.state == AttachState.SERVING)
        .put("parent_node", s.parentNodeId)
        .put("sessions", s.sessions)
        .put("experts_held", s.expertsHeld)
        .put("experts_loaded", s.expertsLoaded)
        .put("experts_refused", s.expertsRefused)
        .put("held_mb", s.heldBytes shr 20)
        .put("calls", s.callsServed)
        .put("items_ok", s.itemsOk)
        .put("items_not_hosted", s.itemsNotHosted)
        .put("items_overloaded", s.itemsOverloaded)
        .put("calls_dropped", s.callsDropped)
        .put("fallbacks", s.fallbacks)
        .put("window_calls", window.count)
        .put("compute_ms_p50", window.percentile(50.0) / 1e6)
        .put("compute_ms_p95", window.percentile(95.0) / 1e6)
        .put("compute_ms_mean", s.meanComputeMs)
        .put("thermal", env.thermal)
        .put("thermal_status", env.thermalStatus)
        .put("charging", env.charging)
        .put("budget_mb", s.budgetBytes shr 20)
        .put("budget_set_mb", env.budgetSetMb)
        .put("avail_mem_mb", env.availMemMb)
        .toString()
}
