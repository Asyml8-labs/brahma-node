// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import com.google.gson.JsonParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.Locale

/** The device-farm automation: JSON lines, percentiles, extras parsing and the bench itself. */
class AutomationTest {
    private val link = Link("10.0.0.5", 47180, "d-abc", ByteArray(32) { it.toByte() }, 7, "mac").url()

    private fun args(vararg kv: Pair<String, String>): AutomationArgs {
        val m = kv.toMap()
        return AutomationArgs.parse { m[it] }
    }

    private fun parseError(vararg kv: Pair<String, String>): String {
        try {
            args(*kv)
        } catch (e: IllegalArgumentException) {
            return e.message ?: ""
        }
        fail("expected an error for ${kv.toList()}")
        throw AssertionError()
    }

    @Test
    fun jsonLineEscapesAndFormats() {
        val s = JsonLine()
            .put("s", "a\"b\\c\nd\te\u0001\u2028")
            .put("i", 3)
            .put("l", -4L)
            .put("b", true)
            .put("n", null as String?)
            .put("d", 0.123456789)
            .put("d2", 2.5, 0)
            .put("z", 0.0)
            .put("inf", Double.POSITIVE_INFINITY)
            .put("nan", Double.NaN)
            .put("big", 1234567.0)
            .toString()
        assertEquals(
            "{\"s\":\"a\\\"b\\\\c\\nd\\te\\u0001\\u2028\",\"i\":3,\"l\":-4,\"b\":true,\"n\":null,\"d\":0.1235," +
                "\"d2\":2,\"z\":0,\"inf\":null,\"nan\":null,\"big\":1234567}",
            s,
        )
        val o = JsonParser.parseString(s).asJsonObject
        assertEquals("a\"b\\c\nd\te\u0001\u2028", o["s"].asString)
        assertTrue(o["n"].isJsonNull)
        assertEquals("{}", JsonLine().toString())
    }

    @Test
    fun jsonNumbersIgnoreTheDefaultLocale() {
        val old = Locale.getDefault()
        try {
            Locale.setDefault(Locale.GERMANY)
            assertEquals("{\"x\":0.25}", JsonLine().put("x", 0.25).toString())
            assertEquals("{\"s\":\"\\u001f\"}", JsonLine().put("s", "\u001f").toString())
        } finally {
            Locale.setDefault(old)
        }
    }

    @Test
    fun percentilesAreNearestRank() {
        val s = Samples()
        assertEquals(0L, s.percentile(50.0))
        for (v in 1..100) s.add(v.toLong())
        assertEquals(50L, s.percentile(50.0))
        assertEquals(95L, s.percentile(95.0))
        assertEquals(1L, s.percentile(0.0))
        assertEquals(100L, s.percentile(100.0))
        assertEquals(50.5, s.meanNanos(), 1e-9)
        val one = Samples().apply { add(9) }
        assertEquals(9L, one.percentile(50.0))
        assertEquals(9L, one.percentile(95.0))
    }

    @Test
    fun reservoirStaysBoundedAndRepresentative() {
        val s = Samples(cap = 1000)
        for (v in 0 until 100_000) s.add(v.toLong())
        assertEquals(100_000L, s.count)
        val p50 = s.percentile(50.0)
        assertTrue("p50 $p50", p50 in 40_000L..60_000L)
        assertEquals(49_999.5, s.meanNanos(), 1e-6)       // mean counts every sample
    }

    @Test
    fun defaults() {
        val a = args()
        assertEquals(AutomationArgs.Mode.BENCH_THEN_SERVE, a.mode)
        assertNull(a.link)
        assertEquals(5, a.minutes)
        assertNull(a.budgetMb)
        assertFalse(a.chargingOnly)
        assertFalse(a.allowPublic)
        assertEquals(listOf(BenchShape.GRANITE, BenchShape.QWEN), a.shapes)
        assertEquals(listOf(1, 0), a.threads)
        assertEquals(listOf(1, 8, 64), a.rows)
        assertEquals(listOf(Encoding.FP16, Encoding.INT8), a.encodings)
        assertEquals(1500L, a.benchCaseMs)
        assertEquals(10, a.statsSeconds)
        assertEquals(listOf(1, 8), a.threadCounts(8))
        assertEquals(listOf(1), a.threadCounts(1))
        assertEquals(1024, BenchShape.GRANITE.hidden)
        assertEquals(512, BenchShape.GRANITE.ffn)
    }

    @Test
    fun parsesEveryExtra() {
        val a = args(
            "mode" to " SERVE ", "link" to link, "minutes" to "30", "budget_mb" to "2048", "charging_only" to "true",
            "allow_public" to "1", "shapes" to "granite", "threads" to "1,4,all,4", "rows" to "1,16",
            "encodings" to "fp32,int4", "bench_ms" to "200", "stats_s" to "5",
        )
        assertEquals(AutomationArgs.Mode.SERVE, a.mode)
        assertFalse(a.mode.bench)
        assertTrue(a.mode.serve)
        assertEquals(link, a.link)
        assertEquals(30, a.minutes)
        assertEquals(2048, a.budgetMb)
        assertTrue(a.chargingOnly)
        assertTrue(a.allowPublic)
        assertEquals(listOf(BenchShape.GRANITE), a.shapes)
        assertEquals(listOf(1, 4, 0), a.threads)
        assertEquals(listOf(1, 4, 12), a.threadCounts(12))
        assertEquals(listOf(1, 4), a.threadCounts(4))
        assertEquals(listOf(1, 16), a.rows)
        assertEquals(listOf(Encoding.FP32, Encoding.INT4), a.encodings)
        assertEquals(200L, a.benchCaseMs)
        assertEquals(5, a.statsSeconds)
        assertTrue(AutomationArgs.Mode.BENCH.bench)
        assertFalse(AutomationArgs.Mode.BENCH.serve)
        assertTrue(AutomationArgs.Mode.BENCH_THEN_SERVE.bench && AutomationArgs.Mode.BENCH_THEN_SERVE.serve)
        // Blank extras count as absent.
        assertEquals(5, args("minutes" to "  ", "link" to "").minutes)
    }

    @Test
    fun rejectsBadExtrasWithoutEchoingTheLink() {
        assertTrue(parseError("mode" to "train").contains("mode"))
        assertTrue(parseError("minutes" to "0").contains("minutes"))
        assertTrue(parseError("minutes" to "721").contains("minutes"))
        assertTrue(parseError("minutes" to "ten").contains("minutes"))
        assertTrue(parseError("budget_mb" to "1").contains("budget_mb"))
        assertTrue(parseError("charging_only" to "maybe").contains("charging_only"))
        assertTrue(parseError("shapes" to "llama").contains("shape"))
        assertTrue(parseError("threads" to "0").contains("threads"))
        assertTrue(parseError("rows" to "0").contains("rows"))
        assertTrue(parseError("encodings" to "BF16").contains("encoding"))
        assertTrue(parseError("shapes" to ",").contains("shapes"))
        val key = link.substringAfter("key=").substringBefore('&')
        for (bad in listOf(link.replace("key=", "key=x"), link.replace("brahma-attach", "http"), "$link%zz")) {
            val msg = parseError("link" to bad)
            assertFalse("link leaked: $msg", msg.contains(key))
        }
    }

    @Test
    fun describeLeavesTheLinkOut() {
        val a = args("link" to link, "budget_mb" to "512")
        val s = a.describe(JsonLine().put("event", "start")).toString()
        assertFalse(s.contains("key"))
        assertFalse(s.contains("brahma-attach"))
        val o = JsonParser.parseString(s).asJsonObject
        assertEquals("event", o.keySet().first())
        assertTrue(o["has_link"].asBoolean)
        assertEquals("bench_then_serve", o["mode"].asString)
        assertEquals(512, o["budget_mb"].asInt)
        assertEquals("1,all", o["threads"].asString)
        assertEquals("FP16,INT8", o["encodings"].asString)
        assertEquals(-1, args().describe().toString().let { JsonParser.parseString(it).asJsonObject["budget_mb"].asInt })
    }

    @Test
    fun benchTimesEveryCaseAndWritesItsLine() {
        val tiny = BenchShape("tiny", 64, 32)
        val results = ArrayList<BenchResult>()
        ExpertBench(caseMs = 20, warmupMs = 5, minCalls = 3, maxCalls = 50)
            .run(listOf(tiny), listOf(1, 2), listOf(1, 4), listOf(Encoding.FP16, Encoding.INT8)) { results.add(it) }
        assertEquals(8, results.size)
        assertEquals(listOf(1, 1, 1, 1, 2, 2, 2, 2), results.map { it.case.threads })
        for (r in results) {
            assertTrue(r.calls in 3..50)
            assertTrue(r.p50Nanos > 0 && r.p95Nanos >= r.p50Nanos)
            assertTrue(r.gflops > 0)
        }
        val d = BenchDevice("SM-S931U", "samsung", "SM8750", "arm64-v8a", 35, 8, "ART 2.1.0")
        val o = JsonParser.parseString(ExpertBench.line(d, results[1])).asJsonObject
        assertEquals(
            listOf(
                "event", "model", "manufacturer", "soc", "abi", "sdk", "cores", "runtime", "threads", "shape", "hidden", "ffn",
                "rows", "encoding", "calls", "ms_p50", "ms_p95", "ms_mean", "ms_per_row_p50", "gflops",
            ),
            o.keySet().toList(),
        )
        assertEquals("bench", o["event"].asString)
        assertEquals("SM8750", o["soc"].asString)
        assertEquals("INT8", o["encoding"].asString)
        assertEquals(1, o["rows"].asInt)
        assertEquals(64, o["hidden"].asInt)
    }

    @Test
    fun benchGflopsUsesTheMedian() {
        val r = BenchResult(BenchCase(BenchShape.GRANITE, 1, 8, Encoding.FP16), 10, 2_000_000, 3_000_000, 2_100_000.0)
        assertEquals(6.0 * 1024 * 512 * 8 / 2_000_000, r.gflops, 1e-9)
        val o = JsonParser.parseString(ExpertBench.line(BenchDevice("m", "x", "s", "a", 34, 4, "r"), r)).asJsonObject
        assertEquals(2.0, o["ms_p50"].asDouble, 0.0)
        assertEquals(3.0, o["ms_p95"].asDouble, 0.0)
        assertEquals(0.25, o["ms_per_row_p50"].asDouble, 0.0)
        assertEquals(12.583, o["gflops"].asDouble, 0.0)
    }

    @Test
    fun serveLineFields() {
        val st = AttachStats(
            AttachState.SERVING, "", 3, 12, 36L shl 20, 900L shl 20, 1000, 4000, 5, 6, 7, 1.25, 2, 12, 1,
        )
        val w = Samples().apply { for (v in 1..20) add(v * 100_000L) }
        val line = ServeReport.line("serve", 12_345, st, w, ServeEnv("Pixel 9", true, 1, "light", 1024, 3500))
        val o = JsonParser.parseString(line).asJsonObject
        assertEquals(
            listOf(
                "event", "t_s", "model", "state", "connected", "parent_node", "sessions", "experts_held", "experts_loaded",
                "experts_refused", "held_mb", "calls", "items_ok", "items_not_hosted", "items_overloaded", "calls_dropped",
                "fallbacks", "window_calls", "compute_ms_p50", "compute_ms_p95", "compute_ms_mean", "thermal",
                "thermal_status", "charging", "budget_mb", "budget_set_mb", "avail_mem_mb",
            ),
            o.keySet().toList(),
        )
        assertEquals(12.3, o["t_s"].asDouble, 0.0)
        assertTrue(o["connected"].asBoolean)
        assertEquals(36, o["held_mb"].asInt)
        assertEquals(18, o["fallbacks"].asInt)
        assertEquals(20, o["window_calls"].asInt)
        assertEquals(1.0, o["compute_ms_p50"].asDouble, 0.0)
        assertEquals(1.9, o["compute_ms_p95"].asDouble, 0.0)
        assertEquals(900, o["budget_mb"].asInt)
        assertEquals("light", o["thermal_status"].asString)
        val idle = ServeReport.line("summary", 0, st.copy(state = AttachState.BACKOFF), Samples(), ServeEnv("m", false, 0, "none", 64, 1))
        val io = JsonParser.parseString(idle).asJsonObject
        assertFalse(io["connected"].asBoolean)
        assertEquals("backoff", io["state"].asString)
        assertEquals(0.0, io["compute_ms_p95"].asDouble, 0.0)
    }
}
