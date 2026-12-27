// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.net.InetAddress
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The device session against an in-process parent that follows the spec. */
class SessionTest {
    private val deviceId = "d-0123456789ab"
    private val key = AttachCrypto.deviceKey("test-mesh-key", deviceId)
    private lateinit var server: MockWebServer
    private val clients = ArrayList<AttachClient>()
    private val log = java.util.Collections.synchronizedList(ArrayList<String>())

    private val kj = Fixtures.json("kernel.json")
    private val raw = Fixtures.bytes("kernel.raw")
    private val hidden = kj["hidden"].asInt
    private val ffn = kj["ffn"].asInt
    private val rows = kj["rows"].asInt
    private val sha = MessageDigest.getInstance("SHA-256").digest(raw)

    class TestEnv : DeviceEnv {
        override val platform = "jvm-test"
        override val appVersion = "0.1.0"
        override val deviceModel = "fake"
        @Volatile override var maxInflight = 4
        /** Memory for weights; the device advertises half, in FP16 payload bytes. */
        @Volatile var budget = 2L shl 20
        @Volatile var charging = true
        @Volatile var thermalState = 0
        override fun budgetBytes(heldBytes: Long) = budget
        override fun charging() = charging
        override fun thermal() = thermalState
    }

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start(InetAddress.getByName("127.0.0.1"), 0)
    }

    @After
    fun tearDown() {
        for (c in clients) c.close()
        server.shutdown()
    }

    private fun parent(badProof: Boolean = false, refuse: String? = null): FakeParent {
        val p = FakeParent(key, deviceId, badProof = badProof, refuseWith = refuse)
        server.enqueue(MockResponse().withWebSocketUpgrade(p))
        return p
    }

    private fun client(env: TestEnv, config: AttachConfig? = null): AttachClient {
        val link = Link("127.0.0.1", server.port, deviceId, key, 3, "test")
        val c = AttachClient(link, env, DirectAllocator, config ?: AttachConfig(
            kernelThreads = 4, backoffMinMs = 50, backoffMaxMs = 200, log = { log.add(it) },
        ))
        clients.add(c)
        return c
    }

    private fun awaitState(c: AttachClient, s: AttachState, timeoutMs: Long = 5_000) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (c.stats().state != s) {
            if (System.currentTimeMillis() > deadline) throw AssertionError("state ${c.stats().state}, wanted $s; log $log")
            Thread.sleep(10)
        }
    }

    private fun relL2(a: FloatArray, ref: FloatArray): Double {
        var num = 0.0; var den = 0.0
        for (i in ref.indices) { val d = a[i].toDouble() - ref[i]; num += d * d; den += ref[i].toDouble() * ref[i] }
        return Math.sqrt(num / den)
    }

    @Test
    fun handshakeAssignCallReleaseGoodbye() {
        val p = parent()
        val env = TestEnv()
        val c = client(env)
        c.start()

        val caps = p.next(Capabilities::class.java)
        val h = p.hello!!
        assertEquals("jvm-test", h.platform)
        assertTrue(p.proofOk)
        assertEquals(listOf(0, 1, 2, 3), caps.encodings.toList())
        // 2 MiB of memory: half of it in FP16 payload bytes, since each is held as FP32.
        assertEquals(1L shl 20, caps.memoryBudgetBytes)
        assertEquals(4, caps.cores)
        assertEquals(4, caps.maxInflight)
        assertTrue(caps.charging)
        awaitState(c, AttachState.SERVING)
        assertEquals(3L, c.stats().parentNodeId)

        // One good expert, one with a wrong digest, one over budget (whose chunks must be swallowed).
        p.sendExpert("L3.E7", raw, hidden, ffn, sha)
        p.sendExpert("L0.E0", raw, hidden, ffn, ByteArray(32))
        val big = ExpertSpec("L1.E1", 1024, 512, 6L * 1024 * 512, ByteArray(32))
        p.send(Assign(listOf(big)))
        p.send(WeightChunk("L1.E1", 0, ByteArray(1024), false))
        p.send(WeightChunk("L1.E1", 1024, ByteArray(1024), true))

        val loaded = (0 until 3).map { p.next(Loaded::class.java) }.associateBy { it.expertId }
        assertTrue(loaded.getValue("L3.E7").ok)
        assertEquals("sha256 mismatch", loaded.getValue("L0.E0").error)
        assertEquals("over budget", loaded.getValue("L1.E1").error)
        assertEquals(1, c.stats().expertsHeld)
        assertEquals(2L * raw.size, c.stats().heldBytes)
        assertEquals(2L shl 20, c.stats().budgetBytes)

        // One call with all four encodings and one expert the device does not hold.
        val names = listOf("FP32", "FP16", "INT8", "INT4")
        val items = names.map { n ->
            Item("L3.E7", Tensor(Fixtures.hex(kj["calls"].asJsonObject[n].asJsonObject["request"].asString), names.indexOf(n), intArrayOf(rows, hidden)))
        } + Item("L9.E9", Tensor(ByteArray(4 * hidden), Encoding.FP32, intArrayOf(1, hidden)))
        val callId = (1L shl 40) + 5
        p.send(Call(callId, items))
        val r = p.next(Result::class.java)
        assertEquals(callId, r.callId)
        assertEquals(5, r.items.size)
        val bounds = kj["tolerance"].asJsonObject["rel_l2_decoded"].asJsonObject
        for ((i, n) in names.withIndex()) {
            val it = r.items[i]
            assertEquals("L3.E7", it.expertId)
            assertEquals(Status.OK, it.status)
            val out = it.output!!
            assertEquals(i, out.encoding)
            assertArrayEquals(intArrayOf(rows, hidden), out.shape)
            val dec = FloatArray(rows * hidden).also { d -> WireCodec.decode(out.data, out.encoding, rows * hidden, d) }
            // As brahma/verify.py: against the reference sent through the same encoding.
            val call = kj["calls"].asJsonObject[n].asJsonObject
            val ref = if (i == Encoding.FP32) Fixtures.f32(call["reference_f32"].asString)
            else FloatArray(rows * hidden).also { d -> WireCodec.decode(Fixtures.hex(call["response"].asString), i, rows * hidden, d) }
            assertTrue("$n rel L2", relL2(dec, ref) <= bounds[n].asDouble)
        }
        assertEquals(Status.NOT_HOSTED, r.items[4].status)
        assertNull(r.items[4].output)
        assertTrue(r.computeMs >= 0f)

        // Release drops it: the next call is NOT_HOSTED.
        p.send(Release(listOf("L3.E7")))
        p.send(Call(7, listOf(items[0])))
        assertEquals(Status.NOT_HOSTED, p.next(Result::class.java).items[0].status)
        assertEquals(0, c.stats().expertsHeld)

        val st = c.stats()
        assertEquals(2L, st.callsServed)
        assertEquals(4L, st.itemsOk)
        assertEquals(2L, st.itemsNotHosted)
        assertEquals(2L, st.fallbacks)
        assertEquals(1L, st.expertsLoaded)
        assertEquals(2L, st.expertsRefused)

        c.stop()
        assertEquals("stopped", p.next(Goodbye::class.java).reason)
        p.awaitEvent("clos")
        assertEquals(AttachState.STOPPED, c.stats().state)
        assertTrue("no rows or keys in the log", log.none { it.contains(Fixtures.toHex(key)) })
    }

    @Test
    fun onComputedReportsEachAnsweredCall() {
        val p = parent()
        val seen = java.util.concurrent.CopyOnWriteArrayList<Pair<Long, Int>>()
        val c = client(TestEnv(), AttachConfig(kernelThreads = 2, onComputed = { nanos, items -> seen.add(nanos to items) }))
        c.start()
        p.next(Capabilities::class.java)
        p.sendExpert("L3.E7", raw, hidden, ffn, sha)
        assertTrue(p.next(Loaded::class.java).ok)
        val req = Fixtures.hex(kj["calls"].asJsonObject["FP16"].asJsonObject["request"].asString)
        val item = Item("L3.E7", Tensor(req, Encoding.FP16, intArrayOf(rows, hidden)))
        p.send(Call(11, listOf(item, item)))
        assertEquals(11L, p.next(Result::class.java).callId)
        val deadline = System.currentTimeMillis() + 2_000
        while (seen.isEmpty() && System.currentTimeMillis() < deadline) Thread.sleep(5)
        assertEquals(1, seen.size)
        assertEquals(2, seen[0].second)
        assertTrue(seen[0].first > 0)
    }

    @Test
    fun heartbeatsWhenIdle() {
        val p = parent()
        val c = client(TestEnv(), AttachConfig(heartbeatMs = 200, kernelThreads = 1))
        c.start()
        p.next(Capabilities::class.java)
        val t0 = System.nanoTime()
        val m = p.received.poll(2, TimeUnit.SECONDS)
        assertTrue("expected a heartbeat, got $m", m is Heartbeat)
        assertTrue((System.nanoTime() - t0) / 1e6 < 1500)
        assertTrue((m as Heartbeat).charging)
    }

    @Test
    fun closesWhenParentIsSilentAndReconnects() {
        val p1 = parent()
        val p2 = parent()
        val c = client(TestEnv(), AttachConfig(idleCloseMs = 600, heartbeatMs = 100, backoffMinMs = 50, backoffMaxMs = 100, kernelThreads = 1, log = { log.add(it) }))
        c.start()
        p1.next(Capabilities::class.java)
        p1.awaitEvent(listOf("clos", "failure"), 3_000)   // the device dropped a silent parent
        p2.next(Capabilities::class.java, 5_000)
        awaitState(c, AttachState.SERVING)
        assertEquals(2L, c.stats().sessions)
    }

    @Test
    fun wrongParentProofClosesWithoutAProof() {
        val p = parent(badProof = true)
        val c = client(TestEnv())
        c.start()
        p.awaitEvent("clos")
        assertTrue(!p.proofOk)
        assertTrue(p.received.isEmpty())
        assertTrue(log.any { it.contains("parent proof does not verify") })
    }

    @Test
    fun tamperedFrameCloses() {
        val p = parent()
        val c = client(TestEnv())
        c.start()
        p.next(Capabilities::class.java)
        p.sendTampered(Heartbeat(1, false, 0))
        p.awaitEvent("clos")
        assertTrue(log.any { it.contains("bad frame tag") })
    }

    @Test
    fun clearFrameAfterHandshakeCloses() {
        val p = parent()
        val c = client(TestEnv())
        c.start()
        p.next(Capabilities::class.java)
        p.send(Heartbeat(1, false, 0))           // a sealed frame first: the session is established
        Thread.sleep(100)
        p.sendRaw(AttachCrypto.clear(ErrorMsg("injected")))
        p.awaitEvent("clos")
        assertTrue(log.toString(), log.any { it.contains("closing: short frame") || it.contains("closing: sequence") })
    }

    @Test
    fun refusedAtHandshake() {
        parent(refuse = "revoked")
        val c = client(TestEnv())
        c.start()
        awaitState(c, AttachState.BACKOFF)
        assertTrue(c.stats().detail.contains("revoked"))
    }

    @Test
    fun overloadedBeyondMaxInflight() {
        val p = parent()
        val gate = CountDownLatch(1)
        val env = TestEnv().also { it.maxInflight = 1 }
        val c = client(env, AttachConfig(kernelThreads = 2, beforeCompute = { gate.await(5, TimeUnit.SECONDS) }))
        c.start()
        assertEquals(1, p.next(Capabilities::class.java).maxInflight)
        p.sendExpert("L3.E7", raw, hidden, ffn, sha)
        assertTrue(p.next(Loaded::class.java).ok)
        val req = Tensor(Fixtures.hex(kj["calls"].asJsonObject["FP16"].asJsonObject["request"].asString), Encoding.FP16, intArrayOf(rows, hidden))
        p.send(Call(1, listOf(Item("L3.E7", req))))
        Thread.sleep(100)
        p.send(Call(2, listOf(Item("L3.E7", req))))
        val second = p.next(Result::class.java)
        assertEquals(2L, second.callId)
        assertEquals(Status.OVERLOADED, second.items[0].status)
        gate.countDown()
        val first = p.next(Result::class.java)
        assertEquals(1L, first.callId)
        assertEquals(Status.OK, first.items[0].status)
        assertEquals(1L, c.stats().itemsOverloaded)
    }

    @Test
    fun thermalBacksOffAndRecovers() {
        val p1 = parent()
        val p2 = parent()
        val env = TestEnv()
        val c = client(env)
        c.start()
        p1.next(Capabilities::class.java)
        env.thermalState = 2
        c.capabilitiesChanged()
        val hot = p1.next(Capabilities::class.java)
        assertEquals(2, hot.thermal)
        assertEquals(1, hot.maxInflight)
        env.thermalState = 3
        c.capabilitiesChanged()
        assertEquals(AttachClient.THERMAL, p1.next(Goodbye::class.java).reason)
        awaitState(c, AttachState.PAUSED)
        env.thermalState = 0
        c.capabilitiesChanged()
        assertEquals(0, p2.next(Capabilities::class.java).thermal)
        awaitState(c, AttachState.SERVING)
    }

    @Test
    fun malformedCallClosesTheConnection() {
        val p = parent()
        val c = client(TestEnv())
        c.start()
        p.next(Capabilities::class.java)
        p.sendExpert("L3.E7", raw, hidden, ffn, sha)
        assertTrue(p.next(Loaded::class.java).ok)
        p.send(Call(1, listOf(Item("L3.E7", Tensor(ByteArray(10), Encoding.FP32, intArrayOf(1, hidden))))))
        assertTrue(p.next(ErrorMsg::class.java).message.contains("bytes"))
        p.awaitEvent("clos")
    }

    @Test
    fun publicParentIsRefusedUpFront() {
        val link = Link("8.8.8.8", 47180, deviceId, key)
        try {
            AttachClient(link, TestEnv()).close()
            throw AssertionError("expected a refusal")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("not a LAN"))
        }
    }
}
