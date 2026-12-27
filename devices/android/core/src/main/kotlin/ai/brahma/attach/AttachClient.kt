// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import okhttp3.Dns
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import java.net.InetAddress
import java.net.Proxy
import java.net.UnknownHostException
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** What the host platform tells the session about itself. Called from session threads. */
interface DeviceEnv {
    val platform: String
    val appVersion: String
    val deviceModel: String

    /** Calls accepted at once at nominal temperature (the session lowers it when hot). */
    val maxInflight: Int

    /**
     * Memory, in bytes, that expert weights may take now, given they already take [heldBytes].
     * Weights are kept as FP32, twice their FP16 payload, so the session advertises half of this
     * as `memory_budget_bytes` (which counts payload bytes) and never holds more than this.
     */
    fun budgetBytes(heldBytes: Long): Long

    fun charging(): Boolean

    /** 0 nominal, 1 fair, 2 serious, 3 critical. */
    fun thermal(): Int
}

enum class AttachState { STOPPED, CONNECTING, HANDSHAKE, SERVING, BACKOFF, PAUSED }

class AttachConfig(
    val heartbeatMs: Long = 2_000,
    val idleCloseMs: Long = 10_000,
    val backoffMinMs: Long = 1_000,
    val backoffMaxMs: Long = 30_000,
    val connectTimeoutMs: Long = 5_000,
    /** Refuse parents whose address is not loopback, LAN (RFC 1918, link-local, ULA) or tailnet (100.64/10). */
    val requirePrivateAddress: Boolean = true,
    val kernelThreads: Int = Runtime.getRuntime().availableProcessors(),
    /** Upper bound on calls served at once, whatever the env asks for. */
    val maxInflightCap: Int = 8,
    /** State changes and connection events. Never receives rows, keys or the link. */
    val log: (String) -> Unit = {},
    val onState: (AttachState, String) -> Unit = { _, _ -> },
    /** Tests only: runs on the call worker before an accepted call computes. */
    val beforeCompute: ((Call) -> Unit)? = null,
    /**
     * After each call is answered: its compute time in nanoseconds and its item count. Timing
     * only, never rows. Runs on the call worker, so keep it cheap.
     */
    val onComputed: ((nanos: Long, items: Int) -> Unit)? = null,
)

/** Totals since the client was created. */
data class AttachStats(
    val state: AttachState,
    val detail: String,
    val parentNodeId: Long,
    val expertsHeld: Int,
    /** Memory the held and loading experts take (FP32: twice the FP16 payload the parent counts). */
    val heldBytes: Long,
    /** Memory budget behind the last Capabilities; its `memory_budget_bytes` is half (payload bytes). */
    val budgetBytes: Long,
    val callsServed: Long,
    val itemsOk: Long,
    val itemsNotHosted: Long,
    val itemsOverloaded: Long,
    val callsDropped: Long,
    val meanComputeMs: Double,
    val sessions: Long,
    val expertsLoaded: Long,
    val expertsRefused: Long,
) {
    /** Work the parent had to compute itself because of this device: non-OK items and calls lost to a disconnect. */
    val fallbacks: Long get() = itemsNotHosted + itemsOverloaded + callsDropped
}

/**
 * A light expert host: connects out to its parent over a WebSocket, runs the attach handshake,
 * loads the experts it is assigned and answers calls (docs/attach-protocol.md). Reconnects with
 * backoff until [stop]. Thread-safe. Weights are dropped when a connection ends; the parent
 * assigns again on the next one.
 */
class AttachClient(
    private val link: Link,
    private val env: DeviceEnv,
    private val allocator: WeightAllocator = DirectAllocator,
    private val config: AttachConfig = AttachConfig(),
    baseHttp: OkHttpClient? = null,
) : AutoCloseable {
    private val lock = Any()
    private val random = SecureRandom()
    private val timer = ScheduledThreadPoolExecutor(1, KernelPool.daemonThreads("brahma-attach-timer")).also {
        it.removeOnCancelPolicy = true
    }
    private val kernelPool = KernelPool(config.kernelThreads)
    private val kernel = ExpertKernel(kernelPool)
    private val callThreads = config.maxInflightCap.coerceIn(1, 64)
    private val callPool = ThreadPoolExecutor(
        callThreads, callThreads, 30, TimeUnit.SECONDS, LinkedBlockingQueue(), KernelPool.daemonThreads("brahma-call"),
    ).also { it.allowCoreThreadTimeOut(true) }
    private val http: OkHttpClient

    // guarded by lock
    private var wanted = false
    private var closed = false
    private val pauses = LinkedHashSet<String>()
    private var conn: Connection? = null
    private var attempts = 0
    private var reconnect: ScheduledFuture<*>? = null
    private var generation = 0

    @Volatile private var state = AttachState.STOPPED
    @Volatile private var detail = ""
    @Volatile private var parentNodeId = 0L

    private val callsServed = AtomicLong()
    private val itemsOk = AtomicLong()
    private val itemsNotHosted = AtomicLong()
    private val itemsOverloaded = AtomicLong()
    private val callsDropped = AtomicLong()
    private val computeNanos = AtomicLong()
    private val sessions = AtomicLong()
    private val expertsLoaded = AtomicLong()
    private val expertsRefused = AtomicLong()

    init {
        if (config.requirePrivateAddress) {
            literalAddress(link.host)?.let {
                require(Link.isPrivate(it)) { "the parent ${link.endpoint()} is not a LAN or tailnet address" }
            }
        }
        val b = (baseHttp ?: OkHttpClient()).newBuilder()
            .connectTimeout(config.connectTimeoutMs, TimeUnit.MILLISECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .writeTimeout(config.idleCloseMs, TimeUnit.MILLISECONDS)
            .pingInterval(0, TimeUnit.MILLISECONDS)
            .retryOnConnectionFailure(false)
            .proxy(Proxy.NO_PROXY)              // rows never go through a configured HTTP proxy
            .followRedirects(false)
        if (config.requirePrivateAddress) b.dns(PrivateOnlyDns)
        http = b.build()
    }

    // -- public API ---------------------------------------------------------------------------

    fun start() {
        synchronized(lock) {
            check(!closed) { "client is closed" }
            wanted = true
            attempts = 0
            if (pauses.isEmpty() && conn == null && reconnect == null) connectLocked()
            else if (pauses.isNotEmpty()) setState(AttachState.PAUSED, pauses.joinToString())
        }
    }

    /** Sends Goodbye, closes, drops all weights and stays stopped. */
    fun stop(reason: String = "stopped") {
        synchronized(lock) {
            wanted = false
            cancelReconnectLocked()
            val c = conn
            conn = null
            c?.goodbye(reason)
            setState(AttachState.STOPPED, reason)
        }
    }

    /** Stops serving for [reason] (e.g. "not charging") until [resume] with the same reason. */
    fun pause(reason: String) {
        synchronized(lock) {
            if (!pauses.add(reason)) return
            cancelReconnectLocked()
            val c = conn
            conn = null
            c?.goodbye(reason)
            if (wanted) setState(AttachState.PAUSED, pauses.joinToString())
        }
    }

    fun resume(reason: String) {
        synchronized(lock) {
            if (!pauses.remove(reason)) return
            if (!wanted) return
            if (pauses.isEmpty()) {
                attempts = 0
                if (conn == null && reconnect == null && !closed) connectLocked()
            } else setState(AttachState.PAUSED, pauses.joinToString())
        }
    }

    fun isPaused(reason: String): Boolean = synchronized(lock) { reason in pauses }

    /**
     * Budget, charging or thermal state may have changed: sends Capabilities again if it did,
     * and backs off at critical thermal state (Goodbye until it cools).
     */
    fun capabilitiesChanged() {
        val t = env.thermal()
        if (t >= 3) pause(THERMAL) else resume(THERMAL)
        conn?.sendCapabilitiesIfChanged()
    }

    fun stats(): AttachStats {
        val c = conn
        val calls = callsServed.get()
        return AttachStats(
            state, detail, parentNodeId, c?.held?.size ?: 0, c?.memoryBytes() ?: 0L,
            (c?.lastCaps?.memoryBudgetBytes ?: 0L) * ExpertWeights.MEMORY_PER_PAYLOAD_BYTE,
            calls, itemsOk.get(), itemsNotHosted.get(), itemsOverloaded.get(), callsDropped.get(),
            if (calls == 0L) 0.0 else computeNanos.get() / 1e6 / calls, sessions.get(), expertsLoaded.get(), expertsRefused.get(),
        )
    }

    override fun close() {
        stop("closing")
        synchronized(lock) { closed = true }
        timer.shutdownNow()
        callPool.shutdownNow()
        kernelPool.close()
        http.dispatcher.executorService.shutdown()
        http.connectionPool.evictAll()
    }

    // -- connection management -----------------------------------------------------------------

    private fun setState(s: AttachState, d: String) {
        state = s
        detail = d
        config.log("state ${s.name.lowercase()}${if (d.isNotEmpty()) ": $d" else ""}")
        try {
            config.onState(s, d)
        } catch (_: Throwable) {
        }
    }

    private fun cancelReconnectLocked() {
        reconnect?.cancel(false)
        reconnect = null
    }

    private fun connectLocked() {
        val c = Connection(++generation)
        conn = c
        setState(AttachState.CONNECTING, link.endpoint())
        c.open()
    }

    private fun ended(c: Connection, reason: String, refused: Boolean, sessionMs: Long) {
        synchronized(lock) {
            if (conn !== c) return
            conn = null
            if (!wanted || closed) return
            if (pauses.isNotEmpty()) {
                setState(AttachState.PAUSED, pauses.joinToString()); return
            }
            if (sessionMs >= 30_000) attempts = 0
            val base = minOf(config.backoffMaxMs, config.backoffMinMs shl minOf(attempts, 20))
            attempts++
            val delay = if (refused) config.backoffMaxMs else (base / 2 + (random.nextDouble() * base / 2).toLong())
            setState(AttachState.BACKOFF, "$reason; retrying in ${(delay + 999) / 1000} s")
            reconnect = try {
                timer.schedule({
                    synchronized(lock) {
                        reconnect = null
                        if (wanted && !closed && pauses.isEmpty() && conn == null) connectLocked()
                    }
                }, delay, TimeUnit.MILLISECONDS)
            } catch (_: RejectedExecutionException) {
                null
            }
        }
    }

    private fun effectiveMaxInflight(thermal: Int): Int =
        if (thermal >= 2) 1 else env.maxInflight.coerceIn(1, callThreads)

    /** An expert being received: widened to FP32 chunk by chunk, hashed over the FP16 payload. */
    private inner class Assembly(val spec: ExpertSpec, val loader: ExpertLoader) {
        val digest: MessageDigest = MessageDigest.getInstance("SHA-256")
        var next = 0L
    }

    private inner class Connection(val gen: Int) : WebSocketListener() {
        private lateinit var ws: WebSocket
        private val sendLock = Any()
        @Volatile private var closed = false
        @Volatile private var phase = 0          // 0 hello sent, 1 proof sent (first sealed frame pending), 2 session
        @Volatile private var lastHeard = System.nanoTime()
        @Volatile private var lastSent = System.nanoTime()
        @Volatile var lastCaps: Capabilities? = null
        private var sessionStart = 0L
        private val deviceNonce = ByteArray(AttachCrypto.NONCE_BYTES).also { random.nextBytes(it) }
        private var sealer: Sealer? = null
        private var opener: Opener? = null
        private var tick: ScheduledFuture<*>? = null
        val held = ConcurrentHashMap<String, ExpertWeights>()
        private val heldTotal = AtomicLong()      // payload bytes held + reserved for pending
        private val pending = HashMap<String, Assembly>()     // reader thread only
        private val discarding = HashSet<String>()            // reader thread only
        private val inflight = AtomicInteger()

        /** FP16 payload bytes held or reserved: what the parent counts against the budget. */
        fun heldBytes(): Long = heldTotal.get()

        /** What those take in memory, as FP32. */
        fun memoryBytes(): Long = heldTotal.get() * ExpertWeights.MEMORY_PER_PAYLOAD_BYTE

        fun open() {
            val req = Request.Builder().url(link.wsUrl()).build()
            ws = http.newWebSocket(req, this)
            val period = minOf(250L, config.heartbeatMs / 4).coerceAtLeast(10L)
            tick = try {
                timer.scheduleWithFixedDelay({ onTick() }, period, period, TimeUnit.MILLISECONDS)
            } catch (_: RejectedExecutionException) {
                null
            }
        }

        // -- OkHttp callbacks (one reader thread per socket, in order) --

        /** Client-level state changes go through the timer thread, so no protocol lock is ever held while taking [lock]. */
        private fun post(state: AttachState, d: String) {
            try {
                timer.execute { synchronized(lock) { if (conn === this) setState(state, d) } }
            } catch (_: RejectedExecutionException) {
            }
        }

        override fun onOpen(webSocket: WebSocket, response: Response) {
            if (closed) return
            lastHeard = System.nanoTime()
            val hello = Hello(AttachCrypto.VERSION, link.deviceId, deviceNonce, env.platform, env.appVersion)
            sendRaw(AttachCrypto.clear(hello))
            post(AttachState.HANDSHAKE, link.endpoint())
        }

        override fun onMessage(webSocket: WebSocket, text: String) {
            violation("text message")
        }

        override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
            if (closed) return
            lastHeard = System.nanoTime()
            if (bytes.size > MAX_MESSAGE) return violation("message over 8 MiB")
            try {
                // pendingLock: finish() on another thread must not free a buffer this frame is filling.
                synchronized(pendingLock) {
                    if (!closed) handle(bytes.toByteArray())
                }
            } catch (e: ProtocolException) {
                violation(e.message ?: "protocol error")
            } catch (e: OutOfMemoryError) {
                violation("out of memory")
            } catch (e: Exception) {
                violation("internal error (${e.javaClass.simpleName})")
            }
        }

        override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
            webSocket.close(1000, null)
            finish("parent closed the connection ($code)")
        }

        override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
            finish("connection closed ($code)")
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
            finish(describe(t))
        }

        // -- protocol --

        private fun handle(msg: ByteArray) {
            when (phase) {
                0 -> when (val m = AttachCrypto.openClear(msg)) {
                    is Challenge -> onChallenge(m)
                    is ErrorMsg -> refused(m.message)
                    else -> throw ProtocolException("expected a challenge, got ${Frames.kindName(m.kind)}")
                }
                1 -> if (msg.size >= 8 && AttachCrypto.seqOf(msg) == 0L) {
                    val m = AttachCrypto.openClear(msg)
                    if (m is ErrorMsg) refused(m.message) else throw ProtocolException("${Frames.kindName(m.kind)} in the clear after the proof")
                } else {
                    val m = opener!!.open(msg)
                    phase = 2
                    session(m)
                }
                else -> session(opener!!.open(msg))
            }
        }

        private fun onChallenge(c: Challenge) {
            if (c.parentNonce.size != AttachCrypto.NONCE_BYTES || c.parentProof.size != 32) throw ProtocolException("malformed challenge")
            val key = link.key()
            try {
                val expect = AttachCrypto.parentProof(key, link.deviceId, deviceNonce, c.parentNonce, c.parentNodeId)
                if (!AttachCrypto.equalsConstantTime(expect, c.parentProof)) {
                    // The other end does not hold the key: say nothing more and close.
                    throw ProtocolException("parent proof does not verify")
                }
                val proof = AttachCrypto.deviceProof(key, link.deviceId, deviceNonce, c.parentNonce, c.parentNodeId)
                val (kd, kp) = AttachCrypto.sessionKeys(key, deviceNonce, c.parentNonce)
                synchronized(sendLock) {
                    sealer = Sealer(kd, AttachCrypto.D2P)
                    opener = Opener(kp, AttachCrypto.P2D)
                    kd.fill(0); kp.fill(0)
                    sendRawLocked(AttachCrypto.clear(Proof(proof)))
                    phase = 1
                    sendCapabilitiesLocked()
                }
            } finally {
                key.fill(0)
            }
            sessionStart = System.nanoTime()
            parentNodeId = c.parentNodeId
            sessions.incrementAndGet()
            config.log("attached to parent node ${c.parentNodeId}")
            post(AttachState.SERVING, "parent node ${c.parentNodeId} at ${link.endpoint()}")
        }

        private fun session(m: Msg) {
            when (m) {
                is Assign -> onAssign(m)
                is WeightChunk -> onChunk(m)
                is Release -> onRelease(m)
                is Call -> onCall(m)
                is Heartbeat -> {}
                is Goodbye -> {
                    ws.close(1000, null)
                    finish("parent said goodbye" + (if (m.reason.isNotEmpty()) " (${m.reason.take(80)})" else ""))
                }
                is ErrorMsg -> {
                    ws.close(1000, null)
                    finish("parent error: ${m.message.take(120)}")
                }
                else -> throw ProtocolException("unexpected ${Frames.kindName(m.kind)}")
            }
        }

        private fun buildCaps(): Capabilities {
            val thermal = env.thermal().coerceIn(0, 3)
            // The env sizes memory; the parent counts payload bytes, and each takes two as FP32.
            val budget = env.budgetBytes(memoryBytes()).coerceAtLeast(0L) / ExpertWeights.MEMORY_PER_PAYLOAD_BYTE
            return Capabilities(budget, kernelPool.threads, Encoding.ALL, env.deviceModel, env.charging(), thermal, effectiveMaxInflight(thermal))
        }

        private fun sendCapabilitiesLocked() {
            val caps = buildCaps()
            lastCaps = caps
            sendSealedLocked(Frames.encode(caps))
        }

        fun sendCapabilitiesIfChanged() {
            if (phase < 1 || closed) return
            synchronized(sendLock) {
                val old = lastCaps ?: return
                val now = buildCaps()
                val budgetMoved = Math.abs(now.memoryBudgetBytes - old.memoryBudgetBytes) > old.memoryBudgetBytes / 20
                if (budgetMoved || now.charging != old.charging || now.thermal != old.thermal || now.maxInflight != old.maxInflight) {
                    lastCaps = now
                    sendSealedLocked(Frames.encode(now))
                }
            }
        }

        private fun onAssign(a: Assign) {
            val budget = lastCaps?.memoryBudgetBytes ?: 0L
            for (e in a.experts) {
                val id = e.expertId
                if (id.isEmpty() || id.length > 128) throw ProtocolException("bad expert id")
                held.remove(id)?.let { heldTotal.addAndGet(-it.sizeBytes); it.release() }
                pending.remove(id)?.let { dropAssembly(it) }
                discarding.remove(id)
                val expect = 6L * e.hidden * e.ffn
                val why = when {
                    e.hidden <= 0 || e.ffn <= 0 -> "bad shape"
                    e.size != expect -> "size ${e.size} is not 6 x hidden x ffn = $expect"
                    e.sha256.size != 32 -> "sha256 must be 32 bytes"
                    e.size > Int.MAX_VALUE / ExpertWeights.MEMORY_PER_PAYLOAD_BYTE -> "expert over 1 GiB"
                    heldBytes() + e.size > budget -> "over budget"
                    else -> null
                }
                if (why != null) {
                    refuse(id, why)
                    continue
                }
                val loader = try {
                    ExpertLoader(id, e.hidden, e.ffn, allocator)    // allocates the FP32 memory now
                } catch (_: Throwable) {
                    refuse(id, "out of memory"); continue
                }
                heldTotal.addAndGet(e.size)
                pending[id] = Assembly(e, loader)
            }
        }

        private fun refuse(id: String, why: String) {
            discarding.add(id)
            expertsRefused.incrementAndGet()
            config.log("refused expert $id: $why")
            sendSealed(Loaded(id, false, why))
        }

        private fun dropAssembly(a: Assembly) {
            heldTotal.addAndGet(-a.spec.size)
            a.loader.abandon()
        }

        private fun onChunk(c: WeightChunk) {
            val id = c.expertId
            val a = pending[id]
            if (a == null) {
                if (id in discarding) {
                    if (c.last) discarding.remove(id)
                    return
                }
                throw ProtocolException("weight chunk for an expert that was not assigned")
            }
            val n = c.data.size
            if (c.offset != a.next || n > CHUNK || a.next + n > a.spec.size) {
                pending.remove(id); dropAssembly(a)
                if (!c.last) discarding.add(id)
                expertsRefused.incrementAndGet()
                sendSealed(Loaded(id, false, if (n > CHUNK) "chunk over 1 MiB" else "chunk out of order or past the end"))
                return
            }
            if (n > 0) {
                a.loader.append(c.data, 0, n)
                a.digest.update(c.data)
                a.next += n
            }
            if (!c.last) return
            pending.remove(id)
            val why = when {
                a.next != a.spec.size -> "payload is ${a.next} bytes, expected ${a.spec.size}"
                !AttachCrypto.equalsConstantTime(a.digest.digest(), a.spec.sha256) -> "sha256 mismatch"
                else -> null
            }
            if (why != null) {
                dropAssembly(a)
                expertsRefused.incrementAndGet()
                config.log("refused expert $id: $why")
                sendSealed(Loaded(id, false, why))
                return
            }
            val w = a.loader.finish()
            held[id] = w
            expertsLoaded.incrementAndGet()
            sendSealed(Loaded(id, true, ""))
        }

        private fun onRelease(r: Release) {
            for (id in r.expertIds) {
                held.remove(id)?.let { heldTotal.addAndGet(-it.sizeBytes); it.release() }
                pending.remove(id)?.let { dropAssembly(it); discarding.add(id) }
            }
        }

        private fun onCall(c: Call) {
            val limit = lastCaps?.maxInflight?.coerceAtLeast(1) ?: 1
            if (inflight.incrementAndGet() > limit) {
                inflight.decrementAndGet()
                return rejectOverloaded(c)
            }
            try {
                callPool.execute { serve(c) }
            } catch (_: RejectedExecutionException) {
                inflight.decrementAndGet()
                rejectOverloaded(c)
            }
        }

        private fun rejectOverloaded(c: Call) {
            itemsOverloaded.addAndGet(c.items.size.toLong())
            sendSealed(Result(c.callId, c.items.map { ItemResult(it.expertId, Status.OVERLOADED, null) }, 0f))
        }

        private fun serve(c: Call) {
            try {
                config.beforeCompute?.invoke(c)
                val t0 = System.nanoTime()
                val out = ArrayList<ItemResult>(c.items.size)
                for (item in c.items) out.add(serveItem(item))
                val nanos = System.nanoTime() - t0
                if (closed) {
                    callsDropped.incrementAndGet(); return
                }
                if (sendSealed(Result(c.callId, out, (nanos / 1e6).toFloat()))) {
                    callsServed.incrementAndGet()
                    computeNanos.addAndGet(nanos)
                    for (r in out) if (r.status == Status.OK) itemsOk.incrementAndGet() else itemsNotHosted.incrementAndGet()
                    config.onComputed?.invoke(nanos, out.size)
                } else {
                    callsDropped.incrementAndGet()
                }
            } catch (e: ProtocolException) {
                violation(e.message ?: "bad call")
            } catch (e: OutOfMemoryError) {
                violation("out of memory")
            } catch (e: Throwable) {
                violation("internal error (${e.javaClass.simpleName})")
            } finally {
                inflight.decrementAndGet()
            }
        }

        private fun serveItem(item: Item): ItemResult {
            val w = held[item.expertId]
            if (w == null || !w.acquire()) return ItemResult(item.expertId, Status.NOT_HOSTED, null)
            try {
                val t = item.tensor ?: throw ProtocolException("item without a tensor")
                if (!WireCodec.isKnown(t.encoding)) throw ProtocolException("unknown encoding ${t.encoding}")
                if (t.shape.isEmpty() || t.shape.last() != w.hidden) throw ProtocolException("rows are not [n, ${w.hidden}]")
                var numel = 1L
                for (d in t.shape) {
                    if (d <= 0) throw ProtocolException("empty shape")
                    numel *= d
                    if (numel > MAX_NUMEL) throw ProtocolException("tensor too large")
                }
                val n = (numel / w.hidden).toInt()
                val s = callScratch.get()
                val x = s.floats(0, numel.toInt())
                WireCodec.decode(t.data, t.encoding, numel.toInt(), x)
                val h = s.floats(1, n * w.ffn)
                val y = s.floats(2, numel.toInt())
                kernel.run(w, x, n, y, h)
                return ItemResult(item.expertId, Status.OK, Tensor(WireCodec.encode(y, numel.toInt(), t.encoding), t.encoding, t.shape.copyOf()))
            } finally {
                w.release()
            }
        }

        private fun refused(message: String) {
            val m = message.take(120)
            config.log("parent refused this device: $m")
            ws.close(1000, null)
            finish("refused by the parent: $m", refused = true)
        }

        private fun violation(reason: String) {
            if (closed) return
            config.log("closing: $reason")
            if (phase >= 1) sendSealed(ErrorMsg(reason.take(200)))
            ws.close(1002, "protocol violation")
            finish(reason)
        }

        fun goodbye(reason: String) {
            if (closed) return
            if (phase >= 1) sendSealed(Goodbye(reason))
            if (this::ws.isInitialized) ws.close(1000, "goodbye")
            finish(reason)
        }

        private fun onTick() {
            if (closed) return
            val now = System.nanoTime()
            if (now - lastHeard > config.idleCloseMs * 1_000_000L) {
                config.log("closing: parent silent for ${config.idleCloseMs / 1000} s")
                ws.cancel()
                finish("parent silent for ${config.idleCloseMs / 1000} s")
                return
            }
            if (phase >= 1 && now - lastSent >= config.heartbeatMs * 1_000_000L) {
                sendSealed(Heartbeat(System.currentTimeMillis(), env.charging(), env.thermal().coerceIn(0, 3)))
            }
        }

        private fun sendRaw(b: ByteArray) = synchronized(sendLock) { sendRawLocked(b) }

        private fun sendRawLocked(b: ByteArray): Boolean {
            if (closed) return false
            val ok = ws.send(b.toByteString())
            if (ok) lastSent = System.nanoTime()
            return ok
        }

        /** Seals and sends; false if the connection is gone. Seal order equals send order. */
        fun sendSealed(m: Msg): Boolean {
            val plain = Frames.encode(m)
            return synchronized(sendLock) { sendSealedLocked(plain) }
        }

        private fun sendSealedLocked(plain: ByteArray): Boolean {
            val s = sealer ?: return false
            if (closed) return false
            val frame = try {
                s.seal(plain)
            } catch (_: IllegalStateException) {
                timer.execute { violation("session frame limit reached") }
                return false
            }
            return sendRawLocked(frame)
        }

        private fun finish(reason: String, refused: Boolean = false) {
            synchronized(sendLock) {
                if (closed) return
                closed = true
            }
            tick?.cancel(false)
            val lost = inflight.get()
            if (lost > 0) callsDropped.addAndGet(lost.toLong())
            for (w in held.values) w.release()
            held.clear()
            // pending is reader-thread state; the reader is done once closed is set.
            synchronized(pendingLock) {
                for (a in pending.values) a.loader.abandon()
                pending.clear()
            }
            heldTotal.set(0)
            val ms = if (sessionStart == 0L) 0L else (System.nanoTime() - sessionStart) / 1_000_000L
            config.log("disconnected: $reason")
            // finish() may run under pendingLock (on the reader); the client lock is taken on the timer thread.
            try {
                timer.execute { ended(this, reason, refused, ms) }
            } catch (_: RejectedExecutionException) {
            }
        }

        private val pendingLock = Any()
    }

    private class CallScratch {
        private val arrays = arrayOfNulls<FloatArray>(3)
        fun floats(slot: Int, n: Int): FloatArray {
            val a = arrays[slot]
            if (a != null && a.size >= n) return a
            val b = FloatArray(maxOf(n, (a?.size ?: 0) * 2).coerceAtLeast(64))
            arrays[slot] = b
            return b
        }
    }

    private val callScratch = ThreadLocal.withInitial { CallScratch() }

    companion object {
        const val MAX_MESSAGE = 8 shl 20
        const val CHUNK = 1 shl 20
        private const val MAX_NUMEL = 1L shl 24
        const val THERMAL = "thermal critical"

        private fun describe(t: Throwable): String = when (t) {
            is java.net.ConnectException -> "cannot reach the parent"
            is java.net.SocketTimeoutException -> "timed out reaching the parent"
            is UnknownHostException -> t.message ?: "unknown host"
            is java.io.EOFException -> "connection dropped"
            else -> "connection failed (${t.javaClass.simpleName})"
        }

        private val IPV4 = Regex("""\d{1,3}(\.\d{1,3}){3}""")

        private fun literalAddress(host: String): InetAddress? =
            if (IPV4.matches(host) || ':' in host) try { InetAddress.getByName(host) } catch (_: Exception) { null } else null
    }

    /** Resolves only to private addresses, so a hostname cannot point the device at the Internet. */
    private object PrivateOnlyDns : Dns {
        override fun lookup(hostname: String): List<InetAddress> {
            val ok = Dns.SYSTEM.lookup(hostname).filter { Link.isPrivate(it) }
            if (ok.isEmpty()) throw UnknownHostException("$hostname is not a LAN or tailnet address")
            return ok
        }
    }
}
