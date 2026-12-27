// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import java.security.SecureRandom
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/**
 * A parent written from docs/attach-protocol.md, independent of AttachClient: checks Hello and
 * the device proof, then records every sealed frame the device sends. One instance per connection.
 */
class FakeParent(
    private val key: ByteArray,
    private val deviceId: String,
    private val nodeId: Long = 3,
    private val badProof: Boolean = false,
    private val refuseWith: String? = null,
) : WebSocketListener() {
    val received = LinkedBlockingQueue<Msg>()
    val events = LinkedBlockingQueue<String>()
    @Volatile var hello: Hello? = null
    @Volatile var proofOk = false
    private lateinit var ws: WebSocket
    private var phase = 0
    private val pn = ByteArray(32).also { SecureRandom().nextBytes(it) }
    private var sealer: Sealer? = null
    private var opener: Opener? = null

    override fun onOpen(webSocket: WebSocket, response: Response) {
        ws = webSocket
        events.add("open")
    }

    override fun onMessage(webSocket: WebSocket, text: String) {
        events.add("text"); webSocket.close(1002, null)
    }

    override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
        val msg = bytes.toByteArray()
        try {
            when (phase) {
                0 -> {
                    val h = AttachCrypto.openClear(msg) as Hello
                    hello = h
                    require(h.version == 1 && h.deviceId == deviceId && h.deviceNonce.size == 32)
                    if (refuseWith != null) {
                        webSocket.send(AttachCrypto.clear(ErrorMsg(refuseWith)).toByteString())
                        webSocket.close(1000, null)
                        return
                    }
                    var proof = AttachCrypto.parentProof(key, deviceId, h.deviceNonce, pn, nodeId)
                    if (badProof) proof = proof.copyOf().also { it[0] = (it[0].toInt() xor 1).toByte() }
                    webSocket.send(AttachCrypto.clear(Challenge(pn, proof, nodeId)).toByteString())
                    phase = 1
                }
                1 -> {
                    val p = AttachCrypto.openClear(msg) as Proof
                    val h = hello!!
                    val want = AttachCrypto.deviceProof(key, deviceId, h.deviceNonce, pn, nodeId)
                    if (!AttachCrypto.equalsConstantTime(want, p.deviceProof)) {
                        events.add("bad device proof"); webSocket.close(1002, null); return
                    }
                    proofOk = true
                    val (kd, kp) = AttachCrypto.sessionKeys(key, h.deviceNonce, pn)
                    opener = Opener(kd, AttachCrypto.D2P)
                    sealer = Sealer(kp, AttachCrypto.P2D)
                    phase = 2
                    events.add("session")
                }
                else -> received.add(opener!!.open(msg))
            }
        } catch (e: Exception) {
            events.add("violation: ${e.message}")
            webSocket.close(1002, null)
        }
    }

    override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
        events.add("closing $code")
        webSocket.close(1000, null)
    }

    override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
        events.add("closed $code")
    }

    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
        events.add("failure ${t.javaClass.simpleName}")
    }

    @Synchronized
    fun send(m: Msg) {
        ws.send(sealer!!.seal(m).toByteString())
    }

    /** Sends a sealed frame whose tag does not verify. */
    @Synchronized
    fun sendTampered(m: Msg) {
        val b = sealer!!.seal(m)
        b[b.size - 1] = (b[b.size - 1].toInt() xor 0x40).toByte()
        ws.send(b.toByteString())
    }

    fun sendRaw(b: ByteArray) = ws.send(b.toByteString())

    fun close() = ws.close(1000, null)

    fun sendExpert(id: String, raw: ByteArray, hidden: Int, ffn: Int, sha256: ByteArray, chunk: Int = 64 * 1024) {
        send(Assign(listOf(ExpertSpec(id, hidden, ffn, raw.size.toLong(), sha256))))
        sendChunks(id, raw, chunk)
    }

    fun sendChunks(id: String, raw: ByteArray, chunk: Int) {
        var off = 0
        do {
            val n = minOf(chunk, raw.size - off)
            send(WeightChunk(id, off.toLong(), raw.copyOfRange(off, off + n), off + n == raw.size))
            off += n
        } while (off < raw.size)
    }

    /** The next sealed frame of [type] the device sends, skipping heartbeats unless asked for them. */
    fun <T : Msg> next(type: Class<T>, timeoutMs: Long = 5_000): T {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000
        while (true) {
            val left = (deadline - System.nanoTime()) / 1_000_000
            val m = received.poll(maxOf(left, 0), TimeUnit.MILLISECONDS)
                ?: throw AssertionError("no ${type.simpleName} from the device within $timeoutMs ms (events: $events)")
            if (type.isInstance(m)) return type.cast(m)
            if (m is Heartbeat) continue
            throw AssertionError("expected ${type.simpleName}, got ${Frames.kindName(m.kind)}")
        }
    }

    fun awaitEvent(prefix: String, timeoutMs: Long = 5_000): String = awaitEvent(listOf(prefix), timeoutMs)

    fun awaitEvent(prefixes: List<String>, timeoutMs: Long = 5_000): String {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000
        while (true) {
            val left = (deadline - System.nanoTime()) / 1_000_000
            val e = events.poll(maxOf(left, 0), TimeUnit.MILLISECONDS) ?: throw AssertionError("no $prefixes event within $timeoutMs ms")
            if (prefixes.any { e.startsWith(it) }) return e
        }
    }
}
