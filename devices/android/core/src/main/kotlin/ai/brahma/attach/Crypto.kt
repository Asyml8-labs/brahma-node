// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import javax.crypto.AEADBadTagException
import javax.crypto.Cipher
import javax.crypto.Mac
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

/** Keys, proofs and frame sealing for attach protocol v1 (docs/attach-protocol.md). */
object AttachCrypto {
    const val VERSION = 1
    const val NONCE_BYTES = 32
    const val KEY_BYTES = 32
    private val PROTOCOL = "brahma-attach-v1".toByteArray(StandardCharsets.UTF_8)
    val D2P = byteArrayOf('d'.code.toByte(), '2'.code.toByte(), 'p'.code.toByte(), 0)
    val P2D = byteArrayOf('p'.code.toByte(), '2'.code.toByte(), 'd'.code.toByte(), 0)

    fun hmacSha256(key: ByteArray, data: ByteArray): ByteArray {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(data)
    }

    /** RFC 5869 HKDF-SHA256. A null salt means HashLen zero bytes, as in `cryptography`. */
    fun hkdf(ikm: ByteArray, salt: ByteArray?, info: ByteArray, length: Int): ByteArray {
        require(length in 1..255 * 32)
        val prk = hmacSha256(if (salt == null || salt.isEmpty()) ByteArray(32) else salt, ikm)
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(prk, "HmacSHA256"))
        val out = ByteArray(length)
        var t = ByteArray(0)
        var pos = 0
        var i = 1
        while (pos < length) {
            mac.update(t); mac.update(info); mac.update(i.toByte())
            t = mac.doFinal()
            val n = minOf(t.size, length - pos)
            System.arraycopy(t, 0, out, pos, n)
            pos += n
            i++
        }
        prk.fill(0)
        return out
    }

    /** What the parent derives for a device: HKDF(mesh key, no salt, "brahma-device-v1|" + id). */
    fun deviceKey(meshKey: String, deviceId: String): ByteArray =
        hkdf(meshKey.toByteArray(StandardCharsets.UTF_8), null, "brahma-device-v1|$deviceId".toByteArray(StandardCharsets.UTF_8), KEY_BYTES)

    private fun transcript(role: String, deviceId: String, deviceNonce: ByteArray, parentNonce: ByteArray, parentNodeId: Long): ByteArray {
        val head = "brahma-attach-v1|$role|$deviceId|".toByteArray(StandardCharsets.UTF_8)
        val out = ByteArray(head.size + deviceNonce.size + parentNonce.size + 4)
        System.arraycopy(head, 0, out, 0, head.size)
        System.arraycopy(deviceNonce, 0, out, head.size, deviceNonce.size)
        System.arraycopy(parentNonce, 0, out, head.size + deviceNonce.size, parentNonce.size)
        WireCodec.putI32(out, out.size - 4, parentNodeId.toInt())
        return out
    }

    fun parentProof(key: ByteArray, deviceId: String, deviceNonce: ByteArray, parentNonce: ByteArray, parentNodeId: Long) =
        hmacSha256(key, transcript("parent", deviceId, deviceNonce, parentNonce, parentNodeId))

    fun deviceProof(key: ByteArray, deviceId: String, deviceNonce: ByteArray, parentNonce: ByteArray, parentNodeId: Long) =
        hmacSha256(key, transcript("device", deviceId, deviceNonce, parentNonce, parentNodeId))

    /** -> (device-to-parent key, parent-to-device key). */
    fun sessionKeys(key: ByteArray, deviceNonce: ByteArray, parentNonce: ByteArray): Pair<ByteArray, ByteArray> {
        val okm = hkdf(key, deviceNonce + parentNonce, PROTOCOL + "|session".toByteArray(StandardCharsets.UTF_8), 2 * KEY_BYTES)
        val pair = okm.copyOfRange(0, KEY_BYTES) to okm.copyOfRange(KEY_BYTES, 2 * KEY_BYTES)
        okm.fill(0)
        return pair
    }

    /** Constant-time comparison for proofs and digests. */
    fun equalsConstantTime(a: ByteArray, b: ByteArray): Boolean = MessageDigest.isEqual(a, b)

    /** seq 0 followed by the Frame protobuf: the only frames allowed in the clear. */
    fun clear(m: Msg): ByteArray {
        if (m.kind !in Frames.CLEAR_KINDS) throw IllegalArgumentException("${Frames.kindName(m.kind)} may not be sent in the clear")
        val body = Frames.encode(m)
        val out = ByteArray(8 + body.size)
        System.arraycopy(body, 0, out, 8, body.size)
        return out
    }

    /** Parses a handshake message: seq 0 and a clear kind, or [ProtocolException]. */
    fun openClear(msg: ByteArray): Msg {
        if (msg.size < 8 || seqOf(msg) != 0L) throw ProtocolException("expected a clear handshake frame (seq 0)")
        val m = Frames.decode(msg, 8, msg.size - 8)
        if (m.kind !in Frames.CLEAR_KINDS) throw ProtocolException("${Frames.kindName(m.kind)} sent in the clear")
        return m
    }

    fun seqOf(msg: ByteArray): Long {
        var v = 0L
        for (i in 7 downTo 0) v = (v shl 8) or (msg[i].toLong() and 0xFF)
        return v
    }

    internal fun putSeq(out: ByteArray, off: Int, seq: Long) {
        for (i in 0 until 8) out[off + i] = (seq ushr (8 * i)).toByte()
    }

    /** No key encrypts more than 2^32 frames; a session that gets close reconnects. */
    const val MAX_FRAMES = 1L shl 32
}

/** Seals outgoing frames: u64le(seq from 1) || AES-256-GCM(key, nonce = dir || seq, aad = seq). Not thread-safe. */
class Sealer(key: ByteArray, private val direction: ByteArray) {
    private val keySpec = SecretKeySpec(key.copyOf(), "AES")
    private val cipher: Cipher = Cipher.getInstance("AES/GCM/NoPadding")
    private val nonce = ByteArray(12)
    var seq = 0L
        private set

    init {
        System.arraycopy(direction, 0, nonce, 0, 4)
    }

    fun seal(plain: ByteArray): ByteArray {
        if (seq + 1 >= AttachCrypto.MAX_FRAMES) throw IllegalStateException("session frame limit reached")
        seq++
        val out = ByteArray(8 + plain.size + 16)
        AttachCrypto.putSeq(out, 0, seq)
        AttachCrypto.putSeq(nonce, 4, seq)
        cipher.init(Cipher.ENCRYPT_MODE, keySpec, GCMParameterSpec(128, nonce))
        cipher.updateAAD(out, 0, 8)
        val n = cipher.doFinal(plain, 0, plain.size, out, 8)
        check(n == plain.size + 16)
        return out
    }

    fun seal(m: Msg): ByteArray = seal(Frames.encode(m))
}

/** Opens incoming sealed frames; any gap, replay, reorder, short frame or bad tag is a [ProtocolException]. Not thread-safe. */
class Opener(key: ByteArray, direction: ByteArray) {
    private val keySpec = SecretKeySpec(key.copyOf(), "AES")
    private val cipher: Cipher = Cipher.getInstance("AES/GCM/NoPadding")
    private val nonce = ByteArray(12)
    var seq = 0L
        private set

    init {
        System.arraycopy(direction, 0, nonce, 0, 4)
    }

    fun openBytes(msg: ByteArray): ByteArray {
        if (msg.size < 8 + 16) throw ProtocolException("short frame")
        val s = AttachCrypto.seqOf(msg)
        if (s != seq + 1) throw ProtocolException("sequence $s, expected ${seq + 1}")
        AttachCrypto.putSeq(nonce, 4, s)
        val plain: ByteArray
        try {
            cipher.init(Cipher.DECRYPT_MODE, keySpec, GCMParameterSpec(128, nonce))
            cipher.updateAAD(msg, 0, 8)
            plain = cipher.doFinal(msg, 8, msg.size - 8)
        } catch (_: AEADBadTagException) {
            throw ProtocolException("bad frame tag")
        } catch (e: java.security.GeneralSecurityException) {
            throw ProtocolException("frame does not open")
        }
        seq = s
        return plain
    }

    fun open(msg: ByteArray): Msg = Frames.decode(openBytes(msg))
}
