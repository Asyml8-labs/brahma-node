// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets

/** The peer broke the protocol: the connection must close. Messages never carry rows or keys. */
class ProtocolException(message: String) : Exception(message)

/**
 * A minimal protobuf codec for proto/attach.proto. Encoding follows protobuf's canonical proto3
 * output (fields in number order, defaults omitted, repeated scalars packed), so frames
 * re-encode to the same bytes as the Python parent; decoding also accepts unpacked repeated
 * scalars and skips unknown fields, and rejects anything malformed.
 */
sealed interface Msg {
    /** Field number of this message inside `Frame.kind`. */
    val kind: Int
}

object Status {
    const val OK = 0
    const val NOT_HOSTED = 1
    const val OVERLOADED = 2
}

class Tensor(val data: ByteArray, val encoding: Int, val shape: IntArray)

class Hello(val version: Int, val deviceId: String, val deviceNonce: ByteArray, val platform: String, val appVersion: String) : Msg {
    override val kind get() = 1
}

class Challenge(val parentNonce: ByteArray, val parentProof: ByteArray, val parentNodeId: Long) : Msg {
    override val kind get() = 2
}

class Proof(val deviceProof: ByteArray) : Msg {
    override val kind get() = 3
}

class Capabilities(
    val memoryBudgetBytes: Long,
    val cores: Int,
    val encodings: IntArray,
    val deviceModel: String,
    val charging: Boolean,
    val thermal: Int,
    val maxInflight: Int,
) : Msg {
    override val kind get() = 4
}

class ExpertSpec(val expertId: String, val hidden: Int, val ffn: Int, val size: Long, val sha256: ByteArray)

class Assign(val experts: List<ExpertSpec>) : Msg {
    override val kind get() = 5
}

class WeightChunk(val expertId: String, val offset: Long, val data: ByteArray, val last: Boolean) : Msg {
    override val kind get() = 6
}

class Loaded(val expertId: String, val ok: Boolean, val error: String) : Msg {
    override val kind get() = 7
}

class Release(val expertIds: List<String>) : Msg {
    override val kind get() = 8
}

class Item(val expertId: String, val tensor: Tensor?)

class Call(val callId: Long, val items: List<Item>) : Msg {
    override val kind get() = 9
}

class ItemResult(val expertId: String, val status: Int, val output: Tensor?)

class Result(val callId: Long, val items: List<ItemResult>, val computeMs: Float) : Msg {
    override val kind get() = 10
}

class Heartbeat(val timeMs: Long, val charging: Boolean, val thermal: Int) : Msg {
    override val kind get() = 11
}

class Goodbye(val reason: String) : Msg {
    override val kind get() = 12
}

class ErrorMsg(val message: String) : Msg {
    override val kind get() = 13
}

object Frames {
    /** Kinds that may travel in the clear (seq 0) during the handshake. */
    val CLEAR_KINDS = setOf(1, 2, 3, 13)

    fun kindName(kind: Int): String = when (kind) {
        1 -> "hello"; 2 -> "challenge"; 3 -> "proof"; 4 -> "capabilities"; 5 -> "assign"; 6 -> "weight_chunk"
        7 -> "loaded"; 8 -> "release"; 9 -> "call"; 10 -> "result"; 11 -> "heartbeat"; 12 -> "goodbye"; 13 -> "error"
        else -> "kind $kind"
    }

    /** Frame { oneof kind } -> bytes. */
    fun encode(m: Msg): ByteArray {
        val w = PbWriter(64)
        w.message(m.kind, encodeBody(m))
        return w.toByteArray()
    }

    fun encodeBody(m: Msg): ByteArray {
        val w = PbWriter(32)
        when (m) {
            is Hello -> {
                w.uint(1, m.version.toLong()); w.string(2, m.deviceId); w.bytes(3, m.deviceNonce)
                w.string(4, m.platform); w.string(5, m.appVersion)
            }
            is Challenge -> { w.bytes(1, m.parentNonce); w.bytes(2, m.parentProof); w.uint(3, m.parentNodeId) }
            is Proof -> w.bytes(1, m.deviceProof)
            is Capabilities -> {
                w.uint(1, m.memoryBudgetBytes); w.uint(2, m.cores.toLong()); w.packed(3, m.encodings)
                w.string(4, m.deviceModel); w.bool(5, m.charging); w.uint(6, m.thermal.toLong()); w.uint(7, m.maxInflight.toLong())
            }
            is Assign -> for (e in m.experts) w.message(1, spec(e))
            is WeightChunk -> { w.string(1, m.expertId); w.uint(2, m.offset); w.bytes(3, m.data); w.bool(4, m.last) }
            is Loaded -> { w.string(1, m.expertId); w.bool(2, m.ok); w.string(3, m.error) }
            is Release -> for (id in m.expertIds) w.stringAlways(1, id)
            is Call -> {
                w.uint(1, m.callId)
                for (it in m.items) {
                    val iw = PbWriter(16 + (it.tensor?.data?.size ?: 0))
                    iw.string(1, it.expertId)
                    it.tensor?.let { t -> iw.message(2, tensor(t)) }
                    w.message(2, iw.toByteArray())
                }
            }
            is Result -> {
                w.uint(1, m.callId)
                for (r in m.items) {
                    val iw = PbWriter(16 + (r.output?.data?.size ?: 0))
                    iw.string(1, r.expertId); iw.uint(2, r.status.toLong())
                    r.output?.let { t -> iw.message(3, tensor(t)) }
                    w.message(2, iw.toByteArray())
                }
                w.float(3, m.computeMs)
            }
            is Heartbeat -> { w.uint(1, m.timeMs); w.bool(2, m.charging); w.uint(3, m.thermal.toLong()) }
            is Goodbye -> w.string(1, m.reason)
            is ErrorMsg -> w.string(1, m.message)
        }
        return w.toByteArray()
    }

    private fun spec(e: ExpertSpec): ByteArray {
        val w = PbWriter(64)
        w.string(1, e.expertId); w.uint(2, e.hidden.toLong()); w.uint(3, e.ffn.toLong()); w.uint(4, e.size); w.bytes(5, e.sha256)
        return w.toByteArray()
    }

    private fun tensor(t: Tensor): ByteArray {
        val w = PbWriter(t.data.size + 16)
        w.bytes(1, t.data); w.uint(2, t.encoding.toLong()); w.packed(3, t.shape)
        return w.toByteArray()
    }

    /** bytes -> the one message in Frame.kind. Throws [ProtocolException] on anything malformed. */
    fun decode(b: ByteArray, off: Int = 0, len: Int = b.size - off): Msg {
        val r = PbReader(b, off, off + len)
        var out: Msg? = null
        while (r.more()) {
            val tag = r.tag()
            val field = tag ushr 3
            if (field in 1..13) {
                if ((tag and 7) != 2) throw ProtocolException("frame kind $field has wire type ${tag and 7}")
                if (out != null) throw ProtocolException("frame sets more than one kind")
                val (s, e) = r.lengthDelimited()
                out = decodeBody(field, PbReader(b, s, e))
            } else {
                r.skip(tag)
            }
        }
        return out ?: throw ProtocolException("empty frame")
    }

    private fun decodeBody(kind: Int, r: PbReader): Msg = when (kind) {
        1 -> {
            var version = 0; var id = ""; var nonce = EMPTY; var platform = ""; var app = ""
            r.fields { f, t -> when (f) { 1 -> version = r.u32(t); 2 -> id = r.str(t); 3 -> nonce = r.byteArray(t); 4 -> platform = r.str(t); 5 -> app = r.str(t); else -> r.skip(t) } }
            Hello(version, id, nonce, platform, app)
        }
        2 -> {
            var nonce = EMPTY; var proof = EMPTY; var node = 0L
            r.fields { f, t -> when (f) { 1 -> nonce = r.byteArray(t); 2 -> proof = r.byteArray(t); 3 -> node = r.u32Long(t); else -> r.skip(t) } }
            Challenge(nonce, proof, node)
        }
        3 -> {
            var proof = EMPTY
            r.fields { f, t -> if (f == 1) proof = r.byteArray(t) else r.skip(t) }
            Proof(proof)
        }
        4 -> {
            var budget = 0L; var cores = 0; val enc = IntList(); var model = ""; var charging = false; var thermal = 0; var inflight = 0
            r.fields { f, t ->
                when (f) {
                    1 -> budget = r.u64(t); 2 -> cores = r.u32(t); 3 -> r.repeatedVarint(t) { enc.add(it.toInt()) }
                    4 -> model = r.str(t); 5 -> charging = r.bool(t); 6 -> thermal = r.u32(t); 7 -> inflight = r.u32(t); else -> r.skip(t)
                }
            }
            Capabilities(budget, cores, enc.toArray(), model, charging, thermal, inflight)
        }
        5 -> {
            val experts = ArrayList<ExpertSpec>()
            r.fields { f, t -> if (f == 1) experts.add(decodeSpec(r.sub(t))) else r.skip(t) }
            Assign(experts)
        }
        6 -> {
            var id = ""; var offset = 0L; var data = EMPTY; var last = false
            r.fields { f, t -> when (f) { 1 -> id = r.str(t); 2 -> offset = r.u64(t); 3 -> data = r.byteArray(t); 4 -> last = r.bool(t); else -> r.skip(t) } }
            WeightChunk(id, offset, data, last)
        }
        7 -> {
            var id = ""; var ok = false; var err = ""
            r.fields { f, t -> when (f) { 1 -> id = r.str(t); 2 -> ok = r.bool(t); 3 -> err = r.str(t); else -> r.skip(t) } }
            Loaded(id, ok, err)
        }
        8 -> {
            val ids = ArrayList<String>()
            r.fields { f, t -> if (f == 1) ids.add(r.str(t)) else r.skip(t) }
            Release(ids)
        }
        9 -> {
            var callId = 0L; val items = ArrayList<Item>()
            r.fields { f, t -> when (f) { 1 -> callId = r.u64(t); 2 -> items.add(decodeItem(r.sub(t))); else -> r.skip(t) } }
            Call(callId, items)
        }
        10 -> {
            var callId = 0L; val items = ArrayList<ItemResult>(); var ms = 0f
            r.fields { f, t -> when (f) { 1 -> callId = r.u64(t); 2 -> items.add(decodeItemResult(r.sub(t))); 3 -> ms = r.f32(t); else -> r.skip(t) } }
            Result(callId, items, ms)
        }
        11 -> {
            var time = 0L; var charging = false; var thermal = 0
            r.fields { f, t -> when (f) { 1 -> time = r.u64(t); 2 -> charging = r.bool(t); 3 -> thermal = r.u32(t); else -> r.skip(t) } }
            Heartbeat(time, charging, thermal)
        }
        12 -> {
            var reason = ""
            r.fields { f, t -> if (f == 1) reason = r.str(t) else r.skip(t) }
            Goodbye(reason)
        }
        13 -> {
            var msg = ""
            r.fields { f, t -> if (f == 1) msg = r.str(t) else r.skip(t) }
            ErrorMsg(msg)
        }
        else -> throw ProtocolException("unknown kind $kind")
    }

    private fun decodeSpec(r: PbReader): ExpertSpec {
        var id = ""; var h = 0; var f = 0; var size = 0L; var sha = EMPTY
        r.fields { n, t -> when (n) { 1 -> id = r.str(t); 2 -> h = r.u32(t); 3 -> f = r.u32(t); 4 -> size = r.u64(t); 5 -> sha = r.byteArray(t); else -> r.skip(t) } }
        return ExpertSpec(id, h, f, size, sha)
    }

    private fun decodeTensor(r: PbReader): Tensor {
        var data = EMPTY; var enc = 0; val shape = IntList()
        r.fields { n, t -> when (n) { 1 -> data = r.byteArray(t); 2 -> enc = r.enumValue(t); 3 -> r.repeatedVarint(t) { shape.add(checkU32Int(it)) }; else -> r.skip(t) } }
        return Tensor(data, enc, shape.toArray())
    }

    private fun decodeItem(r: PbReader): Item {
        var id = ""; var t: Tensor? = null
        r.fields { n, w -> when (n) { 1 -> id = r.str(w); 2 -> t = decodeTensor(r.sub(w)); else -> r.skip(w) } }
        return Item(id, t)
    }

    private fun decodeItemResult(r: PbReader): ItemResult {
        var id = ""; var status = 0; var t: Tensor? = null
        r.fields { n, w -> when (n) { 1 -> id = r.str(w); 2 -> status = r.enumValue(w); 3 -> t = decodeTensor(r.sub(w)); else -> r.skip(w) } }
        return ItemResult(id, status, t)
    }

    private fun checkU32Int(v: Long): Int {
        if (v < 0 || v > Int.MAX_VALUE) throw ProtocolException("uint32 out of range")
        return v.toInt()
    }

    private val EMPTY = ByteArray(0)
}

internal class IntList {
    private var a = IntArray(4)
    private var n = 0
    fun add(v: Int) {
        if (n == a.size) a = a.copyOf(n * 2)
        a[n++] = v
    }
    fun toArray(): IntArray = a.copyOf(n)
}

internal class PbWriter(initial: Int) {
    private var buf = ByteArray(maxOf(initial, 16))
    private var n = 0

    private fun ensure(extra: Int) {
        if (n + extra > buf.size) buf = buf.copyOf(maxOf(buf.size * 2, n + extra))
    }

    fun rawVarint(v: Long) {
        ensure(10)
        var x = v
        while (x and 0x7FL.inv() != 0L) {
            buf[n++] = ((x and 0x7F) or 0x80).toByte()
            x = x ushr 7
        }
        buf[n++] = x.toByte()
    }

    private fun tag(field: Int, wire: Int) = rawVarint(((field shl 3) or wire).toLong())

    private fun raw(b: ByteArray) {
        ensure(b.size)
        System.arraycopy(b, 0, buf, n, b.size)
        n += b.size
    }

    /** uint32 / uint64 / enum (non-negative): omitted when 0. Longs carry uint64 bits. */
    fun uint(field: Int, v: Long) {
        if (v == 0L) return
        tag(field, 0); rawVarint(v)
    }

    fun bool(field: Int, v: Boolean) {
        if (!v) return
        tag(field, 0); rawVarint(1)
    }

    fun float(field: Int, v: Float) {
        val bits = java.lang.Float.floatToRawIntBits(v)
        if (bits == 0) return
        tag(field, 5); ensure(4)
        WireCodec.putI32(buf, n, bits); n += 4
    }

    fun bytes(field: Int, v: ByteArray) {
        if (v.isEmpty()) return
        tag(field, 2); rawVarint(v.size.toLong()); raw(v)
    }

    fun string(field: Int, v: String) {
        if (v.isEmpty()) return
        stringAlways(field, v)
    }

    /** Repeated string elements are written even when empty. */
    fun stringAlways(field: Int, v: String) {
        val b = v.toByteArray(StandardCharsets.UTF_8)
        tag(field, 2); rawVarint(b.size.toLong()); raw(b)
    }

    fun message(field: Int, body: ByteArray) {
        tag(field, 2); rawVarint(body.size.toLong()); raw(body)
    }

    fun packed(field: Int, v: IntArray) {
        if (v.isEmpty()) return
        val p = PbWriter(v.size * 2)
        for (x in v) p.rawVarint(x.toLong())   // enums are int32: negatives become 10-byte varints
        message(field, p.toByteArray())
    }

    fun toByteArray(): ByteArray = buf.copyOf(n)
}

internal class PbReader(internal val b: ByteArray, internal var pos: Int, internal val end: Int) {
    init {
        if (pos < 0 || end > b.size || pos > end) throw ProtocolException("bad slice")
    }

    fun more() = pos < end

    fun varint(): Long {
        var result = 0L
        var shift = 0
        while (shift < 64) {
            if (pos >= end) throw ProtocolException("truncated varint")
            val x = b[pos++].toInt()
            result = result or ((x and 0x7F).toLong() shl shift)
            if (x and 0x80 == 0) return result
            shift += 7
        }
        throw ProtocolException("varint too long")
    }

    fun tag(): Int {
        val t = varint()
        if (t <= 0 || t > Int.MAX_VALUE || (t ushr 3) == 0L) throw ProtocolException("bad tag")
        return t.toInt()
    }

    inline fun fields(body: (field: Int, tag: Int) -> Unit) {
        while (more()) {
            val t = tag()
            body(t ushr 3, t)
        }
    }

    fun lengthDelimited(): Pair<Int, Int> {
        val n = varint()
        if (n < 0 || n > end - pos) throw ProtocolException("length past end")
        val s = pos
        pos += n.toInt()
        return s to pos
    }

    private fun expect(tag: Int, wire: Int) {
        if ((tag and 7) != wire) throw ProtocolException("field ${tag ushr 3} has wire type ${tag and 7}")
    }

    fun u64(tag: Int): Long { expect(tag, 0); return varint() }

    fun u32Long(tag: Int): Long {
        expect(tag, 0)
        return varint() and 0xFFFFFFFFL     // protobuf truncates uint32 to its low 32 bits
    }

    fun u32(tag: Int): Int {
        val v = u32Long(tag)
        if (v > Int.MAX_VALUE) throw ProtocolException("uint32 field ${tag ushr 3} too large")
        return v.toInt()
    }

    fun enumValue(tag: Int): Int { expect(tag, 0); return varint().toInt() }

    fun bool(tag: Int): Boolean { expect(tag, 0); return varint() != 0L }

    fun f32(tag: Int): Float {
        expect(tag, 5)
        if (end - pos < 4) throw ProtocolException("truncated fixed32")
        val v = WireCodec.getI32(b, pos)
        pos += 4
        return java.lang.Float.intBitsToFloat(v)
    }

    fun byteArray(tag: Int): ByteArray {
        expect(tag, 2)
        val (s, e) = lengthDelimited()
        return b.copyOfRange(s, e)
    }

    fun str(tag: Int): String {
        expect(tag, 2)
        val (s, e) = lengthDelimited()
        var ascii = true
        for (i in s until e) if (b[i] < 0) { ascii = false; break }
        if (ascii) return String(b, s, e - s, StandardCharsets.ISO_8859_1)
        try {
            return StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
                .decode(ByteBuffer.wrap(b, s, e - s)).toString()
        } catch (_: CharacterCodingException) {
            throw ProtocolException("string field ${tag ushr 3} is not UTF-8")
        }
    }

    fun sub(tag: Int): PbReader {
        expect(tag, 2)
        val (s, e) = lengthDelimited()
        return PbReader(b, s, e)
    }

    inline fun repeatedVarint(tag: Int, add: (Long) -> Unit) {
        when (tag and 7) {
            0 -> add(varint())
            2 -> {
                val (s, e) = lengthDelimited()
                val r = PbReader(b, s, e)
                while (r.more()) add(r.varint())
            }
            else -> throw ProtocolException("field ${tag ushr 3} has wire type ${tag and 7}")
        }
    }

    fun skip(tag: Int) {
        when (tag and 7) {
            0 -> varint()
            1 -> { if (end - pos < 8) throw ProtocolException("truncated fixed64"); pos += 8 }
            2 -> lengthDelimited()
            5 -> { if (end - pos < 4) throw ProtocolException("truncated fixed32"); pos += 4 }
            else -> throw ProtocolException("unsupported wire type ${tag and 7}")
        }
    }
}
