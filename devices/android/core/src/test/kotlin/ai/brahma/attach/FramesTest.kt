// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import com.google.gson.Gson
import com.google.gson.JsonElement
import com.google.gson.JsonParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.util.Base64

/** frames.json: every message decodes to the listed fields and re-encodes to the same bytes. */
class FramesTest {
    private val encNames = arrayOf("FP32", "FP16", "INT8", "INT4")
    private val statusNames = arrayOf("OK", "NOT_HOSTED", "OVERLOADED")

    /** protobuf's MessageToDict(preserving_proto_field_name=True): defaults omitted, 64-bit ints as strings, bytes base64. */
    private fun dict(m: Msg): Map<String, Any> {
        val o = LinkedHashMap<String, Any>()
        fun put(k: String, v: Any?) {
            when (v) {
                null -> {}
                is String -> if (v.isNotEmpty()) o[k] = v
                is Boolean -> if (v) o[k] = true
                is Int -> if (v != 0) o[k] = v
                is ByteArray -> if (v.isNotEmpty()) o[k] = Base64.getEncoder().encodeToString(v)
                is List<*> -> if (v.isNotEmpty()) o[k] = v
                else -> o[k] = v
            }
        }
        fun u64(k: String, v: Long) { if (v != 0L) o[k] = java.lang.Long.toUnsignedString(v) }
        fun tensor(t: Tensor): Map<String, Any> {
            val d = LinkedHashMap<String, Any>()
            if (t.data.isNotEmpty()) d["data"] = Base64.getEncoder().encodeToString(t.data)
            if (t.encoding != 0) d["encoding"] = encNames[t.encoding]
            if (t.shape.isNotEmpty()) d["shape"] = t.shape.toList()
            return d
        }
        when (m) {
            is Hello -> { put("version", m.version); put("device_id", m.deviceId); put("device_nonce", m.deviceNonce); put("platform", m.platform); put("app_version", m.appVersion) }
            is Challenge -> { put("parent_nonce", m.parentNonce); put("parent_proof", m.parentProof); if (m.parentNodeId != 0L) o["parent_node_id"] = m.parentNodeId }
            is Proof -> put("device_proof", m.deviceProof)
            is Capabilities -> {
                u64("memory_budget_bytes", m.memoryBudgetBytes); put("cores", m.cores); put("encodings", m.encodings.map { encNames[it] })
                put("device_model", m.deviceModel); put("charging", m.charging); put("thermal", m.thermal); put("max_inflight", m.maxInflight)
            }
            is Assign -> put("experts", m.experts.map {
                val d = LinkedHashMap<String, Any>()
                d["expert_id"] = it.expertId; d["hidden"] = it.hidden; d["ffn"] = it.ffn; d["size"] = it.size.toString()
                d["sha256"] = Base64.getEncoder().encodeToString(it.sha256); d
            })
            is WeightChunk -> { put("expert_id", m.expertId); u64("offset", m.offset); put("data", m.data); put("last", m.last) }
            is Loaded -> { put("expert_id", m.expertId); put("ok", m.ok); put("error", m.error) }
            is Release -> put("expert_ids", m.expertIds)
            is Call -> { u64("call_id", m.callId); put("items", m.items.map { mapOf("expert_id" to it.expertId, "tensor" to tensor(it.tensor!!)) }) }
            is Result -> {
                u64("call_id", m.callId)
                put("items", m.items.map {
                    val d = LinkedHashMap<String, Any>()
                    d["expert_id"] = it.expertId
                    if (it.status != 0) d["status"] = statusNames[it.status]
                    it.output?.let { t -> d["output"] = tensor(t) }
                    d
                })
                if (m.computeMs != 0f) o["compute_ms"] = m.computeMs.toDouble()
            }
            is Heartbeat -> { u64("time_ms", m.timeMs); put("charging", m.charging); put("thermal", m.thermal) }
            is Goodbye -> put("reason", m.reason)
            is ErrorMsg -> put("message", m.message)
        }
        return mapOf(Frames.kindName(m.kind) to o)
    }

    private fun json(v: Any): JsonElement = JsonParser.parseString(Gson().toJson(v))

    @Test
    fun everyFrameRoundTrips() {
        val frames = Fixtures.json("frames.json")["frames"].asJsonArray
        assertEquals(13, frames.size())
        for (f in frames) {
            val o = f.asJsonObject
            val bytes = Fixtures.hex(o["hex"].asString)
            val m = Frames.decode(bytes)
            assertEquals(o["name"].asString, Frames.kindName(m.kind))
            assertEquals(o["name"].asString, o["fields"], json(dict(m)))
            assertEquals(o["name"].asString, o["hex"].asString, Fixtures.toHex(Frames.encode(m)))
        }
    }

    @Test
    fun malformedFramesAreRejected() {
        val bad = listOf(
            "", "00", "0a", "0a05", "0aff", "6a090a077265766f6b6564" + "62020a00", // two kinds
            "08ffffffffffffffffffff01", "0b", "0d00000000", "6a020a", "6a030a01ff", // bad utf-8
            "4a03" + "1201ff",                                                             // truncated item
        )
        for (h in bad) assertThrows("frame $h", ProtocolException::class.java) { Frames.decode(Fixtures.hex(h)) }
    }

    @Test
    fun unknownFieldsAreSkippedAndUnpackedRepeatedAccepted() {
        // Capabilities with encodings sent unpacked (18 00 18 01 ...) and an unknown field 15.
        val body = Fixtures.hex("1800180118021803" + "7801")
        val m = Frames.decode(Fixtures.hex("22" + "%02x".format(body.size)) + body) as Capabilities
        assertEquals(listOf(0, 1, 2, 3), m.encodings.toList())
    }
}
