// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** devices/fixtures/v1, written by `python -m brahma.devices.fixtures`. */
object Fixtures {
    val dir: File = File(System.getProperty("brahma.fixtures") ?: "../../fixtures/v1")

    fun json(name: String): JsonObject = JsonParser.parseString(File(dir, name).readText()).asJsonObject

    fun bytes(name: String): ByteArray = File(dir, name).readBytes()

    fun hex(s: String): ByteArray {
        require(s.length % 2 == 0)
        return ByteArray(s.length / 2) { ((Character.digit(s[2 * it], 16) shl 4) or Character.digit(s[2 * it + 1], 16)).toByte() }
    }

    fun toHex(b: ByteArray): String = b.joinToString("") { "%02x".format(it.toInt() and 0xFF) }

    fun f32(hex: String): FloatArray {
        val b = ByteBuffer.wrap(hex(hex)).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(b.remaining() / 4) { b.getFloat() }
    }

    /** The fixture expert as loaded weights in a direct buffer. */
    fun kernelExpert(): ExpertWeights {
        val k = json("kernel.json")
        val raw = bytes(k["raw_file"].asString)
        return ExpertWeights.fromFp16(k["expert_id"].asString, k["hidden"].asInt, k["ffn"].asInt, raw)
    }
}
