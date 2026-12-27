// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.chat.Attachment
import ai.brahma.chat.ChatEngine
import ai.brahma.chat.ChatError
import ai.brahma.chat.Event
import ai.brahma.chat.Json
import ai.brahma.chat.Turn
import java.io.File

/**
 * The model on this phone, run by Brahma's own engine (native/mobile, through engine/chat_jni.c):
 * what answers when the desktop is out of reach. Text only; the app speaks the reply with the
 * phone's own voice.
 */
class OfflineEngine private constructor(private var handle: Long, val model: String) : ChatEngine {
    override val where = "device"

    /** Receives reply text from the engine (called on the replying thread). */
    fun interface TextSink {
        fun text(s: String): Boolean
    }

    override fun reply(
        turns: List<Turn>,
        attachments: List<Attachment>,
        speak: Boolean,
        sink: (Event) -> Boolean,
    ): Map<String, Any?> {
        val h = handle
        if (h == 0L) throw ChatError("the on-device model is closed")
        val msgs = Json.write(turns.map { mapOf("role" to it.role, "content" to it.content) })
        val gen = Json.write(
            mapOf(
                "temperature" to 0.7, "top_p" to 0.9, "repetition_penalty" to 1.05,
                // the chat template's date is the phone's local time, which the engine reads itself
                "max_tokens" to 1024, "seed" to (System.nanoTime() and 0xffffffffL),
            )
        )
        val done = nReply(h, msgs, gen) { sink(Event.Text(it)) } ?: throw ChatError("the on-device model failed")
        val m = Json.obj(done)
        (m["error"] as? String)?.let { throw ChatError(it) }
        return m + ("model" to model)
    }

    override fun cancel() {
        if (handle != 0L) nCancel(handle)
    }

    /** Frees the model (no reply may be running). */
    fun close() {
        val h = handle
        handle = 0
        if (h != 0L) nClose(h)
    }

    companion object {
        init {
            System.loadLibrary("brahma_chat")
        }

        /**
         * Opens the model folder [dir] (arch.json, dense.safetensors, experts/, tokenizer/), with up
         * to [expertBudgetMb] of experts kept in RAM; the rest are read from storage as needed.
         */
        fun open(dir: File, expertBudgetMb: Int, threads: Int): OfflineEngine {
            val opts = Json.write(mapOf("dtype" to "q8_0", "kv" to "f16", "expert_budget_mb" to expertBudgetMb, "threads" to threads))
            return OfflineEngine(nOpen(dir.path, opts), dir.name)
        }

        @JvmStatic private external fun nOpen(dir: String, options: String): Long
        @JvmStatic private external fun nReply(h: Long, messages: String, generate: String, sink: TextSink): String?
        @JvmStatic private external fun nCancel(h: Long)
        @JvmStatic private external fun nClose(h: Long)
    }
}
