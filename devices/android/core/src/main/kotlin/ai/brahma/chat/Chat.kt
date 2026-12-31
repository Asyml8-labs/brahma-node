// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.chat

import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.net.URI
import java.util.Base64
import java.util.concurrent.TimeUnit

/** One turn of a conversation, as the desktop's /api/chat and the on-device engine take it. */
data class Turn(val role: String, val content: String)

/** A photo or file sent with a message (the desktop reads it; the on-device engine is text only). */
class Attachment(val name: String, val mime: String, val data: ByteArray)

/** What a reply streams out. */
sealed interface Event {
    /** more reply text */
    data class Text(val text: String) : Event
    /** the desktop rewrote the reply so far (its self-check): show this in place of it */
    data class Revise(val text: String) : Event
    /** a spoken sentence from the desktop's voice (WAV bytes) */
    class Speech(val text: String, val wav: ByteArray) : Event
}

/** Where a reply comes from: the desktop node over Wi-Fi, or the model on this device. */
interface ChatEngine {
    /** "desktop" or "device" */
    val where: String

    /**
     * The assistant's reply to [turns], streamed to [sink] (return false to stop). Blocks: call it
     * off the main thread. Returns the engine's summary (model, tokens, speed). Throws on failure.
     */
    fun reply(
        turns: List<Turn>,
        attachments: List<Attachment> = emptyList(),
        speak: Boolean = false,
        sink: (Event) -> Boolean,
    ): Map<String, Any?>

    /** Stops the reply in progress (any thread). */
    fun cancel()
}

class ChatError(msg: String) : IOException(msg)

/** A desktop node this phone is paired with: its LAN address and the cookie the pairing gave. */
data class Desktop(val base: String, val cookie: String) {
    companion object {
        const val COOKIE = "brahma_phone"
    }
}

/**
 * Pairing with a desktop from the link in its Settings > Use on your phone QR code
 * (http://LAN:47190/phone?code=...): the code is redeemed once for the node's cookie.
 */
object Pairing {
    /** The pairing link in a scanned or pasted text, or null. */
    fun phoneLink(text: String): URI? {
        val t = text.trim()
        val u = runCatching { URI(t) }.getOrNull() ?: return null
        if (u.scheme != "http" && u.scheme != "https") return null
        if (u.host.isNullOrEmpty() || u.path != "/phone") return null
        val code = query(u)["code"]
        return if (code.isNullOrEmpty()) null else u
    }

    /**
     * The pairing link in [text]: the computer's http link itself, or the app link its QR code can
     * carry for the native apps, mybrahma://phone?link=<the http link, URL-encoded>.
     */
    fun anyLink(text: String): URI? {
        phoneLink(text)?.let { return it }
        val u = runCatching { URI(text.trim()) }.getOrNull() ?: return null
        if (u.scheme != "mybrahma" || u.host != "phone") return null
        return query(u)["link"]?.let { phoneLink(it) }
    }

    fun query(u: URI): Map<String, String> =
        (u.rawQuery ?: "").split('&').filter { '=' in it }.associate {
            val (k, v) = it.split('=', limit = 2)
            java.net.URLDecoder.decode(k, "UTF-8") to java.net.URLDecoder.decode(v, "UTF-8")
        }

    /** Redeems [link] for the desktop's cookie. [device] names this phone in the desktop's list. */
    fun redeem(link: URI, http: OkHttpClient, device: String): Desktop {
        val client = http.newBuilder().followRedirects(false).followSslRedirects(false).build()
        val req = Request.Builder().url(link.toString()).header("User-Agent", device)
            .post(ByteArray(0).toRequestBody()).build()
        client.newCall(req).execute().use { r ->
            val cookie = r.headers("Set-Cookie").firstNotNullOfOrNull { cookieValue(it, Desktop.COOKIE) }
            if (r.code != 303 || cookie == null) {
                throw ChatError(
                    if (r.code == 403) "This pairing code was used or has expired. Make a new one on the computer."
                    else "The computer answered ${r.code}; pairing needs a new code from its Settings."
                )
            }
            val base = "${link.scheme}://${link.host}" + (if (link.port > 0) ":${link.port}" else "")
            return Desktop(base, cookie)
        }
    }

    fun cookieValue(setCookie: String, name: String): String? {
        val first = setCookie.substringBefore(';').trim()
        val (k, v) = first.split('=', limit = 2).let { if (it.size == 2) it[0] to it[1] else return null }
        return if (k.trim() == name && v.isNotEmpty()) v else null
    }
}

/** The desktop node's chat over the LAN, as the paired phone. */
class DesktopClient(
    val desktop: Desktop,
    http: OkHttpClient,
    private val device: String = "Brahma for Android",
) : ChatEngine {
    override val where = "desktop"
    private val http = http.newBuilder().readTimeout(0, TimeUnit.MILLISECONDS).build()
    private val probe = http.newBuilder()
        .callTimeout(PROBE_MS, TimeUnit.MILLISECONDS)
        .connectTimeout(PROBE_MS, TimeUnit.MILLISECONDS)
        .build()
    @Volatile private var call: Call? = null

    private fun req(path: String) = Request.Builder()
        .url(desktop.base + path)
        .header("Cookie", "${Desktop.COOKIE}=${desktop.cookie}")
        .header("User-Agent", device)

    /** The desktop answers as this phone's node within [PROBE_MS]: /api/info with the cookie. */
    fun reachable(): Boolean = try {
        probe.newCall(req("/api/info").get().build()).execute().use { it.code == 200 }
    } catch (e: IOException) {
        false
    }

    /** The desktop's /api/info (its model and the like). */
    fun info(): Map<String, Any?> =
        probe.newCall(req("/api/info").get().build()).execute().use { r ->
            if (r.code != 200) throw ChatError("the computer answered ${r.code}")
            Json.obj(r.body?.string() ?: "{}")
        }

    override fun reply(
        turns: List<Turn>,
        attachments: List<Attachment>,
        speak: Boolean,
        sink: (Event) -> Boolean,
    ): Map<String, Any?> {
        val body = mutableMapOf<String, Any?>(
            "messages" to turns.map { mapOf("role" to it.role, "content" to it.content) },
            "source" to "chat",
            "speak" to speak,
        )
        if (attachments.isNotEmpty()) {
            body["attachments"] = attachments.map {
                mapOf("name" to it.name, "mime" to it.mime, "data_b64" to Base64.getEncoder().encodeToString(it.data))
            }
        }
        val c = http.newCall(
            req("/api/chat").post(Json.write(body).toRequestBody("application/json".toMediaType())).build()
        )
        call = c
        try {
            c.execute().use { r ->
                if (r.code == 401) throw ChatError("The computer no longer knows this phone. Pair it again from its Settings.")
                if (r.code != 200) throw ChatError("The computer answered ${r.code}.")
                val src = r.body?.source() ?: throw ChatError("empty reply")
                var done: Map<String, Any?>? = null
                while (done == null) {
                    val line = src.readUtf8Line() ?: break
                    val ev = Sse.event(line) ?: continue
                    when (ev["type"]) {
                        "token" -> if (!sink(Event.Text(ev["text"] as? String ?: ""))) { c.cancel(); break }
                        "revise" -> sink(Event.Revise(ev["text"] as? String ?: ""))
                        "speech" -> {
                            val wav = (ev["wav_b64"] as? String)?.let { Base64.getDecoder().decode(it) }
                            if (wav != null) sink(Event.Speech(ev["text"] as? String ?: "", wav))
                        }
                        "error" -> throw ChatError(ev["error"] as? String ?: "the computer's model failed")
                        "done" -> done = ev
                    }
                }
                return done ?: mapOf("reason" to "cancel")
            }
        } catch (e: IOException) {
            if (c.isCanceled()) return mapOf("reason" to "cancel")
            throw e
        } finally {
            call = null
        }
    }

    override fun cancel() {
        call?.cancel()
    }

    companion object {
        /** How long the desktop has to answer before the phone uses its own model. */
        const val PROBE_MS = 1500L
    }
}

/** Server-sent events as the desktop writes them: one `data: {json}` line per event. */
object Sse {
    fun event(line: String): Map<String, Any?>? {
        if (!line.startsWith("data:")) return null
        val payload = line.substring(5).trim()
        if (payload.isEmpty()) return null
        return runCatching { Json.obj(payload) }.getOrNull()
    }
}

/**
 * Which engine answers: the paired desktop when it answers within [DesktopClient.PROBE_MS] (on
 * the same Wi-Fi), else the default model on this device, else nothing (the app says why).
 */
class ChatRouter(
    private val desktop: () -> DesktopClient?,
    private val device: () -> ChatEngine?,
) {
    fun pick(): ChatEngine? {
        val d = desktop()
        if (d != null && d.reachable()) return d
        return device()
    }
}

/**
 * The node's model setting. Every node starts on the default model. In Settings the user can pick
 * any catalog model this device runs alone, from its latest profile (its RAM and free storage);
 * the others show as needing assist from more linked nodes.
 */
object ModelSetting {
    /** The default model until the catalog has a phone-size model. */
    const val DEFAULT = "granite-3.1-1b-a400m"

    /** A catalog model's sizes: the dense part held in RAM, and every file on disk. */
    data class Model(val key: String, val denseBytes: Long, val totalBytes: Long)

    /** The device as last profiled. */
    data class Profile(val ramBytes: Long, val freeDiskBytes: Long)

    enum class Fit {
        /** the whole model fits in RAM */
        RAM,
        /** the dense part fits in RAM, the experts stream from storage */
        DISK,
        /** needs other nodes' memory: pick it after linking devices */
        ASSIST,
    }

    /** Share of RAM the model may use: the OS and the app keep the rest. */
    const val RAM_SHARE = 0.6

    fun fit(m: Model, p: Profile, installed: Boolean = false): Fit {
        val ram = (p.ramBytes * RAM_SHARE).toLong()
        val disk = installed || m.totalBytes <= p.freeDiskBytes
        return when {
            disk && m.totalBytes <= ram -> Fit.RAM
            disk && m.denseBytes <= ram -> Fit.DISK
            else -> Fit.ASSIST
        }
    }

    /** Whether Settings lets this device pick [m] on its own. */
    fun canPick(m: Model, p: Profile, installed: Boolean = false) = fit(m, p, installed) != Fit.ASSIST

    /** The model this node runs: the saved choice when this device can run it, else the default. */
    fun current(saved: Model?, p: Profile, installed: Boolean = true): String =
        if (saved != null && canPick(saved, p, installed)) saved.key else DEFAULT
}
