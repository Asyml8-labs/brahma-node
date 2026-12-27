// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.chat.Desktop
import ai.brahma.chat.ModelSetting
import android.app.ActivityManager
import android.content.Context
import java.io.File

/** The chat's settings: the paired desktop, the model setting and voice. */
class ChatStore(context: Context) {
    private val ctx = context.applicationContext
    private val p = ctx.getSharedPreferences("chat", Context.MODE_PRIVATE)

    var desktop: Desktop?
        get() {
            val base = p.getString("desktop_base", null) ?: return null
            val cookie = p.getString("desktop_cookie", null) ?: return null
            return Desktop(base, cookie)
        }
        set(d) = p.edit().apply {
            if (d == null) remove("desktop_base").remove("desktop_cookie")
            else putString("desktop_base", d.base).putString("desktop_cookie", d.cookie)
        }.apply()

    /** Speak replies aloud. */
    var speak: Boolean
        get() = p.getBoolean("speak", false)
        set(v) = p.edit().putBoolean("speak", v).apply()

    /** The model picked in Settings (null: the default). */
    var savedModel: String?
        get() = p.getString("model", null)
        set(v) = p.edit().putString("model", v).apply()

    /** This device as last profiled: RAM and the storage free for models. */
    fun profile(): ModelSetting.Profile {
        val mi = ActivityManager.MemoryInfo()
        (ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi)
        return ModelSetting.Profile(mi.totalMem, modelsDir().usableSpace)
    }

    fun modelsDir(): File = File(ctx.filesDir, "models").also { it.mkdirs() }

    fun modelDir(key: String) = File(modelsDir(), key)

    fun installed(key: String) = File(modelDir(key), "arch.json").isFile &&
        File(modelDir(key), "tokenizer/tokenizer_config.json").isFile

    /** The model this node runs now. */
    fun currentModel(): String {
        val saved = PhoneCatalog.models.firstOrNull { it.key == savedModel }
        return ModelSetting.current(saved, profile(), saved != null && installed(saved.key))
    }
}

/** Models a phone can download. Sizes are the published folders' (dense in RAM at Q8_0, files on disk). */
object PhoneCatalog {
    private const val MB = 1L shl 20

    data class Entry(val model: ModelSetting.Model, val title: String)

    val entries = listOf(
        Entry(ModelSetting.Model(ModelSetting.DEFAULT, denseBytes = 400 * MB, totalBytes = 2900 * MB),
            "Granite 3.1 1B (default)"),
    )
    val models get() = entries.map { it.model }

    /** Where a model's folder and manifest are published. */
    fun url(key: String) = "https://dl.mybrahma.com/models/$key"
}
