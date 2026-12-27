// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.chat.ModelDownload
import ai.brahma.chat.ModelSetting
import ai.brahma.chat.Pairing
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Typeface
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import okhttp3.OkHttpClient
import java.net.URI
import java.util.concurrent.Executors

/**
 * The chat's settings: the computer this phone is paired with, the model (every node starts on the
 * default; models this phone can't run alone are marked as needing assist from linked devices),
 * voice, and lending this phone's memory to the computer.
 */
class ChatSettingsActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private val work = Executors.newSingleThreadExecutor()
    private val http = OkHttpClient()
    private lateinit var store: ChatStore
    private lateinit var col: LinearLayout
    @Volatile private var downloading = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = ChatStore(this)
        col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val p = (20 * resources.displayMetrics.density).toInt()
            setPadding(p, p, p, p)
        }
        setContentView(ScrollView(this).apply { addView(col) })
        render()
    }

    override fun onDestroy() {
        downloading = false
        work.shutdown()
        super.onDestroy()
    }

    private fun section(title: Int) = col.addView(TextView(this).apply {
        setText(title)
        textSize = 18f
        setTypeface(typeface, Typeface.BOLD)
        setPadding(0, (20 * resources.displayMetrics.density).toInt(), 0, 0)
    })

    private fun text(s: String) = TextView(this).apply { text = s; textSize = 15f }.also { col.addView(it) }

    private fun button(label: String, onClick: () -> Unit) =
        Button(this).apply { text = label; setOnClickListener { onClick() } }
            .also { col.addView(it, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT)) }

    private fun render() {
        col.removeAllViews()

        section(R.string.set_computer)
        val d = store.desktop
        if (d != null) {
            text(getString(R.string.set_paired, URI(d.base).host))
            button(getString(R.string.set_forget)) { store.desktop = null; render() }
        } else {
            text(getString(R.string.set_pair_help))
            val link = EditText(this).apply { hint = getString(R.string.set_pair_hint); setSingleLine() }
            col.addView(link, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            button(getString(R.string.set_pair)) {
                val u = Pairing.anyLink(link.text.toString())
                if (u == null) text(getString(R.string.set_pair_bad))
                else confirmPair(this, u, http, "Brahma for Android (${android.os.Build.MODEL})") { render() }
            }
        }

        section(R.string.set_model)
        val profile = store.profile()
        val current = store.currentModel()
        text(getString(R.string.set_model_help))
        for (e in PhoneCatalog.entries) {
            val installed = store.installed(e.model.key)
            val fit = ModelSetting.fit(e.model, profile, installed)
            val line = buildString {
                append(e.title)
                if (e.model.key == current) append(" · ").append(getString(R.string.set_in_use))
                append(" · ").append(
                    getString(
                        when (fit) {
                            ModelSetting.Fit.RAM -> R.string.fit_ram
                            ModelSetting.Fit.DISK -> R.string.fit_disk
                            ModelSetting.Fit.ASSIST -> R.string.fit_assist
                        }
                    )
                )
            }
            text(line)
            when {
                fit == ModelSetting.Fit.ASSIST -> {}
                !installed -> button(getString(R.string.set_download, e.model.totalBytes shr 20)) { download(e.model.key) }
                e.model.key != current -> button(getString(R.string.set_use)) { store.savedModel = e.model.key; render() }
            }
        }

        section(R.string.set_voice)
        col.addView(Switch(this).apply {
            setText(R.string.set_speak)
            isChecked = store.speak
            setOnCheckedChangeListener { _, on -> store.speak = on }
        })

        section(R.string.set_lend)
        text(getString(R.string.set_lend_help))
        button(getString(R.string.set_lend_open)) { startActivity(Intent(this, MainActivity::class.java)) }
    }

    private fun onWifi(): Boolean {
        val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) || caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
    }

    private fun download(key: String) {
        if (downloading) return
        if (!onWifi()) {
            AlertDialog.Builder(this).setMessage(R.string.set_wifi_only).setPositiveButton(android.R.string.ok, null).show()
            return
        }
        downloading = true
        val progress = text(getString(R.string.set_downloading, 0))
        work.execute {
            val r = runCatching {
                val dl = ModelDownload(http, PhoneCatalog.url(key), store.modelDir(key))
                dl.run(dl.manifest()) { done, total ->
                    val pct = if (total > 0) (done * 100 / total).toInt() else 0
                    main.post { progress.text = getString(R.string.set_downloading, pct) }
                    downloading
                }
            }
            main.post {
                downloading = false
                r.onFailure { progress.text = getString(R.string.set_download_failed, it.message ?: "") }
                r.onSuccess { if (it) render() }
            }
        }
    }

    companion object {
        /** Asks, then redeems the computer's pairing link and keeps its cookie. */
        fun confirmPair(a: Activity, link: URI, http: OkHttpClient, device: String, done: () -> Unit) {
            AlertDialog.Builder(a)
                .setTitle(R.string.pair_title)
                .setMessage(a.getString(R.string.pair_message, link.host))
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.set_pair) { _, _ ->
                    Executors.newSingleThreadExecutor().execute {
                        val r = runCatching { Pairing.redeem(link, http, device) }
                        a.runOnUiThread {
                            r.onSuccess { ChatStore(a).desktop = it; done() }
                            r.onFailure {
                                AlertDialog.Builder(a).setMessage(it.message).setPositiveButton(android.R.string.ok, null).show()
                            }
                        }
                    }
                }
                .show()
        }
    }
}
