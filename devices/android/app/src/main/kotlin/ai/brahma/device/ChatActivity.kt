// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.chat.Attachment
import ai.brahma.chat.ChatEngine
import ai.brahma.chat.ChatRouter
import ai.brahma.chat.DesktopClient
import ai.brahma.chat.Event
import ai.brahma.chat.Turn
import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import okhttp3.OkHttpClient
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue

/**
 * The chat. On the paired computer's Wi-Fi the reply comes from the computer's node (voice and
 * photos included); away from it, from the default model on this phone, with the phone's own
 * speech recognition and voice.
 */
class ChatActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private val work = Executors.newSingleThreadExecutor()
    private val http = OkHttpClient()
    private lateinit var store: ChatStore
    private lateinit var status: TextView
    private lateinit var list: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var photo: Button
    private val turns = ArrayList<Turn>()
    private var pending: Attachment? = null
    @Volatile private var engine: ChatEngine? = null
    @Volatile private var replying = false
    private var device: OfflineEngine? = null
    private var tts: TextToSpeech? = null
    private var recognizer: SpeechRecognizer? = null
    private val voice = VoiceQueue()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = ChatStore(this)
        setContentView(build())
        tts = TextToSpeech(this) {}
        handleLink(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleLink(intent)
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
    }

    override fun onDestroy() {
        engine?.cancel()
        work.shutdown()
        tts?.shutdown()
        recognizer?.destroy()
        voice.stop()
        device?.close()
        super.onDestroy()
    }

    // -- layout ----------------------------------------------------------------------------------

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun build(): View {
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(8), dp(8), dp(8))
        }
        val titles = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titles.addView(TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 20f
            setTypeface(typeface, Typeface.BOLD)
        })
        status = TextView(this).apply { textSize = 13f; setTextColor(secondary()) }
        titles.addView(status)
        bar.addView(titles, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        bar.addView(Button(this).apply {
            text = getString(R.string.chat_settings)
            setOnClickListener { startActivity(Intent(this@ChatActivity, ChatSettingsActivity::class.java)) }
        })
        root.addView(bar)

        list = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }
        scroll = ScrollView(this).apply { addView(list) }
        root.addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(4), dp(8), dp(8))
        }
        photo = Button(this).apply {
            text = getString(R.string.chat_photo)
            setOnClickListener { pickPhoto() }
        }
        input = EditText(this).apply {
            hint = getString(R.string.chat_hint)
            imeOptions = EditorInfo.IME_ACTION_SEND
            setSingleLine(false)
            maxLines = 5
            setOnEditorActionListener { _, a, _ -> if (a == EditorInfo.IME_ACTION_SEND) { sendOrStop(); true } else false }
        }
        val mic = Button(this).apply {
            text = getString(R.string.chat_mic)
            setOnClickListener { listen() }
        }
        send = Button(this).apply {
            text = getString(R.string.chat_send)
            setOnClickListener { sendOrStop() }
        }
        row.addView(photo)
        row.addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        row.addView(mic)
        row.addView(send)
        root.addView(row)
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = if (Build.VERSION.SDK_INT >= 30) insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
            else null
            if (bars != null) v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        return root
    }

    private fun secondary() = resources.getColor(android.R.color.darker_gray, theme)

    private fun bubble(text: String, mine: Boolean): TextView {
        val tv = TextView(this).apply {
            this.text = text
            textSize = 16f
            setTextIsSelectable(true)
            setPadding(dp(12), dp(8), dp(12), dp(8))
            background = GradientDrawable().apply {
                cornerRadius = dp(14).toFloat()
                setColor(if (mine) 0x333D6BE0 else 0x14000000)
            }
        }
        val lp = LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply {
            topMargin = dp(6)
            gravity = if (mine) Gravity.END else Gravity.START
        }
        list.addView(tv, lp)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        return tv
    }

    // -- where replies come from -----------------------------------------------------------------

    private fun deviceEngine(): ChatEngine? {
        device?.let { if (it.model == store.currentModel()) return it }
        device?.close()
        device = null
        val key = store.currentModel()
        if (!store.installed(key)) return null
        val budget = (store.profile().ramBytes / 4 / (1 shl 20)).toInt().coerceIn(256, 4096)
        device = runCatching {
            OfflineEngine.open(store.modelDir(key), budget, Runtime.getRuntime().availableProcessors().coerceAtMost(6))
        }.getOrNull()
        return device
    }

    private fun router() = ChatRouter({ store.desktop?.let { DesktopClient(it, http, deviceName()) } }, { deviceEngine() })

    private fun deviceName() = "Brahma for Android (${Build.MANUFACTURER} ${Build.MODEL})"

    private fun refreshStatus() {
        work.execute {
            val e = router().pick()
            main.post { status.text = statusText(e) }
        }
    }

    private fun statusText(e: ChatEngine?) = when {
        e == null && store.desktop == null -> getString(R.string.chat_none)
        e == null -> getString(R.string.chat_none_away)
        e.where == "desktop" -> getString(R.string.chat_on_computer)
        else -> getString(R.string.chat_on_phone, store.currentModel())
    }

    // -- sending ---------------------------------------------------------------------------------

    private fun sendOrStop() {
        if (replying) {
            engine?.cancel()
            return
        }
        val text = input.text.toString().trim()
        if (text.isEmpty() && pending == null) return
        input.setText("")
        val att = pending
        pending = null
        photo.text = getString(R.string.chat_photo)
        bubble(if (att != null) "$text\n[${att.name}]".trim() else text, true)
        turns.add(Turn("user", text))
        val out = bubble("…", false)
        replying = true
        send.text = getString(R.string.chat_stop)
        val speak = store.speak
        val history = turns.toList()
        work.execute {
            val e = router().pick()
            engine = e
            main.post { status.text = statusText(e) }
            val reply = StringBuilder()
            val result = runCatching {
                if (e == null) error(statusText(null))
                if (att != null && e.where != "desktop") error(getString(R.string.chat_photo_needs_computer))
                e.reply(history, listOfNotNull(att), speak && e.where == "desktop") { ev ->
                    when (ev) {
                        is Event.Text -> reply.append(ev.text)
                        is Event.Revise -> { reply.setLength(0); reply.append(ev.text) }
                        is Event.Speech -> voice.play(ev.wav)
                    }
                    val now = reply.toString()
                    main.post { out.text = now }
                    true
                }
            }
            main.post {
                replying = false
                engine = null
                send.text = getString(R.string.chat_send)
                result.onFailure { out.text = it.message ?: it.toString() }
                result.onSuccess {
                    turns.add(Turn("assistant", reply.toString()))
                    if (speak && e?.where == "device") {
                        tts?.speak(reply.toString(), TextToSpeech.QUEUE_FLUSH, null, "reply")
                    }
                }
            }
        }
    }

    // -- photos ----------------------------------------------------------------------------------

    private fun pickPhoto() {
        val pick = Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE)
        val shot = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, CaptureProvider.uri(this))
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
        startActivityForResult(Intent.createChooser(pick, getString(R.string.chat_photo)).putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(shot)), REQ_PHOTO)
    }

    @Deprecated("framework Activity result API (no AndroidX)")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_PHOTO || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: CaptureProvider.uri(this)
        val bytes = runCatching { contentResolver.openInputStream(uri)?.use { it.readBytes() } }.getOrNull()
        if (bytes == null || bytes.isEmpty()) return
        val mime = contentResolver.getType(uri) ?: "image/jpeg"
        pending = Attachment(if (mime == "image/png") "photo.png" else "photo.jpg", mime, bytes)
        photo.text = getString(R.string.chat_photo_ready)
    }

    // -- voice -----------------------------------------------------------------------------------

    private fun listen() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_MIC)
            return
        }
        val r = recognizer ?: (
            if (Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(this))
                SpeechRecognizer.createOnDeviceSpeechRecognizer(this)
            else if (SpeechRecognizer.isRecognitionAvailable(this)) SpeechRecognizer.createSpeechRecognizer(this)
            else null
            )?.also { recognizer = it }
        if (r == null) {
            Toast.makeText(this, R.string.chat_no_speech, Toast.LENGTH_LONG).show()
            return
        }
        r.setRecognitionListener(object : RecognitionListener {
            override fun onResults(results: Bundle) {
                val text = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull() ?: return
                input.setText(text)
                sendOrStop()
            }
            override fun onPartialResults(partial: Bundle) {
                partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.let { input.setText(it) }
            }
            override fun onError(error: Int) {
                status.text = getString(R.string.chat_speech_error, error)
            }
            override fun onReadyForSpeech(params: Bundle?) { status.text = getString(R.string.chat_listening) }
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() { refreshStatus() }
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        r.startListening(
            Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        )
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        if (requestCode == REQ_MIC && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) listen()
    }

    /** The computer's spoken sentences, played one after another as they arrive. */
    private inner class VoiceQueue {
        private val q = LinkedBlockingQueue<ByteArray>()
        private var player: MediaPlayer? = null
        private var n = 0

        fun play(wav: ByteArray) {
            q.add(wav)
            main.post { if (player == null) next() }
        }

        private fun next() {
            val wav = q.poll() ?: return
            val f = File(cacheDir, "speech-${n++ % 4}.wav").apply { writeBytes(wav) }
            player = MediaPlayer().apply {
                setDataSource(f.path)
                setOnCompletionListener { it.release(); player = null; next() }
                prepare()
                start()
            }
        }

        fun stop() {
            q.clear()
            player?.release()
            player = null
        }
    }

    // -- pairing links ---------------------------------------------------------------------------

    /** mybrahma://phone?link=<the computer's pairing link>, from its QR code: ask, then pair. */
    private fun handleLink(intent: Intent?) {
        val link = PairLinks.phoneLink(intent?.data) ?: return
        ChatSettingsActivity.confirmPair(this, link, http, deviceName()) { refreshStatus() }
    }

    companion object {
        private const val REQ_PHOTO = 7
        private const val REQ_MIC = 8
    }
}
