// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.Link
import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.View
import android.view.WindowInsets
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.concurrent.Executors

/**
 * One screen for phones and tablets in both orientations (res/layout and res/layout-w600dp):
 * pair, start or stop, and the live status of the service.
 */
class MainActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var prefs: Prefs
    private lateinit var store: LinkStore
    private var paired: Link? = null

    private lateinit var state: TextView
    private lateinit var detail: TextView
    private lateinit var startStop: Button
    private lateinit var pairedInfo: TextView
    private lateinit var linkInput: EditText
    private lateinit var budget: EditText
    private lateinit var chargingOnly: Switch
    private lateinit var forget: Button
    private val values = HashMap<Int, TextView>()
    private lateinit var nodeState: TextView
    private lateinit var nodeDetail: TextView
    private lateinit var nodeButton: Button
    private val probe = Executors.newSingleThreadExecutor()
    @Volatile private var node = NodeView(false, "", "")
    private var probing = false
    private var ticks = 0

    private val ticker = object : Runnable {
        override fun run() {
            if (ticks++ % 2 == 0) probeNode()
            render()
            main.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        prefs = Prefs(this)
        store = LinkStore(this)
        paired = store.load()

        state = findViewById(R.id.state)
        detail = findViewById(R.id.detail)
        startStop = findViewById(R.id.start_stop)
        pairedInfo = findViewById(R.id.paired_info)
        linkInput = findViewById(R.id.link_input)
        budget = findViewById(R.id.budget)
        chargingOnly = findViewById(R.id.charging_only)
        forget = findViewById(R.id.forget)
        for (id in VALUE_IDS) values[id] = findViewById(id)
        nodeState = findViewById(R.id.node_state)
        nodeDetail = findViewById(R.id.node_detail)
        nodeButton = findViewById(R.id.node_start_stop)
        nodeButton.setOnClickListener { onNodeStartStop() }

        applyInsets(findViewById(R.id.root))

        startStop.setOnClickListener { onStartStop() }
        findViewById<Button>(R.id.paste).setOnClickListener { pasteFromClipboard() }
        findViewById<Button>(R.id.pair).setOnClickListener { confirmPair(linkInput.text.toString(), fromInput = true) }
        forget.setOnClickListener { confirmForget() }
        findViewById<Button>(R.id.battery).setOnClickListener { openBatterySettings() }

        chargingOnly.isChecked = prefs.chargingOnly
        chargingOnly.setOnCheckedChangeListener { _, on ->
            prefs.chargingOnly = on
            ServeService.refresh(this)
        }
        budget.setText(getString(R.string.number, prefs.budgetMb))
        budget.setOnEditorActionListener { _, action, _ ->
            if (action == EditorInfo.IME_ACTION_DONE) saveBudget()
            false
        }
        budget.setOnFocusChangeListener { _, has -> if (!has) saveBudget() }

        handleIntent(intent)
        render()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    private val nodeBinding = object : android.content.ServiceConnection {
        override fun onServiceConnected(name: android.content.ComponentName?, service: android.os.IBinder?) {}
        override fun onServiceDisconnected(name: android.content.ComponentName?) {}
    }
    private var bound = false

    override fun onResume() {
        super.onResume()
        main.post(ticker)
        // No BIND_AUTO_CREATE: binding never starts the node, it only raises a running node's priority.
        bound = bindService(Intent(this, NodeService::class.java), nodeBinding, BIND_IMPORTANT)
    }

    override fun onPause() {
        main.removeCallbacks(ticker)
        if (bound) unbindService(nodeBinding)
        bound = false
        super.onPause()
    }

    override fun onDestroy() {
        probe.shutdownNow()
        super.onDestroy()
    }

    /** Edge-to-edge (enforced at targetSdk 35 on Android 15+): pad for bars, cutouts and the keyboard. */
    private fun applyInsets(root: View) {
        val l0 = root.paddingLeft
        val t0 = root.paddingTop
        val r0 = root.paddingRight
        val b0 = root.paddingBottom
        root.setOnApplyWindowInsetsListener { v, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
                v.setPadding(l0 + i.left, t0 + i.top, r0 + i.right, b0 + i.bottom)
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(l0 + insets.systemWindowInsetLeft, t0 + insets.systemWindowInsetTop,
                    r0 + insets.systemWindowInsetRight, b0 + insets.systemWindowInsetBottom)
            }
            insets
        }
        root.requestApplyInsets()
    }

    /** A tapped or scanned brahma-attach:// link: always ask before pairing. */
    private fun handleIntent(i: Intent?) {
        if (i == null || i.action != Intent.ACTION_VIEW) return
        val data = i.data ?: return
        // Relaunching from Recents replays the original intent; never act on that again.
        if (i.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return
        if (data.scheme != Link.SCHEME) return
        val text = data.toString()
        setIntent(Intent(this, MainActivity::class.java))   // drop the secret from the activity's intent
        confirmPair(text, fromInput = false)
    }

    private fun confirmPair(text: String, fromInput: Boolean) {
        val link = try {
            Link.parse(text)
        } catch (e: IllegalArgumentException) {
            toast(e.message ?: "not a pairing link")
            return
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.confirm_pair_title)
            .setMessage(getString(R.string.confirm_pair_body, parentLabel(link.endpoint(), link.nodeId), link.name.ifEmpty { "(unnamed)" }, link.deviceId))
            .setPositiveButton(R.string.yes_pair) { _, _ -> pair(link, text, fromInput) }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun pair(link: Link, text: String, fromInput: Boolean) {
        ServeService.stop(this)
        store.save(link)
        paired = link
        if (fromInput) linkInput.text.clear()
        // Leave no copy of the secret on the clipboard.
        val cm = getSystemService(ClipboardManager::class.java)
        val clip = cm.primaryClip
        if (clip != null && clip.itemCount > 0 && clip.getItemAt(0).coerceToText(this)?.toString()?.trim() == text.trim()) {
            cm.clearPrimaryClip()
        }
        toast(getString(R.string.paired))
        render()
    }

    private fun confirmForget() {
        AlertDialog.Builder(this)
            .setTitle(R.string.confirm_forget_title)
            .setMessage(R.string.confirm_forget_body)
            .setPositiveButton(R.string.yes_forget) { _, _ ->
                ServeService.stop(this)
                store.clear()
                paired = null
                render()
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun pasteFromClipboard() {
        val clip = getSystemService(ClipboardManager::class.java).primaryClip
        val text = if (clip != null && clip.itemCount > 0) clip.getItemAt(0).coerceToText(this)?.toString() else null
        if (text.isNullOrBlank()) {
            toast(getString(R.string.clipboard_empty))
            return
        }
        linkInput.setText(text.trim())
    }

    private fun onStartStop() {
        if (ServingStatus.snapshot.running) {
            ServeService.stop(this)
        } else {
            if (paired == null) return
            if (node.running) NodeService.stop(this)       // one mode at a time: both want the memory
            saveBudget()
            if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
            }
            ServeService.start(this)       // runs without the permission too; the notification is then hidden
        }
        main.postDelayed({ render() }, 300)
    }

    private fun onNodeStartStop() {
        if (node.running) {
            NodeService.stop(this)
        } else {
            if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 2)
            }
            NodeService.start(this)
        }
        // Stopping: the button stays off until the probe sees the :node process gone. A Start in
        // those seconds would reach the process that is shutting down and be lost.
        node = NodeView(true, getString(if (node.running) R.string.node_stopping else R.string.node_starting), "")
        render()
    }

    /** The node's state, read off the main thread (its /api over 127.0.0.1). */
    private fun probeNode() {
        if (probing) return
        probing = true
        probe.execute {
            val v = NodeProbe.read(applicationContext)
            main.post {
                probing = false
                node = v
                if (v.running && v.state == getString(R.string.node_running)) StartupSound.play(applicationContext)
                render()
            }
        }
    }

    private fun renderNode() {
        val model = NodeService.modelDir(this)
        val hasRuntime = NodeService.runtimeBuild(this) != null
        val hasModel = File(model, "arch.json").isFile
        nodeState.text = node.state.ifEmpty { getString(R.string.node_stopped) }
        nodeDetail.text = when {
            !hasRuntime -> getString(R.string.node_no_runtime)
            !hasModel && !node.running -> getString(R.string.node_no_model, model.path)
            node.detail.isNotEmpty() -> node.detail
            else -> getString(R.string.node_help, model.path)
        }
        nodeButton.isEnabled = (node.running || (hasRuntime && hasModel)) && node.state != getString(R.string.node_stopping)
        nodeButton.setText(if (node.running) R.string.node_stop else R.string.node_start)
    }

    private fun saveBudget() {
        val v = budget.text.toString().toIntOrNull() ?: return
        val clamped = v.coerceIn(Prefs.MIN_BUDGET_MB, Prefs.MAX_BUDGET_MB)
        if (clamped != v) budget.setText(getString(R.string.number, clamped))
        if (clamped != prefs.budgetMb) {
            prefs.budgetMb = clamped
            ServeService.refresh(this)
        }
    }

    private fun openBatterySettings() {
        try {
            startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
        } catch (_: ActivityNotFoundException) {
            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
        }
    }

    private fun render() {
        renderNode()
        val s = ServingStatus.snapshot
        val p = paired
        pairedInfo.text = when {
            p == null -> getString(R.string.unpaired)
            p.name.isNotEmpty() -> getString(R.string.v_paired_named, p.name, p.endpoint(), p.deviceId)
            else -> getString(R.string.v_paired, p.endpoint(), p.deviceId)
        }
        forget.isEnabled = p != null
        startStop.isEnabled = p != null || s.running
        startStop.setText(if (s.running) R.string.stop else R.string.start)
        state.text = when {
            p == null && !s.running -> getString(R.string.not_paired)
            else -> s.state.replaceFirstChar { it.uppercase() }
        }
        detail.text = s.detail
        detail.visibility = if (s.detail.isEmpty()) View.GONE else View.VISIBLE
        val none = getString(R.string.none)
        values.getValue(R.id.v_parent).text = s.parent.ifEmpty { p?.endpoint() ?: none }
        values.getValue(R.id.v_experts).text = getString(R.string.v_experts, s.experts, s.heldMb)
        values.getValue(R.id.v_calls).text = getString(R.string.v_calls, s.calls, s.itemsOk)
        values.getValue(R.id.v_fallbacks).text = getString(R.string.v_fallbacks, s.fallbacks, s.notHosted, s.overloaded, s.dropped)
        values.getValue(R.id.v_mean).text = if (s.calls == 0L) none else getString(R.string.v_mean, s.meanMs)
        values.getValue(R.id.v_charging).text = getString(if (!s.running) R.string.none else if (s.charging) R.string.yes else R.string.no)
        values.getValue(R.id.v_thermal).text = s.thermal.ifEmpty { none }
        values.getValue(R.id.v_budget).text =
            if (s.running) getString(R.string.v_budget_running, s.budgetMb, prefs.budgetMb) else getString(R.string.v_budget_setting, prefs.budgetMb)
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private companion object {
        val VALUE_IDS = intArrayOf(
            R.id.v_parent, R.id.v_experts, R.id.v_calls, R.id.v_fallbacks, R.id.v_mean, R.id.v_charging, R.id.v_thermal, R.id.v_budget,
        )
    }
}
