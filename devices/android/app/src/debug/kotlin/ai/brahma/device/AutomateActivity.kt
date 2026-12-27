// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.AutomationArgs
import ai.brahma.attach.JsonLine
import ai.brahma.attach.Link
import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.WindowManager
import android.widget.TextView

/**
 * Debug builds only: the unattended entry for device farms. Pairs WITHOUT asking (the release
 * app always asks), benchmarks the kernel and/or serves for a while, and logs JSON lines.
 *
 *     adb shell "am start -W -n ai.brahma.device/.AutomateActivity -a ai.brahma.device.AUTOMATE \
 *         --es mode bench_then_serve --es link '<brahma-attach://...>' --ei minutes 10 --ei budget_mb 1024"
 *
 * Extras (strings or ints): mode (bench | serve | bench_then_serve), link, minutes, budget_mb,
 * charging_only (default false), allow_public (default false: a farm phone reaching a cloud
 * parent needs true), shapes (granite,qwen), threads (1,all), rows (1,8,64), encodings
 * (FP16,INT8), bench_ms (per case), stats_s (serve line period). See AutomationArgs.
 *
 * Logcat tags: BrahmaAutomate (start, phases, errors, `done`), BrahmaBench (one line per case),
 * BrahmaServe (a line every stats_s, then `summary`). The same lines go to
 * files/automation.jsonl (`adb shell run-as ai.brahma.device cat files/automation.jsonl`).
 * The link never appears in either.
 *
 * Started as an activity because Android 12+ lets an app start a foreground service only while
 * it is visible. It goes foreground at once (ServeService.ACTION_HOLD), keeps the screen on,
 * and stays open until the run ends.
 */
class AutomateActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var text: TextView

    private val ticker = object : Runnable {
        @SuppressLint("SetTextI18n")             // a debug-only status line, never translated
        override fun run() {
            text.text = "Brahma automation\n\n${AutomationRun.phase}"
            if (AutomationRun.finished) finish() else main.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        text = TextView(this).apply {
            gravity = Gravity.CENTER
            textSize = 18f
            setPadding(48, 48, 48, 48)
        }
        setContentView(text)
        handle(intent)
        main.post(ticker)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    override fun onDestroy() {
        main.removeCallbacks(ticker)
        super.onDestroy()
    }

    private fun handle(i: Intent?) {
        if (i == null || i.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return
        val extras = i.extras
        @Suppress("DEPRECATION")
        val get: (String) -> String? = { k -> extras?.get(k)?.toString() }
        // Drop the secret from the activity's intent before anything else can read it.
        i.removeExtra("link")
        setIntent(Intent(this, AutomateActivity::class.java))
        val out = AutomationOut(applicationContext)
        if (AutomationRun.active) {
            out.emit(AutomationOut.AUTO, JsonLine().put("event", "ignored").put("reason", "a run is already active").toString())
            return
        }
        val args = try {
            AutomationArgs.parse(get)
        } catch (e: IllegalArgumentException) {
            out.reset()
            out.fail("bad extras: ${e.message}")
            AutomationRun.finished = true
            return
        }
        val store = LinkStore(this)
        val linkText = args.link
        if (linkText != null) {
            store.save(Link.parse(linkText))             // debug only: no confirmation dialog
        } else if (args.mode.serve && store.load() == null) {
            out.reset()
            out.fail("not paired: pass a link extra")
            AutomationRun.finished = true
            return
        }
        val prefs = Prefs(this)
        args.budgetMb?.let { prefs.budgetMb = it }
        prefs.chargingOnly = args.chargingOnly
        DebugHooks.allowPublic = args.allowPublic

        val notifications = Build.VERSION.SDK_INT < 33 ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        // Without the permission the service still runs; its notification is only hidden.
        // A farm grants it first: adb shell pm grant ai.brahma.device android.permission.POST_NOTIFICATIONS

        // Foreground now, while this activity is visible; serving starts later from the run's thread.
        startForegroundService(Intent(this, ServeService::class.java).setAction(ServeService.ACTION_HOLD))
        AutomationRun.start(applicationContext, args, out, notifications)
    }
}
