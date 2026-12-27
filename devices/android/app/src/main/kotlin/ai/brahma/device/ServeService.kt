// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.AttachClient
import ai.brahma.attach.AttachConfig
import ai.brahma.attach.AttachState
import ai.brahma.attach.Link
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.util.Log

/**
 * Serving runs here, in a foreground service with an ongoing notification (type specialUse; see
 * the manifest). Holds a partial wake lock while it may serve, pauses while unplugged when "serve
 * only while charging" is on, and tells the parent when charging, thermal state or the memory
 * budget changes. Logs state only, never rows, keys or the link.
 */
class ServeService : Service() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var prefs: Prefs
    private lateinit var env: AndroidEnv
    private var client: AttachClient? = null
    private var link: Link? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wakeLockAt = 0L
    private var lastNote = ""
    private var lastNoteAt = 0L
    private var thermalListener: PowerManager.OnThermalStatusChangedListener? = null
    private var foreground = false

    private val battery = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            val plugged = i.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
            if (plugged != env.plugged) {
                env.plugged = plugged
                applyGates()
            }
        }
    }

    private val ticker = object : Runnable {
        override fun run() {
            publish()
            main.postDelayed(this, 1000)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)
        env = AndroidEnv(this, prefs)
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                shutdown("stopped")
                return START_NOT_STICKY
            }
            ACTION_REFRESH -> {
                if (client != null) applyGates()
                return START_NOT_STICKY
            }
            ACTION_HOLD -> {
                // Debug builds only (DebugHooks): foreground and awake while the benchmark runs,
                // so serving can start later without a background foreground-service start.
                goForeground(getString(R.string.notif_title), "Benchmarking")
                if (!BuildConfig.DEBUG) {
                    shutdown("not supported")
                    return START_NOT_STICKY
                }
                if (client == null) {
                    setWakeLock(true)
                    ServingStatus.snapshot = ServingSnapshot(running = true, state = "benchmarking")
                }
                return START_NOT_STICKY
            }
        }
        // ACTION_START. Go foreground first: Android requires it within seconds of a
        // startForegroundService. A plain startService (debug automation, already foreground
        // from ACTION_HOLD) must not call it again from the background.
        if (!foreground || intent?.getBooleanExtra(EXTRA_VIA_FGS, false) == true) {
            goForeground(getString(R.string.notif_title), "Starting")
        }
        if (client != null) return START_NOT_STICKY
        val l = LinkStore(this).load()
        if (l == null) {
            shutdown("not paired")
            return START_NOT_STICKY
        }
        link = l
        val c = try {
            AttachClient(
                l, env, AshmemAllocator(),
                AttachConfig(
                    log = { Log.i(TAG, it) },
                    // Both false/null in release builds, where BuildConfig.DEBUG is a constant.
                    requirePrivateAddress = !(BuildConfig.DEBUG && DebugHooks.allowPublic),
                    onComputed = if (BuildConfig.DEBUG) DebugHooks.onComputed else null,
                ),
            )
        } catch (e: IllegalArgumentException) {
            ServingStatus.snapshot = ServingSnapshot(running = false, state = "refused", detail = e.message ?: "bad link")
            shutdown("bad link")
            return START_NOT_STICKY
        }
        client = c
        registerReceiver(battery, IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.let {
            env.plugged = it.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
        }
        val pm = getSystemService(PowerManager::class.java)
        env.androidThermal = pm.currentThermalStatus
        val tl = PowerManager.OnThermalStatusChangedListener { s ->
            env.androidThermal = s
            applyGates()
        }
        pm.addThermalStatusListener(mainExecutor, tl)
        thermalListener = tl
        c.start()
        applyGates()
        main.post(ticker)
        return START_NOT_STICKY
    }

    /** Charging and thermal gates, wake lock, and Capabilities for the parent. Main thread. */
    private fun applyGates() {
        val c = client ?: return
        if (prefs.chargingOnly && !env.plugged) c.pause(NOT_CHARGING) else c.resume(NOT_CHARGING)
        c.capabilitiesChanged()                  // sends Capabilities if changed; Goodbye at critical thermal
        val mayServe = !(prefs.chargingOnly && !env.plugged) && env.thermal() < 3
        setWakeLock(mayServe)
        publish()
    }

    private fun setWakeLock(on: Boolean) {
        if (on) {
            val wl = wakeLock ?: getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "brahma:serving").also {
                    it.setReferenceCounted(false)
                    wakeLock = it
                }
            val now = System.currentTimeMillis()
            // Timed, refreshed by the ticker: a crash or bug can never hold the CPU awake for long.
            if (!wl.isHeld || now - wakeLockAt > WAKE_REFRESH_MS) {
                wl.acquire(WAKE_TIMEOUT_MS)
                wakeLockAt = now
            }
        } else {
            wakeLock?.let { if (it.isHeld) it.release() }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        @Suppress("DEPRECATION")
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) client?.capabilitiesChanged()
    }

    private fun publish() {
        val c = client ?: return
        val s = c.stats()
        ServingStatus.stats = s
        val l = link
        val waiting = c.isPaused(NOT_CHARGING)
        if (s.state == AttachState.SERVING) StartupSound.play(applicationContext)
        val state = when {
            waiting -> "waiting for a charger"
            s.state == AttachState.SERVING -> "serving"
            s.state == AttachState.PAUSED -> "paused"
            else -> s.state.name.lowercase()
        }
        ServingStatus.snapshot = ServingSnapshot(
            running = true,
            state = state,
            detail = if (s.state == AttachState.SERVING) "" else s.detail,
            parent = if (l == null) "" else parentLabel(l.endpoint(), if (s.parentNodeId != 0L) s.parentNodeId else l.nodeId),
            experts = s.expertsHeld,
            heldMb = s.heldBytes shr 20,
            budgetMb = (if (s.budgetBytes > 0) s.budgetBytes else env.budgetBytes(0)) shr 20,
            calls = s.callsServed,
            itemsOk = s.itemsOk,
            fallbacks = s.fallbacks,
            notHosted = s.itemsNotHosted,
            overloaded = s.itemsOverloaded,
            dropped = s.callsDropped,
            meanMs = s.meanComputeMs,
            charging = env.plugged,
            thermal = AndroidEnv.thermalName(env.androidThermal),
        )
        if (env.thermal() < 3 && !(prefs.chargingOnly && !env.plugged)) setWakeLock(true)
        val text = when (state) {
            "serving" -> "${s.expertsHeld} experts, ${s.callsServed} calls, %.1f ms mean".format(s.meanComputeMs)
            else -> state.replaceFirstChar { it.uppercase() }
        }
        val now = System.currentTimeMillis()
        if (text != lastNote && now - lastNoteAt > 5000) {   // stay well under notification rate limits
            lastNote = text
            lastNoteAt = now
            getSystemService(NotificationManager::class.java).notify(NOTE_ID, note(getString(R.string.notif_title), text))
        }
    }

    private fun shutdown(reason: String) {
        main.removeCallbacks(ticker)
        client?.let {
            it.close()                            // Goodbye, close, free all weights
            ServingStatus.stats = it.stats()      // final counters, after the last call
            try {
                unregisterReceiver(battery)
            } catch (_: IllegalArgumentException) {
            }
            thermalListener?.let { tl -> getSystemService(PowerManager::class.java).removeThermalStatusListener(tl) }
        }
        client = null
        thermalListener = null
        setWakeLock(false)
        val old = ServingStatus.snapshot
        ServingStatus.snapshot = old.copy(running = false, state = if (old.state == "refused") old.state else "stopped",
            detail = if (old.state == "refused") old.detail else reason)
        stopForeground(STOP_FOREGROUND_REMOVE)
        foreground = false
        stopSelf()
    }

    override fun onDestroy() {
        if (client != null) shutdown("stopped")
        super.onDestroy()
    }

    private fun createChannel() {
        val ch = NotificationChannel(CHANNEL, getString(R.string.channel_name), NotificationManager.IMPORTANCE_LOW)
        ch.description = getString(R.string.channel_desc)
        ch.setShowBadge(false)
        getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
    }

    private fun note(title: String, text: String): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, ServeService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val b = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_serving)
            .setContentTitle(title)
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(Notification.CATEGORY_SERVICE)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, getString(R.string.stop), stop).build())
        if (Build.VERSION.SDK_INT >= 31) b.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
        return b.build()
    }

    private fun goForeground(title: String, text: String) {
        val n = note(title, text)
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTE_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTE_ID, n)
        }
        foreground = true
    }

    companion object {
        private const val TAG = "BrahmaServe"
        private const val CHANNEL = "serving"
        private const val NOTE_ID = 1
        private const val NOT_CHARGING = "not charging"
        private const val WAKE_TIMEOUT_MS = 30 * 60 * 1000L
        private const val WAKE_REFRESH_MS = 10 * 60 * 1000L
        const val ACTION_START = "ai.brahma.device.action.START"
        const val ACTION_STOP = "ai.brahma.device.action.STOP"
        const val ACTION_REFRESH = "ai.brahma.device.action.REFRESH"

        /** Debug builds only: go foreground and hold a wake lock without connecting yet. */
        const val ACTION_HOLD = "ai.brahma.device.action.HOLD"
        private const val EXTRA_VIA_FGS = "via_fgs"

        fun start(context: Context) {
            context.startForegroundService(
                Intent(context, ServeService::class.java).setAction(ACTION_START).putExtra(EXTRA_VIA_FGS, true),
            )
        }

        fun stop(context: Context) {
            if (ServingStatus.snapshot.running) context.startService(Intent(context, ServeService::class.java).setAction(ACTION_STOP))
        }

        fun refresh(context: Context) {
            if (ServingStatus.snapshot.running) context.startService(Intent(context, ServeService::class.java).setAction(ACTION_REFRESH))
        }
    }
}
