// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.node.NodeRuntime
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.system.Os
import android.util.Log
import java.io.File
import java.security.SecureRandom

/**
 * The full node (docs/android-node.md), in its own process (":node" in the manifest): CPython can
 * start only once per process, so stopping the node ends the process, and the UI's process and the
 * light host never share its memory. Foreground service, type specialUse, with a partial wake lock
 * while the node runs.
 */
class NodeService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    @Volatile private var started = false

    // The open app binds with BIND_IMPORTANT (MainActivity): Android then schedules this process
    // like the screen the user is looking at, not as a background foreground-service.
    override fun onBind(intent: Intent?): IBinder = android.os.Binder()

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        goForeground(getString(R.string.node_notif_starting))
        if (intent?.action == ACTION_STOP) {
            stopNode()
            return START_NOT_STICKY
        }
        if (started) return START_NOT_STICKY
        started = true
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "brahma:node").apply { acquire(WAKE_MS) }
        Thread({ run() }, "python").start()
        return START_NOT_STICKY
    }

    private fun run() {
        val rt = NodeRuntime(filesDir)
        val rc = try {
            val build = runtimeBuild(this) ?: throw IllegalStateException("this build has no node runtime")
            if (rt.install(build) { assets.open(ASSET_ZIP) }) Log.i(TAG, "runtime $build unpacked")
            val model = modelDir(this)
            if (!File(model, "arch.json").isFile) throw IllegalStateException("no model in $model")
            File(rt.root, "tmp").mkdirs()
            rt.home.mkdirs()
            for ((k, v) in rt.environment(meshKey(rt))) Os.setenv(k, v, true)
            rt.log.delete()
            goForeground(getString(R.string.node_notif_running))
            runPython(rt.libpython.path, rt.log.path, rt.args(model))
        } catch (e: Exception) {
            Log.e(TAG, "node did not start: ${e.message}")
            rt.log.appendText("node did not start: ${e.message}\n")
            -1
        }
        Log.i(TAG, "node exited ($rc)")
        rt.log.appendText("node exited ($rc)\n")
        wakeLock?.let { if (it.isHeld) it.release() }
        stopForeground(STOP_FOREGROUND_REMOVE)
        Process.killProcess(Process.myPid())        // CPython cannot start again in this process
    }

    /** SIGTERM: the node's own handler stops it cleanly (receipts, expert files); then the process ends. */
    private fun stopNode() {
        if (!started) {
            stopSelf()
            Process.killProcess(Process.myPid())
        }
        Process.sendSignal(Process.myPid(), SIGTERM)
        Thread({
            Thread.sleep(STOP_GRACE_MS)
            NodeRuntime(filesDir).log.appendText("node exited (${NodeRuntime.STOPPED})\n")   // a stop, not a failure
            Process.killProcess(Process.myPid())
        }, "stop-timeout").apply { isDaemon = true }.start()
    }

    /** A random mesh key for this phone's own mesh, kept in the app's private files. */
    private fun meshKey(rt: NodeRuntime): String {
        val f = File(rt.root, "mesh-key")
        if (!f.isFile) {
            val b = ByteArray(32).also { SecureRandom().nextBytes(it) }
            f.writeText(b.joinToString("") { "%02x".format(it) })
            f.setReadable(false, false)
            f.setReadable(true, true)
        }
        return f.readText().trim()
    }

    private fun goForeground(text: String) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, getString(R.string.node_channel), NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val stop = PendingIntent.getService(this, 1, Intent(this, NodeService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_serving)
            .setContentTitle(getString(R.string.node_notif_title))
            .setContentText(text)
            .setContentIntent(open)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, getString(R.string.node_stop), stop).build())
            .build()
        if (Build.VERSION.SDK_INT >= 34) startForeground(NOTE_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(NOTE_ID, n)
    }

    companion object {
        private const val TAG = "BrahmaNode"
        private const val CHANNEL = "node"
        private const val NOTE_ID = 2
        private const val SIGTERM = 15
        private const val STOP_GRACE_MS = 8000L
        private const val WAKE_MS = 12 * 60 * 60 * 1000L        // a bound, in case the process hangs
        private const val ACTION_STOP = "ai.brahma.device.action.NODE_STOP"
        private const val ASSET_ZIP = "node-runtime.zip"
        private const val ASSET_INFO = "node-runtime.json"

        @JvmStatic external fun runPython(libpython: String, log: String, args: Array<String>): Int

        init {
            try {
                System.loadLibrary("brahmanode")
            } catch (_: UnsatisfiedLinkError) {
                // A build without the runtime (build_runtime.py not run): runtimeBuild() is null.
            }
        }

        /** The packaged runtime's build id, or null when this APK has none. */
        fun runtimeBuild(c: Context): String? = try {
            c.assets.open(ASSET_INFO).bufferedReader().use { Regex("\"build\"\\s*:\\s*\"(\\w+)\"").find(it.readText())?.groupValues?.get(1) }
        } catch (_: java.io.IOException) {
            null
        }

        /** Where the model lives: the app's private files (adb: run-as ai.brahma.device on a debug build).
         *  Not external storage: files adb puts there belong to the shell user, and the app may not read them. */
        fun modelDir(c: Context): File = File(NodeRuntime(c.filesDir).root, "models/granite-1b")

        fun start(c: Context) {
            ServeService.stop(c)                     // one mode at a time: both want the memory
            c.startForegroundService(Intent(c, NodeService::class.java))
        }

        fun stop(c: Context) {
            c.startService(Intent(c, NodeService::class.java).setAction(ACTION_STOP))
        }
    }
}
