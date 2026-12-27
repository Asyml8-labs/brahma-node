// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.AttachState
import ai.brahma.attach.AttachStats
import ai.brahma.attach.AutomationArgs
import ai.brahma.attach.BenchDevice
import ai.brahma.attach.ExpertBench
import ai.brahma.attach.JsonLine
import ai.brahma.attach.Samples
import ai.brahma.attach.ServeEnv
import ai.brahma.attach.ServeReport
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import java.io.File

/** JSON lines to logcat and to files/automation.jsonl. Never rows, keys or the link. */
class AutomationOut(context: Context) {
    private val file = File(context.filesDir, "automation.jsonl")

    @Synchronized
    fun reset() {
        file.delete()
    }

    @Synchronized
    fun emit(tag: String, line: String) {
        Log.i(tag, line)
        try {
            file.appendText(line + "\n")
        } catch (_: Exception) {
            // logcat still has it
        }
    }

    fun fail(message: String) {
        emit(AUTO, JsonLine().put("event", "error").put("error", message.take(300)).toString())
        emit(AUTO, JsonLine().put("event", "done").put("status", "error").put("error", message.take(300)).toString())
    }

    companion object {
        const val AUTO = "BrahmaAutomate"
        const val BENCH = "BrahmaBench"
        const val SERVE = "BrahmaServe"
    }
}

/** One unattended run at a time, on its own thread: benchmark, then serve, then stop. */
object AutomationRun {
    @Volatile var active = false
        private set

    @Volatile var finished = false

    @Volatile var phase = "starting"
        private set

    @Synchronized
    fun start(context: Context, args: AutomationArgs, out: AutomationOut, notifications: Boolean): Boolean {
        if (active) return false
        active = true
        finished = false
        out.reset()
        Thread({ run(context, args, out, notifications) }, "brahma-automation").start()
        return true
    }

    private fun run(ctx: Context, args: AutomationArgs, out: AutomationOut, notifications: Boolean) {
        val t0 = SystemClock.elapsedRealtime()
        val cores = Runtime.getRuntime().availableProcessors()
        val device = BenchDevice(
            model = Build.MODEL ?: "",
            manufacturer = Build.MANUFACTURER ?: "",
            soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}".trim() else Build.HARDWARE ?: "",
            abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "",
            sdk = Build.VERSION.SDK_INT,
            cores = cores,
            runtime = "${System.getProperty("java.vm.name")} ${System.getProperty("java.vm.version")}",
        )
        val pm = ctx.getSystemService(PowerManager::class.java)
        var error: String? = null
        try {
            out.emit(
                AutomationOut.AUTO,
                args.describe(
                    JsonLine().put("event", "start").put("model", device.model).put("manufacturer", device.manufacturer)
                        .put("soc", device.soc).put("abi", device.abi).put("sdk", device.sdk).put("cores", cores)
                        .put("app_version", BuildConfig.VERSION_NAME).put("notifications", notifications)
                        .put("thermal_status", AndroidEnv.thermalName(pm.currentThermalStatus)),
                ).toString(),
            )
            if (args.mode.bench) bench(args, device, out, pm, cores)
            if (args.mode.serve) serve(ctx, args, out, pm) else stopService(ctx)
        } catch (t: Throwable) {
            error = "${t.javaClass.simpleName}: ${t.message ?: ""}".take(300)
            out.emit(AutomationOut.AUTO, JsonLine().put("event", "error").put("error", error).toString())
            stopService(ctx)
        } finally {
            DebugHooks.onComputed = null
            DebugHooks.allowPublic = false
            out.emit(
                AutomationOut.AUTO,
                JsonLine().put("event", "done").put("status", if (error == null) "ok" else "error")
                    .put("elapsed_s", (SystemClock.elapsedRealtime() - t0) / 1000.0, 1).put("error", error).toString(),
            )
            phase = if (error == null) "done" else "failed: $error"
            active = false
            finished = true
        }
    }

    private fun bench(args: AutomationArgs, device: BenchDevice, out: AutomationOut, pm: PowerManager, cores: Int) {
        val threads = args.threadCounts(cores)
        val total = args.shapes.size * threads.size * args.rows.size * args.encodings.size
        var done = 0
        val start = SystemClock.elapsedRealtime()
        phase = "benchmarking (0 of $total)"
        ExpertBench(AshmemAllocator(), caseMs = args.benchCaseMs).run(args.shapes, threads, args.rows, args.encodings) { r ->
            out.emit(AutomationOut.BENCH, ExpertBench.line(device, r))
            phase = "benchmarking (${++done} of $total)"
        }
        out.emit(
            AutomationOut.AUTO,
            JsonLine().put("event", "bench_done").put("cases", done)
                .put("elapsed_s", (SystemClock.elapsedRealtime() - start) / 1000.0, 1)
                .put("thermal_status", AndroidEnv.thermalName(pm.currentThermalStatus)).toString(),
        )
    }

    private fun serve(ctx: Context, args: AutomationArgs, out: AutomationOut, pm: PowerManager) {
        val lock = Any()
        var window = Samples()
        val total = Samples()
        DebugHooks.onComputed = { nanos, _ -> synchronized(lock) { window.add(nanos); total.add(nanos) } }
        ServingStatus.stats = null
        // A plain startService: the service is already foreground (ACTION_HOLD), so this is allowed
        // from a background thread, where startForegroundService would not be on Android 12+.
        ctx.startService(Intent(ctx, ServeService::class.java).setAction(ServeService.ACTION_START))
        val prefs = Prefs(ctx)
        val am = ctx.getSystemService(ActivityManager::class.java)
        fun env(): ServeEnv {
            val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
            val t = pm.currentThermalStatus
            return ServeEnv(
                Build.MODEL ?: "", ServingStatus.snapshot.charging, AndroidEnv.mapThermal(t), AndroidEnv.thermalName(t),
                prefs.budgetMb, mi.availMem shr 20,
            )
        }
        fun stats(): AttachStats = ServingStatus.stats
            ?: AttachStats(AttachState.CONNECTING, "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0, 0)

        val begin = SystemClock.elapsedRealtime()
        val end = begin + args.minutes * 60_000L
        val period = args.statsSeconds * 1000L
        var next = begin + period
        out.emit(AutomationOut.AUTO, JsonLine().put("event", "serve_start").put("minutes", args.minutes).toString())
        var early: String? = null
        while (true) {
            val now = SystemClock.elapsedRealtime()
            if (now >= next) {
                val w = synchronized(lock) { window.also { window = Samples() } }
                out.emit(AutomationOut.SERVE, ServeReport.line("serve", now - begin, stats(), w, env()))
                next += period
            }
            if (now >= end) break
            // Started and then stopped without us: refused, unpaired, or stopped from the notification.
            if (now - begin > 3000 && !ServingStatus.snapshot.running) {
                early = ServingStatus.snapshot.detail.ifEmpty { ServingStatus.snapshot.state }
                break
            }
            phase = "serving: ${ServingStatus.snapshot.state}, ${stats().callsServed} calls, " +
                "${(end - now) / 1000} s left"
            Thread.sleep(minOf(1000L, maxOf(10L, minOf(next, end) - now)))
        }
        phase = "stopping"
        out.emit(AutomationOut.AUTO, JsonLine().put("event", "serve_stop").put("early", early != null).put("reason", early ?: "time").toString())
        stopService(ctx)                               // Goodbye, close, free the weights
        val elapsed = SystemClock.elapsedRealtime() - begin
        val summary = synchronized(lock) { ServeReport.line("summary", elapsed, stats(), total, env()) }
        out.emit(AutomationOut.SERVE, summary)
        if (early != null) throw IllegalStateException("serving stopped early: $early")
    }

    /** Stops ServeService (Goodbye first, if serving) and waits up to 15 s for it to finish. */
    private fun stopService(ctx: Context) {
        ServeService.stop(ctx)
        val deadline = SystemClock.elapsedRealtime() + 15_000
        while (ServingStatus.snapshot.running && SystemClock.elapsedRealtime() < deadline) Thread.sleep(50)
        Thread.sleep(300)                              // let the close frame leave
    }
}
