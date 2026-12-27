// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.AttachStats
import ai.brahma.attach.DeviceEnv
import ai.brahma.attach.WeightAllocator
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import android.os.SharedMemory
import java.nio.ByteBuffer
import java.util.Collections
import java.util.IdentityHashMap

/**
 * Expert weights in SharedMemory (ashmem): outside the Java heap on Android, where
 * ByteBuffer.allocateDirect is not. Unmapped on free, which the core calls only after every
 * reader has let go (reference counted).
 */
class AshmemAllocator : WeightAllocator {
    // Identity map: ByteBuffer.hashCode/equals read the whole buffer's contents.
    private val regions = Collections.synchronizedMap(IdentityHashMap<ByteBuffer, SharedMemory>())

    override fun allocate(size: Int): ByteBuffer {
        val shm = SharedMemory.create("brahma-expert", size)
        try {
            val buf = shm.mapReadWrite()
            regions[buf] = shm
            return buf
        } catch (t: Throwable) {
            shm.close()
            throw t
        }
    }

    override fun free(buffer: ByteBuffer) {
        val shm = regions.remove(buffer) ?: return
        SharedMemory.unmap(buffer)
        shm.close()
    }
}

/** What the session needs to know about this phone or tablet. */
class AndroidEnv(context: Context, private val prefs: Prefs) : DeviceEnv {
    private val am = context.getSystemService(ActivityManager::class.java)
    private val mi = ActivityManager.MemoryInfo()

    override val platform = "android"
    override val appVersion: String = BuildConfig.VERSION_NAME
    override val deviceModel: String = Build.MODEL ?: "android"

    /** Big cores do the work; more calls than that only queue. */
    override val maxInflight: Int = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4)

    @Volatile var plugged = false
    @Volatile var androidThermal = PowerManager.THERMAL_STATUS_NONE

    /**
     * Memory for weights: min(user setting, what they already take + half of what Android reports
     * free above its low-memory threshold). Counting what we already hold keeps the budget from
     * shrinking just because we loaded what we were given. Weights are FP32, twice their FP16
     * payload, so the parent is offered half of this.
     */
    @Synchronized
    override fun budgetBytes(heldBytes: Long): Long {
        val user = prefs.budgetMb.toLong() shl 20
        am.getMemoryInfo(mi)
        if (mi.lowMemory) return minOf(user, heldBytes)
        val spare = (mi.availMem - mi.threshold).coerceAtLeast(0L) / 2
        return minOf(user, heldBytes + spare)
    }

    fun availMemBytes(): Long = synchronized(this) { am.getMemoryInfo(mi); mi.availMem }

    override fun charging() = plugged

    override fun thermal(): Int = mapThermal(androidThermal)

    companion object {
        /** PowerManager thermal status -> attach protocol 0 nominal, 1 fair, 2 serious, 3 critical. */
        fun mapThermal(s: Int): Int = when {
            s <= PowerManager.THERMAL_STATUS_NONE -> 0
            s <= PowerManager.THERMAL_STATUS_MODERATE -> 1
            s == PowerManager.THERMAL_STATUS_SEVERE -> 2
            else -> 3
        }

        fun thermalName(s: Int): String = when (s) {
            PowerManager.THERMAL_STATUS_NONE -> "none"
            PowerManager.THERMAL_STATUS_LIGHT -> "light"
            PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
            else -> "unknown"
        }
    }
}

/** What the service shows the screen. Written by the service once a second; read by the activity. */
data class ServingSnapshot(
    val running: Boolean = false,
    val state: String = "stopped",
    val detail: String = "",
    val parent: String = "",
    val experts: Int = 0,
    val heldMb: Long = 0,
    val budgetMb: Long = 0,
    val calls: Long = 0,
    val itemsOk: Long = 0,
    val fallbacks: Long = 0,
    val notHosted: Long = 0,
    val overloaded: Long = 0,
    val dropped: Long = 0,
    val meanMs: Double = 0.0,
    val charging: Boolean = false,
    val thermal: String = "",
)

object ServingStatus {
    @Volatile
    var snapshot = ServingSnapshot()

    /** The client's counters at the last tick, and once more after it closes. */
    @Volatile
    var stats: AttachStats? = null
}

/**
 * Set only by the debug build's automation (src/debug, AutomateActivity) and read only when
 * BuildConfig.DEBUG is true, so a release build never connects to a public address or reports
 * call timings, whatever these hold.
 */
object DebugHooks {
    @Volatile
    var allowPublic = false

    @Volatile
    var onComputed: ((nanos: Long, items: Int) -> Unit)? = null
}
