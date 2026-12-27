// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport

/**
 * Where expert weights live. The JVM default is a direct ByteBuffer; the Android app uses
 * SharedMemory (ashmem), which is outside the Java heap there (Android's allocateDirect is not).
 */
interface WeightAllocator {
    /** A buffer of exactly [size] bytes, position 0, limit [size]. Throws if memory is short. */
    fun allocate(size: Int): ByteBuffer

    /** Returns [buffer]'s memory. Called once, after every reader is done with it. */
    fun free(buffer: ByteBuffer)
}

/** Off-heap direct buffers, freed eagerly through the JDK's cleaner when available. */
object DirectAllocator : WeightAllocator {
    private val invokeCleaner: ((ByteBuffer) -> Unit)? = try {
        val unsafeClass = Class.forName("sun.misc.Unsafe")
        val f = unsafeClass.getDeclaredField("theUnsafe")
        f.isAccessible = true
        val unsafe = f.get(null)
        val m = unsafeClass.getMethod("invokeCleaner", ByteBuffer::class.java)
        val fn: (ByteBuffer) -> Unit = { b -> m.invoke(unsafe, b) }
        fn
    } catch (_: Throwable) {
        null
    }

    override fun allocate(size: Int): ByteBuffer = ByteBuffer.allocateDirect(size)

    override fun free(buffer: ByteBuffer) {
        try {
            invokeCleaner?.invoke(buffer)
        } catch (_: Throwable) {
            // left to the GC
        }
    }
}

/**
 * One loaded expert: brahma-expert-raw-v1 gate [F,H] || up [F,H] || down [H,F], widened from the
 * FP16 payload to FP32 once, at load ([ExpertLoader]), and kept that way: twice the memory of the
 * payload, and no widening on the call path. Native byte order, so reading a row is a plain copy.
 * Reference counted so a Release never frees memory a running call still reads.
 */
class ExpertWeights internal constructor(
    val id: String,
    val hidden: Int,
    val ffn: Int,
    private val buffer: ByteBuffer,
    private val allocator: WeightAllocator,
    /** False when some weight was Inf or NaN: those parts were widened through the exact table. */
    val finite: Boolean,
) {
    /** The FP16 payload size, which is what the protocol and the parent count. */
    val sizeBytes: Long = payloadBytes(hidden, ffn)

    /** What the weights take in memory: FP32, twice [sizeBytes]. */
    val memoryBytes: Long = fp32Bytes(hidden, ffn)
    private val refs = AtomicInteger(1)
    internal val floats: FloatBuffer = run {
        val d = buffer.duplicate()
        (d as java.nio.Buffer).clear()   // via Buffer: JDK 9+ covariant overrides are missing on older Android
        d.order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    init {
        require(buffer.capacity().toLong() >= memoryBytes)
    }

    /** Takes a reference for a call; false if the expert was already released. */
    fun acquire(): Boolean {
        while (true) {
            val r = refs.get()
            if (r <= 0) return false
            if (refs.compareAndSet(r, r + 1)) return true
        }
    }

    /** Drops a reference; the last one frees the weights. */
    fun release() {
        if (refs.decrementAndGet() == 0) allocator.free(buffer)
    }

    companion object {
        /** Memory per payload byte: FP32 weights from an FP16 payload. */
        const val MEMORY_PER_PAYLOAD_BYTE = 2

        fun payloadBytes(hidden: Int, ffn: Int): Long = 6L * hidden * ffn

        fun fp32Bytes(hidden: Int, ffn: Int): Long = 12L * hidden * ffn

        /** Widens a whole FP16 payload ([raw], 6 x [hidden] x [ffn] bytes) into [allocator]'s memory. */
        fun fromFp16(id: String, hidden: Int, ffn: Int, raw: ByteArray, allocator: WeightAllocator = DirectAllocator): ExpertWeights {
            val l = ExpertLoader(id, hidden, ffn, allocator)
            try {
                l.append(raw, 0, raw.size)
                return l.finish()
            } catch (t: Throwable) {
                l.abandon()
                throw t
            }
        }
    }
}

/**
 * Builds one expert's FP32 weights from its FP16 little-endian payload as the bytes arrive, so
 * the device never keeps an FP16 copy and needs no more than the FP32 memory at any point. A chunk
 * may end anywhere, even inside a half. Each piece without Inf or NaN is widened by
 * [Fp16.widenFinite]; a piece with one goes through the exact table ([Fp16.widenAny]). Both are
 * exact, so the floats equal what the kernel used to widen on every call. Not thread-safe.
 */
class ExpertLoader(val id: String, val hidden: Int, val ffn: Int, private val allocator: WeightAllocator) {
    val payloadBytes: Long = ExpertWeights.payloadBytes(hidden, ffn)

    /** Allocated up front; throws if memory is short or the expert is over 2 GiB as FP32. */
    private val buffer: ByteBuffer = run {
        val n = ExpertWeights.fp32Bytes(hidden, ffn)
        require(hidden > 0 && ffn > 0 && n <= Int.MAX_VALUE) { "expert over 1 GiB" }
        allocator.allocate(n.toInt())
    }
    private val out: FloatBuffer = run {
        val d = buffer.duplicate()
        (d as java.nio.Buffer).clear()
        d.order(ByteOrder.nativeOrder()).asFloatBuffer()
    }
    private val halves = ShortArray(PIECE)
    private val floats = FloatArray(PIECE)
    private var received = 0L
    private var carry = -1          // low byte of a half split across two chunks
    private var finite = true
    private var done = false

    /** Bytes of payload appended so far. */
    val bytesReceived: Long get() = received

    /** The next [len] payload bytes of [data] from [off]. */
    fun append(data: ByteArray, off: Int, len: Int) {
        check(!done)
        require(off >= 0 && len >= 0 && off + len <= data.size && received + len <= payloadBytes)
        var i = off
        val end = off + len
        if (carry >= 0 && i < end) {
            val h = carry or ((data[i].toInt() and 0xFF) shl 8)
            if (Fp16.isNonFinite(h)) finite = false
            out.put(Fp16.toFloat(h))
            widenedHalves.incrementAndGet()
            carry = -1
            i++
        }
        while (end - i >= 2) {
            val k = minOf(PIECE, (end - i) / 2)
            var nonFinite = false
            for (j in 0 until k) {
                val lo = data[i + 2 * j].toInt() and 0xFF
                val hi = data[i + 2 * j + 1].toInt()
                if ((hi and 0x7C) == 0x7C) nonFinite = true
                halves[j] = ((hi shl 8) or lo).toShort()
            }
            if (nonFinite) {
                finite = false
                Fp16.widenAny(halves, floats, k)
            } else {
                Fp16.widenFinite(halves, floats, k)
            }
            out.put(floats, 0, k)
            widenedHalves.addAndGet(k.toLong())
            i += 2 * k
        }
        if (i < end) carry = data[i].toInt() and 0xFF
        received += len
    }

    /** The loaded expert; every payload byte must have been appended. */
    fun finish(): ExpertWeights {
        check(!done && received == payloadBytes && carry < 0) { "payload is $received bytes, expected $payloadBytes" }
        done = true
        return ExpertWeights(id, hidden, ffn, buffer, allocator, finite)
    }

    /** Frees the memory of a load that will not finish. */
    fun abandon() {
        if (done) return
        done = true
        allocator.free(buffer)
    }

    companion object {
        private const val PIECE = 4096

        /**
         * Halves widened to FP32 by every loader in this process. Only loading widens: the kernel
         * reads FP32, so this does not move while calls run (tests check that).
         */
        val widenedHalves = AtomicLong()
    }
}

fun interface ChunkBody {
    fun chunk(index: Int)
}

/**
 * A small fork-join for the kernel: the caller runs chunks itself while up to `threads - 1`
 * helpers take the rest from a shared counter, so big and little cores balance, concurrent
 * calls share the pool, and a busy pool can never deadlock (the caller finishes alone).
 */
class KernelPool(threads: Int) : AutoCloseable {
    val threads: Int = threads.coerceIn(1, 64)
    private val exec: ThreadPoolExecutor? = if (this.threads > 1) {
        ThreadPoolExecutor(this.threads - 1, this.threads - 1, 30, TimeUnit.SECONDS, LinkedBlockingQueue(), daemonThreads("brahma-kernel"))
            .also { it.allowCoreThreadTimeOut(true) }
    } else null

    fun parallelFor(chunks: Int, body: ChunkBody) {
        if (chunks <= 0) return
        val e = exec
        if (e == null || chunks == 1) {
            for (c in 0 until chunks) body.chunk(c)
            return
        }
        val job = Job(chunks, body, Thread.currentThread())
        val helpers = minOf(threads - 1, chunks - 1)
        try {
            for (i in 0 until helpers) e.execute(job)
        } catch (_: java.util.concurrent.RejectedExecutionException) {
            // shutting down: the caller does the work alone
        }
        job.run()
        job.await()
    }

    override fun close() {
        exec?.shutdownNow()
    }

    private class Job(val chunks: Int, val body: ChunkBody, val waiter: Thread) : Runnable {
        val next = AtomicInteger()
        val done = AtomicInteger()

        @Volatile
        var error: Throwable? = null

        override fun run() {
            while (true) {
                val c = next.getAndIncrement()
                if (c >= chunks) return
                try {
                    body.chunk(c)
                } catch (t: Throwable) {
                    error = t
                }
                if (done.incrementAndGet() == chunks) LockSupport.unpark(waiter)
            }
        }

        fun await() {
            var spins = 0
            while (done.get() < chunks) {
                if (spins < 256) spins++ else LockSupport.parkNanos(this, 50_000L)
            }
            error?.let { throw it }
        }
    }

    companion object {
        fun daemonThreads(prefix: String): ThreadFactory {
            val n = AtomicInteger()
            return ThreadFactory { r -> Thread(r, "$prefix-${n.incrementAndGet()}").also { it.isDaemon = true } }
        }
    }
}

/**
 * The expert kernel (docs/attach-protocol.md): g = x·gateᵀ, u = x·upᵀ, h = silu(g)·u, y = h·downᵀ,
 * over weights already widened to FP32 at load, every product accumulated in FP32. Phase 1 splits
 * the F columns of gate and up across threads; phase 2 splits the H rows of down. Each weight row
 * is copied once per call into per-thread scratch (a plain float copy, no conversion) and reused
 * for every input row. Each output value is computed by one thread in a fixed order, so results do
 * not depend on the thread count.
 */
class ExpertKernel(private val pool: KernelPool) {
    private class Scratch {
        var a = FloatArray(0)
        var b = FloatArray(0)
        val acc = FloatArray(8)
        var view: FloatBuffer? = null
        var viewOf: ExpertWeights? = null

        fun ensure(n: Int) {
            if (a.size < n) {
                a = FloatArray(n); b = FloatArray(n)
            }
        }

        fun view(w: ExpertWeights): FloatBuffer {
            if (viewOf !== w) {
                view = w.floats.duplicate(); viewOf = w
            }
            return view!!
        }
    }

    private val scratch = ThreadLocal.withInitial { Scratch() }

    /**
     * x [n, H] -> y [n, H]. [h] is caller scratch of at least n*F floats. Neither array escapes.
     */
    fun run(w: ExpertWeights, x: FloatArray, n: Int, y: FloatArray, h: FloatArray) {
        val hid = w.hidden
        val ffn = w.ffn
        require(x.size >= n * hid && y.size >= n * hid && h.size >= n * ffn)
        // Small work runs on the caller: fanning out costs more than it saves.
        val parallel = pool.threads > 1 && n.toLong() * hid * ffn >= 1L shl 17
        val c1 = if (parallel) minOf(ffn, pool.threads * 4) else 1
        val c2 = if (parallel) minOf(hid, pool.threads * 4) else 1
        pool.parallelFor(c1) { c -> gateUp(w, x, n, h, ffn * c / c1, ffn * (c + 1) / c1) }
        pool.parallelFor(c2) { c -> down(w, h, n, y, hid * c / c2, hid * (c + 1) / c2) }
    }

    /** Weight row [pos, pos + len) into [dst]: a bulk copy (memcpy on the JVM and on ART). */
    private fun row(src: FloatBuffer, pos: Int, len: Int, dst: FloatArray) {
        (src as java.nio.Buffer).position(pos)
        src.get(dst, 0, len)
    }

    private fun gateUp(w: ExpertWeights, x: FloatArray, n: Int, h: FloatArray, f0: Int, f1: Int) {
        val hid = w.hidden
        val ffn = w.ffn
        val s = scratch.get()
        s.ensure(maxOf(hid, ffn))
        val src = s.view(w)
        val wg = s.a
        val wu = s.b
        val acc = s.acc
        val blocked = n and 3.inv()
        for (f in f0 until f1) {
            row(src, f * hid, hid, wg)
            row(src, (ffn + f) * hid, hid, wu)
            var r = 0
            while (r < blocked) {
                gateUp4(x, r * hid, hid, wg, wu, acc)
                for (k in 0 until 4) h[(r + k) * ffn + f] = silu(acc[k]) * acc[4 + k]
                r += 4
            }
            while (r < n) {
                val g = dot(x, r * hid, wg, hid)
                val u = dot(x, r * hid, wu, hid)
                h[r * ffn + f] = silu(g) * u
                r++
            }
        }
    }

    private fun down(w: ExpertWeights, h: FloatArray, n: Int, y: FloatArray, j0: Int, j1: Int) {
        val hid = w.hidden
        val ffn = w.ffn
        val s = scratch.get()
        s.ensure(maxOf(hid, ffn))
        val src = s.view(w)
        val wd = s.a
        val acc = s.acc
        val base = 2 * ffn * hid
        val blocked = n and 3.inv()
        for (j in j0 until j1) {
            row(src, base + j * ffn, ffn, wd)
            var r = 0
            while (r < blocked) {
                dot4(h, r * ffn, ffn, wd, acc)
                for (k in 0 until 4) y[(r + k) * hid + j] = acc[k]
                r += 4
            }
            while (r < n) {
                y[r * hid + j] = dot(h, r * ffn, wd, ffn); r++
            }
        }
    }

    companion object {
        /**
         * Four consecutive rows of x (stride [n]) against gate and up rows at once: eight independent
         * accumulators share each weight load. out[0..3] = gate dots, out[4..7] = up dots.
         */
        fun gateUp4(x: FloatArray, o0: Int, n: Int, wg: FloatArray, wu: FloatArray, out: FloatArray) {
            var g0 = 0f; var g1 = 0f; var g2 = 0f; var g3 = 0f
            var u0 = 0f; var u1 = 0f; var u2 = 0f; var u3 = 0f
            val o1 = o0 + n; val o2 = o1 + n; val o3 = o2 + n
            for (i in 0 until n) {
                val a = wg[i]; val b = wu[i]
                val x0 = x[o0 + i]; val x1 = x[o1 + i]; val x2 = x[o2 + i]; val x3 = x[o3 + i]
                g0 += x0 * a; g1 += x1 * a; g2 += x2 * a; g3 += x3 * a
                u0 += x0 * b; u1 += x1 * b; u2 += x2 * b; u3 += x3 * b
            }
            out[0] = g0; out[1] = g1; out[2] = g2; out[3] = g3
            out[4] = u0; out[5] = u1; out[6] = u2; out[7] = u3
        }

        /** Four consecutive rows of a (stride [n]) against one weight row; two accumulators per row. */
        fun dot4(a: FloatArray, o0: Int, n: Int, w: FloatArray, out: FloatArray) {
            var p0 = 0f; var p1 = 0f; var p2 = 0f; var p3 = 0f
            var q0 = 0f; var q1 = 0f; var q2 = 0f; var q3 = 0f
            val o1 = o0 + n; val o2 = o1 + n; val o3 = o2 + n
            var i = 0
            val lim = n and 1.inv()
            while (i < lim) {
                val c = w[i]; val d = w[i + 1]
                p0 += a[o0 + i] * c; p1 += a[o1 + i] * c; p2 += a[o2 + i] * c; p3 += a[o3 + i] * c
                q0 += a[o0 + i + 1] * d; q1 += a[o1 + i + 1] * d; q2 += a[o2 + i + 1] * d; q3 += a[o3 + i + 1] * d
                i += 2
            }
            if (i < n) {
                val c = w[i]
                p0 += a[o0 + i] * c; p1 += a[o1 + i] * c; p2 += a[o2 + i] * c; p3 += a[o3 + i] * c
            }
            out[0] = p0 + q0; out[1] = p1 + q1; out[2] = p2 + q2; out[3] = p3 + q3
        }

        fun silu(v: Float): Float = v / (1f + Math.exp(-v.toDouble()).toFloat())

        /** FP32 dot product with eight independent accumulators (ILP; the JIT will not reorder floats). */
        fun dot(a: FloatArray, aOff: Int, b: FloatArray, n: Int): Float {
            var s0 = 0f; var s1 = 0f; var s2 = 0f; var s3 = 0f
            var s4 = 0f; var s5 = 0f; var s6 = 0f; var s7 = 0f
            var i = 0
            val lim = n and 7.inv()
            while (i < lim) {
                val o = aOff + i
                s0 += a[o] * b[i]; s1 += a[o + 1] * b[i + 1]; s2 += a[o + 2] * b[i + 2]; s3 += a[o + 3] * b[i + 3]
                s4 += a[o + 4] * b[i + 4]; s5 += a[o + 5] * b[i + 5]; s6 += a[o + 6] * b[i + 6]; s7 += a[o + 7] * b[i + 7]
                i += 8
            }
            while (i < n) {
                s0 += a[aOff + i] * b[i]; i++
            }
            return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
        }
    }
}
