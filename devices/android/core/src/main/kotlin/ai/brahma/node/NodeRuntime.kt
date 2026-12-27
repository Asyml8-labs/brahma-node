// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.node

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.zip.ZipInputStream

/**
 * The full node's files on the phone (docs/android-node.md): the Python runtime and the brahma
 * package unpacked from the app's node-runtime.zip, and the node's own home and data. Pure JVM, so
 * the CLI-free parts are tested on a computer.
 *
 *   <files>/node/usr      Python, torch and their libraries (devices/android/node/build_runtime.py)
 *   <files>/node/src      the brahma package
 *   <files>/node/home     BRAHMA_HOME: launch key, chats, settings
 *   <files>/node/data     --data-dir: experts, registry, the on-disk prompt cache
 */
class NodeRuntime(files: File) {
    val root = File(files, "node")
    val usr = File(root, "usr")
    val src = File(root, "src")
    val home = File(root, "home")
    val data = File(root, "data")
    val log = File(root, "node.log")
    val libpython = File(usr, "lib/libpython3.14.so")
    private val marker = File(root, "runtime-build")

    fun installedBuild(): String? = marker.takeIf { it.isFile }?.readText()?.trim()

    /**
     * Unpacks the runtime unless build `build` is already there. A new build replaces usr/ and src/
     * and drops the on-disk prompt cache: K/V computed by another runtime may not match this one's
     * numbers (stage 0 kept wrong K/V from a broken math library). Returns true when it unpacked.
     */
    fun install(build: String, zip: () -> InputStream): Boolean {
        if (installedBuild() == build) return false
        marker.delete()
        usr.deleteRecursively()
        src.deleteRecursively()
        data.listFiles()?.forEach { File(it, "kv").deleteRecursively() }
        root.mkdirs()
        zip().use { unzip(it, root) }
        marker.writeText(build)
        return true
    }

    /** Environment for the node: the runtime's own prefix, never Termux's. */
    fun environment(meshKey: String): Map<String, String> = mapOf(
        "PYTHONHOME" to usr.path,
        "PYTHONPATH" to src.path,
        "PYTHONDONTWRITEBYTECODE" to "1",
        "HOME" to home.path,
        "TMPDIR" to File(root, "tmp").path,
        "SSL_CERT_FILE" to File(usr, "etc/tls/cert.pem").path,
        "OPENSSL_MODULES" to File(usr, "lib/ossl-modules").path,
        "BRAHMA_HOME" to File(home, ".brahma").path,
        "BRAHMA_CLUSTER_KEY" to meshKey,
    )

    /**
     * argv for Py_BytesMain. A node of its own for now: LAN port and dashboard on 127.0.0.1 only
     * (joining a mesh from the app is stage 2). BF16 experts: FP32 needs twice the memory, more
     * than Android may leave an app with the screen off.
     */
    fun args(modelDir: File): Array<String> = arrayOf(
        "python3", "-c", BOOT,
        "--node-id", "1", "--coordinator", "--host", "127.0.0.1", "--port", "$LAN_PORT",
        "--dashboard-port", "$DASHBOARD_PORT", "--data-dir", data.path, "--model-dir", modelDir.path,
        "--assign-after", "1", "--no-emulate", "--tier", "auto", "--expert-precision", "bf16",
        "--model-graph", "off", "--net-probe", "off", "--speech-service", "off", "--profile-disk-mb", "8",
    )

    /** The dashboard's port and launch key, once the node has published them (ports.json, auth/local.py). */
    fun dashboard(): Dashboard? {
        val ports = File(data, "node_01/ports.json").takeIf { it.isFile }?.readText() ?: return null
        val port = Regex("\"dashboard\"\\s*:\\s*(\\d+)").find(ports)?.groupValues?.get(1)?.toInt() ?: return null
        val key = File(home, ".brahma/run/dashboard-$port.json").takeIf { it.isFile }?.readText() ?: return null
        val secret = Regex("\"secret\"\\s*:\\s*\"([^\"]+)\"").find(key)?.groupValues?.get(1) ?: return null
        return Dashboard(port, secret)
    }

    /** The node log's last line, for the status while it starts. */
    fun lastLogLine(): String = try {
        log.takeIf { it.isFile }?.useLines { s -> s.filter { it.isNotBlank() }.lastOrNull() }.orEmpty()
    } catch (_: IOException) {
        ""
    }

    /**
     * Why the node stopped, for a node whose process is gone: the line before the launcher's
     * `node exited (N)` (Python's own last word: a traceback's error, the thread check's refusal),
     * or the app's `node did not start: ...`. Empty after a clean exit or with no log.
     */
    fun failureReason(): String {
        val lines = try {
            log.takeIf { it.isFile }?.readLines()?.filter { it.isNotBlank() }.orEmpty()
        } catch (_: IOException) {
            emptyList()
        }
        val last = lines.lastOrNull() ?: return ""
        val code = Regex("node exited \\(([^)]+)\\)").matchEntire(last)?.groupValues?.get(1) ?: return last
        return if (code == "0" || code == STOPPED) "" else lines.getOrNull(lines.size - 2) ?: last
    }

    data class Dashboard(val port: Int, val secret: String)

    companion object {
        /** NodeService's exit line when a stop outlasted its grace period and it killed the process. */
        const val STOPPED = "stopped"
        const val LAN_PORT = 47101
        const val DASHBOARD_PORT = 8077

        /** `python -m brahma.node`, with stdout and stderr on the log file: CPython 3.13+ on Android
         *  sends them to logcat otherwise (sys.stdout is a TextLogStream), and node.log stays empty. */
        const val BOOT = "import os, sys; sys.stdout = os.fdopen(1, 'w', buffering=1); " +
            "sys.stderr = os.fdopen(2, 'w', buffering=1); import runpy; runpy.run_module('brahma.node', run_name='__main__')"

        /** Every entry under `dir`, refusing names that would land outside it. */
        fun unzip(input: InputStream, dir: File) {
            val base = dir.canonicalFile
            ZipInputStream(input.buffered()).use { z ->
                while (true) {
                    val e = z.nextEntry ?: break
                    val out = File(base, e.name).canonicalFile
                    if (!out.path.startsWith(base.path + File.separator)) throw IOException("bad entry ${e.name}")
                    if (e.isDirectory) {
                        out.mkdirs()
                    } else {
                        out.parentFile.mkdirs()
                        out.outputStream().use { z.copyTo(it) }
                    }
                }
            }
        }
    }
}
