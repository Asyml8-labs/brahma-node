// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach.cli

import ai.brahma.attach.AttachClient
import ai.brahma.attach.AttachConfig
import ai.brahma.attach.DeviceEnv
import ai.brahma.attach.Link
import java.io.File
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import kotlin.system.exitProcess

private const val USAGE = """usage: cli <link | -> [options]
  <link>             a brahma-attach:// pairing link from `brahma device pair` (a secret:
                     prefer '-' to read it from stdin, or BRAHMA_ATTACH_LINK, or --link-file,
                     so it does not show in the process list)
  --link-file PATH   read the link from a file
  --budget-mb N      MiB of memory for expert weights (default 512); held as FP32,
                     so the parent is offered half of it in FP16 payload
  --threads N        kernel threads (default: all cores)
  --max-inflight N   calls served at once (default 4)
  --stats-s N        seconds between stats lines (default 10, 0 = off)
  --allow-public     allow a parent outside LAN / tailnet address ranges
Logs connection state and counters only; never rows or keys."""

private val TIME = DateTimeFormatter.ofPattern("HH:mm:ss.SSS")

private fun log(msg: String) = System.err.println("${LocalTime.now().format(TIME)} $msg")

private fun die(msg: String): Nothing {
    System.err.println(msg)
    exitProcess(2)
}

fun main(args: Array<String>) {
    var linkText: String? = System.getenv("BRAHMA_ATTACH_LINK")
    var budgetMb = 512L
    var threads = Runtime.getRuntime().availableProcessors()
    var maxInflight = 4
    var statsS = 10L
    var allowPublic = false
    var i = 0
    fun value(): String = args.getOrNull(++i) ?: die("missing value for ${args[i - 1]}\n$USAGE")
    while (i < args.size) {
        when (val a = args[i]) {
            "-h", "--help" -> { println(USAGE); return }
            "--budget-mb" -> budgetMb = value().toLongOrNull()?.takeIf { it > 0 } ?: die("--budget-mb wants a positive number")
            "--threads" -> threads = value().toIntOrNull()?.takeIf { it in 1..256 } ?: die("--threads wants 1..256")
            "--max-inflight" -> maxInflight = value().toIntOrNull()?.takeIf { it in 1..64 } ?: die("--max-inflight wants 1..64")
            "--stats-s" -> statsS = value().toLongOrNull()?.takeIf { it >= 0 } ?: die("--stats-s wants a number")
            "--link-file" -> linkText = try { File(value()).readText() } catch (e: Exception) { die("cannot read the link file") }
            "--allow-public" -> allowPublic = true
            "-" -> linkText = readlnOrNull() ?: die("no link on stdin")
            else -> if (a.startsWith("--")) die("unknown option $a\n$USAGE") else linkText = a
        }
        i++
    }
    val link = try {
        Link.parse(linkText ?: die(USAGE))
    } catch (e: IllegalArgumentException) {
        die("bad link: ${e.message}")
    }
    val os = System.getProperty("os.name").lowercase()
    val env = object : DeviceEnv {
        override val platform = when {
            "mac" in os -> "macos"
            "linux" in os -> "linux"
            else -> "jvm"
        }
        override val appVersion = "0.1.0-cli"
        override val deviceModel = "${System.getProperty("os.name")} ${System.getProperty("os.arch")} JVM ${System.getProperty("java.version")}"
        override val maxInflight = maxInflight
        override fun budgetBytes(heldBytes: Long) = budgetMb shl 20
        override fun charging() = true
        override fun thermal() = 0
    }
    val config = AttachConfig(
        kernelThreads = threads,
        maxInflightCap = maxOf(maxInflight, 1),
        requirePrivateAddress = !allowPublic,
        log = ::log,
    )
    val client = try {
        AttachClient(link, env, config = config)
    } catch (e: IllegalArgumentException) {
        die("${e.message} (use --allow-public to connect anyway)")
    }
    log("attaching ${link.deviceId} to ${link.endpoint()}${if (link.name.isNotEmpty()) " (${link.name})" else ""}, budget $budgetMb MiB, $threads threads")
    Runtime.getRuntime().addShutdownHook(Thread {
        log("stopping")
        client.close()                 // Goodbye, then close
        Thread.sleep(200)              // let the close frame leave
    })
    client.start()
    while (true) {
        Thread.sleep(if (statsS > 0) statsS * 1000 else Long.MAX_VALUE)
        val s = client.stats()
        log(
            "stats: ${s.state.name.lowercase()} | experts ${s.expertsHeld} (${s.heldBytes shr 20} MiB of ${s.budgetBytes shr 20}) | " +
                "calls ${s.callsServed}, items ok ${s.itemsOk} | fallbacks ${s.fallbacks} (not hosted ${s.itemsNotHosted}, " +
                "overloaded ${s.itemsOverloaded}, dropped ${s.callsDropped}) | mean %.2f ms | sessions ${s.sessions}".format(s.meanComputeMs),
        )
    }
}
