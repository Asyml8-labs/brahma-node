// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.node

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class NodeRuntimeTest {
    private fun zip(vararg files: Pair<String, String>): ByteArray {
        val b = ByteArrayOutputStream()
        ZipOutputStream(b).use { z ->
            for ((name, text) in files) {
                z.putNextEntry(ZipEntry(name))
                z.write(text.toByteArray())
                z.closeEntry()
            }
        }
        return b.toByteArray()
    }

    private fun tmp(): File = Files.createTempDirectory("noderuntime").toFile()

    @Test
    fun installsOncePerBuildAndDropsThePromptCache() {
        val rt = NodeRuntime(tmp())
        val a = zip("usr/lib/libpython3.14.so" to "py", "src/brahma/node.py" to "v1")
        assertTrue(rt.install("b1", { ByteArrayInputStream(a) }))
        assertEquals("py", rt.libpython.readText())
        assertEquals("b1", rt.installedBuild())
        val kv = File(rt.data, "node_01/kv/x.kv").apply { parentFile.mkdirs(); writeText("old") }
        val registry = File(rt.data, "node_01/registry.db").apply { writeText("keep") }
        assertFalse(rt.install("b1", { fail("unzipped again"); ByteArrayInputStream(a) }))
        assertTrue(kv.exists())

        val b = zip("usr/lib/libpython3.14.so" to "py2")
        assertTrue(rt.install("b2", { ByteArrayInputStream(b) }))
        assertEquals("py2", rt.libpython.readText())
        assertFalse("old build's files are gone", File(rt.src, "brahma/node.py").exists())
        assertFalse("prompt cache dropped", kv.exists())
        assertEquals("keep", registry.readText())
    }

    @Test
    fun refusesEntriesOutsideTheDirectory() {
        val dir = tmp()
        for (name in listOf("../evil", "usr/../../evil", "/abs/evil")) {
            try {
                NodeRuntime.unzip(ByteArrayInputStream(zip(name to "x")), File(dir, "in"))
                if (!name.startsWith("/")) fail("$name was unpacked")
            } catch (_: IOException) {
            }
            assertFalse(File(dir, "evil").exists())
        }
    }

    @Test
    fun aFailedUnpackIsRedoneNextTime() {
        val rt = NodeRuntime(tmp())
        try {
            rt.install("b1", { ByteArrayInputStream(zip("../x" to "bad")) })
            fail("installed a bad zip")
        } catch (_: IOException) {
        }
        assertNull(rt.installedBuild())
    }

    @Test
    fun argsKeepTheNodeOnLoopback() {
        val rt = NodeRuntime(File("/data/files"))
        val a = rt.args(File("/sdcard/models/granite-1b")).toList()
        assertEquals(listOf("python3", "-c", NodeRuntime.BOOT), a.take(3))
        assertEquals("127.0.0.1", a[a.indexOf("--host") + 1])
        assertEquals("/sdcard/models/granite-1b", a[a.indexOf("--model-dir") + 1])
        assertEquals("/data/files/node/data", a[a.indexOf("--data-dir") + 1])
        val env = rt.environment("k")
        assertEquals("/data/files/node/usr", env["PYTHONHOME"])
        assertEquals("k", env["BRAHMA_CLUSTER_KEY"])
        assertFalse(env.values.any { "com.termux" in it })
    }

    @Test
    fun failureReasonIsTheLineBeforeTheExit() {
        val rt = NodeRuntime(tmp())
        assertEquals("", rt.failureReason())
        rt.log.parentFile.mkdirs()
        rt.log.writeText("starting\nSystemExit: math library disagrees\nnode exited (1)\n")
        assertEquals("SystemExit: math library disagrees", rt.failureReason())
        rt.log.writeText("node did not start: no model in /m\nnode exited (-1)\n")
        assertEquals("node did not start: no model in /m", rt.failureReason())
        rt.log.writeText("chat: http://127.0.0.1:8077/chat\nnode exited (0)\n")
        assertEquals("", rt.failureReason())
        rt.log.writeText("INFO REHOME L1.E2\nnode exited (stopped)\n")
        assertEquals("", rt.failureReason())
    }

    @Test
    fun readsTheDashboardPortAndKeyOnceWritten() {
        val rt = NodeRuntime(tmp())
        assertNull(rt.dashboard())
        File(rt.data, "node_01/ports.json").apply { parentFile.mkdirs(); writeText("{\"pid\": 9, \"lan\": 47101, \"dashboard\": 8078}") }
        assertNull(rt.dashboard())
        File(rt.home, ".brahma/run/dashboard-8078.json").apply { parentFile.mkdirs(); writeText("{\"port\": 8078, \"pid\": 9, \"secret\": \"s3\"}") }
        assertEquals(NodeRuntime.Dashboard(8078, "s3"), rt.dashboard())
    }
}
