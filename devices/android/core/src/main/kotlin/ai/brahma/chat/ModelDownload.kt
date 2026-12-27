// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.chat

import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest

/**
 * Downloads a converted model folder for the on-device engine from its manifest:
 * {"key": "...", "files": [{"path": "dense.safetensors", "size": 123, "sha256": "..."}, ...]}.
 * Each file lands as `<path>.part` (resumed with a Range request after a drop), is checked against
 * its SHA-256, then renamed into place, so a folder is never half a model. Files already in place
 * with the right size are kept.
 */
class ModelDownload(private val http: OkHttpClient, private val base: String, private val dir: File) {
    data class FileEntry(val path: String, val size: Long, val sha256: String)

    /** Bytes done and in all, after each piece. Return false to stop (the .part files stay). */
    fun interface Progress {
        fun update(done: Long, total: Long): Boolean
    }

    fun manifest(): List<FileEntry> {
        val r = http.newCall(Request.Builder().url("$base/manifest.json").build()).execute()
        r.use {
            if (it.code != 200) throw ChatError("model manifest: HTTP ${it.code}")
            return parse(it.body?.string() ?: "")
        }
    }

    /** Whether every file of [files] is in place (by size). */
    fun complete(files: List<FileEntry>): Boolean = files.all { File(dir, it.path).length() == it.size }

    fun run(files: List<FileEntry>, progress: Progress): Boolean {
        val total = files.sumOf { it.size }
        var done = files.filter { File(dir, it.path).length() == it.size }.sumOf { it.size }
        for (f in files) {
            val dest = File(dir, f.path)
            if (dest.length() == f.size) continue
            dest.parentFile?.mkdirs()
            val part = File(dest.path + ".part")
            if (part.length() > f.size) part.delete()
            val req = Request.Builder().url("$base/${f.path}")
            if (part.length() > 0) req.header("Range", "bytes=${part.length()}-")
            http.newCall(req.build()).execute().use { r ->
                val append = r.code == 206
                if (!append && r.code != 200) throw ChatError("${f.path}: HTTP ${r.code}")
                if (!append) part.delete()
                done += part.length()
                val src = r.body?.byteStream() ?: throw ChatError("${f.path}: empty body")
                FileOutputStream(part, append).use { out ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        val n = src.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (!progress.update(done, total)) return false
                    }
                }
            }
            if (part.length() != f.size) throw ChatError("${f.path}: ${part.length()} bytes, expected ${f.size}")
            val got = sha256(part)
            if (!got.equals(f.sha256, ignoreCase = true)) {
                part.delete()
                throw ChatError("${f.path}: checksum mismatch, downloading it again next time")
            }
            if (!part.renameTo(dest)) throw IOException("could not move ${part.name} into place")
        }
        return true
    }

    companion object {
        /** The manifest's files; paths stay inside the model folder. */
        fun parse(text: String): List<FileEntry> {
            val files = Json.obj(text)["files"] as? List<*> ?: throw ChatError("model manifest has no files")
            return files.map { x ->
                val m = x as? Map<*, *> ?: throw ChatError("bad manifest entry")
                val path = m["path"] as? String ?: throw ChatError("manifest entry without a path")
                if (path.startsWith("/") || path.split('/').any { it == ".." || it.isEmpty() }) {
                    throw ChatError("manifest path $path leaves the model folder")
                }
                FileEntry(
                    path,
                    (m["size"] as? Number)?.toLong() ?: throw ChatError("$path: no size"),
                    m["sha256"] as? String ?: throw ChatError("$path: no sha256"),
                )
            }
        }

        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { s ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = s.read(buf)
                    if (n < 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
