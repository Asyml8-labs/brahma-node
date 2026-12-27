// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.node.NodeRuntime
import android.app.ActivityManager
import android.content.Context
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

/** What the status pane shows about the full node, read from its own /api (owner key, 127.0.0.1). */
data class NodeView(val running: Boolean, val state: String, val detail: String)

object NodeProbe {
    private val http = OkHttpClient.Builder().connectTimeout(1, TimeUnit.SECONDS).readTimeout(3, TimeUnit.SECONDS).build()

    fun processAlive(c: Context): Boolean =
        c.getSystemService(ActivityManager::class.java).runningAppProcesses.orEmpty().any { it.processName == "${c.packageName}:node" }

    /** Blocking (HTTP): call off the main thread. */
    fun read(c: Context): NodeView {
        val rt = NodeRuntime(c.filesDir)
        if (!processAlive(c)) return NodeView(false, c.getString(R.string.node_stopped), rt.failureReason())
        val d = rt.dashboard() ?: return NodeView(true, c.getString(R.string.node_starting), rt.lastLogLine())
        return try {
            val info = get(d, "/api/info")
            val state = get(d, "/api/state")
            val nodes = state.optJSONArray("nodes")?.length() ?: 0
            val model = info.optString("model_id").ifEmpty { "-" }
            val loaded = if (info.optBoolean("loaded")) c.getString(R.string.yes) else c.getString(R.string.no)
            NodeView(true, c.getString(R.string.node_running),
                c.getString(R.string.node_detail, model, loaded, nodes, info.optString("software", "-"), d.port))
        } catch (e: IOException) {
            NodeView(true, c.getString(R.string.node_starting), rt.lastLogLine())
        } catch (e: org.json.JSONException) {
            NodeView(true, c.getString(R.string.node_running), e.message.orEmpty())
        }
    }

    private fun get(d: NodeRuntime.Dashboard, path: String): JSONObject {
        val r = Request.Builder().url("http://127.0.0.1:${d.port}$path").header("X-Brahma-Local", d.secret).build()
        http.newCall(r).execute().use { resp ->
            if (!resp.isSuccessful) throw IOException("HTTP ${resp.code}")
            return JSONObject(resp.body?.string().orEmpty())
        }
    }
}
