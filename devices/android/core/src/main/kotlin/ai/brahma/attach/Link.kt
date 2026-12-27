// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.attach

import java.net.Inet4Address
import java.net.Inet6Address
import java.net.InetAddress
import java.net.URI
import java.net.URLDecoder
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.util.Base64

/**
 * A pairing link: `brahma-attach://host:port/?id=d-...&key=<base64url>&node=N&name=...`.
 * It carries the device key, so it is a secret: [toString] never prints the key.
 */
class Link(val host: String, val port: Int, val deviceId: String, key: ByteArray, val nodeId: Long = 0, val name: String = "") {
    private val keyBytes = key.copyOf()

    /** A copy of the device key; callers should wipe it when done. */
    fun key(): ByteArray = keyBytes.copyOf()

    fun url(): String {
        val h = if (':' in host) "[$host]" else host
        val sb = StringBuilder("brahma-attach://").append(h).append(':').append(port)
            .append("/?id=").append(quote(deviceId))
            .append("&key=").append(Base64.getUrlEncoder().withoutPadding().encodeToString(keyBytes))
            .append("&node=").append(nodeId)
        if (name.isNotEmpty()) sb.append("&name=").append(quote(name))
        return sb.toString()
    }

    fun wsUrl(): String {
        val h = if (':' in host) "[$host]" else host
        return "ws://$h:$port$PATH"
    }

    /** host:port for display; no secret. */
    fun endpoint(): String = if (':' in host) "[$host]:$port" else "$host:$port"

    override fun toString(): String = "Link(${endpoint()}, id=$deviceId, node=$nodeId, name=$name, key=<redacted>)"

    override fun equals(other: Any?): Boolean =
        other is Link && other.host == host && other.port == port && other.deviceId == deviceId && other.nodeId == nodeId &&
            other.name == name && AttachCrypto.equalsConstantTime(other.keyBytes, keyBytes)

    override fun hashCode(): Int = (host.hashCode() * 31 + port) * 31 + deviceId.hashCode()

    companion object {
        const val SCHEME = "brahma-attach"
        const val PATH = "/brahma/attach/v1"
        private val ID = Regex("[A-Za-z0-9._-]{1,64}")

        /** Python's urllib.parse.quote with its default safe "/". */
        private fun quote(s: String): String =
            URLEncoder.encode(s, "UTF-8").replace("+", "%20").replace("*", "%2A").replace("%2F", "/").replace("%7E", "~")

        /** parse_qs's unquote_plus. The JDK's own error message would quote the input, which may hold the key. */
        private fun unquote(s: String): String = try {
            URLDecoder.decode(s, "UTF-8")
        } catch (_: IllegalArgumentException) {
            throw IllegalArgumentException("link query is malformed")
        }

        /** Parses and validates a link; throws [IllegalArgumentException] with a message safe to show (never the key). */
        fun parse(text: String): Link {
            val s = text.trim()
            val uri = try { URI(s) } catch (_: Exception) { throw IllegalArgumentException("not a brahma-attach:// link") }
            if (uri.scheme != SCHEME) throw IllegalArgumentException("not a brahma-attach:// link")
            var host = uri.host ?: throw IllegalArgumentException("link has no host")
            if (host.startsWith("[") && host.endsWith("]")) host = host.substring(1, host.length - 1)
            host = host.lowercase()
            val port = uri.port
            if (port !in 1..65535) throw IllegalArgumentException("link has no port")
            val q = HashMap<String, String>()
            for (part in (uri.rawQuery ?: "").split('&')) {
                if (part.isEmpty()) continue
                val eq = part.indexOf('=')
                if (eq <= 0) continue
                val k = unquote(part.substring(0, eq))
                val v = unquote(part.substring(eq + 1))
                q.putIfAbsent(k, v)        // parse_qs: the first value wins
            }
            val id = q["id"] ?: throw IllegalArgumentException("link has no device id")
            if (!ID.matches(id)) throw IllegalArgumentException("device id is malformed")
            val k64 = q["key"] ?: throw IllegalArgumentException("link has no key")
            val key = try { Base64.getUrlDecoder().decode(k64) } catch (_: IllegalArgumentException) {
                throw IllegalArgumentException("device key is not base64url")
            }
            if (key.size != AttachCrypto.KEY_BYTES) {
                key.fill(0)
                throw IllegalArgumentException("device key must be 32 bytes")
            }
            val node = q["node"]?.toLongOrNull() ?: 0L
            if (node < 0 || node > 0xFFFFFFFFL) throw IllegalArgumentException("node id is out of range")
            val name = (q["name"] ?: "").take(128)
            val link = Link(host, port, id, key, node, name)
            key.fill(0)
            return link
        }

        /**
         * True for addresses a LAN or tailnet parent can have: loopback, RFC 1918, link-local,
         * CGNAT 100.64/10 (Tailscale), and IPv6 ULA fc00::/7 and link-local fe80::/10.
         */
        fun isPrivate(a: InetAddress): Boolean {
            if (a.isLoopbackAddress || a.isLinkLocalAddress || a.isSiteLocalAddress) return true
            val b = a.address
            if (a is Inet4Address) {
                val b0 = b[0].toInt() and 0xFF
                val b1 = b[1].toInt() and 0xFF
                return b0 == 100 && b1 in 64..127
            }
            if (a is Inet6Address) return (b[0].toInt() and 0xFE) == 0xFC
            return false
        }
    }
}
