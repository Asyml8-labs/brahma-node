// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.chat

import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import java.io.File
import java.net.URI
import java.nio.file.Files
import java.util.Base64

class ChatTest {
    private lateinit var server: MockWebServer
    private val http = OkHttpClient()

    @Before fun up() { server = MockWebServer().also { it.start() } }
    @After fun down() { server.shutdown() }

    private fun base() = server.url("/").toString().trimEnd('/')

    @Test fun jsonRoundTrips() {
        val v = Json.parse("""{"a":[1,2.5,-3e2,true,null],"s":"x\"\\\n\u00e9🙂","o":{}}""")
        assertEquals(
            mapOf("a" to listOf(1.0, 2.5, -300.0, true, null), "s" to "x\"\\\né🙂", "o" to emptyMap<String, Any?>()),
            v,
        )
        assertEquals("""{"a":[1,2.5,true,null],"s":"x\"\\\n\u0001"}""",
            Json.write(mapOf("a" to listOf(1, 2.5, true, null), "s" to "x\"\\\n\u0001")))
        assertEquals(v, Json.parse(Json.write(v)))
        for (bad in listOf("{", "[1,]", "{\"a\" 1}", "tru", "\"x", "1 2")) {
            try { Json.parse(bad); fail(bad) } catch (e: Json.Error) { }
        }
    }

    @Test fun findsThePairingLink() {
        assertEquals("1.2.3.4", Pairing.phoneLink(" http://1.2.3.4:47190/phone?code=ab%2Bc ")?.host)
        assertEquals("ab+c", Pairing.query(URI("http://h/phone?code=ab%2Bc"))["code"])
        assertNull(Pairing.phoneLink("http://1.2.3.4:47190/chat?code=x"))
        assertNull(Pairing.phoneLink("http://1.2.3.4:47190/phone"))
        assertNull(Pairing.phoneLink("mybrahma://pair?token=x"))
        assertEquals("/phone", Pairing.anyLink("mybrahma://phone?link=http%3A%2F%2F10.0.0.5%3A47190%2Fphone%3Fcode%3Dab%252Bc")?.path)
        assertEquals("ab+c", Pairing.query(Pairing.anyLink("mybrahma://phone?link=http%3A%2F%2F10.0.0.5%3A47190%2Fphone%3Fcode%3Dab%252Bc")!!)["code"])
        assertNull(Pairing.anyLink("mybrahma://phone?link=http%3A%2F%2Fevil%2Fchat"))
        assertEquals("tok", Pairing.cookieValue("brahma_phone=tok; Path=/; HttpOnly", "brahma_phone"))
        assertNull(Pairing.cookieValue("other=tok; Path=/", "brahma_phone"))
    }

    @Test fun redeemsTheCodeForTheCookie() {
        server.enqueue(MockResponse().setResponseCode(303).setHeader("Location", "/chat")
            .addHeader("Set-Cookie", "brahma_phone=secret; Path=/; Max-Age=10; HttpOnly; SameSite=Strict"))
        val d = Pairing.redeem(URI("${base()}/phone?code=abc"), http, "Brahma for Android (Pixel 8)")
        assertEquals(Desktop(base(), "secret"), d)
        val r = server.takeRequest()
        assertEquals("POST", r.method)
        assertEquals("/phone?code=abc", r.path)
        assertEquals("Brahma for Android (Pixel 8)", r.getHeader("User-Agent"))

        server.enqueue(MockResponse().setResponseCode(403))
        try {
            Pairing.redeem(URI("${base()}/phone?code=used"), http, "x")
            fail()
        } catch (e: ChatError) {
            assertTrue(e.message!!.contains("expired"))
        }
    }

    @Test fun streamsAReplyFromTheDesktop() {
        val wav = byteArrayOf(82, 73, 70, 70)
        val sse = listOf(
            ": ping",
            """data: {"type":"prefill"}""",
            """data: {"type":"token","text":"Hel"}""",
            """data: {"type":"token","text":"lo"}""",
            """data: {"type":"speech","seq":0,"text":"Hello","wav_b64":"${Base64.getEncoder().encodeToString(wav)}","sr":24000}""",
            """data: {"type":"done","model":"granite","new_tokens":2,"tok_s":9.5}""",
        ).joinToString("\n\n", postfix = "\n\n")
        server.enqueue(MockResponse().setBody(sse).setHeader("Content-Type", "text/event-stream"))
        val c = DesktopClient(Desktop(base(), "secret"), http)
        val got = mutableListOf<Event>()
        val done = c.reply(listOf(Turn("user", "hi")), listOf(Attachment("a.jpg", "image/jpeg", byteArrayOf(1, 2))), true) {
            got.add(it); true
        }
        assertEquals("granite", done["model"])
        assertEquals(listOf(Event.Text("Hel"), Event.Text("lo")), got.filterIsInstance<Event.Text>())
        val sp = got.filterIsInstance<Event.Speech>().single()
        assertTrue(sp.wav.contentEquals(wav))
        val r = server.takeRequest()
        assertEquals("/api/chat", r.path)
        assertEquals("brahma_phone=secret", r.getHeader("Cookie"))
        assertNull(r.getHeader("Origin"))      // the desktop's same-origin gate passes header-less calls
        val body = Json.obj(r.body.readUtf8())
        assertEquals("chat", body["source"])
        assertEquals(true, body["speak"])
        assertEquals(listOf(mapOf("role" to "user", "content" to "hi")), body["messages"])
        assertEquals("AQI=", ((body["attachments"] as List<*>)[0] as Map<*, *>)["data_b64"])
    }

    @Test fun desktopErrorsReachTheApp() {
        server.enqueue(MockResponse().setBody("data: {\"type\":\"error\",\"error\":\"model failed\"}\n\n"))
        try {
            DesktopClient(Desktop(base(), "s"), http).reply(listOf(Turn("user", "x"))) { true }
            fail()
        } catch (e: ChatError) {
            assertEquals("model failed", e.message)
        }
        server.enqueue(MockResponse().setResponseCode(401))
        try {
            DesktopClient(Desktop(base(), "s"), http).reply(listOf(Turn("user", "x"))) { true }
            fail()
        } catch (e: ChatError) {
            assertTrue(e.message!!.contains("Pair it again"))
        }
    }

    @Test fun usesTheDeviceWhenTheDesktopIsAway() {
        val device = object : ChatEngine {
            override val where = "device"
            override fun reply(turns: List<Turn>, attachments: List<Attachment>, speak: Boolean, sink: (Event) -> Boolean) =
                emptyMap<String, Any?>()
            override fun cancel() {}
        }
        server.enqueue(MockResponse().setBody("{}"))
        val near = DesktopClient(Desktop(base(), "s"), http)
        assertSame(near, ChatRouter({ near }, { device }).pick())
        server.shutdown()                       // off the desktop's Wi-Fi
        assertSame(device, ChatRouter({ near }, { device }).pick())
        assertSame(device, ChatRouter({ null }, { device }).pick())
        assertNull(ChatRouter({ null }, { null }).pick())
    }

    @Test fun settingsOffersWhatThisDeviceRunsAlone() {
        val gb = 1L shl 30
        val phone = ModelSetting.Profile(ramBytes = 8 * gb, freeDiskBytes = 100 * gb)
        val small = ModelSetting.Model("granite", denseBytes = gb / 2, totalBytes = 2 * gb)
        val mid = ModelSetting.Model("mid", denseBytes = 3 * gb, totalBytes = 60 * gb)
        val huge = ModelSetting.Model("2t", denseBytes = 30 * gb, totalBytes = 1000 * gb)
        assertEquals(ModelSetting.Fit.RAM, ModelSetting.fit(small, phone))
        assertEquals(ModelSetting.Fit.DISK, ModelSetting.fit(mid, phone))
        assertEquals(ModelSetting.Fit.ASSIST, ModelSetting.fit(huge, phone))
        assertEquals(ModelSetting.Fit.ASSIST, ModelSetting.fit(mid, phone.copy(freeDiskBytes = gb)))
        assertEquals(ModelSetting.Fit.DISK, ModelSetting.fit(mid, phone.copy(freeDiskBytes = gb), installed = true))
        assertEquals(ModelSetting.DEFAULT, ModelSetting.current(null, phone))
        assertEquals("mid", ModelSetting.current(mid, phone))
        assertEquals(ModelSetting.DEFAULT, ModelSetting.current(huge, phone))
    }

    @Test fun downloadsAndChecksAModel() {
        val a = "hello model".toByteArray()
        val dir = Files.createTempDirectory("model").toFile()
        val sha = File(dir, "x").also { it.writeBytes(a) }.let { ModelDownload.sha256(it) }.also { File(dir, "x").delete() }
        val manifest = """{"key":"m","files":[{"path":"experts/L0.E0.safetensors","size":${a.size},"sha256":"$sha"}]}"""
        server.enqueue(MockResponse().setBody(manifest))
        server.enqueue(MockResponse().setBody(Buffer().write(a)))
        val dl = ModelDownload(http, base(), dir)
        val files = dl.manifest()
        assertFalse(dl.complete(files))
        assertTrue(dl.run(files) { _, _ -> true })
        assertTrue(dl.complete(files))
        assertTrue(File(dir, "experts/L0.E0.safetensors").readBytes().contentEquals(a))
        try {
            ModelDownload.parse("""{"files":[{"path":"../x","size":1,"sha256":"a"}]}""")
            fail()
        } catch (e: ChatError) { }
    }
}
