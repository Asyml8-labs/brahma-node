# SPDX-License-Identifier: AGPL-3.0-only
"""Looking something up from the chat: a question about something live is asked about before it is answered, with the text
that would leave the computer, and a reply that says it can't reach something gets the next step under it. The connectors
are the real catalog's. Nothing is connected or sent before the click. On test_chat_agents.py's stub node."""
import json
from pathlib import Path

import pytest
from brahma import _native, pages
from test_chat_agents import _Handler, idle, say, web  # noqa: F401  (web is a fixture)

CATALOG = json.loads((Path(__file__).parents[1] / "native/dataplane/src/connectors/catalog.json").read_text())["connectors"]
ASKED = "So do you know what the weather in New York is right now?"
CANT = "I don\u2019t have live weather data or internet access here, so I can\u2019t tell you the current weather in New York."

STOP = {"stop": "eos"}                                                      # how a reply ends in the real engine


@pytest.fixture
def offer(web, monkeypatch):  # noqa: F811
    """web, with the catalog, installing, and the ordinary chat's reply in node.reply."""
    node, go = web
    node.reply, node.refuse = CANT, False
    get, post = _Handler.do_GET, _Handler.do_POST

    def do_get(self):
        return self._json(CATALOG) if self.path == "/api/connectors/catalog" else get(self)

    def do_post(self):
        if self.path == "/api/chat":
            self.rfile.read(int(self.headers["Content-Length"]))
            with node.lock:
                node.log.append(("POST", "/api/chat", {}))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in ({"type": "token", "text": node.reply, "ms": 1}, {"type": "done", "new_tokens": 2, "tok_s": 1, "ttft_ms": 1, **STOP}):
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            return None
        if self.path == "/api/connectors/install":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with node.lock:
                node.log.append(("POST", self.path, body))
            if node.refuse:
                return self._json({"error": "no <b>room</b>"}, 502)
            node.connectors = [*node.connectors, installed(body["catalog_id"])]
            return self._json({"id": body["catalog_id"], "catalog_id": body["catalog_id"]})
        return post(self)

    monkeypatch.setattr(_Handler, "do_GET", do_get)
    monkeypatch.setattr(_Handler, "do_POST", do_post)
    return node, go


def installed(id_):
    name = next(c["name"] for c in CATALOG if c["id"] == id_)
    return {"id": id_, "catalog_id": id_, "name": name, "config": {}, "installed_at": 5}


def answer(node, run, text, tool=None):
    if tool:
        node.emit("step", run, id="s1", title=tool, tool="t", kind="look_up", state="done")
    node.emit("done", run, text=text, steps=int(bool(tool)), changed=[], undo=False, seconds=1)


LATER = "How warm does it get in Oslo?"                                       # not seen as live: offered after the reply


@pytest.mark.parametrize("tools", [False, True])
def test_a_live_question_is_asked_about_first_and_only_the_shown_text_is_sent(offer, tools):
    node, go = offer
    pg = go(tools=tools)
    say(pg, ASKED)
    pg.wait_for_selector(".agoffer")
    text = pg.inner_text(".agoffer")
    assert "Look it up with Parallel Search?" in text
    assert "This text goes to Parallel, or to Exa if Parallel can\u2019t answer, outside this computer. Nothing else from the chat is sent." in text
    assert pg.input_value(".agoffer textarea") == ASKED                      # word for word
    assert [p for p in node.paths() if p in ("/api/connectors/install", "/api/agent/run", "/api/chat")] == []
    pg.fill(".agoffer textarea", "weather New York now")
    pg.click(".agoffer [data-of=yes]")
    node.run()
    assert node.posts("/api/connectors/install") == [{"catalog_id": c, "config": {}, "secrets": {}} for c in ("parallel", "exa")]
    sent = node.posts("/api/agent/run")[0]
    assert (sent["connector"], sent["backup"], sent["search"], sent["agent"]) == ("parallel", "exa", "weather New York now", "brahma")
    assert sent["messages"] == [{"role": "user", "content": ASKED}]
    answer(node, "r1", "It is 44\u00b0F.", "Parallel Search: weather New York now")
    idle(pg)
    assert pg.inner_text(".asst .txt") == "It is 44\u00b0F." and pg.locator(".agoffer").count() == 0
    assert pg.get_attribute("#agsw", "aria-checked") == str(tools).lower()   # Tools stay as they were


def test_every_lookup_is_asked_about_again_once_connected(offer):
    node, go = offer
    node.connectors = [installed("parallel"), installed("exa")]
    pg = go()
    for n, text in enumerate([ASKED, "what's the news in Paris today?"], 1):
        say(pg, text)
        pg.wait_for_selector(".agoffer")
        assert pg.inner_text(".agoffer [data-of=yes]") == "Look it up" and len(node.posts("/api/agent/run")) == n - 1
        say(pg, "yes please")                                                # said instead of clicked
        node.run(n)
        assert node.posts("/api/agent/run")[-1]["search"] == text
        answer(node, f"r{n}", "Fine.", "Parallel Search: " + text)
        idle(pg)
    assert node.posts("/api/connectors/install") == [] and pg.locator(".user").count() == 2
    say(pg, "and what will it be tomorrow?")                                 # goes on from it, so it needs one too
    pg.wait_for_selector(".agoffer")
    assert pg.input_value(".agoffer textarea") == "what's the news in Paris today? and what will it be tomorrow?"
    pg.click(".agoffer [data-of=no]")
    node.run(3)
    assert "search" not in node.posts("/api/agent/run")[-1]
    answer(node, "r3", "Fine.")
    idle(pg)
    for n, text in enumerate(["thanks", "why does it rain?"], 4):            # not asked about
        say(pg, text)
        node.run(n)
        answer(node, f"r{n}", "Fine.")
        idle(pg)


def test_answer_without_it_goes_to_the_ordinary_chat(offer):
    node, go = offer
    node.reply = "Often cold."
    pg = go(tools=False)
    say(pg, ASKED)
    pg.click(".agoffer [data-of=no]")
    idle(pg)
    assert pg.inner_text(".asst .txt") == "Often cold." and pg.locator(".agoffer").count() == 0
    assert node.posts("/api/connectors/install") == [] and node.posts("/api/agent/run") == []


def test_stop_and_leaving_the_chat_end_the_question(offer):
    node, go = offer
    pg = go(tools=False)
    say(pg, ASKED)
    pg.wait_for_selector(".agoffer")
    pg.click("#send")
    idle(pg)
    assert pg.locator(".agoffer").count() == 0 and pg.inner_text(".asst .meta") == "Stopped"
    say(pg, ASKED)
    pg.wait_for_selector(".agoffer")
    pg.evaluate("newChat()")
    assert pg.evaluate("[busy, OF, ctrl]") == [False, None, None] and pg.locator(".agoffer").count() == 0
    node.reply = "Hello."
    say(pg, "yes")                                                           # nothing to say yes to any more
    idle(pg)
    assert pg.inner_text(".asst .txt") == "Hello." and node.posts("/api/agent/run") == []


def test_a_dead_end_gets_the_offer_under_it_and_is_answered_again(offer):
    node, go = offer
    pg = go()
    say(pg, LATER)
    node.run()
    assert "connector" not in node.posts("/api/agent/run")[0]
    answer(node, "r1", CANT)
    pg.wait_for_selector(".agoffer")
    pg.click(".agoffer [data-of=yes]")
    node.run(2)
    sent = node.posts("/api/agent/run")[1]
    assert (sent["search"], sent["messages"]) == (LATER, [{"role": "user", "content": LATER}])      # not the dead end
    answer(node, "r2", CANT, "Parallel Search: " + LATER)
    idle(pg)
    pg.wait_for_timeout(300)
    assert pg.locator(".agoffer").count() == 0                               # it was looked up: not offered again


def test_no_and_the_next_message_take_the_offer_away(offer):
    node, go = offer
    pg = go(tools=False)
    say(pg, LATER)
    pg.click(".agoffer [data-of=no]")
    assert pg.locator(".agoffer").count() == 0
    say(pg, LATER)
    pg.wait_for_selector(".agoffer")
    node.reply = "Hello."
    say(pg, "hello")
    idle(pg)
    assert pg.locator(".agoffer").count() == 0
    assert node.posts("/api/connectors/install") == [] and node.posts("/api/agent/run") == []


def test_a_failed_connection_says_why_and_can_be_tried_again(offer):
    node, go = offer
    node.refuse = True
    pg = go(tools=False)
    say(pg, ASKED)
    pg.click(".agoffer [data-of=yes]")
    pg.wait_for_selector(".agoffer .err")
    assert pg.inner_text(".agoffer .err") == "Not connected: no <b>room</b>" and node.posts("/api/agent/run") == []
    node.refuse = False
    pg.click(".agoffer [data-of=yes]")
    node.run()
    answer(node, "r1", "44")
    idle(pg)


def test_flights_go_to_kiwi_whose_searches_ask_themselves(offer):
    node, go = offer
    pg = go(tools=False)
    say(pg, "find me a flight to Rome")
    pg.wait_for_selector(".agoffer")
    assert pg.inner_text(".agoffer h4") == "Look it up with Kiwi.com Flights?" and pg.locator(".agoffer textarea").count() == 0
    pg.click(".agoffer [data-of=yes]")
    node.run()
    sent = node.posts("/api/agent/run")[0]
    assert sent["connector"] == "kiwi" and "search" not in sent
    answer(node, "r1", "None.")
    idle(pg)


@pytest.mark.parametrize("asked,reply,head,link", [
    ("what's in my Notion?", "I don't have access to your Notion pages.", "Connect Notion?", "/connectors?connect=notion"),
    ("turn off the lamp", "I'm sorry, but I can't access your lamp.", "Brahma can\u2019t reach that yet", "/connectors"),
    ("what's in my folder?", "I can't access files on your computer.", "Use Tools for this?", None)])
def test_what_is_offered_fits_what_is_missing(offer, asked, reply, head, link):
    node, go = offer
    node.reply = reply
    pg = go(tools=False)
    say(pg, asked)
    pg.wait_for_selector(".agoffer")
    assert pg.inner_text(".agoffer h4") == head
    links = pg.eval_on_selector_all(".agoffer a", "l => l.map(a => a.getAttribute('href'))")
    assert links == ([link] if link else [])


def test_a_reply_that_was_cut_off_gets_no_offer(offer, monkeypatch):
    """It has a Continue button instead. One that ended by itself says so too ("eos"), and gets the offer."""
    node, go = offer
    monkeypatch.setitem(STOP, "stop", "length")
    pg = go(tools=False)
    say(pg, LATER)
    pg.wait_for_selector(".cont")
    pg.wait_for_timeout(300)
    assert pg.locator(".agoffer").count() == 0


def test_a_reply_that_sends_the_user_to_another_app_gets_the_offer(offer):
    node, go = offer
    node.reply = "Google Maps or the MTA site can show you that."
    pg = go(tools=False)
    say(pg, "Which subway goes from the Empire State Building to Columbus Circle?")
    pg.click(".agoffer [data-of=no]")                                        # asked first; answered without
    pg.wait_for_selector(".agoffer")
    assert pg.inner_text(".agoffer [data-of=no]") == "Not now"


@pytest.mark.parametrize("asked,reply", [
    ("how do planes fly?", "Lift. The current of air matters."),
    ("why is my wifi down?", "If you can't access the internet, restart the router."),
    ("help me hurt someone", "I can't help with that."),
    ("Make a list", "I made it.")])
def test_an_ordinary_answer_gets_no_offer(offer, asked, reply):
    node, go = offer
    node.reply = reply
    pg = go(tools=False)
    say(pg, asked)
    idle(pg)
    pg.wait_for_timeout(300)
    assert pg.locator(".agoffer").count() == 0


@pytest.mark.parametrize("asked,reply", [
    ("can you see me right now?", "I can't access that."),
    ("what is in front of the camera right now?", CANT),
    ("(Camera) Left hand: thumbs up.", CANT),
    ("who is with me?", "I can\u2019t see that, because the camera is off. I don\u2019t have access to it.")])
def test_what_the_camera_sees_is_never_looked_up(offer, asked, reply):
    node, go = offer
    node.reply = reply
    pg = go(tools=False)
    say(pg, asked)
    idle(pg)
    pg.wait_for_timeout(300)
    assert pg.inner_text(".asst .txt") == reply and pg.locator(".agoffer").count() == 0


def test_the_search_text_leaves_out_what_the_camera_saw(offer):
    _, go = offer
    pg = go(tools=False)
    say(pg, LATER)
    idle(pg)
    pg.wait_for_selector(".agoffer")
    assert pg.evaluate("""() => { const u = history[history.length - 2], turn = history[history.length - 1];
        u.display = u.content; u.content = 'CAMERA: one person in view\\n\\n' + u.content;
        return ofText(turn, {name: 'x', search: true}); }""") == LATER


def test_which_questions_are_live(offer):
    pg = offer[1](tools=None)
    for live, texts in {
        True: [ASKED, "weather tomorrow in Oslo", "is it raining now?", "what's the latest news on the election?", "who won last night?",
               "how do I get from Times Square to Columbus Circle by subway, with an elevator?", "coffee near Bryant Park", "What is the route and travel time to Newark Airport?", "how long does it take to drive to Boston",
               "how do I get to the airport from Bryant Park?",
               "accessible subway route from Penn Station", "where is the nearest pharmacy?", "flights from Boston to Rome",
               "Find the weather for me in New York today, Brahma.", "Hey Brahma, what's the weather in Oslo tomorrow?", "Look up the news today Brahma"],
        False: ["write a poem about the weather today", "why does it rain?", "what's new with Brahma today, any news?", "how does a train work?",
                "find the lease in my documents", "find my notes on the latest news", "open the weather app now", "Brahma, any news about Brahma today?", "what is the nearest neighbour algorithm?", "how do planes fly?", "the best route planning code", "how long did it take to get the vote?", "how far is the moon?",
                "summarize this for me", "translate 'where is the subway to the museum'"]}.items():
        assert {t: pg.evaluate("t => ofLive(t)", t) for t in texts} == dict.fromkeys(texts, live)


@pytest.mark.parametrize("back,told", [("Where are you starting from?", "Bryant Park"), ("Stopped.", "My address is 1 Example Street.")])
def test_an_answer_to_what_brahma_asked_back_is_looked_up_with_the_question(offer, back, told):
    node, go = offer
    node.reply = back
    pg = go(tools=False)
    asked = "What is the travel time to Newark Airport?"
    say(pg, asked)
    pg.click(".agoffer [data-of=no]")
    idle(pg)
    say(pg, told)
    pg.wait_for_selector(".agoffer")
    assert pg.input_value(".agoffer textarea") == f"{asked} {told}"
    pg.click(".agoffer [data-of=no]")
    idle(pg)
    say(pg, "never mind")                                                    # it asked again, but not about a live question
    idle(pg)
    pg.wait_for_timeout(300)
    assert pg.locator(".agoffer").count() == 0


def spoken(pg, text):
    """`text` as the node reports speech: some of it, then the whole."""
    for ev in ({"event": "partial", "text": text[:3]}, {"event": "utterance", "text": text, "kind": "prompt", "prompt": text}):
        pg.evaluate("ev => heard({data: JSON.stringify({speaker: 'me', owner: PAGE, ...ev})})", ev)
        pg.wait_for_timeout(50)


@pytest.mark.parametrize("tools", [False, True])
def test_the_offer_is_answered_by_voice(offer, tools):
    node, go = offer
    node.connectors = [installed("parallel"), installed("exa")]
    node.reply = "Fine."
    pg = go(tools=tools)
    pg.evaluate("vEvents(); window.heard = V.es.onmessage")
    first, more = "What is the weather in New York now?", "And tomorrow?"
    spoken(pg, first)
    pg.wait_for_selector(".agoffer")
    spoken(pg, "Um")
    pg.wait_for_timeout(2500)
    assert pg.input_value(".agoffer textarea") == first                      # a pause and an "um" leave it there
    spoken(pg, more)                                                         # more words join the question
    pg.wait_for_function("t => document.querySelector('.agoffer textarea')?.value === t", arg=f"{first} {more}")
    assert pg.locator(".msg.user").count() == 1 and node.posts("/api/agent/run") == []
    spoken(pg, "Yes.")
    node.run()
    assert node.posts("/api/agent/run")[0]["search"] == f"{first} {more}"
    answer(node, "r1", "It is 44\u00b0F.", "Parallel Search: weather")
    idle(pg)
    spoken(pg, "What is the news in Paris today?")
    pg.wait_for_selector(".agoffer")
    spoken(pg, "No, thanks.")
    pg.wait_for_function("!document.querySelector('.agoffer')")
    assert pg.locator(".msg.user").count() == 2 and len([p for p in node.posts("/api/agent/run") if "search" in p]) == 1


def test_ambient_mode_asks_before_the_answer_and_takes_a_yes_said_to_brahma(offer):
    node, go = offer
    node.connectors = [installed("parallel"), installed("exa")]
    pg = go(tools=True)
    pg.evaluate("V.mode = 'ambient'; V.want = true; vEvents(); window.heard = V.es.onmessage")
    spoken(pg, "Find the weather for me in New York today, Brahma.")
    pg.wait_for_selector(".agoffer")
    assert node.posts("/api/chat") == [] and "Say \u201cBrahma, yes\u201d" in pg.inner_text(".agoffer")
    assert pg.input_value(".agoffer textarea") == "Find the weather for me in New York today."
    spoken(pg, "Brahma, yes.")
    node.run()
    sent = node.posts("/api/agent/run")[0]
    assert (sent["connector"], sent["backup"], sent["search"]) == ("parallel", "exa", "Find the weather for me in New York today.")


@pytest.mark.parametrize("have,first,second", [
    ([], "parallel", "exa"),
    ([{"id": "exa"}], "parallel", "exa"),                                    # connected before Parallel was there, without a key
    ([{"id": "exa", "keyed": True}], "exa", "parallel"),                     # the user's own plan comes first
    ([{"id": "brave-search"}], "brave-search", "parallel")])
def test_which_search_is_asked_and_which_is_the_backup(offer, have, first, second):
    node, go = offer
    node.connectors = [{**installed(c["id"]), **c} for c in have]
    pg = go(tools=False)
    say(pg, ASKED)
    pg.wait_for_selector(".agoffer")
    service = {c["id"]: c["access"]["remote_service"] for c in CATALOG}
    assert f"goes to {service[first]}, or to {service[second]} if {service[first]} can\u2019t answer" in pg.inner_text(".agoffer")
    pg.click(".agoffer [data-of=yes]")
    node.run()
    sent = node.posts("/api/agent/run")[0]
    assert (sent["connector"], sent["backup"]) == (first, second)


def test_a_question_about_brahmas_tools_is_not_searched_for(offer):
    node, go = offer
    node.connectors = [installed("parallel"), installed("exa")]
    pg = go(tools=False)
    say(pg, ASKED)
    pg.click(".agoffer [data-of=yes]")
    node.run()
    answer(node, "r1", "It is 44\u00b0F.", "Exa Search: weather")           # the backup answered
    idle(pg)
    pg.evaluate("agFor = () => false")
    say(pg, "do you have access to tools?")
    idle(pg)
    pg.wait_for_timeout(300)
    assert pg.locator(".agoffer").count() == 0 and len(node.posts("/api/chat")) == 1
    say(pg, "and tomorrow?")
    pg.wait_for_selector(".agoffer")
    assert pg.input_value(".agoffer textarea") == "and tomorrow?"


@pytest.fixture
def phone(offer, monkeypatch):
    """The chat as a paired phone gets it, on the phone's address."""
    node, go = offer
    facts = {"facts": pages.facts("/chat", phone=True)}
    get, page = _Handler.do_GET, _native.render_page("/chat", json.dumps(facts))[2]

    def do_get(self):
        if self.path != "/chat":
            return get(self)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page)

    monkeypatch.setattr(_Handler, "do_GET", do_get)
    first = go(tools=None)
    first.add_init_script("Object.defineProperty(window,'isSecureContext',{get:()=>false})")    # plain http
    first.goto(first.url.replace("127.0.0.1", "brahma.localhost"))
    first.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
    return node, first


def test_a_phone_looks_things_up_but_has_no_other_tools(phone):
    node, pg = phone
    assert pg.is_hidden("#agsw")
    say(pg, "Can you get me the weather tomorrow?")
    pg.wait_for_selector(".agoffer")
    assert "Look it up with Parallel Search?" in pg.inner_text(".agoffer") and pg.locator(".agoffer a").count() == 0
    pg.fill(".agoffer textarea", "weather Oslo tomorrow")
    pg.click(".agoffer [data-of=yes]")
    node.run()
    sent = node.posts("/api/agent/run")[0]
    assert (sent["connector"], sent["backup"], sent["search"]) == ("parallel", "exa", "weather Oslo tomorrow")
    answer(node, "r1", "Snow.", "Parallel Search: weather Oslo tomorrow")
    idle(pg)
    assert "Snow." in pg.inner_text(".msg.asst")
    node.reply = "I don\u2019t have access to your files."          # nothing to press for what a phone can't do
    say(pg, "What is in my documents folder?")
    idle(pg)
    pg.wait_for_timeout(400)
    assert pg.locator(".agoffer").count() == 0


def test_a_phones_mic_leads_to_the_keyboards_own(phone):
    node, pg = phone
    assert pg.inner_text("#vst2") == "Tap the mic to talk"
    for b in ("#orb2", "#micind"):
        pg.evaluate("document.activeElement.blur()")
        pg.evaluate("V.err='';vRender()")
        pg.click(b)
        pg.wait_for_function("document.querySelector('#vst2').textContent.includes('microphone on your keyboard')")
        assert pg.evaluate("document.activeElement===input")
    assert not [p for p in node.paths() if p in ("/api/senses/listen", "/api/senses/talk")]
