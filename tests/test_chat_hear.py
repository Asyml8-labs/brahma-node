# SPDX-License-Identifier: AGPL-3.0-only
"""Listening when asked (docs/voice.md): the words that ask for it, and the five seconds the chat page records.

The page tests run in headless Chromium, whose stand-in microphone beeps, and skip without Chrome or Playwright.
"""
import json
import re
import shutil
import subprocess

import pytest
from brahma import pages
from test_chat_mic import CHROME, needs_chrome

HEAR = ["Can you hear the music loop in the background?", "can you hear this song?", "Can you hear me?",
        "what do you hear?", "What can you hear right now?", "do you hear anything", "Can you still hear?",
        "why can't you hear the music?", "are you able to hear music", "Don't you hear that noise?",
        "you should be able to hear this", "can you listen to this song", "listen to this",
        "Listen to the music and tell me what it is", "what song is this?", "what song is playing", "what's playing?",
        "What is this song?", "What music is this", "what's that sound?", "what's the song playing in the background",
        "what song am I listening to?", "who sings this?", "who wrote this song", "name this tune",
        "identify the song", "is my microphone working?", "use your microphone"]
NOT_HEAR = ["did you hear about the merger?", "can you hear from customers", "what do you hear about Apple",
            "have you heard the news", "I hear you", "do you hear of any jobs", "that sounds good",
            "do you listen to music?", "can you listen to feedback from users", "listen, I need a plan",
            "what song is best for a wedding", "what song was that Beatles hit", "what's a good song to play",
            "write a song about rain", "what is this", "is this sound reasoning",
            "what does this sound like as a tagline", "who wrote this book", "who made this decision",
            "what is playing at the cinema", "is the microphone patent expired", "look at me"]


def test_words_that_ask_brahma_to_listen():
    js = re.search(r"const HEAR_RE=/(.*?)/i;", pages.render("/chat")).group(1)
    assert "(?<" not in js, "older Safari has no lookbehind"
    wrong = [t for t in HEAR + NOT_HEAR if bool(re.search(js, t, re.I)) != (t in HEAR)]
    assert not wrong
    if shutil.which("node"):                     # the browser's regex engine agrees with Python's
        prog = f"process.stdout.write(JSON.stringify({json.dumps(HEAR + NOT_HEAR)}.filter(t=>/{js}/i.test(t))))"
        out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
        assert json.loads(out.stdout) == HEAR, out.stderr


async def _ask(q, tools=False, caps=None, mic=True, answer=(200, {"sound_id": "s1", "heard": "I hear music."})):
    """Send `q` on the real page: what it posted as sound, and the body of the chat or agent request."""
    from playwright.async_api import async_playwright
    page = pages.render("/chat")
    if caps:
        page = re.sub(r"const CAPS=\{.*?\};", f"const CAPS={json.dumps(caps)};", page, count=1)
    sounds, sent = [], {}
    async with async_playwright() as pw:
        b = await pw.chromium.launch(executable_path=CHROME, headless=True, args=[
            "--no-sandbox", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required",
            "--use-fake-ui-for-media-stream" if mic else "--deny-permission-prompts",
            "--unsafely-treat-insecure-origin-as-secure=http://brahma.test"])
        p = await b.new_page()

        async def api(route):
            r = route.request
            path = r.url.split("brahma.test/", 1)[1].split("?")[0]
            if path == "chat":
                return await route.fulfill(content_type="text/html", body=page)
            if path == "api/senses/sounds":
                sounds.append(r.post_data_buffer)
                return await route.fulfill(status=answer[0], json=answer[1])
            if path in ("api/chat", "api/agent/run"):
                sent[path] = json.loads(r.post_data)
                return await route.fulfill(status=500, json={"error": "seen"})
            if path == "api/chats" and r.method == "POST":
                return await route.fulfill(json={"groups": [], "chats": [], "chat": {"id": "b" * 16, "title": "t"}})
            if path == "api/chats":
                return await route.fulfill(json={"groups": [], "chats": []})
            if path == "api/info":
                return await route.fulfill(json={"board": "test"})
            return await route.fulfill(status=404, json={"error": "not in this test"})

        await p.route("http://brahma.test/**", api)
        await p.goto("http://brahma.test/chat")
        await p.evaluate("([q,tools])=>{input.value=q;submit({tools})}", [q, tools])
        for _ in range(150):
            if sent:
                break
            await p.wait_for_timeout(100)
        left = await p.evaluate("hearEnd")
        await b.close()
    assert left is None
    (path, body), = sent.items()
    assert path == ("api/agent/run" if tools else "api/chat")
    return sounds, body


@needs_chrome
@pytest.mark.parametrize("tools", [False, True])
async def test_asking_records_five_seconds_and_sends_what_was_heard(tools):
    sounds, body = await _ask("Can you hear the music?", tools)
    assert body["sounds"] == {"sound_id": "s1"}
    (pcm,) = sounds
    assert 4.9 * 32000 <= len(pcm) <= 5.2 * 32000, len(pcm)       # 16 kHz, 16 bits
    assert max(memoryview(pcm).cast("h")) > 1000, "the stand-in microphone's beeps are in it"


@needs_chrome
async def test_another_message_leaves_the_microphone_alone():
    sounds, body = await _ask("What is two plus two?")
    assert not sounds and "sounds" not in body


@needs_chrome
@pytest.mark.parametrize("why,state", [
    ({"caps": {"perception.hearing": False}}, "off"), ({"mic": False}, "refused"),
    ({"answer": (200, {"state": "missing"})}, "missing"), ({"answer": (503, {"error": "down"})}, "failed")])
async def test_not_hearing_names_why(why, state):
    sounds, body = await _ask("what song is this?", **why)
    assert body["sounds"] == {"state": state} and len(sounds) == (state in ("missing", "failed"))
