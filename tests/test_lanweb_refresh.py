# SPDX-License-Identifier: AGPL-3.0-only
"""The LAN settings page refreshes with one loop that waits for each answer, and a slower, older
answer never paints over a newer one. The page's own script runs in node against a stub DOM,
fetch and timer, so the tests check what it does, not how it is written."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

import re

from brahma import pages

# the LAN section's script on the Settings page (native/dataplane/src/pages/settings.html)
SETTINGS_SCRIPT = next(s for s in re.findall(r"<script>.*?</script>", pages.render("/settings"), re.S)
                       if "#lan-sum" in s)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not found")

HARNESS = r"""
const assert = require('assert');
const els = {};
const el = s => els[s] ??= {textContent: '', innerHTML: '', value: '', on: {},
                             addEventListener(t, f) { this.on[t] = f; }};
let open;                                           // what opening Settings starts
globalThis.document = {querySelector: el, addEventListener(t, f) { if (t === 'settings') open = f; }};
const pending = [];
let fetches = 0;
globalThis.fetch = (url) => { fetches++; return new Promise(res => pending.push({url, res})); };
const timers = [];
globalThis.setTimeout = (f, ms) => { timers.push({f, ms}); };
const answer = body => ({ok: true, status: 200, json: async () => body});
const settle = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
const take = url => { const i = pending.findIndex(p => p.url === url); assert(i >= 0, url); return pending.splice(i, 1)[0]; };

(async () => {
  eval(SCRIPT);
  await settle();
  assert.strictEqual(fetches, 0);                 // the chat is showing
  open();
  open();                                         // still one loop
  await settle();
  // the first refresh is in flight: nothing else is fetched and no timer is set until it answers
  assert.strictEqual(fetches, 1);
  assert.strictEqual(timers.length, 0);
  take('api/lan').res(answer({on: true, members: 1}));
  await settle();
  assert.match(el('#lan-sum').textContent, /has 1 machine\./);
  assert.deepStrictEqual(timers.map(t => t.ms), [3000]);

  // the timer's refresh (A) is still out when Approve triggers another (B); B answers first
  timers.shift().f();
  await settle();
  const btn = {disabled: false, dataset: {id: 'r1', ok: '1'}};
  el('#lan').on.click({target: {closest: s => s.includes('button[data-id]') ? btn : null}});
  await settle();
  take('api/lan/decide').res(answer({}));
  await settle();
  const a = take('api/lan'), b = take('api/lan');
  b.res(answer({on: true, members: 3}));
  await settle();
  assert.match(el('#lan-sum').textContent, /has 3 machines\./);
  a.res(answer({on: true, members: 2}));          // older and slower: dropped
  await settle();
  assert.match(el('#lan-sum').textContent, /has 3 machines\./);
  // one loop: A's answer schedules the next tick, B (a click's load) schedules none
  assert.deepStrictEqual(timers.map(t => t.ms), [3000]);
  el('#settings').hidden = true;                  // back in the chat: the loop ends
  timers.shift().f();
  await settle();
  assert.strictEqual(pending.length + timers.length, 0);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"""


def _run_page_script() -> subprocess.CompletedProcess:
    js = SETTINGS_SCRIPT.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    return subprocess.run(["node", "-e", f"const SCRIPT = {json.dumps(js)};\n{HARNESS}"],
                          capture_output=True, text=True, timeout=60, check=False)


def test_one_refresh_loop_waits_for_each_answer_and_drops_a_stale_one():
    r = _run_page_script()
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
