# SPDX-License-Identifier: AGPL-3.0-only
"""The chat page's own APIs: the model picker (models_api.py), the routes the dashboard serves saved
chats and models on, and the page's scripts. The chat store itself (chats.py over brahma._native) is
tested in native/dataplane/src/chats_tests.rs."""
import io
import json
import os
import types

import pytest

from brahma import models_api
from osmodes import has_mode
from brahma import pages


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    return tmp_path


def _model(home, name, arch_name):
    d = home / "models" / name
    d.mkdir(parents=True)
    (d / "arch.json").write_text(json.dumps({"name": arch_name}))
    (d / "dense.safetensors").write_bytes(b"")
    (d / "manifest.json").write_text(json.dumps({"plan": {"experts_total_gb": 2.25, "token_node_dense_gb_fp32": 0.5}}))
    return d


def _node(src, members=1):
    return types.SimpleNamespace(spec=types.SimpleNamespace(source_dir=str(src), name="Active"),
                                 members={i: {} for i in range(members)})


def test_models_listing_marks_the_active_one_and_skips_helpers(home, monkeypatch):
    a = _model(home, "granite-1b", "granite-3.1-1b")
    _model(home, "other-moe", "Other MoE")
    (home / "models" / "stt-parakeet").mkdir()                      # a speech model: not a chat model
    monkeypatch.delenv(models_api.RUN_ENV, raising=False)
    j = models_api.listing(_node(a))
    assert [m["id"] for m in j["models"]] == ["granite-1b", "other-moe"]
    assert j["active"] == "granite-1b" and j["models"][0]["active"] and not j["models"][1]["active"]
    assert j["models"][0]["ram_gb"] == 4.0 and j["models"][1]["ram_gb"] == 3.8
    assert not j["can_switch"] and "brahma run" in j["why_not"]


def test_switch_rewrites_the_config_and_asks_for_a_restart(home, monkeypatch):
    a, b = _model(home, "granite-1b", "Granite"), _model(home, "other-moe", "Other MoE")
    (home / "config.json").write_text(json.dumps({"model_dir": str(a), "data_dir": "x", "mesh_key": "k"}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api._restart, "is_set", lambda: False)
    flagged = []
    monkeypatch.setattr(models_api._restart, "set", lambda: flagged.append(1))
    assert models_api.switch(_node(a), "../granite-1b")[0] == 400
    assert models_api.switch(_node(a), "missing")[0] == 404
    monkeypatch.setattr(models_api, "mesh_fit", lambda *k: "ram")
    assert models_api.listing(_node(a, members=3))["can_switch"], "other nodes serve their own model"
    st, res = models_api.switch(_node(a), "granite-1b")
    assert st == 200 and res["restarting"] is False and not flagged, "the active model needs no restart"
    st, res = models_api.switch(_node(a), "other-moe")
    assert st == 200 and res["restarting"] and flagged
    cfg = json.loads((home / "config.json").read_text())
    assert cfg["model_dir"] == os.path.realpath(b) and cfg["data_dir"].endswith("other-moe") and cfg["mesh_key"] == "k"
    assert has_mode(home / "config.json", 0o600)


def test_switch_during_a_restart_is_refused_even_for_the_running_model(home, monkeypatch):
    a, _ = _model(home, "granite-1b", "Granite"), _model(home, "other-moe", "Other MoE")
    (home / "config.json").write_text(json.dumps({"model_dir": str(a)}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api._restart, "is_set", lambda: True)
    for target in ("other-moe", "granite-1b"):          # granite is still loaded, but the restart loads other-moe
        st, res = models_api.switch(_node(a), target)
        assert st == 409 and "restart" in res["error"], target


def test_chat_page_saves_the_reply_on_done_not_on_stream_close():
    CHAT = pages.render("/chat")
    done = CHAT[CHAT.index("ev.type==='done'"):]
    done = done[:done.index("else if(ev.type==='attachments')")]
    assert "cSave()" in done and "turn.content=out" in done, "speech can hold the stream open; the reply must not wait"


def test_switch_refuses_a_model_too_big_for_this_machine(home, monkeypatch):
    a = _model(home, "granite-1b", "Granite")
    big = _model(home, "huge-moe", "Huge")
    (big / "manifest.json").write_text(json.dumps({"plan": {"experts_total_gb": 400}}))
    (home / "config.json").write_text(json.dumps({"model_dir": str(a)}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    import brahma.profiler as prof
    monkeypatch.setattr(prof, "ram_gb", lambda: 48.0)
    st, res = models_api.switch(_node(a), "huge-moe")
    assert st == 409 and res["fit"] == "assist" and "needs assist" in res["error"]
    assert json.loads((home / "config.json").read_text())["model_dir"] == str(a)


class _H:
    """Enough of a BaseHTTPRequestHandler for the dashboard's chat-ui routes."""
    def __init__(self, path, body=None, ctype="application/json"):
        raw = json.dumps(body).encode() if body is not None else b""
        self.path, self.rfile, self.wfile = path, io.BytesIO(raw), io.BytesIO()
        self.headers = {"Content-Type": ctype, "Content-Length": str(len(raw))}
        self.status, self.close_connection = None, False

    def send_response(self, code):
        self.status = code

    def send_header(self, *a):
        pass

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue())


def test_dashboard_routes_for_chats_and_models(home):
    from brahma.dashboard import _chat_ui_route
    coord = types.SimpleNamespace(node=_node(_model(home, "granite-1b", "Granite")))
    h = _H("/api/chats", {"op": "new", "title": "Hello"})
    assert _chat_ui_route(h, "post", coord, None) and h.status == 200
    cid = h.json()["chat"]["id"]
    h = _H(f"/api/chats/{cid}")
    assert _chat_ui_route(h, "get", coord, None) and h.json()["title"] == "Hello"
    h = _H("/api/chats/0000000000000000")
    _chat_ui_route(h, "get", coord, None)
    assert h.status == 404
    h = _H("/api/chats", {"op": "new"}, ctype="text/plain")            # a form post from another page
    _chat_ui_route(h, "post", coord, None)
    assert h.status == 415
    h = _H("/api/models")
    _chat_ui_route(h, "get", coord, None)
    assert h.status == 200 and h.json()["active"] == "granite-1b"
    assert _chat_ui_route(_H("/api/info"), "get", coord, None) is False


def _trace(calls, node, names={}):
    """Run the chat page's own traceHTML in node on a token's calls, as the done event would."""
    import re
    import shutil
    import subprocess
    PAGE = pages.render("/chat")
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = "\n".join(re.search(pat, PAGE, re.S).group(0) for pat in (
        r"const NODE_COLS=.*?;", r"const esc=.*?;\n", r"const escA=.*?;\n", r"function traceHTML\(.*?\n<div class=\"legend\">.*?`}\n"))
    prog = js + "process.stdout.write(traceHTML(%s,[10,12],'attention ran on this node',%d,%s))" % (json.dumps(calls), node, json.dumps(names))
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout


def _calls(*hosts):
    return [{"layer": i % 2, "expert": f"L{i % 2}.E{i}", "host": h, "board": 1, "enc": "FP32", "ms": 1.5}
            for i, h in enumerate(hosts)]


def test_mesh_trace_names_nodes_not_boards():
    PAGE = pages.render("/chat")
    trace = PAGE[PAGE.index("function traceHTML"):PAGE.index("async function submit")]
    for old in ("Board 1", "Board 2", "Super-compute", "c.board"):
        assert old not in trace, old
    assert "info.board" not in PAGE, "the page no longer counts calls by board"


def test_mesh_trace_on_one_node_is_all_this_node():
    html = _trace(_calls(55989, 55989, 55989), 55989)
    assert html.count('class="chip me"') == 3 and "var(--self)" in html
    assert "Node 55989, <b>this node</b> · 3 calls" in html and html.count("Node ") == 4
    assert "Board" not in html and "Super" not in html


def test_mesh_trace_gives_each_other_node_its_own_colour_and_id():
    html = _trace(_calls(9, 7, 55989, 7, 9, 3), 55989)
    legend = html[html.index('class="legend"'):]
    # this node first, then the others in id order, each with its own theme colour and its id
    assert [legend.index(s) for s in ("Node 55989, <b>this node</b>", "Node 3 ·", "Node 7 ·", "Node 9 ·")] == sorted(
        legend.index(s) for s in ("Node 55989, <b>this node</b>", "Node 3 ·", "Node 7 ·", "Node 9 ·"))
    assert "Node 7 · 2 calls" in legend and "Node 3 · 1 call<" in legend
    for host, var in ((3, "--b1"), (7, "--head"), (9, "--b0")):
        assert f'on Node {host} · FP32 · 1.5 ms" style="background:var({var})">{host}<' in html
    assert 'on Node 55989 · FP32 · 1.5 ms" style="background:var(--self)">55989<' in html
    assert html.count('class="chip me"') == 1


def test_mesh_trace_names_each_node_with_its_number():
    html = _trace(_calls(7, 9), 7, {7: "Phobos (7)", 9: "Io (9)"})
    assert "Phobos (7), <b>this node</b> · 1 call" in html and "Io (9) · 1 call" in html
    assert 'on Io (9) · FP32' in html


def test_mesh_trace_without_this_node_lists_only_the_others():
    html = _trace(_calls(4, 5), 1)
    assert "this node</b>" not in html and "Node 4 · 1 call" in html and "Node 5 · 1 call" in html


def test_mesh_trace_marks_the_node_serving_the_page_not_the_one_that_ran_the_chat():
    """Chat placement can run a chat on another node. The done event's `node` is that node, so the
    trace's "this node" is the page's own node from /api/info (`token_node`), not `ev.node`."""
    PAGE = pages.render("/chat")
    done = PAGE[PAGE.index("else if(ev.type==='done')"):]
    done = done[:done.index("else if(ev.type==='attachments')")]
    call = done[done.index("traceHTML("):]
    assert call.startswith(
        "traceHTML(last,lats,`${info.names?.[ev.node]||'Node '+ev.node} ran attention`,info.token_node,info.names)"), call[:120]


def test_mesh_trace_escapes_what_the_mesh_reports():
    calls = _calls(4)
    calls[0]["expert"], calls[0]["enc"] = 'E"><img src=x onerror=alert(1)>', "<b>INT4</b>"
    html = _trace(calls, 1, {4: "<img src=x> (4)"})
    assert "&lt;img src=x&gt; (4) · 1 call" in html
    assert "<img" not in html and "<b>INT4" not in html and "&quot;&gt;&lt;img" in html


def _voice_funcs():
    import re
    import shutil
    import subprocess
    PAGE = pages.render("/chat")
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    # Extract micSupport and micErrorText functions
    js = "\n".join(re.search(pat, PAGE, re.S).group(0) for pat in (
        r"function micSupport\(\)\{.*?\n", r"function micErrorText\(.*?\n.*?\n"))
    # Add a wrapper to expose the functions in node context
    return js + "\nfunction _voice_test_wrapper() { return { micSupport, micErrorText }; }"



def test_mic_support_and_error_text():
    import json
    import subprocess
    js = _voice_funcs()
    # Test micSupport with secure context and API present
    prog = js + """globalThis.window={isSecureContext:true};Object.defineProperty(globalThis,'navigator',{value:{mediaDevices:{getUserMedia:()=>{}}},configurable:true});
const r=_voice_test_wrapper();process.stdout.write(JSON.stringify({s:r.micSupport()}))"""
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["s"] == "ok"
    # Test micSupport with insecure context
    prog = js + """globalThis.window={isSecureContext:false};Object.defineProperty(globalThis,'navigator',{value:{mediaDevices:{getUserMedia:()=>{}}},configurable:true});
const r=_voice_test_wrapper();process.stdout.write(JSON.stringify({s:r.micSupport()}))"""
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["s"] == "insecure"
    # Test micSupport with no API
    prog = js + """globalThis.window={isSecureContext:true};Object.defineProperty(globalThis,'navigator',{value:{},configurable:true});
const r=_voice_test_wrapper();process.stdout.write(JSON.stringify({s:r.micSupport()}))"""
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["s"] == "noapi"
    # Test micErrorText for each error name
    prog = js + """const r=_voice_test_wrapper();process.stdout.write(JSON.stringify({
  n:r.micErrorText('NotAllowedError'),
  f:r.micErrorText('NotFoundError'),
  r:r.micErrorText('NotReadableError'),
  x:r.micErrorText('UnknownError')
}))"""
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    j = json.loads(out.stdout)
    assert "allow the microphone" in j["n"]
    assert "No microphone found" in j["f"]
    assert "in use by another app" in j["r"]
    assert "The microphone could not start" in j["x"]
    for k in j:
        assert "TypeError" not in j[k] and "Error:" not in j[k], "raw browser message leaked"


def test_vmicstart_no_raw_error_message():
    PAGE = pages.render("/chat")
    vms = PAGE[PAGE.index("async function vMicStart"):]
    vms = vms[:vms.index("}", vms.index("catch(e)"))]
    assert "e.message" not in vms, "vMicStart still concatenates e.message"
    assert "micErrorText(e.name)" in vms, "vMicStart should use micErrorText(e.name)"
# -- streamed replies render incrementally (pages/chat.html mdCut/mdFeed) ----------------------------------------------
STREAMED = [
    "Plain text, one paragraph after another.\n\nA second paragraph.\n\nAnd a third one, with no end",
    "Some code:\n\n```python\ndef f(x):\n\n    return x * 2\n```\n\nAfter the fence, `inline` and **bold**.\n\nDone.",
    "Inline `code` here and `there`.\n\nA span that crosses a blank line: `a\n\nb` and on.\n\nEnd `open",
    "**Bold** start.\n\n**bold across\n\na blank line** then text.\n\nA lone ** stays open\n\nand more ** text.",
    "HTML-like <b>not bold</b> & <script>alert(1)</script>\n\n`<i>` in code, **<u>x</u>**\n\n```\n<pre>\n```\n",
    "Fences: `` empty ``, ***three***.\n\n```js\nopen fence never closed\n\nstill code",
    "``` at the start\n```\n\n\n\nmany blank lines\n\n\n**x**\n\n",
    "Four ```` backticks ```` then\n\nmore ```text\n\n``` and ``` again",
]


def _md_stream(cases, seed=7):
    """Run the page's own md, mdCut and mdFeed in node: feed each reply in random token chunks and return, per reply,
    whether every state matched md(text so far), plus how much of it ended up settled."""
    import re
    import shutil
    import subprocess
    PAGE = pages.render("/chat")
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = "\n".join(re.search(pat, PAGE, re.S).group(0) for pat in (
        r"const esc=.*?;\n", r"function mdText\(.*?(?=const IDEAS=)"))
    prog = js + """
let seed=%d;const rnd=()=>(seed=(seed*1103515245+12345)%%2147483648)/2147483648;
const res=%s.map(full=>{const st={src:''};let html='',t='',bad=[];
  for(let i=0;i<full.length;){const n=1+Math.floor(rnd()*6);t=full.slice(0,i+=n);
    const r=mdFeed(st,t);if(r.reset)html='';html+=r.add;if(html+r.tail!==md(t))bad.push(t.length)}
  return {bad,final:html+mdFeed(st,full).tail===md(full),settled:st.src.length}});
const st={src:''};mdFeed(st,'one\\n\\ntwo\\n\\nthree');const r=mdFeed(st,'other');
process.stdout.write(JSON.stringify({res,reset:r.reset&&r.add+r.tail===md('other')}))""" % (seed, json.dumps(cases))
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_incremental_render_matches_md_at_every_token():
    for seed in (1, 7, 42):
        got = _md_stream(STREAMED, seed)
        for text, r in zip(STREAMED, got["res"]):
            assert r["bad"] == [] and r["final"], (seed, text, r)
        assert got["reset"], "a reply replaced by a revision starts over"
    settled = [r["settled"] for r in got["res"]]
    assert settled[0] == STREAMED[0].rindex("\n\n") + 2, "a finished paragraph settles"
    assert settled[1] == STREAMED[1].rindex("\n\n") + 2, "past a closed fence too"
    assert settled[2] == STREAMED[2].index("End `open"), "a `code` span crossing a blank line settles once closed"
    assert settled[3] == STREAMED[3].index("and more **"), "bold never crosses a blank line, so an open ** holds nothing back"
    assert settled[5] == STREAMED[5].index("```js"), "an open fence settles up to where it opens"


def test_replies_render_markdown_blocks_and_escape_html():
    import re
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    page = pages.render("/chat").rsplit('</main>', 1)[1]              # Settings' own scripts come before
    js = "\n".join(re.search(pat, page, re.S).group(0) for pat in (
        r"const esc=.*?;\n", r"function mdText\(.*?(?=const IDEAS=)"))
    cases = {
        "## Plan\nGo **now** or *later*, not 2*3*4\n\n---": "<h3>Plan</h3><p>Go <b>now</b> or <i>later</i>, not 2*3*4</p><hr>",
        "- a\n  - b\n- c": '<ul><li>a</li><li style="--d:1">b</li><li>c</li></ul>',
        "1. a\n\n2. b": '<ol><li value="1">a</li></ol><ol><li value="2">b</li></ol>',
        "| h |\n|---|\n| `x` |": '<div class="tw2"><table><thead><tr><th>h</th></tr></thead><tbody><tr><td>'
                                "<code>x</code></td></tr></tbody></table></div>",
        "[ok](https://a.b/?q=1&r=2) [no](javascript:alert(1)) <img src=x>":
            '<p><a href="https://a.b/?q=1&amp;r=2" target="_blank" rel="noopener">ok</a> [no](javascript:alert(1)) '
            "&lt;img src=x&gt;</p>",
        # code put back inside an address would end the href and add attributes of the reply's choosing
        '[docs](https://a.co/`" onanimationstart="alert(1)" x="`)':
            '<p>[docs](https://a.co/<code>" onanimationstart="alert(1)" x="</code>)</p>',
        "> q\n\n```\n<b>\n```": "<blockquote>q</blockquote><pre>&lt;b&gt;</pre>",
    }
    out = subprocess.run(["node", "-e", js + f"process.stdout.write(JSON.stringify({json.dumps(list(cases))}.map(md)))"],
                         capture_output=True, text=True, timeout=30)
    assert json.loads(out.stdout) == list(cases.values()), out.stderr


def test_streaming_keeps_the_settled_prefix_node():
    """The real page in headless Chrome: 2,000 streamed tokens append to one settled element instead of
    rebuilding the reply per token, and done renders it once with md(), as a reopened chat shows it."""
    import shutil
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    chrome = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sync_playwright = None
    if not (chrome and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    words = []
    for i in range(200):
        words += [f"w{i}a ", "**b** ", "`c` ", "d\n\n"] if i % 20 else ["\n```\n", f"code {i}\n", "```\n\n", "x "]
        words += ["e ", "f ", "g ", "h ", "i ", "j "]
    assert len(words) == 2000
    full, release, page = "".join(words), threading.Event(), pages.render("/chat")

    class Node(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", status=200):
            b = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/chat"):
                return self._send(page, "text/html; charset=utf-8")
            if self.path.startswith("/api/info"):
                return self._send(json.dumps({"model": "Stub MoE", "nodes": 1, "board": 1}))
            if self.path.startswith(("/api/chats", "/api/plugins")):
                return self._send(json.dumps({"chats": [], "groups": [], "band": {}, "plugins": []}))
            self._send(json.dumps({"error": "not here"}), status=404)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.startswith("/api/chats"):
                return self._send(json.dumps({"chat": {"id": "c1"}, "chats": [], "groups": []}))
            if not self.path.startswith("/api/chat") or self.path.startswith("/api/chat/"):
                return self._send(json.dumps({"status": "skipped"}))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(0, len(words), 50):
                self.wfile.write("".join(f"data: {json.dumps({'type': 'token', 'text': w, 'ms': 5})}\n\n"
                                         for w in words[i:i + 50]).encode())
                self.wfile.flush()
            release.wait(20)
            self.wfile.write(b'data: {"type":"done","new_tokens":2000,"tok_s":1,"ttft_ms":1,"stop":"eos"}\n\n')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Node)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=chrome, headless=True, args=["--no-proxy-server"])
            pg = b.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
            pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
            pg.evaluate("""() => {window.settled = []; window.appends = 0;
                new MutationObserver(rs => rs.forEach(r => {r.addedNodes.forEach(n => n.classList?.contains('sdone') && settled.push(n));
                    if (r.target.classList?.contains('sdone')) appends++})).observe(document.body, {childList: true, subtree: true})}""")
            pg.fill("#in", "stream please")
            pg.press("#in", "Enter")
            pg.wait_for_function("document.querySelector('.msg.asst .txt')?.textContent.includes('w199a b c de f g h i j')",
                                 timeout=20000)
            got = pg.evaluate("""() => {const t = document.querySelector('.msg.asst .txt'), s = t.querySelector('.sdone');
                return {one: settled.length === 1 && settled[0] === s && s.isConnected, appends, n: s.textContent.length,
                        text: t.textContent.replace(/ $/, '')}}""")
            assert got["one"], "the settled element is the same node all through the reply"
            assert got["appends"] > 100, got["appends"]
            assert got["n"] > 0.85 * len(full.replace("**", "").replace("`", "")), "most of the reply is settled"
            release.set()
            pg.wait_for_function("!document.querySelector('.msg.asst .txt .sdone') && !document.querySelector('.cursor,.think')")
            assert pg.evaluate("md(%s) === document.querySelector('.msg.asst .txt').innerHTML" % json.dumps(full))
            assert errs == [], errs
            b.close()
    finally:
        release.set()
        srv.shutdown()


def test_a_model_bigger_than_memory_streams_its_experts_from_disk(home, monkeypatch):
    assert models_api.fit(4, 16) == "ram"
    assert models_api.fit(64, 32, dense_gb=3) == "disk"            # Qwen3-30B on a 32 GB laptop
    assert models_api.fit(64, 32) == "disk"                         # a catalog model: dense part estimated
    assert models_api.fit(300, 16) == "assist"                      # even its dense part is too big: needs more nodes
    assert models_api.fit(20, 4) == "assist"                        # too little memory to stream
    assert models_api.mesh_short_gb(300, 16, []) == 286 and models_api.mesh_short_gb(64, 32, []) == 0
    a, b = _model(home, "granite-1b", "Granite"), _model(home, "big-moe", "Big MoE")
    (b / "manifest.json").write_text(json.dumps({"plan": {"experts_total_gb": 60, "token_node_dense_gb_fp32": 3}}))
    (home / "config.json").write_text(json.dumps({"model_dir": str(a), "data_dir": "x"}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api, "ram_gb", lambda: 32.0)
    monkeypatch.setattr(models_api._restart, "is_set", lambda: False)
    monkeypatch.setattr(models_api._restart, "set", lambda: None)
    j = models_api.listing(_node(a))
    assert {m["id"]: m["fit"] for m in j["models"]} == {"granite-1b": "ram", "big-moe": "disk"}
    st, res = models_api.switch(_node(a), "big-moe")
    assert st == 200 and res["fit"] == "disk" and "replies are slower" in res["message"]
    monkeypatch.setattr(models_api, "ram_gb", lambda: 6.0)
    st, res = models_api.switch(_node(a), "big-moe")
    assert st == 409 and res["fit"] == "assist" and res["short_gb"] > 0 and "Link a device" in res["error"]


def test_adding_a_catalog_model_runs_models_add_in_the_background(home, monkeypatch):
    import subprocess
    import time
    monkeypatch.setattr(models_api, "ram_gb", lambda: 32.0)
    monkeypatch.setattr(models_api, "disk_free_gb", lambda path=None: 500.0)
    runs = []

    class P:
        def __init__(self, cmd, stdout, **kw):
            runs.append(cmd)
            stdout.write(b"Downloading marco-nano from the Brahma model library\r  1/49 packages, 0.10 of 15.60 GB\n")

        def wait(self):
            return 0
    monkeypatch.setattr(subprocess, "Popen", P)
    monkeypatch.setattr(models_api, "_add", {})
    j = models_api.listing(_node(home))
    g = next(a for a in j["available"] if a["key"] == "marco-nano")
    assert g["fit"] == "ram" and g["disk_gb"] == 12.0 and g["disk_ok"] and j["adding"] is None and not g["default"] and g["hosted"]
    d = next(a for a in j["available"] if a["default"])
    assert j["default"] == d["key"] == "minicpm5-15b" and d["hosted"] and d["fit"] == "ram" and j["profile"] == {"ram_gb": 32.0, "disk_free_gb": 500.0}
    with monkeypatch.context() as small:                               # no memory for the default model
        small.setattr(models_api, "ram_gb", lambda: 12.0)
        assert models_api.listing(_node(home))["default"] == "marco-nano"
    monkeypatch.setattr(models_api, "disk_free_gb", lambda path=None: 11.96)        # shown as 12.0, needs 12.0: not enough
    j2 = models_api.listing(_node(home))
    assert j2["profile"]["disk_free_gb"] == 12.0 and not next(a for a in j2["available"] if a["key"] == "marco-nano")["disk_ok"]
    assert models_api.add("marco-nano")[0] == 409
    monkeypatch.setattr(models_api, "disk_free_gb", lambda path=None: 500.0)
    big = next(a for a in j["available"] if a["key"] == "qwen3-coder-480b")
    assert big["fit"] == "assist" and big["short_gb"] > 500 and not big["default"] and not big["hosted"]
    assert models_api.add("../x")[0] == 400 and models_api.add(["voice"])[0] == 400
    st, res = models_api.add("qwen3-coder-480b")
    assert st == 409 and "coming soon" in res["error"]
    with monkeypatch.context() as small:
        small.setattr(models_api, "ram_gb", lambda: 4.0)
        st, res = models_api.add("marco-nano")
    assert st == 409 and res["fit"] == "assist"                        # too big for this device alone
    st, res = models_api.add("marco-nano")
    assert st == 200 and runs[0][-3:] == ["models", "add", "marco-nano"]
    for _ in range(50):
        if models_api.adding()["state"] == "done":
            break
        time.sleep(0.02)
    assert models_api.adding() == {"key": "marco-nano", "state": "done", "line": "1/49 packages, 0.10 of 15.60 GB"}
    with monkeypatch.context() as small:                               # attachment models run on any device
        small.setattr(models_api, "ram_gb", lambda: 4.0)
        for kind in ("vision", "audio"):
            assert models_api.add(kind)[0] == 200 and runs[-1][-3:] == ["models", "add", kind]
            for _ in range(50):
                if models_api.adding()["state"] == "done":
                    break
                time.sleep(0.02)
    monkeypatch.setattr(models_api, "disk_free_gb", lambda path=None: 2.0)
    st, res = models_api.add("marco-nano")
    assert st == 409 and "free disk" in res["error"]


def test_linked_devices_count_toward_a_model_that_needs_assist(home, monkeypatch):
    monkeypatch.setattr(models_api, "ram_gb", lambda: 16.0)
    monkeypatch.setattr(models_api, "disk_free_gb", lambda path=None: 900.0)
    # a 2-device mesh: this 16 GB laptop (node 1) and a 512 GB workstation (node 2) that reports its profile
    node = types.SimpleNamespace(spec=types.SimpleNamespace(source_dir=str(home), name="Active"), node_id=1,
                                 members={1: {"hw": {"ram_gb": 16.0, "disk_gb": 900.0}},
                                          2: {"hw": {"ram_gb": 512.0, "disk_gb": 2000.0}}, 3: {}})
    others = models_api.linked(node)
    assert others == [{"node_id": 2, "ram_gb": 512.0, "disk_gb": 2000.0}]
    assert models_api.fit(300, 16) == "assist" and models_api.mesh_fit(300, 16, others) == "mesh"
    assert models_api.mesh_fit(64, 16, others) == "disk"               # this device alone still wins
    assert models_api.mesh_fit(600, 16, others) == "assist"            # 528 GB together is too little
    assert models_api.mesh_short_gb(600, 16, others) == 151 and models_api.mesh_short_gb(300, 16, others) == 0
    j = models_api.listing(node)
    assert j["mesh_ram_gb"] == 528.0 and len(j["linked"]) == 1
    fits = {a["key"]: a["fit"] for a in j["available"]}
    assert fits["marco-nano"] == "ram" and fits["qwen3-235b"] == "mesh" and fits["qwen3-coder-480b"] == "assist"
    # a phone app asks with its own profile: this node counts as one of its linked devices
    st, r = models_api.link_fit(node, {"model": "qwen3-235b", "ram_gb": 8, "free_disk_gb": 100})
    assert st == 200 and r["fit"] == "mesh" and r["linked"] == 2 and r["disk_gb"] == 149.5 and not r["disk_ok"]
    st, r = models_api.link_fit(node, {"model": "granite", "ram_gb": 8, "free_disk_gb": 100})
    assert st == 200 and r["fit"] == "ram" and r["short_gb"] == 0
    assert models_api.link_fit(node, {"model": "nope"})[0] == 404
    assert models_api.link_fit(node, {"model": "qwen3", "ram_gb": "lots"})[0] == 400
    assert models_api.link_fit(node, {"model": "qwen3", "ram_gb": -1})[0] == 400
    assert models_api.link_fit(node, [])[0] == 400


def test_where_a_model_runs_at_the_edges():
    here = [{"node_id": 2, "ram_gb": 48.0, "disk_gb": 900.0}]
    fit = models_api.mesh_fit
    assert fit(40.8, 48, []) == "ram" and fit(40.9, 48, []) == "disk"            # 85% of the memory, and just over
    assert fit(37, 48, []) == "ram" and fit(37, 32, [], 13) == "disk" and fit(37, 16, [], 13) == "assist"      # Qwen4 35B
    assert fit(37, 16, here, 13) == "mesh"                                      # with a linked 48 GB computer
    assert fit(37, 16, [], 13) == "assist"                                      # the same once that one is off
    assert fit(37, 16, [{**here[0], "ram_gb": 0.0}], 13) == "assist"            # one that doesn't know its memory adds none
    assert fit(None, 16, here) == "ram"                                         # a size nobody knows is not refused
    assert fit(400, 48, here * 9, 60) == "assist"                               # enough together, no one holds the dense part


def test_a_catalog_model_keeps_its_figures_in_a_folder_of_any_name(home):
    # Qwen4 version 2 read as 26 GB, from its manifest, beside version 1's measured 37 GB
    plan = {"experts_total_gb": 16.88, "token_node_dense_gb_fp32": 8.16}
    def figures(folder, man):
        d = _model(home, folder, "M")
        (d / "manifest.json").write_text(json.dumps(man))
        m = next(x for x in models_api.installed() if x["id"] == folder)
        return m["ram_gb"], m["dense_gb"]
    qwen = "Qwen/Qwen4-35B-A3B"
    assert figures("qwen4-35b-a3b", {"source": qwen, "plan": plan}) == (37, 13)
    assert figures("qwen4-35b-a3b-v2", {"source": qwen, "plan": plan}) == (37, 13)
    assert figures("qwen4-fp16", {"source": qwen, "plan": {**plan, "experts_total_gb": 60}}) == (69.2, 13)
    assert figures("mine", {"source": "x/y", "plan": plan}) == (26, 8.16)
    assert figures("no-plan", {"source": "x/y"}) == (None, None) and figures("odd", [1]) == (None, None)


def test_a_model_too_big_says_what_is_still_missing(home, monkeypatch):
    a, b = _model(home, "small", "Small"), _model(home, "huge", "Huge")
    (b / "manifest.json").write_text(json.dumps({"plan": {"experts_total_gb": 569, "token_node_dense_gb_fp32": 30}}))
    (home / "config.json").write_text(json.dumps({"model_dir": str(a)}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api, "ram_gb", lambda: 16.0)
    node = types.SimpleNamespace(spec=types.SimpleNamespace(source_dir=str(a)), node_id=1, members={
        1: {}, 2: {"hw": {"ram_gb": 512.0, "disk_gb": 9.0}}})
    status, j = models_api.switch(node, "huge")
    assert status == 409 and j["short_gb"] == 151 and "add about 151 GB more" in j["error"]    # counts the linked 512 GB


def test_a_member_record_keeps_only_a_clean_device_profile():
    from brahma import membership
    base = {"capacity": 1.0, "board": 1}
    assert membership.clean_member(base | {"hw": {"ram_gb": 16, "disk_gb": 900.5, "x": 1}})["hw"] == \
        {"ram_gb": 16.0, "disk_gb": 900.5}
    for bad in ({"ram_gb": -1, "disk_gb": 1}, {"ram_gb": 8}, {"ram_gb": True, "disk_gb": 1}, "16 GB",
                {"ram_gb": float("nan"), "disk_gb": 1}):
        assert "hw" not in membership.clean_member(base | {"hw": bad})
