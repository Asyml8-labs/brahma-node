# SPDX-License-Identifier: AGPL-3.0-only
"""Start a node from a packaged Mybrahma app, wait for its chat page and get one right answer: the release gate.

    python desktop/scripts/smoke_node.py RUNTIME --artifact INSTALLER --out smoke.json [--model DIR]

RUNTIME is the runtime folder inside the packaged app, not the one in the checkout:
  * macOS:   Mybrahma.app/Contents/Resources/runtime
  * Linux:   squashfs-root/usr/lib/Mybrahma/runtime  (./Mybrahma.AppImage --appimage-extract)
  * Windows: <install dir>\\runtime                  (Mybrahma_..._x64-setup.exe /S)

It configures a node in a throwaway BRAHMA_HOME (this machine only, free ports) with --model, or the
starter model the runtime carries, then runs the command the app runs (python -m brahma.cli run
--mybrahma-node; on macOS through a mybrahma-python link to the app's own executable, as the app does), waits until its chat page loads and it reports its model, then asks it one question
with one answer. --rounds N then sends CROWD chats at once N times: on a Mac's GPU the chats share the
experts, which one chat never tests. It then uses each connector that
is always on and needs a tool the app carries, speaks, listens, and adds the live camera's models (0.2 GB) and looks at
a picture with them. A node that exits first, such as one missing brahma-expertd, or one that replies with
nothing or nonsense, fails the gate with the end of its log.

smoke.json records the result and the SHA-256 of INSTALLER (the file the runtime came from).
release_assets.py publishes no target whose smoke.json is missing, failed, or names another file.
Standard library only, so any Python 3.9+ runs it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WINDOWS = os.name == "nt"
CROWD = 8


def python_in(runtime: Path) -> Path:
    for rel in ("python/python.exe", "python/bin/python3"):
        if (runtime / rel).is_file():
            return runtime / rel
    raise SystemExit(f"{runtime} holds no python/bin/python3 or python/python.exe: not a Mybrahma runtime")


def app_python(runtime: Path, home: Path) -> Path:
    """The Python the app starts the node with. On macOS that is the app's executable under the name
    mybrahma-python, linked from outside the bundle (src-tauri/src/pyhost.rs), so sys.executable is not in
    the runtime; the bundled python3 would pass where the app fails."""
    if sys.platform != "darwin":
        return python_in(runtime)
    exe = runtime.parent.parent / "MacOS" / "mybrahma"
    if not exe.is_file():
        raise SystemExit(f"no {exe}: pass the runtime inside Mybrahma.app/Contents/Resources")
    link = home / "app" / "bin" / "mybrahma-python"
    link.parent.mkdir(parents=True)
    link.symlink_to(exe)
    return link


def starter_model(runtime: Path) -> Path | None:
    models = sorted(p for p in (runtime / "models").glob("*") if (p / "arch.json").is_file())
    return models[0] if models else None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def serving(dash: int, home: Path) -> bool:
    """The chat page loads (200, HTML) and the node reports its model (/api/info). The dashboard answers
    only the holder of this launch's key, which the node writes to BRAHMA_HOME/run/dashboard-<port>.json
    (brahma/auth/local.py) and the CLI sends as X-Brahma-Local."""
    try:
        secret = json.loads((home / "run" / f"dashboard-{dash}.json").read_text())["secret"]
        hdrs = {"X-Brahma-Local": secret}
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{dash}/chat", headers=hdrs),
                                    timeout=5) as r:
            if r.status != 200 or b"<html" not in r.read(4096).lower():
                return False
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{dash}/api/info", headers=hdrs),
                                    timeout=10) as r:
            return r.status == 200 and bool(json.loads(r.read()).get("model"))
    except (OSError, ValueError, KeyError):    # no key yet, HTTPError, refused, timeouts, a non-JSON answer
        return False


def ask(dash: int, home: Path, timeout: float) -> tuple[str, float]:
    """The chat page's reply to a question every supported model gets right, and the seconds to its first
    word. A node that computes its experts wrongly still serves its pages, but replies with nothing or
    nonsense."""
    secret = json.loads((home / "run" / f"dashboard-{dash}.json").read_text())["secret"]
    body = json.dumps({"messages": [{"role": "user", "content": "What is the capital of France?"}],
                       "max_new": 32, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{dash}/api/chat", data=body, headers={
        "X-Brahma-Local": secret, "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{dash}"})
    reply, first, t0 = "", 0.0, time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if line.startswith(b"data: "):
                ev = json.loads(line[6:])
                if ev.get("type") == "error":
                    raise ValueError(ev["error"])
                if ev.get("type") == "token":
                    first = first or round(time.monotonic() - t0, 1)
                    reply += ev["text"]
    return reply, first


def api(dash: int, home: Path, path: str, body: Optional[dict] = None) -> dict:
    """One request as the chat page sends it: the node's answer, or {"why": its words} for a refusal."""
    secret = json.loads((home / "run" / f"dashboard-{dash}.json").read_text())["secret"]
    req = urllib.request.Request(f"http://127.0.0.1:{dash}/api/{path}", data=body and json.dumps(body).encode(),
                                 headers={"X-Brahma-Local": secret, "X-Brahma": "1", "Content-Type": "application/json",
                                          "Origin": f"http://127.0.0.1:{dash}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        why = json.loads(e.read() or b"{}")
        return {"why": str(why.get("message") or why.get("error"))}


NO_VOICE = "Voice isn't set up"         # native/senses/src/models.rs: the speech models are a separate download


def part(dash: int, home: Path, ref: str) -> dict:
    """A capability's part, as Settings lists it."""
    return next(p for c in api(dash, home, "capabilities")["capabilities"] for p in c.get("parts") or [] if p["ref"] == ref)


def say(dash: int, home: Path) -> str:
    """The microphone button and Settings > Test voice: the senses host starts from the packaged runtime,
    listens (or says its models are not downloaded yet) and speaks. Returns the voice's engine, or the node's
    words where there is no voice yet (a Mac always has one). Raises on any other refusal, or no sound."""
    got = api(dash, home, "senses/listen", {"on": True, "mode": "direct", "source": "browser", "page": "smoke"})
    if "why" in got and NO_VOICE not in got["why"]:
        raise ValueError(f"the microphone: {got['why']}")
    got = api(dash, home, "senses/say", {"text": "Hello, I am Brahma."})
    if "why" in got:
        if sys.platform != "darwin" and NO_VOICE in got["why"]:
            return got["why"]
        raise ValueError(got["why"])
    if len(base64.b64decode(got["wav_b64"])) < 10_000:
        raise ValueError(f"{got.get('engine')} answered with no sound")
    return got["engine"]


# A grey 64x64 JPEG: enough to load and run every camera model.
GREY = ("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAKBueIx4ZKCMgoy0qqC+8P//8Nzc8P/////////////////////////////////////////////////////"
        "/////2wBDAaq0tPDS8P//////////////////////////////////////////////////////////////////////////////wAARCABAAEADASIA"
        "AhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/xAAUAQEAAAAAAAAAAAAAAAAAAAAA/8QAFBEBAAAAAAAA"
        "AAAAAAAAAAAAAP/aAAwDAQACEQMRAD8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/9k=")


def look(dash: int, home: Path, timeout: float) -> str:
    """Settings > Camera > Add live camera, then one look at a picture. Raises unless every model ran."""
    vision = part(dash, home, "perception.vision")
    if vision.get("unsupported"):
        raise ValueError(vision["unsupported"])
    if vision.get("add"):
        got = api(dash, home, "models/add", {"key": vision["add"]["key"]})
        if "why" in got:
            raise ValueError(got["why"])
        end = time.monotonic() + timeout
        while (now := api(dash, home, "models")["adding"])["state"] == "running" and time.monotonic() < end:
            time.sleep(2)
        if now["state"] != "done":
            raise ValueError(f"its download: {now}")
    end = time.monotonic() + 60
    while True:
        # an open page's heartbeat starts the senses host; without "want" this computer's own camera stays off
        beat = api(dash, home, "senses/heartbeat", {"page": "smoke"})
        if "why" not in beat or time.monotonic() > end:
            break
        time.sleep(1)
    got = api(dash, home, "senses/eyes/look", {"image_jpeg_b64": GREY, "parts": ["objects", "people", "hands", "text"]})
    if "why" in got or got["report"].get("model_errors"):
        raise ValueError(got.get("why") or str(got["report"]["model_errors"]))
    return got["summary"]


# the connectors that are always on and run on the app's own tools: (id, tool, arguments, what the answer holds)
CONNECTORS = (("time", "get_current_time", {"timezone": "America/New_York"}, "New_York"),
              ("fetch", "fetch", {"url": "http://example.com/"}, "Example Domain"),
              ("memory", "create_entities", {"entities": [
                  {"name": "Smoke test", "entityType": "check", "observations": ["Memory saves"]}]}, "Smoke test"),
              ("memory", "read_graph", {}, "Memory saves"),
              ("playwright", "browser_navigate", {"url": "http://example.com/"}, "Title: Example Domain"))


def connect(dash: int, home: Path) -> dict:
    """Each of CONNECTORS answers: the seconds each took. A clean computer has nothing they could use instead."""
    took = {}
    for ref, tool, args, want in CONNECTORS:
        t0 = time.monotonic()
        r = api(dash, home, "connectors/call", {"id": ref, "tool": tool, "args": args, "confirmed": True})
        if want not in json.dumps(r):
            raise ValueError(f"{ref}: {json.dumps(r)[:600]}")
        took[ref] = round(took.get(ref, 0) + time.monotonic() - t0, 1)
    return took


def own_browser(runtime: Path) -> None:
    """The app's own browser opens a page: the Browser connector takes an installed Chrome or Edge first, so on a
    computer with one it says nothing about this one. Windows has none, because Edge comes with it."""
    exe = python_in(runtime).parent / "tools" / "browser" / "chrome-headless-shell"
    if WINDOWS:
        return
    sandbox = ["--no-sandbox"] if sys.platform == "linux" else []       # bundled.rs says when it can't have one
    r = subprocess.run([str(exe), *sandbox, "--dump-dom", "data:text/html,<p>A golden egg</p>"], capture_output=True, text=True,
                       timeout=60)
    if "<p>A golden egg</p>" not in r.stdout:
        raise ValueError(f"the app's own browser: exit {r.returncode}, {r.stderr[-400:]}")


def crowd(dash: int, home: Path, timeout: float, rounds: int) -> None:
    """CROWD chats at once, `rounds` times over: raises unless every one gets the right answer."""
    with ThreadPoolExecutor(CROWD) as pool:
        for n in range(1, rounds + 1):
            for reply, _ in pool.map(lambda _: ask(dash, home, timeout), range(CROWD)):
                if "Paris" not in reply:
                    raise ValueError(f"round {n} of {CROWD} chats at once: wrong reply {reply!r}")


def free_ports(n: int) -> list[int]:
    """n different free ports: every socket stays bound until all are drawn."""
    socks = [socket.socket() for _ in range(n)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def stop(proc: subprocess.Popen) -> None:
    """The node and its children (brahma-expertd)."""
    if proc.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass


def tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def smoke(runtime: Path, model: Path | None, timeout: float, home: Path, rounds: int = 0) -> dict:
    py = app_python(runtime, home)
    model = model or starter_model(runtime)
    if model is None:
        return {"ok": False, "reason": "no --model and the runtime carries no starter model"}
    port, dash = free_ports(2)
    env = {**os.environ, "BRAHMA_HOME": str(home), "PYTHONUNBUFFERED": "1"}
    env.pop("BRAHMA_EXPERTD", None)            # the packaged binary must be found on its own
    init = subprocess.run([str(py), "-I", "-B", "-m", "brahma.cli", "init", "--model", str(model), "--local-only",
                           "--port", str(port), "--dashboard-port", str(dash)],
                          env=env, capture_output=True, text=True, timeout=300)
    if init.returncode:
        return {"ok": False, "reason": "brahma init failed", "log": (init.stdout + init.stderr)[-4000:]}
    log = home / "smoke-node.log"
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
    t0 = time.monotonic()
    with open(log, "wb") as out:
        proc = subprocess.Popen([str(py), "-I", "-B", "-u", "-m", "brahma.cli", "run", "--mybrahma-node"],
                                env=env, stdout=out, stderr=subprocess.STDOUT, **kw)
        try:
            while time.monotonic() - t0 < timeout:
                if proc.poll() is not None:
                    return {"ok": False, "reason": f"the node exited ({proc.returncode}) before it served "
                            "its chat page", "log": tail(log)}
                if serving(dash, home):
                    time.sleep(5)              # still up a moment later: not answering on its way down
                    if proc.poll() is None:
                        up = time.monotonic() - t0
                        try:
                            while True:            # the pages come up before the model is open
                                try:
                                    reply, first = ask(dash, home, timeout)
                                    break
                                except ValueError as e:
                                    if "no model loaded yet" not in str(e) or time.monotonic() - t0 > timeout:
                                        raise
                                    time.sleep(1)
                        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                            return {"ok": False, "reason": f"the chat failed: {type(e).__name__}: {e}", "log": tail(log)}
                        r = {"ok": "Paris" in reply, "seconds": round(up, 1), "reply": reply,
                             "first_word_seconds": first, "chat_seconds": round(time.monotonic() - t0 - up, 1),
                             "log": tail(log, 15)}
                        if not r["ok"]:
                            return {**r, "reason": f"wrong reply: {reply!r}", "log": tail(log)}
                        try:
                            crowd(dash, home, timeout, rounds)
                        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                            return {**r, "ok": False, "log": tail(log),
                                    "reason": f"{CROWD} chats at once failed: {type(e).__name__}: {e}"}
                        if "why" in (net := api(dash, home, "netmap")):
                            return {**r, "ok": False, "log": tail(log), "reason": f"Live view has no map: {net['why']}"}
                        try:
                            r["connectors"] = connect(dash, home)
                            own_browser(runtime)
                        except (OSError, ValueError, KeyError, http.client.HTTPException, subprocess.SubprocessError) as e:
                            return {**r, "ok": False, "log": tail(log),
                                    "reason": f"a connector failed: {type(e).__name__}: {e}"}
                        try:
                            r["voice"] = say(dash, home)
                        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                            return {**r, "ok": False, "log": tail(home / "run" / "senses.log"),
                                    "reason": f"Test voice failed: {type(e).__name__}: {e}"}
                        try:
                            r["camera"] = look(dash, home, timeout)
                        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                            return {**r, "ok": False, "log": tail(home / "run" / "senses.log"),
                                    "reason": f"the live camera failed: {type(e).__name__}: {e}"}
                        gpu = [ln.split("gpu: ", 1)[1] for ln in tail(log, 10**6).splitlines() if "gpu: " in ln]
                        return {**r, "crowd": CROWD, "rounds": rounds, "gpu": gpu[0] if gpu else None}
                time.sleep(2)
            return {"ok": False, "reason": f"no chat page after {timeout:.0f} s", "log": tail(log)}
        finally:
            stop(proc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runtime", type=Path, help="the runtime folder inside the packaged app")
    ap.add_argument("--artifact", type=Path, required=True, help="the installer this runtime came from")
    ap.add_argument("--out", type=Path, required=True, help="where to write smoke.json")
    ap.add_argument("--model", type=Path, default=None, help="a converted model (default: the starter model)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--rounds", type=int, default=0, help=f"then {CROWD} chats at once, this many times")
    a = ap.parse_args(argv)
    info = json.loads((a.runtime / "runtime.json").read_text()) if (a.runtime / "runtime.json").is_file() else {}
    home = Path(tempfile.mkdtemp(prefix="brahma-smoke-"))
    try:
        r = smoke(a.runtime.resolve(), a.model.resolve() if a.model else None, a.timeout, home, a.rounds)
    finally:
        # Windows keeps a killed node's model files open for a moment, and the folder is temporary anyway
        shutil.rmtree(home, ignore_errors=True)
    r.update({"artifact": a.artifact.name, "sha256": sha256(a.artifact), "target": info.get("target"),
              "brahma": info.get("brahma"), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    a.out.write_text(json.dumps(r, indent=2) + "\n")
    print(("NODE SMOKE PASSED" if r["ok"] else f"NODE SMOKE FAILED: {r['reason']}") + f" ({a.artifact.name})")
    if not r["ok"]:
        print(r.get("log", ""), file=sys.stderr)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
