# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/seed_release.py: the release key stays in Python, the manifests are built and checked by
`brahma-expertd seed-manifest` (native/dataplane/src/seeding; its own tests cover the format, the
fetcher, serving and receipts)."""
import http.server
import json
import os
import random
import subprocess
import sys
import threading

import pytest
from osmodes import has_mode

from brahma.controlclient import find_binary

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 64 * 1024                     # manifest.rs MIN_CHUNK

pytestmark = pytest.mark.skipif(find_binary() is None, reason="brahma-expertd is not built")


def _model(d, seed=7):
    """A small converted-model layout with files of a few chunks each (and one empty file)."""
    rng = random.Random(seed)
    files = {"arch.json": 300, "dense.safetensors": 5 * CHUNK + 1234, "tokenizer/tokenizer.json": 9000,
             "tokenizer/empty.txt": 0, "experts/L0.E0.safetensors": 3 * CHUNK, "experts/L0.E1.safetensors": 2 * CHUNK + 7,
             "experts/L0.E0.fp32.kernel": 500,                       # node-local: never packaged
             "dense.pt": 400, "experts/L0.E0.pt": 300}               # stale torch.save files: never packaged
    for p, n in files.items():
        fp = os.path.join(d, *p.split("/"))
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "wb") as f:
            f.write(rng.randbytes(n))
    return d


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """A download host: files under `root` with HTTP range requests. `fault(handler)` runs first on each
    request and may answer it itself (returning True), to stand in for a host that fails."""
    root = "."
    hits: list = []
    fault = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        fp = os.path.join(self.root, self.path.lstrip("/"))
        if not os.path.isfile(fp):
            self.send_error(404)
            return
        if type(self).fault and type(self).fault(self):
            return
        data = open(fp, "rb").read()
        rng = self.headers.get("Range", "")
        type(self).hits.append(self.path)
        if rng.startswith("bytes="):
            a, b = rng[6:].split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            if a >= len(data) and len(data) == 0:
                self.send_response(416)
                self.end_headers()
                return
            body = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _origin_server(root):
    handler = type("H", (RangeHandler,), {"root": root, "hits": [], "fault": None})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, handler


def test_seed_release_script_keygen_build_verify(tmp_path):
    script = os.path.join(ROOT, "scripts", "seed_release.py")
    env = {**os.environ, "PYTHONPATH": ROOT}
    inside = subprocess.run([sys.executable, script, "keygen", os.path.join(ROOT, "tmp-key")], capture_output=True,
                            text=True, env=env)
    assert inside.returncode == 2 and "inside the repository" in inside.stderr
    assert not os.path.exists(os.path.join(ROOT, "tmp-key"))
    kd = tmp_path / "keys"
    out = subprocess.run([sys.executable, script, "keygen", str(kd)], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    jwk = json.loads(out.stdout)
    assert jwk["kty"] == "OKP" and "d" not in jwk                         # public part only
    keyfile = kd / "seed-release.key"
    assert has_mode(keyfile, 0o600)
    again = subprocess.run([sys.executable, script, "keygen", str(kd)], capture_output=True, text=True, env=env)
    assert again.returncode == 2 and "not overwriting" in again.stderr
    md = _model(str(tmp_path / "m"))
    od = tmp_path / "manifests"
    nokey = {k: v for k, v in env.items() if k != "BRAHMA_RELEASE_KEY"}
    r = subprocess.run([sys.executable, script, "build", md, str(od)], capture_output=True, text=True, env=nokey)
    assert r.returncode == 2 and "BRAHMA_RELEASE_KEY" in r.stderr
    r = subprocess.run([sys.executable, script, "build", md, str(od), "--name", "testmodel",
                        "--chunk-size", str(CHUNK), "--origin", "https://cdn.example/testmodel/1"],
                       capture_output=True, text=True, env={**env, "BRAHMA_RELEASE_KEY": str(keyfile)})
    assert r.returncode == 0, r.stderr
    idx = json.loads((od / "index.json").read_text())
    assert idx == json.loads(r.stdout)
    assert set(idx["packages"]) == {"testmodel/base", "testmodel/experts/L0.E0", "testmodel/experts/L0.E1"}
    assert idx["packages"]["testmodel/experts/L0.E0"]["chunks"] == 3
    files = [str(od / "base.jws"), str(od / "experts" / "L0.E0.jws")]
    header = json.loads(_b64d(open(files[0]).read().split(".")[0]))
    assert header["kid"] == jwk["kid"] and header["alg"] == "EdDSA"
    v = subprocess.run([sys.executable, script, "verify", *files], capture_output=True, text=True, env=env)
    assert v.returncode == 2 and "unknown release key" in v.stderr       # not the shipped one
    v = subprocess.run([sys.executable, script, "verify", *files, "--key", json.dumps(jwk), "--model-dir", md],
                       capture_output=True, text=True, env=env)
    assert v.returncode == 0, v.stderr
    rows = [json.loads(x) for x in v.stdout.splitlines()]
    assert [x["bad_chunks"] for x in rows] == [0, 0]
    assert [x["manifest"] for x in rows] == [idx["packages"]["testmodel/base"]["manifest"],
                                             idx["packages"]["testmodel/experts/L0.E0"]["manifest"]]
    with open(os.path.join(md, "dense.safetensors"), "r+b") as fh:
        fh.write(b"\x00\x01")
    v = subprocess.run([sys.executable, script, "verify", files[0], "--key", json.dumps(jwk), "--model-dir", md],
                       capture_output=True, text=True, env=env)
    assert v.returncode == 1 and json.loads(v.stdout)["bad_chunks"] == 1
    r = subprocess.run([sys.executable, script, "build", md, str(tmp_path / "u"), "--unsigned"],
                       capture_output=True, text=True, env=nokey)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "u" / "base.json").read_text())
    assert payload["model"]["name"] == "m" and payload["package"] == "m/base"
    with open(os.path.join(ROOT, ".gitignore")) as fh:
        assert "seed-release.key" in fh.read()


def _b64d(s: str) -> bytes:
    import base64
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
