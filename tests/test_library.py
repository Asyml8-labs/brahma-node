# SPDX-License-Identifier: AGPL-3.0-only
"""The Brahma model library (brahma/library.py): `brahma models add` downloads converted models as signed
seeding packages and checks every manifest and chunk before it writes, so the download host is not trusted.

A throwaway release key signs a small model laid out the way scripts/seed_release.py publishes it; a local
http server stands in for dl.mybrahma.com."""
import asyncio
import hashlib
import json
import os
import shutil
import sys
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from brahma import library
from brahma import multimodel as mm
from brahma import weights
from brahma.auth import jose
from test_seed_release import CHUNK, ROOT, _model, _origin_server

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import seed_release  # noqa: E402


@pytest.fixture
def published(tmp_path):
    """A library with one model, "testmodel", and the key that signed it."""
    src = _model(str(tmp_path / "src"))
    for stale in ("dense.pt", "experts/L0.E0.pt", "experts/L0.E0.fp32.kernel"):      # never published
        os.remove(os.path.join(src, stale))
    site = tmp_path / "site"
    shutil.copytree(src, site / "testmodel")
    key = Ed25519PrivateKey.generate()
    seed_release.build(str(site / "testmodel"), str(site / "testmodel"), "testmodel", CHUNK, key=key)
    srv, handler = _origin_server(str(site))
    try:
        yield {"src": src, "site": site, "base": f"http://127.0.0.1:{srv.server_address[1]}",
               "keys": [jose.key_to_jwk(key)], "hits": handler.hits, "host": handler}
    finally:
        srv.shutdown()


def _files(d):
    return {os.path.relpath(os.path.join(r, f), d): open(os.path.join(r, f), "rb").read()
            for r, _, fs in os.walk(d) for f in fs if f != mm.DOWNLOADED}


def test_a_library_model_arrives_byte_for_byte(published, tmp_path):
    out = str(tmp_path / "home" / "models" / "testmodel")
    index = library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True,
                          log=lambda m: None)
    assert index["model"] == "testmodel" and set(index["packages"]) == {
        "testmodel/base", "testmodel/experts/L0.E0", "testmodel/experts/L0.E1"}
    assert _files(out) == _files(published["src"])
    assert not os.path.exists(out + library.PART)
    assert published["hits"][0] == "/testmodel/index.json" and published["hits"][1] == "/testmodel/base.jws"


def test_a_first_start_does_not_read_a_downloaded_model_again(published, tmp_path, monkeypatch):
    read = []                                                   # the test model's experts are random bytes
    monkeypatch.setattr(weights, "digest_bytes", lambda b: read.append(1) or hashlib.sha256(b).hexdigest())
    out = str(tmp_path / "m")
    library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True,
                  log=lambda m: None)
    spec = SimpleNamespace(source_dir=out, expert_ids=["L0.E0", "L0.E1"])
    assert len(read) == 2
    read.clear()
    monkeypatch.setattr(mm, "_DIGESTS", {})                     # the node is another process
    got = mm.expert_digests(spec)
    assert not read
    monkeypatch.setattr(mm, "_DIGESTS", {})
    assert got == mm.expert_digests(SimpleNamespace(source_dir=published["src"], expert_ids=spec.expert_ids))
    # a file changed since is read again
    p = weights.expert_path(os.path.join(out, "experts"), "L0.E0")
    shutil.copy(weights.expert_path(os.path.join(out, "experts"), "L0.E1"), p)
    monkeypatch.setattr(mm, "_DIGESTS", {})
    assert mm.expert_digests(spec)["L0.E0"] == got["L0.E1"]


def test_a_tampered_file_on_the_host_is_never_written(published, tmp_path):
    with open(published["site"] / "testmodel" / "dense.safetensors", "r+b") as f:
        f.write(b"\x00\x01\x02")
    out = str(tmp_path / "m")
    with pytest.raises(library.LibraryError, match="did not check out.*chunk"):
        library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True,
                      log=lambda m: None)
    assert not os.path.exists(out)


def test_manifests_signed_by_another_key_are_refused(published, tmp_path):
    other = [jose.key_to_jwk(Ed25519PrivateKey.generate())]
    with pytest.raises(library.LibraryError, match="did not check out.*unknown release key"):
        library.fetch("testmodel", str(tmp_path / "m"), base=published["base"], keys=other, allow_http=True,
                      log=lambda m: None)
    assert not os.path.exists(tmp_path / "m")


def test_a_manifest_swapped_for_another_package_is_refused(published, tmp_path):
    d = published["site"] / "testmodel"
    index = json.loads((d / "index.json").read_text())
    index["packages"]["testmodel/experts/L0.E1"]["file"] = "experts/L0.E0.jws"
    (d / "index.json").write_text(json.dumps(index))
    with pytest.raises(library.LibraryError, match="another package"):
        library.fetch("testmodel", str(tmp_path / "m"), base=published["base"], keys=published["keys"],
                      allow_http=True, log=lambda m: None)


def test_unknown_models_no_keys_and_plain_http_fail_clearly(published, tmp_path, monkeypatch):
    kw = dict(base=published["base"], keys=published["keys"], log=lambda m: None)
    with pytest.raises(library.LibraryError, match="not in the Brahma model library"):
        library.fetch("nosuchmodel", str(tmp_path / "a"), allow_http=True, **kw)
    with pytest.raises(library.LibraryError, match="https only"):
        library.fetch("testmodel", str(tmp_path / "b"), **kw)
    with pytest.raises(library.LibraryError, match="did not check out.*unknown release key"):     # the shipped key only
        library.fetch("testmodel", str(tmp_path / "c"), base=published["base"], keys=[], allow_http=True,
                      log=lambda m: None)


def test_the_library_url_defaults_to_dl_mybrahma_and_can_be_moved(monkeypatch):
    monkeypatch.delenv("BRAHMA_LIBRARY_URL", raising=False)
    assert library.library_url() == "https://dl.mybrahma.com/models"
    monkeypatch.setenv("BRAHMA_LIBRARY_URL", "https://mirror.example/models")
    assert library.library_url() == "https://mirror.example/models"


def test_the_key_holders_one_file_signer_publishes_a_model(tmp_path):
    """--unsigned build -> `signer` script (run where the key lives) -> `import-signed`: the
    library serves it and a node holding the printed JWK installs it; a swapped token is refused."""
    import subprocess
    src = _model(str(tmp_path / "src"))
    for stale in ("dense.pt", "experts/L0.E0.pt", "experts/L0.E0.fp32.kernel"):
        os.remove(os.path.join(src, stale))
    site = tmp_path / "site"
    shutil.copytree(src, site / "testmodel")
    unsigned, other = tmp_path / "unsigned", tmp_path / "unsigned-other"
    seed_release.build(str(site / "testmodel"), str(unsigned), "testmodel", CHUNK)
    seed_release.build(str(site / "testmodel"), str(other), "othermodel", CHUNK)
    script = tmp_path / "mac" / "sign_library.py"
    script.parent.mkdir()
    script.write_text(seed_release.signer(str(unsigned), str(other)))
    env = {**os.environ, "BRAHMA_RELEASE_KEY_DIR": str(tmp_path / "keys")}
    for _ in range(2):                                                  # makes the key, then reuses it
        r = subprocess.run([sys.executable, "-I", str(script)], env=env, capture_output=True, text=True, check=True)
    assert "using the release key" in r.stdout
    if os.name == "posix":                                              # Windows has no mode bits to check
        assert (tmp_path / "keys" / "seed-release.key").stat().st_mode & 0o777 == 0o600
    signed = script.with_name("library-signed.json")
    assert set(json.loads(signed.read_text())["models"]) == {"testmodel", "othermodel"}
    jwk = json.loads(signed.read_text())["jwk"]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == jwk and "d" not in jwk

    bad = json.loads(signed.read_text())
    t = bad["models"]["testmodel"]
    t["testmodel/base"], t["testmodel/experts/L0.E0"] = t["testmodel/experts/L0.E0"], t["testmodel/base"]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(seed_release.SeedReleaseError, match="not the one built here"):
        seed_release.import_signed(str(tmp_path / "bad.json"), str(unsigned))

    seed_release.import_signed(str(signed), str(unsigned))
    for f in ["index.json", "base.jws", "experts/L0.E0.jws", "experts/L0.E1.jws"]:
        shutil.copy(unsigned / f, site / "testmodel" / f)
    srv, _ = _origin_server(str(site))
    try:
        out = str(tmp_path / "home" / "models" / "testmodel")
        library.fetch("testmodel", out, base=f"http://127.0.0.1:{srv.server_address[1]}", keys=[jwk],
                      allow_http=True, log=lambda m: None)
    finally:
        srv.shutdown()
    assert _files(out) == _files(src)


def test_a_crafted_model_name_stays_data_in_the_signer(tmp_path):
    """The signer runs where the release key lives: an index's model name must never become code."""
    import subprocess
    src = _model(str(tmp_path / "src"))
    unsigned = tmp_path / "unsigned"
    seed_release.build(src, str(unsigned), "testmodel", CHUNK)
    idx = json.loads((unsigned / "index.json").read_text())
    evil = 'x"""\nopen("pwned", "w")\n"""__NAME__'
    idx["model"] = evil
    (unsigned / "index.json").write_text(json.dumps(idx))
    script = tmp_path / "mac" / "sign_library.py"
    script.parent.mkdir()
    script.write_text(seed_release.signer(str(unsigned)))
    subprocess.run([sys.executable, "-I", str(script)], cwd=script.parent, check=True, capture_output=True,
                   env={**os.environ, "BRAHMA_RELEASE_KEY_DIR": str(tmp_path / "keys")})
    assert not (script.parent / "pwned").exists()
    assert list(json.loads(script.with_name("library-signed.json").read_text())["models"]) == [evil]


def test_another_models_index_or_a_shortened_one_is_refused(published, tmp_path):
    """The index is unsigned: the manifests bind the model's name, and together they must make up
    the whole signed model, so a host can neither swap in another model nor drop an expert."""
    site = published["site"]
    shutil.copytree(site / "testmodel", site / "othermodel")
    out = str(tmp_path / "home" / "models" / "othermodel")
    with pytest.raises(library.LibraryError, match="another package or model"):
        library.fetch("othermodel", out, base=published["base"], keys=published["keys"], allow_http=True,
                      log=lambda m: None)
    idx = json.loads((site / "testmodel" / "index.json").read_text())
    del idx["packages"]["testmodel/experts/L0.E1"]
    (site / "testmodel" / "index.json").write_text(json.dumps(idx))
    out = str(tmp_path / "home" / "models" / "testmodel")
    with pytest.raises(library.LibraryError, match="whole model"):
        library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True,
                      log=lambda m: None)
    assert not os.path.exists(out)


def test_a_folder_of_other_files_is_refused_and_left_alone(published, tmp_path):
    out = tmp_path / "home" / "models" / "testmodel"
    out.mkdir(parents=True)
    (out / "notes.txt").write_text("mine")                              # no arch.json: not a model
    with pytest.raises(library.LibraryError, match="not a Brahma model"):
        library.fetch("testmodel", str(out), base=published["base"], keys=published["keys"], allow_http=True,
                      log=lambda m: None)
    assert _files(str(out)) == {"notes.txt": b"mine"}


def test_an_older_copy_of_the_model_is_replaced_not_merged(published, tmp_path):
    out = tmp_path / "home" / "models" / "testmodel"
    (out / "experts").mkdir(parents=True)
    (out / "arch.json").write_text("{}")
    (out / "experts" / "stale.safetensors").write_bytes(b"old")
    library.fetch("testmodel", str(out), base=published["base"], keys=published["keys"], allow_http=True,
                  log=lambda m: None)
    assert _files(str(out)) == _files(published["src"])
    assert not list(out.parent.glob("testmodel.old-*"))


def test_a_stage_from_an_older_version_leaves_nothing_behind(published, tmp_path):
    out = tmp_path / "home" / "models" / "testmodel"
    stage = tmp_path / "home" / "models" / ("testmodel" + library.PART)
    (stage / "experts").mkdir(parents=True)
    (stage / "generation_config.json").write_text("{}")                 # v1's file, not in this version
    (stage / "experts" / "L9.E9.safetensors").write_bytes(b"v1")
    library.fetch("testmodel", str(out), base=published["base"], keys=published["keys"], allow_http=True,
                  log=lambda m: None)
    assert _files(str(out)) == _files(published["src"])


def test_bad_or_huge_indexes_fail_as_library_errors(published, tmp_path, monkeypatch):
    site, out = published["site"], str(tmp_path / "home" / "models" / "testmodel")
    idx = json.loads((site / "testmodel" / "index.json").read_text())
    (site / "testmodel" / "index.json").write_text(json.dumps({**idx, "packages": {"testmodel/base": 1}}))
    with pytest.raises(library.LibraryError, match="malformed"):
        library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True)
    (site / "testmodel" / "index.json").write_text(json.dumps(idx))
    monkeypatch.setattr(library, "MAX_INDEX_BYTES", 64)
    with pytest.raises(library.LibraryError, match="larger than"):
        library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True)


def _drop(h):
    """The host closes the connection without an answer."""
    h.close_connection = True
    h.connection.shutdown(2)
    return True


def test_a_dropped_connection_is_waited_out_and_the_download_carries_on(published, tmp_path, monkeypatch):
    """The library stops answering after the first package, then comes back: the same call finishes the model."""
    monkeypatch.setattr(library, "BACKOFF_S", 0.0)
    monkeypatch.setattr(library, "ORIGIN_BACKOFF_S", 0.0)
    out, said, down = str(tmp_path / "m"), [], {"left": 60, "after": 3}

    def flaky(h):
        if down["after"]:
            down["after"] -= 1
            return False
        if down["left"]:
            down["left"] -= 1
            return _drop(h)
        return False
    published["host"].fault = staticmethod(flaky)
    monkeypatch.setattr(library.time, "sleep", lambda s: None)
    library.fetch("testmodel", out, base=published["base"], keys=published["keys"], allow_http=True, log=said.append)
    assert down["left"] == 0 and _files(out) == _files(published["src"])
    assert any("carries on when it is back" in m for m in said)


def test_no_connection_says_so_after_the_wait(published, tmp_path, monkeypatch):
    def dead(req, timeout=None):
        raise library.urllib.error.URLError("Network is unreachable")
    monkeypatch.setattr(library.urllib.request, "urlopen", dead)
    with pytest.raises(library.Offline, match="internet connection"):
        library.fetch("testmodel", str(tmp_path / "m"), base=published["base"], keys=published["keys"],
                      allow_http=True, log=lambda m: None, patience_s=0)


def test_a_full_disk_is_refused_before_the_download(published, tmp_path, monkeypatch):
    monkeypatch.setattr(library.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    with pytest.raises(library.LibraryError, match="Not enough disk space.*GB free"):
        library.fetch("testmodel", str(tmp_path / "m"), base=published["base"], keys=published["keys"],
                      allow_http=True, log=lambda m: None)
    assert published["hits"] == ["/testmodel/index.json"]


def _fetch(published, out, **kw):
    return library.fetch("testmodel", str(out), base=published["base"], keys=published["keys"], allow_http=True,
                         **{"log": lambda m: None, **kw})


def test_requests_that_fail_now_and_then_do_not_end_the_download(published, tmp_path, monkeypatch):
    """Every request fails twice, in the ways a connection does, and nothing is asked for again once it is in."""
    import threading
    from collections import Counter
    monkeypatch.setattr(library, "BACKOFF_S", 0.001)
    monkeypatch.setattr(library, "ORIGIN_BACKOFF_S", 0.001)
    asked, ok, lock = Counter(), Counter(), threading.Lock()

    def flaky(h):
        if h.path.endswith("index.json"):                 # the index itself is not retried
            return False
        what = (h.path, h.headers.get("Range"))
        with lock:
            asked[what] += 1
            n = asked[what]
        if n == 1:
            return _drop(h)
        if n == 2:
            h.send_error(503)
            return True
        ok[what] += 1
        return False
    published["host"].fault = staticmethod(flaky)
    said = []
    _fetch(published, tmp_path / "m", log=said.append)
    assert _files(str(tmp_path / "m")) == _files(published["src"])
    assert set(ok.values()) == {1} and not any("No connection" in m for m in said)


def test_a_later_round_skips_the_packages_already_checked(published, tmp_path, monkeypatch):
    monkeypatch.setattr(library, "TRIES", 1)
    real, state = library.urllib.request.urlopen, {"cut": True}

    def cut(req, timeout=None):
        if state["cut"] and req.full_url.endswith("L0.E1.jws"):
            state["cut"] = False
            raise library.urllib.error.URLError("reset")
        return real(req, timeout=timeout)
    monkeypatch.setattr(library.urllib.request, "urlopen", cut)
    _fetch(published, tmp_path / "m", packages_at_once=1)
    assert published["hits"].count("/testmodel/base.jws") == 1
    assert published["hits"].count("/testmodel/experts/L0.E1.jws") == 1


def test_a_download_grows_on_disk_as_its_bytes_arrive(published, tmp_path):
    """The app shows the size of <out>.part as progress: no file may be sized before its bytes are in."""
    out, sizes = str(tmp_path / "m"), []

    def watch(h):
        if h.headers.get("Range"):                        # a chunk
            sizes.append(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out + library.PART)
                             for f in fs))
        return False
    published["host"].fault = staticmethod(watch)
    _fetch(published, out)
    assert sizes[0] == 0, sizes


def test_a_full_disk_while_downloading_says_so(published, tmp_path, monkeypatch):
    async def full(self, token, package, model, model_hash):
        raise library._refusal({"ok": False, "kind": "fetch",
                                "error": "dense.safetensors: No space left on device (os error 28)"}, package)
    monkeypatch.setattr(library._Downloader, "fetch", full)
    with pytest.raises(library.LibraryError, match="disk is full"):
        _fetch(published, tmp_path / "m")


def test_a_failed_swap_puts_the_older_copy_back(published, tmp_path, monkeypatch):
    from brahma import osplat
    out = tmp_path / "m"
    out.mkdir()
    (out / "arch.json").write_text("{}")
    real = osplat.replace

    def held(src, dst, wait_s=1.0):
        if src.endswith(library.PART) and os.path.isdir(src):
            raise PermissionError("held by a scan")
        real(src, dst, wait_s)
    monkeypatch.setattr(osplat, "replace", held)
    with pytest.raises(library.LibraryError, match="could not be saved"):
        _fetch(published, out)
    assert (out / "arch.json").read_text() == "{}" and not list(tmp_path.glob("m.old-*"))


def test_a_second_download_waits_for_the_first_and_uses_it(published, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    out = tmp_path / "m"
    with ThreadPoolExecutor(2) as pool:
        a, b = [pool.submit(_fetch, published, out) for _ in range(2)]
        assert a.result() == b.result()
    assert _files(str(out)) == _files(published["src"])
    assert published["hits"].count("/testmodel/base.jws") == 1 and not (tmp_path / "m.lock").exists()


def test_a_download_under_way_is_not_an_installed_model(tmp_path, monkeypatch):
    from brahma import models_api
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    for n in ("done", "half.part", "before.old", "before.old-123"):
        d = tmp_path / "models" / n
        d.mkdir(parents=True)
        (d / "arch.json").write_text("{}")
        (d / "dense.safetensors").write_bytes(b"")
    assert [m["id"] for m in models_api.installed()] == ["done"]


def test_a_computer_without_the_librarys_authority_still_reaches_it(monkeypatch, tmp_path):
    """A new Windows PC has a dozen authorities until its own programs meet more, and Python never asks for them."""
    import ssl
    import sys

    import brahma
    monkeypatch.setattr(sys, "platform", "win32")
    shipped = brahma._ca_file()
    monkeypatch.undo()
    assert len(ssl.create_default_context(cafile=shipped).get_ca_certs()) > 100

    class Paths:
        cafile, capath = None, str(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: Paths)
    monkeypatch.setattr(brahma, "_BUNDLES", (str(tmp_path / "bundle.pem"),))
    assert brahma._ca_file() == shipped                        # no bundle at all
    (tmp_path / "bundle.pem").write_text("the system's")
    assert brahma._ca_file() == str(tmp_path / "bundle.pem")
    (tmp_path / "5ed36f99.0").write_text("")                   # OpenSSL's own way to file them
    assert brahma._ca_file() is None
    Paths.cafile = "/etc/ssl/cert.pem"
    assert brahma._ca_file() is None


def test_a_set_certificate_file_is_kept(tmp_path):
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", "import brahma, os; print(os.environ['SSL_CERT_FILE'])"], capture_output=True,
                         text=True, env={**os.environ, "SSL_CERT_FILE": str(tmp_path / "mine.pem")})
    assert out.stdout.strip() == str(tmp_path / "mine.pem"), out.stderr


def test_a_downloader_that_stopped_fails_every_request_and_never_blocks_on_its_errors():
    """A child that has exited fails requests made after it went, whether its stdin write breaks or not, and a
    child that writes more than a pipe buffer to stderr before it stops cannot wedge the reader."""
    async def go():
        # writes 1 MB of diagnostics (more than any pipe buffer) and exits without reading a request
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import sys; sys.stderr.write('x' * (1 << 20)); sys.exit(3)",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        dl = library._Downloader(proc)
        await asyncio.wait_for(asyncio.shield(dl.reader), 10)
        for _ in range(2):                         # after it went: refused at once, never left waiting
            with pytest.raises(library._Refused, match="the downloader stopped"):
                await asyncio.wait_for(dl.fetch("t", "p", "m", "h"), 10)
        await dl.close()

        # a request already written when the child exits is settled with the same reason
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import sys, time; sys.stdin.readline(); time.sleep(0.2); sys.exit(4)",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        dl = library._Downloader(proc)
        with pytest.raises(library._Refused, match="the downloader stopped: 4"):
            await asyncio.wait_for(dl.fetch("t", "p", "m", "h"), 10)
        await dl.close()

    asyncio.run(go())
