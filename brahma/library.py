# SPDX-License-Identifier: AGPL-3.0-only
"""The Brahma model library: models Asyml8 has converted, fetched by `brahma models add`.

A node never converts a checkpoint. Conversion is Asyml8's own tool (the private
Asyml8-labs/converter repository); a node only downloads, checks and runs converted models, the way
Ollama serves its own library. Each library model is published as seeding packages
(docs/seeding.md) signed by the Asyml8 release key, all under one URL per model:

  <LIBRARY_URL>/<dir>/index.json              {"model", "model_hash", "packages": {package: {"file": ...}}}
  <LIBRARY_URL>/<dir>/base.jws                the base package's manifest (dense.safetensors, arch.json,
                                              manifest.json, release.json, tokenizer/**)
  <LIBRARY_URL>/<dir>/experts/<eid>.jws       one manifest per expert file
  <LIBRARY_URL>/<dir>/<path>                  the model's files at their package paths (the origin)

which is what `scripts/seed_release.py build MODEL_DIR OUT --origin <LIBRARY_URL>/<dir>` writes next to
the model's files. Every manifest must verify against a trusted release key and every chunk against its
manifest before it is written, so the download host is not trusted. The model is assembled in
`<out>.part` (an interrupted fetch resumes there) and renamed to `out` only when every package is in.
"""
from __future__ import annotations

import asyncio
import contextlib
import errno
import http.client
import json
import os
import random
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LIBRARY_URL = "https://dl.mybrahma.com/models"
PART = ".part"
# Catalog keys (cli.PRESETS) the library serves now, and ones being prepared: the app lists the first with an
# Add button and the second as "coming soon". A key moves to HOSTED when its signed packages are live
# (the two the app fetches by itself also say `hosted: true` in desktop/src-tauri/src/models.rs).
HOSTED = ("minicpm5-15b", "marco-nano", "qwen4-35b", "ergo")
COMING = ("qwen3", "qwen3-coder-30b", "qwen3-235b", "qwen3.6-35b", "qwen3-coder-480b", "deepseek-v4.1-flash")


class LibraryError(RuntimeError):
    pass


class Offline(LibraryError):
    """The library could not be reached at all."""


def library_url() -> str:
    return os.environ.get("BRAHMA_LIBRARY_URL") or LIBRARY_URL


MAX_INDEX_BYTES = 32 << 20
MAX_PACKAGES = 100_000
SPARE_BYTES = 2 << 30              # disk left free beside a download
TRIES = 5                          # one manifest's request, before the round ends and the library is waited for
BACKOFF_S = 0.5                    # doubles each time
IDLE_ROUNDS = 3                    # rounds in a row that may bring nothing new, when only the network failed
RENAME_WAIT_S = 30.0               # Windows: an antivirus scan holds a file of the new model for a while


def _get(url: str, allow_http: bool = False, timeout: float = 60.0, limit: int | None = None) -> bytes:
    limit = limit or MAX_INDEX_BYTES
    scheme = urllib.parse.urlparse(url).scheme
    if scheme != "https" and not (allow_http and scheme == "http"):
        raise LibraryError(f"{url[:80]}: the library is served over https only")
    req = urllib.request.Request(url, headers={"User-Agent": "brahma-library/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            final = urllib.parse.urlparse(r.geturl()).scheme
            if final != "https" and not (allow_http and final == "http"):
                raise LibraryError("the library redirected off https")
            body = r.read(limit + 1)
            if len(body) > limit:
                raise LibraryError(f"{url[:80]}: larger than {limit >> 20} MB")
            return body
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            raise LibraryError(f"not in the Brahma model library ({e.code} for {url})") from None
        if e.code == 429 or e.code >= 500:
            raise Offline(f"The Brahma model library is busy (HTTP {e.code})") from None
        raise LibraryError(f"library: HTTP {e.code} for {url}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise Offline("The Brahma model library can't be reached. Check this computer's internet connection. "
                      f"({type(e).__name__}: {str(e)[:120]})") from None


async def _get_retried(url: str, allow_http: bool, limit: int) -> bytes:
    for attempt in range(TRIES):
        try:
            return await asyncio.to_thread(_get, url, allow_http, 60.0, limit)
        except Offline:
            if attempt == TRIES - 1:
                raise
        await asyncio.sleep(BACKOFF_S * 2 ** attempt * (0.5 + random.random()))


@contextlib.contextmanager
def _only_one(out: str):
    """One download of a model at a time: a second one waits here for the first."""
    from . import osplat
    os.makedirs(os.path.dirname(out), exist_ok=True)
    path = out + ".lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        osplat.lock(fd)
        yield
    finally:
        os.close(fd)                               # releases it
        with contextlib.suppress(OSError):         # Windows: another download waits on it
            os.unlink(path)


def _wait_online(url: str, allow_http: bool, patience_s: float, log) -> bool:
    """Return once `url` answers, whether that took waiting; raises Offline after `patience_s` without it."""
    t0, said, pause = time.monotonic(), False, 1.0
    while True:
        try:
            _get(url, allow_http, timeout=15.0)
            return said
        except Offline:
            if time.monotonic() - t0 > patience_s:
                raise
        if not said:
            log("  No connection to the library. The download carries on when it is back ...")
            said = True
        time.sleep(pause)
        pause = min(15.0, pause * 2)


def fetch(name: str, out: str, base: str | None = None, keys: list | None = None, allow_http: bool = False,
          packages_at_once: int = 32, log=print, patience_s: float = 1800.0) -> dict:
    """Download library model `name` (its folder name, as a preset's "dir") into `out`. Returns the
    model's index. Raises LibraryError when the model is not in the library or this build trusts no
    release key, a manifest or chunk does not check out, the disk fails or fills, or `out` holds files that are
    not a model. A lost connection is waited out for `patience_s`; a download that ends early carries on from
    the files in `<out>.part` the next time."""
    out = os.path.abspath(out)
    arch = os.path.join(out, "arch.json")
    had = os.path.isfile(arch)
    try:
        with _only_one(out):
            if not had and os.path.isfile(arch):   # another download of it finished while this one waited
                return json.loads(_get(f"{_root(name, base)}/index.json", allow_http))
            return _fetch(name, out, base, keys, allow_http, packages_at_once, log, patience_s)
    except OSError as e:
        if e.errno == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112):      # handle disk full, disk full
            raise LibraryError("The disk is full. Free some space and try again: the download carries on from "
                               "where it stopped.") from None
        raise LibraryError(f"The model could not be saved ({type(e).__name__}: {str(e)[:200]}). Try again: the "
                           "download carries on from where it stopped.") from None


def _root(name: str, base: str | None) -> str:
    return f"{(base or library_url()).rstrip('/')}/{urllib.parse.quote(name)}"


MAX_TOKEN_BYTES = 128 << 20        # native/dataplane/src/seeding/manifest.rs MAX_TOKEN_BYTES
ORIGIN_BACKOFF_S = 0.5             # the downloader's first wait before asking for a chunk again (it doubles)
DISK_FULL = ("os error 28)", "os error 39)", "os error 112)")      # ENOSPC; Windows handle disk full, disk full


class _Refused(Exception):
    """A request the downloader turned down: a manifest that does not check out (forged) or a fetch that failed."""

    def __init__(self, msg: str, forged: bool):
        super().__init__(msg)
        self.forged = forged


def _refusal(r: dict, package: str) -> Exception:
    """What a refused request raises: a full disk as the OSError it is, anything else as _Refused."""
    if r["kind"] == "fetch" and r["error"].endswith(DISK_FULL):
        return OSError(errno.ENOSPC, r["error"])
    return _Refused(f"{package}: {r['error']}", r["kind"] == "manifest")


def _check_path(p) -> str:
    """A package path from the unsigned index: relative, POSIX separators, no empty, '.', '..' or hidden
    components (the downloader checks the manifests' own paths the same way)."""
    if not isinstance(p, str) or not p or "\\" in p or p.startswith("/") or \
            any(c in ("", ".", "..") or c.startswith(".") for c in p.split("/")):
        raise ValueError(f"bad package path {p!r}")
    return p


class _Downloader:
    """`brahma-expertd seed-fetch`, the model library's downloader (native/dataplane/src/seeding), for one
    round: it checks each manifest against the trusted release keys, and every chunk against its manifest,
    before it writes, and keeps unfinished files as .seed-part files that grow as their bytes arrive."""

    def __init__(self, proc):
        self.proc, self.waiting, self.n, self.origin_bad = proc, {}, 0, 0
        self.gone: Exception | None = None            # set once the child has exited: what every request gets
        self.errors = asyncio.create_task(self.proc.stderr.read())     # drained as it comes, so it never blocks
        self.reader = asyncio.create_task(self._read())

    @classmethod
    async def start(cls, part: str, root: str, keys: list | None, allow_http: bool) -> "_Downloader":
        from .controlclient import find_binary
        exe = find_binary()
        if not exe:
            raise LibraryError("this install is missing brahma-expertd, which downloads library models; reinstall")
        args = [exe, "seed-fetch", part, "--origin", root, "--origin-backoff", str(ORIGIN_BACKOFF_S)]
        args += ["--allow-http"] if allow_http else []
        for k in keys or []:
            args += ["--key", k if isinstance(k, str) else json.dumps(k)]
        proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, limit=64 << 20)
        return cls(proc)

    async def _read(self) -> None:
        while line := await self.proc.stdout.readline():
            r = json.loads(line)
            self.origin_bad = max(self.origin_bad, int(r.get("origin_bad") or 0))
            fut = self.waiting.pop(r["line"], None)
            if fut is not None and not fut.done():
                fut.set_result(r)
        err = (await self.errors).decode("utf-8", "replace").strip()
        await self.proc.wait()
        if "no trusted release key" in err:
            self.gone = LibraryError("this build trusts no release key, so it cannot check library models")
        else:
            self.gone = _Refused(f"the downloader stopped: {err[-300:] or self.proc.returncode}", False)
        for fut in self.waiting.values():
            if not fut.done():
                fut.set_exception(self.gone)

    async def fetch(self, token: str, package: str, model: str, model_hash: str) -> dict:
        """The files ({path: blake3}) and size of the package, once all of it is in `part`."""
        if self.gone is not None:
            raise self.gone
        fut = asyncio.get_running_loop().create_future()
        self.waiting[self.n] = fut
        self.n += 1
        try:
            self.proc.stdin.write((json.dumps({"token": token, "package": package, "model": model,
                                               "model_hash": model_hash}) + "\n").encode())
            await self.proc.stdin.drain()
        except ConnectionError:
            # the child is gone: its reader settles this request with the reason, as it does the others
            await asyncio.shield(self.reader)
        r = await fut
        if r["ok"]:
            return r
        raise _refusal(r, package)

    async def close(self) -> None:
        """Ends the downloader: at once when the round failed with packages still under way."""
        if self.proc.returncode is None:
            if self.waiting:
                for fut in self.waiting.values():
                    fut.cancel()
                self.proc.kill()
            with contextlib.suppress(ConnectionError):
                self.proc.stdin.close()
        await self.reader


def _model_hash(files: dict[str, str]) -> str:
    """The hash of the whole model every signed manifest carries (seeding/manifest.rs model_hash)."""
    import subprocess

    from .controlclient import find_binary
    r = subprocess.run([find_binary() or "brahma-expertd", "seed-manifest", "model-hash"],
                       input=json.dumps(files).encode(), capture_output=True, check=False)
    if r.returncode:
        raise LibraryError(f"model hash: {r.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return json.loads(r.stdout)


def _fetch(name: str, out: str, base: str | None, keys: list | None, allow_http: bool, packages_at_once: int, log,
           patience_s: float) -> dict:
    from . import osplat
    from . import multimodel as mm
    from . import weights as W

    root = _root(name, base)
    try:
        index = json.loads(_get(f"{root}/index.json", allow_http))
        packages = index["packages"]
        model_hash = index["model_hash"]
        if not isinstance(packages, dict) or not 0 < len(packages) <= MAX_PACKAGES or not isinstance(model_hash, str):
            raise ValueError("no packages, or too many")
        if not all(isinstance(v, dict) and isinstance(v.get("file"), str) for v in packages.values()):
            raise ValueError("a package without its manifest file")
    except (ValueError, KeyError, TypeError) as e:
        raise LibraryError(f"{name}: malformed library index ({e})") from None
    names = sorted(packages, key=lambda p: (not p.endswith("/base"), p))        # the base package first
    if os.path.isdir(out) and os.listdir(out) and not os.path.isfile(os.path.join(out, "arch.json")):
        raise LibraryError(f"{out} already holds files that are not a Brahma model; move them, then add again")
    part = out + PART
    os.makedirs(part, exist_ok=True)
    total = sum(int(packages[p].get("bytes") or 0) if isinstance(packages[p].get("bytes"), int) else 0 for p in names)
    need = total - sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(part) for f in fs) + SPARE_BYTES
    free = shutil.disk_usage(part).free
    if free < need:
        raise LibraryError(f"Not enough disk space. The model needs {need / 1e9:.0f} GB free, and this disk has "
                           f"{free / 1e9:.0f} GB.")
    done = {"bytes": 0, "packages": 0, "new": 0, "origin_bad": 0}
    signed_files: dict[str, str] = {}
    digests: dict[str, str] = {}                       # expert file name -> release digest
    have: dict[str, int] = {}                          # packages checked and complete on disk -> bytes

    async def one(dl: _Downloader, package: str, gate: asyncio.Semaphore) -> None:
        if package in have:                            # an earlier round's
            done["bytes"] += have[package]
            done["packages"] += 1
            return
        async with gate:
            try:
                path = _check_path(packages[package].get("file"))
            except ValueError as e:
                raise _Refused(f"{package}: {e}", True) from None
            token = (await _get_retried(f"{root}/{path}", allow_http, MAX_TOKEN_BYTES)).decode("ascii", "replace")
            got = await dl.fetch(token, package, name, model_hash)
            signed_files.update(got["files"])
            if got["from_origin"]:
                done["new"] += 1
            experts = [p for p in got["files"] if p.startswith("experts/") and p.endswith(W.EXPERT_EXT)]
            try:
                digests.update(await asyncio.to_thread(
                    mm.file_digests, {os.path.basename(p): os.path.join(part, *p.split("/")) for p in experts}))
            except W.WeightsError:
                pass                                   # not an expert file: the node says so when it loads the model
            have[package] = got["bytes"]
            done["bytes"] += got["bytes"]
            done["packages"] += 1
            if done["packages"] == 1 or done["packages"] % 100 == 0 or done["packages"] == len(names):
                log(f"  {done['packages']}/{len(names)} packages, {done['bytes'] / 2**30:.2f} of "
                    f"{total / 2**30:.2f} GB")

    async def run() -> None:
        done.update(bytes=0, packages=0, new=0)
        # each request holds a thread, and the default pool is a few per core
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max(4, packages_at_once)))
        dl = await _Downloader.start(part, root, keys, allow_http)
        try:
            await one(dl, names[0], asyncio.Semaphore(1))
            queue, gate = iter(names[1:]), asyncio.Semaphore(max(1, packages_at_once))   # a fixed pool of workers

            async def worker() -> None:
                for p in queue:
                    await one(dl, p, gate)
            await asyncio.gather(*(worker() for _ in range(max(1, packages_at_once))))
        finally:
            await dl.close()
            done["origin_bad"] += dl.origin_bad

    idle = 0                                           # rounds in a row that brought no new package
    while True:
        try:
            asyncio.run(run())
            break
        except (Offline, _Refused) as e:
            err = e
        # Go on from what is here after a lost connection, or while rounds bring new packages. A manifest or
        # chunk that arrived but does not match its signature is not worth asking for again.
        forged = getattr(err, "forged", False) or done["origin_bad"] > 0
        waited = _wait_online(f"{root}/index.json", allow_http, patience_s, log)
        idle = 0 if waited or done["new"] else idle + 1
        if idle > (0 if forged else IDLE_ROUNDS):
            what = "the library copy did not check out" if forged else \
                "the download keeps being interrupted. Try again: it carries on from where it stopped"
            raise LibraryError(f"{name}: {what} ({str(err)[:200]})")
    # The index is unsigned, so the host chooses the package list. Every signed manifest carries the
    # hash of the whole model (every file's blake3): the files fetched must make up exactly that model.
    if _model_hash(signed_files) != model_hash:
        raise LibraryError(f"{name}: the library index does not list the whole model")
    for r, _, fs in os.walk(part):           # a stage left by an older version of this model
        for fn in fs:
            rel = os.path.relpath(os.path.join(r, fn), part).replace(os.sep, "/")
            if rel not in signed_files:
                os.remove(os.path.join(r, fn))
    if not os.path.isfile(os.path.join(part, "arch.json")):
        raise LibraryError(f"{name}: the library copy has no arch.json")
    mm.keep_digests(part, digests)
    if os.path.exists(out):                    # an unfinished copy from before: replaced, not merged
        old = f"{out}.old-{os.getpid()}"
        osplat.replace(out, old, RENAME_WAIT_S)
        try:
            osplat.replace(part, out, RENAME_WAIT_S)
        except OSError:
            osplat.replace(old, out, RENAME_WAIT_S)
            raise
        shutil.rmtree(old, ignore_errors=True)
    else:
        osplat.replace(part, out, RENAME_WAIT_S)
    return index
