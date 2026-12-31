# SPDX-License-Identifier: AGPL-3.0-only
"""One checked file from a publisher's site: the camera's models (senses/eyes_models.py) and the speech
models that come as single files (senses/models.py). Library models have their own downloader (library.py)."""
from __future__ import annotations

import hashlib
import http.client
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

WAITS_S = (1, 2, 4, 8, 15, 15, 15)         # before each new try, while nothing more arrives


def _passing(e: Exception) -> bool:
    """Whether a new try may help: a lost connection or a busy server, not a missing file or a bad certificate."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code in (408, 429) or e.code >= 500
    return not isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError)


def fetch(url: str, dest: Path, sha256: str, log=print) -> None:
    """Download `url` to `dest`, which appears only once all of it is here and matches `sha256`. A lost
    connection is tried again, and carries on from the bytes that came. The log's last line is what
    Settings shows while it runs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    host = urllib.parse.urlparse(url).hostname
    log(f"  downloading {url}")
    h, got, said, best, tries = hashlib.sha256(), 0, 0, 0, 0
    with open(tmp, "wb") as f:
        while True:
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={got}-"} if got else {})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if got and r.status != 206:                 # the server starts over
                        f.seek(0)
                        f.truncate()
                        h, got, said = hashlib.sha256(), 0, 0
                    size = int(r.headers.get("Content-Length") or 0)
                    total = got + size if size else 0
                    while chunk := r.read(1 << 20):
                        h.update(chunk)
                        try:
                            f.write(chunk)
                        except OSError as e:
                            raise RuntimeError(f"{dest.name} could not be saved: {e.strerror or e}") from e
                        got += len(chunk)
                        if got - said >= 10_000_000:
                            said = got
                            log(f"  {dest.name}: {got / 1e6:.0f}" + (f" of {total / 1e6:.0f}" if total else "") + " MB")
                    if got < total:
                        raise ConnectionError(f"the connection closed after {got} of {total} bytes")
                break
            except (OSError, http.client.HTTPException) as e:   # URLError and ssl.SSLError are OSErrors
                if got > best:
                    best, tries = got, 0
                if not _passing(e) or tries == len(WAITS_S):
                    why = str(getattr(e, "reason", "") or e)[:70]
                    raise RuntimeError(f"{host} did not send {dest.name} ({why}). Check the internet connection and "
                                       "try again: finished files are kept.") from e
                log(f"  {dest.name}: the connection to {host} was lost. Trying again …")
                time.sleep(WAITS_S[tries])
                tries += 1
    if h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: does not match the reviewed copy (sha256 {h.hexdigest()}, want {sha256}); "
                           "upstream changed it, so it was not installed")
    tmp.replace(dest)
