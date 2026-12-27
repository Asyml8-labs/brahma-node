# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma: graph-native non-matrix AI mesh."""
import os as _os
import sys as _sys

# gRPC's fork handlers restart its poller threads in every forked child. Between fork and exec
# that child can abort on a poller check (macOS: "crashed on child side of fork pre-exec"), which
# killed `vm_stat`, `sysctl` and node launches started by a process with gRPC running. Brahma
# never uses gRPC in a forked child (every child is a subprocess that execs), so the handlers
# only add risk. grpcio reads this when it is first imported: it has to be set before `import grpc`.
_FORK_SUPPORT_PRESET = "GRPC_ENABLE_FORK_SUPPORT" in _os.environ
_os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "false")
if "grpc" in _sys.modules and not _FORK_SUPPORT_PRESET:
    import warnings as _warnings
    _warnings.warn("grpc was imported before brahma, so its fork handlers stay on in this process; "
                   "import brahma first or set GRPC_ENABLE_FORK_SUPPORT=false", RuntimeWarning, stacklevel=2)

# Windows has no native INT8 kernel, so its matmuls go to torch's MKL, which may pick a different
# summation order by batch shape and alignment. Brahma needs a batched call to give the same bits
# as one row alone (identical replies), so ask MKL for its strict reproducible mode. MKL reads it at
# load: it has to be set before `import torch`. Pinned to the AVX2 branch the batch and the row match;
# AUTO,STRICT let a runner's own branch differ by shape, and pinning AVX2 on a CPU without it crashed
# with an illegal instruction, so the branch follows what the CPU reports. Linux and macOS builds don't
# use MKL for this.


def _mkl_cbwr() -> str:
    try:
        import ctypes
        avx2 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))   # PF_AVX2_INSTRUCTIONS_AVAILABLE
    except Exception:
        avx2 = False
    return "AVX2,STRICT" if avx2 else "AUTO,STRICT"


if _sys.platform == "win32" and "MKL_CBWR" not in _os.environ:
    _os.environ["MKL_CBWR"] = _mkl_cbwr()

# Python trusts the certificate authorities it finds on this computer, and a new Windows PC holds few: Windows
# fetches the others when its own programs meet them, Python never asks it to, and the model library could not be
# reached. A Linux with its bundle under another name has the same trouble. So point OpenSSL at the system's bundle,
# or at the one Brahma ships (certifi). On Windows that adds to the computer's own list, a company's included.
_BUNDLES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/cert.pem")


def _ca_file() -> str | None:
    """What SSL_CERT_FILE should be; None when Python finds the authorities by itself."""
    if _sys.platform != "win32":
        import re
        import ssl
        known = ssl.get_default_verify_paths()
        if known.cafile:
            return None
        try:
            if any(re.fullmatch(r"[0-9a-f]{8}\.\d+", n) for n in _os.listdir(known.capath or "/nowhere")):
                return None
        except OSError:
            pass
        for bundle in _BUNDLES:
            if _os.path.isfile(bundle):
                return bundle
    try:
        import certifi
        return certifi.where()
    except ImportError:
        return None


if not _os.environ.get("SSL_CERT_FILE") and not _os.environ.get("SSL_CERT_DIR"):
    _found = _ca_file()
    if _found:
        _os.environ["SSL_CERT_FILE"] = _found

from .version import PROTOCOL, __version__  # noqa: E402

__all__ = ["__version__", "PROTOCOL"]
