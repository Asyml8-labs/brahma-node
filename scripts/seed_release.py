#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Seeding manifests for a release: make the release key, build and sign manifests, check them.

  python scripts/seed_release.py keygen OUT_DIR
      An Ed25519 release keypair: OUT_DIR/seed-release.key (PEM, 0600) and the public JWK on
      stdout, the entry to add to native/dataplane/src/seeding/release_keys.json. OUT_DIR must be outside the
      repository. Run it once, on the machine that will hold the key; this script never uploads,
      prints or stores the private key anywhere else.

  python scripts/seed_release.py build MODEL_DIR OUT_DIR [--name NAME] [--chunk-size N] [--origin URL]...
      Manifests for a converted model: OUT_DIR/base.jws (everything but the expert files) and
      OUT_DIR/experts/<eid>.jws (one per expert file), plus OUT_DIR/index.json (package -> file and
      manifest hash). Signed with the key BRAHMA_RELEASE_KEY names (the same convention as
      scripts/release.py: an Ed25519 PEM outside the repository; BRAHMA_RELEASE_KEY_PASSPHRASE for
      an encrypted one). Without the key, --unsigned writes the payloads as JSON for review.

  python scripts/seed_release.py signer UNSIGNED_DIR... > sign_library.py
      One self-contained Python file for the key holder: it makes the release key on first use
      (~/brahma-release-keys/seed-release.key, 0600; reused after that), signs the payloads of
      one or more --unsigned builds (carried inside the file) and writes library-signed.json
      beside itself (the public JWK and one JWS per package of each model). It needs only
      `cryptography`; the key never leaves that machine.

  python scripts/seed_release.py import-signed SIGNED_JSON UNSIGNED_DIR
      Check that model's part of library-signed.json against the payloads of UNSIGNED_DIR (same
      payloads, valid signatures by its JWK) and write the .jws files and the signed index.json
      there, ready to publish. The JWK still has to be added to native/dataplane/src/seeding/release_keys.json
      for nodes to trust it.

  python scripts/seed_release.py verify MANIFEST... [--key JWK_OR_HEX]... [--model-dir DIR]
      Check each manifest against the shipped release keys (and --key), and with --model-dir every
      chunk of the files on disk.

build and verify run `brahma-expertd seed-manifest` (BRAHMA_EXPERTD, or the binary brahma finds):
the manifest format and its checks live in native/dataplane/src/seeding. The key is read here and
handed to the binary on stdin.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brahma.auth import jose  # noqa: E402

KEY_FILE = "seed-release.key"
DEFAULT_CHUNK = 1 << 20          # native/dataplane/src/seeding/manifest.rs DEFAULT_CHUNK


class SeedReleaseError(RuntimeError):
    pass


def _inside_repo(p: Path, root: Path = ROOT) -> bool:
    p, root = p.resolve(), root.resolve()
    return p == root or root in p.parents


def keygen(out_dir: str, root: Path = ROOT) -> dict:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    d = Path(out_dir).expanduser()
    if _inside_repo(d, root):
        raise SeedReleaseError(f"{d} is inside the repository; keep the release key outside it")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = d / KEY_FILE
    if path.exists():
        raise SeedReleaseError(f"{path} exists; not overwriting a release key")
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    jwk = jose.key_to_jwk(key)
    return {**jwk, "kid": jose.thumbprint(jwk), "use": "sig", "alg": "EdDSA"}


def load_key(path: str, root: Path = ROOT):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    p = Path(path).expanduser()
    if _inside_repo(p, root):
        raise SeedReleaseError(f"{p} is inside the repository; keep the release key outside it")
    pw = os.environ.get("BRAHMA_RELEASE_KEY_PASSPHRASE")
    key = serialization.load_pem_private_key(p.read_bytes(), password=pw.encode() if pw else None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SeedReleaseError("the release key must be an Ed25519 private key")
    return key


def key_pem(key) -> bytes:
    """`key` as an unencrypted PKCS#8 PEM, for the binary's stdin (never argv or disk)."""
    from cryptography.hazmat.primitives import serialization
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def expertd(args: list[str], stdin: bytes | None = None) -> subprocess.CompletedProcess:
    """`brahma-expertd seed-manifest ...`: the manifest code lives in the binary
    (native/dataplane/src/seeding)."""
    from brahma.controlclient import find_binary
    exe = find_binary()
    if not exe:
        raise SeedReleaseError("brahma-expertd not found: build native/ or set BRAHMA_EXPERTD")
    return subprocess.run([exe, *args], input=stdin, capture_output=True)


SIGNER = r'''#!/usr/bin/env python3
"""Sign models for the Brahma model library: python3 THIS_FILE

Makes the Asyml8 release key the first time (~/brahma-release-keys/seed-release.key, 0600) and
reuses it after that, signs the manifests carried in this file, and writes
library-signed.json beside this file. Send that file back. The private key never leaves this
machine and is never printed. Needs the `cryptography` package (pip3 install --user cryptography).
"""
import base64, hashlib, json, os, sys
from pathlib import Path

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:
    sys.exit("needs the cryptography package: pip3 install --user cryptography, then run this again")

PAYLOADS = json.loads(__PAYLOADS__)      # {model: {package: base64url of the payload JSON}}
TYP = "brahma-seed-manifest+jws"


def b64e(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


key_dir = Path(os.environ.get("BRAHMA_RELEASE_KEY_DIR", "~/brahma-release-keys")).expanduser()
key_path = key_dir / "seed-release.key"
if key_path.exists():
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        sys.exit(f"{key_path} is not an Ed25519 key")
    print(f"using the release key at {key_path}")
else:
    key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    print(f"made the release key: {key_path} (keep it offline and backed up; it is never sent anywhere)")
raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
jwk = {"kty": "OKP", "crv": "Ed25519", "x": b64e(raw)}
kid = b64e(hashlib.sha256(json.dumps(jwk, separators=(",", ":"), sort_keys=True).encode()).digest())
header = b64e(json.dumps({"alg": "EdDSA", "typ": TYP, "kid": kid}, separators=(",", ":")).encode())
models = {}
for model, payloads in PAYLOADS.items():
    tokens = models[model] = {}
    for package, payload in payloads.items():
        si = f"{header}.{payload}"
        tokens[package] = f"{si}.{b64e(key.sign(si.encode('ascii')))}"
out = Path(__file__).resolve().with_name("library-signed.json")
public = {**jwk, "kid": kid, "use": "sig", "alg": "EdDSA"}
out.write_text(json.dumps({"jwk": public, "models": models}))
print(f"signed {sum(map(len, models.values()))} manifests of {', '.join(models)} -> {out}")
print("public key (safe to share):")
print(json.dumps(public))
'''


def run(args: list[str], stdin: bytes | None = None) -> str:
    """stdout of `brahma-expertd <args>`; SeedReleaseError with its stderr when it fails."""
    r = expertd(args, stdin)
    if r.returncode:
        raise SeedReleaseError(r.stderr.decode("utf-8", "replace").strip().removeprefix("seed-manifest: "))
    return r.stdout.decode()


def build(model_dir: str, out_dir: str, name: str | None = None, chunk_size: int = DEFAULT_CHUNK,
          origins: list[str] | None = None, key=None) -> dict:
    """Manifests for a converted model in `out_dir`, signed with `key` (an Ed25519 private key), or
    written as payloads for review without one. Returns index.json."""
    args = ["seed-manifest", "build", model_dir, out_dir, "--chunk-size", str(chunk_size)]
    args += ["--name", name] if name else []
    for o in origins or []:
        args += ["--origin", o]
    if key is None:
        return json.loads(run([*args, "--unsigned"]))
    return json.loads(run([*args, "--key-stdin"], key_pem(key)))


def signer(*unsigned_dirs: str) -> str:
    """The key holder's one-file signing script for one or more --unsigned builds."""
    enc = {}
    for d in unsigned_dirs:
        got = json.loads(run(["seed-manifest", "payloads", d]))           # every payload checked
        if got["model"] in enc:
            raise SeedReleaseError(f"{got['model']} given twice")
        enc[got["model"]] = {k: jose.b64e(json.dumps(p, separators=(",", ":")).encode())
                             for k, p in got["packages"].items()}
    return SIGNER.replace("__PAYLOADS__", repr(json.dumps(enc)))    # data only: nothing else is pasted into code


def import_signed(signed_json: str, unsigned_dir: str) -> dict:
    """Write the .jws files and the signed index of an --unsigned build from the key holder's
    library-signed.json, after checking every token signs exactly the payload built here."""
    return json.loads(run(["seed-manifest", "import-signed", signed_json, unsigned_dir]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("out_dir")
    b = sub.add_parser("build")
    b.add_argument("model_dir")
    b.add_argument("out_dir")
    b.add_argument("--name")
    b.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    b.add_argument("--origin", action="append", default=[], help="an https base URL the files sit under")
    b.add_argument("--unsigned", action="store_true", help="write payloads only (no key)")
    sg = sub.add_parser("signer")
    sg.add_argument("unsigned_dirs", nargs="+")
    im = sub.add_parser("import-signed")
    im.add_argument("signed_json")
    im.add_argument("unsigned_dir")
    v = sub.add_parser("verify")
    v.add_argument("manifests", nargs="+")
    v.add_argument("--key", action="append", default=[], help="a trusted release key: JWK JSON or 64 hex")
    v.add_argument("--model-dir")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "keygen":
            jwk = keygen(a.out_dir)
            print(json.dumps(jwk))
            print(f"private key: {Path(a.out_dir).expanduser() / KEY_FILE} (0600). Keep it offline; add the line "
                  "above to native/dataplane/src/seeding/release_keys.json \"keys\".", file=sys.stderr)
            return 0
        if a.cmd == "build":
            key = None
            if not a.unsigned:
                kp = os.environ.get("BRAHMA_RELEASE_KEY")
                if not kp:
                    raise SeedReleaseError("set BRAHMA_RELEASE_KEY to the release key's path, or pass --unsigned")
                key = load_key(kp)
            print(json.dumps(build(a.model_dir, a.out_dir, a.name, a.chunk_size, a.origin, key), indent=1))
            return 0
        if a.cmd == "signer":
            sys.stdout.write(signer(*a.unsigned_dirs))
            return 0
        if a.cmd == "import-signed":
            idx = import_signed(a.signed_json, a.unsigned_dir)
            print(json.dumps({"model": idx["model"], "packages": len(idx["packages"])}))
            return 0
        args = ["seed-manifest", "verify", *a.manifests]
        for key in a.key:
            args += ["--key", key]
        args += ["--model-dir", a.model_dir] if a.model_dir else []
        r = expertd(args)
    except (SeedReleaseError, OSError, ValueError, KeyError) as e:
        print(f"seed_release: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(r.stdout.decode())
    sys.stderr.write(r.stderr.decode())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
