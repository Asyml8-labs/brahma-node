#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Install a Brahma node on this machine (Apple Silicon macOS, or Linux on x86_64 or arm64; no GPU needed).
#
#   ./install.sh                         from a checkout of the repository
#   ./install.sh --model NAME            another library model; default is minicpm5-15b (10.5 GB download),
#                                        or marco-nano (8.9 GB) with under 16 GB of memory
#   ./install.sh --local-only            this machine only: no LAN port, no automatic LAN mesh (the default is
#                                        to listen on the LAN, so Brahma machines on it form one mesh)
#   ./install.sh --no-service            install the CLI only; run with: brahma run
#   ./install.sh --editable              developer install: the node runs this checkout's code
#   ./install.sh --upgrade               steps 1 to 3 only: new code into an installed node, its model, config and
#                                        service left alone (what the node's automatic update runs; restart after)
#   ./install.sh --report                tell asyml8.com this install worked (opt-in; also BRAHMA_REPORT_INSTALL=1):
#                                        sends a random install id, OS, CPU type, model preset, Brahma version
#                                        and timezone name (not with BRAHMA_GEO=off). Never your IP-derived location, files or prompts.
#   ./install.sh --invite CODE           the invite code from your beta approval email: sends the same report,
#                                        with the code, so the Brahma team can see you got set up
#
# What it does, all inside ~/.brahma (nothing system-wide, no sudo):
#   1. installs uv (a pinned, checksum-verified version) if missing, and a Python 3.12 virtualenv at ~/.brahma/venv
#   2. installs Brahma and its dependencies into that virtualenv, hash-checked against requirements-voice.lock
#      (requirements.lock plus the voice packages; requirements-intel-mac-voice.lock on an Intel Mac),
#      and builds its Rust data plane (brahma-expertd and the native module), with a pinned,
#      checksum-verified Rust in ~/.brahma if needed
#   3. links the `mybrahma` command into ~/.local/bin, also as `brahma`
#   4. downloads the model from the Brahma model library if it is not here yet
#   5. writes ~/.brahma/config.json and starts the node as a login service (launchd / systemd --user)
set -euo pipefail

# Apple silicon builds everything native arm64. A Rosetta terminal reports x86_64 to uname, cargo and
# cc, so the script runs itself again as arm64 first.
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] && [ "$(uname -m)" != arm64 ]; then
  exec arch -arm64 /bin/bash "$0" "$@"
fi

MODEL="" LAN="" SERVICE=1 UPGRADE="" EDIT="" REPORT="${BRAHMA_REPORT_INSTALL:-}" INVITE="${BRAHMA_INVITE:-}" SRC="$(cd "$(dirname "$0")" && pwd)"
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --lan) LAN="--lan"; shift ;;                    # the default now; kept for old scripts
    --local-only) LAN="--local-only"; shift ;;
    --no-service) SERVICE=0; shift ;;
    --upgrade) UPGRADE=1; shift ;;
    --editable) EDIT="-e"; shift ;;
    --source) SRC="$2"; shift 2 ;;
    --report) REPORT=1; shift ;;
    --invite) INVITE="$2"; REPORT=1; shift 2 ;;
    -h|--help) sed -n 3,27p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

BRAHMA_HOME="${BRAHMA_HOME:-$HOME/.brahma}"
say() { printf '\033[1;33m==>\033[0m %s\n' "$*"; }

case "$(uname -s)" in Darwin|Linux) ;; *) echo "Brahma nodes run on macOS and Linux."; exit 1 ;; esac

# What the install needs from the system, checked before anything is downloaded: curl, and a C compiler
# and linker (Rust links the data plane with `cc`; a fresh Ubuntu, Debian or Fedora has none). Without
# sudo the script can't install them, so it names the one command that does and stops.
missing_tools() {
  command -v curl >/dev/null 2>&1 || printf ' curl'
  if [ "$(uname -s)" = Darwin ]; then
    xcode-select -p >/dev/null 2>&1 || printf ' xcode-cli'
  else
    command -v cc >/dev/null 2>&1 || printf ' cc'
  fi
}
system_install_hint() {
  local sudo="sudo "
  [ "$(id -u)" = 0 ] && sudo=""                       # root (a container) has no sudo, and needs none
  if [ "$(uname -s)" = Darwin ]; then echo "xcode-select --install"
  elif command -v apt-get >/dev/null 2>&1; then echo "${sudo}apt-get update && ${sudo}apt-get install -y curl build-essential"
  elif command -v dnf >/dev/null 2>&1; then echo "${sudo}dnf install -y curl gcc"
  elif command -v pacman >/dev/null 2>&1; then echo "${sudo}pacman -S --needed curl base-devel"
  elif command -v zypper >/dev/null 2>&1; then echo "${sudo}zypper install -y curl gcc"
  elif command -v apk >/dev/null 2>&1; then echo "${sudo}apk add curl build-base"
  else echo "install curl and a C compiler (gcc or clang) with your package manager"; fi
}
MISSING="$(missing_tools)"
if [ -n "$MISSING" ]; then
  echo "Brahma needs a few system tools first (missing:$MISSING). Run this, then ./install.sh again:"
  echo
  echo "    $(system_install_hint)"
  exit 1
fi
mkdir -p "$BRAHMA_HOME" "$HOME/.local/bin"

sha256_of() { if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1; }

# A pinned uv, its installer checked against the digest of the reviewed copy before it runs. It installs
# into ~/.local/bin and, with UV_NO_MODIFY_PATH, leaves your shell profile alone.
UV_VERSION=0.12.23
UV_INSTALLER_SHA256=b8e6c43099ee9f9a550984d3ad56948457c689e7a99c090b35377234ac241491
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv $UV_VERSION (Python package manager) into ~/.local/bin"
  UV_SH="$(mktemp)"
  trap 'rm -f "$UV_SH"' EXIT
  curl -fsSL "https://astral.sh/uv/$UV_VERSION/install.sh" -o "$UV_SH"
  if [ "$(sha256_of "$UV_SH")" != "$UV_INSTALLER_SHA256" ]; then
    echo "The uv $UV_VERSION installer does not match the expected checksum; not running it."
    echo "Install uv yourself (https://docs.astral.sh/uv/) and run ./install.sh again."
    exit 1
  fi
  UV_NO_MODIFY_PATH=1 sh "$UV_SH"
  export PATH="$HOME/.local/bin:$PATH"
fi

say "Creating Python 3.12 environment in $BRAHMA_HOME/venv"
# On Apple silicon the venv's Python is asked for as arm64 by name: an Intel uv (Rosetta, or an
# Intel Homebrew carried over from an older Mac) would otherwise pick an x86_64 Python, and then
# onnxruntime has no wheel for it and the Rust module is built for x86_64-apple-darwin and fails.
# An x86_64 venv left by such an install is replaced.
VENV_PYTHON=3.12
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
  VENV_PYTHON=cpython-3.12-macos-aarch64-none
  if [ -e "$BRAHMA_HOME/venv/bin/python" ] \
     && [ "$("$BRAHMA_HOME/venv/bin/python" -c 'import platform; print(platform.machine())' 2>/dev/null)" != arm64 ]; then
    say "Replacing the x86_64 Python environment in $BRAHMA_HOME/venv with a native arm64 one"
    rm -rf "$BRAHMA_HOME/venv"
  fi
fi
uv venv --quiet --allow-existing --python "$VENV_PYTHON" "$BRAHMA_HOME/venv"
PY="$BRAHMA_HOME/venv/bin/python"

say "Installing Brahma from $SRC"
EXTRA=()
[ "$(uname -s)" = Linux ] && EXTRA=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
# Every dependency at the version and hash the release was tested with, so a package published
# after the release, or a swapped file on an index, is never installed. requirements-voice.lock is
# requirements.lock plus the `voice` extra (onnxruntime, espeak-ng), so the chat's
# microphone and speaker work on a fresh install. Intel Macs have their own lock: PyPI has no torch for them
# after 2.2.2, so it names Brahma's own wheel (scripts/intel_mac_torch.py), and their last onnxruntime is
# 1.23.2. The venv's Python
# decides, not the shell: a Rosetta terminal reports x86_64 on an Apple Silicon Mac.
LOCK="$SRC/requirements-voice.lock"
[ "$("$PY" -c 'import sys, platform; print(sys.platform + "-" + platform.machine())')" = darwin-x86_64 ] && LOCK="$SRC/requirements-intel-mac-voice.lock"
uv pip install --quiet --python "$PY" --no-deps --require-hashes ${EXTRA[@]+"${EXTRA[@]}"} -r "$LOCK"
# Brahma itself is built without build isolation, with the hash-checked setuptools the lock just
# installed, so the build does not fetch an unpinned setuptools from the index.
# setuptools builds in the directory it is given, writing build/ and brahma_mesh.egg-info there. A checkout
# on an external drive (exFAT or FAT on a Mac) fails that step with "No such file or directory: ...egg-info",
# so a regular install builds from a copy of the package sources inside $BRAHMA_HOME on the local disk.
# An editable install has to point at the checkout itself.
PKG="$SRC"
if [ -z "$EDIT" ]; then
  PKG="$(mktemp -d "$BRAHMA_HOME/brahma-src.XXXXXX")"
  COPYFILE_DISABLE=1 tar -C "$SRC" --exclude '__pycache__' --exclude '._*' --exclude '.DS_Store' \
    -cf - pyproject.toml README.md LICENSE NOTICE brahma | tar -C "$PKG" -xf -
fi
uv pip install --quiet --python "$PY" --no-deps --no-build-isolation --reinstall-package brahma-mesh $EDIT "$PKG"
if [ -z "$EDIT" ]; then rm -rf "$PKG"; fi
# The source offer (brahma/legal.py): the node's "Source" link and GET /source name the commit it runs. A non-editable
# install has no .git to ask, so record the checkout's commit (and whether it had local changes).
"$PY" -m brahma.legal record "$SRC" "$BRAHMA_HOME/source.json" || say "Could not record the source commit; the Source link will point at the repository's main page"
# Brahma's Rust data plane (native/): brahma-expertd, which serves this node's experts to the mesh,
# and brahma._native, which sends this node's expert calls and holds its native kernels. Every
# expert call between machines goes through them, so the install stops if they do not build. Where
# no Rust toolchain is found, a pinned rustup (checksum-verified, like uv above) installs one inside
# $BRAHMA_HOME, without touching your shell profile; the toolchain version is
# native/rust-toolchain.toml's. brahma-expertd is copied into the virtualenv's bin directory, where
# the node looks for it (controlclient.find_binary).
# maturin (the Rust-to-Python wheel builder) is installed hash-checked from native/maturin.lock into a
# throwaway virtualenv, used once and removed.
RUSTUP_VERSION=1.29.3
rustup_sha256() {
  case "$1" in
    aarch64-apple-darwin) echo 63752a1919a3a4793173ec70f8f212621a7ce38ba6a246095984482f4de20f9f ;;
    x86_64-apple-darwin) echo bc107f1fb0228de7fa32413c89c1b305cea9cd256e94b01150cd054128145429 ;;
    aarch64-unknown-linux-gnu) echo 9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282 ;;
    x86_64-unknown-linux-gnu) echo b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55 ;;
  esac
}
install_rust() {
  local triple arch want dir init
  arch="$(uname -m)"; [ "$arch" = arm64 ] && arch=aarch64
  case "$(uname -s)" in Darwin) triple="$arch-apple-darwin" ;; *) triple="$arch-unknown-linux-gnu" ;; esac
  want="$(rustup_sha256 "$triple")"
  [ -n "$want" ] || { echo "    no pinned rustup for $triple"; return 1; }
  dir="$(mktemp -d)"; init="$dir/rustup-init"           # rustup-init acts on the name it runs under
  curl -fsSL "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/$triple/rustup-init" -o "$init" || { rm -rf "$dir"; return 1; }
  if [ "$(sha256_of "$init")" != "$want" ]; then
    echo "    rustup-init $RUSTUP_VERSION does not match the expected checksum; not running it."
    rm -rf "$dir"; return 1
  fi
  chmod +x "$init"
  "$init" -y --quiet --profile minimal --default-toolchain none --no-modify-path
  local rc=$?
  rm -rf "$dir"
  return $rc
}
export RUSTUP_HOME="${RUSTUP_HOME:-$BRAHMA_HOME/rustup}" CARGO_HOME="${CARGO_HOME:-$BRAHMA_HOME/cargo}"
# Apple silicon builds the data plane native arm64. A cargo that is not native -- an Intel
# Homebrew rust carried over from an older Mac, or the rustup a Rosetta terminal's install
# left in $BRAHMA_HOME -- would build x86_64 brahma-expertd and brahma._native into the arm64
# venv. The toolchain this script owns is judged by its rustup binary's architecture (the
# cargo shim may have no toolchain to ask yet) and replaced; a machine's own cargo is asked
# for its host triple, and a non-native one is left alone with a private arm64 rustup
# installed into $BRAHMA_HOME instead.
RUST_CARGO=""
[ -x "$CARGO_HOME/bin/cargo" ] && RUST_CARGO="$CARGO_HOME/bin/cargo"
[ -z "$RUST_CARGO" ] && command -v cargo >/dev/null 2>&1 && RUST_CARGO="$(command -v cargo)"
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] && [ -n "$RUST_CARGO" ]; then
  RUST_NATIVE=0
  if [ "$RUST_CARGO" = "$CARGO_HOME/bin/cargo" ]; then
    file -b "$RUSTUP_HOME/bin/rustup" 2>/dev/null | grep -q arm64 && RUST_NATIVE=1   # -b: the type, not the path
  else
    "$RUST_CARGO" -vV 2>/dev/null | grep -q "^host: aarch64-apple-darwin$" && RUST_NATIVE=1
  fi
  if [ "$RUST_NATIVE" = 0 ]; then
    if [ "$RUST_CARGO" = "$CARGO_HOME/bin/cargo" ] && [ "$CARGO_HOME" = "$BRAHMA_HOME/cargo" ] \
       && [ "$RUSTUP_HOME" = "$BRAHMA_HOME/rustup" ]; then
      say "Replacing the x86_64 Rust toolchain in $BRAHMA_HOME with a native arm64 one"
      rm -rf "$RUSTUP_HOME" "$CARGO_HOME"
    else
      say "The Rust toolchain on this Mac is not native arm64; installing a private one in $BRAHMA_HOME"
      export RUSTUP_HOME="$BRAHMA_HOME/rustup" CARGO_HOME="$BRAHMA_HOME/cargo"
    fi
    RUST_CARGO=""
  fi
fi
if [ -z "$RUST_CARGO" ]; then
  say "Installing Rust (rustup $RUSTUP_VERSION, checksum-verified) into $BRAHMA_HOME for the data plane"
  install_rust || { echo "Rust did not install, and Brahma's data plane needs it. Install Rust (https://rustup.rs) and run ./install.sh again."; exit 1; }
fi
[ -x "$CARGO_HOME/bin/cargo" ] && export PATH="$CARGO_HOME/bin:$PATH"
say "Building Brahma's Rust data plane"
(cd "$SRC/native" && cargo build --quiet --release -p brahma-dataplane --bin brahma-expertd) \
  || { echo "brahma-expertd did not build (see the cargo output above)."; exit 1; }
install -m 0755 "${CARGO_TARGET_DIR:-$SRC/native/target}/release/brahma-expertd" "$BRAHMA_HOME/venv/bin/brahma-expertd"
WHEELS="$(mktemp -d)"
uv venv --quiet --python "$PY" "$WHEELS/maturin-venv" \
  && uv pip install --quiet --python "$WHEELS/maturin-venv/bin/python" --require-hashes -r "$SRC/native/maturin.lock" \
  && (cd "$SRC/native" && PYO3_PYTHON="$PY" "$WHEELS/maturin-venv/bin/maturin" build --quiet \
     --release -m "$SRC/native/py/Cargo.toml" -i "$PY" -o "$WHEELS") \
  && uv pip install --quiet --python "$PY" --no-deps --reinstall "$WHEELS"/brahma_native-*.whl \
  || { rm -rf "$WHEELS"; echo "brahma._native did not build (see the cargo output above)."; exit 1; }
if [ -n "$EDIT" ]; then
  # an editable install imports brahma from $SRC, so the module goes next to it there
  "$PY" -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [z.extract(n, sys.argv[2]) for n in z.namelist() if n.startswith('brahma/_native')]" \
    "$(ls "$WHEELS"/brahma_native-*.whl | head -1)" "$SRC"
fi
rm -rf "$WHEELS"
"$PY" -I -c "from brahma import _native; ok, msg = _native.self_check(); print('    native kernels:', msg)" || true
# `mybrahma` is the command pip installs; `brahma` is the name the help texts and docs still give
for name in mybrahma brahma; do ln -sf "$BRAHMA_HOME/venv/bin/mybrahma" "$HOME/.local/bin/$name"; done
if [ -n "$UPGRADE" ]; then
  say "Upgraded to $("$PY" -c 'from brahma import version; print(version.__version__)'). Restart the node: brahma service restart"
  exit 0
fi

MODEL="${MODEL:-$("$PY" -c 'from brahma.cli import default_model; print(default_model())')}"
say "Checking the model ($MODEL)"
# The node's model lives in ~/.brahma/models: a login service may not read ~/Documents (macOS privacy).
# A converted copy in the checkout is cloned there (APFS/reflink clones are instant and share disk blocks);
# otherwise the converted model is downloaded from the Brahma model library.
DIR=$("$PY" -c 'import sys; from brahma.cli import PRESETS; print(PRESETS.get(sys.argv[1], {}).get("dir", ""))' "$MODEL")
if [ -n "$DIR" ] && [ ! -f "$BRAHMA_HOME/models/$DIR/arch.json" ]; then
  if [ -f "$SRC/models/converted/$DIR/arch.json" ]; then
    say "Cloning the converted model from the checkout"
    mkdir -p "$BRAHMA_HOME/models"
    if [ "$(uname -s)" = Darwin ]; then cp -c -R "$SRC/models/converted/$DIR" "$BRAHMA_HOME/models/";
    else cp -R --reflink=auto "$SRC/models/converted/$DIR" "$BRAHMA_HOME/models/"; fi
  else
    say "Downloading $MODEL from the Brahma model library (a few minutes)"
    "$BRAHMA_HOME/venv/bin/mybrahma" models add "$MODEL"
  fi
fi

(cd "$BRAHMA_HOME" && "$BRAHMA_HOME/venv/bin/mybrahma" init --model "$MODEL" $LAN)

if [ "$SERVICE" = 1 ]; then
  "$BRAHMA_HOME/venv/bin/mybrahma" service install
  say "Waiting for the node to start (it profiles this machine first)"
  for _ in $(seq 1 90); do
    "$BRAHMA_HOME/venv/bin/mybrahma" status >/dev/null 2>&1 && break
    sleep 2
  done
  "$BRAHMA_HOME/venv/bin/mybrahma" status || true
fi

# Opt-in install report (supabase/analytics.sql, public.record_install). Only with --report.
REPORT_URL="https://objcclsdpubwjwmkltsr.supabase.co/rest/v1/rpc/record_install"
REPORT_KEY="sb_publishable_CENphzjLZjXgnANvi3qr1Q_jQo4VIpy"
if [ "$REPORT" = 1 ]; then
  EVENT=install
  if [ -f "$BRAHMA_HOME/install_id" ]; then EVENT=upgrade; else "$PY" -c "import uuid; print(uuid.uuid4())" > "$BRAHMA_HOME/install_id"; fi
  BODY=$("$PY" - "$EVENT" "$MODEL" "$(cat "$BRAHMA_HOME/install_id")" "$INVITE" <<'PYEOF'
import json, platform, sys
from brahma import version
from brahma.netmap import shared_timezone
event, model, iid, invite = sys.argv[1:5]
p = {"install_id": iid, "event": event, "os": platform.system(), "arch": platform.machine(),
     "model": model, "version": version.__version__, "tz": shared_timezone() or ""}
if invite.strip():
    p["invite"] = invite.strip()[:32]
print(json.dumps({"p": p}))
PYEOF
)
  say "Reporting this install to asyml8.com: $BODY"
  curl -fsS -m 6 -X POST "$REPORT_URL" -H "apikey: $REPORT_KEY" -H "Content-Type: application/json" -d "$BODY" >/dev/null 2>&1 \
    && say "Thanks: install reported." || say "Couldn't report the install (offline?); nothing else was affected."
fi

case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) say "Add ~/.local/bin to your PATH to use the brahma command." ;; esac
say "Done. Chat: brahma open    Explorer: brahma open explore    Help: brahma --help"
