# SPDX-License-Identifier: AGPL-3.0-only
"""brahma: install and run a Brahma node on this machine (real hardware, no emulation).

  brahma init [--model minicpm5-15b|PATH] [--lan] [--cache-pct 25]     write ~/.brahma/config.json
  brahma run                                                          run the node in the foreground
  brahma service install | uninstall | restart                        launchd (macOS) / systemd --user (Linux)
  brahma start | stop                                                 start or stop the installed service
  brahma status                                                       what this node is and what it hosts
  brahma open [chat|explore|graph|viz|network|operator|connectors|settings]   open a page in the browser
  brahma models [add NAME]                                            list models, or download one from the library
  brahma models rebalance NAME --text PATH...                         a copy whose router spreads tokens more evenly
                                                                      (add vision|audio: chat attachments;
                                                                       add camera: the chat's live camera;
                                                                       add vision-perception: the same, with finding
                                                                       things by name and distance;
                                                                       add stt|tts|vad|sounds|pocket: voice, docs/voice.md;
                                                                       add image|video|music: generation models,
                                                                       docs/generation.md)
  brahma models personalize NAME [--text PATH...]                     a smaller copy fitted to your own chats
  brahma generate image|video|speech|music PROMPT [--out F]           make a picture, clip or sound on this node
  brahma senses [status|build|test-mic|say TEXT]                      voice: hearing and speaking on this machine
  brahma senses eyes doctor|look|watch                                camera and vision models (docs/vision.md)
  brahma capabilities [list] | enable REF | disable REF               in-the-box features on this machine, such as
                                                                      Brahma Perception (perception, perception.vision,
                                                                      perception.hearing); docs/capabilities.md
  brahma join KEY                                                     join another node's mesh (same LAN)
  brahma join --public [--seed KEY@IP:PORT]                           also join the public pool (P2, opt-in)
  brahma key                                                          print this mesh's join key
  brahma id                                                           print this node's public key
  brahma peer add ADDR KEY | list | remove KEY                   allowlist peers outside the LAN
                                                                      (ADDR may be relay:KEY@IP:PORT, P2)
  brahma peer add ... --trusted | peer trust KEY | peer untrust KEY  peers that may see private requests
  brahma logs                                                         tail the node log
  brahma update                                                       installed version, and how to update
  brahma --version                                                    software and Brahma protocol version
  brahma release sign|verify DIR | trust KEY                          a model's signed expert digests (verify.py;
                                                                      software releases: scripts/release.py)
  brahma device pair [--name N] [--host H] [--port P]                 pair a phone or tablet: prints its link (a secret)
  brahma device list | revoke ID                                      your account's devices and the attached ones;
                                                                      stop an attached one from attaching
  brahma get-key [EMAIL]                                              get an activation key by email
  brahma activate KEY [--url U] [--name N] [--contribute]             activate this node with a Mybrahma key
  brahma pair LINK [--url U] [--name N]                               add this node to your account from another device
  brahma device add                                                   a pairing link and QR code for a new device
  brahma device unpair NAME|ID | evict NAME|ID                        remove a device from your account (evict: lost
                                                                      or stolen; replaces the LAN mesh key)
  brahma device run [LINK] [--budget-mb N]                            be a device: serve experts for a parent
                                                                      (docs/attach-protocol.md)

A node profiles its own CPU, disk and RAM at start (tier "auto"), so the same command
sizes itself on a MacBook, a Pi or a cloud instance. The first node on a network is the
coordinator of its mesh; other machines join with `brahma join <key>`. The key signs
discovery beacons (HMAC), so nodes of other meshes on the same network are ignored. It
also derives the private CA for the LAN port's mutual TLS (brahma/meshtls.py), so only
machines that hold the key can call a node's LAN port, and traffic on that port is
encrypted (beacons are signed, not encrypted). Anyone with the key is a full member of
the mesh.

Each node also has an Ed25519 identity (node.key, made at init). Machines that are not on
the same LAN join through allowlisted keys: `brahma peer add host:port KEY` on both sides
opens a TLS federation port pinned to those keys (docs/federation.md, P1).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from . import attachment_models, config, identity, ports, usage, version
from . import catalog, osplat
from .nodename import device_id, title
from .privatefile import brahma_home

HOME = brahma_home()
CONFIG = os.path.join(HOME, "config.json")
LABEL = "ai.brahma.node"
MESH_MCAST_PORT = 47100                        # installed meshes; the simulation uses 45007
FEDERATION_PORT = 47102                        # TLS port for allowlisted internet peers
DEVICES_PORT = 47180                           # attach endpoint for paired phones and tablets

# ram_gb is the whole model's working set, which a mesh shares out. "ollama" names the Ollama library
# model built from the same checkpoint, for side-by-side runs (bench/aws/ollama_bench.py).
# "revision" pins the Hugging Face commit `brahma models add` downloads, so the weights can't change
# under us (as attachment_models.py); move it deliberately, to a commit you have checked.
# The model every node starts on: a new install, and every device that links to a mesh.
# Another model is picked in Settings > Default model or the chat's picker.
DEFAULT_MODEL = "minicpm5-15b"
SMALL_MODEL = "marco-nano"             # instead, where DEFAULT_MODEL would run past the memory (default_model)

PRESETS = {
    # minicpm5_moe, Apache-2.0: 15B parameters, 2.5B used per token. The library's copy has Q4_K experts, 10.5 GB in
    # all; ram_gb is the node's peak on Linux, its dense weights at Q8_0
    "minicpm5-15b": {"hub": "openbmb/MiniCPM5-15B-A2.5B", "dir": "minicpm5-15b-a2.5b", "ram_gb": 12, "license": "Apache-2.0",
                     "revision": "060a32668a2363f99451509bac436c103e7c5268"},
    # qwen3_moe, Apache-2.0: 8B parameters, 0.6B used per token (232 experts x 28 layers, 8 a token). The
    # library's copy has Q8_0 experts, 8.9 GB in all, run from the mapped files; ram_gb adds the node's own memory
    "marco-nano": {"hub": "ATH-MaaS/Marco-Nano-Instruct", "dir": "marco-nano-8b", "ram_gb": 10, "license": "Apache-2.0",
                   "revision": "4ff10d07e506d5d492a70b1d3be1a4e2ee6a1823"},
    "ergo": catalog.ERGO_PRESET,
    "granite": {"hub": "ibm-granite/granite-3.1-1b-a400m-instruct", "dir": "granite-1b", "ram_gb": 4,
                "revision": "0da7a48b0276d500ce5922fd2b33944091fc6c09"},
    "qwen": {"hub": "Qwen/Qwen1.5-MoE-A2.7B-Chat", "dir": "qwen1.5-moe-a2.7b-chat", "ram_gb": 20,
             "revision": "ec052fda178e241c7c443468d2fa1db6618996be"},
    # qwen3_moe, Apache-2.0; the library's copy has Q4_K experts, about 19.5 GB in all, as qwen3's does
    "qwen3-coder-30b": {"hub": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "dir": "qwen3-coder-30b-a3b", "ram_gb": 21,
                        "revision": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"},
    "granite3b": {"hub": "ibm-granite/granite-3.1-3b-a800m-instruct", "dir": "granite-3b", "ram_gb": 14,
                  "ollama": "granite3.1-moe:3b", "revision": "a02780686e08a03fe0d2679a293b5c74a90efa89"},
    "qwen3": {"hub": "Qwen/Qwen3-30B-A3B", "dir": "qwen3-30b-a3b", "ram_gb": 21, "ollama": "qwen3:30b-a3b",
              "revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"},
    "qwen3-235b": {"hub": "Qwen/Qwen3-235B-A22B", "dir": "qwen3-235b-a22b", "ram_gb": 140, "disk_gb": 135, "ollama": "qwen3:235b",
                   "revision": "8efa61729e24bd65b1d152b5ab5409052aa80e65"},
    # the largest qwen3_moe checkpoint (160 experts x 62 layers): 960 GB converted, run on 13 hosts in AWS round 7
    "qwen3-coder-480b": {"hub": "Qwen/Qwen3-Coder-480B-A35B-Instruct", "dir": "qwen3-coder-480b-a35b", "ram_gb": 600,
                         "revision": "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069"},
    # qwen4_moe, Apache-2.0, reads pictures. The library's copy: Q4_K experts 18.1 GB, an n-gram table of 14.1 GB read
    # from its mapped file, dense and vision weights 6.5 GB (dense_gb: at the default FP32, which stays in RAM).
    # ram_gb is the peak on a 48 GB M4 Pro
    "qwen4-35b": {"hub": "Qwen/Qwen4-35B-A3B", "dir": "qwen4-35b-a3b", "ram_gb": 37, "disk_gb": 39, "license": "Apache-2.0", "dense_gb": 13,
                  "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8"},
    # qwen3_5_moe (Gated DeltaNet hybrid, 256 experts); ram_gb is the converted FP16 export's size (69 GB),
    # not a measured run. From #296, which also adds Qwen3.8-Flash-Next and DeepSeek-V4-Flash (not here)
    "qwen3.6-35b": {"hub": "Qwen/Qwen3.6-35B-A3B", "dir": "qwen3.6-35b-a3b", "ram_gb": 70,
                    "revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7"},
    # deepseek_v41, MIT; FP8 dense and FP4 experts widened on conversion (FP32 dense, FP16 experts).
    # ram_gb is the converted export: 15,360 experts 1,087 GB + engram 203 GB + dense 33 GB. Converted
    # 22 Dec 2026 with no value changed by the cast (manifest: inexact 0, nonfinite 0); not yet run on a mesh
    "deepseek-v4.1-flash": {"hub": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "dir": "deepseek-v4.1-flash", "ram_gb": 1330,
                            "revision": "1589ebaad349c28fa53ee02584ff0b48c1728522"},
}


def default_model(ram: float | None = None) -> str:
    """The preset a new node starts on with this much memory, by default this machine's (the desktop app picks
    the same way, models.rs starter)."""
    from .models_api import RAM_SHARE
    return DEFAULT_MODEL if PRESETS[DEFAULT_MODEL]["ram_gb"] <= (ram_gb() if ram is None else ram) * RAM_SHARE else SMALL_MODEL


def _require_safetensors(model_dir: str) -> None:
    from . import weights
    try:
        weights.require_current(model_dir)
    except weights.WeightsError as e:
        sys.exit(str(e))


def _current(model_dir: str) -> bool:
    """Whether this release reads the model's weights (an older one's are downloaded again)."""
    from . import weights
    try:
        weights.require_current(model_dir)
    except weights.WeightsError:
        return False
    return True


def fetch_export(src: str, out: str) -> str:
    """Copy an already-converted model (arch.json, dense.safetensors, experts/) into `out`, from an
    s3:// prefix (through the AWS CLI and its credentials) or a local directory, instead of
    downloading it from the Brahma model library (library.py). Weights are safetensors (weights.py), so a
    copy can't run code; it still has to be a complete export. An export from before safetensors
    (dense.pt, experts/*.pt) is refused. Nothing in `out` changes until the whole export is here and
    passes; an interrupted S3 fetch carries on where it stopped when run again."""
    from . import weights
    out = os.path.abspath(out)
    stage = os.path.join(out, ".fetch")            # inside `out`: the same disk, when that is a link to another one
    if src.startswith("s3://"):
        aws = shutil.which("aws")
        if not aws:
            sys.exit("Fetching from S3 needs the AWS CLI (aws) on PATH, signed in to an account that can read it.")
        os.makedirs(stage, exist_ok=True)
        # --delete: what an earlier fetch from somewhere else left here is not part of this export
        subprocess.run([aws, "s3", "sync", "--only-show-errors", "--delete", src.rstrip("/") + "/", stage], check=True)
        have = stage
    elif os.path.isdir(src):
        have = os.path.abspath(src)
    else:
        sys.exit(f"{src}: not an s3:// prefix or a directory")
    missing = [f for f in ("arch.json", "experts", weights.DENSE_FILE) if not os.path.exists(os.path.join(have, f))]
    try:
        _require_safetensors(have)
        if missing:
            sys.exit(f"{src} is not a complete Brahma export (missing {', '.join(missing)}); {out} is unchanged")
    except SystemExit as e:
        if have == stage:
            shutil.rmtree(stage)
        sys.exit(str(e).replace(stage, src))
    if have == stage:
        for d, _, files in os.walk(stage):
            to = os.path.join(out, os.path.relpath(d, stage))
            os.makedirs(to, exist_ok=True)
            for n in files:
                os.replace(os.path.join(d, n), os.path.join(to, n))
        shutil.rmtree(stage)
    elif have != out:
        shutil.copytree(have, out, dirs_exist_ok=True)
    _require_safetensors(out)                      # and with what `out` already held
    return out


# config.json keys passed to the node for generation (docs/generation.md)
GENERATE_KEYS = ("generate_service", "generate_device", "generate_concurrency", "generate_timeout_s",
                 "generate_idle_unload_s", "generate_threads", "image_max_px", "image_max_steps", "video_max_px",
                 "video_max_frames", "video_max_steps", "audio_max_s")


# -- config --------------------------------------------------------------------------

def load_config() -> dict:
    if not os.path.exists(CONFIG):
        sys.exit("No node configured. Run: brahma init")
    with open(CONFIG) as f:
        return json.load(f)


def save_config(cfg: dict) -> None:
    from .privatefile import write_private
    os.makedirs(HOME, exist_ok=True)
    write_private(CONFIG, json.dumps(cfg, indent=2))     # holds the mesh key: 0600 from the first byte


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))     # no packet is sent; picks the outbound interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ram_gb() -> float:
    from .profiler import ram_gb as r
    return r()


def _default_cache_mb(ram: float) -> int:
    return int(ram * 1024 * 25 / 100)


def find_model(name: str) -> str | None:
    if os.path.isdir(name) and os.path.exists(os.path.join(name, "arch.json")):
        return os.path.abspath(name)
    p = PRESETS.get(name)
    if not p:
        return None
    for root in (os.path.join(HOME, "models"), os.path.join(os.getcwd(), "models", "converted")):
        d = os.path.join(root, p["dir"])
        if os.path.exists(os.path.join(d, "arch.json")):
            return d
    return None


def lan_address_is_public(host: str) -> bool:
    """True for a globally routable address (a VPS's interface), False for private/LAN ones."""
    import ipaddress
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return False


# -- commands ------------------------------------------------------------------------

def cmd_init(a) -> None:
    old = load_config() if os.path.exists(CONFIG) else {}
    # Re-running init changes only the flags given; everything else keeps its configured value.
    def pick(name, key, default):
        v = getattr(a, name, None)
        return v if v is not None else old.get(key, default)
    a.model = getattr(a, "model", None) or old.get("model_dir") or default_model()
    # New nodes listen on the LAN so meshes form by themselves (lanmesh.rs in brahma-expertd); a config written
    # before that keeps its setting, and --local-only keeps a node to this machine.
    a.lan = pick("lan", "lan", True)
    a.port, a.dashboard_port = pick("port", "port", 47101), pick("dashboard_port", "dashboard_port", 8077)
    a.model_graph = pick("model_graph", "model_graph", "facts")
    if a.key and a.key != old.get("mesh_key") and not getattr(a, "allow_weak_key", False):
        from . import meshtls
        try:                                       # a typed-in key stands in for the mesh CA's key
            meshtls.check_custom_key(a.key)
        except ValueError as e:
            sys.exit(str(e))
    model = find_model(a.model)
    if not model:
        sys.exit(f"Model {a.model!r} not found. Convert it first: brahma models add {a.model}")
    ram = ram_gb()
    host = lan_ip() if a.lan else "127.0.0.1"
    ident = identity.load_or_create(HOME)
    # P2: a seed is a public node, so --seed-node turns public on; --private turns both off.
    seed_node = bool(pick("seed_node", "seed_node", False)) and getattr(a, "public", None) is not False
    public = bool(pick("public", "public", False)) or seed_node
    # The LAN port answers only callers holding the mesh key (mutual TLS, brahma/meshtls.py), but it
    # is still not meant for the internet: a
    # public node opens only its federation (and relay) port there, so with --lan it binds the LAN
    # interface's own address, never 0.0.0.0, and refuses when that address is itself public.
    bind_host = "0.0.0.0" if a.lan else "127.0.0.1"
    if a.lan and lan_address_is_public(host):
        if public:
            sys.exit(f"This machine's LAN address {host} is a public internet address: with --public, "
                     "the LAN port (meant for your own network only) would be open to the internet. "
                     "Run the public node without --lan (reach other machines as allowlisted peers: "
                     "brahma peer add), or on a private network.")
        print(f"This machine's address {host} is a public internet address, so the LAN port stays on "
              "127.0.0.1. Reach other machines as allowlisted peers (brahma peer add): the federation "
              "port is the one that faces the internet.", file=sys.stderr)
        bind_host = "127.0.0.1"
    elif a.lan and public:
        bind_host = host
    from . import meshtls
    cfg = {
        # Older configs keep their machine-derived id (data dirs are named by it); new ones use the key's.
        "node_id": old.get("node_id") or ident.ring_id, "key": ident.key,
        "mesh_key": a.key or old.get("mesh_key") or meshtls.new_mesh_key(),
        "coordinator": not a.key if a.key is not None else old.get("coordinator", True),
        "host": host, "bind_host": bind_host,
        "port": a.port, "dashboard_port": a.dashboard_port,
        # Per model: cached expert files and the graph share ids across models (L0.E0 ...).
        "model_dir": model, "data_dir": os.path.join(HOME, "data", os.path.basename(model.rstrip("/"))),
        "cache_mb": int(ram * 1024 * a.cache_pct / 100) if getattr(a, "cache_pct", None) is not None
                    else old.get("cache_mb", _default_cache_mb(ram)),
        "model_graph": a.model_graph, "lan": bool(a.lan), "ram_gb": round(ram, 1),
        "lan_auto": old.get("lan_auto", "on"), "lan_hidden": bool(old.get("lan_hidden")),
        "federation_port": getattr(a, "federation_port", None) or old.get("federation_port", FEDERATION_PORT),
        "public_host": getattr(a, "public_host", None) or old.get("public_host"),
        "zone": getattr(a, "zone", None) or old.get("zone"),
        "peers": old.get("peers", {}),
        # Federation P2 (opt-in): the public pool, seeds, relays. Off keeps a private mesh as before.
        "public": public,
        "seeds": getattr(a, "seed", None) or old.get("seeds", []),
        "seed_node": seed_node,
        "relay_port": pick("relay_port", "relay_port", 0),
        "relay_via": getattr(a, "relay_via", None) or old.get("relay_via", []),
        "motherships": getattr(a, "mothership", None) or old.get("motherships", []),
    }
    cfg.update({k: old[k] for k, _ in PERF_FLAGS if k in old})      # performance options are kept
    # Paired phones and tablets: brahma device pair turned these on; a re-init must not turn them off.
    cfg.update({k: old[k] for k in ("devices_port", "devices_bind") if old.get(k)})
    if "beacon_peers" in old:               # brahma lan peer add/remove: kept by a re-init or a brahma join, [] too
        cfg["beacon_peers"] = list(old["beacon_peers"])
    if not auto_update(old):                         # the owner turned automatic updates off: keep it off
        cfg["auto_update"] = False
    if "usage_stats" in old:                                       # `brahma telemetry off` outlives a re-init
        cfg["usage_stats"] = old["usage_stats"]
    save_config(cfg)
    print(f"Configured node {cfg['node_id']} on {host}:{cfg['port']} "
          f"({'LAN' if a.lan else 'this machine only'}), model {os.path.basename(model)}, "
          f"expert cache up to {cfg['cache_mb'] / 1024:.1f} GB of {ram:.0f} GB RAM.")
    print(f"Config: {CONFIG}\nNext: brahma service install   (or brahma run)")


def auto_update(cfg: dict) -> bool:
    """Whether config.json leaves automatic updates on (updater.py). Anything but true or false is
    refused: a guess such as "off" must not leave a node updating itself."""
    v = cfg.get("auto_update", True)
    if not isinstance(v, bool):
        raise SystemExit(f"config.json: auto_update must be true or false, not {v!r}")
    return v


def node_argv(cfg: dict) -> list[str]:
    # A LAN node's address is looked up at each start: the one brahma init saw goes stale when DHCP or a
    # new Wi-Fi network moves the machine, and multicast on an address the machine no longer has fails
    # (EADDRNOTAVAIL), so the service would restart forever. A bind to that address (a public node's LAN
    # port) follows it, and stays on 127.0.0.1 when the new address is a public one, as brahma init does.
    host = lan_ip() if cfg.get("lan") else cfg["host"]
    bind_host = cfg["bind_host"]
    if bind_host == cfg["host"] != host:
        bind_host = "127.0.0.1" if lan_address_is_public(host) else host
    argv = ["--node-id", str(cfg["node_id"]), "--host", host, "--bind-host", bind_host,
            "--port", str(cfg["port"]), "--tier", "auto", "--no-emulate", "--board", "1",
            "--data-dir", cfg["data_dir"], "--dashboard-port", str(cfg["dashboard_port"]),
            "--model-dir", cfg["model_dir"], "--max-cache-mb", str(cfg["cache_mb"]),
            "--expert-ram-mb", str(cfg["cache_mb"]), "--assign-after", "1",
            "--model-graph", cfg.get("model_graph", "facts"), "--model-graph-quiet",
            str(cfg.get("model_graph_quiet_s", 45)),
            "--placement", "board" if _federated(cfg) else "ring"]     # zone-aware once peers are far away
    # A machine that joined another's mesh keeps its own chat and Settings (127.0.0.1): the app's window is them
    argv.append("--coordinator" if cfg.get("coordinator", True) else "--member-ui")
    # The node key and config.json: federation, the Mybrahma agent (heartbeat, certificate renewal) and
    # automatic LAN meshes need them.
    argv += ["--identity-home", HOME]
    if _federated(cfg):
        argv += ["--federation-port", str(cfg.get("federation_port", FEDERATION_PORT))]
        if not (cfg.get("public") or cfg.get("relay_port")):    # those add it in _p2_argv
            # TLS, key-bound and session-gated: the port allowlisted peers dial, whatever the LAN port binds
            argv += ["--federation-bind", "0.0.0.0"]
        argv += ["--public-host", cfg["public_host"]] if cfg.get("public_host") else []
    # The beacon port goes on the command line: brahma.config reads BRAHMA_MCAST_PORT when it is first
    # imported, which under the console script is before cmd_run sets it.
    argv += ["--mcast-port", str(MESH_MCAST_PORT)]
    # A node kept to this machine (--local-only) is told the LAN mesh is off too, not only kept off by its bind address
    argv += ["--lan-auto", "on" if cfg.get("lan") and cfg.get("lan_auto") != "off" else "off"]
    argv += ["--lan-hidden", "on"] if cfg.get("lan_hidden") else []
    argv += ["--lan-pair-port", str(cfg["lan_pair_port"])] if cfg.get("lan_pair_port") else []
    for p in cfg.get("beacon_peers") or []:          # brahma lan peer add: hellos and beacons by unicast too
        argv += ["--beacon-peer", str(p)]
    argv += ["--zone", cfg["zone"]] if cfg.get("zone") else []     # LAN members use it too (replica zones)
    argv += _p2_argv(cfg)
    for d in cfg.get("extra_models") or []:          # multimodel.py: more models beside model_dir
        argv += ["--extra-model", str(d)]
    if cfg.get("fallback_model"):                    # loadfallback.py: where busy chats go
        argv += ["--fallback-model", str(cfg["fallback_model"])]
    if not auto_update(cfg):                         # updater.py: on unless config.json says false
        argv += ["--auto-update", "off"]
    for k in cfg.get("release_keys") or []:          # pinned signers apply on every node, federated or not
        argv += ["--release-key", k]
    for m in cfg.get("motherships", []):
        argv += ["--mothership", m]
    for v in cfg.get("verify", []):                 # e.g. ["public_rate=0.05"] (verify.Policy)
        argv += ["--verify", v]
    argv += _receipts_argv(cfg)
    for k in ("privacy_default", "trusted_edge_layers", "max_operator_share",     # privacy.py, optional
              *GENERATE_KEYS):                                                 # generate
        if k in cfg:
            argv += ["--" + k.replace("_", "-"), str(cfg[k])]
    for key, flag in PERF_FLAGS:            # performance options: passed only when set in config.json
        if key in cfg:
            argv += [flag, perf_value(key, cfg[key])]
    if cfg.get("devices_port"):             # brahma device pair turns it on (docs/attach-protocol.md)
        argv += ["--devices-port", str(int(cfg["devices_port"]))]
    for key in ("devices_tls_port", "node_api", "node_domain"):            # node HTTPS names (docs/node-https.md)
        if cfg.get(key) is not None:                                       # an empty node_api turns them off
            argv += ["--" + key.replace("_", "-"), str(cfg[key])]
    return argv


def _federated(cfg: dict) -> bool:
    """The federation port opens for allowlisted peers, the public pool, or relays."""
    return bool(cfg.get("peers") or cfg.get("public") or cfg.get("relay_via") or cfg.get("relay_port"))


def _p2_argv(cfg: dict) -> list[str]:
    """Federation P2 flags. A public node opens only its federation (and relay) port to the
    internet: the LAN port keeps its own bind address (127.0.0.1 unless --lan)."""
    argv = []
    if cfg.get("public"):
        argv += ["--public", "--federation-bind", "0.0.0.0"]
        argv += ["--seed-node"] if cfg.get("seed_node") else []
        for s in cfg.get("seeds", []):
            argv += ["--seed", s]
    if cfg.get("relay_port"):
        argv += ["--relay-port", str(cfg["relay_port"])]
        argv += [] if cfg.get("public") else ["--federation-bind", "0.0.0.0"]
    for r in cfg.get("relay_via", []):
        argv += ["--relay-via", r]
    return argv


def _receipts_argv(cfg: dict) -> list[str]:
    """Work receipts (brahma receipts on|off|publish|mirror). Unset: the node's auto (on with peers)."""
    mode = cfg.get("receipts")
    argv = ["--receipts", mode] if mode in ("on", "off") else []
    argv += ["--receipts-publish"] if cfg.get("receipts_publish") else []
    for n in cfg.get("receipts_mirror", []):
        argv += ["--receipts-mirror", str(n)]
    return argv


# Performance options config.json may set, passed to the node only when set: from NodeConfig's
# field metadata (config.opt), where their flags, choices and defaults are defined.
PERF_FLAGS, PERF_ON_OFF, PERF_CHOICES = config.PERF_FLAGS, config.PERF_ON_OFF, config.PERF_CHOICES


def perf_value(key: str, v) -> str:
    """A config.json performance value as the node's argv expects it. JSON booleans become on/off
    (str(True) would fail argparse and the service would exit on every start); anything else that
    the node would reject stops here with a message naming the key."""
    if key in PERF_ON_OFF:
        if isinstance(v, bool):
            return "on" if v else "off"
        if isinstance(v, str) and v.strip().lower() in ("on", "off"):
            return v.strip().lower()
        raise SystemExit(f"config.json: {key} must be \"on\" or \"off\" (or true/false), not {v!r}")
    if key in PERF_CHOICES:
        if isinstance(v, str) and v.strip().lower() in PERF_CHOICES[key]:
            return v.strip().lower()
        raise SystemExit(f"config.json: {key} must be one of {', '.join(PERF_CHOICES[key])}, not {v!r}")
    ok = not isinstance(v, bool)
    if key == "gpu":                                # auto, cpu, or a backend with an optional index (vulkan:1)
        s = v.strip().lower() if isinstance(v, str) else ""
        if not re.fullmatch(r"auto|cpu|off|none|(metal|vulkan|cuda|rocm|hip)(:\d+)?", s):
            raise SystemExit(f"config.json: gpu must be auto, cpu, or metal/vulkan/cuda/rocm with an optional :N, not {v!r}")
        return s
    if key == "gpu_experts":                        # all, auto, none, or a size (6G)
        from .config import parse_gpu_experts
        try:
            parse_gpu_experts(v)
        except ValueError:
            raise SystemExit(f"config.json: gpu_experts must be all, auto, none or a size such as 6G, not {v!r}") from None
        return str(v).strip().lower()
    if key in ("far_ms",):                          # milliseconds, 0 = off
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 10_000:
            raise SystemExit(f"config.json: {key} must be a number of milliseconds from 0 to 10000, not {v!r}")
        return str(n)
    if key == "token_routes_mb":                    # RAM for token-id -> expert counts (tokenroutes.py)
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 4096:
            raise SystemExit(f"config.json: token_routes_mb must be a number of MB from 0 to 4096, not {v!r}")
        return str(n)
    if key == "fallback_wait_ms":                   # loadfallback.py: ms a chat waits before a smaller model
        try:
            n = int(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 600_000 or float(v) != n:
            raise SystemExit(f"config.json: fallback_wait_ms must be a whole number of milliseconds from 0 to "
                             f"600000, not {v!r}")
        return str(n)
    if key == "prompt_chunk_ms":                    # ms of prompt work per chunk while other chats wait; 0 = never split
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 60_000:
            raise SystemExit(f"config.json: prompt_chunk_ms must be a number of milliseconds from 0 to 60000, not {v!r}")
        return str(n)
    if key in ("torch_threads", "dense_threads", "max_sessions", "speculate_chats"):
        try:
            n = int(v)
        except (TypeError, ValueError):
            ok = False
        hi = 1024 if key == "max_sessions" else 64
        lo = 0
        if not ok or not lo <= n <= hi or float(v) != n:
            raise SystemExit(f"config.json: {key} must be a whole number from {lo} to {hi}, not {v!r}")
        return str(n)
    if key == "prefix_cache_mb":                    # RAM for chats' prefix K/V in the front's token loop; 0 = off
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 1_048_576:
            raise SystemExit(f"config.json: {key} must be a number of MB from 0 (off) to 1048576, not {v!r}")
        return str(n)
    if key == "context_mb":                         # RAM for one chat's K/V; 0 = the model's own window
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n <= 1_048_576:
            raise SystemExit(f"config.json: {key} must be a number of MB from 0 (no limit) to 1048576, not {v!r}")
        return str(n)
    if key == "compact_idle_s":                     # seconds idle before the store shrinks; 0 = never
        try:
            n = float(v)
        except (TypeError, ValueError):
            ok = False
        if not ok or not 0 <= n < float("inf"):
            raise SystemExit(f"config.json: compact_idle_s must be a number of seconds, 0 or more, not {v!r}")
        return str(n)
    try:
        n = int(v)
    except (TypeError, ValueError):
        ok = False
    if not ok or not 0 <= n <= 8:                   # expert_replicas, 0 = auto
        raise SystemExit(f"config.json: {key} must be a whole number from 0 (auto) to 8, not {v!r}")
    return str(n)


def node_env(cfg: dict) -> dict:
    env = dict(os.environ)
    env.update(BRAHMA_CLUSTER_KEY=cfg["mesh_key"], BRAHMA_MCAST_PORT=str(MESH_MCAST_PORT),
               PYTHONUNBUFFERED="1")
    return env


def cmd_run(a) -> None:
    cfg = load_config()
    if cfg.get("model_dir") and os.path.isdir(cfg["model_dir"]):
        _require_safetensors(cfg["model_dir"])
    # The node reads the mesh key from the environment (config.load); the beacon port goes in node_argv.
    os.environ.update({k: v for k, v in node_env(cfg).items() if k.startswith(("BRAHMA_", "PYTHON"))})
    os.environ["BRAHMA_RUN"] = "1"             # models_api: this process may restart itself
    from .node import main
    print(f"Brahma node {cfg['node_id']} starting (the chat address follows once it is up; "
          "open it with: brahma open)", flush=True)
    main(node_argv(cfg))
    from . import models_api
    if models_api.restart_pending():           # the chat switched models, or the updater installed a release
        print("Restarting ...", flush=True)
        models_api.reexec()


def _plist(cfg: dict) -> str:
    logs = os.path.join(HOME, "logs")
    env = "".join(f"<key>{k}</key><string>{v}</string>" for k, v in
                  (("BRAHMA_HOME", HOME), ("PYTHONUNBUFFERED", "1"), ("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>{LABEL}</string>
<key>ProgramArguments</key><array><string>{sys.executable}</string><string>-m</string><string>brahma.cli</string><string>run</string></array>
<key>WorkingDirectory</key><string>{HOME}</string>
<key>EnvironmentVariables</key><dict>{env}</dict>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
<key>ThrottleInterval</key><integer>20</integer>
<key>ProcessType</key><string>Standard</string>
<key>StandardOutPath</key><string>{logs}/node.log</string>
<key>StandardErrorPath</key><string>{logs}/node.log</string>
</dict></plist>
"""


def _unit() -> str:
    log = os.path.join(HOME, "logs", "node.log")      # the same file the macOS service writes; brahma logs reads it
    return f"""[Unit]
Description=Brahma graph-native AI mesh node
After=network-online.target

[Service]
ExecStart={sys.executable} -m brahma.cli run
Environment=BRAHMA_HOME={HOME}
Environment=PYTHONUNBUFFERED=1
StandardOutput=append:{log}
StandardError=append:{log}
Restart=on-failure
RestartSec=20

[Install]
WantedBy=default.target
"""


def _launchd_unload(domain: str) -> None:
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True)
    for _ in range(30):                        # wait until the old job has really gone
        if subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True).returncode:
            return
        time.sleep(0.5)


def _launchd_path() -> str:
    return os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")


def _systemd_path() -> str:
    return os.path.expanduser("~/.config/systemd/user/brahma-node.service")


def cmd_service(a) -> None:
    cfg = load_config()
    os.makedirs(os.path.join(HOME, "logs"), exist_ok=True)
    if osplat.WINDOWS:
        return _service_windows(a)
    mac = sys.platform == "darwin"
    domain = f"gui/{os.getuid()}"
    if a.action == "install":
        if mac:
            path = _launchd_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            _launchd_unload(domain)
            with open(path, "w") as f:
                f.write(_plist(cfg))
            for attempt in range(10):          # bootstrap fails with EIO while the old job is exiting
                r = subprocess.run(["launchctl", "bootstrap", domain, path], capture_output=True, text=True)
                if r.returncode == 0:
                    break
                time.sleep(1.5)
            else:
                sys.exit(f"launchctl bootstrap failed: {r.stderr.strip()}")
        else:
            path = _systemd_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(_unit())
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "--user", "enable", "brahma-node.service"], check=True)
            # restart, not start: a node already running from an older unit picks up this one
            subprocess.run(["systemctl", "--user", "restart", "brahma-node.service"], check=True)
        print(f"Installed {path}; the node starts now and at every login.\n"
              f"Logs: brahma logs ({HOME}/logs/node.log)   Status: brahma status")
    elif a.action == "uninstall":
        if mac:
            _launchd_unload(domain)
            if os.path.exists(_launchd_path()):
                os.remove(_launchd_path())
        else:
            subprocess.run(["systemctl", "--user", "disable", "--now", "brahma-node.service"], capture_output=True)
            if os.path.exists(_systemd_path()):
                os.remove(_systemd_path())
        print("Service removed. Config and data stay in " + HOME + " (delete it to remove everything).")
    elif a.action == "restart":
        if mac:
            subprocess.run(["launchctl", "kickstart", "-k", f"{domain}/{LABEL}"], check=True)
        else:
            subprocess.run(["systemctl", "--user", "restart", "brahma-node.service"], check=True)
        print("Restarted.")


def _service_windows(a) -> None:
    """Task Scheduler instead of launchd or systemd (brahma/winservice.py)."""
    from . import winservice
    if a.action == "install":
        path = winservice.install(HOME)
        print(f"Installed the {winservice.TASK} task ({path}); the node starts now and at every login.\n"
              f"Logs: brahma logs ({os.path.join(HOME, 'logs', 'node.log')})   Status: brahma status")
    elif a.action == "uninstall":
        winservice.uninstall(HOME)
        print("Service removed. Config and data stay in " + HOME + " (delete it to remove everything).")
    elif a.action == "restart":
        winservice.stop()
        winservice.start()
        print("Restarted.")


def cmd_start_stop(a) -> None:
    if osplat.WINDOWS:
        from . import winservice
        if a.cmd == "start":
            winservice.start()
            print("Started.")
        else:
            winservice.stop()
            print("Stopped (it starts again at next login unless you run: brahma service uninstall).")
        return
    mac = sys.platform == "darwin"
    domain = f"gui/{os.getuid()}"
    if a.cmd == "start":
        if mac:
            r = subprocess.run(["launchctl", "bootstrap", domain, _launchd_path()], capture_output=True, text=True)
            if r.returncode and "already" not in (r.stderr or "").lower() and r.returncode != 37:
                subprocess.run(["launchctl", "kickstart", f"{domain}/{LABEL}"])
        else:
            subprocess.run(["systemctl", "--user", "start", "brahma-node.service"])
        print("Started.")
    else:
        if mac:
            subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True)
        else:
            subprocess.run(["systemctl", "--user", "stop", "brahma-node.service"])
        print("Stopped (it starts again at next login unless you run: brahma service uninstall).")


def dash_port(cfg: dict) -> int:
    """The dashboard port the running node holds: the configured one, or the free port it took
    when another program had that one (brahma/ports.py)."""
    if not cfg.get("data_dir"):
        return cfg["dashboard_port"]
    return ports.get(cfg["data_dir"], cfg["node_id"], "dashboard", cfg["dashboard_port"])


def _get(port: int, path: str, timeout: float = 5):
    from .auth import local
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=local.headers(port, HOME))
    with urllib.request.urlopen(req, timeout=timeout) as r:   # with this launch's key (auth/local.py)
        return json.loads(r.read())


def _post(cfg: dict, path: str, body: dict, timeout: float = 10):
    from .auth import local
    port = dash_port(cfg)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={**local.headers(port, HOME), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _lan_peers(a, cfg: dict) -> None:
    """brahma lan peer add|remove|list IP: machines this node also reaches by unicast (hellos and
    beacons), for routers that drop multicast between their clients."""
    from . import membership
    peers = list(cfg.get("beacon_peers") or [])
    op = a.target or "list"
    if op in ("add", "remove"):
        if not a.value:
            sys.exit(f"brahma lan peer {op} IP   (the other machine's address on this network)")
        try:                                       # the same rule as the Settings page's form (lanweb.py)
            new, said = membership.edit_peers(peers, op, a.value)
        except membership.PeerError as e:
            sys.exit(f"{e} brahma lan peer list" if op == "remove" else str(e))
        if new == peers:
            print(said)
            return
        ip = membership.lan_peer(a.value)
        peers = new
        cfg["beacon_peers"] = peers
        save_config(cfg)
        try:
            _post(cfg, "/api/lan/peers", {"peers": peers})
            applied = "The running node uses the new list now."
        except (OSError, ValueError):
            applied = "The node uses it from its next start."
        print(f"{'Added' if op == 'add' else 'Removed'} {ip}. {applied}")
        if op == "add":
            print(f"On {ip}, add this machine too: brahma lan peer add {cfg['host'] if cfg.get('lan') and cfg.get('host') else lan_ip()}")
        return
    if op != "list":
        sys.exit("brahma lan peer add IP | remove IP | list")
    if not peers:
        print("No machines added by address. If your router blocks multicast: brahma lan peer add IP")
    for p in peers:
        print(p)


def cmd_lan(a) -> None:
    """brahma lan: meshes that form by themselves (lanmesh.rs in brahma-expertd). Requests, approvals, on and off,
    and the machines reached by address (brahma lan peer)."""
    cfg = load_config()
    if a.action == "peer":
        return _lan_peers(a, cfg)
    if a.action == "auto":
        if a.target not in ("on", "off"):
            sys.exit("brahma lan auto on|off")
        cfg["lan_auto"] = a.target
        save_config(cfg)
        print(f"Automatic LAN mesh {a.target}. Restart the node to apply: brahma service restart")
        return
    if a.action in ("approve", "deny"):
        if not a.target:
            sys.exit(f"brahma lan {a.action} REQUEST_ID   (brahma lan shows the IDs)")
        try:
            r = _post(cfg, "/api/lan/decide", {"id": a.target, "ok": a.action == "approve"})
        except urllib.error.HTTPError as e:
            sys.exit(json.loads(e.read() or b"{}").get("message") or f"HTTP {e.code}")
        except OSError as e:
            sys.exit(f"The node is not reachable ({e}). Is it running? brahma status")
        if not r.get("ok"):
            sys.exit("That request is no longer waiting (approved, denied or expired): brahma lan")
        if a.action == "deny":
            print("Denied. That node is not asked about again for a day.")
        elif r.get("approved_there"):
            print("Approved on both nodes. They join in a few seconds; one of them restarts once.")
        else:
            print("Approved here. They join once the other node's owner approves too.")
        return
    try:
        st = _get(dash_port(cfg), "/api/lan")
    except OSError as e:
        sys.exit(f"The node is not reachable ({e}). Is it running? brahma status")
    if not st.get("on"):
        print(f"Automatic LAN mesh: off ({st.get('why', '')}). Join by hand: brahma key, then brahma join KEY.")
        return
    print(f"Automatic LAN mesh: on. This node: {st['title']}, mesh {st['mesh']}, {st['members']} member(s).")
    peers = st.get("peers") or []
    print(f"Also reached by address: {', '.join(peers)}" if peers else
          "No machines added by address (if your router blocks multicast: brahma lan peer add IP)")
    hl = st.get("hellos") or {}
    if hl:
        ago = f", the last {hl['last_heard_s']} s ago" if hl.get("last_heard_s") is not None else ""
        print(f"Hellos: {hl.get('sent', 0)} sent, {hl.get('heard', 0)} heard from other machines{ago}.")
        err = hl.get("last_error")
        if err:
            when = time.strftime('%Y-%m-%d %H:%M', time.localtime(err['at']))
            print(f"{'Sending fails' if hl.get('failing') else 'Last send error'}: errno {err['errno']} "
                  f"({err['error']}), {when}.")
        if hl.get("hint"):
            print(f"  {hl['hint']}")
    for r in st.get("requests", []):
        what = (f"approving adds {r['title']} to your Mybrahma account" if r.get("link") == "give"
                else f"approving adds this machine to {r['title']}'s Mybrahma account" if r.get("link") == "take"
                else f"approving moves THIS machine into {r['title']}'s mesh" if r.get("we_join")
                else f"{r['title']} wants to join this mesh")
        print(f"  request {r['id']}: {what} ({r['host']}), code {r['code']}"
              f"{', approved on that node' if r.get('approved_there') else ''}. "
              f"Check the code matches on both screens, then: brahma lan approve {r['id']}  (or deny)")
        if r.get("models_note"):
            print(f"    {r['models_note']}")
    for h in st.get("recent", [])[-5:]:
        print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(h['at']))}  {h['title']} ({h['host']}): "
              f"{h['outcome']}, {h['why']}")


def cmd_generate(a) -> None:
    """Ask the running node to generate (POST /api/generate on this machine) and save the file."""
    import base64
    from .auth import local
    cfg = load_config()
    mod = {"speech": "audio", "music": "audio"}.get(a.task, a.task)
    body = {"modality": mod, "task": a.task, "prompt": a.prompt}
    if a.size:
        w, _, h = a.size.lower().partition("x")
        body["width"], body["height"] = int(w), int(h or w)
    for k in ("steps", "seed", "strength", "frames", "seconds", "voice", "model"):
        if getattr(a, k, None) is not None:
            body[k] = getattr(a, k)
    if a.from_image:
        with open(a.from_image, "rb") as f:
            body["image_b64"] = base64.b64encode(f.read()).decode()
    port = dash_port(cfg)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/generate", data=json.dumps(body).encode(),
                                 headers={**local.headers(port, HOME), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7300) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error")
        except ValueError:
            msg = None
        sys.exit(f"Nothing made: {msg or e}")
    except urllib.error.URLError as e:
        sys.exit(f"The node is not running on this machine ({e.reason}): brahma start")
    out = a.out or "brahma-" + a.task + {"image/png": ".png", "image/webp": ".webp", "audio/wav": ".wav"}[res["mime"]]
    with open(out, "wb") as f:
        f.write(base64.b64decode(res["data_b64"]))
    size = f"{res['width']}x{res['height']}" if res.get("width") else f"{res.get('seconds')} s"
    print(f"{out}: {size}, {res['steps']} steps, {res['ms'] / 1000:.1f} s on {res['backend']}, seed {res['seed']} "
          f"({res['model']}, {res['license']}, made on {'this machine' if res.get('node_local', True) else 'node ' + str(res.get('host'))})")


def cmd_status(a) -> None:
    cfg = load_config()
    print(f"node {cfg['node_id']}  {cfg['host']}:{cfg['port']}  "
          f"{'coordinator' if cfg.get('coordinator', True) else 'member'}  model {os.path.basename(cfg['model_dir'])}")
    port = dash_port(cfg)                         # once: each lookup reads ports.json and runs ps (ports._alive)
    try:
        info, st, g = _get(port, "/api/info"), _get(port, "/api/state"), _get(port, "/api/graph?status=1")
    except OSError as e:
        print(f"installed: brahma {version.__version__} (Brahma protocol {version.PROTOCOL})")
        print(f"not reachable on dashboard port {port} ({e}). Is it running? brahma logs "
              "(a member node logs 'refusing node ...' if its mesh speaks another protocol major)")
        sys.exit(1)
    print(f"mesh: {info['nodes']} node(s), model {info['model']}")
    print(f"version: this install {version.__version__} (protocol {version.PROTOCOL}), "
          f"running node {_safe(info.get('software'))} (protocol {_safe(info.get('protocol'))})")
    for n in st.get("nodes", []):
        print(f"  {_safe((info.get('names') or {}).get(str(n['node_id'])) or title(None, n['node_id']), 80)}: tier {n['tier']}, capacity {n['capacity']}, "
              f"{n.get('hosted', 0)} experts hosted, "
              f"{len(n['resident']) if isinstance(n.get('resident'), list) else n.get('resident', '?')} in RAM, "
              f"kernel {n.get('kernel')}, "
              f"RSS {n.get('rss_mb') or '?'} MB, "
              f"version {_safe(n.get('software'))} protocol {_safe(n.get('protocol'))}")
        dv = n.get("devices") or {}
        if dv.get("connected"):                     # paired phones and tablets (counts; names: brahma device list)
            print(f"    devices: {dv['connected']} attached, {dv.get('experts', 0)} experts on them, "
                  f"{dv.get('calls', 0)} calls ({dv.get('timeouts', 0)} timed out); "
                  f"{dv.get('ok', 0)} experts answered there, {dv.get('fallbacks', 0)} computed here instead")
        net = n.get("network") or {}
        if net.get("rtt_ms") is not None:
            print(f"    network: {net['links']} link(s), {net['rtt_ms']} ms to {net['mothership']} "
                  f"(jitter {net.get('jitter_ms')} ms, {net.get('hops') or '?'} hops), "
                  f"down {net.get('down_mb_s', 0):.0f} / up {net.get('up_mb_s', 0):.0f} MB/s, plan {net.get('plan')}")
        elif net.get("gateway_ms") is not None:
            print(f"    network: {net['links']} link(s), gateway {net['gateway_ms']} ms, no mothership configured")
    for r in info.get("refused_peers") or []:
        who = f"node {_safe(r.get('node_id'))} at {_safe(r.get('host'))}" if "node_id" in r else _safe(r.get("peer"))
        print(f"  refused {who} (software {_safe(r.get('software'))}): {_safe(r.get('reason'), 240)}")
    if g.get("phase"):
        if g["phase"] == "done":
            print(f"graph: {g['facts']:,} facts, {g['vertices']:,} vertices")
        else:
            print(f"graph: {g['phase']}")
    print(f"chat: http://127.0.0.1:{port}/chat   explorer: /explore   graph: /graph"
          "   (brahma open)")


def _safe(v, limit: int = 64) -> str:
    """Peer-supplied text for the terminal: printable characters only, bounded."""
    if v is None:
        return "?"
    return "".join(ch for ch in str(v) if ch.isprintable())[:limit] or "?"


def _install_kind() -> tuple[str, str, bool]:
    """(kind, source directory, is a git checkout): how this brahma package is installed.

    kind: "source" (imported straight from a source tree), "editable" (pip install -e), "copy"
    (installed from a local directory, as install.sh does) or "wheel" (from a wheel or index)."""
    import importlib.metadata as md
    from urllib.parse import unquote, urlparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkout = lambda d: bool(d) and os.path.exists(os.path.join(d, ".git"))   # a dir, or a file in a worktree
    same = lambda a, b: os.path.realpath(a) == os.path.realpath(b)
    try:
        dist = md.distribution("brahma-mesh")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except (md.PackageNotFoundError, ValueError):
        return "source", here, checkout(here)
    meta = getattr(dist, "_path", None)                            # build output left in a source tree
    if meta and str(meta).endswith(".egg-info") and same(os.path.dirname(os.path.abspath(str(meta))), here):
        return "source", here, checkout(here)
    url = urlparse(direct.get("url", ""))
    if url.scheme != "file":
        src = ""
    elif osplat.WINDOWS:                                           # file:///C:/x -> C:\x
        from urllib.request import url2pathname
        src = url2pathname(url.path)
    else:
        src = unquote(url.path)
    if direct.get("dir_info", {}).get("editable"):
        if src and same(src, here):
            return "editable", src, checkout(src)
    elif same(str(dist.locate_file("")), here):                    # imported from the installed copy
        if src and os.path.isdir(src):
            return "copy", src, checkout(src)
        return "wheel", here, False
    return "source", here, checkout(here)                          # the metadata is another install's


def _vcs(repo: str, *args: str) -> str | None:
    """Read-only git query in `repo` (describe, tag --list); None when git or the repo is unavailable."""
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _same_release(a: str, b: str) -> bool:
    """Package metadata holds the normalized version: a beta 0.5.946b installs as 0.5.946b0."""
    try:
        from packaging.version import InvalidVersion, Version
        try:
            return Version(a) == Version(b)
        except InvalidVersion:
            return a == b
    except ImportError:
        return a == b or a == b + "0"


def cmd_update(a) -> None:
    """Show the installed version and how to update. It never fetches, pulls or installs anything."""
    print(f"brahma {version.__version__} (Brahma protocol {version.PROTOCOL})")
    from . import updater
    repo, can_install, how = updater.source()
    print("  automatic updates: " + (
        'off ("auto_update": false in config.json, or no node configured)'
        if not (os.path.isfile(CONFIG) and auto_update(load_config())) else
        f"not from here, there is no git checkout to ask for releases ({how} install); "
        "the Mybrahma app updates itself (Settings > Updates)" if repo is None else
        f"reports releases only, it does not install them ({how} install)" if not can_install else
        "on (the running node checks morning and night while idle, and installs a newer release; docs/releases.md)"))
    print("  release signatures: " + (f"required, by one of {len(updater.SOFTWARE_KEYS)} pinned release key(s)"
                                      if updater.SOFTWARE_KEYS else "not checked (no release key is pinned yet; docs/releases.md)"))
    try:
        import importlib.metadata as md
        meta = md.version("brahma-mesh")
        if not _same_release(meta, version.__version__):
            print(f"  package metadata says {meta}, the code imported is {version.__version__} "
                  "(the metadata is stale or belongs to another install)")
    except Exception:
        pass
    kind, path, checkout = _install_kind()
    torch_index = ("--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match "
                   if sys.platform != "darwin" else "")     # the lock's +cpu torch is only on that index
    py = f"uv pip install --python {sys.executable}"
    import platform
    from . import edition
    intel_mac = "-intel-mac" if (sys.platform, platform.machine()) == ("darwin", "x86_64") else ""
    voice = "" if edition.excluded("kokoro") else "-voice"      # enterprise: no Kokoro (GPL)
    lockfile = f"requirements{intel_mac}{voice}.lock"           # the lock install.sh picks
    lock = f"{py} --no-deps --require-hashes {torch_index}-r '{path}/{lockfile}'\n  {py} --no-deps --no-build-isolation --reinstall-package brahma-mesh"
    reinstall = {"copy": f"{lock} '{path}'      # as install.sh does",
                 "editable": f"{lock} -e '{path}'   # only if dependencies changed"}.get(kind)
    print({"source": f"  running from the source tree {path}",
           "editable": f"  editable install of {path}",
           "copy": f"  installed (a copy, as install.sh does) from {path}",
           "wheel": "  installed from a wheel or package index"}[kind])
    if checkout:
        here = _vcs(path, "describe", "--tags", "--always", "--dirty") or "unknown"
        tags = [t for t in (_vcs(path, "tag", "--list", "v*", "--sort=-v:refname") or "").splitlines() if t]
        print(f"  that git checkout is at {here}; newest release tag known locally: "
              f"{tags[0] if tags else 'none'} (fetch to see newer ones)")
        print("To update (nothing is fetched or installed for you):")
        print(f"  git -C '{path}' fetch --tags")
        print(f"  git -C '{path}' tag --list 'v*' --sort=-v:refname | head -3     # the newest vX.Y.Z")
        print(f"  git -C '{path}' tag -v vX.Y.Z      # only if the tag was signed (docs/releases.md)")
        print(f"  git -C '{path}' checkout vX.Y.Z")
        if reinstall:
            print(f"  {reinstall}")
    elif kind == "wheel":
        print("To update: download the release files with SHA256SUMS and SHA256SUMS.sig, verify them "
              "(docs/releases.md), then:")
        print(f"  uv pip install --python {sys.executable} --upgrade ./brahma_mesh-X.Y.Zb0-py3-none-any.whl"
              "   # a beta's wheel ends in b0")
    else:
        print(f"To update: put the new release's source in {path}" + (f", then:\n  {reinstall}" if reinstall else ""))
    print("  brahma service restart")
    print("Read CHANGELOG.md first: a new Brahma protocol major means every node of a mesh must update together.")


def cmd_open(a) -> None:
    """Open the dashboard with a one-time link that gives this browser the launch cookie."""
    from .auth import local
    cfg = load_config()
    port = getattr(a, "port", None) or dash_port(cfg)
    d = local.read(port, HOME)
    if not d:
        sys.exit(f"The node's dashboard is not running on port {port} on this machine (no launch key in "
                 f"{local.path(port, HOME)}). Start it: brahma run   (or brahma service install)")
    url = local.open_url(port, d["secret"], a.page)
    if getattr(a, "print", False):
        print(url)
        print("A one-time link: it works once, within two minutes, in a browser on this machine.", file=sys.stderr)
    elif not webbrowser.open(url):
        print(f"Could not start a browser. Open this one-time link (it works once, within two minutes):\n{url}")


def logs_argv(platform: str | None = None) -> list[str] | None:
    """The command that shows the node log, or None when there is no log yet.

    The macOS service, the Linux unit and the Windows task all write <BRAHMA_HOME>/logs/node.log."""
    path = os.path.join(HOME, "logs", "node.log")
    if not os.path.exists(path):
        return None
    if (platform or sys.platform) == "win32":           # the Task Scheduler supervisor writes the same file
        # -Command joins its arguments into one script: pass one, the path in single quotes (any of
        # PowerShell's single-quote characters doubled), so a space, $( or ' in the path stays literal
        quoted = re.sub("(['\u2018\u2019\u201a\u201b])", r"\1\1", path)
        return [osplat._system32(r"WindowsPowerShell\v1.0\powershell.exe"), "-NoProfile", "-Command",
                f"Get-Content -Tail 80 -Wait -LiteralPath '{quoted}'"]
    return ["tail", "-n", "80", "-f", path]


def cmd_logs(a) -> None:
    argv = logs_argv()
    if argv is None:
        sys.exit("No log yet: " + os.path.join(HOME, "logs", "node.log"))
    if osplat.WINDOWS:                         # no exec on Windows: run it and pass on its exit code
        sys.exit(subprocess.call(argv))
    os.execvp(argv[0], argv)


def kv_dirs(data_dir: str) -> list[str]:
    """Directories of prompt K/V snapshots earlier versions' disk prefix cache left under a data directory."""
    import glob
    return sorted(d for d in glob.glob(os.path.join(data_dir, "node_*", "kv")) if os.path.isdir(d))


def cmd_memory(a) -> None:
    """`brahma memory [status|clear]`: prompt K/V snapshots of sent chats that earlier versions kept on
    this machine's disk. Nothing reads them any more; `clear` deletes them."""
    import glob
    import shutil
    cfg = load_config()
    dirs = kv_dirs(cfg["data_dir"])
    files = [f for d in dirs for f in glob.glob(os.path.join(d, "*", "*.kv"))]
    mb = sum(os.path.getsize(f) for f in files if os.path.exists(f)) / 2**20
    if a.action == "clear":
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        print(f"Removed {len(files)} prompt snapshots ({mb:.0f} MB) from {cfg['data_dir']}.")
        return
    print(f"{len(files)} prompt snapshots, {mb:.0f} MB, in " + (", ".join(dirs) or "(none yet)"))
    print("Prompt snapshots earlier versions kept on disk (nothing reads them now). brahma memory clear deletes them.")


def cmd_key(a) -> None:
    cfg = load_config()
    print(cfg["mesh_key"])
    print(f"\nOn another machine on this network: brahma join {cfg['mesh_key']}", file=sys.stderr)


def cmd_id(a) -> None:
    cfg = load_config()
    ident = identity.load_or_create(HOME)
    print(ident.key)
    host = cfg.get("public_host") or cfg["host"]
    bound = "" if cfg["node_id"] == ident.ring_id else f" {cfg['node_id']}"      # older configs: id not from the key
    print(f"\nnode id {ident.key_id} (ring id {cfg['node_id']})\n"
          f"On a peer: brahma peer add {host}:{cfg.get('federation_port', FEDERATION_PORT)} {ident.key}{bound}",
          file=sys.stderr)


def cmd_peer(a) -> None:
    cfg = load_config()
    peers = cfg.setdefault("peers", {})
    cfg.pop("peer_ids", None)  # older configs bound peer ids; ids derive from keys now
    trusted = set(cfg.get("trusted") or ())        # privacy.py: peers that may see private requests
    public = set(cfg.get("public_peers") or ())    # owner-marked strangers: probation and Sybil caps
    if a.action == "list":
        for key, addr in sorted(peers.items()):
            print(f"{key}  {addr}" + ("  trusted" if key in trusted else "")
                  + ("  public" if key in public else ""))
        if not peers:
            print("No peers. Add one: brahma peer add HOST:PORT KEY", file=sys.stderr)
        return
    if a.action in ("trust", "untrust"):
        if len(a.args) != 1:
            sys.exit(f"usage: brahma peer {a.action} KEY")
        key = a.args[0]
        if key not in peers:
            sys.exit(f"No peer with key {key}; add it first: brahma peer add HOST:PORT KEY --trusted")
        (trusted.add if a.action == "trust" else trusted.discard)(key)
        cfg["trusted"] = sorted(trusted)
        save_config(cfg)
        print(f"{key[:16]}... is {'trusted: it may compute private requests and the first and last layers' if a.action == 'trust' else 'no longer trusted: private requests skip it'}.")
        return
    if a.action == "add":
        if len(a.args) != 2:
            sys.exit("usage: brahma peer add HOST:PORT KEY")
        addr, key = a.args
        host, _, port = addr.rpartition(":")
        if not host or not port.isdigit():
            sys.exit(f"{addr!r} is not HOST:PORT")
        if not identity.valid_key(key):
            sys.exit("KEY must be a peer's public key (64 hex characters, from: brahma id)")
        if key == identity.load_or_create(HOME).key:
            sys.exit("That is this node's own key.")
        first = not peers
        peers[key] = addr

        if getattr(a, "trusted", False) and getattr(a, "public", False):
            sys.exit("A peer is either --trusted or --public, not both.")
        if getattr(a, "trusted", False):
            cfg["trusted"] = sorted(trusted | {key})
        if getattr(a, "public", False):
            cfg["public_peers"] = sorted(public | {key})
        save_config(cfg)
        print(f"Allowlisted {key[:16]}... at {addr}" + (", trusted." if key in cfg.get("trusted", ()) else
                                                        " (not trusted: private requests skip it)."))
        if first:
            print("Restart the node to open the federation port: brahma service restart", file=sys.stderr)
        return
    if len(a.args) != 1:
        sys.exit("usage: brahma peer remove KEY")
    key = a.args[0]
    if peers.pop(key, None) is None:
        sys.exit(f"No peer with key {key}")
    if key in trusted:
        cfg["trusted"] = sorted(trusted - {key})
    if key in public:
        cfg["public_peers"] = sorted(public - {key})
    save_config(cfg)
    print(f"Removed {key[:16]}...; its sessions end now and it leaves the mesh within a minute.")


def knowledge_path() -> str:
    """This node's knowledge store; BRAHMA_HOME/knowledge.db for a home with no node (a knowledge-only
    mesh that only serves `brahma meshlink serve`)."""
    from .knowledge import DB_NAME
    if not os.path.exists(CONFIG):
        return os.path.join(HOME, DB_NAME)
    cfg = load_config()
    return os.path.join(cfg["data_dir"], f"node_{cfg['node_id']:02d}", DB_NAME)


def import_facts(path: str, store, source: str, confidence: float) -> int:
    """Facts from a TSV (subject<TAB>predicate<TAB>object) or JSON file ([{"s", "p", "o"}, ...], or
    {"facts": [...]}) into `store`, in the owner's scope. Returns how many were new."""
    from .knowledge import Fact, normalize
    rows = []
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for x in data.get("facts", []) if isinstance(data, dict) else data:
            rows.append((x["s"], x["p"], x["o"]))
    else:
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                sys.exit(f"{path}:{n}: expected subject<TAB>predicate<TAB>object")
            rows.append(tuple(parts))
    facts = []
    for s, p, o in rows:
        t = (normalize(s), normalize(p, 48), normalize(o))
        if None in t:
            sys.exit(f"{path}: not a fact Brahma can keep: {s!r} | {p!r} | {o!r}")
        facts.append(Fact(*t, source=source, confidence=confidence))
    return store.add("", facts)


def cmd_knowledge(a) -> None:
    """Facts this node read out of chats (knowledge.py): stats, query, forget, or import curated
    facts from a file. Reads the local store directly; no network op serves it."""
    import json as _json
    from .knowledge import KnowledgeStore
    path = knowledge_path()
    if a.action == "import":
        if not a.file:
            sys.exit("brahma knowledge import --file FACTS.tsv|.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        st = KnowledgeStore(path)
        try:
            print(f"Imported {import_facts(a.file, st, a.source, a.confidence)} new fact(s) into {path}.")
        finally:
            st.close()
        return
    if not os.path.exists(path):
        print("No facts yet. They are read out of your chats unless that is turned off in Settings.")
        return
    st = KnowledgeStore(path)
    try:
        scope = a.scope or ""
        if a.action == "stats":
            print(_json.dumps(st.stats(None if a.all_scopes else scope), indent=1))
        elif a.action == "query":
            for r in st.query(scope, a.s, a.p, a.o, a.min_confidence, a.limit):
                mark = " (inferred)" if r["inferred"] else ""
                print(f"{r['s']} | {r['p']} | {r['o']}   [{r['source']}{mark}, {r['confidence']:.2f}, seen {r['seen']}]")
        elif a.action == "forget":
            print(f"Forgot {st.forget(scope)} fact(s) in scope {scope!r}.")
    finally:
        st.close()


def cmd_meshlink(a) -> None:
    """Mesh link (meshlink.py): serve this mesh's derive endpoint to partners, ask a partner from the
    command line, or print this node's key for a partner's meshlink.json."""
    from . import meshlink
    from .knowledge import KnowledgeStore, Schema
    if a.action == "key":
        print(identity.load_or_create(HOME).key)
        return
    link = meshlink.load(HOME)
    st = KnowledgeStore(a.store or knowledge_path())
    if a.action == "serve":
        srv = meshlink.serve(link, st, Schema.load(os.path.join(HOME, "knowledge")))
        print(f"Mesh {link.mesh}: derive served on http://{link.listen}{meshlink.DERIVE_PATH} "
              f"for {len(link.partners)} partner(s). Ctrl-C stops.")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
        return
    if not a.question or not a.partner:
        sys.exit("brahma meshlink ask --partner MESH --question TEXT")
    facts, sent = meshlink.ask(link, a.partner, st, a.question)
    print(json.dumps({"sent": sent, "facts": [f.to_json() for f in facts]}, indent=1))


def receipts_dir(cfg: dict) -> str:
    return os.path.join(cfg["data_dir"], f"node_{cfg['node_id']:02d}", "receipts")


def cmd_receipts(a) -> None:
    """Work receipts: list, verify and export the signed work log (`brahma-expertd receipts`, which
    reads the files only: no node needed); turn receipts, publishing and mirrors on or off (applies
    at the next restart)."""
    cfg = load_config()
    d = receipts_dir(cfg)
    own = os.path.join(d, "log.jsonl")
    if a.action in ("on", "off"):
        cfg["receipts"] = a.action
        save_config(cfg)
        print(f"Receipts {a.action}. Restart the node to apply: brahma service restart")
        return
    if a.action == "publish":
        if a.args not in (["on"], ["off"]):
            sys.exit("usage: brahma receipts publish on|off")
        cfg["receipts_publish"] = a.args == ["on"]
        save_config(cfg)
        print(f"Publishing {a.args[0]}: members {'can' if cfg['receipts_publish'] else 'cannot'} fetch this "
              "node's work log. Restart the node to apply: brahma service restart")
        return
    if a.action == "mirror":
        if not a.args or not all(x.isdigit() or x in ("all", "none") for x in a.args):
            sys.exit("usage: brahma receipts mirror NODE_ID... | all | none")
        cfg["receipts_mirror"] = [] if "none" in a.args else a.args
        save_config(cfg)
        print(f"Mirroring: {', '.join(cfg['receipts_mirror']) or 'none'}. Restart the node to apply.")
        return
    paths = a.args or [own]
    if a.action == "verify" and not a.args:
        mirrors = os.path.join(d, "mirrors")
        if os.path.isdir(mirrors):
            paths += [os.path.join(mirrors, n) for n in sorted(os.listdir(mirrors)) if n.endswith(".jsonl")]
    from .controlclient import find_binary
    binary = find_binary()
    if binary is None:
        sys.exit("brahma receipts needs brahma-expertd (reinstall Brahma, or set BRAHMA_EXPERTD)")
    argv = [binary, "receipts", a.action, "--limit", str(a.limit), *(["--batches"] if a.batches else []), *paths]
    sys.stdout.flush()
    rc = subprocess.run(argv).returncode                # it reads the logs and prints (receipts.rs)
    if a.action == "verify" or rc:
        sys.exit(rc)


def cmd_plugins(a) -> None:
    from .controlclient import run_command
    sys.exit(run_command(["plugins", a.action, *(v for v in (a.id, a.value) if v)]))   # plugins/cli.rs


def cmd_review(a) -> None:
    from .controlclient import run_command
    argv = ["review", "--repo", a.repo, "--timeout", str(a.timeout), *(["--staged"] if a.staged else [])]
    for name in ("base", "diff", "tests", "effort"):
        if (v := getattr(a, name)) is not None:
            argv += ["--" + name, v]
    sys.exit(run_command(argv))                         # it prints the review (plugins/cli.rs)


def cmd_join(a) -> None:
    cfg = load_config() if os.path.exists(CONFIG) else None
    model = cfg["model_dir"] if cfg else find_model(default_model())
    if not model:
        sys.exit(f"Convert a model first: brahma models add {default_model()}")
    if a.key is None and not getattr(a, "public", False):
        sys.exit("usage: brahma join KEY   or   brahma join --public [--seed KEY@IP:PORT]")
    if a.key is None:                          # --public only: keep this node's own mesh, add the public pool
        ns = argparse.Namespace(model=model, lan=None, key=None, port=None, dashboard_port=None, cache_pct=None,
                                model_graph=None, public=True, seed=a.seed, relay_via=a.relay_via)
    else:
        ns = argparse.Namespace(model=model, lan=True, key=a.key, port=a.port, dashboard_port=a.dashboard_port,
                                cache_pct=None, model_graph="off", public=getattr(a, "public", None) or None,
                                seed=getattr(a, "seed", None), relay_via=getattr(a, "relay_via", None),
                                allow_weak_key=getattr(a, "allow_weak_key", False))
    cmd_init(ns)
    if a.key is not None:
        print("Joined as a member: this node hosts experts for the mesh whose key you gave.")
        print("If its coordinator is outside this network, allowlist it as trusted so this node follows it:\n"
              "  brahma peer add <coordinator host>:47102 <its key> --trusted")
    if getattr(a, "public", False):
        print("Public pool on: this node publishes a signed record, answers peer exchange and DHT lookups on "
              f"its federation port, and is findable by anyone. Records grant no access: only peers you "
              f"allowlist (brahma peer add) can join your mesh or send it work.\n"
              f"{'No seeds given and none are shipped yet: pass --seed KEY@IP:PORT.' if not ns.seed and not (cfg or {}).get('seeds') else ''}"
              "Restart the node: brahma service restart", file=sys.stderr)


def cmd_net(a) -> None:
    """Run the network calibration now and print the full report."""
    from . import netprobe
    cfg = load_config() if os.path.exists(CONFIG) else {}
    ms = a.mothership or cfg.get("motherships", [])
    key = None if a.open else cfg.get("mesh_key")
    r = netprobe.probe_network(ms, key, budget_s=a.budget)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    for lk in r["links"]:
        print(f"{lk.get('name')} ({lk.get('kind', '?')}, {lk.get('addr') or '-'})")
        gw = lk.get("gateway_rtt") or {}
        if gw.get("p50_ms") is not None:
            print(f"  gateway {lk.get('gateway')}: {gw['p50_ms']} ms (jitter {gw['jitter_ms']}, loss {gw['loss']:.0%})")
        rt = lk.get("rtt") or {}
        if rt.get("p50_ms") is not None:
            route = lk.get("route") or {}
            print(f"  mothership {lk['mothership']}: {rt['p50_ms']} ms p50, {rt['p90_ms']} p90, "
                  f"jitter {rt['jitter_ms']}, loss {rt['loss']:.0%}, {route.get('hops', '?')} hops")
            print(f"  bandwidth: down {lk.get('down_mb_s', 0)} MB/s, up {lk.get('up_mb_s', 0)} MB/s")
        for e in lk.get("errors", []):
            print(f"  error: {e}")
    p = r["plan"]
    print(f"plan: {p['mode']}; token lane {p['token']}" + (f", hedged on {p['hedge']} after {p['hedge_after_ms']} ms" if p['hedge'] else "")
          + f"; bulk weights {p['bulk_weights']}; DSCP token AF41, control CS2, bulk LE")
    if r.get("note"):
        print(r["note"])


def cmd_probe_server(a) -> None:
    """Be a mothership: answer BNP probes (keyed with the mesh key unless --open)."""
    from . import netprobe
    import asyncio
    cfg = load_config() if os.path.exists(CONFIG) else {}
    key = None if a.open else cfg.get("mesh_key")
    if not key and not a.open:
        sys.exit("No mesh key: run brahma init first, or pass --open for a public, rate-limited server.")
    print(f"probe server on {a.host}:{a.port} ({'open, rate-limited' if a.open else 'mesh key required'})")
    try:
        asyncio.run(netprobe.serve_forever(a.host, a.port, key))
    except KeyboardInterrupt:
        pass


def cmd_models_catalog(a, root: str) -> None:
    """Count each converted model's graph (cached next to it) and print its catalog record."""
    from . import catalog
    dirs = catalog.model_dirs([root])
    if a.name:
        d = find_model(a.name) or a.name
        dirs = [d] if os.path.isfile(os.path.join(d, "arch.json")) else []
        if not dirs:
            sys.exit(f"{a.name}: not a converted model")
    recs = []
    for d in dirs:
        print(f"{os.path.basename(d)}: counting the graph ...", flush=True)
        r = catalog.local_record(d, recompute=a.recompute)
        recs.append(r)
        g, n = r.get("graph") or {}, r.get("node_graph") or {}
        pt = r["params"]
        print(f"  {r['id']}: {(pt['total'] or 0) / 1e9:.2f}B parameters ({(pt['active'] or 0) / 1e9:.2f}B active), "
              f"{r['size']['disk_gb']} GB on disk")
        if g:
            print(f"  graph: {g['vertices']:,} vertices, {g['edges']:,} edges, {g['facts']:,} facts "
                  f"({g['asserted']:,} asserted, {g['inferred']:,} inferred), {g.get('vocab_facts') or 0:,} vocabulary")
        if n:
            print(f"  last ingest on a node ({n.get('date')}): {n.get('facts') or 0:,} facts with "
                  f"{n.get('capability_facts') or 0:,} capability facts, {n.get('seconds')} s")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"schema": catalog.SCHEMA, "models": recs}, f, indent=2)
        print(f"wrote {a.json_out}")


def cmd_models_rebalance(a) -> None:
    """A new model whose router spreads tokens more evenly over the experts (router_balance.py)."""
    src = find_model(a.name)
    if not src:
        sys.exit(f"Model {a.name!r} not found. Convert it first: brahma models add {a.name}")
    if not a.text:
        sys.exit("Give it text to train and check on: brahma models rebalance NAME --text FILE_OR_DIR ...")
    from . import router_balance as rb
    from ._native import Tokenizer
    out = os.path.abspath(a.out or f"{src.rstrip(os.sep)}-balanced")
    try:
        train, hold = rb.load_text(Tokenizer(os.path.join(src, "tokenizer")), a.text)
        print(f"Training {os.path.basename(src)}'s router on {len(train)} chunks of text, "
              f"checking on {len(hold)} held out ...")
        r = rb.rebalance(src, out, train, hold, alpha=a.alpha, steps=rb.STEPS if a.steps is None else a.steps,
                         max_nll_rise=rb.MAX_NLL_RISE_PCT if a.max_loss_rise is None else a.max_loss_rise, log=print)
    except (rb.RebalanceError, FileExistsError) as e:
        sys.exit(f"Not rebalanced: {e}")
    print(f"Balance (1 is even):     {r['balance'][0]} -> {r['balance'][1]}")
    print(f"Effective experts:       {r['effective_experts'][0]} -> {r['effective_experts'][1]}")
    print(f"Hottest expert, tokens:  {r['hottest_expert_pct'][0]}% -> {r['hottest_expert_pct'][1]}%")
    print(f"Loss on held-out text:   {r['nll'][0]} -> {r['nll'][1]} ({r['nll_rise_pct']:+}%)")
    print(f"Top token unchanged:     {r['top1_unchanged_pct']}%")
    print(f"Ready: {out}. This is a different model from {os.path.basename(src)}: answers can change. "
          f"Use it on every node of a mesh: brahma init --model {out}")


def cmd_models_personalize(a) -> None:
    """A smaller copy of a model fitted to this person's own chats, made on this machine (personal.py)."""
    src = find_model(a.name)
    if not src:
        sys.exit(f"Model {a.name!r} not found. Get it first: brahma models add {a.name}")
    from . import chats, personal
    from . import router_balance as rb
    from ._native import Tokenizer
    out = os.path.abspath(a.out or f"{src.rstrip(os.sep)}-personal")
    tok = Tokenizer(os.path.join(src, "tokenizer"))
    try:
        train, hold = personal.file_text(tok, a.text) if a.text else personal.chat_text(tok, chats.all_chats())
        r = personal.personalize(src, out, train, hold, keep=a.keep, steps=a.steps,
                                 max_loss_rise=personal.MAX_LOSS_RISE_PCT if a.max_loss_rise is None else a.max_loss_rise, log=print)
    except rb.RebalanceError as e:
        sys.exit(f"Not saved: {e}")
    print(f"Experts a layer:         {r['experts'][0]} -> {r['experts'][1]}")
    print(f"Expert files:            {r['expert_bytes'][0] / 1e9:.1f} GB -> {r['expert_bytes'][1] / 1e9:.1f} GB")
    print(f"Loss on your newest text: {r['loss']['full']} -> {r['loss']['personal']} ({r['loss_rise_pct']:+}%; "
          f"{r['loss']['cut']} before retraining)")
    print(f"Next word unchanged:     {r['same_next_word_pct']}%")
    print(f"Ready: {out}. {os.path.basename(src)} is unchanged.\nUse it: brahma models use {os.path.basename(out)}\n"
          f"Go back: brahma models use {os.path.basename(src)}\n"
          "It learned from your text: keep it on your own machines.")


def cmd_models_use(a) -> None:
    """brahma models use NAME: the running node loads another installed model (models_api.switch, the
    chat's model picker) and restarts on it; a stopped node starts on it the next time. NAME is a preset or
    a directory under ~/.brahma/models. The desktop app switches to the bot model this way."""
    mid = PRESETS[a.name]["dir"] if a.name in PRESETS else os.path.basename(a.name.rstrip("/\\"))
    cfg = load_config()
    try:
        r = _post(cfg, "/api/models/switch", {"id": mid})
    except urllib.error.HTTPError as e:
        sys.exit(json.loads(e.read() or b"{}").get("error") or f"HTTP {e.code}")
    except OSError:                                         # not running
        from . import models_api
        path = find_model(a.name if a.name in PRESETS else os.path.join(HOME, "models", mid))
        if not path:
            sys.exit(f"{a.name} is not installed. Get it first: brahma models add {a.name}")
        models_api.point_config(path)
        print(f"The node is stopped. It starts on {mid} the next time.")
        return
    print(r.get("message") or f"{r.get('name', mid)} is already loaded.")


# what `brahma models add` passes on to the node's binary (native/dataplane/src/generate/models.rs)
GENERATORS = ("image", "video", "music", "flux1-schnell-q4", "segmind-vega-rt", "wan2.1-t2v-1.3b", "acestep-v15-xl-turbo")


def _generation_models(*args: str) -> int:
    """`brahma-expertd models ...`: lists or installs the models that make pictures, video and music."""
    from .controlclient import child_env, find_binary
    exe = find_binary()
    if exe is None:
        print("brahma-expertd is not installed: cd native && cargo build --release -p brahma-dataplane")
        return 1
    return subprocess.run([exe, "models", *args], env={**child_env(), "BRAHMA_HOME": HOME}).returncode


def cmd_models(a) -> None:
    root = os.path.join(HOME, "models")
    if a.action == "catalog":
        return cmd_models_catalog(a, root)
    a.name = a.name or default_model()
    if a.action == "rebalance":
        return cmd_models_rebalance(a)
    if a.action == "personalize":
        return cmd_models_personalize(a)
    if a.action == "use":
        return cmd_models_use(a)
    if a.action == "add" and a.name in ("camera", "vision-perception"):
        from .senses import eyes_models as em
        print(f"Fetching the eyes' models into {em.vp_dir()} ...")
        try:
            done = em.install(log=lambda s: print(s, flush=True), everything=a.name != "camera")
        except RuntimeError as e:                           # Settings shows the last line
            sys.exit(str(e))
        for k, v in done.items():
            print(f"  {k:<30} {v}")
        print("Ready. Check them with: brahma senses eyes doctor")
        return
    if a.action == "add" and a.name in GENERATORS:          # native/dataplane/src/generate/install.rs
        sys.exit(_generation_models("add", a.name, *(["--keep-source"] if a.keep_source else [])))
    from .senses import models as speech
    if a.action == "add" and a.name == "voice":
        for key in speech.missing():
            speech.download(key)
        print("Ready: talk to Brahma from the chat's microphone.")
        return
    if a.action == "add" and a.name in speech.SPEECH_MODELS:
        m = speech.SPEECH_MODELS[a.name]
        if why := speech.excluded(a.name):
            sys.exit(why)
        d = speech.download(a.name)
        print(f"Ready: {m['name']} ({m['license']}) in {d}. It {m['use']}, on this machine.")
        return
    if a.action == "add" and a.name in attachment_models.MODELS:
        m = attachment_models.MODELS[a.name]
        print(f"Downloading {m['hub']} ({m['size']}) to {attachment_models.folder(a.name)} ...")
        attachment_models.download(a.name)
        print(f"Ready: the chat now {m['use']} on this machine (no restart needed).")
        return
    if a.action == "add":
        p = PRESETS.get(a.name, {"hub": a.name, "dir": a.name.split("/")[-1].lower()})
        out = os.path.join(root, p["dir"])
        use = a.name if a.name in PRESETS else out
        os.makedirs(root, exist_ok=True)
        if os.path.isfile(os.path.join(out, "arch.json")) and not getattr(a, "source", None) and _current(out):
            print(f"{a.name} is already here: {out}. Use it: brahma init --model {use}")
            return
        if getattr(a, "source", None):
            print(f"Copying the converted {a.name} from {a.source} to {out} ...")
            fetch_export(a.source, out)
        else:                                      # Brahma models come converted, from the library (library.py)
            from . import library
            print(f"Downloading {a.name} from the Brahma model library ({library.library_url()}) to {out} ...")
            try:
                library.fetch(p["dir"], out)
            except library.LibraryError as e:
                sys.exit(str(e))
        try:                                       # the models catalog's counts (brahma models catalog)
            from . import catalog
            g = catalog.graph_stats(out) or {}
            print(f"Graph: {g.get('vertices', 0):,} vertices, {g.get('facts', 0):,} facts "
                  f"({g.get('inferred', 0):,} inferred)")
        except Exception as e:
            print(f"(graph counts skipped: {type(e).__name__}: {e})")
        print(f"Ready: {out}. Use it: brahma init --model {use}")
        return
    print("Presets:", ", ".join(f"{k} ({v['hub']}, ~{v['ram_gb']} GB RAM)" for k, v in PRESETS.items()))
    for name in PRESETS:
        d = find_model(name)
        print(f"  {name:8s} {'ready: ' + d if d else 'not downloaded (brahma models add ' + name + ')'}")
    print("Attachment models (run on the chat's node):")
    for name, m in attachment_models.MODELS.items():
        state = "installed: " + attachment_models.folder(name) if attachment_models.installed(name) else f"not installed (brahma models add {name})"
        print(f"  {name:8s} {m['hub']}, {m['use']}, {m['size']}: {state}")
    from .senses import eyes_models as em
    fs = em.file_status()
    ok = all(v["installed"] for v in fs.values())
    print("Eyes (vision-perception, run by the senses host on this machine): " +
          ("installed" if ok else "missing " + ", ".join(k for k, v in fs.items() if not v["installed"]) +
           " (brahma models add vision-perception)"))
    print("Generation models (kind generate, run on this machine; docs/generation.md):", flush=True)
    failed = _generation_models("list")
    print("Voice models (run in the senses host on this machine, docs/voice.md):")
    for name, m in speech.SPEECH_MODELS.items():
        state = "installed: " + speech.model_dir(name) if speech.installed(name) else \
            f"not installed (brahma models add {name})"
        print(f"  {name:8s} {m['name']}, {m['license']}, {m['size']}: {state}")
    print(f"  apple    {speech.APPLE_STT['name']}: " + ("ready (ears listener built)" if speech.apple_stt_available()
          else "needs macOS 26+ and `brahma senses build`"))
    if failed:
        sys.exit(failed)


def _need_capability(ref: str) -> None:
    from . import capabilities
    if not capabilities.enabled(ref):
        sys.exit(capabilities.off_message(ref))


def cmd_capabilities(a) -> None:
    """Brahma's in-the-box capabilities on this machine, and turning them on or off (docs/capabilities.md)."""
    from . import capabilities
    if a.action in ("enable", "disable"):
        if not a.ref:
            sys.exit(f"brahma capabilities {a.action} REF   (for example: perception, perception.vision)")
        try:
            capabilities.set_enabled(a.ref, a.action == "enable")
        except KeyError as e:
            sys.exit(str(e).strip("'\""))
        except ValueError as e:
            sys.exit(str(e))
        print(f"{a.ref} is now {'on' if a.action == 'enable' else 'off'}. Open chat pages show it when reloaded.")
    caps = capabilities.state()
    if capabilities._read() is capabilities.BROKEN:
        print(f"{capabilities.settings_path()} cannot be read: every capability is off until it is fixed or removed.")
    for c in caps:
        print(f"{c['title']} ({c['id']}): {'on' if c['enabled'] else 'off'}"
              f"{'' if c['builtin'] else '   [installed extension]'}")
        print(f"  {c['summary']}")
        for p in c["parts"]:
            st = f"   {p['status']}" if p.get("status") else ""
            print(f"  {p['ref']:<22} {'on ' if p['enabled'] else 'off'}{st}")
    print(f"Settings: {capabilities.settings_path()}")


def cmd_senses(a) -> None:
    """Hearing and speaking on this machine (docs/voice.md)."""
    from .senses import models as speech
    from .senses.client import SensesClient
    act = a.sense
    if act == "eyes" and (a.args[:1] or ["doctor"])[0] != "doctor":
        _need_capability("perception.vision")
    elif act in ("test-mic", "say"):
        _need_capability("perception.hearing")
    if act == "eyes":
        from .senses.eyes_cli import main as eyes
        raise SystemExit(eyes(a.args))
    vp = argparse.ArgumentParser(prog=f"brahma senses {act}")
    vp.add_argument("text", nargs="*", help="say: what to say")
    vp.add_argument("--voice", default=None, help="say: a Kokoro voice (default af_heart; am_michael, bm_fable, ...), or alba or marius (Pocket TTS); for a macOS say voice add --engine say")
    vp.add_argument("--engine", default=None, choices=["kokoro", "pocket", "say"])
    vp.add_argument("--seconds", type=float, default=10.0, help="test-mic: how long to listen")
    o = vp.parse_args(a.args)
    a.text, a.voice, a.engine, a.seconds = o.text, o.voice, o.engine, o.seconds
    if act == "build":
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "build_ears.sh")
        if not os.path.isfile(script):
            sys.exit(f"{script} not found (run from a source checkout)")
        sys.exit(subprocess.call(["/bin/sh", script]))
    if act == "status":
        av = speech.available()
        print("Speech on this machine:")
        print("  hearing  Apple SpeechAnalyzer: " + ("ready" if av["apple_stt"] else
                                                     "not available (macOS 26+ and brahma senses build)"))
        print("           Parakeet TDT 0.6B v3: " + ("installed" if av["stt"] else "not installed (brahma models add stt)"))
        print("           Silero VAD:           " + ("installed" if av["vad"] else "not installed (brahma models add vad)"))
        print("           CED-Tiny (sounds):    " + ("installed" if av["sounds"] else "not installed (brahma models add sounds)"))
        print("  speaking Kokoro-82M:           " + ("installed" if av["tts"] else
                                                     "not in this build" if speech.excluded("tts") else
                                                     "not installed (brahma models add tts)"))
        print("           Pocket TTS:           " + ("installed (voices alba, marius)" if av["pocket"] else
                                                     "not installed (brahma models add pocket)"))
        print("           macOS say:            " + ("available" if av["say"] else "not available"))
        devs = speech.audio_devices()
        if devs:
            print(f"  devices  microphone: {devs.get('microphone', '-')}; speaker: {devs.get('speaker', '-')}")
        c = SensesClient(autostart=False)
        if c.running():
            st = c.call("status", timeout=5)
            print(f"  host     running (pid {st['pid']}): listening={st['listening']} paused={st['paused']} "
                  f"mode={st['mode']} source={st['source']} engine={st['engine']} heard={st['heard']}")
        else:
            print("  host     not running (it starts when a chat page turns voice on)")
        return
    c = SensesClient(timeout=120.0)
    if act == "say":
        text = " ".join(a.text) or "Hello, I am Brahma. I run on this computer."
        args = {"text": text}
        if a.voice:
            args["voice"] = a.voice
        if a.engine:
            args["engine"] = a.engine
        r = c.call("tts", args)
        c.call("play", {"wav_b64": r["wav_b64"]})
        print(f"{r['engine']} ({r['voice']}): {r['audio_s']} s of audio in {r['ms']:.0f} ms (RTF {r['rtf']})")
        time.sleep(r["audio_s"] + 0.8)
        return
    if act == "test-mic":
        print(f"Listening for {a.seconds:.0f} s on this machine's microphone (say something)...")
        st = c.call("listen", {"on": True, "mode": "direct", "page": "cli"})
        print(f"  source={st['source']} engine={st['engine']}")
        if st["source"] != "native":
            print("  The native listener is not available here; the chat page uses the browser microphone instead.")
            c.call("listen", {"on": False})
            return
        t_end = time.time() + a.seconds
        for ev in c.events():
            if time.time() > t_end:
                break
            kind = ev.get("event")
            if kind == "tick":
                c.call("heartbeat", {"page": "cli"}, timeout=5)
            elif kind == "partial":
                print(f"  ... {ev['text']}")
            elif kind == "utterance":
                print(f"  heard: {ev['text']}")
            elif kind == "status" and ev.get("ears_error"):
                print(f"  error: {ev['ears_error']}")
                break
        c.call("listen", {"on": False})
        return


def _p2_args(p) -> None:
    p.add_argument("--public", action="store_true", default=None,
                   help="P2: opt in to the public pool (peer exchange, DHT); off by default")
    p.add_argument("--seed", action="append", default=None, help="P2: seed KEY@IP:PORT or IP:PORT (repeatable)")
    p.add_argument("--relay-via", action="append", default=None,
                   help="P2: behind NAT, register at this relay KEY@IP:PORT (repeatable)")


def cmd_quantize(a) -> None:
    """Ship a model's experts already quantized to a ggml format, so its nodes skip that work."""
    from . import kernels
    d = find_model(a.model) or a.model
    _require_safetensors(d)
    try:
        r = kernels.quantize_experts(d, a.format, a.threads)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    print(f"{a.format}: {r['written']} kernel files written ({r['bytes'] / 1e9:.1f} GB), {r['kept']} already "
          f"current, {r['experts']} experts in {r['seconds']} s.")
    from . import verify
    if r["written"] and os.path.exists(os.path.join(d, verify.RELEASE_FILE)):
        print(f"Nodes checking this model's release use them once it is signed again: brahma release sign {d}")


def cmd_release(a) -> None:
    """Sign a converted model's expert digests with this node's key, check them, or trust a signer."""
    from . import verify
    if a.action == "trust":
        if not identity.valid_key(a.target):
            sys.exit("not an Ed25519 public key (64 hex characters)")
        cfg = load_config()
        keys = sorted(set(cfg.get("release_keys") or []) | {a.target})
        cfg["release_keys"] = keys
        save_config(cfg)
        print(f"Trusted release signers: {len(keys)}. Restart the service to apply.")
        return
    d = find_model(a.target) or a.target
    if a.action == "sign" and os.path.isfile(os.path.join(d, "overlay.json")):     # a variant (overlay.py)
        rel = verify.sign_overlay(d, identity.load_or_create(HOME))
        print(f"Signed overlay {rel['body']['model']} for base {rel['body']['base']}\n"
              f"release {verify.Release(rel).digest}\nsigner  {rel['body']['signer']}")
        return
    from . import weights
    _require_safetensors(d)
    if a.action == "sign":
        rel = verify.sign_release(d, identity.load_or_create(HOME))
        print(f"Signed {len(rel['body']['experts'])} experts and {len(rel['body']['files'])} files: "
              f"{os.path.join(d, verify.RELEASE_FILE)}")
        print(f"release {verify.Release(rel).digest}\nsigner  {rel['body']['signer']}")
        return
    try:                                            # pinned signers (brahma release trust) are enforced
        pinned = set((load_config() if os.path.exists(CONFIG) else {}).get("release_keys") or [])
        rel = verify.load_release(d, pinned or None)
    except verify.IntegrityError as e:
        sys.exit(f"release manifest refused: {e}")
    if rel is None:
        sys.exit(f"no {verify.RELEASE_FILE} in {d} (brahma release sign {d})")
    import glob
    bad = []
    for path in sorted(glob.glob(os.path.join(d, "experts", "*" + weights.EXPERT_EXT))):
        eid = os.path.basename(path)[:-len(weights.EXPERT_EXT)]
        try:
            rel.check_expert(eid, weights.read_bytes(path))       # raw bytes: nothing is parsed first
        except verify.IntegrityError:
            bad.append(eid)
    bad += [n for n in rel.files if not rel.check_file(d, n)]
    bad += rel.unlisted(d)                            # the node refuses these too
    print(f"release {rel.digest} signed by {rel.signer}"
          + ("" if rel.trusted else "\nUNTRUSTED signer: no release key is pinned, so this only shows the files "
             "match what that key signed. Pin the signer you expect: brahma release trust KEY"))
    print(f"{len(rel.experts) - len([b for b in bad if b in rel.experts])}/{len(rel.experts)} experts match"
          + (f"; MISMATCH: {', '.join(bad[:10])}" if bad else ""))
    if bad:
        sys.exit(1)


def cmd_remote(a) -> None:
    """Serve the chat to a team over HTTPS, with sign-in (brahma/auth, docs/sign-in.md)."""
    from .auth.cli import remote
    sys.exit(remote(a.args))


def cmd_license(a) -> None:
    """The commercial license that turns on enterprise features (brahma/licensing.py)."""
    from .auth.cli import license_cmd
    sys.exit(license_cmd(a.args))


def cmd_connectors(a) -> None:
    """MCP connectors (docs/connectors.md): brahma-expertd's command."""
    from . import controlclient
    sys.exit(controlclient.run_command(["connectors", a.action, *([a.id] if a.id else [])]))


def cmd_import(a) -> None:
    """Claude or ChatGPT history into Brahma's chats and a context folder (claude_import.py, chatgpt_import.py)."""
    from . import chatgpt_import, chats, claude_import as ci, importweb
    if a.what == "chatgpt" and (a.code or not a.export):
        sys.exit(f"Say which file to import:\n  brahma import chatgpt EXPORT.zip\n      (get it at {chatgpt_import.EXPORT_HOWTO})")
    if not a.export and not a.code:
        sys.exit("Say what to import:\n  brahma import claude EXPORT.zip   chats, projects and memories from claude.ai "
                 f"and the Claude apps\n      (get it at {ci.EXPORT_HOWTO})\n"
                 "  brahma import claude --code       this machine's Claude Code sessions and memory files\n"
                 "Both can be given at once; add --dry-run to see the counts first.")
    jobs = []
    try:
        if a.what == "chatgpt":
            jobs.append(("ChatGPT export", chatgpt_import.read_chatgpt(a.export), "ChatGPT"))
        elif a.export:
            jobs.append(("claude.ai export", ci.read_claude_ai(a.export), "Claude"))
        if a.code:
            jobs.append(("Claude Code", ci.read_claude_code(a.claude_dir), "Claude Code"))
    except (OSError, ValueError) as e:
        sys.exit(f"not imported: {e}")
    for label, bundle, group in jobs:
        try:
            r = ci.bring_in(bundle, group, into=a.what, chats_too=not a.no_chats, dry_run=a.dry_run)
        except (OSError, ValueError) as e:
            sys.exit(f"{label}: not imported: {e}")
        print(f"{label}: {r['conversations']} conversations ({r['split']} split into parts), "
              f"{r['context_files']} context files" + (" [dry run, nothing written]" if a.dry_run else ""))
        if "added" in r:
            print(f"  chats: {r['added']} added, {r['updated']} updated, {r['removed']} old parts removed"
                  + (f", in the group \"{r['group']}\"" if r.get("group") else ""))
            if r["full"]:
                print(f"  {r['full']} older ones did not fit (the chat store holds {chats.MAX_CHATS}); they are in the archive")
        for n in r["notes"]:
            print(f"  note: {n}")
        if (not a.dry_run and os.path.isdir(os.path.dirname(knowledge_path()))
                and (not os.path.exists(CONFIG) or load_config().get("knowledge", "on") == "on")):
            print(f"  facts: {importweb.learn(bundle, knowledge_path())} new in the knowledge store (docs/knowledge.md)")
    if not a.dry_run:
        print(f"Archive and context: {ci.import_dir(a.what)}  (attach context files to a chat to use them)")
def cmd_bot(a) -> None:
    """A web task in Chrome (docs/bot.md): brahma-expertd's command."""
    from . import banner, controlclient
    banner.show()
    args = ["bot", "--browser", a.browser, "--max-steps", str(a.max_steps)]
    for site in a.allow_site:
        args += ["--allow-site", site]
    if a.auto:
        args.append("--auto")
    sys.exit(controlclient.run_command([*args, "--", *a.task]))


def cmd_code(a) -> None:
    """Brahma Code (docs/code.md): brahma-expertd's command; on its own, the full-screen interface."""
    from . import banner, controlclient
    if a.code_cmd == "run":
        banner.show()
    args = ["code", a.code_cmd or "open", *(x for x in (getattr(a, "name", None), getattr(a, "task", None)) if x)]
    args += getattr(a, "options", None) or []
    for glob in getattr(a, "allow_path", []):
        args += ["--allow-path", glob]
    sys.exit(controlclient.run_command([*args, "--repo", a.repo]))


def cmd_mcp(a) -> None:
    """Brahma as an MCP server for Claude Desktop and Claude Code (brahma-expertd, docs/mcp-server.md)."""
    from . import controlclient
    sys.exit(controlclient.run_command(["mcp", a.action]))


def _mybrahma_agent():
    """The CLI's Agent. A LAN mesh key it replaces (an eviction, a rekey its heartbeat answers, this device
    leaving the account) lands in config.json only, so it asks the running node to restart onto it."""
    from .mybrahma.agent import Agent
    ag = Agent(HOME)
    ag.on_mesh_key = _node_reload_mesh_key
    return ag


def _node_reload_mesh_key(reason: str) -> None:
    """POST /api/mybrahma/reload on this machine's node: it restarts when it runs on another mesh key."""
    from .auth import local
    r = {}
    try:
        with open(CONFIG) as f:
            port = dash_port(json.load(f))
        h = local.headers(port, HOME)
        if h:                                     # no launch key on disk: no node running here
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/mybrahma/reload", data=b"{}",
                                         headers={**h, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                r = json.loads(resp.read())
    except (OSError, ValueError, KeyError):
        pass
    if r.get("restarting"):
        print(f"LAN mesh key replaced ({reason}): the running node restarts to use it.")
    else:
        print(f"LAN mesh key replaced ({reason}) in {CONFIG}. No running node took it: if one runs here, "
              "restart it to use the new key (brahma service restart).")


def cmd_get_key(a) -> None:
    """brahma get-key: an activation key by email, without the website. With --json (the desktop app) one
    step: {"email", "name"} or {"email", "code"} on stdin, {"message"?} or {"error"} on stdout."""
    from .mybrahma.agent import AgentError
    ag = _mybrahma_agent()
    if a.json:
        try:
            q = json.loads(sys.stdin.read(4096))
            out = ag.get_key(*(str(q.get(k) or "") for k in ("email", "name", "code")), url=a.url)
        except (AgentError, ValueError) as e:
            out = {"error": str(e)}
        print(json.dumps(out))
        return
    try:
        email = a.email or input("Email: ")
        ag.get_key(email, name=a.name or input("Your name: "), url=a.url)
        r = ag.get_key(email, code=input(f"Enter the 6-digit code sent to {email}: ") or "-", url=a.url)
    except (AgentError, ValueError) as e:
        sys.exit(f"No key was sent: {e}")
    except (EOFError, KeyboardInterrupt):
        sys.exit(1)
    print(r["message"])
    if r["key"] in ("sending", "sent"):
        print("Then run: brahma activate KEY")


def cmd_activate(a) -> None:
    """brahma activate KEY / brahma pair LINK: join a Mybrahma account (docs/design/mybrahma-app.md)."""
    from .mybrahma.agent import AgentError
    from .mybrahma.api import MothershipError
    ag = _mybrahma_agent()
    print("Measuring this machine (a few seconds)...", flush=True)
    try:
        if hasattr(a, "key"):
            r = ag.activate(a.key, url=a.url, name=a.name, contribution=a.contribute or None)
        else:
            r = ag.pair(a.link, url=a.url, name=a.name, contribution=a.contribute or None)
    except (AgentError, ValueError) as e:
        sys.exit(f"Not {'activated' if hasattr(a, 'key') else 'paired'}: {e}")
    node = r.get("node") or {}
    print(f"{'Activated' if r['how'] == 'activate' else 'Paired'}: {title(node.get('name'), ag.ident.ring_id)}.")
    try:
        ag.speed_test()
    except (AgentError, MothershipError):
        pass                                      # the node measures again later
    try:
        ag.heartbeat()
    except AgentError as e:
        print(f"First heartbeat didn't go through ({e}); the node retries every 15 minutes.")
    print("The certificate is in", os.path.join(HOME, "mybrahma"), "and renews itself while the node runs.")


def _account_devices(ag) -> list[dict] | None:
    from .mybrahma.agent import AgentError
    if not ag.activated():
        return None
    try:
        return ag.devices(refresh=True)
    except AgentError as e:
        print(f"(mothership: {e}; showing the last list)", file=sys.stderr)
        return list(ag.store.state().get("devices") or [])


def _print_qr(text: str) -> None:
    """A QR code in the terminal, for a phone's camera."""
    import segno
    segno.make(text, error="m").terminal(compact=True)


def _account_action(a) -> None:
    from .mybrahma.agent import AgentError
    ag = _mybrahma_agent()
    if a.action == "add":
        try:
            r = ag.pairing_link()
        except AgentError as e:
            sys.exit(str(e))
        print("On the new device: open this link, scan the code, or run  brahma pair <link>")
        print("It works once, for 10 minutes. Anyone with it can add a device to your account until then.\n")
        _print_qr(r["link"])
        print(r["link"])
        return
    if not a.target:
        sys.exit(f"usage: brahma device {a.action} NAME|ID   (brahma device list shows them)")
    if not ag.activated():
        sys.exit("This node isn't activated, so it has no account devices (brahma activate KEY).")
    try:
        r = ag.unpair(a.target) if a.action == "unpair" else ag.evict(a.target)
    except AgentError as e:
        sys.exit(str(e) if e.code == "mesh_key_not_saved" else f"Not {a.action}ed: {e}")
    t = r.get("target") or {}
    if t.get("public_key") == ag.ident.key:
        print("This device left your account. To use it again, pair it from another of your devices. If it was the "
              "only one, the key from your activation email works again: brahma activate KEY")
        return
    print(f"{'Unpaired' if a.action == 'unpair' else 'Evicted'} {title(t.get('name') or a.target, device_id(t))}. Its certificate is revoked.")
    if a.action == "evict":
        print(f"Your LAN mesh key was replaced and sent to your other {r.get('mesh_keys_stored', 0)} device(s); "
              "phones and tablets attached for expert hosting pair again (brahma device pair).")


def cmd_telemetry(a) -> None:
    """Feature-use counts (brahma/usage.py) in the Mybrahma heartbeat. The heartbeat itself always runs:
    it keeps this node's certificate valid."""
    if a.action != "status":
        try:
            usage.set_enabled(a.action == "on", HOME)
        except (OSError, ValueError) as e:
            sys.exit(f"{CONFIG} could not be read or written, so nothing was changed ({e})")
    on = usage.enabled(HOME)
    print(f"Feature-use counts are {'on' if on else 'off'}. " + (
        "Each heartbeat sends how many times each feature was used (feature names and counts only, never "
        "prompts, replies or files). Turn them off: brahma telemetry off" if on else
        "Heartbeats still run, to keep this node's certificate valid. Turn counts back on: brahma telemetry on"))


def cmd_device(a) -> None:
    """Phones and tablets as light expert hosts (docs/attach-protocol.md), and the account's devices
    (brahma/mybrahma)."""
    from .devices.registry import DeviceRegistry
    cfg = json.load(open(CONFIG)) if os.path.exists(CONFIG) else {}
    if a.action == "run":
        return _device_run(a)
    if a.action in ("add", "unpair", "evict"):
        return _account_action(a)
    if a.action == "https":
        return _device_https(a, cfg)
    reg = DeviceRegistry(HOME, cfg.get("mesh_key") or os.environ.get("BRAHMA_CLUSTER_KEY"))   # as the node gets it
    if a.action == "pair":
        from .devices import wire
        port = a.port or cfg.get("devices_port") or DEVICES_PORT
        host = a.host or (cfg.get("host") if cfg.get("lan") else None) or lan_ip()
        did, key = reg.pair(a.name or "")
        link = wire.Link(host, int(port), did, key, int(cfg.get("node_id") or 0), a.name or "")
        names = _https_status(cfg)
        secure = wire.secure_browser_url(link, names["url"]) if names and names["state"] == "ok" else None
        print(f"Paired {did}" + (f" ({a.name})" if a.name else "") + ". Scan the code with the device's camera, on "
              "the same Wi-Fi, and open it in the browser. Nothing to install: it serves while the tab is on screen.")
        print("The code and the links hold the device's key: show them only on your own screen.\n")
        _print_qr(secure or wire.browser_url(link))
        print((secure or wire.browser_url(link)) + "\n")
        if secure:
            print("If that page does not open, use this plain address instead (fallback: no screen wake lock):")
            print(wire.browser_url(link) + "\n")
        elif names and names["state"] != "off":
            print(f"No secure address yet: {names['message']} (brahma device https)\n")
        print("For the Brahma app on iPhone, iPad or Android, paste this link in the app instead:")
        print(link.url() + "\n")
        if cfg and not cfg.get("lan") and not a.host:
            print("This node listens on this machine only. Run `brahma init --lan` so a phone or tablet can reach it.")
        if cfg and not cfg.get("devices_port"):
            cfg["devices_port"] = int(port)
            save_config(cfg)
            print(f"Devices port {port} is now on in {CONFIG}. Restart the node to open it: brahma service restart")
        return
    if a.action == "list":
        ag = _mybrahma_agent()                    # its heartbeat may answer a rekey
        acct = _account_devices(ag)
        if acct is not None:
            print("Your account's devices:")
            for d in acct:
                me = "  (this one)" if d.get("public_key") == ag.ident.key else ""
                seen = "online" if d.get("online") else ("last seen " + str(d.get("last_seen") or "?")[:16])
                print(f"  {str(d.get('public_key', ''))[:16]}  {_safe(title(d.get('name'), device_id(d)), 36):36}  "
                      f"{_safe(d.get('platform') or '?', 8):8}  {seen}{me}")
            print("\nAttached for expert hosting:")
        rows = reg.list()
        if not rows:
            print("No paired devices. Pair one: brahma device pair --name \"Galaxy Tab\"")
        for d in rows:
            when = time.strftime("%Y-%m-%d", time.localtime(d["created"])) if d.get("created") else "?"
            state = "revoked " + time.strftime("%Y-%m-%d", time.localtime(d["revoked"])) if d.get("revoked") else "paired"
            print(f"{d['id']}  {_safe(d.get('name') or '-', 32):32}  {when}  {state}")
        return
    if a.action == "revoke":
        if not a.target:
            sys.exit("usage: brahma device revoke ID")
        if reg.revoke(a.target):
            print(f"Revoked {a.target}. A running node closes its connection within a few seconds.")
        else:
            sys.exit(f"No paired device {a.target!r} (brahma device list).")


def _https_run(cfg: dict, renew: bool = False) -> dict | None:
    """The node HTTPS name's status (docs/node-https.md), from `brahma-expertd https`, which keeps the
    name and its certificate for the devices port, as the node runs it; `renew` first publishes the
    addresses and asks for a new certificate. None: no brahma-expertd, or no answer from it."""
    from .controlclient import find_binary
    exe = find_binary()
    if exe is None:
        return None
    port = int(cfg.get("devices_tls_port") or int(cfg.get("devices_port") or DEVICES_PORT) + 1)
    argv = [exe, "https", "--home", HOME, "--port", str(port)]
    bind = cfg.get("devices_bind") or (None if cfg.get("lan") else cfg.get("host"))
    argv += ["--bind", bind] if bind else []
    names = config.node_names(cfg.get("node_api"), cfg.get("node_domain"))
    argv += ["--domain", names[1]] if names else []
    argv += ["--renew"] if renew else []
    env = {**os.environ, "BRAHMA_NODE_API": names[0] if names else ""}
    try:
        out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=300).stdout
        st = json.loads(out.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None
    return st if isinstance(st, dict) else None


def _https_status(cfg: dict) -> dict | None:
    if not config.node_names(cfg.get("node_api"), cfg.get("node_domain")):
        return None
    st = _https_run(cfg)
    return st if st and "error" not in st else None


def _device_https(a, cfg: dict) -> None:
    """brahma device https [--renew]: the node's HTTPS name, its certificate and the last renewal error."""
    if a.renew:
        if not config.node_names(cfg.get("node_api"), cfg.get("node_domain")):
            sys.exit("Secure names are off: \"node_api\" in ~/.brahma/config.json (or BRAHMA_NODE_API) is empty. "
                     "Remove it, then run this again (docs/node-https.md).")
        print("Publishing this node's LAN addresses and asking for a certificate (this can take up to two "
              "minutes) ...")
    st = _https_run(cfg, renew=a.renew)
    if st is None:
        sys.exit("Secure names need brahma-expertd, and this install has none (BRAHMA_EXPERTD).")
    if "error" in st:
        sys.exit(f"Secure names: {st['error']}")
    when = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "-"   # noqa: E731
    print(f"Name          {st['name']}")
    print(f"Secure page   {st['url']}/brahma/host" if st["url"] else "Secure page   -")
    print(f"State         {st['state']}" + (f": {st['message']}" if st["message"] else ""))
    print(f"Expires       {when(st['not_after'])}")
    print(f"Renews        {when(st['renew_at'])}")
    print(f"Last renewal  {when(st['last_renewal'])}")
    print(f"Last error    {st['last_error'] or '-'}")
    if st["next_attempt"]:
        print(f"Next try      {when(st['next_attempt'])}")
    addrs = ", ".join(st["a"] + st["aaaa"]) or "-"
    print(f"Addresses     {addrs}" + (f" (last update failed: {st['dns_error']})" if st["dns_error"] else ""))
    if st["state"] == "off":
        print("\nTurn it on: remove the empty \"node_api\" from ~/.brahma/config.json (or BRAHMA_NODE_API), then "
              "brahma service restart.")
    if a.renew and st["state"] != "ok":
        sys.exit(1)


def _device_run(a) -> None:
    import asyncio
    import getpass
    import logging
    try:
        import websockets  # noqa: F401
    except ImportError:
        sys.exit("A device needs the websockets package: pip install 'brahma-mesh[devices]'")
    from .devices.client import AuthError, DeviceClient, Refused
    link = a.target if a.target and a.target != "-" else os.environ.get("BRAHMA_DEVICE_LINK", "")
    if not link:
        link = getpass.getpass("Pairing link (not echoed): ").strip()   # keeps the key out of shell history
    try:
        client = DeviceClient(link, budget_mb=a.budget_mb, max_inflight=a.max_inflight)
    except (ValueError, KeyError) as e:
        sys.exit(f"Not a pairing link: {e}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Device {client.link.device_id}: attaching to {client.link.host}:{client.link.port} "
          f"with {client.budget / 2**20:.0f} MB of expert weights (FP16). Ctrl+C to stop.", flush=True)

    async def main():
        loop = asyncio.get_running_loop()
        osplat.on_stop(loop, lambda: asyncio.ensure_future(client.stop("stopped by the user")))
        try:
            await client.run()
        finally:
            client.close()
    try:
        asyncio.run(main())
    except Refused as e:
        sys.exit(f"The parent refused this device: {e}")
    except AuthError as e:
        sys.exit(f"Stopped: {e}. Pair again on the parent (brahma device pair).")


def _utf8_reexec() -> int:
    """Windows: run this command again in Python's UTF-8 mode. Brahma reads and writes its text
    files (chats, settings, config) without naming an encoding, which is UTF-8 on macOS and Linux
    but the ANSI code page on Windows unless UTF-8 mode is on."""
    import signal
    from .winservice import RESTART_EXIT
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl+C reaches the child, which stops cleanly
    env = dict(os.environ, BRAHMA_RESTARTER="1")    # models_api.reexec: exit 75 and this starts it again
    while True:
        rc = subprocess.call([sys.executable, "-X", "utf8", "-m", "brahma.cli", *sys.argv[1:]], env=env)
        if rc != RESTART_EXIT:
            return rc


def greet() -> bool:
    """`brahma` on its own, in a terminal: the egg and where to start. -> False when stdout isn't a terminal."""
    from . import banner
    if not banner.in_terminal():
        return False
    banner.show(turns=4)
    print("brahma open     chat in your browser\n"
          "brahma code     write code with this computer's model\n"
          "brahma bot      do a task on the web\n"
          "brahma --help   everything else")
    return True


def main(argv=None) -> None:
    if osplat.WINDOWS and argv is None and not sys.flags.utf8_mode:
        sys.exit(_utf8_reexec())
    ap = argparse.ArgumentParser(prog="brahma", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version",
                    version=f"brahma {version.__version__} (Brahma protocol {version.PROTOCOL})")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("init", help="configure this machine's node")
    p.add_argument("--model", default=None, help=f"preset ({', '.join(PRESETS)}) or a converted model "
                                               f"directory (default: the configured one, else {DEFAULT_MODEL}, or {SMALL_MODEL} under 16 GB)")
    p.add_argument("--lan", action="store_true", default=None,
                   help="listen on the LAN so other machines can join (the default for a new node)")
    p.add_argument("--local-only", dest="lan", action="store_false",
                   help="this machine only: no LAN port, no discovery, no automatic LAN mesh")
    p.add_argument("--key", default=None, help=argparse.SUPPRESS)
    p.add_argument("--allow-weak-key", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=None, help="node port (default 47101)")
    p.add_argument("--dashboard-port", type=int, default=None, help="dashboard port (default 8077)")
    p.add_argument("--cache-pct", type=int, default=None, help="share of RAM for the expert cache (default 25)")
    p.add_argument("--model-graph", default=None, choices=["facts", "off"])
    p.add_argument("--mothership", action="append", default=None,
                   help="probe server host:port to calibrate the network against (repeatable)")
    p.add_argument("--federation-port", type=int, default=None, help=f"TLS port for internet peers ({FEDERATION_PORT})")
    p.add_argument("--public-host", default=None, help="address internet peers use to reach this machine")
    p.add_argument("--zone", default=None, help="zone label for placement (default: one zone per peer)")
    _p2_args(p)
    p.add_argument("--seed-node", action="store_true", default=None, help="P2: serve peer exchange as a seed")
    p.add_argument("--relay-port", type=int, default=None, help="P2: relay TCP for peers behind NAT on this port")
    p.add_argument("--private", dest="public", action="store_false", default=None, help="P2: leave the public pool")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("run", help="run in the foreground")
    # The Mybrahma app's marker on the nodes it starts, so it stops only those (desktop/src-tauri/src/migrate.rs).
    p.add_argument("--mybrahma-node", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("service", help="install or remove the background service")
    p.add_argument("action", choices=["install", "uninstall", "restart"])
    p.set_defaults(fn=cmd_service)
    sub.add_parser("start").set_defaults(fn=cmd_start_stop)
    sub.add_parser("stop").set_defaults(fn=cmd_start_stop)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    p = sub.add_parser("open", help="open the dashboard in a browser (with a one-time launch link)")
    p.add_argument("page", nargs="?", default="chat", choices=["chat", "explore", "graph", "viz", "network", "operator", "connectors", "marketplace", "settings", ""])
    p.add_argument("--print", action="store_true", help="print the one-time link instead of opening a browser")
    p.add_argument("--port", type=int, default=None, help="dashboard port (default: the configured one)")
    p.set_defaults(fn=cmd_open)
    sub.add_parser("logs").set_defaults(fn=cmd_logs)
    p = sub.add_parser("knowledge", help="facts read out of chats: stats, query, forget")
    p.add_argument("action", nargs="?", default="stats", choices=["stats", "query", "forget", "import"])
    p.add_argument("--scope", default="", help="whose facts: owner (your own chats) or an account id; default: imported ones")
    p.add_argument("--file", default=None, help="import: a TSV (s<TAB>p<TAB>o) or JSON file of facts")
    p.add_argument("--source", default="curated", help="import: the facts' source kind (BMP filters on it)")
    p.add_argument("--confidence", type=float, default=0.9, help="import: confidence of the imported facts")
    p.add_argument("--all-scopes", action="store_true", help="stats: every scope together")
    p.add_argument("--s", default=None, help="query: subject")
    p.add_argument("--p", default=None, help="query: predicate")
    p.add_argument("--o", default=None, help="query: object")
    p.add_argument("--min-confidence", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(fn=cmd_knowledge)
    p = sub.add_parser("meshlink", help="knowledge exchange with partner meshes under BMP agreements (meshlink.json)")
    p.add_argument("action", choices=["serve", "ask", "key"])
    p.add_argument("--partner", default=None, help="ask: the partner mesh id in meshlink.json")
    p.add_argument("--question", default=None, help="ask: the question; only the terms it names are sent")
    p.add_argument("--store", default=None, help="the knowledge store (default: this node's)")
    p.set_defaults(fn=cmd_meshlink)
    sub.add_parser("update", help="show the installed version and how to update by hand").set_defaults(fn=cmd_update)
    sub.add_parser("key").set_defaults(fn=cmd_key)
    p = sub.add_parser("memory", help="prompt K/V snapshots earlier versions left on disk: status, clear")
    p.add_argument("action", nargs="?", default="status", choices=["status", "clear"])
    p.set_defaults(fn=cmd_memory)
    sub.add_parser("id", help="print this node's public key").set_defaults(fn=cmd_id)
    p = sub.add_parser("peer", help="allowlist peers outside the LAN")
    p.add_argument("action", choices=["add", "list", "remove", "trust", "untrust"])
    p.add_argument("args", nargs="*", help="add: HOST:PORT KEY [ID]; remove, trust, untrust: KEY")
    p.add_argument("--trusted", action="store_true",
                   help="add: the peer may compute private requests and the first and last layers")
    p.add_argument("--public", action="store_true",
                   help="add: a stranger (e.g. found in the public pool): probation and the per-key and "
                        "per-subnet layer caps apply whatever its own record says")
    p.set_defaults(fn=cmd_peer)
    p = sub.add_parser("receipts", help="signed work receipts and accounting (no payouts)")
    p.add_argument("action", choices=["list", "verify", "export", "on", "off", "publish", "mirror"])
    p.add_argument("args", nargs="*", help="list/verify/export: log files (default: this node's); "
                                           "publish: on|off; mirror: NODE_ID... | all | none")
    p.add_argument("--limit", type=int, default=20, help="list: the last N batches")
    p.add_argument("--batches", action="store_true", help="export: include the raw batches")
    p.set_defaults(fn=cmd_receipts)
    p = sub.add_parser("join", help="join another node's mesh on this network, or the public pool")
    p.add_argument("key", nargs="?", default=None)
    p.add_argument("--allow-weak-key", action="store_true",
                   help="join a mesh whose key is easy to guess (change that key on every node soon)")
    _p2_args(p)
    p.add_argument("--port", type=int, default=None, help="default: the configured port, else 47101")
    p.add_argument("--dashboard-port", type=int, default=None, help="default: the configured one, else 8077")
    p.set_defaults(fn=cmd_join)
    p = sub.add_parser("net", help="measure this machine's links, latency, hops and bandwidth")
    p.add_argument("--mothership", action="append", default=None)
    p.add_argument("--budget", type=float, default=8.0, help="seconds for the whole probe")
    p.add_argument("--open", action="store_true", help="probe an open server (no mesh key)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_net)
    p = sub.add_parser("lan", help="meshes that form by themselves: requests, approve, deny, auto on|off, "
                                   "peer add|remove|list IP")
    p.add_argument("action", nargs="?", default="status", choices=["status", "approve", "deny", "auto", "peer"])
    p.add_argument("target", nargs="?", help="approve, deny: the request ID; auto: on or off; peer: add, remove or list")
    p.add_argument("value", nargs="?", help="peer add, remove: the other machine's IP address on this network")
    p.set_defaults(fn=cmd_lan)
    p = sub.add_parser("probe-server", help="answer network probes from other nodes (be a mothership)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=47110)
    p.add_argument("--open", action="store_true", help="no key required (public, rate-limited)")
    p.set_defaults(fn=cmd_probe_server)
    p = sub.add_parser("senses", help="the chat's senses: voice (status, build, test-mic, say) and eyes")
    p.add_argument("sense", nargs="?", default="status", choices=["status", "build", "test-mic", "say", "eyes"])
    p.add_argument("args", nargs=argparse.REMAINDER, help="say: TEXT [--voice V] [--engine kokoro|pocket|say]; "
                                                          "test-mic: [--seconds N]; eyes: doctor|look|watch ...")
    p.set_defaults(fn=cmd_senses)
    p = sub.add_parser("capabilities", help="in-the-box capabilities such as Brahma Perception: list, enable, disable")
    p.add_argument("action", nargs="?", default="list", choices=["list", "enable", "disable"])
    p.add_argument("ref", nargs="?", help="a capability or part: perception, perception.vision, perception.hearing")
    p.set_defaults(fn=cmd_capabilities)
    p = sub.add_parser("models")
    p.add_argument("action", nargs="?", default="list", choices=["list", "add", "use", "catalog", "rebalance", "personalize"])
    p.add_argument("name", nargs="?", default=None,
                   help=f"preset or library model (default: {DEFAULT_MODEL}, or {SMALL_MODEL} under 16 GB; catalog: every converted model)")
    p.add_argument("--recompute", action="store_true",
                   help="catalog: count each model's graph again even when the cached counts are current")
    p.add_argument("--json", dest="json_out", default=None,
                   help="catalog: also write the records to this file (scripts/models_page.py builds the site page)")
    p.add_argument("--from", dest="source", default=None,
                   help="copy a converted model from an s3:// prefix or a directory instead of the library")
    p.add_argument("--keep-source", action="store_true",
                   help="add image or video: keep the verified download after quantizing (FLUX: about 32 GB)")
    p.add_argument("--text", nargs="+", default=None,
                   help="rebalance: files or directories of text like what this model will serve; personalize: "
                        "files to learn from instead of the chats saved on this machine")
    p.add_argument("--out", default=None,
                   help="rebalance, personalize: the new model's directory (default: NAME-balanced, NAME-personal)")
    p.add_argument("--keep", type=float, default=0.75, help="personalize: share of each layer's experts to keep")
    p.add_argument("--alpha", type=float, default=1.0, help="rebalance: strength of the balance loss")
    p.add_argument("--steps", type=int, default=None,
                   help="rebalance, personalize: training steps (default: 200; personalize: one pass over the text)")
    p.add_argument("--max-loss-rise", type=float, default=None,
                   help="rebalance, personalize: save only if the loss on held-out text rises by at most this many "
                        "percent (default: 1, 2)")
    p.set_defaults(fn=cmd_models)
    p = sub.add_parser("generate", help="make a picture, clip or sound with this node's models (docs/generation.md)")
    p.add_argument("task", choices=["image", "video", "speech", "music"])
    p.add_argument("prompt", help="what to make (speech: the text to read)")
    p.add_argument("--out", "-o", default=None)
    p.add_argument("--model", default=None, help="a model id from `brahma models` (default: the best installed)")
    p.add_argument("--size", default=None, help="image, video: WIDTHxHEIGHT or one number")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--frames", type=int, default=None, help="video: frames (4k+1)")
    p.add_argument("--seconds", type=float, default=None, help="music: length")
    p.add_argument("--voice", default=None, help="speech: a Kokoro voice, such as am_michael")
    p.add_argument("--from-image", dest="from_image", default=None, help="image: start from this picture")
    p.add_argument("--strength", type=float, default=None, help="with --from-image: 0.05 (keep) to 1 (redraw)")
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("quantize", help="ship a model's experts pre-quantized to a ggml format (q4_k etc.)")
    p.add_argument("model", help="model preset or directory")
    p.add_argument("--format", default="q4_k", choices=["q8_0", "q6_k", "q5_k", "q4_k"])
    p.add_argument("--threads", type=int, default=0, help="worker threads (default: every core)")
    p.set_defaults(fn=cmd_quantize)
    p = sub.add_parser("release", help="sign or check a model's expert digests, or trust a release signer")
    p.add_argument("action", choices=["sign", "verify", "trust"])
    p.add_argument("target", help="sign/verify: model preset or directory; trust: signer's public key")
    p.set_defaults(fn=cmd_release)
    p = sub.add_parser("remote", help="serve the chat to a team over HTTPS, with sign-in (docs/sign-in.md)")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_remote)
    p = sub.add_parser("license", help="the commercial license for enterprise features: status, install, remove")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_license)
    p = sub.add_parser("connectors", help="MCP connectors: list, discover, catalog, add, remove")
    p.add_argument("action", nargs="?", default="list", choices=["list", "discover", "catalog", "add", "remove"])
    p.add_argument("id", nargs="?", help="add: catalog id; remove: installed id")
    p.set_defaults(fn=cmd_connectors)
    p = sub.add_parser("plugins", help="skill packs from the marketplace: list, catalog, show, enable, disable, "
                                       "level, install, remove (docs/plugins.md)")
    p.add_argument("action", nargs="?", default="list",
                   choices=["list", "catalog", "show", "enable", "disable", "level", "install", "remove"])
    p.add_argument("id", nargs="?")
    p.add_argument("value", nargs="?", help="enable/disable: one of chat, bot, code (default all); level: the level")
    p.set_defaults(fn=cmd_plugins)
    p = sub.add_parser("review", help="review a code change with this node's model and the code plugins (Ponytail)")
    p.add_argument("--repo", default=".", help="the git repository (default: here)")
    p.add_argument("--base", help="review BASE...HEAD, e.g. main")
    p.add_argument("--staged", action="store_true", help="review staged changes")
    p.add_argument("--diff", help="review this diff file instead (- for stdin)")
    p.add_argument("--tests", metavar="CMD", help="run this test command first and show its result in the band")
    p.add_argument("--effort", default=None, help="the chat's effort level")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("code", help="Brahma Code: write code with this node's model, full screen, or from a spec (docs/code.md)")
    p.set_defaults(fn=cmd_code)
    p.add_argument("--repo", default=".", help="the project (default: here)")
    cs = p.add_subparsers(dest="code_cmd")
    ck = cs.add_parser("check", help="whether the full-screen interface can open here")
    q = cs.add_parser("init", help="write foundation steering (.brahma/steering/) read from the repository")
    r = cs.add_parser("new", help="start a spec from templates in .brahma/specs/NAME/")
    r.add_argument("name")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--bugfix", dest="options", action="append_const", const="--bugfix",
                   help="a bug report (current, expected, unchanged behavior)")
    g.add_argument("--quick", dest="options", action="append_const", const="--quick", help="tasks only")
    g.add_argument("--design-first", dest="options", action="append_const", const="--design-first",
                   help="design.md first")
    li = cs.add_parser("lint", help="check a spec: EARS criteria, numbering, vague words, untested criteria")
    li.add_argument("name")
    st = cs.add_parser("status", help="specs, tasks, steering, commands and the sandbox")
    ru = cs.add_parser("run", help="do a spec's next task (or TASK, or --all), one commit per task")
    ru.add_argument("name")
    ru.add_argument("task", nargs="?", help="a task id, e.g. 2.1 (default: the next task)")
    ru.add_argument("--all", dest="options", action="append_const", const="--all",
                    help="every task left, in order (optional ones skipped)")
    g = ru.add_mutually_exclusive_group()
    g.add_argument("--autopilot", dest="options", action="append_const", const="--autopilot",
                   help="edits run; you review each task's commit (default)")
    g.add_argument("--supervised", dest="options", action="append_const", const="--supervised", help="each edit asks")
    ru.add_argument("--allow-path", action="append", default=[], metavar="GLOB",
                    help="supervised: change paths matching GLOB without asking (protected paths still ask)")
    for s in (q, r, li, st, ru, ck):               # SUPPRESS: a --repo before the command stands
        s.add_argument("--repo", default=argparse.SUPPRESS, help="the project (default: here)")
    p = sub.add_parser("import", help="bring Claude or ChatGPT chats into Brahma (docs/import.md)")
    p.add_argument("what", choices=["claude", "chatgpt"])
    p.add_argument("export", nargs="?", help="the claude.ai or ChatGPT data export: .zip or its folder")
    p.add_argument("--code", action="store_true", help="also this machine's Claude Code sessions and memory")
    p.add_argument("--claude-dir", default=None, help="Claude Code's folder (default: CLAUDE_CONFIG_DIR or ~/.claude)")
    p.add_argument("--no-chats", action="store_true", help="write the archive and context folder only")
    p.add_argument("--dry-run", action="store_true", help="read and count; write nothing")
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("bot", help="Brahma Bot: do a web task in Chrome with this node's model (docs/bot.md)")
    p.add_argument("task", nargs="+", help="what to do, in plain words")
    p.add_argument("--browser", choices=("user", "bot"), default="user",
                   help="user: your Chrome and its sign-ins, through the Playwright Extension; "
                        "bot: the bot's own Chrome profile (~/.brahma/bot/chrome)")
    p.add_argument("--allow-site", action="append", default=[], metavar="HOST",
                   help="act on this site without asking (repeatable; www.example.com is a different site "
                        "from example.com). Uploads and closing tabs always ask")
    p.add_argument("--auto", action="store_true",
                   help="act on every site without asking (uploads and closing tabs still ask; never runs page scripts)")
    p.add_argument("--max-steps", type=int, default=25)
    p.set_defaults(fn=cmd_bot)
    p = sub.add_parser("mcp", help="serve Brahma's chats, notes and local model to Claude over MCP (docs/mcp-server.md)")
    p.add_argument("action", choices=["serve"], help="serve: speak MCP on stdin/stdout (the client starts this)")
    p.set_defaults(fn=cmd_mcp)
    p = sub.add_parser("get-key", help="get an activation key by email")
    p.add_argument("email", nargs="?")
    p.add_argument("--name", default=None, help="your name")
    p.add_argument("--url", default=None, help="the mothership's address (default: mybrahma_url in config.json)")
    p.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_get_key)
    p = sub.add_parser("activate", help="activate this node with the key from your Mybrahma approval email")
    p.add_argument("key")
    p.add_argument("--url", default=None, help="the mothership's address (default: mybrahma_url in config.json)")
    p.add_argument("--name", default=None, help="this device's name on your account (default: its model name)")
    p.add_argument("--contribute", action="store_true", help="serve other people when idle (a helper)")
    p.set_defaults(fn=cmd_activate)
    p = sub.add_parser("pair", help="add this node to your Mybrahma account with a link from another device")
    p.add_argument("link", help="mybrahma://pair?token=... (from brahma device add, or Settings on another device)")
    p.add_argument("--url", default=None, help="the mothership's address (default: mybrahma_url in config.json)")
    p.add_argument("--name", default=None, help="this device's name on your account")
    p.add_argument("--contribute", action="store_true", help="serve other people when idle (a helper)")
    p.set_defaults(fn=cmd_activate)
    p = sub.add_parser("telemetry", help="feature-use counts in the Mybrahma heartbeat: on (default), off, status")
    p.add_argument("action", choices=["on", "off", "status"])
    p.set_defaults(fn=cmd_telemetry)
    p = sub.add_parser("device", help="your account's devices, and phones and tablets as expert hosts")
    p.add_argument("action", choices=["pair", "list", "revoke", "run", "https", "add", "unpair", "evict"])
    p.add_argument("target", nargs="?", help="revoke: attached device id; unpair, evict: device name or ID; "
                                             "run: pairing link (default: BRAHMA_DEVICE_LINK, else asked for "
                                             "without echo)")
    p.add_argument("--name", default=None, help="pair: a name for the device")
    p.add_argument("--host", default=None, help="pair: address the device uses to reach this node")
    p.add_argument("--port", type=int, default=None, help=f"pair: devices port ({DEVICES_PORT})")
    p.add_argument("--budget-mb", type=float, default=None, help="run: memory for expert weights (default: a "
                                                                 "quarter of RAM, at most 4 GB)")
    p.add_argument("--max-inflight", type=int, default=2, help="run: calls computed at once")
    p.add_argument("--renew", action="store_true", help="https: publish the addresses and get a new certificate now")
    p.set_defaults(fn=cmd_device)
    a = ap.parse_args(argv)
    if a.cmd is None:
        if greet():
            return
        ap.error("the following arguments are required: cmd")
    if a.cmd not in ("run", "mcp", "probe-server", "telemetry"):
        usage.bump("cli_" + a.cmd.replace("-", "_"), HOME)
    a.fn(a)


if __name__ == "__main__":
    main()
