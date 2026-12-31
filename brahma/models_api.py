# SPDX-License-Identifier: AGPL-3.0-only
"""The models this node can serve, and switching the chat between them (the chat's model picker).

A node loads one converted model when it starts (`--model-dir`); its experts are spread over the
mesh by expert id, so a model cannot be swapped inside a running process. Switching therefore
does what `brahma init --model X` followed by `brahma service restart` does: it writes the new
model into BRAHMA_HOME/config.json and restarts the node, which loads the new model. The chat
says so while it happens.

    GET  /api/models          {active, models: [{id, name, ram_gb, fit, active, running, about}], can_switch, why_not,
                               available: [{key, name, ram_gb, fit, disk_gb, disk_ok, hosted, license, terms, terms_note, about}],   (catalog presets not here yet)
                               `running`: this node serves it now (the active one, and any --extra-model);
                               `about`: {good, weak, link} of a catalog model, else null (model_about.py)
                               adding: {key, state, line} | null,   (a catalog model being downloaded from the library)
                               experimental: [{id, name, note, tiers}],   (the multiplexer, chat/mux.rs: picked per chat, no restart;
                                              and variants.py's, "kind": "variant", with "accepted")
                               variant_terms: {version, text}}   (what the owner accepts before a variant's first use)
    POST /api/models/switch   {"id": "<directory name under BRAHMA_HOME/models>"}
    POST /api/models/variant  {"id", "accept", "terms"}: accept an abliterated variant's terms and get it, or give it back (variants.py)
    POST /api/models/warm     load the active model's weights now, instead of on the first message
    POST /api/models/add      {"key": "<catalog key>"}: download it from the Brahma model library in the background (`brahma models add`);
                              "voice" gets the speech models, "vision" and "audio" the attachment models
    POST /api/link/fit        {model, ram_gb?, free_disk_gb?}: fit for the device that asks (a phone app posts its own
                              profile), counting this node's linked devices: {fit, short_gb, disk_gb, disk_ok, linked}

Every node starts on the default model (cli.default_model). From this device's profile (its RAM and free
storage), fit says where another model runs: "ram" (all of it in memory) or "disk" (bigger than RAM: the dense
weights stay in memory and experts that don't fit stream from the SSD, slower) run on this device alone;
"assist" needs more nodes (not even the dense part fits here). The picker and Settings show the two groups,
"runs on this device" and "needs assist"; an assist model can't be added or switched to on one device, and
the answer says how much memory is missing and to link a device (Settings > Link a device).

Linked devices count: every node's mesh record carries its profile (`hw`: memory and free storage, node.py), and
fit says "mesh" when this device and its linked devices together hold a model that needs assist (the biggest one
holds the dense part and coordinates; the others hold experts).

Switching is refused, with the reason, when the node cannot restart itself (it was not started by
`brahma run`), and when the devices together cannot run the model. Other nodes of the mesh don't stop a
switch: each serves its own model (multimodel.py). A model that fits only across the devices switches the
owner's other computers on this network too (meshswitch.py), and this computer's chats then run on the biggest
of them, which holds the dense part. Only ids from the listing are accepted: no paths. The
listing names the models this node serves at once (`serving`) when it hosts several.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import threading
from . import model_about, osplat, variants
from .nodename import titles
from .privatefile import brahma_home as home

def _catalog() -> dict:
    """Import cli.PRESETS on demand to avoid circular imports."""
    from .cli import PRESETS
    return PRESETS


def ram_gb() -> float:
    """Wrapper around profiler.ram_gb to allow monkeypatching."""
    from .profiler import ram_gb as _ram_gb
    return _ram_gb()


def cpu_count() -> int | None:
    """Wrapper around os.cpu_count to allow monkeypatching."""
    return os.cpu_count() or 0

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
RUN_ENV = "BRAHMA_RUN"                 # set by `brahma run`: this process can re-exec itself
RAM_SHARE = 0.85                       # a model's estimate over 85% of this machine's RAM streams experts from disk
DISK_MIN_RAM_GB = 8                    # below this, a model bigger than RAM is refused rather than streamed
DENSE_SHARE = 0.1                      # a catalog MoE's dense part, before its manifest says (about 3-10% measured)
_restart = threading.Event()


def config_path() -> str:
    return os.path.join(home(), "config.json")


def _ram_estimate_gb(d: str) -> float | None:
    """The catalog's measured figure for a catalog model, else experts + dense weights from the manifest. None when
    neither says. A catalog model in a folder of another name can be another conversion of it (Qwen4 version 2, or
    one with 16-bit experts), so there the larger figure counts."""
    from .cli import PRESETS
    try:
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            plan = json.load(f).get("plan") or {}
        own = round(float(plan["experts_total_gb"]) + float(plan.get("token_node_dense_gb_fp32", 0)) + 1, 1)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        own = None
    p = PRESETS.get(model_about.key_of(d) or "")
    if p is None:
        return own
    return float(p["ram_gb"]) if own is None or p["dir"] == os.path.basename(d) else max(float(p["ram_gb"]), own)


def _dense_gb(d: str) -> float | None:
    """The dense weights' size (they stay in RAM when experts stream): the catalog's figure, which counts all of
    them, else the conversion manifest's."""
    from .cli import PRESETS
    if v := PRESETS.get(model_about.key_of(d) or "", {}).get("dense_gb"):
        return float(v)
    try:
        with open(os.path.join(d, "manifest.json")) as f:
            v = (json.load(f).get("plan") or {}).get("token_node_dense_gb_fp32")
        return float(v) if v is not None else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def fit(ram_needed: float | None, have: float, dense_gb: float | None = None) -> str:
    """'ram', 'disk' or 'assist': where a model of this size runs on a machine with `have` GB."""
    if not ram_needed or ram_needed <= have * RAM_SHARE:
        return "ram"
    resident = (dense_gb if dense_gb is not None else ram_needed * DENSE_SHARE) + 2   # + KV cache and an expert cache
    return "disk" if have >= DISK_MIN_RAM_GB and resident <= have * RAM_SHARE else "assist"


def assist_message(name: str, ram_needed: float | None, have: float, others: list[dict], dense_gb: float | None = None) -> str:
    return (f"{name} needs about {ram_needed:.0f} GB of memory; this device has {have:.0f} GB, too little even with its "
            f"experts streamed from disk. It needs assist from more nodes: link another device (Settings > Link a "
            f"device) to add about {mesh_short_gb(ram_needed, have, others, dense_gb):.0f} GB more.")


def device_hw(path: str | None = None) -> dict:
    """This device's profile in its mesh record (`hw`): memory and free storage where experts live."""
    return {"ram_gb": round(ram_gb(), 1), "disk_gb": round(disk_free_gb(path), 1)}


def linked(node) -> list[dict]:
    """The owner's other computers on this network that report a profile: [{node_id, ram_gb, disk_gb}]. A member with a
    key is a federated peer: it lends no memory to a model here and takes no switch."""
    own = getattr(node, "node_id", None)
    out = []
    for nid, m in list((getattr(node, "members", None) or {}).items()):
        hw = (m or {}).get("hw")
        if nid != own and isinstance(hw, dict) and not m.get("key") and not m.get("public"):
            out.append({"node_id": nid, "ram_gb": float(hw.get("ram_gb") or 0), "disk_gb": float(hw.get("disk_gb") or 0)})
    return out


def mesh_fit(ram_needed: float | None, have: float, others: list[dict], dense_gb: float | None = None) -> str:
    """Where a model runs counting linked devices: this device alone ('ram' or 'disk'), 'mesh' (the devices'
    memory together holds it, the biggest one holding the dense part and coordinating), else 'assist'."""
    alone = fit(ram_needed, have, dense_gb)
    if alone != "assist" or not others:
        return alone
    rams = [have] + [o["ram_gb"] for o in others]
    resident = (dense_gb if dense_gb is not None else ram_needed * DENSE_SHARE) + 2
    if resident <= max(rams) * RAM_SHARE and ram_needed <= sum(rams) * RAM_SHARE:
        return "mesh"
    return "assist"


def link_fit(node, body) -> tuple[int, dict]:
    """POST /api/link/fit {model, ram_gb?, free_disk_gb?}: where a model runs for the device that asks (a phone
    app posts its own profile; without one, this device's), counting this node's linked devices."""
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        return 400, {"error": "send {\"model\": \"<catalog key or installed id>\", \"ram_gb\": n, \"free_disk_gb\": n}"}
    from .cli import PRESETS
    key = body["model"]
    m = next((x for x in installed() if x["id"] == key), None)
    if m is None and key not in PRESETS:
        return 404, {"error": f"{key} is not in the catalog or on this node"}
    need, dense = (m["ram_gb"], m["dense_gb"]) if m else (PRESETS[key]["ram_gb"], PRESETS[key].get("dense_gb"))
    try:
        have = float(body["ram_gb"]) if "ram_gb" in body else ram_gb()
        free = float(body["free_disk_gb"]) if "free_disk_gb" in body else disk_free_gb()
    except (TypeError, ValueError):
        return 400, {"error": "ram_gb and free_disk_gb are numbers of GB"}
    if not (0 < have <= 1e6 and 0 <= free <= 1e6):
        return 400, {"error": "ram_gb and free_disk_gb are numbers of GB"}
    others = linked(node)
    if "ram_gb" in body:            # the asking device is not this one: this one counts as linked
        others = others + [{"node_id": getattr(node, "node_id", None), **device_hw()}]
    where = mesh_fit(need, have, others, dense)
    disk = 0.0 if m else add_disk_gb(PRESETS[key])          # an installed model needs nothing more here
    return 200, {"model": key, "fit": where, "short_gb": mesh_short_gb(need, have, others, dense),
                 "ram_gb": need, "disk_gb": disk, "disk_ok": free >= disk, "linked": len(others)}


def mesh_short_gb(ram_needed: float | None, have: float, others: list[dict], dense_gb: float | None = None) -> float:
    """For an 'assist' model counting linked devices: about how much more memory the mesh needs."""
    if mesh_fit(ram_needed, have, others, dense_gb) != "assist":
        return 0.0
    total = (have + sum(o["ram_gb"] for o in others)) * RAM_SHARE
    return round(max(1.0, float(ram_needed) - total), 0)


def disk_free_gb(path: str | None = None) -> float:
    import shutil
    p = path or home()
    while not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 1e9


def installed() -> list[dict]:
    """Converted chat models under BRAHMA_HOME/models (those with arch.json and dense weights).
    Speech, vision and attachment helpers live there too but are not chat models."""
    root = os.path.join(home(), "models")
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    for n in names:
        d = os.path.join(root, n)
        if n.endswith((".part", ".old")) or ".old-" in n:       # a download under way, or a copy being replaced
            continue
        if not ID_RE.match(n) or not os.path.isfile(os.path.join(d, "arch.json")) \
                or not os.path.isfile(os.path.join(d, "dense.safetensors")):
            continue
        try:
            with open(os.path.join(d, "arch.json")) as f:
                name = json.load(f).get("name") or n
        except (OSError, ValueError):
            continue
        out.append({"id": n, "name": str(name)[:120], "path": os.path.realpath(d), "ram_gb": _ram_estimate_gb(d),
                    "dense_gb": _dense_gb(d)})
    return out


def _active_path(node) -> str | None:
    src = getattr(getattr(node, "spec", None), "source_dir", None)
    return os.path.realpath(src) if src else None


def _running_paths(node) -> set[str]:
    """Where the models this node serves now live: the active one, and the others of a multimodel.ModelSet."""
    specs = getattr(getattr(node, "models", None), "specs", None)
    dirs = [getattr(s, "source_dir", None) for s in specs.values()] if isinstance(specs, dict) else []
    return {os.path.realpath(d) for d in dirs if d} | {p for p in (_active_path(node),) if p}


def why_not(node) -> str | None:
    """Why this node cannot switch models by itself, or None when it can."""
    if os.environ.get(RUN_ENV) != "1":
        return "This node was not started by `brahma run`, so it cannot restart itself with another model."
    if not os.path.isfile(config_path()):
        return "There is no node config to change (run `brahma init`)."
    return None


def listing(node) -> dict:
    active, running = _active_path(node), _running_paths(node)
    have, free = ram_gb(), disk_free_gb()
    others, here = linked(node), installed()
    names = titles(node) if others else {}
    models = [{k: m[k] for k in ("id", "name", "ram_gb")}
              | {"fit": mesh_fit(m["ram_gb"], have, others, m["dense_gb"]),
                 "short_gb": mesh_short_gb(m["ram_gb"], have, others, m["dense_gb"]), "active": m["path"] == active,
                 "running": m["path"] in running, "about": model_about.about(model_about.key_of(m["path"]))}
              for m in here]
    from .cli import PRESETS, default_model
    from .library import COMING, HOSTED
    default = default_model(have)
    out = {"default": default, "profile": {"ram_gb": round(have, 1), "disk_free_gb": round(free, 1)},
           "linked": [{**o, "title": names.get(o["node_id"], f"Node {o['node_id']}")} for o in others], "mesh_ram_gb": round(have + sum(o["ram_gb"] for o in others), 1),
           "active": next((m["id"] for m in models if m["active"]), None),
           "active_name": getattr(getattr(node, "spec", None), "name", None),
           "models": models, "can_switch": why_not(node) is None, "why_not": why_not(node),
           "restarting": _restart.is_set()}
    ids, keys = {m["id"] for m in models}, {model_about.key_of(m["path"]) for m in here}   # a folder can have any name
    out["available"] = [{"key": k, "name": p["hub"].split("/")[-1], "ram_gb": p["ram_gb"], "fit": mesh_fit(p["ram_gb"], have, others, p.get("dense_gb")),
                         "short_gb": mesh_short_gb(p["ram_gb"], have, others, p.get("dense_gb")), "default": k == default,
                         "disk_gb": add_disk_gb(p), "disk_ok": free >= add_disk_gb(p), "hosted": k in HOSTED,
                         "license": p.get("license"), "terms": p.get("terms"), "terms_note": p.get("terms_note"),
                         "about": model_about.about(k)}
                        for k, p in ((k, PRESETS[k]) for k in HOSTED + COMING)
                        # `models add <hub id>` names the folder after the hub id
                        if p["dir"] not in ids and p["hub"].split("/")[-1].lower() not in ids and k not in keys]
    out["adding"] = adding()
    from .attachment_models import installed as have_model
    from .capabilities import enabled
    native = getattr(getattr(node, "engine", None), "native_images", None)
    out["pictures"] = bool(native and native()) or (    # a chat here can use a picture
        enabled("attachments.photos") and have_model("vision"))
    served = getattr(node, "models", None)
    if served is not None and not isinstance(served, list) and len(served) > 1:   # multimodel.py
        out["serving"] = served.describe()
    out["experimental"] = experimental(node)        # shown when the picker's Experimental switch is on
    if any(x.get("kind") == "variant" for x in out["experimental"]):
        out["variant_terms"] = variants.terms()
    return out


MUX_MODEL = "Brahma-multiplexer-v0.1-exp"           # the multiplexer's virtual model (chat/mux.rs MODEL_ID)


def mux_tiers(models) -> list[str]:
    """The models the multiplexer stacks, smallest first by the size of their experts: slugs of a
    multimodel.ModelSet, or [""] (the node's one model) without one."""
    if not hasattr(models, "describe"):
        return [""]
    size = lambda m: (m.get("layers") or 0) * (m.get("experts") or 0) * (m.get("expert_mb") or 0)  # noqa: E731
    return [m["slug"] for m in sorted(models.describe(), key=size)]


def experimental(node) -> list[dict]:
    """The experimental models of /api/models: the abliterated variants, and the multiplexer and
    the models it stacks (not on a node with one model, which has nothing to multiplex)."""
    mine = variants.listing(_active_path(node), installed())
    if chats_away(node):                    # another computer runs this one's chats, and takes no variant from it
        mine = [{**{k: v for k, v in x.items() if k != "switch_to"},
                 "why": "This computer is too small to run it. Use it on the computer that runs this one's chats."} for x in mine]
    stack = mux_tiers(getattr(node, "models", None))
    if len(stack) < 2:
        return mine
    note = "The smallest model answers first; larger ones then rewrite the reply as they finish: " + " → ".join(stack)
    return [{"id": MUX_MODEL, "name": MUX_MODEL, "note": note, "tiers": stack}] + mine


def variant(node, body) -> tuple[int, dict]:
    """Accept or give back an abliterated variant of the model in use (variants.py)."""
    b = body if isinstance(body, dict) else {}
    return variants.choose(b.get("id"), b.get("accept"), b.get("terms"), _active_path(node))


def chats_away(node) -> bool:
    """Whether this node's chats run on another of the owner's computers, because it shares a model whose dense part it
    can't hold itself (`shared` in config.json, written by the switch)."""
    cfg = node._config() if hasattr(node, "_config") else {}
    shared = cfg.get("shared") if isinstance(cfg, dict) else None
    return isinstance(shared, dict) and shared.get("away") is True


def write_model_config(model_id: str, coordinator: bool | None = None) -> None:
    """Point the config at an installed model by id and persist it. `coordinator`: the model is shared with the owner's
    other computers (meshswitch.py), and this is the one of them that coordinates it, or not.

    Raises ValueError if model_id is not an installed chat model.
    """
    m = next((x for x in installed() if x["id"] == model_id), None)
    if m is None:
        raise ValueError(f"{model_id} is not an installed chat model on this node")
    if coordinator is None:
        return point_config(m["path"])
    point_config(m["path"], {"coordinator": coordinator, "away": fit(m["ram_gb"], ram_gb(), m["dense_gb"]) == "assist"})


def point_config(model_dir: str, shared: dict | None = None) -> None:
    """Make `model_dir` the model this machine's node starts on. `shared`: {coordinator, away} of a shared model."""
    with open(config_path()) as f:
        cfg = json.load(f)
    if cfg.pop("shared", None) is not None:
        cfg["coordinator"] = True                           # back to a model of its own: it coordinates that one
    if shared is not None:
        cfg["coordinator"], cfg["shared"] = shared["coordinator"], {"away": shared["away"]}
    cfg["model_dir"] = model_dir
    cfg["data_dir"] = os.path.join(home(), "data", os.path.basename(model_dir.rstrip("/")))
    from .privatefile import write_private
    write_private(config_path(), json.dumps(cfg, indent=2))     # holds the mesh key: 0600 from the start


def switch(node, model_id) -> tuple[int, dict]:
    """Point the config at another installed model and ask for a restart. Returns (status, body)."""
    if not isinstance(model_id, str) or not ID_RE.match(model_id):
        return 400, {"error": "send {\"id\": \"<model id from /api/models>\"}"}
    m = next((x for x in installed() if x["id"] == model_id), None)
    if m is None:
        return 404, {"error": f"{model_id} is not an installed chat model on this node"}
    if _restart.is_set():                                   # before "already active": the config has moved on
        return 409, {"error": "a restart is already under way"}
    if m["path"] == _active_path(node):
        return 200, {"ok": True, "restarting": False, "id": model_id, "name": m["name"]}
    reason = why_not(node)
    if reason:
        return 409, {"error": reason}
    have = ram_gb()
    others = linked(node)
    where = mesh_fit(m["ram_gb"], have, others, m["dense_gb"])
    if where == "assist":
        return 409, {"error": assist_message(m["name"], m["ram_gb"], have, others, m["dense_gb"]), "fit": where,
                     "short_gb": mesh_short_gb(m["ram_gb"], have, others, m["dense_gb"])}
    if where == "mesh":
        from . import meshswitch
        return meshswitch.switch(node, m, have)
    write_model_config(model_id)
    _restart.set()
    slow = " It is bigger than this computer's memory, so replies are slower." \
        if where == "disk" else ""
    return 200, {"ok": True, "restarting": True, "id": model_id, "name": m["name"], "fit": where,
                 "message": f"Restarting this node to load {m['name']}.{slow}"}


# -- adding a catalog model from the picker ------------------------------------------------------------
_add_lock = threading.Lock()
_add: dict = {}                         # the one running or last add: {key, state, line, log}


# Added from Settings, not chat models: the speech models (senses/models.py), the live camera's
# (senses/eyes_models.py) and the two that turn attached pictures and recordings into text (attachment_models.py)
HELPERS = {"voice": {"hub": "Voice", "ram_gb": 1, "disk_gb": 0.8},
           "pocket": {"hub": "Alba and Marius", "ram_gb": 1, "disk_gb": 0.14},
           "sounds": {"hub": "Sound recognition", "ram_gb": 1, "disk_gb": 0.01},
           "camera": {"hub": "Live camera", "ram_gb": 1, "disk_gb": 0.2},
           "vision": {"hub": "Pictures", "ram_gb": 1, "disk_gb": 0.5},
           "audio": {"hub": "Recordings", "ram_gb": 1, "disk_gb": 0.3}}


def add_disk_gb(preset: dict) -> float:
    """Disk an add needs: the converted copy the library serves, with room to spare."""
    return round(float(preset.get("disk_gb") or preset.get("ram_gb") or 0) * 1.1 + 1, 1)


def adding() -> dict | None:
    with _add_lock:
        if not _add:
            return None
        line = _add.get("line", "")
        try:
            with open(_add["log"], "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = [x for x in f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines() if x.strip()]
                line = tail[-1].strip()[-200:] if tail else line
        except OSError:
            pass
        return {"key": _add["key"], "state": _add["state"], "line": line}


def add(key, node=None) -> tuple[int, dict]:
    """Download a catalog model from the library in the background, as `brahma models add KEY` does."""
    from .cli import PRESETS
    p = {**PRESETS, **HELPERS}.get(key) if isinstance(key, str) else None
    if p is None:
        return 400, {"error": "send {\"key\": \"<catalog key from /api/models>\"}"}
    from .library import COMING
    if key in COMING:
        return 409, {"error": f"{p['hub'].split('/')[-1]} is coming soon: it is not in the Brahma model library yet."}
    have = ram_gb()
    dense, others = p.get("dense_gb"), linked(node)
    if mesh_fit(p["ram_gb"], have, others, dense) == "assist":
        return 409, {"error": assist_message(p["hub"].split("/")[-1], p["ram_gb"], have, others, dense), "fit": "assist",
                     "short_gb": mesh_short_gb(p["ram_gb"], have, others, dense)}
    need, free = add_disk_gb(p), disk_free_gb()
    if free < need:
        return 409, {"error": f"Adding it needs about {need:.0f} GB of free disk; {free:.0f} GB is free."}
    with _add_lock:
        if _add.get("state") == "running":
            return 409, {"error": f"{_add['key']} is still being added. One at a time."}
        import subprocess
        logs = os.path.join(home(), "logs")
        os.makedirs(logs, exist_ok=True)
        log = os.path.join(logs, f"models-add-{key}.log")
        out = open(log, "wb")                                  # noqa: SIM115   handed to the child, closed below
        proc = subprocess.Popen([sys.executable, "-m", "brahma.cli", "models", "add", key], stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        _add.clear()
        _add.update({"key": key, "state": "running", "line": "Starting…", "log": log})

    def wait():
        rc = proc.wait()
        out.close()
        with _add_lock:
            if _add.get("key") == key:
                _add["state"] = "done" if rc == 0 else "failed"
    threading.Thread(target=wait, daemon=True, name="brahma-models-add").start()
    return 200, {"ok": True, "adding": adding()}


def request_restart(delay_s: float = 0.4) -> None:
    """Restart with the config as it is on disk now (a new mesh key, brahma/mybrahma). Only under
    `brahma run`; the caller checks RUN_ENV."""
    _restart.set()
    stop_for_restart(delay_s)


def stop_for_restart(delay_s: float = 0.4) -> None:
    """Stop the node gracefully (its SIGTERM handler) once the HTTP answer has gone out;
    `brahma run` then starts again with the new config (restart_pending)."""
    threading.Timer(delay_s, osplat.request_stop).start()


def restart_pending() -> bool:
    return _restart.is_set()


def reexec() -> None:
    """Replace this process with a fresh `brahma run` (same PID, so launchd and systemd keep it)."""
    sys.stdout.flush()
    sys.stderr.flush()
    if osplat.WINDOWS:
        # No exec on Windows. Under the login task (brahma/winservice.py), or the terminal's UTF-8
        # wrapper (cli._utf8_reexec), exit with the code that makes it start the node again at once, so
        # this process and its memory go first. Otherwise, run the new node as a child.
        if os.environ.get("BRAHMA_SUPERVISED") == "1" or os.environ.get("BRAHMA_RESTARTER") == "1":
            sys.exit(75)
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", "-m", "brahma.cli", "run"]))
    os.execv(sys.executable, [sys.executable, "-m", "brahma.cli", "run"])


# Task profiles for recommendation logic
_TASK_PROFILES = {
    'chat': {
        'priority': ['chat-small', 'summary-3b', 'voice-7b', 'vision-7b'],
        'fallback': 'chat-small',
    },
    'coding': {
        'priority': ['code-7b', 'reason-14b', 'mesh-40b'],
        'fallback': 'code-7b',
    },
    'reasoning': {
        'priority': ['reason-14b', 'mesh-40b', 'boundary-17b'],
        'fallback': 'reason-14b',
    },
    'summarizing': {
        'priority': ['summary-3b', 'chat-small', 'voice-7b', 'vision-7b'],
        'fallback': 'summary-3b',
    },
    'voice': {
        'priority': ['voice-7b', 'chat-small', 'vision-7b'],
        'fallback': 'voice-7b',
    },
    'vision': {
        'priority': ['vision-7b', 'chat-small', 'voice-7b'],
        'fallback': 'vision-7b',
    },
}


def _model_priority(model_id: str, task: str) -> int:
    """Return a priority score for a model on a task; lower is better.
    
    Uses the task profile priority list if present, otherwise returns a high number
    to ensure the model is considered last in deterministic order.
    """
    profile = _TASK_PROFILES.get(task, {})
    priority = profile.get('priority', [])
    try:
        return priority.index(model_id)
    except ValueError:
        return 9999





def _recommend_for_task(task: str, catalog: dict, ram_gb: float, cpu_cores: int) -> dict | None:
    """Recommend a model for a specific task based on catalog and constraints."""
    # Collect models that support the task and fit in RAM
    candidates = []
    for model_id, preset in catalog.items():
        if preset.get('tasks') and task in preset.get('tasks', []):
            ram_needed = float(preset.get('ram_gb', 0))
            if ram_needed <= ram_gb * RAM_SHARE:
                candidates.append((model_id, preset, ram_needed))
    
    # Sort by priority (lower is better) then by RAM (smaller is better for same priority)
    candidates.sort(key=lambda x: (_model_priority(x[0], task), x[2]))
    
    if candidates:
        model_id, preset, ram_needed = candidates[0]
        return _build_recommendation(preset, ram_needed, cpu_cores, task)
    
    # Fallback to any model that fits (even if it doesn't support the task)
    candidates = []
    for model_id, preset in catalog.items():
        ram_needed = float(preset.get('ram_gb', 0))
        if ram_needed <= ram_gb * RAM_SHARE:
            candidates.append((model_id, preset, ram_needed))
    
    candidates.sort(key=lambda x: (_model_priority(x[0], task), x[2]))
    if candidates:
        model_id, preset, ram_needed = candidates[0]
        return _build_recommendation(preset, ram_needed, cpu_cores, task)
    
    # Last resort: any model regardless of RAM
    candidates = []
    for model_id, preset in catalog.items():
        ram_needed = float(preset.get('ram_gb', 0))
        candidates.append((model_id, preset, ram_needed))
    
    candidates.sort(key=lambda x: (_model_priority(x[0], task), x[2]))
    if candidates:
        model_id, preset, ram_needed = candidates[0]
        return _build_recommendation(preset, ram_needed, cpu_cores, task)
    
    return None


def _build_recommendation(preset: dict, ram_needed: float, cpu_cores: int, task: str) -> dict:
    """Build a recommendation entry from a preset."""
    tokens_per_sec = _estimate_tokens_per_second(ram_needed, cpu_cores)
    
    strengths = preset.get('strengths')
    if not strengths:
        if task == 'voice':
            strengths = ["Good for voice tasks"]
        elif task == 'vision':
            strengths = ["Good for vision tasks"]
        else:
            strengths = [f"Good for {task} tasks"]
    
    weaknesses = preset.get('weaknesses')
    if not weaknesses:
        if task == 'voice':
            weaknesses = ["Voice support may be limited"]
        elif task == 'vision':
            weaknesses = ["Vision support may be limited"]
        else:
            weaknesses = [f"Limited to {task} tasks"]
    
    return {
        'model_id': preset.get('dir', preset.get('key', 'unknown')),
        'name': preset.get('name', preset.get('dir', 'unknown')),
        'description': preset.get('description', f"A model for {task} tasks."),
        'strengths': strengths,
        'weaknesses': weaknesses,
        'rationale': f"Recommended for {task} tasks based on estimated {ram_needed:.1f} GB RAM requirement and {tokens_per_sec:.1f} tokens/s throughput.",
        'estimated': True,
        'tokens_per_second_estimate': tokens_per_sec,
    }


def _build_catalog_entry(key: str, preset: dict, ram_gb: float, cpu_cores: int, node_count: int) -> dict:
    """Build a catalog entry for Advanced tier."""
    ram_needed = float(preset.get('ram_gb', 0))
    tokens_per_sec = _estimate_tokens_per_second(ram_needed, cpu_cores)
    fits_now = ram_needed <= ram_gb * RAM_SHARE
    
    # Mesh predictions (assumes identical nodes and parallel scaling)
    mesh_node_count = node_count
    mesh_aggregate_memory = round(ram_needed * mesh_node_count, 1)
    mesh_aggregate_tokens = round(tokens_per_sec * mesh_node_count, 1)
    mesh_fits = fits_now  # Same constraint applies to each node
    
    return {
        'key': key,
        'id': preset.get('dir', key),
        'name': preset.get('name', preset.get('dir', key)),
        'estimated_memory_gb': ram_needed,
        'estimated_tokens_per_second': tokens_per_sec,
        'fits_now': fits_now,
        'fits_now_estimated': True,
        'mesh': {
            'node_count': mesh_node_count,
            'estimated_aggregate_memory_gb': mesh_aggregate_memory,
            'estimated_aggregate_tokens_per_second': mesh_aggregate_tokens,
            'fits': mesh_fits,
            'note': 'Mesh estimates assume identical nodes and parallel request scaling.',
            'estimated': True,
        },
        'estimated': True,
    }


def _estimate_tokens_per_second(ram_gb: float, cpu_cores: int) -> float:
    """Deterministic estimate of tokens per second based on RAM and CPU.
    
    The estimate is non-increasing in model memory: larger models get lower throughput.
    This reflects that larger models typically require more memory and run slower.
    """
    base = 10.0
    ram_factor = min(ram_gb / 4.0, 10.0)
    cpu_factor = min(cpu_cores / 4.0, 8.0)
    # Inverse relationship: larger models (more RAM) get lower throughput
    ram_inverse_factor = max(1.0 - (ram_gb - 4.0) / 20.0, 0.1)
    return round(base * ram_factor * cpu_factor * ram_inverse_factor, 1)


def recommend(node, tier: str = 'basic') -> dict:
    """Recommend models based on device characteristics and task requirements.
    
    Args:
        node: The node object with spec, members, and models attributes.
        tier: 'basic' or 'advanced'. Case-insensitive.
    
    Returns:
        A dictionary with device info, recommendations, and optionally catalog/mesh predictions.
    """
    catalog = _catalog()
    ram = ram_gb()
    cpu = cpu_count()
    
    # Device characteristics
    cpu_count_val = cpu if cpu else 0
    node_count = len(getattr(node, 'members', {}) or {}) or 1
    
    # Build device description
    device_description = (
        f"Device with {ram:.1f} GB RAM, {cpu_count_val} CPU core(s), "
        f"running on {platform.system()} {platform.release()}."
    )
    
    device = {
        'ram_gb': ram,
        'cpu_count': cpu_count_val,
        'description': device_description,
        'mesh': {
            'node_count': node_count,
            'estimated': True,
        },
        'estimated': True,
    }
    
    # Build recommendations for each task
    recommendations = {}
    for task in ('chat', 'coding', 'reasoning', 'summarizing', 'voice', 'vision'):
        rec = _recommend_for_task(task, catalog, ram, cpu_count_val)
        if rec:
            recommendations[task] = rec
    
    result = {
        'device': device,
        'recommendations': recommendations,
        'estimate_notice': 'All figures and predictions are estimates. Actual performance may vary based on workload, system configuration, and other factors.',
    }
    
    # Advanced tier includes catalog and mesh predictions
    if tier.lower() == 'advanced':
        catalog_entries = []
        for key, preset in catalog.items():
            entry = _build_catalog_entry(key, preset, ram, cpu_count_val, node_count)
            catalog_entries.append(entry)
        
        result['catalog'] = catalog_entries
    
    return result
