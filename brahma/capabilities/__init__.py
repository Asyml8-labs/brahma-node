# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma capabilities: the in-the-box features a user can turn on and off (docs/capabilities.md).

A capability is a named feature with parts, a default, and the surfaces it owns. Brahma's core
reads the owner of each surface from here and refuses it while the capability (or its part) is
off, so turning one off is enforced where the work happens, not only hidden in a page:

    surface         declared as                       enforced by
    dashboard URL   routes {prefix: part}             dashboard.py, before any handler runs
    mesh Control op control_ops {op: part}            node.Control, before the op runs
    senses plugin   host_plugins {name: part}         the senses host (it owns camera and microphone)
    chat page       page_scripts {src: part}          chat page: only enabled scripts are loaded
    graph facts     graph_facts(node, parts, state)   coordinator.sync_placement_facts
    dashboard code  http(handler, method, port)       dashboard.py: the capability serves its routes

A part reference is "capability" or "capability.part" ("perception", "perception.vision").
A part is on when both it and its capability are on.

Settings live in BRAHMA_HOME/settings.json (0600), separate from config.json so `brahma init`
never rewrites them:

    {"capabilities": {"perception": {"enabled": true, "parts": {"vision": true, "hearing": true}}}}

A missing entry means the capability's default. Built-in capabilities (BUILTIN below) may
default to on; a capability from an installed package (entry point group "brahma.capabilities")
always starts off until the user turns it on, whatever it declares. A settings file that exists
but cannot be read turns every capability off (fail closed) until it is fixed.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Callable
from .. import osplat
from ..privatefile import brahma_home

log = logging.getLogger("brahma.capabilities")

BUILTIN = ("brahma.capabilities.perception", "brahma.capabilities.attachments")     # modules with a CAPABILITY object
ENTRY_POINT_GROUP = "brahma.capabilities"


@dataclass(frozen=True)
class Part:
    id: str
    title: str
    summary: str = ""
    default: bool = True
    unsupported: Callable[[], str] | None = None      # () -> why this machine can't run the part ("" = it can)

    def why_not(self) -> str:
        return self.unsupported() if self.unsupported else ""


@dataclass(frozen=True)
class Capability:
    id: str
    title: str
    summary: str
    parts: tuple[Part, ...] = ()
    default: bool = True
    docs: str = ""
    routes: dict = field(default_factory=dict)        # URL prefix -> part id ("" = the whole capability)
    control_ops: dict = field(default_factory=dict)   # mesh Control op -> part id
    host_plugins: dict = field(default_factory=dict)  # senses host plugin name -> part id
    page_scripts: dict = field(default_factory=dict)  # chat page script src -> part id
    http: Callable | None = None                      # (handler, "get"|"post", port) -> bool handled
    graph_facts: Callable | None = None               # (node_id, enabled_parts, state) -> set of triples
    doctor: Callable | None = None                    # () -> {part id: short status}
    builtin: bool = False

    def part(self, pid: str) -> Part | None:
        return next((p for p in self.parts if p.id == pid), None)


class CapabilityOff(PermissionError):
    """Raised (a PermissionError, so callers that refuse on PermissionError keep working) when a
    surface's capability or part is turned off."""

    def __init__(self, ref: str):
        self.ref = ref
        super().__init__(off_message(ref))


# -- registry ---------------------------------------------------------------------------------

_registry: dict[str, Capability] = {}
_loaded = False
_load_lock = threading.Lock()


def _check(cap: Capability) -> None:
    if not cap.id or not cap.id.replace("_", "").isalnum() or not cap.id.islower():
        raise ValueError(f"capability id must be lowercase letters, digits and _: {cap.id!r}")
    ids = [p.id for p in cap.parts]
    if len(set(ids)) != len(ids) or any(not p or not p.replace("_", "").isalnum() for p in ids):
        raise ValueError(f"{cap.id}: part ids must be unique lowercase words")
    for kind in ("routes", "control_ops", "host_plugins", "page_scripts"):
        for k, pid in getattr(cap, kind).items():
            if pid and pid not in ids:
                raise ValueError(f"{cap.id}: {kind}[{k!r}] names unknown part {pid!r}")


def register(cap: Capability, *, builtin: bool = False) -> Capability:
    """Add a capability. Surfaces must not be claimed by two capabilities."""
    _check(cap)
    if builtin != cap.builtin:
        cap = Capability(**{**cap.__dict__, "builtin": builtin})
    with _load_lock:
        if cap.id in _registry:
            raise ValueError(f"capability {cap.id!r} is already registered")
        for other in _registry.values():
            for kind in ("control_ops", "host_plugins"):
                clash = set(getattr(cap, kind)) & set(getattr(other, kind))
                if clash:
                    raise ValueError(f"{cap.id}: {kind} {sorted(clash)} already belong to {other.id}")
            clash = set(cap.routes) & set(other.routes)
            if clash:
                raise ValueError(f"{cap.id}: routes {sorted(clash)} already belong to {other.id}")
        _registry[cap.id] = cap
    return cap


def _load() -> None:
    global _loaded
    if _loaded:
        return
    with _load_lock:
        if _loaded:
            return
        _loaded = True
    for mod in BUILTIN:
        register(importlib.import_module(mod).CAPABILITY, builtin=True)
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except Exception:                                    # no metadata (frozen build): no extensions
        eps = ()
    for ep in eps:
        try:
            cap = ep.load()
            cap = cap() if callable(cap) and not isinstance(cap, Capability) else cap
            if not isinstance(cap, Capability):
                raise TypeError(f"{ep.value} is not a Capability")
            register(cap, builtin=False)
            log.info("capability %s loaded from %s", cap.id, ep.value)
        except Exception:
            log.exception("capability entry point %s failed to load; skipped", ep.name)


def all_capabilities() -> list[Capability]:
    _load()
    return list(_registry.values())


def get(cid: str) -> Capability | None:
    _load()
    return _registry.get(cid)


def _reset_for_tests() -> None:
    global _loaded
    with _load_lock:
        _registry.clear()
        _loaded = False
    _cache.update(key=None, data=None)


# -- settings ---------------------------------------------------------------------------------

def settings_path() -> str:
    """BRAHMA_SETTINGS when set (tests, a second profile), else BRAHMA_HOME/settings.json."""
    if os.environ.get("BRAHMA_SETTINGS"):
        return os.path.expanduser(os.environ["BRAHMA_SETTINGS"])
    return os.path.join(brahma_home(), "settings.json")


_cache: dict = {"key": None, "data": None}
_write_lock = threading.Lock()
BROKEN = object()                                         # the file exists and cannot be read


def _read():
    """The settings dict, {} when there is no file, or BROKEN. Cached by mtime and size, so it is
    cheap to call per request and a change made by another process shows at once."""
    path = settings_path()
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return {}
    except OSError:
        return BROKEN
    key = (path, st.st_mtime_ns, st.st_size)
    if _cache["key"] == key:
        return _cache["data"]
    try:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        log.warning("%s cannot be read (%s): every capability is off until it is fixed", path, e)
        data = BROKEN
    _cache.update(key=key, data=data)
    return data


def _entry(cid: str):
    data = _read()
    if data is BROKEN:
        return BROKEN
    caps = data.get("capabilities") if isinstance(data.get("capabilities"), dict) else {}
    e = caps.get(cid)
    if isinstance(e, bool):
        return {"enabled": e}
    return e if isinstance(e, dict) else {}


def _split(ref: str) -> tuple[Capability, Part | None]:
    cid, _, pid = str(ref).partition(".")
    cap = get(cid)
    if cap is None:
        raise KeyError(f"no capability {cid!r}")
    part = cap.part(pid) if pid else None
    if pid and part is None:
        raise KeyError(f"{cid} has no part {pid!r}")
    return cap, part


def enabled(ref: str) -> bool:
    """Whether a capability ("perception") or one of its parts ("perception.vision") is on.
    An unknown reference is off, and so is a part this machine can't run (Part.unsupported)."""
    try:
        cap, part = _split(ref)
    except KeyError:
        return False
    if part is not None and part.why_not():
        return False
    e = _entry(cap.id)
    if e is BROKEN:
        return False
    on = e.get("enabled")
    if not isinstance(on, bool):
        on = cap.default and cap.builtin             # an installed extension starts off
    if not on or part is None:
        return on
    p = (e.get("parts") or {}).get(part.id) if isinstance(e.get("parts"), dict) else None
    return p if isinstance(p, bool) else part.default


def set_enabled(ref: str, on: bool) -> dict:
    """Turn a capability or part on or off in settings.json (atomic, 0600). Returns its state."""
    cap, part = _split(ref)
    if on and part is not None and part.why_not():
        raise ValueError(part.why_not())
    with _write_lock:
        data = _read()
        if data is BROKEN:
            raise ValueError(f"{settings_path()} cannot be read; fix or remove it first")
        data = json.loads(json.dumps(data))           # a copy: the cached dict stays untouched
        caps = data.setdefault("capabilities", {})
        if not isinstance(caps, dict):
            caps = data["capabilities"] = {}
        e = caps.get(cap.id)
        e = {"enabled": e} if isinstance(e, bool) else (e if isinstance(e, dict) else {})
        if part is None:
            e["enabled"] = bool(on)
        else:
            e.setdefault("parts", {})[part.id] = bool(on)
            if on and not enabled(cap.id):
                e["enabled"] = True                    # turning a part on turns its capability on
        caps[cap.id] = e
        path = settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        osplat.replace(tmp, path)
        _cache.update(key=None, data=None)
    log.info("capability %s turned %s", ref, "on" if on else "off")
    return state(cap.id)


def state(cid: str | None = None):
    """What the settings page and `brahma capabilities` show: every capability with its parts,
    whether each is on, and the doctor's status when it has one. A status is a line of text, or
    {status, add: {key, label}} when Settings can fetch what is missing (POST /api/models/add)."""
    caps = [get(cid)] if cid else all_capabilities()
    out = []
    for cap in caps:
        if cap is None:
            raise KeyError(f"no capability {cid!r}")
        doc = {}
        if cap.doctor is not None:
            try:
                doc = cap.doctor() or {}
            except Exception as e:
                doc = {"": f"status unavailable: {type(e).__name__}"}
        doc = {k: v if isinstance(v, dict) else {"status": v} for k, v in doc.items()}
        out.append({"id": cap.id, "title": cap.title, "summary": cap.summary, "docs": cap.docs,
                    "builtin": cap.builtin, "default": bool(cap.default and cap.builtin),
                    "enabled": enabled(cap.id), "settings_broken": _read() is BROKEN,
                    "parts": [{"id": p.id, "ref": f"{cap.id}.{p.id}", "title": p.title, "summary": p.summary,
                               "enabled": enabled(f"{cap.id}.{p.id}"), "status": doc.get(p.id, {}).get("status"),
                               "add": doc.get(p.id, {}).get("add"),
                               "unsupported": p.why_not()}
                              for p in cap.parts]})
    return out[0] if cid else out


def off_message(ref: str) -> str:
    try:
        cap, part = _split(ref)
    except KeyError:
        return f"{ref} is not available"
    what = f"{cap.title} ({part.title.lower()})" if part else cap.title
    return (f"{what} is turned off on this machine. Turn it on in Settings (/settings) or with: "
            f"brahma capabilities enable {ref}")


# -- surface lookups (what the core calls) ----------------------------------------------------

def _ref(cap: Capability, pid: str) -> str:
    return f"{cap.id}.{pid}" if pid else cap.id


def route_owner(path: str) -> str | None:
    """The part that owns a dashboard URL (longest matching prefix), or None."""
    best, ref = -1, None
    for cap in all_capabilities():
        for prefix, pid in cap.routes.items():
            if path.startswith(prefix) and len(prefix) > best:
                best, ref = len(prefix), _ref(cap, pid)
    return ref


def op_owner(op: str) -> str | None:
    for cap in all_capabilities():
        if op in cap.control_ops:
            return _ref(cap, cap.control_ops[op])
    return None


def plugin_owner(name: str) -> str | None:
    for cap in all_capabilities():
        if name in cap.host_plugins:
            return _ref(cap, cap.host_plugins[name])
    return None


def require(ref: str | None) -> None:
    """Raise CapabilityOff unless `ref` is on (None: the surface belongs to no capability)."""
    if ref is not None and not enabled(ref):
        raise CapabilityOff(ref)


def require_op(op: str) -> None:
    require(op_owner(op))


def page_scripts() -> list[str]:
    """Script URLs the chat page loads: those of enabled capabilities and parts."""
    return [src for cap in all_capabilities() for src, pid in cap.page_scripts.items() if enabled(_ref(cap, pid))]


def serve_http(h, method: str, port: int) -> bool:
    """Let enabled capabilities serve their dashboard routes. The caller has already refused a
    route whose capability is off (route_owner + enabled)."""
    for cap in all_capabilities():
        if cap.http is not None and enabled(cap.id) and cap.http(h, method, port):
            return True
    return False


def graph_facts(node_id: int, state: dict | None = None) -> set:
    """Graph facts of every enabled capability (none for one that is off). `state` is the
    coordinator's registry state, for facts about other nodes."""
    out: set = set()
    for cap in all_capabilities():
        if cap.graph_facts is None or not enabled(cap.id):
            continue
        parts = {p.id for p in cap.parts if enabled(_ref(cap, p.id))}
        try:
            out |= set(cap.graph_facts(node_id, parts, state) or ())
        except Exception:
            log.exception("graph facts of capability %s", cap.id)
    return out


def client_state() -> dict:
    """What a page needs to know, compact: {"perception": true, "perception.vision": true, ...}."""
    out = {}
    for cap in all_capabilities():
        out[cap.id] = enabled(cap.id)
        for p in cap.parts:
            out[f"{cap.id}.{p.id}"] = enabled(f"{cap.id}.{p.id}")
    return out
