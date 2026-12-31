# SPDX-License-Identifier: AGPL-3.0-only
"""Switching the owner's computers together to a model that none but the biggest can hold alone.

A node restarts to change its model, and computers share a model's experts only while they run the same one. So when
the owner picks a model that fits only across the linked devices (models_api.mesh_fit: "mesh"), the pick goes to the
others too:

1. Each linked computer on this network is asked (`model_check`) whether it can: it has the model (the same conversion,
   in a folder of any name), it can restart itself, and no restart is under way. One that can't, that doesn't answer or
   whose version is too old to know the question is left out, by name and with the reason.
2. If the rest and this one can't run the model together, nothing changes anywhere, and the answer says why.
3. Else they are told to switch (`switch_model`), the biggest first. It holds the dense part, so from then on the model
   runs whatever becomes of the others; if it fails, the next biggest takes its place or, when none can, nothing has
   changed. One that takes the switch and loses its answer on the way is asked again until it says which model it runs.
   This computer switches last.

This computer is too small for the dense part (else the model would not be "mesh"), so its chats run on the biggest one:
`shared.away` in config.json, passed to the front by hfengine (chatplace.rs `Biggest`). The first to switch coordinates,
unless a computer that already runs the model does. Nothing is downloaded on another computer without being asked.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time

from . import models_api
from .nodename import titles
from .overlayfiles import base_digest

log = logging.getLogger("brahma.meshswitch")

CHECK_S = 6.0                  # how long a computer gets to say whether it can
ORDER_S = 10.0                 # ... and to take the switch
CONFIRM_S = 45.0               # ... and, when its answer to that was lost, to come back and say which model it runs
WHY = {"missing": "doesn't have the model yet (add it there in Settings)",
       "restart": "is already restarting",
       "no_run": "can't restart itself (Mybrahma was not started by the app or its service there)",
       "old": "needs a newer version of Mybrahma",
       "silent": "didn't answer",
       "unsure": "didn't confirm the switch, and may have changed its model",
       "failed": "could not switch"}


def _base(path: str) -> str | None:
    try:
        return base_digest(path)
    except Exception:                                       # no manifest, or a release that doesn't check
        return None


def check(node, base) -> dict:
    """A linked computer's answer to `model_check`: {ok, id, active, coordinator}, or {ok: False, why: a key of WHY}."""
    found = [m for m in models_api.installed() if isinstance(base, str) and _base(m["path"]) == base]
    if not found:
        return {"ok": False, "why": "missing"}
    if models_api.restart_pending():
        return {"ok": False, "why": "restart"}
    active = models_api._active_path(node)
    m = next((m for m in found if m["path"] == active), found[0])
    if m["path"] == active:
        return {"ok": True, "id": m["id"], "active": True, "coordinator": bool(getattr(node, "coordinator", None))}
    if models_api.why_not(node):
        return {"ok": False, "why": "no_run"}
    return {"ok": True, "id": m["id"], "active": False, "coordinator": False}


async def _ask(node, o: dict, base: str) -> dict:
    """`o` (models_api.linked) with its answer."""
    from .rpc import control
    try:
        r = await control(node.stub_for(o["node_id"]), "model_check", {"base": base}, timeout=CHECK_S)
    except RuntimeError as e:                               # it answered, and refused
        r = {"ok": False, "why": "old" if "unknown op" in str(e) else "failed"}
    except Exception:
        r = {"ok": False, "why": "silent"}
    if not isinstance(r, dict) or (r.get("ok") and not isinstance(r.get("id"), str)):
        r = {"ok": False, "why": "failed"}
    return {**o, **{k: r.get(k) for k in ("ok", "id", "active", "coordinator", "why")}}


async def _took(node, o: dict, base: str) -> bool | None:
    """Whether `o` runs the model after all, once it says so (it restarts meanwhile). None: it never did."""
    until = time.monotonic() + CONFIRM_S
    while time.monotonic() < until:
        r = await _ask(node, o, base)
        if r["ok"]:
            return bool(r["active"])
        await asyncio.sleep(1.0)
    return None


async def _order(node, o: dict, coordinator: bool, base: str) -> str | None:
    """Tell `o` to switch: None when it does, else why not."""
    from .rpc import control
    try:
        await control(node.stub_for(o["node_id"]), "switch_model", {"id": o["id"], "coordinator": coordinator}, timeout=ORDER_S)
        return None
    except RuntimeError as e:
        log.warning("node %d did not switch: %s", o["node_id"], e)
        return "restart" if "already under way" in str(e) else "failed"
    except Exception as e:
        log.warning("node %d did not answer the switch: %s", o["node_id"], e)
        took = await _took(node, o, base)                   # only its answer may be lost
        return None if took else "unsure" if took is None else "silent"


async def share(node, m: dict, have: float) -> dict:
    """Switch the linked computers to `m` (models_api.installed). -> {ok, switched, left_out: {id: why}, coordinator}"""
    base = await asyncio.to_thread(_base, m["path"])
    others = models_api.linked(node)
    asked = await asyncio.gather(*(_ask(node, o, base) for o in others)) if base else [
        {**o, "ok": False, "why": "missing"} for o in others]
    left = {o["node_id"]: o["why"] if o["why"] in WHY else "failed" for o in asked if not o["ok"]}
    active = [o for o in asked if o["ok"] and o["active"]]
    ready = sorted((o for o in asked if o["ok"] and not o["active"]), key=lambda o: -o["ram_gb"])
    lead = any(o["coordinator"] for o in active)            # one of them coordinates this model already
    done: list[dict] = []

    def fits() -> bool:
        return models_api.mesh_fit(m["ram_gb"], have, active + ready, m["dense_gb"]) == "mesh"

    while not done and ready:
        if not fits():
            return {"ok": False, "left_out": left}
        if why := await _order(node, ready[0], not lead, base):
            left[ready.pop(0)["node_id"]] = why
        else:
            done.append(ready.pop(0))
            lead = True
    if not done and not fits():
        return {"ok": False, "left_out": left}
    for o, why in zip(ready, await asyncio.gather(*(_order(node, o, False, base) for o in ready)), strict=True):
        if why:
            left[o["node_id"]] = why
        else:
            done.append(o)
    return {"ok": True, "switched": [o["node_id"] for o in done], "running": [o["node_id"] for o in active],
            "left_out": left, "coordinator": not lead}


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


_one = threading.Lock()        # one shared switch at a time from this computer


def switch(node, m: dict, have: float) -> tuple[int, dict]:
    """The model picker's switch to a model that needs the linked computers. Called off the node's event loop (the
    dashboard's request thread). Returns (status, body) as models_api.switch does."""
    if not _one.acquire(blocking=False):
        return 409, {"error": "Your linked computers are being switched already.", "fit": "mesh"}
    try:
        r = asyncio.run_coroutine_threadsafe(share(node, m, have), node._loop).result(timeout=300)
    except (Exception, concurrent.futures.CancelledError) as e:
        log.warning("sharing %s with the linked computers failed", m["name"], exc_info=True)
        return 409, {"error": f"Your linked computers could not be asked to run {m['name']}: {type(e).__name__}.", "fit": "mesh"}
    finally:
        _one.release()
    names = titles(node)
    title = lambda n: names.get(n, f"Node {n}")
    left = " ".join(f"{title(n)} {WHY[why]}." for n, why in r["left_out"].items())
    listed = [{"node_id": n, "title": title(n), "why": WHY[why]} for n, why in r["left_out"].items()]
    if not r["ok"]:
        no = "No other model" if "unsure" in r["left_out"].values() else "No model"
        return 409, {"error": f"{m['name']} needs more than one of your computers, and not enough of them can run it now. "
                              f"{left} {no} was changed.", "fit": "mesh", "left_out": listed}
    if models_api.restart_pending():                        # another computer's pick reached this one meanwhile
        return 409, {"error": "Another of your computers is switching this one's model.", "fit": "mesh"}
    models_api.write_model_config(m["id"], coordinator=r["coordinator"])
    models_api._restart.set()
    with_ = [title(n) for n in r["switched"]]
    text = f"Restarting {_and(['this computer', *with_])} to load {m['name']}, which they run together."
    if not with_:
        text = f"Restarting this computer to load {m['name']} together with {_and([title(n) for n in r['running']])}."
    if left:
        text += f" Left out: {left}"
    return 200, {"ok": True, "restarting": True, "id": m["id"], "name": m["name"], "fit": "mesh", "message": text,
                 "switched": [{"node_id": n, "title": title(n)} for n in r["switched"]], "left_out": listed}
