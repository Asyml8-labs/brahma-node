# SPDX-License-Identifier: AGPL-3.0-only
"""How a node is named wherever a person reads it: its friendly name with its number, "Io (12602)", or
"Node 12602" when no name is known. The API sends the finished text as `title`, so the pages and the CLI only show
it. lanmesh.rs's `titled` is the same rule for the computers heard on the LAN."""
from __future__ import annotations

from .identity import ring_id, valid_key

PHONES = ("android", "ios", "ipados")               # on the account, but not nodes: they have no number


def title(name: str | None, node_id: int | None) -> str:
    if node_id is None:
        return name or "Your device"
    return f"{name} ({node_id})" if name else f"Node {node_id}"


def device_id(d: dict) -> int | None:
    """The node number of one of the account's devices; None for a phone or a tablet."""
    key = d.get("public_key")
    return ring_id(key) if isinstance(key, str) and valid_key(key) and d.get("platform") not in PHONES else None


def titles(node) -> dict[int, str]:
    """Every member of this node's mesh by its number: named by the Mybrahma account, this node by itself."""
    agent = getattr(node, "mybrahma", None)
    devices = (agent.store.state().get("devices") or []) if agent is not None else []
    names = {device_id(d): d.get("name") for d in devices}
    if hasattr(node, "_lan_name"):
        names[node.node_id] = node._lan_name()
    return {n: title(names.get(n), n) for n in list(node.members)}
