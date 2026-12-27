# SPDX-License-Identifier: AGPL-3.0-only
"""Hosting in a Python-only test mesh (ShardNode servers in this process, no brahma-expertd).

brahma-expertd owns the hosted set (native/dataplane/src/hosting.rs) and tells the node each change
(bridge op `front_hosted`, ShardNode._hosting_changed). These meshes have no child: `place` hands the
node the same news, so its compute serves the experts from their files."""


async def place(node, eids) -> None:
    """The node's copy after brahma-expertd hosted `eids` (host_experts), with the hard links to the
    model's files the child makes in the node's experts directory."""
    import os
    for e in eids:
        if not node.experts.on_disk(e):
            os.link(os.path.abspath(node._source_file(e)), node.experts.path(e))
    hosted = {**node.hosted, **{str(e): "active" for e in eids}}
    await node._hosting_changed({"hosted": hosted, "gen": getattr(node, "hosting_gen", 0) + 1})


async def unhost(node, eids) -> None:
    """The node's copy after brahma-expertd dropped `eids` (drop_expert)."""
    hosted = {e: s for e, s in node.hosted.items() if e not in set(eids)}
    await node._hosting_changed({"hosted": hosted, "gen": getattr(node, "hosting_gen", 0) + 1,
                                 "dropped": list(eids)})


def stand_in(node) -> None:
    """Answer a coordinator's hosting orders (and the node's own: hosting_order) on a node without
    brahma-expertd, as the child would
    for orders it accepts (its refusals and checks are hosting.rs's, tested there): host and pull
    link the model's files (a pull builds the expert from this node's own files, as from an
    untrusted source), drop and release take them away, and the checksums are the file digests."""
    from brahma import weights as W

    async def host_experts(p):
        await place(node, p["eids"])
        return {"hosted": len(node.hosted)}

    async def pull_expert(p):
        await place(node, [p["expert_id"]])
        return {"checksum": W.digest_bytes(W.read_bytes(node.experts.path(p["expert_id"]))), "bytes": 0,
                "source": "local"}

    async def drop_expert(p):
        await unhost(node, [p["expert_id"]])
        return {"dropped": p["expert_id"]}

    async def release_expert(p):
        await unhost(node, [p["expert_id"]])
        return {"draining": p["expert_id"]}

    async def checksum(p):
        eid = p["expert_id"]
        if eid not in node.hosted:
            raise KeyError(f"{eid} is not hosted here")
        return {"checksum": W.digest_bytes(W.read_bytes(node.experts.path(eid)))}

    async def digest(p):
        return {"digest": (await checksum(p))["checksum"]}
    async def order(op, p=None, **kw):                  # the node's own orders (ShardNode.hosting_order)
        r = await getattr(node, f"op_{op}")(p or {})
        return dict(r)
    node.hosting_order = order
    node.op_host_experts, node.op_pull_expert = host_experts, pull_expert
    node.op_drop_expert, node.op_release_expert = drop_expert, release_expert
    node.op_expert_checksum, node.op_expert_digest = checksum, digest
