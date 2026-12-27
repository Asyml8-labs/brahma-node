# SPDX-License-Identifier: AGPL-3.0-only
"""--member-ui: a member's own dashboard reads the mesh but cannot change it."""
from brahma.coordinator import Coordinator
from brahma.dashboard import MemberConsole


class Node:
    def __init__(self):
        self.calls = []

    async def call_coordinator(self, op, payload):
        self.calls.append((op, payload))
        return {"ok": op}


async def test_reads_go_to_the_coordinator():
    n = Node()
    for op in MemberConsole.READ_OPS:
        assert await MemberConsole(n).handle(op, {"q": 1}) == {"ok": op}
    assert [c[0] for c in n.calls] == list(MemberConsole.READ_OPS)


async def test_writes_never_reach_the_coordinator():
    n = Node()
    got = await MemberConsole(n).handle("set_plasticity", {"plasticity": False})
    assert "coordinator" in got["error"] and n.calls == []


def test_every_read_is_one_the_coordinator_answers_over_the_mesh():
    assert set(MemberConsole.READ_OPS) <= Coordinator.OPS


async def test_an_unreachable_coordinator_is_an_error_reply():
    class Lost:
        async def call_coordinator(self, op, payload):
            raise ConnectionError("no coordinator in the membership view")
    got = await MemberConsole(Lost()).handle("graph_status")
    assert "no coordinator" in got["error"]
