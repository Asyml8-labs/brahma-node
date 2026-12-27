# SPDX-License-Identifier: AGPL-3.0-only
"""The mesh profile at the node: the decision and its hold are native/dataplane/src/meshprofile.rs (its
tests); here the node applies them (ShardNode._mesh_profile_update): settings left on auto, and the
coordinator's top-up and retires."""
from types import SimpleNamespace

from brahma import _native
from brahma.config import NodeConfig
from brahma.node import ShardNode

N = 768                                            # Granite 3.1 1B: 24 layers x 32 experts
HOLD_S, TICK_S, RETIRE_AFTER_S = _native.MESH_HOLD_S, _native.MESH_TICK_S, _native.MESH_RETIRE_AFTER_S


def member(cap=1.0, room=1024, board=1, **kw):
    return {"capacity": cap, "board": board, "max_experts": room, "host": "127.0.0.1", "port": 1, **kw}


def far_peer(rtt):
    return member(key="k" * 64, board=99, zone="far", rtt_ms=rtt)


class Coord:
    assigned = True

    def __init__(self):
        self.topups = 0

    async def top_up_replicas(self):
        return 0

    def _spawn(self, coro, name=""):
        self.topups += 1
        coro.close()


class Node:
    """The ShardNode methods that apply the profile, on a plain object (no sockets)."""
    _mesh_view = ShardNode._mesh_view
    _mesh_settings = ShardNode._mesh_settings
    _mesh_profile_update = ShardNode._mesh_profile_update
    _mesh_retire = ShardNode._mesh_retire
    _mesh_retire_one = ShardNode._mesh_retire_one

    def __init__(self, coord=None, members=(), **cfg):
        c = NodeConfig(node_id=1)
        for k, v in cfg.items():
            setattr(c, k, v)
        self.node_id, self.cfg, self.t = 1, c, 1000.0
        self.members = {1: member(), **dict(members)}
        self.spec = SimpleNamespace(expert_ids=["e"] * N, name="granite")
        self.local_copies, self.foreign = frozenset(), frozenset()
        self.coordinator = coord if coord is not None else Coord()
        self.mesh_profile = _native.MeshProfile(vars(c), self._mesh_view(), self.t)
        self._mesh_settings(self.mesh_profile.settings())
        self._mesh_retiring = None

    def update(self):
        return self._mesh_profile_update(self.t)


def test_defaults_are_auto_and_mean_one_copy_elsewhere():
    c = NodeConfig(node_id=1)
    assert (c.expert_replicas, c.replica_zones) == (0, "auto")
    assert int(c.expert_replicas or 1) == 1          # how coordinator code built before the profile reads it


def test_join_applies_the_settings_after_the_hold_and_leave_goes_back():
    n = Node()
    assert n.mesh_profile.current.kind == "alone" and n.cfg.expert_replicas == 1
    n.members[2] = member()
    assert not n.update() and n.mesh_profile.pending.kind == "lan"
    n.t += HOLD_S + 1
    assert n.update() and n.mesh_profile.current.kind == "lan"
    del n.members[2]
    n.update()
    n.t += 2 * HOLD_S + 1                            # one change in the window: twice the hold
    assert n.update() and n.mesh_profile.current.kind == "alone" and n.mesh_profile.applied == 2


def test_user_settings_are_left_alone():
    n = Node(expert_replicas=3, replica_zones="same")
    n.members.update({2: member(), 3: far_peer(80.0)})
    n.t += 1
    n.update()
    n.t += HOLD_S + 1
    assert n.update() and n.mesh_profile.current.kind == "far"
    assert (n.cfg.expert_replicas, n.cfg.replica_zones) == (3, "same")
    assert n.coordinator.topups == 0


def test_far_zone_starts_the_existing_top_up():
    n = Node()
    n.members.update({2: member(), 3: member(zone="far1")})
    n.update()
    n.t += HOLD_S + 1
    assert n.update() and n.cfg.expert_replicas == 2 and n.cfg.replica_zones == "spread"
    assert n.coordinator.topups == 1


def test_members_of_another_model_switch_nothing_on():
    n = Node()
    n.members[2] = member(models=["qwen"])
    n.foreign = frozenset({2})                       # ShardNode.foreign: the model identity
    for _ in range(3):
        n.t += HOLD_S
        n.update()
    assert n.mesh_profile.current.kind == "alone"


def test_advertised_room_is_cleaned_at_the_view():
    from brahma import membership as federation

    def clean(v):
        return federation.clean_member({"capacity": 1.0, "board": 1, "max_experts": v})
    assert clean(512)["max_experts"] == 512
    assert clean(-5)["max_experts"] == 0
    assert clean(10 ** 12)["max_experts"] == federation.MAX_EXPERTS_CLAIM
    for bad in (768.0, "768", True, None, [768], float("nan")):
        assert "max_experts" not in clean(bad)
    assert "max_experts" not in federation.clean_member({"capacity": 1.0})


# -- retiring surplus copies --------------------------------------------------------------------------

class RetireCoord(Coord):
    """A coordinator with `surplus` copies to retire; `short` of them on hosts over their room."""

    def __init__(self, surplus=5, short=0):
        super().__init__()
        self.surplus, self.short, self.retired, self.done = surplus, short, [], True

    async def retire_surplus(self, short_only=False):
        if short_only:
            return ("s", 9) if self.short else None
        return ("e", 2) if self.surplus or self.short else None

    def _spawn(self, coro, name=""):
        if name != "mesh-profile retire":
            self.topups += 1
            coro.close()
            return None
        try:                                         # the front's retire returns at once: one step runs it
            coro.send(None)
        except StopIteration as done:
            if done.value:                           # a copy was picked and retired
                self.retired.append(name)
                if self.short:
                    self.short -= 1
                else:
                    self.surplus -= 1
        return SimpleNamespace(done=lambda: self.done)


def test_surplus_copies_wait_for_half_an_hour_of_lan_then_go_one_per_tick():
    coord = RetireCoord(surplus=3)
    n = Node(coord, members={2: member()})
    for _ in range(10):
        n.t += TICK_S
        n.update()
    assert coord.retired == []                       # not yet: the mesh may go far again
    n.t += RETIRE_AFTER_S
    n.update()
    n.update()                                       # a view change in the same tick retires nothing more
    assert len(coord.retired) == 1
    coord.done = False                               # one at a time: wait for the running retire
    n.t += TICK_S
    n.update()
    assert len(coord.retired) == 1
    coord.done = True
    for _ in range(5):
        n.t += TICK_S
        n.update()
    assert len(coord.retired) == 3 and n.mesh_profile.retired == 3
    assert n.mesh_profile.stats(n.t)["retired"] == 3


def test_a_host_short_of_room_gives_its_copies_back_at_once():
    coord = RetireCoord(surplus=3, short=2)
    n = Node(coord, members={2: member()})
    for _ in range(4):
        n.t += TICK_S
        n.update()
    assert len(coord.retired) == 2 and coord.surplus == 3    # the short host's two, one per tick


def test_one_retire_at_a_time_with_the_real_spawn_helper():
    import asyncio
    from brahma.coordinator import Coordinator

    class Real(RetireCoord):
        _spawn = Coordinator._spawn                  # returns aiotasks.spawn's future

        async def retire_surplus(self, short_only=False):
            self.retired.append("e")
            await self.gate.wait()
            return ("e", 2)

    async def run():
        coord = Real(surplus=3, short=3)
        coord.gate = asyncio.Event()
        n = Node(coord, members={2: member()})
        n.t += TICK_S
        assert n._mesh_retire(coord, n.t)
        await asyncio.sleep(0)
        for _ in range(3):                           # the first retire still drains: nothing more starts
            n.t += TICK_S
            assert not n._mesh_retire(coord, n.t)
            await asyncio.sleep(0)
        assert len(coord.retired) == 1
        coord.gate.set()
        await asyncio.sleep(0)
        n.t += TICK_S
        assert n._mesh_retire(coord, n.t)
        await asyncio.sleep(0)
        assert len(coord.retired) == 2
        await asyncio.gather(*coord._bg)
    asyncio.run(run())


def test_a_declined_or_failed_retire_is_not_counted():
    import asyncio

    from brahma.coordinator import Coordinator

    class Failing(RetireCoord):
        _spawn = Coordinator._spawn

        async def retire_surplus(self, short_only=False):
            self.retired.append("e")
            if len(self.retired) == 1:
                return None                          # the copy moved or its route changed meanwhile
            raise RuntimeError("release_expert failed")

    async def run():
        coord = Failing(surplus=3, short=3)
        n = Node(coord, members={2: member()})
        for _ in range(2):
            n.t += TICK_S
            assert n._mesh_retire(coord, n.t)
            await asyncio.gather(*coord._bg, return_exceptions=True)
        assert len(coord.retired) == 2
        assert n.mesh_profile.retired == 0 and n.mesh_profile.stats(n.t)["retired"] == 0
    asyncio.run(run())


def test_retiring_only_on_the_coordinator():
    coord = RetireCoord(surplus=3, short=1)
    coord.assigned = False
    n = Node(coord, members={2: member()})
    n.t += RETIRE_AFTER_S + 1
    n.update()
    assert coord.retired == []                       # not assigning (not the coordinator yet)
