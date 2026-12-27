# SPDX-License-Identifier: AGPL-3.0-only
"""Network calibration (BNP/1) and the Link Weave multipath lanes."""
import asyncio
import socket
import sys
import threading
import time

import pytest

from brahma import multipath as mp
from brahma import netprobe as n


@pytest.fixture
def server():
    loop = asyncio.new_event_loop()
    srv = n.ProbeServer(key="mesh-key", bytes_per_ip_per_min=8 << 20)
    port = loop.run_until_complete(srv.start("127.0.0.1", 0))
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    yield srv, f"127.0.0.1:{port}"
    loop.call_soon_threadsafe(loop.stop)


def test_ping_download_upload(server):
    _, addr = server
    r = n.bnp_ping(addr, 8, b"mesh-key")
    assert r["loss"] == 0 and r["p50_ms"] < 50
    data, took = n.bnp_download(addr, 300_000, b"mesh-key")
    assert len(data) == 300_000 and took > 0
    assert n.bnp_upload(addr, 300_000, b"mesh-key") > 0


def test_wrong_key_and_replay_rejected(server):
    srv, addr = server
    with pytest.raises(PermissionError):
        n.bnp_ping(addr, 2, b"other-key")
    hdr = n.make_header(b"P", 1, b"mesh-key", nonce=b"12345678")
    assert srv.check(hdr, "1.2.3.4")[0] == n.OK
    assert srv.check(hdr, "1.2.3.4")[0] == n.DENIED                    # replayed nonce
    old = n.make_header(b"P", 1, b"mesh-key", now_ms=int((time.time() - 3600) * 1e3))
    assert srv.check(old, "1.2.3.4")[0] == n.DENIED                    # stale clock
    forged = bytearray(n.make_header(b"D", 10, b"mesh-key"))
    forged[5:13] = (50 << 20).to_bytes(8, "big")                         # tamper with the size
    assert srv.check(bytes(forged), "1.2.3.4")[0] == n.DENIED


def test_limits(server):
    srv, addr = server
    assert srv.check(n.make_header(b"D", n.MAX_BYTES + 1, b"mesh-key"), "9.9.9.9")[0] == n.BAD_REQUEST
    assert srv.check(n.make_header(b"P", n.MAX_PINGS + 1, b"mesh-key"), "9.9.9.9")[0] == n.BAD_REQUEST
    n.bnp_download(addr, 6 << 20, b"mesh-key")                            # 6 of the 8 MiB per-minute budget
    with pytest.raises(PermissionError):
        n.bnp_download(addr, 4 << 20, b"mesh-key")


def test_probe_network_against_local_mothership(server):
    _, addr = server
    r = n.probe_network([addr], "mesh-key", budget_s=3, measure_hops=False)
    lk = r["links"][0]
    assert lk["mothership"] == addr and lk["down_mb_s"] > 0 and lk["up_mb_s"] > 0
    s = n.summary(r)
    assert s["rtt_ms"] is not None and s["plan"] == "single"


def test_parsers():
    mac = ("Destination Gateway Flags Netif Expire\n"
           "default 192.168.68.1 UGScg en0\ndefault 10.0.0.1 UGScIg en7\ndefault link#22 UCSIg utun3\n")
    assert n.parse_netstat_defaults(mac) == [("en0", "192.168.68.1"), ("en7", "10.0.0.1"), ("utun3", None)]
    lin = "default via 192.168.1.1 dev eth0 proto dhcp metric 100\ndefault via 10.1.1.1 dev wwan0 metric 700\n"
    assert n.parse_ip_route_defaults(lin) == [("eth0", "192.168.1.1"), ("wwan0", "10.1.1.1")]
    hw = n.parse_hardware_ports("Hardware Port: Wi-Fi\nDevice: en0\n\nHardware Port: iPhone USB\nDevice: en7\n"
                                "\nHardware Port: Thunderbolt Ethernet Slot 1\nDevice: en8\n")
    assert hw == {"en0": "wifi", "en7": "tether", "en8": "ethernet"}
    tr = " 1  192.168.68.1  2.1 ms\n 2  *\n 3  1.1.1.1  9.0 ms\n"
    assert n.parse_traceroute(tr, "1.1.1.1") == {"hops": 3, "reached": True, "path": ["192.168.68.1", "1.1.1.1"]}


def test_plan_prefers_effective_latency_and_hedges():
    fiber = mp.LinkState("fiber", 12, 1, 0.0, 100)
    lte = mp.LinkState("lte", 30, 8, 0.01, 20)
    sat = mp.LinkState("sat", 600, 50, 0.0, 50)
    p = mp.plan([lte, sat, fiber])
    assert p.token == "fiber" and p.hedge == "lte" and p.mode == "hedged"
    assert p.bulk_weights["fiber"] > p.bulk_weights["sat"] > p.bulk_weights["lte"]
    assert mp.plan([fiber, sat]).hedge is None                          # too slow to ever win a race
    assert mp.plan([]).mode == "none"


def test_hedged_request_beats_a_stalled_primary():
    w = mp.Weave([mp.LinkState("a", 5, 0, 0, 10, p90_ms=6), mp.LinkState("b", 8, 0, 0, 10, p90_ms=9)])

    async def send(link):
        await asyncio.sleep(1.0 if link == "a" else 0.008)              # primary stalls
        return link

    t0 = time.perf_counter()
    assert asyncio.run(w.hedged(send)) == "b"
    assert time.perf_counter() - t0 < 0.2 and w.hedges == 1


def test_hedge_fails_over_when_primary_errors():
    w = mp.Weave([mp.LinkState("a", 5, 0, 0, 10, p90_ms=6), mp.LinkState("b", 8, 0, 0, 10, p90_ms=9)])

    async def send(link):
        if link == "a":
            raise ConnectionError("down")
        return link

    assert asyncio.run(w.hedged(send)) == "b"


def test_striped_download_uses_both_links_and_survives_a_failure():
    w = mp.Weave([mp.LinkState("fast", 1, 0, 0, 40), mp.LinkState("slow", 1, 0, 0, 10),
                  mp.LinkState("flaky", 1, 0, 0, 20)])
    payload = bytes(range(256)) * 4096                                  # 1 MiB
    calls = {"flaky": 0}

    async def fetch(link, off, size):
        if link == "flaky":
            calls["flaky"] += 1
            raise ConnectionError("dropped")
        await asyncio.sleep(size / ((40 if link == "fast" else 10) * (1 << 20)))
        return payload[off:off + size]

    out = asyncio.run(w.striped(len(payload), fetch, chunk=64 << 10))
    assert out == payload
    assert w.bytes_by_link["fast"] > w.bytes_by_link["slow"] > 0
    assert not w.links["flaky"].healthy and calls["flaky"] >= 3


def test_dscp_marking():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with s:
        assert mp.mark(s, "token")
        assert s.getsockopt(socket.IPPROTO_IP, socket.IP_TOS) == 34 << 2
        mp.mark(s, "bulk")
        assert s.getsockopt(socket.IPPROTO_IP, socket.IP_TOS) == 1 << 2


def test_nearest_mothership_is_chosen_and_open_server_accepts_keyed_probes():
    loop = asyncio.new_event_loop()
    near, far = n.ProbeServer(None), n.ProbeServer(None)                 # hosted: open, rate-limited
    p1 = loop.run_until_complete(near.start("127.0.0.1", 0))
    p2 = loop.run_until_complete(far.start("127.0.0.1", 0))
    orig = far._serve

    async def slow(op, arg, reader, writer):
        if op == b"P":
            for _ in range(arg):
                data = await reader.readexactly(8)
                await asyncio.sleep(0.02)
                writer.write(data)
                await writer.drain()
        else:
            await orig(op, arg, reader, writer)
    far._serve = slow
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        r = n.probe_network([f"127.0.0.1:{p2}", f"127.0.0.1:{p1}"], "my-mesh-key", budget_s=2,
                            measure_bandwidth=False, measure_hops=False)
        assert r["links"][0]["mothership"] == f"127.0.0.1:{p1}"
        assert len(r["links"][0]["candidates"]) == 2
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_default_mothership_from_env(monkeypatch):
    monkeypatch.setenv("BRAHMA_MOTHERSHIP", "probe-use1.example:47110, probe-euw1.example:47110")
    assert n.default_motherships() == ["probe-use1.example:47110", "probe-euw1.example:47110"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no fork: subprocess always uses CreateProcess there")
def test_system_tools_run_without_fork(monkeypatch):
    """The node shells out while gRPC threads are live: it must use posix_spawn, never fork."""
    import subprocess

    def no_fork(*a, **k):
        raise AssertionError("fork_exec used: gRPC channels could wedge")
    monkeypatch.setattr(subprocess, "_fork_exec", no_fork)
    assert "hello" in n._run(["echo", "hello"])
    n.list_links()                                    # netstat / ifconfig / ip, all spawned
