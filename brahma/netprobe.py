# SPDX-License-Identifier: AGPL-3.0-only
"""Network calibration at boot: links, latency, hops and bandwidth to the mothership.

The CPU/disk/RAM profiler says what a node can compute; this says how fast it can talk. For
each internet-connected link (NIC) the node measures:

* gateway round trip (ICMP, unprivileged datagram socket),
* round trip, jitter and loss to the mothership (BNP pings over TCP),
* the hop count to the mothership (traceroute, when present),
* download and upload bandwidth (adaptive transfers, two streams).

The mothership is any host running ``brahma probe-server``: a seed node, or the hosted
service once it exists. Nodes never probe third-party hosts on their own.

BNP/1 (Brahma Net Probe) runs over TCP. The client sends a 45-byte header:

    b"BNP1" | op (1) | arg u64 | unix ms u64 | nonce (8) | HMAC-SHA256[:16] over the first 29 bytes

``op`` is P (``arg`` pings of 8 bytes echoed), D (server sends ``arg`` bytes) or U (client sends
``arg`` bytes; server replies with the count and its own elapsed ns). With a key, the server
rejects bad MACs, clocks off by more than 60 s, and replayed nonces. Every server caps
transfer sizes, concurrent connections and bytes per address, so it cannot be used to
amplify traffic.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from . import multipath

log = logging.getLogger("brahma.netprobe")

MAGIC = b"BNP1"
HEADER = struct.Struct("!4scQQ8s16s")         # 45 bytes
DEFAULT_PORT = 47110
MAX_BYTES = 64 << 20                          # per transfer
MAX_PINGS = 64
CLOCK_SKEW_S = 60
OK, DENIED, BAD_REQUEST, BUSY = b"\x00", b"\x01", b"\x02", b"\x03"
_FILL = os.urandom(64 << 10)                  # incompressible payload block

IP_BOUND_IF = 25                              # macOS: bind a socket to an interface index
SO_BINDTODEVICE = 25                          # Linux


# -- links ----------------------------------------------------------------------------

@dataclass
class Link:
    name: str
    index: int
    addr: str | None
    gateway: str | None
    kind: str                                 # ethernet | wifi | tether | cellular | vpn
    default: bool = True


def _run(cmd: list[str], timeout: float = 3.0) -> str:
    """Run a system tool without fork(). The node runs this while gRPC threads are live, and
    forking a process with gRPC threads can wedge its channels; posix_spawn copies nothing.
    CPython uses posix_spawn only for an absolute executable with close_fds=False."""
    exe = cmd[0] if os.path.isabs(cmd[0]) else shutil.which(cmd[0])
    if not exe:
        return ""
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout,
                              close_fds=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_netstat_defaults(text: str) -> list[tuple[str, str | None]]:
    """macOS `netstat -rn -f inet`: [(interface, gateway)] for each default route."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 4 and f[0] == "default":
            gw = None if f[1].startswith("link#") else f[1]
            if (f[3], gw) not in out:
                out.append((f[3], gw))
    return out


def parse_ip_route_defaults(text: str) -> list[tuple[str, str | None]]:
    """Linux `ip -o -4 route show default`."""
    out = []
    for line in text.splitlines():
        dev = re.search(r"\bdev (\S+)", line)
        via = re.search(r"\bvia (\S+)", line)
        if line.startswith("default") and dev:
            out.append((dev.group(1), via.group(1) if via else None))
    return out


def parse_hardware_ports(text: str) -> dict[str, str]:
    """macOS `networksetup -listallhardwareports`: {device: kind}."""
    kinds, port = {}, ""
    for line in text.splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip().lower()
        elif line.startswith("Device:"):
            dev = line.split(":", 1)[1].strip()
            if "wi-fi" in port or "airport" in port:
                kinds[dev] = "wifi"
            elif "iphone" in port or "ipad" in port:
                kinds[dev] = "tether"
            else:
                kinds[dev] = "ethernet"
    return kinds


def _kind(name: str, hw: dict[str, str]) -> str:
    if name.startswith(("utun", "tun", "wg", "ipsec", "ppp", "tap")):
        return "vpn"
    if name.startswith(("wwan", "rmnet", "pdp_ip")):
        return "cellular"
    if name in hw:
        return hw[name]
    if os.path.exists(f"/sys/class/net/{name}/wireless"):
        return "wifi"
    return "ethernet"


def _addr(name: str) -> str | None:
    if sys.platform == "darwin":
        m = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)", _run(["/sbin/ifconfig", name]))
    else:
        m = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)", _run(["ip", "-o", "-4", "addr", "show", "dev", name]))
    return m.group(1) if m else None


def list_links() -> list[Link]:
    """Interfaces that carry a default route, i.e. can reach the internet."""
    if sys.platform == "darwin":
        defaults = parse_netstat_defaults(_run(["/usr/sbin/netstat", "-rn", "-f", "inet"]))
        hw = parse_hardware_ports(_run(["/usr/sbin/networksetup", "-listallhardwareports"]))
    else:
        defaults = parse_ip_route_defaults(_run(["ip", "-o", "-4", "route", "show", "default"]))
        hw = {}
    index = {n: i for i, n in socket.if_nameindex()}
    return [Link(name, index.get(name, 0), _addr(name), gw, _kind(name, hw))
            for name, gw in defaults if name in index]


def bind_to_link(sock: socket.socket, link: Link | None) -> str:
    """Send this socket's traffic out of `link`. Returns how the binding was done."""
    if link is None:
        return "os"
    if sys.platform == "darwin" and link.index:
        sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, link.index)
        return "bound_if"
    try:
        sock.setsockopt(socket.SOL_SOCKET, SO_BINDTODEVICE, link.name.encode())
        return "bindtodevice"
    except OSError:
        pass
    if link.addr:                             # Linux without CAP_NET_RAW: needs policy routing to stick
        sock.bind((link.addr, 0))
        return "source"
    return "os"


# -- statistics -----------------------------------------------------------------------

def rtt_summary(rtts: list[float], sent: int) -> dict:
    if not rtts:
        return {"loss": 1.0}
    s = sorted(rtts)
    jitter = statistics.fmean(abs(a - b) for a, b in zip(rtts, rtts[1:])) if len(rtts) > 1 else 0.0
    return {"p50_ms": round(s[len(s) // 2], 2), "p90_ms": round(s[min(len(s) - 1, int(len(s) * 0.9))], 2),
            "min_ms": round(s[0], 2), "jitter_ms": round(jitter, 2),
            "loss": round(1 - len(rtts) / max(sent, 1), 3)}


# -- ICMP to the gateway --------------------------------------------------------------

def _checksum(b: bytes) -> int:
    if len(b) % 2:
        b += b"\0"
    s = sum(struct.unpack(f"!{len(b) // 2}H", b))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return ~s & 0xFFFF


def icmp_rtt(host: str, count: int = 5, timeout: float = 0.5, link: Link | None = None) -> dict | None:
    """Echo round trips without root (macOS, and Linux when ping_group_range allows it)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP)
    except OSError:
        return None
    rtts = []
    with s:
        s.settimeout(timeout)
        try:
            bind_to_link(s, link)
        except OSError:
            pass
        ident = os.getpid() & 0xFFFF
        for seq in range(1, count + 1):
            body = struct.pack("!d", time.perf_counter()) + b"brahma"
            hdr = struct.pack("!BBHHH", 8, 0, 0, ident, seq)
            pkt = struct.pack("!BBHHH", 8, 0, _checksum(hdr + body), ident, seq) + body
            t0 = time.perf_counter()
            try:
                s.sendto(pkt, (host, 0))
                while True:
                    data = s.recv(1024)
                    if data and data[0] >> 4 == 4:           # macOS includes the IP header
                        data = data[(data[0] & 0x0F) * 4:]
                    if len(data) >= 8 and data[0] == 0 and struct.unpack("!H", data[6:8])[0] == seq:
                        rtts.append((time.perf_counter() - t0) * 1e3)
                        break
            except OSError:
                continue
    return rtt_summary(rtts, count)


# -- BNP client -----------------------------------------------------------------------

def _mac(key: bytes | None, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()[:16] if key else b"\0" * 16


def make_header(op: bytes, arg: int, key: bytes | None, now_ms: int | None = None,
                nonce: bytes | None = None) -> bytes:
    now_ms = int(time.time() * 1e3) if now_ms is None else now_ms
    nonce = os.urandom(8) if nonce is None else nonce
    body = struct.pack("!4scQQ8s", MAGIC, op, arg, now_ms, nonce)
    return body + _mac(key, body)


def _addr_tuple(addr: str) -> tuple[str, int]:
    host, sep, port = addr.rpartition(":")
    return (host, int(port)) if sep and port else (host or addr, DEFAULT_PORT)


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("closed by mothership")
        buf += chunk
    return bytes(buf)


def connect(addr: str, op: bytes, arg: int, key: bytes | None = None, link: Link | None = None,
            timeout: float = 3.0) -> tuple[socket.socket, float]:
    """Open a BNP session; returns the socket and the TCP connect time (one round trip)."""
    host, port = _addr_tuple(addr)
    info = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)[0]
    s = socket.socket(info[0], info[1], info[2])
    try:
        s.settimeout(timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        multipath.mark(s, "token" if op == b"P" else "bulk")
        bind_to_link(s, link)
        t0 = time.perf_counter()
        s.connect(info[4])
        connect_ms = (time.perf_counter() - t0) * 1e3
        s.sendall(make_header(op, arg, key))
        status = _recv_exact(s, 1)
        if status != OK:
            raise PermissionError(f"mothership refused the probe (code {status[0]})")
        return s, connect_ms
    except BaseException:
        s.close()
        raise


def bnp_ping(addr: str, count: int = 10, key: bytes | None = None, link: Link | None = None) -> dict:
    s, connect_ms = connect(addr, b"P", min(count, MAX_PINGS), key, link)
    rtts = []
    with s:
        for i in range(min(count, MAX_PINGS)):
            t0 = time.perf_counter()
            try:
                s.sendall(struct.pack("!Q", i))
                if _recv_exact(s, 8) == struct.pack("!Q", i):
                    rtts.append((time.perf_counter() - t0) * 1e3)
            except OSError:
                break
    out = rtt_summary(rtts, min(count, MAX_PINGS))
    out["connect_ms"] = round(connect_ms, 2)
    return out


def bnp_download(addr: str, nbytes: int, key: bytes | None = None,
                 link: Link | None = None) -> tuple[bytes, float]:
    """Fetch `nbytes` of probe data; returns (data, seconds)."""
    s, _ = connect(addr, b"D", nbytes, key, link)
    with s:
        t0 = time.perf_counter()
        data = _recv_exact(s, nbytes)
        return data, time.perf_counter() - t0


def bnp_upload(addr: str, nbytes: int, key: bytes | None = None, link: Link | None = None) -> float:
    """MB/s as timed by the mothership (it sees the bytes arrive)."""
    s, _ = connect(addr, b"U", nbytes, key, link)
    with s:
        view, sent = memoryview(_FILL), 0
        while sent < nbytes:
            n = min(len(view), nbytes - sent)
            s.sendall(view[:n])
            sent += n
        got, ns = struct.unpack("!QQ", _recv_exact(s, 16))
    return got / (1 << 20) / max(ns / 1e9, 1e-6)


def bandwidth(addr: str, direction: str, key: bytes | None = None, link: Link | None = None,
              budget_s: float = 2.0, streams: int = 2) -> float:
    """Adaptive: double the transfer until one takes >= 0.4 s (or 32 MiB, or the budget)."""
    size, best, t_end = 256 << 10, 0.0, time.perf_counter() + budget_s
    with ThreadPoolExecutor(streams) as pool:
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            try:
                if direction == "down":
                    parts = list(pool.map(lambda _: bnp_download(addr, size, key, link)[0], range(streams)))
                    took = time.perf_counter() - t0
                    rate = sum(map(len, parts)) / (1 << 20) / max(took, 1e-6)
                else:
                    rate = sum(pool.map(lambda _: bnp_upload(addr, size, key, link), range(streams)))
                    took = time.perf_counter() - t0
            except PermissionError:
                if best:                          # the mothership's byte budget ran out: keep what we have
                    break
                raise
            best = max(best, rate)
            if took >= 0.4 or size >= 32 << 20:
                break
            size *= 2
    return round(best, 1)


def traceroute_hops(host: str, link: Link | None = None, max_hops: int = 24, timeout: float = 10.0) -> dict | None:
    """Hop count to `host` from the system traceroute, when one is installed."""
    exe = next((p for p in ("/usr/sbin/traceroute", "/usr/bin/traceroute", "/bin/traceroute") if os.path.exists(p)), None)
    if not exe:
        return None
    cmd = [exe, "-n", "-q", "1", "-w", "1", "-m", str(max_hops)]
    if link is not None:
        cmd += ["-i", link.name]
    try:
        target = socket.gethostbyname(host)
    except OSError:
        return None
    return parse_traceroute(_run(cmd + [target], timeout=timeout), target)


def parse_traceroute(text: str, target: str) -> dict | None:
    path, hops = [], None
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+(\S+)", line)
        if not m:
            continue
        n, ip = int(m.group(1)), m.group(2)
        path.append(None if ip == "*" else ip)
        if ip == target:
            hops = n
            break
    if not path:
        return None
    return {"hops": hops or len(path), "reached": hops is not None,
            "path": [p for p in path if p]}


# -- the whole calibration ------------------------------------------------------------

def probe_link(link: Link | None, motherships: list[str], key: bytes | None, budget_s: float,
               measure_bandwidth: bool = True, measure_hops: bool = True) -> dict:
    t0 = time.perf_counter()
    out = asdict(link) if link else {"name": "os-default"}
    if link and link.gateway:
        out["gateway_rtt"] = icmp_rtt(link.gateway, link=link)
    # Hosted motherships run in several AWS regions: ping each briefly, calibrate against the nearest.
    pings = []
    for ms in motherships:
        try:
            r = bnp_ping(ms, 5, key, link)
            if r.get("p50_ms") is not None:
                pings.append((r["p50_ms"], ms, r))
        except (OSError, PermissionError) as e:
            out.setdefault("errors", []).append(f"{ms}: {e}")
    if pings:
        pings.sort(key=lambda x: x[0])
        out["candidates"] = {ms: p50 for p50, ms, _ in pings}
        ms = pings[0][1]
        out["mothership"] = ms
        try:
            out["rtt"] = bnp_ping(ms, 10, key, link)
        except (OSError, PermissionError):
            out["rtt"] = pings[0][2]
        left = budget_s - (time.perf_counter() - t0)
        if measure_bandwidth and left > 1:
            try:
                out["down_mb_s"] = bandwidth(ms, "down", key, link, budget_s=left / 2)
                out["up_mb_s"] = bandwidth(ms, "up", key, link, budget_s=left / 2)
            except (OSError, PermissionError) as e:
                out.setdefault("errors", []).append(f"bandwidth: {e}")
        if measure_hops:
            out["route"] = traceroute_hops(_addr_tuple(ms)[0], link)
    out["took_s"] = round(time.perf_counter() - t0, 2)
    return out


def default_motherships() -> list[str]:
    """The hosted Brahma probe endpoints (AWS, one per region), from BRAHMA_MOTHERSHIP.

    Comma-separated host:port. There is no built-in default until the hosted service has a
    registered domain: a hard-coded unregistered name could be claimed by anyone."""
    return [m.strip() for m in os.environ.get("BRAHMA_MOTHERSHIP", "").split(",") if m.strip()]


def probe_network(motherships: list[str], key: str | bytes | None = None, budget_s: float = 8.0,
                  measure_bandwidth: bool = True, measure_hops: bool = True) -> dict:
    """Calibrate every internet link, then plan how to use them (multipath.plan).

    The key signs probes for a private mothership; an open (hosted) one ignores it."""
    motherships = list(motherships) or default_motherships()
    t0 = time.perf_counter()
    kb = key.encode() if isinstance(key, str) else key
    local = motherships and all(_addr_tuple(m)[0] in ("127.0.0.1", "localhost", "::1") for m in motherships)
    links = [None] if local else ([lk for lk in list_links() if lk.kind != "vpn"] or [None])
    per = budget_s / len(links)
    results = [probe_link(lk, motherships, kb, per, measure_bandwidth, measure_hops) for lk in links]
    report = {"links": results, "motherships": motherships, "took_s": None}
    if not motherships:
        report["note"] = "no mothership configured: only gateway latency was measured (brahma init --mothership host:port)"
    report["plan"] = multipath.plan([multipath.LinkState.from_probe(r) for r in results]).as_dict()
    report["took_s"] = round(time.perf_counter() - t0, 2)
    return report


def summary(report: dict) -> dict:
    """The few numbers placement and `brahma status` need."""
    best = [r for r in report.get("links", []) if r.get("rtt", {}).get("p50_ms") is not None]
    best.sort(key=lambda r: r["rtt"]["p50_ms"])
    out = {"links": len(report.get("links", [])), "mothership": best[0]["mothership"] if best else None}
    if best:
        out.update(rtt_ms=best[0]["rtt"]["p50_ms"], jitter_ms=best[0]["rtt"].get("jitter_ms"),
                   hops=(best[0].get("route") or {}).get("hops"),
                   down_mb_s=sum(r.get("down_mb_s", 0) for r in best),
                   up_mb_s=sum(r.get("up_mb_s", 0) for r in best))
    gws = [r["gateway_rtt"]["p50_ms"] for r in report.get("links", []) if (r.get("gateway_rtt") or {}).get("p50_ms")]
    if gws:
        out["gateway_ms"] = min(gws)
    out["plan"] = report.get("plan", {}).get("mode")
    return out


# -- BNP server (the mothership side) ---------------------------------------------------

class ProbeServer:
    """Answers BNP probes with hard limits, so a public server can't be turned into a firehose."""

    def __init__(self, key: str | bytes | None = None, max_conns: int = 64, max_per_ip: int = 4,
                 bytes_per_ip_per_min: int = 512 << 20, idle_s: float = 10.0):
        self.key = key.encode() if isinstance(key, str) else key
        self.max_conns, self.max_per_ip = max_conns, max_per_ip
        self.bytes_per_ip_per_min, self.idle_s = bytes_per_ip_per_min, idle_s
        self.conns = 0
        self.per_ip: dict[str, int] = defaultdict(int)
        self.spent: dict[str, deque] = defaultdict(deque)       # ip -> (time, bytes)
        self.nonces: dict[bytes, float] = {}
        self.server: asyncio.base_events.Server | None = None

    async def start(self, host: str, port: int) -> int:
        self.server = await asyncio.start_server(self._handle, host, port)
        return self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    def _budget_left(self, ip: str, now: float) -> int:
        q = self.spent[ip]
        while q and now - q[0][0] > 60:
            q.popleft()
        return self.bytes_per_ip_per_min - sum(b for _, b in q)

    def check(self, hdr: bytes, ip: str, now: float | None = None) -> tuple[bytes, bytes, int]:
        """Validate a header; returns (status, op, arg)."""
        now = time.time() if now is None else now
        try:
            magic, op, arg, ts_ms, nonce, mac = HEADER.unpack(hdr)
        except struct.error:
            return BAD_REQUEST, b"", 0
        if magic != MAGIC or op not in (b"P", b"D", b"U"):
            return BAD_REQUEST, op, arg
        if self.key:
            if not hmac.compare_digest(mac, _mac(self.key, hdr[:29])):
                return DENIED, op, arg
            if abs(now - ts_ms / 1e3) > CLOCK_SKEW_S or nonce in self.nonces:
                return DENIED, op, arg
            for n, t in list(self.nonces.items()):
                if now - t > 2 * CLOCK_SKEW_S:
                    del self.nonces[n]
            self.nonces[nonce] = now
        if (op == b"P" and arg > MAX_PINGS) or (op != b"P" and arg > MAX_BYTES):
            return BAD_REQUEST, op, arg
        if op != b"P" and self._budget_left(ip, now) < arg:
            return BUSY, op, arg
        return OK, op, arg

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        ip = (writer.get_extra_info("peername") or ("?",))[0]
        if self.conns >= self.max_conns or self.per_ip[ip] >= self.max_per_ip:
            writer.write(BUSY)
            await writer.drain()
            writer.close()
            return
        self.conns += 1
        self.per_ip[ip] += 1
        try:
            hdr = await asyncio.wait_for(reader.readexactly(HEADER.size), self.idle_s)
            status, op, arg = self.check(hdr, ip)
            writer.write(status)
            await writer.drain()
            if status != OK:
                return
            if op != b"P":
                self.spent[ip].append((time.time(), arg))
            sock = writer.get_extra_info("socket")
            if sock is not None:
                multipath.mark(sock, "token" if op == b"P" else "bulk")
            await asyncio.wait_for(self._serve(op, arg, reader, writer), self.idle_s + arg / (1 << 20))
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
            pass
        finally:
            self.conns -= 1
            self.per_ip[ip] -= 1
            if not self.per_ip[ip]:
                del self.per_ip[ip]
            writer.close()

    async def _serve(self, op: bytes, arg: int, reader, writer) -> None:
        if op == b"P":
            for _ in range(arg):
                writer.write(await reader.readexactly(8))
                await writer.drain()
        elif op == b"D":
            left = arg
            while left:
                n = min(left, len(_FILL))
                writer.write(_FILL[:n])
                await writer.drain()
                left -= n
        else:
            got, t0 = 0, None
            while got < arg:
                chunk = await reader.read(min(1 << 20, arg - got))
                if not chunk:
                    break
                t0 = t0 or time.perf_counter_ns()
                got += len(chunk)
            ns = time.perf_counter_ns() - (t0 or time.perf_counter_ns())
            writer.write(struct.pack("!QQ", got, max(ns, 1)))
            await writer.drain()


async def serve_forever(host: str, port: int, key: str | None) -> None:
    srv = ProbeServer(key)
    bound = await srv.start(host, port)
    log.info("probe server on %s:%d (%s)", host, bound, "keyed" if key else "open, rate-limited")
    await asyncio.Event().wait()
