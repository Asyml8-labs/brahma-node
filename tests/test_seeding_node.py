# SPDX-License-Identifier: AGPL-3.0-only
"""Seeding between two real node processes (docs/seeding.md): the Python node pushes its seeding
settings to the front, and the front serves, fetches and signs receipts (native/dataplane/src/seeding,
whose own tests cover the parts)."""
import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from tinymodel import write_model
from test_seed_release import CHUNK, _model

from brahma import identity
from brahma.auth import jose
from brahma.controlclient import find_binary
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.rpc import control, lan_channel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(find_binary() is None, reason="brahma-expertd is not built")


def _release(md, out):
    """Signed manifests of the model in `md`, built by the binary: (release key JWK, tokens, index)."""
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    r = subprocess.run([find_binary(), "seed-manifest", "build", md, out, "--name", "testmodel",
                        "--chunk-size", str(CHUNK), "--key-stdin"], input=pem, capture_output=True, check=False)
    assert r.returncode == 0, r.stderr
    idx = json.loads(r.stdout)
    tokens = [open(os.path.join(out, p["file"])).read() for p in idx["packages"].values()]
    return jose.key_to_jwk(key), tokens, idx


def _free_ports(n: int) -> list[int]:
    """n different ports: all held until the last is picked, so none is handed out twice."""
    with contextlib.ExitStack() as held:
        socks = [held.enter_context(socket.socket()) for _ in range(n)]
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]


async def test_node_processes_seed_a_package_over_the_federation_port(tmp_path):
    """Two public nodes, each its own private mesh, neither allowlisting the other. One holds a
    package (seed_add), the other fetches it from that node by key (seed_fetch), checks every
    chunk, and signs receipts naming the seeder. The seeder never joins the receiver's mesh."""
    md = _model(str(tmp_path / "m"))
    jwk, tokens, idx = _release(md, str(tmp_path / "manifests"))
    homes = [tmp_path / n for n in ("seeder", "rx")]
    keys = [identity.load_or_create(str(h)).key for h in homes]
    tiny = write_model(tmp_path / "tiny")                               # what the nodes serve
    ports = _free_ports(3 * len(homes))
    lan, fed, dash = ports[0::3], ports[1::3], ports[2::3]
    procs = []
    for i, h in enumerate(homes):
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(identity.ring_id(keys[i])),
               "--port", str(lan[i]), "--data-dir", str(tmp_path / f"data{i}"), "--dashboard-port", str(dash[i]),
               "--profile-disk-mb", "8", "--coordinator", "--identity-home", str(h), "--federation-port", str(fed[i]),
               "--public", "--public-interval", "30", "--seeding", "on", "--seed-release-key", json.dumps(jwk),
               "--model-dir", tiny]
        env = {**os.environ, "BRAHMA_MCAST_PORT": str(48500 + (os.getpid() + 300 * i) % 1000),
               "BRAHMA_CLUSTER_KEY": f"sk{i}", "BRAHMA_PUBLIC_ALLOW_PRIVATE": "1", "BRAHMA_SEEDS": ""}
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(tmp_path / f"n{i}.log", "w"),
                                      stderr=subprocess.STDOUT))
    chans = [lan_channel(f"127.0.0.1:{p}", f"sk{i}") for i, p in enumerate(lan)]
    stubs = [pb_grpc.ClusterMeshServiceStub(c) for c in chans]
    try:
        last = None
        for _ in range(120):
            try:
                if all([(await control(s, "seed_status", timeout=5))["on"] for s in stubs]):
                    break
            except Exception as e:
                last = e
            await asyncio.sleep(0.5)
        else:
            logs = [(tmp_path / f"n{i}.log").read_text(errors="replace")[-3000:] for i in range(len(homes))]
            pytest.fail(f"nodes did not start (exit codes {[p.poll() for p in procs]}): {last}\n" + "\n---\n".join(logs))
        for tok in tokens:
            await control(stubs[0], "seed_add", {"manifest": tok, "root": md}, timeout=30)
        st = await control(stubs[0], "seed_status", timeout=5)
        assert len(st["packages"]) == len(tokens)
        for tok in tokens:
            r = await control(stubs[1], "seed_fetch", {"manifest": tok, "peers": [f"{keys[0]}@127.0.0.1:{fed[0]}"]},
                              timeout=60)
            assert set(r["from_peers"]) == {keys[0]} and r["from_origin"] == 0
            for f in jose.split(tok)[1]["files"]:                       # byte-identical to the seeder's
                with open(os.path.join(md, f["path"]), "rb") as a, open(os.path.join(r["dest"], f["path"]), "rb") as b:
                    assert a.read() == b.read(), f["path"]
        rc = await control(stubs[1], "seed_receipts", {"totals": True}, timeout=10)
        assert set(rc["totals"]) == {keys[0]} and rc["check"]["ok"]
        assert rc["totals"][keys[0]]["bytes"] == sum(p["bytes"] for p in idx["packages"].values())
        chunks = sum(p["chunks"] for p in idx["packages"].values())
        for _ in range(60):                     # telemetry shows the front's status as of its last sync round
            served = ((await control(stubs[0], "telemetry", timeout=10))["seeding"] or {}).get("serve", {})
            if served.get("chunks_served", 0) >= chunks - 1:
                break
            await asyncio.sleep(0.5)
        else:
            pytest.fail(f"telemetry never showed the chunks served: {served}")
        for s, mine in zip(stubs, keys):                                 # pool != mesh: nobody joined anyone
            nodes = (await control(s, "state", timeout=5))["nodes"]
            assert {n["node_id"] for n in nodes} == {identity.ring_id(mine)}
        bad = tokens[0][:-4] + ("AAAA" if not tokens[0].endswith("AAAA") else "BBBB")
        with pytest.raises(RuntimeError, match="bad manifest"):
            await control(stubs[1], "seed_fetch", {"manifest": bad, "peers": []}, timeout=10)
    finally:
        for c in chans:
            await c.close()
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            p.wait(timeout=20)
