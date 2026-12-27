# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma versions: the software release and the Brahma protocol (docs/releases.md).

  __version__   the release of this package (semantic versioning, MAJOR.MINOR.PATCH). It is the
                one place the version is written: pyproject.toml reads it (dynamic version) and
                scripts/release.py bumps it.
  PROTOCOL      the Brahma protocol, "MAJOR.MINOR". Nodes compare it in LAN beacons and federation
                peer records. Majors must match to share a mesh: a node refuses peers with another
                major or that send no protocol (logged, and listed in `brahma status`). Minors may
                differ: a minor bump may only add optional fields that other nodes ignore.
"""
from __future__ import annotations

import re

__version__ = "0.7.3094b"

PROTOCOL_MAJOR = 7                 # 7: expert file version 3 (MXFP4 blocks) and KERNEL_MXFP4;
                                   # 6: brahma-expertd owns a node's gRPC ports (no xd/xf record
                                   #    keys) and no BroadcastRouteInvalidation; 5: no ExpertStream
                                   #    service and no shared decode rows (ExpertWork.row,
                                   #    ExpertBatch.rows); 4: expert file version 2
PROTOCOL_MINOR = 0
PROTOCOL = f"{PROTOCOL_MAJOR}.{PROTOCOL_MINOR}"

_PROTO = re.compile(r"^(\d{1,4})\.(\d{1,4})$")
_SOFTWARE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+\-]{0,31}$")


def parse_protocol(v) -> tuple[int, int] | None:
    """(major, minor) from "M.m"; None if malformed."""
    m = _PROTO.match(v) if isinstance(v, str) else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def clean_software(v) -> str | None:
    """A peer's software version, if it looks like one: it is shown in status pages and terminals,
    so anything else (control characters, markup, long strings) is dropped."""
    return v if isinstance(v, str) and _SOFTWARE.match(v) else None


def check(remote) -> tuple[str, str]:
    """Compare a peer's protocol with ours: ("ok" | "major" | "invalid", message). Accept only "ok"."""
    if remote is None:
        return "invalid", f"the peer sends no Brahma protocol; this node speaks {PROTOCOL}"
    p = parse_protocol(remote)
    if p is None:
        return "invalid", f"malformed Brahma protocol {str(remote)[:16]!r}; this node speaks {PROTOCOL}"
    if p[0] != PROTOCOL_MAJOR:
        return "major", (f"Brahma protocol {p[0]}.{p[1]} is incompatible with this node's {PROTOCOL} "
                         f"(majors must match); upgrade the older node")
    return "ok", ""


def describe() -> dict:
    """The version fields a node announces in beacons, records and telemetry."""
    return {"software": __version__, "protocol": PROTOCOL}
