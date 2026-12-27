# SPDX-License-Identifier: AGPL-3.0-only
"""HostFingerprint: the host identity the mesh compares to notice when a host is not
the host it was. The network name is hashed (never stored), and no MAC address is captured.

Done when: fingerprint creation, network-name hashing (never stored in plain text), and change
detection across version, RAM, network and GPU changes all pass.
"""
import hashlib
import re

from brahma.profiler import HostFingerprint

_MAC = re.compile(r"^\s*(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\s*$")


def _fp(app="0.5.0", node="6.0", net="home-net", ram=16.0, gpu="NVIDIA A100", os_major="14"):
    return HostFingerprint.of(app_version=app, node_version=node, network_name=net,
                              ram_gb=ram, gpu=gpu, os_major=os_major)


def test_fingerprint_creation():
    fp = _fp(app="0.5.1", ram=32.0, gpu="Apple M4 Pro GPU", os_major="15")
    assert fp.app_version == "0.5.1"
    assert fp.node_version == "6.0"
    assert fp.ram_gb == 32.0
    assert fp.gpu == "Apple M4 Pro GPU"
    assert fp.os_major == "15"
    assert fp.network_hash == hashlib.sha256("home-net".encode()).hexdigest()
    # a frozen identity: equal inputs hash the same
    assert hash(fp) == hash(_fp(app="0.5.1", ram=32.0, gpu="Apple M4 Pro GPU", os_major="15"))


def test_network_name_hashed_not_plain():
    name = "secret-ssid-abc123"
    fp = HostFingerprint.of(app_version="1", node_version="6.0", network_name=name,
                            ram_gb=16.0, gpu="", os_major="1")
    # the name is hashed, never kept
    assert fp.network_hash == hashlib.sha256(name.encode()).hexdigest()
    assert name not in fp.network_hash
    for v in fp.as_dict().values():
        assert name not in str(v)          # not in any field
    assert name not in repr(fp)            # and not in the repr


def test_no_mac_address_captured():
    # even a MAC-address-shaped name is hashed, never stored whole, and no field is a MAC
    mac = "AA:BB:CC:DD:EE:FF"
    fp = HostFingerprint.of(app_version="1", node_version="6.0", network_name=mac,
                            ram_gb=8.0, gpu="", os_major="1")
    assert fp.network_hash == hashlib.sha256(mac.encode()).hexdigest()
    assert mac not in fp.network_hash
    for f in HostFingerprint.__dataclass_fields__:
        assert not _MAC.match(str(getattr(fp, f)))


def test_change_detection_version_ram_network_gpu():
    base = _fp()
    # version changes (app and node)
    assert base.changed(_fp(app="0.5.1"))
    assert "app_version" in base.changed_fields(_fp(app="0.5.1"))
    assert base.changed(_fp(node="7.0"))
    assert "node_version" in base.changed_fields(_fp(node="7.0"))
    # RAM change
    assert base.changed(_fp(ram=32.0))
    assert "ram_gb" in base.changed_fields(_fp(ram=32.0))
    # network change (a different name gives a different hash)
    assert base.changed(_fp(net="other-net"))
    assert "network_hash" in base.changed_fields(_fp(net="other-net"))
    # GPU change
    assert base.changed(_fp(gpu="Apple M4 Pro GPU"))
    assert "gpu" in base.changed_fields(_fp(gpu="Apple M4 Pro GPU"))
    # an identical host does not change
    assert not base.changed(_fp())
    assert base.changed_fields(_fp()) == []
