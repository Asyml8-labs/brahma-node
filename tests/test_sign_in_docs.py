# Tests for docs/sign-in.md
# SPDX-License-Identifier: AGPL-3.0-only

import re


def test_phase_5b_mounted_sign_in_is_documented():
    """Phase 5b: sign-in runs in Rust on the team listener; the doc says where, with its limits,
    and no longer tells anyone to install Python sign-in packages."""
    with open("docs/sign-in.md", "r") as f:
        content = f.read()
    section = re.search(r"### Rust auth Router \(phase 5b\).*?(?=### |\Z)", content, re.DOTALL)
    assert section, "Missing the phase 5b section"
    section = section.group(0)
    for marker in ("native/dataplane", "teamfront.rs", "brahma-expertd", "256 connections", "32 from one address",
                   "10 seconds", "30 seconds", "cannot name an", "tampered", "wrong key", "expired", "replayed",
                   "tests/test_auth.py"):
        assert marker in section, f"Missing {marker!r} in the phase 5b section"
    for stale in ("unmounted", "not mounted", "remain in Python", "[auth]'", "Install the sign-in packages"):
        assert stale not in content, f"docs/sign-in.md still says {stale!r}"
    assert "nothing more to install" in content
    assert re.search(r"`ldp_vc`.*RDFC-1\.0 canonical data.*challenge and domain", content), \
        "the wallet formats table must say what an ldp_vc proof is checked against"
    assert "Not accepted by this build" not in content     # ldp_vc is checked (auth/ee/vc/jsonld)
