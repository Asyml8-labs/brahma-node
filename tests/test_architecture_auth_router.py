# SPDX-License-Identifier: AGPL-3.0-only
"""docs/architecture.md describes the Rust sign-in as mounted: the team listener in brahma-expertd
(teamfront.rs) and the 127.0.0.1 team page, with no Python sign-in server left."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_architecture_describes_the_mounted_rust_sign_in() -> None:
    doc = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    section = doc[doc.index("### Team listener and sign-in"):doc.index("#### Request checks")]
    for want in ("teamfront.rs", "`team`", "Auth::local_route", "auth::web::router", "brahma-user",
                 "256 connections", "32 per client address", "10 s", "30 s", "tokio-rustls", "HSTS",
                 "SSL_CERT_FILE", "brahma._native.AuthStore"):
        assert want in section, f"the team listener section must mention {want}"
    for gone in ("auth/remote.py", "auth/web.py", "Python remains the only sign-in server", "not mounted"):
        assert gone not in doc, f"docs/architecture.md still says {gone!r}"
    for path in ("native/dataplane/src/teamfront.rs", "native/dataplane/src/auth/web.rs",
                 "native/dataplane/src/auth/store.rs", "native/py/src/auth.rs", "tests/teamnode.py"):
        assert (ROOT / path).exists(), path
