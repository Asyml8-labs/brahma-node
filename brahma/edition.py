# SPDX-License-Identifier: AGPL-3.0-only
"""Which build of Brahma this is, and the license facts that differ between builds.

This file is the community build's. scripts/build_enterprise.py replaces it, in its staging copy
only, with scripts/enterprise/edition.py (docs/licensing/enterprise-build.md). The build decides
the variant: no environment variable or setting can switch it, so a community install cannot
claim to be the enterprise build, or the other way round.

brahma/legal.py reads the license facts from here; everything else asks `enterprise()`.
"""
from __future__ import annotations

VARIANT = "community"
BUILD_COMMIT: str | None = None          # the enterprise build writes the commit it was built from
BUILD_MODIFIED: bool | None = None       # and whether the checkout had uncommitted changes
# License authority public keys the enterprise build was given (--authority-key); none here.
AUTHORITY_KEYS: tuple[dict, ...] = ()

LICENSE_SPDX = "AGPL-3.0-only"
LICENSE_NAME = "GNU Affero General Public License v3.0 only"
LICENSE_URL = "https://www.gnu.org/licenses/agpl-3.0.html"
REPOSITORY = "https://github.com/Asyml8-labs/brahma-node"
EE_NOTE = "brahma/ee/ is not under the AGPL; see brahma/ee/LICENSE.md"
SOURCE_LINE = f"Brahma is free software under the {LICENSE_SPDX}:"   # before the Source link (chat page)

# What the enterprise build leaves out, by feature; the community build leaves out nothing.
EXCLUDED: dict[str, str] = {}


def enterprise() -> bool:
    return VARIANT == "enterprise"


def excluded(feature: str) -> str | None:
    """Why this build leaves `feature` out, or None if it has it."""
    return EXCLUDED.get(feature)
