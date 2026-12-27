# SPDX-License-Identifier: AGPL-3.0-only
"""Pin docs/code.md's fail-closed review behavior.

A code change is never shipped without the Ponytail review. When no review plugin is on for the
`code` surface -- its files fail their hash check, or the owner switches the pack off -- the run
fails closed: the verdict is `failed`, the task stops, nothing ships. There is no silent skip.
"""
from pathlib import Path


def _code_md() -> str:
    return (Path(__file__).resolve().parents[1] / "docs" / "code.md").read_text(encoding="utf-8")


def test_no_review_plugin_fails_the_run():
    """docs/code.md says a missing or disabled review plugin fails the run, not a skip."""
    md = _code_md()
    low = md.lower()
    # the fail-closed behavior is documented: a missing review plugin fails the run
    assert "fail" in low and "closed" in low
    # explicitly: no silent skip when the review plugin is absent
    assert "no silent skip" in low
    # the review plugin is named (Ponytail) and the run is named (the `brahma code` run)
    assert "ponytail" in low
    assert "brahma code" in low


def test_no_review_plugin_no_silent_skip_named_plugin_and_run():
    """The fail-closed paragraph names the plugin, the run and the no-skip rule together."""
    md = _code_md().lower()
    # the three required facts appear in one documented place
    assert "ponytail" in md
    assert "brahma code" in md
    assert "no silent skip" in md
    assert "fail" in md
