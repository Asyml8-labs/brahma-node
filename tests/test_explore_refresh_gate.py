# SPDX-License-Identifier: AGPL-3.0-only
"""Test that the Explore page gates state refreshes while a reply streams."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from brahma import pages

# Ensure we can import brahma modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_explore_refresh_gate():
    """Verify the Explore page gates state refreshes while a reply streams."""
    pytest.importorskip("brahma")

    page = pages.render("/explore")

    # Extract the gate function line
    gate_line = None
    for line in page.splitlines():
        if line.strip().startswith("function gate(st,ev){"):
            gate_line = line.strip()
            break

    assert gate_line is not None, "gate function not found in the /explore page"

    # Verify required strings are present and old pattern is absent
    assert "if(gate(G,ev))changed();" in page, "gate call missing in onmessage"
    assert "const G={runs:new Set(),held:false}" in page, "G initialization missing"
    assert "if(ev.type==='changed')changed();" not in page, "old changed handler still present"

    # Node check
    if shutil.which("node") is None:
        pytest.skip("node not found")

    # Define test sequences matching the spec
    sequences = [
        # [changed] -> [true]
        [{"type": "changed"}],
        # [start run 1, changed, changed, done run 1] -> [false,false,false,true]
        [{"type": "start", "run": 1}, {"type": "changed"}, {"type": "changed"}, {"type": "done", "run": 1}],
        # [start 1, start 2, changed, done 1, done 2] -> [false,false,false,false,true]
        [{"type": "start", "run": 1}, {"type": "start", "run": 2}, {"type": "changed"}, {"type": "done", "run": 1}, {"type": "done", "run": 2}],
        # [start 1, done 1] -> [false,false]
        [{"type": "start", "run": 1}, {"type": "done", "run": 1}],
        # [start 1, changed, error 1] -> [false,false,true]
        [{"type": "start", "run": 1}, {"type": "changed"}, {"type": "error", "run": 1}],
    ]

    expected = [
        [True],
        [False, False, False, True],
        [False, False, False, False, True],
        [False, False],
        [False, False, True],
    ]

    # Build the node command
    cmd = [
        "node",
        "-e",
        f"const gate=({gate_line});"
        "const seq=" + json.dumps(sequences) + ";"
        "const out=[];"
        "for(const events of seq){"
        "  const st={runs:new Set(),held:false};"
        "  for(const ev of events){"
        "    if(gate(st,ev))out.push(true);else out.push(false);"
        "  }"
        "}"
        "console.log(JSON.stringify(out));",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    actual = json.loads(result.stdout.strip())

    assert actual == sum(expected, []), f"gate behavior mismatch: got {actual}, expected {sum(expected, [])}"
