# SPDX-License-Identifier: AGPL-3.0-only
"""Chat reactions: done, laugh, thanks and ship are kept in the store and shown as buttons."""
import json
import shutil
import subprocess

import pytest
from brahma import pages

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    return tmp_path


def test_seven_reaction_buttons_with_correct_labels_and_attributes():
    """Extract the RX constant and rxHTML function from PAGE, run them in Node, and verify the output."""
    if shutil.which("node") is None:
        pytest.skip("node not available")
    
    # Extract the unique const RX= and function rxHTML( lines from PAGE
    lines = pages.render("/chat").split("\n")
    rx_line = None
    rxhtml_start = None
    rxhtml_lines = []
    
    for i, line in enumerate(lines):
        if line.strip().startswith("const RX="):
            rx_line = line
        elif line.strip().startswith("function rxHTML("):
            rxhtml_start = i
            rxhtml_lines.append(line)
            # Collect until we find the closing brace
            for j in range(i + 1, len(lines)):
                rxhtml_lines.append(lines[j])
                if "}" in lines[j] and rxhtml_lines[-1].strip().endswith("}"):
                    break
            break
    
    assert rx_line is not None, "Could not find const RX= line"
    assert rxhtml_start is not None, "Could not find function rxHTML( line"
    
    # Build a Node script that evaluates the extracted code
    script = f"""
{rx_line}
{chr(10).join(rxhtml_lines)}
const result = {{}};
for (const [key, emoji, label] of RX) {{
    result[key] = {{emoji, label}};
}}
result['html_all'] = rxHTML(null);
result['html_ship'] = rxHTML('ship');
result['html_thanks'] = rxHTML('thanks');
console.log(JSON.stringify(result));
"""
    
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    
    data = json.loads(proc.stdout)
    
    # Check that all seven reactions are present
    expected_keys = {"like", "love", "dislike", "done", "laugh", "thanks", "ship"}
    assert set(data.keys()) - {"html_all", "html_ship", "html_thanks"} == expected_keys
    
    # Check labels
    expected_labels = {
        "like": "Like",
        "love": "Love",
        "dislike": "Dislike",
        "done": "Done",
        "laugh": "Laugh",
        "thanks": "Thanks",
        "ship": "Ship",
    }
    for key, label in expected_labels.items():
        assert data[key]["label"] == label, f"Reaction {key} has wrong label"
    
    # Check that rxHTML('ship') contains seven <button elements
    ship_html = data["html_ship"]
    assert ship_html.count("<button") == 7, f"rxHTML('ship') has {ship_html.count('<button')} buttons, expected 7"
    
    # Check that the data-rx="ship" button has aria-pressed="true"
    assert 'data-rx="ship" aria-pressed="true"' in ship_html or 'aria-pressed="true" data-rx="ship"' in ship_html or \
           'data-rx="ship"' in ship_html and 'aria-pressed="true"' in ship_html.split('data-rx="ship"')[1][:100], \
           "ship button does not have aria-pressed=true"
    
    # Check that the output contains aria-label="Thanks"
    thanks_html = data["html_thanks"]
    assert 'aria-label="Thanks"' in thanks_html, "thanks button does not have aria-label=Thanks"
