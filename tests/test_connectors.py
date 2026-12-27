# SPDX-License-Identifier: AGPL-3.0-only
"""The connector catalog against its schema, and `brahma connectors` and `brahma bot` handing over
to brahma-expertd. The connectors and the bot are Rust, tested there (native/dataplane/src/connectors/,
bot/)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from brahma import cli, controlclient

SRC = Path(__file__).resolve().parents[1] / "native/dataplane/src"
CATALOG = SRC / "connectors"


def test_the_catalog_matches_its_schema():
    jsonschema = pytest.importorskip("jsonschema")
    data = json.loads((CATALOG / "catalog.json").read_text(encoding="utf-8"))
    jsonschema.validate(data, json.loads((CATALOG / "catalog.schema.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("typed, given", [
    (["connectors"], ["connectors", "list"]),
    (["connectors", "add", "filesystem"], ["connectors", "add", "filesystem"]),
    (["bot", "find", "it"], ["bot", "--browser", "user", "--max-steps", "25", "--", "find", "it"]),
    (["bot", "--browser", "bot", "--auto", "--allow-site", "a.example", "--max-steps", "3", "buy it"],
     ["bot", "--browser", "bot", "--max-steps", "3", "--allow-site", "a.example", "--auto", "--", "buy it"]),
    (["mcp", "serve"], ["mcp", "serve"]),
    (["code", "status"], ["code", "status", "--repo", "."]),
    (["code"], ["code", "open", "--repo", "."]),
    (["code", "--repo", "r"], ["code", "open", "--repo", "r"]),
    (["code", "--repo", "r", "status"], ["code", "status", "--repo", "r"]),
    (["code", "check"], ["code", "check", "--repo", "."]),
    (["code", "new", "fix", "--bugfix", "--repo", "r"], ["code", "new", "fix", "--bugfix", "--repo", "r"]),
    (["code", "run", "fix", "1.2", "--autopilot"], ["code", "run", "fix", "1.2", "--autopilot", "--repo", "."]),
    (["code", "run", "fix", "--all", "--supervised", "--allow-path", "a/*", "--allow-path", "b"],
     ["code", "run", "fix", "--all", "--supervised", "--allow-path", "a/*", "--allow-path", "b", "--repo", "."]),
])
def test_the_commands_are_brahma_expertds(monkeypatch, typed, given):
    ran = []
    monkeypatch.setattr(controlclient, "run_command", lambda args: ran.append(args) or 7)
    monkeypatch.setattr(sys, "argv", ["brahma", *typed])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert (ran, e.value.code) == ([given], 7)


def test_the_page_opens_only_web_pages_to_sign_in_and_a_declined_sign_in_can_be_retried():
    if shutil.which("node") is None:
        pytest.skip("node not found")
    page = (SRC / "pages/connectors.html").read_text(encoding="utf-8")
    code = page[page.index("const PAGES={}"):page.index("const NET={")]
    script = """
const opened=[],said=[];let url;const esc=s=>String(s),pill=()=>'';
const window={open:u=>opened.push(u)},ask=m=>said.push(m),j=async()=>({url}),loadInstalled=async()=>{};
const $=()=>({scrollIntoView(){}});
""" + code + """
(async()=>{const row=(sign_in,error)=>status({id:'x',sign_in,error});
 url='https://service.example/a';await signIn('x');const waiting=row('waiting'),declined=row('needed','you declined');
 url='https://service.example/b';await signIn('x');const retried=row('waiting');
 for(url of ['javascript:alert(1)','javascript://127.0.0.1/%0aalert(1)','data:text/html,x',undefined])await signIn('x');
 console.log(JSON.stringify({opened,said:said.length,waiting,declined,retried,bad:row('waiting')}))})()"""
    ran = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    got = json.loads(ran.stdout)
    assert got["opened"] == ["https://service.example/a", "https://service.example/b"]
    assert got["said"] == 4 and "href" not in got["bad"]
    assert 'href="https://service.example/a"' in got["waiting"]
    assert "you declined" in got["declined"] and "href" not in got["declined"]
    assert 'href="https://service.example/b"' in got["retried"]
