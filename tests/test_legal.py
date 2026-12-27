# SPDX-License-Identifier: AGPL-3.0-only
"""License facts and the AGPL section 13 source offer (brahma/legal.py, docs/licensing/).

The copyright holder is written in brahma/legal.py and NOTICE only, and the two agree; LICENSE is
the FSF's AGPL-3.0 text, byte for byte; every package manifest says AGPL-3.0-only; the node serves
GET /source and every page links its source at the running commit."""
import asyncio
import hashlib
import http.client
import json
import re
import socket
import subprocess
from pathlib import Path

import pytest

from brahma import legal
from brahma import pages
ROOT = Path(__file__).resolve().parent.parent
# sha256 of https://www.gnu.org/licenses/agpl-3.0.txt (fetched 2026-11-23)
AGPL_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for k in ("BRAHMA_SOURCE_COMMIT", "BRAHMA_SOURCE_URL"):
        monkeypatch.delenv(k, raising=False)
    legal._discover.cache_clear()
    yield
    legal._discover.cache_clear()


def test_license_is_the_fsf_agpl_text():
    assert hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() == AGPL_SHA256


def test_notice_names_the_same_holder_as_legal_py():
    notice = (ROOT / "NOTICE").read_text()
    assert legal.COPYRIGHT in notice
    assert legal.COPYRIGHT == f"Copyright (C) {legal.COPYRIGHT_YEAR} {legal.COPYRIGHT_HOLDER}"
    assert "AGPL-3.0-only" in notice


def test_the_holder_is_named_only_in_legal_py_and_notice():
    """Changing the holder means editing two files: no other first-party file names one."""
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    pat = re.compile(r"Copyright \((?:c|C)\)\s+\d{4}\s+" + re.escape(legal.COPYRIGHT_HOLDER))
    hits = []
    for n in names:
        if n in ("NOTICE", "brahma/legal.py") or n.startswith("site/"):
            continue
        p = ROOT / n
        if p.suffix in (".png", ".jpg", ".webp", ".mp4", ".mp3", ".wav", ".ogg", ".m4a", ".jar", ".raw"):
            continue
        try:
            if pat.search(p.read_text(errors="ignore")):
                hits.append(n)
        except OSError:
            pass
    assert not hits, hits


def test_manifests_say_agpl_3_only():
    assert 'license = "AGPL-3.0-only"' in (ROOT / "pyproject.toml").read_text()
    assert 'license = "AGPL-3.0-only"' in (ROOT / "native/py/pyproject.toml").read_text()
    assert 'license = "AGPL-3.0-only"' in (ROOT / "native/Cargo.toml").read_text()
    for f in ("pyproject.toml", "native/py/pyproject.toml", "native/Cargo.toml", "README.md",
              "COMMERCIAL-LICENSE.md", "CLA.md", "CONTRIBUTING.md"):
        text = (ROOT / f).read_text()
        assert "or-later" not in text and "or later" not in text and "AGPLv3+" not in text, f


def test_source_info_from_the_environment(monkeypatch):
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", SHA)
    info = legal.source_info()
    assert info["repository"] == "https://github.com/Asyml8-labs/brahma-node"
    assert info["commit"] == SHA and info["commit_from"] == "BRAHMA_SOURCE_COMMIT"
    assert info["url"] == f"https://github.com/Asyml8-labs/brahma-node/tree/{SHA}"
    assert info["license"] == "AGPL-3.0-only" and info["license_url"].startswith("https://www.gnu.org/")
    assert info["enterprise"]["license"] == "LicenseRef-Brahma-Commercial"


def test_a_modified_copy_can_point_at_its_own_source(monkeypatch):
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", SHA)
    monkeypatch.setenv("BRAHMA_SOURCE_URL", "https://git.example.org/acme/brahma-fork/")
    info = legal.source_info()
    assert info["repository"] == "https://git.example.org/acme/brahma-fork"
    assert info["url"] == f"https://git.example.org/acme/brahma-fork/tree/{SHA}"
    monkeypatch.setenv("BRAHMA_SOURCE_URL", 'javascript:alert(1)"')         # not a URL: ignored
    assert legal.source_info()["repository"] == legal.REPOSITORY


def test_a_malformed_commit_is_not_reported(monkeypatch):
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", "<script>")
    info = legal.source_info()
    assert info["commit"] is None and info["url"] == legal.REPOSITORY


def test_source_info_from_this_checkout():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    got = legal.from_checkout(ROOT)
    assert got and got["commit"] == head and isinstance(got["modified"], bool)


def test_install_record_is_read_when_there_is_no_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    monkeypatch.setattr(legal, "from_checkout", lambda root: None)       # an installed wheel: no .git
    assert legal.source_info()["commit"] is None and legal.source_info()["commit_from"] == "unknown"
    (tmp_path / "source.json").write_text(json.dumps({"commit": SHA, "modified": False}))
    legal._discover.cache_clear()
    info = legal.source_info()
    assert info["commit"] == SHA and info["commit_from"] == "source.json" and info["modified"] is False


def test_record_writes_the_checkout_commit(tmp_path):
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(ROOT), str(out))
    assert json.loads(out.read_text()) == got and got["commit"]


def test_install_sh_records_the_source():
    sh = (ROOT / "install.sh").read_text()
    assert '-m brahma.legal record "$SRC" "$BRAHMA_HOME/source.json"' in sh


def test_git_archival_file_has_format_placeholder():
    """Verify .git-archival.txt exists at repo root and contains the commit placeholder."""
    archival_file = ROOT / ".git-archival.txt"
    assert archival_file.exists(), ".git-archival.txt must exist at repository root"
    content = archival_file.read_text()
    assert "commit: $Format:%H$" in content, ".git-archival.txt must contain the commit placeholder"


def test_record_reads_git_archival_txt_when_no_git(tmp_path):
    """When SRC has no .git but has .git-archival.txt with a 40-hex commit, record() writes that commit."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    archival = src_dir / ".git-archival.txt"
    commit = "a" * 40
    archival.write_text(f"commit: {commit}\n")
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert json.loads(out.read_text()) == got and got["commit"] == commit and got["modified"] is None


def test_record_ignores_unexpanded_git_archival_marker(tmp_path):
    """When .git-archival.txt contains the literal $Format:%H$, record() writes commit None."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    archival = src_dir / ".git-archival.txt"
    archival.write_text("commit: $Format:%H$\n")
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert got["commit"] is None and got["modified"] is None


def test_record_ignores_missing_git_archival_txt(tmp_path):
    """When SRC has no .git and no .git-archival.txt, record() writes commit None."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert got["commit"] is None and got["modified"] is None


def test_record_reads_expanded_git_archival_txt_when_no_git(tmp_path, capsys):
    """When SRC has no .git but has .git-archival.txt with a 40-hex commit, record() writes that commit and main() prints it."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    archival = src_dir / ".git-archival.txt"
    commit = "a" * 40
    archival.write_text(f"commit: {commit}\n")
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert json.loads(out.read_text()) == got and got["commit"] == commit and got["modified"] is None
    # main() prints the commit
    legal.main(["record", str(src_dir), str(out)])
    captured = capsys.readouterr()
    assert captured.out.strip() == f"source: commit {commit}"


def test_record_ignores_unexpanded_git_archival_marker_and_main_prints_reason(tmp_path, capsys):
    """When .git-archival.txt contains the literal $Format:%H$, record() writes commit None and main() prints the reason."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    archival = src_dir / ".git-archival.txt"
    archival.write_text("commit: $Format:%H$\n")
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert got["commit"] is None and got["modified"] is None
    # main() prints the reason
    legal.main(["record", str(src_dir), str(out)])
    captured = capsys.readouterr()
    assert "source: commit unknown" in captured.out
    assert "no .git in SRC: a copy or download without git history; the Source link will go to the repository's main page" in captured.out


def test_record_ignores_missing_git_archival_txt_and_main_prints_reason(tmp_path, capsys):
    """When SRC has no .git and no .git-archival.txt, record() writes commit None and main() prints the reason."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    out = tmp_path / "home" / "source.json"
    got = legal.record(str(src_dir), str(out))
    assert got["commit"] is None and got["modified"] is None
    # main() prints the reason
    legal.main(["record", str(src_dir), str(out)])
    captured = capsys.readouterr()
    assert "source: commit unknown" in captured.out
    assert "no .git in SRC: a copy or download without git history; the Source link will go to the repository's main page" in captured.out


def _source_link(path="/viz"):
    """The source offer's link as a page draws it (native/dataplane/src/pages.rs)."""
    import re
    return re.search(r'<a class="source-link"[^>]*>[^<]*</a>', pages.render(path)).group(0)


def test_source_link_html(monkeypatch):
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", SHA)
    legal._discover.cache_clear()
    link = _source_link()
    assert f'href="https://github.com/Asyml8-labs/brahma-node/tree/{SHA}"' in link and ">Source</a>" in link
    assert "AGPL-3.0-only" in link and SHA[:12] in link


def test_network_settings_and_chat_pages_link_the_source():
    url = legal.source_info()["url"]
    want = f'class="source-link" href="{url}"'
    assert want in pages.render("/network")
    assert want in pages.render("/settings")
    chat = pages.render("/chat")
    assert want in chat and "<!--SOURCE_LINK" not in chat
    member = pages.render("/chat", {"id": "m", "role": "member", "name": "M", "email": ""})
    assert url in member                       # a remote member sees it too


def test_members_may_read_source(tmp_path, monkeypatch):
    """A member signed in on the team listener (auth/web.rs MEMBER_GET) reaches /source."""
    from brahma.auth.store import FileStore
    from teamnode import TeamNode
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    n = TeamNode(tmp_path).start()
    try:
        s = FileStore()
        u = s.create_user("member", "Bo")
        b = n.browser()
        b.jar["brahma_session"] = s.create_session(u["id"], "passkey", "", "", days=1)
        st, _, raw = b.req("GET", "/source")
        assert st == 200 and json.loads(raw)["role"] == "member"
        assert b.req("GET", "/settings")[0] == 403
    finally:
        n.stop()


async def test_dashboard_serves_source(monkeypatch):
    from brahma.dashboard import Dashboard
    from conftest import local_key
    from test_media import FakeCoord
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", SHA)
    legal._discover.cache_clear()                     # importing the pages above already looked once
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    dash = Dashboard(FakeCoord(), port)
    await dash.start()

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **local_key(port)})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    try:
        st, ctype, body = await asyncio.to_thread(get, "/source")
        assert st == 200 and ctype.startswith("application/json")
        info = json.loads(body)
        assert info["repository"] == "https://github.com/Asyml8-labs/brahma-node"
        assert info["commit"] == SHA and info["license"] == "AGPL-3.0-only"
        st, _, _ = await asyncio.to_thread(get, "/source?x=1")
        assert st == 200
    finally:
        await dash.stop()


def test_the_chat_page_names_the_community_license():
    assert "Brahma is free software under the AGPL-3.0-only: <a class=\"source-link\"" in pages.render("/chat")


def test_an_enterprise_build_reports_its_license_and_build_commit(monkeypatch):
    """What GET /source says in the enterprise build (brahma/edition.py there, scripts/build_enterprise.py):
    the commercial license and the commit built from, no repository link, no environment override."""
    from brahma import edition
    monkeypatch.setattr(edition, "VARIANT", "enterprise")
    monkeypatch.setattr(edition, "BUILD_COMMIT", SHA)
    monkeypatch.setattr(edition, "BUILD_MODIFIED", False)
    monkeypatch.setenv("BRAHMA_SOURCE_URL", "https://example.com/fork")
    monkeypatch.setenv("BRAHMA_SOURCE_COMMIT", "f" * 40)
    info = legal.source_info()
    assert info["variant"] == "enterprise" and info["commit"] == SHA and info["modified"] is False
    assert "repository" not in info and "url" not in info and "example.com" not in json.dumps(info)
    link = _source_link()
    assert 'href="/source"' in link and SHA[:12] in link and "github" not in link
