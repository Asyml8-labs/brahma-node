# SPDX-License-Identifier: AGPL-3.0-only
"""Every first-party source file carries its SPDX header (scripts/spdx_headers.py), so the suite
catches a missing one even before .github/workflows-pending/spdx.yml is turned on."""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("spdx_headers", ROOT / "scripts" / "spdx_headers.py")
spdx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spdx)


def test_every_first_party_source_file_has_its_header():
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "spdx_headers.py"), "check"],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_identifier_by_path():
    assert spdx.identifier("brahma/node.py") == "AGPL-3.0-only"
    assert spdx.identifier("brahma/ee/saml.py") == "LicenseRef-Brahma-Commercial"
    assert spdx.identifier("native/dataplane/src/auth/ee/saml.rs") == "LicenseRef-Brahma-Commercial"
    assert spdx.identifier("native/dataplane/src/auth/saml.rs") == "AGPL-3.0-only"


def test_vendored_and_generated_code_is_skipped():
    got = spdx.covered(["brahma/generated/attach_pb2.py",
                        "devices/android/gradlew", "supabase/functions/help-bot/knowledge.ts",
                        "site/insights/globe.js", "desktop/ui/vendor/three.min.js", "brahma/node.py", "README.md",
                        "native/kernels/src/lib.rs"])
    assert got == ["brahma/node.py", "native/kernels/src/lib.rs"]


def test_header_goes_after_lines_that_must_stay_first():
    assert spdx.with_header("x.sh", "#!/bin/sh\necho hi\n") == \
        "#!/bin/sh\n# SPDX-License-Identifier: AGPL-3.0-only\necho hi\n"
    assert spdx.with_header("Package.swift", "// swift-tools-version:6.0\nimport X\n").splitlines()[:2] == \
        ["// swift-tools-version:6.0", "// SPDX-License-Identifier: AGPL-3.0-only"]
    assert spdx.with_header("a.py", '"""Doc."""\n') == '# SPDX-License-Identifier: AGPL-3.0-only\n"""Doc."""\n'
    assert spdx.with_header("a.sql", "select 1;\n").startswith("-- SPDX-License-Identifier: AGPL-3.0-only\n")
    assert spdx.with_header("brahma/ee/x.py", "").startswith("# SPDX-License-Identifier: LicenseRef-Brahma-Commercial")


def test_problem_reports_missing_and_wrong_identifiers():
    assert spdx.problem("a.py", "print(1)\n").startswith("no SPDX")
    assert "should be 'LicenseRef-Brahma-Commercial'" in spdx.problem(
        "brahma/ee/a.py", "# SPDX-License-Identifier: AGPL-3.0-only\n")
    assert spdx.problem("a.py", "# SPDX-License-Identifier: AGPL-3.0-only\n") is None
    assert spdx.problem("a.css", "/* SPDX-License-Identifier: AGPL-3.0-only */\n") is None


def test_the_python_module_docstring_survives_the_header():
    import brahma.legal
    import brahma.node
    assert brahma.node.__doc__ and brahma.legal.__doc__
