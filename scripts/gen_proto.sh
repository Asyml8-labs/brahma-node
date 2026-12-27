#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Compile proto/cluster_mesh.proto and proto/attach.proto into brahma/generated/ (relative imports).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
mkdir -p brahma/generated
"$PY" -m grpc_tools.protoc --proto_path=proto --python_out=brahma/generated \
  --grpc_python_out=brahma/generated proto/cluster_mesh.proto
"$PY" -m grpc_tools.protoc --proto_path=proto --python_out=brahma/generated proto/attach.proto
# Generated modules use absolute imports; make them package-relative.
"$PY" - <<'PYEOF'
import pathlib, re
for name in ("cluster_mesh_pb2_grpc.py",):
    p = pathlib.Path("brahma/generated") / name
    s = p.read_text()
    s = re.sub(r"^import (cluster_mesh_pb2) as", r"from . import \1 as", s, flags=re.M)
    p.write_text(s)
PYEOF
touch brahma/generated/__init__.py
echo "generated: $(ls brahma/generated)"
