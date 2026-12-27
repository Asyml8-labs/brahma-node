---
inclusion: always
---

# Tech

Python 3.12 for the node, the dashboard and the CLI (`brahma/`); Rust kernels, data plane and
tools in `native/`; Swift and
Kotlin device ports in `devices/`; Supabase (SQL and Deno Edge Functions) for the mothership.
CONTRIBUTING.md has the rules for each area; follow its Windows rules for any code that touches files
or processes (`brahma/osplat.py`).

Every first-party source file starts with `SPDX-License-Identifier: AGPL-3.0-only`. User-visible
changes update `docs/` and add a line under `## [Unreleased]` in CHANGELOG.md. Plain, direct writing in
code, docs and UI text.

## Commands

- test: `.venv/bin/python -m pytest -q`

## Protected paths

On top of the built-in list. The coding agent's own rules, the trust and crypto code, and the
mothership's infrastructure:

- `native/dataplane/src/code/policy.rs`
- `native/dataplane/src/code/sandbox.rs`
- `native/dataplane/src/code/paths.rs`
- `brahma/meshtls.py`
- `brahma/identity.py`
- `brahma/privatefile.py`
- `brahma/privacy.py`
- `brahma/meshpolicy.py`
- `brahma/licensing.py`
- `brahma/activation_key.py`
- `native/dataplane/src/hashring.rs`
- `brahma/verify.py`
- `brahma/auth/`
- `brahma/ee/`
- `native/dataplane/src/seeding/`
- `native/dataplane/src/plugins/catalog.json`
- `native/dataplane/src/plugins/packs/`
- `native/dataplane/src/connectors/catalog.json`
- `native/dataplane/src/generate/pins.json`
- `supabase/`
- `deploy/`
- `ops/`
- `cla/`
- `scripts/release.py`
- `scripts/cla_check.py`
- `scripts/nightly_gate.py`
