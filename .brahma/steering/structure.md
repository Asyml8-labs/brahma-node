---
inclusion: always
---

# Structure

- `brahma/`: the node, dashboard, CLI (`cli.py`), mesh and the kernels' Python side
- `tests/`: pytest suite; `tests/conftest.py` gives each test its own settings and home folders
- `docs/`: user and engineer docs, one page per area
- `native/`: Rust kernels and the data plane (Cargo workspace); the
  plugins, the connectors, the bot and Brahma Code are in `native/dataplane/src/` (`plugins/`,
  `connectors/`, `bot/`, `code/`)
- `devices/`: Android and Apple ports
- `supabase/`: the mothership's database and Edge Functions
- `site/`: asyml8.com
- `scripts/`, `ops/`, `deploy/`, `bench/`: tooling, scheduled tasks, deployment, benchmarks
