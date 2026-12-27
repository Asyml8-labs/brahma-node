# Contributing to Brahma

Bug reports, measurements on real hardware and questions are welcome now. Open an issue.

Code from outside the project has to wait a little. Brahma is sold under commercial licenses as well
as the AGPL, so every contributor signs the [Contributor License Agreement](CLA.md), and its text is
still with our lawyers. Until it is final we merge code from the maintainers only. An issue that
describes the change you want is still useful.

Please follow the [code of conduct](CODE_OF_CONDUCT.md), and report security problems
[privately](SECURITY.md).

## Set up

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Rust and a C compiler.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,models,connectors,enterprise]"
uv pip install --python .venv/bin/python --require-hashes -r native/maturin.lock
uv pip install --python .venv/bin/python opencv-python-headless
```

Build the Rust parts, and again after a change in `native/`. The tests import the module from
`brahma/` and start the node's server, `brahma-expertd`.

```bash
(cd native && ../.venv/bin/maturin build --release -m py/Cargo.toml -i ../.venv/bin/python -o target/wheels)
unzip -o native/target/wheels/brahma_native-*.whl 'brahma/_native*' -d .
(cd native && cargo build --release -p brahma-dataplane --bin brahma-expertd)
```

Run the Python tests. Some skip themselves when a model or a tool they need isn't there.

```bash
.venv/bin/python -m pytest -q
```

Run the Rust tests:

```bash
cd native && cargo test --workspace
```

To run your checkout as the node on this machine:

```bash
./install.sh --editable
```

Restart it after a change with `brahma service restart`.

## What makes a good change

- One idea per change, with a test for new behaviour.
- Speed claims come with the command, the hardware, and the numbers before and after.
- A change to the forward pass keeps `tests/test_hfmoe.py` passing.
- A change users can see updates `docs/` and `CHANGELOG.md`.
- A new source file starts with an SPDX line. `python scripts/spdx_headers.py add` writes it.

The expert file layout and the messages between nodes are versioned (`brahma/expert_format.py`,
`brahma/version.py`). A change that older nodes can't read needs a new major version.

After editing a file in `proto/`, run `scripts/gen_proto.sh`. After changing the device protocol, run
`python -m brahma.devices.fixtures`, which rewrites the vectors the Android and Apple ports are
checked against.
