# SPDX-License-Identifier: AGPL-3.0-only
import asyncio
import threading
from types import SimpleNamespace

import pytest

from brahma.model_graph import build_facts, vocabulary_facts, ingest


class StubStore:
    def __init__(self):
        self.triples = []

    async def write(self, rows):
        self.triples.extend(rows)


def test_ingest_runs_build_facts_in_worker_thread():
    """build_facts blocks the loop for 2s; with to_thread the loop stays responsive."""
    event = threading.Event()
    blocked = True

    def blocking_build_facts(*args, **kwargs):
        event.wait(timeout=2.0)
        return {
            "V": [],
            "asserted": [],
            "inferred": [],
            "facts": [("a", "p", "b")],
            "clashes": [],
            "reasoner": None,
            "abox": [],
        }

    def stub_vocab_facts(*args, **kwargs):
        return []

    async def run_test():
        nonlocal blocked
        sc = StubStore()
        st = {}

        # Monkeypatch
        orig_build = build_facts
        orig_vocab = vocabulary_facts
        import brahma.model_graph as mg
        mg.build_facts = blocking_build_facts
        mg.vocabulary_facts = stub_vocab_facts

        try:
            task = asyncio.create_task(
                ingest(
                    sc.write,
                    1,
                    SimpleNamespace(vocab=0),
                    {},
                    None,
                    "m",
                    status=st,
                )
            )

            # Give the loop time to start the blocking call
            for _ in range(5):
                await asyncio.sleep(0.01)

            # With to_thread, the task should not be done and phase should be 'facts'
            assert not task.done(), "Task should still be running while build_facts blocks"
            assert st.get("phase") == "facts", f"Expected phase='facts', got {st.get('phase')}"

            # Release the blocking call
            event.set()
            out = await task

            # Now the work is done
            assert out["facts"] == 1
            assert st["phase"] == "done"
            assert sc.triples == [("a", "p", "b")]
        finally:
            mg.build_facts = orig_build
            mg.vocabulary_facts = orig_vocab

    asyncio.run(run_test())
