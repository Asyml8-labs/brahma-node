# SPDX-License-Identifier: AGPL-3.0-only
"""Test that torch thread state is restored between tests."""
from __future__ import annotations


def test_thread_state_is_restored(monkeypatch):
    """Reproduce the leak and verify restore_thread_state and host_cpu_bench fix it."""
    import torch
    import brahma.qkern
    import brahma.profiler

    # Import conftest helpers
    import tests.conftest as conftest

    # Save original thread state
    orig = conftest.thread_state()

    # Simulate a leak: change both torch and CUT_THREADS
    torch.set_num_threads(orig[0] + 1)
    brahma.qkern.CUT_THREADS = orig[1] + 1

    # Call restore_thread_state to fix the leak
    conftest.restore_thread_state(orig, "x::y")

    # Verify state was restored
    assert conftest.thread_state() == orig
    assert "x::y" in conftest.thread_state_leaks

    # Clean up the leak marker
    conftest.thread_state_leaks.remove("x::y")

    # Now test host_cpu_bench preserves thread state
    # Set a higher thread count to simulate a different state
    torch.set_num_threads(max(2, orig[0]))

    # Clear the environment variable so host_cpu_bench runs the benchmark
    monkeypatch.setenv("BRAHMA_HOST_CPU_BENCH", "")

    # Stub cpu_benchmark to return a fixed value
    monkeypatch.setattr(brahma.profiler, "cpu_benchmark", lambda runs=5: 0.1)

    # Capture thread count before
    before_threads = torch.get_num_threads()

    # Call host_cpu_bench which internally sets num_threads(1)
    brahma.profiler.host_cpu_bench()

    # After the call, thread count should be unchanged
    assert torch.get_num_threads() == before_threads

    # Restore original state
    torch.set_num_threads(orig[0])
    brahma.qkern.CUT_THREADS = orig[1]
