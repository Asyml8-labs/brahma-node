# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for brahma/steptiming.py."""
import logging
from typing import List

import pytest

import brahma.steptiming as st


class FakeClock:
    """Fake clock that returns scripted readings and raises on over-reading."""

    def __init__(self, readings: List[float]):
        self.readings = list(readings)
        self.index = 0

    def __call__(self) -> float:
        if self.index >= len(self.readings):
            raise RuntimeError(f"Clock over-read: requested {self.index + 1}, have {len(self.readings)}")
        val = self.readings[self.index]
        self.index += 1
        return val


def test_two_phases_add_up_and_larger_is_dominant(caplog):
        clock = FakeClock([0.0, 0.0, 0.3, 0.3, 0.7, 0.7])
        timer = st.StepTimer(clock=clock)
        timer.start_step()
        with timer.phase("compute"):
            pass
        with timer.phase("queue"):
            pass
        result = timer.end_step()
        assert result["total_s"] == pytest.approx(0.7)
        assert result["phases"]["compute"] == pytest.approx(0.3)
        assert result["phases"]["queue"] == pytest.approx(0.4)
        assert result["dominant"] == "queue"
        assert timer.summary()["steps"] == 1

def test_slow_peer_wait_step_is_counted_and_logged(caplog):
        clock = FakeClock([0.0, 0.0, 1.5, 1.6])
        timer = st.StepTimer(clock=clock, slow_s=1.0)
        timer.start_step()
        with timer.phase("peer wait:node-b"):
            pass
        result = timer.end_step()
        assert result["total_s"] == pytest.approx(1.6)
        assert result["phases"]["peer wait:node-b"] == pytest.approx(1.5)
        assert result["dominant"] == "peer wait:node-b"
        assert timer.summary()["slow_steps"] == 1
        assert timer.summary()["slow_by_phase"]["peer wait:node-b"] == 1
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelno == logging.WARNING
        assert "1.6" in record.getMessage()
        assert "peer wait:node-b" in record.getMessage()

def test_short_step_is_not_slow_and_logs_nothing(caplog):
        clock = FakeClock([0.0, 0.0, 0.2, 0.2])
        timer = st.StepTimer(clock=clock, slow_s=1.0)
        timer.start_step()
        with timer.phase("compute"):
            pass
        result = timer.end_step()
        assert result["total_s"] == pytest.approx(0.2)
        assert timer.summary()["slow_steps"] == 0
        assert len(caplog.records) == 0

def test_summary_sums_three_steps():
        clock = FakeClock([0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.2, 0.2, 0.0, 0.0, 0.3, 0.3])
        timer = st.StepTimer(clock=clock)
        # Step 1: compute 0.1
        timer.start_step()
        with timer.phase("compute"):
            pass
        timer.end_step()
        # Step 2: queue 0.2
        timer.start_step()
        with timer.phase("queue"):
            pass
        timer.end_step()
        # Step 3: compute 0.3
        timer.start_step()
        with timer.phase("compute"):
            pass
        timer.end_step()
        summary = timer.summary()
        assert summary["steps"] == 3
        assert summary["slow_steps"] == 0
        assert summary["phase_s"]["compute"] == pytest.approx(0.4)
        assert summary["phase_s"]["queue"] == pytest.approx(0.2)

def test_phase_opened_twice_adds_both():
        clock = FakeClock([0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3])
        timer = st.StepTimer(clock=clock)
        timer.start_step()
        with timer.phase("compute"):
            pass
        with timer.phase("compute"):
            pass
        result = timer.end_step()
        assert result["phases"]["compute"] == pytest.approx(0.2)

def test_remainder_goes_to_rest_phase():
        clock = FakeClock([0.0, 0.0, 0.3, 0.7])
        timer = st.StepTimer(clock=clock)
        timer.start_step()
        with timer.phase("compute"):
            pass
        result = timer.end_step()
        assert result["total_s"] == pytest.approx(0.7)
        assert result["phases"]["compute"] == pytest.approx(0.3)
        assert result["phases"]["other"] == pytest.approx(0.4)
        assert result["dominant"] == "other"
