# SPDX-License-Identifier: AGPL-3.0-only
"""Pure step timer: time each decode step by phase and flag steps over 1 s."""
import logging
from contextlib import contextmanager
from typing import Any, Dict, Optional


class StepTimer:
    """Time each decode step by phase and flag steps over slow_s."""

    def __init__(self, clock: Any = None, slow_s: float = 1.0, rest: str = "other"):
        """Initialize without reading the clock."""
        if clock is None:
            import time
            clock = time.monotonic
        self._clock = clock
        self._slow_s = slow_s
        self._rest = rest
        self._start_ts: Optional[float] = None
        self._phases: Dict[str, float] = {}
        self._steps: int = 0
        self._slow_steps: int = 0
        self._slow_by_phase: Dict[str, int] = {}
        self._phase_s: Dict[str, float] = {}
        self._logger = logging.getLogger("brahma.steptiming")

    def start_step(self) -> None:
        """Start a new step, reading the clock once."""
        self._start_ts = self._clock()
        self._phases = {}

    @contextmanager
    def phase(self, name: str):
        """Context manager for a phase: read clock on entry and exit, add elapsed to phases[name]."""
        entry_ts = self._clock()
        try:
            yield
        finally:
            exit_ts = self._clock()
            elapsed = exit_ts - entry_ts
            self._phases[name] = self._phases.get(name, 0.0) + elapsed

    def end_step(self) -> Dict[str, Any]:
        """End the current step, reading the clock once, and return timing info."""
        end_ts = self._clock()
        total_s = end_ts - self._start_ts
        phases = dict(self._phases)
        phase_sum = sum(phases.values())
        remainder = total_s - phase_sum
        if remainder > 1e-9:
            phases[self._rest] = phases.get(self._rest, 0.0) + remainder
        dominant: Optional[str] = None
        if phases:
            dominant = max(phases.keys(), key=lambda k: phases[k])
        self._steps += 1
        if total_s > self._slow_s:
            self._slow_steps += 1
            if dominant is not None:
                self._slow_by_phase[dominant] = self._slow_by_phase.get(dominant, 0) + 1
            self._logger.warning(
                "Slow step detected: total_s=%.3f, dominant phase='%s'", total_s, dominant
            )
        for name, secs in phases.items():
            self._phase_s[name] = self._phase_s.get(name, 0.0) + secs
        return {"total_s": total_s, "phases": phases, "dominant": dominant}

    def summary(self) -> Dict[str, Any]:
        """Return summary without reading the clock."""
        return {
            "steps": self._steps,
            "slow_steps": self._slow_steps,
            "slow_by_phase": dict(self._slow_by_phase),
            "phase_s": dict(self._phase_s),
        }
