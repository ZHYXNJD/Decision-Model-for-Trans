"""Shared hard constraints for all control policies."""

from __future__ import annotations


def enforce_max_green(ts, action: int) -> int:
    """Force a phase change when max-green is exceeded and the policy repeats it."""
    if ts.time_since_last_phase_change >= ts.max_green and int(action) == int(ts.green_phase):
        return (int(ts.green_phase) + 1) % len(ts.green_phases)
    return int(action)
