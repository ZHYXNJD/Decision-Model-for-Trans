"""Completion-aware SUMO metrics from tripinfo output.

The benchmark's primary metric (``system_mean_waiting_time``) averages over the
vehicles currently inside the network, so vehicles that are never inserted or
never finish do not enter the denominator; a policy that admits fewer vehicles
can therefore look better.  This module adds the missing side of the ledger:
per-trip duration / time loss for finished trips, plus the count of unfinished
trips (written by ``--tripinfo-output.write-unfinished``).

Adding tripinfo does not change any existing metric: it is an extra XML output.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np


def tripinfo_options(path: str | Path) -> str:
    """``additional_sumo_cmd`` fragment that enables both tripinfo outputs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return f"--tripinfo-output {p} --tripinfo-output.write-unfinished"


def _is_finished(attrs: dict[str, str]) -> bool:
    """SUMO marks non-finished vehicles with arrival/duration = -1."""
    arrival = attrs.get("arrival")
    duration = attrs.get("duration")
    try:
        if arrival is not None and float(arrival) < 0:
            return False
        if duration is not None and float(duration) < 0:
            return False
    except ValueError:
        return False
    return True


def summarise(path: str | Path) -> dict[str, Any]:
    """Parse one tripinfo XML into completion-aware summary statistics."""
    p = Path(path)
    if not p.exists():
        return {"tripinfo_present": 0}
    try:
        root = ET.parse(p).getroot()
    except ET.ParseError:
        return {"tripinfo_present": 0, "tripinfo_parse_error": 1}

    finished: list[dict[str, float]] = []
    unfinished = 0
    for trip in root.findall("tripinfo"):
        attrs = dict(trip.attrib)
        if _is_finished(attrs):
            finished.append(
                {
                    "duration": float(attrs.get("duration", "nan")),
                    "time_loss": float(attrs.get("timeLoss", "nan")),
                    "waiting_time": float(attrs.get("waitingTime", "nan")),
                    "depart_delay": float(attrs.get("departDelay", "nan")),
                }
            )
        else:
            unfinished += 1

    def _mean(key: str) -> float:
        values = [f[key] for f in finished if np.isfinite(f[key])]
        return float(np.mean(values)) if values else float("nan")

    def _p95(key: str) -> float:
        values = [f[key] for f in finished if np.isfinite(f[key])]
        return float(np.percentile(values, 95)) if values else float("nan")

    return {
        "tripinfo_present": 1,
        "trips_finished": len(finished),
        "trips_unfinished": unfinished,
        "completion_rate": (
            len(finished) / (len(finished) + unfinished) if (len(finished) + unfinished) else float("nan")
        ),
        "mean_duration_finished_s": _mean("duration"),
        "mean_time_loss_finished_s": _mean("time_loss"),
        "p95_time_loss_finished_s": _p95("time_loss"),
        "mean_waiting_time_finished_s": _mean("waiting_time"),
        "mean_depart_delay_s": _mean("depart_delay"),
    }


def merge_summary(metrics: dict[str, Any], tripinfo_path: str | Path) -> dict[str, Any]:
    """Return ``metrics`` extended with the tripinfo summary (no key collisions)."""
    merged = dict(metrics)
    merged.update(summarise(tripinfo_path))
    return merged


def install_arrival_counter(env) -> dict[str, int]:
    """Count arrivals on *every* simulation step of a multi-step ``env.step``.

    SUMO-RL's ``env.step`` advances ``delta_time`` (default 5) one-second steps
    internally, but ``simulation.getArrivedNumber()`` only reports the arrivals
    of the *last* simulated second.  Reading it once per ``env.step`` therefore
    undercounts arrivals by a factor of ``delta_time`` (verified: 33 vs 158
    arrivals on the same 300 s episode, where 158 equals the tripinfo count).
    This wrapper accumulates every sub-step and returns a mutable state dict.

    Usage::

        counter = install_arrival_counter(env)
        ...
        arrived = counter["arrivals"]
    """
    state = {"arrivals": 0}
    original = env._sumo_step

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        state["arrivals"] += int(env.sumo.simulation.getArrivedNumber())
        return result

    env._sumo_step = wrapped
    return state
