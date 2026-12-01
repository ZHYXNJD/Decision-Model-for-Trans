"""Convert SUMO-RL traffic-signal state into a JSON-friendly decision state.

The adapter is deliberately model-agnostic: the same state is used for JEV,
LLM baselines, and (optionally) a JSON view of the RL observation.  It exposes
the fields a human controller would look at: current phase, time in phase,
queues/densities/waiting times per approach, downstream lanes, and constraints.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _cardinal(dx: float, dy: float) -> str:
    """Map a SUMO (x, y) vector to N/E/S/W (SUMO y increases north)."""
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return "?"
    angle = math.degrees(math.atan2(dy, dx)) % 360.0
    # 0 = east, 90 = north, 180 = west, 270 = south
    if 45 <= angle < 135:
        return "N"
    if 135 <= angle < 225:
        return "W"
    if 225 <= angle < 315:
        return "S"
    return "E"


def _lane_direction(traffic_signal, lane_id: str, *, origin: bool) -> str:
    """Cardinal direction of a lane at the intersection.

    For an incoming lane, the vector start->end points into the intersection,
    so the origin is the opposite direction.  For an outgoing lane, the vector
    points away from the intersection, so it is the destination direction.
    """
    shape = traffic_signal.sumo.lane.getShape(lane_id)
    if len(shape) >= 2:
        (x0, y0), (x1, y1) = shape[0], shape[-1]
        direction = _cardinal(x1 - x0, y1 - y0)
        if origin:
            return {"N": "S", "E": "W", "S": "N", "W": "E"}.get(direction, direction)
        return direction

    # Fallback: use first character of the lane ID (2way/cologne often encode N/E/S/W).
    prefix = lane_id[0].upper()
    return prefix if prefix in "NESW" else "?"


class TrafficSignalAdapter:
    """Per-intersection state/action adapter with cached phase movement labels."""

    def __init__(
        self,
        traffic_signal,
        scenario: str,
        *,
        state_variant: str = "phase_centric",
        question_variant: str = "waiting",
        max_red_s: float = 120.0,
    ):
        self.ts = traffic_signal
        self.scenario = scenario
        self.state_variant = state_variant
        self.question_variant = question_variant
        self.max_red_s = float(max_red_s)
        self.phase_labels = self._build_phase_labels()
        self.phase_lanes = self._build_phase_lanes()

    def _build_phase_labels(self) -> dict[int, str]:
        groups = self.ts.sumo.trafficlight.getControlledLinks(self.ts.id)
        labels: dict[int, str] = {}
        for phase_index, phase in enumerate(self.ts.green_phases):
            movements: list[str] = []
            for i, char in enumerate(phase.state):
                if char not in ("G", "g"):
                    continue
                for link in groups[i]:
                    if not link:
                        continue
                    origin = _lane_direction(self.ts, link[0], origin=True)
                    dest = _lane_direction(self.ts, link[1], origin=False)
                    movement = f"{origin}->{dest}"
                    if movement not in movements:
                        movements.append(movement)
            labels[phase_index] = ", ".join(movements) if movements else "no movement"
        return labels

    def _build_phase_lanes(self) -> dict[int, set[str]]:
        groups = self.ts.sumo.trafficlight.getControlledLinks(self.ts.id)
        lanes: dict[int, set[str]] = {}
        for phase_index, phase in enumerate(self.ts.green_phases):
            served: set[str] = set()
            for i, char in enumerate(phase.state):
                if char not in ("G", "g"):
                    continue
                for link in groups[i]:
                    if link:
                        served.add(link[0])
            lanes[phase_index] = served
        return lanes

    def phase_stats(self, phase_age: dict[int, float] | None = None) -> dict[int, dict[str, Any]]:
        ts = self.ts
        waits = dict(zip(ts.lanes, ts.get_accumulated_waiting_time_per_lane()))
        stats: dict[int, dict[str, Any]] = {}
        for phase, label in self.phase_labels.items():
            lanes = self.phase_lanes.get(phase, set())
            queue = sum(int(ts.sumo.lane.getLastStepHaltingNumber(l)) for l in lanes)
            max_wait = max((float(waits.get(l, 0.0)) for l in lanes), default=0.0)
            age = float(phase_age.get(phase, 0.0)) if phase_age else None
            stats[phase] = {
                "movements": label,
                "queue": queue,
                "max_wait_s": round(max_wait, 1),
                "age_s": None if age is None else round(age, 1),
                "overdue": bool(age is not None and age >= self.max_red_s),
                "current": bool(phase == ts.green_phase),
            }
        return stats

    def action_criteria(
        self, *, force_switch: bool = False, phase_age: dict[int, float] | None = None
    ) -> dict[str, str]:
        stats = self.phase_stats(phase_age)
        criteria: dict[str, str] = {}
        for i, label in enumerate(self.phase_labels.values()):
            if force_switch and i == self.ts.green_phase:
                continue
            current = " (currently active)" if i == self.ts.green_phase else ""
            if self.state_variant == "raw":
                text = f"Phase {i}: serves {label}{current}."
            else:
                st = stats[i]
                age = "" if st["age_s"] is None else f", last served {st['age_s']:.0f}s ago"
                text = (
                    f"Phase {i}: serves {label}{current}; "
                    f"queued vehicles on served lanes: {st['queue']}; "
                    f"longest waiting time: {st['max_wait_s']:.0f}s{age}."
                )
            criteria[f"phase_{i}"] = text
        if not criteria:  # only one phase or malformed program: keep all
            return {
                f"phase_{i}": f"Phase {i}: serves {label}."
                for i, label in enumerate(self.phase_labels.values())
            }
        return criteria

    def state(
        self, *, last_action: str | None = None, phase_age: dict[int, float] | None = None
    ) -> dict[str, Any]:
        ts = self.ts
        waits = ts.get_accumulated_waiting_time_per_lane()
        densities = ts.get_lanes_density()

        lanes = []
        for i, lane in enumerate(ts.lanes):
            lanes.append(
                {
                    "id": lane,
                    "direction": _lane_direction(ts, lane, origin=True),
                    "queue_veh": int(ts.sumo.lane.getLastStepHaltingNumber(lane)),
                    "density": round(float(densities[i]), 4),
                    "waiting_time_s": round(float(waits[i]), 2),
                }
            )

        downstream = [
            {
                "id": lane,
                "queue_veh": int(ts.sumo.lane.getLastStepHaltingNumber(lane)),
                "density": round(float(d), 4),
            }
            for lane, d in zip(ts.out_lanes, ts.get_out_lanes_density())
        ]

        force_switch = ts.time_since_last_phase_change >= ts.max_green
        stats = self.phase_stats(phase_age)
        base = {
            "scenario": self.scenario,
            "intersection_id": ts.id,
            "sim_time_s": round(float(ts.sumo.simulation.getTime()), 1),
            "current_phase": int(ts.green_phase),
            "current_phase_movements": self.phase_labels.get(ts.green_phase, "unknown"),
            "time_in_phase_s": int(ts.time_since_last_phase_change),
            "min_green_elapsed": bool(
                ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time
            ),
            "max_green_exceeded": bool(force_switch),
            "lanes": lanes,
            "downstream_lanes": downstream,
            "constraints": {
                "min_green_s": int(ts.min_green),
                "max_green_s": int(ts.max_green),
                "yellow_s": int(ts.yellow_time),
                "decision_interval_s": int(ts.delta_time),
            },
            "last_action": last_action,
        }
        if self.state_variant == "raw":
            return base
        phases = []
        for p, st in stats.items():
            item = {
                "phase": p,
                "movements": st["movements"],
                "current": st["current"],
                "queued_vehicles": st["queue"],
                "longest_wait_s": st["max_wait_s"],
                "last_served_s_ago": st["age_s"],
            }
            if self.state_variant != "phase_centric_neutral":
                item["overdue_max_red"] = st["overdue"]
            phases.append(item)
        base["phases"] = phases
        if self.state_variant == "semantic":
            current = stats[ts.green_phase]
            parts = [
                f"Current phase {ts.green_phase} serves {current['movements']} "
                f"(in phase for {ts.time_since_last_phase_change}s)."
            ]
            for p, st in stats.items():
                if p == ts.green_phase:
                    continue
                if st["queue"] > 0 or st["overdue"]:
                    parts.append(
                        f"Phase {p} serves {st['movements']}; "
                        f"{st['queue']} queued vehicles, longest wait "
                        f"{st['max_wait_s']:.0f}s, last served "
                        f"{st['age_s']:.0f}s ago."
                    )
            base["summary"] = " ".join(parts)
        return base

    def question(self) -> str:
        if self.question_variant == "waiting":
            return (
                "Which green phase should be activated next at this intersection? "
                "Choose the phase that minimizes total vehicle waiting time over the "
                "episode while respecting the minimum and maximum green constraints."
            )
        if self.question_variant == "fair":
            return (
                "Which green phase should be activated next at this intersection? "
                "Choose the phase that best balances total vehicle delay with fair "
                "service across movements, avoiding leaving a movement unserved "
                "for too long while respecting the minimum and maximum green constraints."
            )
        if self.question_variant == "max_wait":
            return (
                "Which green phase should be activated next at this intersection? "
                "Choose the phase that reduces the longest waiting movement while "
                "keeping total vehicle delay low and respecting the minimum and "
                "maximum green constraints."
            )
        return (
            "Which green phase should be activated next at this intersection? "
            "Choose the phase that minimizes total vehicle delay while respecting "
            "the minimum and maximum green constraints."
        )

    def payload(
        self, *, last_action: str | None = None, phase_age: dict[int, float] | None = None
    ) -> dict[str, Any]:
        force_switch = self.ts.time_since_last_phase_change >= self.ts.max_green
        return {
            "model": "jev-1.14.0",
            "state": self.state(last_action=last_action, phase_age=phase_age),
            "questions": {
                "next_phase": {
                    "type": "choice",
                    "instructions": self.question(),
                    "criteria": self.action_criteria(
                        force_switch=force_switch, phase_age=phase_age
                    ),
                }
            },
        }
