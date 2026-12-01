"""Anti-starvation shield for traffic-signal policies.

The shield tracks the last time each green phase was served.  If any phase has
been waiting longer than ``max_red_s``, it overrides the proposed action with
the oldest overdue phase.  This is a safety/fairness wrapper, not a replacement
for the policy; it is useful to compare raw vs shielded JEV/LLM control.
"""

from __future__ import annotations


class StarvationShield:
    def __init__(self, max_red_s: float = 120.0, min_queue: int = 1):
        self.max_red_s = float(max_red_s)
        self.min_queue = int(min_queue)
        self.last_served: dict[str, dict[int, float]] = {}
        self.phase_lanes: dict[str, dict[int, set[str]]] = {}

    def _cache_phase_lanes(self, ts) -> None:
        if ts.id in self.phase_lanes:
            return
        groups = ts.sumo.trafficlight.getControlledLinks(ts.id)
        lanes: dict[int, set[str]] = {}
        for phase_index, phase in enumerate(ts.green_phases):
            served: set[str] = set()
            for i, char in enumerate(phase.state):
                if char not in ("G", "g"):
                    continue
                for link in groups[i]:
                    if link:
                        served.add(link[0])
            lanes[phase_index] = served
        self.phase_lanes[ts.id] = lanes

    def _demand(self, ts, phase: int) -> int:
        self._cache_phase_lanes(ts)
        return sum(
            ts.sumo.lane.getLastStepHaltingNumber(lane)
            for lane in self.phase_lanes.get(ts.id, {}).get(phase, set())
        )

    def update(self, ts) -> None:
        now = float(ts.sumo.simulation.getTime())
        if ts.id not in self.last_served:
            self.last_served[ts.id] = {
                i: now for i in range(len(ts.green_phases))
            }
        self.last_served[ts.id][int(ts.green_phase)] = now

    def forced_phase(self, ts) -> int | None:
        if self.max_red_s <= 0:
            return None
        now = float(ts.sumo.simulation.getTime())
        served = self.last_served.get(ts.id)
        if not served:
            return None
        current = int(ts.green_phase)
        overdue = [
            (phase, last)
            for phase, last in served.items()
            if phase != current
            and now - last >= self.max_red_s
            and self._demand(ts, phase) >= self.min_queue
        ]
        if not overdue:
            return None
        return int(min(overdue, key=lambda item: item[1])[0])

    def act(self, ts, proposed_action: int) -> tuple[int, bool]:
        """Return (action, was_forced). Call once per decision step."""
        self.update(ts)
        forced = self.forced_phase(ts)
        if forced is None:
            return int(proposed_action), False
        return forced, True
