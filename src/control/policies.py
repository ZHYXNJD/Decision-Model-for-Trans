"""Fixed-time and MaxPressure policies for SUMO-RL.

MaxPressure follows the standard definition: for each candidate green phase,
sum the queue on its served incoming lanes and subtract the queue on the
downstream lanes; pick the phase with the largest pressure.

Reference: Varaiya (2013), "Max pressure control of a network of signalized
intersections"; RESCO's MaxAgent is a related implementation.
"""

from __future__ import annotations


def phase_pressure(traffic_signal, phase_index: int) -> float:
    """Queue pressure of one green phase (incoming queue - downstream queue)."""
    groups = traffic_signal.sumo.trafficlight.getControlledLinks(traffic_signal.id)
    phase = traffic_signal.green_phases[phase_index]
    from_lanes: set[str] = set()
    to_lanes: set[str] = set()

    for i, char in enumerate(phase.state):
        if char not in ("G", "g"):
            continue
        # A signal group can contain several connections; deduplicate lanes.
        for link in groups[i]:
            if not link:
                continue
            from_lanes.add(link[0])
            to_lanes.add(link[1])

    queue = traffic_signal.sumo.lane.getLastStepHaltingNumber
    return float(sum(queue(lane) for lane in from_lanes) - sum(queue(lane) for lane in to_lanes))


def max_pressure_action(traffic_signal) -> int:
    """Pick the green phase with maximum pressure."""
    pressures = [
        phase_pressure(traffic_signal, i)
        for i in range(len(traffic_signal.green_phases))
    ]
    return int(max(range(len(pressures)), key=pressures.__getitem__))


def phase_queue(traffic_signal, phase_index: int) -> int:
    """Number of queued vehicles on the incoming lanes served by a phase."""
    groups = traffic_signal.sumo.trafficlight.getControlledLinks(traffic_signal.id)
    phase = traffic_signal.green_phases[phase_index]
    from_lanes: set[str] = set()
    for i, char in enumerate(phase.state):
        if char not in ("G", "g"):
            continue
        for link in groups[i]:
            if link:
                from_lanes.add(link[0])
    queue = traffic_signal.sumo.lane.getLastStepHaltingNumber
    return int(sum(queue(lane) for lane in from_lanes))


def greedy_queue_action(traffic_signal) -> int:
    """Same-information greedy baseline: pick the phase with the largest queue."""
    queues = [phase_queue(traffic_signal, i) for i in range(len(traffic_signal.green_phases))]
    return int(max(range(len(queues)), key=queues.__getitem__))
