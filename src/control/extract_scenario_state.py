"""Extract a reproducible snapshot of each SUMO control scenario.

The control experiments run four SUMO-RL scenarios (2way, cologne1, 2x2,
cologne3).  This script runs the same networks/route files headlessly, steps
to a chosen simulation time, and dumps everything needed to draw the actual
network geometry and the vehicles/signal states present at that moment.

Run with the control virtualenv (SUMO + traci + sumolib):
    python src/control/extract_scenario_state.py \
        --out results/probability_fallback/control/scenario_state

The companion renderer is src/control/render_scenario_figures.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import sumo  # noqa: F401  (sets SUMO_HOME)
import sumo_rl
from sumo_rl import SumoEnvironment
from sumolib import net as netlib

try:  # running as a script puts src/control on sys.path
    from constraints import enforce_max_green
    from policies import max_pressure_action
except ImportError:  # pragma: no cover - module import from the repo root
    from src.control.constraints import enforce_max_green
    from src.control.policies import max_pressure_action

NET = os.path.join(os.path.dirname(sumo_rl.__file__), "nets")

#: capture time (seconds) and view window.  Times are chosen from the middle
#: of the 30-min episodes, when queues and moving platoons are both visible.
SCENARIOS = {
    "2way": {
        "net": f"{NET}/2way-single-intersection/single-intersection.net.xml",
        "route": f"{NET}/2way-single-intersection/single-intersection-vhvh.rou.xml",
        "begin": 0,
        "capture": 900,
        "multi": False,
        "desc": "synthetic single intersection",
        "crop": None,
        "margin": 0.0,
    },
    "cologne1": {
        "net": f"{NET}/RESCO/cologne1/cologne1.net.xml",
        "route": f"{NET}/RESCO/cologne1/cologne1.rou.xml",
        "begin": 25200,
        "capture": 26700,
        "multi": False,
        "desc": "real single intersection",
        "crop": "tls",
        "margin": 150.0,
    },
    "2x2": {
        "net": f"{NET}/2x2grid/2x2.net.xml",
        "route": f"{NET}/2x2grid/2x2.rou.xml",
        "begin": 0,
        "capture": 1200,
        "multi": True,
        "desc": "synthetic grid, 4 signals",
        "crop": None,
        "margin": 0.0,
    },
    "cologne3": {
        "net": f"{NET}/RESCO/cologne3/cologne3.net.xml",
        "route": f"{NET}/RESCO/cologne3/cologne3.rou.xml",
        "begin": 25200,
        "capture": 26400,
        "multi": True,
        "desc": "real corridor, 3 signals",
        "crop": "tls",
        "margin": 70.0,
    },
}


def _lane_payload(net: netlib.Net) -> list[dict]:
    lanes = []
    for edge in net.getEdges():
        for lane in edge.getLanes():
            lanes.append(
                {
                    "id": lane.getID(),
                    "edge": edge.getID(),
                    "internal": edge.getFunction() == "internal",
                    "from_node": edge.getFromNode().getID(),
                    "to_node": edge.getToNode().getID(),
                    "shape": [[float(x), float(y)] for x, y in lane.getShape()],
                    "width": float(lane.getWidth()),
                }
            )
    return lanes


def _junction_payload(net: netlib.Net) -> list[dict]:
    junctions = []
    for node in net.getNodes():
        shape = node.getShape()
        if shape and len(shape) >= 3:
            junctions.append(
                {
                    "id": node.getID(),
                    "type": node.getType(),
                    "shape": [[float(x), float(y)] for x, y in shape],
                }
            )
    return junctions


def _signal_payload(conn) -> list[dict]:
    tls: list[dict] = []
    for signal in conn.trafficlight.getIDList():
        state = conn.trafficlight.getRedYellowGreenState(signal)
        controlled = conn.trafficlight.getControlledLinks(signal)
        links = []
        pts = []
        for link_index, group in enumerate(controlled):
            color = state[link_index] if link_index < len(state) else "r"
            for triple in group:
                from_lane, to_lane = triple[0], triple[1]
                try:
                    shape = conn.lane.getShape(from_lane)
                except Exception:
                    continue
                x, y = shape[-1]
                pts.append((x, y))
                links.append(
                    {
                        "from_lane": from_lane,
                        "to_lane": to_lane,
                        "state": color,
                        "x": float(x),
                        "y": float(y),
                    }
                )
        cx = sum(p[0] for p in pts) / len(pts) if pts else 0.0
        cy = sum(p[1] for p in pts) / len(pts) if pts else 0.0
        tls.append({"id": signal, "x": cx, "y": cy, "links": links})
    return tls


def extract(name: str, spec: dict, seed: int, out_dir: str) -> dict:
    net = netlib.readNet(spec["net"], withInternal=True)
    (nx0, ny0), (nx1, ny1) = net.getBBoxXY()
    lanes = _lane_payload(net)
    junctions = _junction_payload(net)

    # Run the scenario exactly as the control experiments do: SUMO-RL with
    # MaxPressure applying one action every 5 s (min/max green wrapper included).
    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=3600,
        begin_time=spec["begin"],
        single_agent=not spec["multi"],
        sumo_seed=seed,
        use_gui=False,
        fixed_ts=False,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log --no-duration-log",
    )
    try:
        env.reset()
        while env.sumo.simulation.getTime() < spec["capture"]:
            if spec["multi"]:
                actions = {
                    ts: enforce_max_green(env.traffic_signals[ts], max_pressure_action(env.traffic_signals[ts]))
                    for ts in env.ts_ids
                }
            else:
                ts = env.traffic_signals[env.ts_ids[0]]
                actions = enforce_max_green(ts, max_pressure_action(ts))
            env.step(actions)

        conn = env.sumo
        vehicles = []
        for veh_id in conn.vehicle.getIDList():
            x, y = conn.vehicle.getPosition(veh_id)
            vehicles.append(
                {
                    "id": veh_id,
                    "x": float(x),
                    "y": float(y),
                    "angle": float(conn.vehicle.getAngle(veh_id)),
                    "speed": float(conn.vehicle.getSpeed(veh_id)),
                    "length": float(conn.vehicle.getLength(veh_id)),
                    "width": float(conn.vehicle.getWidth(veh_id)),
                    "type": conn.vehicle.getTypeID(veh_id),
                }
            )
        tls = _signal_payload(conn)
        sim_time = float(conn.simulation.getTime())
    finally:
        env.close()

    # View window.  For real maps the interesting area is around the signal
    # heads; synthetic scenarios use the whole net.
    if spec["crop"] == "tls" and tls:
        xs = [t["x"] for t in tls]
        ys = [t["y"] for t in tls]
        m = spec["margin"]
        bounds = [min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m]
        bounds[0] = max(bounds[0], nx0)
        bounds[1] = max(bounds[1], ny0)
        bounds[2] = min(bounds[2], nx1)
        bounds[3] = min(bounds[3], ny1)
    else:
        m = spec["margin"]
        bounds = [nx0 - m, ny0 - m, nx1 + m, ny1 + m]

    payload = {
        "scenario": name,
        "desc": spec["desc"],
        "net_file": spec["net"],
        "route_file": spec["route"],
        "begin": spec["begin"],
        "sim_time": sim_time,
        "relative_time": sim_time - spec["begin"],
        "seed": seed,
        "control": "MaxPressure (5 s decisions, min green 5 s, max green 50 s)",
        "bounds": [float(v) for v in bounds],
        "net_bounds": [float(nx0), float(ny0), float(nx1), float(ny1)],
        "lanes": lanes,
        "junctions": junctions,
        "tls": tls,
        "vehicles": vehicles,
        "n_signals": len(tls),
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(payload, fh)
    print(
        f"{name:9s} t={sim_time:.0f}s  vehicles={len(vehicles):3d}  "
        f"signals={len(tls)}  lanes={len(lanes):3d} -> {path}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="results/probability_fallback/control/scenario_state",
        help="directory for the JSON snapshots",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), nargs="*")
    parser.add_argument(
        "--capture",
        default=None,
        help="override capture time, e.g. 2way=2100 (repeatable, comma separated)",
    )
    args = parser.parse_args()

    names = args.scenario or list(SCENARIOS)
    if args.capture:
        for item in args.capture.split(","):
            key, val = item.split("=")
            SCENARIOS[key]["capture"] = int(val)

    for name in names:
        extract(name, SCENARIOS[name], args.seed, args.out)


if __name__ == "__main__":
    main()
