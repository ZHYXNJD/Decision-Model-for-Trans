"""Shared SUMO-RL scenario definitions for the control benchmark."""

from __future__ import annotations

import os

import sumo_rl

NET = os.path.join(os.path.dirname(sumo_rl.__file__), "nets")

SCENARIOS = {
    "2way": {
        "net": f"{NET}/2way-single-intersection/single-intersection.net.xml",
        "route": f"{NET}/2way-single-intersection/single-intersection-vhvh.rou.xml",
        "multi": False,
        "begin": 0,
        "seconds": 3600,
    },
    "cologne1": {
        "net": f"{NET}/RESCO/cologne1/cologne1.net.xml",
        "route": f"{NET}/RESCO/cologne1/cologne1.rou.xml",
        "multi": False,
        "begin": 25200,
        "seconds": 3600,
    },
    "2x2": {
        "net": f"{NET}/2x2grid/2x2.net.xml",
        "route": f"{NET}/2x2grid/2x2.rou.xml",
        "multi": True,
        "begin": 0,
        "seconds": 3600,
    },
    "cologne3": {
        "net": f"{NET}/RESCO/cologne3/cologne3.net.xml",
        "route": f"{NET}/RESCO/cologne3/cologne3.rou.xml",
        "multi": True,
        "begin": 25200,
        "seconds": 3600,
    },
}
