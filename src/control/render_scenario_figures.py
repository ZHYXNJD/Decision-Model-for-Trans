"""Render publication figures from the extracted SUMO scenario snapshots.

Reads the JSON written by src/control/extract_scenario_state.py and draws the
real SUMO network geometry (lane polygons, junction polygons), the vehicles at
the captured simulation step, and the signal state of every controlled
approach.  Run with a Python that has matplotlib + shapely:

    python3 src/control/render_scenario_figures.py --layout all

Outputs (default docs/figures/scenarios/):
    <scenario>.png / .pdf            one panel per scenario
    control_scenarios_sumo_1x4.png   single-row composite
    control_scenarios_sumo_2x2.png   two-column composite
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.patheffects as pe
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------
PALETTE = {
    "dark": {
        "road": "#4d5157",
        "lane_line": "#e6e6e6",
        "junction": "#4d5157",
        "vehicle": "#ffd233",
        "vehicle_edge": "#1c1c1c",
        "text": "#1c1c1c",
    },
    "light": {
        "road": "#c3c8cf",
        "lane_line": "#ffffff",
        "junction": "#c3c8cf",
        "vehicle": "#e4572e",
        "vehicle_edge": "#7f1d1d",
        "text": "#1c1c1c",
    },
}
SIGNAL = {
    "G": "#22c55e",
    "g": "#22c55e",
    "y": "#f59e0b",
    "Y": "#f59e0b",
    "r": "#ef4444",
    "R": "#ef4444",
}
SIGNAL_PRIORITY = {"G": 4, "g": 3, "y": 2, "Y": 2, "r": 1, "R": 1}

ORDER = ["2way", "cologne1", "2x2", "cologne3"]
SHORT_DESC = {
    "2way": "synthetic · 1 signal",
    "cologne1": "real · 1 signal",
    "2x2": "synthetic · 4 signals",
    "cologne3": "real · 3 signals",
}
LABELS = {
    "2way": "(a) 2way",
    "cologne1": "(b) cologne1",
    "2x2": "(c) 2x2",
    "cologne3": "(d) cologne3",
}


def lane_polygons(state: dict) -> tuple[list, list]:
    """Buffer each lane centre line into a polygon; internal links first."""
    internal, normal = [], []
    for lane in state["lanes"]:
        pts = lane["shape"]
        if len(pts) < 2:
            continue
        # dead-end U-turn links are drawn as awkward arrow heads; skip them
        if lane["internal"] and lane.get("from_node") == lane.get("to_node"):
            continue
        line = LineString(pts)
        poly = line.buffer(
            lane["width"] / 2.0,
            cap_style="flat",
            join_style="mitre",
            resolution=6,
        )
        if poly.is_empty:
            continue
        coords = np.asarray(poly.exterior.coords)
        (internal if lane["internal"] else normal).append(coords)
    return internal, normal


def scale_bar_length(width_m: float) -> float:
    """Largest 1/2/5 x 10^k bar that stays under ~22% of the view width."""
    raw = width_m / 4.5
    exp = math.floor(math.log10(raw))
    base = raw / 10**exp
    for nice in (5, 2, 1):
        if base >= nice:
            return max(nice * 10**exp, 1.0)
    return max(10 ** exp, 1.0)


def signal_marks(state: dict) -> tuple[list, list]:
    """Coloured bars across each controlled approach lane, SUMO-GUI style."""
    lane_info = {l["id"]: l for l in state["lanes"]}
    segs, colors = [], []
    for signal in state["tls"]:
        best: dict[str, tuple[float, float, str]] = {}
        for link in signal["links"]:
            lane = link["from_lane"]
            st = link["state"]
            if lane not in best or SIGNAL_PRIORITY.get(st, 0) > SIGNAL_PRIORITY.get(best[lane][2], 0):
                best[lane] = (link["x"], link["y"], st)
        for lane, (x, y, st) in best.items():
            info = lane_info.get(lane)
            if not info or len(info["shape"]) < 2:
                continue
            (x0, y0), (x1, y1) = info["shape"][-2], info["shape"][-1]
            dx, dy = x1 - x0, y1 - y0
            norm = math.hypot(dx, dy) or 1.0
            dx, dy = dx / norm, dy / norm
            nx, ny = -dy, dx
            half = info["width"] / 2.0 * 0.92
            mx, my = x - 0.9 * dx, y - 0.9 * dy
            segs.append([(mx - nx * half, my - ny * half), (mx + nx * half, my + ny * half)])
            colors.append(SIGNAL.get(st, "#ef4444"))
    return segs, colors


def _scale_bar(ax, x0, y0, x1, y1, bar, pal, road_union, fontsize: float = 5.4):
    """Place a scale bar in the corner with the least road coverage.

    The bar is drawn as a black line with a white casing (and the label with a
    white stroke) so it stays legible over both asphalt and background without
    hiding any part of the network behind an opaque box.
    """
    padx, pady = 0.05 * (x1 - x0), 0.055 * (y1 - y0)
    box_w, box_h = bar * 1.18, 0.12 * (y1 - y0)
    candidates = {
        "bl": (x0 + padx, y0 + pady),
        "br": (x1 - padx - box_w, y0 + pady),
        "tl": (x0 + padx, y1 - pady - box_h),
        "tr": (x1 - padx - box_w, y1 - pady - box_h),
    }
    best_key, best_score = "bl", None
    for key, (bx, by) in candidates.items():
        box = Polygon(
            [
                (bx, by),
                (bx + box_w, by),
                (bx + box_w, by + box_h),
                (bx, by + box_h),
            ]
        )
        score = box.intersection(road_union).area / max(box.area, 1e-9)
        if best_score is None or score < best_score:
            best_key, best_score = key, score
    bx, by = candidates[best_key]

    bar_y = by + 0.045 * (y1 - y0)
    xs = [bx + 0.04 * bar, bx + 1.04 * bar]
    for color, lw, z in (("white", 3.4, 9), (pal["text"], 1.2, 10)):
        ax.plot(xs, [bar_y, bar_y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
        for xx in xs:
            ax.plot(
                [xx, xx],
                [bar_y - 0.016 * (y1 - y0), bar_y + 0.016 * (y1 - y0)],
                color=color,
                lw=lw * 0.8,
                zorder=z,
            )
    ax.text(
        bx + 0.54 * bar,
        bar_y + 0.028 * (y1 - y0),
        f"{bar:g} m",
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=pal["text"],
        zorder=11,
        path_effects=[pe.withStroke(linewidth=fontsize * 0.4, foreground="white")],
    )


def draw_panel(
    ax,
    state: dict,
    style: str = "dark",
    title: str | None = None,
    title_fontsize: float = 7.4,
    scale_fontsize: float = 5.4,
) -> None:
    x0, y0, x1, y1 = state["bounds"]
    pal = PALETTE[style]
    internal, normal = lane_polygons(state)

    # paved junction polygons first, then the lane bodies
    junction_polys = []
    for j in state.get("junctions", []):
        if len(j["shape"]) < 3:
            continue
        poly = np.asarray(j["shape"])
        # drop tiny dead-end triangles that would read as arrow heads
        if Polygon(poly).area < 40.0:
            continue
        junction_polys.append(poly)
    if junction_polys:
        ax.add_collection(
            PolyCollection(
                junction_polys,
                facecolors=pal["junction"],
                edgecolors="none",
                zorder=1,
            )
        )
    ax.add_collection(
        PolyCollection(
            internal,
            facecolors=pal["road"],
            edgecolors="none",
            zorder=2,
        )
    )
    ax.add_collection(
        PolyCollection(
            normal,
            facecolors=pal["road"],
            edgecolors="none",
            zorder=3,
        )
    )

    # lane boundaries / stop lines drawn on top so adjacent lanes do not hide
    # each other's divider (polygon fill would otherwise cover the neighbour's
    # edge line).
    boundaries = [np.asarray(poly) for poly in normal]
    ax.add_collection(
        LineCollection(
            boundaries,
            colors=pal["lane_line"],
            linewidths=0.35,
            zorder=4,
            capstyle="butt",
        )
    )

    # signal state per controlled approach
    segs, colors = signal_marks(state)
    if segs:
        # white casing keeps the bar readable on the dark asphalt
        ax.add_collection(
            LineCollection(segs, colors="white", linewidths=3.8, zorder=8, capstyle="butt")
        )
        ax.add_collection(
            LineCollection(segs, colors=colors, linewidths=2.2, zorder=9, capstyle="butt")
        )

    # vehicles as true-scale rotated rectangles; SUMO positions are the front
    # bumper, so shift back by half a vehicle length.
    patches = []
    for veh in state["vehicles"]:
        ang = math.radians(veh["angle"])
        dx, dy = math.sin(ang), math.cos(ang)
        half = veh["length"] / 2.0
        cx, cy = veh["x"] - dx * half, veh["y"] - dy * half
        lw, ll = veh["width"] / 2.0, veh["length"] / 2.0
        patches.append(
            [
                (cx + dx * ll - dy * lw, cy + dy * ll + dx * lw),
                (cx + dx * ll + dy * lw, cy + dy * ll - dx * lw),
                (cx - dx * ll + dy * lw, cy - dy * ll - dx * lw),
                (cx - dx * ll - dy * lw, cy - dy * ll + dx * lw),
            ]
        )
    if patches:
        ax.add_collection(
            PolyCollection(
                patches,
                facecolors=pal["vehicle"],
                edgecolors=pal["vehicle_edge"],
                linewidths=0.25,
                zorder=7,
            )
        )

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)

    # scale bar in the freest corner
    bar = scale_bar_length(x1 - x0)
    road_union = unary_union(
        [Polygon(poly) for poly in internal + normal + junction_polys]
    )
    _scale_bar(ax, x0, y0, x1, y1, bar, pal, road_union, fontsize=scale_fontsize)
    if title:
        ax.set_title(title, fontsize=title_fontsize, color=pal["text"], pad=max(3.0, title_fontsize * 0.35))


def load_states(src: str) -> dict:
    states = {}
    for name in ORDER:
        with open(os.path.join(src, f"{name}.json")) as fh:
            states[name] = json.load(fh)
    return states


def render_individual(state: dict, out_dir: str, style: str, dpi: int) -> None:
    x0, y0, x1, y1 = state["bounds"]
    aspect = (x1 - x0) / (y1 - y0)
    width = 4.2 if aspect < 1.4 else 5.6
    height = width / aspect
    fig = plt.figure(figsize=(width, height + 0.30), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.012, 0.055, 0.976, 0.90])
    draw_panel(ax, state, style=style, title=LABELS[state["scenario"]])
    fig.text(
        0.5,
        0.012,
        f"{state['desc']}; SUMO snapshot at t = {state['relative_time']:.0f} s",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=PALETTE[style]["text"],
    )
    base = os.path.join(out_dir, state["scenario"])
    fig.savefig(base + ".png", dpi=dpi, facecolor="white")
    fig.savefig(base + ".pdf", facecolor="white")
    plt.close(fig)


def render_composite(states: dict, out_dir: str, style: str, dpi: int, layout: str) -> None:
    n = len(ORDER)
    gap = 0.06
    text_col = PALETTE[style]["text"]
    if layout == "1x4":
        heights = 2.25
        aspects = []
        for name in ORDER:
            x0, y0, x1, y1 = states[name]["bounds"]
            aspects.append((x1 - x0) / (y1 - y0))
        widths = [heights * a for a in aspects]
        fig_w = sum(widths) + gap * (n + 1)
        fig_h = heights + 0.80
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        fig.patch.set_facecolor("white")
        x = gap
        for i, name in enumerate(ORDER):
            ax = fig.add_axes([x / fig_w, 0.15, widths[i] / fig_w, heights / fig_h])
            draw_panel(
                ax,
                states[name],
                style=style,
                title=LABELS[name],
                title_fontsize=13.0,
                scale_fontsize=10.0,
            )
            ax.text(
                0.5,
                -0.022,
                SHORT_DESC[name],
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=11.2,
                color=text_col,
            )
            ax.text(
                0.5,
                -0.10,
                f"t = {states[name]['relative_time']:.0f} s",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9.8,
                color=text_col,
            )
            x += widths[i] + gap
    else:  # 2x2, two rows with panel widths proportional to their aspect
        fig_w, fig_h = 7.4, 6.0
        panel_h = 2.42
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        fig.patch.set_facecolor("white")
        for row in range(2):
            names = ORDER[2 * row : 2 * row + 2]
            aspects = []
            for name in names:
                x0, y0, x1, y1 = states[name]["bounds"]
                aspects.append((x1 - x0) / (y1 - y0))
            widths = [panel_h * a for a in aspects]
            gap_in = 0.10
            total_w = sum(widths) + gap_in
            x = (fig_w - total_w) / 2.0
            y = (0.545 if row == 0 else 0.060)
            for i, name in enumerate(names):
                ax = fig.add_axes(
                    [x / fig_w, y, widths[i] / fig_w, panel_h / fig_h]
                )
                draw_panel(ax, states[name], style=style, title=LABELS[name])
                ax.text(
                    0.5,
                    -0.035,
                    f"{states[name]['desc']} · t = {states[name]['relative_time']:.0f} s",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=6.5,
                    color=text_col,
                )
                x += widths[i] + gap_in
    fig.savefig(os.path.join(out_dir, f"control_scenarios_sumo_{layout}.png"), dpi=dpi, facecolor="white")
    fig.savefig(os.path.join(out_dir, f"control_scenarios_sumo_{layout}.pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        default="results/probability_fallback/control/scenario_state",
        help="directory with the JSON snapshots",
    )
    parser.add_argument(
        "--out",
        default="docs/figures/scenarios",
        help="output directory for the figures",
    )
    parser.add_argument("--style", choices=["dark", "light"], default="dark")
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--layout", choices=["individual", "1x4", "2x2", "all"], default="all")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    states = load_states(args.src)

    if args.layout in ("individual", "all"):
        for name in ORDER:
            render_individual(states[name], args.out, args.style, args.dpi)
    if args.layout in ("1x4", "all"):
        render_composite(states, args.out, args.style, args.dpi, "1x4")
    if args.layout in ("2x2", "all"):
        render_composite(states, args.out, args.style, args.dpi, "2x2")
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
