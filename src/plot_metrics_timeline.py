"""System mean waiting time and stopped vehicles over one control episode.

Three rows (MaxPressure, Jev, GPT Decisions) and two columns (waiting time,
stopped vehicles), for cologne1 and seed 47.  Thin line: per-epoch value at the
decision point; thick line: centred 60 s rolling mean.

Usage:
    python3 src/plot_metrics_timeline.py [--seed 47]
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("results/probability_fallback/control")
OUT = ROOT / "analysis"
SERIES = [
    ("MaxPressure", ROOT / "analysis" / "phase_mp_decisions.parquet", "#333333"),
    ("Jev", ROOT / "c2" / "cologne1_typed_c1_decisions.parquet", "#1f4e79"),
    ("GPT Decisions", ROOT / "c2_decisions" / "cologne1_typed_c1_decisions.parquet", "#c0504d"),
]
WINDOW = 12  # 12 epochs x 5 s = 60 s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(9.4, 5.2), sharex=True)
    metrics = [
        ("system_mean_waiting_time", "mean waiting time (s)"),
        ("system_total_stopped", "stopped vehicles"),
    ]
    for row, (label, path, color) in enumerate(SERIES):
        d = pd.read_parquet(path)
        d = d[(d.seed == args.seed) & (d.tl_id == d.tl_id.iloc[0])].sort_values("step")
        t = d["step"].to_numpy() * 5.0
        for col, (field, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            y = d[field].to_numpy(dtype=float)
            smooth = pd.Series(y).rolling(WINDOW, center=True, min_periods=3).mean().to_numpy()
            ax.plot(t, y, color=color, lw=0.7, alpha=0.35)
            ax.plot(t, smooth, color=color, lw=1.7)
            ax.set_xlim(0, 1800)
            ax.grid(axis="x", color="#dddddd", lw=0.6)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if row == 0:
                ax.set_title(("(a) " if col == 0 else "(b) ") + ylabel, fontsize=8.5)
            if col == 0:
                ax.set_ylabel(f"{label}\n{ylabel}", fontsize=7.5)
            else:
                ax.set_ylabel(ylabel, fontsize=7.5)
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("simulation time (s)", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"metrics_timeline_cologne1_seed{args.seed}.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"metrics_timeline_cologne1_seed{args.seed}.png")


if __name__ == "__main__":
    main()
