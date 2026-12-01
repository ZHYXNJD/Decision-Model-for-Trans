"""Figure: the value of selective fallback against the typed model's accuracy deficit.

Reads results/probability_fallback/predict_gap_relation.csv, produced by combining
the LPMC temporal-holdout analysis with the Swissmetro analysis at all three
option orders.  Each point is one (dataset, representation, framing, option order,
coverage) configuration; the horizontal axis is how far the typed model trails the
conventional model, the vertical axis is whether the hybrid beats the conventional
model alone.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("results/probability_fallback/predict_gap_relation.csv")
OUT = Path("docs/figures")


def main() -> None:
    df = pd.read_csv(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    colors = {0.25: "#3b6ea5", 0.5: "#c0504d", 0.75: "#4f8a5b"}

    for coverage, group in df.groupby("coverage"):
        x = group["gap"] * 100
        y = group["hyb_minus_mnl"] * 100
        lpmc = group["dataset"] == "LPMC"
        # fits on the pooled configurations
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), 0.8, 50)
        ax.plot(xs, slope * xs + intercept, color=colors[coverage], lw=1.2, alpha=0.9,
                label=f"coverage {coverage:.2f} (fit, slope {slope:.2f})")
        ax.scatter(x[lpmc], y[lpmc], color=colors[coverage], zorder=3, s=38, edgecolor="white")
        ax.scatter(x[~lpmc], y[~lpmc], color=colors[coverage], zorder=3, s=22, marker="^", alpha=0.65)
        # error bars only for the confirmatory (LPMC) points
        sub = group[lpmc]
        if not sub.empty:
            ax.errorbar(sub["gap"] * 100, sub["hyb_minus_mnl"] * 100,
                        yerr=[((sub["hyb_minus_mnl"] - sub["lo"]) * 100).abs(),
                              ((sub["hi"] - sub["hyb_minus_mnl"]) * 100).abs()],
                        fmt="none", ecolor=colors[coverage], capsize=2, lw=1)

    ax.axhline(0.0, color="black", lw=1)
    ax.set_xlabel("typed model accuracy minus MNL accuracy (percentage points)")
    ax.set_ylabel("hybrid minus MNL accuracy (percentage points)")
    ax.set_xlim(-24, 1.8)
    ax.set_ylim(-13.5, 2.6)
    # two legends: coverage lines, then dataset markers
    lines, labels = ax.get_legend_handles_labels()
    leg1 = ax.legend(lines, labels, fontsize=7.2, loc="lower left", frameon=False,
                     title="coverage (pooled linear fit)", title_fontsize=7.2)
    ax.add_artist(leg1)
    from matplotlib.lines import Line2D
    proxies = [
        Line2D([], [], marker="o", ls="none", color="grey", markersize=5,
               label="LPMC, temporal holdout (95% CI)"),
        Line2D([], [], marker="^", ls="none", color="grey", markersize=5,
               label="Swissmetro, all option orders"),
    ]
    ax.legend(handles=proxies, fontsize=7.2, loc="upper right", frameon=False)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"predict_fallback_value.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/predict_fallback_value.pdf and .png")


if __name__ == "__main__":
    main()
