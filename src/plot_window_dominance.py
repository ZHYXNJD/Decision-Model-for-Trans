"""Window-level dominance of typed models versus MaxPressure (diagnostic 1).

300 s windows: mean system waiting time for MaxPressure, Jev and GPT Decisions,
seeds 47-48; the shaded band spans the two seeds.

Usage:
    python3 src/plot_window_dominance.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results/probability_fallback/control")
D = R / "analysis" / "diag1"
SERIES = {
    "cologne1": [
        ("MaxPressure", D / "cologne1_mp_decisions.parquet", "#333333"),
        ("Jev", D / "cologne1_jev_typed_decisions.parquet", "#1f4e79"),
        ("GPT Decisions", R / "c2_decisions" / "cologne1_typed_c1_decisions.parquet", "#c0504d"),
    ],
    "2way": [
        ("MaxPressure", D / "2way_mp_decisions.parquet", "#333333"),
        ("Jev", D / "2way_jev_typed_decisions.parquet", "#1f4e79"),
        ("GPT Decisions", D / "2way_dec_typed_decisions.parquet", "#c0504d"),
    ],
}
SEEDS = [47, 48]


def window_means(path: Path) -> pd.Series:
    d = pd.read_parquet(path)
    d = d[d.seed.isin(SEEDS)].drop_duplicates(["seed", "step"])
    d = d.assign(win=(d.step // 60).astype(int))
    return d.groupby(["seed", "win"]).system_mean_waiting_time.mean()


def main() -> None:
    rows = []
    for scen, series in SERIES.items():
        for label, path, _ in series:
            s = window_means(path)
            for (seed, win), value in s.items():
                rows.append({"scenario": scen, "policy": label, "seed": seed, "win": win, "wait": value})
    df = pd.DataFrame(rows)
    df.to_csv(D / "window_means.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
    for ax, scen in zip(axes, ("cologne1", "2way")):
        sub = df[df.scenario == scen]
        for label, _, color in SERIES[scen]:
            g = sub[sub.policy == label].groupby("win")["wait"]
            mean, lo, hi = g.mean(), g.min(), g.max()
            ax.plot(mean.index * 300 + 150, mean.values, marker="o", ms=4, lw=1.6, color=color, label=label)
            ax.fill_between(mean.index * 300 + 150, lo.values, hi.values, color=color, alpha=0.14, lw=0)
        ax.set_xlim(0, 1800)
        ax.set_xlabel("simulation time (s)", fontsize=8)
        ax.set_ylabel("mean waiting time (s)", fontsize=8)
        ax.set_title(scen, fontsize=9)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(D / f"window_dominance.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # dominance counts
    for scen in ("cologne1", "2way"):
        sub = df[df.scenario == scen].pivot_table(index=["seed", "win"], columns="policy", values="wait")
        for policy in ("Jev", "GPT Decisions"):
            better = (sub[policy] < sub["MaxPressure"]).sum()
            print(f"{scen:9s} {policy:14s} typed better than MP in {better}/{len(sub)} windows")
    print("wrote", D / "window_dominance.png")


if __name__ == "__main__":
    main()
