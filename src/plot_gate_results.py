"""Gated fallback results by cell and policy.

Grouped bars: mean waiting time for the typed model, MaxPressure, the entropy gate,
the confidence gate, and the matched random gate, with one dot per demand seed.
Two panels: cologne1 and 2way, each with the Jev and GPT Decisions cells.

Usage:
    python3 src/plot_gate_results.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("results/probability_fallback/control")
OUT = ROOT / "analysis"
POLICIES = [
    ("typed", "typed_c1", "#1f4e79"),
    ("MP", None, "#333333"),
    ("gate (entropy)", "gate_c05", "#2e8b57"),
    ("gate (confidence)", "gate_conf_c05", "#70ad47"),
    ("random", "random_c05", "#b0b0b0"),
]


def per_seed(base: str, stem: str) -> pd.Series:
    d = pd.read_csv(ROOT / base / f"{stem}.csv")
    d = d[d.seed.isin([47, 48, 49, 50, 51])]
    return d.set_index("seed")["system_mean_waiting_time"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [("cologne1", "Jev", "c2"), ("cologne1", "GPT Decisions", "c2_decisions"),
             ("2way", "Jev", "c2"), ("2way", "GPT Decisions", "c2_decisions")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=False)
    for ax, scenario in zip(axes, ("cologne1", "2way")):
        sub = [c for c in cells if c[0] == scenario]
        width = 0.16
        for i, (label, stem, color) in enumerate(POLICIES):
            for j, (_, model, base) in enumerate(sub):
                if stem is None:
                    mp = pd.read_csv(ROOT / "c0_mp" / f"{scenario}_mp_seeds47-51.csv")
                    values = mp.set_index("seed")["system_mean_waiting_time"].loc[[47, 48, 49, 50, 51]]
                else:
                    values = per_seed(base, f"{scenario}_{stem}")
                x = j + (i - 2) * width
                ax.bar(x, values.mean(), width=width * 0.92, color=color, alpha=0.85,
                       label=label if j == 0 else None)
                rng = np.random.default_rng(0)
                jitter = rng.uniform(-width * 0.25, width * 0.25, len(values))
                ax.scatter(np.full(len(values), x) + jitter, values.to_numpy(),
                           s=6, color="#222222", alpha=0.7, zorder=3, linewidths=0)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([m for _, m, _ in sub], fontsize=8)
        ax.set_ylabel("mean waiting time (s)", fontsize=8.5)
        ax.set_title(f"{scenario}", fontsize=9)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"gate_results.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "gate_results.png")


if __name__ == "__main__":
    main()
