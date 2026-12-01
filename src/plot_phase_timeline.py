"""Phase selected over one control episode, for MaxPressure and the two typed models.

Three stacked step plots, sharing the time axis: the phase chosen by the controller
at each 5 s decision epoch, for cologne1 and seed 47.  The typed logs record the
phase the controller selected; the wrapper can override it (min-green), so the
applied phase is not always the selected one.

Usage:
    python3 src/plot_phase_timeline.py [--scenario cologne1] [--seed 47]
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
    ("MaxPressure", ROOT / "c0_mp" / "{scenario}_mp_seeds47-51_decisions.parquet", "#333333"),
    ("Jev", ROOT / "c2" / "{scenario}_typed_c1_decisions.parquet", "#1f4e79"),
    ("GPT Decisions", ROOT / "c2_decisions" / "{scenario}_typed_c1_decisions.parquet", "#c0504d"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="cologne1")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--window", type=float, default=1800.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 4.6), sharex=True)
    for ax, (label, path, color) in zip(axes, SERIES):
        path = Path(str(path).format(scenario=args.scenario))
        d = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        d = d[(d.seed == args.seed) & (d.tl_id == d.tl_id.iloc[0])].sort_values("step")
        t = d["step"].to_numpy() * 5.0
        phase = d["selected_action"].to_numpy()
        ax.step(t, phase, where="post", color=color, lw=1.3)
        ax.set_ylim(-0.25, max(3.25, float(d.phase_count.max()) + 0.25))
        ax.set_yticks(range(int(d.phase_count.max())))
        ax.set_yticklabels([f"phase {i}" for i in range(int(d.phase_count.max()))], fontsize=7.5)
        ax.set_ylabel(label, fontsize=8.5, rotation=0, ha="right", va="center")
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        changes = int((pd.Series(phase).diff().fillna(0) != 0).sum())
        ax.text(0.99, 0.86, f"{changes} switches", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color="#555555")

    axes[-1].set_xlabel("simulation time (s)", fontsize=8.5)
    axes[-1].set_xlim(0, args.window if args.window < 1800 else 1800)
    fig.suptitle(f"{args.scenario}, seed {args.seed}: phase selected at each decision epoch",
                 fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    suffix = "" if args.window >= 1800 else f"_first{int(args.window)}s"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"phase_timeline_{args.scenario}_seed{args.seed}{suffix}.{ext}",
                    dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"phase_timeline_{args.scenario}_seed{args.seed}{suffix}.png")


if __name__ == "__main__":
    main()
