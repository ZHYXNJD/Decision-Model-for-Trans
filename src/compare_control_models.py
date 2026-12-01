"""Compare the closed-loop fallback results of the two typed models.

Reads the coverage tables produced by ``analyze_control_fallback.py`` for Jev and
for GPT Decisions and reports, per scenario and model, the typed and conventional
endpoints, the entropy-gate and matched-random medians, and the paired difference
between them.  The point of the comparison is not "which model is better" but
whether the value of gating tracks the gap between the typed model and the
fallback controller, as it does in the prediction task.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("results/probability_fallback/control")
DIRS = {
    "Jev": OUT / "c2" / "c2_coverage_results.csv",
    "Decisions": OUT / "c2_decisions" / "c2_coverage_results.csv",
}
PAIRED = {
    "Jev": OUT / "c2" / "c2_paired_comparisons.csv",
    "Decisions": OUT / "c2_decisions" / "c2_paired_comparisons.csv",
}


def main() -> None:
    rows = []
    for model, path in DIRS.items():
        if not path.exists():
            print(f"  {model}: {path} missing, skipped")
            continue
        cov = pd.read_csv(path)
        paired = pd.read_csv(PAIRED[model]) if PAIRED[model].exists() else pd.DataFrame()
        for scenario, group in cov.groupby("scenario"):
            def median(config: str) -> float:
                sub = group[group.config == config]
                return float(sub["waiting_median"].iloc[0]) if len(sub) else np.nan

            typed, mp = median("typed"), median("mp")
            row = {
                "scenario": scenario,
                "model": model,
                "typed_median": typed,
                "mp_median": mp,
                "typed_minus_mp": typed - mp if np.isfinite(typed) and np.isfinite(mp) else np.nan,
            }
            for c in ("0.25", "0.50", "0.75"):
                gate = median(f"gate_c{c}")
                rnd = median(f"random_c{c}")
                key = c.replace("0.", "0.")  # config ids use two decimals, e.g. gate_c0.50
                row[f"gate_c{key}"] = gate
                row[f"random_c{key}"] = rnd
                row[f"diff_c{key}"] = gate - rnd if np.isfinite(gate) and np.isfinite(rnd) else np.nan
                sub = (
                    paired[(paired.scenario == scenario)
                           & (paired.comparison == f"gate_c{key} - random_c{key}")]
                    if len(paired) else pd.DataFrame()
                )
                row[f"p_c{key}"] = float(sub["wilcoxon_p"].iloc[0]) if len(sub) else np.nan
            rows.append(row)

    table = pd.DataFrame(rows).sort_values(["scenario", "model"])
    path = OUT / "control_model_comparison.csv"
    table.to_csv(path, index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {path}")

    scenarios = [s for s in ("cologne1", "2way") if s in set(table["scenario"])]
    if len(scenarios) >= 1:
        fig, axes = plt.subplots(1, len(scenarios), figsize=(4.4 * len(scenarios), 3.4), squeeze=False)
        colors = {"Jev": "#3b6ea5", "Decisions": "#c0504d"}
        for ax, scenario in zip(axes[0], scenarios):
            sub = table[table.scenario == scenario]
            for model, group in sub.groupby("model"):
                if group.empty:
                    continue
                xs = [0.0, 0.25, 0.5, 0.75, 1.0]
                ys = [
                    float(group["mp_median"].iloc[0]),
                    float(group["gate_c0.25"].iloc[0]),
                    float(group["gate_c0.50"].iloc[0]),
                    float(group["gate_c0.75"].iloc[0]),
                    float(group["typed_median"].iloc[0]),
                ]
                ax.plot(xs, ys, "o-", color=colors.get(model, "grey"), ms=5, lw=1.4, label=f"{model}, entropy gate")
                ax.axhline(float(group["typed_median"].iloc[0]), color=colors.get(model, "grey"),
                           ls=":", lw=1)
            ax.set_xlabel("realized typed coverage")
            ax.set_ylabel("median waiting time (s)")
            ax.set_title(scenario, fontsize=9)
            ax.legend(fontsize=6.6, frameon=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / "control_model_comparison.pdf", bbox_inches="tight")
        fig.savefig(OUT / "control_model_comparison.png", dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {OUT}/control_model_comparison.pdf")


if __name__ == "__main__":
    main()
