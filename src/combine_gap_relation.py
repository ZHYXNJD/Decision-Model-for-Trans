"""Combine the LPMC and Swissmetro fallback analyses into one gap-relation table.

Each row is one (dataset, model, configuration, option order, coverage) cell with
the typed model's accuracy deficit relative to the conventional benchmark and the
accuracy of the hybrid relative to that benchmark.  Used by Figure 6 and by the
pooled linear fit reported in Section 6.4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/probability_fallback/predict_gap_relation.csv")
LPMC_JEVI = Path("results/probability_fallback/lpmc_test/predictions/predict_fallback_value.csv")
LPMC_DEC = Path("results/probability_fallback/lpmc_test_decisions/predictions/predict_fallback_value.csv")
SWISS = Path("results/probability_fallback")
COVERAGES = (0.25, 0.5, 0.75)


def main() -> None:
    rows: list[dict] = []

    for source, model in ((LPMC_JEVI, "Jev"), (LPMC_DEC, "Decisions")):
        if not source.exists():
            continue
        lpmc = pd.read_csv(source)
        for _, r in lpmc.iterrows():
            rows.append(
                {
                    "dataset": "LPMC",
                    "model": model,
                    "config": r.config_id,
                    "order": 0,
                    "coverage": r.coverage,
                    "gap": r.typed_minus_mnl,
                    "hyb_minus_mnl": r.hybrid_vs_mnl_mean,
                    "ci_low": r.hybrid_vs_mnl_ci_low,
                    "ci_high": r.hybrid_vs_mnl_ci_high,
                    "typed": r.typed_accuracy,
                    "mnl": r.mnl_accuracy,
                }
            )

    for order in (0, 1, 2):
        path = SWISS / f"swissmetro_order{order}" / "predictions" / "predict_coverage_results.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            if r.coverage_target not in COVERAGES:
                continue
            model = "Decisions" if str(r.config_id).startswith("decisions") else "Jev"
            rows.append(
                {
                    "dataset": "Swissmetro",
                    "model": model,
                    "config": r.config_id,
                    "order": order,
                    "coverage": r.coverage_target,
                    "gap": r.typed_accuracy - r.mnl_accuracy,
                    "hyb_minus_mnl": r.accuracy - r.mnl_accuracy,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "typed": r.typed_accuracy,
                    "mnl": r.mnl_accuracy,
                }
            )

    data = pd.DataFrame(rows)
    data.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(data)} cells)")
    for coverage in COVERAGES:
        sub = data[data.coverage == coverage]
        x = sub.gap * 100
        y = sub.hyb_minus_mnl * 100
        slope, intercept = np.polyfit(x, y, 1)
        r = float(np.corrcoef(x, y)[0, 1])
        print(
            f"  c={coverage}: n={len(sub)} slope={slope:.3f} intercept={intercept:.3f} "
            f"R={r:.3f} zero-cross={-intercept / slope:.2f} pp"
        )
    print()
    print(data[data.coverage == 0.5].sort_values(["dataset", "model", "gap"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
