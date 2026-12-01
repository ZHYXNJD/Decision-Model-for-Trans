"""Is selective fallback better than either parent? (spec §3 P2, "both endpoints" view)

The coverage curve answers "does the gate beat a random gate of the same size".
This script answers the stronger question a reader actually cares about: does the
hybrid beat **both** parents, and how does that depend on how far the typed model
is behind the conventional model?

For every representation / framing (which differ mainly in typed accuracy) it
reports, at each cross-fitted (valid-frozen) threshold:

* ``hybrid - MNL``   : positive => the hybrid is better than using MNL alone;
* ``hybrid - typed`` : positive => the hybrid is better than the typed model alone;
* the typed-MNL accuracy gap on the same rows.

Person-cluster bootstrap CIs throughout; a row-level hybrid is never formed by
mixing episode-level outputs.

Usage:
    python3 src/analyze_fallback_value.py \
        --records results/probability_fallback/lpmc_test/predictions/predict_records.parquet \
        --thresholds results/probability_fallback/lpmc_valid/predictions/predict_thresholds.json \
        --out results/probability_fallback/lpmc_test
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COVERAGES = (0.25, 0.5, 0.75)
N_BOOT = 400


def _bootstrap(diff: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    values = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        values.append(diff[idx].mean())
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records = pd.read_parquet(args.records)
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    rows = []
    for config_id, frame in records.groupby("config_id"):
        typed_ok = (frame["typed_error"].to_numpy() == 0).astype(float)
        mnl_ok = (frame["mnl_error"].to_numpy() == 0).astype(float)
        groups = frame["traveler_id"].to_numpy()
        u = frame["uncertainty_entropy"].to_numpy()
        gap = float(typed_ok.mean() - mnl_ok.mean())
        for coverage in COVERAGES:
            tau = float(thresholds[config_id][str(coverage)])
            keep = u <= tau
            hybrid = np.where(keep, typed_ok, mnl_ok)
            row = {
                "config_id": config_id,
                "coverage": coverage,
                "n": int(len(frame)),
                "realized_coverage": float(keep.mean()),
                "typed_accuracy": float(typed_ok.mean()),
                "mnl_accuracy": float(mnl_ok.mean()),
                "hybrid_accuracy": float(hybrid.mean()),
                "typed_minus_mnl": gap,
            }
            for name, ref in (("hybrid_vs_mnl", mnl_ok), ("hybrid_vs_typed", typed_ok)):
                diff = hybrid - ref
                lo, hi = _bootstrap(diff, groups, rng)
                row[f"{name}_mean"] = float(diff.mean())
                row[f"{name}_ci_low"] = lo
                row[f"{name}_ci_high"] = hi
            rows.append(row)
    out = pd.DataFrame(rows)
    out_path = Path(args.out) / "predictions" / "predict_fallback_value.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(out[["config_id", "coverage", "typed_minus_mnl", "hybrid_accuracy",
               "mln_accuracy" if "mln_accuracy" in out else "mnl_accuracy",
               "hybrid_vs_mnl_mean", "hybrid_vs_mnl_ci_low", "hybrid_vs_mnl_ci_high",
               "hybrid_vs_typed_mean"]].round(4).to_string(index=False))

    # Figure: value of the gate against how far the typed model trails MNL.
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for config_id, sub in out.groupby("config_id"):
        sub = sub.sort_values("coverage")
        label = config_id.replace("jev_", "").replace("decisions_", "")
        ax.plot(-sub["typed_minus_mnl"] * 100, sub["hybrid_vs_mnl_mean"] * 100, "o-", label=label)
        ax.fill_between(-sub["typed_minus_mnl"] * 100,
                        sub["hybrid_vs_mnl_ci_low"] * 100,
                        sub["hybrid_vs_mnl_ci_high"] * 100, alpha=0.12)
    ax.axhline(0.0, color="k", lw=1)
    ax.set_xlabel("typed model's accuracy gap below MNL (pp)")
    ax.set_ylabel("hybrid − MNL accuracy (pp)")
    ax.set_title("When is selective fallback better than the conventional model?")
    ax.legend(fontsize=8, title="representation/framing")
    fig.tight_layout()
    fig.savefig(Path(args.out) / "figures" / "predict_fallback_value.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path} and predict_fallback_value.pdf")


if __name__ == "__main__":
    main()
