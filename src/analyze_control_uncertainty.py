"""Control-side diagnostic (spec §4 C1): does uncertainty predict later congestion?

Reads decision logs produced by ``run_fallback.py --policy typed`` (pure typed
rollouts, zero typed calls when the decision cache is replayed) and asks whether
the normalized entropy of a decision is associated with the queue change over
the next 60 seconds at the same junction.

This is **observational** evidence only.  High subsequent delay does not
establish that the chosen phase was worse than MaxPressure; congestion and
previous actions confound the relation.  Nothing here may be reported as
"the typed action was wrong".

Usage:
    python3 src/analyze_control_uncertainty.py \
        --decisions results/probability_fallback/control/c1/*_decisions.parquet \
        --out results/probability_fallback/control/c1_diagnostic.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HORIZON_EPOCHS = 12  # 12 epochs x 5 s = 60 s


def per_scenario(frame: pd.DataFrame, scenario: str) -> tuple[pd.DataFrame, list[dict]]:
    rows: list[dict] = []
    detail = []
    for (seed, tl_id), group in frame.groupby(["seed", "tl_id"]):
        group = group.sort_values("step")
        queue = group["queue_before"].to_numpy(dtype=float)
        u = group["uncertainty_entropy"].to_numpy(dtype=float)
        if len(group) <= HORIZON_EPOCHS:
            continue
        future = np.concatenate([queue[HORIZON_EPOCHS:], np.full(HORIZON_EPOCHS, np.nan)])
        delta = future - queue
        detail.append(
            pd.DataFrame(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "tl_id": tl_id,
                    "step": group["step"].to_numpy(),
                    "uncertainty_entropy": u,
                    "queue_before": queue,
                    "agrees_with_mp": group["phase_agrees_with_mp"].to_numpy(),
                    "delta_queue_60s": delta,
                }
            )
        )
    if not detail:
        return pd.DataFrame(), rows
    data = pd.concat(detail, ignore_index=True).dropna(subset=["uncertainty_entropy", "delta_queue_60s"])

    def _report(label: str, subset: pd.DataFrame) -> None:
        if len(subset) < 30:
            return
        rho, p = stats.spearmanr(subset["uncertainty_entropy"], subset["delta_queue_60s"])
        # partial view: within queue-level strata, so "busy states are noisier"
        # cannot explain the whole association
        strata = pd.qcut(subset["queue_before"].rank(method="first"), 4, labels=False)
        within = []
        for _, stratum in subset.groupby(strata):
            if len(stratum) >= 20 and stratum["uncertainty_entropy"].nunique() > 2:
                r, _ = stats.spearmanr(stratum["uncertainty_entropy"], stratum["delta_queue_60s"])
                if not np.isnan(r):
                    within.append(r)
        rows.append(
            {
                "scenario": scenario,
                "group": label,
                "n": int(len(subset)),
                "seeds": ",".join(str(int(s)) for s in sorted(subset["seed"].unique())),
                "spearman_rho": round(float(rho), 4),
                "p_value": float(f"{p:.3g}"),
                "within_queue_stratum_mean_rho": round(float(np.mean(within)), 4) if within else np.nan,
                "mean_delta_queue_60s": round(float(subset["delta_queue_60s"].mean()), 3),
            }
        )

    _report("all", data)
    _report("agrees_with_mp", data[data["agrees_with_mp"]])
    _report("disagrees_with_mp", data[~data["agrees_with_mp"]])
    return data, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", nargs="+", required=True)
    parser.add_argument("--out", default="results/probability_fallback/control/c1_diagnostic.csv")
    args = parser.parse_args()

    frames = []
    for pattern in args.decisions:
        for path in sorted(Path(".").glob(pattern)):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise SystemExit("no decision logs found")
    data = pd.concat(frames, ignore_index=True)
    data = data[data["uncertainty_entropy"].notna()]

    rows: list[dict] = []
    for scenario, frame in data.groupby("scenario"):
        _, scenario_rows = per_scenario(frame, scenario)
        rows.extend(scenario_rows)
        print(f"  {scenario}: decisions={len(frame)}")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
