"""Calibrate entropy thresholds for the control fallback from cached typed runs.

Thresholds are the empirical quantiles of the normalized entropy of a *pure
typed* controller's decisions, so they come from a policy that never consulted
MaxPressure outcomes.  Only decisions that were eligible for gating are used
(the current phase must be among the phases the API was offered); decisions
forced by the max-green rule are excluded, as required by the experiment spec.

Default inputs are the existing S1-neutral + waiting runs at seeds 42/43/44
(`*_jev_waiting_1800s_history.jsonl`), which stay as comparability anchors and
are NOT part of the held-out test set.  New test seeds must be disjoint.

Usage:
    python3 src/control/calibrate_thresholds.py \
        --out results/probability_fallback/control/control_validation_thresholds.csv
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ["2way", "cologne1", "2x2", "cologne3"]
COVERAGES = (0.25, 0.5, 0.75)
ENTROPY_FLOOR = 0.0


def normalized_entropy(probabilities: dict[str, float]) -> float:
    """Same definition as src/probability_gate.py, inlined for a dependency-free CLI."""
    k = len(probabilities)
    if k < 2:
        return 0.0
    p = np.array([v for v in probabilities.values() if v > 0.0], dtype=float)
    if p.size == 0:
        return 0.0
    h = float(-(p * np.log(p)).sum()) / math.log(k)
    return float(min(1.0, max(0.0, h)))


CACHE_TAG = "jev_waiting"


def histories(scenario: str) -> list[Path]:
    """Decision caches (not the *_history.jsonl logs).

    ``policy.history`` only contains decisions that were actually sent to the
    API, so seeds served from the cache are missing from it.  The cache file has
    every decision of the episode, so it is the correct source for calibration.
    """
    caches = sorted(Path("results/control").glob(f"{scenario}_{CACHE_TAG}_1800s_cache.jsonl"))
    if caches:
        return caches
    return sorted(Path("results/control").glob(f"{scenario}_{CACHE_TAG}_1800s_history.jsonl"))


def collect(scenario: str) -> pd.DataFrame:
    rows = []
    for path in histories(scenario):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("shielded"):
                    continue
                variant = record.get("state_variant")
                question = record.get("question_variant")
                # Keep only the S1-neutral + waiting configuration; older cache
                # records may predate these fields (None) and are accepted.
                if variant not in (None, "phase_centric_neutral"):
                    continue
                if question not in (None, "waiting"):
                    continue
                probs = record.get("probabilities")
                if not isinstance(probs, dict) or len(probs) < 2:
                    continue
                current = f"phase_{record.get('current_phase')}"
                eligible = current in probs  # else: max-green forced switch
                rows.append(
                    {
                        "scenario": scenario,
                        "seed": record.get("seed"),
                        "sim_time_s": record.get("sim_time_s"),
                        "tl_id": record.get("intersection_id"),
                        "phase_count": len(probs),
                        "eligible_for_gate": eligible,
                        "uncertainty_entropy": normalized_entropy(probs),
                        "agrees_source": "typed_only",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="results/probability_fallback/control/control_validation_thresholds.csv",
    )
    parser.add_argument("--min-eligible", type=int, default=100)
    parser.add_argument("--cache-tag", default="jev_waiting",
                        help="cache filename tag, e.g. decisions_gpt6lunadecisions_waiting")
    args = parser.parse_args()
    global CACHE_TAG
    CACHE_TAG = args.cache_tag

    rows = []
    for scenario in SCENARIOS:
        df = collect(scenario)
        if df.empty:
            print(f"  {scenario}: no cached typed history, skipped")
            continue
        elig = df[df["eligible_for_gate"]]
        sources = {p.name for p in histories(scenario)}
        summary = {
            "scenario": scenario,
            "source_files": ";".join(sorted(sources)),
            "n_decisions": len(df),
            "n_eligible": len(elig),
            "eligible_fraction": len(elig) / len(df) if len(df) else float("nan"),
            "seeds": ",".join(str(int(s)) for s in sorted(df["seed"].dropna().unique())),
        }
        # One row per (scenario, phase_count, coverage); K-specific thresholds
        # because normalized entropy is not comparable across K in general.
        groups = [("all", elig)] + [
            (f"K{k}", elig[elig["phase_count"] == k]) for k in sorted(elig["phase_count"].unique())
        ]
        for label, group in groups:
            if len(group) < (args.min_eligible if label != "all" else 1):
                continue
            u = group["uncertainty_entropy"].to_numpy()
            for c in COVERAGES:
                rows.append(
                    {
                        **summary,
                        "k_group": label,
                        "coverage": c,
                        "threshold": float(np.quantile(u, c, method="lower")),
                        "u_median": float(np.median(u)),
                        "u_p10": float(np.quantile(u, 0.10)),
                        "u_p90": float(np.quantile(u, 0.90)),
                    }
                )
        print(
            f"  {scenario}: decisions={len(df)} eligible={len(elig)} "
            f"({len(elig) / len(df):.1%}) K={sorted(df['phase_count'].unique())}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
