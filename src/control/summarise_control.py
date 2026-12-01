"""Assemble per-seed control CSVs into one corrected metrics table.

Reads any number of per-seed CSVs (one row per episode) and aggregates across
seeds, keeping the benchmark's original metric names and adding the
completion-aware tripinfo fields.

Usage:
    python3 src/control/summarise_control.py \
        --inputs results/probability_fallback/control/anchors/*.csv \
                 results/probability_fallback/control/replay/*.csv \
                 results/probability_fallback/control/c0_mp/*.csv \
        --out results/probability_fallback/control/control_metrics_corrected.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MEAN_COLUMNS = [
    "system_mean_waiting_time",
    "system_total_stopped",
    "system_mean_speed",
    "arrived_vehicles",
    "throughput_veh_h",
    "trips_finished",
    "trips_unfinished",
    "completion_rate",
    "mean_time_loss_finished_s",
    "p95_time_loss_finished_s",
    "mean_duration_finished_s",
    "mean_waiting_time_finished_s",
    "mean_depart_delay_s",
    "n_decisions",
    "n_eligible",
    "realized_coverage",
    "action_agreement_rate",
    "fallback_uncertainty_count",
    "constraint_override_count",
    "api_calls",
    "mean_api_latency_ms",
    "mean_control_epoch_wall_ms",
    "control_epoch_deadline_exceed_rate",
    "total_api_cost_usd",
    "wall_time_s",
]

IDENTITY = ["scenario", "policy_name", "requested_coverage"]

# The three runners grew up with different column names; normalise on ingest so
# one table can hold baseline anchors, pure-typed replays and gate rollouts.
LEGACY_ALIASES = {
    "avg_waiting_time_s": "system_mean_waiting_time",
    "avg_stopped_veh": "system_total_stopped",
    "avg_speed_mps": "system_mean_speed",
    "arrived_veh": "arrived_vehicles",
}
POLICY_ALIASES = {"jev": "typed", "maxpressure": "mp", "fixed": "fixed", "greedy": "greedy"}


def _policy_label(row: pd.Series) -> str:
    name = str(row["policy_name"])
    cov = row.get("requested_coverage")
    if name == "gate" and pd.notna(cov):
        return f"gate_c{cov:.2f}"
    if name == "random" and pd.notna(cov):
        return f"random_c{cov:.2f}"
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    frames = []
    for pattern in args.inputs:
        for path in sorted(Path(".").glob(pattern)):
            df = pd.read_csv(path)
            if df.empty:
                continue
            # Rename legacy columns per file, and only when the canonical name is
            # absent (otherwise two source columns would collapse into one).
            rename = {
                alias: canonical
                for alias, canonical in LEGACY_ALIASES.items()
                if alias in df.columns and canonical not in df.columns
            }
            df = df.rename(columns=rename)
            df["source_file"] = path.name
            frames.append(df)
    if not frames:
        raise SystemExit("no input CSVs found")

    data = pd.concat(frames, ignore_index=True)
    if "policy_name" not in data.columns:
        data["policy_name"] = np.nan
    if "policy" in data.columns:
        # run_baselines / run_jev only write ``policy``; run_fallback writes
        # ``policy_name``.  Merge, then normalise both vocabularies.
        data["policy_name"] = data["policy_name"].fillna(data["policy"])
    data["policy_name"] = data["policy_name"].replace(POLICY_ALIASES)
    if "requested_coverage" not in data.columns:
        data["requested_coverage"] = np.nan
    data["policy_label"] = data.apply(_policy_label, axis=1)

    keys = ["scenario", "policy_label"]
    rows = []
    for (scenario, label), group in data.groupby(keys):
        row: dict[str, object] = {
            "scenario": scenario,
            "policy": label,
            "n_seeds": int(group["seed"].nunique()),
            "seeds": ",".join(str(int(s)) for s in sorted(group["seed"].unique())),
            "source_file": ";".join(sorted(group["source_file"].unique())),
        }
        for column in MEAN_COLUMNS:
            if column not in group.columns:
                continue
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            if values.empty:
                continue
            row[f"{column}_mean"] = round(float(values.mean()), 4)
            if len(values) > 1:
                row[f"{column}_std"] = round(float(values.std(ddof=1)), 4)
        # keep raw seeds for the "show per-seed points" requirement
        row["waiting_per_seed"] = ",".join(
            f"{v:.3f}" for v in pd.to_numeric(group["system_mean_waiting_time"], errors="coerce")
        )
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["scenario", "policy"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows)")
    cols = ["scenario", "policy", "n_seeds", "system_mean_waiting_time_mean",
            "arrived_vehicles_mean", "throughput_veh_h_mean", "completion_rate_mean",
            "mean_time_loss_finished_s_mean"]
    print(out[[c for c in cols if c in out.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
