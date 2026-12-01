"""Does the supervised advantage in Experiment A come from feature granularity?

The typed model's LPMC state aggregates the public-transport time components into
one number and the car cost components into one number, and rounds values.  The
19-feature baselines of E3 use the four PT time components, the two car cost
components, and full precision.  This script re-runs the logistic-regression
learning curve with a 15-feature set that matches exactly what the typed model
sees, and reports whether the crossover share moves.

Usage:
    python3 src/exp_a_feature_match.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tasks_lpmc import add_splits, load_lpmc  # noqa: E402

OUT = Path("results/probability_fallback/additional")
FRACTIONS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)
SEEDS = tuple(range(10))
FULL = [
    "age", "female", "driving_license", "car_ownership", "purpose", "start_time",
    "dur_walking", "dur_cycling", "dur_pt_access", "dur_pt_rail", "dur_pt_bus", "dur_pt_int",
    "dur_driving", "cost_transit", "cost_driving_fuel", "cost_driving_ccharge",
    "pt_interchanges", "driving_traffic_percent", "distance",
]
# exactly the quantities present in the typed state / criteria
MATCHED = [
    "age", "female", "driving_license", "car_ownership", "purpose", "start_time", "distance",
    "time_walk", "time_cycle", "time_pt", "time_car", "cost_pt", "cost_car",
    "pt_interchanges", "traffic_factor",
]


def add_matched(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_walk"] = 60.0 * df["dur_walking"]
    df["time_cycle"] = 60.0 * df["dur_cycling"]
    df["time_pt"] = 60.0 * (df["dur_pt_access"] + df["dur_pt_rail"] + df["dur_pt_bus"] + df["dur_pt_int"])
    df["time_car"] = 60.0 * df["dur_driving"]
    df["cost_pt"] = df["cost_transit"]
    df["cost_car"] = df["cost_driving_fuel"] + df["cost_driving_ccharge"]
    df["traffic_factor"] = 1.0 + df["driving_traffic_percent"]
    return df


def main() -> None:
    df = add_matched(add_splits(load_lpmc()))
    df["y"] = df["travel_mode"].astype(int) - 1
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    travellers = train["person_id"].unique()
    jev = 0.6247  # Jev R0F1 on the common 31,608 rows
    rows = []
    for label, feats in (("full19", FULL), ("matched15", MATCHED)):
        for fraction in FRACTIONS:
            seeds = SEEDS if fraction < 1.0 else (0,)
            for seed in seeds:
                rng = np.random.default_rng(20261121 + seed * 100003 + int(round(fraction * 1000)))
                n_take = max(10, int(round(fraction * len(travellers))))
                chosen = set(rng.choice(travellers, size=min(n_take, len(travellers)), replace=False))
                sub = train[train["person_id"].isin(chosen)]
                scaler = StandardScaler().fit(sub[feats].to_numpy(dtype=float))
                model = LogisticRegression(max_iter=3000).fit(
                    scaler.transform(sub[feats].to_numpy(dtype=float)), sub["y"].to_numpy())
                pred = model.predict(scaler.transform(test[feats].to_numpy(dtype=float)))
                rows.append({"feature_set": label, "fraction": fraction, "seed": seed,
                             "n_travellers": sub["person_id"].nunique(), "n_trips": len(sub),
                             "top1": float((pred == test["y"].to_numpy()).mean())})
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "expA_feature_match.csv", index=False)
    summary = (detail.groupby(["feature_set", "fraction"])
               .agg(n_travellers=("n_travellers", "median"), n_trips=("n_trips", "median"),
                    top1=("top1", "mean"), low=("top1", lambda s: s.quantile(0.025)),
                    high=("top1", lambda s: s.quantile(0.975))).reset_index())
    print(summary.round(4).to_string(index=False))
    for label in ("full19", "matched15"):
        sub = summary[summary.feature_set == label].sort_values("fraction")
        above = sub[sub.top1 > jev]
        if above.empty:
            cross = None
        else:
            i = sub.index.get_loc(above.index[0])
            if i == 0:
                cross = float(sub.fraction.iloc[0])
            else:
                x0, x1 = np.log10(sub.fraction.iloc[i - 1]), np.log10(sub.fraction.iloc[i])
                y0, y1 = sub.top1.iloc[i - 1], sub.top1.iloc[i]
                cross = float(10 ** (x0 + (jev - y0) * (x1 - x0) / (y1 - y0)))
        print(f"{label}: crossover {cross}")
    summary.to_csv(OUT / "expA_feature_match_summary.csv", index=False)


if __name__ == "__main__":
    main()
