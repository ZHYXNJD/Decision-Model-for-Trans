"""E3: does the fusion advantage survive a stronger conventional predictor?

A gradient-boosted tree on the same traveller context and the same four-mode
level-of-service attributes as the MNL is fitted on the 2012-13 fitting split,
selected on the calibration split, frozen, and evaluated once on 2014-15.  All
fitted quantities (tree hyper-parameters, fusion weight, gate threshold,
temperature) are chosen on the calibration split only.

Usage:
    python3 src/exp_e3_strong_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reliability_common import (  # noqa: E402
    apply_temperature,
    brier,
    fit_alpha,
    fit_temperature,
    fusion,
    load_lpmc_sets,
    matched_random_accuracy,
    nll,
    normalized_entropy,
    paired_cluster_ci,
    threshold,
)
from build_tasks_lpmc import add_splits, load_lpmc  # noqa: E402

OUT = Path("results/probability_fallback/additional")
CLASSES = ["WALK", "CYCLE", "PT", "CAR"]
LOS_COLUMNS = [
    "dur_walking", "dur_cycling", "dur_pt_access", "dur_pt_rail", "dur_pt_bus", "dur_pt_int",
    "dur_driving", "cost_transit", "cost_driving_fuel", "cost_driving_ccharge",
    "pt_interchanges", "driving_traffic_percent", "distance",
]
CONTEXT_COLUMNS = ["age", "female", "driving_license", "car_ownership", "purpose", "start_time"]
GRID = [
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15},
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31},
    {"max_iter": 200, "learning_rate": 0.10, "max_leaf_nodes": 31},
    {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31},
]


def build_frame() -> pd.DataFrame:
    df = add_splits(load_lpmc())
    df["y"] = df["travel_mode"].astype(int) - 1
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_frame()
    features = CONTEXT_COLUMNS + LOS_COLUMNS
    train, calib, test = (df[df.split == s] for s in ("train", "valid", "test"))
    print(f"rows: train={len(train)} calibration={len(calib)} test={len(test)}")

    X = {name: part[features].to_numpy(dtype=float) for name, part in
         (("train", train), ("calib", calib), ("test", test))}
    y = {name: part["y"].to_numpy() for name, part in
         (("train", train), ("calib", calib), ("test", test))}

    best, best_nll, best_params = None, np.inf, None
    for params in GRID:
        model = HistGradientBoostingClassifier(random_state=42, early_stopping=False, **params)
        model.fit(X["train"], y["train"])
        p = model.predict_proba(X["calib"])
        value = nll(p, y["calib"])
        print(f"  {params}: calibration NLL {value:.4f}")
        if value < best_nll:
            best, best_nll, best_params = model, value, params
    print(f"selected: {best_params} (calibration NLL {best_nll:.4f})")

    # a plain multinomial logit on the same features: the cheapest "properly specified" baseline
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X["train"])
    logistic = LogisticRegression(max_iter=3000).fit(scaler.transform(X["train"]), y["train"])
    PLR_cal = logistic.predict_proba(scaler.transform(X["calib"]))
    PLR_test = logistic.predict_proba(scaler.transform(X["test"]))
    print(f"  logistic: calibration top1 {float((PLR_cal.argmax(1) == y['calib']).mean()):.4f} "
          f"test top1 {float((PLR_test.argmax(1) == y['test']).mean()):.4f}")

    PT_cal_tree = best.predict_proba(X["calib"])
    PT_test_tree = best.predict_proba(X["test"])
    temperature = fit_temperature(PT_cal_tree, y["calib"])
    PT_test_tree_cal = apply_temperature(PT_test_tree, temperature)
    print(f"tree temperature (calibration): {temperature:.3f}")

    rows, tests = [], []

    def add(model: str, config: str, method: str, P, correct, coverage=None, yy=None):
        yy = y["test"] if yy is None else yy
        rows.append({
            "model": model, "config": config, "method": method, "coverage": coverage,
            "n": len(yy),
            "top1": float(correct.mean()),
            "macro_f1": float(f1_score(yy, P.argmax(1), average="macro")) if P is not None else np.nan,
            "nll": float(nll(P, yy)) if P is not None else np.nan,
            "brier": float(brier(P, yy)) if P is not None else np.nan,
        })

    def test_pair(label: str, model: str, config: str, name: str, diff: np.ndarray, groups):
        mean, lo, hi, p = paired_cluster_ci(diff, groups)
        tests.append({"family": label, "model": model, "config": config, "comparison": name,
                      "mean": mean, "ci_low": lo, "ci_high": hi, "p_bootstrap": p, "n": len(diff)})

    tree_correct = (PT_test_tree.argmax(1) == y["test"]).astype(float)
    add("tree", "-", "tree", PT_test_tree, tree_correct)
    lr_correct = (PLR_test.argmax(1) == y["test"]).astype(float)
    add("logistic", "-", "logistic", PLR_test, lr_correct)
    add("tree", "-", "tree_temperature", PT_test_tree_cal,
        (PT_test_tree_cal.argmax(1) == y["test"]).astype(float))

    mnl = pd.read_csv("results/lpmc/lpmc_mnl_test_predictions.csv")
    mnl = mnl.set_index("trip_id")
    key = test["trip_id"].to_numpy()
    PC_test = mnl.loc[key, ["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
    mnl_cal = pd.read_csv("results/lpmc/lpmc_mnl_valid_predictions.csv").set_index("trip_id")
    PC_cal = mnl_cal.loc[calib["trip_id"].to_numpy(), ["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
    add("mnl", "-", "mnl", PC_test, (PC_test.argmax(1) == y["test"]).astype(float))
    test_pair("primary", "tree", "-", "tree - mnl",
              tree_correct - (PC_test.argmax(1) == y["test"]).astype(float), test["person_id"].to_numpy())

    # ---- typed models: align by trip id, keep explicit arrays (no merge chains)
    typed_test = pd.read_parquet("results/probability_fallback/lpmc_test/predictions/predict_records.parquet")
    typed_cal = pd.read_parquet("results/probability_fallback/lpmc_valid/predictions/predict_records.parquet")
    te = test.reset_index(drop=True)
    cal = calib.reset_index(drop=True)
    te_index = {int(t): i for i, t in enumerate(te["trip_id"])}
    cal_index = {int(t): i for i, t in enumerate(cal["trip_id"])}
    PC_cal = mnl_cal.loc[cal["trip_id"].to_numpy(), ["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)

    baselines = {"tree": (PT_test_tree, PT_cal_tree), "logistic": (PLR_test, PLR_cal)}
    for config in ("r0f1", "r2f1"):
        cfg = f"jev_{config}"
        t_rows = typed_test[typed_test.config_id == cfg].reset_index(drop=True)
        c_rows = typed_cal[typed_cal.config_id == cfg].reset_index(drop=True)
        ti = np.array([te_index[int(t)] for t in t_rows["observation_id"]])
        ci = np.array([cal_index[int(t)] for t in c_rows["observation_id"]])

        PT = t_rows[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
        yy = te["y"].to_numpy()[ti]
        groups = te["person_id"].to_numpy()[ti]
        u = t_rows["uncertainty_entropy"].to_numpy(dtype=float)
        PT_c = c_rows[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
        y_c = cal["y"].to_numpy()[ci]
        u_c = c_rows["uncertainty_entropy"].to_numpy(dtype=float)
        PC = PC_test[ti]
        PC_c = PC_cal[ci]
        zT = (PT.argmax(1) == yy).astype(float)
        add("Jev", config, "typed", PT, zT, yy=yy)
        add("Jev", config, "mnl", PC, (PC.argmax(1) == yy).astype(float), yy=yy)

        for base_name, (P_base, P_base_c) in baselines.items():
            PBase = P_base[ti]
            PBase_c = P_base_c[ci]
            alpha = fit_alpha(PT_c, PBase_c, y_c)
            zBase = (PBase.argmax(1) == yy).astype(float)
            fused = fusion(PT, PBase, alpha)
            equal = fusion(PT, PBase, 0.5)
            print(f"  {config}/{base_name}: alpha={alpha:.1f} | base {float(zBase.mean()):.4f} | "
                  f"fusion(a) {float((fused.argmax(1) == yy).mean()):.4f} | "
                  f"fusion(.5) {float((equal.argmax(1) == yy).mean()):.4f} | typed {float(zT.mean()):.4f}")

            add("Jev", config, base_name, PBase, zBase, yy=yy)
            add("Jev", config, f"fusion(typed, {base_name}, a={alpha:.1f})", fused,
                (fused.argmax(1) == yy).astype(float), yy=yy)
            add("Jev", config, f"fusion(typed, {base_name}, a=0.5)", equal,
                (equal.argmax(1) == yy).astype(float), yy=yy)

            keep = u <= threshold(u_c, 0.5)
            gate_correct = np.where(keep, zT, zBase).astype(float)
            add("Jev", config, f"gate(typed->{base_name}, c=0.50)", None, gate_correct,
                coverage=0.5, yy=yy)
            rnd, _, _ = matched_random_accuracy(zT, zBase, float(keep.mean()))
            add("Jev", config, f"random(typed->{base_name}, c=0.50)", None,
                np.full(len(yy), rnd), coverage=0.5, yy=yy)

            test_pair("primary", "Jev", config, f"fusion(typed,{base_name}) - {base_name}",
                      (fused.argmax(1) == yy).astype(float) - zBase, groups)
            test_pair("primary", "Jev", config, f"{base_name} - mnl",
                      zBase - (PC.argmax(1) == yy).astype(float), groups)
            test_pair("exploratory", "Jev", config, f"gate(typed->{base_name}) - expected_random",
                      gate_correct - (keep.mean() * zT + (1 - keep.mean()) * zBase), groups)

        fused_mnl = fusion(PT, PC, 0.5)
        add("Jev", config, "fusion(typed, mnl, a=0.5)", fused_mnl,
            (fused_mnl.argmax(1) == yy).astype(float), yy=yy)
        test_pair("exploratory", "Jev", config, "fusion(typed,mnl) - mnl",
                  (fused_mnl.argmax(1) == yy).astype(float) - (PC.argmax(1) == yy).astype(float), groups)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "e3_summary.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "e3_paired_tests.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print("\n" + pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
