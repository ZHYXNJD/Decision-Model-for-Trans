"""Section-6 table: per-configuration reliability, gate and fusion.

For every typed configuration present in the LPMC test records:

* top-1 accuracy of the typed model;
* AUROC of the returned confidence for ranking correct above incorrect
  (0.5 = no information, 1 = perfect);
* ECE of the typed probability vector (10 equal-frequency bins);
* median confidence;
* accuracy of the confidence gate at 50% coverage, with the threshold calibrated
  on the 2012-13 split, against a matched random gate;
* accuracy of equal-weight probability fusion.

Usage:
    python3 src/build_section6_table.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("results/probability_fallback")
OUT = ROOT / "additional"
CLASSES = ["WALK", "CYCLE", "PT", "CAR"]
MODELS = {
    "Jev": (ROOT / "lpmc_test/predictions/predict_records.parquet",
            ROOT / "lpmc_valid/predictions/predict_records.parquet"),
    "GPT Decisions": (ROOT / "lpmc_test_decisions/predictions/predict_records.parquet",
                      ROOT / "lpmc_valid_decisions/predictions/predict_records.parquet"),
}
LABELS = {"r0f1": "R0F1", "r1f1": "R1F1", "r2f1": "R2F1", "r2f3": "R2F3"}


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    order = np.argsort(conf, kind="stable")
    total = 0.0
    for part in np.array_split(order, bins):
        if len(part) == 0:
            continue
        total += len(part) / len(y) * abs(conf[part].mean() - correct[part].mean())
    return float(total)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, (test_path, valid_path) in MODELS.items():
        test = pd.read_parquet(test_path)
        valid = pd.read_parquet(valid_path)
        for config in sorted(test.config_id.unique()):
            t = test[test.config_id == config].reset_index(drop=True)
            v = valid[valid.config_id == config].reset_index(drop=True)
            if v.empty:
                continue
            PT = t[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(float)
            PC = t[["mnl_p_walk", "mnl_p_cycle", "mnl_p_pt", "mnl_p_car"]].to_numpy(float)
            y = t["true_choice"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
            conf = t["api_confidence"].astype(float).to_numpy()
            conf_v = v["api_confidence"].astype(float).to_numpy()
            zT = (PT.argmax(1) == y).astype(float)
            zC = (PC.argmax(1) == y).astype(float)

            tau = float(np.quantile(conf_v, 0.50))         # keep if conf >= tau at 50% coverage
            keep = conf >= tau
            gate = float(np.where(keep, zT, zC).mean())
            c = float(keep.mean())
            random_gate = float(c * zT.mean() + (1 - c) * zC.mean())
            fused = (0.5 * PT + 0.5 * PC).argmax(1)

            rows.append({
                "model": model,
                "config": LABELS.get(config.split("_", 1)[1], config),
                "config_id": config,
                "n": len(t),
                "typed_top1": float(zT.mean()),
                "mnl_top1": float(zC.mean()),
                "auroc_confidence": float(roc_auc_score(zT, conf)),
                "ece": ece(PT, y),
                "median_confidence": float(np.median(conf)),
                "gate_tau": tau,
                "gate_cov": c,
                "gate_top1": gate,
                "random_gate_top1": random_gate,
                "gate_minus_random_pp": (gate - random_gate) * 100,
                "fusion_top1": float((fused == y).mean()),
                "fusion_minus_mnl_pp": float((fused == y).mean() - zC.mean()) * 100,
            })

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "section6_prediction_table.csv", index=False)
    print(frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
