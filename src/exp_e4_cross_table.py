"""E4: cross-model, cross-representation, cross-dataset reliability table.

Descriptive only, built from cached probabilities.  For every cell it reports the
typed model's standalone accuracy, how well its uncertainty discriminates its own
errors and the conventional model's comparative advantage, the entropy gate's
excess over a matched random gate, and the equal-weight fusion's excess over MNL.
Cells share rows within a dataset, so no cell is an independent sample; the table
is a summary, not a set of independent experiments.

Usage:
    python3 src/exp_e4_cross_table.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reliability_common import (
    fit_alpha,
    fusion,
    gate_correct,
    load_lpmc_sets,
    load_swissmetro_sets,
    macro_f1_score,
    matched_random_accuracy,
    normalized_entropy,
    threshold,
    top1,
    traveller_folds,
)

OUT = Path("results/probability_fallback/additional")
COVERAGE = 0.50
BINS = 10


def ece(P: np.ndarray, y: np.ndarray, bins: int = BINS) -> float:
    """Expected calibration error with equal-frequency bins on the top probability."""
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    order = np.argsort(conf, kind="stable")
    parts = np.array_split(order, bins)
    total = 0.0
    for part in parts:
        if len(part) == 0:
            continue
        total += len(part) / len(y) * abs(conf[part].mean() - correct[part].mean())
    return float(total)


def metrics(PT: np.ndarray, PC: np.ndarray, y: np.ndarray) -> dict:
    zT = (PT.argmax(1) == y).astype(float)
    zC = (PC.argmax(1) == y).astype(float)
    advantage = ((zC == 1) & (zT == 0)).astype(int)
    u = normalized_entropy(PT)
    return {
        "n": len(y),
        "top1_typed": top1(PT, y),
        "top1_mnl": top1(PC, y),
        "macro_f1_typed": macro_f1_score(PT, y),
        "auroc_typed_error": float(roc_auc_score(1 - zT, u)) if np.unique(zT).size > 1 else np.nan,
        "auroc_mnl_advantage": float(roc_auc_score(advantage, u)) if np.unique(advantage).size > 1 else np.nan,
        "entropy_median": float(np.median(u)),
        "entropy_p10": float(np.quantile(u, 0.10)),
        "entropy_p90": float(np.quantile(u, 0.90)),
        "ece_typed": ece(PT, y),
        "ece_mnl": ece(PC, y),
        "disagreement": float((PT.argmax(1) != PC.argmax(1)).mean()),
        "zT": zT, "zC": zC,
    }


def crossfit_gate_and_fusion(PT, PC, y, groups, coverage: float = COVERAGE, splits: int = 5):
    folds = traveller_folds(groups, n_splits=splits)
    keep = np.zeros(len(y), dtype=bool)
    fused = np.zeros(len(y), dtype=int)
    for k in range(splits):
        train, test = folds != k, folds == k
        keep[test] = normalized_entropy(PT[test]) <= threshold(normalized_entropy(PT[train]), coverage)
        alpha = fit_alpha(PT[train], PC[train], y[train])
        fused[test] = fusion(PT[test], PC[test], alpha).argmax(1)
    zT, zC = (PT.argmax(1) == y).astype(float), (PC.argmax(1) == y).astype(float)
    gate = gate_correct(zT, zC, keep)
    random_mean, _, _ = matched_random_accuracy(zT, zC, float(keep.mean()))
    return {
        "realised_coverage": float(keep.mean()),
        "gate_minus_random": float(gate.mean() - random_mean),
        "fusion_tuned_minus_mnl": float((fused == y).mean() - zC.mean()),
        "fusion_equal_minus_mnl": float((fusion(PT, PC, 0.5).argmax(1) == y).mean() - zC.mean()),
    }


def calibrated_gate_and_fusion(PT, PC, y, PT_v, PC_v, y_v, coverage: float = COVERAGE):
    keep = normalized_entropy(PT) <= threshold(normalized_entropy(PT_v), coverage)
    alpha = fit_alpha(PT_v, PC_v, y_v)
    fused = fusion(PT, PC, alpha).argmax(1)
    zT, zC = (PT.argmax(1) == y).astype(float), (PC.argmax(1) == y).astype(float)
    gate = gate_correct(zT, zC, keep)
    random_mean, _, _ = matched_random_accuracy(zT, zC, float(keep.mean()))
    return {
        "realised_coverage": float(keep.mean()),
        "gate_minus_random": float(gate.mean() - random_mean),
        "fusion_tuned_minus_mnl": float((fused == y).mean() - zC.mean()),
        "fusion_equal_minus_mnl": float((fusion(PT, PC, 0.5).argmax(1) == y).mean() - zC.mean()),
        "alpha": alpha,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for model in ("Jev", "Decisions"):
        for ps in load_lpmc_sets(model):
            m = metrics(ps.PT, ps.PC, ps.y)
            extra = calibrated_gate_and_fusion(ps.PT, ps.PC, ps.y, ps.PT_valid, ps.PC_valid, ps.y_valid)
            rows.append({
                "dataset": "LPMC", "model": model, "config": ps.config, "order": "",
                **{k: v for k, v in m.items() if k not in ("zT", "zC")},
                "gate_minus_random": extra["gate_minus_random"],
                "fusion_tuned_minus_mnl": extra["fusion_tuned_minus_mnl"],
                "fusion_equal_minus_mnl": extra["fusion_equal_minus_mnl"],
                "realised_coverage": extra["realised_coverage"],
                "fusion_alpha": extra["alpha"],
            })
            print(f"  LPMC {model} {ps.config}: top1 {m['top1_typed']:.4f} gate+{extra['gate_minus_random']*100:.2f}pp "
                  f"fusion(tuned)+{extra['fusion_tuned_minus_mnl']*100:.2f}pp")

    for order in (0, 1, 2):
        for ps in load_swissmetro_sets("Jev", order=order):
            m = metrics(ps.PT, ps.PC, ps.y)
            extra = crossfit_gate_and_fusion(ps.PT, ps.PC, ps.y, ps.groups)
            rows.append({
                "dataset": "Swissmetro", "model": "Jev", "config": ps.config, "order": order,
                **{k: v for k, v in m.items() if k not in ("zT", "zC")},
                "gate_minus_random": extra["gate_minus_random"],
                "fusion_tuned_minus_mnl": extra["fusion_tuned_minus_mnl"],
                "fusion_equal_minus_mnl": extra["fusion_equal_minus_mnl"],
                "realised_coverage": extra["realised_coverage"],
                "fusion_alpha": np.nan,
            })
        for ps in load_swissmetro_sets("Decisions", order=order):
            m = metrics(ps.PT, ps.PC, ps.y)
            extra = crossfit_gate_and_fusion(ps.PT, ps.PC, ps.y, ps.groups)
            rows.append({
                "dataset": "Swissmetro", "model": "Decisions", "config": ps.config, "order": order,
                **{k: v for k, v in m.items() if k not in ("zT", "zC")},
                "gate_minus_random": extra["gate_minus_random"],
                "fusion_tuned_minus_mnl": extra["fusion_tuned_minus_mnl"],
                "fusion_equal_minus_mnl": extra["fusion_equal_minus_mnl"],
                "realised_coverage": extra["realised_coverage"],
                "fusion_alpha": np.nan,
            })
        print(f"  Swissmetro order {order}: {sum(1 for r in rows if r['dataset']=='Swissmetro' and r['order']==order)} cells")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "e4_cross_table.csv", index=False)
    cols = ["dataset", "model", "config", "order", "n", "top1_typed", "top1_mnl", "macro_f1_typed",
            "auroc_typed_error", "auroc_mnl_advantage", "gate_minus_random",
            "fusion_tuned_minus_mnl", "fusion_equal_minus_mnl",
            "ece_typed", "ece_mnl", "disagreement"]
    print(table[cols].round(4).to_string(index=False))
    print(f"\nwrote {OUT}/e4_cross_table.csv")


if __name__ == "__main__":
    main()
