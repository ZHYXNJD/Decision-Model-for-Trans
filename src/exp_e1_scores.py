"""E1: uncertainty-score ablation for the fallback gate.

Every rule uses the same rows and the same protocol as E2: thresholds are the
empirical coverage quantiles on the calibration split (LPMC 2012-13) or on
traveller-grouped cross-fitting folds (Swissmetro).  No rule is selected on the
evaluation period.

Usage:
    python3 src/exp_e1_scores.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from reliability_common import (  # noqa: E402
    SCORES,
    gate_correct,
    load_lpmc_sets,
    load_swissmetro_sets,
    paired_cluster_ci,
    threshold,
    traveller_folds,
)

OUT = Path("results/probability_fallback/additional")
FIG = OUT / "figures"
COVERAGES = (0.25, 0.50, 0.75)
CURVE = tuple(np.round(np.arange(0.1, 0.91, 0.1), 2))
PRIMARY = 0.50


def _extra(ps) -> dict:
    return {"confidence": ps.confidence, "PC": ps.PC}


def _extra_valid(ps) -> dict:
    return {"confidence": ps.confidence_valid, "PC": ps.PC_valid}


def score_calibration(ps) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(score on evaluation rows, score on calibration rows) for each rule."""
    ev, ca = _extra(ps), _extra_valid(ps)
    out = {}
    for name, fn in SCORES.items():
        s_ev = fn(ps.PT, ev)
        s_ca = fn(ps.PT_valid, ca)
        if not np.all(np.isfinite(s_ev)) or not np.all(np.isfinite(s_ca)):
            continue
        out[name] = (s_ev, s_ca)
    return out


def evaluate_lpmc(ps) -> tuple[list[dict], list[dict], dict]:
    zT = (ps.PT.argmax(1) == ps.y).astype(float)
    zC = (ps.PC.argmax(1) == ps.y).astype(float)
    scores = score_calibration(ps)
    rows, comparisons = [], []
    entropy_keep = None
    for name, (s_ev, s_ca) in scores.items():
        for c in CURVE:
            keep = s_ev <= threshold(s_ca, c)
            acc = float(gate_correct(zT, zC, keep).mean())
            rows.append({"dataset": ps.name, "model": ps.model, "config": ps.config, "score": name,
                         "coverage": c, "realised_coverage": float(keep.mean()), "accuracy": acc,
                         "n": len(ps.y)})
            if abs(c - PRIMARY) < 1e-9:
                if name == "entropy":
                    entropy_keep = keep
                # AUROC of the score for the two events of interest
                auroc_error = roc_auc_score(1 - zT, s_ev) if 0 < zT.min() < 1 else np.nan
                advantage = ((zC == 1) & (zT == 0)).astype(int)
                auroc_adv = roc_auc_score(advantage, s_ev) if 0 < advantage.min() < 1 else np.nan
                rows[-1]["auroc_typed_error"] = auroc_error
                rows[-1]["auroc_mnl_advantage"] = auroc_adv
    if entropy_keep is not None:
        ent = gate_correct(zT, zC, entropy_keep)
        for name, (s_ev, s_ca) in scores.items():
            if name == "entropy":
                continue
            keep = s_ev <= threshold(s_ca, PRIMARY)
            diff = gate_correct(zT, zC, keep) - ent
            mean, lo, hi, p = paired_cluster_ci(diff, ps.groups)
            comparisons.append({"dataset": ps.name, "model": ps.model, "config": ps.config,
                                "score": name, "vs": "entropy", "mean_diff": mean,
                                "ci_low": lo, "ci_high": hi, "p_bootstrap": p, "n": len(ps.y)})
    return rows, comparisons, {"zT": zT, "zC": zC, "scores": scores, "groups": ps.groups}


def evaluate_crossfit(ps, n_splits: int = 5) -> tuple[list[dict], list[dict]]:
    zT = (ps.PT.argmax(1) == ps.y).astype(float)
    zC = (ps.PC.argmax(1) == ps.y).astype(float)
    folds = traveller_folds(ps.groups, n_splits=n_splits)
    scores_ev = {}
    for name, fn in SCORES.items():
        s = fn(ps.PT, _extra(ps))
        if np.all(np.isfinite(s)):
            scores_ev[name] = s
    rows, comparisons = [], []
    keep_all = {}
    for name, s in scores_ev.items():
        keep = np.zeros(len(s), dtype=bool)
        for k in range(n_splits):
            train, test = folds != k, folds == k
            keep[test] = s[test] <= threshold(s[train], PRIMARY)
        keep_all[name] = keep
        rows.append({"dataset": ps.name, "model": ps.model, "config": ps.config, "score": name,
                     "coverage": PRIMARY, "realised_coverage": float(keep.mean()),
                     "accuracy": float(gate_correct(zT, zC, keep).mean()), "n": len(s)})
    if "entropy" in keep_all:
        ent = gate_correct(zT, zC, keep_all["entropy"])
        for name, keep in keep_all.items():
            if name == "entropy":
                continue
            mean, lo, hi, p = paired_cluster_ci(gate_correct(zT, zC, keep) - ent, ps.groups)
            comparisons.append({"dataset": ps.name, "model": ps.model, "config": ps.config,
                                "score": name, "vs": "entropy", "mean_diff": mean,
                                "ci_low": lo, "ci_high": hi, "p_bootstrap": p, "n": len(ps.y)})
    return rows, comparisons


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, comparisons = [], []
    for model in ("Jev", "Decisions"):
        for ps in load_lpmc_sets(model):
            r, c, details = evaluate_lpmc(ps)
            rows += r
            comparisons += c
            print(f"  LPMC {model} {ps.config}: {len(details['scores'])} scores")
    for ps in load_swissmetro_sets("Jev", order=0):
        r, c = evaluate_crossfit(ps)
        rows += r
        comparisons += c

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "e1_summary.csv", index=False)
    comp = pd.DataFrame(comparisons)
    comp.to_csv(OUT / "e1_score_comparison.csv", index=False)

    # figure: accuracy against coverage for each score, Jev R0F1
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    sub = summary[(summary.dataset == "LPMC") & (summary.config == "jev_r0f1")]
    for name, group in sub.groupby("score"):
        ax.plot(group.coverage, group.accuracy, "o-", ms=3.5, lw=1.2, label=name)
    ax.set_xlabel("target coverage")
    ax.set_ylabel("top-1 accuracy of the gated prediction")
    ax.legend(fontsize=6.5, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "e1_scores_coverage.pdf", bbox_inches="tight")
    fig.savefig(FIG / "e1_scores_coverage.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    print("\nAt c=0.50 (LPMC):")
    print(summary[(summary.coverage == PRIMARY)][
        ["model", "config", "score", "accuracy", "auroc_typed_error", "auroc_mnl_advantage"]
    ].round(4).to_string(index=False))
    print("\nPaired difference versus the entropy gate at c=0.50 (LPMC):")
    print(comp[(comp.dataset == "LPMC")][["model", "config", "score", "mean_diff", "ci_low", "ci_high", "p_bootstrap"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
