"""E2: probability fusion versus hard gating on the same rows.

Protocol is fixed in the pre-registered design for E1-E4.  LPMC uses the 2012-13
calibration split for every fitted quantity and evaluates once on 2014-15;
Swissmetro has no cached typed validation split, so everything is fitted inside
traveller-grouped cross-fitting folds.

Usage:
    python3 src/exp_e2_fusion.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reliability_common import (  # noqa: E402
    ALPHAS,
    PredictionSet,
    apply_temperature,
    brier,
    fit_alpha,
    fit_temperature,
    fusion,
    gate_correct,
    holm,
    load_lpmc_sets,
    load_swissmetro_sets,
    macro_f1_score,
    matched_random_accuracy,
    nll,
    normalized_entropy,
    paired_cluster_ci,
    share_mae,
    threshold,
    top1,
    traveller_folds,
)

OUT = Path("results/probability_fallback/additional")
FIG = OUT / "figures"
COVERAGES = (0.25, 0.50, 0.75)
PRIMARY_COVERAGE = 0.50


def _record(dataset: str, model: str, config: str, method: str, coverage: float | None,
            top: float, macro: float, nll_value: float | None, brier_value: float | None,
            share: float, realised: float | None, n: int) -> dict:
    return {
        "dataset": dataset, "model": model, "config": config, "method": method,
        "coverage": coverage, "evaluated_coverage": realised, "n": n,
        "top1": top, "macro_f1": macro, "nll": nll_value, "brier": brier_value,
        "share_mae": share,
    }


def evaluate_lpmc(ps: PredictionSet) -> tuple[list[dict], dict]:
    """Fit everything on the calibration split, evaluate once on the evaluation period."""
    PT, PC, y, groups = ps.PT, ps.PC, ps.y, ps.groups
    PTv, PCv, yv = ps.PT_valid, ps.PC_valid, ps.y_valid
    k = PT.shape[1]
    rows = []

    def add(method: str, P: np.ndarray | None, correct: np.ndarray, coverage=None, realised=None,
            probabilistic: bool = True):
        pred = P.argmax(1) if P is not None else None
        rows.append(_record(
            ps.name, ps.model, ps.config, method, coverage,
            float(correct.mean()), macro_f1_score(P, y) if P is not None else float("nan"),
            nll(P, y) if (P is not None and probabilistic) else None,
            brier(P, y) if (P is not None and probabilistic) else None,
            share_mae(pred, y, k) if pred is not None else float("nan"),
            realised, len(y)))

    zT = (PT.argmax(1) == y).astype(float)
    zC = (PC.argmax(1) == y).astype(float)
    add("typed", PT, zT)
    add("mnl", PC, zC)

    alpha = fit_alpha(PTv, PCv, yv)
    add("fusion_equal", fusion(PT, PC, 0.5), (fusion(PT, PC, 0.5).argmax(1) == y).astype(float))
    add(f"fusion_tuned(a={alpha:.1f})", fusion(PT, PC, alpha),
        (fusion(PT, PC, alpha).argmax(1) == y).astype(float))

    T_t = fit_temperature(PTv, yv)
    T_c = fit_temperature(PCv, yv)
    PTc = apply_temperature(PT, T_t)
    PCc = apply_temperature(PC, T_c)
    alpha_c = fit_alpha(apply_temperature(PTv, T_t), apply_temperature(PCv, T_c), yv)
    add(f"fusion_equal_cal(T={T_t:.2f},{T_c:.2f})", fusion(PTc, PCc, 0.5),
        (fusion(PTc, PCc, 0.5).argmax(1) == y).astype(float))
    add(f"fusion_tuned_cal(a={alpha_c:.1f})", fusion(PTc, PCc, alpha_c),
        (fusion(PTc, PCc, alpha_c).argmax(1) == y).astype(float))

    u_test = normalized_entropy(PT)
    u_valid = normalized_entropy(PTv)
    gate_masks = {}
    for c in COVERAGES:
        tau = threshold(u_valid, c)
        keep = u_test <= tau
        gate_masks[c] = keep
        add(f"gate_entropy(c={c:.2f})", None, gate_correct(zT, zC, keep), coverage=c,
            realised=float(keep.mean()), probabilistic=False)
        random_mean, _, _ = matched_random_accuracy(zT, zC, float(keep.mean()))
        add(f"random(c={c:.2f})", None, np.full(len(y), random_mean), coverage=c,
            realised=float(keep.mean()), probabilistic=False)

    details = {"zT": zT, "zC": zC, "groups": groups, "alpha": alpha, "T_t": T_t, "T_c": T_c,
               "alpha_c": alpha_c, "gates": gate_masks, "u_test": u_test}
    return rows, details


def evaluate_crossfit(ps: PredictionSet, n_splits: int = 5) -> tuple[list[dict], dict]:
    """Swissmetro: fit threshold/alpha/temperature out of fold, predict within fold."""
    PT, PC, y, groups = ps.PT, ps.PC, ps.y, ps.groups
    k = PT.shape[1]
    folds = traveller_folds(groups, n_splits=n_splits)
    preds = {name: np.zeros(len(y), dtype=int) for name in
             ("fusion_equal", "fusion_tuned", "fusion_equal_cal", "fusion_tuned_cal")}
    gate_keep = {c: np.zeros(len(y), dtype=bool) for c in COVERAGES}
    for k_fold in range(n_splits):
        train = folds != k_fold
        test = folds == k_fold
        alpha = fit_alpha(PT[train], PC[train], y[train])
        T_t = fit_temperature(PT[train], y[train])
        T_c = fit_temperature(PC[train], y[train])
        alpha_c = fit_alpha(apply_temperature(PT[train], T_t), apply_temperature(PC[train], T_c), y[train])
        preds["fusion_equal"][test] = fusion(PT[test], PC[test], 0.5).argmax(1)
        preds["fusion_tuned"][test] = fusion(PT[test], PC[test], alpha).argmax(1)
        preds["fusion_equal_cal"][test] = fusion(apply_temperature(PT[test], T_t),
                                                 apply_temperature(PC[test], T_c), 0.5).argmax(1)
        preds["fusion_tuned_cal"][test] = fusion(apply_temperature(PT[test], T_t),
                                                 apply_temperature(PC[test], T_c), alpha_c).argmax(1)
        u_train, u_test = normalized_entropy(PT[train]), normalized_entropy(PT[test])
        for c in COVERAGES:
            gate_keep[c][test] = u_test <= threshold(u_train, c)

    rows = []
    zT = (PT.argmax(1) == y).astype(float)
    zC = (PC.argmax(1) == y).astype(float)
    rows.append(_record(ps.name, ps.model, ps.config, "typed", None, float(zT.mean()),
                        macro_f1_score(PT, y), nll(PT, y), brier(PT, y), share_mae(PT.argmax(1), y, k),
                        None, len(y)))
    rows.append(_record(ps.name, ps.model, ps.config, "mnl", None, float(zC.mean()),
                        macro_f1_score(PC, y), nll(PC, y), brier(PC, y), share_mae(PC.argmax(1), y, k),
                        None, len(y)))
    for name, pred in preds.items():
        correct = (pred == y).astype(float)
        rows.append(_record(ps.name, ps.model, ps.config, name, None, float(correct.mean()),
                            macro_f1_score(np.eye(k)[pred], y), None, None,
                            share_mae(pred, y, k), None, len(y)))
    for c in COVERAGES:
        keep = gate_keep[c]
        rows.append(_record(ps.name, ps.model, ps.config, f"gate_entropy(c={c:.2f})", c,
                            float(gate_correct(zT, zC, keep).mean()), float("nan"), None, None,
                            float("nan"), float(keep.mean()), len(y)))
        rnd, _, _ = matched_random_accuracy(zT, zC, float(keep.mean()))
        rows.append(_record(ps.name, ps.model, ps.config, f"random(c={c:.2f})", c, rnd,
                            float("nan"), None, None, float("nan"), float(keep.mean()), len(y)))
    return rows, {"zT": zT, "zC": zC, "groups": groups, "gates": gate_keep}


def _diff_ci(diff: np.ndarray, groups: np.ndarray) -> dict:
    mean, lo, hi, p = paired_cluster_ci(diff, groups)
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "p": p}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    lpmc_details: dict[tuple[str, str], dict] = {}

    for model in ("Jev", "Decisions"):
        for ps in load_lpmc_sets(model):
            rows, details = evaluate_lpmc(ps)
            all_rows.extend(rows)
            lpmc_details[(model, ps.config)] = details | {"PT": ps.PT, "PC": ps.PC, "y": ps.y}
            print(f"  LPMC {model} {ps.config}: n={len(ps.y)} done")

    for ps in load_swissmetro_sets("Jev", order=0) + load_swissmetro_sets("Decisions", order=0):
        rows, details = evaluate_crossfit(ps)
        all_rows.extend(rows)
        print(f"  Swissmetro {ps.model} {ps.config}: n={len(ps.y)} done")

    summary = pd.DataFrame(all_rows)
    summary.to_csv(OUT / "e2_summary.csv", index=False)

    # paired differences for the declared family plus descriptive companions
    tests = []
    def add_test(label: str, model: str, config: str, method_a: str, method_b: str, diff: np.ndarray, groups):
        stats = _diff_ci(diff, groups)
        tests.append({"family": label, "model": model, "config": config,
                      "comparison": f"{method_a} - {method_b}",
                      "mean": stats["mean"], "ci_low": stats["ci_low"], "ci_high": stats["ci_high"],
                      "p_bootstrap": stats["p"], "n": len(diff)})

    for (model, config), d in lpmc_details.items():
        PT, PC, y, groups = d["PT"], d["PC"], d["y"], d["groups"]
        zT, zC = d["zT"], d["zC"]
        correct = {
            "fusion_equal": (fusion(PT, PC, 0.5).argmax(1) == y).astype(float),
            "mnl": zC, "typed": zT,
        }
        add_test("primary" if config in ("jev_r0f1", "jev_r1f1", "jev_r2f1") else "exploratory",
                 model, config, "fusion_equal", "mnl", correct["fusion_equal"] - correct["mnl"], groups)
        add_test("exploratory", model, config, "fusion_equal", "typed",
                 correct["fusion_equal"] - correct["typed"], groups)
        for c in COVERAGES:
            keep = d["gates"][c]
            gate = gate_correct(zT, zC, keep)
            expected_random = keep.mean() * zT + (1 - keep.mean()) * zC
            add_test("primary" if (config == "jev_r0f1" and c == PRIMARY_COVERAGE) else "exploratory",
                     model, config, f"gate(c={c:.2f})", "expected_random",
                     gate - expected_random, groups)
            add_test("exploratory", model, config, "fusion_equal", f"gate(c={c:.2f})",
                     correct["fusion_equal"] - gate, groups)

    test_frame = pd.DataFrame(tests)
    primary_family = test_frame[(test_frame["family"] == "primary")
                                & (test_frame["comparison"].isin(
                                    ["fusion_equal - mnl", "gate(c=0.50) - expected_random"]))].copy()
    pvals = {f"{r.model}|{r.config}|{r.comparison}": max(r.p_bootstrap, 1e-12)
             for r in primary_family.itertuples()}
    adjusted = holm(pvals)
    test_frame["p_holm"] = np.nan
    for i, r in test_frame.iterrows():
        key = f"{r.model}|{r.config}|{r.comparison}"
        if key in adjusted:
            test_frame.loc[i, "p_holm"] = adjusted[key]["p_adjusted"]
    test_frame.to_csv(OUT / "e2_paired_tests.csv", index=False)

    # figure: accuracy against the fusion weight (descriptive)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for ax, model in zip(axes, ("Jev", "Decisions")):
        for cfg in ("r0f1", "r2f1"):
            key = (model, f"{model.lower()}_{cfg}" if model == "Jev" else f"decisions_{cfg}")
            if key not in lpmc_details:
                continue
            d = lpmc_details[key]
            accs = [(fusion(d["PT"], d["PC"], a).argmax(1) == d["y"]).mean() for a in ALPHAS]
            ax.plot(ALPHAS, accs, "o-", ms=3.5, lw=1.3, label=cfg.upper())
        ax.set_xlabel("fusion weight on the typed distribution, alpha")
        ax.set_ylabel("top-1 accuracy")
        ax.set_title(model, fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "e2_accuracy_vs_alpha.pdf", bbox_inches="tight")
    fig.savefig(FIG / "e2_accuracy_vs_alpha.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    print(summary[summary.dataset == "LPMC"].sort_values(["model", "config", "method"]).head(30).to_string(index=False))
    print(f"\nwrote {OUT}/e2_summary.csv, e2_paired_tests.csv, {FIG}/e2_accuracy_vs_alpha.pdf")


if __name__ == "__main__":
    main()
