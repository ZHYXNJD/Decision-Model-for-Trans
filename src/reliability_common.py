"""Shared utilities for the E1–E4 reliability experiments.

Everything here is offline: probabilities come from cached artifacts, and the only
"fitting" is on a calibration split (LPMC 2012-13) or on traveller-grouped
cross-fitting folds (Swissmetro).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

ROOT = Path("results/probability_fallback")
LPMC = {
    "Jev": (ROOT / "lpmc_test/predictions/predict_records.parquet",
            ROOT / "lpmc_valid/predictions/predict_records.parquet"),
    "Decisions": (ROOT / "lpmc_test_decisions/predictions/predict_records.parquet",
                  ROOT / "lpmc_valid_decisions/predictions/predict_records.parquet"),
}
LPMC_CLASSES = ["WALK", "CYCLE", "PT", "CAR"]
SWISS_CLASSES = ["TRAIN", "SWISSMETRO", "CAR"]
SEED = 20261120


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def top1(P: np.ndarray, y: np.ndarray) -> float:
    return float((P.argmax(1) == y).mean())


def macro_f1_score(P: np.ndarray, y: np.ndarray) -> float:
    return float(f1_score(y, P.argmax(1), average="macro"))


def nll(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


def brier(P: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.square(P - onehot).sum(1).mean())


def share_mae(pred: np.ndarray, y: np.ndarray, k: int) -> float:
    obs = np.bincount(y, minlength=k) / len(y)
    prd = np.bincount(pred, minlength=k) / len(pred)
    return float(np.abs(obs - prd).mean())


def accuracy_of(correct_flag: np.ndarray) -> float:
    return float(correct_flag.mean())


# ---------------------------------------------------------------------------
# temperature and fusion
# ---------------------------------------------------------------------------


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    Q = np.clip(P, 1e-12, 1.0) ** (1.0 / T)
    return Q / Q.sum(1, keepdims=True)


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    def objective(log_T: float) -> float:
        return nll(apply_temperature(P, float(np.exp(log_T))), y)

    result = minimize_scalar(objective, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(result.x))


def fusion(PT: np.ndarray, PC: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * PT + (1.0 - alpha) * PC


ALPHAS = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def fit_alpha(PT: np.ndarray, PC: np.ndarray, y: np.ndarray) -> float:
    """Fusion weight minimising calibration NLL; ties go to the smaller alpha."""
    scores = [nll(fusion(PT, PC, a), y) for a in ALPHAS]
    best = min(scores)
    candidates = [a for a, s in zip(ALPHAS, scores) if s <= best + 1e-6]
    return float(min(candidates))


# ---------------------------------------------------------------------------
# uncertainty scores
# ---------------------------------------------------------------------------


def normalized_entropy(P: np.ndarray) -> np.ndarray:
    nz = np.where(P > 0, P * np.log(np.clip(P, 1e-12, None)), 0.0)
    k = P.shape[1]
    out = -nz.sum(1) / np.log(k) if k > 1 else np.zeros(len(P))
    return np.clip(out, 0.0, 1.0)


def one_minus_max(P: np.ndarray) -> np.ndarray:
    return 1.0 - P.max(1)


def top_two_margin(P: np.ndarray) -> np.ndarray:
    s = np.sort(P, axis=1)
    return 1.0 - (s[:, -1] - s[:, -2])


SCORES: dict[str, Callable[[np.ndarray, dict], np.ndarray]] = {
    "entropy": lambda P, extra: normalized_entropy(P),
    "one_minus_max": lambda P, extra: one_minus_max(P),
    "margin": lambda P, extra: top_two_margin(P),
    "provider_confidence": lambda P, extra: -extra["confidence"],          # higher = keep
    "conventional_entropy": lambda P, extra: normalized_entropy(extra["PC"]),
    "relative_confidence": lambda P, extra: normalized_entropy(extra["PC"]) - normalized_entropy(P),
}


def threshold(scores: np.ndarray, coverage: float) -> float:
    if coverage <= 0:
        return float("-inf")
    if coverage >= 1:
        return float("inf")
    return float(np.quantile(scores, coverage, method="lower"))


# ---------------------------------------------------------------------------
# gating and comparison
# ---------------------------------------------------------------------------


def gate_correct(zT: np.ndarray, zC: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return np.where(keep, zT, zC)


def matched_random_accuracy(zT: np.ndarray, zC: np.ndarray, c: float, reps: int = 300, seed: int = SEED) -> tuple[float, float, float]:
    """Matched random gate: Bernoulli fallback at rate ``c``, ``reps`` repetitions."""
    rng = np.random.default_rng(seed)
    keep = rng.random((reps, len(zT))) < c
    values = np.where(keep, zT[None, :], zC[None, :]).mean(axis=1)
    return float(values.mean()), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_cluster_ci(diff: np.ndarray, groups: np.ndarray, reps: int = 2000, seed: int = SEED) -> tuple[float, float, float, float]:
    """Mean of a per-row difference with a traveller-cluster bootstrap interval.

    Resampling is done over travellers; per-group sums and counts are precomputed so
    each replicate costs O(number of travellers) rather than O(number of rows).
    Returns ``(mean, ci_low, ci_high, two_sided_p)``.
    """
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    n_groups = len(sums)
    values = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, n_groups, n_groups)
        values[i] = sums[pick].sum() / counts[pick].sum()
    lo, hi = np.percentile(values, [2.5, 97.5])
    p = 2.0 * min((values <= 0).mean(), (values >= 0).mean())
    return float(diff.mean()), float(lo), float(hi), float(min(1.0, max(p, 1.0 / reps)))


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm–Bonferroni adjustment over a declared family."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, previous = {}, 0.0
    for i, (name, p) in enumerate(items):
        adjusted = min(1.0, max(previous, (m - i) * p))
        previous = adjusted
        out[name] = {"p": p, "p_adjusted": adjusted, "reject": adjusted <= alpha}
    return out


# ---------------------------------------------------------------------------
# dataset loading
# ---------------------------------------------------------------------------


@dataclass
class PredictionSet:
    name: str
    model: str
    config: str
    PT: np.ndarray
    PC: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    confidence: np.ndarray
    PT_valid: np.ndarray
    PC_valid: np.ndarray
    y_valid: np.ndarray
    groups_valid: np.ndarray
    confidence_valid: np.ndarray


def _lpmc_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    PT = df[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
    PC = df[["mnl_p_walk", "mnl_p_cycle", "mnl_p_pt", "mnl_p_car"]].to_numpy(dtype=float)
    clean = np.isfinite(PT).all(1) & np.isfinite(PC).all(1)
    df = df[clean].reset_index(drop=True)
    PT, PC = PT[clean], PC[clean]
    y = np.array([LPMC_CLASSES.index(v) for v in df["true_choice"]])
    groups = df["traveler_id"].to_numpy()
    confidence = df["api_confidence"].to_numpy(dtype=float)
    return PT, PC, y, groups, confidence


def load_lpmc_sets(model: str) -> list[PredictionSet]:
    test_path, valid_path = LPMC[model]
    test = pd.read_parquet(test_path)
    valid = pd.read_parquet(valid_path)
    out = []
    for config in sorted(test["config_id"].unique()):
        t = test[test.config_id == config]
        v = valid[valid.config_id == config]
        common_test = set(t["observation_id"])
        common_valid = set(v["observation_id"])
        if not common_test or not common_valid:
            continue
        PT, PC, y, groups, conf = _lpmc_arrays(t)
        PTv, PCv, yv, gv, confv = _lpmc_arrays(v)
        out.append(PredictionSet("LPMC", model, config, PT, PC, y, groups, conf,
                                 PTv, PCv, yv, gv, confv))
    return out


def load_swissmetro_sets(model: str = "Jev", order: int = 0) -> list[PredictionSet]:
    """Swissmetro has no cached typed validation split, so calibration uses
    traveller-grouped cross-fitting: the 'valid' arrays returned here are the same
    rows, and callers must use ``crossfit`` below instead of an independent split.
    """
    mnl = pd.read_csv("data/processed/swissmetro_output/pilot_mnl_test_predictions.csv")
    label_idx = {"TRAIN": 0, "SWISSMETRO": 1, "CAR": 2}
    if model == "Jev":
        pred = pd.read_csv(Path(f"results/predict_full_order{order}") / "predictions.csv")
    else:
        pred = pd.read_csv(Path(f"results/predict_llm_gpt6lunadecisions_r2f1f2_o{order}.json") / "predictions.csv")
    pred["row_id"] = pred["request_id"].str.extract(r"_r(\d+)_o\d+$").astype(int)
    out = []
    for config in sorted(pred["qid"].unique()):
        p = pred[pred.qid == config].copy()
        merged = mnl.merge(p, on="row_id", how="inner", suffixes=("_mnl", ""))
        if merged.empty:
            continue
        PT = merged[["p_TRAIN", "p_SWISSMETRO", "p_CAR"]].to_numpy(dtype=float)
        PC = merged[["p_train", "p_swissmetro", "p_car"]].to_numpy(dtype=float)
        y = np.array([label_idx[v] for v in merged["label"]])
        groups = merged["ID"].to_numpy()
        confidence = merged.get("api_confidence")
        conf = confidence.to_numpy(dtype=float) if confidence is not None else np.full(len(merged), np.nan)
        out.append(PredictionSet("Swissmetro", model, config, PT, PC, y, groups, conf,
                                 PT, PC, y, groups, conf))
    return out


def traveller_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    assign = {g: i % n_splits for i, g in enumerate(order)}
    return np.array([assign[g] for g in groups])
