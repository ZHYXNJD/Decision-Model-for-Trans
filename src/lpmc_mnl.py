"""Estimate a four-alternative multinomial logit baseline on LPMC.

Utility specification (generic coefficients, WALK as the reference mode)::

    U_walk  = beta_time * time_walk
    U_cycle = asc_cycle + beta_time * time_cycle
    U_pt    = asc_pt + beta_time * time_pt + beta_cost * cost_pt
              + beta_interchanges * pt_interchanges
    U_car   = asc_car + beta_time * time_car + beta_cost * cost_car
              + beta_traffic_percent * traffic_percent_car

All four modes are always available.  The model is estimated on train persons
only (travel_year <= 2013), then evaluated on valid (held-out persons from
2012-13) and test (all trips from travel_year >= 2014).

Usage:
    python3 src/lpmc_mnl.py
    python3 src/lpmc_mnl.py --bootstrap 1000 --out-dir results/lpmc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from build_tasks_lpmc import (
    MODES,
    SEED,
    add_splits,
    load_lpmc,
)

CLASSES = list(MODES)
PARAM_NAMES = [
    "asc_cycle",
    "asc_pt",
    "asc_car",
    "beta_time_min",
    "beta_cost_gbp",
    "beta_pt_interchanges",
    "beta_car_traffic_percent",
]
PROB_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return X with shape (n_rows, 4 alternatives, 7 parameters)."""
    n = len(df)
    time_min = np.column_stack(
        [
            60.0 * df["dur_walking"].to_numpy(dtype=float),
            60.0 * df["dur_cycling"].to_numpy(dtype=float),
            60.0
            * (
                df["dur_pt_access"].to_numpy(dtype=float)
                + df["dur_pt_rail"].to_numpy(dtype=float)
                + df["dur_pt_bus"].to_numpy(dtype=float)
                + df["dur_pt_int"].to_numpy(dtype=float)
            ),
            60.0 * df["dur_driving"].to_numpy(dtype=float),
        ]
    )
    cost_gbp = np.column_stack(
        [
            np.zeros(n),
            np.zeros(n),
            df["cost_transit"].to_numpy(dtype=float),
            df["cost_driving_fuel"].to_numpy(dtype=float)
            + df["cost_driving_ccharge"].to_numpy(dtype=float),
        ]
    )
    interchanges = np.zeros((n, len(CLASSES)))
    interchanges[:, CLASSES.index("PT")] = df["pt_interchanges"].to_numpy(
        dtype=float
    )
    traffic = np.zeros((n, len(CLASSES)))
    traffic[:, CLASSES.index("CAR")] = df["driving_traffic_percent"].to_numpy(
        dtype=float
    )

    X = np.zeros((n, len(CLASSES), len(PARAM_NAMES)))
    X[:, CLASSES.index("CYCLE"), PARAM_NAMES.index("asc_cycle")] = 1.0
    X[:, CLASSES.index("PT"), PARAM_NAMES.index("asc_pt")] = 1.0
    X[:, CLASSES.index("CAR"), PARAM_NAMES.index("asc_car")] = 1.0
    X[:, :, PARAM_NAMES.index("beta_time_min")] = time_min
    X[:, :, PARAM_NAMES.index("beta_cost_gbp")] = cost_gbp
    X[:, :, PARAM_NAMES.index("beta_pt_interchanges")] = interchanges
    X[:, :, PARAM_NAMES.index("beta_car_traffic_percent")] = traffic
    return X


def softmax_rows(utility: np.ndarray) -> np.ndarray:
    shifted = utility - utility.max(axis=1, keepdims=True)
    exp_u = np.exp(shifted)
    return exp_u / exp_u.sum(axis=1, keepdims=True)


def nll_and_grad(
    params: np.ndarray, X: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Stable mean NLL and its analytic gradient."""
    n = X.shape[0]
    utility = X @ params
    lse = logsumexp(utility, axis=1)
    nll = -float(np.mean(utility[np.arange(n), y] - lse))

    prob = np.exp(utility - lse[:, None])
    prob[np.arange(n), y] -= 1.0
    grad = np.einsum("im,imp->p", prob, X) / n
    return nll, grad


def predict_proba(params: np.ndarray, X: np.ndarray) -> np.ndarray:
    prob = softmax_rows(X @ params)
    return np.clip(prob, PROB_FLOOR, 1.0)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def estimate(
    train: pd.DataFrame,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    X = design_matrix(train)
    y = train["travel_mode"].to_numpy(dtype=int) - 1

    if x0 is None:
        x0 = np.array(
            [0.0, 0.0, 0.0, -0.05, -0.5, -0.2, -0.5], dtype=float
        )
    if x0.shape != (len(PARAM_NAMES),):
        raise ValueError("Bad initial parameter vector")

    result = minimize(
        nll_and_grad,
        x0,
        args=(X, y),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 2000,
            "maxls": 50,
            "ftol": 1e-13,
            "gtol": 1e-9,
        },
    )
    if not result.success:
        raise RuntimeError(f"MNL optimisation failed: {result.message}")
    params = np.asarray(result.x, dtype=float)
    gradient = np.asarray(result.jac, dtype=float)
    info = {
        "converged": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "n_function_evals": int(result.nfev),
        "nll_train": round(float(result.fun), 6),
        "gradient_norm": round(float(np.linalg.norm(gradient)), 10),
    }
    return params, info


def naive_std_errors(
    params: np.ndarray, X: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Naive (row-level, not cluster-robust) standard errors."""
    n = X.shape[0]
    prob = softmax_rows(X @ params)
    weighted_x = np.einsum("im,imp->ip", prob, X)
    outer = np.einsum("im,imp,imq->pq", prob, X, X)
    hessian = (outer - weighted_x.T @ weighted_x) / n
    cov = np.linalg.inv(hessian) / n
    return np.sqrt(np.diag(cov))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y: np.ndarray, prob: np.ndarray
) -> dict[str, Any]:
    n = len(y)
    pred = np.argmax(prob, axis=1)
    onehot = np.zeros_like(prob)
    onehot[np.arange(n), y] = 1.0

    correct = (pred == y).astype(float)
    p_label = np.clip(prob[np.arange(n), y], PROB_FLOOR, 1.0)
    nll = float(-np.mean(np.log(p_label)))
    brier = float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))

    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for k, cls in enumerate(CLASSES):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        f1_values.append(f1)
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(np.sum(y == k)),
            "predicted_count": int(np.sum(pred == k)),
        }

    observed = onehot.mean(axis=0)
    predicted = prob.mean(axis=0)
    shares = {
        cls: {
            "observed": round(float(observed[k]), 4),
            "predicted": round(float(predicted[k]), 4),
            "diff_pp": round(float(100.0 * (predicted[k] - observed[k])), 2),
        }
        for k, cls in enumerate(CLASSES)
    }

    return {
        "n": int(n),
        "top1": round(float(correct.mean()), 4),
        "macro_f1": round(float(np.mean(f1_values)), 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "share_mae": round(float(np.mean(np.abs(observed - predicted))), 4),
        "shares": shares,
        "per_class": per_class,
    }


def cluster_bootstrap_top1(
    person_ids: np.ndarray,
    correct: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Percentile CI for top-1 accuracy, resampling persons (clusters)."""
    persons, inverse = np.unique(person_ids, return_inverse=True)
    n_persons = len(persons)
    n_rows = len(correct)
    rng = np.random.default_rng(seed)
    rows = np.arange(n_rows)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.integers(0, n_persons, size=n_persons)
        counts = np.bincount(sampled, minlength=n_persons)
        rows_b = np.repeat(rows, counts[inverse])
        draws[b] = correct[rows_b].mean()

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return {
        "point": round(float(correct.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_boot": int(n_boot),
        "n_persons": int(n_persons),
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def evaluate_split(
    params: np.ndarray,
    part: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    X = design_matrix(part)
    y = part["travel_mode"].to_numpy(dtype=int) - 1
    prob = predict_proba(params, X)
    metrics = classification_metrics(y, prob)
    pred = np.argmax(prob, axis=1)
    correct = (pred == y).astype(float)
    metrics["bootstrap_top1"] = cluster_bootstrap_top1(
        part["person_id"].to_numpy(),
        correct,
        n_boot=n_boot,
        seed=seed,
    )

    predictions = pd.DataFrame(
        {
            "trip_id": part["trip_id"].to_numpy(dtype=int),
            "household_id": part["household_id"].to_numpy(dtype=int),
            "person_n": part["person_n"].to_numpy(dtype=int),
            "person_id": part["person_id"].to_numpy(),
            "split": part["split"].to_numpy(),
            "y_true": [CLASSES[k] for k in y],
            "y_pred_mnl": [CLASSES[k] for k in pred],
            "p_walk": prob[:, CLASSES.index("WALK")],
            "p_cycle": prob[:, CLASSES.index("CYCLE")],
            "p_pt": prob[:, CLASSES.index("PT")],
            "p_car": prob[:, CLASSES.index("CAR")],
        }
    )
    return metrics, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/lpmc.dat")
    parser.add_argument("--out-dir", default="results/lpmc")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = add_splits(load_lpmc(args.data), seed=args.seed)
    train = df.loc[df["split"] == "train"].reset_index(drop=True)
    valid = df.loc[df["split"] == "valid"].reset_index(drop=True)
    test = df.loc[df["split"] == "test"].reset_index(drop=True)

    print(
        f"train: {len(train)} rows / {train['person_id'].nunique()} persons; "
        f"valid: {len(valid)} / {valid['person_id'].nunique()}; "
        f"test: {len(test)} / {test['person_id'].nunique()}"
    )

    params, optim_info = estimate(train)
    X_train = design_matrix(train)
    y_train = train["travel_mode"].to_numpy(dtype=int) - 1
    se = naive_std_errors(params, X_train, y_train)

    coefficients = {
        name: round(float(value), 6) for name, value in zip(PARAM_NAMES, params)
    }
    std_errors = {
        name: round(float(value), 6) for name, value in zip(PARAM_NAMES, se)
    }

    results: dict[str, Any] = {
        "dataset": "lpmc",
        "model": "MNL",
        "estimated_on": "train (travel_year<=2013, 80% of persons)",
        "reference_alternative": "WALK",
        "classes": CLASSES,
        "utility": (
            "U_walk = beta_time*time; U_cycle = asc_cycle + beta_time*time; "
            "U_pt = asc_pt + beta_time*time + beta_cost*cost "
            "+ beta_pt_interchanges*interchanges; "
            "U_car = asc_car + beta_time*time + beta_cost*cost "
            "+ beta_car_traffic_percent*traffic_percent. "
            "Time in minutes, cost in GBP, traffic_percent as a fraction (0-1.25)."
        ),
        "n_params": len(PARAM_NAMES),
        "coefficients": coefficients,
        "std_errors_naive": std_errors,
        "std_errors_note": (
            "Naive row-level standard errors from the analytic Hessian; "
            "not cluster-robust over persons."
        ),
        "optimizer": optim_info,
        "sample": {
            "train": {
                "rows": int(len(train)),
                "persons": int(train["person_id"].nunique()),
            },
            "valid": {
                "rows": int(len(valid)),
                "persons": int(valid["person_id"].nunique()),
            },
            "test": {
                "rows": int(len(test)),
                "persons": int(test["person_id"].nunique()),
            },
        },
        "splits": {},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, part in (("valid", valid), ("test", test)):
        metrics, predictions = evaluate_split(
            params, part, n_boot=args.bootstrap, seed=args.seed
        )
        results["splits"][split_name] = metrics
        pred_path = out_dir / f"lpmc_mnl_{split_name}_predictions.csv"
        predictions.to_csv(pred_path, index=False)
        print(
            f"{split_name}: top1={metrics['top1']:.4f} "
            f"[{metrics['bootstrap_top1']['ci_low']:.4f}, "
            f"{metrics['bootstrap_top1']['ci_high']:.4f}], "
            f"macro_f1={metrics['macro_f1']:.4f}, nll={metrics['nll']:.4f}, "
            f"brier={metrics['brier']:.4f}, share_mae={metrics['share_mae']:.4f}"
        )
        print(f"  wrote {pred_path} ({len(predictions)} rows)")

    out_path = out_dir / "lpmc_mnl_metrics.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nCoefficients (reference = WALK):")
    for name in PARAM_NAMES:
        print(f"  {name:32s} {coefficients[name]: .6f}  (se {std_errors[name]:.6f})")
    print(f"\nOptimizer: {json.dumps(optim_info)}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
