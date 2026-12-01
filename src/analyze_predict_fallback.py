"""Predict-side reliability analysis (spec P1/P2) on cached typed-model output.

Answers two questions without any API calls:

* P1 - does the returned probability vector discriminate reliable from
  unreliable predictions, and (more importantly) does it identify cases where
  the conventional MNL has a *comparative advantage*?
* P2 - at a fixed typed-retention coverage, does an entropy gate beat a matched
  random gate?

Primary configuration is R2F1 (observed-choice framing) on Jev; R0F1 and R2F3
are reported as sensitivity, and GPT Decisions is added when its cache exists.

Design decisions that are easy to get wrong (see results/probability_fallback/audit.md):

* ``CHOICE`` in the MNL file is 1-based; the join to typed rows is by Biogeme
  ``row_id`` (not by the pipeline's ``person_id``).
* K is not constant (``car_av=0`` rows have two options), so the entropy
  denominator is ``log(n_options)`` for that row.
* Coverage thresholds are cross-fitted by traveler (5 folds).  No threshold is
  ever fitted on the fold it is evaluated on, so no test label leaks into the
  gate.  This is a deliberate substitute for a separate validation split (no
  typed validation predictions are cached).

Usage:
    python3 src/analyze_predict_fallback.py \
        --jev-dir results/predict_full_order2 \
        --decisions-dir results/predict_llm_gpt6lunadecisions_r2f1f2_o2.json \
        --out results/probability_fallback
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import os
import tempfile

# The default mpl config dir is not writable in this sandbox.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probability_gate import (  # noqa: E402
    ProbabilityError,
    coverage_at,
    normalized_entropy,
    one_minus_pmax,
    threshold_for_coverage,
    validate_probabilities,
)

CLASSES = ["TRAIN", "SWISSMETRO", "CAR"]
LPMC_CLASSES = ["WALK", "CYCLE", "PT", "CAR"]
MNL_PATH = Path("data/processed/swissmetro_output/pilot_mnl_test_predictions.csv")
LPMC_PATHS = {
    "test": {
        "main": (
            Path("tasks/lpmc_test_bundle_main.jsonl"),
            Path("runs/lpmc_test_main/responses.jsonl"),
            Path("results/lpmc/lpmc_mnl_test_predictions.csv"),
        ),
        "extra": (
            Path("tasks/lpmc_test_bundle_extra.jsonl"),
            Path("runs/lpmc_test_extra/responses.jsonl"),
            Path("results/lpmc/lpmc_mnl_test_predictions.csv"),
        ),
    },
    "valid": {
        "main": (
            Path("tasks/lpmc_valid_bundle.jsonl"),
            Path("runs/lpmc_valid/responses.jsonl"),
            Path("results/lpmc/lpmc_mnl_valid_predictions.csv"),
        ),
        "extra": (
            Path("tasks/lpmc_valid_bundle.jsonl"),
            Path("runs/lpmc_valid/responses.jsonl"),
            Path("results/lpmc/lpmc_mnl_valid_predictions.csv"),
        ),
    },
}
MAIN_QIDS = ("r0_raw_f1", "r2_relative_f1")
EXTRA_QIDS = ("r1_struct_f1", "r2_relative_f3")
DEFAULT_COVERAGES = (0.0, 0.25, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------------------
# Loading and record construction
# ---------------------------------------------------------------------------


def load_confidence(runs_glob: str = "runs/*/responses.jsonl") -> dict[tuple[str, str], float]:
    """(request_id, qid) -> API-declared confidence, from raw responses."""
    conf: dict[tuple[str, str], float] = {}
    for path in sorted(Path(".").glob(runs_glob)):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("status") != "ok":
                    continue
                for qid, answer in (row.get("answers") or {}).items():
                    if isinstance(answer, dict) and "confidence" in answer:
                        conf[(row["request_id"], qid)] = answer["confidence"]
    return conf


def load_mnl(path: Path = MNL_PATH) -> pd.DataFrame:
    mnl = pd.read_csv(path)
    if not {"row_id", "ID", "CHOICE", "p_train", "p_swissmetro", "p_car"} <= set(mnl.columns):
        raise SystemExit(f"{path} does not look like the MNL test-prediction file")
    # Biogeme codes the chosen alternative 1..3; convert to 0-based index.
    mnl["y"] = mnl["CHOICE"].astype(int) - 1
    mnl["mnl_choice_idx"] = mnl[["p_train", "p_swissmetro", "p_car"]].to_numpy().argmax(1)
    if not np.all((mnl["y"] >= 0) & (mnl["y"] <= 2)):
        raise SystemExit("MNL CHOICE outside expected 1..3 coding")
    return mnl


def build_records(
    predictions: pd.DataFrame,
    mnl: pd.DataFrame,
    confidence: dict[tuple[str, str], float],
    *,
    qid: str,
    model: str,
    representation: str,
    framing: str,
    order: int,
) -> pd.DataFrame:
    sub = predictions[predictions["qid"] == qid].copy()
    if sub.empty:
        raise SystemExit(f"no cached predictions for qid={qid}")
    sub["row_id"] = sub["request_id"].str.extract(r"_r(\d+)_o\d+$").astype(int)
    if sub["row_id"].duplicated().any():
        raise SystemExit(f"{qid}: duplicated row ids in cached predictions")

    merged = mnl.merge(
        sub[["row_id", "request_id", "label", "choice", "n_options", "p_TRAIN", "p_SWISSMETRO", "p_CAR"]],
        on="row_id",
        how="left",
        validate="one_to_one",
    )
    if merged["request_id"].isna().any():
        missing = int(merged["request_id"].isna().sum())
        raise SystemExit(f"{qid}: {missing}/{len(merged)} MNL rows have no typed prediction")

    label_idx = merged["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if not np.array_equal(label_idx, merged["y"].to_numpy()):
        raise SystemExit(f"{qid}: typed label and MNL CHOICE disagree on some rows")

    records: list[dict[str, Any]] = []
    parse_failures = 0
    for row in merged.itertuples(index=False):
        options = CLASSES[: int(row.n_options)] if int(row.n_options) in (2, 3) else CLASSES
        probs_full = {
            "TRAIN": float(row.p_TRAIN),
            "SWISSMETRO": float(row.p_SWISSMETRO),
            "CAR": float(row.p_CAR),
        }
        try:
            validate_probabilities(probs_full, CLASSES, tolerance=1e-4, name=f"row {row.row_id}")
            probs_available = {k: probs_full[k] for k in options}
            u_ent = normalized_entropy(probs_available)
            u_pmax = one_minus_pmax(probs_available)
            argmax = max(probs_available, key=probs_available.get)
            status = "ok"
        except ProbabilityError:
            parse_failures += 1
            u_ent = math.nan
            u_pmax = math.nan
            argmax = row.choice
            status = "invalid_probabilities"

        typed_idx = CLASSES.index(row.choice) if row.choice in CLASSES else -1
        mnl_idx = int(row.mnl_choice_idx)
        typed_ok = int(typed_idx == int(row.y))
        mnl_ok = int(mnl_idx == int(row.y))
        records.append(
            {
                "observation_id": int(row.row_id),
                "traveler_id": int(row.ID),
                "dataset_split": "test",
                "model": model,
                "model_version": "jev-1.14.0" if model == "jev" else "decisions",
                "representation_id": representation,
                "criteria_order": order,
                "qid": qid,
                "framing": framing,
                "true_choice": CLASSES[int(row.y)],
                "typed_choice_issued": row.choice,
                "typed_choice_argmax": argmax,
                "p_train": probs_full["TRAIN"],
                "p_swissmetro": probs_full["SWISSMETRO"],
                "p_car": probs_full["CAR"],
                "n_options": int(row.n_options),
                "api_confidence": confidence.get((row.request_id, qid), math.nan),
                "uncertainty_entropy": u_ent,
                "uncertainty_one_minus_pmax": u_pmax,
                "mnl_choice": CLASSES[mnl_idx],
                "mnl_p_train": float(row.p_train),
                "mnl_p_swissmetro": float(row.p_swissmetro),
                "mnl_p_car": float(row.p_car),
                "typed_error": 1 - typed_ok,
                "mnl_error": 1 - mnl_ok,
                "delta_error": (1 - typed_ok) - (1 - mnl_ok),
                "parse_status": status,
            }
        )
    df = pd.DataFrame(records)
    if parse_failures:
        print(f"  [{qid}] WARNING: {parse_failures} rows failed probability validation")
    if (df["typed_choice_issued"] != df["typed_choice_argmax"]).any():
        n = int((df["typed_choice_issued"] != df["typed_choice_argmax"]).sum())
        print(f"  [{qid}] NOTE: issued choice differs from argmax on {n} rows (logged, not overwritten)")
    return df


def lpmc_responses_path(split: str, key: str, tag: str) -> Path:
    """Run directory of a given typed model for one LPMC split.

    The test split keeps main and extra bundles in separate directories, while the
    valid split stores all four questions in one file; string replacement on the
    base path therefore does not generalise, so the names are built explicitly.
    """
    if split == "test":
        return Path(f"runs/lpmc_test_{key}{tag}/responses.jsonl")
    return Path(f"runs/lpmc_valid{tag}/responses.jsonl")


def build_records_lpmc(
    tasks_path: Path,
    responses_path: Path,
    mnl: pd.DataFrame,
    *,
    qid: str,
    model: str,
    representation: str,
    framing: str,
    order: int = 0,
) -> pd.DataFrame:
    """Build the same record schema from LPMC task/response files.

    LPMC has no ``predictions.csv`` intermediate: tasks carry the label and
    responses carry the probability vector, so the join is direct.
    """
    task_meta: dict[str, dict[str, Any]] = {}
    with tasks_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            task_meta[task["request_id"]] = task["meta"]

    mnl_idx = mnl.set_index("trip_id")
    rows: list[dict[str, Any]] = []
    parse_failures = 0
    with responses_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            response = json.loads(line)
            if response.get("status") != "ok":
                continue
            meta = task_meta.get(response["request_id"])
            if meta is None:
                continue
            answer = (response.get("answers") or {}).get(qid)
            if not answer:
                continue
            trip_id = int(meta["source_trip_id"])
            if trip_id not in mnl_idx.index:
                continue
            mnl_row = mnl_idx.loc[trip_id]
            probs = {cls: float(answer["probabilities"].get(cls, 0.0)) for cls in LPMC_CLASSES}
            y_idx = LPMC_CLASSES.index(str(meta["label"]))
            typed_label = answer.get("choice")
            try:
                validate_probabilities(probs, LPMC_CLASSES, tolerance=1e-4, name=f"trip {trip_id}")
                u_ent = normalized_entropy(probs, LPMC_CLASSES)
                u_pmax = one_minus_pmax(probs, LPMC_CLASSES)
                status = "ok"
            except ProbabilityError:
                parse_failures += 1
                u_ent = math.nan
                u_pmax = math.nan
                status = "invalid_probabilities"
            if typed_label not in LPMC_CLASSES:
                typed_label = max(probs, key=probs.get)
            typed_idx = LPMC_CLASSES.index(typed_label)
            mnl_lbl = str(mnl_row["y_pred_mnl"])
            mnl_y = LPMC_CLASSES.index(mnl_lbl)
            typed_ok = int(typed_idx == y_idx)
            mnl_ok = int(mnl_y == y_idx)
            rows.append(
                {
                    "observation_id": trip_id,
                    "traveler_id": str(meta["person_id"]),
                    "dataset_split": str(meta["split"]),
                    "model": model,
                    "model_version": "jev-1.14.0" if model == "jev" else "decisions",
                    "representation_id": representation,
                    "criteria_order": order,
                    "qid": qid,
                    "framing": framing,
                    "true_choice": LPMC_CLASSES[y_idx],
                    "typed_choice_issued": typed_label,
                    "typed_choice_argmax": max(probs, key=probs.get),
                    "n_options": len(LPMC_CLASSES),
                    "api_confidence": answer.get("confidence", math.nan),
                    "uncertainty_entropy": u_ent,
                    "uncertainty_one_minus_pmax": u_pmax,
                    "mnl_choice": mnl_lbl,
                    "mnl_p_car": float(mnl_row["p_car"]),
                    "typed_error": 1 - typed_ok,
                    "mnl_error": 1 - mnl_ok,
                    "delta_error": (1 - typed_ok) - (1 - mnl_ok),
                    "parse_status": status,
                    # full four-class vectors, named by class (no Swissmetro aliases)
                    "p_walk": probs["WALK"],
                    "p_cycle": probs["CYCLE"],
                    "p_pt": probs["PT"],
                    "p_car": probs["CAR"],
                    "mnl_p_walk": float(mnl_row["p_walk"]),
                    "mnl_p_cycle": float(mnl_row["p_cycle"]),
                    "mnl_p_pt": float(mnl_row["p_pt"]),
                }
            )
    if not rows:
        raise SystemExit(f"no usable responses for qid={qid} in {responses_path}")
    if parse_failures:
        print(f"  [{qid}] WARNING: {parse_failures} rows failed probability validation")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# P1: discrimination and comparative advantage
# ---------------------------------------------------------------------------


def _cluster_bootstrap_auc(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, *, n_boot: int = 500, seed: int = 0
) -> tuple[float, float] | None:
    if len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    values: list[float] = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(roc_auc_score(y[idx], score[idx]))
    if len(values) < 20:
        return None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def reliability_bins(df: pd.DataFrame, *, n_bins: int = 5, n_boot: int = 400) -> pd.DataFrame:
    """Equal-frequency bins, tie-safe through a rank-based assignment."""
    d = df.sort_values("uncertainty_entropy", kind="stable").reset_index(drop=True)
    ranks = np.arange(len(d))
    d["bin"] = np.minimum((ranks * n_bins) // len(d), n_bins - 1)
    rows = []
    rng = np.random.default_rng(0)
    for b, g in d.groupby("bin"):
        delta = g["delta_error"].to_numpy(dtype=float)
        groups = g["traveler_id"].to_numpy()
        uniq = np.unique(groups)
        index = {x: np.flatnonzero(groups == x) for x in uniq}
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([index[x] for x in pick])
            boots.append(delta[idx].mean())
        rows.append(
            {
                "bin": int(b),
                "n": int(len(g)),
                "uncertainty_mean": float(g["uncertainty_entropy"].mean()),
                "uncertainty_min": float(g["uncertainty_entropy"].min()),
                "uncertainty_max": float(g["uncertainty_entropy"].max()),
                "typed_accuracy": float(1 - g["typed_error"].mean()),
                "mnl_accuracy": float(1 - g["mnl_error"].mean()),
                "mean_delta": float(delta.mean()),
                "delta_ci_low": float(np.percentile(boots, 2.5)),
                "delta_ci_high": float(np.percentile(boots, 97.5)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# P2: selective fallback
# ---------------------------------------------------------------------------


def person_folds(traveler_ids: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    uniq = np.unique(traveler_ids)
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    fold_of = {t: i % n_splits for i, t in enumerate(order)}
    return np.array([fold_of[t] for t in traveler_ids])


def crossfit_gate(df: pd.DataFrame, coverage: float, *, n_splits: int = 5, seed: int = 42) -> tuple[np.ndarray, list[float]]:
    """Return (keep_typed mask, per-fold thresholds); thresholds never see their own fold."""
    u = df["uncertainty_entropy"].to_numpy(dtype=float)
    folds = person_folds(df["traveler_id"].to_numpy(), n_splits=n_splits, seed=seed)
    keep = np.zeros(len(df), dtype=bool)
    thresholds: list[float] = []
    for k in range(n_splits):
        train = folds != k
        test = folds == k
        tau = threshold_for_coverage(u[train], coverage)
        thresholds.append(tau)
        keep[test] = u[test] <= tau
    return keep, thresholds


def hybrid_accuracy(df: pd.DataFrame, keep: np.ndarray) -> tuple[float, float]:
    typed_correct = (df["typed_error"].to_numpy() == 0)
    mnl_correct = (df["mnl_error"].to_numpy() == 0)
    correct = np.where(keep, typed_correct, mnl_correct)
    typed_label = df["typed_choice_issued"].to_numpy()
    mnl_label = df["mnl_choice"].to_numpy()
    pred = np.where(keep, typed_label, mnl_label)
    return float(correct.mean()), float(f1_score(df["true_choice"], pred, average="macro"))


def paired_gain(df: pd.DataFrame, keep: np.ndarray, *, n_boot: int = 1000, seed: int = 3) -> dict[str, float]:
    """Entropy gate minus expected matched-random gate, person-cluster bootstrap CI."""
    typed_correct = (df["typed_error"].to_numpy() == 0).astype(float)
    mnl_correct = (df["mnl_error"].to_numpy() == 0).astype(float)
    c = float(keep.mean())
    gate = np.where(keep, typed_correct, mnl_correct)
    expected_random = c * typed_correct + (1 - c) * mnl_correct
    diff = gate - expected_random
    groups = df["traveler_id"].to_numpy()
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        boots.append(diff[idx].mean())
    return {
        "gain": float(diff.mean()),
        "gain_ci_low": float(np.percentile(boots, 2.5)),
        "gain_ci_high": float(np.percentile(boots, 97.5)),
        "realized_coverage": c,
    }


def random_band(df: pd.DataFrame, fallback_rate: float, *, n_rep: int = 300, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    typed_correct = (df["typed_error"].to_numpy() == 0).astype(float)
    mnl_correct = (df["mnl_error"].to_numpy() == 0).astype(float)
    accs = []
    for _ in range(n_rep):
        keep = rng.random(len(df)) >= fallback_rate
        accs.append(float(np.where(keep, typed_correct, mnl_correct).mean()))
    return np.array(accs)


def oracle_accuracy(df: pd.DataFrame) -> float:
    """Deployable-free upper bound: keep typed when typed is right, else MNL."""
    typed_correct = (df["typed_error"].to_numpy() == 0)
    mnl_correct = (df["mnl_error"].to_numpy() == 0)
    return float(np.where(typed_correct, typed_correct, mnl_correct).mean())


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


@dataclass
class Config:
    config_id: str
    model: str
    qid: str
    representation: str
    framing: str


def analyse_config(
    df: pd.DataFrame,
    cfg: Config,
    coverages: tuple[float, ...],
    frozen: dict[float, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    typed_acc = float(1 - df["typed_error"].mean())
    mnl_acc = float(1 - df["mnl_error"].mean())
    disagreement = float((df["typed_choice_issued"] != df["mnl_choice"]).mean())
    mask = df["typed_choice_issued"] != df["mnl_choice"]
    agree = df.loc[mask]
    n_uniq = int(df["traveler_id"].nunique())

    auroc = float(roc_auc_score(df["typed_error"], df["uncertainty_entropy"])) if df["typed_error"].nunique() > 1 else math.nan
    auroc_ci = _cluster_bootstrap_auc(
        df["typed_error"].to_numpy(), df["uncertainty_entropy"].to_numpy(), df["traveler_id"].to_numpy()
    )
    event_adv = ((df["mnl_error"] == 0) & (df["typed_error"] == 1)).astype(int)
    auroc_adv = float(roc_auc_score(event_adv, df["uncertainty_entropy"])) if event_adv.nunique() > 1 else math.nan
    auroc_adv_ci = _cluster_bootstrap_auc(
        event_adv.to_numpy(), df["uncertainty_entropy"].to_numpy(), df["traveler_id"].to_numpy()
    )

    rows = []
    for c in coverages:
        if c <= 0.0:
            keep = np.zeros(len(df), dtype=bool)
            thresholds = [float("-inf")]
        elif c >= 1.0:
            keep = np.ones(len(df), dtype=bool)
            thresholds = [float("inf")]
        elif frozen is not None and float(c) in frozen:
            # Frozen on the validation split: no test information involved.
            tau = float(frozen[float(c)])
            keep = df["uncertainty_entropy"].to_numpy(dtype=float) <= tau
            thresholds = [tau]
        else:
            keep, thresholds = crossfit_gate(df, c)
        acc, macro_f1 = hybrid_accuracy(df, keep)
        realized = float(keep.mean())
        rand = random_band(df, 1.0 - realized)
        gain = paired_gain(df, keep)
        rows.append(
            {
                "config_id": cfg.config_id,
                "model": cfg.model,
                "qid": cfg.qid,
                "representation_id": cfg.representation,
                "framing": cfg.framing,
                "coverage_target": c,
                "realized_coverage": realized,
                "threshold_min": float(min(thresholds)),
                "threshold_max": float(max(thresholds)),
                "accuracy": acc,
                "macro_f1": macro_f1,
                "fallback_fraction": 1.0 - realized,
                "random_mean": float(rand.mean()),
                "random_p025": float(np.percentile(rand, 2.5)),
                "random_p975": float(np.percentile(rand, 97.5)),
                "gain_vs_random": gain["gain"],
                "gain_ci_low": gain["gain_ci_low"],
                "gain_ci_high": gain["gain_ci_high"],
                "typed_accuracy": typed_acc,
                "mnl_accuracy": mnl_acc,
                "oracle_accuracy": oracle_accuracy(df),
                "disagreement_rate": disagreement,
                "agreement_typed_correct_rate": float(1 - agree["typed_error"].mean()) if len(agree) else math.nan,
                "agreement_mnl_correct_rate": float(1 - agree["mnl_error"].mean()) if len(agree) else math.nan,
                "n": int(len(df)),
                "n_travelers": n_uniq,
            }
        )

    summary = {
        "config_id": cfg.config_id,
        "model": cfg.model,
        "qid": cfg.qid,
        "representation_id": cfg.representation,
        "framing": cfg.framing,
        "n": int(len(df)),
        "n_travelers": n_uniq,
        "n_options_counts": {str(k): int(v) for k, v in df["n_options"].value_counts().sort_index().items()},
        "typed_accuracy": typed_acc,
        "mnl_accuracy": mnl_acc,
        "disagreement_rate": disagreement,
        "auroc_typed_error": auroc,
        "auroc_typed_error_ci": auroc_ci,
        "auroc_comparative_advantage": auroc_adv,
        "auroc_comparative_advantage_ci": auroc_adv_ci,
        "uncertainty_median": float(df["uncertainty_entropy"].median()),
        "uncertainty_p10": float(df["uncertainty_entropy"].quantile(0.10)),
        "uncertainty_p90": float(df["uncertainty_entropy"].quantile(0.90)),
        "parse_failures": int((df["parse_status"] != "ok").sum()),
        "confidence_available": int(df["api_confidence"].notna().sum()),
    }
    return pd.DataFrame(rows), summary


def plot_uncertainty_vs_error(df: pd.DataFrame, bins: pd.DataFrame, cfg: Config, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = bins["uncertainty_mean"]
    ax = axes[0]
    ax.plot(x, 1 - bins["typed_accuracy"], "o-", label="typed error")
    ax.plot(x, 1 - bins["mnl_accuracy"], "s--", label="MNL error")
    ax.set_xlabel("normalized entropy (bin mean)")
    ax.set_ylabel("error rate")
    ax.set_title(f"{cfg.config_id}: error vs uncertainty")
    ax.legend()
    ax = axes[1]
    ax.errorbar(
        x,
        bins["mean_delta"],
        yerr=[bins["mean_delta"] - bins["delta_ci_low"], bins["delta_ci_high"] - bins["mean_delta"]],
        fmt="o-",
    )
    ax.axhline(0.0, color="grey", lw=1)
    ax.set_xlabel("normalized entropy (bin mean)")
    ax.set_ylabel("E[Delta] = e_typed - e_MNL")
    ax.set_title("comparative advantage of MNL")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_vs_coverage(cov: pd.DataFrame, cfg: Config, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    mid = cov[(cov.coverage_target > 0) & (cov.coverage_target < 1)]
    ax.plot(mid["realized_coverage"], mid["accuracy"], "o-", label="entropy gate")
    ax.fill_between(mid["realized_coverage"], mid["random_p025"], mid["random_p975"], alpha=0.25, label="matched random gate")
    ax.plot(mid["realized_coverage"], mid["random_mean"], "k--", lw=1)
    ax.axhline(float(cov["typed_accuracy"].iloc[0]), color="tab:red", ls=":", label="pure typed (c=1)")
    ax.axhline(float(cov["mnl_accuracy"].iloc[0]), color="tab:green", ls=":", label="pure MNL (c=0)")
    ax.set_xlabel("realized typed coverage")
    ax.set_ylabel("top-1 accuracy")
    ax.set_title(f"{cfg.config_id}: accuracy vs coverage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    path: Path,
    summaries: list[dict[str, Any]],
    coverage: pd.DataFrame,
    argv: list[str],
    order: int,
    *,
    dataset: str = "swissmetro",
    split: str = "test",
    thresholds_source: str | None = None,
) -> None:
    if dataset == "lpmc":
        setting = [
            "- dataset: **LPMC**, temporal holdout (train/valid = 2012-13, test = 2014-15, zero person overlap)",
            f"- split analysed: **{split}**",
            (
                f"- thresholds: **frozen on the validation split** (`{thresholds_source}`), "
                "no test information used"
                if thresholds_source
                else "- thresholds: person-grouped 5-fold cross-fitting"
            ),
            f"- criteria order: {order} (single fixed order)",
            "- random gate: 300 independent repetitions at the realized fallback rate",
            "- MNL: 4-class generic-coefficient logit fitted on 2012-13 train persons",
        ]
    else:
        setting = [
            f"- criteria order: **{order}** (orders are repeated measurements on the same rows, not independent samples)",
            "- thresholds: person-grouped 5-fold cross-fitting (`r2_relative_f1` primary)",
            "- random gate: 300 independent repetitions at the realized fallback rate",
        ]
    lines = [
        "# Predict-side reliability / selective fallback — results",
        "",
        "Generated by `src/analyze_predict_fallback.py` from cached/typed responses.",
        "",
        f"- command: `python3 {' '.join(argv)}`",
        *setting,
        "",
        "## Headline numbers",
        "",
        "| config | n | typed acc | MNL acc | disagreement | AUROC(u→typed err) | AUROC(u→MNL advantage) | best gain vs random |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        sub = coverage[coverage.config_id == s["config_id"]]
        best = sub.loc[sub["gain_vs_random"].idxmax()]
        auroc = f"{s['auroc_typed_error']:.3f}" if not math.isnan(s["auroc_typed_error"]) else "n/a"
        if s["auroc_typed_error_ci"]:
            auroc += f" [{s['auroc_typed_error_ci'][0]:.3f}, {s['auroc_typed_error_ci'][1]:.3f}]"
        auroc_adv = f"{s['auroc_comparative_advantage']:.3f}" if not math.isnan(s["auroc_comparative_advantage"]) else "n/a"
        lines.append(
            f"| {s['config_id']} | {s['n']} | {s['typed_accuracy']:.3f} | {s['mnl_accuracy']:.3f} | "
            f"{s['disagreement_rate']:.3f} | {auroc} | {auroc_adv} | "
            f"{best['gain_vs_random']:+.4f} at c={best['coverage_target']:.2f} "
            f"[{best['gain_ci_low']:+.4f}, {best['gain_ci_high']:+.4f}] |"
        )
    lines += [
        "",
        "## Reading guide",
        "",
        "- `AUROC(u→typed err)` answers *does uncertainty detect typed errors*;",
        "  `AUROC(u→MNL advantage)` answers *does it detect cases where MNL is comparatively better*.",
        "  Only the second supports a fallback claim (spec §3 P1).",
        "- A positive fallback claim requires the entropy gate to beat the **matched random gate**",
        "  at the same realized coverage, i.e. `gain_ci_low > 0`. Improving on pure typed by",
        "  replacing it with a stronger MNL is *not* evidence (spec §4 required interpretation).",
        "- `oracle_accuracy` is an unattainable upper bound, kept only as a diagnostic.",
        "",
        "## Caveats",
        "",
    ]
    if dataset == "lpmc":
        lines += [
            "- The temporal holdout is untouched by representation choice and threshold fitting,",
            "  so a positive `gain_ci_low > 0` here is a confirmatory claim (unlike Swissmetro R2F3).",
            "- This MNL never predicts CYCLE as argmax, so macro-F1 is low by construction;",
            "  report per-class recall alongside top-1.",
            "- LPMC modes are all assumed available (the data has no availability field).",
            "",
        ]
    else:
        lines += [
            "- R2F3 was selected on this test set in the v6 analysis; its numbers are exploratory, not confirmatory.",
            "- The primary confirmatory evidence is the LPMC temporal holdout, where no representation",
            "  or threshold was chosen on the test years.",
            "- Normalized entropy is comparable across K only for the uniform case; thresholds here are",
            "  fitted within the same K composition, and `n_options_counts` is reported per config.",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["swissmetro", "lpmc"], default="swissmetro")
    parser.add_argument("--split", choices=["test", "valid"], default="test",
                        help="LPMC only: which held-out split to analyse")
    parser.add_argument("--responses-tag", default="",
                        help="suffix selecting a different typed model's run directory, "
                             "e.g. '_decisions' for GPT Decisions")
    parser.add_argument("--use-thresholds", default=None,
                        help="JSON of thresholds frozen on the validation split")
    parser.add_argument("--write-thresholds", action="store_true",
                        help="write the thresholds implied by this split (run on valid first)")
    parser.add_argument("--jev-dir", default="results/predict_full_order2")
    parser.add_argument(
        "--decisions-dir",
        default="results/predict_llm_gpt6lunadecisions_r2f1f2_o{order}.json",
        help="Decisions prediction directory; '{order}' is substituted from --order. "
             "Hard-coding one order here silently reuses the same rows for every "
             "order, which made the per-order comparison look identical.",
    )
    parser.add_argument("--out", default="results/probability_fallback")
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    split = args.split
    if args.dataset == "lpmc":
        # --responses-tag lets a second typed model (e.g. GPT Decisions, whose runs
        # live in runs/lpmc_*_decisions) reuse the same tasks and the same MNL
        # baseline.  Config ids are prefixed so both models can be analysed into
        # one directory without clobbering each other's thresholds.
        tag = args.responses_tag or ""
        model_name = "decisions" if tag == "_decisions" else "jev"
        prefix = f"{model_name}_"
        main_tasks, _unused_main, mnl_path = LPMC_PATHS[split]["main"]
        main_responses = lpmc_responses_path(split, "main", tag)
        lpmc_mnl = pd.read_csv(mnl_path)
        print(f"  lpmc split={split} model={model_name} tasks={main_tasks} "
              f"responses={main_responses} mnl rows={len(lpmc_mnl)}")
        configs = [
            Config(prefix + "r2f1", model_name, "r2_relative_f1", "R2_relative", "F1_predict"),
            Config(prefix + "r0f1", model_name, "r0_raw_f1", "R0_raw", "F1_predict"),
        ]
        extra_tasks, _unused_extra, _ = LPMC_PATHS[split]["extra"]
        extra_responses = lpmc_responses_path(split, "extra", tag)
        if extra_responses.exists():
            configs += [
                Config(prefix + "r1f1", model_name, "r1_struct_f1", "R1_structured", "F1_predict"),
                Config(prefix + "r2f3", model_name, "r2_relative_f3", "R2_relative", "F3_best"),
            ]
        jev, mnl, conf, decisions_path = None, lpmc_mnl, None, None
    else:
        print("loading cached predictions and MNL baseline ...")
        jev = pd.read_csv(Path(args.jev_dir) / "predictions.csv")
        mnl = load_mnl()
        conf = load_confidence()
        print(f"  jev rows={len(jev)} mnl rows={len(mnl)} confidence entries={len(conf)}")

        configs = [
            Config("jev_r2f1", "jev", "r2_relative_f1", "R2_relative", "F1_predict"),
            Config("jev_r0f1", "jev", "r0_raw_f1", "R0_raw", "F1_predict"),
            Config("jev_r2f3", "jev", "r2_relative_f3", "R2_relative", "F3_best"),
        ]
        decisions_path = Path(args.decisions_dir.format(order=args.order)) / "predictions.csv"
        if decisions_path.exists():
            configs.append(Config("decisions_r2f1", "decisions", "r2_relative_f1", "R2_relative", "F1_predict"))
        else:
            print(f"  (skipping Decisions: {decisions_path} not found)")

    frozen_thresholds = None
    if args.use_thresholds:
        frozen_thresholds = json.loads(Path(args.use_thresholds).read_text(encoding="utf-8"))
        print(f"  frozen thresholds from {args.use_thresholds}")
    written: dict[str, dict[str, float]] = {}

    coverage_frames, summaries, record_frames, bins_frames = [], [], [], []
    built: list[tuple[Config, pd.DataFrame]] = []
    for cfg in configs:
        if args.dataset == "lpmc":
            tag = args.responses_tag or ""
            key = "main" if cfg.qid in MAIN_QIDS else "extra"
            tasks, _unused, _ = LPMC_PATHS[split][key]
            responses = lpmc_responses_path(split, key, tag)
            df = build_records_lpmc(
                tasks,
                responses,
                lpmc_mnl,
                qid=cfg.qid,
                model=cfg.model,
                representation=cfg.representation,
                framing=cfg.framing,
            )
        else:
            source = jev if cfg.model == "jev" else pd.read_csv(decisions_path)
            df = build_records(
                source,
                mnl,
                conf,
                qid=cfg.qid,
                model=cfg.model,
                representation=cfg.representation,
                framing=cfg.framing,
                order=args.order,
            )
        print(f"  {cfg.config_id}: n={len(df)} travelers={df.traveler_id.nunique()} "
              f"typed={1 - df.typed_error.mean():.3f} mnl={1 - df.mnl_error.mean():.3f}")
        built.append((cfg, df))

    # Acceptance test (spec §8.5): every model must be evaluated on the SAME rows.
    # Missing API responses (e.g. a handful of network failures) would otherwise
    # give different configs slightly different denominators.
    if len(built) > 1:
        common = set(built[0][1]["observation_id"])
        for _, frame in built[1:]:
            common &= set(frame["observation_id"])
        dropped = {cfg.config_id: len(frame) - len(common) for cfg, frame in built
                   if len(frame) != len(common)}
        if dropped:
            print(f"  restricting to {len(common)} rows common to all configs "
                  f"(dropped: {dropped})")
        built = [(cfg, frame[frame["observation_id"].isin(common)].reset_index(drop=True))
                 for cfg, frame in built]

    for cfg, df in built:
        bins = reliability_bins(df)
        frozen_for_cfg = None
        if frozen_thresholds is not None:
            frozen_for_cfg = {
                float(k): float(v) for k, v in frozen_thresholds.get(cfg.config_id, {}).items()
            }
        if args.write_thresholds:
            written[cfg.config_id] = {
                str(c): threshold_for_coverage(df["uncertainty_entropy"].to_numpy(), c)
                for c in DEFAULT_COVERAGES
                if 0.0 < c < 1.0
            }
        cov, summary = analyse_config(df, cfg, DEFAULT_COVERAGES, frozen=frozen_for_cfg)
        bins.insert(0, "config_id", cfg.config_id)
        df = df.copy()
        df.insert(0, "config_id", cfg.config_id)
        bins_frames.append(bins)
        coverage_frames.append(cov)
        summaries.append(summary)
        record_frames.append(df)

        if not args.no_figures:
            plot_uncertainty_vs_error(df, bins, cfg, out / "figures" / f"{cfg.config_id}_uncertainty_vs_error.pdf")
            plot_accuracy_vs_coverage(cov, cfg, out / "figures" / f"{cfg.config_id}_accuracy_vs_coverage.pdf")

    records = pd.concat(record_frames, ignore_index=True)
    records.to_parquet(out / "predictions" / "predict_records.parquet", index=False)
    bins_all = pd.concat(bins_frames, ignore_index=True)
    bins_all.to_csv(out / "predictions" / "predict_reliability_bins.csv", index=False)
    coverage_all = pd.concat(coverage_frames, ignore_index=True)
    coverage_all.to_csv(out / "predictions" / "predict_coverage_results.csv", index=False)
    (out / "predictions" / "predict_summary.json").write_text(
        json.dumps({"order": args.order, "summaries": summaries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.write_thresholds and written:
        thr_path = out / "predictions" / "predict_thresholds.json"
        thr_path.write_text(json.dumps(written, indent=2), encoding="utf-8")
        print(f"  wrote frozen thresholds to {thr_path}")
    write_summary(
        out / "summary.md",
        summaries,
        coverage_all,
        sys.argv,
        args.order,
        dataset=args.dataset,
        split=split if args.dataset == "lpmc" else "test",
        thresholds_source=args.use_thresholds,
    )

    print(f"\nwrote {out}/predictions/* and {out}/figures/*")
    for s in summaries:
        sub = coverage_all[coverage_all.config_id == s["config_id"]]
        print(f"\n{s['config_id']}: typed {s['typed_accuracy']:.3f} vs MNL {s['mnl_accuracy']:.3f}, "
              f"AUROC(err) {s['auroc_typed_error']:.3f}")
        for _, r in sub.iterrows():
            print(f"   c={r.coverage_target:<4} acc={r.accuracy:.3f} random={r.random_mean:.3f} "
                  f"gain={r.gain_vs_random:+.4f} [{r.gain_ci_low:+.4f}, {r.gain_ci_high:+.4f}]")


if __name__ == "__main__":
    main()
