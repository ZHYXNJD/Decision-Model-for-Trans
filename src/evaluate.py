"""Evaluate JEV pilot responses against the observed Swissmetro choices.

Usage:
    python src/evaluate.py --responses runs/pilot_sm/responses.jsonl \
        --tasks tasks/swissmetro_val_pilot_bundle.jsonl \
        --out results/pilot_sm

The script is model-agnostic: it needs only ``responses.jsonl`` (one JSON per
request) and the generated task file (for labels/person ids).  It reports
accuracy, NLL, Brier, ECE, share MAE, macro-F1 and per-class recall, with a
person-level cluster bootstrap.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import log
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from build_tasks import VARIANTS

CLASSES = ["TRAIN", "SWISSMETRO", "CAR"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_tasks(path: Path) -> dict[str, dict[str, Any]]:
    return {t["request_id"]: t for t in read_jsonl(path)}


def extract_predictions(
    responses_path: Path,
    tasks: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for response in read_jsonl(responses_path):
        if response.get("status") != "ok":
            continue
        task = tasks.get(response["request_id"])
        if task is None:
            continue
        meta = task["meta"]
        label = meta["label"]
        person_id = meta["person_id"]
        for qid, answer in response["answers"].items():
            key = (response["request_id"], qid)
            if key in seen:
                continue
            seen.add(key)
            probs = answer["probabilities"]
            representation, framing = VARIANTS.get(qid, (qid, ""))
            row = {
                "request_id": response["request_id"],
                "person_id": person_id,
                "qid": qid,
                "representation": representation,
                "framing": framing,
                "label": label,
                "choice": answer["choice"],
                "correct": int(answer["choice"] == label),
                "p_label": float(probs[label]),
                "p_max": float(max(probs.values())),
                "n_options": len(probs),
            }
            for cls in CLASSES:
                row[f"p_{cls}"] = float(probs.get(cls, 0.0))
            rows.append(row)

    if not rows:
        raise SystemExit("No successful responses to evaluate")
    return pd.DataFrame(rows)


DEFAULT_WEIGHTS = {"TRAIN": 0.086, "SWISSMETRO": 0.585, "CAR": 0.329}


def _weight_vector(df: pd.DataFrame, weights: dict[str, float] | None) -> np.ndarray:
    """Return row weights that make the sample match the target label shares.

    ``weights`` are target population shares (e.g. 0.086/0.585/0.329), not
    relative per-row weights.  For a balanced pilot sample, each class needs
    target_share / sample_share; for the full test set, sample shares are close
    to the target and the weights are near 1.
    """
    if weights is None:
        return np.full(len(df), 1.0 / len(df))
    sample_share = df["label"].value_counts(normalize=True)
    mapping = {}
    for cls, target in weights.items():
        if cls not in sample_share:
            continue
        mapping[cls] = float(target) / float(sample_share[cls])
    w = df["label"].map(mapping).to_numpy(dtype=float)
    if np.isnan(w).any():
        raise ValueError("Some labels are missing from the weight map")
    if w.sum() <= 0:
        raise ValueError("Weights must sum to a positive value")
    return w / w.sum()


def metrics(
    df: pd.DataFrame, weights: dict[str, float] | None = None
) -> dict[str, Any]:
    n = len(df)
    label_onehot = np.zeros((n, len(CLASSES)))
    p = np.zeros((n, len(CLASSES)))
    for j, cls in enumerate(CLASSES):
        label_onehot[:, j] = (df["label"] == cls).to_numpy()
        p[:, j] = df[f"p_{cls}"].to_numpy()

    correct = df["correct"].to_numpy(dtype=float)
    p_label = np.clip(df["p_label"].to_numpy(dtype=float), 1e-12, 1.0)
    point_brier = np.sum((p - label_onehot) ** 2, axis=1)

    nll = float(-np.mean(np.log(p_label)))
    brier = float(np.mean(point_brier))

    # 10-bin expected calibration error on the top probability.
    bins = np.linspace(0.0, 1.0, 11)
    conf = df["p_max"].to_numpy()
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())

    observed = label_onehot.mean(axis=0)
    predicted = p.mean(axis=0)
    share_mae = float(np.mean(np.abs(observed - predicted)))

    # Population-reweighted metrics: the pilot is stratified 80/80/80, so the
    # raw top-1 is not comparable to the 58.5% majority baseline.  Weight each
    # class by its GA=0 population share instead.
    w = _weight_vector(df, weights)
    w_observed = (w[:, None] * label_onehot).sum(axis=0)
    w_predicted = (w[:, None] * p).sum(axis=0)
    weighted = {
        "top1": round(float(np.sum(w * correct)), 4),
        "nll": round(float(-np.sum(w * np.log(p_label))), 4),
        "brier": round(float(np.sum(w * point_brier)), 4),
        "share_mae": round(
            float(np.mean(np.abs(w_observed - w_predicted))), 4
        ),
    }

    per_class: dict[str, dict[str, float]] = {}
    for j, cls in enumerate(CLASSES):
        tp = float(np.sum((df["choice"] == cls) & (df["label"] == cls)))
        fp = float(np.sum((df["choice"] == cls) & (df["label"] != cls)))
        fn = float(np.sum((df["choice"] != cls) & (df["label"] == cls)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(np.sum(df["label"] == cls)),
        }

    return {
        "n": int(n),
        "top1": round(float(correct.mean()), 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "share_mae": round(share_mae, 4),
        "macro_f1": round(
            float(np.mean([v["f1"] for v in per_class.values()])), 4
        ),
        "weighted": weighted,
        "per_class": per_class,
        "observed_shares": {
            cls: round(float(v), 4) for cls, v in zip(CLASSES, observed)
        },
        "predicted_shares": {
            cls: round(float(v), 4) for cls, v in zip(CLASSES, predicted)
        },
        "weighted_observed_shares": {
            cls: round(float(v), 4) for cls, v in zip(CLASSES, w_observed)
        },
        "weighted_predicted_shares": {
            cls: round(float(v), 4) for cls, v in zip(CLASSES, w_predicted)
        },
    }


def cluster_bootstrap(
    df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
    weights: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Percentile CI for top1/NLL/Brier/share_mae, resampling persons."""
    rng = np.random.default_rng(seed)
    persons = df["person_id"].unique()
    groups = {pid: g for pid, g in df.groupby("person_id")}
    point = metrics(df, weights)
    draws: dict[str, list[float]] = defaultdict(list)

    for _ in range(n_boot):
        sample_ids = rng.choice(persons, size=len(persons), replace=True)
        sample = pd.concat([groups[pid] for pid in sample_ids])
        m = metrics(sample, weights)
        for key in ("top1", "nll", "brier", "share_mae"):
            draws[key].append(m[key])
            draws[f"weighted_{key}"].append(m["weighted"][key])

    out: dict[str, dict[str, float]] = {}
    for key, values in draws.items():
        lo, hi = np.percentile(values, [2.5, 97.5])
        if key.startswith("weighted_"):
            point_value = point["weighted"][key.removeprefix("weighted_")]
        else:
            point_value = point[key]
        out[key] = {
            "point": point_value,
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weights",
        default=json.dumps(DEFAULT_WEIGHTS),
        help='population weights as JSON, or "none" for unweighted only',
    )
    args = parser.parse_args()

    if args.weights.strip().lower() == "none":
        weights = None
    else:
        weights = json.loads(args.weights)

    tasks = load_tasks(Path(args.tasks))
    df = extract_predictions(Path(args.responses), tasks)

    results: dict[str, Any] = {
        "n_predictions": int(len(df)),
        "n_persons": int(df["person_id"].nunique()),
        "weights": weights,
        "by_variant": {},
    }
    for qid, part in df.groupby("qid"):
        entry = {
            "representation": part["representation"].iloc[0],
            "framing": part["framing"].iloc[0],
            "metrics": metrics(part, weights),
        }
        if args.bootstrap:
            entry["bootstrap"] = cluster_bootstrap(
                part,
                n_boot=args.bootstrap,
                seed=args.seed,
                weights=weights,
            )
        results["by_variant"][qid] = entry

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    df.to_csv(out / "predictions.csv", index=False)
    flat = []
    for qid, entry in results["by_variant"].items():
        row = {
            "qid": qid,
            "representation": entry["representation"],
            "framing": entry["framing"],
            **{k: v for k, v in entry["metrics"].items() if not isinstance(v, dict)},
        }
        for metric, value in entry["metrics"]["weighted"].items():
            row[f"weighted_{metric}"] = value
        for metric, ci in entry.get("bootstrap", {}).items():
            row[f"{metric}_ci_low"] = ci["ci_low"]
            row[f"{metric}_ci_high"] = ci["ci_high"]
        flat.append(row)
    pd.DataFrame(flat).to_csv(out / "metrics_by_variant.csv", index=False)

    print(
        f"Evaluated {len(df)} predictions from {df['person_id'].nunique()} persons "
        f"across {df['qid'].nunique()} variants"
    )
    print(pd.DataFrame(flat).to_string(index=False))


if __name__ == "__main__":
    main()
