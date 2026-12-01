"""Evaluate LLM choice-only Predict responses (no probabilities)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_jsonl(path: Path):
    return [json.loads(l) for l in path.open() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tasks = {t["request_id"]: t for t in read_jsonl(Path(args.tasks))}
    rows = []
    for r in read_jsonl(Path(args.responses)):
        if r.get("status") != "ok":
            continue
        t = tasks[r["request_id"]]
        label = t["meta"]["label"]
        person = t["meta"]["person_id"]
        for qid, choice in r["answers"].items():
            rows.append({"qid": qid, "person_id": person, "label": label,
                         "choice": choice, "correct": int(choice == label)})
    df = pd.DataFrame(rows)
    classes = ["TRAIN", "SWISSMETRO", "CAR"]
    out = {}
    for qid, part in df.groupby("qid"):
        top1 = float(part.correct.mean())
        obs = part.label.value_counts(normalize=True).reindex(classes, fill_value=0)
        pred = part.choice.value_counts(normalize=True).reindex(classes, fill_value=0)
        share_mae = float(np.mean(np.abs(obs - pred)))
        per = {}
        for c in classes:
            tp = int(((part.choice == c) & (part.label == c)).sum())
            fp = int(((part.choice == c) & (part.label != c)).sum())
            fn = int(((part.choice != c) & (part.label == c)).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            per[c] = {"precision": round(pr, 4), "recall": round(rc, 4),
                      "f1": round(f1, 4), "support": int((part.label == c).sum())}
        out[qid] = {"n": int(len(part)), "top1": round(top1, 4),
                    "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
                    "share_mae": round(share_mae, 4),
                    "observed_shares": obs.round(4).to_dict(),
                    "predicted_shares": pred.round(4).to_dict(),
                    "per_class": per}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
