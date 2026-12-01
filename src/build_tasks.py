"""Build JEV pilot tasks for the Swissmetro stated-preference data.

This module follows the official TypeSafe skill:
- the state is minimal and contains only the traveller + survey context + units;
- alternative attributes live in each Choice question's criteria;
- one request carries several variants as separate questions over the same state;
- the observed choice never appears in the API payload (it lives in ``meta``).

Usage:
    python src/build_tasks.py --out tasks/swissmetro_val_pilot_bundle.jsonl
    python src/build_tasks.py --bundle false --out tasks/swissmetro_val_pilot_separate.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Codebook maps (EPFL Swissmetro description, Bierlaire 2018)
# ---------------------------------------------------------------------------

PURPOSE = {
    1: "commuting",
    2: "shopping",
    3: "business",
    4: "leisure",
    5: "returning from work",
    6: "returning from shopping",
    7: "returning from business",
    8: "returning from leisure",
    9: "other",
}
AGE = {
    1: "24 or younger",
    2: "25-39",
    3: "40-54",
    4: "55-65",
    5: "older than 65",
    6: "unknown",
}
INCOME = {
    0: "under CHF 50k",
    1: "under CHF 50k",
    2: "CHF 50k-100k",
    3: "over CHF 100k",
    4: "unknown",
}
WHO = {
    0: "unknown",
    1: "self",
    2: "employer",
    3: "shared with employer",
}
LUGGAGE = {
    0: "none",
    1: "one piece",
    3: "several pieces",
}

CHOICES = ["TRAIN", "SWISSMETRO", "CAR"]

DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_DATA = "data/processed/swissmetro_output/swissmetro_pilot_ga0.csv"

# Question ids.  The first five compare representations under the behavioural
# framing; the last two compare framings under the primary representation.
VARIANTS = {
    "r0_raw_f1": ("R0_raw", "F1_predict"),
    "r1_struct_f1": ("R1_structured", "F1_predict"),
    "r2_relative_f1": ("R2_relative", "F1_predict"),
    "r3_bucket_f1": ("R3_bucket", "F1_predict"),
    "r4_narrative_f1": ("R4_narrative", "F1_predict"),
    "r2_relative_f2": ("R2_relative", "F2_choose"),
    "r2_relative_f3": ("R2_relative", "F3_best"),
}

FRAMING = {
    "F1_predict": (
        "Which alternative did this traveler choose in this stated-preference survey? "
        "Choose the alternative that best matches the traveler's behavior, "
        "not the one you would recommend."
    ),
    "F2_choose": "Which alternative would this traveler choose?",
    "F3_best": "Which alternative is best for this traveler?",
}


# ---------------------------------------------------------------------------
# Data selection
# ---------------------------------------------------------------------------


def select_rows(
    df: pd.DataFrame,
    split: str = "val",
    total: int = 240,
    per_class_cap: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Select rows stratified by chosen alternative.

    We sample up to ``per_class_cap`` rows per chosen alternative rather than
    forcing one row per respondent.  Swissmetro respondents often switch modes
    across their nine scenarios, so a strict one-row-per-person sample leaves
    too few train choices (only ~20 in the validation split).  Clustering is
    handled analytically with a person-level bootstrap, not by discarding rows.
    """
    pool = df.loc[df["split"] == split].copy()
    if pool.empty:
        raise ValueError(f"No rows for split={split!r}")

    picked: list[pd.DataFrame] = []
    for choice in CHOICES:
        z = pool.loc[pool["choice_name"] == choice]
        n = min(per_class_cap, len(z))
        if n:
            picked.append(z.sample(n=n, random_state=seed))

    out = pd.concat(picked) if picked else pool.iloc[0:0]
    if len(out) < total:
        remaining = pool.drop(index=out.index)
        n = min(total - len(out), len(remaining))
        if n:
            out = pd.concat([out, remaining.sample(n=n, random_state=seed)])

    out = out.sample(frac=1.0, random_state=seed).head(total)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Alternative attributes and variant-specific descriptions
# ---------------------------------------------------------------------------


def alternatives_for_row(row: pd.Series) -> list[dict[str, Any]]:
    """Return available alternatives in a stable order."""
    alts: list[dict[str, Any]] = [
        {
            "name": "TRAIN",
            "travel_time_min": int(row["TRAIN_TT"]),
            "cost_chf": int(row["TRAIN_CO"]),
            "headway_min": int(row["TRAIN_HE"]),
        },
        {
            "name": "SWISSMETRO",
            "travel_time_min": int(row["SM_TT"]),
            "cost_chf": int(row["SM_CO"]),
            "headway_min": int(row["SM_HE"]),
            "airline_style_seats": bool(row["SM_SEATS"]),
        },
    ]
    # CAR_AV=0 means the car was not in the choice set.  Never include it with
    # zero time/cost: that would be a different, invalid task.
    if int(row["CAR_AV"]) == 1:
        alts.append(
            {
                "name": "CAR",
                "travel_time_min": int(row["CAR_TT"]),
                "cost_chf": int(row["CAR_CO"]),
            }
        )
    return alts


def _chf(value: int) -> str:
    return f"CHF {int(value)}"


def _time(value: int) -> str:
    return f"{int(value)} min"


def _headway(value: int) -> str:
    return f"every {int(value)} min"


def _relative_comparison(alt: dict[str, Any], other: dict[str, Any]) -> str:
    dt = int(alt["travel_time_min"]) - int(other["travel_time_min"])
    dc = int(alt["cost_chf"]) - int(other["cost_chf"])
    name = other["name"]

    time_part = (
        "the same travel time"
        if dt == 0
        else f"{abs(dt)} min {'slower' if dt > 0 else 'faster'}"
    )
    cost_part = (
        "the same cost"
        if dc == 0
        else f"{_chf(abs(dc))} {'more expensive' if dc > 0 else 'cheaper'}"
    )

    if dt == 0 and dc == 0:
        return f"the same travel time and cost as {name}"
    if dt == 0:
        return f"the same travel time as {name} but {cost_part}"
    if dc == 0:
        return f"{time_part} than {name} but the same cost"
    return f"{time_part} and {cost_part} than {name}"


def _bucket_time(minutes: int) -> str:
    if minutes <= 60:
        return "short (60 min or less)"
    if minutes <= 120:
        return "medium (60-120 min)"
    return "long (more than 120 min)"


def _bucket_cost(chf: int) -> str:
    if chf <= 30:
        return "cheap (CHF 30 or less)"
    if chf <= 60:
        return "moderate (CHF 30-60)"
    return "expensive (more than CHF 60)"


def _bucket_headway(minutes: int) -> str:
    if minutes <= 30:
        return "frequent (every 30 min or less)"
    if minutes <= 60:
        return "moderate (every 30-60 min)"
    return "infrequent (more than 60 min between services)"


def _raw_description(alt: dict[str, Any]) -> str:
    parts = [
        f"Travel time {_time(alt['travel_time_min'])}",
        f"cost {_chf(alt['cost_chf'])}",
    ]
    if "headway_min" in alt:
        parts.append(f"service {_headway(alt['headway_min'])}")
    return "; ".join(parts) + "."


def _structured_description(alt: dict[str, Any]) -> dict[str, Any]:
    desc: dict[str, Any] = {
        "travel_time_min": int(alt["travel_time_min"]),
        "trip_cost_chf": int(alt["cost_chf"]),
    }
    if "headway_min" in alt:
        desc["headway_min"] = int(alt["headway_min"])
    if alt["name"] == "SWISSMETRO":
        desc["airline_style_seats"] = bool(alt.get("airline_style_seats", False))
    return desc


def _relative_description(
    alt: dict[str, Any], all_alts: list[dict[str, Any]]
) -> dict[str, Any]:
    others = [a for a in all_alts if a["name"] != alt["name"]]
    comparisons = "; ".join(_relative_comparison(alt, other) for other in others)
    desc: dict[str, Any] = {
        "travel_time": _time(alt["travel_time_min"]),
        "trip_cost": _chf(alt["cost_chf"]),
        "comparison": comparisons,
    }
    if "headway_min" in alt:
        desc["headway"] = _headway(alt["headway_min"])
    if alt["name"] == "SWISSMETRO":
        desc["airline_style_seats"] = bool(alt.get("airline_style_seats", False))
    return desc


def _bucket_description(alt: dict[str, Any]) -> dict[str, Any]:
    desc: dict[str, Any] = {
        "travel_time": _bucket_time(int(alt["travel_time_min"])),
        "trip_cost": _bucket_cost(int(alt["cost_chf"])),
    }
    if "headway_min" in alt:
        desc["headway"] = _bucket_headway(int(alt["headway_min"]))
    if alt["name"] == "SWISSMETRO":
        desc["airline_style_seats"] = bool(alt.get("airline_style_seats", False))
    return desc


def _narrative_description(alt: dict[str, Any]) -> str:
    name = alt["name"]
    if name == "TRAIN":
        return (
            "The traveler takes the train: a "
            f"{int(alt['travel_time_min'])}-minute journey costing "
            f"{_chf(alt['cost_chf'])}, with a departure every "
            f"{int(alt['headway_min'])} minutes."
        )
    if name == "SWISSMETRO":
        seats = (
            " The seats are airline-style."
            if alt.get("airline_style_seats")
            else ""
        )
        return (
            "The traveler takes the Swissmetro: a "
            f"{int(alt['travel_time_min'])}-minute journey costing "
            f"{_chf(alt['cost_chf'])}, with a departure every "
            f"{int(alt['headway_min'])} minutes.{seats}"
        )
    return (
        "The traveler drives: a "
        f"{int(alt['travel_time_min'])}-minute journey costing "
        f"{_chf(alt['cost_chf'])} in fuel and road costs."
    )


def criteria_for_variant(variant: str, alts: list[dict[str, Any]]) -> dict[str, Any]:
    if variant == "R0_raw":
        return {a["name"]: _raw_description(a) for a in alts}
    if variant == "R1_structured":
        return {a["name"]: _structured_description(a) for a in alts}
    if variant == "R2_relative":
        return {a["name"]: _relative_description(a, alts) for a in alts}
    if variant == "R3_bucket":
        return {a["name"]: _bucket_description(a) for a in alts}
    if variant == "R4_narrative":
        return {a["name"]: _narrative_description(a) for a in alts}
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------


def traveler_for_row(row: pd.Series) -> dict[str, Any]:
    return {
        "trip_purpose": PURPOSE[int(row["PURPOSE"])],
        "age_group": AGE[int(row["AGE"])],
        "sex": "male" if int(row["MALE"]) == 1 else "female",
        "annual_income": INCOME[int(row["INCOME"])],
        "first_class": bool(int(row["FIRST"])),
        "fare_paid_by": WHO[int(row["WHO"])],
        "luggage": LUGGAGE[int(row["LUGGAGE"])],
        "has_ga_annual_pass": bool(int(row["GA"])),
    }


def state_for_row(row: pd.Series) -> dict[str, Any]:
    return {
        "context": (
            "A stated-preference survey of intercity travel in Switzerland, 1998. "
            "The traveler chose one of the alternatives."
        ),
        "traveler": traveler_for_row(row),
        "units": (
            "Travel time is in minutes; cost is in Swiss francs (CHF); "
            "headway is the number of minutes between services."
        ),
    }


def build_questions(row: pd.Series, variants: list[str]) -> dict[str, Any]:
    alts = alternatives_for_row(row)
    questions: dict[str, Any] = {}
    for qid in variants:
        representation, framing = VARIANTS[qid]
        questions[qid] = {
            "type": "choice",
            "instructions": FRAMING[framing],
            "criteria": criteria_for_variant(representation, alts),
        }
    return questions


def validate_payload(
    payload: dict[str, Any],
    row: pd.Series,
    question_ids: list[str],
    model: str = DEFAULT_MODEL,
) -> None:
    """Fail fast on target leakage, missing labels, or invalid choice sets."""
    if payload["model"] != model:
        raise AssertionError("Unexpected model id")

    serialized = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("CHOICE", "choice_name", "row_id", "respondent"):
        if forbidden in serialized:
            raise AssertionError(f"Target/metadata leaked into payload: {forbidden}")

    alts = alternatives_for_row(row)
    names = {a["name"] for a in alts}
    if row["choice_name"] not in names:
        raise AssertionError("Observed choice is not in the available set")
    if not (2 <= len(names) <= 3):
        raise AssertionError(f"Unexpected choice set size: {len(names)}")

    if set(payload["questions"]) != set(question_ids):
        raise AssertionError("Question ids do not match")

    for qid, q in payload["questions"].items():
        if q["type"] != "choice":
            raise AssertionError(f"{qid}: not a choice question")
        if set(q["criteria"]) != names:
            raise AssertionError(f"{qid}: criteria do not match alternatives")
        if not q["instructions"] or len(q["instructions"]) > 300:
            raise AssertionError(f"{qid}: suspicious instruction length")


def make_task(
    row: pd.Series,
    qid: str,
    *,
    bundle: bool,
    model: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "state": state_for_row(row),
        "questions": build_questions(row, [qid]),
    }
    validate_payload(payload, row, [qid], model=model)
    request_id = (
        f"sm_ga0_{row['split']}_{qid}_id{int(row['ID'])}_r{int(row['row_id'])}"
    )
    return {
        "request_id": request_id,
        "payload": payload,
        "meta": {
            "dataset": "swissmetro",
            "source_row_id": int(row["row_id"]),
            "person_id": int(row["ID"]),
            "split": str(row["split"]),
            "label": str(row["choice_name"]),
            "question_id": qid,
            "representation": VARIANTS[qid][0],
            "framing": VARIANTS[qid][1],
            "bundle": bundle,
        },
    }


def make_bundled_task(
    row: pd.Series,
    *,
    variants: list[str],
    model: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "state": state_for_row(row),
        "questions": build_questions(row, variants),
    }
    validate_payload(payload, row, variants, model=model)
    request_id = f"sm_ga0_{row['split']}_bundle_id{int(row['ID'])}_r{int(row['row_id'])}"
    return {
        "request_id": request_id,
        "payload": payload,
        "meta": {
            "dataset": "swissmetro",
            "source_row_id": int(row["row_id"]),
            "person_id": int(row["ID"]),
            "split": str(row["split"]),
            "label": str(row["choice_name"]),
            "question_ids": variants,
            "bundle": True,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--total", type=int, default=240)
    parser.add_argument("--per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--bundle",
        choices=["true", "false"],
        default="true",
        help="true: one request with all variants; false: one request per variant",
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated question ids",
    )
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}. Valid: {list(VARIANTS)}")

    df = pd.read_csv(args.data)
    rows = select_rows(
        df,
        split=args.split,
        total=args.total,
        per_class_cap=args.per_class,
        seed=args.seed,
    )
    if rows.empty:
        raise SystemExit("No rows selected")

    bundle = args.bundle == "true"
    tasks: list[dict[str, Any]] = []
    for _, row in rows.iterrows():
        if bundle:
            tasks.append(
                make_bundled_task(row, variants=variants, model=args.model)
            )
        else:
            for qid in variants:
                tasks.append(
                    make_task(row, qid, bundle=False, model=args.model)
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")

    sizes = [len(json.dumps(t["payload"], ensure_ascii=False)) for t in tasks]
    questions = sum(len(t["payload"]["questions"]) for t in tasks)
    est_tokens = sum(s / 4 for s in sizes)
    est_cost = est_tokens / 1_000_000 * 0.042
    manifest = {
        "dataset": "swissmetro",
        "split": args.split,
        "source": args.data,
        "ga_filter": "GA=0",
        "model": args.model,
        "bundle": bundle,
        "n_requests": len(tasks),
        "n_questions": questions,
        "n_respondents": int(rows["ID"].nunique()),
        "n_by_label": {
            k: int(v) for k, v in rows["choice_name"].value_counts().items()
        },
        "n_by_choice_set_size": {
            str(k): int(v)
            for k, v in rows.apply(
                lambda r: len(alternatives_for_row(r)), axis=1
            ).value_counts().items()
        },
        "payload_chars_mean": round(sum(sizes) / len(sizes), 1),
        "payload_chars_max": max(sizes),
        "estimated_tokens": round(est_tokens, 0),
        "estimated_cost_usd": round(est_cost, 6),
        "seed": args.seed,
        "variants": variants,
    }
    manifest_path = out.with_name(out.stem + "_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nWrote {len(tasks)} requests to {out}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
