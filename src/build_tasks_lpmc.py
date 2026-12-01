"""Build JEV typed-decision tasks for the London Passenger Mode Choice (LPMC) data.

The output schema deliberately mirrors ``src/build_tasks.py`` (Swissmetro):
one request bundles several representation/framing variants as separate Choice
questions over the same minimal state; alternative attributes live in each
question's ``criteria``; the observed choice lives only in ``meta``.

Split (time extrapolation, by person):
- ``test``  = travel_year >= 2014 (all rows);
- ``train`` / ``valid`` = travel_year <= 2013, 80/20 over ``person_id``
  (household_id + person_n), seed=42.  The two person sets are disjoint by
  construction and that is asserted before anything is written.

Usage:
    python3 src/build_tasks_lpmc.py --preset all
    python3 src/build_tasks_lpmc.py --split test \
        --variants r0_raw_f1,r2_relative_f1 --out tasks/lpmc_test_bundle_main.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from build_tasks import VARIANTS

# LPMC is revealed-preference travel-diary data, so the Swissmetro "stated-
# preference survey" wording would misdescribe the task and add a framing
# confound.  Semantics are kept identical (F1 = observed choice, F3 = normative
# best); only the data-generating description changes.
FRAMING_LPMC = {
    "F1_predict": (
        "Which alternative did this traveler choose for this trip in a London "
        "travel diary survey? Choose the alternative that best matches the "
        "traveler's actual behavior, not the one you would recommend."
    ),
    "F2_choose": "Which alternative would this traveler choose for this trip?",
    "F3_best": "Which alternative is best for this traveler's trip?",
}

# ---------------------------------------------------------------------------
# Constants and codebook
# ---------------------------------------------------------------------------

DATASET = "lpmc"
DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_DATA = "data/raw/lpmc.dat"
SEED = 42
VALID_FRACTION = 0.2
TEST_FROM_YEAR = 2014

MODES = ["WALK", "CYCLE", "PT", "CAR"]
MODE_BY_CODE = {1: "WALK", 2: "CYCLE", 3: "PT", 4: "CAR"}

# Reuse the Swissmetro variant names verbatim so downstream tables line up.
# (representation, framing) -> the same pairs as build_tasks.VARIANTS.
VARIANTS_LPMC = {
    "r0_raw_f1": ("R0_raw", "F1_predict"),
    "r1_struct_f1": ("R1_structured", "F1_predict"),
    "r2_relative_f1": ("R2_relative", "F1_predict"),
    "r2_relative_f3": ("R2_relative", "F3_best"),
}

PRESETS: dict[str, dict[str, Any]] = {
    "main": {
        "split": "test",
        "variants": ["r0_raw_f1", "r2_relative_f1"],
        "out": "tasks/lpmc_test_bundle_main.jsonl",
    },
    "extra": {
        "split": "test",
        "variants": ["r1_struct_f1", "r2_relative_f3"],
        "out": "tasks/lpmc_test_bundle_extra.jsonl",
    },
    "valid": {
        "split": "valid",
        "variants": list(VARIANTS_LPMC),
        "out": "tasks/lpmc_valid_bundle.jsonl",
    },
}

STATE_CONTEXT = (
    "A revealed-preference travel diary of London residents, 2012-2015. "
    "The traveler made one trip and chose one mode."
)
STATE_UNITS = (
    "Travel time is in minutes; cost is in pounds sterling (GBP); "
    "distance is in kilometres."
)

FORBIDDEN_KEYS = {
    "travel_mode",
    "choose",
    "chosen_mode",
    "label",
    "trip_id",
    "household_id",
    "source_trip_id",
    "person_id",
}
FORBIDDEN_SUBSTRINGS = (
    "travel_mode",
    "trip_id",
    "household_id",
    "source_trip_id",
    "person_id",
)


# ---------------------------------------------------------------------------
# Data loading and the time-based / person-based split
# ---------------------------------------------------------------------------


def load_lpmc(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Load the TSV and run fail-fast integrity checks."""
    df = pd.read_csv(path, sep="\t")
    required = [
        "trip_id",
        "household_id",
        "person_n",
        "travel_mode",
        "purpose",
        "survey_year",
        "travel_year",
        "start_time",
        "age",
        "female",
        "driving_license",
        "car_ownership",
        "distance",
        "dur_walking",
        "dur_cycling",
        "dur_pt_access",
        "dur_pt_rail",
        "dur_pt_bus",
        "dur_pt_int",
        "pt_interchanges",
        "dur_driving",
        "cost_transit",
        "cost_driving_fuel",
        "cost_driving_ccharge",
        "driving_traffic_percent",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AssertionError(f"lpmc is missing columns: {missing}")
    if df.isna().any().any():
        raise AssertionError("lpmc contains missing values")
    if not set(df["travel_mode"].unique()) <= set(MODE_BY_CODE):
        raise AssertionError(f"Unexpected travel_mode codes: {df['travel_mode'].unique()}")
    if not df["trip_id"].is_unique:
        raise AssertionError("trip_id is not unique")

    df = df.copy()
    df["person_id"] = (
        df["household_id"].astype(str) + "_" + df["person_n"].astype(str)
    )
    return df


def add_splits(
    df: pd.DataFrame,
    seed: int = SEED,
    valid_fraction: float = VALID_FRACTION,
    test_from_year: int = TEST_FROM_YEAR,
) -> pd.DataFrame:
    """Time-based test split plus a person-level 80/20 train/valid split.

    Splitting is by ``person_id`` (never by row), so every trip of a person
    stays in exactly one split.
    """
    df = df.copy()
    df["split"] = np.where(df["travel_year"] >= test_from_year, "test", "")

    pool = df.loc[df["travel_year"] < test_from_year]
    persons = np.sort(pool["person_id"].unique())
    if len(persons) == 0:
        raise AssertionError("No pre-test persons to split")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(persons))
    n_valid = int(round(valid_fraction * len(persons)))
    valid_persons = set(persons[perm[:n_valid]])
    train_persons = set(persons[perm[n_valid:]])
    if len(valid_persons) != n_valid:
        raise AssertionError("person sample is not unique")

    person_split = {
        p: ("valid" if p in valid_persons else "train") for p in persons
    }
    pool_mask = df["travel_year"] < test_from_year
    df.loc[pool_mask, "split"] = (
        pool.loc[pool_mask, "person_id"].map(person_split).to_numpy()
    )

    if (df["split"] == "").any():
        raise AssertionError("Some rows received no split")
    if len(train_persons & valid_persons) != 0:
        raise AssertionError("train and valid persons overlap")
    if train_persons & set(df.loc[df["split"] == "test", "person_id"]):
        raise AssertionError("train persons overlap with test persons")
    if valid_persons & set(df.loc[df["split"] == "test", "person_id"]):
        raise AssertionError("valid persons overlap with test persons")
    return df


# ---------------------------------------------------------------------------
# Alternative attributes (always all four modes; no availability mask)
# ---------------------------------------------------------------------------


def alternatives_for_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the four alternatives in the fixed order WALK, CYCLE, PT, CAR."""
    time_min = {
        "WALK": 60.0 * float(row["dur_walking"]),
        "CYCLE": 60.0 * float(row["dur_cycling"]),
        "PT": 60.0
        * (
            float(row["dur_pt_access"])
            + float(row["dur_pt_rail"])
            + float(row["dur_pt_bus"])
            + float(row["dur_pt_int"])
        ),
        "CAR": 60.0 * float(row["dur_driving"]),
    }
    cost_gbp = {
        "WALK": 0.0,
        "CYCLE": 0.0,
        "PT": float(row["cost_transit"]),
        "CAR": float(row["cost_driving_fuel"])
        + float(row["cost_driving_ccharge"]),
    }

    alts: list[dict[str, Any]] = []
    for mode in MODES:
        alt: dict[str, Any] = {
            "name": mode,
            "travel_time_min": time_min[mode],
            "cost_gbp": cost_gbp[mode],
        }
        if mode == "PT":
            alt["interchanges"] = int(row["pt_interchanges"])
        if mode == "CAR":
            # traffic_factor > 1 means the driving time is inflated by traffic.
            alt["traffic_factor"] = 1.0 + float(row["driving_traffic_percent"])
        alts.append(alt)
    return alts


# ---------------------------------------------------------------------------
# Variant-specific descriptions
# ---------------------------------------------------------------------------


def _fmt_min(value: float) -> str:
    """One decimal for relative comparisons, as required by the R2 variant."""
    return f"{value:.1f}"


def _fmt_raw_min(value: float) -> str:
    """Compact raw number: integers stay integers, otherwise one decimal."""
    rounded = round(value, 1)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    return f"{rounded:.1f}"


def _fmt_gbp(value: float) -> str:
    return f"{value:.2f}"


def _interchanges(n: int) -> str:
    if n == 0:
        return "no interchange"
    return f"{n} interchange" if n == 1 else f"{n} interchanges"


def _raw_description(alt: Mapping[str, Any]) -> str:
    name = alt["name"]
    minutes = _fmt_raw_min(float(alt["travel_time_min"]))
    cost = _fmt_gbp(float(alt["cost_gbp"]))
    if name == "WALK":
        return f"WALK: {minutes} min walking, no fare."
    if name == "CYCLE":
        return f"CYCLE: {minutes} min cycling, no fare."
    if name == "PT":
        return (
            f"PT: {minutes} min public transport, GBP {cost}, "
            f"{_interchanges(int(alt['interchanges']))}."
        )
    return f"CAR: {minutes} min driving, GBP {cost}, fuel and congestion charge."


def _structured_description(alt: Mapping[str, Any]) -> dict[str, Any]:
    desc: dict[str, Any] = {
        "mode": alt["name"],
        "travel_time_min": round(float(alt["travel_time_min"]), 1),
        "cost_gbp": round(float(alt["cost_gbp"]), 2),
    }
    if alt["name"] == "PT":
        desc["interchanges"] = int(alt["interchanges"])
    if alt["name"] == "CAR":
        desc["traffic_factor"] = round(float(alt["traffic_factor"]), 2)
    return desc


def _relative_description(
    alt: Mapping[str, Any], all_alts: list[dict[str, Any]]
) -> str:
    minutes = float(alt["travel_time_min"])
    cost = float(alt["cost_gbp"])
    fastest = min(float(a["travel_time_min"]) for a in all_alts)
    cheapest = min(float(a["cost_gbp"]) for a in all_alts)

    if abs(minutes - fastest) < 1e-9:
        time_part = "fastest mode"
    else:
        time_part = (
            f"{_fmt_min(minutes - fastest)} min slower than the fastest mode"
        )
    if abs(cost - cheapest) < 1e-9:
        cost_part = "cheapest"
    else:
        cost_part = (
            f"{_fmt_gbp(cost - cheapest)} more expensive than the cheapest mode"
        )

    return (
        f"{alt['name']}: {_fmt_min(minutes)} min ({time_part}), "
        f"GBP {_fmt_gbp(cost)} ({cost_part})."
    )


def criteria_for_variant(
    variant: str, alts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build criteria for an LPMC representation (R0_raw / R1 / R2)."""
    if variant == "R0_raw":
        return {a["name"]: _raw_description(a) for a in alts}
    if variant == "R1_structured":
        return {a["name"]: _structured_description(a) for a in alts}
    if variant == "R2_relative":
        return {a["name"]: _relative_description(a, alts) for a in alts}
    raise ValueError(f"Unsupported LPMC representation: {variant}")


# ---------------------------------------------------------------------------
# State / questions / task construction
# ---------------------------------------------------------------------------


def state_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "context": STATE_CONTEXT,
        "traveler": {
            "trip_purpose": int(row["purpose"]),
            "age": int(row["age"]),
            "female": bool(int(row["female"])),
            "driving_license": bool(int(row["driving_license"])),
            "car_ownership": int(row["car_ownership"]),
            "start_time_h": round(float(row["start_time"]), 2),
            "distance_km": round(float(row["distance"]) / 1000.0, 2),
        },
        "units": STATE_UNITS,
    }


def build_questions(
    row: Mapping[str, Any], variants: Iterable[str]
) -> dict[str, Any]:
    alts = alternatives_for_row(row)
    questions: dict[str, Any] = {}
    for qid in variants:
        representation, framing = VARIANTS_LPMC[qid]
        questions[qid] = {
            "type": "choice",
            "instructions": FRAMING_LPMC[framing],
            "criteria": criteria_for_variant(representation, alts),
        }
    return questions


def _iter_keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _iter_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_keys(item)


def validate_payload(
    payload: dict[str, Any],
    row: Mapping[str, Any],
    question_ids: list[str],
    label: str,
    model: str = DEFAULT_MODEL,
) -> None:
    """Fail fast on leakage, bad labels, malformed criteria or long prompts."""
    if payload["model"] != model:
        raise AssertionError("Unexpected model id")
    if set(payload["questions"]) != set(question_ids):
        raise AssertionError("Question ids do not match")
    if label not in MODES:
        raise AssertionError(f"Label {label!r} is not one of {MODES}")

    # Key-name check (not a blanket substring check: normal words such as
    # "choose" are legitimate inside F1's instructions).
    leaked_keys = set(_iter_keys(payload)) & FORBIDDEN_KEYS
    if leaked_keys:
        raise AssertionError(f"Target/metadata keys leaked into payload: {leaked_keys}")
    serialized = json.dumps(payload, ensure_ascii=False)
    for forbidden in FORBIDDEN_SUBSTRINGS:
        if forbidden in serialized:
            raise AssertionError(f"Target/metadata leaked into payload: {forbidden}")

    for qid, question in payload["questions"].items():
        representation = VARIANTS_LPMC[qid][0]
        if question["type"] != "choice":
            raise AssertionError(f"{qid}: not a choice question")
        instructions = question["instructions"]
        if not instructions or len(instructions) > 300:
            raise AssertionError(f"{qid}: suspicious instruction length")
        criteria = question["criteria"]
        if set(criteria) != set(MODES):
            raise AssertionError(
                f"{qid}: criteria keys {sorted(criteria)} != {MODES}"
            )
        if label not in criteria:
            raise AssertionError(f"{qid}: observed label missing from criteria")
        for mode, value in criteria.items():
            if representation in ("R0_raw", "R2_relative"):
                if not isinstance(value, str) or not value:
                    raise AssertionError(f"{qid}/{mode}: expected non-empty string")
                if not value.startswith(f"{mode}:"):
                    raise AssertionError(f"{qid}/{mode}: description must name the mode")
            else:
                if not isinstance(value, dict):
                    raise AssertionError(f"{qid}/{mode}: expected dict")
                required = {"mode", "travel_time_min", "cost_gbp"}
                if not required <= set(value):
                    raise AssertionError(f"{qid}/{mode}: missing {required - set(value)}")
                if value["mode"] != mode:
                    raise AssertionError(f"{qid}/{mode}: mode field mismatch")
                if mode == "PT" and "interchanges" not in value:
                    raise AssertionError(f"{qid}: PT needs interchanges")
                if mode == "CAR" and "traffic_factor" not in value:
                    raise AssertionError(f"{qid}: CAR needs traffic_factor")


def make_bundled_task(
    row: Mapping[str, Any],
    *,
    variants: list[str],
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    label = MODE_BY_CODE[int(row["travel_mode"])]
    payload = {
        "model": model,
        "state": state_for_row(row),
        "questions": build_questions(row, variants),
    }
    validate_payload(payload, row, variants, label, model=model)
    split = str(row["split"])
    request_id = (
        f"lpmc_{split}_bundle_id{int(row['household_id'])}_"
        f"{int(row['person_n'])}_r{int(row['trip_id'])}"
    )
    return {
        "request_id": request_id,
        "payload": payload,
        "meta": {
            "dataset": DATASET,
            "source_trip_id": int(row["trip_id"]),
            "person_id": str(row["person_id"]),
            "split": split,
            "label": label,
            "question_ids": list(variants),
            "bundle": True,
        },
    }


def build_tasks(
    df: pd.DataFrame, variants: list[str], model: str = DEFAULT_MODEL
) -> list[dict[str, Any]]:
    if not variants:
        raise ValueError("No variants requested")
    unknown = [v for v in variants if v not in VARIANTS_LPMC]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}")
    rows = df.to_dict("records")
    return [make_bundled_task(row, variants=variants, model=model) for row in rows]


def serialize_tasks(tasks: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)


def _payload_bytes(task: dict[str, Any]) -> int:
    return len(json.dumps(task["payload"], ensure_ascii=False).encode("utf-8"))


def make_manifest(
    df: pd.DataFrame,
    tasks: list[dict[str, Any]],
    *,
    split: str,
    variants: list[str],
    source: str,
    seed: int,
) -> dict[str, Any]:
    sizes = [_payload_bytes(t) for t in tasks]
    total_bytes = sum(sizes)
    labels = df["travel_mode"].map(MODE_BY_CODE)
    counts = labels.value_counts()
    person_ids = set(df["person_id"])
    return {
        "dataset": DATASET,
        "split": split,
        "source": str(source),
        "model": DEFAULT_MODEL,
        "bundle": True,
        "split_rule": (
            "test: travel_year>=2014; train/valid: travel_year<=2013 split "
            "80/20 over person_id (household_id_person_n) with seed=42"
        ),
        "seed": seed,
        "n_requests": len(tasks),
        "n_questions": sum(len(t["payload"]["questions"]) for t in tasks),
        "n_persons": len(person_ids),
        "variants": list(variants),
        "label_distribution": {
            mode: int(counts.get(mode, 0)) for mode in MODES
        },
        "label_share": {
            mode: round(float(counts.get(mode, 0)) / len(tasks), 6) for mode in MODES
        },
        "mean_payload_bytes": round(total_bytes / len(tasks), 1),
        "max_payload_bytes": max(sizes),
        "total_payload_bytes": total_bytes,
        "estimated_input_tokens_total": round(total_bytes / 4, 1),
        "estimated_input_tokens_per_request": round(
            total_bytes / 4 / len(tasks), 1
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_one(
    df: pd.DataFrame,
    *,
    split: str,
    variants: list[str],
    out: Path,
    source: str,
    seed: int,
    determinism_check: bool,
) -> dict[str, Any]:
    part = df.loc[df["split"] == split].reset_index(drop=True)
    if part.empty:
        raise SystemExit(f"No rows for split={split!r}")
    if set(part["split"]) != {split}:
        raise AssertionError("Unexpected split values")

    tasks = build_tasks(part, variants)
    text = serialize_tasks(tasks)

    if determinism_check:
        # A second, independent build of the same input must be byte-identical.
        again = serialize_tasks(build_tasks(part, variants))
        if again != text:
            raise AssertionError("Non-deterministic build: outputs differ")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if out.read_text(encoding="utf-8") != text:
        raise AssertionError("File round-trip mismatch")

    manifest = make_manifest(
        part, tasks, split=split, variants=variants, source=source, seed=seed
    )
    manifest_path = out.with_name(out.stem + "_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nWrote {len(tasks)} requests to {out}")
    print(f"Wrote manifest to {manifest_path}\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=None, help="output JSONL for a single run")
    parser.add_argument(
        "--split", choices=["train", "valid", "test"], default=None
    )
    parser.add_argument(
        "--variants",
        default=None,
        help=f"comma-separated question ids (default: all {list(VARIANTS_LPMC)})",
    )
    parser.add_argument(
        "--preset",
        choices=["main", "extra", "valid", "all"],
        default=None,
        help="canonical bundles; 'all' writes main + extra + valid",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--determinism-check",
        action="store_true",
        default=True,
        help="build every output twice and require byte-identical results",
    )
    parser.add_argument(
        "--no-determinism-check", dest="determinism_check", action="store_false"
    )
    args = parser.parse_args()

    # The variant names must stay aligned with the Swissmetro ones.
    for qid, pair in VARIANTS_LPMC.items():
        if VARIANTS.get(qid) != pair:
            raise SystemExit(
                f"{qid}: VARIANTS_LPMC {pair} != build_tasks.VARIANTS {VARIANTS.get(qid)}"
            )

    df = add_splits(load_lpmc(args.data), seed=args.seed)

    # Report the person-overlap audit (required to be empty).
    persons_by_split = {
        split: set(df.loc[df["split"] == split, "person_id"])
        for split in ("train", "valid", "test")
    }
    overlap = {
        "train_test": len(persons_by_split["train"] & persons_by_split["test"]),
        "valid_test": len(persons_by_split["valid"] & persons_by_split["test"]),
        "train_valid": len(persons_by_split["train"] & persons_by_split["valid"]),
    }
    if any(overlap.values()):
        raise AssertionError(f"Person overlap between splits: {overlap}")
    print(
        "Person overlap (train/test, valid/test, train/valid): "
        f"{overlap['train_test']}, {overlap['valid_test']}, {overlap['train_valid']}"
    )
    for split in ("train", "valid", "test"):
        part = df.loc[df["split"] == split]
        print(
            f"  {split}: {len(part)} rows, {part['person_id'].nunique()} persons, "
            f"years {[int(y) for y in sorted(part['travel_year'].unique())]}"
        )

    jobs: list[tuple[Path, str, list[str]]] = []
    if args.preset == "all":
        for name in ("main", "extra", "valid"):
            preset = PRESETS[name]
            jobs.append(
                (Path(preset["out"]), preset["split"], list(preset["variants"]))
            )
    elif args.preset is not None:
        preset = PRESETS[args.preset]
        out = Path(args.out) if args.out else Path(preset["out"])
        jobs.append((out, preset["split"], list(preset["variants"])))
    else:
        if args.out is None:
            raise SystemExit("--out is required without --preset")
        split = args.split or "test"
        variants = (
            [v.strip() for v in args.variants.split(",") if v.strip()]
            if args.variants
            else list(VARIANTS_LPMC)
        )
        jobs.append((Path(args.out), split, variants))

    for out, split, variants in jobs:
        _write_one(
            df,
            split=split,
            variants=variants,
            out=out,
            source=args.data,
            seed=args.seed,
            determinism_check=args.determinism_check,
        )


if __name__ == "__main__":
    main()
