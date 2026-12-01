# Typed Decision Models for Transportation

Research code for evaluating **typed decision APIs** — TypeSafe JEV and
compatible "Decisions"-style endpoints — on discrete travel-mode choice and
closed-loop traffic-signal control.

A typed decision API takes a structured `state` plus a set of typed questions
and returns a selected option, a probability-like distribution over options, and
a confidence. This repository contains the task builders, strict API clients,
evaluation/reliability analyses, and the SUMO-RL control harness used to study
when such interfaces are accurate, robust, cheap, and safe enough to use.

> **Code-only artifact.** Datasets, API keys, raw model responses, result tables,
> figures, and the manuscript are **not** included. See [DATA.md](DATA.md) for
> the public datasets and how to place them.

## What is included

| Area | Modules |
|---|---|
| Typed-decision client | `src/jev_client.py` (TypeSafe, OpenRouter, reseller envelopes; strict schema validation) |
| Task construction | `src/build_tasks.py` (Swissmetro), `src/build_tasks_lpmc.py` (LPMC) |
| Run harness | `src/run_tasks.py` (resumable, bounded concurrency, dry-run cost estimate) |
| Chat LLM baseline | `src/run_llm_predict.py`, `src/control/llm_client.py` |
| Metrics | `src/evaluate.py`, `src/evaluate_llm_predict.py` |
| Conventional baselines | `scripts/run_swissmetro_baseline.py`, `src/lpmc_mnl.py` |
| Reliability / fallback | `src/probability_gate.py`, `src/reliability_common.py`, `src/analyze_predict_fallback.py`, `src/analyze_fallback_value.py` |
| Pre-registered analyses | `src/exp_e1_scores.py` … `src/exp_e4_cross_table.py`, `src/exp_a_*.py` |
| Control benchmark | `src/control/*.py` (SUMO-RL, fixed-time / MaxPressure / greedy / JEV / LLM / PPO / DQN) |
| Control analyses | `src/analyze_control_*.py`, `src/compare_control_models.py` |
| Tests | `src/test_probability_gate.py` |

## Repository layout

```text
.
├── src/                     # prediction pipeline + paper-stage analyses
│   └── control/             # SUMO-RL closed-loop benchmark
├── scripts/
│   ├── prepare_swissmetro.py
│   └── run_swissmetro_baseline.py
├── data/
│   ├── raw/                 # downloaded public datasets (git-ignored)
│   └── processed/           # derived CSVs (git-ignored)
├── tasks/                   # generated request JSONL (git-ignored)
├── runs/                    # raw API responses (git-ignored)
└── results/                 # metrics, tables, figures (git-ignored)
```

All paths in the code are relative to the repository root, so run commands from
there.

## Installation

Python 3.10+ is required (the experiments were run on Python 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then edit .env; never commit it
```

For the SUMO control benchmark:

```bash
pip install -r requirements-control.txt
python -c "import sumo; print('SUMO_HOME =', __import__('os').environ['SUMO_HOME'])"
```

If `sumo_rl` complains that `SUMO_HOME` is not set, import `sumo` first (the
scripts do) or export the path printed above.

## Data

The two datasets are public research data and are **not redistributed** in this
repository. Download them from the original source and put them under
`data/raw/`:

```bash
mkdir -p data/raw
curl -L -o data/raw/swissmetro.dat https://transp-or.epfl.ch/data/swissmetro.dat
curl -L -o data/raw/lpmc.dat       https://transp-or.epfl.ch/data/lpmc.dat
```

See [DATA.md](DATA.md) for citations, expected schemas, checksums, and split
rules.

## Quick start: Swissmetro travel choice

```bash
# 1. Clean the raw Swissmetro table and create respondent-level splits.
python scripts/prepare_swissmetro.py \
    --input data/raw/swissmetro.dat \
    --output data/processed/swissmetro_output

# 1b. Fit the restricted MNL baseline on the same split.
python scripts/run_swissmetro_baseline.py

# 2. Build a 240-row pilot with seven representation/framing variants per row.
python src/build_tasks.py \
    --out tasks/swissmetro_val_pilot_bundle.jsonl \
    --split val --total 240 --per-class 80

# 3. Validate payloads and estimate cost without an API key.
python src/run_tasks.py \
    --tasks tasks/swissmetro_val_pilot_bundle.jsonl \
    --out runs/pilot_sm --dry-run

# 4. Run a small live batch (needs TYPESAFE_API_KEY in .env or the environment).
python src/run_tasks.py \
    --tasks tasks/swissmetro_val_pilot_bundle.jsonl \
    --out runs/pilot_sm --concurrency 4 --limit 10

# 5. Evaluate accuracy, NLL, Brier, ECE, share error and macro-F1.
python src/evaluate.py \
    --responses runs/pilot_sm/responses.jsonl \
    --tasks tasks/swissmetro_val_pilot_bundle.jsonl \
    --out results/pilot_sm
```

`run_tasks.py` is append-only and resumable: successful request ids are skipped
on rerun, failed requests are retried.

## LPMC travel choice

```bash
# Build the canonical bundles (test 2014–15; valid 2012–13, person-disjoint).
python src/build_tasks_lpmc.py --preset all

# Estimate the conventional four-mode MNL benchmark.
python src/lpmc_mnl.py --data data/raw/lpmc.dat \
    --out-dir results/lpmc --bootstrap 1000

# Run a subset of the test bundle through the typed API.
python src/run_tasks.py \
    --tasks tasks/lpmc_test_bundle_main.jsonl \
    --out runs/lpmc_test_main --concurrency 4 --limit 10
```

The LPMC split is a temporal holdout (2014–15 test) with traveller-level
disjointness; the builder asserts that no traveller appears in more than one
split. The four modes (walk, cycle, public transport, car) are kept as recorded
in the codebook — do not prune the choice set with licence/car-ownership flags.

## Traffic-signal control (SUMO-RL)

```bash
# Smoke test: one intersection, 100 decision steps.
python src/control/sumo_smoke.py --scenario 2way --steps 100

# Conventional baselines: fixed-time, MaxPressure, same-state greedy.
python src/control/run_baselines.py \
    --scenario 2way --policy maxpressure --seeds 42 43 44 --seconds 300 \
    --out results/control/2way_mp.csv

# Zero-shot typed controller.
python src/control/run_jev.py \
    --scenario 2way --seconds 300 --seeds 42 \
    --out results/control/2way_jev.csv

# Closed-loop selective fallback. `mp` needs neither an API key nor thresholds;
# `gate` additionally needs thresholds calibrated from cached pure-typed runs
# (see src/control/calibrate_thresholds.py).
python src/control/run_fallback.py \
    --scenario 2way --policy mp --seeds 42 \
    --out results/probability_fallback/control/c0_mp
```

Scenarios (`2way`, `cologne1`, `2x2`, `cologne3`) come from the `sumo-rl` and
`sumo-data` packages; no network files need to be downloaded separately.
`src/control/run_fallback.py` implements pure typed, pure MaxPressure, an entropy
gate, and a matched random gate in independent rollouts.

RL baselines (PPO/DQN) are optional:

```bash
pip install -r requirements-rl.txt
python src/control/train_ppo.py --scenario 2way --timesteps 100000 --seed 42 \
    --out results/control/ppo_2way.csv \
    --model-out models/ppo_2way.zip
```

## Paper-stage analyses

The `src/analyze_*.py`, `src/exp_*.py`, `src/plot_*.py`, and
`src/build_section6_table.py` scripts reproduce specific tables and figures.
They read the canonical artifact layout under `results/` and `runs/` (for
example `results/probability_fallback/...`) and write their outputs there. Use
`--help` on each script for its expected inputs; the module docstrings state the
design and the pre-registered protocol where applicable.

No cached responses or result tables are shipped. To reproduce a table, rerun
the relevant task bundle to create `runs/*/responses.jsonl`, then run the
analysis script. API calls cost money; always run with `--dry-run` and
`--limit` first.

## Configuration and secrets

- Keys are read from the environment or a `.env` file in the repository root.
  `.env` is git-ignored; `.env.example` lists the supported variables.
- `TYPESAFE_API_KEY` is the default; `JEV_API_KEY` and `OPENROUTER_API_KEY` are
  accepted for alternative endpoints.
- Never commit a key, a `.env`, or a raw `responses.jsonl` containing provider
  output. The `.gitignore` covers these patterns; check `git status` before
  pushing.

## Tests

```bash
python -m unittest src/test_probability_gate.py -v
python -m compileall -q src scripts
```

The gate tests cover entropy bounds, option/action correspondence under
arbitrary returned ordering, coverage endpoints, and deterministic tie handling.

## Citation

If you use this code, please cite the accompanying manuscript (under review):

```bibtex
@misc{typeddecisions2026,
  title  = {Typed Decision Models for Transportation},
  author = {The JEV Typed Decision Project Authors},
  year   = {2026},
  note   = {Code artifact accompanying a manuscript under review}
}
```

Please also cite the datasets as described in [DATA.md](DATA.md).

## License

Code is released under the [MIT License](LICENSE). The datasets are third-party
research data with their own terms and are not covered by this license.
