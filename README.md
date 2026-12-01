# Typed Decision Models for Transportation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.22926-b31b1b.svg)](https://arxiv.org/abs/2611.22926)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Research codebase for evaluating **typed decision models** (**TypeSafe Jev** and **GPT Decisions**) on two transportation decision tasks: discrete travel-mode choice (**Swissmetro**, **LPMC**) and closed-loop traffic-signal control (**SUMO-RL**). Accompanying code for our preprint ([arXiv:2611.22926](https://arxiv.org/abs/2611.22926)), currently under review.

> **Code-Only Release:** Datasets, API keys, raw model responses, result tables, and the manuscript are **not** included. See [DATA.md](DATA.md) for dataset download instructions, checksums, and split rules.

---

## Research Framework

![Research Framework](assets/framework.png)

The framework evaluates typed decision APIs across three stages:

1. **Transportation Decision Tasks:**
   - **T1 — Travel-Mode Choice (Prediction):** Stated-preference (**Swissmetro**, 3 modes) and revealed-preference (**LPMC**, 4 modes) mode choice.
   - **T2 — Traffic-Signal Control (Sequential Decision):** Closed-loop phase selection in **SUMO-RL** (`2way`, `cologne1`, `2x2`, `cologne3`).
2. **Typed Decision Model:** Given a structured `Context / state`, a `Question`, and `Predefined options`, the model (**TypeSafe Jev** / **GPT Decisions**) returns both a `Selected option` and an `Option probability distribution & Confidence`.
3. **Evaluation — Effectiveness and Reliability:**
   - **A. Decision Effectiveness & Robustness:** Benchmarks prediction accuracy, control performance, input sensitivity (framing/ordering), and cost efficiency against conventional models (MNL, LightGBM, Fixed-Time, MaxPressure), RL models (PPO, DQN), and Chat LLMs.
   - **B. Probability-Informed Reliability:** Assesses whether returned probabilities signal decision reliability, and evaluates **confidence/entropy-based gated fallback** (routing uncertain decisions to MNL or MaxPressure) and **weighted probability fusion**.

---

## Project Overview

| Directory / File | Role | Key Entry Points |
|---|---|---|
| `scripts/` | Swissmetro preprocessing & MNL baseline | `prepare_swissmetro.py`, `run_swissmetro_baseline.py` |
| `src/` | Typed API client, task builders, runners, reliability & paper analyses | `jev_client.py`, `build_tasks*.py`, `run_tasks.py`, `evaluate.py`, `probability_gate.py`, `lpmc_mnl.py`, `exp_*.py`, `analyze_*.py`, `summarize_all_results.py` |
| `src/control/` | SUMO-RL closed-loop control benchmark (baselines, typed, LLM, RL, fallback) | `sumo_smoke.py`, `run_baselines.py`, `run_jev.py`, `run_llm.py`, `run_fallback.py`, `train_ppo.py`, `train_dqn.py` |
| `data/` | Git-ignored local datasets (`raw/` and `processed/`) | See [DATA.md](DATA.md) |
| `tasks/`, `runs/`, `results/` | Git-ignored generated payloads, API caches, tables, and figures | — |

All commands assume you are running from the repository root (`opensource/jev-typed-decision/`).

---

## Installation

Python **3.10+** is required (experiments were run on Python 3.14; CI tests Python 3.11 and 3.12).

```bash
# 1. Core prediction & analysis environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # Fill in your API keys; never commit .env
```

For the **SUMO-RL control benchmark** and optional **RL baselines (PPO / DQN)**:

```bash
# 2. Control benchmark (installs eclipse-sumo, sumo-rl, pettingzoo)
pip install -r requirements-control.txt
python -c "import sumo; print('SUMO_HOME =', __import__('os').environ['SUMO_HOME'])"

# 3. Optional RL baselines
pip install -r requirements-rl.txt
```

### API Keys

Keys are read from environment variables or `.env` in the repository root:

- `TYPESAFE_API_KEY` — default key for TypeSafe Jev (`https://api.typesafe.ai/v1/systemone`)
- `JEV_API_KEY` — alternative key variable accepted by `src/jev_client.py`
- `OPENROUTER_API_KEY` — key for OpenRouter Chat LLM baselines and `/api/alpha/decisions`

---

## Data Setup

Download the two public travel-choice datasets to `data/raw/` (see [DATA.md](DATA.md) for SHA-256 checksums, citations, and split guarantees):

```bash
mkdir -p data/raw
curl -L -o data/raw/swissmetro.dat https://transp-or.epfl.ch/data/swissmetro.dat
curl -L -o data/raw/lpmc.dat       https://transp-or.epfl.ch/data/lpmc.dat
```

---

## Quick Start

### 1. Travel-Mode Choice (Swissmetro & LPMC)

```bash
# Swissmetro: clean data, fit MNL baseline, build bundled tasks, dry-run, run & evaluate
python scripts/prepare_swissmetro.py \
    --input data/raw/swissmetro.dat \
    --output data/processed/swissmetro_output
python scripts/run_swissmetro_baseline.py

python src/build_tasks.py \
    --out tasks/swissmetro_val_pilot_bundle.jsonl \
    --split val --total 240 --per-class 80

python src/run_tasks.py --tasks tasks/swissmetro_val_pilot_bundle.jsonl --out runs/pilot_sm --dry-run
python src/run_tasks.py --tasks tasks/swissmetro_val_pilot_bundle.jsonl --out runs/pilot_sm --concurrency 4 --limit 10
python src/evaluate.py  --responses runs/pilot_sm/responses.jsonl --tasks tasks/swissmetro_val_pilot_bundle.jsonl --out results/pilot_sm
```

```bash
# LPMC: build 2014–15 temporal-holdout bundles & fit 4-mode MNL benchmark
python src/build_tasks_lpmc.py --preset all
python src/lpmc_mnl.py --data data/raw/lpmc.dat --out-dir results/lpmc --bootstrap 1000
python src/run_tasks.py --tasks tasks/lpmc_test_bundle_main.jsonl --out runs/lpmc_test_main --dry-run
```

### 2. Closed-Loop Traffic-Signal Control (SUMO-RL)

Four built-in scenarios: `2way`, `cologne1`, `2x2`, and `cologne3`.

```bash
# Environment smoke test (no API key required)
python src/control/sumo_smoke.py --scenario 2way --steps 100

# Conventional baselines: fixed | maxpressure | greedy
python src/control/run_baselines.py \
    --scenario 2way --policy maxpressure --seeds 42 43 44 --seconds 300 \
    --out results/control/2way_mp.csv

# Zero-shot typed controller (requires API key)
python src/control/run_jev.py \
    --scenario 2way --seconds 300 --seeds 42 \
    --out results/control/2way_jev.csv

# Closed-loop selective fallback: mp | typed | gate | random
python src/control/run_fallback.py \
    --scenario 2way --policy mp --seeds 42 \
    --out results/probability_fallback/control/c0_mp

# Optional: PPO baseline
python src/control/train_ppo.py --scenario 2way --timesteps 100000 --seed 42 \
    --out results/control/ppo_2way.csv --model-out models/ppo_2way.zip
```

### 3. Reliability, Fallback & Paper Analyses

The analysis scripts (`src/analyze_*.py`, `src/exp_*.py`, `src/plot_*.py`, `src/summarize_all_results.py`) read saved outputs under `runs/` and `results/` without making live API calls. Run `--help` on any script for exact arguments:

```bash
python src/analyze_predict_fallback.py --help
python src/analyze_control_fallback.py --help
python src/summarize_all_results.py
```

---

## Testing

```bash
python -m unittest src/test_probability_gate.py -v
python -m compileall -q src scripts
```

---

## Citation

If you use this codebase in your research, please cite the accompanying preprint ([arXiv:2611.22926](https://arxiv.org/abs/2611.22926), currently under review) and the datasets listed in [DATA.md](DATA.md):

```bibtex
@misc{zhang2026typed,
  title         = {When Do Typed Decision Models Work in Transportation? Evidence from Travel Choice and Traffic Signal Control},
  author        = {Zhang, Hongyang and Deng, Boyuan and Feng, Siyuan and Chen, Kai and Zhang, Junbo},
  year          = {2026},
  eprint        = {2611.22926},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.22926},
  note          = {Preprint, under review}
}
```

---

## License

This code is released under the [MIT License](LICENSE). The Swissmetro and LPMC datasets are third-party public research datasets subject to their own terms of use.
