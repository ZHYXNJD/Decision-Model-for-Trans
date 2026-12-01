"""Two extra seeds for the 2way / GPT Decisions / gate-at-0.50 cell.

Reads the original five-seed CSVs and the extension CSVs, and reports the paired
gate-minus-random comparison on seven seeds.  The extension and its stopping rule
were pre-registered in section 9 of the experiment protocol.

Usage:
    python3 src/analyze_control_extension.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("results/probability_fallback/control/c2_decisions")
OUT = Path("results/probability_fallback/control/analysis")


def per_seed(paths: list[Path]) -> pd.Series:
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("seed")
    return frame.set_index("seed")["system_mean_waiting_time"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate = per_seed([ROOT / "2way_gate_c05.csv", ROOT / "2way_gate_c05_ext.csv"])
    rnd = per_seed([ROOT / "2way_random_c05.csv", ROOT / "2way_random_c05_ext.csv"])
    diff = (gate - rnd).dropna()
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    t_stat, t_p = stats.ttest_1samp(diff, 0.0)
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    positive = int((diff > 0).sum())
    sign_p = float(2 * stats.binom.cdf(min(positive, n - positive), n, 0.5))
    rng = np.random.default_rng(20261121)
    boot = np.array([rng.choice(diff.to_numpy(), n, replace=True).mean() for _ in range(5000)])
    rows = {
        "cell": "2way / GPT Decisions / gate c=0.50",
        "n_seeds": n,
        "seeds": ",".join(str(s) for s in diff.index),
        "per_seed_diff_s": ",".join(f"{v:+.3f}" for v in diff.tolist()),
        "mean_diff_s": mean,
        "median_diff_s": float(np.median(diff)),
        "sd_diff_s": sd,
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "positive_seeds": positive,
        "negative_seeds": int((diff < 0).sum()),
        "paired_t_p": float(t_p),
        "wilcoxon_p": float(w_p),
        "sign_test_p": sign_p,
        "gate_mean_s": float(gate.mean()),
        "random_mean_s": float(rnd.mean()),
        "mp_mean_s": 5.9546,
    }
    frame = pd.DataFrame([rows])
    frame.to_csv(OUT / "extension_2way_decisions.csv", index=False)
    pd.set_option("display.width", 200)
    print(frame.T.to_string())


if __name__ == "__main__":
    main()
