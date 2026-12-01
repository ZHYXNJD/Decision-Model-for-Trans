"""Closed-loop fallback results (spec §4 C2): coverage curves, paired tests, tail risk.

Reads the per-seed CSVs written by ``src/control/run_fallback.py`` and produces
one coverage table plus the primary figure.  Every comparison is paired on the
traffic-demand seed; means are reported together with median and worst seed,
because cologne-type scenarios are heavy-tailed (a single seed can collapse).

Usage:
    python3 src/analyze_control_fallback.py \
        --c2-dir results/probability_fallback/control/c2 \
        --out results/probability_fallback/control/c2
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

POLICY_ORDER = ["typed", "gate", "random"]


def label(row: pd.Series) -> str:
    name = str(row["policy_name"])
    if name in ("gate", "random") and pd.notna(row.get("requested_coverage")):
        return f"{name}_c{row['requested_coverage']:.2f}"
    return name


def load(c2_dir: Path, scenario: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(c2_dir.glob(f"{scenario}_*.csv"))]
    if not frames:
        raise SystemExit(f"no C2 results for {scenario} in {c2_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["config"] = df.apply(label, axis=1)
    return df


def summarise(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    rows = []
    for config, group in df.groupby("config"):
        w = pd.to_numeric(group["system_mean_waiting_time"], errors="coerce")
        rows.append(
            {
                "scenario": scenario,
                "config": config,
                "policy_name": group["policy_name"].iloc[0],
                "coverage_target": group["requested_coverage"].iloc[0],
                "n_seeds": int(w.notna().sum()),
                "realized_coverage": float(pd.to_numeric(group["realized_coverage"], errors="coerce").mean()),
                "waiting_mean": float(w.mean()),
                "waiting_sd": float(w.std(ddof=1)),
                "waiting_median": float(w.median()),
                "waiting_worst": float(w.max()),
                "waiting_per_seed": ",".join(f"{v:.3f}" for v in w),
                "seeds": ",".join(str(int(s)) for s in sorted(group["seed"].unique())),
                "completion_mean": float(pd.to_numeric(group["completion_rate"], errors="coerce").mean()),
                "agreement_mean": float(pd.to_numeric(group["action_agreement_rate"], errors="coerce").mean()),
                "api_cost_total": float(pd.to_numeric(group["total_api_cost_usd"], errors="coerce").sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("realized_coverage", na_position="first")


def paired(df: pd.DataFrame, scenario: str, log: list[dict]) -> None:
    wide = df.pivot_table(index="seed", columns="config", values="system_mean_waiting_time")
    gates = [c for c in wide.columns if c.startswith("gate_")]
    for gate in sorted(gates):
        target = gate.replace("gate_", "random_")
        if target not in wide.columns:
            continue
        a, b = wide[gate].dropna(), wide[target].dropna()
        common = a.index.intersection(b.index)
        if len(common) < 3:
            continue
        diff = (a.loc[common] - b.loc[common]).to_numpy()
        try:
            p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else float("nan")
        except ValueError:
            p = float("nan")
        log.append(
            {
                "scenario": scenario,
                "comparison": f"{gate} - {target}",
                "n_pairs": int(len(common)),
                "mean_diff_s": round(float(diff.mean()), 4),
                "median_diff_s": round(float(np.median(diff)), 4),
                "per_seed_diff": ",".join(f"{v:+.3f}" for v in diff),
                "se_diff": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4) if len(diff) > 1 else float("nan"),
                "wilcoxon_p": p,
                "sign_positive": int((diff > 0).sum()),
            }
        )


def plot(summary: pd.DataFrame, df: pd.DataFrame, scenario: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    typed = summary[summary.config == "typed"].iloc[0]

    # Medians, not means: one collapsing seed makes the mean the wrong summary
    # for these scenarios (see the C2 README).  Per-seed points are drawn
    # separately so the tail stays visible.
    for policy, style in (("gate", "o-"), ("random", "s--")):
        sub = summary[(summary.policy_name == policy)].sort_values("realized_coverage")
        if sub.empty:
            continue
        ax.plot(sub["realized_coverage"], sub["waiting_median"], style,
                label=f"{policy} gate (median)")

    # per-seed points for the entropy gate: the tail is the story here
    for policy, color in (("gate", "tab:blue"), ("random", "tab:orange")):
        rows = df[df.policy_name == policy].copy()
        rows = rows.assign(cov=pd.to_numeric(rows["realized_coverage"], errors="coerce"))
        ax.scatter(rows["cov"], rows["system_mean_waiting_time"], s=14, color=color, alpha=0.5,
                   label=f"{policy}, per seed")

    mp = summary[summary.config == "mp"]
    if not mp.empty:
        ax.axhline(float(mp["waiting_median"].iloc[0]), color="tab:green", ls=":",
                   label="pure MP (c=0)")
    ax.axhline(typed["waiting_median"], color="tab:red", ls=":", label="pure typed (c=1)")
    ax.set_xlabel("realized typed coverage")
    ax.set_ylabel("system mean waiting time (s)")
    ax.set_title(f"{scenario}: closed-loop selective fallback")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c2-dir", default="results/probability_fallback/control/c2")
    parser.add_argument("--out", default="results/probability_fallback/control/c2")
    args = parser.parse_args()
    c2_dir, out = Path(args.c2_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summaries, paired_log = [], []
    for scenario in ("cologne1", "2way"):
        try:
            df = load(c2_dir, scenario)
        except SystemExit as exc:
            print(f"  skipping {scenario}: {exc}")
            continue
        summary = summarise(df, scenario)
        summaries.append(summary)
        paired(df, scenario, paired_log)
        # pure MP endpoint (c=0) from the zero-cost arm, when available
        mp_path = c2_dir.parent / "c0_mp" / f"{scenario}_mp_seeds47-51.csv"
        if mp_path.exists():
            mp = pd.read_csv(mp_path)
            summaries.append(
                pd.DataFrame(
                    [
                        {
                            "scenario": scenario,
                            "config": "mp",
                            "policy_name": "mp",
                            "coverage_target": 0.0,
                            "n_seeds": len(mp),
                            "realized_coverage": 0.0,
                            "waiting_mean": float(mp.system_mean_waiting_time.mean()),
                            "waiting_sd": float(mp.system_mean_waiting_time.std(ddof=1)),
                            "waiting_median": float(mp.system_mean_waiting_time.median()),
                            "waiting_worst": float(mp.system_mean_waiting_time.max()),
                            "waiting_per_seed": ",".join(f"{v:.3f}" for v in mp.system_mean_waiting_time),
                            "seeds": ",".join(str(int(s)) for s in sorted(mp.seed)),
                            "completion_mean": float(mp.completion_rate.mean()),
                            "agreement_mean": 1.0,
                            "api_cost_total": 0.0,
                        }
                    ]
                )
            )
        plot(summary, df, scenario, out / f"control_waiting_vs_coverage_{scenario}.pdf")

    all_summary = pd.concat(summaries, ignore_index=True)
    all_summary.to_csv(out / "c2_coverage_results.csv", index=False)
    pd.DataFrame(paired_log).to_csv(out / "c2_paired_comparisons.csv", index=False)

    print(all_summary[["scenario", "config", "realized_coverage", "waiting_mean", "waiting_median",
                       "waiting_worst", "completion_mean"]].round(3).to_string(index=False))
    if paired_log:
        print()
        print(pd.DataFrame(paired_log)[["scenario", "comparison", "mean_diff_s", "median_diff_s",
                                        "se_diff", "wilcoxon_p", "sign_positive"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
