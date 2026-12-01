"""Control-side log analysis (no new rollouts, no API calls).

Reads the per-decision logs written by ``run_fallback.py`` and produces four
tables and one figure:

1. phase repertoire: what MaxPressure selects versus what the typed controller
   selects and what is actually applied after the min-green constraint;
2. queue conditioning: entropy, agreement and gate retention by queue length;
3. switching: how often the applied phase changes, for every policy;
4. power: what the five-seed design can detect, per cell.

Usage:
    python3 src/analyze_control_logs.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path("results/probability_fallback/control")
OUT = ROOT / "analysis"
FIG = OUT / "figures"
MODELS = {"c2": "Jev", "c2_decisions": "Decisions"}
SCENARIOS = ("cologne1", "2way")
SEEDS = (47, 48, 49, 50, 51)
QUEUE_BINS = [0, 1, 5, 10, 20, 10_000]
QUEUE_LABELS = ["0", "1-4", "5-9", "10-19", "20+"]
GATE_TAG = {0.25: "c025", 0.5: "c05", 0.75: "c075"}


def load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def decision_path(model_dir: str, scenario: str, policy: str) -> Path:
    base = ROOT / model_dir
    if policy == "typed":
        return base / f"{scenario}_typed_c1_decisions.parquet"
    return base / f"{scenario}_{policy}_decisions.parquet"


def mp_path(scenario: str) -> Path:
    return ROOT / "c0_mp" / f"{scenario}_mp_seeds47-51_decisions.parquet"


def phase_shares(frame: pd.DataFrame, column: str) -> dict[str, float]:
    s = frame[column].dropna().astype(int)
    return {str(k): float(v) for k, v in s.value_counts(normalize=True).sort_index().items()}


def repertoire() -> pd.DataFrame:
    rows = []
    for scenario in SCENARIOS:
        mp = load(mp_path(scenario))
        mp = mp[mp.seed.isin(SEEDS)]
        for model_dir, model in MODELS.items():
            typed = load(decision_path(model_dir, scenario, "typed"))
            typed = typed[typed.seed.isin(SEEDS)]
            agree = float(typed["phase_agrees_with_mp"].mean())
            rows.append({
                "scenario": scenario, "model": model, "n": len(typed),
                "mp_share": phase_shares(mp, "mp_action"),
                "typed_selected_share": phase_shares(typed, "selected_action"),
                "typed_applied_share": phase_shares(typed, "applied_action"),
                "agreement_with_mp": agree,
                "constraint_override_share": float(typed["constraint_override"].mean())
                if "constraint_override" in typed and typed["constraint_override"].notna().any() else np.nan,
                "entropy_median": float(typed["uncertainty_entropy"].median()),
            })
    out = []
    for r in rows:
        for phase in sorted(set(r["mp_share"]) | set(r["typed_applied_share"])):
            out.append({
                "scenario": r["scenario"], "model": r["model"], "phase": phase,
                "mp_share": r["mp_share"].get(phase, 0.0),
                "typed_selected_share": r["typed_selected_share"].get(phase, 0.0),
                "typed_applied_share": r["typed_applied_share"].get(phase, 0.0),
                "agreement_with_mp": r["agreement_with_mp"],
                "constraint_override_share": r["constraint_override_share"],
                "n": r["n"],
            })
    return pd.DataFrame(out)


def queue_conditioning() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entropy, agreement and gate retention by queue length at the junction."""
    detail_rows, gate_rows = [], []
    for scenario in SCENARIOS:
        for model_dir, model in MODELS.items():
            typed = load(decision_path(model_dir, scenario, "typed"))
            typed = typed[typed.seed.isin(SEEDS)].copy()
            typed["queue_bin"] = pd.cut(typed["queue_before"], QUEUE_BINS, labels=QUEUE_LABELS, right=False)
            for bucket, group in typed.groupby("queue_bin", observed=True):
                detail_rows.append({
                    "scenario": scenario, "model": model, "queue_bin": str(bucket),
                    "n": len(group),
                    "entropy_median": float(group["uncertainty_entropy"].median()),
                    "agreement_with_mp": float(group["phase_agrees_with_mp"].mean()),
                })
            for coverage in sorted({1.0, 0.5, 0.25}):
                policy = "typed" if coverage == 1.0 else f"gate_{GATE_TAG[coverage]}"
                path = decision_path(model_dir, scenario, policy)
                if not path.exists():
                    continue
                gate = load(path)
                gate = gate[gate.seed.isin(SEEDS)]
                gate = gate[gate.get("eligible_for_gate", True).fillna(True).astype(bool)]
                gate = gate.copy()
                gate["queue_bin"] = pd.cut(gate["queue_before"], QUEUE_BINS, labels=QUEUE_LABELS, right=False)
                for bucket, group in gate.groupby("queue_bin", observed=True):
                    kept = group[group["gate_choice"] == "typed"]
                    gate_rows.append({
                        "scenario": scenario, "model": model, "coverage": coverage,
                        "queue_bin": str(bucket), "n": len(group),
                        "retained_share": float(len(kept) / len(group)) if len(group) else np.nan,
                        "kept_agrees_with_mp": float(kept["phase_agrees_with_mp"].mean()) if len(kept) else np.nan,
                    })
    return pd.DataFrame(detail_rows), pd.DataFrame(gate_rows)


def switching() -> pd.DataFrame:
    rows = []
    for scenario in SCENARIOS:
        mp = load(mp_path(scenario))
        mp = mp[mp.seed.isin(SEEDS)].copy()
        variants = [("MaxPressure", mp)]
        for model_dir, model in MODELS.items():
            typed = load(decision_path(model_dir, scenario, "typed"))
            variants.append((f"{model} typed", typed[typed.seed.isin(SEEDS)].copy()))
            for coverage in (0.25, 0.50, 0.75):
                path = decision_path(model_dir, scenario, f"gate_{GATE_TAG[coverage]}")
                if path.exists():
                    gate = load(path)
                    variants.append((f"{model} gate c={coverage:.2f}", gate[gate.seed.isin(SEEDS)].copy()))
        for label, frame in variants:
            frame = frame.sort_values(["seed", "step"])
            frame["changed"] = frame.groupby(["seed", "tl_id"])["applied_action"].diff().fillna(0).ne(0)
            rows.append({
                "scenario": scenario, "policy": label,
                "n_decisions": len(frame),
                "switch_rate": float(frame["changed"].mean()),
                "mean_decisions_per_seed": float(len(frame) / frame.seed.nunique()),
                "switches_per_360_steps": float(frame["changed"].sum() / frame.seed.nunique()
                                                / max(1.0, len(frame) / frame.seed.nunique()) * 360),
            })
    return pd.DataFrame(rows)


def power() -> pd.DataFrame:
    pairs = [("cologne1", "c2", "cologne1", "Jev"),
             ("cologne1", "c2_decisions", "cologne1", "Decisions"),
             ("2way", "c2", "2way", "Jev"),
             ("2way", "c2_decisions", "2way", "Decisions")]
    rows = []
    for scenario, model_dir, stem, model in pairs:
        gate = pd.read_csv(ROOT / model_dir / f"{stem}_gate_c05.csv").set_index("seed")["system_mean_waiting_time"]
        rnd = pd.read_csv(ROOT / model_dir / f"{stem}_random_c05.csv").set_index("seed")["system_mean_waiting_time"]
        diff = (gate - rnd).dropna()
        n = len(diff)
        sd = float(diff.std(ddof=1))
        mde = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * sd / np.sqrt(n))
        need = float(((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * sd / abs(diff.mean())) ** 2) if diff.mean() else np.inf
        rows.append({"scenario": scenario, "model": model, "n_seeds": n,
                     "paired_mean_diff_s": float(diff.mean()), "paired_sd_s": sd,
                     "mde_80pct_power_s": mde, "seeds_needed_for_observed": need,
                     "median_diff_s": float(np.median(diff)),
                     "seeds_negative": int((diff < 0).sum()), "seeds_positive": int((diff > 0).sum()),
                     "per_seed": ",".join(f"{v:+.3f}" for v in diff.tolist())})
    return pd.DataFrame(rows)


def figure(queue_detail: pd.DataFrame, gate_table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    for (scenario, model), group in queue_detail.groupby(["scenario", "model"]):
        order = [l for l in QUEUE_LABELS if l in set(group.queue_bin)]
        g = group.set_index("queue_bin").loc[order]
        ax.plot(range(len(g)), g["agreement_with_mp"], "o-", ms=4, lw=1.3, label=f"{scenario} {model}")
    ax.set_xticks(range(len(QUEUE_LABELS)))
    ax.set_xticklabels(QUEUE_LABELS, fontsize=7)
    ax.set_xlabel("queued vehicles at the junction (before the decision)", fontsize=8)
    ax.set_ylabel("agreement with MaxPressure", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    sub = gate_table[(gate_table.scenario == "cologne1") & (gate_table.coverage < 1.0)]
    for (model, coverage), group in sub.groupby(["model", "coverage"]):
        order = [l for l in QUEUE_LABELS if l in set(group.queue_bin)]
        g = group.set_index("queue_bin").loc[order]
        ax.plot(range(len(g)), g["retained_share"], "o-", ms=4, lw=1.2, label=f"{model} c={coverage:.2f}")
    ax.set_xticks(range(len(QUEUE_LABELS)))
    ax.set_xticklabels(QUEUE_LABELS, fontsize=7)
    ax.set_xlabel("queued vehicles at the junction (before the decision)", fontsize=8)
    ax.set_ylabel("share of typed decisions retained", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "control_log_analysis.pdf", bbox_inches="tight")
    fig.savefig(FIG / "control_log_analysis.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rep = repertoire()
    detail, gate_table = queue_conditioning()
    sw = switching()
    pw = power()
    rep.to_csv(OUT / "phase_repertoire.csv", index=False)
    detail.to_csv(OUT / "queue_conditioning_typed.csv", index=False)
    gate_table.to_csv(OUT / "queue_conditioning_gate.csv", index=False)
    sw.to_csv(OUT / "switching.csv", index=False)
    pw.to_csv(OUT / "power.csv", index=False)
    figure(detail, gate_table)

    pd.set_option("display.width", 190)
    print("=== phase repertoire ===")
    print(rep.round(3).to_string(index=False))
    print("\n=== queue conditioning (typed-only) ===")
    print(detail.round(3).to_string(index=False))
    print("\n=== gate retention by queue length ===")
    print(gate_table.round(3).to_string(index=False))
    print("\n=== switching ===")
    print(sw.round(3).to_string(index=False))
    print("\n=== power ===")
    print(pw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
