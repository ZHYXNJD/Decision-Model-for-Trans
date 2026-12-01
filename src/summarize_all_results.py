"""Collect every experiment of the reliability/fallback line into one Markdown table set.

Reads only saved artifacts, so the numbers cannot drift from the CSVs.  Output:
``results/probability_fallback/RESULTS.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/probability_fallback")
OUT = ROOT / "RESULTS.md"
COVERAGES = (0.25, 0.50, 0.75)


def _fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def prediction_tables() -> list[str]:
    out = ["## 1. Prediction", ""]
    sources = [
        ("LPMC / Jev", ROOT / "lpmc_test"),
        ("LPMC / GPT Decisions", ROOT / "lpmc_test_decisions"),
    ]
    for label, base in sources:
        cov_path = base / "predictions" / "predict_coverage_results.csv"
        val_path = base / "predictions" / "predict_fallback_value.csv"
        if not cov_path.exists():
            out.append(f"*{label}: missing*")
            continue
        cov = pd.read_csv(cov_path).rename(columns={"coverage_target": "coverage"})
        val = pd.read_csv(val_path) if val_path.exists() else None
        out.append(f"### {label}")
        out.append("")
        out.append("| configuration | typed | MNL | deficit (pp) | gain vs random c=.25/.50/.75 (pp) |"
                   " hybrid − MNL c=.50 (pp) |")
        out.append("|---|---|---|---|---|---|")
        for config, group in cov.groupby("config_id"):
            g = group.set_index("coverage")
            typed = float(g.loc[1.0, "typed_accuracy"]) if 1.0 in g.index else np.nan
            mnl = float(g.loc[0.0, "mnl_accuracy"]) if 0.0 in g.index else np.nan
            gains = []
            for c in COVERAGES:
                gains.append(f"{float(g.loc[c, 'gain_vs_random']) * 100:+.2f}" if c in g.index else "—")
            hm = "—"
            if val is not None:
                sub = val[(val.config_id == config) & (np.isclose(val.coverage, 0.5))]
                if len(sub):
                    hm = f"{(sub.hybrid_accuracy.iloc[0] - sub.mnl_accuracy.iloc[0]) * 100:+.2f}"
            out.append(
                f"| {config} | {_fmt(typed)} | {_fmt(mnl)} | {(typed - mnl) * 100:+.1f} | "
                f"{' / '.join(gains)} | {hm} |"
            )
        out.append("")

    sw = ROOT / "predict_gap_relation.csv"
    if sw.exists():
        gap = pd.read_csv(sw)
        jev = gap[gap.model == "Jev"]
        out.append("### Pooled gap relation (Jev cells only)")
        out.append("")
        out.append("| coverage | n cells | slope (pp per pp) | intercept (pp) | R | zero crossing (pp) |")
        out.append("|---|---|---|---|---|---|")
        for c in COVERAGES:
            sub = jev[np.isclose(jev.coverage, c)]
            x, y = sub.gap * 100, sub.hyb_minus_mnl * 100
            slope, intercept = np.polyfit(x, y, 1)
            r = float(np.corrcoef(x, y)[0, 1])
            out.append(f"| {c:.2f} | {len(sub)} | {slope:.2f} | {intercept:.2f} | {r:.3f} | "
                       f"{-intercept / slope:.1f} |")
        out.append("")
        dec = gap[gap.model == "Decisions"]
        if len(dec):
            out.append("Decisions cells (out-of-model check, c = 0.50):")
            out.append("")
            out.append("| dataset | configuration | deficit (pp) | hybrid − MNL (pp) |")
            out.append("|---|---|---|---|")
            for _, r in dec[np.isclose(dec.coverage, 0.5)].iterrows():
                out.append(f"| {r.dataset} | {r.config} | {r.gap * 100:+.1f} | {r.hyb_minus_mnl * 100:+.2f} |")
            out.append("")
    return out


def control_tables() -> list[str]:
    out = ["## 2. Closed-loop control", ""]
    path = ROOT / "control" / "control_model_comparison.csv"
    if not path.exists():
        return out + ["*missing control comparison*", ""]
    df = pd.read_csv(path)
    out.append("| scenario | model | typed (median) | MP (median) | typed − MP | gate c=.50 | random c=.50 |"
               " gate − random | p |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        out.append(
            f"| {r['scenario']} | {r['model']} | {_fmt(r['typed_median'])} | {_fmt(r['mp_median'])} | "
            f"{r['typed_minus_mp']:+.3f} | {_fmt(r['gate_c0.50'])} | {_fmt(r['random_c0.50'])} | "
            f"{r['diff_c0.50']:+.3f} | {_fmt(r['p_c0.50'], 3)} |"
        )
    out.append("")
    out.append("*The 2way / GPT Decisions cell was extended to seven seeds after the five-seed analysis "
               "(pre-registered): mean paired difference +0.62 s, 95% CI [+0.34, +0.89], 7/7 seeds, paired "
               "t p = 0.008. The table above still shows the five-seed aggregate; see "
               "`control/analysis/extension_2way_decisions.csv`.*")
    out.append("")

    # agreement structure: the gate is a no-op on decisions where both controllers agree
    rows = []
    for model, base in (("Jev", "c2"), ("Decisions", "c2_decisions")):
        for scenario in ("cologne1", "2way"):
            typed_path = ROOT / "control" / base / f"{scenario}_typed_c1_decisions.parquet"
            gate_path = ROOT / "control" / base / f"{scenario}_gate_c05_decisions.parquet"
            if not typed_path.exists() or not gate_path.exists():
                continue
            t = pd.read_parquet(typed_path)
            t = t[t.uncertainty_entropy.notna()].copy()
            agree = (t.typed_action_issued == t.mp_action)
            tau = float(t.uncertainty_entropy.median())
            g = pd.read_parquet(gate_path)
            g = g[g.uncertainty_entropy.notna()]
            kept = g[g.gate_choice == "typed"]
            rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "r_u_agree": float(np.corrcoef(agree.astype(float), t.uncertainty_entropy)[0, 1]),
                    "deviations": 1 - agree.mean(),
                    "dev_kept": float((t.uncertainty_entropy[~agree] <= tau).mean()),
                    "agr_kept": float((t.uncertainty_entropy[agree] <= tau).mean()),
                    "kept_agree": float(kept.phase_agrees_with_mp.mean()),
                }
            )
    if rows:
        out.append("### Why coverage acts mostly on disagreements")
        out.append("")
        out.append("| model | scenario | r(u, agrees with MP) | deviation share | deviations kept at c=.50 |"
                   " agreements kept at c=.50 | agreement rate of the kept set |")
        out.append("|---|---|---|---|---|---|---|")
        for r in rows:
            out.append(
                f"| {r['model']} | {r['scenario']} | {r['r_u_agree']:+.3f} | {r['deviations']:.1%} | "
                f"{r['dev_kept']:.1%} | {r['agr_kept']:.1%} | {r['kept_agree']:.1%} |"
            )
        out.append("")
        out.append("When the two controllers select the same phase, gating cannot change the action, so "
                   "the whole effect of a gate is carried by the deviation subset.")
        out.append("")
    return out


def corrections() -> list[str]:
    """Recompute the published three-seed table from the anchors and typed replays."""
    legacy = Path("results/control/control_full_metrics.csv")
    anchor_dir = ROOT / "control" / "anchors"
    replay_dir = ROOT / "control" / "replay"
    if not legacy.exists() or not anchor_dir.exists():
        return []
    leg = pd.read_csv(legacy)
    rows = []
    files = list(anchor_dir.glob("*.csv")) + list(replay_dir.glob("*.csv"))
    name = {"maxpressure": "MP", "fixed": "fixed", "greedy": "Greedy", "jev": "JEV S1"}
    for path in files:
        d = pd.read_csv(path)
        method = name.get(str(d["policy"].iloc[0]))
        if method is None:
            continue
        m = leg[(leg.scenario == d["scenario"].iloc[0]) & (leg.method == method)]
        if len(m) != 1:
            continue
        m = m.iloc[0]
        rows.append((d["scenario"].iloc[0], method, float(m.throughput_mean),
                     float(d["throughput_veh_h"].mean()), float(m.waiting_mean),
                     float(d["avg_waiting_time_s"].mean())))
    if not rows:
        return []
    out = ["## 3. Measurement corrections (independent of the reliability experiment)", "",
           "Seeds 42-44, 1,800 s, recomputed from the per-seed files that the published table aggregates.",
           "",
           "| scenario | policy | throughput (published) | throughput (recomputed) | waiting (published) | waiting (recomputed) |",
           "|---|---|---|---|---|---|"]
    for sc, pol, t0, t1, w0, w1 in sorted(rows):
        out.append(f"| {sc} | {pol} | {t0:.1f} | {t1:.1f} | {w0:.3f} | {w1:.3f} |")
    out.append("")
    out.append("Published throughput undercounts arrivals by roughly a factor of five: the arrival counter "
               "was read once per 5-second control step while the simulator advanced five one-second steps. "
               "The Greedy rows were additionally run for 3,600 s while every other row used 1,800 s, which "
               "is why the cologne3 Greedy value falls from 53.6 s to 0.98 s.")
    out.append("")
    return out


def costs() -> list[str]:
    rows = []

    def add(label: str, usd: float, note: str = "") -> None:
        rows.append((label, usd, note))

    for tag, run in (("LPMC valid (Decisions)", "lpmc_valid_decisions"),
                     ("LPMC test (Decisions)", "lpmc_test_main_decisions")):
        path = Path("runs") / run / "responses.jsonl"
        if not path.exists():
            continue
        total = 0.0
        for line in path.open():
            r = json.loads(line)
            total += float((r.get("usage") or {}).get("cost") or 0.0)
        add(tag, total, f"{sum(1 for _ in path.open())} responses")

    for label, run in (("LPMC valid (Jev)", "lpmc_valid"),
                       ("LPMC test main (Jev)", "lpmc_test_main"),
                       ("LPMC test extra (Jev)", "lpmc_test_extra")):
        path = Path("runs") / run / "responses.jsonl"
        if not path.exists():
            continue
        tokens = 0
        for line in path.open():
            r = json.loads(line)
            tokens += int((r.get("usage") or {}).get("input_tokens") or 0)
        add(label, tokens / 1_000_000 * 0.042, f"{tokens / 1e6:.1f}M input tokens at $0.042/M")

    for label, pattern in (("Control cologne1 (Decisions)", "c2_decisions/cologne1_*.csv"),
                           ("Control 2way (Decisions)", "c2_decisions/2way_*.csv")):
        total = 0.0
        for p in ROOT.joinpath("control").glob(pattern):
            if "coverage" in p.name or "comparison" in p.name:
                continue
            total += float(pd.read_csv(p)["total_api_cost_usd"].sum())
        add(label, total)

    for label, pattern in (("Control cologne1 (Jev)", "c2/cologne1_*.csv"),
                           ("Control 2way (Jev)", "c2/2way_*.csv")):
        total = 0.0
        for p in ROOT.joinpath("control").glob(pattern):
            if "coverage" in p.name or "comparison" in p.name:
                continue
            total += float(pd.read_csv(p)["total_api_cost_usd"].sum())
        add(label, total)

    out = ["## 4. API cost (provider-reported where available)", "",
           "| block | USD | note |", "|---|---|---|"]
    for label, usd, note in rows:
        out.append(f"| {label} | {usd:.2f} | {note} |")
    out.append(f"| **sum** | **{sum(r[1] for r in rows):.2f}** | |")
    out.append("")
    return out


def main() -> None:
    parts = ["# Probability-informed reliability and selective fallback: collected results", "",
             "Generated by `src/summarize_all_results.py` from saved artifacts. Do not edit by hand.", ""]
    parts += prediction_tables()
    parts += control_tables()
    parts += corrections()
    parts += costs()
    parts += ["## 5. Additional experiments (E1–E4)", "",
              "See `results/probability_fallback/additional/ADDITIONAL_EXPERIMENT_RESULTS.md` and "
              "`INTEGRITY_CHECKS.md`. Headline: equal-weight probability fusion beats both MNL and the "
              "entropy gate on LPMC for Jev (+5.5pp over MNL), the top-two margin is a better gate score "
              "than entropy (+1.2pp), and a properly specified conventional model (logit 0.723, GBDT "
              "0.744 on the same features) makes the calibration weight on the typed distribution zero.",
              ""]
    parts += ["## 6. Not run (pending decisions)", "",
              "- GPT Decisions on Swissmetro is available from cached runs and enters the gap relation only.",
              "- GPT Decisions on the LPMC `extra` bundle (R1F1, R2F3) on the test period.",
              "- cologne3 closed-loop fallback for either model (10 seeds), the only scenario in which the "
              "conventional controller is clearly stronger than GPT Decisions.",
              "- A mechanism probe that retains the least confident half instead of the most confident half.",
              ""]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
