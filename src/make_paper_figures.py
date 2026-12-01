"""Publication versions of the Section 6 figures (no in-plot titles, panel labels).

Outputs
-------
docs/figures/fig5_prediction_coverage.pdf/.png   accuracy vs coverage, R0 and R2
docs/figures/fig6_fallback_value.pdf/.png        gate value vs typed deficit
docs/figures/fig7_control_coverage.pdf/.png      closed-loop coverage, cologne1 and 2way
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("docs/figures")
LPMC = Path("results/probability_fallback/lpmc_test/predictions")
C2 = Path("results/probability_fallback/control/c2")
BLUE, ORANGE, GREEN, RED = "#3b6ea5", "#c0504d", "#4f8a5b", "#8c8c8c"


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def fig5() -> None:
    cov = pd.read_csv(LPMC / "predict_coverage_results.csv").rename(
        columns={"coverage_target": "coverage"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    for ax, config, panel in zip(axes, ("jev_r0f1", "jev_r2f1"), ("(a) raw descriptions", "(b) relative comparisons")):
        d = cov[cov.config_id == config].sort_values("coverage")
        mid = d[(d.coverage > 0) & (d.coverage < 1)]
        ax.fill_between(mid["realized_coverage"], mid["random_p025"], mid["random_p975"],
                        color=BLUE, alpha=0.18, lw=0, label="matched random gate")
        ax.plot(mid["realized_coverage"], mid["random_mean"], "--", color="#444444", lw=1,
                label="random gate, mean")
        ax.plot(mid["realized_coverage"], mid["accuracy"], "o-", color=BLUE, ms=5, lw=1.5,
                label="entropy gate")
        ax.axhline(float(d["typed_accuracy"].iloc[0]), color=RED, ls=":", lw=1.2, label="typed only")
        ax.axhline(float(d["mnl_accuracy"].iloc[0]), color=GREEN, ls=":", lw=1.2, label="MNL only")
        ax.set_xlabel("realized typed coverage")
        ax.set_title(panel, fontsize=9, loc="left")
        _style(ax)
    axes[0].set_ylabel("top-1 accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6.8, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig5_prediction_coverage.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig5_prediction_coverage.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig6() -> None:
    df = pd.read_csv("results/probability_fallback/predict_gap_relation.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = {0.25: "#3b6ea5", 0.5: "#c0504d", 0.75: "#4f8a5b"}
    for coverage, group in df.groupby("coverage"):
        # The fit uses Jev cells only: the slope is a property of the model's own
        # accuracy profile, so pooling models would conflate model and deficit.
        x = group["gap"] * 100
        y = group["hyb_minus_mnl"] * 100
        jev = group[group["model"] == "Jev"]
        slope, intercept = np.polyfit(jev["gap"] * 100, jev["hyb_minus_mnl"] * 100, 1)
        xs = np.linspace(min(group["gap"] * 100), 0.8, 50)
        ax.plot(xs, slope * xs + intercept, color=colors[coverage], lw=1.2,
                label=f"c = {coverage:.2f} (Jev fit, slope {slope:.2f})")
        # filled circles: Jev on LPMC (confirmatory, with intervals);
        # filled triangles: Jev on Swissmetro; open triangles: GPT Decisions on Swissmetro.
        jev_lpmc = (group["dataset"] == "LPMC") & (group["model"] == "Jev")
        dec_lpmc = (group["dataset"] == "LPMC") & (group["model"] == "Decisions")
        jev_swiss = (group["dataset"] == "Swissmetro") & (group["model"] == "Jev")
        dec_swiss = (group["dataset"] == "Swissmetro") & (group["model"] == "Decisions")
        ax.scatter(x[jev_lpmc], y[jev_lpmc], color=colors[coverage], s=42, zorder=3,
                   edgecolor="white", linewidth=0.6)
        ax.scatter(x[dec_lpmc], y[dec_lpmc], color=colors[coverage], s=46, marker="o", zorder=3,
                   facecolors="none", linewidth=1.1)
        ax.scatter(x[jev_swiss], y[jev_swiss], color=colors[coverage], s=24, marker="^", alpha=0.65, zorder=3)
        ax.scatter(x[dec_swiss], y[dec_swiss], color=colors[coverage], s=34, marker="^", zorder=3,
                   facecolors="none", linewidth=1.0)
        sub = group[group["dataset"] == "LPMC"].dropna(subset=["ci_low", "ci_high"])
        if not sub.empty:
            ax.errorbar(sub["gap"] * 100, sub["hyb_minus_mnl"] * 100,
                        yerr=[((sub["hyb_minus_mnl"] - sub["ci_low"]) * 100).abs(),
                              ((sub["ci_high"] - sub["hyb_minus_mnl"]) * 100).abs()],
                        fmt="none", ecolor=colors[coverage], capsize=2, lw=0.9)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xlabel("typed model accuracy minus MNL accuracy (percentage points)")
    ax.set_ylabel("hybrid minus MNL accuracy (pp)")
    ax.set_xlim(-27, 2.2)
    ax.set_ylim(-13.5, 2.8)
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], marker="o", ls="none", color="grey", markersize=5),
        Line2D([], [], marker="^", ls="none", color="grey", markersize=5),
        Line2D([], [], marker="^", ls="none", markerfacecolor="none", markeredgecolor="grey",
               markersize=5),
    ]
    handles += [Line2D([], [], marker="o", ls="none", markerfacecolor="none", markeredgecolor="grey",
                       markersize=5)]
    labels += ["Jev, LPMC (95% CI)", "Jev, Swissmetro", "Decisions, Swissmetro",
               "Decisions, LPMC"]
    ax.legend(handles, labels, fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=3, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_fallback_value.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig6_fallback_value.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig7() -> None:
    """cologne1: (a) medians across seeds, (b) worst seed, which is where the tail lives.

    2way has a single coverage target and is reported in the text; plotting it on a
    coverage axis would place three points at the same x and invite a spurious trend.
    """
    per_seed = []
    for path in sorted(C2.glob("cologne1_*.csv")):
        d = pd.read_csv(path)
        d["config"] = d.apply(
            lambda r: r.policy_name + (f"_c{r.requested_coverage:.2f}"
                                       if pd.notna(r.requested_coverage) and r.policy_name != "typed" else ""),
            axis=1)
        per_seed.append(d)
    data = pd.concat(per_seed, ignore_index=True)
    mp = pd.read_csv("results/probability_fallback/control/c0_mp/cologne1_mp_seeds47-51.csv")
    typed_median = data[data.policy_name == "typed"]["system_mean_waiting_time"].median()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, stat, label in ((axes[0], "median", "median across seeds"),
                            (axes[1], "max", "worst seed")):
        for policy, color, marker in (("gate", BLUE, "o"), ("random", ORANGE, "s")):
            rows = data[data.policy_name == policy].copy()
            rows["cov"] = pd.to_numeric(rows["realized_coverage"], errors="coerce")
            grouped = rows.groupby("requested_coverage")
            keys = sorted(rows["requested_coverage"].dropna().unique())
            x = [float(grouped.get_group(k)["cov"].mean()) for k in keys]
            if stat == "median":
                y = [float(grouped.get_group(k)["system_mean_waiting_time"].median()) for k in keys]
            else:
                y = [float(grouped.get_group(k)["system_mean_waiting_time"].max()) for k in keys]
            ax.plot(x, y, marker + "-", color=color, ms=5, lw=1.4, label=f"{policy} gate")
            if stat == "median":
                ax.scatter(rows["cov"], rows["system_mean_waiting_time"], s=10, color=color, alpha=0.3, lw=0)
        if stat == "median":
            ax.axhline(typed_median, color=RED, ls=":", lw=1.1, label="typed only")
            ax.axhline(mp["system_mean_waiting_time"].median(), color="#444444", ls="--", lw=1.1,
                       label="MaxPressure")
            ax.set_ylim(0.45, 1.32)
            ax.set_title(f"(a) {label}", fontsize=9, loc="left")
        else:
            ax.set_ylim(0, 10.6)
            ax.set_title(f"(b) {label}", fontsize=9, loc="left")
            ax.annotate("9.96 s", xy=(0.233, 9.956), xytext=(0.30, 9.0), fontsize=7)
        ax.set_xlabel("realized typed coverage")
        _style(ax)
    axes[0].set_ylabel("system mean waiting time (s)")
    axes[0].legend(fontsize=6.6, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_control_coverage.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig7_control_coverage.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig_baselines() -> None:
    """E3: what a properly specified conventional model does to the comparison."""
    import pandas as pd
    summary = pd.read_csv("results/probability_fallback/additional/e3_summary.csv")
    summary = summary[summary.config.isin(["-", "r0f1"])]
    keep = summary[summary.method.isin(["mnl", "logistic", "tree", "typed",
                                        "gate(typed->tree, c=0.50)", "fusion(typed, tree, a=0.0)"])]
    labels = {
        "mnl": "MNL\n(Sec. 4)", "logistic": "logit\n19 features", "tree": "GBDT\n19 features",
        "typed": "Jev R0F1\nzero-shot", "gate(typed->tree, c=0.50)": "gate→GBDT\nc=0.50",
        "fusion(typed, tree, a=0.0)": "fusion→GBDT\nalpha=0",
    }
    order = ["mnl", "logistic", "tree", "typed", "gate(typed->tree, c=0.50)", "fusion(typed, tree, a=0.0)"]
    values = []
    for method in order:
        row = keep[(keep.method == method)]
        values.append(float(row["top1"].iloc[0]) if len(row) else float("nan"))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = ["#8c8c8c", "#4f8a5b", "#2f6b3d", "#c0504d", "#3b6ea5", "#8a6db1"]
    bars = ax.bar(range(len(order)), values, color=colors, width=0.62)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[o] for o in order], fontsize=7)
    ax.set_ylabel("LPMC test top-1 accuracy")
    ax.set_ylim(0.55, 0.78)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}",
                ha="center", fontsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_baseline_strength.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig7_baseline_strength.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_baselines()
    fig5()
    fig6()
    fig7()
    for name in ("fig5_prediction_coverage", "fig6_fallback_value", "fig7_control_coverage"):
        print(f"wrote {OUT}/{name}.pdf and .png")


if __name__ == "__main__":
    main()
