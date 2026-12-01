"""Section-6 figures: mechanism sweeps and confidence reliability.

Two figures, both with the same visual grammar:

* Jev solid, GPT Decisions dashed;
* one colour per configuration (R0F1, R1F1, R2F1, R2F3);
* MNL baseline drawn and labelled;
* no figure title, panel labels (a)/(b) only.

    figure_sweeps.png       (a) confidence gate, (b) fusion weight
    figure_confidence.png   (a) confidence distribution, (b) accuracy | confidence

Usage:
    python3 src/plot_section6_figures.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "jev_mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("results/probability_fallback")
OUT = ROOT / "additional" / "figures"
CLASSES = {"WALK": 0, "CYCLE": 1, "PT": 2, "CAR": 3}
CONFIGS = {
    "Jev": [("jev_r0f1", "R0F1"), ("jev_r1f1", "R1F1"), ("jev_r2f1", "R2F1"), ("jev_r2f3", "R2F3")],
    "GPT Decisions": [("decisions_r0f1", "R0F1"), ("decisions_r1f1", "R1F1"),
                      ("decisions_r2f1", "R2F1"), ("decisions_r2f3", "R2F3")],
}
COLOR = {
    "jev_r0f1": "#1f4e79", "jev_r1f1": "#2e75b6", "jev_r2f1": "#5b9bd5", "jev_r2f3": "#a6c9e8",
    "decisions_r0f1": "#c0504d", "decisions_r1f1": "#9e3a37",
    "decisions_r2f1": "#e8a09e", "decisions_r2f3": "#f4cfce",
}
MARKER = {"r0f1": "o", "r1f1": "s", "r2f1": "^", "r2f3": "v"}
MNL_COLOR = "#333333"


def load(model: str, config: str) -> pd.DataFrame:
    path = {"Jev": ROOT / "lpmc_test/predictions/predict_records.parquet",
            "GPT Decisions": ROOT / "lpmc_test_decisions/predictions/predict_records.parquet"}[model]
    d = pd.read_parquet(path)
    return d[d.config_id == config].reset_index(drop=True)


def arrays(d: pd.DataFrame):
    PT = d[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(float)
    PC = d[["mnl_p_walk", "mnl_p_cycle", "mnl_p_pt", "mnl_p_car"]].to_numpy(float)
    y = d["true_choice"].map(CLASSES).to_numpy()
    return PT, PC, y, (PT.argmax(1) == y).astype(float), (PC.argmax(1) == y).astype(float)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, text: str) -> None:
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=9, va="top", ha="left")


def sweeps() -> None:
    taus = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    alphas = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    handles, labels = [], []
    baseline = None
    rows = []
    for model, configs in CONFIGS.items():
        for config, label in configs:
            d = load(model, config)
            if d.empty:
                continue
            conf = d["api_confidence"].astype(float).to_numpy()
            PT, PC, y, zT, zC = arrays(d)
            if np.isfinite(conf).all():
                gate = [np.where(conf >= t, zT, zC).mean() for t in taus]
            else:
                gate = [np.nan] * len(taus)
            fusion = [(a * PT + (1 - a) * PC).argmax(1).__eq__(y).mean() for a in alphas]
            color = COLOR[config]
            marker = MARKER[label.lower()]
            for t, g in zip(taus, gate):
                rows.append({"mechanism": "gate", "model": model, "config": config,
                             "label": label, "x": float(t), "accuracy": float(g)})
            for a, f in zip(alphas, fusion):
                rows.append({"mechanism": "fusion", "model": model, "config": config,
                             "label": label, "x": float(a), "accuracy": float(f)})
            h1, = axes[0].plot(taus, gate, color=color, lw=1.4, marker=marker,
                               markevery=14, ms=3.0)
            axes[1].plot(alphas, fusion, color=color, lw=1.4, marker=marker,
                         markevery=14, ms=3.0)
            handles.append(h1)
            labels.append(f"{model} {label}")
            baseline = float(zC.mean())
    for ax in axes:
        ax.axhline(baseline, color=MNL_COLOR, ls=":", lw=2.0)
        ax.text(0.015, baseline + 0.005, "MNL", fontsize=8, fontweight="bold", color=MNL_COLOR)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0.24, 0.71)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0.24, 0.71)
    style(axes[0], "confidence threshold $\\tau_c$ (keep typed when confidence $\\geq \\tau_c$)",
          "LPMC test top-1 accuracy")
    style(axes[1], "fusion weight $\\alpha$ on the typed distribution", "")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    axes[1].legend(handles, labels, loc="lower left", fontsize=8.0, frameon=True,
                   framealpha=0.95, edgecolor="none", handlelength=2.2, borderpad=0.5,
                   labelspacing=0.35)
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(ROOT / "additional" / "sweep_curves.csv", index=False)
    fig.savefig(OUT / "figure_sweeps.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT / "figure_sweeps.pdf", bbox_inches="tight")
    plt.close(fig)


def confidence() -> None:
    bins = np.arange(0.0, 1.0001, 1 / 75) - 1 / 150  # aligned with the 1/75 quantisation
    edges = np.arange(0.0, 1.0001, 0.07)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    handles, labels = [], []
    baseline = None
    rel = []
    for model, configs in CONFIGS.items():
        for config, label in configs:
            d = load(model, config)
            if d.empty:
                continue
            conf = d["api_confidence"].astype(float).to_numpy()
            PT, PC, y, zT, zC = arrays(d)
            color = COLOR[config]
            grid = np.linspace(0.0, 1.0, 400)
            density = gaussian_kde(conf, bw_method=0.18)(grid)
            h, = axes[0].plot(grid, density, color=color, lw=1.5)
            handles.append(h)
            labels.append(f"{model} {label}")
            baseline = float(zC.mean())
            xs, accs, los, his = [], [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sub = (conf >= lo) & (conf < hi)
                if sub.sum() < 150:
                    continue
                k, n_sub = int(zT[sub].sum()), int(sub.sum())
                lo_ci, hi_ci = wilson(k, n_sub)
                xs.append(conf[sub].mean())
                accs.append(k / n_sub)
                los.append(lo_ci)
                his.append(hi_ci)
                rel.append({"model": model, "config": config, "label": label,
                            "bin_low": float(lo), "bin_high": float(hi),
                            "confidence_mean": float(conf[sub].mean()),
                            "accuracy": float(zT[sub].mean()), "n": int(sub.sum())})
            axes[1].plot(xs, accs, color=color, lw=1.5, marker=MARKER[label.lower()], ms=3.2)
            axes[1].fill_between(xs, los, his, color=color, alpha=0.10, lw=0)
    xs = np.linspace(0, 1, 100)
    axes[1].plot(xs, 0.25 + 0.75 * xs, color=MNL_COLOR, ls=":", lw=1.0)
    axes[1].text(0.62, 0.25 + 0.75 * 0.62 - 0.06, "calibrated $p_{max}$", fontsize=6.5, color=MNL_COLOR)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 3.1)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.0)
    style(axes[0], "returned confidence", "density")
    style(axes[1], "confidence bin mean", "top-1 accuracy in the bin")
    axes[0].set_title("(a) Distribution of the confidence field", fontsize=8.5)
    axes[1].set_title("(b) Accuracy conditional on confidence (95% Wilson intervals)", fontsize=8.5)
    axes[0].legend(handles, labels, loc="upper left", fontsize=8.0, frameon=True,
                   framealpha=1.0, edgecolor="none", handlelength=2.2, borderpad=0.5,
                   labelspacing=0.35, ncol=2)
    fig.tight_layout()
    pd.DataFrame(rel).to_csv(ROOT / "additional" / "confidence_reliability.csv", index=False)
    fig.savefig(OUT / "confidence_distribution.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT / "confidence_distribution.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sweeps()
    confidence()
    print("wrote figure_sweeps and confidence_distribution to", OUT)
