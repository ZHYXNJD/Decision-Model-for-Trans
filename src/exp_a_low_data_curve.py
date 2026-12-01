"""Experiment A: low-data learning curve on LPMC.

How much labelled data does a conventional model need before it matches the
zero-shot typed model?  See section 8 of the pre-registered protocol for the
fixed protocol: traveller-level subsampling, ten seeds per fraction, three
refitted supervised models with frozen hyper-parameters, one fixed zero-shot
model, identical evaluation rows.

Usage:
    python3 src/exp_a_low_data_curve.py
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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tasks_lpmc import add_splits, load_lpmc  # noqa: E402
from lpmc_mnl import design_matrix, estimate, predict_proba  # noqa: E402

OUT = Path("results/probability_fallback/additional")
FIG = OUT / "figures"
FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
SEEDS = tuple(range(10))
GBDT_PARAMS = {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31}
FEATURES = [
    "age", "female", "driving_license", "car_ownership", "purpose", "start_time",
    "dur_walking", "dur_cycling", "dur_pt_access", "dur_pt_rail", "dur_pt_bus", "dur_pt_int",
    "dur_driving", "cost_transit", "cost_driving_fuel", "cost_driving_ccharge",
    "pt_interchanges", "driving_traffic_percent", "distance",
]
TYPED_PARQUET = Path("results/probability_fallback/lpmc_test/predictions/predict_records.parquet")


def expand_to_four(P: np.ndarray, classes: np.ndarray, k: int = 4) -> np.ndarray:
    """Map a possibly incomplete class probability matrix onto all four classes."""
    out = np.zeros((len(P), k))
    out[:, np.asarray(classes, dtype=int)] = P
    return out


def load_frames():
    df = add_splits(load_lpmc())
    df["y"] = df["travel_mode"].astype(int) - 1
    typed = pd.read_parquet(TYPED_PARQUET)
    typed = typed[typed.config_id == "jev_r0f1"].reset_index(drop=True)
    test = df[df.split == "test"].merge(
        typed[["observation_id", "p_walk", "p_cycle", "p_pt", "p_car", "true_choice"]],
        left_on="trip_id", right_on="observation_id", how="inner").reset_index(drop=True)
    train = df[df.split == "train"].reset_index(drop=True)
    return train, test, typed


def run(fractions, tag: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    train, test, typed = load_frames()
    y_test = test["y"].to_numpy()
    X_test = test[FEATURES].to_numpy(dtype=float)
    PT_jev = test[["p_walk", "p_cycle", "p_pt", "p_car"]].to_numpy(dtype=float)
    jev_top1 = float((PT_jev.argmax(1) == y_test).mean())
    jev_f1 = float(f1_score(y_test, PT_jev.argmax(1), average="macro"))
    jev_correct = (PT_jev.argmax(1) == y_test).astype(float)
    travellers = train["person_id"].unique()
    print(f"train travellers {len(travellers)}, train trips {len(train)}, test rows {len(test)}")
    print(f"Jev R0F1 zero-shot: top1 {jev_top1:.4f}, macro-F1 {jev_f1:.4f}")

    rows = []
    for fraction in fractions:
        seeds = SEEDS if fraction < 1.0 else (0,)
        for seed in seeds:
            rng = np.random.default_rng(20261121 + seed * 100003 + int(round(fraction * 1000)))
            n_take = max(10, int(round(fraction * len(travellers))))
            chosen = rng.choice(travellers, size=min(n_take, len(travellers)), replace=False)
            sub = train[train["person_id"].isin(set(chosen))].reset_index(drop=True)
            n_trav, n_trips = sub["person_id"].nunique(), len(sub)
            y_sub = sub["y"].to_numpy()

            # 1) seven-parameter conditional logit
            try:
                params, _ = estimate(sub)
                P_mnl = predict_proba(params, design_matrix(test))
            except Exception as exc:  # optimisation failure at very small n
                print(f"    MNL failed at fraction={fraction} seed={seed}: {exc}")
                P_mnl = None
            # 2) multinomial logit on 19 features
            scaler = StandardScaler().fit(sub[FEATURES].to_numpy(dtype=float))
            logit = LogisticRegression(max_iter=3000).fit(scaler.transform(sub[FEATURES].to_numpy(dtype=float)), y_sub)
            P_logit = expand_to_four(logit.predict_proba(scaler.transform(X_test)), logit.classes_)
            # 3) gradient-boosted tree with frozen hyper-parameters
            tree = HistGradientBoostingClassifier(random_state=42, early_stopping=False, **GBDT_PARAMS)
            tree.fit(sub[FEATURES].to_numpy(dtype=float), y_sub)
            P_tree = expand_to_four(tree.predict_proba(X_test), tree.classes_)

            for name, P in (("mnl7", P_mnl), ("logit19", P_logit), ("gbdt", P_tree)):
                if P is None:
                    rows.append({"fraction": fraction, "seed": seed, "model": name,
                                 "n_travellers": n_trav, "n_trips": n_trips,
                                 "top1": np.nan, "macro_f1": np.nan,
                                 "fusion_top1": np.nan, "fusion_f1": np.nan})
                    continue
                pred = P.argmax(1)
                fused = 0.5 * PT_jev + 0.5 * P
                rows.append({
                    "fraction": fraction, "seed": seed, "model": name,
                    "n_travellers": n_trav, "n_trips": n_trips,
                    "top1": float((pred == y_test).mean()),
                    "macro_f1": float(f1_score(y_test, pred, average="macro")),
                    "fusion_top1": float((fused.argmax(1) == y_test).mean()),
                    "fusion_f1": float(f1_score(y_test, fused.argmax(1), average="macro")),
                    "fusion_alpha": 0.5,
                })
            print(f"  fraction {fraction:.2f} seed {seed}: {n_trav} travellers / {n_trips} trips | "
                  f"mnl {np.nan if P_mnl is None else (P_mnl.argmax(1)==y_test).mean():.3f} "
                  f"logit {(P_logit.argmax(1)==y_test).mean():.3f} "
                  f"gbdt {(P_tree.argmax(1)==y_test).mean():.3f}")

    detail = pd.DataFrame(rows)
    detail["jev_top1"] = jev_top1
    detail["gap_to_jev"] = detail["top1"] - jev_top1
    name = f"expA_low_data_curve_{tag}.csv" if tag else "expA_low_data_curve.csv"
    detail.to_csv(OUT / name, index=False)
    return detail

def summarise_and_plot() -> None:
    files = sorted(OUT.glob("expA_low_data_curve*.csv"))
    detail = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    detail = detail.drop_duplicates(subset=["fraction", "seed", "model"], keep="first")
    detail.to_csv(OUT / "expA_low_data_curve.csv", index=False)
    jev_top1 = float(detail["jev_top1"].iloc[0])
    typed = pd.read_parquet(TYPED_PARQUET)
    typed = typed[typed.config_id == "jev_r0f1"].reset_index(drop=True)
    summary = (detail.groupby(["fraction", "model"])
               .agg(n_seeds=("seed", "nunique"),
                    n_travellers=("n_travellers", "median"),
                    n_trips=("n_trips", "median"),
                    top1_mean=("top1", "mean"),
                    top1_low=("top1", lambda s: s.quantile(0.025)),
                    top1_high=("top1", lambda s: s.quantile(0.975)),
                    f1_mean=("macro_f1", "mean"),
                    fusion_mean=("fusion_top1", "mean"))
               .reset_index())
    summary["gap_to_jev"] = summary["top1_mean"] - jev_top1
    summary.to_csv(OUT / "expA_summary.csv", index=False)
    print("\n" + summary.round(4).to_string(index=False))

    # crossover fractions by interpolation in log10(fraction)
    crossovers = {}
    for model in ("mnl7", "logit19", "gbdt"):
        sub = summary[summary.model == model].sort_values("fraction")
        above = sub[sub.top1_mean > jev_top1]
        if above.empty:
            crossovers[model] = None
        elif above.fraction.iloc[0] == sub.fraction.iloc[0]:
            crossovers[model] = float(sub.fraction.iloc[0])
        else:
            idx = sub.index.get_loc(above.index[0])
            x0, x1 = np.log10(sub.fraction.iloc[idx - 1]), np.log10(sub.fraction.iloc[idx])
            y0, y1 = sub.top1_mean.iloc[idx - 1], sub.top1_mean.iloc[idx]
            crossovers[model] = float(10 ** (x0 + (jev_top1 - y0) * (x1 - x0) / (y1 - y0)))
    print("\ncrossover fraction:", crossovers)

    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    colors = {"mnl7": "#8c8c8c", "logit19": "#3b6ea5", "gbdt": "#2f6b3d"}
    labels = {"mnl7": "7-parameter logit", "logit19": "logit, 19 features", "gbdt": "GBDT, 19 features"}
    for model, group in summary.groupby("model"):
        ax.plot(group.fraction * 100, group.top1_mean, "o-", color=colors[model], ms=5, lw=1.5,
                label=labels[model])
        ax.fill_between(group.fraction * 100, group.top1_low, group.top1_high,
                        color=colors[model], alpha=0.15, lw=0)
    ax.axhline(jev_top1, color="#c0504d", ls="--", lw=1.2, label="Jev R0F1 (zero-shot)")
    ax.set_xscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.set_xlabel("labelled travellers used for training (% of the 2012-13 pool)")
    ax.set_ylabel("LPMC 2014-15 top-1 accuracy")
    ax.set_title("Zero-shot versus supervised: how much labelled data is needed?", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    for model, marker in (("logit19", 0.0024), ("gbdt", 0.0045)):
        if crossovers.get(model):
            ax.axvline(crossovers[model] * 100, color=colors[model], ls=":", lw=1.0, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "expA_learning_curve.pdf", bbox_inches="tight")
    fig.savefig(FIG / "expA_learning_curve.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {OUT}/expA_low_data_curve.csv, expA_summary.csv, {FIG}/expA_learning_curve.pdf")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fractions", nargs="*", type=float, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        summarise_and_plot()
        return
    run(tuple(args.fractions) if args.fractions else FRACTIONS, args.tag)
    summarise_and_plot()


if __name__ == "__main__":
    main()
