"""Figures from reports/regression, reports/predictions and reports/feature_importance (dpi 200, Okabe-Ito).

Usage: uv run python scripts/make_regression_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erdf.data import load_hourly  # noqa: E402
from erdf.models import MODELS  # noqa: E402

REG, PRED, IMP = ROOT / "reports/regression", ROOT / "reports/predictions", ROOT / "reports/feature_importance"
FIG, FIG_IMP = ROOT / "reports/figures/regression", ROOT / "reports/figures/feature_importance"
OKABE_ITO = ["#999999", "#E69F00", "#000000", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
STYLE = {m: {"color": c, "marker": k} for m, c, k in zip(MODELS, OKABE_ITO, "osD^vP*Xp")}
TITLES = {"val": "validation 2016", "test": "test 2017 (exploratory, previously inspected)"}
PANELS = {"hour": ("Arrivals in hour h", "horizon h (hours)"),
          "window": ("Total arrivals over next W hours", "window W (hours)")}
WEEK = ("2017-06-05 00:00", "2017-06-11 23:00")  # fixed in advance, not chosen by looking at errors


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def by_target(t: pd.DataFrame, split: str, col: str, label: str, name: str, ci: bool = False) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (kind, (title, xlabel)) in zip(axes, PANELS.items()):
        g = t[t.kind == kind]
        ks = sorted(g.k.unique())
        for i, m in enumerate(MODELS):
            r = g[g.model == m].set_index("k").loc[ks]
            x = np.arange(len(ks)) + (i - 4) * 0.075
            err = [r.mae - r.mae_ci_lo, r.mae_ci_hi - r.mae] if ci else None
            ax.errorbar(x, r[col], yerr=err, ls="none", ms=6, elinewidth=0.8, label=m, **STYLE[m])
        ax.set(title=title, xlabel=xlabel, ylabel=label, xticks=range(len(ks)), xticklabels=ks)
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.suptitle(f"{label} by target, {TITLES[split]}" + (" (bars: block-bootstrap 95 % CI)" if ci else ""))
    finish(fig, FIG / f"{name}_{split}.png")


def coverage(t: pd.DataFrame, split: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    for row, level in zip(axes, (80, 95)):
        for ax, (kind, (title, xlabel)) in zip(row, PANELS.items()):
            g = t[t.kind == kind]
            ks = sorted(g.k.unique())
            for i, m in enumerate(MODELS):
                r = g[g.model == m].set_index("k").loc[ks]
                ax.plot(np.arange(len(ks)) + (i - 4) * 0.075, r[f"cov{level}"], ls="none", ms=6, label=m, **STYLE[m])
            ax.axhline(level / 100, color="k", ls="--", lw=1)
            ax.set(title=f"{title}: {level} % interval", xlabel=xlabel, ylabel="empirical coverage (fraction)",
                   xticks=range(len(ks)), xticklabels=ks)
    axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.suptitle(f"Interval coverage vs nominal (dashed), {TITLES[split]}")
    fig.tight_layout()
    finish(fig, FIG / f"coverage_{split}.png")


def sample_week(val: pd.DataFrame) -> None:
    y = load_hourly()["y"]
    for kind, k, what in (("hour", 1, "arrivals per hour (h = 1)"), ("window", 24, "arrivals, next 24 h (W = 24)")):
        g = val[(val.kind == kind) & (val.k == k) & (val.model != "seasonal_naive")]
        names = [*g.nsmallest(3, "mae").model, "seasonal_naive"]  # best 3 on VALIDATION MAE
        fig, ax = plt.subplots(figsize=(12, 4))
        tcol = "target" if kind == "hour" else "origin"
        for i, m in enumerate(names):
            f = pd.read_parquet(PRED / "test" / f"{m}_{kind}_seed0.parquet")
            f = f[f.k == k].set_index(tcol)
            if i == 0:
                obs = f.y.loc[WEEK[0]:WEEK[1]] if kind == "window" else y.loc[WEEK[0]:WEEK[1]]
                ax.plot(obs.index, obs, color="k", lw=2, label="observed")
            s = f["mean"].loc[WEEK[0]:WEEK[1]]
            color = ["#0072B2", "#D55E00", "#009E73", "#999999"][i]
            ax.plot(s.index, s, color=color, lw=1.2, ls=["-", "--", "-.", ":"][i], label=m)
        ax.set(title=f"Sample week {WEEK[0][:10]} to {WEEK[1][:10]}, test 2017 (exploratory); models fitted 2014–16",
               xlabel="target hour" if kind == "hour" else "forecast origin (last observed hour)", ylabel=what)
        ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        finish(fig, FIG / f"week_{kind}_{k}.png")


def latency_scatter(val: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (kind, k, title) in zip(axes, (("hour", 1, "Arrivals in hour h = 1"),
                                           ("window", 24, "Total arrivals over next W = 24 hours"))):
        g = val[(val.kind == kind) & (val.k == k)].set_index("model")
        for m in MODELS:
            ax.scatter(g.latency_median_ms[m], g.mae[m], s=60, label=m, **STYLE[m])
        ax.set(title=title, xscale="log", xlabel="median latency, one origin, all targets (ms, log scale)",
               ylabel="MAE, validation 2016 (arrivals)")
        ax.grid(alpha=0.3)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    finish(fig, FIG / "latency_vs_mae.png")


def bars(table: pd.DataFrame, category: str, value: str, title: str, path: Path) -> None:
    """Horizontal bars: one per category and target."""
    table = table.assign(target=np.where(table.kind == "hour", "h=", "W=") + table.k.astype(str))
    w = table.pivot(index=category, columns="target", values=value)[list(dict.fromkeys(table.target))].fillna(0)
    ax = w.plot.barh(figsize=(8, 0.5 * len(w) + 1.8), color=["#0072B2", "#56B4E9", "#D55E00", "#E69F00"], width=0.8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title=f"{title}\n(model reliance, not causal effect; validation 2016)", xlabel="share (fraction)",
           ylabel="")
    ax.legend(title="target", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    finish(ax.figure, path)


def importance() -> None:
    read = lambda n: pd.read_csv(IMP / f"{n}.csv")  # noqa: E731
    bars(read("xgboost_shap_groups"), "group", "share", "XGBoost: share of mean |TreeSHAP| by feature group",
         FIG_IMP / "xgboost_shap_groups.png")
    f = read("xgboost_shap_features")
    top = f.groupby("feature").share.mean().nlargest(10).index
    bars(f[f.feature.isin(top)], "feature", "share", "XGBoost: top 10 features by mean |TreeSHAP| share",
         FIG_IMP / "xgboost_shap_top_features.png")
    g = read("glm_variance_shares")
    for m, d in g.groupby("model"):
        bars(d, "block", "variance_share", f"{m}: linear-predictor variance share by block",
             FIG_IMP / f"{m}_variance_shares.png")
    bars(read("profile_level_variance"), "component", "variance_share",
         "ProfileLevel: variance share of log forecast", FIG_IMP / "profile_level_variance.png")
    bars(read("lstm_integrated_gradients"), "channel", "share", "LSTM: integrated gradients share by input channel",
         FIG_IMP / "lstm_integrated_gradients.png")


if __name__ == "__main__":
    tables = {s: pd.read_csv(REG / f"comparison_{s}.csv") for s in ("val", "test")}
    for split, t in tables.items():
        by_target(t, split, "mae", "MAE (arrivals)", "mae_by_target", ci=True)
        by_target(t, split, "r2", "R²", "r2_by_target")
        coverage(t, split)
    sample_week(tables["val"])
    latency_scatter(tables["val"])
    importance()
    print("figures written")
