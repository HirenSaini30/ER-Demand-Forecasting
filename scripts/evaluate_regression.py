"""Regression evaluation of all models on validation 2016 and test 2017 (exploratory). DECISIONS P2-P4, P7.

Usage: uv run python scripts/evaluate_regression.py [predict] [metrics] [latency]   (default: all, in that order)

predict  fit and backtest every model, save per-target predictions to reports/predictions/
metrics  comparison tables from the saved predictions (keeps latency columns if latency.csv exists)
latency  one-origin serving latency of the artifacts (run on a quiet machine), then refresh the tables
"""
from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erdf import serving  # noqa: E402
from erdf.data import load_hourly  # noqa: E402
from erdf.evaluate import backtest_hourly, backtest_windows, interval_metrics, point_metrics  # noqa: E402
from erdf.models import MODELS, make_model  # noqa: E402
from erdf.targets import SPLITS  # noqa: E402

PRED = ROOT / "reports" / "predictions"
OUT = ROOT / "reports" / "regression"
STOCHASTIC = {"xgboost": range(5), "lstm": range(5)}
BASELINES = ("seasonal_naive", "how_mean")
SCHEMA = ["k", "y", "mean", "lo80", "hi80", "lo95", "hi95"]  # after 'target' (hour) or 'origin' (window)
TIME_COL = {"hour": "target", "window": "origin"}
METRICS = ["mae", "rmse", "wape", "r2", "bias", "cov80", "cov95", "is95"]
N_BOOT = 2000
FAMILY = {"hour": "Arrivals in hour h", "window": "Total arrivals over next W hours"}
SPLIT_TITLE = {"val": "Validation 2016", "test": "Test 2017 — exploratory (previously inspected)"}


def pred_path(split: str, model: str, kind: str, seed: int, root: Path = PRED) -> Path:
    return root / split / f"{model}_{kind}_seed{seed}.parquet"


def save_predictions(model, data: pd.DataFrame, split: str, seed: int = 0, root: Path = PRED,
                     fit: bool = True) -> None:
    hourly = backtest_hourly(model, data, split, fit=fit).rename(columns={"horizon": "k"})
    windows = backtest_windows(model, data, split, fit=False).rename(columns={"window": "k"})
    for kind, f in (("hour", hourly), ("window", windows)):
        p = pred_path(split, model.name, kind, seed, root)
        p.parent.mkdir(parents=True, exist_ok=True)
        f[[TIME_COL[kind], *SCHEMA]].reset_index(drop=True).to_parquet(p, index=False)


def predict_all() -> None:
    data = load_hourly()
    for split in ("val", "test"):
        for name in MODELS:
            for seed in STOCHASTIC.get(name, [0]):
                t0 = time.perf_counter()
                model = make_model(name, seed=seed) if name in STOCHASTIC else make_model(name)
                save_predictions(model, data, split, seed)
                print(f"{split:4s} {name:15s} seed {seed}  {time.perf_counter() - t0:6.1f} s", flush=True)


def block_bootstrap(times: pd.DatetimeIndex, values: np.ndarray, block: int, split: str, n_boot: int = N_BOOT,
                    seed: int = 0) -> np.ndarray:
    """(n_boot, n_series) means under a circular moving-block bootstrap on the split's calendar hours (missing
    hours keep their place and count zero). The same seed gives the same blocks, so differences are paired."""
    start, end = SPLITS[split]
    grid = pd.date_range(start, end, freq="h")
    pos = grid.get_indexer(times)
    assert (pos >= 0).all()
    full, count = np.zeros((len(grid), values.shape[1])), np.zeros(len(grid))
    full[pos], count[pos] = values, 1.0

    def block_sums(a: np.ndarray) -> np.ndarray:  # sum of a[i : i + block], circular, every start i
        c = np.cumsum(np.concatenate([np.zeros((1, *a.shape[1:])), a, a[:block]]), axis=0)
        return c[block : block + len(a)] - c[: len(a)]

    s, n = block_sums(full), block_sums(count)
    starts = np.random.default_rng(seed).integers(0, len(grid), (n_boot, int(np.ceil(len(grid) / block))))
    return s[starts].sum(1) / n[starts].sum(1)[:, None]


def poisson_floor(mu: np.ndarray) -> float:
    """Mean of E|Y - mu| for Y ~ Poisson(mu) = 2 mu pmf(floor(mu)): the MAE if the means were exactly right."""
    mu = np.clip(mu, 1e-9, None)
    return float(np.mean(2 * mu * stats.poisson.pmf(np.floor(mu), mu)))


def select_baselines(table: pd.DataFrame) -> dict[tuple[str, int], str]:
    """Strongest baseline per (kind, k): lowest VALIDATION MAE among SeasonalNaive and HourOfWeekMean."""
    v = table[(table.split == "val") & table.model.isin(BASELINES)]
    best = v.loc[v.groupby(["kind", "k"]).mae.idxmin()]
    return {(r.kind, int(r.k)): r.model for r in best.itertuples()}


def metrics_all() -> pd.DataFrame:
    rows = []
    for split in ("val", "test"):
        for kind in ("hour", "window"):
            tcol = TIME_COL[kind]
            runs = {m: [pd.read_parquet(pred_path(split, m, kind, s)) for s in STOCHASTIC.get(m, [0])]
                    for m in MODELS}
            ref = runs["profile_level"][0]
            for fs in runs.values():
                for f in fs:  # identical target set for every model and seed
                    pd.testing.assert_frame_equal(f[[tcol, "k", "y"]], ref[[tcol, "k", "y"]])
            for k, idx in ref.groupby("k").indices.items():
                # windows are placed on their first hour (origin + 1), which always lies inside the split
                times = pd.DatetimeIndex(ref[tcol].iloc[idx]) + pd.Timedelta(hours=int(kind == "window"))
                block = 168 if kind == "hour" else max(168, 2 * int(k))
                # per-row absolute error averaged over seeds: its mean is the seed-mean MAE
                ae = np.column_stack([np.mean([np.abs(f["mean"].to_numpy()[idx] - f.y.to_numpy()[idx])
                                               for f in runs[m]], axis=0) for m in MODELS])
                boot = block_bootstrap(times, ae, block, split)
                i_pl = list(MODELS).index("profile_level")
                for i, m in enumerate(MODELS):
                    per_seed = []
                    for f in runs[m]:
                        g = f.iloc[idx]
                        per_seed.append({**point_metrics(g.y, g["mean"]), **interval_metrics(g),
                                         "poisson_floor_mae": poisson_floor(g["mean"].to_numpy())
                                         if kind == "hour" else np.nan})
                    s = pd.DataFrame(per_seed)
                    d = boot[:, i] - boot[:, i_pl]
                    rows.append({
                        "split": split, "kind": kind, "k": int(k), "model": m, "n": int(len(idx)),
                        "n_seeds": len(s), "block_h": block,
                        **{c: s[c].mean() for c in METRICS},
                        **{f"{c}_sd": s[c].std(ddof=1) if len(s) > 1 else np.nan for c in METRICS},
                        "poisson_floor_mae": s.poisson_floor_mae.mean(),
                        "mae_ci_lo": np.quantile(boot[:, i], 0.025), "mae_ci_hi": np.quantile(boot[:, i], 0.975),
                        "diff_vs_profile": ae[:, i].mean() - ae[:, i_pl].mean(),
                        "diff_ci_lo": np.quantile(d, 0.025), "diff_ci_hi": np.quantile(d, 0.975),
                    })
    t = pd.DataFrame(rows)
    base = select_baselines(t)
    mae = t.set_index(["split", "kind", "k", "model"]).mae
    t["baseline"] = [base[(r.kind, r.k)] for r in t.itertuples()]
    t["improvement_vs_baseline"] = [1 - r.mae / mae[(r.split, r.kind, r.k, r.baseline)] for r in t.itertuples()]
    t["skill_vs_profile"] = [1 - r.mae / mae[(r.split, r.kind, r.k, "profile_level")] for r in t.itertuples()]
    lat = OUT / "latency.csv"
    if lat.exists():
        t = t.merge(pd.read_csv(lat)[["model", "latency_median_ms", "latency_p95_ms"]], on="model", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        t[t.split == split].to_csv(OUT / f"comparison_{split}.csv", index=False)
    write_markdown(t, lat)
    return t


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines) + "\n"


def wide(t: pd.DataFrame, split: str, kind: str, col: str, fmt: str, sd: bool = False) -> str:
    g = t[(t.split == split) & (t.kind == kind)].set_index(["model", "k"])
    ks = sorted(g.index.get_level_values("k").unique())
    rows = []
    for m in MODELS:
        cells = [m]
        for k in ks:
            r = g.loc[(m, k)]
            cell = format(r[col], fmt)
            if sd and r.n_seeds > 1:
                cell += f" ± {format(r[col + '_sd'], fmt.replace('+', ''))}"
            cells.append(cell)
        rows.append(cells)
    return md_table(["model", *[f"{'h' if kind == 'hour' else 'W'}={k}" for k in ks]], rows)


def write_markdown(t: pd.DataFrame, latency: Path) -> None:
    specs = [("MAE", "mae", ".3f", True), ("RMSE", "rmse", ".3f", True), ("WAPE", "wape", ".4f", True),
             ("R²", "r2", ".3f", True), ("Bias (forecast − observed)", "bias", "+.3f", True),
             ("80 % interval coverage", "cov80", ".3f", True), ("95 % interval coverage", "cov95", ".3f", True),
             ("Interval score 95 %", "is95", ".2f", True),
             ("MAE improvement over strongest baseline", "improvement_vs_baseline", "+.1%", False),
             ("MAE skill vs ProfileLevel", "skill_vs_profile", "+.1%", False),
             ("MAE − ProfileLevel MAE", "diff_vs_profile", "+.3f", False)]
    out = ["# Regression comparison (generated by scripts/evaluate_regression.py)\n",
           "Research prototype, not clinically validated. XGBoost and LSTM: mean ± sd over seeds 0–4. "
           "Block-bootstrap 95 % CIs are in comparison_{val,test}.csv.\n"]
    for split in ("val", "test"):
        out.append(f"\n## {SPLIT_TITLE[split]}\n")
        for kind in ("hour", "window"):
            g = t[(t.split == split) & (t.kind == kind)].drop_duplicates("k").sort_values("k")
            p = "h" if kind == "hour" else "W"
            out.append(f"\n### {FAMILY[kind]} ({SPLIT_TITLE[split]})\n")
            out.append("Targets n: " + ", ".join(f"{p}={r.k}: {r.n}" for r in g.itertuples()) +
                       ". Strongest baseline (chosen on 2016 validation): " +
                       ", ".join(f"{p}={r.k}: {r.baseline}" for r in g.itertuples()) + ".\n")
            for title, col, fmt, sd in specs:
                out.append(f"\n**{title}**\n\n{wide(t, split, kind, col, fmt, sd)}")
    if latency.exists():
        lat = pd.read_csv(latency)
        out.append("\n## Inference latency (one origin, all hours and windows)\n\n" + md_table(
            ["model", "median ms", "p95 ms"],
            [[r.model, f"{r.latency_median_ms:.1f}", f"{r.latency_p95_ms:.1f}"] for r in lat.itertuples()]))
        r = lat.iloc[0]
        out.append(f"\n{r.hardware}; {int(r.calls)} calls; load average at measurement {r.load_avg}.\n")
    (OUT / "comparison.md").write_text("\n".join(out))


def latency(calls: int = 200) -> None:
    data = load_hourly()
    # distinct 2017 origins (seeded, same for every model) so SARIMA's filter cache cannot help across calls
    hours = pd.date_range("2017-01-01", "2017-12-29", freq="h")
    origins = hours[np.random.default_rng(0).choice(len(hours), calls, replace=False)]
    load0 = os.getloadavg()[0]
    rows = []
    for name in MODELS:
        m = serving.load(name)
        m.forecast_hourly(data, origins[0]), m.forecast_windows(data, origins[0])  # warm-up, not timed
        ms = []
        for o in origins:
            t0 = time.perf_counter()
            m.forecast_hourly(data, o)
            m.forecast_windows(data, o)
            ms.append((time.perf_counter() - t0) * 1000)
        rows.append({"model": name, "latency_median_ms": np.median(ms), "latency_p95_ms": np.quantile(ms, 0.95)})
        print(f"{name:15s} median {rows[-1]['latency_median_ms']:8.1f} ms", flush=True)
    lat = pd.DataFrame(rows).assign(
        calls=calls, hardware=f"Apple M4 Pro, 14 cores, 48 GB, macOS {platform.mac_ver()[0]}, CPU inference",
        load_avg=f"{load0:.1f} (start) / {os.getloadavg()[0]:.1f} (end)")
    OUT.mkdir(parents=True, exist_ok=True)
    lat.to_csv(OUT / "latency.csv", index=False)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["predict", "metrics", "latency"]
    if "predict" in steps:
        predict_all()
    if "latency" in steps:
        latency()
    if "metrics" in steps or "latency" in steps:
        metrics_all()
