"""Recompute the headline numbers and write reports/verification/headline_numbers.csv.

file value       : read from reports/regression/*.csv or reports/classification/metrics_*.csv
recomputed value : refit with erdf (seed 0) and score with erdf.evaluate / erdf.classify; for XGBoost and LSTM
                   (5 seeds) the seed-mean is recomputed from the saved per-seed predictions in reports/predictions/
                   and seed 0 is additionally refitted (checked against the saved seed-0 file, not the 5-seed mean).
latency          : re-measured through erdf.serving (100 origins); machine load differs, so it only checks the
                   order of magnitude (within a factor of 2).
Usage: uv run python reports/verification/verify_headline_numbers.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from erdf import classify as C  # noqa: E402
from erdf import serving  # noqa: E402
from erdf.data import load_hourly  # noqa: E402
from erdf.evaluate import backtest_windows, point_metrics  # noqa: E402
from erdf.models import make_model  # noqa: E402
from erdf.targets import fit_frame, window_origins  # noqa: E402

REG, PRED, CLS = ROOT / "reports/regression", ROOT / "reports/predictions", ROOT / "reports/classification"
OUT = ROOT / "reports/verification/headline_numbers.csv"
MODELS = {"profile_level": "ProfileLevel", "xgboost": "XGBoost", "offset_glm": "OffsetGLM", "lstm": "LSTM",
          "how_mean": "hour-of-week mean"}
# README / FINAL_REPORT: W=6 MAE, W=6 R2, W=24 WAPE %, latency ms
EXPECTED_VAL = {
    "profile_level": (4.162, 0.76, 8.9, 7.8), "xgboost": (4.199, 0.75, 9.1, 33.6),
    "offset_glm": (4.208, 0.75, 9.2, 32.8), "lstm": (4.269, 0.74, 9.3, 59.8), "how_mean": (4.539, 0.71, 9.6, 20.0)}


def decimals(x: float) -> int:
    s = f"{x}"
    return len(s.split(".")[1]) if "." in s else 0


def row(claim: str, expected: float, file_value: float, recomputed: float | None, pct: bool = False,
        latency: bool = False) -> dict:
    """Match: file and recomputed value round to ``expected`` at its stated precision. Latency: the file value
    rounds to it and the re-measured value is within a factor of 2 (different machine load)."""
    scale, d = (100 if pct else 1), decimals(expected)
    f, r = file_value * scale, None if recomputed is None else recomputed * scale
    ok = round(f, d) == round(expected, d)
    if r is not None:
        ok &= 0.5 <= r / expected <= 2.0 if latency else round(r, d) == round(expected, d)
    return {"claim": claim, "expected": f"{expected}{' %' if pct else ''}", "file_value": f,
            "recomputed_value": np.nan if r is None else r, "match": bool(ok)}


def window_preds(split: str, model: str, k: int, seeds=(0,)) -> list[pd.DataFrame]:
    return [(f := pd.read_parquet(PRED / split / f"{model}_window_seed{s}.parquet"))[f.k == k] for s in seeds]


def seed_mean(split: str, model: str, k: int, metric: str) -> float:
    seeds = range(5) if model in ("xgboost", "lstm") else (0,)
    return float(np.mean([point_metrics(f.y, f["mean"])[metric] for f in window_preds(split, model, k, seeds)]))


def latency_ms(name: str, data: pd.DataFrame, calls: int = 100) -> float:
    m = serving.load(name)
    hours = pd.date_range("2017-01-01", "2017-12-29", freq="h")
    origins = hours[np.random.default_rng(0).choice(len(hours), calls, replace=False)]
    m.forecast_hourly(data, origins[0]), m.forecast_windows(data, origins[0])
    ms = []
    for o in origins:
        t0 = time.perf_counter()
        m.forecast_hourly(data, o), m.forecast_windows(data, o)
        ms.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ms))


def main() -> None:
    data = load_hourly()
    val = pd.read_csv(REG / "comparison_val.csv").set_index(["kind", "k", "model"])
    test = pd.read_csv(REG / "comparison_test.csv").set_index(["kind", "k", "model"])
    rows, notes = [], []
    for name, label in MODELS.items():
        fitted = make_model(name).fit(fit_frame(data, "val"))  # seed 0 for xgboost / lstm
        bt = backtest_windows(fitted, data, "val", windows=(6, 24), fit=False)
        own = {w: point_metrics(g.y, g["mean"]) for w, g in bt.groupby("window")}
        if name in ("xgboost", "lstm"):  # refit seed 0 vs saved seed 0; headline = 5-seed mean of saved files
            saved0 = point_metrics(*(lambda f: (f.y, f["mean"]))(window_preds("val", name, 6)[0]))["mae"]
            notes.append(f"{name} seed-0 refit W=6 MAE {own[6]['mae']:.4f} vs saved seed-0 file {saved0:.4f}")
            rec = {m: seed_mean("val", name, w, m) for w, m in ((6, "mae"), (6, "r2"), (24, "wape"))}
        else:
            rec = {"mae": own[6]["mae"], "r2": own[6]["r2"], "wape": own[24]["wape"]}
        mae, r2, wape, lat = EXPECTED_VAL[name]
        rows += [row(f"val 2016 {label} W=6 MAE", mae, val.loc[("window", 6, name), "mae"], rec["mae"]),
                 row(f"val 2016 {label} W=6 R2", r2, val.loc[("window", 6, name), "r2"], rec["r2"]),
                 row(f"val 2016 {label} W=24 WAPE", wape, val.loc[("window", 24, name), "wape"], rec["wape"],
                     pct=True),
                 row(f"val 2016 {label} latency median ms (re-measured, factor-2 check)", lat,
                     val.loc[("window", 6, name), "latency_median_ms"], latency_ms(name, data), latency=True)]
    # 2017 exploratory: ProfileLevel W=24, refitted on 2014-16
    pl = make_model("profile_level").fit(fit_frame(data, "test"))
    hm = make_model("how_mean").fit(fit_frame(data, "test"))
    t24 = {m.name: point_metrics(*(lambda g: (g.y, g["mean"]))(backtest_windows(m, data, "test", (24,), fit=False)))
           for m in (pl, hm)}
    f_pl = test.loc[("window", 24, "profile_level")]
    rows += [row("test 2017 ProfileLevel W=24 WAPE", 8.0, f_pl.wape, t24["profile_level"]["wape"], pct=True),
             row("test 2017 ProfileLevel W=24 MAE", 9.214, f_pl.mae, t24["profile_level"]["mae"]),
             row("test 2017 ProfileLevel W=24 MAE reduction vs hour-of-week mean", 10.3, f_pl.improvement_vs_baseline,
                 1 - t24["profile_level"]["mae"] / t24["how_mean"]["mae"], pct=True)]
    # 2017 classification, W=6: method = profile_level:proba (validation-selected derived method)
    m = pd.read_csv(CLS / "metrics_test.csv").set_index(["kind", "k", "method"]).loc[("window", 6,
                                                                                        "profile_level:proba")]
    idx = window_origins(data, "test", 6)
    thr = C.thresholds(fit_frame(data, "test")["y"], "window", 6)
    true = C.label(C.target_values(data["y"], idx, "window", 6), thr)
    pred = C.class_proba(pl, data, idx, 6, thr, "window").argmax(1)
    s = C.scores(C.confusion(true, pred))
    rows += [row("test 2017 W=6 class accuracy (profile_level:proba)", 76.9, m.accuracy, float(s["accuracy"]),
                 pct=True),
             row("test 2017 W=6 macro F1 (profile_level:proba)", 0.760, m.macro_f1, float(s["macro_f1"]))]
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")
    print(out.to_string())
    print("\n".join(notes))


if __name__ == "__main__":
    main()
