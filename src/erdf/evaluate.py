"""Evaluation protocol: Forecaster contract, rolling-origin backtests, leakage check and metrics.

Splits, horizons and target rows are defined in ``erdf.targets`` (re-exported here).
"""
from __future__ import annotations

import time
from typing import Protocol

import numpy as np
import pandas as pd

from erdf.proba import INTERVAL_COLS
from erdf.targets import (HOURS, SPLITS, WINDOWS, fit_frame, split_frame, target_index, window_origins,
                          window_sums)

__all__ = ["HOURS", "SPLITS", "WINDOWS", "INTERVAL_COLS", "Forecaster", "backtest_hourly", "backtest_windows",
           "check_no_leakage", "fit_frame", "interval_metrics", "interval_score", "point_metrics",
           "poisson_deviance", "split_frame", "summarize", "target_index", "window_origins", "window_sums"]


class Forecaster(Protocol):
    """Every model implements this. ``predict*`` may only read rows of ``data`` with index <= the origin."""

    name: str

    def fit(self, train: pd.DataFrame) -> Forecaster:
        """Fit hourly and window forecasts on ``train`` only."""
        ...

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        """Single hour ``tau`` for each target, origin tau - horizon. Indexed by ``targets``;
        columns mean, lo80, hi80, lo95, hi95."""
        ...

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        """S_W(o) for each origin. Indexed by ``origins``; same columns. ``data`` must cover o + W
        (window calendar is read from the index, never y)."""
        ...


def check_no_leakage(model: Forecaster, data: pd.DataFrame, index: pd.DatetimeIndex, k: int,
                     kind: str = "hour", n: int = 5, seed: int = 0) -> None:
    """Assert forecasts are unchanged when every row after the origin is garbage.

    kind='hour': index = target hours, k = horizon. kind='window': index = origins, k = window.
    ``model`` must be fitted. Raises AssertionError on leakage."""
    rng = np.random.default_rng(seed)
    predict = model.predict if kind == "hour" else model.predict_window
    ref = predict(data, index, k)
    for t in rng.choice(index, size=min(n, len(index)), replace=False):
        t = pd.Timestamp(t)
        origin = t - pd.Timedelta(hours=k) if kind == "hour" else t
        bad = data.copy()
        after = bad.index > origin
        for c in bad.columns:
            bad.loc[after, c] = rng.integers(0, 60, after.sum()).astype(float)
        got = predict(bad, pd.DatetimeIndex([t]), k)
        np.testing.assert_allclose(
            got.loc[t].to_numpy(float), ref.loc[t, got.columns].to_numpy(float), rtol=1e-5, atol=1e-6,
            err_msg=f"{model.name}: forecast at origin {origin} ({kind} {k}) depends on later data")


def _fit(model: Forecaster, data: pd.DataFrame, split: str, fit: bool) -> None:
    if split not in ("val", "test"):
        raise ValueError(f"evaluate on 'val' or 'test', not {split!r}")
    if fit:
        model.fit(fit_frame(data, split))


def backtest_hourly(model: Forecaster, data: pd.DataFrame, split: str, horizons: tuple[int, ...] = HOURS,
                    fit: bool = True) -> pd.DataFrame:
    """Long frame: target, origin, horizon, y, mean, lo80, hi80, lo95, hi95. Targets = every observed hour of
    the split, identical for all models and horizons. ``fit=False`` reuses a model already fitted for the split.
    ``attrs['predict_s']`` is the total prediction time."""
    _fit(model, data, split, fit)
    targets = target_index(data, split)
    y = data.loc[targets, "y"].to_numpy()
    frames = []
    t0 = time.perf_counter()
    for h in horizons:
        p = model.predict(data, targets, h)
        if not p.index.equals(targets):
            raise ValueError(f"{model.name}: predict must return exactly the requested targets (h={h})")
        frames.append(p.reset_index(drop=True).assign(target=targets, origin=targets - pd.Timedelta(hours=h),
                                                      horizon=h, y=y))
    out = pd.concat(frames, ignore_index=True)[["target", "origin", "horizon", "y", "mean", *INTERVAL_COLS]]
    out.attrs["predict_s"] = time.perf_counter() - t0
    return out


def backtest_windows(model: Forecaster, data: pd.DataFrame, split: str, windows: tuple[int, ...] = WINDOWS,
                     fit: bool = True) -> pd.DataFrame:
    """Long frame: origin, window, y (= S_W), mean, lo80, hi80, lo95, hi95. Origins = every fully observed window
    inside the split, identical for all models."""
    _fit(model, data, split, fit)
    frames = []
    t0 = time.perf_counter()
    for w in windows:
        origins = window_origins(data, split, w)
        p = model.predict_window(data, origins, w)
        if not p.index.equals(origins):
            raise ValueError(f"{model.name}: predict_window must return exactly the requested origins (W={w})")
        y = window_sums(data["y"], w).reindex(origins).to_numpy()
        frames.append(p.reset_index(drop=True).assign(origin=origins, window=w, y=y))
    out = pd.concat(frames, ignore_index=True)[["origin", "window", "y", "mean", *INTERVAL_COLS]]
    out.attrs["predict_s"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------- metrics

def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean unit Poisson deviance 2[y log(y/mu) - (y - mu)], with 0·log 0 = 0; mu clipped at 1e-6."""
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-6, None)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return float(np.mean(2.0 * (ylogy - (y - mu))))


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, WAPE, R² (SST around the evaluation-period mean), bias = mean(yhat - y), deviance, n."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "wape": float(np.sum(np.abs(e)) / np.sum(y)) if np.sum(y) > 0 else float("nan"),
        "r2": 1.0 - float(np.sum(e**2)) / sst if sst > 0 else float("nan"),
        "bias": float(np.mean(e)),
        "poisson_dev": poisson_deviance(y, yhat),
        "n": int(len(y)),
    }


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Mean interval (Winkler) score of central (1 - alpha) intervals (Gneiting & Raftery 2007, eq. 43):
    (hi - lo) + (2/alpha)(lo - y)·1[y < lo] + (2/alpha)(y - hi)·1[y > hi]. Lower is better."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((hi - lo) + 2 / alpha * np.clip(lo - y, 0, None) + 2 / alpha * np.clip(y - hi, 0, None)))


def interval_metrics(p: pd.DataFrame) -> dict[str, float]:
    """cov80/95, width80/95, is80/95 from columns y, lo*, hi*."""
    out: dict[str, float] = {}
    for level in (80, 95):
        lo, hi = p[f"lo{level}"], p[f"hi{level}"]
        out[f"cov{level}"] = float(((p.y >= lo) & (p.y <= hi)).mean())
        out[f"width{level}"] = float((hi - lo).mean())
        out[f"is{level}"] = interval_score(p.y, lo, hi, 1 - level / 100)
    return out


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """One row of point and interval metrics per horizon (backtest_hourly) or window (backtest_windows)."""
    key = "horizon" if "horizon" in preds else "window"
    return pd.DataFrame([{key: k, **point_metrics(p.y, p["mean"]), **interval_metrics(p)}
                         for k, p in preds.groupby(key)])
