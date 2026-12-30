"""W-specific variance inflation for window forecasts that are sums of hourly Poisson means.

A sum of independent Poissons is Poisson (Var = mu), but window counts are over-dispersed (shared within-day
shocks): Var(S_W) = phi_W * mu with phi_W > 1. The NB2 law with that mean and variance is moment-matched per row,
alpha = (phi - 1) / mu. phi <= 1 (or W absent, or ``phi`` None) is exactly the Poisson law.

``estimate_window_dispersion`` uses TRAINING data only: the model is refitted on all but the last six months of the
fitting frame and phi_W is the Pearson dispersion of non-overlapping windows in those six months (in-sample
residuals would understate it). The final model is still fitted on the whole frame by the caller.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from erdf.proba import nbinom_bounds, nbinom_exceed, poisson_bounds, poisson_exceed
from erdf.targets import WINDOWS, window_sums


def _alpha(mu: np.ndarray, phi: dict[int, float] | None, window: int) -> np.ndarray | None:
    """Per-row NB2 alpha if phi_W implies over-dispersion (> 1), else None (Poisson)."""
    p = (phi or {}).get(window)
    return (p - 1.0) / mu if p is not None and np.isfinite(p) and p > 1.0 else None


def window_bounds(mean: np.ndarray, phi: dict[int, float] | None, window: int) -> dict[str, np.ndarray]:
    mu = np.clip(np.asarray(mean, float), 1e-9, None)
    alpha = _alpha(mu, phi, window)
    return poisson_bounds(mu) if alpha is None else nbinom_bounds(mu, alpha)


def window_exceed(mean: np.ndarray, phi: dict[int, float] | None, window: int, thr: np.ndarray) -> np.ndarray:
    mu = np.clip(np.asarray(mean, float), 1e-9, None)
    alpha = _alpha(mu, phi, window)
    return poisson_exceed(mu, thr) if alpha is None else nbinom_exceed(mu, alpha, thr)


def estimate_window_dispersion(model, train: pd.DataFrame, windows: tuple[int, ...] = WINDOWS,
                               holdout_months: int = 6) -> dict[int, float]:
    """phi_W = mean over non-overlapping windows of (S - mu)^2 / mu (1 under Poisson). ``model`` is deep-copied,
    fitted before the hold-out and asked for window means inside it. Returns raw (unclipped) estimates."""
    first, last = train.index[0], train.index[-1]
    months = 12 * (last.year - first.year) + last.month - first.month + 1 - holdout_months
    cut = (first + pd.DateOffset(months=months)).ceil("D")
    m = copy.deepcopy(model)
    m.window_dispersion = None
    m.fit(train.loc[: cut - pd.Timedelta(hours=1)])
    y = train["y"].astype(float)
    out: dict[int, float] = {}
    for w in windows:
        s = window_sums(y, w)
        o = pd.date_range(cut - pd.Timedelta(hours=1), last - pd.Timedelta(hours=w), freq=f"{w}h")
        o = o[s.reindex(o).notna().to_numpy()]
        mu = np.clip(m.predict_window(train, o, w)["mean"].to_numpy(float), 1e-9, None)
        out[w] = float(np.mean((s.reindex(o).to_numpy() - mu) ** 2 / mu))
    return out
