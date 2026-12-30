"""Predictive distributions: forecast frames, interval bounds and exceedance probabilities P(Y > thr).

Counts are integers, so "Y > thr" (strict) equals "Y >= floor(thr) + 1". The Gaussian approximation is evaluated
at floor(thr) + 0.5 (continuity correction), so every model family answers the same event.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

INTERVAL_COLS = ("lo80", "hi80", "lo95", "hi95")
QUANTILES = {"lo80": 0.10, "hi80": 0.90, "lo95": 0.025, "hi95": 0.975}  # 80 % and 95 % central intervals


def assemble(index: pd.DatetimeIndex, mean: np.ndarray, **bounds: np.ndarray) -> pd.DataFrame:
    """Forecast frame (mean, lo80, hi80, lo95, hi95): everything clipped at 0 and lo <= mean <= hi enforced.

    The clamp only matters in edge cases (clipped negative means, tiny Poisson means whose upper quantile is 0,
    empirical residual quantiles that do not straddle 0)."""
    m = np.clip(np.asarray(mean, float), 0.0, None)
    out = {"mean": m}
    for k, v in bounds.items():
        v = np.clip(np.asarray(v, float), 0.0, None)
        out[k] = np.minimum(v, m) if k.startswith("lo") else np.maximum(v, m)
    return pd.DataFrame(out, index=index)[["mean", *INTERVAL_COLS]]


def poisson_bounds(mean: np.ndarray) -> dict[str, np.ndarray]:
    mu = np.clip(np.asarray(mean, float), 1e-9, None)
    return {c: stats.poisson.ppf(q, mu) for c, q in QUANTILES.items()}


def nbinom_bounds(mean: np.ndarray, alpha: float | np.ndarray) -> dict[str, np.ndarray]:
    """NB2: Var = mu + alpha mu^2 (scipy n = 1/alpha, p = n / (n + mu))."""
    mu = np.clip(np.asarray(mean, float), 1e-9, None)
    n = 1.0 / np.asarray(alpha, float)
    return {c: stats.nbinom.ppf(q, n, n / (n + mu)) for c, q in QUANTILES.items()}


def poisson_exceed(mu: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return stats.poisson.sf(np.floor(thr), np.clip(np.asarray(mu, float), 1e-9, None))


def nbinom_exceed(mu: np.ndarray, alpha: float | np.ndarray, thr: np.ndarray) -> np.ndarray:
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    n = 1.0 / np.asarray(alpha, float)
    return stats.nbinom.sf(np.floor(thr), n, n / (n + mu))


def gauss_exceed(mu: np.ndarray, sd: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return stats.norm.sf((np.floor(thr) + 0.5 - np.asarray(mu, float)) / np.clip(np.asarray(sd, float), 1e-9, None))
