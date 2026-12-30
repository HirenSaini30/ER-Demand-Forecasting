"""Negative-binomial (NB2) regression with alpha fitted by maximum likelihood.

Direct: one model per horizon and per window, each with a single dispersion alpha (Var = mu + alpha mu^2), which
is also its interval law (phi_W is not used).

The ~200-column one-hot design of ``PoissonGLM`` is singular for an unpenalised ML fit, so the calendar block is
reduced to hour-of-day x weekend one-hots (48) + month + holiday with first levels dropped (constant instead), and
duplicate / constant columns are removed. NB-vs-Poisson GLM comparisons therefore mix a likelihood change with a
calendar-resolution change.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from erdf.models.baselines import PoissonGLM
from erdf.proba import assemble, nbinom_bounds, nbinom_exceed
from erdf.targets import HOURS, WINDOWS

_ALPHA_FLOOR = 1e-6  # scipy needs finite n = 1/alpha


class NegBinGLM(PoissonGLM):
    name = "negbin_glm"

    def __init__(self, feature_set: str = "history+calendar", horizons: tuple[int, ...] = HOURS,
                 windows: tuple[int, ...] = WINDOWS, maxiter: int = 500):
        super().__init__(feature_set, horizons, windows, window_dispersion=None)
        self.maxiter = maxiter
        self.config = {"feature_set": feature_set, "horizons": list(self.horizons), "windows": list(self.windows),
                       "maxiter": maxiter}

    def _calendar_block(self, f: pd.DataFrame, window: bool) -> np.ndarray:
        hw = (f["hour"] + 24 * f["is_weekend"]).to_numpy().astype(int)
        blocks = [np.eye(48)[hw][:, 1:], np.eye(12)[f["month"].to_numpy().astype(int) - 1][:, 1:],
                  f[["is_holiday"]].to_numpy(float)]
        if window:
            blocks.append(f[["frac_weekend", "any_holiday"]].to_numpy(float))
        return np.hstack(blocks)

    def _design(self, f: pd.DataFrame, state: dict | None, window: bool) -> tuple[np.ndarray, dict]:
        """Leading constant; constant and duplicate columns are chosen at fit time (``state['keep']``)."""
        X, state = super()._design(f, state, window)
        if "keep" not in state:
            _, first = np.unique(X, axis=1, return_index=True)
            keep = np.zeros(X.shape[1], bool)
            keep[first] = True
            state = {**state, "keep": keep & (X.std(axis=0) > 0)}
        X = X[:, np.asarray(state["keep"], bool)]
        return np.hstack([np.ones((len(X), 1)), X]), state

    def _fit(self, train: pd.DataFrame) -> None:
        self._models, self._states, self.alpha_, self.converged_ = {}, {}, {}, {}
        for key, window, f, t in self._training_rows(train):
            X, self._states[key] = self._design(f, None, window)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pois = sm.GLM(t, X, family=sm.families.Poisson()).fit()  # start values
                nb = sm.NegativeBinomial(t, X).fit(start_params=np.append(pois.params, 0.1), method="bfgs",
                                                   maxiter=self.maxiter, disp=0)
            self._models[key] = (np.asarray(nb.params[:-1]), 0.0)
            self.alpha_[key] = float(nb.params[-1])
            self.converged_[key] = bool(nb.mle_retvals.get("converged", False))

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        X = self._matrix(data, index, k, kind)
        return np.exp(np.clip(X @ self._models[f"{kind}_{k}"][0], -30, 30))

    def _predict(self, data, index, k, kind) -> pd.DataFrame:
        mean = self._mean(data, index, k, kind)
        alpha = max(self.alpha_[f"{kind}_{k}"], _ALPHA_FLOOR)
        return assemble(index, mean, **nbinom_bounds(mean, alpha))

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        return self._predict(data, targets, horizon, "hour")

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        return self._predict(data, origins, window, "window")

    def exceed_proba(self, data, index, k, thr, kind="hour") -> np.ndarray:
        mean = self._mean(data, index, k, kind)
        return nbinom_exceed(mean, max(self.alpha_[f"{kind}_{k}"], _ALPHA_FLOOR), thr)

    def _save(self, path: Path) -> dict:
        return {**super()._save(path), "alpha": self.alpha_, "converged": self.converged_}

    def _load(self, s: dict, path: Path) -> None:
        super()._load(s, path)
        self.alpha_, self.converged_ = s["alpha"], s["converged"]
