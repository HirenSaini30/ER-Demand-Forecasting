"""SARIMA with exact vectorised multi-step forecasts from a single Kalman-filter pass.

State-space / recursive. Parameters are estimated once on the training frame (the Kalman filter handles NaN). At
predict time they are held fixed, the filter runs once over ``data['y']`` and every origin's forecast comes from the
stored one-step state predictions (statsmodels: ``predicted_state[:, t]`` = E[alpha_t | y_{<t}]):

    a_{o+h|o} = T^{h-1} a_{o+1|o}                                  y_hat = Z a_{o+h|o}
    P_{o+h|o} = T^{h-1} P_{o+1|o} T'^{h-1} + sum_{j<=h-2} T^j R Q R' T'^j
    Var(y_{o+h} | y_{<=o}) = Z P_{o+h|o} Z' + H

For windows the forecast error of S_W(o) is B (alpha_{o+1} - a_{o+1|o}) + sum_{l=1}^{W-1} g_l eta_{o+l}
+ sum_i eps_{o+i}, with B = sum_{i=1..W} Z T^{i-1} and g_l = sum_{i=l+1..W} Z T^{i-1-l} R; the terms are
independent, so Var(S_W | y_{<=o}) = B P_{o+1|o} B' + sum_l g_l Q g_l' + W H exactly.

Filtering years of hourly history takes seconds, so ``fit`` also stores the predicted state after the training
frame. Data starting exactly one hour after it are filtered from that state, which is exact (the filter is Markov);
serving uses this for every origin after the fitting period.

Intervals are Gaussian, clipped at 0. ``predictive="poisson"`` keeps the SARIMA mean but uses a Poisson law.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX

from erdf.models.base import Model
from erdf.proba import QUANTILES, assemble, gauss_exceed, poisson_bounds, poisson_exceed


class SARIMA(Model):
    """SARIMAX on raw ``y`` (no exogenous regressors, no trend term; D=1 seasonal differencing carries the level).
    Order (1,0,1)(1,1,1)[24] was selected on 2016 validation."""

    name = "sarima"

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1),
                 seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 24), maxiter: int = 50,
                 predictive: str = "gaussian"):
        if predictive not in ("gaussian", "poisson"):
            raise ValueError(f"predictive must be 'gaussian' or 'poisson', not {predictive!r}")
        self.order, self.seasonal_order = tuple(order), tuple(seasonal_order)
        self.maxiter, self.predictive = maxiter, predictive
        self.config = {"order": list(self.order), "seasonal_order": list(self.seasonal_order), "maxiter": maxiter,
                       "predictive": predictive}
        self._cache: tuple[bytes, object] | None = None

    def _model(self, y: np.ndarray) -> SARIMAX:
        return SARIMAX(y, order=self.order, seasonal_order=self.seasonal_order)

    def _fit(self, train: pd.DataFrame) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(train["y"].to_numpy(float)).fit(disp=False, maxiter=self.maxiter)
        self.params_ = np.asarray(res.params, float)
        self.end_ = train.index[-1]
        self.state_ = np.asarray(res.predicted_state[:, -1])
        self.state_cov_ = np.asarray(res.predicted_state_cov[:, :, -1])
        self._cache = None

    def history_start(self, origin: pd.Timestamp, data_start: pd.Timestamp) -> pd.Timestamp:
        return self.end_ + pd.Timedelta(hours=1) if origin > self.end_ else data_start

    def _filtered(self, data: pd.DataFrame):
        """Filter results of the fitted parameters over ``data['y']`` (cached: backtests call once per horizon)."""
        y, resume = data["y"].to_numpy(float), data.index[0] == self.end_ + pd.Timedelta(hours=1)
        key = bytes([resume]) + y.tobytes()
        if self._cache is None or self._cache[0] != key:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = self._model(y)
                if resume:
                    model.ssm.initialize_known(self.state_, self.state_cov_)
                res = model.filter(self.params_)
            self._cache = (key, res)
        return self._cache[1]

    def _moments(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str):
        """Unclipped (mean, variance) of y_{o+k} (kind='hour', index = targets) or S_k(o) ('window', origins)."""
        if k < 1:
            raise ValueError("horizon / window must be >= 1")
        window = kind == "window"
        pos = data.index.get_indexer(index)
        if (pos < 0).any():
            raise ValueError("targets/origins must lie in data")
        o = pos if window else pos - k
        if (o < 0).any():
            raise ValueError("origin before the start of data")
        res = self._filtered(data)
        ssm, fr = res.model.ssm, res.filter_results
        mats = [ssm.design, ssm.transition, ssm.selection, ssm.state_cov, ssm.obs_cov]  # (., ., 1) if invariant
        if any(m.shape[-1] != 1 for m in mats) or np.any(ssm.state_intercept) or np.any(ssm.obs_intercept):
            raise NotImplementedError("time-varying matrices or intercepts are not supported")
        Z, T, R, Q, H = (m[:, :, 0] for m in mats)
        a = fr.predicted_state[:, o + 1]  # (states, n): alpha_{o+1|o}
        P = fr.predicted_state_cov[:, :, o + 1]
        if not window:
            RQR = R @ Q @ R.T
            z, c = Z.copy(), 0.0  # z_h = Z T^{h-1}
            for _ in range(k - 1):
                c += (z @ RQR @ z.T).item()
                z = z @ T
            c += H[0, 0]
            b = z.ravel()
        else:
            powers = [Z.copy()]  # Z T^{i-1}
            for _ in range(k - 1):
                powers.append(powers[-1] @ T)
            b = sum(powers).ravel()
            c = k * H[0, 0]
            for lag in range(1, k):
                g = sum(powers[: k - lag]) @ R
                c += (g @ Q @ g.T).item()
        return b @ a, np.maximum(np.einsum("i,ijn,j->n", b, P, b) + c, 0.0)

    def _predict(self, data, index, k, kind) -> pd.DataFrame:
        mean, var = self._moments(data, index, k, kind)
        if self.predictive == "poisson":
            return assemble(index, mean, **poisson_bounds(mean))
        sd = np.sqrt(var)
        return assemble(index, mean, **{c: mean + stats.norm.ppf(q) * sd for c, q in QUANTILES.items()})

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        return self._predict(data, targets, horizon, "hour")

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        return self._predict(data, origins, window, "window")

    def exceed_proba(self, data, index, k, thr, kind="hour") -> np.ndarray:
        mean, var = self._moments(data, index, k, kind)
        if self.predictive == "poisson":
            return poisson_exceed(mean, thr)
        return gauss_exceed(mean, np.sqrt(var), thr)

    def _save(self, path: Path) -> dict:
        return {"params": self.params_.tolist(), "end": str(self.end_), "state": self.state_.tolist(),
                "state_cov": self.state_cov_.tolist()}

    def _load(self, s: dict, path: Path) -> None:
        self.params_, self._cache = np.asarray(s["params"]), None
        self.end_ = pd.Timestamp(s["end"])
        self.state_, self.state_cov_ = np.asarray(s["state"]), np.asarray(s["state_cov"])
