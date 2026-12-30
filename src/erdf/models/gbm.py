"""XGBoost, direct: one ``XGBRegressor`` per horizon and per window on the leak-safe features.

Early stopping uses the chronologically last ``holdout_weeks`` of the TRAINING frame; with ``refit_full`` the model
is then refitted on the whole frame with that number of trees.

``normalize_level`` (default True) counters volume growth that trees cannot extrapolate: the target and every
count-valued feature are divided by the origin-time level (``roll_mean_168``, fallback ``roll_mean_24``, then the
training mean; windows use W x level) and predictions are multiplied back. The scale is
max(m * level + level_eps, m * level_floor), replaced by 1 if not positive.

Intervals: Poisson for single hours, NB with phi_W for windows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from erdf.features import CALENDAR, HISTORY, WSUMS, make_features, make_window_features
from erdf.models.baselines import _SumOfHours
from erdf.targets import HOURS, WINDOWS, window_sums

DEFAULT_PARAMS: dict = {
    "max_depth": 3,
    "learning_rate": 0.1,
    "min_child_weight": 20,
    "n_estimators": 1000,  # upper bound; early stopping picks the actual number
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
# Window (cumulative-target) models: the configuration selected on 2016 validation in the research repository
# (Phase S tuning, mean window MAE 5.828 vs 5.850 for the hourly settings) — DECISIONS P7.
DEFAULT_WINDOW_PARAMS: dict = {"max_depth": 4, "learning_rate": 0.05}


def level_scale(base: np.ndarray, eps: float = 0.0, floor: float = 0.0, mult: float = 1.0) -> np.ndarray:
    """max(mult * base + eps, mult * floor); a non-positive scale becomes 1 so divisions stay finite."""
    s = np.maximum(mult * np.asarray(base, float) + eps, mult * floor)
    return np.where(s > 0, s, 1.0)


class XGBoostForecaster(_SumOfHours):
    name = "xgboost"

    def __init__(self, feature_set: str = "history+calendar", normalize_level: bool = True,
                 params: dict | None = None, horizons: tuple[int, ...] = HOURS,
                 windows: tuple[int, ...] = WINDOWS, objective: str = "count:poisson", holdout_weeks: int = 13,
                 early_stopping_rounds: int = 50, refit_full: bool = True, seed: int = 0, n_jobs: int | None = 2,
                 level_eps: float = 0.0, level_floor: float = 0.0,
                 window_dispersion: str | dict[int, float] | None = "train",
                 window_params: dict | None = None):
        if feature_set not in ("history", "calendar", "history+calendar"):
            raise ValueError(f"unknown feature_set {feature_set!r}")
        self.feature_set, self.normalize_level, self.objective = feature_set, normalize_level, objective
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.window_params = {**self.params, **DEFAULT_WINDOW_PARAMS, **(window_params or {})}
        self.horizons, self.windows = tuple(horizons), tuple(windows)
        self.holdout_weeks, self.early_stopping_rounds = holdout_weeks, early_stopping_rounds
        self.refit_full, self.seed, self.n_jobs = refit_full, seed, n_jobs
        self.level_eps, self.level_floor, self.window_dispersion = level_eps, level_floor, window_dispersion
        self.config = {"feature_set": feature_set, "normalize_level": normalize_level, "params": self.params,
                       "horizons": list(self.horizons), "windows": list(self.windows), "objective": objective,
                       "holdout_weeks": holdout_weeks, "early_stopping_rounds": early_stopping_rounds,
                       "refit_full": refit_full, "seed": seed, "n_jobs": n_jobs, "level_eps": level_eps,
                       "level_floor": level_floor, "window_dispersion": window_dispersion,
                       "window_params": self.window_params}
        history, calendar = "history" in feature_set, "calendar" in feature_set
        self._count_cols = HISTORY if history else []  # divided by the hourly level
        self._wsum_cols = WSUMS if history else []  # divided by W x level
        self.columns = self._count_cols + (CALENDAR if calendar else [])
        self.window_columns = self.columns + self._wsum_cols + (["frac_weekend", "any_holiday"] if calendar else [])
        self.models: dict[str, XGBRegressor] = {}

    def _design(self, data: pd.DataFrame, k: int, kind: str) -> tuple[pd.DataFrame, np.ndarray]:
        """Feature matrix (rows = targets or origins) and level (ones unless ``normalize_level``)."""
        hour = kind == "hour"
        f = make_features(data, k) if hour else make_window_features(data, k)
        cols = self.columns if hour else self.window_columns
        if not self.normalize_level:
            return f[cols], np.ones(len(f))
        base = f["roll_mean_168"].fillna(f["roll_mean_24"]).fillna(self._train_mean).to_numpy()
        hourly = level_scale(base, self.level_eps, self.level_floor)
        X = f[cols].copy()
        X[self._count_cols] = X[self._count_cols].div(hourly, axis=0)
        if hour:
            return X, hourly
        level = level_scale(base, self.level_eps, self.level_floor, mult=k)
        X[self._wsum_cols] = X[self._wsum_cols].div(level, axis=0)
        return X, level

    def _new(self, kind: str = "hour", **kw) -> XGBRegressor:
        params = self.params if kind == "hour" else self.window_params
        return XGBRegressor(objective=self.objective, tree_method="hist", random_state=self.seed,
                            n_jobs=self.n_jobs, **{**params, **kw})

    def _fit_one(self, X: pd.DataFrame, t: np.ndarray, purge: int, kind: str = "hour") -> XGBRegressor:
        """``purge`` drops training rows whose window target reaches into the early-stopping hold-out."""
        cut = len(X) - self.holdout_weeks * 168
        if cut <= 0:
            raise ValueError("training frame shorter than the early-stopping hold-out")
        ok, pos = ~np.isnan(t), np.arange(len(X))
        tr, ho = ok & (pos < cut - purge), ok & (pos >= cut)
        m = self._new(kind, early_stopping_rounds=self.early_stopping_rounds)
        m.fit(X[tr], t[tr], eval_set=[(X[ho], t[ho])], verbose=False)
        if self.refit_full:
            m = self._new(kind, n_estimators=int(m.best_iteration) + 1)
            m.fit(X[ok], t[ok], verbose=False)
        return m

    def _fit(self, train: pd.DataFrame) -> None:
        y = train["y"].astype(float)
        self._train_mean = float(y.mean())
        self.models = {}
        for kind, ks in (("hour", self.horizons), ("window", self.windows)):
            for k in ks:
                X, level = self._design(train, k, kind)
                t = (y if kind == "hour" else window_sums(y, k)).to_numpy() / level
                self.models[f"{kind}_{k}"] = self._fit_one(X, t, purge=0 if kind == "hour" else k, kind=kind)

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        key = f"{kind}_{k}"
        if key not in self.models:
            raise ValueError(f"no {kind} model for k={k}; fitted: {sorted(self.models)}")
        X, level = self._design(data, k, kind)
        pos = data.index.get_indexer(index)
        if (pos < 0).any():
            raise ValueError("index outside data index")
        return np.clip(self.models[key].predict(X.iloc[pos]) * level[pos], 0.0, None)

    def _save(self, path: Path) -> dict:
        for key, m in self.models.items():
            m.save_model(path / f"{key}.json")
        return {"train_mean": self._train_mean, "models": sorted(self.models)}

    def _load(self, s: dict, path: Path) -> None:
        self._train_mean, self.models = s["train_mean"], {}
        for key in s["models"]:
            m = XGBRegressor(n_jobs=1)  # single origin: thread start-up would dominate
            m.load_model(path / f"{key}.json")
            self.models[key] = m
