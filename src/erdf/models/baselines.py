"""SeasonalNaive, HourOfWeekMean, ProfileLevel, OffsetGLM and Poisson GLM.

All implement ``erdf.evaluate.Forecaster``; ``predict*`` only reads rows at or before each origin.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from erdf.features import HISTORY, WSUMS, make_features, make_window_features
from erdf.models.base import Model
from erdf.models.window_dispersion import window_bounds, window_exceed
from erdf.proba import QUANTILES, assemble, poisson_bounds, poisson_exceed
from erdf.targets import HOURS, WINDOWS, window_sums

_H = pd.Timedelta(hours=1)
_Q = list(QUANTILES.values())


def _hour_of_week(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(idx.day_of_week * 24 + idx.hour)


def _how_means(y: pd.Series) -> np.ndarray:
    return y.groupby(_hour_of_week(y.index)).mean().reindex(range(168)).to_numpy()


class SeasonalNaive(Model):
    """Same hour last week: y_hat(tau) = y[tau - 168], else y[tau - 336], else the training hour-of-week mean.
    Windows sum those hourly values. Intervals: empirical quantiles of the training errors by hour of day
    (no predictive distribution, so there is no ``exceed_proba``)."""

    name = "seasonal_naive"

    def __init__(self, windows: tuple[int, ...] = WINDOWS):
        self.windows = tuple(windows)
        self.config = {"windows": list(self.windows)}

    def _fit(self, train: pd.DataFrame) -> None:
        y = train["y"].astype(float)
        self._how_mean = _how_means(y)

        def quantiles(e: pd.Series) -> np.ndarray:  # (24, 4) by hour of day, columns in QUANTILES order
            e = e.dropna()
            return e.groupby(e.index.hour).quantile(_Q).unstack().reindex(range(24)).to_numpy()

        self._hour_q = quantiles(y - y.shift(168))
        sums = {w: window_sums(y, w) for w in self.windows}
        self._window_q = {w: quantiles(s - s.shift(168)) for w, s in sums.items()}

    def _hour_values(self, y: pd.Series, taus: pd.DatetimeIndex) -> np.ndarray:
        first = y.reindex(taus - 168 * _H).to_numpy()
        mean = np.where(np.isnan(first), y.reindex(taus - 336 * _H).to_numpy(), first)
        return np.where(np.isnan(mean), self._how_mean[_hour_of_week(taus)], mean)

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if not 1 <= horizon <= 168:
            raise ValueError("seasonal naive needs 1 <= horizon <= 168")
        mean = self._hour_values(data["y"].astype(float), targets)
        q = self._hour_q[np.asarray(targets.hour)]
        return assemble(targets, mean, **{k: mean + q[:, i] for i, k in enumerate(QUANTILES)})

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        if window not in self.windows:
            raise ValueError(f"{self.name} was fitted for windows {self.windows}, not {window}")
        y = data["y"].astype(float)
        mean = sum(self._hour_values(y, origins + i * _H) for i in range(1, window + 1))
        q = self._window_q[window][np.asarray(origins.hour)]
        return assemble(origins, mean, **{k: mean + q[:, i] for i, k in enumerate(QUANTILES)})

    def _save(self, path: Path) -> dict:
        return {"how_mean": self._how_mean.tolist(), "hour_q": self._hour_q.tolist(),
                "window_q": {w: q.tolist() for w, q in self._window_q.items()}}

    def _load(self, s: dict, path: Path) -> None:
        self._how_mean, self._hour_q = np.asarray(s["how_mean"]), np.asarray(s["hour_q"])
        self._window_q = {int(w): np.asarray(q) for w, q in s["window_q"].items()}


class HourOfWeekMean(Model):
    """Mean of the same hour of week over the last ``weeks`` weeks (missing values skipped; if all are missing,
    the training hour-of-week mean).

    When that mean is exactly 0 the Poisson law degenerates, so intervals and ``exceed_proba`` use
    max(mean, ``dist_floor_frac`` x training hour-of-week mean) on those rows only; the point forecast is not
    changed."""

    name = "how_mean"

    def __init__(self, weeks: int = 4, dist_floor_frac: float = 0.1,
                 window_dispersion: str | dict[int, float] | None = "train"):
        self.weeks, self.dist_floor_frac, self.window_dispersion = weeks, dist_floor_frac, window_dispersion
        self.config = {"weeks": weeks, "dist_floor_frac": dist_floor_frac, "window_dispersion": window_dispersion}

    def _fit(self, train: pd.DataFrame) -> None:
        self._how_mean = _how_means(train["y"].astype(float))

    def _hour_mean(self, y: pd.Series, taus: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """(point mean, distribution mean) for the hours ``taus``; reads rows <= tau - 168 only."""
        lags = np.column_stack([y.reindex(taus - 168 * k * _H).to_numpy() for k in range(1, self.weeks + 1)])
        none = np.isnan(lags).all(axis=1)
        mean = np.nanmean(np.where(none[:, None], 0.0, lags), axis=1)
        train_mean = self._how_mean[_hour_of_week(taus)]
        mean = np.where(none, train_mean, mean)
        return mean, np.where(mean <= 0.0, np.nan_to_num(self.dist_floor_frac * train_mean), mean)

    def _window_means(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int):
        if window > 168:
            raise ValueError(f"{self.name} windows need W <= 168")
        y = data["y"].astype(float)
        parts = [self._hour_mean(y, origins + i * _H) for i in range(1, window + 1)]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if not 1 <= horizon <= 168:
            raise ValueError(f"{self.name} needs 1 <= horizon <= 168")
        mean, dist = self._hour_mean(data["y"].astype(float), targets)
        return assemble(targets, mean, **poisson_bounds(dist))

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        mean, dist = self._window_means(data, origins, window)
        return assemble(origins, mean, **window_bounds(dist, self.phi, window))

    def exceed_proba(self, data, index, k, thr, kind="hour") -> np.ndarray:
        if kind == "hour":
            return poisson_exceed(self._hour_mean(data["y"].astype(float), index)[1], thr)
        return window_exceed(self._window_means(data, index, k)[1], self.phi, k, thr)

    def _save(self, path: Path) -> dict:
        return {"how_mean": self._how_mean.tolist()}

    def _load(self, s: dict, path: Path) -> None:
        self._how_mean = np.asarray(s["how_mean"])


class _SumOfHours(Model):
    """Poisson models whose ``_mean(data, index, k, kind)`` gives the forecast mean: Poisson intervals for single
    hours, NB with phi_W for windows."""

    def predict(self, data: pd.DataFrame, targets: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        mean = self._mean(data, targets, horizon, "hour")
        return assemble(targets, mean, **poisson_bounds(mean))

    def predict_window(self, data: pd.DataFrame, origins: pd.DatetimeIndex, window: int) -> pd.DataFrame:
        mean = self._mean(data, origins, window, "window")
        return assemble(origins, mean, **window_bounds(mean, self.phi, window))

    def exceed_proba(self, data, index, k, thr, kind="hour") -> np.ndarray:
        """P(target > thr). kind='hour': index = target hours, k = horizon; 'window': origins, k = window."""
        mean = self._mean(data, index, k, kind)
        return poisson_exceed(mean, thr) if kind == "hour" else window_exceed(mean, self.phi, k, thr)


class ProfileLevel(_SumOfHours):
    """Training hour-of-week profile x trailing level. No tuning.

    mean(tau) = profile[how(tau)] * level(o) / train_mean, o = tau - h; level(o) = NaN-aware mean of y over
    (o - L, o] (min L // 2 observations, else ratio 1). A window is the sum of the hourly means at o + 1 .. o + W."""

    name = "profile_level"

    def __init__(self, L: int = 336, window_dispersion: str | dict[int, float] | None = "train"):
        self.L, self.window_dispersion = L, window_dispersion
        self.config = {"L": L, "window_dispersion": window_dispersion}

    def _fit(self, train: pd.DataFrame) -> None:
        y = train["y"].astype(float)
        self._train_mean = float(y.mean())
        self._profile = np.where(np.isnan(p := _how_means(y)), self._train_mean, p)

    def hour_means(self, data: pd.DataFrame, origins: pd.DatetimeIndex, steps: np.ndarray) -> np.ndarray:
        """(N, len(steps)) forecasts of y[o + i] for i in ``steps``."""
        y = data["y"].astype(float)
        lvl = y.rolling(self.L, min_periods=max(1, self.L // 2)).mean().reindex(origins).to_numpy()
        ratio = np.where(np.isnan(lvl), self._train_mean, lvl) / self._train_mean
        how = np.column_stack([_hour_of_week(origins + int(i) * _H) for i in steps])
        return self._profile[how] * ratio[:, None]

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        if k < 1:
            raise ValueError("horizon / window must be >= 1")
        if kind == "hour":
            return self.hour_means(data, index - k * _H, np.array([k]))[:, 0]
        return self.hour_means(data, index, np.arange(1, k + 1)).sum(axis=1)

    def _save(self, path: Path) -> dict:
        return {"train_mean": self._train_mean, "profile": self._profile.tolist()}

    def _load(self, s: dict, path: Path) -> None:
        self._train_mean, self._profile = s["train_mean"], np.asarray(s["profile"])


class OffsetGLM(_SumOfHours):
    """Poisson GLM with a log-level offset, direct (one model per horizon and per window).

    Hourly: y[tau] ~ Poisson(offset * exp(x'b)); x = one-hots of hour of week, month and holiday of tau;
    offset = trailing-168 h mean at o = tau - h (min 84 observations, else training mean) + 1.
    Window: S_W(o) ~ Poisson(offset * exp(x'b)); x = hour of week of o + 1, its month and any-holiday over the
    window; offset = ProfileLevel(168) window forecast.

    sklearn has no offset argument; a Poisson GLM with offset o equals one on y / o with sample weights o."""

    name = "offset_glm"
    LEVEL_WINDOW, LEVEL_MIN_PERIODS = 168, 84

    def __init__(self, alpha: float = 1e-5, horizons: tuple[int, ...] = HOURS, windows: tuple[int, ...] = WINDOWS,
                 max_iter: int = 200, window_dispersion: str | dict[int, float] | None = "train"):
        self.alpha, self.horizons, self.windows = alpha, tuple(horizons), tuple(windows)
        self.max_iter, self.window_dispersion = max_iter, window_dispersion
        self.config = {"alpha": alpha, "horizons": list(self.horizons), "windows": list(self.windows),
                       "max_iter": max_iter, "window_dispersion": window_dispersion}

    @staticmethod
    def _onehots(how, month, hol) -> np.ndarray:
        """(N, 181); rows with a NaN calendar value (window features past the end of data) are all-NaN."""
        how, month, hol = (np.asarray(a, float) for a in (how, month, hol))
        ok = ~(np.isnan(how) | np.isnan(month) | np.isnan(hol))
        x = np.full((len(how), 181), np.nan)
        x[ok] = np.hstack([np.eye(168)[how[ok].astype(int)], np.eye(12)[month[ok].astype(int) - 1], hol[ok, None]])
        return x

    def _xy(self, data: pd.DataFrame, k: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """Design and offset for every row of ``data`` (targets if kind='hour', origins if 'window')."""
        if kind == "hour":
            lvl = data["y"].astype(float).rolling(self.LEVEL_WINDOW, min_periods=self.LEVEL_MIN_PERIODS).mean()
            off = lvl.shift(k).fillna(self._profile._train_mean).to_numpy() + 1.0
            f, hol = make_features(data, k), "is_holiday"
        else:
            off = self._profile._mean(data, data.index, k, "window")
            f, hol = make_window_features(data, k), "any_holiday"
        return self._onehots(f["day_of_week"] * 24 + f["hour"], f["month"], f[hol]), off

    def _fit(self, train: pd.DataFrame) -> None:
        self._profile = ProfileLevel(self.LEVEL_WINDOW, window_dispersion=None).fit(train)
        self._models: dict[str, tuple[np.ndarray, float]] = {}
        y = train["y"].astype(float)
        for kind, ks in (("hour", self.horizons), ("window", self.windows)):
            for k in ks:
                t = (y if kind == "hour" else window_sums(y, k)).to_numpy()
                x, off = self._xy(train, k, kind)
                ok = ~np.isnan(t)
                m = PoissonRegressor(alpha=self.alpha, fit_intercept=False, solver="newton-cholesky",
                                     max_iter=self.max_iter, tol=1e-8).fit(x[ok], t[ok] / off[ok],
                                                                           sample_weight=off[ok])
                self._models[f"{kind}_{k}"] = (m.coef_, 0.0)

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        if f"{kind}_{k}" not in self._models:
            raise ValueError(f"{self.name}: no {kind} model for k={k}; fitted: {sorted(self._models)}")
        coef, intercept = self._models[f"{kind}_{k}"]
        x, off = self._xy(data, k, kind)
        pos = data.index.get_indexer(index)
        if (pos < 0).any():
            raise ValueError("index outside data index")
        x = x[pos]
        if np.isnan(x).any():
            raise ValueError(f"{self.name}: window origins need o + W inside data")
        return np.exp(x @ coef + intercept) * off[pos]

    def _save(self, path: Path) -> dict:
        return {"profile": self._profile._save(path),
                "models": {key: c.tolist() for key, (c, _) in self._models.items()}}

    def _load(self, s: dict, path: Path) -> None:
        self._profile = ProfileLevel(self.LEVEL_WINDOW, window_dispersion=None)
        self._profile._load(s["profile"], path)
        self._models = {key: (np.asarray(c), 0.0) for key, c in s["models"].items()}


class PoissonGLM(_SumOfHours):
    """Poisson regression (log link), direct: one model per horizon on ``make_features`` and per window on
    ``make_window_features``.

    feature_set: 'history' (log1p lags / rolling statistics), 'calendar' (one-hot hour of week, month, holiday)
    or 'history+calendar'. Preprocessing is fitted on training rows only: median imputation plus
    missing-indicators, continuous columns standardised. No time trend: history lags carry the level."""

    name = "poisson_glm"

    def __init__(self, feature_set: str = "history+calendar", horizons: tuple[int, ...] = HOURS,
                 windows: tuple[int, ...] = WINDOWS, alpha: float = 1e-3, max_iter: int = 1000,
                 window_dispersion: str | dict[int, float] | None = "train"):
        if feature_set not in ("history", "calendar", "history+calendar"):
            raise ValueError(f"unknown feature_set {feature_set!r}")
        self.feature_set, self.horizons, self.windows = feature_set, tuple(horizons), tuple(windows)
        self.alpha, self.max_iter, self.window_dispersion = alpha, max_iter, window_dispersion
        self.config = {"feature_set": feature_set, "horizons": list(self.horizons), "windows": list(self.windows),
                       "alpha": alpha, "max_iter": max_iter, "window_dispersion": window_dispersion}

    def _calendar_block(self, f: pd.DataFrame, window: bool) -> np.ndarray:
        how = (f["day_of_week"] * 24 + f["hour"]).to_numpy().astype(int)  # float after the window-feature shift
        blocks = [np.eye(168)[how], np.eye(12)[f["month"].to_numpy().astype(int) - 1],
                  f[["is_holiday"]].to_numpy(float)]
        if window:  # calendar of the whole window (known in advance)
            blocks.append(f[["frac_weekend", "any_holiday"]].to_numpy(float))
        return np.hstack(blocks)

    def _design(self, f: pd.DataFrame, state: dict | None, window: bool) -> tuple[np.ndarray, dict]:
        """``state`` None = fit preprocessing on ``f`` (training rows), else apply it."""
        blocks = []
        if "history" in self.feature_set:
            cont = HISTORY + (WSUMS if window else [])
            x = np.log1p(f[cont].astype(float).clip(lower=0))
            if state is None:
                med = x.median().fillna(0.0)
                xi = x.fillna(med)
                state = {"nan_cols": [c for c in cont if x[c].isna().any()], "median": med.to_numpy(),
                         "mu": xi.mean().to_numpy(), "sd": xi.std().replace(0, 1.0).fillna(1.0).to_numpy()}
            v = x.to_numpy()
            blocks.append((np.where(np.isnan(v), state["median"], v) - state["mu"]) / state["sd"])
            if state["nan_cols"]:
                blocks.append(x[state["nan_cols"]].isna().to_numpy(float))
        if "calendar" in self.feature_set:
            blocks.append(self._calendar_block(f, window))
        return np.hstack(blocks), (state or {})

    @staticmethod
    def _features(data: pd.DataFrame, k: int, kind: str) -> pd.DataFrame:
        return make_features(data, k) if kind == "hour" else make_window_features(data, k)

    def _training_rows(self, train: pd.DataFrame):
        """Yield (key, is_window, feature rows, target) for every horizon and window."""
        y = train["y"].astype(float)
        for kind, ks in (("hour", self.horizons), ("window", self.windows)):
            for k in ks:
                t = y if kind == "hour" else window_sums(y, k)
                obs = t.notna().to_numpy()
                yield f"{kind}_{k}", kind == "window", self._features(train, k, kind)[obs], t.to_numpy()[obs]

    def _fit(self, train: pd.DataFrame) -> None:
        self._models: dict[str, tuple[np.ndarray, float]] = {}
        self._states: dict[str, dict] = {}
        for key, window, f, t in self._training_rows(train):
            X, self._states[key] = self._design(f, None, window)
            m = PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter).fit(X, t)
            self._models[key] = (m.coef_, float(m.intercept_))

    def _matrix(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        key = f"{kind}_{k}"
        if key not in self._states:
            raise ValueError(f"{self.name}: no {kind} model for k={k}; fitted: {sorted(self._states)}")
        return self._design(self._features(data, k, kind).loc[index], self._states[key], kind == "window")[0]

    def _mean(self, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, kind: str) -> np.ndarray:
        X = self._matrix(data, index, k, kind)
        coef, intercept = self._models[f"{kind}_{k}"]
        return np.exp(X @ coef + intercept)

    def _save(self, path: Path) -> dict:
        def jsonable(d: dict) -> dict:
            return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()}

        return {"models": {k: {"coef": c.tolist(), "intercept": i} for k, (c, i) in self._models.items()},
                "states": {k: jsonable(s) for k, s in self._states.items()}}

    def _load(self, s: dict, path: Path) -> None:
        self._models = {k: (np.asarray(v["coef"]), v["intercept"]) for k, v in s["models"].items()}
        self._states = {k: {c: v if c == "nan_cols" else np.asarray(v) for c, v in d.items()}
                        for k, d in s["states"].items()}
