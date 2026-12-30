"""Demand-level classes (docs/DECISIONS.md P5): expected load, not surges.

Classes per target from the fitting-period distribution of that target pooled over all origins:
Low (0) if y < q25, High (2) if y > q75, else Moderate (1). Both inequalities are strict, so a count equal to q25
or q75 is Moderate; with integer counts Moderate therefore holds more than 50 % of the training targets.

``kind``/``k`` follow ``erdf``: kind='hour', index = target hours, k = horizon; kind='window', index = origins,
k = W.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from erdf.features import make_features, make_window_features
from erdf.models.baselines import PoissonGLM
from erdf.models.gbm import DEFAULT_PARAMS, DEFAULT_WINDOW_PARAMS
from erdf.targets import window_sums

CLASSES = ("Low", "Moderate", "High")
_H = pd.Timedelta(hours=1)


def thresholds(fit_y: pd.Series, kind: str, k: int) -> tuple[float, float]:
    """(q25, q75) of the target over the fitting frame ``fit_y``: single hours, or all W-hour sums fully inside it."""
    w = k if kind == "window" else 1
    q25, q75 = np.quantile(fit_y.rolling(w, min_periods=w).sum().dropna(), [0.25, 0.75])
    return float(q25), float(q75)


def label(values, thr: tuple[float, float]) -> np.ndarray:
    v = np.asarray(values, float)
    if np.isnan(v).any():
        raise ValueError("cannot label missing values")
    return np.where(v < thr[0], 0, np.where(v > thr[1], 2, 1))


def target_values(y: pd.Series, index: pd.DatetimeIndex, kind: str, k: int) -> np.ndarray:
    """The observed target for each row of ``index`` (NaN if not fully observed or outside ``y``)."""
    return (window_sums(y, k) if kind == "window" else y).reindex(index).to_numpy()


def class_proba(model, data: pd.DataFrame, index: pd.DatetimeIndex, k: int, thr: tuple[float, float],
                kind: str) -> np.ndarray:
    """(n, 3) class probabilities under the model's own predictive law (``exceed_proba`` is P(Y > t))."""
    high = model.exceed_proba(data, index, k, thr[1], kind=kind)
    low = 1.0 - model.exceed_proba(data, index, k, np.ceil(thr[0]) - 1, kind=kind)  # counts: Y < q25
    return np.clip(np.column_stack([low, 1.0 - low - high, high]), 0.0, 1.0)


class DedicatedClassifier:
    """Direct classifier for one target on the regression features; no class weighting.

    ``logreg``: multinomial logistic regression (C = 1) on PoissonGLM's preprocessing (log1p and standardised
    history, one-hot hour of week and month). ``xgboost``: multi:softprob on the raw features with the regression
    model's tree settings and early stopping on the last 13 training weeks, then refit."""

    HOLDOUT, PATIENCE = 13 * 168, 50

    def __init__(self, algo: str, kind: str, k: int, seed: int = 0):
        if algo not in ("logreg", "xgboost"):
            raise ValueError(f"unknown algo {algo!r}")
        self.algo, self.kind, self.k, self.seed = algo, kind, k, seed

    def _features(self, data: pd.DataFrame) -> pd.DataFrame:
        return (make_features if self.kind == "hour" else make_window_features)(data, self.k)

    def _matrix(self, f: pd.DataFrame):
        if self.algo == "xgboost":
            return f
        X, self._state = PoissonGLM()._design(f, self._state, self.kind == "window")
        return X

    def fit(self, train: pd.DataFrame) -> DedicatedClassifier:
        self.thr = thresholds(train["y"], self.kind, self.k)
        t = target_values(train["y"], train.index, self.kind, self.k)
        ok, f = ~np.isnan(t), self._features(train)
        self._state = None
        X, c = self._matrix(f[ok]), label(t[ok], self.thr)
        if self.algo == "logreg":
            self.model = LogisticRegression(max_iter=5000).fit(X, c)
            return self
        params = {**DEFAULT_PARAMS, **(DEFAULT_WINDOW_PARAMS if self.kind == "window" else {})}
        kw = dict(objective="multi:softprob", tree_method="hist", random_state=self.seed, n_jobs=2)
        pos, cut = np.flatnonzero(ok), len(train) - self.HOLDOUT
        tr = pos < cut - (self.k if self.kind == "window" else 0)  # purge windows reaching into the hold-out
        ho = pos >= cut
        m = XGBClassifier(**params, **kw, early_stopping_rounds=self.PATIENCE)
        m.fit(X[tr], c[tr], eval_set=[(X[ho], c[ho])], verbose=False)
        self.model = XGBClassifier(**{**params, "n_estimators": m.best_iteration + 1}, **kw).fit(X, c)
        return self

    def predict_proba(self, data: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
        return self.model.predict_proba(self._matrix(self._features(data).loc[index]))

    def predict(self, data: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
        return self.predict_proba(data, index).argmax(axis=1)


def baseline_classes(train: pd.DataFrame, data: pd.DataFrame, index: pd.DatetimeIndex, kind: str,
                     k: int) -> dict[str, np.ndarray]:
    """majority, calendar (training mode for the target's hour of week; ties go to the lower class) and
    seasonal_naive (class of the same target 168 h earlier, else 336 h earlier, else calendar)."""
    thr = thresholds(train["y"], kind, k)
    offset = _H if kind == "window" else pd.Timedelta(0)  # a window is keyed by its first hour

    def how(i: pd.DatetimeIndex) -> np.ndarray:
        s = i + offset
        return np.asarray(s.day_of_week * 24 + s.hour)

    t = target_values(train["y"], train.index, kind, k)
    ok = ~np.isnan(t)
    counts = np.zeros((168, 3))
    np.add.at(counts, (how(train.index[ok]), label(t[ok], thr)), 1)
    majority = int(counts.sum(0).argmax())
    mode = np.where(counts.sum(1) > 0, counts.argmax(1), majority)
    calendar = mode[how(index)]
    prev = target_values(data["y"], index - 168 * _H, kind, k)
    prev = np.where(np.isnan(prev), target_values(data["y"], index - 336 * _H, kind, k), prev)
    seasonal = np.where(np.isnan(prev), calendar, label(np.nan_to_num(prev), thr))
    return {"majority": np.full(len(index), majority), "calendar": calendar, "seasonal_naive": seasonal}


def confusion(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(3, 3) counts, rows = true class, columns = predicted."""
    return np.bincount(3 * np.asarray(true) + np.asarray(pred), minlength=9).reshape(3, 3)


def scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from confusion counts of shape (..., 3, 3); undefined precision / recall / F1 count as 0."""
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted, n = cm.sum(-1), cm.sum(-2), cm.sum((-2, -1))

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    p, r, f1 = div(tp, predicted), div(tp, support), div(2 * tp, predicted + support)
    out = {f"{m}_{c}": v[..., i] for m, v in (("precision", p), ("recall", r), ("f1", f1))
           for i, c in enumerate(CLASSES)}
    out["macro_f1"] = f1.mean(-1)
    out["weighted_f1"] = (f1 * support).sum(-1) / n
    out["accuracy"] = tp.sum(-1) / n
    out["balanced_accuracy"] = r.sum(-1) / (support > 0).sum(-1)  # mean recall over classes that occur
    return out


def macro_f1_gain_ci(index: pd.DatetimeIndex, true: np.ndarray, preds: list[np.ndarray], base: np.ndarray,
                     block: int = 168, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(gain, lo95, hi95) of macro F1 over ``base``, paired circular moving-block bootstrap over time.

    ``preds``: one array per seed; the statistic is their mean macro F1. Missing hours stay as gaps in the grid."""
    pos = np.asarray((index - index[0]) // _H)
    n = pos[-1] + 1
    block = min(block, n)
    starts = np.random.default_rng(seed).integers(0, n, (n_boot, int(np.ceil(n / block))))

    def f1(pred: np.ndarray) -> tuple[float, np.ndarray]:
        onehot = np.zeros((n, 9))
        onehot[pos, 3 * true + pred] = 1
        cum = np.vstack([np.zeros(9), np.cumsum(np.vstack([onehot, onehot[:block]]), axis=0)])
        sums = cum[block:block + n] - cum[:n]  # block starting at each hour, wrapping around
        boot = sums[starts].sum(1).reshape(n_boot, 3, 3)
        return float(scores(confusion(true, pred))["macro_f1"]), scores(boot)["macro_f1"]

    point, boot = zip(*(f1(p) for p in preds))
    bp, bb = f1(base)
    lo, hi = np.quantile(np.mean(boot, axis=0) - bb, [0.025, 0.975])
    return float(np.mean(point) - bp), float(lo), float(hi)
