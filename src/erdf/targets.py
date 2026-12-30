"""What is forecast, and on which rows every model is scored (docs/DECISIONS.md P1, P2).

``data``  : DataFrame on a continuous hourly DatetimeIndex (naive local time) with column ``y`` (NaN = missing).
origin o  : start of the last fully observed hour; a forecast at o may use rows with index <= o.
hourly    : horizon h in HOURS targets the single hour starting at o + h.
window    : W in WINDOWS targets S_W(o) = y[o+1] + ... + y[o+W].
"""
from __future__ import annotations

import pandas as pd

HOURS: tuple[int, ...] = (1, 4, 6, 12, 24)
WINDOWS: tuple[int, ...] = (4, 6, 12, 24)  # "next 1 hour" is h = 1 and is reported once, as h = 1
SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2014-01-01 00:00", "2015-12-31 23:00"),
    "val": ("2016-01-01 00:00", "2016-12-31 23:00"),
    "test": ("2017-01-01 00:00", "2017-12-31 23:00"),
}


def split_frame(data: pd.DataFrame, split: str) -> pd.DataFrame:
    start, end = SPLITS[split]
    return data.loc[start:end]


def fit_frame(data: pd.DataFrame, split: str) -> pd.DataFrame:
    """Fitting frame for evaluating on ``split``: val -> 2014-15; test -> 2014-16 (also the artifact frame)."""
    if split not in ("val", "test"):
        raise ValueError(f"evaluate on 'val' or 'test', not {split!r}")
    last = SPLITS["train" if split == "val" else "val"][1]
    return data.loc[SPLITS["train"][0]:last]


def target_index(data: pd.DataFrame, split: str) -> pd.DatetimeIndex:
    """Every observed hour of the split: the hourly targets, identical for all models and horizons."""
    y = split_frame(data, split)["y"]
    return pd.DatetimeIndex(y.index[y.notna()])


def window_sums(y: pd.Series, window: int) -> pd.Series:
    """S_W(o) = sum of y[o+1 .. o+W], indexed by origin o; NaN if any hour in the window is missing."""
    return y.rolling(window, min_periods=window).sum().shift(-window)


def window_origins(data: pd.DataFrame, split: str, window: int) -> pd.DatetimeIndex:
    """Origins whose whole window (o, o+W] lies inside the split and is fully observed."""
    start, end = (pd.Timestamp(t) for t in SPLITS[split])
    s = window_sums(data["y"], window)
    o = s.index[s.notna()]
    o = o[(o + pd.Timedelta(hours=1) >= start) & (o + pd.Timedelta(hours=window) <= end)]
    return pd.DatetimeIndex(o)
