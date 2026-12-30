"""Leak-safe features for the direct strategy.

Row index = target time tau; forecast origin o = tau - horizon hours. Every history feature is a pure positional
shift of at least ``horizon`` hours, so it only uses information at or before o. Calendar features are functions of
tau (known in advance). No statistics are fitted here.
"""
from __future__ import annotations

import math

import holidays
import numpy as np
import pandas as pd

CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
HISTORY = ["y_o", "y_o_m1", "y_o_m2", "y_o_m23", "lag_same_hour_1d", "lag_same_hour_2d", "lag_168h",
           "lag_336h", "roll_mean_24", "roll_std_24", "roll_mean_168", "roll_std_168"]
WSUMS = ["wsum_1d", "wsum_7d", "wsum_mean_4w"]  # past window sums (counts) in make_window_features
WINDOW_EXTRA = ["frac_weekend", "any_holiday", *WSUMS]


def _check_hourly(idx: pd.DatetimeIndex) -> None:
    if len(idx) < 2 or not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("index must be a continuous hourly DatetimeIndex")


def holiday_flags(idx: pd.DatetimeIndex) -> np.ndarray:
    """Boolean array: is the date of each timestamp a US holiday."""
    hol = holidays.country_holidays("US", years=range(idx.year.min(), idx.year.max() + 1))
    return idx.normalize().isin(pd.DatetimeIndex(list(hol.keys())))


def make_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Feature matrix for target hours tau = df.index and origin o = tau - horizon.

    ``df``: continuous hourly frame with column ``y`` (NaN = missing)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    _check_hourly(df.index)
    y, h, idx = df["y"].astype("float64"), horizon, df.index
    out = pd.DataFrame(index=idx)
    # calendar of tau
    out["hour"] = idx.hour
    out["day_of_week"] = idx.day_of_week
    out["month"] = idx.month
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    out["is_holiday"] = holiday_flags(idx).astype(int)
    # history, all at or before o
    out["y_o"], out["y_o_m1"], out["y_o_m2"], out["y_o_m23"] = (y.shift(h + k) for k in (0, 1, 2, 23))
    k0 = math.ceil(h / 24)
    out["lag_same_hour_1d"] = y.shift(24 * k0)  # y[tau - 24*ceil(h/24)], always <= o
    out["lag_same_hour_2d"] = y.shift(24 * (k0 + 1))
    out["lag_168h"] = y.shift(168)
    out["lag_336h"] = y.shift(336)
    for w, mp in ((24, 12), (168, 84)):
        r = y.rolling(w, min_periods=mp)
        out[f"roll_mean_{w}"] = r.mean().shift(h)
        out[f"roll_std_{w}"] = r.std().shift(h)
    return out


def make_window_features(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Features for the cumulative target S_W(o) = y[o+1] + ... + y[o+W]; row index = ORIGIN o.

    = make_features(h=1) of the first window hour tau = o+1 (calendar of o+1, history <= o), plus window calendar
    (share of weekend hours, any holiday: known in advance) and past window sums complete at o: the same window
    24*ceil(W/24) h earlier, one week earlier, and the mean over the last 4 weeks. Rows o with o + W beyond the end
    of ``df`` have NaN window calendar.
    """
    out = make_features(df, 1).shift(-1)  # row o <- features of tau = o + 1
    cal = out[["is_weekend", "is_holiday"]].shift(1)  # calendar of hour o itself, to roll forward

    def forward_mean(s: pd.Series) -> pd.Series:  # mean over (o, o+W]
        return s.rolling(window, min_periods=window).mean().shift(-window)

    out["frac_weekend"] = forward_mean(cal.is_weekend)
    hol = forward_mean(cal.is_holiday)
    out["any_holiday"] = (hol > 0).astype(float).where(hol.notna())
    s = df["y"].astype("float64").rolling(window, min_periods=window).sum().shift(-window)  # S_W(o)
    out["wsum_1d"] = s.shift(24 * math.ceil(window / 24))
    out["wsum_7d"] = s.shift(168)
    out["wsum_mean_4w"] = pd.concat([s.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    return out
