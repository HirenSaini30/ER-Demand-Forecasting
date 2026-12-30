"""Feature leakage and known-answer horizon alignment. ``check_no_leakage`` cannot see an off-by-one that reads
OLDER data than allowed, so alignment is pinned separately."""
import math

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import synth_frame

from erdf.features import CALENDAR, HISTORY, WINDOW_EXTRA, make_features, make_window_features
from erdf.models.baselines import PoissonGLM
from erdf.models.gbm import XGBoostForecaster
from erdf.models.lstm import HORIZON_OUT, L, LSTMForecaster, _windows
from erdf.targets import HOURS, WINDOWS

IDX = pd.date_range("2016-01-01", periods=24 * 60, freq="h")


def synth() -> pd.DataFrame:
    df = pd.DataFrame({"y": np.random.default_rng(0).poisson(5, len(IDX)).astype(float)}, index=IDX)
    df.iloc[100:110, 0] = np.nan
    return df


@pytest.mark.parametrize("h", HOURS)
def test_no_leakage_after_origin(h):
    df = synth()
    base = make_features(df, h)
    assert list(base.columns) == CALENDAR + HISTORY
    for tau in IDX[[400, 777, 1200, 1439]]:
        bad = df.copy()
        bad.loc[IDX > tau - pd.Timedelta(hours=h), "y"] = 1e6
        pd.testing.assert_series_equal(base.loc[tau], make_features(bad, h).loc[tau])


@pytest.mark.parametrize("h", [*HOURS, 30])
def test_known_answer_ramp(h):
    f = make_features(synth_frame(np.arange(800)), h)  # y_t = t, so a feature equals its source hour
    for tau in (400, 517, 799):
        r, o = f.iloc[tau], tau - h
        assert (r.y_o, r.y_o_m1, r.y_o_m2, r.y_o_m23) == (o, o - 1, o - 2, o - 23)
        assert r.lag_same_hour_1d == tau - 24 * math.ceil(h / 24) <= o
        assert r.lag_same_hour_2d == tau - 24 * (math.ceil(h / 24) + 1)
        assert (r.lag_168h, r.lag_336h) == (tau - 168, tau - 336)
        for w in (24, 168):
            assert r[f"roll_mean_{w}"] == pytest.approx(np.arange(o - w + 1, o + 1).mean())
            assert r[f"roll_std_{w}"] == pytest.approx(np.arange(o - w + 1, o + 1).std(ddof=1))


def test_calendar():
    f = make_features(synth(), 1)
    assert f.loc["2016-01-01", "is_holiday"].eq(1).all() and f.loc["2016-01-02", "is_holiday"].eq(0).all()
    assert f.loc["2016-01-02", "is_weekend"].eq(1).all()


@pytest.mark.parametrize("w", WINDOWS)
def test_window_features_no_leakage(w):
    df = synth()
    base = make_window_features(df, w)
    assert set(WINDOW_EXTRA) <= set(base.columns)
    for o in IDX[[500, 901, 1300]]:
        bad = df.copy()
        bad.loc[IDX > o, "y"] = 777.0
        pd.testing.assert_series_equal(base.loc[o], make_window_features(bad, w).loc[o])


def test_window_features_known_answer():
    df = synth_frame(np.arange(24 * 40), "2016-01-01")
    t = 24 * 30  # y = position
    r = make_window_features(df, 4).iloc[t]
    assert r.y_o == t  # history ends at the origin
    assert r.wsum_1d == sum(range(t - 23, t - 19))  # window (o-24, o-20]
    assert r.wsum_7d == sum(range(t - 167, t - 163))
    assert r.hour == (df.index[t] + pd.Timedelta(hours=1)).hour  # calendar of the first window hour


# ------------------------------------------------------------------ direct models: one hour off is measurable
def _ar1(n: int, phi: float = 0.9, sd: float = 3.0, level: float = 100.0) -> np.ndarray:
    e, x = np.random.default_rng(0).normal(0, sd, n), np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return level + x


def _theory_rmse(k: int, phi: float = 0.9, sd: float = 3.0) -> float:
    return float(np.sqrt(sd**2 * (1 - phi ** (2 * k)) / (1 - phi**2)))


@pytest.mark.parametrize("make", [
    lambda: PoissonGLM("history", horizons=(1, 4), windows=(), window_dispersion=None),
    lambda: XGBoostForecaster("history", normalize_level=False, horizons=(1, 4), windows=(), holdout_weeks=4,
                              refit_full=False, params={"n_estimators": 100, "max_depth": 2},
                              window_dispersion=None),
], ids=["glm", "xgb"])
def test_direct_models_use_origin_aligned_information(make):
    """AR(1): the error at lead h is known. Reading one hour too fresh gives RMSE near theory(h-1), one hour too
    stale near theory(h+1); the model must sit at theory(h)."""
    n_train = 15000
    df = synth_frame(_ar1(n_train + 3000))
    model = make().fit(df.iloc[:n_train])
    targets = df.index[n_train + 200:]
    for h in (1, 4):
        pred = model.predict(df, targets, h)["mean"].to_numpy()
        rmse = np.sqrt(np.mean((pred - df.loc[targets, "y"].to_numpy()) ** 2))
        assert (_theory_rmse(h - 1) + _theory_rmse(h)) / 2 < rmse < (_theory_rmse(h) + _theory_rmse(h + 1)) / 2


# ------------------------------------------------------------------ LSTM alignment
def test_lstm_input_ends_at_origin_and_target_column_is_h_minus_1():
    y = np.arange(1000, dtype=float) + 1.0
    origins = np.array([L - 1, 300, 975])
    x, s = _windows(y, np.zeros((len(y), 5), np.float32), origins)
    np.testing.assert_allclose(x[:, -1, 0] * s, y[origins], rtol=1e-5)
    np.testing.assert_allclose(x[:, 0, 0] * s, y[origins - L + 1], rtol=1e-5)
    t, m = LSTMForecaster(device="cpu")._targets(y, origins, s)
    assert m.all()
    for h in range(1, HORIZON_OUT + 1):
        np.testing.assert_allclose(t[:, h - 1] * s, y[origins + h], rtol=1e-5)


class _Stub:
    """Network stand-in: column j of the (B, 24) output is j + 1."""

    def eval(self):
        return self

    def __call__(self, x):
        return torch.arange(1, HORIZON_OUT + 1, dtype=torch.float32).repeat(len(x), 1)


@pytest.mark.parametrize("h", HOURS)
def test_lstm_predict_reads_output_column_h_minus_1(h):
    f = LSTMForecaster(device="cpu")
    f.net = _Stub()
    df = synth_frame(np.zeros(600))  # all-zero history: scale = 1, so the mean is the column value h
    np.testing.assert_allclose(f.predict(df, df.index[400:420], h)["mean"], h)
    np.testing.assert_allclose(f.predict_window(df, df.index[400:420], h)["mean"], h * (h + 1) / 2)
