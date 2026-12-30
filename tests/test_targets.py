"""Targets, splits and fairness of the backtests (identical rows for every model)."""
import numpy as np
import pandas as pd
import pytest

from erdf.evaluate import backtest_hourly, backtest_windows, summarize
from erdf.models.baselines import HourOfWeekMean, ProfileLevel, SeasonalNaive
from erdf.targets import HOURS, SPLITS, WINDOWS, fit_frame, target_index, window_origins, window_sums


def test_window_sums_known_answer():
    y = pd.Series([1.0, 2, 3, 4, np.nan, 6], index=pd.date_range("2016-01-01", periods=6, freq="h"))
    s = window_sums(y, 2)
    assert s.iloc[0] == 5 and s.iloc[1] == 7 and s.iloc[2:4].isna().all() and np.isnan(s.iloc[5])


@pytest.mark.parametrize("split", ["val", "test"])
def test_targets_and_origins(real_data, split):
    start, end = (pd.Timestamp(s) for s in SPLITS[split])
    t = target_index(real_data, split)
    assert real_data.loc[t, "y"].notna().all() and t.is_unique and t.min() >= start and t.max() <= end
    assert real_data.loc[start:end, "y"].notna().sum() == len(t)
    for w in WINDOWS:
        o = window_origins(real_data, split, w)
        assert o.min() + pd.Timedelta(hours=1) >= start and o.max() + pd.Timedelta(hours=w) <= end
        assert window_sums(real_data.y, w).reindex(o).notna().all()


def test_fit_frame_excludes_evaluation_split(real_data):
    assert fit_frame(real_data, "val").index[[0, -1]].tolist() == [
        pd.Timestamp("2014-01-01"), pd.Timestamp("2015-12-31 23:00")]
    assert fit_frame(real_data, "test").index[-1] == pd.Timestamp("2016-12-31 23:00")
    with pytest.raises(ValueError):
        fit_frame(real_data, "train")


@pytest.fixture(scope="module")
def backtests(real_data):
    out = {}
    for m in (SeasonalNaive(), HourOfWeekMean(), ProfileLevel()):
        out[m.name] = (backtest_hourly(m, real_data, "val"), backtest_windows(m, real_data, "val", fit=False))
    return out


def test_identical_targets_across_models(real_data, backtests):
    ref_h, ref_w = backtests["seasonal_naive"]
    assert set(ref_h.horizon) == set(HOURS) and set(ref_w.window) == set(WINDOWS)
    assert not ref_h.duplicated(["target", "horizon"]).any() and not ref_w.duplicated(["origin", "window"]).any()
    assert ((ref_h.target - ref_h.origin) == pd.to_timedelta(ref_h.horizon, unit="h")).all()
    np.testing.assert_array_equal(ref_h.y, real_data.loc[ref_h.target, "y"])
    for h, w in backtests.values():
        cols = ["target", "origin", "horizon", "y"]
        pd.testing.assert_frame_equal(h[cols], ref_h[cols])
        pd.testing.assert_frame_equal(w[["origin", "window", "y"]], ref_w[["origin", "window", "y"]])


def test_summarize(backtests):
    h, w = backtests["profile_level"]
    assert list(summarize(h).horizon) == list(HOURS) and list(summarize(w).window) == list(WINDOWS)
    assert {"mae", "rmse", "wape", "r2", "bias", "cov80", "cov95", "is95"} <= set(summarize(w).columns)


def test_backtest_fits_only_on_fit_frame(real_data):
    seen = {}

    class Spy(SeasonalNaive):
        def fit(self, train):
            seen["max"] = train.index.max()
            return super().fit(train)

    backtest_hourly(Spy(), real_data, "val", horizons=(1,))
    assert seen["max"] == pd.Timestamp("2015-12-31 23:00")
    with pytest.raises(ValueError):
        backtest_hourly(Spy(), real_data, "train")
