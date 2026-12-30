"""Artifact round trip for every model, no future leakage through serving, input validation."""
import numpy as np
import pandas as pd
import pytest
from conftest import TINY

from erdf import serving
from erdf.targets import HOURS, WINDOWS

H = pd.Timedelta(hours=1)
ORIGINS = pd.DatetimeIndex(["2015-05-03 00:00", "2015-05-20 17:00"])  # after the tiny fit, > 1000 h of history


@pytest.fixture(scope="module")
def saved(tiny_models, tmp_path_factory):
    train, models = tiny_models
    root = tmp_path_factory.mktemp("artifacts")
    for model in models.values():
        serving.save(model, root, train)
    return root, models


@pytest.mark.parametrize("name", list(TINY))
def test_round_trip_and_no_future(name, saved, real_data):
    root, models = saved
    fresh, loaded = models[name], serving.load(name, root)
    assert loaded.manifest["fit_range"] == ["2015-01-05 00:00:00", "2015-03-14 23:00:00"]
    assert not list(root.rglob("*.pkl")) and not list(root.rglob("*.joblib"))
    for o in ORIGINS:
        hourly, windows = loaded.forecast_hourly(real_data, o), loaded.forecast_windows(real_data, o)
        assert list(hourly.horizon) == list(HOURS) and list(windows.window) == list(WINDOWS)
        assert list(windows.end) == [o + w * H for w in WINDOWS] and (windows.start == o + H).all()
        want_h = [fresh.predict(real_data, pd.DatetimeIndex([o + h * H]), h).iloc[0] for h in HOURS]
        want_w = [fresh.predict_window(real_data, pd.DatetimeIndex([o]), w).iloc[0] for w in WINDOWS]
        for got, want in ((hourly, pd.DataFrame(want_h)), (windows, pd.DataFrame(want_w))):
            np.testing.assert_allclose(got[want.columns], want, rtol=1e-5)
        bad = real_data.copy()
        bad.loc[bad.index > o, "y"] = 999.0
        for data in (bad, real_data.loc[:o]):
            pd.testing.assert_frame_equal(loaded.forecast_hourly(data, o), hourly)
            pd.testing.assert_frame_equal(loaded.forecast_windows(data, o), windows)


def test_input_validation(saved, real_data):
    model = serving.load("profile_level", saved[0])
    o = ORIGINS[0]
    for origin in ["2015-05-03 00:30", pd.Timestamp("2015-05-03", tz="UTC"), "2014-01-05 00:00", "2019-01-01 00:00"]:
        with pytest.raises(ValueError):
            model.forecast_hourly(real_data, origin)
    for call in (lambda: model.forecast_hourly(real_data, o, (2,)), lambda: model.forecast_hourly(real_data, o, ()),
                 lambda: model.forecast_windows(real_data, o, (5,)),
                 lambda: model.forecast_hourly(real_data.loc[: o - H], o),  # stale history
                 lambda: model.forecast_hourly(real_data.loc[o - 10 * H:], o),  # too little history
                 lambda: serving.load("../profile_level", saved[0])):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("name", list(TINY))
def test_trained_artifacts_load_and_forecast(name, real_data):
    if not (serving.ARTIFACTS / name / "manifest.json").exists():
        pytest.skip("run scripts/train.py")
    model = serving.load(name)
    assert model.manifest["fit_range"] == ["2014-01-01 00:00:00", "2016-12-31 23:00:00"]
    origin = "2017-10-09 09:00"
    for f in (model.forecast_hourly(real_data, origin), model.forecast_windows(real_data, origin)):
        v = f[["lo95", "lo80", "mean", "hi80", "hi95"]].to_numpy(float)
        assert np.isfinite(v).all() and (np.diff(v, axis=1) >= 0).all()
