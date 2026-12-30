"""Dataset-free checks (they run in CI): every model's contract and leakage on a synthetic hourly series with
missing hours, and an artifact round trip of the default model."""
import numpy as np
import pandas as pd
import pytest
from conftest import TINY

from erdf import serving
from erdf.evaluate import check_no_leakage
from erdf.models import make_model
from erdf.proba import INTERVAL_COLS
from erdf.targets import HOURS, WINDOWS

IDX = pd.date_range("2015-01-05", periods=24 * 7 * 16, freq="h")
TRAIN_END = IDX[24 * 7 * 10 - 1]  # ten weeks of fitting, six weeks to forecast


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    """Poisson counts around an hour-of-week profile with a slow upward level; a missing day and hour."""
    rng = np.random.default_rng(0)
    how = IDX.day_of_week * 24 + IDX.hour
    mu = (6 + 4 * np.sin(2 * np.pi * (IDX.hour - 8) / 24) + (how >= 120)) * np.linspace(1.0, 1.2, len(IDX))
    df = pd.DataFrame({"y": rng.poisson(mu).astype(float)}, index=IDX)
    df.loc["2015-02-28", "y"] = np.nan  # a missing month-end day, as in the real data
    df.loc["2015-03-08 02:00", "y"] = np.nan  # spring-forward hour
    return df


@pytest.mark.parametrize("name", list(TINY))
def test_contract_and_no_leakage_on_synthetic_data(name, synthetic):
    model = make_model(name, **TINY[name]).fit(synthetic.loc[:TRAIN_END])
    later = synthetic.index[synthetic.index > TRAIN_END + pd.Timedelta(hours=200)][:-30]
    targets = later[synthetic.loc[later, "y"].notna().to_numpy()]
    for kind, k, index in [("hour", h, targets) for h in HOURS] + [("window", w, later) for w in WINDOWS]:
        p = (model.predict if kind == "hour" else model.predict_window)(synthetic, index, k)
        assert p.index.equals(index) and list(p.columns) == ["mean", *INTERVAL_COLS]
        assert np.isfinite(p.to_numpy()).all() and (p >= 0).all().all()
        assert (np.diff(p[["lo95", "lo80", "mean", "hi80", "hi95"]].to_numpy(), axis=1) >= 0).all()
        check_no_leakage(model, synthetic, index, k, kind=kind, n=2, seed=k)


def test_default_model_round_trip(synthetic, tmp_path):
    train = synthetic.loc[:TRAIN_END]
    model = make_model(serving.DEFAULT_MODEL).fit(train)  # validated default configuration, phi_W estimated
    serving.save(model, tmp_path, train)
    loaded = serving.load(artifacts_dir=tmp_path)
    assert loaded.name == "profile_level" and set(loaded.model.phi) == set(WINDOWS)
    origin = synthetic.index[-100]
    want = model.predict_window(synthetic, pd.DatetimeIndex([origin]), 24).iloc[0]
    got = loaded.forecast_windows(synthetic, origin).set_index("window").loc[24, want.index]
    np.testing.assert_allclose(got.to_numpy(float), want.to_numpy(float))
    bad = synthetic.copy()
    bad.loc[bad.index > origin, "y"] = 999.0
    pd.testing.assert_frame_equal(loaded.forecast_hourly(bad, origin), loaded.forecast_hourly(synthetic, origin))


def test_leakage_check_catches_a_one_hour_peek(synthetic):
    class Peek:
        name = "peek"

        def predict(self, data, targets, horizon):  # reads y one hour after the origin
            return pd.DataFrame({"mean": data["y"].shift(horizon - 1).reindex(targets).fillna(0.0)}, index=targets)

    with pytest.raises(AssertionError, match="depends on later data"):
        check_no_leakage(Peek(), synthetic, synthetic.index[400:500], 4, n=5)
