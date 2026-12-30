"""Contract and leakage for every model at every horizon and window, plus model-specific known answers."""
import numpy as np
import pandas as pd
import pytest
from conftest import TINY, synth_frame
from scipy import stats

from erdf.evaluate import check_no_leakage
from erdf.models.baselines import HourOfWeekMean, ProfileLevel, SeasonalNaive
from erdf.models.gbm import level_scale
from erdf.models.window_dispersion import estimate_window_dispersion, window_bounds
from erdf.proba import INTERVAL_COLS, poisson_bounds, poisson_exceed
from erdf.targets import HOURS, WINDOWS

H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def evaluation(real_data):
    """Four weeks after the tiny training slice; covers the missing month-end days 03-31 and 04-30."""
    data = real_data.loc["2015-01-05":"2015-04-30 23:00"]
    targets = data.index[(data.index >= "2015-03-15") & data.y.notna()]
    origins = data.index[(data.index >= "2015-03-15") & (data.index <= "2015-04-28")]
    post_gap = targets[(targets >= "2015-04-01") & (targets < "2015-04-02")]
    return data, targets, origins, post_gap


@pytest.mark.parametrize("name", list(TINY))
def test_contract_and_no_leakage(name, tiny_models, evaluation):
    model = tiny_models[1][name]
    data, targets, origins, post_gap = evaluation
    cases = [("hour", h, targets) for h in HOURS] + [("window", w, origins) for w in WINDOWS]
    for kind, k, index in cases:
        p = (model.predict if kind == "hour" else model.predict_window)(data, index, k)
        assert p.index.equals(index) and list(p.columns) == ["mean", *INTERVAL_COLS]
        assert np.isfinite(p.to_numpy()).all() and (p >= 0).all().all()
        assert (np.diff(p[["lo95", "lo80", "mean", "hi80", "hi95"]].to_numpy(), axis=1) >= 0).all()
        check_no_leakage(model, data, index, k, kind=kind, n=2, seed=k)
    for h in (1, 24):
        check_no_leakage(model, data, post_gap, h, n=2)
    if name != "seasonal_naive":
        thr = np.full(len(origins), 20.0)
        low = model.exceed_proba(data, origins, 4, thr, "window")
        high = model.exceed_proba(data, origins, 4, thr * 3, "window")
        assert ((0 <= high) & (high <= low) & (low <= 1)).all()


class _Leaky:
    """Reads y one hour past the origin."""

    name = "leaky"

    def predict(self, data, targets, horizon):
        y = data["y"].shift(horizon - 1).reindex(targets).fillna(0.0).to_numpy()
        return pd.DataFrame({"mean": y}, index=targets)

    def predict_window(self, data, origins, window):
        return pd.DataFrame({"mean": data["y"].shift(-1).reindex(origins).fillna(0.0)}, index=origins)


@pytest.mark.parametrize("kind", ["hour", "window"])
def test_checker_detects_one_hour_past_origin(kind, evaluation):
    data, targets, origins, _ = evaluation
    with pytest.raises(AssertionError):
        check_no_leakage(_Leaky(), data, targets if kind == "hour" else origins, 4, kind=kind, n=5)


def test_profile_level_known_answer():
    week = np.arange(168) % 24 + 1.0
    train = synth_frame(np.tile(week, 8), "2016-01-04")  # exact weekly pattern
    m = ProfileLevel(window_dispersion=None).fit(train)
    doubled = train * 2  # level doubles, profile unchanged
    tau = train.index[[1000]]
    assert m.predict(doubled, tau, 1)["mean"].iloc[0] == pytest.approx(2 * train.y.iloc[1000])
    want = sum(m.predict(doubled, tau + i * H, i + 1)["mean"].iloc[0] for i in range(4))
    assert m.predict_window(doubled, tau - H, 4)["mean"].iloc[0] == pytest.approx(want)


def test_seasonal_naive_values_and_fallbacks():
    train = synth_frame(np.arange(24 * 28) % 168 + 1.0)
    m = SeasonalNaive().fit(train.iloc[: 24 * 21])
    tau = train.index[[24 * 22 + 7]]
    want = train.y.loc[tau].iloc[0]
    assert m.predict(train, tau, 4)["mean"].iloc[0] == want
    bad = train.copy()
    bad.loc[tau - 168 * H, "y"] = np.nan  # -> tau - 336
    assert m.predict(bad, tau, 4)["mean"].iloc[0] == want
    bad.loc[tau - 336 * H, "y"] = np.nan  # -> training hour-of-week mean
    assert m.predict(bad, tau, 4)["mean"].iloc[0] == want


def test_how_zero_mean_keeps_a_proper_distribution():
    y = np.full(168 * 6, 4.0)
    y[168:] = 0.0  # training mean > 0 but the last 4 same-hour weeks are all zero
    data = synth_frame(y)
    m = HourOfWeekMean(window_dispersion=None).fit(data)
    idx = data.index[[-1]]
    assert m.predict(data, idx, 1)["mean"].iloc[0] == 0.0  # point forecast unchanged
    floor = 0.1 * 4.0 / 6
    np.testing.assert_allclose(m.exceed_proba(data, idx, 1, np.array([0.0])), poisson_exceed(floor, 0.0))
    assert m.predict(data, idx, 1)["hi95"].iloc[0] > 0


def test_level_scale():
    base = np.array([0.0, 0.2, 3.0])
    np.testing.assert_allclose(level_scale(base), [1.0, 0.2, 3.0])  # XGBoost default: eps 0, 0 -> 1
    np.testing.assert_allclose(level_scale(base, eps=1.0), [1.0, 1.2, 4.0])  # LSTM default
    np.testing.assert_allclose(level_scale(base, floor=0.5, mult=4), [2.0, 2.0, 12.0])


def test_window_bounds_phi():
    mu = np.array([20.0, 80.0])
    for c, v in window_bounds(mu, {4: 1.0}, 4).items():
        np.testing.assert_array_equal(v, poisson_bounds(mu)[c])
    wide = window_bounds(mu, {4: 2.0}, 4)
    np.testing.assert_array_equal(wide["hi95"], stats.nbinom.ppf(0.975, mu / 1.0, 0.5))
    assert (wide["hi95"] > poisson_bounds(mu)["hi95"]).all()


def test_estimate_window_dispersion_detects_shared_shocks():
    idx = pd.date_range("2015-01-01", "2016-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    model = ProfileLevel(window_dispersion=None)
    poisson = pd.DataFrame({"y": rng.poisson(5, len(idx)).astype(float)}, index=idx)
    shock = rng.gamma(10, 0.1, len(idx) // 24 + 1).repeat(24)[: len(idx)]  # one multiplier per day
    shared = pd.DataFrame({"y": rng.poisson(5 * shock).astype(float)}, index=idx)
    assert estimate_window_dispersion(model, poisson)[24] == pytest.approx(1.0, abs=0.3)
    assert estimate_window_dispersion(model, shared)[24] > 5
    assert ProfileLevel().fit(shared).phi[24] > 5  # "train" is applied during fit
