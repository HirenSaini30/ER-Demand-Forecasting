"""Independent review (docs/REVIEW.md): corruption tests through the public evaluation pipelines.

Unlike tests/test_models.py (tiny configurations, ten-week fit, ``window_dispersion=None``), every model here uses its
PRODUCTION default configuration (phi_W estimated on training data, full early stopping, LSTM on the default device)
fitted on the real 2014-15 fitting frame. For two cut points inside 2016, every value of ``y`` after the cut is
replaced by garbage; every forecast whose origin is at or before the cut must be unchanged through
``backtest_hourly``, ``backtest_windows``, the derived class probabilities, the dedicated classifiers, the
classification baselines and the serving path of the trained artifacts.
"""
import numpy as np
import pandas as pd
import pytest

from erdf import classify as C
from erdf import serving
from erdf.evaluate import backtest_hourly, backtest_windows
from erdf.models import MODELS, make_model
from erdf.models.baselines import ProfileLevel
from erdf.targets import fit_frame, target_index, window_origins

H = pd.Timedelta(hours=1)
HOURS = (1, 24)
WINDOWS = (4, 24)
TARGETS = [("hour", h) for h in HOURS] + [("window", w) for w in WINDOWS]
CUTS = (pd.Timestamp("2016-03-15 10:00"), pd.Timestamp("2016-09-01 05:00"))  # 2nd: just after a missing month end
COLS = ["mean", "lo80", "hi80", "lo95", "hi95"]
TOL = dict(rtol=1e-5, atol=1e-6)  # as erdf.evaluate.check_no_leakage (float32 LSTM, batch composition)


def corrupt(data: pd.DataFrame, cut: pd.Timestamp, seed: int) -> pd.DataFrame:
    bad = data.copy()
    after = bad.index > cut
    bad.loc[after, "y"] = np.random.default_rng(seed).integers(0, 200, after.sum()).astype(float)
    return bad


def origins_of(index: pd.DatetimeIndex, kind: str, k: int) -> pd.DatetimeIndex:
    return index - k * H if kind == "hour" else index


def index_of(data: pd.DataFrame, kind: str, k: int) -> pd.DatetimeIndex:
    return target_index(data, "val") if kind == "hour" else window_origins(data, "val", k)


@pytest.fixture(scope="module")
def val_data(real_data):
    return real_data.loc[:"2016-12-31 23:00"]


@pytest.fixture(scope="module")
def fitted(val_data):
    train = fit_frame(val_data, "val")
    return {name: make_model(name).fit(train) for name in MODELS}


KEYS = {"hour": ["target", "horizon"], "window": ["origin", "window"]}


def backtests(model, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"hour": backtest_hourly(model, data, "val", HOURS, fit=False),
            "window": backtest_windows(model, data, "val", WINDOWS, fit=False)}


def assert_unchanged_up_to(cut: pd.Timestamp, ref: dict, got: dict, name: str) -> None:
    """Every backtest row with origin <= cut is in ``got`` with the same forecast."""
    for kind in ("hour", "window"):
        r = ref[kind][ref[kind].origin <= cut]
        m = r.merge(got[kind], on=KEYS[kind], how="left", suffixes=("", "_bad"))
        assert len(m) == len(r) and m["mean_bad"].notna().all()
        reach = m.target if kind == "hour" else m.origin + m.window * H
        assert (reach > cut).sum() > 0  # boundary rows: target after the cut, origin not
        np.testing.assert_allclose(m[[c + "_bad" for c in COLS]].to_numpy(float), m[COLS].to_numpy(float),
                                   err_msg=f"{name} {kind}: forecast at origin <= {cut} changed", **TOL)


@pytest.mark.parametrize("name", list(MODELS))
def test_backtests_ignore_everything_after_the_origin(name, fitted, val_data):
    model = fitted[name]
    ref = backtests(model, val_data)
    for i, cut in enumerate(CUTS):
        got = backtests(model, corrupt(val_data, cut, i))
        assert_unchanged_up_to(cut, ref, got, name)
        # the corruption is visible to the model once the origin passes the cut (the test is not vacuous)
        later = ref["hour"][ref["hour"].origin > cut + 400 * H]
        m = later.merge(got["hour"], on=KEYS["hour"], suffixes=("", "_bad"))
        assert not np.allclose(m["mean"], m["mean_bad"]), f"{name}: corruption never reached the model"


class _PeeksOneHour(ProfileLevel):
    """ProfileLevel whose single-hour and window forecasts add y one hour after the origin."""

    def _mean(self, data, index, k, kind):
        origins = index - k * H if kind == "hour" else index
        return super()._mean(data, index, k, kind) + data["y"].reindex(origins + H).fillna(0).to_numpy()


def test_the_corruption_check_catches_a_one_hour_peek(val_data):
    model = _PeeksOneHour(window_dispersion=None).fit(fit_frame(val_data, "val"))
    cut = CUTS[0]
    with pytest.raises(AssertionError, match="changed"):
        assert_unchanged_up_to(cut, backtests(model, val_data), backtests(model, corrupt(val_data, cut, 0)), "peek")


@pytest.mark.parametrize("name", [n for n, cls in MODELS.items() if hasattr(cls, "exceed_proba")])
def test_derived_class_probabilities_ignore_the_future(name, fitted, val_data):
    model, train = fitted[name], fit_frame(val_data, "val")
    for i, cut in enumerate(CUTS):
        bad = corrupt(val_data, cut, 10 + i)
        for kind, k in TARGETS:
            thr = C.thresholds(train["y"], kind, k)
            assert C.thresholds(fit_frame(bad, "val")["y"], kind, k) == thr  # thresholds: fitting frame only
            idx = index_of(val_data, kind, k)
            idx = idx[origins_of(idx, kind, k) <= cut]
            ref = C.class_proba(model, val_data, idx, k, thr, kind)
            got = C.class_proba(model, bad, idx, k, thr, kind)
            np.testing.assert_allclose(got, ref, err_msg=f"{name} {kind} {k} cut {cut}", **TOL)


@pytest.mark.parametrize("algo", ["logreg", "xgboost"])
def test_dedicated_classifiers_and_baselines_ignore_the_future(algo, val_data):
    train = fit_frame(val_data, "val")
    for kind, k in TARGETS:
        clf = C.DedicatedClassifier(algo, kind, k).fit(train)
        assert clf.thr == C.thresholds(train["y"], kind, k)
        for i, cut in enumerate(CUTS):
            bad = corrupt(val_data, cut, 20 + i)
            idx = index_of(val_data, kind, k)
            idx = idx[origins_of(idx, kind, k) <= cut]
            np.testing.assert_allclose(clf.predict_proba(bad, idx), clf.predict_proba(val_data, idx), **TOL)
            if algo == "logreg":  # baselines once
                ref, got = (C.baseline_classes(train, d, idx, kind, k) for d in (val_data, bad))
                for b in ref:
                    np.testing.assert_array_equal(got[b], ref[b], err_msg=f"{b} {kind} {k}")


@pytest.mark.parametrize("name", list(MODELS))
def test_trained_artifacts_ignore_the_future(name, real_data):
    if not (serving.ARTIFACTS / name / "manifest.json").exists():
        pytest.skip("run scripts/train.py")
    m = serving.load(name)
    origin = pd.Timestamp("2017-06-01 12:00")
    bad = corrupt(real_data, origin, 30)
    for f in (m.forecast_hourly, m.forecast_windows):
        pd.testing.assert_frame_equal(f(bad, origin), f(real_data, origin))
