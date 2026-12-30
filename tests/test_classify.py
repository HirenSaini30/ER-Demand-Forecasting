"""Demand-level classification (DECISIONS P5)."""
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from erdf import classify as C
from erdf.targets import fit_frame, window_sums

from conftest import synth_frame

KINDS = [("hour", 1), ("hour", 24), ("window", 4), ("window", 24)]


@pytest.mark.parametrize("kind,k", KINDS)
def test_thresholds_use_only_the_fit_frame(real_data, kind, k):
    ref = C.thresholds(fit_frame(real_data, "val")["y"], kind, k)
    bad = real_data.copy()
    bad.loc["2016-01-01":, "y"] = 999.0
    assert C.thresholds(fit_frame(bad, "val")["y"], kind, k) == ref


def test_window_thresholds_are_sums_inside_the_frame():
    y = synth_frame(np.arange(10))["y"]
    assert C.thresholds(y, "window", 3) == tuple(np.quantile([3, 6, 9, 12, 15, 18, 21, 24], [0.25, 0.75]))
    assert C.thresholds(y, "hour", 24) == (2.25, 6.75)


def test_label_boundaries_are_moderate():
    assert C.label([2, 3, 4, 8, 9, 10], (3, 9)).tolist() == [0, 1, 1, 1, 1, 2]
    assert C.label([3.999, 4.0], (4, 9)).tolist() == [0, 1]
    with pytest.raises(ValueError):
        C.label([np.nan], (3, 9))


@pytest.mark.parametrize("name", ["how_mean", "profile_level", "negbin_glm", "sarima", "xgboost", "lstm"])
@pytest.mark.parametrize("kind,k", [("hour", 4), ("window", 6)])
def test_class_proba_sums_to_one(real_data, tiny_models, name, kind, k):
    idx = pd.date_range("2015-04-01", periods=48, freq="h")
    model = tiny_models[1][name]
    for thr in ((3.0, 9.0), (2.5, 8.25)):
        p = C.class_proba(model, real_data.loc["2015-01-05":"2015-04-10"], idx, k, thr, kind)
        assert p.shape == (48, 3) and (p >= 0).all()
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-9)


def test_class_proba_uses_integer_events():
    class Fixed:  # P(Y > t) for Y uniform on 0..9
        def exceed_proba(self, data, index, k, t, kind):
            return np.full(len(index), np.mean(np.arange(10) > t))

    idx = pd.date_range("2017-01-01", periods=1, freq="h")
    for thr in ((3, 6), (2.5, 6.5)):
        y = np.arange(10)
        np.testing.assert_allclose(C.class_proba(Fixed(), None, idx, 1, thr, "hour")[0],
                                   np.bincount(C.label(y, thr)) / 10)


@pytest.mark.parametrize("algo", ["logreg", "xgboost"])
@pytest.mark.parametrize("kind,k", [("hour", 4), ("window", 6)])
def test_dedicated_classifier_has_no_leakage(real_data, algo, kind, k):
    clf = C.DedicatedClassifier(algo, kind, k)
    clf.HOLDOUT = 2 * 168
    clf.fit(real_data.loc["2015-01-05":"2015-03-14 23:00"])
    data = real_data.loc["2015-01-05":"2015-04-10 23:00"]
    for t in pd.DatetimeIndex(["2015-03-20 13:00", "2015-04-01 02:00"]):
        origin = t - pd.Timedelta(hours=k) if kind == "hour" else t
        bad = data.copy()
        bad.loc[bad.index > origin, "y"] = 57.0
        idx = pd.DatetimeIndex([t])
        np.testing.assert_allclose(clf.predict_proba(bad, idx), clf.predict_proba(data, idx), rtol=1e-6)


def test_baselines_read_nothing_after_the_origin(real_data):
    train = real_data.loc["2015-01-05":"2015-03-14 23:00"]
    data = real_data.loc["2015-01-05":"2015-04-10 23:00"]
    for kind, k, t in (("hour", 24, "2015-04-01 13:00"), ("window", 24, "2015-04-01 13:00")):
        idx = pd.DatetimeIndex([t])
        origin = idx[0] - pd.Timedelta(hours=k) if kind == "hour" else idx[0]
        bad = data.copy()
        bad.loc[bad.index > origin, "y"] = 57.0
        a, b = (C.baseline_classes(train, d, idx, kind, k) for d in (data, bad))
        assert all(np.array_equal(a[m], b[m]) for m in a)
        prev = window_sums(data["y"], k)[idx - pd.Timedelta(hours=168)] if kind == "window" \
            else data["y"][idx - pd.Timedelta(hours=168)]
        assert a["seasonal_naive"] == C.label(prev, C.thresholds(train["y"], kind, k))


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    true, pred = rng.integers(0, 3, 500), rng.integers(0, 2, 500)  # High never predicted
    got = C.scores(C.confusion(true, pred))
    p, r, f, _ = sk.precision_recall_fscore_support(true, pred, labels=[0, 1, 2], average=None, zero_division=0)
    for i, c in enumerate(C.CLASSES):
        assert (got[f"precision_{c}"], got[f"recall_{c}"], got[f"f1_{c}"]) == pytest.approx((p[i], r[i], f[i]))
    assert got["macro_f1"] == pytest.approx(sk.f1_score(true, pred, average="macro", zero_division=0))
    assert got["weighted_f1"] == pytest.approx(sk.f1_score(true, pred, average="weighted", zero_division=0))
    assert got["accuracy"] == pytest.approx(sk.accuracy_score(true, pred))
    assert got["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(true, pred))
    np.testing.assert_array_equal(C.confusion(true, pred), sk.confusion_matrix(true, pred, labels=[0, 1, 2]))


def test_block_bootstrap_gain():
    idx = pd.date_range("2017-01-01", periods=2000, freq="h").delete(slice(100, 130))  # gap
    true = np.random.default_rng(0).integers(0, 3, len(idx))
    base = np.where(np.random.default_rng(1).random(len(idx)) < 0.5, true, 1)
    assert C.macro_f1_gain_ci(idx, true, [base], base, n_boot=200) == (0.0, 0.0, 0.0)
    gain, lo, hi = C.macro_f1_gain_ci(idx, true, [true, true], base, n_boot=200)
    assert gain == pytest.approx(1 - C.scores(C.confusion(true, base))["macro_f1"]) and 0 < lo <= gain <= hi
