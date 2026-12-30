"""SARIMA: vectorised moments equal statsmodels and a brute-force covariance; stored state resumes exactly."""
import numpy as np
import pandas as pd
import pytest

from erdf.models.sarima import SARIMA


@pytest.fixture(scope="module")
def fitted(real_data):
    data = real_data.loc["2015-01-05":"2015-03-14 23:00"]  # includes the missing 28 Feb
    return SARIMA().fit(data.loc[:"2015-02-28 23:00"]), data


ORIGINS = ["2015-02-27 12:00", "2015-02-28 10:00", "2015-03-01 05:00", "2015-03-10 08:00"]


def _full_cov(Z, T, R, Q, H, P, W):
    """Cov(e_i, e_j) = A_i P A_j' + sum_{l < min(i,j)} Z T^{i-1-l} R Q R' T'^{j-1-l} Z' + 1[i=j] H."""
    powers = [np.linalg.matrix_power(T, i) for i in range(W)]
    C = np.zeros((W, W))
    for i in range(1, W + 1):
        for j in range(1, W + 1):
            c = Z @ powers[i - 1] @ P @ (Z @ powers[j - 1]).T
            for lag in range(1, min(i, j)):
                c = c + (Z @ powers[i - 1 - lag] @ R) @ Q @ (Z @ powers[j - 1 - lag] @ R).T
            C[i - 1, j - 1] = c.item() + (H[0, 0] if i == j else 0.0)
    return C


@pytest.mark.parametrize("ts", ORIGINS)
def test_moments_match_statsmodels_and_full_covariance(fitted, ts):
    m, data = fitted
    origin = pd.Timestamp(ts)
    res = m._filtered(data)
    o = data.index.get_loc(origin)
    ref = m._model(data.y.to_numpy()[: o + 1]).filter(m.params_).get_forecast(24)
    Z, T, R, Q, H = (a[:, :, 0] for a in (res.model.ssm.design, res.model.ssm.transition, res.model.ssm.selection,
                                          res.model.ssm.state_cov, res.model.ssm.obs_cov))
    for w in (1, 4, 24):
        mean, var = m._moments(data, pd.DatetimeIndex([origin + pd.Timedelta(hours=w)]), w, "hour")
        assert mean[0] == pytest.approx(np.asarray(ref.predicted_mean)[w - 1], rel=1e-9)
        assert var[0] == pytest.approx(np.asarray(ref.var_pred_mean)[w - 1], rel=1e-7)
        mean, var = m._moments(data, pd.DatetimeIndex([origin]), w, "window")
        assert mean[0] == pytest.approx(np.asarray(ref.predicted_mean)[:w].sum(), rel=1e-9)
        assert var[0] == pytest.approx(_full_cov(Z, T, R, Q, H, res.filter_results.predicted_state_cov[:, :, o + 1],
                                                 w).sum(), rel=1e-9)


def test_resume_from_stored_state_equals_full_history(fitted):
    m, data = fitted
    origin = pd.DatetimeIndex(["2015-03-10 08:00"])
    start = m.history_start(origin[0], data.index[0])
    assert start == pd.Timestamp("2015-03-01 00:00")
    for k, kind in ((24, "window"), (6, "window")):
        full, resumed = m._moments(data, origin, k, kind), m._moments(data.loc[start:], origin, k, kind)
        np.testing.assert_allclose(resumed, full, rtol=1e-7)


def test_predictive_option():
    with pytest.raises(ValueError):
        SARIMA(predictive="student")
