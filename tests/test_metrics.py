"""Known-answer tests for the metrics."""
import numpy as np
import pytest
from sklearn.metrics import mean_poisson_deviance, r2_score

from erdf.evaluate import interval_score, point_metrics, poisson_deviance


def test_point_metrics_known_answer():
    m = point_metrics([1, 2, 3], [2, 2, 5])
    assert m["mae"] == 1.0 and m["wape"] == 0.5 and m["bias"] == 1.0 and m["n"] == 3
    assert m["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert m["r2"] == pytest.approx(1 - 5 / 2)  # SSE = 5, SST around the mean 2 = 2
    assert point_metrics([1, 2, 3], [1, 2, 3])["r2"] == 1.0
    assert point_metrics([1, 2, 3], [2, 2, 2])["r2"] == 0.0


def test_r2_and_deviance_match_sklearn():
    rng = np.random.default_rng(0)
    y, mu = rng.poisson(3, 2000).astype(float), rng.uniform(1, 5, 2000)
    assert point_metrics(y, mu)["r2"] == pytest.approx(r2_score(y, mu))
    assert poisson_deviance(y, mu) == pytest.approx(mean_poisson_deviance(y, mu))
    assert poisson_deviance([0.0], [2.0]) == pytest.approx(4.0)


def test_interval_score_known_answer():
    y, lo, hi = np.array([5, 1, 9]), np.array([3, 3, 3]), np.array([7, 7, 7])
    assert interval_score(y, lo, hi, 0.2) == pytest.approx((4 + 24 + 24) / 3)
    assert interval_score([5], [5], [5], 0.05) == 0.0
