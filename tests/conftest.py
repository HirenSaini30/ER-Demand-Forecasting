import numpy as np
import pandas as pd
import pytest

from erdf.data import CACHE, RAW, load_hourly

# tiny configurations: fast fits for contract / leakage / round-trip tests (not the validated defaults)
TINY = {
    "seasonal_naive": {},
    "how_mean": {"window_dispersion": None},
    "profile_level": {"window_dispersion": None},
    "offset_glm": {"window_dispersion": None},
    "poisson_glm": {"window_dispersion": None},
    "negbin_glm": {},
    "sarima": {"order": (1, 0, 0), "seasonal_order": (1, 1, 0, 24), "maxiter": 20},
    "xgboost": {"params": {"n_estimators": 8}, "holdout_weeks": 1, "early_stopping_rounds": 3, "n_jobs": 1,
                "window_dispersion": None},
    "lstm": {"hidden": 8, "max_epochs": 1, "holdout_weeks": 1, "batch_size": 256, "device": "cpu",
             "window_dispersion": None},
}


def pytest_collection_modifyitems(items):
    """Every test that uses the real dataset (directly or through another fixture) carries the ``data`` marker."""
    for item in items:
        if "real_data" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.data)


@pytest.fixture(scope="session")
def real_data() -> pd.DataFrame:
    if not (CACHE.exists() or RAW.exists()):
        pytest.skip("dataset not downloaded (scripts/download_data.py)")
    return load_hourly()


@pytest.fixture(scope="session")
def tiny_models(real_data):
    """Every registered model fitted on ten weeks (2015-01-05 .. 2015-03-14)."""
    from erdf.models import MODELS, make_model

    assert set(TINY) == set(MODELS)
    train = real_data.loc["2015-01-05":"2015-03-14 23:00"]
    return train, {name: make_model(name, **cfg).fit(train) for name, cfg in TINY.items()}


def synth_frame(y: np.ndarray, start: str = "2017-01-01") -> pd.DataFrame:
    return pd.DataFrame({"y": np.asarray(y, float)}, index=pd.date_range(start, periods=len(y), freq="h"))
